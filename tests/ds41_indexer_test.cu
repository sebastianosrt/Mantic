// CUDA DS4.1 index scoring against an independent FP32 implementation, including causal tails and selection.
// Default: 32-head scalar, 64-head MMA. MANTIC_DS4_IDX32_MMA=1 exercises opt-in 32-head MMA; --scalar overrides
// both. --bench measures production scoring without the reference.
// No model files are required. Register with mantic_kernels and the CUDA runtime; timeout 300 seconds.
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/attention.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace ds = mantic::kernels::dsv4;
namespace d41 = mantic::kernels::dsv41;
namespace {
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ds41_indexer_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc((void**) &p, std::max<size_t>(n, 1) * sizeof(T)), "allocate"); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
template<class T> void upload(T* dst, const std::vector<T>& src) {
    if (!src.empty()) check(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template<class T> std::vector<T> download(const T* src, size_t n) {
    std::vector<T> out(n);
    if (n) check(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

// One thread owns a score. The production implementation tiles keys/queries and changes the reduction order;
// this deliberately straightforward reference performs each head's 128 FMAs in order and then sums heads.
__global__ void reference_scores(const float* q, const uint16_t* keys, const float* weights, int heads,
                                 int ratio, int p0, int T, int ld, float* scores) {
    const int j = (int) (blockIdx.x * blockDim.x + threadIdx.x), t = (int) blockIdx.y;
    if (t >= T || j >= (p0 + t + 1) / ratio) return;
    float score = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.0f;
        for (int k = 0; k < 128; ++k)
            dot = fmaf(q[((size_t) t * heads + h) * 128 + k],
                       __half2float(__ushort_as_half(keys[(size_t) j * 128 + k])), dot);
        score = fmaf(fmaxf(dot, 0.0f), weights[(size_t) t * heads + h], score);
    }
    scores[(size_t) t * ld + j] = score;
}

struct Case { int heads, ratio, p0, T; };
struct Input {
    int visible, ld;
    std::vector<float> q, w, poison;
    std::vector<uint16_t> k;
    Device<float> dq, dw, score, reference;
    Device<uint16_t> dk;
    explicit Input(const Case& c)
        : visible((c.p0 + c.T) / c.ratio), ld(visible + 19),
          q((size_t) c.T * c.heads * 128), w((size_t) c.T * c.heads),
          poison((size_t) c.T * ld, std::numeric_limits<float>::quiet_NaN()),
          k((size_t) visible * 128), dq(q.size()), dw(w.size()), score(poison.size()),
          reference(poison.size()), dk(k.size()) {
        std::mt19937 rng(1234 + c.heads + c.p0);
        std::uniform_real_distribution<float> value(-0.5f, 0.5f);
        for (float& x : q) x = value(rng);
        for (float& x : w) x = value(rng);   // signed head weights also exercise cancellation
        for (uint16_t& x : k) {
            const __half h = __float2half_rn(value(rng));
            std::memcpy(&x, &h, sizeof x);
        }
        upload(dq.p, q); upload(dw.p, w); upload(dk.p, k);
        upload(score.p, poison); upload(reference.p, poison);
    }
};

bool scalar_batch_expected(int heads) {
    const char* force = std::getenv("MANTIC_DS4_IDX");
    const char* opt = std::getenv("MANTIC_DS4_IDX32_MMA");
    const char* mode = std::getenv("MANTIC_DS41_INDEX_MODE");
    const bool approximate = mode && (std::strcmp(mode, "mma-ordered") == 0 || std::strcmp(mode, "mma-refine") == 0);
    return (force && std::atoi(force) == 1) ||
           (heads == 32 && !approximate && !(opt && std::atoi(opt) == 1)) || (heads != 32 && heads != 64);
}

bool compare(const Case& c, int ld, const std::vector<float>& actual, const std::vector<float>& expected,
             const char* label, int rows = -1) {
    double diff2 = 0, ref2 = 0;
    float max_abs = 0;
    const int count = rows < 0 ? c.T : rows;
    for (int t = 0; t < count; ++t) {
        const int n = (c.p0 + t + 1) / c.ratio;
        for (int j = 0; j < n; ++j) {
            const size_t at = (size_t) t * ld + j;
            const float a = actual[at], r = expected[at], d = std::fabs(a - r);
            const bool exact = std::strcmp(label, "batch") == 0 && scalar_batch_expected(c.heads);
            if (!std::isfinite(a) || !std::isfinite(r) || (exact && a != r) || d > 2e-5f + 2e-5f * std::fabs(r)) {
                std::fprintf(stderr, "%s heads=%d ratio=%d p0=%d T=%d row=%d key=%d: %.9g vs %.9g\n",
                             label, c.heads, c.ratio, c.p0, c.T, t, j, a, r);
                return false;
            }
            max_abs = std::max(max_abs, d);
            diff2 += (double) d * d;
            ref2 += (double) r * r;
        }
    }
    const double nrmse = std::sqrt(diff2 / std::max(ref2, 1e-30));
    if (nrmse > 1e-5) {
        std::fprintf(stderr, "%s normalized RMS %.9g exceeds 1e-5\n", label, nrmse);
        return false;
    }
    std::printf("%s heads=%d ratio=%d p0=%d T=%d max_abs=%.3g nrmse=%.3g\n",
                label, c.heads, c.ratio, c.p0, count, max_abs, nrmse);
    return true;
}

bool selection(const Case& c, Input& in, const std::vector<float>& expected, cudaStream_t stream, bool require_exact = false) {
    constexpr int top = 512, stride = top + 7;
    Device<int> result((size_t) c.T * stride);
    check(cudaMemsetAsync(result.p, 0xff, (size_t) c.T * stride * sizeof(int), stream), "clear selections");
    ds::indexer_batch_select(in.score.p, in.ld, c.ratio, c.p0, c.T, top, result.p, stride, stream);
    check(cudaStreamSynchronize(stream), "select");
    const auto selected = download(result.p, (size_t) c.T * stride);
    for (int t = 0; t < c.T; ++t) {
        const int n = (c.p0 + t + 1) / c.ratio, take = std::min(top, n);
        std::vector<float> sorted(expected.begin() + (size_t) t * in.ld, expected.begin() + (size_t) t * in.ld + n);
        if (take > 0) std::nth_element(sorted.begin(), sorted.begin() + take - 1, sorted.end(), std::greater<float>());
        const float threshold = take ? sorted[take - 1] : 0;
        std::vector<int> exact_order;
        if (scalar_batch_expected(c.heads) || require_exact) {
            exact_order.resize((size_t) n);
            std::iota(exact_order.begin(), exact_order.end(), 0);
            const float* row = expected.data() + (size_t) t * in.ld;
            std::partial_sort(exact_order.begin(), exact_order.begin() + take, exact_order.end(), [&](int a, int b) {
                return row[a] > row[b] || (row[a] == row[b] && a < b);
            });
        }
        std::vector<bool> seen((size_t) n, false);
        for (int i = 0; i < take; ++i) {
            const int j = selected[(size_t) t * stride + i];
            if (j < 0 || j >= n || seen[(size_t) j]) {
                std::fprintf(stderr, "invalid/duplicate selection row=%d slot=%d key=%d visible=%d\n", t, i, j, n);
                return false;
            }
            seen[(size_t) j] = true;
            if (!exact_order.empty() && j != exact_order[(size_t) i]) {
                std::fprintf(stderr, "scalar selection differs at row=%d slot=%d: %d vs %d\n",
                             t, i, j, exact_order[(size_t) i]);
                return false;
            }
            const float score = expected[(size_t) t * in.ld + j];
            // Near ties may reorder after floating-point reductions. Require membership in the reference top
            // set up to twice the per-score tolerance; selecting a poisoned future column always fails above.
            if (score < threshold - 4e-5f * (1.0f + std::fabs(threshold))) {
                std::fprintf(stderr, "selection below reference threshold: %.9g < %.9g\n", score, threshold);
                return false;
            }
        }
        for (int i = take; i < stride; ++i) {
            if (selected[(size_t) t * stride + i] != -1) {
                std::fprintf(stderr, "selection wrote beyond row output at %d,%d\n", t, i);
                return false;
            }
        }
    }
    return true;
}

bool run_case(const Case& c, cudaStream_t stream, bool all_ties = false) {
    Input in(c);
    if(all_ties){std::fill(in.w.begin(),in.w.end(),0.f);upload(in.dw.p,in.w);}
    if (in.visible > 0) {
        reference_scores<<<dim3((unsigned) (in.visible + 127) / 128, (unsigned) c.T), 128, 0, stream>>>(
            in.dq.p, in.dk.p, in.dw.p, c.heads, c.ratio, c.p0, c.T, in.ld, in.reference.p);
        check(cudaGetLastError(), "reference launch");
    }
    ds::indexer_batch_scores(in.dq.p, in.dk.p, in.dw.p, c.heads, c.ratio, c.p0, c.T, in.score.p, in.ld, stream);
    check(cudaStreamSynchronize(stream), "batch scores");
    const auto expected = download(in.reference.p, in.poison.size());
    if (!compare(c, in.ld, download(in.score.p, in.poison.size()), expected, "batch")) return false;
    // Future columns may retain the poison or be explicitly masked by the scalar kernel.
    const auto actual = download(in.score.p, in.poison.size());
    for (int t = 0; t < c.T; ++t)
        for (int j = in.visible; j < in.ld; ++j)
            if (!std::isnan(actual[(size_t) t * in.ld + j]) && actual[(size_t) t * in.ld + j] != -INFINITY) {
                std::fprintf(stderr, "invalid padding write\n"); return false;
            }
    const bool refine = ds::indexer_batch_refinement_enabled(c.heads,c.ratio);
    if(refine && in.visible > 0) {
        Device<float> scratch((size_t)in.visible + 2*c.T);
        Device<int> shortlist((size_t)c.T*512);
        Device<int> list((size_t)c.T*2049);
        const bool selected = ds::indexer_batch_refine(in.dq.p,in.dk.p,in.dw.p,c.ratio,c.p0,c.T,in.score.p,in.ld,
            512,shortlist.p,512,scratch.p,list.p,stream);
        if(selected) {
            Device<int> dense((size_t)c.T*512);
            check(cudaMemsetAsync(dense.p,0xff,(size_t)c.T*512*sizeof(int),stream),"clear dense selections");
            ds::indexer_batch_select(in.score.p,in.ld,c.ratio,c.p0,c.T,512,dense.p,512,stream);
            check(cudaStreamSynchronize(stream),"shortlist selection");
            auto a=download(dense.p,(size_t)c.T*512),b=download(shortlist.p,(size_t)c.T*512);
            for(int t=0;t<c.T;++t)for(int j=0;j<std::min(512,(c.p0+t+1)/c.ratio);++j)
                if(a[t*512+j]!=b[t*512+j]) {
                    std::fprintf(stderr,"compact selection changed global-ID order\n");return false;
                }
        }
        check(cudaStreamSynchronize(stream),"refinement");
        const auto rescored=download(in.score.p,in.poison.size());
        for(int t=0;t<c.T;++t)for(int j=0;j<(c.p0+t+1)/c.ratio;++j) {
            size_t i=(size_t)t*in.ld+j;
            if(rescored[i]!=-INFINITY && rescored[i]!=expected[i]) {
                std::fprintf(stderr,"refined FP32 score differs\n");return false;
            }
        }
    }
    if (!selection(c, in, expected, stream, refine)) return false;
    // Exercise decode after batch eligibility was initialized: 32 heads must not enter the 64-head decode MMA.
    upload(in.score.p, in.poison);
    ds::indexer_scores(in.dq.p, in.dk.p, in.dw.p, c.heads, (c.p0 + 1) / c.ratio, in.score.p, stream);
    check(cudaStreamSynchronize(stream), "decode scores");
    return compare(c, in.ld, download(in.score.p, in.poison.size()), expected, "decode", 1);
}

bool mma_case(const Case& c, bool ties, cudaStream_t stream) {
    Input in(c);
    if (ties) { std::fill(in.w.begin(), in.w.end(), 0.f); upload(in.dw.p, in.w); }
    ds::indexer_batch_scores(in.dq.p,in.dk.p,in.dw.p,32,c.ratio,c.p0,c.T,in.score.p,in.ld,stream,0);
    check(cudaStreamSynchronize(stream), "reference MMA");
    const auto expected = download(in.score.p, in.poison.size());
    Device<int> result(size_t(c.T)*512);
    check(cudaMemsetAsync(result.p, 0xff, size_t(c.T)*512*sizeof(int), stream), "selection guards");
    ds::indexer_batch_select(in.score.p,in.ld,c.ratio,c.p0,c.T,512,result.p,512,stream);
    check(cudaStreamSynchronize(stream), "reference MMA selection");
    const auto expected_ids = download(result.p,size_t(c.T)*512);
    for (int variant : {1}) {
        upload(in.score.p,in.poison);
        ds::indexer_batch_scores(in.dq.p,in.dk.p,in.dw.p,32,c.ratio,c.p0,c.T,in.score.p,in.ld,stream,variant);
        check(cudaStreamSynchronize(stream), "tiled MMA");
        const auto actual=download(in.score.p,in.poison.size());
        check(cudaMemsetAsync(result.p, 0xff, size_t(c.T)*512*sizeof(int), stream), "selection guards");
        ds::indexer_batch_select(in.score.p,in.ld,c.ratio,c.p0,c.T,512,result.p,512,stream);
        check(cudaStreamSynchronize(stream), "tiled MMA selection");
        if (std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)) != 0 ||
            download(result.p,size_t(c.T)*512) != expected_ids) {
            std::fprintf(stderr,"MMA variant %d changed scores/IDs\n",variant);return false;
        }
    }
    std::printf("mma_tiles ratio=%d p0=%d T=%d ties=%d bitwise PASS\n",c.ratio,c.p0,c.T,ties);
    return true;
}

void bench(const Case& c, int repeats, cudaStream_t stream) {
    Input in(c);
    Device<float> scratch((size_t)in.visible + 2*c.T);
    Device<int> shortlist((size_t)c.T*512);
    Device<int> list((size_t)c.T*2049);
    const auto score=[&] {
        ds::indexer_batch_scores(in.dq.p,in.dk.p,in.dw.p,c.heads,c.ratio,c.p0,c.T,in.score.p,in.ld,stream);
        if(ds::indexer_batch_refinement_enabled(c.heads,c.ratio)) {
            bool selected=ds::indexer_batch_refine(in.dq.p,in.dk.p,in.dw.p,c.ratio,c.p0,c.T,in.score.p,in.ld,
                512,shortlist.p,512,scratch.p,list.p,stream);
            if(!selected)ds::indexer_batch_select(in.score.p,in.ld,c.ratio,c.p0,c.T,512,shortlist.p,512,stream);
        }
    };
    for (int i = 0; i < 2; ++i)
        score();
    check(cudaStreamSynchronize(stream), "warmup");
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin), "event"); check(cudaEventCreate(&end), "event");
    std::vector<float> times;
    for (int i = 0; i < repeats; ++i) {
        check(cudaEventRecord(begin, stream), "begin");
        score();
        check(cudaEventRecord(end, stream), "end");
        check(cudaEventSynchronize(end), "wait");
        float ms = 0; check(cudaEventElapsedTime(&ms, begin, end), "time"); times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    std::printf("bench heads=%d ratio=%d p0=%d T=%d repeats=%d ms_min=%.3f ms_median=%.3f ms_max=%.3f\n",
                c.heads, c.ratio, c.p0, c.T, repeats, times.front(), times[times.size() / 2], times.back());
    cudaEventDestroy(begin); cudaEventDestroy(end);
}
// The prompt path's refined index for DS4.1's ratio-1 sources (index mode mma-refine) against the exact kernels: the
// candidate layer (every visible row: the top-k rows in order, and the candidate blocks' mask) and a layer behind
// it (the candidate blocks' rows: its top-k). Bit for bit - a selection is ids, a mask is bits.
//   variant 0: random rows; 1: runs of equal key rows (ties inside and across blocks, and at the cut-offs);
//   2: every other prompt row with all-zero head weights (every score equal: the shortlist overflows)
struct Ratio1 {
    static constexpr int top = 512, bs = 8, blocks = 2048, cand_min = blocks * bs, cap = 8192;
    Case c;
    Input in;
    int bld, sel_ld;
    Device<int> sel_exact, sel_refined, bsel, list, ids;
    Device<float> bscore, scratch;
    Ratio1(int p0, int T, int variant)
        : c{32, 1, p0, T}, in(c), bld((in.ld + bs - 1) / bs),
          sel_ld(top + (in.visible / bs + 2 + 31) / 32 + 4), sel_exact((size_t) T * sel_ld),
          sel_refined((size_t) T * sel_ld), bsel((size_t) T * blocks), list((size_t) T * (cap + 1)),
          ids((size_t) T * 2048), bscore((size_t) T * bld), scratch((size_t) in.visible + 3 * (size_t) T + 16) {
        if (variant == 1) {
            for (int j = 1; j < in.visible; ++j)
                if (j % 3 != 0) std::copy_n(in.k.begin() + (size_t) (j - 1) * 128, 128, in.k.begin() + (size_t) j * 128);
            upload(in.dk.p, in.k);
        } else if (variant == 2) {
            for (int t = 0; t < T; t += 2) std::fill_n(in.w.begin() + (size_t) t * 32, 32, 0.0f);
            upload(in.dw.p, in.w);
        }
    }
    bool poison = true;   // (a benchmark leaves the scores as they are: the upload is 4 bytes a row and key)
    void clear(Device<int>& sel, cudaStream_t stream) {
        check(cudaMemsetAsync(sel.p, 0, (size_t) c.T * sel_ld * sizeof(int), stream), "clear selections");
        if (poison) upload(in.score.p, in.poison);
    }
    // the candidate layer; refined: the tensor-core scores and the exact rows that decide
    void candidate_layer(bool refined, Device<int>& sel, cudaStream_t stream) {
        clear(sel, stream);
        if (refined)
            ds::indexer_batch_refined_candidates(in.dq.p, in.dk.p, in.dw.p, 1, c.p0, c.T, in.score.p, in.ld, top, cand_min,
                                                 bs, blocks, bscore.p, bld, sel.p, sel_ld, scratch.p, list.p, stream, cap);
        else
            ds::indexer_batch_scores(in.dq.p, in.dk.p, in.dw.p, 32, 1, c.p0, c.T, in.score.p, in.ld, stream);
        d41::candidates_batch(in.score.p, in.ld, 1, c.p0, c.T, cand_min, bs, blocks, bscore.p, bld, bsel.p, sel.p, sel_ld,
                              top, stream, true);
        ds::indexer_batch_select(in.score.p, in.ld, 1, c.p0, c.T, top, sel.p, sel_ld, stream);
    }
    // a layer behind it, reading sel's mask (every row must see more than cand_min rows)
    void masked_layer(bool refined, Device<int>& sel, cudaStream_t stream) {
        if (poison) upload(in.score.p, in.poison);
        const unsigned char* keep = (const unsigned char*) (sel.p + top);
        if (refined) {
            ds::indexer_masked_batch_approx(in.dq.p, in.dk.p, in.dw.p, 1, c.p0, c.T, in.score.p, in.ld, keep,
                                            (size_t) sel_ld * sizeof(int), true, ids.p, stream);
            ds::indexer_batch_refine(in.dq.p, in.dk.p, in.dw.p, 1, c.p0, c.T, in.score.p, in.ld, top, sel.p, sel_ld,
                                     scratch.p, list.p, stream, cap, ids.p);
        } else {
            ds::indexer_masked_batch_scores(in.dq.p, in.dk.p, in.dw.p, 1, c.p0, c.T, in.score.p, in.ld, keep,
                                            (size_t) sel_ld * sizeof(int), true, ids.p, stream);
        }
        ds::indexer_batch_select(in.score.p, in.ld, 1, c.p0, c.T, top, sel.p, sel_ld, stream);
    }
    double listed(cudaStream_t stream) {   // the shortlists' mean length (the last refinement's)
        check(cudaStreamSynchronize(stream), "refinement");
        const auto l = download(list.p, (size_t) c.T * (cap + 1));
        double sum = 0;
        for (int t = 0; t < c.T; ++t) sum += l[(size_t) t * (cap + 1)];
        return sum / c.T;
    }
};
bool ratio1_same(const Ratio1& r, const std::vector<int>& a, const std::vector<int>& b, const char* what, int variant) {
    for (int t = 0; t < r.c.T; ++t) {
        const int n = r.c.p0 + t + 1, k = std::min(Ratio1::top, n);
        for (int i = 0; i < r.sel_ld; ++i) {
            if (i >= k && i < Ratio1::top) continue;   // (a row that sees fewer rows than the top-k: unwritten ids)
            if (a[(size_t) t * r.sel_ld + i] != b[(size_t) t * r.sel_ld + i]) {
                std::fprintf(stderr, "ratio-1 refinement %s p0=%d T=%d variant=%d: row %d differs at %s %d (%d vs %d)\n", what,
                             r.c.p0, r.c.T, variant, t, i < Ratio1::top ? "top-k entry" : "mask word",
                             i < Ratio1::top ? i : i - Ratio1::top, a[(size_t) t * r.sel_ld + i], b[(size_t) t * r.sel_ld + i]);
                return false;
            }
        }
    }
    return true;
}
bool ratio1_case(int p0, int T, int variant, cudaStream_t stream) {
    Ratio1 r(p0, T, variant);
    r.candidate_layer(false, r.sel_exact, stream);
    check(cudaStreamSynchronize(stream), "exact candidate layer");
    const auto exact = download(r.sel_exact.p, (size_t) T * r.sel_ld);
    r.candidate_layer(true, r.sel_refined, stream);
    const double listed = r.listed(stream);
    const auto refined = download(r.sel_refined.p, (size_t) T * r.sel_ld);
    if (!ratio1_same(r, exact, refined, "candidate layer", variant)) return false;
    double listed_masked = -1;
    if (p0 + 1 > Ratio1::cand_min) {
        r.masked_layer(false, r.sel_exact, stream);
        check(cudaStreamSynchronize(stream), "exact masked layer");
        const auto exact_masked = download(r.sel_exact.p, (size_t) T * r.sel_ld);
        r.masked_layer(true, r.sel_refined, stream);
        listed_masked = r.listed(stream);
        const auto refined_masked = download(r.sel_refined.p, (size_t) T * r.sel_ld);
        if (!ratio1_same(r, exact_masked, refined_masked, "masked layer", variant)) return false;
    }
    std::printf("ratio1 p0=%d T=%d variant=%d: selections and masks identical; rows listed %.0f of %d (candidate layer), "
                "%.0f of %d (masked)\n", p0, T, variant, listed, p0 + T, listed_masked, Ratio1::cand_min);
    return true;
}
void ratio1_bench(int p0, int T, int repeats, cudaStream_t stream) {
    Ratio1 r(p0, T, 0);
    r.candidate_layer(false, r.sel_exact, stream);   // (the mask the masked layer reads)
    r.poison = false;
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin), "event"); check(cudaEventCreate(&end), "event");
    const auto time = [&](const std::function<void()>& run) {
        std::vector<float> times;
        for (int i = 0; i < repeats + 1; ++i) {
            check(cudaStreamSynchronize(stream), "idle");
            check(cudaEventRecord(begin, stream), "begin");
            run();
            check(cudaEventRecord(end, stream), "end");
            check(cudaEventSynchronize(end), "wait");
            float ms = 0; check(cudaEventElapsedTime(&ms, begin, end), "time");
            if (i) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };
    const float cr = time([&] { r.candidate_layer(true, r.sel_refined, stream); });
    const float ce = time([&] { r.candidate_layer(false, r.sel_exact, stream); });
    const float me = time([&] { r.masked_layer(false, r.sel_exact, stream); });
    const float mr = time([&] { r.masked_layer(true, r.sel_exact, stream); });
    std::printf("ratio1 bench p0=%d T=%d: candidate layer exact %.2f ms, refined %.2f ms; masked layer exact %.2f ms, "
                "refined %.2f ms (medians of %d; %.3f -> %.3f and %.3f -> %.3f ms a row)\n", p0, T, ce, cr, me, mr,
                repeats, ce / T, cr / T, me / T, mr / T);
    cudaEventDestroy(begin); cudaEventDestroy(end);
}
// The same comparison on the model's own activations: index_replay captures (MANTIC_DS41_INDEX_CAPTURE=<directory>,
// _ROWS up to 32) of the candidate layer and of layers behind it, all at the same rows of one prompt. A capture is
// the rows' index queries and head weights and every visible key of the layer - what the kernels read.
struct Capture {
    int layer = 0, p0 = 0, T = 0, visible = 0;
    std::vector<float> q, w;
    std::vector<uint16_t> k;
};
bool read_capture(const char* path, Capture& c) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "ratio-1 capture %s: cannot open\n", path); return false; }
    char magic[8];
    uint32_t h[8];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::fread(h, 4, 8, f) == 8 && std::memcmp(magic, "DS41IDX1", 8) == 0;
    // (heads, key width, ratio, position, rows, visible keys, layer, 0)
    ok = ok && h[0] == 32 && h[1] == 128 && h[2] == 1 && h[4] >= 1 && h[4] <= 32 && h[3] <= 1048576 - h[4] &&
         h[5] == h[3] + h[4];
    if (ok) {
        c.layer = (int) h[6]; c.p0 = (int) h[3]; c.T = (int) h[4]; c.visible = (int) h[5];
        c.q.resize((size_t) c.T * 32 * 128); c.w.resize((size_t) c.T * 32); c.k.resize((size_t) c.visible * 128);
        ok = std::fread(c.q.data(), 4, c.q.size(), f) == c.q.size() && std::fread(c.k.data(), 2, c.k.size(), f) == c.k.size() &&
             std::fread(c.w.data(), 4, c.w.size(), f) == c.w.size();
    }
    std::fclose(f);
    if (!ok) std::fprintf(stderr, "ratio-1 capture %s: not a ratio-1 capture of 32 heads\n", path);
    return ok;
}
bool ratio1_captures(const std::vector<const char*>& paths, cudaStream_t stream) {
    std::unique_ptr<Ratio1> r;
    const auto load = [&](const Capture& c) {
        r->in.q = c.q; r->in.w = c.w; r->in.k = c.k;
        upload(r->in.dq.p, r->in.q); upload(r->in.dw.p, r->in.w); upload(r->in.dk.p, r->in.k);
    };
    for (size_t i = 0; i < paths.size(); ++i) {
        Capture c;
        if (!read_capture(paths[i], c)) return false;
        if (c.p0 + 1 <= Ratio1::cand_min) {
            std::fprintf(stderr, "ratio-1 capture %s: its rows see no candidate blocks (position %d)\n", paths[i], c.p0);
            return false;
        }
        // The first capture is the candidate layer's. One behind it at the same rows reads that layer's mask, as in
        // the model; one at other rows (the layers' groups need not start together) is first scored as a candidate
        // source itself, which gives it a mask of its own.
        const bool own = !r || c.p0 != r->c.p0 || c.T != r->c.T;
        if (own) {
            r = std::make_unique<Ratio1>(c.p0, c.T, 0);
            load(c);
            r->candidate_layer(false, r->sel_exact, stream);
            check(cudaStreamSynchronize(stream), "exact candidate layer");
            const auto exact = download(r->sel_exact.p, (size_t) c.T * r->sel_ld);
            r->candidate_layer(true, r->sel_refined, stream);
            const double listed = r->listed(stream);
            const auto refined = download(r->sel_refined.p, (size_t) c.T * r->sel_ld);
            if (!ratio1_same(*r, exact, refined, "candidate layer (capture)", 0)) return false;
            std::printf("ratio1 capture layer %d p0=%d T=%d as the candidate source: selections and masks identical; "
                        "rows listed %.0f of %d\n", c.layer, c.p0, c.T, listed, c.visible);
            if (i == 0) continue;
        } else load(c);
        r->masked_layer(false, r->sel_exact, stream);
        check(cudaStreamSynchronize(stream), "exact masked layer");
        const auto exact_masked = download(r->sel_exact.p, (size_t) c.T * r->sel_ld);
        r->masked_layer(true, r->sel_refined, stream);
        const double listed_masked = r->listed(stream);
        const auto refined_masked = download(r->sel_refined.p, (size_t) c.T * r->sel_ld);
        if (!ratio1_same(*r, exact_masked, refined_masked, "masked layer (capture)", 0)) return false;
        std::printf("ratio1 capture layer %d p0=%d T=%d behind %s mask: selections identical; rows listed %.0f of %d\n",
                    c.layer, c.p0, c.T, own ? "its own" : "the candidate layer's", listed_masked, Ratio1::cand_min);
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    bool benchmark = false, mma_tiles = false, quick = false, ratio1 = false;
    std::vector<const char*> captures;
    Case bc{32, 1, 130944, 128};
    int repeats = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--scalar") {
#ifdef _WIN32
            _putenv_s("MANTIC_DS4_IDX", "1");
#else
            setenv("MANTIC_DS4_IDX", "1", 1);
#endif
        } else if (arg == "--bench") benchmark = true;
        else if (arg == "--mma-tiles") mma_tiles = true;
        else if (arg == "--ratio1-refine") ratio1 = true;
        else if (arg == "--ratio1-captures") {   // (the rest of the line: the candidate layer's capture, then others)
            ratio1 = true;
            while (++i < argc) captures.push_back(argv[i]);
            if (captures.empty()) return 2;
        }
        else if (arg == "--quick") quick = true;
        else if (i + 1 < argc && (arg == "--heads" || arg == "--ratio" || arg == "--position" ||
                                  arg == "--tokens" || arg == "--repeats")) {
            const int n = std::atoi(argv[++i]);
            if (arg == "--heads") bc.heads = n;
            else if (arg == "--ratio") bc.ratio = n;
            else if (arg == "--position") bc.p0 = n;
            else if (arg == "--tokens") bc.T = n;
            else repeats = n;
        } else {
            std::fprintf(stderr, "usage: ds41_indexer_test [--scalar] [--mma-tiles] [--ratio1-refine] [--quick] [--bench [--heads 32|64] [--ratio 1|2] "
                                 "[--position N] [--tokens N] [--repeats N]] [--ratio1-captures CANDIDATE.bin [BEHIND.bin ...]]\n");
            return 2;
        }
    }
    if ((bc.heads != 32 && bc.heads != 64) || (bc.ratio != 1 && bc.ratio != 2) || bc.T < 1 || bc.T > 2048 ||
        bc.p0 < 0 || bc.p0 > 1048576 - bc.T || repeats < 1 || repeats > 100) return 2;
    if (mma_tiles || ratio1) {
        // Never let an unset mode turn a geometry parity check into repeated
        // scalar calls. This test explicitly exercises the ordered MMA path.
#ifdef _WIN32
        _putenv_s("MANTIC_DS41_INDEX_MODE", "mma-refine");
        _putenv_s("MANTIC_DS4_IDX", "0");
#else
        setenv("MANTIC_DS41_INDEX_MODE", "mma-refine", 1);
        setenv("MANTIC_DS4_IDX", "0", 1);
#endif
    }
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "SKIP: no CUDA device\n"); return 77;
    }
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0), "properties");
    const char* mode = std::getenv("MANTIC_DS4_IDX");
    const char* opt = std::getenv("MANTIC_DS4_IDX32_MMA");
    std::printf("device=%s sm=%d%d scorer=%s mma32_opt_in=%d\n", props.name, props.major, props.minor,
                mode && std::atoi(mode) == 1 ? "forced SIMT" : "automatic",
                opt && std::atoi(opt) == 1);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    if (ratio1) {
        if (!ds::indexer_batch_refine_ratio1_enabled(32)) {
            std::fprintf(stderr, "SKIP: no tensor-core refinement for ratio-1 sources on this device\n"); return 77;
        }
        if (!captures.empty()) {
            if (!ratio1_captures(captures, stream)) return 1;
            std::printf("PASS: ratio-1 refinement selects the exact kernels' rows and candidate blocks on the captures\n");
        } else if (benchmark) ratio1_bench(bc.p0, bc.T, repeats, stream);
        else {
            // (rows that see cand_min rows or fewer have no blocks; a group may straddle that; long contexts)
            for (const auto& p : std::vector<std::pair<int, int>>{{16376, 12}, {16392, 40}, {40001, 37}, {131073, 9}})
                for (int variant : {0, 1, 2})
                    if (!(quick && p.first > 50000) && !ratio1_case(p.first, p.second, variant, stream)) return 1;
            std::printf("PASS: ratio-1 refinement selects the exact kernels' rows and candidate blocks\n");
        }
    } else if (mma_tiles) {
        const std::vector<int> positions = quick ? std::vector<int>{1023,32769} :
                                                   std::vector<int>{1,1023,32769,131073,523765};
        for (int ratio : {1,2}) for (int p : positions) for (int rows : {3,33}) for (bool ties : {false,true})
            if (!mma_case({32,ratio,p,rows},ties,stream)) return 1;
    } else if (benchmark) bench(bc, repeats, stream);
    else {
        for (int heads : {32, 64}) {
            for (int ratio : {1, 2}) {
                for (const auto& p : std::vector<std::pair<int, int>>{{0, 3}, {1, 33}, {510 * ratio + 1, 35},
                         {16384 * ratio - 1, 3}, {131071, 3}, {262141, 3}, {524285, 3}, {1048573, 3}}) {
                    if (!run_case({heads, ratio, p.first, p.second}, stream)) return 1;
                }
            }
        }
        if (!run_case({16, 2, 1019, 5}, stream)) return 1;   // unsupported head count keeps the generic path
        if (!run_case({32, 2, 16384, 3}, stream, true)) return 1; // exact ties and shortlist overflow
        std::printf("PASS: index scores, selection, causal bounds, and decode dispatch\n");
    }
    check(cudaStreamDestroy(stream), "destroy stream");
    return 0;
}
