// The token path's index sources without a pass over every visible row (MANTIC_DS41_DECODE_INDEX) against the path
// they replace: the selected rows and their order must match bit for bit - random keys, tied scores across the
// cut-off, a partly visible last block.  Prints what each piece costs at 64K .. 256K rows (--bench: only that).
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/attention.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds = mantic::kernels::dsv4;
namespace d41 = mantic::kernels::dsv41;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool v, const std::string& msg) { if (!v) throw std::runtime_error(msg); }
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    void put(const std::vector<T>& x) { ck(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> x(n);
        ck(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};
constexpr int kHeads = 32, kDim = 128, kTop = 512, kBlocks = 2048, kBs = 8;
std::mt19937 rng(20261112);
float unit() { return (int(rng() % 2001) - 1000) * .001f; }
std::vector<float> floats(size_t n) {
    std::vector<float> x(n);
    for (auto& v : x) v = unit();
    return x;
}
std::vector<uint16_t> halves(size_t n) {
    std::vector<uint16_t> x(n);
    for (auto& v : x) {
        const __half h = __float2half(unit());
        std::memcpy(&v, &h, 2);
    }
    return x;
}
// Ties across the cut-off: the keys of rows ranked around the top-k's end (by `score`, the masked scores of the
// query they will be selected by) copied over `per` other rows each - equal keys, equal scores
void tie_rows(std::vector<uint16_t>& k, const std::vector<float>& score, int n, int groups, int per,
              int first_rank = kTop - 60) {
    std::vector<int> order((size_t) n);
    for (int i = 0; i < n; ++i) order[(size_t) i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
    for (int gi = 0; gi < groups; ++gi) {
        const int src = order[(size_t) std::min(n - 1, std::max(0, first_rank - 97 * gi))];
        for (int i = 0; i < per; ++i) {
            const int dst = int(rng() % (unsigned) n);
            if (dst != src) std::memcpy(&k[(size_t) dst * kDim], &k[(size_t) src * kDim], kDim * 2);
        }
    }
}
template<class F> double time_us(F&& f, int reps = 60) {
    f();
    ck(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    ck(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

struct Case {
    int n;          // visible rows of the ratio-1 sources (the candidate layer and the ones above it)
    int ties;       // groups of copied keys
    int per;        // rows a group
};

// One position: the candidate layer (query 0 over K0) writes the blocks; a layer above it (query 1 over K1) selects
// through the full-row path (scores, mask, select), the compact scoring path (window scores over the blocks, select
// over the row) and the compact select.
void above_candidate(const Case& c, bool bench) {
    const int n = c.n, B = (n + kBs - 1) / kBs;
    require(n > kBlocks * kBs, "the case needs more rows than the candidate blocks hold");
    Buffer<float> q0((size_t) kHeads * kDim), w0(kHeads), q1((size_t) kHeads * kDim), w1(kHeads);
    Buffer<uint16_t> k0((size_t) n * kDim), k1((size_t) n * kDim);
    Buffer<float> score((size_t) n + 8), bscore((size_t) B + 2), cscore((size_t) kBlocks * kBs);
    Buffer<int> bsel(kBlocks), bsorted(kBlocks), bset(kBlocks), sel_full(kTop), sel_window(kTop), sel_compact(kTop);
    Buffer<int> sel_refined(kTop);
    Buffer<float> cgmax(kBlocks), crefined((size_t) kBlocks * kBs);
    constexpr int kCap = 4096;
    const size_t work_bytes = ds::indexer_refined_work_bytes(kCap);
    Buffer<unsigned char> work(work_bytes);
    ck(cudaMemset(work.p, 0, work_bytes));
    Buffer<unsigned char> keep((size_t) B + 2), keep_set((size_t) B + 2);
    ck(cudaMemset(keep_set.p, 0xff, (size_t) B + 2));   // (candidates_set must write every block's byte)
    q0.put(floats((size_t) kHeads * kDim));
    w0.put(floats(kHeads));
    q1.put(floats((size_t) kHeads * kDim));
    w1.put(floats(kHeads));
    auto h0 = halves((size_t) n * kDim), h1 = halves((size_t) n * kDim);
    k0.put(h0);
    k1.put(h1);
    // the candidate layer
    ds::indexer_scores(q0.p, k0.p, w0.p, kHeads, n, score.p, nullptr);
    d41::candidates(score.p, n, kBs, kBlocks, bscore.p, bsel.p, keep.p, nullptr, false);
    ds::indexer_blocks_sorted(keep.p, false, n, bsorted.p, nullptr);
    d41::candidates_set(score.p, n, kBs, kBlocks, bscore.p, keep_set.p, bset.p, nullptr);
    ck(cudaDeviceSynchronize());
    {
        auto a = bsel.get(kBlocks), b = bsorted.get(kBlocks);
        std::sort(a.begin(), a.end());
        require(a == b, "the sorted blocks are not the selected blocks");
        require(bset.get(kBlocks) == b, "candidates_set's blocks are not candidates' blocks");
        require(keep_set.get((size_t) B) == keep.get((size_t) B), "candidates_set's mask is not candidates' mask");
        require(std::adjacent_find(b.begin(), b.end(), std::greater_equal<int>()) == b.end(), "the blocks do not ascend");
        require(b.back() == (n - 1) / kBs, "the newest row's block is not kept");
    }
    if (c.ties) {   // (ties among the rows this position's blocks keep, where the layer above cuts its top-k)
        ds::indexer_scores(q1.p, k1.p, w1.p, kHeads, n, score.p, nullptr);
        d41::candidate_mask(score.p, n, kBs, keep.p, nullptr, false);
        ck(cudaDeviceSynchronize());
        tie_rows(h1, score.get((size_t) n), n, c.ties, c.per);
        k1.put(h1);
    }
    // a layer above: the three paths
    ds::indexer_scores(q1.p, k1.p, w1.p, kHeads, n, score.p, nullptr);
    d41::candidate_mask(score.p, n, kBs, keep.p, nullptr, false);
    ds::indexer_select(score.p, n, kTop, sel_full.p, nullptr);
    ck(cudaDeviceSynchronize());
    const auto full = sel_full.get(kTop);
    const auto masked = score.get((size_t) n);
    ds::indexer_window_scores(q1.p, k1.p, w1.p, kHeads, 1, n - 1, 1, score.p, n, bsel.p, kBlocks, nullptr);
    ds::indexer_select(score.p, n, kTop, sel_window.p, nullptr);
    ck(cudaDeviceSynchronize());
    require(sel_window.get(kTop) == full, "the window-scored selection differs from the full row's");
    ds::indexer_compact_select(q1.p, k1.p, w1.p, kHeads, n, bsorted.p, cscore.p, kTop, sel_compact.p, nullptr);
    ck(cudaDeviceSynchronize());
    const auto compact = sel_compact.get(kTop);
    if (compact != full) {
        int at = 0;
        while (at < kTop && compact[(size_t) at] == full[(size_t) at]) ++at;
        throw std::runtime_error("compact select differs at rank " + std::to_string(at) + " of n=" + std::to_string(n) +
                                 ": row " + std::to_string(compact[(size_t) at]) + " vs " + std::to_string(full[(size_t) at]));
    }
    {   // the compact scores are the rows' own (bitwise), -inf past the visible rows
        const auto cs = cscore.get((size_t) kBlocks * kBs);
        const auto blocks = bsorted.get(kBlocks);
        for (int i = 0; i < kBlocks * kBs; ++i) {
            const int j = blocks[(size_t) i / kBs] * kBs + i % kBs;
            const float want = j < n ? masked[(size_t) j] : -INFINITY;
            require(std::memcmp(&want, &cs[(size_t) i], 4) == 0, "a compact score differs from its row's");
        }
    }
    // the candidate rows on tensor cores, refined: the same rows again - with a usable shortlist, and with one too
    // small for it (every candidate row scored exactly)
    if (ds::indexer_refined_available(kHeads)) {
        for (const int cap : {kCap, 64}) {
            ck(cudaMemset(work.p, 0, work_bytes));
            ck(cudaMemset(sel_refined.p, 0xff, kTop * sizeof(int)));
            ds::indexer_compact_refined_select(q1.p, k1.p, w1.p, n, bsorted.p, crefined.p, cgmax.p, kTop, sel_refined.p,
                                               work.p, cap, nullptr);
            ck(cudaDeviceSynchronize());
            const auto got = sel_refined.get(kTop);
            if (got != full) {
                int at = 0;
                while (at < kTop && got[(size_t) at] == full[(size_t) at]) ++at;
                throw std::runtime_error("compact refined select (cap " + std::to_string(cap) + ") differs at rank " +
                                         std::to_string(at) + " of n=" + std::to_string(n) + ": row " +
                                         std::to_string(got[(size_t) at]) + " vs " + std::to_string(full[(size_t) at]));
            }
            unsigned long long stat[3];
            ds::indexer_refined_stats(work.p, stat);
            require(stat[0] == 1 && (stat[2] != 0) == ((int) stat[1] > cap), "the compact refined call's counters are off");
        }
    }
    // how many of the selected rows tie with another row's score (the case is only a tie test if some do)
    int tied = 0;
    for (int i = 1; i < kTop; ++i) tied += masked[(size_t) full[(size_t) i]] == masked[(size_t) full[(size_t) i - 1]];
    std::printf("ok above-candidate n=%d ties=%d (%d equal neighbours among the selected)\n", n, c.ties, tied);
    if (!bench) return;
    const double t_score = time_us([&] { ds::indexer_scores(q1.p, k1.p, w1.p, kHeads, n, score.p, nullptr); });
    const double t_cand = time_us([&] {
        d41::candidates(score.p, n, kBs, kBlocks, bscore.p, bsel.p, keep.p, nullptr, false);
    });
    const double t_mask = time_us([&] { d41::candidate_mask(score.p, n, kBs, keep.p, nullptr, false); });
    const double t_select = time_us([&] { ds::indexer_select(score.p, n, kTop, sel_full.p, nullptr); });
    const double t_window = time_us([&] {
        ds::indexer_window_scores(q1.p, k1.p, w1.p, kHeads, 1, n - 1, 1, score.p, n, bsel.p, kBlocks, nullptr);
    });
    const double t_sorted = time_us([&] { ds::indexer_blocks_sorted(keep.p, false, n, bsorted.p, nullptr); });
    const double t_set = time_us([&] {
        d41::candidates_set(score.p, n, kBs, kBlocks, bscore.p, keep_set.p, bset.p, nullptr);
    });
    const double t_compact = time_us([&] {
        ds::indexer_compact_select(q1.p, k1.p, w1.p, kHeads, n, bsorted.p, cscore.p, kTop, sel_compact.p, nullptr);
    });
    std::printf("  us a call at n=%d: scores %.1f | candidates %.1f | mask %.1f | select %.1f | window scores %.1f | "
                "blocks sorted %.1f | candidates as a set %.1f | compact select %.1f\n",
                n, t_score, t_cand, t_mask, t_select, t_window, t_sorted, t_set, t_compact);
    const double t_refined = !ds::indexer_refined_available(kHeads) ? 0.0 : time_us([&] {
        ds::indexer_compact_refined_select(q1.p, k1.p, w1.p, n, bsorted.p, crefined.p, cgmax.p, kTop, sel_refined.p,
                                           work.p, kCap, nullptr);
    });
    std::printf("  a layer above the candidate layer: %.1f (scores + mask + select) -> %.1f (window + select) -> %.1f "
                "(compact select) -> %.1f (compact, refined)\n", t_score + t_mask + t_select, t_window + t_select,
                t_compact, t_refined);
}

// A source that scans every visible row (a ratio-2 source: blocks = 0; the candidate layer: blocks = 2,048): the
// refined scores against indexer_scores' through the same selects - the top-k and its order, the candidate blocks
// and their order, the mask - and the approximate scores' error against the guard that the shortlist trusts.
struct Scan {
    int n, blocks, ties, per, cap;
    bool big_q = false;   // a q past FP16's range: the call must fall back to exact scores
    int tie_rank = kTop - 60;   // the best-ranked tie group's source row (kTop - 60: the group crosses the cut)
};
double scan_source(const Scan& c, bool bench) {
    const int n = c.n, B = (n + kBs - 1) / kBs;
    Buffer<float> q((size_t) kHeads * kDim), w(kHeads);
    Buffer<uint16_t> k((size_t) n * kDim);
    Buffer<float> exact((size_t) n + 8), refined((size_t) n + 8), approx((size_t) n + 8), gmax((size_t) B + 2),
        bscore((size_t) B + 2);
    Buffer<int> sel_a(kTop), sel_b(kTop), sel_c(kTop), bsel_a(kBlocks), bsel_b(kBlocks), bset(kBlocks);
    Buffer<unsigned char> keep_a((size_t) B + 2), keep_b((size_t) B + 2), keep_c((size_t) B + 2);
    const size_t work_bytes = ds::indexer_refined_work_bytes(c.cap);
    Buffer<unsigned char> work(work_bytes);
    ck(cudaMemset(work.p, 0, work_bytes));
    auto hq = floats((size_t) kHeads * kDim);
    if (c.big_q) hq[777] = 7.0e4f;
    q.put(hq);
    w.put(floats(kHeads));
    auto hk = halves((size_t) n * kDim);
    k.put(hk);
    if (c.ties) {
        // ties across the top-k's cut and (with blocks) across the candidate blocks' cut: keys of rows ranked around
        // each cut copied over other rows
        ds::indexer_scores(q.p, k.p, w.p, kHeads, n, exact.p, nullptr);
        ck(cudaDeviceSynchronize());
        const auto sc = exact.get((size_t) n);
        tie_rows(hk, sc, n, c.ties, c.per, c.tie_rank);
        if (c.blocks) {
            std::vector<float> bm((size_t) B, -INFINITY);
            for (int j = 0; j < n; ++j) bm[(size_t) j / kBs] = std::max(bm[(size_t) j / kBs], sc[(size_t) j]);
            std::vector<int> order((size_t) B);
            for (int i = 0; i < B; ++i) order[(size_t) i] = i;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bm[(size_t) a] > bm[(size_t) b]; });
            for (int gi = 0; gi < c.ties; ++gi) {
                const int blk = order[(size_t) std::min(B - 1, c.blocks - 30 - 55 * gi)];
                int src = blk * kBs;   // the block's best row
                for (int j = blk * kBs; j < std::min(n, (blk + 1) * kBs); ++j)
                    if (sc[(size_t) j] > sc[(size_t) src]) src = j;
                for (int i = 0; i < c.per; ++i) {
                    const int dst = int(rng() % (unsigned) n);
                    if (dst != src) std::memcpy(&hk[(size_t) dst * kDim], &hk[(size_t) src * kDim], kDim * 2);
                }
            }
        }
        k.put(hk);
    }
    // the scalar path
    ds::indexer_scores(q.p, k.p, w.p, kHeads, n, exact.p, nullptr);
    if (c.blocks) d41::candidates(exact.p, n, kBs, c.blocks, bscore.p, bsel_a.p, keep_a.p, nullptr, false);
    ds::indexer_select(exact.p, n, kTop, sel_a.p, nullptr);
    ck(cudaDeviceSynchronize());
    const auto ex = exact.get((size_t) n);
    // the guard: the tensor-core scores' distance from the scalar ones, in guards
    float plan[4] = {0, 0, 0, 0};
    ds::indexer_refined_probe(q.p, k.p, w.p, n, kTop, c.blocks, approx.p, gmax.p, work.p, plan, nullptr);
    double worst = 0.0;
    if (plan[3] == 0.0f) {
        const auto ap = approx.get((size_t) n);
        const double guard = plan[2] / 2.0;
        require(guard > 0.0 && std::isfinite(guard), "the guard is not a positive number");
        for (int j = 0; j < n; ++j) worst = std::max(worst, std::fabs((double) ap[(size_t) j] - (double) ex[(size_t) j]) / guard);
        require(worst < 1.0, "a tensor-core score left the guard: " + std::to_string(worst) + " guards at n=" + std::to_string(n));
        const auto gm = gmax.get((size_t) B);
        for (int b = 0; b < B; ++b) {
            float m = -INFINITY;
            for (int j = b * kBs; j < std::min(n, (b + 1) * kBs); ++j) m = std::max(m, ap[(size_t) j]);
            require(std::memcmp(&m, &gm[(size_t) b], 4) == 0, "a group's maximum is not its rows' maximum");
        }
    }
    require((plan[3] != 0.0f) == c.big_q, "the plan's exact flag is not what the case asks for");
    // the refined path through the same selects
    ck(cudaMemset(work.p, 0, work_bytes));
    ds::indexer_refined_scores(q.p, k.p, w.p, n, kTop, c.blocks, refined.p, gmax.p, work.p, c.cap, nullptr);
    if (c.blocks) {
        d41::candidates(refined.p, n, kBs, c.blocks, bscore.p, bsel_b.p, keep_b.p, nullptr, false);
        d41::candidates_set(refined.p, n, kBs, c.blocks, bscore.p, keep_c.p, bset.p, nullptr);
    }
    ds::indexer_select(refined.p, n, kTop, sel_b.p, nullptr);
    ds::indexer_refined_select(refined.p, n, kTop, sel_c.p, work.p, c.cap, nullptr);   // (the shortlist's own top-k)
    ck(cudaDeviceSynchronize());
    unsigned long long stat[3];
    ds::indexer_refined_stats(work.p, stat);
    require(stat[0] == 1, "the call was not counted");
    const bool every = stat[2] != 0;
    require(every == (c.big_q || (int) stat[1] > c.cap), "the call's fallback is not what its list and plan ask for");
    const auto rf = refined.get((size_t) n);
    int listed = 0;
    for (int j = 0; j < n; ++j) {
        if (std::isinf(rf[(size_t) j]) && rf[(size_t) j] < 0) {
            require(!every, "a row was left unscored by a call that scores every row");
            continue;
        }
        ++listed;
        require(std::memcmp(&rf[(size_t) j], &ex[(size_t) j], 4) == 0,
                "a refined score is not the scalar kernel's: row " + std::to_string(j) + " of n=" + std::to_string(n));
    }
    require(every ? listed == n : listed == (int) stat[1], "the rows scored are not the rows listed");
    require(sel_b.get(kTop) == sel_a.get(kTop), "the refined top-k differs from the scalar path's (n=" + std::to_string(n) + ")");
    require(sel_c.get(kTop) == sel_a.get(kTop), "the shortlist's top-k differs from the scalar path's (n=" + std::to_string(n) + ")");
    if (c.blocks) {
        auto ranked = bsel_a.get((size_t) c.blocks);
        require(bsel_b.get((size_t) c.blocks) == ranked, "the refined candidate blocks differ");
        require(keep_b.get((size_t) B) == keep_a.get((size_t) B), "the refined candidate mask differs");
        std::sort(ranked.begin(), ranked.end());
        require(bset.get((size_t) c.blocks) == ranked, "the refined candidate set's blocks differ");
        require(keep_c.get((size_t) B) == keep_a.get((size_t) B), "the refined candidate set's mask differs");
    }
    std::printf("ok scan n=%d blocks=%d ties=%d cap=%d%s: %llu rows listed%s, worst error %.2e guards\n", n, c.blocks,
                c.ties, c.cap, c.big_q ? " (q past FP16)" : "", stat[1], every ? " -> every row scored" : "", worst);
    if (!bench) return worst;
    const double t_scalar = time_us([&] { ds::indexer_scores(q.p, k.p, w.p, kHeads, n, exact.p, nullptr); });
    const double t_refined = time_us([&] {
        ds::indexer_refined_scores(q.p, k.p, w.p, n, kTop, c.blocks, refined.p, gmax.p, work.p, c.cap, nullptr);
    });
    const double t_sel = time_us([&] { ds::indexer_select(refined.p, n, kTop, sel_b.p, nullptr); });
    const double t_both = time_us([&] {
        ds::indexer_refined_scores(q.p, k.p, w.p, n, kTop, c.blocks, refined.p, gmax.p, work.p, c.cap, nullptr);
        ds::indexer_refined_select(refined.p, n, kTop, sel_c.p, work.p, c.cap, nullptr);
    });
    const double t_probe = time_us([&] {   // (the approximate scores and the plan; its sync is part of the number)
        ds::indexer_refined_probe(q.p, k.p, w.p, n, kTop, c.blocks, approx.p, gmax.p, work.p, plan, nullptr);
    }, 20);
    std::printf("  us a call at n=%d blocks=%d: scalar scores %.1f -> refined %.1f (tensor-core scores + plan, synced: %.1f)"
                " | scores + top-k: %.1f -> %.1f\n",
                n, c.blocks, t_scalar, t_refined, t_probe, t_scalar + t_sel, t_both);
    return worst;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench_only = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    try {
        if (!bench_only) {
            for (const Case& c : {Case{16385, 0, 0}, Case{16391, 0, 0}, Case{20001, 0, 0}, Case{33333, 0, 0},
                                  Case{70003, 0, 0}, Case{20001, 1, 300}, Case{20001, 5, 40}, Case{33333, 2, 900},
                                  Case{70003, 4, 2000}, Case{131079, 1, 9000}})
                above_candidate(c, false);
        }
        for (const Case& c : {Case{65536, 0, 0}, Case{131072, 0, 0}, Case{262144, 0, 0}}) above_candidate(c, true);
        if (!ds::indexer_refined_available(kHeads)) {
            std::puts("PASS (compact select only: no tensor cores for the refined scores)");
            return 0;
        }
        double worst = 0.0;
        if (!bench_only) {
            for (const Scan& c : {Scan{4096, 0, 0, 0, 4096}, Scan{4099, 0, 0, 0, 4096}, Scan{9001, 0, 0, 0, 4096},
                                  Scan{33333, 0, 0, 0, 4096}, Scan{70003, 0, 0, 0, 4096}, Scan{131072, 0, 0, 0, 4096},
                                  Scan{33333, 0, 3, 200, 4096}, Scan{70003, 0, 2, 900, 4096},
                                  Scan{33333, 0, 3, 30, 4096, false, 220},      // (ties inside the top-k only)
                                  Scan{70003, 2048, 3, 30, 8192, false, 220},
                                  Scan{70003, 0, 1, 6000, 4096},        // (a tie wider than the list: every row scored)
                                  Scan{33333, 0, 0, 0, 64},             // (a list too small)
                                  Scan{33333, 0, 0, 0, 4096, true},     // (q past FP16)
                                  Scan{16385, 2048, 0, 0, 8192}, Scan{20001, 2048, 0, 0, 8192},
                                  Scan{33333, 2048, 0, 0, 8192}, Scan{70003, 2048, 0, 0, 8192},
                                  Scan{131079, 2048, 0, 0, 8192}, Scan{33333, 2048, 3, 300, 8192},
                                  Scan{70003, 2048, 4, 500, 8192}, Scan{131079, 2048, 2, 2500, 8192},
                                  Scan{70003, 2048, 0, 0, 512}, Scan{70003, 2048, 0, 0, 8192, true}})
                worst = std::max(worst, scan_source(c, false));
        }
        for (const Scan& c : {Scan{65536, 0, 0, 0, 4096}, Scan{131072, 0, 0, 0, 4096}, Scan{131072, 2048, 0, 0, 8192},
                              Scan{262144, 2048, 0, 0, 8192}})
            worst = std::max(worst, scan_source(c, true));
        std::printf("PASS: the decode index's compact select and refined scores give the scalar path's selections bit "
                    "for bit (worst tensor-core error %.2e guards)\n", worst);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
