// DS4.1 split-projection dispatch against independently staged MMQ/FP16 products.
// The reference uses disjoint GU/hidden/output storage; the production helper expands compact GU in place.
// --bench also compares the helper with the original all-FP16 fallback. No model is loaded.
#include "prefill/expert_projection.hpp"
#include "kernels/cuda/dequant_bf16.hpp"
#include "kernels/cuda/row_conversion.hpp"
#include "kernels/cuda/batch.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace p = mantic::prefill::projection;
namespace mmq = mantic::prefill::mmq;
namespace k = mantic::kernels;
namespace {
constexpr int E = 5120, F = 2304, G = 64;
constexpr float CANARY = 12345.25f;
void require(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "expert_projection_test: %s\n", message); std::exit(1); }
}
void ck(cudaError_t error) { require(error == cudaSuccess, cudaGetErrorString(error)); }
void blas_ck(cublasStatus_t status) { require(status == CUBLAS_STATUS_SUCCESS, "cuBLAS failed"); }
template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc((void**) &ptr, std::max<size_t>(1, n) * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
};
template<class T> void upload(T* dst, const std::vector<T>& src) {
    ck(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template<class T> std::vector<T> download(const T* src, size_t n) {
    std::vector<T> out(n);
    ck(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}
uint16_t half(float value) { const __half h = __float2half_rn(value); uint16_t b; std::memcpy(&b, &h, 2); return b; }
void fill(uint8_t* dst, size_t elements, int type, uint32_t& seed) {
    const int bytes = type == 16 ? 66 : type == 17 ? 74 : 56;
    for (size_t i = 0; i < elements / 256 * bytes; ++i) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; dst[i] = (uint8_t) seed;
    }
    for (size_t i = 0; i < elements / 256; ++i) {
        uint8_t* block = dst + i * bytes;
        const uint16_t scale = half((i % 17 + 1) * .0004f);
        if (type != 29) std::memcpy(block, &scale, 2);
        else {
            // Preserve nontrivial packed IQ1_M offsets/scales while fixing the half-scale exponent.
            auto* b = reinterpret_cast<block_iq1_m*>(block);
            uint16_t sc[4]; std::memcpy(sc, b->scales, 8);
            for (int j = 0; j < 4; ++j) sc[j] = (sc[j] & 0x0fff) | (((scale >> (4 * j)) & 15) << 12);
            std::memcpy(b->scales, sc, 8);
        }
    }
}
__global__ void invalid_launch_probe() {}

struct Fixture {
    p::Expert a;
    int rows, input_rows, first;
    size_t up, down, weight_bytes, scratch_elems, qx, qh;
    std::vector<uint8_t> host_weights;
    std::vector<float> host_x, initial;
    Buffer<uint8_t> weights, xq, hq;
    Buffer<float> x, out, gu_ref, h_ref, ref;
    Buffer<uint16_t> scratch, wref, x16, h16;
    Buffer<int> tokens, bounds, identity, zero_bounds, zero_identity;
    mmq::Context ctx;
    cublasHandle_t blas = nullptr;
    Fixture(int gt, int dt, int nr, int row0, bool fused)
      : rows(nr), input_rows(nr + 5), first(row0), up(mmq::matrix_bytes(gt, F, E)), down(2 * up),
        weight_bytes(down + mmq::matrix_bytes(dt, E, F)),
        scratch_elems((size_t) 2 * F * E + (size_t) 512 * E),
        qx(mmq::q8_bytes(nr, E)), qh(mmq::q8_bytes(nr, F)), host_weights(weight_bytes + G, 0xa5),
        host_x((size_t) input_rows * (E + 16)), initial((size_t) nr * E + 2 * G, CANARY),
        weights(host_weights.size()), xq(qx + 2 * G), hq(qh + 2 * G),
        x(host_x.size()), out(initial.size()), gu_ref((size_t) nr * 2 * F),
        h_ref((size_t) nr * F), ref((size_t) nr * E), scratch(scratch_elems + 2 * G),
        wref((size_t) 2 * F * E), x16((size_t) std::max(512, nr) * E), h16((size_t) nr * F),
        tokens(input_rows + G), bounds(2), identity(first + nr + p::identity_padding),
        zero_bounds(2), zero_identity(nr + p::identity_padding) {
        uint32_t seed = 123 + gt * 37 + dt;
        fill(host_weights.data(), (size_t) E * F, gt, seed);
        fill(host_weights.data() + up, (size_t) E * F, gt, seed);
        fill(host_weights.data() + down, (size_t) E * F, dt, seed);
        std::mt19937 rng(7); std::uniform_real_distribution<float> val(-.4f, .4f);
        for (auto& v : host_x) v = val(rng);
        std::vector<int> ids(input_rows + G, -777);
        for (int r = 0; r < rows; ++r) ids[G + r] = (r * 13 + 7) % input_rows;
        upload(weights.ptr, host_weights); upload(x.ptr, host_x); upload(out.ptr, initial); upload(tokens.ptr, ids);
        upload(bounds.ptr, std::vector<int>{first, first + rows});
        upload(zero_bounds.ptr, std::vector<int>{0, rows});
        mmq::iota(identity.ptr, first + rows + p::identity_padding, nullptr);
        mmq::iota(zero_identity.ptr, rows + p::identity_padding, nullptr);
        ck(cudaMemset(scratch.ptr, 0xa5, (scratch_elems + 2 * G) * 2));
        ck(cudaMemset(xq.ptr, 0xa5, qx + 2 * G)); ck(cudaMemset(hq.ptr, 0xa5, qh + 2 * G));
        blas_ck(cublasCreate(&blas)); blas_ck(cublasSetStream(blas, nullptr));
        a.weights = weights.ptr; a.weight_bytes = weight_bytes; a.up_offset = up; a.down_offset = down;
        a.gu_type = gt; a.down_type = dt; a.n_embd = E; a.n_ff = F; a.rows = rows; a.first_row = first;
        a.x = x.ptr; a.ld_x = E + 16; a.input_rows = input_rows; a.row_tokens = tokens.ptr + G;
        a.bounds = bounds.ptr; a.identity = identity.ptr; a.out = out.ptr + G;
        a.identity_elems = first + rows + p::identity_padding;
        a.w16 = scratch.ptr + G; a.w16_elems = scratch_elems;
        a.xq = xq.ptr + G; a.xq_bytes = qx; a.hq = hq.ptr + G; a.hq_bytes = qh;
        a.swiglu_limit = fused ? 7.f : INFINITY; a.fused_glu = fused;
        if (rows == 17) a.down_chunk_rows = 3; // multiple reverse chunks with a final partial chunk
    }
    ~Fixture() { cublasDestroy(blas); }

    mmq::Product product(int type, const void* w, int n, int kdim, const void* q, float* dst, int ld) {
        mmq::Product p;
        p.w = w; p.type = type; p.w_rows = n; p.w_cols = kdim; p.expert_bytes = weight_bytes; p.n = 1;
        p.xq = q; p.bounds = zero_bounds.ptr; p.ids = zero_identity.ptr; p.total_rows = p.max_rows = rows;
        p.dst = dst; p.ld_dst = ld; return p;
    }

    void reference(bool old_fp16 = false) {
        const float one = 1.f, zero = 0.f;
        const bool fused = !old_fp16 && a.gu_type != 29 && a.fused_glu && mmq::glu_supported(a.gu_type, F);
        if (a.gu_type != 29 && !old_fp16) {
            mmq::quantize(a.x, a.row_tokens, a.xq, a.gu_type, E, a.ld_x, rows, nullptr);
            const auto gu = product(a.gu_type, a.weights, 2 * F, E, a.xq, gu_ref.ptr, 2 * F);
            if (fused) ctx.run_glu(gu, a.swiglu_limit, nullptr);
            else ctx.run(gu, nullptr);
        } else {
            k::dequant_f16(a.gu_type, a.weights, 0, F, E, wref.ptr, nullptr);
            k::dequant_f16(a.gu_type, a.weights + up, 0, F, E, wref.ptr + (size_t) F * E, nullptr);
            const int chunk = (int) std::min<size_t>(a.gu_chunk_rows, (scratch_elems - (size_t) 2 * F * E) / E);
            for (int r = 0; r < rows; r += chunk) {
                const int n = std::min(chunk, rows - r);
                k::row_conversion::to_f16(a.x, a.ld_x, a.row_tokens + r, n, E, x16.ptr, nullptr);
                blas_ck(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, n, E, &one, wref.ptr, CUDA_R_16F, E,
                                     x16.ptr, CUDA_R_16F, E, &zero, gu_ref.ptr + (size_t) r * 2 * F, CUDA_R_32F, 2 * F,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
        // Match the selected arithmetic: plain MMQ may split K while fused MMQ uses unsplit tiles.
        // This independent reference keeps hidden/output storage disjoint from each other.
        if (fused) ck(cudaMemcpy2DAsync(h_ref.ptr, (size_t) F * 4, gu_ref.ptr, (size_t) 2 * F * 4,
                                       (size_t) F * 4, rows, cudaMemcpyDeviceToDevice));
        else k::batch::swiglu_rows(gu_ref.ptr, h_ref.ptr, rows, F, a.swiglu_limit, nullptr, F);
        if (a.down_type != 29 && !old_fp16) {
            mmq::quantize(h_ref.ptr, nullptr, a.hq, a.down_type, F, F, rows, nullptr);
            ctx.run(product(a.down_type, a.weights + down, E, F, a.hq, ref.ptr, E), nullptr);
        } else {
            k::dequant_f16(a.down_type, a.weights + down, 0, E, F, wref.ptr, nullptr);
            int chunk = (int) std::min<size_t>(rows, (scratch_elems - (size_t) E * F) / F);
            if (a.down_chunk_rows) chunk = std::min(chunk, a.down_chunk_rows);
            for (int r = 0; r < rows; r += chunk) {
                const int n = std::min(chunk, rows - r);
                k::row_conversion::to_f16(h_ref.ptr + (size_t) r * F, F, nullptr, n, F, h16.ptr, nullptr);
                blas_ck(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, F, &one, wref.ptr, CUDA_R_16F, F,
                                     h16.ptr, CUDA_R_16F, F, &zero, ref.ptr + (size_t) r * E, CUDA_R_32F, E,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }

    void diagnose_glu() {
        require(a.gu_type != 29 && mmq::glu_supported(a.gu_type, F), "GLU diagnostic unsupported");
        mmq::quantize(a.x, a.row_tokens, a.xq, a.gu_type, E, a.ld_x, rows, nullptr);
        const auto gu = product(a.gu_type, a.weights, 2 * F, E, a.xq, gu_ref.ptr, 2 * F);
        ctx.run(gu, nullptr);
        k::batch::swiglu_rows(gu_ref.ptr, h_ref.ptr, rows, F, a.swiglu_limit, nullptr, F);
        const auto plain = download(h_ref.ptr, (size_t) rows * F);
        ctx.run_glu(gu, a.swiglu_limit, nullptr);
        const auto fused = download(gu_ref.ptr, (size_t) rows * 2 * F);
        size_t f32_differ = 0, f16_differ = 0;
        double max_abs = 0, err = 0, power = 0;
        for (int r = 0; r < rows; ++r) for (int c = 0; c < F; ++c) {
            const float lhs = plain[(size_t) r * F + c], rhs = fused[(size_t) r * 2 * F + c];
            f32_differ += lhs != rhs; f16_differ += half(lhs) != half(rhs);
            const double d = (double) lhs - rhs;
            max_abs = std::max(max_abs, std::abs(d)); err += d * d; power += (double) lhs * lhs;
        }
        std::printf("GLU diagnostic rows=%d plain_vs_fused_h: f32_differ=%zu f16_differ=%zu NRMSE=%.9g max_abs=%.9g\n",
                     rows, f32_differ, f16_differ, std::sqrt(err / std::max(1e-30, power)), max_abs);
    }

    void guards() {
        auto o = download(out.ptr, initial.size());
        for (int i = 0; i < G; ++i) require(o[i] == CANARY && o[o.size() - 1 - i] == CANARY, "output guard");
        auto s = download(scratch.ptr, scratch_elems + 2 * G);
        for (int i = 0; i < G; ++i) require(s[i] == 0xa5a5 && s[s.size() - 1 - i] == 0xa5a5, "scratch guard");
        for (auto entry : {std::make_pair(xq.ptr, qx), std::make_pair(hq.ptr, qh)}) {
            auto q = download(entry.first, entry.second + 2 * G);
            for (int i = 0; i < G; ++i) require(q[i] == 0xa5 && q[q.size() - 1 - i] == 0xa5, "Q8 scratch guard");
        }
        require(download(weights.ptr, host_weights.size()) == host_weights, "immutable weights");
        require(download(x.ptr, host_x.size()) == host_x, "immutable input");
    }

    void check() {
        require(p::supported(a), "valid metadata rejected");
        require(p::run(a, ctx, blas, nullptr) == p::Status::submitted, "submission failed");
        reference(); ck(cudaDeviceSynchronize());
        const auto actual = download(a.out, (size_t) rows * E), expected = download(ref.ptr, (size_t) rows * E);
        double err = 0, power = 0, max_abs = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(actual[i]) && std::isfinite(expected[i]), "nonfinite output");
            const double d = (double) actual[i] - expected[i]; err += d * d; power += (double) expected[i] * expected[i];
            max_abs = std::max(max_abs, std::abs(d));
        }
        const double nrmse = std::sqrt(err / std::max(1e-30, power));
        std::printf("gu=%d down=%d rows=%d offset=%d fused=%d NRMSE=%.9g max_abs=%.9g\n",
                     a.gu_type, a.down_type, rows, first, a.fused_glu, nrmse, max_abs);
        require(nrmse <= 1e-6, "matched-arithmetic parity exceeds 1e-6 NRMSE");
        guards();
    }

    void metadata_checks(bool inject_error = false) {
        const auto reject = [&](p::Expert bad) {
            require(!p::supported(bad), "bad metadata accepted");
            require(p::run(bad, ctx, blas, nullptr) == p::Status::unsupported, "bad metadata submitted");
        };
        auto b = a; b.n_embd = 4096; reject(b);
        b = a; b.down_offset = b.weight_bytes; reject(b);
        b = a; b.down_offset += 2; b.weight_bytes += 2; reject(b); // enough bytes, but MMQ base is misaligned
        b = a; b.up_offset += 2; reject(b);
        b = a; b.w16_elems = 1; reject(b);
        b = a; b.rows = -1; reject(b);
        b = a; b.first_row = INT32_MAX; reject(b);
        b = a; b.first_row = INT32_MAX / E;
        b.identity_elems = (size_t) b.first_row + b.rows + p::identity_padding; reject(b);
        b = a; --b.identity_elems; reject(b); // includes the final tile's unused identity reads
        b = a; b.swiglu_limit = NAN; reject(b);
        b = a; b.out = reinterpret_cast<float*>(b.w16); reject(b);
        b = a; b.out = const_cast<float*>(b.x); reject(b);
        b = a; b.xq = b.hq = b.out; reject(b);
        b = a; b.bounds = reinterpret_cast<const int32_t*>(b.out); reject(b);
        b = a; b.xq_bytes = b.hq_bytes = 0; reject(b);
        // Actual pack pairs that are already wholly supported, or wholly IQ1_M, retain their established dispatch.
        for (auto types : {std::make_pair(29,29), {16,16}, {16,17}, {17,16}, {17,17}}) {
            b = a; b.gu_type = types.first; b.down_type = types.second; reject(b);
        }
        b = a; b.rows = 0;
        require(p::run(b, ctx, blas, nullptr) == p::Status::submitted, "zero-row no-op failed");
        ck(cudaDeviceSynchronize());
        require(download(out.ptr, initial.size()) == initial, "unsupported or zero-row path wrote output");
        if (inject_error) {
            invalid_launch_probe<<<1, 0>>>();
            require(cudaPeekAtLastError() != cudaSuccess, "failure injection did not set launch error");
            require(p::run(a, ctx, blas, nullptr) == p::Status::failed, "pending launch failure was hidden");
            require(cudaPeekAtLastError() != cudaSuccess, "helper cleared launch failure");
            (void) cudaGetLastError(); // only the test clears its injected error before later cases
        }
    }

    void bench() {
        cudaEvent_t start, stop; ck(cudaEventCreate(&start)); ck(cudaEventCreate(&stop));
        float times[2] = {1e9f, 1e9f};
        for (int pass = 0; pass < 5; ++pass) for (int mode = 0; mode < 2; ++mode) {
            ck(cudaEventRecord(start));
            if (mode) require(p::run(a, ctx, blas, nullptr) == p::Status::submitted, "bench submission");
            else reference(true);
            ck(cudaEventRecord(stop)); ck(cudaEventSynchronize(stop));
            float ms = 0; ck(cudaEventElapsedTime(&ms, start, stop));
            if (pass) times[mode] = std::min(times[mode], ms);
        }
        std::printf("bench gu=%d down=%d rows=%d fp16_ms=%.6f split_ms=%.6f ratio=%.4f (different activation rounding)\n",
                     a.gu_type, a.down_type, rows, times[0], times[1], times[0] / times[1]);
        cudaEventDestroy(start); cudaEventDestroy(stop);
    }
};
} // namespace

int main(int argc, char** argv) {
    bool benchmark = false, failure_test = false, glu_diagnostic = false;
    if (argc == 2 && std::string(argv[1]) == "--bench") benchmark = true;
    else if (argc == 2 && std::string(argv[1]) == "--pending-error") failure_test = true;
    else if (argc == 2 && std::string(argv[1]) == "--glu-diagnostic") glu_diagnostic = true;
    else if (argc != 1) return 2;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    if (glu_diagnostic) {
        Fixture f(16, 29, 1, 3, true);
        f.diagnose_glu();
        f.check();
        return 0;
    }
    if (failure_test) {
        Fixture f(29, 16, 1, 3, false);
        f.metadata_checks(true);
        std::puts("expert_projection_test: pending error preserved");
        return 0;
    }
    // Three mixed pairs occur in the pack; IQ1_M/IQ2_XS also exercises the symmetric supported direction.
    for (auto pair : {std::make_pair(29,16), {16,29}, {17,29}, {29,17}}) {
        for (int rows : {1,2,4,8,16,17,32,64,128,256,512,513,1024}) {
            Fixture f(pair.first, pair.second, rows, rows % 2 ? 3 : 0, rows % 2 != 0);
            if (rows == 1) f.metadata_checks();
            f.check();
            if (benchmark && (rows == 16 || rows == 128 || rows == 512 || rows == 1024)) f.bench();
        }
    }
    std::puts("expert_projection_test: passed");
    return 0;
}
