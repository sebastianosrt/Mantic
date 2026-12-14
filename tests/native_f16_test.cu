// Native grouped FP16 expert products versus the existing decoder + per-expert cuBLAS, on DS4.1's real shape.
// No model needed. --bench measures the two paths; --rows N changes the hot expert's row count.
#include "kernels/cuda/native_f16.hpp"
#include "kernels/cuda/iq_kernels.hpp"
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/row_conversion.hpp"
#include "core/tile64.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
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
#include <vector>

namespace nf = mantic::kernels::native_f16;
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
void blas(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS error %d\n", (int) e); std::exit(1); }
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc((void**) &p, std::max<size_t>(1, n) * sizeof(T)), "allocate"); }
    ~Buffer() { cudaFree(p); }
};
template<class T> void copy(T* p, const std::vector<T>& a) {
    ck(cudaMemcpy(p, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
int bytes(int type) { return type == 16 ? 66 : type == 17 ? 74 : 56; }
uint16_t half_bits(float x) { const __half h = __float2half_rn(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }

bool row_conversion_parity(cudaStream_t stream) {
    // Known IEEE-754 encodings include signed zero, subnormals, and ties to even.
    const float values[] = {0.f, -0.f, 1.f, -2.f, 65504.f, 0x1p-24f, 0x1p-25f,
                            1.f + 0x1p-11f, 1.f + 3.f * 0x1p-11f};
    const uint16_t bits[] = {0x0000, 0x8000, 0x3c00, 0xc000, 0x7bff, 0x0001, 0x0000, 0x3c00, 0x3c02};
    const std::vector<int> ids{3, 0, 3, 1};
    constexpr int count = sizeof(values) / sizeof(values[0]), guard = 4, rows = 4;
    Buffer<int> index(ids.size()); copy(index.p, ids);
    for (const int columns : {263, 4099}) {
        const int stride = columns + 7;
        std::vector<float> input(rows * stride, -9999.f);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < columns; ++c) input[r * stride + c] = values[(r + c) % count];
        Buffer<float> x(input.size()); copy(x.p, input);
        Buffer<uint16_t> output(rows * columns + 2 * guard);
        for (const bool indexed : {false, true}) {
            std::vector<uint16_t> actual(rows * columns + 2 * guard, 0xa55a), expected = actual;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < columns; ++c)
                    expected[guard + r * columns + c] = bits[((indexed ? ids[r] : r) + c) % count];
            copy(output.p, actual);
            mantic::kernels::row_conversion::to_f16(x.p, stride, indexed ? index.p : nullptr,
                                                   rows, columns, output.p + guard, stream);
            ck(cudaStreamSynchronize(stream), "row conversion");
            ck(cudaMemcpy(actual.data(), output.p, actual.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
               "row conversion output");
            if (actual != expected) {
                std::fprintf(stderr, "row conversion mismatch: columns=%d indexed=%d\n", columns, indexed);
                return false;
            }
        }
    }
    const int before = mantic::kernels::fast::launch_errors();
    mantic::kernels::row_conversion::to_f16(nullptr, 0, nullptr, 0, 0, nullptr, stream);
    return mantic::kernels::fast::launch_errors() == before;
}

bool row_conversion_error(cudaStream_t stream) {
    Buffer<float> x(1); Buffer<uint16_t> out(1);
    const int before = mantic::kernels::fast::launch_errors();
    // A zero-width grid is rejected synchronously. Row errors remain sticky,
    // including while unrelated optional helper launches have isolated errors.
    mantic::kernels::fast::helper_launch_begin();
    mantic::kernels::row_conversion::to_f16(x.p, 1, nullptr, 1, 0, out.p, stream);
    const auto helper_error = mantic::kernels::fast::helper_launch_end();
    return helper_error == cudaSuccess && cudaGetLastError() == cudaSuccess &&
           mantic::kernels::fast::launch_errors() == before + 1;
}

void fill_matrix(uint8_t* p, size_t elements, int type, uint32_t& seed) {
    const size_t nbytes = elements / 256 * bytes(type);
    for (size_t i = 0; i < nbytes; ++i) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        p[i] = (uint8_t) seed;
    }
    for (size_t i = 0; i < elements / 256; ++i) {
        uint8_t* block = p + i * bytes(type);
        const uint16_t scale = half_bits((i % 17 + 1) * 0.0004f);
        if (type != 29) std::memcpy(block, &scale, 2);
        else {
            auto* b = reinterpret_cast<block_iq1_m*>(block);
            uint16_t sc[4]; std::memcpy(sc, b->scales, 8);
            for (int j = 0; j < 4; ++j) sc[j] = (sc[j] & 0x0fff) | (((scale >> (4 * j)) & 15) << 12);
            std::memcpy(b->scales, sc, 8);
        }
    }
}
__global__ void gather(const float* x, const int* ids, int E, int ld, int rows, __half* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) rows * E) out[i] = __float2half_rn(x[(size_t) ids[i / E] * ld + i % E]);
}
__global__ void hidden(const float* gu, int F, int rows, float limit, __half* out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) rows * F) return;
    const float* row = gu + (i / F) * 2 * F;
    const float g = fminf(row[i % F], limit), u = fminf(fmaxf(row[F + i % F], -limit), limit);
    out[i] = __float2half_rn((g / (1.f + expf(-g))) * u);
}

struct Fixture {
    static constexpr int E = 5120, F = 2304, GUARD = 32;
    static constexpr float CANARY = 12345.25f;
    nf::Group a;
    std::vector<int> bounds, ids;
    std::vector<float> host_x, initial;
    std::vector<uint8_t> weights;
    Buffer<int> db, di;
    Buffer<uint8_t> dw;
    Buffer<float> dx, out, ref;
    Buffer<uint16_t> scratch, w16, x16, h16;
    Buffer<float> gu;
    size_t scratch_n;
    Fixture(int gt, int dt, const std::vector<int>& counts, float limit)
      : a(make_group(gt, dt, counts, limit)), bounds(counts.size() + 1, 3), ids(a.first_row + a.total_rows),
        host_x((size_t) a.total_rows * a.ld_x), initial((size_t) a.total_rows * a.ld_out + 2 * GUARD, CANARY),
        weights(a.expert_stride * counts.size(), 0xa5), db(bounds.size()), di(ids.size()), dw(weights.size()),
        dx(host_x.size()), out(initial.size()), ref(initial.size()),
        scratch(nf::scratch_bytes(a.total_rows, F) / 2 + 2 * GUARD), w16((size_t) 2 * F * E),
        x16((size_t) a.max_rows * E), h16((size_t) a.max_rows * F), gu((size_t) a.max_rows * 2 * F),
        scratch_n(nf::scratch_bytes(a.total_rows, F) / 2) {
        uint32_t seed = 123 + gt * 37 + dt;
        for (size_t e = 0; e < counts.size(); ++e) {
            bounds[e + 1] = bounds[e] + counts[e];
            uint8_t* p = weights.data() + e * a.expert_stride;
            fill_matrix(p, (size_t) E * F, gt, seed);
            fill_matrix(p + a.up_offset, (size_t) E * F, gt, seed);
            fill_matrix(p + a.down_offset, (size_t) E * F, dt, seed);
        }
        std::mt19937 rng(7); std::uniform_real_distribution<float> val(-0.4f, 0.4f);
        for (float& v : host_x) v = val(rng);
        for (int r = 0; r < a.total_rows; ++r) ids[a.first_row + r] = (r * 13 + 7) % a.total_rows;
        copy(db.p, bounds); copy(di.p, ids); copy(dw.p, weights); copy(dx.p, host_x);
        copy(out.p, initial); copy(ref.p, initial);
        ck(cudaMemset(scratch.p, 0xa5, (scratch_n + 2 * GUARD) * 2), "scratch guards");
        a.bounds = db.p; a.row_tokens = di.p; a.weights = dw.p; a.x = dx.p; a.out = out.p + GUARD;
    }
    static nf::Group make_group(int gt, int dt, const std::vector<int>& counts, float limit) {
        nf::Group a;
        a.gu_type = gt; a.down_type = dt; a.n_embd = E; a.n_ff = F; a.n_experts = (int) counts.size();
        for (int n : counts) { a.total_rows += n; a.max_rows = std::max(a.max_rows, n); }
        a.first_row = 3; a.ld_x = E + 16; a.ld_out = E + 16; a.swiglu_limit = limit;
        a.up_offset = (size_t) E * F / 256 * bytes(gt);
        a.down_offset = 2 * a.up_offset;
        a.expert_stride = a.down_offset + (size_t) E * F / 256 * bytes(dt); // exact production stride, no tail padding
        return a;
    }
    void baseline(cublasHandle_t handle, cudaStream_t stream) {
        const float one = 1, zero = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            const int rows = bounds[e + 1] - bounds[e];
            if (!rows) continue;
            const uint8_t* w = dw.p + (size_t) e * a.expert_stride;
            mantic::kernels::iq_dequant_f16(a.gu_type, w, (size_t) E * F, w16.p, stream);
            mantic::kernels::iq_dequant_f16(a.gu_type, w + a.up_offset, (size_t) E * F, w16.p + (size_t) E * F, stream);
            gather<<<(rows * E + 255) / 256, 256, 0, stream>>>(dx.p, di.p + bounds[e], E, a.ld_x, rows, (__half*) x16.p);
            blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, rows, E, &one, w16.p, CUDA_R_16F, E,
                             x16.p, CUDA_R_16F, E, &zero, gu.p, CUDA_R_32F, 2 * F, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            hidden<<<(rows * F + 255) / 256, 256, 0, stream>>>(gu.p, F, rows, a.swiglu_limit, (__half*) h16.p);
            mantic::kernels::iq_dequant_f16(a.down_type, w + a.down_offset, (size_t) E * F, w16.p, stream);
            blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, E, rows, F, &one, w16.p, CUDA_R_16F, F,
                             h16.p, CUDA_R_16F, F, &zero, ref.p + GUARD + (size_t) (bounds[e] - a.first_row) * a.ld_out,
                             CUDA_R_32F, a.ld_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        ck(cudaPeekAtLastError(), "reference launches");
    }
    void candidate(cudaStream_t stream) {
        if (nf::run(a, scratch.p + GUARD, scratch_n * 2, stream) != nf::Status::submitted) {
            ck(cudaPeekAtLastError(), "native launch"); std::fprintf(stderr, "native path rejected test case\n"); std::exit(1);
        }
    }
    bool parity(cudaStream_t stream) {
        ck(cudaStreamSynchronize(stream), "parity completion");
        std::vector<float> got(initial.size()), want(initial.size());
        ck(cudaMemcpy(got.data(), out.p, got.size() * 4, cudaMemcpyDeviceToHost), "result");
        ck(cudaMemcpy(want.data(), ref.p, want.size() * 4, cudaMemcpyDeviceToHost), "reference");
        double d2 = 0, r2 = 0; float absmax = 0, refmax = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const bool guard = i < GUARD || i >= got.size() - GUARD || (i - GUARD) % a.ld_out >= E;
            if (guard) {
                if (got[i] != CANARY || want[i] != CANARY) { std::fprintf(stderr, "output guard corrupt at %zu\n", i); return false; }
                continue;
            }
            if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return false;
            const double d = (double) got[i] - want[i];
            d2 += d * d; r2 += (double) want[i] * want[i];
            absmax = std::max(absmax, (float) std::fabs(d)); refmax = std::max(refmax, std::fabs(want[i]));
        }
        uint16_t guards[GUARD];
        for (size_t offset : {size_t(0), scratch_n + GUARD}) {
            ck(cudaMemcpy(guards, scratch.p + offset, sizeof guards, cudaMemcpyDeviceToHost), "scratch guards");
            for (uint16_t v : guards) if (v != 0xa5a5) { std::fprintf(stderr, "scratch guard corrupt\n"); return false; }
        }
        const double nrmse = std::sqrt(d2 / std::max(r2, 1e-30));
        std::printf("types=%d/%d experts=%d rows=%d max_rows=%d nrmse=%.6g max_abs=%.6g refmax=%.6g\n",
                    a.gu_type, a.down_type, a.n_experts, a.total_rows, a.max_rows, nrmse, absmax, refmax);
        return nrmse <= 0.001 && absmax <= 0.003 * std::max(1.f, refmax);
    }
};

template<class F> float time_ms(F fn, cudaStream_t stream) {
    fn(); ck(cudaStreamSynchronize(stream), "warmup");
    cudaEvent_t a, b; ck(cudaEventCreate(&a), "event"); ck(cudaEventCreate(&b), "event");
    std::vector<float> samples;
    for (int i = 0; i < 5; ++i) {
        ck(cudaEventRecord(a, stream), "begin"); fn(); ck(cudaEventRecord(b, stream), "end");
        ck(cudaEventSynchronize(b), "wait"); float ms; ck(cudaEventElapsedTime(&ms, a, b), "time"); samples.push_back(ms);
    }
    cudaEventDestroy(a); cudaEventDestroy(b); std::sort(samples.begin(), samples.end()); return samples[2];
}
} // namespace

int main(int argc, char** argv) {
    bool bench = false, tile64 = false; int rows = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--bench") bench = true;
        else if (arg == "--tile64") tile64 = true;
        else if (arg == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else return 2;
    }
    if (rows < 1 || rows > 4096) return 2;
    if (!nf::available()) { std::printf("SKIP: CUDA sm80+ required\n"); return 77; }
    cudaStream_t stream; ck(cudaStreamCreate(&stream), "stream");
    if (!bench && !row_conversion_parity(stream)) return 1;
    cublasHandle_t handle; blas(cublasCreate(&handle)); blas(cublasSetStream(handle, stream));
    for (const auto types : std::vector<std::pair<int, int>>{{29,29},{29,16},{16,29},{17,29},{16,16},{16,17},{17,16},{17,17}}) {
        const std::vector<int> counts = bench ? std::vector<int>{0,rows,rows,rows} : std::vector<int>{0,1,2,15,16,31,32,33,129};
        Fixture f(types.first, types.second, counts, 10.f);
        if (!nf::supported(f.a) || nf::scratch_bytes(-1, Fixture::F) || nf::scratch_bytes(1, 0)) return 1;
        std::vector<nf::Group> invalid(7, f.a);
        invalid[0].gu_type = 20;
        invalid[1].down_type = 20;
        invalid[2].expert_stride -= 2;
        invalid[3].n_embd -= 1;
        invalid[4].max_rows = f.a.total_rows + 1;
        invalid[5].first_row = INT32_MAX;
        invalid[6].layout = 2;
        for (const auto& bad : invalid) {
            if (nf::supported(bad) ||
                nf::run(bad, f.scratch.p + Fixture::GUARD, f.scratch_n * 2, stream) != nf::Status::unsupported) return 1;
        }
        if (nf::run(f.a, f.scratch.p + Fixture::GUARD, f.scratch_n * 2 - 2, stream) != nf::Status::unsupported ||
            nf::run(f.a, reinterpret_cast<uint16_t*>(f.a.out), f.scratch_n * 2, stream) != nf::Status::unsupported) return 1;
        ck(cudaStreamSynchronize(stream), "unsupported requests");
        std::vector<float> untouched(f.initial.size());
        ck(cudaMemcpy(untouched.data(), f.out.p, untouched.size() * sizeof(float), cudaMemcpyDeviceToHost), "unsupported output");
        if (untouched != f.initial) { std::fprintf(stderr, "unsupported request wrote output\n"); return 1; }
        f.baseline(handle, stream); f.candidate(stream);
        if (!f.parity(stream)) return 1;
        Buffer<uint8_t> packed(tile64 ? f.weights.size() : 1);
        if (tile64) {
            std::vector<uint8_t> host(f.weights.size());
            for (int e = 0; e < f.a.n_experts; ++e) for (int role = 0; role < 3; ++role) {
                const size_t off = e * f.a.expert_stride + (role == 0 ? 0 : role == 1 ? f.a.up_offset : f.a.down_offset);
                mantic::core::execution_pack::tile64_pack(f.weights.data() + off, host.data() + off,
                    role == 2 ? f.a.down_type : f.a.gu_type, role == 2 ? Fixture::E : Fixture::F,
                    role == 2 ? Fixture::F : Fixture::E);
            }
            copy(packed.p, host);
            std::vector<float> native(f.initial.size()), tiled(f.initial.size());
            ck(cudaMemcpy(native.data(), f.out.p, native.size() * 4, cudaMemcpyDeviceToHost), "native result");
            f.a.layout = 1; f.a.weights = packed.p; f.candidate(stream);
            if (!f.parity(stream)) return 1;
            ck(cudaMemcpy(tiled.data(), f.out.p, tiled.size() * 4, cudaMemcpyDeviceToHost), "tile result");
            if (std::memcmp(native.data(), tiled.data(), native.size() * 4)) {
                std::fprintf(stderr, "tile64 changed fused kernel output\n"); return 1;
            }
        }
        if (bench) {
            const float old = time_ms([&] { f.baseline(handle, stream); }, stream);
            const float now = time_ms([&] { f.candidate(stream); }, stream);
            f.a.layout = 0; f.a.weights = f.dw.p;
            const float native = time_ms([&] { f.candidate(stream); }, stream);
            std::printf("bench types=%d/%d rows/expert=%d layout=%d baseline_ms=%.4f candidate_ms=%.4f native_ms=%.4f speedup=%.3f layout_speedup=%.3f\n",
                        types.first, types.second, rows, tile64, old, now, native, old / now, native / now);
        }
    }
    if (!bench) {
        Fixture f(29, 29, {0, 512, 1024, 3}, std::numeric_limits<float>::infinity());
        f.baseline(handle, stream); f.candidate(stream); if (!f.parity(stream)) return 1;
        if (!row_conversion_error(stream)) return 1;
    }
    blas(cublasDestroy(handle)); ck(cudaStreamDestroy(stream), "destroy stream");
    std::printf("PASS: native experts, eight format pairs, guards, skew, zero rows, and shared row conversion\n");
    return 0;
}
