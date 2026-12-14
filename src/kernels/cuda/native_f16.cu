// Grouped native quantized expert matrices decoded directly into tensor-core tiles. The block decoders follow
// iq_kernels.cu / pinned llama.cpp dequantize.cuh (MIT, third_party/ggml/LICENSE); no FP16 weight matrix is written.
#include "kernels/cuda/native_f16.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

#if !defined(MANTIC_USE_HIP) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <mma.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#endif

namespace mantic::kernels::native_f16 {
bool supported_type(int type) { return type == 16 || type == 17 || type == 29; }
size_t scratch_bytes(int rows, int n_ff) {
    if (rows <= 0 || n_ff <= 0 || (size_t) rows > std::numeric_limits<size_t>::max() / 2 / (size_t) n_ff) return 0;
    return (size_t) rows * n_ff * 2;
}

#if !defined(MANTIC_USE_HIP) && !defined(__HIPCC__)
namespace {
constexpr int BM = 32, BN = 64, BK = 128, SK = BK + 16, THREADS = 256;
constexpr size_t SMEM = (BM + BN) * SK * sizeof(__half); // skew avoids WMMA bank conflicts; reused for FP32 output.
__host__ __device__ constexpr int block_bytes(int type) { return type == 16 ? 66 : type == 17 ? 74 : 56; }

template<int TYPE> __device__ __forceinline__ void decode8(const uint8_t* block, int group, __half* dst) {
    const int ib = group / 4, il = group % 4;
    if constexpr (TYPE == 16) {
        const auto& b = *reinterpret_cast<const block_iq2_xxs*>(block);
        const uint16_t* q = b.qs + 4 * ib;
        const uint32_t packed = (uint32_t) q[2] | ((uint32_t) q[3] << 16);
        const auto* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + reinterpret_cast<const uint8_t*>(q)[il]);
        const uint8_t signs = ksigns_iq2xs[(packed >> (7 * il)) & 127];
        const float d = __half2float(b.d) * (0.5f + (packed >> 28)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * grid[j] * (signs & (1u << j) ? -1.f : 1.f));
    } else if constexpr (TYPE == 17) {
        const auto& b = *reinterpret_cast<const block_iq2_xs*>(block);
        const uint16_t q = b.qs[4 * ib + il];
        const auto* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        const float d = __half2float(b.d) * (0.5f + ((b.scales[ib] >> (4 * (il / 2))) & 15)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * grid[j] * (signs & (1u << j) ? -1.f : 1.f));
    } else {
        const auto& b = *reinterpret_cast<const block_iq1_m*>(block);
        const auto* sc = reinterpret_cast<const uint16_t*>(b.scales);
        iq1m_scale_t base;
        base.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
        const int ib16 = 2 * ib + il / 2;
        const float d = __half2float(base.f16) * (2 * ((sc[ib16 / 4] >> (3 * (ib16 % 4))) & 7) + 1);
        const int hi = b.qh[2 * ib + il / 2] >> (4 * (il % 2));
        const float delta = hi & 8 ? -1.f - IQ1M_DELTA : -1.f + IQ1M_DELTA;
        const uint32_t grid = iq1s_grid_gpu[b.qs[4 * ib + il] | ((hi & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int value = (grid >> ((j % 4) * 8 + (j / 4) * 4)) & 15;
            dst[j] = __float2half_rn(d * (value + delta));
        }
    }
}

// Direct field-plane decoder. Arithmetic and FP16 rounding match decode8 exactly.
template<int TYPE> __device__ __forceinline__ void decode8_tile(const uint8_t* tile, int row, int group, __half* dst) {
    const int ib = group / 4, il = group % 4;
    const __half base = *reinterpret_cast<const __half*>(tile + 64 * block_bytes(TYPE) - 128 + 2 * row);
    if constexpr (TYPE == 16) {
        const uint8_t code = tile[(ib * 64 + row) * 4 + il];
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(tile + 2048 + (ib * 64 + row) * 4);
        const auto* grid = reinterpret_cast<const uint8_t*>(iq2xxs_grid + code);
        const uint8_t signs = ksigns_iq2xs[(packed >> (7 * il)) & 127];
        const float d = __half2float(base) * (0.5f + (packed >> 28)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * grid[j] * (signs & (1u << j) ? -1.f : 1.f));
    } else if constexpr (TYPE == 17) {
        const uint16_t q = *reinterpret_cast<const uint16_t*>(tile + (il / 2) * 2048 + (ib * 64 + row) * 4 + (il % 2) * 2);
        const auto* grid = reinterpret_cast<const uint8_t*>(iq2xs_grid + (q & 511));
        const uint8_t signs = ksigns_iq2xs[q >> 9];
        const float d = __half2float(base) * (0.5f + ((tile[4096 + ib * 64 + row] >> (4 * (il / 2))) & 15)) * 0.25f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(d * grid[j] * (signs & (1u << j) ? -1.f : 1.f));
    } else {
        const int bit = 3 * (2 * ib + il / 2), byte = bit / 8, shift = bit % 8;
        unsigned sc = tile[3072 + byte * 64 + row];
        if (shift > 5) sc |= unsigned(tile[3072 + (byte + 1) * 64 + row]) << 8;
        const float d = __half2float(base) * (2 * ((sc >> shift) & 7) + 1);
        const int hi = tile[2048 + (ib * 64 + row) * 2 + il / 2] >> (4 * (il % 2));
        const float delta = hi & 8 ? -1.f - IQ1M_DELTA : -1.f + IQ1M_DELTA;
        const uint32_t grid = iq1s_grid_gpu[tile[(ib * 64 + row) * 4 + il] | ((hi & 7) << 8)];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int value = (grid >> ((j % 4) * 8 + (j / 4) * 4)) & 15;
            dst[j] = __float2half_rn(d * (value + delta));
        }
    }
}

template<int TYPE, bool DOWN, bool TILE>
__global__ void __launch_bounds__(THREADS) product(Group a, const __half* hidden) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wmma = nvcuda::wmma;
    extern __shared__ __align__(32) uint8_t storage[];
    __half* sx = reinterpret_cast<__half*>(storage);
    __half* sw = sx + BM * SK;
    const int e = (int) blockIdx.z, begin = a.bounds[e], end = a.bounds[e + 1];
    const int m0 = (int) blockIdx.y * BM, n0 = (int) blockIdx.x * BN;
    if (m0 >= end - begin) return; // uniform for the CTA; avoid signed overflow on empty/tail experts
    const int K = DOWN ? a.n_ff : a.n_embd, N = DOWN ? a.n_embd : 2 * a.n_ff;
    const uint8_t* blob = a.weights + (size_t) e * a.expert_stride;
    const size_t row_bytes = (size_t) (K / 256) * block_bytes(TYPE);
    const int warp = threadIdx.x / 32, wm = warp / (BN / 16), wn = warp % (BN / 16);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = threadIdx.x; i < BM * BK; i += THREADS) {
            const int m = i / BK, k = i % BK, local_row = m0 + m;
            const bool valid = local_row < end - begin;
            const int r = valid ? begin + local_row : begin;
            sx[m * SK + k] = valid ? (DOWN ? hidden[(size_t) (r - a.first_row) * K + k0 + k]
                : __float2half_rn(a.x[(size_t) a.row_tokens[r] * a.ld_x + k0 + k])) : __float2half_rn(0.f);
        }
        for (int i = threadIdx.x; i < BN * (BK / 8); i += THREADS) {
            const int n = i / (BK / 8), group = i % (BK / 8), output = n0 + n;
            __half* dst = sw + n * SK + group * 8;
            if (output < N) {
                const int row = DOWN ? output : output % a.n_ff;
                const size_t offset = DOWN ? a.down_offset : output < a.n_ff ? 0 : a.up_offset;
                if constexpr (TILE) {
                    const size_t tile = (size_t)(row / 64) * (K / 256) + k0 / 256;
                    decode8_tile<TYPE>(blob + offset + tile * 64 * block_bytes(TYPE), row % 64,
                                       (k0 % 256) / 8 + group, dst);
                } else {
                    decode8<TYPE>(blob + offset + (size_t) row * row_bytes + (size_t) (k0 / 256) * block_bytes(TYPE),
                                  (k0 % 256) / 8 + group, dst);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = __float2half_rn(0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> x;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> w;
            wmma::load_matrix_sync(x, sx + wm * 16 * SK + k, SK);
            wmma::load_matrix_sync(w, sw + wn * 16 * SK + k, SK);
            wmma::mma_sync(acc, x, w, acc);
        }
        __syncthreads();
    }
    // All readers of sx/sw have finished; use the same storage for coalesced, bounds-checked output writes.
    float* tile = reinterpret_cast<float*>(storage);
    wmma::store_matrix_sync(tile + wm * 16 * BN + wn * 16, acc, BN, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < BM * BN; i += THREADS) {
        const int m = i / BN, n = i % BN, local_row = m0 + m;
        if (local_row < end - begin && n0 + n < N)
            a.out[(size_t) (begin + local_row - a.first_row) * a.ld_out + n0 + n] = tile[i];
    }
#endif
}

__global__ void hidden_rows(Group a, __half* hidden) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) a.total_rows * a.n_ff) return;
    const int col = (int) (i % a.n_ff);
    const float* row = a.out + (i / a.n_ff) * a.ld_out;
    const float g = fminf(row[col], a.swiglu_limit);
    const float u = fminf(fmaxf(row[a.n_ff + col], -a.swiglu_limit), a.swiglu_limit);
    hidden[i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
}

template<bool DOWN, bool TILE> void launch(const Group& a, const __half* hidden, cudaStream_t stream) {
    const int type = DOWN ? a.down_type : a.gu_type, N = DOWN ? a.n_embd : 2 * a.n_ff;
    const dim3 grid(((unsigned) N + BN - 1) / BN, ((unsigned) a.max_rows + BM - 1) / BM, a.n_experts);
    switch (type) {
        case 16: product<16, DOWN, TILE><<<grid, THREADS, SMEM, stream>>>(a, hidden); break;
        case 17: product<17, DOWN, TILE><<<grid, THREADS, SMEM, stream>>>(a, hidden); break;
        case 29: product<29, DOWN, TILE><<<grid, THREADS, SMEM, stream>>>(a, hidden); break;
    }
}
} // namespace

bool available() {
    int device = 0, major = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8;
}
bool supported(const Group& a) {
    const size_t need = scratch_bytes(a.total_rows, a.n_ff);
    if (a.layout < 0 || a.layout > 1 || !supported_type(a.gu_type) || !supported_type(a.down_type) || a.n_embd <= 0 || a.n_ff <= 0 ||
        a.n_embd % 256 || a.n_ff % 256 || a.n_ff > a.n_embd / 2 || a.n_experts < 1 || a.n_experts > 65535 ||
        a.max_rows < 1 || a.max_rows > a.total_rows || a.first_row < 0 || a.total_rows > INT32_MAX - a.first_row ||
        a.max_rows > 65535 * BM || a.ld_x < a.n_embd || a.ld_out < a.n_embd ||
        !a.weights || !a.bounds || !a.row_tokens || !a.x || !a.out || !need ||
        (need / 2 + 255) / 256 > INT32_MAX ||
        a.expert_stride > SIZE_MAX / (size_t) a.n_experts ||
        (reinterpret_cast<uintptr_t>(a.bounds) & 3) || (reinterpret_cast<uintptr_t>(a.row_tokens) & 3) ||
        (reinterpret_cast<uintptr_t>(a.x) & 3) || (reinterpret_cast<uintptr_t>(a.out) & 3) ||
        (reinterpret_cast<uintptr_t>(a.weights) & 1) || (a.up_offset & 1) || (a.down_offset & 1) ||
        (a.expert_stride & 1) || !(a.swiglu_limit > 0)) return false;
    const size_t gu_bytes = (size_t) a.n_ff * (a.n_embd / 256) * block_bytes(a.gu_type);
    const size_t down_bytes = (size_t) a.n_embd * (a.n_ff / 256) * block_bytes(a.down_type);
    return a.up_offset >= gu_bytes && a.up_offset <= a.expert_stride && a.down_offset <= a.expert_stride &&
        gu_bytes <= a.expert_stride - a.up_offset && a.down_offset >= a.up_offset + gu_bytes &&
        down_bytes <= a.expert_stride - a.down_offset;
}
Status run(const Group& a, uint16_t* hidden_scratch, size_t hidden_bytes, void* stream) {
    const size_t need = scratch_bytes(a.total_rows, a.n_ff);
    if (!supported(a) || !hidden_scratch || hidden_bytes < need ||
        (reinterpret_cast<uintptr_t>(hidden_scratch) & 1)) return Status::unsupported;
    // H16 must survive every down CTA. Reject overlapping output/scratch ranges before launching gate/up.
    const uintptr_t out = reinterpret_cast<uintptr_t>(a.out), scratch = reinterpret_cast<uintptr_t>(hidden_scratch);
    const size_t out_bytes = ((size_t) (a.total_rows - 1) * a.ld_out + a.n_embd) * sizeof(float);
    if (out > UINTPTR_MAX - out_bytes || scratch > UINTPTR_MAX - need ||
        (out < scratch + need && scratch < out + out_bytes)) return Status::unsupported;
    if (cudaPeekAtLastError() != cudaSuccess) return Status::failed;
    if (!available()) return cudaPeekAtLastError() == cudaSuccess ? Status::unsupported : Status::failed;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* hidden = reinterpret_cast<__half*>(hidden_scratch);
    if (a.layout == 1) launch<false, true>(a, hidden, s); else launch<false, false>(a, hidden, s);
    if (cudaPeekAtLastError() != cudaSuccess) return Status::failed;
    hidden_rows<<<(unsigned) (((size_t) a.total_rows * a.n_ff + 255) / 256), 256, 0, s>>>(a, hidden);
    if (cudaPeekAtLastError() != cudaSuccess) return Status::failed;
    if (a.layout == 1) launch<true, true>(a, hidden, s); else launch<true, false>(a, hidden, s);
    return cudaPeekAtLastError() == cudaSuccess ? Status::submitted : Status::failed;
}
#else
bool available() { return false; }
bool supported(const Group&) { return false; }
Status run(const Group&, uint16_t*, size_t, void*) { return Status::unsupported; }
#endif
} // namespace mantic::kernels::native_f16
