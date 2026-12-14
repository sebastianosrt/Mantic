#include "prefill/expert_projection.hpp"
#include "kernels/cuda/dequant_bf16.hpp"
#include "kernels/cuda/row_conversion.hpp"
#include "kernels/cuda/batch.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mantic::prefill::projection {
namespace {
bool iq2(int type) { return type == 16 || type == 17; }
bool aligned(const void* p, size_t n) { return p && (uintptr_t) p % n == 0; }
bool overlaps(const void* a, size_t na, const void* b, size_t nb) {
    const uintptr_t pa = (uintptr_t) a, pb = (uintptr_t) b;
    if (na > UINTPTR_MAX - pa || nb > UINTPTR_MAX - pb) return true;
    return na && nb && pa < pb + nb && pb < pa + na;
}
bool cuda_ok() { return cudaPeekAtLastError() == cudaSuccess; }
} // namespace

bool supported(const Expert& a) {
    if (!((a.gu_type == 29 && iq2(a.down_type)) || (iq2(a.gu_type) && a.down_type == 29)) ||
        !mmq::built() || a.n_embd != 5120 || a.n_ff != 2304 || a.rows < 0 || a.rows > 32768 ||
        a.first_row < 0 || a.first_row > INT32_MAX - a.rows || a.ld_x < a.n_embd ||
        a.input_rows <= 0 || a.rows > a.input_rows ||
        a.gu_chunk_rows <= 0 || a.down_chunk_rows < 0 || std::isnan(a.swiglu_limit) || a.swiglu_limit <= 0 ||
        !aligned(a.weights, 16) || !aligned(a.x, 4) || !aligned(a.out, 4) || !aligned(a.w16, 2) ||
        !aligned(a.row_tokens, 4) || !aligned(a.bounds, 4) || !aligned(a.identity, 4)) return false;
    // MMQ's write-back computes ids_dst[j] * stride in signed 32-bit arithmetic.
    // Production bounds fit T * top_k; do not advertise arbitrary absolute row offsets as supported.
    if (a.first_row > INT32_MAX / a.n_embd - a.rows) return false;
    const size_t up = mmq::matrix_bytes(a.gu_type, a.n_ff, a.n_embd);
    const size_t dn = mmq::matrix_bytes(a.down_type, a.n_embd, a.n_ff);
    if (a.up_offset != up || a.down_offset < 2 * up || a.down_offset % 16 ||
        a.down_offset > a.weight_bytes || dn > a.weight_bytes - a.down_offset) return false;
    if (a.identity_elems < (size_t) a.first_row + a.rows + identity_padding ||
        a.identity_elems > SIZE_MAX / sizeof(int32_t)) return false;
    const size_t w = (size_t) a.n_embd * a.n_ff * (a.gu_type == 29 ? 2 : 1);
    const size_t one_row = a.gu_type == 29 ? a.n_embd : a.n_ff;
    if (a.w16_elems < w + one_row || a.w16_elems > SIZE_MAX / sizeof(uint16_t)) return false;
    const bool gu_mmq = iq2(a.gu_type);
    void* q = gu_mmq ? a.xq : a.hq;
    const size_t qbytes = gu_mmq ? a.xq_bytes : a.hq_bytes;
    const size_t needed = mmq::q8_bytes(a.rows, gu_mmq ? a.n_embd : a.n_ff);
    if (!aligned(q, 16) || qbytes < needed) return false;
    const size_t ob = (size_t) a.rows * a.n_embd * sizeof(float), wb = a.w16_elems * sizeof(uint16_t);
    if ((size_t) a.input_rows > SIZE_MAX / sizeof(float) / (size_t) a.ld_x) return false;
    const size_t xb = (size_t) a.input_rows * a.ld_x * sizeof(float);
    // GU/output alias deliberately; FP16 and Q8 scratch must remain separate from that expanding output.
    if (overlaps(a.out, ob, a.w16, wb) || overlaps(a.out, ob, q, qbytes) ||
        overlaps(a.w16, wb, q, qbytes) || overlaps(a.weights, a.weight_bytes, a.out, ob) ||
        overlaps(a.weights, a.weight_bytes, a.w16, wb) || overlaps(a.weights, a.weight_bytes, q, qbytes) ||
        overlaps(a.x, xb, a.out, ob) || overlaps(a.x, xb, a.w16, wb) || overlaps(a.x, xb, q, qbytes)) return false;
    // MMQ reads bounds/identity after GU is written; route IDs may be read by several FP16 GU chunks.
    for (const auto& index : {std::make_pair(a.bounds, (size_t) 2),
                              std::make_pair(a.identity, a.identity_elems),
                              std::make_pair(a.row_tokens, (size_t) a.rows)}) {
        const size_t bytes = index.second * sizeof(int32_t);
        if (overlaps(index.first, bytes, a.out, ob) || overlaps(index.first, bytes, a.w16, wb) ||
            overlaps(index.first, bytes, q, qbytes)) return false;
    }
    return true;
}

Status run(const Expert& a, mmq::Context& context, void* blas_handle, void* stream) {
    if (!supported(a) || !blas_handle) return Status::unsupported;
    if (!a.rows) return Status::submitted;
    // Do not clear pre-existing CUDA errors; the caller must observe a failed request.
    if (!cuda_ok()) return Status::failed;
    const auto s = (cudaStream_t) stream;
    const auto blas = (cublasHandle_t) blas_handle;
    const int E = a.n_embd, F = a.n_ff;
    const float one = 1.f, zero = 0.f;
    float* const gu = a.out;
    const auto product = [&](int type, const void* weights, int nr, int nc, const void* q, float* out, int ld) {
        mmq::Product p;
        p.w = weights; p.type = type; p.w_rows = nr; p.w_cols = nc;
        p.expert_bytes = a.weight_bytes; p.n = 1;
        p.xq = (const uint8_t*) q - (size_t) a.first_row * mmq::q8_block_bytes();
        p.bounds = a.bounds; p.ids = a.identity;
        p.total_rows = p.max_rows = a.rows;
        p.dst = out - (size_t) a.first_row * ld; p.ld_dst = ld;
        return p;
    };
    const bool gu_mmq = iq2(a.gu_type);
    const bool fused = gu_mmq && a.fused_glu && mmq::glu_supported(a.gu_type, F);
    if (gu_mmq) {
        mmq::quantize(a.x, a.row_tokens, a.xq, a.gu_type, E, a.ld_x, a.rows, s);
        const auto p = product(a.gu_type, a.weights, 2 * F, E, a.xq, gu, 2 * F);
        if (fused) context.run_glu(p, a.swiglu_limit, s);
        else context.run(p, s);
    } else {
        const size_t w = (size_t) 2 * F * E;
        const int chunk = (int) std::min<size_t>(a.gu_chunk_rows, (a.w16_elems - w) / E);
        mantic::kernels::dequant_f16(a.gu_type, a.weights, 0, F, E, a.w16, s);
        mantic::kernels::dequant_f16(a.gu_type, a.weights + a.up_offset, 0, F, E, a.w16 + (size_t) F * E, s);
        uint16_t* const x16 = a.w16 + w;
        for (int r = 0; r < a.rows; r += chunk) {
            const int n = std::min(chunk, a.rows - r);
            mantic::kernels::row_conversion::to_f16(a.x, a.ld_x, a.row_tokens + r, n, E, x16, s);
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, n, E, &one, a.w16, CUDA_R_16F, E,
                             x16, CUDA_R_16F, E, &zero, gu + (size_t) r * 2 * F, CUDA_R_32F, 2 * F,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return Status::failed;
        }
    }
    if (!cuda_ok()) return Status::failed;
    if (!fused) mantic::kernels::batch::swiglu_rows(gu, gu, a.rows, F, a.swiglu_limit, s, 2 * F);
    if (iq2(a.down_type)) {
        // Quantize every hidden row before down can overwrite compact 2F-wide GU with E-wide outputs.
        mmq::quantize(gu, nullptr, a.hq, a.down_type, F, 2 * F, a.rows, s);
        context.run(product(a.down_type, a.weights + a.down_offset, E, F, a.hq, a.out, E), s);
    } else {
        const size_t w = (size_t) E * F;
        size_t cap = std::min<size_t>(a.rows, (a.w16_elems - w) / F);
        if (a.down_chunk_rows) cap = std::min<size_t>(cap, a.down_chunk_rows);
        const int chunk = (int) cap;
        mantic::kernels::dequant_f16(a.down_type, a.weights + a.down_offset, 0, E, F, a.w16, s);
        uint16_t* const h16 = a.w16 + w;
        // Output rows are wider than GU. Reverse traversal preserves unread GU in earlier chunks.
        for (int r = (a.rows - 1) / chunk * chunk; r >= 0; r -= chunk) {
            const int n = std::min(chunk, a.rows - r);
            mantic::kernels::row_conversion::to_f16(gu + (size_t) r * 2 * F, 2 * F, nullptr, n, F, h16, s);
            if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, F, &one, a.w16, CUDA_R_16F, F,
                             h16, CUDA_R_16F, F, &zero, a.out + (size_t) r * E, CUDA_R_32F, E,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return Status::failed;
        }
    }
    return cuda_ok() ? Status::submitted : Status::failed;
}
} // namespace mantic::prefill::projection
