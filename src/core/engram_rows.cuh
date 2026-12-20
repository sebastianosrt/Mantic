#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mantic::core::engram_detail {
// The Engram tables' rows the prompt path reads: 256 values a row, as ggml stores them. A chunk's rows are
// deduplicated on the host, uploaded as the table's own bytes and expanded here to the GEMM's FP16 inputs - the
// value ggml's to_float gives, rounded to nearest even (tests/cuda/engram_rows_test.cu holds each to it exactly).
// A logical row selects one compact row through the map; -1 is the image zero row.
inline constexpr int kRowsIq4nl = 20, kRowsQ5k = 13, kRowsQ6k = 14;

// The bytes of one 256-value row in a format the prompt path reads; 0: a format it does not.
constexpr int engram_row_bytes(int ggml_type) {
    return ggml_type == kRowsIq4nl ? 144 : ggml_type == kRowsQ5k ? 176 : ggml_type == kRowsQ6k ? 210 : 0;
}
inline constexpr int kRowBytesMax = 210;

// IQ4_NL: eight blocks of 32 values, each a half scale and 16 bytes of 4-bit codes (ggml dequantize_row_iq4_nl).
__global__ void iq4nl_rows_kernel(const uint8_t* raw, const int* map, int rows, uint16_t* out) {
    const int r = blockIdx.x, c = threadIdx.x;
    if (r >= rows || c >= 256) return;
    const int uid = map[r];
    if (uid < 0) { out[(size_t) r * 256 + c] = 0; return; }
    const uint8_t* b = raw + (size_t) uid * 144 + (c / 32) * 18;
    const unsigned short db = (unsigned short) b[0] | ((unsigned short) b[1] << 8);
    const int code = (b[2 + (c & 15)] >> ((c & 16) ? 4 : 0)) & 15;
    constexpr int value[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const float v = __half2float(__ushort_as_half(db)) * (float) value[code];
    out[(size_t) r * 256 + c] = __half_as_ushort(__float2half_rn(v));
}

// Q5_K: one 176-byte block. Each group of 32 has a 6-bit scale and minimum.
// The high bit of each code lives in qh, shared across the eight groups.
__global__ void q5k_rows_kernel(const uint8_t* raw, const int* map, int rows, uint16_t* out) {
    const int r = blockIdx.x, c = threadIdx.x;
    if (r >= rows || c >= 256) return;
    const int uid = map[r];
    if (uid < 0) { out[(size_t) r * 256 + c] = 0; return; }
    const uint8_t* b = raw + (size_t) uid * 176;
    const int group = c / 32, lane = c % 32;
    const uint8_t* sc = b + 4;
    const int scale = group < 4 ? sc[group] & 63 : (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4);
    const int minval = group < 4 ? sc[group + 4] & 63 : (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4);
    const int low = b[48 + (group / 2) * 32 + lane];
    const int code = ((group & 1) ? low >> 4 : low & 15) | (((b[16 + lane] >> group) & 1) << 4);
    const float d = __half2float(__ushort_as_half(b[0] | (b[1] << 8)));
    const float dmin = __half2float(__ushort_as_half(b[2] | (b[3] << 8)));
    const float v = d * scale * code - dmin * minval;
    out[(size_t) r * 256 + c] = __half_as_ushort(__float2half_rn(v));
}

// Q6_K: one block of 256 values - ql[128] the codes' low 4 bits, qh[64] their high 2, scales[16] an int8 a group of
// 16, d a half - in two halves of 128, each four quarters of 32 that share its ql / qh bytes (ggml
// dequantize_row_q6_K; the same expression as dequant_k_f16_kernel<14> in kernels/cuda/dequant_bf16.cu). The value
// is d * scale * (code - 32), the two products in that order: ggml's own, and the order decides the last bit.
__global__ void q6k_rows_kernel(const uint8_t* raw, const int* map, int rows, uint16_t* out) {
    const int r = blockIdx.x, c = threadIdx.x;
    if (r >= rows || c >= 256) return;
    const int uid = map[r];
    if (uid < 0) { out[(size_t) r * 256 + c] = 0; return; }
    const uint8_t* b = raw + (size_t) uid * 210;
    const int half = c / 128, quarter = (c % 128) / 32, l = c % 32;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + 128 + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half;
    const unsigned short db = (unsigned short) b[208] | ((unsigned short) b[209] << 8);
    const int low = quarter & 1 ? ql[l + 32] : ql[l];
    const int code = (quarter & 2 ? low >> 4 : low & 0xF) | (((qh[l] >> (2 * quarter)) & 3) << 4);
    const float d = __half2float(__ushort_as_half(db));
    const float scaled = d * (float) sc[l / 16 + 2 * quarter];
    const float v = scaled * (float) (code - 32);
    out[(size_t) r * 256 + c] = __half_as_ushort(__float2half_rn(v));
}

// rows logical rows of `ggml_type` (compact rows `raw`, `map` a logical row) -> out, 256 FP16 values a row
inline cudaError_t engram_rows_f16(int ggml_type, const uint8_t* raw, const int* map, int rows, uint16_t* out,
                                   cudaStream_t stream) {
    if (rows <= 0) return cudaGetLastError();
    if (ggml_type == kRowsIq4nl) iq4nl_rows_kernel<<<rows, 256, 0, stream>>>(raw, map, rows, out);
    else if (ggml_type == kRowsQ5k) q5k_rows_kernel<<<rows, 256, 0, stream>>>(raw, map, rows, out);
    else if (ggml_type == kRowsQ6k) q6k_rows_kernel<<<rows, 256, 0, stream>>>(raw, map, rows, out);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
} // namespace mantic::core::engram_detail
