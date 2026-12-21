// Derived from Strata ncx 5e99cab09, Copyright (c) 2026 Niko1221 and the Strata contributors.
// SPDX-License-Identifier: MIT. Mantic subset for CUDA DMTP-5.
#pragma once

namespace mantic::nemo::mtp {
struct ExpDesc {
    const uint8_t* base;  // device pointer to the expert slab (w1 at +0, w2 at +w2off)
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // bit0 w1 fwht128, bit1 w2 fwht128
};
struct MtpRingMeta {
    int32_t pos;      // logical position of row 0 being written / queried
    int32_t pos_lo;   // lowest valid logical position in ring
    int32_t n_tiles;  // active 32-row tiles in proxy head
    int32_t token;
};
struct MtpActBlk32 {
    int32_t qw[8];    // 32 symmetric int8 quantized activations
    float d;          // amax / 127
    float s;          // d * sum(q)
};
struct MtpProxyResult {
    int32_t tok;      // best rescored candidate in the draft shortlist
    float prob;       // calibrated top-1 softmax probability
    float logit;      // exact logit of best token
    int32_t row;      // proxy row index
};
struct MtpLmHeadView {
    int code = 0;                // DC_S8 or 0 (BF16)
    const int8_t* q = nullptr;   // S8_K
    const float* sc = nullptr;   // S8_K
    const __nv_bfloat16* bf = nullptr; // BF16
};
__device__ __forceinline__ uint4 ncx_ldcs_u4(const uint4* p) { return __ldcs(p); }
enum : int { DC_S3 = 3, DC_S4 = 4, DC_S6 = 6, DC_E8P = 7, DC_S8 = 8, DC_MX = 9 };
// UE8M0 block scale: 2^(e-127); the pack defines e == 255 as 0 (not NaN / inf)
__device__ __forceinline__ float ue8m0_f(int e) { return e == 255 ? 0.0f : ldexpf(1.0f, e - 127); }
__host__ __device__ __forceinline__ int sb_bytes(int code) {
    switch (code) {
        case DC_E8P: return 70;
        case DC_S3: return 102;
        case DC_S4: return 134;
        case 5: return 166;
        case DC_S6: return 198;
        case DC_S8: return 262;
        default: return 0;
    }
}

__device__ __forceinline__ float ld_half_le(const uint8_t* p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(u));
}
struct SbRaw {
    float eff;
    uint32_t a, b, c;
};
// phase 1: header + payload (independent global loads)
__device__ __forceinline__ void sb_load1(int code, const uint8_t* base, int rows, int K, int row, int sbi, int lane, SbRaw& r) {
    if (code == DC_MX) {
        const uint8_t* p0 = base + (size_t)row * (K >> 1) + (size_t)sbi * 128;
        const uint8_t* sc = base + (size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8;
        r.a = *reinterpret_cast<const uint32_t*>(p0 + lane * 4);
        r.eff = ue8m0_f((int)sc[lane >> 2]);
        return;
    }
    const uint8_t* sb = base + ((size_t)row * (K >> 8) + (size_t)sbi) * (size_t)sb_bytes(code);
    r.eff = ld_half_le(sb) * ((float)sb[2 + (lane >> 3)] * (1.0f / 255.0f));
    r.a = *reinterpret_cast<const uint16_t*>(sb + 6 + 2 * lane);
    r.b = (code == DC_S3) ? (uint32_t)sb[70 + lane] : 0u;
}
// phase 2: dependent gather (E8P magnitude table)
__device__ __forceinline__ void sb_load2(int code, SbRaw& r, const uint8_t* e8p) {
    if (code == DC_E8P) {
        const uint2 tv = *reinterpret_cast<const uint2*>(e8p + (r.a & 255u) * 8);
        r.b = tv.x;
        r.c = tv.y;
    }
}
// Normalised 128-point Walsh-Hadamard transform of 128 values held by one warp (lane owns elements 4*lane .. 4*lane+3)
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);  // nc-fastmtp: never contracted into the transform's first add (fma(r, r, x)), so fused and unfused paths round alike
}
// ncx_sm86_experts.cuh - int8 (dp4a) routed-expert kernels for the Ampere class (nc-sm86 lane). Included by ncx_kernels.cu.
//
// Why: on the RTX 3090 the float expert kernels (k_expert_w1 / k_expert_w2) run at 140-200 GB/s of weight bytes against a
// 700-800 GB/s stream bound, and their time scales with the pair count (ALU / issue bound, not latency bound): every weight costs an
// int->float convert (quarter rate), a select and an FMA. Here the activation (latent z, then relu^2 of the first matrix) is
// quantised once per 128-block (to 16 bits split in two int8 planes, or to int8 alone), the weights are decoded to packed int8 and
// dotted with dp4a (4 MACs per instruction), and one int->float convert + one FMA is paid per 8 weights instead of per weight.
//
//   MXFP4 : 4 nibbles -> 4 int8 (2 x E2M1) with two PRMT lookups. The PRMT decode idea is alesha-pro's
//           (nc_mxfp4_decode_sm86.cuh of the fork branch mistral5-nano-sm86, commit 347f7427e6, MIT); the constants below were
//           re-derived and are checked by the per-pair comparison in `ncx kbench`.
//   S3_K  : signed bytes 2q-7 from a 4096-entry shared-memory table indexed by (4 low-2-bit fields, 4 high bits).
//   E8P   : lattice magnitudes (0..4) from the pack's table, signs with dp4a(m,x) - 2 dp4a(m & signmask, x).
//   Epilogue of the first matrix: relu^2 (+ FWHT128 when the second matrix is rotated) + quantisation, written once per pair,
//   so the second matrix does not recompute 4096 tanh per block.
//   mode 2 (X16): x = hi * 256 + lo with both planes int8 (balanced split), two dp4a chains, no activation rounding noise to speak of;
//   mode 1: int8 activation (per-pair relL2 about 1.5% against the float path, mode 2: see kbench).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
// MXFP4 PRMT decode idea: Copyright (c) 2026 alesha-pro, MIT.
#pragma once

#define NCX_STR_(x) #x
#define NCX_STR(x) NCX_STR_(x)
#ifndef NCX_W1G_UNROLL
#define NCX_W1G_UNROLL 1  // sp-moe experiment: row groups of the first matrix kept in flight together (1 = one group at a time)
#endif
#ifndef NCX_W2S_UNROLL
#define NCX_W2S_UNROLL 1  // sp-moe experiment: superblock quads of the second matrix
#endif
namespace sm86q {

// 4 E2M1 nibbles (low 16 bits of x) -> 4 packed int8 holding 2 * value. Per byte: p = prmt of the positive magnitudes {0,1,2,3,4,6,8,12}
// (PRMT sign-replicate mode, selector bit 3, yields 0 for negative nibbles); n = the same table in offset form (0x80 - v) selected for
// negative nibbles only (the selector is flipped by xor 0x8888); y = p | n; bit 7 of the negative bytes comes from bit 6 of y.
#if defined(STRATA_USE_HIP)
// AMD: v_perm_b32 through __byte_perm + a SWAR sign flip (ncx_codec.cuh e2m1x2_4): the same 4 x (2 * E2M1) int8 values
__device__ __forceinline__ int mx4_i8(uint32_t x) { return (int)e2m1x2_4(x); }
#else
__device__ __forceinline__ int mx4_i8(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        " prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        " or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d)
        : "r"(x));
    return (int)d;
}
#endif

// Quantise 4 floats per lane of one 128-block (a whole warp). X16: 16-bit value q = x * 32512 / max split as q = hi * 256 + lo with
// hi, lo in [-128, 127] (hi plane returned in wh, lo plane in wl); else int8 (q in [-127, 127], wl unused).
template <bool X16>
__device__ __forceinline__ void quant128(const float (&v)[4], float& scale, uint32_t& wh, uint32_t& wl) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    constexpr float QMAX = X16 ? 32512.0f : 127.0f;
    scale = m > 0.f ? m * (1.0f / QMAX) : 1.0f;
    const float inv = m > 0.f ? QMAX / m : 0.f;
    wh = 0;
    wl = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-(int)QMAX, min((int)QMAX, q));
        if constexpr (X16) {
            const int hi = (q + 128) >> 8;
            const int lo = q - hi * 256;
            wh |= (uint32_t)(hi & 255) << (8 * i);
            wl |= (uint32_t)(lo & 255) << (8 * i);
        } else {
            wh |= (uint32_t)(q & 255) << (8 * i);
        }
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; adding signed v never overflows the mantissa,
// yielding bit-exact (float)v using full-rate ops instead of quarter-rate I2F on sm_86.
__device__ __forceinline__ float i2f_fast(int v) {
    return __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.0f;
}

// S3_K table: index = (low 8 bits: 4 two-bit fields) | (4 high bits) << 8 -> 4 signed bytes 2q-7, q = field + 4 * highbit
__device__ __forceinline__ void init_s3_lut(uint32_t* lut) {
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        uint32_t w = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = ((i >> (2 * k)) & 3) + 4 * ((i >> (8 + k)) & 1);
            w |= (uint32_t)((2 * q - 7) & 255) << (8 * k);
        }
        lut[i] = w;
    }
}

// integer dot of one 8-weight unit (S3_K / E8P superblock layouts) with two packed activation words
template <int C>
__device__ __forceinline__ int unit_int(const SbRaw& r, int x0, int x1, const uint32_t* lut) {
    if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t S0 = ((sg & 15u) * 0x00204081u & 0x01010101u) * 255u, S1 = (((sg >> 4) & 15u) * 0x00204081u & 0x01010101u) * 255u;
        int d = __dp4a((int)r.b, x0, 0);
        d = __dp4a((int)r.c, x1, d);
        int n = __dp4a((int)(r.b & S0), x0, 0);
        n = __dp4a((int)(r.c & S1), x1, n);
        return d - 2 * n;
    } else {
        const uint32_t i0 = (r.a & 0xFFu) | ((r.b & 0xFu) << 8), i1 = ((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8);
        int s = __dp4a((int)lut[i0], x0, 0);
        return __dp4a((int)lut[i1], x1, s);
    }
}
template <int C, bool X16>
__device__ __forceinline__ float unit_val(const SbRaw& r, int2 xh, int2 xl, const uint32_t* lut) {
    const float sh = i2f_fast(unit_int<C>(r, xh.x, xh.y, lut));
    float fs = sh;
    if constexpr (X16) fs = fmaf(sh, 256.0f, i2f_fast(unit_int<C>(r, xl.x, xl.y, lut)));
    return fs * (C == DC_S3 ? 0.5f * r.eff : r.eff);
}
template <bool X16>
__device__ __forceinline__ float mx_val(uint32_t w, int2 xh, int2 xl, uint32_t e) {
    const int m0 = mx4_i8(w), m1 = mx4_i8(w >> 16);
    int s = __dp4a(m0, xh.x, 0x4B400000);
    s = __dp4a(m1, xh.y, s);
    float fs = __uint_as_float((uint32_t)s) - 12582912.0f;
    if constexpr (X16) {
        int t = __dp4a(m0, xl.x, 0x4B400000);
        t = __dp4a(m1, xl.y, t);
        fs = fmaf(fs, 256.0f, __uint_as_float((uint32_t)t) - 12582912.0f);
    }
    return fs * (e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23));  // the pack defines UE8M0 255 as 0 (not inf)
}

// ------------------------------------------------------------------------------------------------
// First matrix: block = 128 rows of one pair (8 warps x 16 rows, 4 rows per step). Epilogue: relu^2 (+FWHT128 when the second
// matrix is rotated), quantisation of the 128 outputs -> aq[p][plane][chunk*128 ..], scale -> as[p][chunk].
// aq layout per pair: 8192 bytes, hi plane at 0, lo plane at 4096 (X16 only).
// ------------------------------------------------------------------------------------------------
template <int C, bool X16>
__device__ __forceinline__ void w1_group(const ExpDesc& d, int r0, int lane, const int2 (&xh)[3], const int2 (&xlo)[3], const float (&xl)[3],
                                         const uint8_t* e8p, const uint32_t* lut, float (&acc)[4]) {
    constexpr int ROWS = 4096, COLS = 768;
    if constexpr (C == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        uint32_t wv[4][3], ev[4][3];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                wv[j][it] = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
                ev[j][it] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
            }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = 0.f;
            #pragma unroll
            for (int it = 0; it < 3; ++it) a = fmaf(mx_val<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
            acc[j] = a;
        }
    } else {
        SbRaw rr[4][COLS / 256];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(C, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load2(C, rr[j][sbi], e8p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = 0.f;
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) a = fmaf(unit_val<C, X16>(rr[j][sbi], xh[sbi], xlo[sbi], lut), xl[sbi], a);
            acc[j] = a;
        }
    }
}

// sp-micro: MXFP4 first matrix, weight words / UE8M0 scales of one 4-row group (the loads of w1_group's MX branch, split out so the next
// group's words can be requested before the current group is multiplied, and the first group's before the activation prologue)
__device__ __forceinline__ void w1_mx_load(const ExpDesc& d, int r0, int lane, uint32_t (&wv)[4][3], uint32_t (&ev)[4][3]) {
    constexpr int ROWS = 4096, COLS = 768;
    const uint8_t* wb = d.base;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            wv[j][it] = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
            ev[j][it] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
        }
}

template <bool X16>
__global__ void __launch_bounds__(256) k_w1q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                             const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float clamp_scale,
                                             int8_t* __restrict__ aq, float* __restrict__ asc) {
    constexpr int COLS = 768;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) int8_t xr[X16 ? COLS : 16];
    __shared__ float xsc[6];
    __shared__ __align__(16) float hs[128];
    __shared__ __align__(16) uint32_t lut[4096];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // sp-moe: expert not in the pool (device-side residency table): another launch computes this pair
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (d.c1 == DC_S3) init_s3_lut(lut);
    const int chunk = blockIdx.x;
    // sp-micro: MXFP4 weights do not depend on the activation: request group 0 now, so its DRAM latency overlaps the prologue below
    const bool mx = d.c1 == DC_MX;
    uint32_t wvn[4][3], evn[4][3];
    if (mx) w1_mx_load(d, chunk * 128 + warp * 16, lane, wvn, evn);
    if (warp < COLS / 128) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        quant128<X16>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(xq + warp * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xr + warp * 128 + lane * 4) = wl;
        if (lane == 0) xsc[warp] = sc;
    }
    __syncthreads();
    int2 xh[3], xlo[3];
    float xl[3];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
        if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
        else xlo[it] = make_int2(0, 0);
        xl[it] = xsc[it * 2 + (lane >> 4)];
    }
    if (mx) {
        // software pipeline: the words of group g+1 are in flight while group g is multiplied (same arithmetic, same order)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t wv[4][3], ev[4][3];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int it = 0; it < 3; ++it) { wv[j][it] = wvn[j][it]; ev[j][it] = evn[j][it]; }
            if (g < 3) w1_mx_load(d, chunk * 128 + warp * 16 + (g + 1) * 4, lane, wvn, evn);
            float acc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = 0.f;
                #pragma unroll
                for (int it = 0; it < 3; ++it) a = fmaf(mx_val<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
                acc[j] = a;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum(acc[j]);
                if (lane == 0) hs[warp * 16 + g * 4 + j] = v;
            }
        }
    } else {
        _Pragma(NCX_STR(unroll NCX_W1G_UNROLL))
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 128 + warp * 16 + g * 4;
            float acc[4];
            if (d.c1 == DC_E8P) w1_group<DC_E8P, X16>(d, r0, lane, xh, xlo, xl, e8p, lut, acc);
            else w1_group<DC_S3, X16>(d, r0, lane, xh, xlo, xl, e8p, lut, acc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum(acc[j]);
                if (lane == 0) hs[warp * 16 + g * 4 + j] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        quant128<X16>(v, sc, wh, wl);
        int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
        *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
        if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
    }
}

// ------------------------------------------------------------------------------------------------
// Second matrix: block = 8*RW rows of one pair, a warp owns RW rows and walks the 16 superblocks of each.
// ------------------------------------------------------------------------------------------------
template <int C, int RW, bool X16>
__device__ __forceinline__ void w2_rows(const ExpDesc& d, int r0, int lane, const int8_t* xq, const int8_t* xr, const float* xsc,
                                        const uint8_t* e8p, const uint32_t* lut, float (&acc)[RW]) {
    constexpr int ROWS = 768, COLS = 4096;
    const uint8_t* base = d.base + d.w2off;
    if constexpr (C == DC_MX) {
        const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int i0 = 0; i0 < 16; i0 += 8) {
            uint32_t wv[RW][8], ev[RW][8];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int it = i0 + u;
                    wv[j][u] = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
                    ev[j][u] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
                }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int it = i0 + u;
                const int2 xh = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
                int2 xlo = make_int2(0, 0);
                if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
                const float xl = xsc[it * 2 + (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j] = fmaf(mx_val<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j]);
            }
        }
    } else {
        _Pragma(NCX_STR(unroll NCX_W2S_UNROLL))
        for (int s0 = 0; s0 < 16; s0 += 4) {
            SbRaw rr[RW][4];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load1(C, base, ROWS, COLS, r0 + j, s0 + u, lane, rr[j][u]);
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load2(C, rr[j][u], e8p);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int2 xh = *reinterpret_cast<const int2*>(xq + (s0 + u) * 256 + lane * 8);
                int2 xlo = make_int2(0, 0);
                if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + (s0 + u) * 256 + lane * 8);
                const float xl = xsc[(s0 + u) * 2 + (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j] = fmaf(unit_val<C, X16>(rr[j][u], xh, xlo, lut), xl, acc[j]);
            }
        }
    }
}

// sp-micro: MXFP4 second matrix, the words / scales of 8 superblocks (half of a row) for RW rows, requested without touching the activation
template <int RW>
__device__ __forceinline__ void w2_mx_load(const ExpDesc& d, int r0, int lane, int i0, uint32_t (&wv)[RW][8], uint32_t (&ev)[RW][8]) {
    constexpr int ROWS = 768, COLS = 4096;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int it = i0 + u;
            wv[j][u] = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
            ev[j][u] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
        }
}
template <int RW, bool X16>
__device__ __forceinline__ void w2_mx_mul(int i0, int lane, const int8_t* xq, const int8_t* xr, const float* xsc, const uint32_t (&wv)[RW][8],
                                          const uint32_t (&ev)[RW][8], float (&acc)[RW]) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int it = i0 + u;
        const int2 xh = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
        int2 xlo = make_int2(0, 0);
        if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
        const float xl = xsc[it * 2 + (lane >> 4)];
        #pragma unroll
        for (int j = 0; j < RW; ++j) acc[j] = fmaf(mx_val<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j]);
    }
}

template <int RW, bool X16>
__global__ void __launch_bounds__(256) k_w2q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                             const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
                                             float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) int8_t xr[X16 ? COLS : 16];
    __shared__ float xsc[32];
    __shared__ __align__(16) uint32_t lut[4096];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // see k_w1q
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (d.c2 == DC_S3) init_s3_lut(lut);
    const int r0 = blockIdx.x * (8 * RW) + warp * RW;
    // sp-micro: MXFP4 words of the first half of the rows are requested before the activation is staged and the barrier is passed
    const bool mx = d.c2 == DC_MX;
    uint32_t wa[RW][8], ea[RW][8];
    if (mx) w2_mx_load<RW>(d, r0, lane, 0, wa, ea);
    const int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
    *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + threadIdx.x * 16);
    if constexpr (X16) *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + threadIdx.x * 16);
    if (threadIdx.x < 32) xsc[threadIdx.x] = asc[(size_t)p * 32 + threadIdx.x];
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int j = 0; j < RW; ++j) acc[j] = 0.f;
    if (mx) {
        uint32_t wb[RW][8], eb[RW][8];
        w2_mx_load<RW>(d, r0, lane, 8, wb, eb);  // second half in flight while the first is multiplied
        w2_mx_mul<RW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
        w2_mx_mul<RW, X16>(8, lane, xq, xr, xsc, wb, eb, acc);
    } else if (d.c2 == DC_E8P) w2_rows<DC_E8P, RW, X16>(d, r0, lane, xq, xr, xsc, e8p, lut, acc);
    else w2_rows<DC_S3, RW, X16>(d, r0, lane, xq, xr, xsc, e8p, lut, acc);
    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0) y[(size_t)p * ROWS + r0 + j] = v;
    }
}
}  // namespace sm86q
__global__ void __launch_bounds__(256) k_mtp_router_topk(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    const uint8_t* __restrict__ res_mask,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_wts,
    int E, int K, float routed_scale, int router_mode) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_prob[512];
    __shared__ float s_sel[512];
    __shared__ float s_wmax[8];
    __shared__ int s_widx[8];
    __shared__ int s_chosen_id[16];
    __shared__ float s_chosen_prob[16];

    const bool mask_before = (router_mode == 0) && (res_mask != nullptr);
    const float* row = router_logits + (size_t)t * E;
    for (int e = tid; e < E; e += 256) {
        const bool ok = (!mask_before) || (res_mask[e] != 0);
        if (ok) {
            const float p = 1.0f / (1.0f + expf(-row[e]));
            s_prob[e] = p;
            s_sel[e] = p + router_biases[e];
        } else {
            s_prob[e] = 0.0f;
            s_sel[e] = -3.4e38f;
        }
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        float bv = -3.4e38f;
        int bi = -1;
        for (int e = tid; e < E; e += 256) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && (bi < 0 || e < bi))) {
                bv = v;
                bi = e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wmax[warp] = bv;
            s_widx[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gmax = -3.4e38f;
            int gidx = 0;
            for (int w = 0; w < 8; ++w) {
                const float ov = s_wmax[w];
                const int oi = s_widx[w];
                if (oi >= 0 && (ov > gmax || (ov == gmax && oi < gidx))) {
                    gmax = ov;
                    gidx = oi;
                }
            }
            s_chosen_id[k] = gidx;
            s_chosen_prob[k] = s_prob[gidx];
            s_sel[gidx] = -3.4e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) sum_p += s_chosen_prob[k];
        const float inv = routed_scale / (sum_p + 1e-20f);
        for (int k = 0; k < K; ++k) {
            const int eid = s_chosen_id[k];
            topk_ids[(size_t)t * K + k] = eid;
            const bool keep = (res_mask == nullptr) || (res_mask[eid] != 0);
            topk_wts[(size_t)t * K + k] = keep ? (s_chosen_prob[k] * inv) : 0.0f;
        }
    }
}

void launch_mtp_router_topk(const float* router_logits, const float* router_biases, const uint8_t* res_mask,
                            int32_t* topk_ids, float* topk_wts, int T, int E, int K, float routed_scale,
                            int router_mode, cudaStream_t st) {
    if (T <= 0 || K <= 0) return;
    k_mtp_router_topk<<<T, 256, 0, st>>>(router_logits, router_biases, res_mask, topk_ids, topk_wts, E, K, routed_scale, router_mode);
}

// ------------------------------------------------------------------------------------------------
// 2. Bounded power-of-2 symmetric-INT8 KV ring append (ATT_HD = 256, 1 KV head, NoPE)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mtp_kv_ring_append_i8(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    int8_t* __restrict__ kc_i8,
    int8_t* __restrict__ vc_i8,
    float* __restrict__ ks_f32,
    float* __restrict__ vs_f32,
    const MtpRingMeta* __restrict__ d_meta,
    int pos_imm,
    int W_mtp) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;  // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const int p0 = d_meta ? d_meta->pos : pos_imm;
    const int slot = (p0 + t) & (W_mtp - 1);

    const float kv = __bfloat162float(k[(size_t)t * 256 + d]);
    const float vv = __bfloat162float(v[(size_t)t * 256 + d]);

    float ak = fabsf(kv);
    float av = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, off));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    }

    __shared__ float sk[8], sv[8];
    if (lane == 0) {
        sk[warp] = ak;
        sv[warp] = av;
    }
    __syncthreads();

    if (warp == 0) {
        float bk = (lane < 8) ? sk[lane] : 0.0f;
        float bv = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            bk = fmaxf(bk, __shfl_xor_sync(0xffffffffu, bk, off));
            bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
        }
        if (lane == 0) {
            sk[0] = bk;
            sv[0] = bv;
        }
    }
    __syncthreads();

    const float amax_k = sk[0];
    const float amax_v = sv[0];
    const float ks = (amax_k > 0.0f) ? (amax_k * (1.0f / 127.0f)) : 1.0f;
    const float vs = (amax_v > 0.0f) ? (amax_v * (1.0f / 127.0f)) : 1.0f;
    const float iks = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
    const float ivs = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;

    int qk = __float2int_rn(kv * iks);
    int qv = __float2int_rn(vv * ivs);
    qk = max(-127, min(127, qk));
    qv = max(-127, min(127, qv));

    kc_i8[(size_t)slot * 256 + d] = (int8_t)qk;
    vc_i8[(size_t)slot * 256 + d] = (int8_t)qv;
    if (d == 0) {
        ks_f32[slot] = ks;
        vs_f32[slot] = vs;
    }
}

void launch_mtp_kv_ring_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                               int8_t* kc_i8, int8_t* vc_i8, float* ks_f32, float* vs_f32,
                               const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp, cudaStream_t st) {
    if (N <= 0) return;
    k_mtp_kv_ring_append_i8<<<N, 256, 0, st>>>(k, v, kc_i8, vc_i8, ks_f32, vs_f32, d_meta, pos_imm, W_mtp);
}

// ------------------------------------------------------------------------------------------------
// 3. Dense 16:1 NoPE INT8-KV MQA ring attention (split-KV + combine)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_mtp_mqa_ring_i8(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ kc_i8,
    const int8_t* __restrict__ vc_i8,
    const float* __restrict__ ks_f32,
    const float* __restrict__ vs_f32,
    const MtpRingMeta* __restrict__ d_meta,
    int pos_imm,
    int pos_lo_imm,
    int W_mtp,
    int n_splits,
    float* __restrict__ split_o,
    float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ out) {
    constexpr int HEADS = 16;
    constexpr int HD = 256;
    constexpr int BK = 16;
    constexpr float INV_SQRT_HD = 0.0625f;  // 1 / sqrt(256)

    const int sp = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int h = tid >> 5;     // 0..15 (one warp per query head)
    const int lane = tid & 31;  // 0..31 (8 dims per lane)

    const int p0 = d_meta ? d_meta->pos : pos_imm;
    const int p_lo = d_meta ? d_meta->pos_lo : pos_lo_imm;
    const int q_pos = p0 + t;
    const int hi = q_pos + 1;
    int lo = hi - W_mtp;
    if (p_lo > lo) lo = p_lo;
    if (lo > q_pos) lo = q_pos;
    const int total_kv = hi - lo;

    const int per = (total_kv + n_splits - 1) / n_splits;
    const int s_beg = sp * per;
    const int s_end = min(total_kv, s_beg + per);

    if (s_beg >= s_end) {
        if (n_splits > 1 && lane == 0) {
            const size_t ml_off = ((size_t)t * n_splits + sp) * HEADS * 2 + h * 2;
            split_ml[ml_off + 0] = -3.4e38f;
            split_ml[ml_off + 1] = 0.0f;
        }
        return;
    }

    float qr[8];
    const __nv_bfloat16* q_ptr = q + (((size_t)t * HEADS + h) * HD) + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) qr[j] = __bfloat162float(q_ptr[j]) * INV_SQRT_HD;

    float m_i = -3.4e38f;
    float l_i = 0.0f;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) int8_t sm_k[BK][HD];
    __shared__ __align__(16) int8_t sm_v[BK][HD];
    __shared__ float sm_ks[BK];
    __shared__ float sm_vs[BK];

    const int ld_r = tid >> 5;        // 0..15
    const int ld_c = (tid & 31) * 8;  // 0..248

    for (int base = s_beg; base < s_end; base += BK) {
        const int count = min(BK, s_end - base);
        if (ld_r < count) {
            const int slot = (lo + base + ld_r) & (W_mtp - 1);
            *reinterpret_cast<int2*>(&sm_k[ld_r][ld_c]) = *reinterpret_cast<const int2*>(kc_i8 + (size_t)slot * HD + ld_c);
            *reinterpret_cast<int2*>(&sm_v[ld_r][ld_c]) = *reinterpret_cast<const int2*>(vc_i8 + (size_t)slot * HD + ld_c);
            if ((tid & 31) == 0) {
                sm_ks[ld_r] = ks_f32[slot];
                sm_vs[ld_r] = vs_f32[slot];
            }
        }
        __syncthreads();

        for (int r = 0; r < count; ++r) {
            const int2 kw = *reinterpret_cast<const int2*>(&sm_k[r][lane * 8]);
            const int8_t* kb = reinterpret_cast<const int8_t*>(&kw);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], (float)kb[j], dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

            const float score = dot * sm_ks[r];
            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i > -3.0e38f) ? __expf(m_i - m_new) : 0.0f;
            const float p = __expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            const float pv = p * sm_vs[r];
            const int2 vw = *reinterpret_cast<const int2*>(&sm_v[r][lane * 8]);
            const int8_t* vb = reinterpret_cast<const int8_t*>(&vw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_acc[j] = fmaf(pv, (float)vb[j], o_acc[j] * alpha);
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* dst = out + (((size_t)t * HEADS + h) * HD) + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __float2bfloat16_rn(o_acc[j] * inv_l);
    } else {
        float* so = split_o + ((((size_t)t * n_splits + sp) * HEADS + h) * HD) + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) so[j] = o_acc[j];
        if (lane == 0) {
            const size_t ml_off = ((size_t)t * n_splits + sp) * HEADS * 2 + h * 2;
            split_ml[ml_off + 0] = m_i;
            split_ml[ml_off + 1] = l_i;
        }
    }
}

__global__ void __launch_bounds__(256) k_mtp_mqa_combine(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    int n_splits,
    __nv_bfloat16* __restrict__ out) {
    constexpr int HEADS = 16;
    constexpr int HD = 256;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;

    __shared__ float sm_w[64];
    __shared__ float sm_inv_l;

    if (d == 0) {
        float m_glob = -3.4e38f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t off = ((size_t)t * n_splits + s) * HEADS * 2 + h * 2;
            const float ls = split_ml[off + 1];
            if (ls > 0.0f) {
                const float ms = split_ml[off + 0];
                if (ms > m_glob) m_glob = ms;
            }
        }
        float l_glob = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t off = ((size_t)t * n_splits + s) * HEADS * 2 + h * 2;
            const float ls = split_ml[off + 1];
            if (ls > 0.0f) {
                const float ms = split_ml[off + 0];
                const float w = __expf(ms - m_glob);
                sm_w[s] = w;
                l_glob += ls * w;
            } else {
                sm_w[s] = 0.0f;
            }
        }
        sm_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float w = sm_w[s];
        if (w > 0.0f) {
            acc = fmaf(split_o[((((size_t)t * n_splits + s) * HEADS + h) * HD) + d], w, acc);
        }
    }
    out[(((size_t)t * HEADS + h) * HD) + d] = __float2bfloat16_rn(acc * sm_inv_l);
}

void launch_mtp_mqa_ring(const __nv_bfloat16* q,
                         const int8_t* kc_i8, const int8_t* vc_i8,
                         const float* ks_f32, const float* vs_f32,
                         const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
                         int N, int W_mtp, int n_splits,
                         float* split_o, float* split_ml, __nv_bfloat16* out, cudaStream_t st) {
    if (N <= 0) return;
    if (n_splits < 1) n_splits = 1;
    if (n_splits > 64) n_splits = 64;
    k_mtp_mqa_ring_i8<<<dim3(n_splits, N), 512, 0, st>>>(
        q, kc_i8, vc_i8, ks_f32, vs_f32, d_meta, pos_imm, pos_lo_imm, W_mtp, n_splits, split_o, split_ml, out);
    if (n_splits > 1) {
        k_mtp_mqa_combine<<<dim3(16, N), 256, 0, st>>>(split_o, split_ml, n_splits, out);
    }
}

// ------------------------------------------------------------------------------------------------
// 4. Fused 3-way residual sum + RMSNorm (u1 + shared + routed -> RMSNorm(w) -> out)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_mtp_res3_rmsnorm(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* pa = a + (size_t)row * H;
    const __nv_bfloat16* pb = b + (size_t)row * H;
    const __nv_bfloat16* pc = c + (size_t)row * H;
    __nv_bfloat16* po = out + (size_t)row * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(pa[i]) + __bfloat162float(pb[i]) + __bfloat162float(pc[i]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
        if (lane == 0) s_sum[0] = rsqrtf(x / (float)H + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid; i < H; i += 256) {
        const float v = __bfloat162float(pa[i]) + __bfloat162float(pb[i]) + __bfloat162float(pc[i]);
        po[i] = __float2bfloat16_rn(v * inv * __bfloat162float(w[i]));
    }
}

void launch_mtp_res3_rmsnorm(const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
                             const __nv_bfloat16* w, __nv_bfloat16* out, int N, int H, float eps, cudaStream_t st) {
    if (N <= 0) return;
    k_mtp_res3_rmsnorm<<<N, 256, 0, st>>>(a, b, c, w, out, H, eps);
}
__global__ void __launch_bounds__(96) k_mtp_proxy_pack_rows(
    MtpLmHeadView lm,
    const int32_t* __restrict__ d_rows,
    const int32_t* __restrict__ d_toks,
    int32_t* __restrict__ d_dvocab,
    uint4* __restrict__ proxy_codes,
    __half2* __restrict__ proxy_scales) {
    const int g = threadIdx.x;  // 0..95 (each thread packs one 32-weight group of K = 3072)
    const int row = d_rows ? d_rows[blockIdx.x] : (int)blockIdx.x;
    const int tok = d_toks[blockIdx.x];
    if (g == 0) d_dvocab[row] = tok;

    const int tile = row >> 5;
    const int lane = row & 31;
    const int gp = g >> 1;
    const int half_idx = g & 1;
    const size_t pair_idx = ((size_t)tile * 48 + (size_t)gp) * 32 + (size_t)lane;
    uint2* codes_u2 = reinterpret_cast<uint2*>(proxy_codes);
    __half* scales_h = reinterpret_cast<__half*>(proxy_scales);

    if (tok < 0) {
        codes_u2[pair_idx * 2 + half_idx] = make_uint2(0u, 0u);
        scales_h[pair_idx * 2 + half_idx] = __float2half(0.0f);
        return;
    }

    float w[32];
    float amax = 0.0f;
    float norm2 = 0.0f;
    if (lm.code == DC_S8) {
        const int8_t* qptr = lm.q + (size_t)tok * 3072 + g * 32;
        const float w_sc = lm.sc[(size_t)tok * 48 + (g >> 1)];
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float v = (float)qptr[l] * w_sc;
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    } else if (lm.bf) {
        const __nv_bfloat16* bp = lm.bf + (size_t)tok * 3072 + g * 32;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float v = __bfloat162float(bp[l]);
            w[l] = v;
            amax = fmaxf(amax, fabsf(v));
            norm2 = fmaf(v, v, norm2);
        }
    }

    if (amax <= 0.0f || norm2 <= 0.0f) {
        codes_u2[pair_idx * 2 + half_idx] = make_uint2(0u, 0u);
        scales_h[pair_idx * 2 + half_idx] = __float2half(0.0f);
        return;
    }

    float best_err = 3.4e38f;
    float best_s = amax * (1.0f / 1.5f);
    for (int t = 0; t < 6; ++t) {
        const float st_s = (amax * (1.0f / 1.5f)) * (1.0f - 0.1f * (float)t);
        const float inv_s = 1.0f / st_s;
        float err = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            int c = (int)floorf(w[l] * inv_s + 2.0f);
            c = max(0, min(3, c));
            const float diff = ((float)c - 1.5f) * st_s - w[l];
            err = fmaf(diff, diff, err);
        }
        if (err < best_err) {
            best_err = err;
            best_s = st_s;
        }
    }

    const float inv_s = 1.0f / best_s;
    uint8_t cc[32];
    float norm_c2 = 0.0f;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        int c = (int)floorf(w[l] * inv_s + 2.0f);
        c = max(0, min(3, c));
        cc[l] = (uint8_t)c;
        const float cf = (float)c - 1.5f;
        norm_c2 = fmaf(cf, cf, norm_c2);
    }

    // Energy-preserving unshrunk scale: ||s_stored * (c - 1.5)||_2 == ||w||_2
    const float s_stored = (norm_c2 > 0.0f) ? sqrtf(norm2 / norm_c2) : 0.0f;

    uint32_t u0 = 0u, u1 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t b0 = (uint32_t)cc[b] | ((uint32_t)cc[b + 4] << 2) | ((uint32_t)cc[b + 8] << 4) | ((uint32_t)cc[b + 12] << 6);
        const uint32_t b1 = (uint32_t)cc[16 + b] | ((uint32_t)cc[20 + b] << 2) | ((uint32_t)cc[24 + b] << 4) | ((uint32_t)cc[28 + b] << 6);
        u0 |= b0 << (8 * b);
        u1 |= b1 << (8 * b);
    }

    codes_u2[pair_idx * 2 + half_idx] = make_uint2(u0, u1);
    scales_h[pair_idx * 2 + half_idx] = __float2half(s_stored);
}

void launch_mtp_proxy_pack_rows(const MtpLmHeadView& lm,
                                const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                int32_t* d_dvocab, uint4* proxy_codes, __half2* proxy_scales, cudaStream_t st) {
    if (n_rows <= 0) return;
    k_mtp_proxy_pack_rows<<<n_rows, 96, 0, st>>>(lm, d_rows, d_toks, d_dvocab, proxy_codes, proxy_scales);
}

__global__ void __launch_bounds__(32) k_mtp_proxy_quant_x(
    const __nv_bfloat16* __restrict__ x,
    int fwht,
    float* __restrict__ x_rot,
    MtpActBlk32* __restrict__ act_blk) {
    const int ch = blockIdx.x;    // 0..23 (128-element chunks of K = 3072)
    const int lane = threadIdx.x; // 0..31

    float v[4];
    const __nv_bfloat16* xp = x + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(xp[i]);
    if (fwht) warp_fwht128(v, lane);

    *reinterpret_cast<float4*>(x_rot + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);

    // Quantize each 32-element sub-group (8 lanes x 4 floats) into MtpActBlk32
    const int sub = lane >> 3;       // 0..3
    const int sl = lane & 7;         // 0..7
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));

    const float d = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    uint32_t qw = 0u;
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-127, min(127, q));
        qsum += q;
        qw |= (uint32_t)(q & 0xFF) << (8 * i);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);

    const int blk_idx = ch * 4 + sub;
    act_blk[blk_idx].qw[sl] = (int32_t)qw;
    if (sl == 0) {
        act_blk[blk_idx].d = d;
        act_blk[blk_idx].s = d * (float)qsum;
    }
}

__global__ void __launch_bounds__(128) k_mtp_proxy_score(
    const MtpActBlk32* __restrict__ act_blk,
    const int32_t* __restrict__ d_dvocab,
    const uint4* __restrict__ proxy_codes,
    const __half2* __restrict__ proxy_scales,
    float* __restrict__ tile_m,
    float* __restrict__ tile_z,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_row) {
    const int tile = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 (row within tile)

    __shared__ __align__(16) MtpActBlk32 sm_act[96];
    const int32_t* src_i = reinterpret_cast<const int32_t*>(act_blk);
    int32_t* dst_i = reinterpret_cast<int32_t*>(sm_act);
    constexpr int N_INTS = (int)(sizeof(sm_act) / sizeof(int32_t));
    for (int i = tid; i < N_INTS; i += 128) dst_i[i] = src_i[i];
    __syncthreads();

    float acc = 0.0f;
    const int gp_start = warp * 12;
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int gp = gp_start + k;
        const size_t idx = ((size_t)tile * 48 + (size_t)gp) * 32 + (size_t)lane;
        const uint4 cw = ncx_ldcs_u4(proxy_codes + idx);
        const __half2 sh = proxy_scales[idx];
        const float s0 = __low2float(sh);
        const float s1 = __high2float(sh);

        const int g0 = gp * 2;
        const MtpActBlk32& a0 = sm_act[g0];
        int dp0 = __dp4a((int)(cw.x & 0x03030303u), a0.qw[0], 0);
        dp0 = __dp4a((int)((cw.x >> 2) & 0x03030303u), a0.qw[1], dp0);
        dp0 = __dp4a((int)((cw.x >> 4) & 0x03030303u), a0.qw[2], dp0);
        dp0 = __dp4a((int)((cw.x >> 6) & 0x03030303u), a0.qw[3], dp0);
        dp0 = __dp4a((int)(cw.y & 0x03030303u), a0.qw[4], dp0);
        dp0 = __dp4a((int)((cw.y >> 2) & 0x03030303u), a0.qw[5], dp0);
        dp0 = __dp4a((int)((cw.y >> 4) & 0x03030303u), a0.qw[6], dp0);
        dp0 = __dp4a((int)((cw.y >> 6) & 0x03030303u), a0.qw[7], dp0);
        acc = fmaf(s0, fmaf(a0.d, (float)dp0, -1.5f * a0.s), acc);

        const int g1 = g0 + 1;
        const MtpActBlk32& a1 = sm_act[g1];
        int dp1 = __dp4a((int)(cw.z & 0x03030303u), a1.qw[0], 0);
        dp1 = __dp4a((int)((cw.z >> 2) & 0x03030303u), a1.qw[1], dp1);
        dp1 = __dp4a((int)((cw.z >> 4) & 0x03030303u), a1.qw[2], dp1);
        dp1 = __dp4a((int)((cw.z >> 6) & 0x03030303u), a1.qw[3], dp1);
        dp1 = __dp4a((int)(cw.w & 0x03030303u), a1.qw[4], dp1);
        dp1 = __dp4a((int)((cw.w >> 2) & 0x03030303u), a1.qw[5], dp1);
        dp1 = __dp4a((int)((cw.w >> 4) & 0x03030303u), a1.qw[6], dp1);
        dp1 = __dp4a((int)((cw.w >> 6) & 0x03030303u), a1.qw[7], dp1);
        acc = fmaf(s1, fmaf(a1.d, (float)dp1, -1.5f * a1.s), acc);
    }

    __shared__ float part[4][32];
    part[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        const int row = tile * 32 + lane;
        const int tok = d_dvocab[row];
        const float y = (tok >= 0) ? (part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]) : -3.4e38f;

        float mt = y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));

        float zt = (tok >= 0 && mt > -3.0e38f) ? __expf(y - mt) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) zt += __shfl_xor_sync(0xffffffffu, zt, off);

        if (lane == 0) {
            tile_m[tile] = mt;
            tile_z[tile] = zt;
        }

        // Extract top-4 candidates in this 32-row tile
        float yt = y;
        int rt = (tok >= 0) ? row : -1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float bv = yt;
            int br = rt;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int orow = __shfl_xor_sync(0xffffffffu, br, off);
                if (ov > bv || (ov == bv && orow >= 0 && (br < 0 || orow < br))) {
                    bv = ov;
                    br = orow;
                }
            }
            if (lane == 0) {
                cand_val[tile * 4 + k] = bv;
                cand_row[tile * 4 + k] = br;
            }
            if (rt == br) {
                yt = -3.4e38f;
                rt = -1;
            }
        }
    }
}

__global__ void __launch_bounds__(512) k_mtp_proxy_rescore(
    const float* __restrict__ x_rot,
    MtpLmHeadView lm,
    const int32_t* __restrict__ d_dvocab,
    const float* __restrict__ tile_m,
    const float* __restrict__ tile_z,
    const float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_row,
    int n_tiles,
    MtpProxyResult* __restrict__ d_out) {
    const int tid = threadIdx.x;  // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31

    __shared__ __align__(16) float sx[3072];
    for (int i = tid; i < 3072; i += 512) sx[i] = x_rot[i];

    // Stage A: Each of the 16 warps finds its local top-8 out of n_tiles * 4 strided tile candidates -> 128 candidates
    const int total_cands = n_tiles * 4;
    __shared__ float s_cval[128];
    __shared__ int32_t s_crow[128];
    __shared__ float s_exact[64];
    __shared__ int s_ncand;
    __shared__ float s_best_exact;
    __shared__ int32_t s_best_tok;
    __shared__ int32_t s_best_row;

    // 65,536 tokens x 4 candidates per tile / (32 x 512) = 16 per lane.
    float lv[16];
    int32_t lr[16];
    int nloc = 0;
    for (int idx = tid; idx < total_cands && nloc < 16; idx += 512) {
        lv[nloc] = cand_val[idx];
        lr[nloc] = cand_row[idx];
        ++nloc;
    }
    for (int k = 0; k < 8; ++k) {
        float bv = -3.4e38f;
        int32_t br = -1;
        int bi = -1;
        for (int j = 0; j < nloc; ++j) {
            if (lr[j] >= 0 && (lv[j] > bv || (lv[j] == bv && (br < 0 || lr[j] < br)))) {
                bv = lv[j];
                br = lr[j];
                bi = j;
            }
        }
        float wv = bv;
        int32_t wr = br;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t orow = __shfl_xor_sync(0xffffffffu, wr, off);
            if (ov > wv || (ov == wv && orow >= 0 && (wr < 0 || orow < wr))) {
                wv = ov;
                wr = orow;
            }
        }
        if (lane == 0) {
            s_cval[warp * 8 + k] = wv;
            s_crow[warp * 8 + k] = wr;
        }
        if (bi >= 0 && lr[bi] == wr) {
            lv[bi] = -3.4e38f;
            lr[bi] = -1;
        }
    }
    __syncthreads();

    // Stage B: 128-element descending bitonic sort -> top 64 candidates in s_cval[0..63], s_crow[0..63]
    for (int sz = 2; sz <= 128; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            if (tid < 128) {
                const int ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool desc = (tid & sz) == 0;  // sort overall descending
                    const float va = s_cval[tid], vb = s_cval[ixj];
                    const int32_t ra = s_crow[tid], rb = s_crow[ixj];
                    const bool a_better = (va > vb) || (va == vb && ra >= 0 && (rb < 0 || ra < rb));
                    if (desc ? (!a_better) : a_better) {
                        s_cval[tid] = vb; s_crow[tid] = rb;
                        s_cval[ixj] = va; s_crow[ixj] = ra;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int nc = 0;
        for (int c = 0; c < 64; ++c) {
            if (s_crow[c] >= 0 && s_cval[c] > -3.0e38f) ++nc;
            else break;
        }
        s_ncand = nc;
    }
    __syncthreads();

    const int n_cand = s_ncand;
    // Stage C: 16 warps compute exact dot products from lm_head (S8_K or BF16) for up to 64 candidates
    for (int c = warp; c < n_cand; c += 16) {
        const int tok = d_dvocab[s_crow[c]];
        float acc = 0.0f;
        if (lm.code == DC_S8) {
            const int8_t* qr = lm.q + (size_t)tok * 3072;
            const float* sr = lm.sc + (size_t)tok * 48;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const uint4 qw = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
                const float e = sr[base >> 6];
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qw);
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    s = fmaf((float)qb[4 * i + 0], xv.x, s);
                    s = fmaf((float)qb[4 * i + 1], xv.y, s);
                    s = fmaf((float)qb[4 * i + 2], xv.z, s);
                    s = fmaf((float)qb[4 * i + 3], xv.w, s);
                }
                acc = fmaf(e, s, acc);
            }
        } else if (lm.bf) {
            const __nv_bfloat16* br = lm.bf + (size_t)tok * 3072;
            #pragma unroll
            for (int k = 0; k < 3072; k += 512) {
                const int base = k + lane * 16;
                const float4* xp = reinterpret_cast<const float4*>(sx + base);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 0]), xv.x, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 1]), xv.y, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 2]), xv.z, acc);
                    acc = fmaf(__bfloat162float(br[base + 4 * i + 3]), xv.w, acc);
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) s_exact[c] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float bx = -3.4e38f;
        int bc = 0;
        for (int c = 0; c < n_cand; ++c) {
            if (s_exact[c] > bx) {
                bx = s_exact[c];
                bc = c;
            }
        }
        s_best_exact = bx;
        s_best_row = (n_cand > 0) ? s_crow[bc] : 0;
        s_best_tok = (n_cand > 0) ? d_dvocab[s_best_row] : 0;
    }
    __syncthreads();

    // Stage D: Calibrated top-1 softmax probability replacing candidate proxy exponentials with exact exponentials
    const float best_ex = s_best_exact;
    float z_part = 0.0f;
    for (int t = tid; t < n_tiles; t += 512) {
        const float zt = tile_z[t];
        // Empty tiles contribute zero. A NaN must propagate to the final
        // validity check instead of silently removing mass from the sum.
        if (zt != 0.0f) z_part += zt * __expf(tile_m[t] - best_ex);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) z_part += __shfl_xor_sync(0xffffffffu, z_part, off);
    __shared__ float s_wz[16];
    if (lane == 0) s_wz[warp] = z_part;
    __syncthreads();

    if (tid == 0) {
        float z_tot = 0.0f;
        for (int w = 0; w < 16; ++w) z_tot += s_wz[w];
        for (int c = 0; c < n_cand; ++c) {
            z_tot += __expf(s_exact[c] - best_ex) - __expf(s_cval[c] - best_ex);
        }
        // fmaxf(1, NaN) returns 1. Never turn a failed rescore or an
        // empty shortlist into a confident proposal of token zero.
        if (!n_cand || !isfinite(best_ex) || !isfinite(z_tot) || z_tot <= 0.0f) {
            *d_out = {-1, 0.0f, 0.0f, -1};
            return;
        }
        const float prob = 1.0f / fmaxf(1.0f, z_tot);
        d_out->tok = s_best_tok;
        d_out->prob = prob;
        d_out->logit = best_ex;
        d_out->row = s_best_row;
    }
}

void launch_mtp_proxy_head(const __nv_bfloat16* x, bool fwht,
                           const MtpLmHeadView& lm,
                           const int32_t* d_dvocab, const uint4* proxy_codes, const __half2* proxy_scales,
                           int n_tiles, float* d_x_rot, MtpActBlk32* d_act_blk,
                           float* d_tile_m, float* d_tile_z, float* d_cand_val, int32_t* d_cand_row,
                           MtpProxyResult* d_out, cudaStream_t st) {
    k_mtp_proxy_quant_x<<<24, 32, 0, st>>>(x, fwht ? 1 : 0, d_x_rot, d_act_blk);
    k_mtp_proxy_score<<<n_tiles, 128, 0, st>>>(d_act_blk, d_dvocab, proxy_codes, proxy_scales,
                                               d_tile_m, d_tile_z, d_cand_val, d_cand_row);
    k_mtp_proxy_rescore<<<1, 512, 0, st>>>(d_x_rot, lm, d_dvocab,
                                           d_tile_m, d_tile_z, d_cand_val, d_cand_row, n_tiles, d_out);
}
}
