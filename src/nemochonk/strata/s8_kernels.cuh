#pragma once
// Ampere S8_K subset of ncx_kernels.cu and ncx_{sm86_experts,sm86_trunk,pp_trunk}.cuh.
// Copyright (c) 2026 Niko1221 and the Strata contributors. SPDX-License-Identifier: MIT.
// See LICENSE. Mantic uses ordered launches on the target stream.
namespace mantic::nemo::s8kernels {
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

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
namespace sm86q {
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

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; adding signed v never overflows the mantissa,
// yielding bit-exact (float)v using full-rate ops instead of quarter-rate I2F on sm_86.
__device__ __forceinline__ float i2f_fast(int v) {
    return __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.0f;
}
template <int KT, int MT, bool X16, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8dg(const int8_t* __restrict__ q, const float* __restrict__ sc, const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
                                                   const float* __restrict__ xsc, int M, int N, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    uint4 qq[NC];
    float e[NC];
    if (row < N) {
        const int8_t* qr = q + (size_t)row * K;
        const float* sr = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[c] = __ldcs(reinterpret_cast<const uint4*>(qr + base));
            e[c] = sr[base >> 6];
        }
    }
    if (row >= N) return;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a((int)qq[c].x, (int)h4.x, 0x4B400000);
                sh = __dp4a((int)qq[c].y, (int)h4.y, sh);
                sh = __dp4a((int)qq[c].z, (int)h4.z, sh);
                sh = __dp4a((int)qq[c].w, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a((int)qq[c].x, (int)l4.x, 0x4B400000);
                    sl = __dp4a((int)qq[c].y, (int)l4.y, sl);
                    sl = __dp4a((int)qq[c].z, (int)l4.z, sl);
                    sl = __dp4a((int)qq[c].w, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(e[c] * xsc[m * NCH + (base >> 7)], fv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}

// Streaming general-K S8_K dp4a GEMV (handles K = 12288 dense FFN w2 without register pressure)
template <int MT, bool X16, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8dg_gen(const int8_t* __restrict__ q, const float* __restrict__ sc,
                                                       const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
                                                       const float* __restrict__ xsc, int M, int N, int K, OutT* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int NC = K >> 9, NCH = K >> 7;
    const int8_t* qr = q + (size_t)row * K;
    const float* sr = sc + (size_t)row * (K >> 6);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 qq = __ldcs(reinterpret_cast<const uint4*>(qr + base));
        const float ec = sr[base >> 6];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + (size_t)m * K + base);
                int sh = __dp4a((int)qq.x, (int)h4.x, 0x4B400000);
                sh = __dp4a((int)qq.y, (int)h4.y, sh);
                sh = __dp4a((int)qq.z, (int)h4.z, sh);
                sh = __dp4a((int)qq.w, (int)h4.w, sh);
                float fv = __uint_as_float((uint32_t)sh) - 12582912.0f;
                if constexpr (X16) {
                    const uint4 l4 = *reinterpret_cast<const uint4*>(xl + (size_t)m * K + base);
                    int sl = __dp4a((int)qq.x, (int)l4.x, 0x4B400000);
                    sl = __dp4a((int)qq.y, (int)l4.y, sl);
                    sl = __dp4a((int)qq.z, (int)l4.z, sl);
                    sl = __dp4a((int)qq.w, (int)l4.w, sl);
                    fv = fmaf(fv, 256.0f, __uint_as_float((uint32_t)sl) - 12582912.0f);
                }
                acc[m] = fmaf(ec * xsc[m * NCH + (base >> 7)], fv, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}
}
namespace pptrunk {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing: no cp.async; the copy is a plain load + store (the stage is complete when the call returns)
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (pred) v = *reinterpret_cast<const uint4*>(src);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const unsigned v = pred ? *reinterpret_cast<const unsigned*>(src) : 0u;
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
}
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
// sm_75: only m8n8k16. The m16n8k32 tile = 4 of them: rows 0-7 / 8-15 (a0,a2 / a1,a3) x k 0-15 / 16-31 (b0 / b1)
__device__ __forceinline__ void mma8_s8(int& d0, int& d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8(d[0], d[1], a[0], b0);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8(d[2], d[3], a[1], b0);
    mma8_s8(d[2], d[3], a[3], b1);
}
#endif
#endif

constexpr int PP_BM = 128, PP_BN = 128, PP_THREADS = 256;
constexpr int PP_TILE = 128 * 64;  // bytes of one int8 operand tile (128 rows x 64 K)
constexpr int PP_GRP_M = 8;        // CTA L2 swizzle group size along M

// Fast int32->float for 1-plane (!X16): |t| <= 64 * 127 * 127 = 1,032,256 < 2^22 -> IEEE-754 0x4B400000 zero-I2F bias is exact.
// For X16 (t <<= 8), |t| can reach 264M > 2^22, so fall back to exact (float)t.
template <bool X16>
__device__ __forceinline__ float pp_i2f(int v) {
    if constexpr (X16) return (float)v;
    else return sm86q::i2f_fast(v);
}

// ---- activation prep: one warp per (row, 128-column block) ----
template <bool X16, bool ACT>
__global__ void __launch_bounds__(256) k_pp_xq(const __nv_bfloat16* __restrict__ x, int M, int K, int fwht, float cs, int8_t* __restrict__ ah,
                                               int8_t* __restrict__ al, float* __restrict__ xs) {
    const int lane = threadIdx.x & 31;
    const long long nch = K >> 7;
    const long long total = (long long)M * nch;
    for (long long it = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += (long long)gridDim.x * 8) {
        const long long m = it / nch, ch = it - m * nch;
        const size_t off = (size_t)m * K + (size_t)ch * 128 + lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
        float v[4];
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xffff0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xffff0000u);
        if (ACT) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = act_relu2(v[i], cs);
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(ah + off) = wh;
        if (X16) *reinterpret_cast<uint32_t*>(al + off) = wl;
        if (lane == 0) xs[it] = s;
    }
}

// ---- Ampere sm_80/86 high-occupancy 64x128x64 2-stage GEMM (25.5-33.5 KiB SMEM -> 2-3 CTAs/SM, 32 acc regs, kGrpM=8 swizzle) ----
constexpr int PP86_BM = 64, PP86_BN = 128;
constexpr int PP86_ATILE = 64 * 64, PP86_BTILE = 128 * 64;

template <bool X16>
__global__ void __launch_bounds__(PP_THREADS, 2)
    k_pp_gemm_sm86(const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs, const int8_t* __restrict__ wq,
                   const float* __restrict__ wsc, int M, int N, int K, __nv_bfloat16* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NA = X16 ? 2 : 1;
    constexpr int STAGE_BYTES = NA * PP86_ATILE + PP86_BTILE + (64 + 128) * 4;
    extern __shared__ __align__(128) uint8_t pp_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // 2 warps along M (32 each), 4 warps along N (32 each)
    const int g = lane >> 2, t4 = lane & 3;
    const int num_m = (M + PP86_BM - 1) / PP86_BM;
    const int num_n = (N + PP86_BN - 1) / PP86_BN;
    const int grp_sz = PP_GRP_M * num_n;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_m = grp_id * PP_GRP_M;
    const int cur_m = min(PP_GRP_M, num_m - first_m);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_m);
    const int bn = in_grp / cur_m;
    const int m0 = bm * PP86_BM, n0 = bn * PP86_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = smem_u32(pp_smem);

    auto load_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        // A: 64 rows x 4 uint4 = 256 vectors (1 per thread)
        {
            const int row = tid >> 2, c = tid & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            cp16(sb + so, ah + ao, okm);
            if constexpr (X16) cp16(sb + PP86_ATILE + so, al + ao, okm);
        }
        // B: 128 rows x 4 uint4 = 512 vectors (2 per thread)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gn = n0 + row;
            const bool okn = gn < N;
            cp16(sb + NA * PP86_ATILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc_base = sb + NA * PP86_ATILE + PP86_BTILE;
        if (tid < 64) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else if (tid >= 128) {
            const int r = tid - 128, gn = n0 + r;
            const bool ok = gn < N;
            cp4(sc_base + 256 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    if (KB > 0) load_stage(0, 0);
    cp_commit();

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < KB) load_stage((kb + 1) & 1, kb + 1);
        cp_commit();
        const uint32_t sb = sbase0 + (kb & 1) * STAGE_BYTES;
        const float* sxs = reinterpret_cast<const float*>(pp_smem + (kb & 1) * STAGE_BYTES + NA * PP86_ATILE + PP86_BTILE);
        const float* sws = sxs + 64;

        int t[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

        uint32_t b[2][4][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c = ks * 2 + (lmi & 1);
                const uint32_t addr = sb + NA * PP86_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
        #pragma unroll
        for (int p = 0; p < NA; ++p) {
            if (p == 1) {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t a[4];
                    const int row = wm * 32 + i * 16 + (lmi & 1) * 8 + lr;
                    const int c = ks * 2 + (lmi >> 1);
                    ldsm_x4(sb + p * PP86_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                }
        }
        float swc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + 2 * t4;
            swc[j][0] = sws[c];
            swc[j][1] = sws[c + 1];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = wm * 32 + i * 16 + g;
            const float s0 = sxs[r], s1 = sxs[r + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 32 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    __nv_bfloat162 o;
                    o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                    o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                }
            }
        }
#endif
}

}  // namespace pptrunk
}
