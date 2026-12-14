// src/kernels/cuda/attention.cu - see src/kernels/cuda/attention.hpp.
//
// Transcribed from antirez's ds4 (MIT: ds4.c ds41_attention_publish / ds41_attention_candidates / ds41_graph_logits,
// ds4_deepseek41_cuda.cuh dsv41_pool_kernel / dsv41_candidates_kernel / dsv41_engram_kernel) and llama.cpp's
// deepseek41.cpp (MIT), without ds4's BF16 / FP8 / FP4 rounding emulation (the caches are FP16, as for deepseek4).
#include "kernels/cuda/attention.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "dsa_topk.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mantic::kernels::dsv41 {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    __syncthreads();
    return t;
}
__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t) v << 16); }

// dsv4_fast.cu's rope_cs / rope_pair (ggml's rope_yarn, NORM mode: adjacent pairs of the last n_rot dims)
__device__ __forceinline__ void rope_cs(const Rope& r, int pos, int iw, float& c, float& s) {
    const float theta_extrap = (float) pos * powf(r.theta_scale, iw / 2.0f);
    const float theta_interp = r.freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = r.attn_factor;
    if (r.ext_factor != 0.0f) {
        const float y = (float) (iw / 2 - r.corr_lo) / fmaxf(0.001f, r.corr_hi - r.corr_lo);
        const float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        const float ramp_mix = ramp * r.ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / r.freq_scale);
    }
    c = cosf(theta) * mscale;
    s = sinf(theta) * mscale;
}
__device__ __forceinline__ void rope_pair(float* v, int dim, int n_rot, const Rope& r, int pos, int t) {
    const int iw = 2 * t;
    const int i0 = dim - n_rot + iw;
    float c, s;
    rope_cs(r, pos, iw, c, s);
    const float x0 = v[i0], x1 = v[i0 + 1];
    v[i0] = x0 * c - x1 * s;
    v[i0 + 1] = x0 * s + x1 * c;
}

// ---------------------------------------------------------------- the compressed row of a KV source
constexpr int PUB_THREADS = 512;
// the row a completed position p writes (rows c, ik: shared scratch): ratio 2 pools (pv, pg) - the pair's even token -
// with (v, g); ratio 1 takes v
__device__ void publish_row(const PublishArgs& a, int p, const float* v, const float* g, const float* pv,
                            const float* pg, float* c, float* ik, float* sh) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D = a.D;
    int row, rpos;
    if (a.ratio == 2) {
        for (int d = tid; d < D; d += PUB_THREADS) {
            const float g0 = pg[d], g1 = g[d];
            const float m = fmaxf(g0, g1);
            const float e0 = expf(g0 - m), e1 = expf(g1 - m);
            c[d] = (pv[d] * e0 + v[d] * e1) / (e0 + e1);
        }
        row = p / 2;
        rpos = p - 1;
    } else {
        for (int d = tid; d < D; d += PUB_THREADS) c[d] = v[d];
        row = p;
        rpos = p;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int d = tid; d < D; d += PUB_THREADS) ss += c[d] * c[d];
    const float inv = rsqrtf(block_sum(ss, sh) / (float) D + a.eps);
    for (int d = tid; d < D; d += PUB_THREADS) c[d] = c[d] * inv * a.norm[d];
    __syncthreads();
    // the index key from the unrotated latent: one warp an output row of idx_k
    for (int o = warp; o < a.idx_dim; o += PUB_THREADS / 32) {
        const uint16_t* w = a.idx_k + (size_t) o * D;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) acc += bf(w[d]) * c[d];
        acc = warp_sum(acc);
        if (lane == 0) ik[o] = acc;
    }
    __syncthreads();
    float ss2 = 0.0f;
    for (int i = tid; i < a.idx_dim; i += PUB_THREADS) ss2 += ik[i] * ik[i];
    const float inv2 = rsqrtf(block_sum(ss2, sh) / (float) a.idx_dim + a.eps);
    for (int i = tid; i < a.idx_dim; i += PUB_THREADS) ik[i] = ik[i] * inv2 * a.idx_k_norm[i];
    __syncthreads();
    if (tid < a.n_rot / 2) rope_pair(ik, a.idx_dim, a.n_rot, a.rope, rpos, tid);
    else if (tid >= 64 && tid < 64 + a.n_rot / 2) rope_pair(c, D, a.n_rot, a.rope, rpos, tid - 64);
    __syncthreads();
    uint16_t* kr = a.idx_cache + (size_t) row * a.idx_dim;
    for (int i = tid; i < a.idx_dim; i += PUB_THREADS) kr[i] = __half_as_ushort(__float2half(ik[i]));
    uint16_t* cr = a.comp_cache + (size_t) row * D;
    for (int d = tid; d < D; d += PUB_THREADS) cr[d] = __half_as_ushort(__float2half(c[d]));
}
__global__ void __launch_bounds__(PUB_THREADS) publish_kernel(const PublishArgs a) {
    __shared__ float sh[32];
    __shared__ float c[512];
    __shared__ float ik[128];
    const int D = a.D;
    if (a.ratio == 2 && (a.p & 1) == 0) {   // the pair's first token: park it
        for (int d = threadIdx.x; d < D; d += PUB_THREADS) {
            a.pend[d] = a.v[d];
            a.pend[D + d] = a.g[d];
        }
        return;
    }
    publish_row(a, a.p, a.v, a.g, a.pend, a.ratio == 2 ? a.pend + D : nullptr, c, ik, sh);
}
// a block a token of the batch: v / g rows D apart, the pend ring (ring entries of 2 x D, by p / 2) for a pair whose
// even token came before the batch. Parking the last even token is a separate,
// ordered launch: it may share a ring slot with the first odd token's reader.
__global__ void __launch_bounds__(PUB_THREADS) publish_batch_kernel(const PublishArgs a, int p0, int ring) {
    __shared__ float sh[32];
    __shared__ float c[512];
    __shared__ float ik[128];
    const int D = a.D, t = blockIdx.x, p = p0 + t;
    const float* v = a.v + (size_t) t * D;
    if (a.ratio == 2 && (p & 1) == 0) return;
    const float* g = a.ratio == 2 ? a.g + (size_t) t * D : nullptr;
    const float *previous_v = nullptr, *previous_g = nullptr;
    if (a.ratio == 2) {
        previous_v = t > 0 ? v - D : a.pend + (size_t) ((p / 2) % ring) * 2 * D;
        previous_g = t > 0 ? g - D : previous_v + D;
    }
    publish_row(a, p, v, g, previous_v, previous_g, c, ik, sh);
}

// ---------------------------------------------------------------- q / iq RoPE (no norm)
__global__ void __launch_bounds__(128) q_rope_kernel(float* q, int n_head, int head_dim, int n_rot, Rope rope, float* iq,
                                                     int idx_dim, Rope comp_rope, int p) {
    __shared__ float v[512];
    const int tid = threadIdx.x;
    const bool isq = (int) blockIdx.x < n_head;
    const int dim = isq ? head_dim : idx_dim;
    float* x = isq ? q + (size_t) blockIdx.x * head_dim : iq + (size_t) (blockIdx.x - n_head) * idx_dim;
    // only the rotated tail moves: the pairs [dim - n_rot, dim)
    const int base = dim - n_rot;
    for (int i = tid; i < n_rot; i += blockDim.x) v[base + i] = x[base + i];
    __syncthreads();
    if (tid < n_rot / 2) rope_pair(v, dim, n_rot, isq ? rope : comp_rope, p, tid);
    __syncthreads();
    for (int i = tid; i < n_rot; i += blockDim.x) x[base + i] = v[base + i];
}

// q_rope_kernel over T tokens: blockIdx.y the token (q rows hq floats apart, iq rows hi apart), at p0 + t
__global__ void __launch_bounds__(128) q_rope_batch_kernel(float* q, size_t hq, int n_head, int head_dim, int n_rot,
                                                           Rope rope, float* iq, size_t hi, int idx_dim, Rope comp_rope,
                                                           int p0) {
    __shared__ float v[512];
    const int tid = threadIdx.x, t = blockIdx.y;
    const bool isq = (int) blockIdx.x < n_head;
    const int dim = isq ? head_dim : idx_dim;
    float* x = isq ? q + (size_t) t * hq + (size_t) blockIdx.x * head_dim
                   : iq + (size_t) t * hi + (size_t) (blockIdx.x - n_head) * idx_dim;
    const int base = dim - n_rot;
    for (int i = tid; i < n_rot; i += blockDim.x) v[base + i] = x[base + i];
    __syncthreads();
    if (tid < n_rot / 2) rope_pair(v, dim, n_rot, isq ? rope : comp_rope, p0 + t, tid);
    __syncthreads();
    for (int i = tid; i < n_rot; i += blockDim.x) x[base + i] = v[base + i];
}

// ---------------------------------------------------------------- candidate blocks
__global__ void block_max_kernel(const float* __restrict__ score, int n_vis, int block, float* __restrict__ bscore,
                                 int B) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= B) return;
    float m = -INFINITY;
    const int j1 = min(n_vis, (c + 1) * block);
    for (int j = c * block; j < j1; ++j) m = fmaxf(m, score[j]);
    bscore[c] = c == (n_vis - 1) / block ? INFINITY : m;
}
__global__ void __launch_bounds__(1024) block_select_kernel(const float* __restrict__ bscore, int B, int top,
                                                            int* __restrict__ bsel) {
    mantic::kernels::dsa::select_top_pools(bscore, B, top, 1, bsel);
}
// candidates() without the blocks' rank order: the byte mask and the kept blocks ascending, from the block maxima,
// in one block of 1,024 threads.  It keeps what select_top_pools keeps - every maximum above the top-th largest and,
// of those equal to it, the lowest blocks - so the mask is block_select_kernel + keep_kernel's; the 2,048 x 2,048
// comparisons that only ordered the blocks (130 us a token on an RTX 3090) are not made.
__global__ void __launch_bounds__(1024) block_set_kernel(const float* __restrict__ bscore, int B, int top,
                                                         unsigned char* __restrict__ keep, int* __restrict__ blocks) {
    __shared__ int s_gt[1024], s_eq[1024];
    const int tid = threadIdx.x;
    int need_eq = 0;
    const unsigned cut = mantic::kernels::dsa::top_cut_key(bscore, B, top, &need_eq);
    // a contiguous run of blocks a thread: how many of its blocks are above the cut, how many equal it
    const int chunk = (B + 1023) / 1024, lo = min(B, tid * chunk), hi = min(B, lo + chunk);
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = mantic::kernels::dsa::score_key(bscore[i]);
        gt += k > cut;
        eq += k == cut;
    }
    s_gt[tid] = gt;
    s_eq[tid] = eq;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int a = 0, b = 0;
        if (tid >= off) {
            a = s_gt[tid - off];
            b = s_eq[tid - off];
        }
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += b;
        __syncthreads();
    }
    int g_before = s_gt[tid] - gt, e_before = s_eq[tid] - eq;   // (in the blocks below this thread's)
    for (int i = lo; i < hi; ++i) {
        const unsigned k = mantic::kernels::dsa::score_key(bscore[i]);
        const bool kept = k > cut || (k == cut && e_before < need_eq);
        if (kept) blocks[g_before + min(e_before, need_eq)] = i;   // (its place: the kept blocks below it)
        keep[i] = kept ? 1 : 0;
        g_before += k > cut;
        e_before += k == cut;
    }
}
__device__ __forceinline__ void keep_set(unsigned char* keep, int c, bool packed) {
    // Selected block IDs can share a word across warps and CTAs.
    if (packed) atomicOr(reinterpret_cast<unsigned int*>(keep) + c / 32, 1u << (c % 32));
    else keep[c] = 1;
}
__device__ __forceinline__ bool keep_test(const unsigned char* keep, int c, bool packed) {
    return packed ? (reinterpret_cast<const unsigned int*>(keep)[c / 32] & (1u << (c % 32))) != 0
                  : keep[c] != 0;
}
__global__ void keep_kernel(const int* __restrict__ bsel, int top, int B, unsigned char* __restrict__ keep, bool packed) {
    // keep was zeroed by the caller's memset; the selected blocks set it
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < top) {
        const int c = bsel[i];
        if (c >= 0 && c < B) keep_set(keep, c, packed);
    }
}
__global__ void mask_kernel(float* __restrict__ score, int n_vis, int block, const unsigned char* __restrict__ keep,
                            bool packed) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n_vis && !keep_test(keep, j / block, packed)) score[j] = -INFINITY;
}

// the prompt path's candidate blocks over a group of rows (row t = position p0 + t sees (p0 + t + 1) / ratio
// compressed rows; rows that see cand_min or fewer are left alone): a launch a group instead of three or four a row
__global__ void block_max_batch_kernel(const float* __restrict__ score, int ld, int ratio, int p0, int cand_min,
                                       int block, float* __restrict__ bscore, int bld) {
    const int t = blockIdx.y, n_vis = (p0 + t + 1) / ratio;
    if (n_vis <= cand_min) return;
    const int B = (n_vis + block - 1) / block, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= B) return;
    const float* sc = score + (size_t) t * ld;
    float m = -INFINITY;
    const int j1 = min(n_vis, (c + 1) * block);
    for (int j = c * block; j < j1; ++j) m = fmaxf(m, sc[j]);
    bscore[(size_t) t * bld + c] = c == (n_vis - 1) / block ? INFINITY : m;
}
__global__ void __launch_bounds__(1024) block_select_batch_kernel(const float* __restrict__ bscore, int bld, int ratio,
                                                                  int p0, int cand_min, int block, int top_blocks,
                                                                  int* __restrict__ bsel, int* __restrict__ sel,
                                                                  int sel_ld, int keep_off, bool packed) {
    const int t = blockIdx.x, n_vis = (p0 + t + 1) / ratio;
    if (n_vis <= cand_min) return;   // (the whole block: t is the block's)
    const int B = (n_vis + block - 1) / block, top = min(min(top_blocks, B), mantic::kernels::dsa::kMaxTop);
    unsigned char* keep = reinterpret_cast<unsigned char*>(sel + (size_t) t * sel_ld + keep_off);
    if (packed) {
        for (int i = threadIdx.x; i < (B + 31) / 32; i += blockDim.x)
            reinterpret_cast<unsigned int*>(keep)[i] = 0;
    } else {
        for (int i = threadIdx.x; i < B; i += blockDim.x) keep[i] = 0;
    }
    int* bs = bsel + (size_t) t * top_blocks;
    mantic::kernels::dsa::select_top_pools(bscore + (size_t) t * bld, B, top, 1, bs);
    __syncthreads();   // (the zeroed keep and bs, before the selected blocks are set)
    for (int i = threadIdx.x; i < top; i += blockDim.x) {
        const int c = bs[i];
        if (c >= 0 && c < B) keep_set(keep, c, packed);
    }
}
__global__ void mask_batch_kernel(float* __restrict__ score, int ld, int ratio, int p0, int cand_min, int block,
                                  const int* __restrict__ sel, int sel_ld, int keep_off, bool packed) {
    const int t = blockIdx.y, n_vis = (p0 + t + 1) / ratio, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (n_vis <= cand_min || j >= n_vis) return;
    const unsigned char* keep = reinterpret_cast<const unsigned char*>(sel + (size_t) t * sel_ld + keep_off);
    if (!keep_test(keep, j / block, packed)) score[(size_t) t * ld + j] = -INFINITY;
}

// ---------------------------------------------------------------- Engram's gate and add
__global__ void __launch_bounds__(512) engram_kernel(float* __restrict__ R, const float* __restrict__ kv,
                                                     const float* __restrict__ qn, const float* __restrict__ kn,
                                                     int n_embd, float eps) {
    __shared__ float sh[32];
    const int h = blockIdx.x, tid = threadIdx.x;
    R += (size_t) blockIdx.y * 4 * n_embd;   // (a batch: blockIdx.y the token)
    kv += (size_t) blockIdx.y * 5 * n_embd;
    float* x = R + (size_t) h * n_embd;
    const float* key = kv + (size_t) h * n_embd;
    const float* val = kv + (size_t) 4 * n_embd;
    const float* wq = qn + (size_t) h * n_embd;
    const float* wk = kn + (size_t) h * n_embd;
    float sx = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float xv = x[i], kv_ = key[i];
        sx += xv * xv;
        sk += kv_ * kv_;
        dot += xv * wq[i] * kv_ * wk[i];
    }
    sx = block_sum(sx, sh);
    sk = block_sum(sk, sh);
    dot = block_sum(dot, sh);
    const float sc = dot * rsqrtf(sx / (float) n_embd + eps) * rsqrtf(sk / (float) n_embd + eps) / sqrtf((float) n_embd);
    const float gl = copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc);
    const float g = 1.0f / (1.0f + expf(-gl));
    for (int i = tid; i < n_embd; i += blockDim.x) x[i] += g * val[i];
}

// ---------------------------------------------------------------- the head's collapse
__global__ void __launch_bounds__(1024) head_kernel(const float* __restrict__ R, const float* __restrict__ pre,
                                                    const float* __restrict__ norm_w, float eps, int n_embd,
                                                    float* __restrict__ x, block_q8_1* __restrict__ xq,
                                                    float* __restrict__ hout) {
    __shared__ float sh[32];
    __shared__ float sm[5120];
    const int tid = threadIdx.x;
    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    float ss = 0.0f;
    for (int e = tid; e < n_embd; e += blockDim.x) {
        const float v = p0 * R[e] + p1 * R[e + n_embd] + p2 * R[e + 2 * (size_t) n_embd] + p3 * R[e + 3 * (size_t) n_embd];
        sm[e] = v;
        if (hout != nullptr) hout[e] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n_embd + eps);
    for (int e = tid; e < n_embd; e += blockDim.x) {   // blockDim 1024: whole warps over 32 consecutive e
        const float v = sm[e] * inv * norm_w[e];
        x[e] = v;
        q8_1_store_warp(v, xq + e / 32, tid & 31);
    }
}

// ---------------------------------------------------------------- rows of rms(x) * w (the DSpark drafter's context)
__global__ void __launch_bounds__(1024) rms_rows_kernel(const float* __restrict__ in, const float* __restrict__ w,
                                                        float eps, int n, float* __restrict__ x,
                                                        block_q8_1* __restrict__ xq) {
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    const size_t r0 = (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int e = tid; e < n; e += blockDim.x) ss += in[r0 + e] * in[r0 + e];
    const float inv = rsqrtf(block_sum(ss, sh) / (float) n + eps);
    for (int e = tid; e < n; e += blockDim.x) {   // blockDim 1024, n % 32 == 0: whole warps over 32 consecutive e
        const float v = in[r0 + e] * inv * w[e];
        x[r0 + e] = v;
        q8_1_store_warp(v, xq + (r0 + e) / 32, tid & 31);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "dsv41_fast %s: %s\n", what, cudaGetErrorString(e));
}

}  // namespace

void publish(const PublishArgs& a, cudaStream_t s) {
    publish_kernel<<<1, PUB_THREADS, 0, s>>>(a);
    check("publish");
}

void q_rope(float* q, int n_head, int head_dim, int n_rot, const Rope& rope, float* iq, int idx_heads, int idx_dim,
            const Rope& comp_rope, int p, cudaStream_t s) {
    const int blocks = n_head + (iq != nullptr ? idx_heads : 0);
    q_rope_kernel<<<blocks, 128, 0, s>>>(q, n_head, head_dim, n_rot, rope, iq, idx_dim, comp_rope, p);
    check("q_rope");
}

void publish_batch(const PublishArgs& a, int p0, int T, int ring, cudaStream_t s) {
    if (T <= 0) return;
    publish_batch_kernel<<<T, PUB_THREADS, 0, s>>>(a, p0, ring);
    check("publish_batch");
    const int last = p0 + T - 1;
    if (a.ratio == 2 && (last & 1) == 0) {
        PublishArgs park = a;
        park.p = last;
        park.v = a.v + (size_t) (T - 1) * a.D;
        park.g = a.g + (size_t) (T - 1) * a.D;
        park.pend = a.pend + (size_t) ((last / 2) % ring) * 2 * a.D;
        // Same-stream ordering finishes every old pending-pair read before
        // reusing its slot, including an odd start spanning a full ring.
        publish_kernel<<<1, PUB_THREADS, 0, s>>>(park);
        check("publish_batch park");
    }
}

void q_rope_batch(float* q, int n_head, int head_dim, int n_rot, const Rope& rope, float* iq, int idx_heads,
                  int idx_dim, const Rope& comp_rope, int p0, int T, cudaStream_t s) {
    if (T <= 0) return;
    const int blocks = n_head + (iq != nullptr ? idx_heads : 0);
    q_rope_batch_kernel<<<dim3((unsigned) blocks, (unsigned) T), 128, 0, s>>>(
        q, (size_t) n_head * head_dim, n_head, head_dim, n_rot, rope, iq, (size_t) idx_heads * idx_dim, idx_dim,
        comp_rope, p0);
    check("q_rope_batch");
}

void candidates(const float* score, int n_vis, int block, int top_blocks, float* bscore, int* bsel, unsigned char* keep,
                cudaStream_t s, bool packed) {
    if (n_vis <= 0) return;
    const int B = (n_vis + block - 1) / block;
    const int top = std::min({top_blocks, B, mantic::kernels::dsa::kMaxTop});   // (cand_blocks 2048 = kMaxTop)
    cudaMemsetAsync(keep, 0, packed ? (size_t) ((B + 31) / 32) * sizeof(unsigned int) : (size_t) B, s);
    block_max_kernel<<<(B + 255) / 256, 256, 0, s>>>(score, n_vis, block, bscore, B);
    block_select_kernel<<<1, 1024, 0, s>>>(bscore, B, top, bsel);
    keep_kernel<<<(top + 255) / 256, 256, 0, s>>>(bsel, top, B, keep, packed);
    check("candidates");
}

void candidates_set(const float* score, int n_vis, int block, int top_blocks, float* bscore, unsigned char* keep,
                    int* blocks, cudaStream_t s) {
    if (n_vis <= 0) return;
    const int B = (n_vis + block - 1) / block;
    const int top = std::min({top_blocks, B, mantic::kernels::dsa::kMaxTop});
    block_max_kernel<<<(B + 255) / 256, 256, 0, s>>>(score, n_vis, block, bscore, B);
    block_set_kernel<<<1, 1024, 0, s>>>(bscore, B, top, keep, blocks);
    check("candidates_set");
}

void candidate_mask(float* score, int n_vis, int block, const unsigned char* keep, cudaStream_t s, bool packed) {
    if (n_vis <= 0) return;
    mask_kernel<<<(n_vis + 255) / 256, 256, 0, s>>>(score, n_vis, block, keep, packed);
    check("candidate_mask");
}

void candidates_batch(const float* score, int ld, int ratio, int p0, int T, int cand_min, int block, int top_blocks,
                      float* bscore, int bld, int* bsel, int* sel, int sel_ld, int keep_off, cudaStream_t s, bool packed) {
    const int n_max = (p0 + T) / ratio;
    if (T <= 0 || n_max <= cand_min) return;
    const int B = (n_max + block - 1) / block;
    block_max_batch_kernel<<<dim3((unsigned) ((B + 255) / 256), (unsigned) T), 256, 0, s>>>(score, ld, ratio, p0,
                                                                                          cand_min, block, bscore, bld);
    block_select_batch_kernel<<<T, 1024, 0, s>>>(bscore, bld, ratio, p0, cand_min, block, top_blocks, bsel, sel, sel_ld,
                                                 keep_off, packed);
    check("candidates_batch");
}

void candidate_mask_batch(float* score, int ld, int ratio, int p0, int T, int cand_min, int block, const int* sel,
                          int sel_ld, int keep_off, cudaStream_t s, bool packed) {
    const int n_max = (p0 + T) / ratio;
    if (T <= 0 || n_max <= cand_min) return;
    mask_batch_kernel<<<dim3((unsigned) ((n_max + 255) / 256), (unsigned) T), 256, 0, s>>>(score, ld, ratio, p0,
                                                                                         cand_min, block, sel, sel_ld,
                                                                                         keep_off, packed);
    check("candidate_mask_batch");
}

// the token's Engram rows of one table, once the host's reader has landed them in pinned memory (*flag == want):
// copied into the device rows by zero-copy reads (no memcpy on the stream - it would queue behind the expert DMAs)
__global__ void engram_wait_kernel(const volatile unsigned int* flag, unsigned int want, const float* src, float* dst,
                                   int n) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (*flag != want)
            if (clock64() - t0 > (1ll << 36)) break;   // (a failed read: the host reports it at the next token)
        __threadfence_system();
    }
    __syncthreads();
    const volatile float* vs = (const volatile float*) src;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = vs[i];
}

void engram_wait(const unsigned int* flag, unsigned int want, const float* src, float* dst, int n, cudaStream_t s) {
    engram_wait_kernel<<<8, 256, 0, s>>>(flag, want, src, dst, n);
    check("engram_wait");
}

void engram_add(float* R, const float* kv, const float* qn, const float* kn, int n_embd, float eps, cudaStream_t s) {
    engram_kernel<<<4, 512, 0, s>>>(R, kv, qn, kn, n_embd, eps);
    check("engram");
}

void engram_add_rows(float* R, const float* kv, const float* qn, const float* kn, int n_embd, float eps, int T,
                     cudaStream_t s) {
    if (T <= 0) return;
    engram_kernel<<<dim3(4u, (unsigned) T), 512, 0, s>>>(R, kv, qn, kn, n_embd, eps);
    check("engram_rows");
}

void head_prep(const float* R, const float* pre, const float* norm_w, float eps, int n_embd, float* x, void* xq,
               cudaStream_t s, float* h) {
    head_kernel<<<1, 1024, 0, s>>>(R, pre, norm_w, eps, n_embd, x, (block_q8_1*) xq, h);
    check("head");
}

void rms_rows(const float* in, int rows, const float* w, float eps, int n, float* x, void* xq, cudaStream_t s) {
    if (rows <= 0) return;
    rms_rows_kernel<<<rows, 1024, 0, s>>>(in, w, eps, n, x, (block_q8_1*) xq);
    check("rms_rows");
}

}  // namespace mantic::kernels::dsv41
