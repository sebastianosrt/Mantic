// Mantic adaptation of TensorFold at 864dcba70c. Only the sm_86 BF16 helpers are retained.
// NemoChonk (Mistral 5 Nano) shared CUDA helpers: exact BF16, checkpoint OCP MXFP4, FP8 indexer, BF16 MMA.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
__device__ __forceinline__ float nc_bf16_round(float x) {
  return __bfloat162float(__float2bfloat16(x));
}
// Four bf16 values from 8-byte aligned uint2.
__device__ __forceinline__ float4 nc_bf16x4(uint2 w) {
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  const float2 fa = __bfloat1622float2(a);
  const float2 fb = __bfloat1622float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ uint32_t nc_pack_bf2_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint2 nc_pack_bf4(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__device__ __forceinline__ float4 nc_round_bf4(float4 v) {
  return nc_bf16x4(nc_pack_bf4(v));
}

__device__ __forceinline__ float4 nc_load_bf16x4(const __nv_bfloat16* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
    return nc_bf16x4(__ldg(reinterpret_cast<const uint2*>(p)));
  }
  return make_float4(
      __bfloat162float(__ldg(p + 0)),
      __bfloat162float(__ldg(p + 1)),
      __bfloat162float(__ldg(p + 2)),
      __bfloat162float(__ldg(p + 3)));
}

__device__ __forceinline__ float nc_dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

// Warp reductions (full 32-lane mask).
__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
}

__device__ __forceinline__ float nc_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  return v;
}
__device__ __forceinline__ uint32_t nc_warp_min_u32(uint32_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (o < v) v = o;
  }
  return v;
}
