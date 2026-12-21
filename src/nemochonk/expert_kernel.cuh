#pragma once
#include "experts.hpp"

namespace mantic::nemo {
// Eight threads cooperate on each row. Split-half GGUF nibbles and the
// separate exponent array are identical on the APU, CPU and Ampere.
__device__ inline float elem(unsigned n) {
    int a = (0xC8643210u >> ((n & 7)*4)) & 15;
    return (n & 8) ? -0.5f*a : 0.5f*a;
}
#ifdef __HIPCC__
// Each signed E2M1 value fits in the high byte of an IEEE binary16.
// Decode four nibbles with a single gfx1151 byte permutation.
__device__ inline unsigned half_bytes(unsigned x) {
    return __builtin_amdgcn_perm(0x46444240u,0x3e3c3800u,x&0x07070707u) | ((x&0x08080808u)<<4);
}
__device__ inline float from_byte(unsigned v) {
    unsigned short bits=v<<8;
    return float(__builtin_bit_cast(_Float16,bits));
}
#else
// Magnitudes index the high bytes of the half representations. Restore
// the sign bits and undo the split-half order of the four nibbles.
__device__ inline float4 unpack_mx(unsigned w) {
    unsigned v=__byte_perm(0x3e3c3800u,0x46444240u,w&0x7777);
    unsigned sign=(__byte_perm(w,w>>4,0x5140)&0x08080808u)<<4;
    v|=sign;
    unsigned a=__byte_perm(v,0,0x2404), b=__byte_perm(v,0,0x3414);
    float2 lo=__half22float2(__halves2half2(__ushort_as_half(a),__ushort_as_half(a>>16)));
    float2 hi=__half22float2(__halves2half2(__ushort_as_half(b),__ushort_as_half(b>>16)));
    return make_float4(lo.x,lo.y,hi.x,hi.y);
}
#endif
__device__ inline float round_bf(float x) {
    unsigned u=__float_as_uint(x);
    return __uint_as_float((u+32767+((u>>16)&1)) & 0xffff0000u);
}

// An expert can move between GPUs while a request is live. A difference of
// one FP32 ulp between the two native tanhf implementations can straddle
// the midpoint between two BF16 values. Both GPUs use the original
// shard loader's CPU rounding boundaries. The native tanhf gives the
// adjacent bins, the input bits decide which one to use.
__device__ unsigned clamp_edges[clamp_bins];
__device__ inline float ordered_clamp(float v) {
    if (!(v>0)) return 0;
    unsigned bin=__float_as_uint(16*tanhf(v/16))>>16;
    if (bin>=clamp_bins) return 16;
    return __uint_as_float((bin+(__float_as_uint(v)>=clamp_edges[bin]))<<16);
}
// Transpose each 32-value activation block once into the lane order
// already used for intermediate values. No arithmetic or rounding.
template<class T>
__global__ void tile_latent(const T* input, ushort4* tiled) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    const auto* x=input+(t/8)*32+t%8;
    auto read=[&](int i) {
        if constexpr (sizeof(T)==2) return x[i];
        else return uint16_t(__float_as_uint(x[i])>>16);
    };
    tiled[t]=make_ushort4(read(0),read(8),read(16),read(24));
}

template<bool down,int batch,bool exact=false,bool checking=false>
__global__ void mx_rows(const Group* __restrict__ jobs, const float* __restrict__ input, float* __restrict__ output) {
    constexpr int width = down ? 4096 : 768;
    constexpr int blocks = width/32;
    int lane=threadIdx.x%8, row=blockIdx.x*16+threadIdx.x/8;
    const Group& job=jobs[blockIdx.y];
    const uint8_t* packed=job.w+(down ? matrix_bytes : 0);
    const uint8_t* scales=packed+768*4096/2;
    float sum[batch]={};
    // Match the eight FP32 partial sums of the shard reference. An
    // isolated route scales its 32-element dot after the four FMAs.
    // Verification always uses that order, even when siblings share an expert.
    bool single = exact ? (checking || batch==1) : job.single;
    for (int i=0; i<blocks; i+=8) {
        int base=row*blocks+i;
        uint4 bytes=reinterpret_cast<const uint4*>(packed)[base+lane];
        uint2 exponents=reinterpret_cast<const uint2*>(scales)[base/8];
        unsigned words[4]={bytes.x,bytes.y,bytes.z,bytes.w};
        #pragma unroll
        for (int u=0;u<8;++u) {
            unsigned w=words[u/2]>>((u&1)*16);
            unsigned e=(u<4 ? exponents.x : exponents.y)>>((u&3)*8);
            float scale=__uint_as_float((e&255)<<23);
            float w0,w1,w2,w3;
#ifdef __HIPCC__
            if constexpr (exact) {
                unsigned lo=half_bytes(words[u/2])>>((u&1)*16);
                unsigned hi=half_bytes(words[u/2]>>4)>>((u&1)*16);
                w0=from_byte(lo); w1=from_byte(lo>>8); w2=from_byte(hi); w3=from_byte(hi>>8);
            } else
#else
            if constexpr (exact) {
                auto vals=unpack_mx(w);
                w0=vals.x; w1=vals.y; w2=vals.z; w3=vals.w;
            } else
#endif
            {
                w0=elem(w); w1=elem(w>>8); w2=elem(w>>4); w3=elem(w>>12);
            }
            #pragma unroll
            for (int j=0; j<batch; ++j) {
                if (!exact && j>=job.count) break;
                int slot=job.slots[j];
                int offset=(down ? slot : slot/10)*width+(i+u)*32;
                // The up kernel writes four partials for the same lane
                // together. The down kernel reads them in one transaction.
                float4 x;
                if constexpr (exact) {
                    const auto* compact=reinterpret_cast<const uint16_t*>(input)+offset;
                    auto a=reinterpret_cast<const uint2*>(compact)[lane];
                    x=make_float4(__uint_as_float(a.x<<16),__uint_as_float(a.x&0xffff0000u),
                                  __uint_as_float(a.y<<16),__uint_as_float(a.y&0xffff0000u));
                } else {
                    auto in=input+offset;
                    if constexpr (down) x=reinterpret_cast<const float4*>(in)[lane];
                    else x=make_float4(in[lane],in[lane+8],in[lane+16],in[lane+24]);
                }
                if (single) {
                    float dot=fmaf(w1,x.y,w0*x.x);
                    dot=fmaf(w2,x.z,dot);
                    dot=fmaf(w3,x.w,dot);
                    sum[j]=fmaf(dot,scale,sum[j]);
                } else {
                    float dot=fmaf(w0*scale,x.x,sum[j]);
                    dot=fmaf(w1*scale,x.y,dot);
                    dot=fmaf(w2*scale,x.z,dot);
                    sum[j]=fmaf(w3*scale,x.w,dot);
                }
            }
        }
    }
    #pragma unroll
    for (int j=0; j<batch; ++j) {
        float v=sum[j];
        for (int step=0; step<3; ++step) {
            int d=step==0 ? 4 : step;
#ifdef __HIPCC__
            v+=__shfl_xor(v,d,8);
#else
            v+=__shfl_xor_sync(0xffffffff,v,d,8);
#endif
        }
        if (!lane && (exact || j<job.count)) {
            if constexpr (!down) {
                float c=ordered_clamp(v);
                v=round_bf(c*c);
            }
            int col=down ? row : (row & ~31)+(row%8)*4+(row%32)/8;
            int dst=job.slots[j];
#ifdef __HIPCC__
            if constexpr (down && exact) dst=job.output+j;
#endif
            // The up result was rounded above. Preserve its high bits
            // exactly while halving bulk intermediate traffic.
            if constexpr (!down && exact)
                reinterpret_cast<uint16_t*>(output)[dst*4096+col]=__float_as_uint(v)>>16;
            else output[dst*(down ? 768 : 4096)+col]=v;
        }
    }
}

template<bool down,int batch>
__global__ void vector_rows(const Group* jobs, const float* input, float* output) {
    constexpr int width = down ? 4096 : 768;
    constexpr int blocks = width/32;
    int lane=threadIdx.x%8, row=blockIdx.x*16+threadIdx.x/8;
    const Group& job=jobs[blockIdx.y];
    const uint8_t* packed=job.w+(down ? matrix_bytes : 0);
    const uint8_t* scales=packed+768*4096/2;
    float sum[batch]={};
    for (int i=lane; i<blocks; i+=8) {
        int b=row*blocks+i;
        uint4 bytes=reinterpret_cast<const uint4*>(packed)[b];
        const unsigned vals[4]={bytes.x,bytes.y,bytes.z,bytes.w};
        float scale=__uint_as_float(unsigned(scales[b])<<23);
        #pragma unroll
        for (int j=0; j<batch; ++j) {
            if (j>=job.count) break;
            int slot=job.slots[j];
            auto x=reinterpret_cast<const float4*>(input+(down ? slot : slot/10)*width+i*32);
            float dot=0;
            #pragma unroll
            for (int k=0; k<4; ++k) {
                float4 a=x[k], c=x[k+4];
                unsigned v=vals[k];
                dot=fmaf(elem(v),a.x,dot);
                dot=fmaf(elem(v>>8),a.y,dot);
                dot=fmaf(elem(v>>16),a.z,dot);
                dot=fmaf(elem(v>>24),a.w,dot);
                dot=fmaf(elem(v>>4),c.x,dot);
                dot=fmaf(elem(v>>12),c.y,dot);
                dot=fmaf(elem(v>>20),c.z,dot);
                dot=fmaf(elem(v>>28),c.w,dot);
            }
            sum[j]=fmaf(dot,scale,sum[j]);
        }
    }
    #pragma unroll
    for (int j=0; j<batch; ++j) {
        float v=sum[j];
        for (int d=4; d; d>>=1) {
#ifdef __HIPCC__
            v+=__shfl_xor(v,d,8);
#else
            v+=__shfl_xor_sync(0xffffffff,v,d,8);
#endif
        }
        if (!lane && j<job.count) {
            if constexpr (!down) {
                float c=v>0 ? round_bf(16*tanhf(v/16)) : 0;
                v=round_bf(c*c);
            }
            output[job.slots[j]*(down ? 768 : 4096)+row]=v;
        }
    }
}

// All verification routes use isolated arithmetic, even in a full group.
template<bool checking=false,class T,class Stream>
void launch_grouped(const Group* jobs, const int* counts, const T* x, float* tiled,
                    int rows, float* hidden, float* y, Stream stream) {
    tile_latent<<<rows,192,0,stream>>>(x,reinterpret_cast<ushort4*>(tiled));
    auto launch = [&]<int B>() {
        int n=counts[B];
        if (!n) return;
        mx_rows<false,B,true,checking><<<dim3(256,n),128,0,stream>>>(jobs,tiled,hidden);
        mx_rows<true,B,true,checking><<<dim3(48,n),128,0,stream>>>(jobs,hidden,y);
        jobs+=n;
    };
    launch.template operator()<1>();
    launch.template operator()<2>();
    launch.template operator()<3>();
    launch.template operator()<4>();
    launch.template operator()<5>();
    launch.template operator()<6>();
    launch.template operator()<7>();
    launch.template operator()<8>();
}

template<class Stream>
void launch_experts(const Group* jobs, int n, int max_batch, const float* x,
                    float* hidden, float* y, Stream stream, bool ordered) {
    if (!n) return;
    auto launch = [&]<int B>() {
        if (ordered) {
            mx_rows<false,B><<<dim3(256,n),128,0,stream>>>(jobs,x,hidden);
            mx_rows<true,B><<<dim3(48,n),128,0,stream>>>(jobs,hidden,y);
        } else {
            vector_rows<false,B><<<dim3(256,n),128,0,stream>>>(jobs,x,hidden);
            vector_rows<true,B><<<dim3(48,n),128,0,stream>>>(jobs,hidden,y);
        }
    };
    if (max_batch==1) launch.template operator()<1>();
    else if (max_batch<=2) launch.template operator()<2>();
    else if (max_batch<=4) launch.template operator()<4>();
    else launch.template operator()<8>();
}
}
