#include "experts.hpp"
#include <immintrin.h>
#include <bit>
#include <cmath>
#include <algorithm>
#include <omp.h>

namespace mantic::nemo {
// Eight MXFP4 blocks form a 128-byte tile. Give each lane its
// four nibbles per block in a single aligned vector load.
void pack_ordered(const uint8_t* src,uint8_t* dst) {
    constexpr int blocks=768*4096/32;
    const auto permute=_mm_setr_epi8(0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15);
    for (int k=0;k<blocks;k+=8) {
        __m128i x[8],y[8],z[8];
        for (int i=0;i<8;++i) {
            auto ptr=src+(k+i)*17;
            dst[blocks*16+k+i]=ptr[0];
            x[i]=_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(ptr+1)),permute);
        }
        for (int i=0;i<8;i+=2) {
            y[i]=_mm_unpacklo_epi16(x[i],x[i+1]);
            y[i+1]=_mm_unpackhi_epi16(x[i],x[i+1]);
        }
        for (int i=0;i<8;i+=4) for (int j=0;j<2;++j) {
            z[i+2*j]=_mm_unpacklo_epi32(y[i+j],y[i+j+2]);
            z[i+2*j+1]=_mm_unpackhi_epi32(y[i+j],y[i+j+2]);
        }
        auto out=reinterpret_cast<__m128i*>(dst)+k;
        for (int i=0;i<4;++i) {
            _mm_store_si128(out+i*2,_mm_unpacklo_epi64(z[i],z[i+4]));
            _mm_store_si128(out+i*2+1,_mm_unpackhi_epi64(z[i],z[i+4]));
        }
    }
}

// Positive floats sort in bit order. Each entry is the first FP32
// input that rounds above the corresponding BF16 activation.
void build_clamp_edges(unsigned* edges) {
    for (unsigned bin=0;bin<clamp_bins;++bin) {
        unsigned lo=0, hi=std::bit_cast<unsigned>(64.f);
        while (lo<hi) {
            unsigned mid=(lo+hi)/2;
            float y=16*std::tanh(std::bit_cast<float>(mid)/16);
            auto bits=std::bit_cast<unsigned>(y);
            unsigned rounded=(bits+32767+((bits>>16)&1))>>16;
            if (rounded>bin) hi=mid;
            else lo=mid+1;
        }
        edges[bin]=lo;
    }
}

namespace {
inline float bf(float x) {
    auto u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<float>((u + 32767 + ((u >> 16)&1)) & 0xffff0000u);
}

template<bool down, int batch>
inline void rows(const Group& job, int start, const float* input, float* output) {
    constexpr int width = down ? 4096 : 768;
    constexpr int blocks = width/32;
    const auto lut = _mm512_setr_ps(0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6);
    auto packed = job.w + (down ? matrix_bytes : 0);
    auto scales = packed + 768*4096/2;
    const float* x[batch];
    for (int j=0; j<batch; ++j) {
        int route=job.slots[j];
        x[j]=input+(down ? route : route/10)*width;
    }
    for (int row=start; row<start+16; ++row) {
        __m512 sum[batch];
        for (auto& s : sum) s = _mm512_setzero_ps();
        for (int b=row*blocks; b<(row+1)*blocks; ++b) {
            auto word=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(packed+b*16)));
            auto scale=_mm512_castsi512_ps(_mm512_set1_epi32(uint32_t(scales[b])<<23));
            auto a=_mm512_mul_ps(scale,_mm512_permutexvar_ps(word,lut));
            auto c=_mm512_mul_ps(scale,_mm512_permutexvar_ps(_mm512_srli_epi32(word,4),lut));
            for (int j=0; j<batch; ++j) {
                auto p=x[j]+(b-row*blocks)*32;
                sum[j]=_mm512_fmadd_ps(a,_mm512_loadu_ps(p),sum[j]);
                sum[j]=_mm512_fmadd_ps(c,_mm512_loadu_ps(p+16),sum[j]);
            }
        }
        for (int j=0; j<batch; ++j) {
            float v=_mm512_reduce_add_ps(sum[j]);
            if constexpr (!down) {
                float c=v>0 ? bf(16*std::tanh(v/16)) : 0;
                v=bf(c*c);
            }
            output[job.slots[j]*(down ? 768 : 4096)+row]=v;
        }
    }
}

template<bool down>
void run(const Group* jobs, int count, const float* x, float* y) {
    constexpr int tiles = (down ? 768 : 4096)/16;
    #pragma omp for schedule(dynamic, 8)
    for (int i=0; i<count*tiles; ++i) {
        auto& job=jobs[i/tiles];
        int start=i%tiles*16;
        switch (job.count) {
#define GROUP(n) case n: rows<down,n>(job,start,x,y); break
            GROUP(1); GROUP(2); GROUP(3); GROUP(4);
            GROUP(5); GROUP(6); GROUP(7); GROUP(8);
#undef GROUP
        }
    }
}
}
void cpu_experts(const Group* jobs, int count, const float* x, float* hidden, float* y, int threads) {
    if (!count) return;
    #pragma omp parallel num_threads(threads)
    {
        run<false>(jobs,count,x,hidden);
        run<true>(jobs,count,hidden,y);
    }
}
}
