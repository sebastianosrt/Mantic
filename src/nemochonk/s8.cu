#include "s8.cuh"
#include "strata/s8_codec.hpp"
#include "strata/s8_kernels.cuh"

namespace mantic::nemo {
// Encode in the reference format first. The GPU uses the same codes and
// expanded per-64 scales with no headers in the inner weight loop.
void encode_s8(Matrix dst,const BF* data,size_t count,size_t offset) {
    constexpr size_t tile=1<<21;
    require(count%256==0 && offset%256==0,"unaligned S8_K matrix");
    std::vector<int8_t> codes(std::min(count,tile));
    std::vector<float> scales(codes.size()/64);
    for (size_t start=0;start<count;start+=tile) {
        size_t n=std::min(count-start,tile);
        #pragma omp parallel for schedule(static) num_threads(12)
        for (size_t i=0;i<n;i+=256) {
            float values[256];
            uint8_t bytes[262];
            for (int j=0;j<256;++j) values[j]=float(data[start+i+j]);
            s8codec::fwht128_inplace(values,256);
            s8codec::encode_s8k_sb(values,bytes);
            float d=s8codec::fp16_to_fp32(bytes[0] | (bytes[1]<<8));
            for (int g=0;g<4;++g) scales[i/64+g]=d*(float(bytes[2+g])/255.f);
            memcpy(codes.data()+i,bytes+6,256);
        }
        check(cudaMemcpy(dst.codes+start+offset,codes.data(),n,cudaMemcpyHostToDevice));
        check(cudaMemcpy(dst.scales+(start+offset)/64,scales.data(),n/64*sizeof(float),cudaMemcpyHostToDevice));
    }
}

void S8::init(Arena& arena,int chunk) {
    capacity=chunk;
    size_t size=size_t(chunk)*12288;
    hi=arena.device<int8_t>(size);
    lo=arena.device<int8_t>(size);
    scales=arena.device<float>(size/128);
}

template<class T>
void S8::linear(const BF* x,Matrix w,T* y,int m,int n,int k,cudaStream_t stream) {
    using namespace s8kernels;
    require(m>0 && m<=capacity && k>0 && k%512==0 && k<=12288 && n>0 && n%2==0,
            "unsupported S8_K shape");
    // Two signed activation planes for both paths. Verification always
    // uses the same DP4A reduction, even for the last row of a joint batch.
    pptrunk::k_pp_xq<true,false><<<(m*(k/128)+7)/8,256,0,stream>>>
        (x,m,k,1,0,hi,lo,scales);
    if constexpr (std::is_same_v<T,BF>) {
        if (m>8) {
            constexpr int shared=2*(2*pptrunk::PP86_ATILE+pptrunk::PP86_BTILE+(64+128)*4);
            pptrunk::k_pp_gemm_sm86<true><<<((m+63)/64)*((n+127)/128),256,shared,stream>>>
                (hi,lo,scales,w.codes,w.scales,m,n,k,y);
            return;
        }
    }
    // The FP32 output kernels write at most eight rows per launch.
    for (int first=0;first<m;first+=8) {
        int count=std::min(m-first,8), offset=first*k;
        auto launch=[&]<int width>() {
            const int grid=(n+7)/8;
            if (k==3072)
                sm86q::k_gemv_q8dg<3072,width,true><<<grid,256,0,stream>>>
                    (w.codes,w.scales,hi+offset,lo+offset,scales+offset/128,count,n,y+first*n);
            else
                sm86q::k_gemv_q8dg_gen<width,true><<<grid,256,0,stream>>>
                    (w.codes,w.scales,hi+offset,lo+offset,scales+offset/128,count,n,k,y+first*n);
        };
        if (count==1) launch.template operator()<1>();
        else if (count==2) launch.template operator()<2>();
        else if (count<=4) launch.template operator()<4>();
        else launch.template operator()<8>();
    }
}
template void S8::linear(const BF*,Matrix,BF*,int,int,int,cudaStream_t);
template void S8::linear(const BF*,Matrix,float*,int,int,int,cudaStream_t);
}
