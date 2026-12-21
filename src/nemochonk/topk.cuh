#pragma once
#include "runtime.cuh"
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>

namespace mantic::nemo {
struct Candidate {
    float value;
    int id;
};

// Each contiguous tile keeps its best 64. Stable sorting preserves original
// token order across tiles at equal scores, including the two zero encodings.
// Propagate any nonfinite input as a sentinel all the way to the host.
template<bool first>
__global__ void best64(const float* logits,const Candidate* src,Candidate* dst) {
    using Sort=cub::BlockRadixSort<float,128,8,int>;
    __shared__ typename Sort::TempStorage storage;
    const int tile=blockIdx.y*gridDim.x+blockIdx.x;
    float keys[8];
    int ids[8];
    #pragma unroll
    for (int j=0;j<8;++j) {
        int i=tile*1024+threadIdx.x*8+j;
        if constexpr (first) {
            keys[j]=logits[i];
            ids[j]=i%V;
        } else {
            keys[j]=src[i].value;
            ids[j]=src[i].id;
        }
        if (!isfinite(keys[j])) {
            keys[j]=CUDART_INF_F;
            ids[j]=-1;
        }
    }
    // CUB's blocked order must agree with the token order on input.
    // Reconstruct from the original values when gathering the winners.
    Sort(storage).SortDescendingBlockedToStriped(keys,ids);
    if (threadIdx.x<64) {
        int id=ids[0];
        dst[tile*64+threadIdx.x]={id<0 ? CUDART_INF_F : logits[blockIdx.y*V+id],id};
    }
}

struct TopK {
    Candidate *tiles{}, *middle{}, *out{}, *host{};
    void init(Arena& arena) {
        tiles=arena.device<Candidate>(W*256*64);
        middle=arena.device<Candidate>(W*16*64);
        out=arena.device<Candidate>(W*64);
        host=arena.host<Candidate>(W*64);
    }
    void select(const float* logits,int rows,cudaStream_t stream) {
        best64<true><<<dim3(256,rows),128,0,stream>>>(logits,nullptr,tiles);
        best64<false><<<dim3(16,rows),128,0,stream>>>(logits,tiles,middle);
        best64<false><<<dim3(1,rows),128,0,stream>>>(logits,middle,out);
        check(cudaMemcpyAsync(host,out,rows*64*sizeof(Candidate),cudaMemcpyDeviceToHost,stream));
    }
};
}
