#pragma once
#include "runtime.cuh"
#include <cub/block/block_scan.cuh>

namespace mantic::nemo::index {
// Each verification row can search a different history and a different
// branch. Parallelize a long scan over multiple SMs, then combine integer
// counts. Preserve chronological order, including ties at the cutoff.
constexpr int partitions=32, width=2048, max_keys=262144;
struct Scratch {
    unsigned prefix, remaining;
    unsigned bins[partitions][256];
    uint2 masks[max_keys/32];
};

__device__ inline int physical(int i,int start,const Path& path) {
    return i<start ? i : start+path.rows[i-start];
}
__device__ inline unsigned key(float value) {
    unsigned u=__float_as_uint(value);
    return u>>31 ? ~u : u^0x80000000u;
}

__global__ void histogram(const float* scores,int stride,const Proposal* plan,
                          Scratch* scratch,int shift) {
    int r=blockIdx.y, start=plan->position[r], lane=threadIdx.x;
    const auto& path=plan->paths[r];
    if (start+path.size<=width) return;
    auto& row=scratch[r];
    __shared__ unsigned bins[256];
    bins[lane]=0;
    __syncthreads();
    unsigned prefix=shift==24 ? 0 : row.prefix;
    unsigned mask=shift==24 ? 0 : ~0u<<(shift+8);
    for (int i=blockIdx.x*256+lane;i<start+path.size;i+=gridDim.x*256) {
        auto bits=key(scores[r*stride+physical(i,start,path)]);
        if ((bits&mask)==prefix) atomicAdd(bins+((bits>>shift)&255),1u);
    }
    __syncthreads();
    row.bins[blockIdx.x][lane]=bins[lane];
}

__global__ void threshold(const Proposal* plan,Scratch* scratch,int parts,int shift) {
    int r=blockIdx.x, digit=255-threadIdx.x;
    if (plan->position[r]+plan->paths[r].size<=width) return;
    auto& row=scratch[r];
    unsigned sum=0;
    for (int i=0;i<parts;++i) sum+=row.bins[i][digit];
    using Scan=cub::BlockScan<unsigned,256>;
    __shared__ typename Scan::TempStorage storage;
    unsigned previous, k=shift==24 ? width : row.remaining;
    Scan(storage).ExclusiveSum(sum,previous);
    __syncthreads();
    if (previous<k && k<=previous+sum) {
        row.prefix=(shift==24 ? 0 : row.prefix)|(unsigned(digit)<<shift);
        row.remaining=k-previous;
    }
}

__global__ void classify(const float* scores,int stride,const Proposal* plan,Scratch* scratch) {
    int r=blockIdx.y, start=plan->position[r], i=blockIdx.x*256+threadIdx.x;
    const auto& path=plan->paths[r];
    int length=start+path.size;
    if (length<=width || (i&~31)>=length) return;
    auto& row=scratch[r];
    unsigned bits=i<length ? key(scores[r*stride+physical(i,start,path)]) : 0;
    unsigned above=__ballot_sync(0xffffffff,i<length && bits>row.prefix);
    unsigned tied=__ballot_sync(0xffffffff,i<length && bits==row.prefix);
    if (!(i&31)) row.masks[i/32]=make_uint2(above,tied);
}

__global__ void compact(const Proposal* plan,const Scratch* scratch,int* out) {
    int r=blockIdx.x, start=plan->position[r], lane=threadIdx.x;
    const auto& path=plan->paths[r];
    int length=start+path.size;
    out+=r*width;
    if (length<=width) {
        for (int i=lane;i<width;i+=256) out[i]=i<length ? physical(i,start,path) : -1;
        return;
    }
    const auto& row=scratch[r];
    int words=(length+31)/32, first=lane*words/256, end=(lane+1)*words/256;
    int above=0, equal=0;
    for (int w=first;w<end;++w) {
        uint2 m=row.masks[w];
        above+=__popc(m.x);
        equal+=__popc(m.y);
    }
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage storage;
    int previous, offset;
    Scan(storage).ExclusiveSum(equal,previous);
    __syncthreads();
    int take=min(equal,max(0,int(row.remaining)-previous));
    Scan(storage).ExclusiveSum(above+take,offset);
    for (int w=first;w<end;++w) {
        uint2 m=row.masks[w];
        while (take && m.y) {
            m.x|=m.y&-m.y;
            m.y&=m.y-1;
            --take;
        }
        for (;m.x;m.x&=m.x-1) out[offset++]=physical(w*32+__ffs(m.x)-1,start,path);
    }
}

inline void select(const float* scores,int stride,int rows,int longest,const Proposal* plan,
                   Scratch* scratch,int* out,cudaStream_t stream) {
    int parts=std::min(partitions,(longest+4095)/4096);
    for (int shift=24;shift>=0;shift-=8) {
        histogram<<<dim3(parts,rows),256,0,stream>>>(scores,stride,plan,scratch,shift);
        threshold<<<rows,256,0,stream>>>(plan,scratch,parts,shift);
    }
    classify<<<dim3((longest+255)/256,rows),256,0,stream>>>(scores,stride,plan,scratch);
    compact<<<rows,256,0,stream>>>(plan,scratch,out);
}
}
