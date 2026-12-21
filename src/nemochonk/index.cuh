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

// Prefill rows have no speculative branches. Keep one block per independent
// row and refine only the bin straddling rank 2048. Integer counts and two
// ordered scans reproduce the serial selector's earliest-position tie break.
__global__ void prompt_select(const float* scores,int stride,int start,int* output) {
    const int row=blockIdx.x, t=threadIdx.x, n=start+row+1;
    auto dst=output+row*width;
    if (n<=width) {
        for (int j=t;j<width;j+=256) dst[j]=j<n ? j : -1;
        return;
    }
    const float* x=scores+row*stride;
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[2048], candidates[1024], cached;
    __shared__ unsigned cutoff;
    __shared__ int ties;
    if (!t) { cached=0; cutoff=0; ties=width; }
    __syncthreads();
    #pragma unroll
    for (int pass=0;pass<3;++pass) {
        constexpr int shifts[]={21,10,0};
        int shift=shifts[pass], bins=pass==2 ? 1024 : 2048;
        unsigned mask=pass==0 ? 0u : (pass==1 ? ~0u<<21 : ~0u<<10);
        unsigned prefix=cutoff;
        int need=ties;
        for (int j=t;j<bins;j+=256) hist[j]=0;
        __syncthreads();
        bool use_cache=pass==2 && cached<=1024;
        int length=use_cache ? int(cached) : n;
        for (int j=t;j<length;j+=256) {
            unsigned k=use_cache ? candidates[j] : key(x[j]);
            if ((k&mask)!=prefix) continue;
            atomicAdd(&hist[(k>>shift)&(bins-1)],1u);
            if (pass==1) {
                unsigned i=atomicAdd(&cached,1u);
                if (i<1024) candidates[i]=k;
            }
        }
        __syncthreads();
        int step=bins/256, hi=bins-1-t*step, count=0;
        for (int j=0;j<step;++j) count+=hist[hi-j];
        int before;
        Scan(scan).ExclusiveSum(count,before);
        if (before<need && need<=before+count) {
            int k=need-before;
            for (int j=hi;;--j) {
                if (k<=int(hist[j])) {
                    cutoff=prefix|(unsigned(j)<<shift);
                    ties=k;
                    break;
                }
                k-=hist[j];
            }
        }
        __syncthreads();
    }
    // A warp owns a contiguous interval. Count on the first scan, then
    // emit using ballot ranks, keeping loads coalesced even on long rows.
    int lane=t%32, warp=t/32, words=(n+31)/32;
    int first=words*warp/8, end=words*(warp+1)/8;
    int above=0,equal=0;
    for (int w=first;w<end;++w) {
        int j=w*32+lane;
        unsigned k=j<n ? key(x[j]) : 0;
        above+=__popc(__ballot_sync(~0u,j<n && k>cutoff));
        equal+=__popc(__ballot_sync(~0u,j<n && k==cutoff));
    }
    int previous,offset;
    Scan(scan).ExclusiveSum(lane ? 0 : equal,previous);
    __syncthreads();
    int take=min(equal,max(0,ties-__shfl_sync(~0u,previous,0)));
    Scan(scan).ExclusiveSum(lane ? 0 : above+take,offset);
    int at=__shfl_sync(~0u,offset,0);
    unsigned lower=(1u<<lane)-1;
    for (int w=first;w<end;++w) {
        int j=w*32+lane;
        unsigned k=j<n ? key(x[j]) : 0;
        unsigned tied=__ballot_sync(~0u,j<n && k==cutoff);
        bool keep=j<n && (k>cutoff || (k==cutoff && __popc(tied&lower)<take));
        unsigned selected=__ballot_sync(~0u,keep);
        if (keep) dst[at+__popc(selected&lower)]=j;
        at+=__popc(selected);
        take=max(0,take-int(__popc(tied)));
    }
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
