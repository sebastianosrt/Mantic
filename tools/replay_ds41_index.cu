// Replay captured DS4.1 activations through the production scoring/selection APIs.
#include "kernels/cuda/attention_common.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds = mantic::kernels::dsv4;
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T))); }
    ~Device() { if (p) cudaFree(p); }
    void put(const std::vector<T>& x) { ck(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T> x(n); ck(cudaMemcpy(x.data(), p, n*sizeof(T), cudaMemcpyDeviceToHost)); return x; }
};
template<class T> std::vector<T> read(std::ifstream& f, size_t n) {
    std::vector<T> a(n); f.read((char*)a.data(), (std::streamsize)(n*sizeof(T)));
    if (!f) throw std::runtime_error("truncated fixture"); return a;
}
std::vector<int> ordered(const float* s, int n, int top) {
    std::vector<int> ids(n); std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin()+top, ids.end(), [s](int a, int b) {
        return s[a] > s[b] || (s[a] == s[b] && a < b);
    }); ids.resize(top); return ids;
}
int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) { std::fprintf(stderr,"usage: replay_ds41_index FIXTURE [--require-exact]\n"); return 2; }
    const bool exact = argc == 3;
    if (exact && std::string(argv[2]) != "--require-exact") return 2;
    std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
    const auto bytes = f.tellg(); f.seekg(0);
    char magic[8]; f.read(magic, 8);
    auto h = read<uint32_t>(f, 8);
    if (std::memcmp(magic,"DS41IDX1",8) || h[0]!=32 || h[1]!=128 || (h[2]!=1 && h[2]!=2) ||
        h[3]>262144 || h[4]<1 || h[4]>32 || h[3]+h[4]>262144 || h[5]!=(h[3]+h[4])/h[2] ||
        h[5]==0 || h[6]>=40 || h[7]!=0) throw std::runtime_error("invalid fixture header");
    const int H=h[0], ratio=h[2], p0=h[3], T=h[4], N=h[5];
    const size_t nq=(size_t)T*H*128, nk=(size_t)N*128, nw=(size_t)T*H, ns=(size_t)T*N;
    if (bytes != (std::streamoff)(40 + nq*4 + nk*2 + nw*4 + ns*4)) throw std::runtime_error("fixture size mismatch");
    const auto q=read<float>(f,nq); const auto k=read<uint16_t>(f,nk);
    const auto w=read<float>(f,nw), ref=read<float>(f,ns);
    Device<float> dq(nq), dw(nw), score(ns), scratch(N+2*T); Device<uint16_t> dk(nk); Device<int> sel((size_t)T*512);
    const bool refine = ds::indexer_batch_refinement_enabled(H,ratio);
    Device<int> list((size_t)T*2049);
    dq.put(q);dw.put(w);dk.put(k);
    cudaStream_t stream; ck(cudaStreamCreate(&stream));
    cudaEvent_t begin,end;ck(cudaEventCreate(&begin));ck(cudaEventCreate(&end));
    std::vector<float> times;
    for (int i=0;i<7;++i) {
        dq.put(q); // APIs may use query storage as scratch; uploads excluded from timing.
        ck(cudaEventRecord(begin,stream));
        ds::indexer_batch_scores(dq.p,dk.p,dw.p,H,ratio,p0,T,score.p,N,stream);
        if(refine)ds::indexer_batch_refine(dq.p,dk.p,dw.p,ratio,p0,T,score.p,N,512,sel.p,512,scratch.p,list.p,stream);
        ck(cudaEventRecord(end,stream));ck(cudaEventSynchronize(end));ck(cudaGetLastError());
        float ms=0;ck(cudaEventElapsedTime(&ms,begin,end));if(i>=2)times.push_back(ms);
    }
    ds::indexer_batch_select(score.p,N,ratio,p0,T,512,sel.p,512,stream);
    ck(cudaStreamSynchronize(stream));
    const auto out=score.get(ns); const auto ids=sel.get((size_t)T*512);
    double d2=0,r2=0,max_abs=0;size_t different=0,order_diff=0,set_diff=0,blocks_diff=0,refined=0;
    for(int t=0;t<T;++t) {
        const int n=(p0+t+1)/ratio,top=std::min(512,n);
        for(int j=0;j<n;++j) {
            const size_t i=(size_t)t*N+j;
            if(refine && out[i]==-INFINITY)continue;
            ++refined;
            if(!std::isfinite(out[i]) || !std::isfinite(ref[i])) throw std::runtime_error("nonfinite visible score");
            const double d=(double)out[i]-ref[i];d2+=d*d;r2+=(double)ref[i]*ref[i];
            max_abs=std::max(max_abs,std::abs(d));different+=out[i]!=ref[i];
        }
        auto want=ordered(ref.data()+(size_t)t*N,n,top);
        std::vector<int> got(ids.begin()+(size_t)t*512,ids.begin()+(size_t)t*512+top);
        for(int i=0;i<top;++i) { if(got[i]<0 || got[i]>=n)throw std::runtime_error("invalid selected ID");order_diff+=got[i]!=want[i]; }
        auto sorted=got;std::sort(sorted.begin(),sorted.end());
        if(std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())throw std::runtime_error("duplicate selected ID");
        std::sort(want.begin(),want.end());
        for(int x:got)set_diff+=!std::binary_search(want.begin(),want.end(),x);
        if(h[6]==20 && n>16384) {
            const int nb=(n+7)/8;std::vector<float>a(nb,-INFINITY),b(nb,-INFINITY);
            for(int j=0;j<n;++j){a[j/8]=std::max(a[j/8],ref[(size_t)t*N+j]);b[j/8]=std::max(b[j/8],out[(size_t)t*N+j]);}
            a.back()=b.back()=INFINITY;auto ai=ordered(a.data(),nb,2048),bi=ordered(b.data(),nb,2048);
            std::sort(ai.begin(),ai.end());for(int x:bi)blocks_diff+=!std::binary_search(ai.begin(),ai.end(),x);
        }
    }
    std::sort(times.begin(),times.end());
    std::printf("{\"layer\":%u,\"position\":%d,\"rows\":%d,\"keys\":%d,\"score_differences\":%zu,"
                "\"max_abs\":%.12g,\"nrmse\":%.12g,\"ordered_top512_differences\":%zu,"
                "\"top512_membership_differences\":%zu,\"candidate_membership_differences\":%zu,\"compared_scores\":%zu,\"median_ms\":%.6f}\n",
                h[6],p0,T,N,different,max_abs,std::sqrt(d2/std::max(r2,1e-30)),order_diff,set_diff,blocks_diff,refined,times[times.size()/2]);
    ck(cudaEventDestroy(begin));ck(cudaEventDestroy(end));ck(cudaStreamDestroy(stream));
    return exact && (different || order_diff || set_diff || blocks_diff) ? 1 : 0;
} catch(const std::exception& e) { std::fprintf(stderr,"replay: %s\n",e.what());return 2; }
