#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/attention.hpp"
#include "mantic/model.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ds = mantic::kernels::dsv4;
namespace d41 = mantic::kernels::dsv41;
void ck(cudaError_t e) { if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(1,n)*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& x) { ck(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T>x(n);ck(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return x; }
};
void require(bool v, const char* msg) { if(!v) throw std::runtime_error(msg); }
std::mt19937 rng(41);
FILE* prefill_dump = nullptr;
float random_value() { return (int(rng()%2001)-1000)*.001f; }
std::vector<float> floats(size_t n) { std::vector<float>x(n);for(auto&v:x)v=random_value();return x; }
std::vector<uint16_t> halves(size_t n) {
    std::vector<uint16_t>x(n);for(auto&v:x){__half h=__float2half(random_value());std::memcpy(&v,&h,2);}return x;
}

// The prefill oracle must not change when an experimental dispatch is enabled.
// In particular, raw MMA proposals are not the exact FP32 scores being tested.
__global__ void prefill_reference(const float* q,const uint16_t* K,const float* w,
                                  int ratio,int p0,float* score,int ld) {
    const int t=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=(p0+t+1)/ratio)return;
    float acc=0;
    for(int h=0;h<32;++h) {
        float dot=0;
        for(int k=0;k<128;++k)
            dot=fmaf(q[((size_t)t*32+h)*128+k],__half2float(__ushort_as_half(K[(size_t)j*128+k])),dot);
        acc=fmaf(fmaxf(dot,0.f),w[t*32+h],acc);
    }
    score[(size_t)t*ld+j]=acc;
}

void index_case(int ratio, int p0, int T, bool compact, bool bench = false) {
    constexpr int heads=32, dim=128, top=512, blocks=2048;
    const int n=(p0+T)/ratio, ld=n+5;
    Buffer<float>q((size_t)T*heads*dim),w(T*heads),a((size_t)T*ld),b((size_t)T*ld);
    Buffer<uint16_t>k((size_t)n*dim);
    Buffer<int>ids(T*blocks),sa(T*top),sb(T*top);
    q.put(floats((size_t)T*heads*dim)); w.put(floats(T*heads)); k.put(halves((size_t)n*dim));
    std::vector<int> selected(T*blocks);
    std::vector<std::vector<bool>> keep(T);
    if(compact) for(int t=0;t<T;++t) {
        const int B=((p0+t+1)/ratio+7)/8;
        require(B>blocks,"compact precondition");
        std::vector<int> all(B);std::iota(all.begin(),all.end(),0);std::shuffle(all.begin(),all.end(),rng);
        // Last block must be retained, including a partially visible one.
        std::swap(all[0],*std::find(all.begin(),all.end(),B-1));
        keep[t].assign(B,false);
        for(int i=0;i<blocks;++i){selected[t*blocks+i]=all[i];keep[t][all[i]]=true;}
    }
    if(compact)ids.put(selected);
    for(int t=0;t<T;++t) ds::indexer_scores(q.p+(size_t)t*heads*dim,k.p,w.p+t*heads,heads,(p0+t+1)/ratio,a.p+(size_t)t*ld,nullptr);
    auto reference=a.get((size_t)T*ld);
    if(compact) {
        for(int t=0;t<T;++t)for(int j=0;j<(p0+t+1)/ratio;++j)if(!keep[t][j/8])reference[(size_t)t*ld+j]=-INFINITY;
        a.put(reference);
    }
    ds::indexer_window_scores(q.p,k.p,w.p,heads,ratio,p0,T,b.p,ld,compact?ids.p:nullptr,blocks,nullptr);
    auto result=b.get((size_t)T*ld);
    for(int t=0;t<T;++t)for(int j=0;j<(p0+t+1)/ratio;++j)
        require(std::memcmp(&reference[(size_t)t*ld+j],&result[(size_t)t*ld+j],sizeof(float))==0,"window score differs");
    ds::indexer_batch_select(a.p,ld,ratio,p0,T,top,sa.p,top,nullptr);
    ds::indexer_batch_select(b.p,ld,ratio,p0,T,top,sb.p,top,nullptr);
    auto ia=sa.get(T*top),ib=sb.get(T*top);
    for(int t=0;t<T;++t)for(int j=0;j<std::min(top,(p0+t+1)/ratio);++j)
        require(ia[t*top+j]==ib[t*top+j],"window selection differs");
    std::printf("index ratio=%d p0=%d T=%d compact=%d exact\n",ratio,p0,T,compact);
    if(compact) {
        // Prefill uses a different (serial FMA) reduction from decode. Test
        // both mask representations against that reference, including padded
        // mask strides and the partially visible forced-last block.
        prefill_reference<<<dim3((n+127)/128,T),128>>>(q.p,k.p,w.p,ratio,p0,a.p,ld);
        reference=a.get((size_t)T*ld);
        for(int t=0;t<T;++t)for(int j=0;j<(p0+t+1)/ratio;++j)if(!keep[t][j/8])reference[(size_t)t*ld+j]=-INFINITY;
        const size_t stride=(((size_t)n+7)/8+31)/16*16+16;
        Buffer<unsigned char>mask(T*stride);
        for(bool packed:{false,true}){
            std::vector<unsigned char>m(T*stride,0);
            for(int t=0;t<T;++t)for(int j=0;j<(int)keep[t].size();++j)if(keep[t][j]) {
                if(packed)m[(size_t)t*stride+j/8]|=1u<<(j%8);
                else m[(size_t)t*stride+j]=1;
            }
            mask.put(m);
            ds::indexer_masked_batch_scores(q.p,k.p,w.p,ratio,p0,T,b.p,ld,mask.p,stride,packed,ids.p,nullptr);
            result=b.get((size_t)T*ld);
            for(int t=0;t<T;++t)for(int j=0;j<(p0+t+1)/ratio;++j)
                if(reference[(size_t)t*ld+j]!=result[(size_t)t*ld+j]) {
                    std::fprintf(stderr,"masked prefill ratio=%d p0=%d T=%d packed=%d row=%d key=%d: %.9g vs %.9g\n",
                        ratio,p0,T,packed,t,j,result[(size_t)t*ld+j],reference[(size_t)t*ld+j]);
                    require(false,"masked prefill score differs");
                }
            if(bench && !packed) {
                cudaEvent_t start,stop;ck(cudaEventCreate(&start));ck(cudaEventCreate(&stop));
                for(int mode=0;mode<2;++mode){
                    std::vector<float>times;
                    for(int repeat=0;repeat<9;++repeat){
                        ck(cudaEventRecord(start));
                        if(mode)ds::indexer_masked_batch_scores(q.p,k.p,w.p,ratio,p0,T,b.p,ld,mask.p,stride,false,ids.p,nullptr);
                        else ds::indexer_batch_scores(q.p,k.p,w.p,heads,ratio,p0,T,b.p,ld,nullptr);
                        ck(cudaEventRecord(stop));ck(cudaEventSynchronize(stop));float ms;ck(cudaEventElapsedTime(&ms,start,stop));
                        if(repeat>=2)times.push_back(ms);
                    }
                    std::sort(times.begin(),times.end());
                    std::printf("masked-prefill %s p0=%d T=%d median_ms=%.6f\n",mode?"compact":"dense",p0,T,times[3]);
                }
                cudaEventDestroy(start);cudaEventDestroy(stop);
            }
        }
        std::puts("prefill compact byte/packed masks exact");
    }
}

// Materialize keys only as each scalar query becomes legal. A pre-populated
// scalar reference would share the bug if a future write evicted a live key.
void causal_window_case(int p0, int T) {
    using Model = mantic::core::Ds41Model;
    constexpr int H=64, D=512, swa=128, ring=swa+Model::kSpecSlack;
    static_assert(ring >= swa + Model::kVerifyMax - 1);
    Buffer<float> q(T*H*D), o(T*H*D), ref(T*H*D), sink(H), part(T*H*64*(D+2));
    Buffer<uint16_t> raw(ring*D);
    Buffer<unsigned char> oq(T*H*D/32*36);
    q.put(std::vector<float>(T*H*D));
    sink.put(std::vector<float>(H));
    const auto rope=ds::make_rope(64,10000.f,1.f,0.f,0,0.f,0.f);
    std::vector<uint16_t> rows(ring*D);
    for (int t=0;t<T;++t) {
        rows[((p0+t)%ring)*D]=0x3c00;
        raw.put(rows);
        ds::attend(q.p+(size_t)t*H*D,raw.p,ring,swa,nullptr,nullptr,0,sink.p,H,D,64,rope,p0+t,
                   ref.p+(size_t)t*H*D,nullptr,t);
    }
    require(ds::attend_window(q.p,raw.p,ring,swa,nullptr,nullptr,512,0,sink.p,H,D,64,rope,p0,T,
                              o.p,oq.p,part.p,nullptr),"causal window dispatch rejected");
    require(ref.get(T*H*D)==o.get(T*H*D),"future write changed earlier attention");
}

void attention_case(int ratio,int p0,int T,bool bench) {
    constexpr int H=64,D=512,swa=128,ring=swa+8,top=512,nrot=64;
    const int nc=ratio?(p0+T)/ratio:0;
    Buffer<float>q((size_t)T*H*D),single((size_t)T*H*D),batch((size_t)T*H*D),sink(H),part((size_t)T*H*64*(D+2));
    Buffer<uint16_t>raw(ring*D),comp((size_t)nc*D);
    Buffer<int>sel(T*top);
    Buffer<unsigned char>sq((size_t)T*H*D/32*36),bq((size_t)T*H*D/32*36);
    q.put(floats((size_t)T*H*D));sink.put(floats(H));raw.put(halves(ring*D));comp.put(halves((size_t)nc*D));
    std::vector<int>ids(T*top);
    if(ratio)for(int t=0;t<T;++t) {
        int nv=(p0+t+1)/ratio;std::vector<int>all(nv);std::iota(all.begin(),all.end(),0);
        std::shuffle(all.begin(),all.end(),rng);std::copy_n(all.begin(),top,ids.begin()+t*top);
    }
    sel.put(ids);
    const auto rope=ds::make_rope(nrot,10000.f,1.f,0.f,0,0.f,0.f);
    auto reference=[&] {
        for(int t=0;t<T;++t)ds::attend(q.p+(size_t)t*H*D,raw.p,ring,swa,comp.p,ratio?sel.p+t*top:nullptr,
            ratio?top:0,sink.p,H,D,nrot,rope,p0+t,single.p+(size_t)t*H*D,nullptr,t,sq.p+(size_t)t*H*D/32*36);
    };
    auto candidate=[&] {
        require(ds::attend_window(q.p,raw.p,ring,swa,comp.p,sel.p,top,ratio,sink.p,H,D,nrot,rope,p0,T,
            batch.p,bq.p,part.p,nullptr),"window dispatch rejected");
    };
    reference();candidate();
    auto a=single.get((size_t)T*H*D),b=batch.get((size_t)T*H*D);
    require(std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0,"window attention differs");
    require(sq.get((size_t)T*H*D/32*36)==bq.get((size_t)T*H*D/32*36),"window q8 attention differs");
    std::printf("attention ratio=%d p0=%d T=%d float/q8 exact\n",ratio,p0,T);
    if(bench) {
        cudaEvent_t start,stop;ck(cudaEventCreate(&start));ck(cudaEventCreate(&stop));
        for(int mode=0;mode<2;++mode){
            ck(cudaEventRecord(start));for(int i=0;i<100;++i){if(mode)candidate();else reference();}
            ck(cudaEventRecord(stop));ck(cudaEventSynchronize(stop));float ms;ck(cudaEventElapsedTime(&ms,start,stop));
            std::printf("attention %s T=%d ratio=%d us=%.3f\n",mode?"window":"scalar",T,ratio,ms*10.f);
        }
        cudaEventDestroy(start);cudaEventDestroy(stop);
    }
}

void prefill_case(int ratio,int p0,int T,bool bench) {
    constexpr int H=64,D=512,swa=128,ring=512,top=512,nrot=64;
    const int nc=ratio?(p0+T)/ratio:0, hist=std::min(p0,swa);
    auto q=floats((size_t)T*H*D),sinks=floats(H);
    auto keys=halves((size_t)(hist+T)*D),cache=halves((size_t)nc*D);
    std::vector<uint16_t>raw(ring*D);
    for(int i=0;i<hist+T;++i)std::copy_n(keys.begin()+(size_t)i*D,D,raw.begin()+(size_t)((p0-hist+i)%ring)*D);
    std::vector<int>ids(T*top,-1);
    if(ratio)for(int t=0;t<T;++t) {
        int nv=(p0+t+1)/ratio;
        if(nv<=top)continue;
        std::vector<int>all(nv);std::iota(all.begin(),all.end(),0);std::shuffle(all.begin(),all.end(),rng);
        std::copy_n(all.begin(),top,ids.begin()+t*top);
    }
    Buffer<float>dq(q.size()),sink(H),a(q.size()),b(q.size());
    Buffer<uint16_t>dk(keys.size()),dc(cache.size()),dr(raw.size());Buffer<int>sel(ids.size());
    dq.put(q);sink.put(sinks);dk.put(keys);dc.put(cache);dr.put(raw);sel.put(ids);
    auto rope=ds::make_rope(nrot,10000.f,1.f,0.f,0,0.f,0.f);
    for(int t=0;t<T;++t){int nv=ratio?(p0+t+1)/ratio:0;
        ds::attend(dq.p+(size_t)t*H*D,dr.p,ring,std::min(p0+t+1,swa),dc.p,nv>top?sel.p+t*top:nullptr,
            std::min(nv,top),sink.p,H,D,nrot,rope,p0+t,a.p+(size_t)t*H*D,nullptr,t%8);
    }
    auto call=[&]{ds::attend_batch(dq.p,dk.p,hist,swa,dc.p,sel.p,top,-ratio,sink.p,H,D,nrot,rope,p0,T,b.p,nullptr);};
    call();auto ref=a.get(q.size()),got=b.get(q.size());double d2=0,r2=0,mx=0;
    if(prefill_dump) require(std::fwrite(got.data(),sizeof(float),got.size(),prefill_dump)==got.size(),"attention dump write failed");
    for(size_t i=0;i<ref.size();++i){
        require(std::isfinite(got[i]),"nonfinite prefill attention");double d=got[i]-ref[i];d2+=d*d;r2+=double(ref[i])*ref[i];mx=std::max(mx,std::abs(d));
    }
    double nrmse=std::sqrt(d2/std::max(r2,1.e-30));
    require(nrmse<5.e-4 && mx<2.e-4,"prefill attention numerical error");
    std::printf("prefill ratio=%d p0=%d T=%d max_abs=%.9g nrmse=%.9g\n",ratio,p0,T,mx,nrmse);
    if(bench){
        cudaEvent_t start,stop;ck(cudaEventCreate(&start));ck(cudaEventCreate(&stop));
        for(int i=0;i<2;++i)call();ck(cudaEventRecord(start));for(int i=0;i<20;++i)call();
        ck(cudaEventRecord(stop));ck(cudaEventSynchronize(stop));float ms;ck(cudaEventElapsedTime(&ms,start,stop));
        std::printf("prefill ratio=%d T=%d ms=%.6f\n",ratio,T,ms/20.f);cudaEventDestroy(start);cudaEventDestroy(stop);
    }
}

int main(int argc,char**argv) {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||count==0)return 77;
    const bool bench=argc==2&&std::strcmp(argv[1],"--bench")==0;
    const bool dump=argc==3&&std::strcmp(argv[1],"--prefill-dump")==0;
    const bool prefill=dump||(argc==2&&std::strcmp(argv[1],"--prefill")==0);
    const bool compact=argc==2&&std::strcmp(argv[1],"--compact-bench")==0;
    if(argc>1&&!bench&&!prefill&&!compact)return 2;
    try {
        if(compact){index_case(1,196096,128,true,true);return 0;}
        if(prefill){
            if(dump){prefill_dump=std::fopen(argv[2],"wb");require(prefill_dump,"cannot open attention dump");}
            for(int ratio:{0,1,2})for(int p:{0,1020,32765})for(int T:{3,37})prefill_case(ratio,p,T,false);
            for(int ratio:{0,2})prefill_case(ratio,32765,128,true);
            if(prefill_dump)require(std::fclose(prefill_dump)==0,"attention dump close failed");
            std::puts("PASS: prefill attention against scalar decode reference");return 0;
        }
        for(int ratio:{1,2})for(int p:{0,1021,16381,131069,262135})for(int T:{1,3,8}) {
            index_case(ratio,p,T,false);
            if((p+1)/ratio>16384)index_case(ratio,p,T,true);
        }
        for(int p:{127,134,1024})for(int T=1;T<=mantic::core::Ds41Model::kVerifyMax;++T)causal_window_case(p,T);
        for(int ratio:{0,1,2})for(int T:{1,3,8})attention_case(ratio,32765,T,bench);
        ck(cudaDeviceSynchronize());
        std::puts("PASS: verify score/selection/attention and quantization match the scalar calls exactly");
    }catch(const std::exception&e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
