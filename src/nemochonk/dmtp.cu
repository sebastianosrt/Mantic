#include "dmtp.cuh"
#include "strata/mtp.cuh"
#include "strata/s8_codec.hpp"
#include <nlohmann/json.hpp>
#include <dlfcn.h>
#include <fstream>
#include <numeric>

namespace mantic::nemo {
namespace {
using namespace mtp;
using json=nlohmann::json;

// File hashes are pinned by the launcher. Still validate all lengths,
// strides, codecs and indices here before any pointer reaches a kernel.
struct Pack {
    std::ifstream file;
    size_t off[6], len[6];
    json tensors;
    template<class T> T read(size_t pos) {
        T x;
        file.seekg(pos);
        file.read(reinterpret_cast<char*>(&x),sizeof(x));
        return x;
    }
    void bytes(int section,size_t offset,void* out,size_t n) {
        require(offset<=len[section] && n<=len[section]-offset,"invalid DMTP extent");
        file.seekg(off[section]+offset);
        file.read(static_cast<char*>(out),n);
    }
    explicit Pack(const std::string& path):file(path,std::ios::binary|std::ios::ate) {
        file.exceptions(std::ios::failbit|std::ios::badbit);
        size_t size=file.tellg();
        require(size==1075544064 && read<uint64_t>(0)==0x0100415441525453ULL &&
                read<uint16_t>(14)==6,"not a Preview DMTP-5 pack");
        for (int i=0;i<6;++i) {
            off[i]=read<uint64_t>(32+64*i);
            len[i]=read<uint64_t>(40+64*i);
            require(off[i]<=size && len[i]<=size-off[i],"invalid DMTP section");
        }
        require(len[0]<=1<<20 && len[3]==E*32 && len[4]==984612864,"invalid DMTP directory");
        std::vector<char> input(len[0]), output(4<<20);
        bytes(0,0,input.data(),input.size());
        std::unique_ptr<void,int(*)(void*)> lib(dlopen("libzstd.so.1",RTLD_LOCAL|RTLD_NOW),dlclose);
        require(bool(lib),"DMTP needs libzstd");
        using Size=size_t(*)(const void*,size_t);
        using Decode=size_t(*)(void*,size_t,const void*,size_t);
        auto frame=reinterpret_cast<Size>(dlsym(lib.get(),"ZSTD_findFrameCompressedSize"));
        auto decode=reinterpret_cast<Decode>(dlsym(lib.get(),"ZSTD_decompress"));
        require(frame && decode,"missing zstd decoder");
        size_t n=frame(input.data(),input.size());
        require(n<=input.size(),"invalid DMTP manifest frame");
        size_t count=decode(output.data(),output.size(),input.data(),n);
        require(count<=output.size(),"invalid DMTP manifest");
        auto header=json::parse(output.begin(),output.begin()+count);
        require(header.at("num_experts")==E,"invalid DMTP expert count");
        for (auto& t:header.at("trunk_tensors")) {
            auto name=t.at("name").get<std::string>();
            require(!tensors.contains(name),"duplicate DMTP tensor");
            tensors[name]=t;
        }
    }
    void tensor(const std::string& name,const char* fmt,std::vector<int> dims,void* out,size_t n) {
        auto& t=tensors.at(name);
        require(t.at("shape")==dims && t.at("format")==fmt && t.at("bytes")==n &&
                t.value("fwht128",false)==bool(std::string_view(fmt)=="S8_K"),"invalid draft tensor "+name);
        bytes(1,t.at("offset").get<size_t>(),out,n);
    }
    BF* weight(Arena& a,const std::string& name,int rows,int cols=0) {
        size_t n=size_t(rows)*std::max(1,cols);
        std::vector<BF> host(n);
        if (!cols) {
            std::vector<float> vals(rows);
            tensor(name,"F32",{rows},vals.data(),n*4);
            for (int i=0;i<rows;++i) host[i]=BF(vals[i]);
        } else if (tensors.at(name).at("format")=="BF16") {
            tensor(name,"BF16",{rows,cols},host.data(),n*2);
        } else {
            std::vector<uint8_t> data(n/256*262);
            tensor(name,"S8_K",{rows,cols},data.data(),data.size());
            #pragma omp parallel for num_threads(8) schedule(static)
            for (size_t i=0;i<n;i+=256) {
                float v[256];
                s8codec::decode_s8k_sb(data.data()+i/256*262,v);
                s8codec::fwht128_inplace(v,256);
                for (int j=0;j<256;++j) host[i+j]=BF(v[j]);
            }
        }
        return a.upload(host.data(),n);
    }
    Matrix projection(Arena& a,const std::string& name,int rows,int cols) {
        size_t n=size_t(rows)*cols;
        std::vector<uint8_t> data(n/256*262);
        tensor(name,"S8_K",{rows,cols},data.data(),data.size());
        std::vector<int8_t> codes(n);
        std::vector<float> scales(n/64);
        for (size_t i=0;i<n;i+=256) {
            auto bytes=data.data()+i/256*262;
            auto d=s8codec::fp16_to_fp32(bytes[0] | (bytes[1]<<8));
            for (int j=0;j<4;++j) scales[i/64+j]=d*(float(bytes[2+j])/255.f);
            memcpy(codes.data()+i,bytes+6,256);
        }
        return {nullptr,a.upload(codes.data(),n),a.upload(scales.data(),n/64)};
    }
    ExpDesc* experts(Arena& a) {
        std::vector<ExpDesc> table(E);
        auto base=a.device<uint8_t>(len[4]);
        for (int i=0;i<E;++i) {
            auto p=off[3]+32*i;
            int code=read<uint8_t>(p+2);
            size_t pos=read<uint64_t>(p+8);
            unsigned width=code==DC_MX ? 1671168 : 860160;
            require((code==DC_MX || code==DC_E8P) && read<uint8_t>(p+3)==code &&
                read<uint16_t>(p+6)==3 && pos%16==0 && pos<=len[4]-2*width &&
                read<uint32_t>(p+16)==2*width && read<uint32_t>(p+20)==width,"invalid DMTP expert");
            table[i]={base+pos,width,uint8_t(code),uint8_t(code),uint16_t(code==DC_MX ? 0 : 3)};
        }
        std::vector<uint8_t> chunk(8<<20);
        for (size_t i=0;i<len[4];i+=chunk.size()) {
            auto n=std::min(chunk.size(),len[4]-i);
            bytes(4,i,chunk.data(),n);
            check(cudaMemcpy(base+i,chunk.data(),n,cudaMemcpyHostToDevice));
        }
        return a.upload(table.data(),E);
    }
};

__global__ void sum_mtp(const float* routes,const float* weights,float* out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    float sum=0;
    for (int j=0;j<K;++j) sum+=weights[j]*routes[j*L+i];
    out[i]=sum;
}
__global__ void inputs(const BF* table,const int* tokens,const BF* previous,const BF* hidden,BF* x) {
    int i=blockIdx.x*256+threadIdx.x,j=blockIdx.y;
    x[j*2*H+i]=table[size_t(tokens[j])*H+i];
    x[j*2*H+H+i]=j ? hidden[(j-1)*H+i] : previous[i];
}

__global__ void pair_norm(const BF* x,const BF* ne,const BF* nh,BF* out) {
    int t=threadIdx.x;
    int offset=blockIdx.x*H;
    auto weights=blockIdx.x%2 ? nh : ne;
    float sum=0;
    for (int i=t;i<H;i+=256) {
        float v=float(x[offset+i]);
        sum+=v*v;
    }
    __shared__ float partial[256];
    partial[t]=sum;
    __syncthreads();
    for (int d=128;d;d/=2) {
        if (t<d) partial[t]+=partial[t+d];
        __syncthreads();
    }
    float inv=rsqrtf(partial[0]/H+eps);
    for (int i=t;i<H;i+=256) out[offset+i]=BF(float(x[offset+i])*inv*float(weights[i]));
}
struct DraftModel final : Dmtp {
    static constexpr int vocab=65536, tiles=vocab/32, ring=MtpState::ring;
    cudaStream_t s;
    cublasHandle_t blas;
    bool graphs;
    const BF* emb;
    MtpState* slots;
    cudaGraphExec_t graph[4]{};
    BF *ne,*nh,*out_norm,*an,*fn,*pre,*gate,*up,*ones;
    S8 s8;
    Matrix linear,wq,wk,wv,wo,down,ff1,ff2;
    ExpDesc* experts;
    float *bias,*router,*weights,*routes,*sum,*scales,*split,*ml;
    int *ids,*tokens;
    uint8_t* lut;
    int8_t* aq;
    BF *x,*u,*input,*norm,*key,*value,*q,*att,*mix,*ff,*shared,*z,*routed,*prev;
    MtpRingMeta *meta,*hmeta;
    MtpLmHeadView head;
    int *vocab_ids,*cand;
    uint4* codes;
    __half2* scale;
    MtpActBlk32* act;
    float *rot,*tm,*tz,*vals;
    MtpProxyResult *best,*host;
    explicit DraftModel(Arena& a,const std::string& path,cudaStream_t stream,cublasHandle_t b,
                        const BF* table,Matrix lm,int chunk,int parallel,bool capture)
        :s(stream),blas(b),graphs(capture),emb(table) {
        Pack pack(path);
        s8.init(a,chunk);
        ne=pack.weight(a,"mtp_norm_e.weight",H);
        nh=pack.weight(a,"mtp_norm_h.weight",H);
        linear=pack.projection(a,"mtp_linear.weight",H,H*2);
        out_norm=pack.weight(a,"mtp_norm.weight",H);
        std::string p="mtp_layers.0.";
        an=pack.weight(a,p+"attention_norm.weight",H);
        wq=pack.projection(a,p+"attention.wq.weight",I,H);
        wk=pack.projection(a,p+"attention.wk.weight",256,H);
        wv=pack.projection(a,p+"attention.wv.weight",256,H);
        wo=pack.projection(a,p+"attention.wo.weight",H,I);
        fn=pack.weight(a,p+"ffn_norm.weight",H);
        pre=pack.weight(a,p+"shortcut_moe_pre_norm.weight",H);
        gate=pack.weight(a,p+"gate.weight",E,H);
        down=pack.projection(a,p+"routed_expert_down_proj.weight",L,H);
        up=pack.weight(a,p+"routed_expert_up_proj.weight",H,L);
        ff1=pack.projection(a,p+"shared_experts.w1.weight",I,H);
        ff2=pack.projection(a,p+"shared_experts.w2.weight",H,I);
        std::vector<float> rb(E);
        pack.tensor(p+"router_biases","F32",{E},rb.data(),E*4);
        bias=a.upload(rb.data(),E);
        uint8_t e8[2048];
        pack.tensor("sq.e8p_tables","U8",{256,8},e8,sizeof(e8));
        lut=a.upload(e8,sizeof(e8));
        experts=pack.experts(a);
        slots=a.device<MtpState>(parallel);
        check(cudaMemsetAsync(slots,0,parallel*sizeof(MtpState),s));
        hmeta=a.host<MtpRingMeta>(parallel);
        meta=a.device<MtpRingMeta>(1);
        x=a.device<BF>(2*H*chunk);
        input=a.device<BF>(2*H*chunk);
        u=a.device<BF>(H*chunk);
        norm=a.device<BF>(H*chunk);
        key=a.device<BF>(256*chunk);
        value=a.device<BF>(256*chunk);
        tokens=a.device<int>(chunk);
        q=a.device<BF>(I);
        att=a.device<BF>(I);
        mix=a.device<BF>(H);
        ff=a.device<BF>(I);
        shared=a.device<BF>(H);
        z=a.device<BF>(L);
        routed=a.device<BF>(H);
        prev=a.device<BF>(parallel*H);
        ones=a.upload(std::vector<BF>(L,BF(1.f)).data(),L);
        router=a.device<float>(E);
        weights=a.device<float>(K);
        routes=a.device<float>(K*L);
        sum=a.device<float>(L);
        scales=a.device<float>(K*32);
        aq=a.device<int8_t>(K*8192);
        ids=a.device<int>(K);
        split=a.device<float>(16*I);
        ml=a.device<float>(16*16*2);
        head={lm.bf ? 0 : DC_S8,lm.codes,lm.scales,lm.bf};
        std::vector<int> list(vocab);
        std::iota(list.begin(),list.end(),0);
        vocab_ids=a.device<int>(vocab);
        codes=a.device<uint4>(tiles*48*32);
        scale=a.device<__half2>(tiles*48*32);
        rot=a.device<float>(H);
        act=a.device<MtpActBlk32>(96);
        tm=a.device<float>(tiles);
        tz=a.device<float>(tiles);
        vals=a.device<float>(tiles*4);
        cand=a.device<int>(tiles*4);
        best=a.device<MtpProxyResult>(1);
        host=a.host<MtpProxyResult>(parallel);
        launch_mtp_proxy_pack_rows(head,nullptr,a.upload(list.data(),vocab),vocab,vocab_ids,codes,scale,s);
        check(cudaStreamSynchronize(s));
    }
    ~DraftModel() override {
        for (auto exec:graph) if (exec) cudaGraphExecDestroy(exec);
    }
    MtpState* state(int slot) override { return slots+slot; }
    void append(MtpState* c,int pos,const int* tok,const BF* previous,const BF* hidden,int n) {
        inputs<<<dim3(H/256,n),256,0,s>>>(emb,tok,previous,hidden,x);
        pair_norm<<<2*n,256,0,s>>>(x,ne,nh,input);
        s8.linear(input,linear,u,n,H,H*2,s);
        nc_rmsnorm_bf16(u,an,norm,n,H,eps,s);
        s8.linear(norm,wk,key,n,256,H,s);
        s8.linear(norm,wv,value,n,256,H,s);
        launch_mtp_kv_ring_append(key,value,c->keys,c->values,c->ks,c->vs,
                                  hidden ? nullptr : meta,pos,n,ring,s);
    }
    void absorb(int slot,int start,const int* tok,const BF* hidden,int n,bool anchored) override {
        auto c=state(slot);
        // Position zero has no prior hidden state. Every other committed
        // cell pairs the current token with the previous target readout.
        // A neural proposal already wrote the root from the true previous
        // readout. Rewrite all accepted descendants from verified rows.
        int skip=start==0 || anchored;
        if (n>skip) {
            check(cudaMemcpyAsync(tokens,tok+skip,(n-skip)*sizeof(int),cudaMemcpyHostToDevice,s));
            append(c,start+skip,tokens,skip ? hidden : c->last,hidden+skip*H,n-skip);
        }
        check(cudaMemcpyAsync(c->last,hidden+(n-1)*H,H*sizeof(BF),cudaMemcpyDeviceToDevice,s));
    }
    void step(MtpState* c,BF* hidden) {
        append(c,0,&meta->token,hidden,nullptr,1);
        s8.linear(norm,wq,q,1,I,H,s);
        launch_mtp_mqa_ring(q,c->keys,c->values,c->ks,c->vs,meta,0,0,1,ring,16,split,ml,att,s);
        s8.linear(att,wo,mix,1,H,I,s);
        nc_add_bf16(u,mix,mix,H,s);
        nc_rmsnorm_bf16(mix,fn,norm,1,H,eps,s);
        s8.linear(norm,ff1,ff,1,I,H,s);
        nc_clamped_relu2_inplace(ff,I,16,s);
        s8.linear(ff,ff2,shared,1,H,I,s);
        nc_rmsnorm_bf16(u,pre,norm,1,H,eps,s);
        nc_bf16_linear_f32(blas,norm,gate,router,1,E,H,s);
        launch_mtp_router_topk(router,bias,nullptr,ids,weights,1,E,K,3.16f,0,s);
        s8.linear(norm,down,z,1,L,H,s);
        sm86q::k_w1q<true><<<dim3(32,K),256,0,s>>>(experts,ids,nullptr,z,lut,K,16.f,aq,scales);
        sm86q::k_w2q<2,true><<<dim3(48,K),256,0,s>>>(experts,ids,nullptr,aq,scales,lut,routes);
        sum_mtp<<<3,256,0,s>>>(routes,weights,sum);
        nc_rmsnorm_f32_to_bf16(sum,ones,z,1,L,eps,s);
        nc_bf16_linear(blas,z,up,routed,1,H,L,s);
        launch_mtp_res3_rmsnorm(mix,shared,routed,out_norm,hidden,1,H,eps,s);
        launch_mtp_proxy_head(hidden,head.code==DC_S8,head,vocab_ids,codes,scale,tiles,
                              rot,act,tm,tz,vals,cand,best,s);
    }
    void launch(int slot) {
        auto c=state(slot);
        auto hidden=prev+slot*H;
        if (!graphs) return step(c,hidden);
        auto& exec=graph[slot];
        if (!exec) {
            cudaGraph_t capture;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            step(c,hidden);
            check(cudaStreamEndCapture(s,&capture));
            check(cudaGraphInstantiate(&exec,capture,0));
            check(cudaGraphDestroy(capture));
        }
        check(cudaGraphLaunch(exec,s));
    }

    // Batch the host decision across independent chains at each depth.
    // GPU scratch is shared in stream order. Only the recurrent readout
    // and the pinned commands/results must survive to the next depth.
    void propose(const DraftInput* inputs,int count,Proposal* results) override {
        float joint[4]{1,1,1,1};
        int limit[4]{};
        for (int i=0;i<count;++i) {
            auto& in=inputs[i];
            auto& root=results[i];
            root.size=1;
            root.ids[0]=in.token;
            root.parent[0]=-1;
            root.paths[0].rows[0]=0;
            root.paths[0].size=1;
            limit[i]=std::min(6,in.count);
            if (limit[i]) check(cudaMemcpyAsync(prev+in.slot*H,state(in.slot)->last,H*sizeof(BF),
                                                cudaMemcpyDeviceToDevice,s));
        }
        for (int t=0;;++t) {
            bool any=false;
            for (int i=0;i<count;++i) if (t<limit[i]) {
                any=true;
                int pos=inputs[i].pos+t;
                hmeta[i]={pos,std::max(1,pos+1-ring+W),tiles,results[i].ids[t]};
                check(cudaMemcpyAsync(meta,hmeta+i,sizeof(*meta),cudaMemcpyHostToDevice,s));
                launch(inputs[i].slot);
                check(cudaMemcpyAsync(host+i,best,sizeof(*best),cudaMemcpyDeviceToHost,s));
            }
            if (!any) break;
            check(cudaStreamSynchronize(s));
            for (int i=0;i<count;++i) if (t<limit[i]) {
                auto& h=host[i];
                auto& result=results[i];
                if (h.tok<0 || h.tok>=V || !(h.prob>=.18f)) { limit[i]=0; continue; }
                int r=result.size++;
                result.ids[r]=h.tok;
                result.parent[r]=t;
                result.paths[r]=result.paths[t];
                result.paths[r].rows[r]=r;
                result.paths[r].size=r+1;
                joint[i]*=h.prob;
                if (joint[i]<.39f || h.tok==2) limit[i]=0;
            }
        }
    }
};
}
std::unique_ptr<Dmtp> load_dmtp(Arena& a,const std::string& path,cudaStream_t s,cublasHandle_t blas,
                                const BF* emb,Matrix head,int chunk,int parallel,bool capture) {
    return std::make_unique<DraftModel>(a,path,s,blas,emb,head,chunk,parallel,capture);
}
}
