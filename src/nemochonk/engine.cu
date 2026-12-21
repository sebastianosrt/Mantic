// Mantic's continuous batching NemoChonk backend. Model geometry is fixed to
// the local 95B-A7B MXFP4_MOE conversion, with 40 blocks and no NextN.
#include "engine.hpp"
#include "dmtp.cuh"
#include "shards.hpp"
#include "runtime.cuh"
#include "index.cuh"
#include "s8.cuh"
#include "topk.cuh"
#include "priors.hpp"
#include "expert_kernel.cuh"
#include "strata/nc_elastic.hpp"
#include <dlfcn.h>
#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>

namespace mantic::nemo {
namespace {
constexpr int conv_dim=16896, state_dim=24*128*64, sparse=2048;
constexpr size_t layer_bytes=E*expert_bytes;
constexpr int tile=128;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
struct Connection {
    float *read, *write, *mix;
    BF* norm;
};
struct Block {
    Connection attn{}, ffn{};
    Matrix input{},output{},up{},down{};
    BF *conv{}, *gated{}, *cstate{}, *chist{};
    float *decay{}, *bias{}, *state{}, *history{};
    BF *qi{}, *qn{}, *qb{}, *kn{}, *kb{};
    NcVmmRange kv[max_sessions][3];
    struct Spill {
        BF *host=nullptr,*device=nullptr;
        size_t bytes=0;
    } spill[max_sessions][2];
    BF* cache(int slot,int i) {
        return i<2 && spill[slot][i].device ? spill[slot][i].device : reinterpret_cast<BF*>(kv[slot][i].base());
    }
    float *shortcut{}, *router_bias{};
    BF *pre{}, *gate{}, *latent_down{}, *latent_up{}, *routed_norm{};
    uint8_t* host{};
    const uint8_t* mapped{};
    int moe=-1;
    ExpertSlots experts;
    Demand demand;
    cudaGraphExec_t graphs[2*(W+1)+max_sessions]{};
    cudaGraphExec_t merges[W+1]{};
    ~Block() {
        for (auto g:merges) if (g) cudaGraphExecDestroy(g);
        for (auto g:graphs) if (g) cudaGraphExecDestroy(g);
        if (host) munmap(host,layer_bytes);
    }
};
struct Backup {
    void *live;
    size_t bytes;
};
struct Session {
    int id=0, mapped=0, pos=0, layer=0, chunk=0;
    uint64_t used=0;
    Job* job=nullptr;
    std::vector<int> checkpoint;
    int sealed=0;
    std::vector<Backup> backup;
    size_t bytes=0, recurrent_bytes=0;
    uint8_t *saved=nullptr,*stable=nullptr;
    bool host=false;
    NcRollbackDesc* rollback=nullptr;
    // Only the residual and the five taps live across a prefill yield.
    BF* features=nullptr;
    float* wide=nullptr;
    Stats stats;
    bool decoding=false, thinking=false, sampling=false;
    int pending=0, thought=0;
    size_t compared=0;
    Clock::time_point start, first;
    Controller controller;
    Suffix suffix;
    std::mt19937_64 rng;
    Request& req() { return job->request; }
    bool more() {
        return !job->cancel && stats.finish!="stop" && stats.generated<req().limit;
    }
    void snapshot(bool save,bool rewind,cudaStream_t stream) {
        // DFlash rings cover the unfinished block too. Recurrent state
        // and DMTP's previous readout need the exact boundary snapshot.
        size_t offset=0;
        for (auto& a:backup) {
            if (rewind && save && offset>=recurrent_bytes) break;
            auto p=(rewind && offset<recurrent_bytes ? stable : saved)+offset;
            check(cudaMemcpyAsync(save ? p : a.live,save ? a.live : p,a.bytes,cudaMemcpyDefault,stream));
            offset+=a.bytes;
        }
    }
};

struct Routing {
    float* latent;
    int* ids;
    float* weight;
};
__global__ void sum_routes(const float* local, const float* remote, const int* mask,
                           const float* weight, float* out) {
    int t=blockIdx.y, d=blockIdx.x*256+threadIdx.x;
    float sum=0;
    #pragma unroll
    for (int j=0; j<K; ++j) {
        int entry=mask[t*K+j];
        int route=(entry&0xffff)>>1;
        int offset=entry>>16;
        auto src=(entry&1) ? local : remote;
        sum+=__fmul_rn(weight[route],src[offset*L+d]);
    }
    out[t*L+d]=sum;
}
__global__ void gather_embeddings(const BF* table, const int* ids, BF* output) {
    int t=blockIdx.y, j=blockIdx.x*128+threadIdx.x;
    if (j<H/8) reinterpret_cast<uint4*>(output)[t*(H/8)+j]=
        reinterpret_cast<const uint4*>(table)[ids[t]*(H/8)+j];
}
__global__ void short_paths(const Path* paths, int pos, int* indices) {
    int t=blockIdx.y;
    for (int j=threadIdx.x;j<pos+paths[t].size;j+=blockDim.x)
        indices[t*sparse+j]=j<pos ? j : pos+paths[t].rows[j-pos];
}
__global__ void compact_rows(BF* rows, int width, Path path) {
    // Paths are strictly increasing. A column can compact in place.
    int d=blockIdx.x*256+threadIdx.x;
    if (d>=width) return;
    for (int j=0;j<path.size;++j) rows[j*width+d]=rows[path.rows[j]*width+d];
}

struct Model final : Engine {
    Options opts;
    Arena arena;
    NcGgufDir gguf;
    std::unique_ptr<ShardWeights> shards;
    cudaStream_t s{};
    cublasHandle_t blas{};
    cudaEvent_t routed{}, promoted{};
    cudaEvent_t marks[41]{};
    // Separate prompt uploads from the critical path returning remote routes.
    // Two pinned banks are sufficient even when alternating between slots.
    uint8_t* promotion=nullptr;
    int promote_bank=0;
    cudaEvent_t reusable[2]{};
    cudaStream_t returns{};
    // Queue copies in layer order. Only the first consumer of each new
    // expert waits on its event. Alternate banks until the round fence.
    static constexpr int max_pending=UploadRotation::max_pending;
    UploadRotation upload_rotation;
    struct Pending {
        Block* block;
        Demand::Swap change;
        uint8_t* data;
    };
    Pending pending[max_pending]{};
    int pending_count=0, bank=0;
    cudaEvent_t uploaded[routed_layers]{};
    bool awaiting[routed_layers]{};
    uint8_t* decode_staging=nullptr;
    cudaStream_t copies{};
    uint64_t updates=0;
    bool learn=false;
    uint64_t bulk_hits=0, bulk_routes=0, swaps=0;
    Block blocks[40];
    Block* routed_blocks[routed_layers]{};
    BF *emb{}, *draft_head{}, *final_norm{};
    Matrix head{};
    S8 s8;
    TopK top;
    float* readout{};
    Draft draft{};
    std::unique_ptr<Dmtp> dmtp;
    std::unique_ptr<Helper> helper;
    void* lib{};
    std::vector<uint8_t*> hot;
    Session sessions[max_sessions];
    Session* batch[max_sessions]{};
    SequenceSpan spans[max_sessions]{}, *layout=nullptr;
    BF* decode_features=nullptr;
    float* decode_wide=nullptr;
    size_t capacity=0, kv_bytes=0, host_bytes=0;
    int target_slots=0, sequences=0, rotation=0;
    uint64_t serial=0;
    Cadence schedule;
    BF *input, *normed, *mix, *fused, *proj, *conv_out, *recur, *gated, *ff, *shared, *extra, *features;
    BF *idx_kn, *idx_in, *idx_q, *latent, *shortcut;
    float *wide, *scores, *split, *ml, *router, *sum, *logits;
    int *idx, *token_ids, *argmax;
    float *max_val;
    Proposal* proposal;
    index::Scratch* search;
    Routing host, device;
    float *local, *remote, *cpu_out, *inter;
    int *local_mask, *mask;
    Group *jobs, *sorted, *resident;
    std::vector<float> cpu_inter, logit_row;
    std::vector<Group> cpu, hip;
    std::vector<int> offsets;
    std::vector<float> control[max_sessions];
    int rows=0;
    int owners[W]{};
    bool verify=false;
    std::string error;

    // Diagnostic only. Collect the last layer's CUDA intervals after
    // the next routing fence, so timing adds no per-layer device waits.
    struct Timing {
        long layers=0, full=0, jobs=0;
        double route=0, start=0, hip=0, upload=0, local=0, join=0;
    } profile[2];
    cudaEvent_t ticks[3]{};
    Timing* pending_timing=nullptr;
    void collect() {
        if (!pending_timing) return;
        float ms;
        check(cudaEventElapsedTime(&ms,ticks[0],ticks[1]));
        pending_timing->local+=ms;
        check(cudaEventElapsedTime(&ms,ticks[1],ticks[2]));
        pending_timing->join+=ms;
        pending_timing=nullptr;
    }

    explicit Model(const Options& o):opts(o) {}
    ~Model() override {
        cudaStreamSynchronize(s);
        if (opts.benchmark)
            fprintf(stderr,"[nemo] bulk CUDA routes %lu/%lu, promotions %lu (%lu bytes)\n",
                    bulk_hits,bulk_routes,swaps,swaps*expert_bytes);
        if (opts.profile) {
            for (auto& t:profile)
                fprintf(stderr,"[nemo] %s layers=%ld full_groups=%ld/%ld host_ms route=%.2f start=%.2f hip_wait=%.2f upload_wait=%.2f cuda_ms local=%.2f join=%.2f\n",
                        &t==profile ? "prefill" : "verify",t.layers,t.full,t.jobs,
                        t.route,t.start,t.hip,t.upload,t.local,t.join);
            for (auto e:ticks) if (e) cudaEventDestroy(e);
        }
        for (auto event:marks) if (event) cudaEventDestroy(event);
        if (copies) {
            cudaStreamSynchronize(copies);
            cudaStreamDestroy(copies);
            if (opts.benchmark) fprintf(stderr,"[nemo] decode updates %lu\n",updates);
        }
        if (returns) cudaStreamDestroy(returns);
        for (auto event:reusable) if (event) cudaEventDestroy(event);
        for (auto event:uploaded) if (event) cudaEventDestroy(event);
        if (promoted) cudaEventDestroy(promoted);
        helper.reset();
        if (lib) dlclose(lib);
        for (auto p:hot) cudaFree(p);
        if (blas) cublasDestroy(blas);
        if (routed) cudaEventDestroy(routed);
        if (s) cudaStreamDestroy(s);
    }

    bool has(const std::string& name) const {
        return shards ? shards->has(name) : gguf.has(name);
    }
    void tensor(const std::string& name, void* dest, size_t bytes, unsigned type) {
        auto t=gguf.find(name);
        require(t && t->gguf_type==type && t->nbytes==bytes,"missing or incompatible tensor "+name);
        if (!gguf.read_tensor(name,dest,bytes,error)) throw std::runtime_error(error);
    }
    void read_matrix(const std::string& name, BF* out, int n, int k) {
        if (shards) return shards->matrix(name,out,n,k);
        auto t=gguf.find(name);
        require(t && t->dims==std::vector<int64_t>({k,n}),"bad matrix shape "+name);
        tensor(name,out,size_t(n)*k*2,30);
    }
    BF* matrix(const std::string& name, int n, int k, BF* dest=nullptr) {
        size_t size=size_t(n)*k;
        std::vector<BF> tmp(size);
        read_matrix(name,tmp.data(),n,k);
        if (!dest) dest=arena.device<BF>(size);
        check(cudaMemcpy(dest,tmp.data(),size*2,cudaMemcpyHostToDevice));
        return dest;
    }
    Matrix projection(size_t count,bool quantize) {
        if (!quantize) return {arena.device<BF>(count)};
        return {nullptr,arena.device<int8_t>(count),arena.device<float>(count/64)};
    }
    void fill(Matrix dst,size_t offset,const std::string& name,int n,int k,bool shortlist=false) {
        if (dst.bf) {
            matrix(name,n,k,dst.bf+offset);
            if (shortlist) draft_head=dst.bf;
            return;
        }
        // Both readers supply the canonical BF16 matrix, including any
        // per-block FP8 scaling and row permutations in the shards.
        std::vector<BF> tmp(size_t(n)*k);
        read_matrix(name,tmp.data(),n,k);
        if (shortlist) draft_head=arena.upload(tmp.data(),size_t(opts.vocab)*H);
        encode_s8(dst,tmp.data(),tmp.size(),offset);
    }
    Matrix dense(const std::string& name,int n,int k,bool quantize,bool shortlist=false) {
        auto dst=projection(size_t(n)*k,quantize);
        fill(dst,0,name,n,k,shortlist);
        return dst;
    }
    void read_vector(const std::string& name,float* out,int n) {
        if (shards) return shards->vector(name,out,n);
        tensor(name,out,n*4,0);
    }
    BF* norm(const std::string& name,int n) {
        std::vector<float> tmp(n);
        read_vector(name,tmp.data(),n);
        std::vector<BF> b(tmp.begin(),tmp.end());
        return arena.upload(b.data(),n);
    }
    float* floats(const std::string& name, int n) {
        std::vector<float> tmp(n);
        read_vector(name,tmp.data(),n);
        return arena.upload(tmp.data(),n);
    }
    Connection connection(const std::string& p, std::string kind) {
        const auto key=p+"hc_"+kind;
        float m[9];
        read_vector(key+"_mix.weight",m,9);
        float diag[]={m[0],m[4],m[8]};
        return {floats(key+"_read.weight",3),floats(key+"_write.weight",3),arena.upload(diag,3),
                norm(p+kind+"_norm.weight",H)};
    }
    void saveable(Session& c,void* ptr,size_t bytes) {
        c.backup.push_back({ptr,bytes});
        c.bytes+=bytes;
    }
    void load_block(int i,int& experts) {
        auto& b=blocks[i];
        std::string p="blk."+std::to_string(i)+".";
        b.attn=connection(p,"attn");
        bool gdp=has(p+"ssm_a.weight");
        int off=0;
        b.input=projection(H*(gdp ? 18528 : 4740),opts.quantize);
        auto add=[&](std::string name,int n) {
            fill(b.input,off,p+name+".weight",n,H);
            off+=n*H;
        };
        add("attn_q",gdp ? 3072 : 4096);
        add("attn_k",gdp ? 9216 : 256);
        add("attn_v",gdp ? 4608 : 256);
        b.output=dense(p+"attn_output.weight",H,gdp ? 1536 : 4096,opts.quantize);
        if (gdp) {
            add("attn_gate",1536);
            add("ssm_alpha",24);
            add("ssm_beta",72);
            b.decay=floats(p+"ssm_a.weight",24);
            b.bias=floats(p+"ssm_dt.bias",24);
            b.gated=norm(p+"ssm_norm.weight",1536);
            b.conv=norm(p+"ssm_conv1d.weight",4*conv_dim);
            b.state=arena.device<float>(opts.parallel*state_dim);
            b.history=arena.device<float>(W*state_dim);
            b.cstate=arena.device<BF>(opts.parallel*3*conv_dim);
            b.chist=arena.device<BF>(W*3*conv_dim);
        } else {
            add("indexer.attn_k",128);
            add("indexer.proj",4);
            b.qi=matrix(p+"indexer.attn_q_b.weight",512,H);
            b.qn=norm(p+"indexer.q_norm.weight",H);
            b.qb=norm(p+"indexer.q_norm.bias",H);
            b.kn=norm(p+"indexer.k_norm.weight",128);
            b.kb=norm(p+"indexer.k_norm.bias",128);
            for (int slot=0;slot<opts.parallel;++slot) for (int j=0;j<3;++j)
                require(b.kv[slot][j].reserve(0,size_t(opts.context)*(j==2 ? 256 : 512)),"CUDA VMM reservation failed");
        }
        if (!has(p+"ffn_norm.weight")) return;
        b.ffn=connection(p,"ffn");
        if (has(p+"ffn_up.weight")) {
            b.up=dense(p+"ffn_up.weight",12288,H,opts.quantize);
            b.down=dense(p+"ffn_down.weight",H,12288,opts.quantize);
            return;
        }
        b.moe=experts++;
        require(b.moe<routed_layers,"too many routed blocks");
        routed_blocks[b.moe]=&b;
        b.up=dense(p+"ffn_up_shexp.weight",I,H,opts.quantize);
        b.down=dense(p+"ffn_down_shexp.weight",H,I,opts.quantize);
        b.gate=matrix(p+"ffn_gate_inp.weight",E,H);
        b.shortcut=floats(p+"hc_moe_read.weight",3);
        b.router_bias=floats(p+"exp_probs_b.bias",E);
        b.pre=norm(p+"ffn_pre_exp_norm.weight",H);
        b.latent_down=matrix(p+"ffn_latent_down.weight",L,H);
        b.routed_norm=norm(p+"ffn_routed_norm.weight",L);
        b.latent_up=matrix(p+"ffn_latent_up.weight",H,L);
        auto mem=mmap(nullptr,layer_bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
        require(mem!=MAP_FAILED,"expert host allocation failed");
        b.host=static_cast<uint8_t*>(mem);
        madvise(mem,layer_bytes,MADV_HUGEPAGE);
        // Keep GGUF low/high nibbles intact. Only separate exponent bytes.
        std::vector<uint8_t> buf(8*matrix_bytes);
        for (int side=0;side<2;++side) {
            std::string name=p+(side ? "ffn_down_exps.weight" : "ffn_up_exps.weight");
            if (!shards) {
                auto t=gguf.find(name);
                require(t && t->gguf_type==39 && t->dims==std::vector<int64_t>({side ? I:L,side ? L:I,E}),
                        "invalid MXFP4 expert layout "+name);
            }
            for (int e=0;e<E;e+=8) {
                if (shards) shards->experts(name,buf.data(),e,8);
                else if (!gguf.read_slice(name,e*matrix_bytes,buf.data(),buf.size(),error))
                    throw std::runtime_error(error);
                #pragma omp parallel for num_threads(8) schedule(static)
                for (int j=0;j<8;++j) {
                    auto w=b.host+(e+j)*expert_bytes+side*matrix_bytes;
                    auto src=buf.data()+j*matrix_bytes;
                    if (opts.prefill=="ordered") {
                        pack_ordered(src,w);
                        continue;
                    }
                    for (int k=0;k<L*I/32;++k) {
                        w[L*I/2+k]=src[17*k];
                        memcpy(w+16*k,src+17*k+1,16);
                    }
                }
            }
        }
        if (helper) b.mapped=helper->map(mem,layer_bytes);
        b.experts.slot.fill(-1);
        std::array<bool,E> seeded{};
        int next=0;
        for (int id:warm_experts[b.moe]) {
            b.experts.order[next++]=id;
            seeded[id]=true;
        }
        for (int id=0;id<E;++id) if (!seeded[id]) b.experts.order[next++]=id;
    }

    static constexpr size_t rank_bytes=routed_layers*expert_bytes;
    Block& rank_block(int rank,int cell) {
        return *routed_blocks[dmtp && copies ? rank_owner(rank,cell) : cell];
    }

    void refill(int limit,bool warming=false) {
        while (int(hot.size())<target_slots && limit-->0) {
            uint8_t* dest=nullptr;
            check(cudaMalloc(&dest,rank_bytes));
            // Warm at startup. During serving, fill new space from actual
            // demand through the normal, bounded asynchronous upload path.
            for (int cell=0;cell<routed_layers;++cell) {
                auto& b=rank_block(hot.size(),cell);
                auto& pool=b.experts;
                auto p=dest+cell*expert_bytes;
                pool.address.push_back(p);
                if (!copies || warming) {
                    int id=pool.order[pool.loaded];
                    check(cudaMemcpy(p,b.host+id*expert_bytes,expert_bytes,cudaMemcpyHostToDevice));
                    pool.slot[id]=pool.loaded++;
                }
            }
            hot.push_back(dest);
        }
    }

    void init_sessions(int n) {
        for (int i=0;i<opts.parallel;++i) {
            auto& c=sessions[i];
            c.id=i;
            c.features=arena.device<BF>(n*5*H);
            c.wide=arena.device<float>(n*3*H);
            std::vector<NcRollbackDesc> descriptors;
            for (auto& b:blocks) if (b.state) {
                auto state=b.state+i*state_dim;
                auto conv=b.cstate+i*3*conv_dim;
                saveable(c,state,state_dim*4);
                saveable(c,conv,conv_dim*6);
                descriptors.push_back({state,b.history,state_dim*4});
                int at=0;
                for (int width:{3072,9216,4608}) {
                    descriptors.push_back({conv+at*3,b.chist+at*3*W,size_t(width)*6});
                    at+=width;
                }
            }
            require(descriptors.size()==128,"unexpected recurrent layout");
            if (dmtp) saveable(c,dmtp->state(i),sizeof(MtpState));
            c.recurrent_bytes=c.bytes;
            c.rollback=arena.upload(descriptors.data(),descriptors.size());
            if (!dmtp) for (auto& a:draft.layers) {
                saveable(c,a.keys+i*a.ring*1024,a.ring*2048);
                saveable(c,a.values+i*a.ring*1024,a.ring*2048);
            }
            saveable(c,logits,V*4);
            c.saved=arena.device<uint8_t>(c.bytes);
            c.stable=arena.host<uint8_t>(c.recurrent_bytes);
        }
        size_t free,total;
        check(cudaMemGetInfo(&free,&total));
        require(free>size_t(2)<<30,"insufficient VRAM for expert cache");
        capacity=free-(size_t(1)<<30);
        resize(sessions[0],1);
        refill(E,true);
    }

    // Benchmark-only pressure injection for exercising spills on short prompts.
    size_t cache_limit() const {
        return opts.cache_mib ? size_t(opts.cache_mib)<<20 : SIZE_MAX;
    }

    void size_experts() {
        size_t budget=std::min(capacity,cache_limit());
        target_slots=std::min<size_t>(E,(std::max(budget,kv_bytes)-kv_bytes)/rank_bytes);
        while (int(hot.size())>target_slots) {
            // A layer can own several cells of this rank. Undo the
            // allocation in reverse order after resize has fenced copies.
            for (int cell=routed_layers-1;cell>=0;--cell)
                rank_block(hot.size()-1,cell).experts.pop();
            check(cudaFree(hot.back()));
            hot.pop_back();
        }
    }

    void resize_spill(Block::Spill& spill,size_t bytes) {
        if (bytes==spill.bytes) return;
        auto p=bytes ? arena.host<BF>(bytes/2) : nullptr;
        if (spill.host) {
            if (p) std::memcpy(p,spill.host,std::min(bytes,spill.bytes));
            arena.release_host(spill.host);
            host_bytes-=spill.bytes;
        }
        spill={p,nullptr,bytes};
        if (p) check(cudaHostGetDevicePointer(&spill.device,p,0));
        host_bytes+=bytes;
    }

    // The RTX cache and all mapped attention extents share one byte budget.
    // Free complete expert ranks before mapping new pages. When even that
    // isn't enough, move checkpoint copies, then the minimum number of
    // K/V arrays to mapped host memory. Keep the index keys on the RTX.
    void resize(Session& c,int end) {
        int need=(end+4095)/4096;
        if (need==c.mapped) return;
        check(cudaStreamSynchronize(s));
        // A resize may release the destination rank before its layer runs.
        if (copies) check(cudaStreamSynchronize(copies));
        c.mapped=need;
        auto extent=[&](NcVmmRange& kv,int pages,int j) {
            size_t bytes=size_t(pages)*4096*(j==2 ? 256 : 512);
            auto g=kv.granularity();
            return std::min<int64_t>(kv.chunks(),(bytes+g-1)/g);
        };
        kv_bytes=0;
        size_t budget=std::min(capacity,cache_limit());
        for (auto& b:blocks) if (!b.state)
            for (int slot=0;slot<opts.parallel;++slot) for (int j=0;j<3;++j) {
                auto& kv=b.kv[slot][j];
                auto n=extent(kv,sessions[slot].mapped,j);
                for (auto old=kv.mapped_prefix();old>n;) nc_vmm_chunk_free(kv.unmap(--old));
                if (j==2 || !b.spill[slot][j].host) kv_bytes+=n*kv.granularity();
            }
        size_experts();
        for (int i=opts.parallel-1;i>=0 && kv_bytes>budget;--i) {
            auto& seq=sessions[i];
            if (seq.host || budget==cache_limit()) continue;
            auto p=arena.host<uint8_t>(seq.bytes);
            if (!seq.checkpoint.empty())
                check(cudaMemcpy(p,seq.saved,seq.bytes,cudaMemcpyDeviceToHost));
            std::erase(arena.allocations,static_cast<void*>(seq.saved));
            check(cudaFree(seq.saved));
            seq.saved=p;
            seq.host=true;
            capacity+=seq.bytes;
            budget=std::min(capacity,cache_limit());
            host_bytes+=seq.bytes;
        }
        // Prefer the growing sequence. If all of its K/V already lives
        // on the host, a different slot can make room for its index.
        for (int i=0;i<opts.parallel && kv_bytes>budget;++i) {
            int slot=(c.id+i)%opts.parallel, pages=sessions[slot].mapped;
            if (!pages) continue;
            for (auto& b:blocks) if (!b.state && kv_bytes>budget)
                for (int j=0;j<2 && kv_bytes>budget;++j) {
                    auto& kv=b.kv[slot][j];
                    auto& ptr=b.spill[slot][j];
                    if (ptr.host) continue;
                    size_t bytes=extent(kv,pages,j)*kv.granularity();
                    resize_spill(ptr,bytes);
                    if (kv.mapped_bytes())
                        check(cudaMemcpy(ptr.host,kv.base(),kv.mapped_bytes(),cudaMemcpyDeviceToHost));
                    for (auto n=kv.mapped_prefix();n>0;) nc_vmm_chunk_free(kv.unmap(--n));
                    kv_bytes-=bytes;
                }
        }
        require(kv_bytes<=budget,"insufficient memory for attention index");
        // Return spilled arrays as soon as the mapped extents permit it,
        // including spill belonging to a different, still active session.
        if (host_bytes) for (int slot=0;slot<opts.parallel;++slot)
            for (auto& b:blocks) if (!b.state) for (int j=0;j<2;++j) {
                auto& ptr=b.spill[slot][j];
                if (!ptr.host) continue;
                auto& kv=b.kv[slot][j];
                auto n=extent(kv,sessions[slot].mapped,j);
                size_t bytes=n*kv.granularity();
                if (kv_bytes+bytes>budget) {
                    if (slot==c.id) resize_spill(ptr,bytes);
                    continue;
                }
                kv_bytes+=bytes;
                size_experts();
                require(kv.map_range(0,n,[]{return uint64_t(0);}),"out of memory restoring attention cache");
                if (bytes) check(cudaMemcpy(kv.base(),ptr.host,std::min(bytes,ptr.bytes),cudaMemcpyHostToDevice));
                resize_spill(ptr,0);
            }
        for (auto& seq:sessions) if (seq.host && kv_bytes<=capacity-seq.bytes) {
            capacity-=seq.bytes;
            size_experts();
            auto p=arena.device<uint8_t>(seq.bytes);
            if (!seq.checkpoint.empty()) check(cudaMemcpy(p,seq.saved,seq.bytes,cudaMemcpyHostToDevice));
            arena.release_host(seq.saved);
            seq.saved=p;
            seq.host=false;
            host_bytes-=seq.bytes;
        }
        size_experts();
        for (auto& b:blocks) if (!b.state) for (int j=0;j<3;++j) {
            auto& kv=b.kv[c.id][j];
            auto n=j<2 && b.spill[c.id][j].host ? 0 : extent(kv,need,j);
            auto old=kv.mapped_prefix();
            require(kv.map_range(old,n,[]{return uint64_t(0);}),"out of memory growing attention cache");
        }
    }

    void init() {
        check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        if (std::filesystem::is_directory(opts.model) &&
            std::filesystem::is_regular_file(std::filesystem::path(opts.model)/"consolidated.safetensors.index.json")) {
            require(opts.use_dmtp(),"Derisked requires the DMTP-5 drafter");
            Arena staging;
            auto lut=staging.device<float>(ShardWeights::factors);
            nc_shard_factors(lut,s);
            std::vector<float> factors(ShardWeights::factors);
            check(cudaMemcpyAsync(factors.data(),lut,factors.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            shards=std::make_unique<ShardWeights>(opts.model,factors);
        } else {
            if (!gguf.open(opts.model,error)) throw std::runtime_error(error);
            const auto* arch=gguf.get_meta("general.architecture");
            require(arch && arch->str=="nemochonk","expected NemoChonk");
        }
        check(cudaEventCreateWithFlags(&routed,cudaEventDisableTiming));
        if (opts.profile) for (auto& e:ticks) check(cudaEventCreate(&e));
        for (auto& event:marks) check(cudaEventCreate(&event));
        require(cublasCreate(&blas)==CUBLAS_STATUS_SUCCESS,"cuBLAS initialization failed");
        require(cublasSetStream(blas,s)==CUBLAS_STATUS_SUCCESS,"cuBLAS stream failed");
        if (opts.prefill=="ordered") {
            promotion=arena.host<uint8_t>(2*Demand::limit*expert_bytes);
            check(cudaStreamCreateWithFlags(&returns,cudaStreamNonBlocking));
            for (auto& event:reusable) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
            decode_staging=arena.host<uint8_t>(2*max_pending*expert_bytes);
            for (auto& event:uploaded) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
            check(cudaStreamCreateWithFlags(&copies,cudaStreamNonBlocking));
            check(cudaEventCreateWithFlags(&promoted,cudaEventDisableTiming));
        }
        int n=opts.chunk;
        std::vector<unsigned> edges(clamp_bins);
        build_clamp_edges(edges.data());
        check(cudaMemcpyToSymbol(clamp_edges,edges.data(),edges.size()*sizeof(unsigned)));
        if (opts.prefill!="cpu" || opts.decode!="cpu") {
            auto so=std::filesystem::canonical("/proc/self/exe").parent_path()/"libmantic_nemo_hip.so";
            lib=dlopen(so.c_str(),RTLD_LOCAL|RTLD_NOW);
            if (!lib) throw std::runtime_error(dlerror());
            auto make=reinterpret_cast<MakeHelper>(dlsym(lib,"nemo_helper_v5"));
            require(make,"missing Radeon helper");
            helper.reset(make(n,edges.data()));
        }
        // Each token reads only one embedding. A mapped table frees
        // 1.5 GiB for experts even with just one ordered decoder.
        if (opts.prefill=="ordered" || opts.parallel>1) {
            auto table=arena.host<BF>(size_t(V)*H);
            read_matrix("token_embd.weight",table,V,H);
            check(cudaHostGetDevicePointer(&emb,table,0));
        } else emb=matrix("token_embd.weight",V,H);
        if (opts.quantize) s8.init(arena,n);
        head=dense("output.weight",V,H,opts.quantize,!opts.use_dmtp());
        final_norm=norm("output_norm.weight",H);
        readout=floats("hc_head_read.weight",3);
        if (opts.use_dmtp()) dmtp=load_dmtp(arena,opts.drafter,s,blas,emb,head,n,opts.parallel,opts.graphs);
        else draft.load(arena,opts.drafter,s,blas,n,opts.vocab,opts.parallel);
        int experts=0;
        for (int i=0;i<40;++i) {
            load_block(i,experts);
            if (i%5==4) fprintf(stderr,"[nemo] loaded %d/40 blocks\n",i+1);
        }
        require(experts==routed_layers,"unexpected block layout");
        shards.reset();
        layout=arena.device<SequenceSpan>(max_sessions);
        input=arena.device<BF>(n*H);
        normed=arena.device<BF>(n*H);
        mix=arena.device<BF>(n*H);
        fused=arena.device<BF>(n*18528);
        proj=arena.device<BF>(n*18528);
        conv_out=arena.device<BF>(n*conv_dim);
        recur=arena.device<BF>(n*1536);
        gated=arena.device<BF>(n*1536);
        ff=arena.device<BF>(n*12288);
        shared=arena.device<BF>(n*H);
        extra=arena.device<BF>(n*H);
        decode_features=arena.device<BF>(W*5*H);
        decode_wide=arena.device<float>(W*3*H);
        idx_kn=arena.device<BF>(n*128);
        idx_in=arena.device<BF>(n*H);
        idx_q=arena.device<BF>(n*512);
        idx=arena.device<int>(n*sparse);
        scores=arena.device<float>(size_t(tile)*opts.context);
        search=arena.device<index::Scratch>(W);
        split=arena.device<float>(std::max(W*32,n)*4096);
        ml=arena.device<float>(n*32*32);
        router=arena.device<float>(n*E);
        shortcut=arena.device<BF>(n*H);
        latent=arena.device<BF>(n*L);
        sum=arena.device<float>(n*L);
        logits=arena.device<float>(V*W);
        top.init(arena);

        argmax=arena.device<int>(W*nc_argmax_stride);
        max_val=arena.device<float>(W*nc_argmax_stride);
        token_ids=arena.device<int>(n);
        proposal=arena.device<Proposal>(1);
        host={arena.host<float>(n*L),arena.host<int>(n*K),nullptr};
        device={arena.device<float>(n*L),arena.device<int>(n*K),arena.device<float>(n*K)};
        local=arena.device<float>(n*K*L);
        remote=arena.device<float>(n*K*L);
        cpu_out=arena.host<float>(n*K*L);
        if (helper && opts.prefill=="ordered") helper->share_output(cpu_out,n*K*L*sizeof(float));
        cpu_inter.resize(n*K*I);
        inter=arena.device<float>(n*K*I);
        local_mask=arena.device<int>(n*K);
        mask=arena.host<int>(n*K);
        jobs=arena.host<Group>(n*K);
        sorted=arena.host<Group>(n*K);
        resident=arena.device<Group>(n*K);
        init_sessions(n);
        fprintf(stderr,"[nemo] %zu/512 average slots per routed layer, %d CPU threads, prefill=%s decode=%s\n",
                hot.size(),opts.threads,opts.prefill.c_str(),opts.decode.c_str());
    }

    // Keep decode on one reduction order for every candidate width.
    template<class T>
    void linear(BF* x,BF* w,T* out,int n,int k) {
        for (int r=0;r<rows;) {
            int m=verify ? std::min(rows-r,8) : rows;
            if constexpr (std::is_same_v<T,BF>)
                nc_bf16_linear(blas,x+r*k,w,out+r*n,m,n,k,s);
            else nc_bf16_linear_f32(blas,x+r*k,w,out+r*n,m,n,k,s);
            r+=m;
        }
    }

    template<class T>
    void linear(BF* x,Matrix w,T* out,int n,int k) {
        if (w.bf) return linear(x,w.bf,out,n,k);
        for (int r=0;r<rows;) {
            int m=verify ? std::min(rows-r,8) : rows;
            s8.linear(x+r*k,w,out+r*n,m,n,k,s);
            r+=m;
        }
    }

    void gdp(Block& b) {
        linear(normed,b.input,fused,18528,H);
        auto q=proj, k=q+rows*3072, v=k+rows*9216, gate=v+rows*4608;
        auto decay=gate+rows*1536, beta=decay+rows*24;
        auto parents=verify ? proposal->parent : nullptr;
        auto cq=conv_out, ck=cq+rows*3072, cv=ck+rows*9216;
        int count=sequences>1 ? max_sessions : 1;
        if (!verify && rows>=32) {
            nc_gdp_prompt(fused,conv_out,b.cstate,b.conv,gate,rows,layout,s);
        } else {
            nc_split_6_bf16(fused,q,3072,k,9216,v,4608,gate,1536,decay,24,beta,72,rows,s);
            nc_gdp_conv1d_silu_qkv(q,cq,b.cstate,b.conv,3072,
                                  k,ck,b.cstate+3072*3,b.conv+3072*4,9216,
                                  v,cv,b.cstate+12288*3,b.conv+12288*4,4608,
                                  rows,s,verify ? b.chist : nullptr,
                                  verify ? b.chist+3072*3*W : nullptr,
                                  verify ? b.chist+12288*3*W : nullptr,parents,layout,count);
        }
        nc_gdp_recurrence(cq,ck,cv,decay,beta,b.decay,b.bias,b.state,recur,
                          rows,24,128,64,3,-1e30f,s,verify ? b.history : nullptr,true,true,parents,layout,count);
        nc_gdp_o_norm_gated(recur,gate,b.gated,gated,rows,24,64,eps,s);
        linear(gated,b.output,mix,H,1536);
    }

    void attention(Block& b) {
        linear(normed,b.input,fused,4740,H);
        auto q=proj,k=q+rows*4096,v=k+rows*256,ik=v+rows*256,iw=ik+rows*128;
        nc_split_5_bf16(fused,q,4096,k,256,v,256,ik,128,iw,4,rows,s);
        nc_layernorm_bf16(ik,b.kn,b.kb,idx_kn,rows,128,1e-6f,s);
        int longest=0;
        for (int j=0;j<sequences;++j) longest=std::max(longest,batch[j]->pos+spans[j].count);
        bool indexed=longest>sparse;
        if (indexed) {
            nc_layernorm_bf16(normed,b.qn,b.qb,idx_in,rows,H,1e-6f,s);
            linear(idx_in,b.qi,idx_q,512,H);
        }
        // Share the radix selection across rows. The target-only control
        // retains the original serial selection for numerical comparisons.
        bool joint=verify && indexed && mode(*batch[0])!="off";
        int stride=joint ? opts.context : 0;
        for (int j=0;j<sequences;++j) {
            auto [base,n,slot]=spans[j];
            int pos=batch[j]->pos;
            auto keys=b.cache(slot,0), vals=b.cache(slot,1), history=b.cache(slot,2);
            nc_kv_cache_append(k+base*256,v+base*256,keys,vals,pos,n,256,s);
            nc_idx_k_cache_append(idx_kn+base*128,history,pos,n,128,s);
            auto paths=verify ? proposal->paths+base : nullptr;
            if (pos+n>sparse) {
                for (int t=0;t<n;t+=tile) {
                    int m=std::min(tile,n-t);
                    int pitch=verify ? stride : pos+t+m;
                    nc_dsa_indexer_topk(idx_q+(base+t)*512,iw+(base+t)*4,history,
                                        scores+base*stride,idx+(base+t)*sparse,
                                        pos+t,m,4,128,sparse,s,nullptr,!verify,paths,pitch);
                    if (!verify)
                        index::prompt_select<<<m,256,0,s>>>(scores,pitch,pos+t,idx+(base+t)*sparse);
                }
            } else if (verify && !joint) {
                short_paths<<<dim3(1,n),256,0,s>>>(paths,pos,idx+base*sparse);
            }
        }
        if (joint) index::select(scores,stride,rows,longest,proposal,search,idx,s);
        for (int j=0;j<sequences;++j) {
            auto [base,n,slot]=spans[j];
            int pos=batch[j]->pos;
            nc_mqa_attention(q+base*4096,b.cache(slot,0),b.cache(slot,1),
                             verify || pos+n>sparse ? idx+base*sparse : nullptr,
                             sparse,ff+base*4096,split,ml,pos,n,16,256,s,nullptr,NcKvType::BF16,!verify,
                             verify ? proposal->paths+base : nullptr);
        }
        linear(ff,b.output,mix,H,4096);
    }

    void tap(int slot) {
        if (dmtp || !features) return;
        check(cudaMemcpy2DAsync(features+slot*H,5*H*2,normed,H*2,H*2,
                                              rows,cudaMemcpyDeviceToDevice,s));
    }
    void begin(Block& b,int i,bool capture) {
        if (b.host) {
            nc_wide_read_rmsnorm(wide,b.shortcut,b.pre,shortcut,rows,H,3,eps,s,true);
            linear(shortcut,b.gate,router,E,H);
            nc_moe_router_topk(router,b.router_bias,device.ids,device.weight,rows,E,K,3.16f,true,s);
            linear(shortcut,b.latent_down,latent,L,H);
            nc_bf16_to_f32(latent,device.latent,rows*L,s);
            if (opts.prefill=="ordered")
                check(cudaMemcpyAsync(host.latent,latent,rows*L*sizeof(BF),cudaMemcpyDeviceToHost,s));
            else check(cudaMemcpyAsync(host.latent,device.latent,rows*L*4,cudaMemcpyDeviceToHost,s));
            check(cudaMemcpyAsync(host.ids,device.ids,rows*K*4,cudaMemcpyDeviceToHost,s));
            check(cudaEventRecordWithFlags(routed,s,capture ? cudaEventRecordExternal : 0));
        }
        nc_wide_read_rmsnorm(wide,b.attn.read,b.attn.norm,normed,rows,H,3,eps,s,true);
        if (i==1) tap(0);
        if (i==11) tap(1);
        if (i==20) tap(2);
        if (i==30) tap(3);
        if (b.state) gdp(b);
        else attention(b);
        nc_wide_write(wide,mix,nullptr,b.attn.write,b.attn.mix,.1f,rows,H,3,s,true);
        if (b.up) {
            int width=b.host ? I : 12288;
            nc_wide_read_rmsnorm(wide,b.ffn.read,b.ffn.norm,normed,rows,H,3,eps,s,true);
            linear(normed,b.up,ff,width,H);
            nc_clamped_relu2_inplace(ff,int64_t(rows)*width,16,s);
            linear(ff,b.down,shared,H,width);
            if (!b.host) nc_wide_write(wide,shared,nullptr,b.ffn.write,b.ffn.mix,.1f,rows,H,3,s,true);
        }
    }

    void publish(Block& b,Demand::Swap change,int victim) {
        auto& pool=b.experts;
        auto old=std::find(pool.order.begin()+pool.loaded,pool.order.end(),change.incoming);
        require(old!=pool.order.end(),"invalid expert permutation");
        std::swap(*old,pool.order[victim]);
        if (change.outgoing>=0) pool.slot[change.outgoing]=-1;
        else ++pool.loaded;
        pool.slot[change.incoming]=victim;
    }

    // Stage under HIP work now, then transfer during the next draft.
    // Draft and expert buffers are disjoint. The previous round is
    // complete before decode starts, including any interrupted prompt.
    void stage_decode(Block& b,const Demand::Counts& demand) {
        auto& pool=b.experts;
        auto change=b.demand.decode(demand,pool.slot,upload_rotation.eligible(b.moe),pool.loaded<pool.capacity());
        if (change.incoming<0) return;
        require(pending_count<max_pending,"too many pending expert swaps");
        auto data=decode_staging+(bank*max_pending+pending_count)*expert_bytes;
        std::memcpy(data,b.host+change.incoming*expert_bytes,expert_bytes);
        pending[pending_count++]={&b,change,data};
    }

    void upload_decode() {
        // Prefill, cache growth or refill can invalidate either side
        // of a staged replacement. Resolve its current slot at launch.
        for (int i=0;i<pending_count;++i) {
            auto job=pending[i];
            auto& b=*job.block;
            auto& pool=b.experts;
            int victim=job.change.victim(pool.slot,pool.loaded,pool.capacity());
            if (victim<0) continue;
            check(cudaMemcpyAsync(pool.address[victim],job.data,expert_bytes,
                                  cudaMemcpyHostToDevice,copies));
            check(cudaEventRecord(uploaded[b.moe],copies));
            awaiting[b.moe]=true;
            publish(b,job.change,victim);
            ++updates;
        }
        bank^=1;
        pending_count=0;
    }

    void finish(Block& b) {
        auto& pool=b.experts;
        auto& t=profile[verify];
        auto stamp=opts.profile ? Clock::now() : Clock::time_point{};
        check(cudaEventSynchronize(routed));
        if (opts.profile) {
            ++t.layers;
            t.route+=elapsed(stamp);
            collect();
            stamp=Clock::now();
        }
        cpu.clear();
        hip.clear();
        cpu.reserve(rows*K);
        hip.reserve(rows*K);
        Group* last[E]={};
        Demand::Counts demand{};
        int count=0,width=1;
        const auto& policy=verify ? opts.decode : opts.prefill;
        const bool remote_only=opts.compare_placement && mode(*batch[0])=="off";
        for (int r=0;r<rows*K;++r) {
            int id=host.ids[r];
            if (unsigned(id)>=E) throw std::runtime_error("invalid expert index");
            Group*& g=last[id];
            int slot=remote_only ? -1 : pool.slot[id];
            if (learn || verify) ++demand[id];
            if (learn) {
                ++bulk_routes;
                bulk_hits+=slot>=0;
            }
            if (!g || g->count==group_size) {
                if (slot>=0) {
                    g=&jobs[count++];
                    g->w=pool.address[slot];
                } else if (policy=="cpu" || (policy=="mixed" && id%3==0)) {
                    g=&cpu.emplace_back();
                    g->w=b.host+id*expert_bytes;
                } else {
                    g=&hip.emplace_back();
                    g->w=b.mapped+id*expert_bytes;
                }
                g->count=0;
                g->output=0;
            }
            g->slots[g->count++]=r;
            g->single=verify || g->count==1;
            mask[r]=(r<<1)|(slot>=0);
            if (slot>=0) width=std::max(width,g->count);
            if (verify) {
                auto& stats=batch[owners[r/K]]->stats;
                stats.hits+=slot>=0;
                ++stats.routes;
            }
        }

        bool ordered=policy=="ordered";
        // K * chunk <= 10,240. Keep the original route for its weight
        // and reduction order, with the result index in the high half.
        int transferred=rows*K;
        offsets.resize(rows*K);
        if (ordered) {
            if (!verify && rows>=128 && !remote_only) {
                int kept=lend_groups(jobs,count,hip,b.mapped,host.ids,mask);
                if (learn) bulk_hits-=(count-kept)*group_size;
                count=kept;
            } else if (verify && dmtp && rows>=2 && !remote_only) {
                // Hits measure residency before lending. Demand follows the
                // original router regardless of which device runs each job.
                count=lend_verification(jobs,count,hip,b.mapped,host.ids,mask);
            }
            transferred=0;
            for (auto& g:hip) {
                g.output=transferred;
                for (int j=0;j<g.count;++j) offsets[g.slots[j]]=transferred++;
            }
        }
        if (!hip.empty()) helper->start(hip.data(),hip.size(),host.latent,rows,ordered,verify);
        if (opts.profile) {
            t.start+=elapsed(stamp);
            t.jobs+=count;
            for (int j=0;j<count;++j) t.full+=jobs[j].count==group_size;
            check(cudaEventRecord(ticks[0],s));
        }
        if (awaiting[b.moe]) {
            check(cudaStreamWaitEvent(s,uploaded[b.moe],0));
            awaiting[b.moe]=false;
        }
        if (count) {
            bool bulk=ordered && (verify || rows>W);
            Widths counts{};
            if (bulk) counts=group_by_width(jobs,count,sorted);
            check(cudaMemcpyAsync(resident,bulk ? sorted : jobs,count*sizeof(Group),cudaMemcpyHostToDevice,s));
            // The route sum is dead until the final merge and has exactly
            // the right extent for the transposed latent input.
            if (bulk && verify) launch_grouped<true>(resident,counts.data(),device.latent,sum,rows,inter,local,s);
            else if (bulk) launch_grouped(resident,counts.data(),device.latent,sum,rows,inter,local,s);
            else launch_experts(resident,count,width,device.latent,inter,local,s,ordered);
        }
        if (opts.profile) check(cudaEventRecord(ticks[1],s));
        // Sort the merge mask while both GPUs are working. Sorting the
        // route/group list would change which operations use isolated math.
        if (!verify && rows>1) for (int r=0;r<rows*K;++r) {
            int entry=mask[r],at=r;
            while (at%K && host.ids[mask[at-1]>>1]>host.ids[r]) {
                mask[at]=mask[at-1];
                --at;
            }
            mask[at]=entry;
        }
        for (int i=0;i<rows*K;++i) {
            int route=mask[i]>>1;
            int index=ordered && !(mask[i]&1) ? offsets[route] : route;
            mask[i]|=index<<16;
        }
        if (verify && copies && !opts.compare_placement && (pool.capacity()>=8 || pool.loaded<pool.capacity()))
            stage_decode(b,demand);
        // A victim with no routes can be replaced while local experts
        // run. Otherwise wait for the last local reader on the compute
        // stream. Publish all changes before any resize or staging reuse.
        const int budget=Demand::budget(transferred,rows*K);
        auto changes=learn ? b.demand.observe(demand,pool.slot,budget,pool.capacity()-pool.loaded) : Demand::Changes{};
        int uploads=0;
        if (opts.profile) stamp=Clock::now();
        if (changes[0].incoming>=0) check(cudaEventSynchronize(reusable[promote_bank]));
        if (opts.profile) t.upload+=elapsed(stamp);
        for (auto change:changes) {
            if (change.incoming<0) break;
            int victim=change.victim(pool.slot,pool.loaded+uploads,pool.capacity());
            require(victim>=0,"invalid prompt upload slot");
            auto data=promotion+(promote_bank*Demand::limit+uploads++)*expert_bytes;
            std::memcpy(data,b.host+change.incoming*expert_bytes,expert_bytes);
            if (change.outgoing>=0 && demand[change.outgoing]) {
                check(cudaEventRecord(promoted,s));
                check(cudaStreamWaitEvent(copies,promoted,0));
            }
            check(cudaMemcpyAsync(pool.address[victim],data,expert_bytes,
                                  cudaMemcpyHostToDevice,copies));
        }
        check(cudaMemcpyAsync(local_mask,mask,rows*K*4,cudaMemcpyHostToDevice,s));
        cpu_experts(cpu.data(),cpu.size(),host.latent,cpu_inter.data(),cpu_out,opts.threads);
        if (opts.profile) stamp=Clock::now();
        if (!hip.empty()) helper->finish(cpu_out);
        if (opts.profile) t.hip+=elapsed(stamp);
        if (uploads) {
            // Publish the slot now. The next reader in this layer waits for
            // uploaded, and resize fences copies before freeing any rank.
            check(cudaEventRecord(uploaded[b.moe],copies));
            check(cudaEventRecord(reusable[promote_bank],copies));
            awaiting[b.moe]=true;
            promote_bank^=1;
        }
        for (int i=0;i<uploads;++i) {
            auto change=changes[i];
            int victim=change.victim(pool.slot,pool.loaded,pool.capacity());
            publish(b,change,victim);
            ++swaps;
        }
        if (!hip.empty() || !cpu.empty()) {
            // The next layer's routed event is downstream of this wait,
            // so both the remote buffer and its host staging can be reused.
            auto transfer=ordered && rows>=64 ? returns : s;
            check(cudaMemcpyAsync(remote,cpu_out,transferred*L*4,cudaMemcpyHostToDevice,transfer));
            if (transfer!=s) {
                check(cudaEventRecord(promoted,transfer));
                check(cudaStreamWaitEvent(s,promoted,0));
            }
        }
        if (opts.profile) {
            check(cudaEventRecord(ticks[2],s));
            pending_timing=&t;
        }
        if (verify && opts.graphs)
            replay(b.merges[rows],[&]{ merge(b); });
        else merge(b);
    }

    void merge(Block& b) {
        sum_routes<<<dim3(3,rows),256,0,s>>>(local,remote,local_mask,device.weight,sum);
        nc_rmsnorm_f32_to_bf16(sum,b.routed_norm,latent,rows,L,eps,s);
        linear(latent,b.latent_up,extra,H,L);
        nc_wide_write(wide,extra,shared,b.ffn.write,b.ffn.mix,.1f,rows,H,3,s,true);
    }

    void embed(const int* ids) {
        check(cudaMemcpyAsync(token_ids,ids,rows*4,cudaMemcpyHostToDevice,s));
        gather_embeddings<<<dim3(3,rows),128,0,s>>>(emb,token_ids,input);
        nc_embed_to_wide_streams(input,wide,rows,H,3,s);
    }
    template<class F>
    void replay(cudaGraphExec_t& exec,F capture) {
        if (!exec) {
            cudaGraph_t graph;
            check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            capture();
            check(cudaStreamEndCapture(s,&graph));
            check(cudaGraphInstantiate(&exec,graph,0));
            check(cudaGraphDestroy(graph));
        }
        check(cudaGraphLaunch(exec,s));
    }

    void block(int i) {
        auto& b=blocks[i];
        // Verification uses stable packed scratch. Each prompt slot owns
        // its residual, and DMTP never needs the optional DFlash tap copies.
        if (opts.graphs && b.state && (verify || (dmtp && rows==opts.chunk))) {
            int id=verify ? rows+(sequences>1 ? W+1 : 0) : 2*(W+1)+batch[0]->id;
            replay(b.graphs[id],[&]{ begin(b,i,true); });
        } else begin(b,i,false);
        if (b.host) finish(b);
    }
    void output(bool need_logits=true) {
        nc_wide_read_rmsnorm(wide,readout,final_norm,normed,rows,H,3,eps,s,true);
        tap(4);
        if (verify) linear(normed,head,logits,V,H);
        else if (need_logits) {
            auto last=normed+(rows-1)*H;
            if (head.bf) nc_bf16_linear_f32(blas,last,head.bf,logits,1,V,H,s);
            else s8.linear(last,head,logits,1,V,H,s);
        }
        check(cudaGetLastError());
    }

    Draft::Commit commit(Session& c,const Proposal& p,int base,int row) {
        auto path=p.paths[row];
        if (row!=p.size-1) nc_rollback_copy(c.rollback,128,base+row,state_dim*4,s);
        auto taps=features+base*5*H;
        if (row+1!=path.size) {
            for (auto& b:blocks) if (!b.state) for (int j=0;j<3;++j) {
                int width=j==2 ? 128 : 256;
                compact_rows<<<1,256,0,s>>>(b.cache(c.id,j)+c.pos*width,width,path);
            }
            compact_rows<<<5*H/256,256,0,s>>>(taps,5*H,path);
        }
        Draft::Commit result{taps,c.id,c.pos,int(path.size)};
        c.pos+=path.size;
        c.stats.accepted+=path.size-1;
        c.stats.offered+=p.size-1;
        ++c.stats.rounds;
        return result;
    }
    const std::string& mode(Session& c) {
        return c.req().mode.empty() ? opts.mode : c.req().mode;
    }
    int best[W];
    bool shortlist(const Session& c) const {
        auto& sp=c.job->request.sampling;
        return c.sampling && ((sp.top_k>0 && sp.top_k<=64) || sp.min_p>0);
    }
    void prepare(int count,bool greedy,bool compact) {
        if (greedy) {
            nc_argmax_f32(logits,count,V,argmax,max_val,s);
            check(cudaMemcpyAsync(best,argmax,count*4,cudaMemcpyDeviceToHost,s));
        }
        if (compact) top.select(logits,count,s);
        if (greedy || compact) check(cudaStreamSynchronize(s));
    }
    int sample_shortlist(Session& c,int row) {
        auto list=top.host+row*64;
        require(list->id>=0,"nonfinite target logits");
        auto& sp=c.req().sampling;
        float cut=nc_min_cutoff(list->value,sp);
        int limit=sp.top_k ? std::min(sp.top_k,64) : 64;
        std::vector<std::pair<float,int>> items;
        for (int j=0;j<limit && list[j].value>=cut;++j)
            items.emplace_back(list[j].value,list[j].id);
        if (items.empty()) return list->id;
        NcSamplingDist d;
        nc_finish_dist(items,list->value,sp,d);
        return nc_sample_dist(d,c.rng);
    }
    void draw(Session& c,int row) {
        auto& req=c.req();
        const auto* list=top.host+row*64;
        bool compact=shortlist(c) && nc_shortlist_complete(req.sampling,list[0].value,list[63].value);
        if (opts.check_rows || (c.sampling && !compact)) {
            logit_row.resize(V);
            check(cudaMemcpyAsync(logit_row.data(),logits+row*V,V*4,cudaMemcpyDeviceToHost,s));
            check(cudaStreamSynchronize(s));
            if (opts.check_rows) {
                auto& scores=control[req.control];
                if (mode(c)=="off") scores.insert(scores.end(),logit_row.begin(),logit_row.end());
                else if (scores.size()<c.compared+V || memcmp(scores.data()+c.compared,logit_row.data(),V*4))
                    throw std::runtime_error("target logits differ for control "+std::to_string(req.control)+
                                             " at draw "+std::to_string(c.compared/V));
                c.compared+=V;
            }
        }
        // Exactly one target draw per visited node. Other sessions and
        // rejected branches never advance this request's random stream.
        if (!c.sampling && best[row]<0) throw std::runtime_error("nonfinite target logits");
        if (!req.forced.empty()) c.pending=req.forced[c.stats.generated];
        else if (c.thinking && req.budget>0 && c.thought>=req.budget) c.pending=35;
        else if (!c.sampling) c.pending=best[row];
        else if (compact) {
            if (opts.check_rows) {
                auto rng=c.rng;
                int ref=nc_sample_logits(logit_row.data(),V,req.sampling,rng);
                c.pending=sample_shortlist(c,row);
                require(c.pending==ref && c.rng==rng,"GPU shortlist changed sampling");
            } else c.pending=sample_shortlist(c,row);
        } else c.pending=nc_sample_logits(logit_row.data(),V,req.sampling,c.rng);
        if (c.pending==2) { c.stats.finish="stop"; return; }
        if (c.pending==34) c.thinking=true;
        if (c.thinking) ++c.thought;
        if (c.pending==35) c.thinking=false;
        if (mode(c)=="auto") c.suffix.append(c.pending);
        c.job->send("T "+std::to_string(c.pending));
        ++c.stats.generated;
    }
    void complete(Session& c) {
        auto& a=c.stats;
        if (c.job->cancel) a.finish="cancel";
        else if (opts.check_rows && control[c.req().control].size()!=c.compared)
            throw std::runtime_error("target draw count differs");
        // Independent processes can compare every visited row, including EOS.
        // The benchmark issues the plain controls serially in fixture order.
        if (!opts.export_controls.empty() && !c.job->cancel && mode(c)=="off") {
            const auto& scores=control[c.req().control];
            std::ofstream out(opts.export_controls,std::ios::binary|std::ios::app);
            out.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float));
            out.close();
            require(bool(out),"control export failed");
        }
        if (c.decoding) a.decode=elapsed(c.first);
        else a.pp=elapsed(c.start);
        std::ostringstream line;
        line<<"DONE "<<a.generated<<" "<<c.req().prompt.size()<<" "<<a.pp<<" "<<a.decode
            <<" "<<a.finish<<" "<<a.accepted<<" "<<a.offered<<" "<<a.reused<<" "
            <<a.hits<<" "<<a.routes<<" "<<a.rounds<<" "<<a.draft<<" "<<a.verify<<" "
            <<a.joint<<" "<<a.peak<<" "<<kv_bytes<<" "<<host_bytes<<" "<<hot.size();
        c.job->finish(line.str());
        c.job=nullptr;
        c.used=++serial;
    }
    void submit(std::span<Job* const> jobs) override {
        SlotViews views[max_sessions]{};
        for (size_t i=0;i<jobs.size();++i) {
            auto& req=jobs[i]->request;
            bool fresh=jobs[i]->cancel || req.fresh.value_or(opts.benchmark && !req.mode.empty());
            describe(views[i],req.prompt,fresh);
        }
        SlotCopies copies{};
        for (int i=0;i<opts.parallel;++i) {
            if (sessions[i].job || sessions[i].checkpoint.empty()) continue;
            for (int j=0;j<i;++j) {
                if (sessions[j].job || sessions[j].checkpoint!=sessions[i].checkpoint) continue;
                copies[i]|=1u<<j;
                copies[j]|=1u<<i;
            }
        }
        auto slots=reserve_slots({views,jobs.size()},copies);
        require(slots[0]>=0,"no idle session");
        for (size_t i=0;i<jobs.size();++i)
            start_job(*jobs[i],slots[i],views[i][slots[i]]);
    }

    void describe(SlotViews& views,const std::vector<int>& ids,bool fresh) {
        for (int j=0;j<opts.parallel;++j) {
            auto& c=sessions[j];
            if (c.job) continue;
            auto& v=views[j];
            v.idle=true;
            v.last_used=c.used;
            auto& history=c.checkpoint;
            v.holds=v.conversation=history.size();
            v.blank=history.empty();
            if (fresh) continue;
            // Decode commits use verification arithmetic. Rebuild historical
            // answers as prefill rows, just as on a cold conversation.
            v.skip=reusable_prefix(history,c.sealed,ids);
            v.common=std::mismatch(history.begin(),history.end(),ids.begin(),ids.end()).first-history.begin();
        }
    }

    void start_job(Job& job,int slot,const program::SessionView& view) {
        auto& req=job.request;
        auto& ids=req.prompt;
        auto& c=sessions[slot];
        c.job=&job;
        c.start=Clock::now();
        c.stats={};
        c.controller={};
        if (mode(c)=="auto") c.suffix.reset(ids);
        c.decoding=false;
        c.layer=c.chunk=c.thought=c.compared=0;
        c.sampling=req.sampling.temp>0;
        c.rng.seed(req.seed);
        c.thinking=ids.back()==34;
        if (opts.check_rows && mode(c)=="off") control[req.control].clear();
        if (job.cancel) return;
        c.pos=view.skip;
        std::string kind="miss";
        if (!c.pos) {
            c.checkpoint.clear();
            c.sealed=0;
            resize(c,1);
            for (auto& b:blocks) if (b.state) {
                check(cudaMemsetAsync(b.state+slot*state_dim,0,state_dim*4,s));
                check(cudaMemsetAsync(b.cstate+slot*3*conv_dim,0,conv_dim*6,s));
            }
        } else if (c.pos==int(c.checkpoint.size())) {
            c.snapshot(false,false,s);
            kind="prompt";
        } else {
            c.snapshot(false,true,s);
            // The extension overwrites KV after this boundary. Cancellation
            // must never resurrect the previous full prompt.
            c.checkpoint.clear();
            c.sealed=0;
            kind="anchor";
        }
        c.stats.reused=c.pos;
        check(cudaStreamSynchronize(s));
        if (!opts.benchmark || req.mode.empty()) {
            job.send("CACHE kind="+kind+" matched="+std::to_string(view.common)+
                     " reused="+std::to_string(c.pos)+" fresh="+std::to_string(ids.size()-c.pos)+
                     " restore_ms="+std::to_string(elapsed(c.start)));
        }
        if (c.pos==int(ids.size())) first_token(c);
    }

    void first_token(Session& c) {
        if (!opts.dump.empty()) {
            logit_row.resize(V);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(logit_row.data(),logits,V*4,cudaMemcpyDeviceToHost));
            std::ofstream out(opts.dump,std::ios::binary|std::ios::app);
            out.write(reinterpret_cast<char*>(logit_row.data()),V*4);
            require(bool(out),"logits write failed");
        }
        prepare(1,!c.sampling,shortlist(c));
        draw(c,0);
        c.stats.pp=elapsed(c.start);
        c.first=Clock::now();
        c.decoding=true;
        if (c.chunk) {
            c.snapshot(true,false,s);
            c.checkpoint=c.req().prompt;
        }
    }

    void prefill(Session& c,int decoders,const std::atomic<bool>& incoming) {
        auto& ids=c.req().prompt;
        auto start=Clock::now();
        if (!c.layer) {
            auto block=prompt_block(std::span<const int>(ids).subspan(c.pos),opts.chunk);
            c.chunk=block.rows;
            resize(c,c.pos+c.chunk);
            if (c.pos+c.chunk==int(ids.size()) && c.pos && !block.sealed) {
                // This writes only the next rewind buffer. A fully sealed
                // checkpoint still has its own saved state and untouched KV
                // prefix if this extension is cancelled. Partial checkpoints
                // were already invalidated when rewinding in start_job().
                c.snapshot(true,true,s);
            }
        }
        sequences=1;
        batch[0]=&c;
        rows=c.chunk;
        spans[0]={0,rows,c.id};
        check(cudaMemcpyAsync(layout,spans,sizeof(SequenceSpan),cudaMemcpyHostToDevice,s));
        verify=false;
        learn=promotion && rows>=256 && !opts.compare_placement && !hot.empty();
        wide=c.wide;
        const unsigned remaining=ids.size()-c.pos-rows;
        // No proposal reads this ring until the prompt has finished.
        // Drop only whole chunks overwritten in every layer. Retained
        // projections run with their original shapes and positions.
        features=(dmtp ? remaining<=MtpState::ring+opts.chunk : keep_draft_chunk(remaining,draft.layers[4].ring))
            ? c.features : nullptr;
        if (!c.layer) embed(ids.data()+c.pos);
        // Queue consecutive layers without blocking the host after each
        // one. Account for queued CUDA work even when enqueueing is fast.
        const int first=c.layer;
        double queued=0;
        // Seed each size bucket from a standalone chunk if available.
        // Its existing final stream fence also completes the timing events.
        const bool timing=schedule.time_layers(decoders,first,rows);
        if (timing) check(cudaEventRecord(marks[first],s));
        auto observe=[&] {
            for (int i=first;i<c.layer;++i) {
                float ms;
                check(cudaEventElapsedTime(&ms,marks[i],marks[i+1]));
                schedule.observe(i,rows,ms);
            }
        };
        while (c.layer<40) {
            block(c.layer);
            if (timing) check(cudaEventRecord(marks[c.layer+1],s));
            if (decoders) queued+=schedule.estimate(c.layer,rows);
            ++c.layer;
            if (c.job->cancel) return;
            int slice=c.req().slice ? c.req().slice : opts.slice;
            // Even when all slots are prefilling, admit a new cached
            // request without waiting for a full 512-token chunk.
            if (c.layer<40 && (incoming || schedule.yield(decoders,c.layer,rows,
                                                         std::max(elapsed(start),queued),slice))) {
                if (decoders) {
                    check(cudaEventSynchronize(marks[c.layer]));
                    observe();
                }
                if (opts.benchmark && decoders)
                    c.job->send("BLOCK "+std::to_string(c.pos)+" "+std::to_string(c.layer));
                return;
            }
        }
        if (features) {
            output(!remaining);
            Draft::Commit prompt{features,c.id,c.pos,rows};
            if (dmtp) dmtp->absorb(c.id,c.pos,ids.data()+c.pos,normed,rows);
            else draft.absorb(&prompt,1,remaining);
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        if (timing) observe();
        if (opts.profile) collect();
        c.pos+=rows;
        c.layer=0;
        double ms=elapsed(c.start);
        std::ostringstream pp;
        pp<<"PP "<<c.pos<<" "<<ids.size()<<" "<<ms<<" "
          <<1000.*(c.pos-c.stats.reused)/ms<<" "<<c.stats.reused<<" 0";
        c.job->send(pp.str());
        if (!c.job->cancel && c.pos==int(ids.size())) {
            auto last=std::span<const int>(ids).last(rows);
            c.sealed=prompt_block(last,opts.chunk).sealed ? c.pos : c.pos-rows;
            first_token(c);
        }
    }
    void decode(int n) {
        auto before=Clock::now();
        DraftInput inputs[max_sessions]{};
        Proposal plans[max_sessions]{};
        bool copied[max_sessions]{};
        Controller* models[max_sessions]{};
        int limits[max_sessions]{}, budget=opts.width, total_positions=0;
        for (int j=0;j<n;++j) {
            auto& c=*batch[j];
            auto& r=c.req();
            if (r.width) budget=r.width;
            total_positions+=c.pos;
            models[j]=&c.controller;
            limits[j]=std::min({mode(c)=="auto" ? 7 : (r.depth ? r.depth : opts.depth),
                                opts.context-c.pos-1,r.limit-c.stats.generated});
        }
        if (!budget) {
            bool reading=false;
            for (auto& c:sessions) reading|=c.job && !c.decoding;
            budget=schedule.budget(n,total_positions/n,reading);
        }
        auto count=depths(models,limits,n,budget);
        int drafts=0, map[max_sessions]{};
        bool greedy=false,compact=false;
        for (int j=0;j<n;++j) {
            auto& c=*batch[j];
            greedy|=!c.sampling;
            compact|=shortlist(c);
            bool automatic=mode(c)=="auto";
            int depth=n>1 ? count[j] : limits[j];
            if (n==1 && automatic && !dmtp) depth=std::min(depth,c.controller.choose().depth);
            std::span<const int> suffix;
            if (automatic) {
                if (c.controller.suffix_cooldown) --c.controller.suffix_cooldown;
                else suffix=c.suffix.match(n==1 ? limits[j] : depth);
            }
            copied[j]=!suffix.empty();
            if (copied[j] || mode(c)=="off" || (automatic && n==1 && c.controller.plain())) {
                auto& plan=plans[j];
                plan.size=1+suffix.size();
                for (int t=0;t<plan.size;++t) {
                    plan.ids[t]=t ? suffix[t-1] : c.pending;
                    plan.parent[t]=t-1;
                    if (t) plan.paths[t]=plan.paths[t-1];
                    plan.paths[t].rows[t]=t;
                    plan.paths[t].size=t+1;
                }
            } else {
                map[drafts]=j;
                inputs[drafts++]={c.id,c.pending,c.pos,depth,automatic ? depth>2 : mode(c)=="tree"};
            }
        }
        bool anchored[max_sessions]{};
        if (drafts) {
            Proposal proposed[max_sessions]{};
            upload_decode();
            if (dmtp) {
                dmtp->propose(inputs,drafts,proposed);
                for (int i=0;i<drafts;++i) anchored[map[i]]=inputs[i].count>0;
            } else draft.propose(inputs,drafts,emb,draft_head,proposed);
            for (int j=0;j<drafts;++j) plans[map[j]]=proposed[j];
        } else {
            // No draft to overlap with. A synchronous upload here would
            // cost more than resolving the next round's misses on HIP.
            pending_count=0;
        }
        upload_rotation.advance(dmtp && n==1);
        double draft_ms=elapsed(before);
        auto verify_start=Clock::now();
        Proposal packed{};
        rows=0;
        sequences=n;
        verify=true;
        learn=false;
        features=decode_features;
        wide=decode_wide;
        for (int j=0;j<n;++j) {
            auto& c=*batch[j];
            auto& p=plans[j];
            spans[j]={rows,p.size,c.id};
            if (c.pos+p.size>4096*c.mapped) resize(c,c.pos+p.size);
            for (int r=0;r<p.size;++r) {
                owners[rows]=j;
                packed.ids[rows]=p.ids[r];
                packed.position[rows]=c.pos;
                packed.parent[rows]=r ? spans[j].first+p.parent[r] : -1;
                packed.paths[rows++]=p.paths[r];
            }
        }
        for (int j=n;j<max_sessions;++j) spans[j]={};
        check(cudaMemcpyAsync(layout,spans,sizeof(spans),cudaMemcpyHostToDevice,s));
        check(cudaMemcpyAsync(proposal,&packed,sizeof(packed),cudaMemcpyHostToDevice,s));
        embed(packed.ids);
        for (int i=0;i<40;++i) block(i);
        output();
        prepare(rows,greedy,compact);
        Draft::Commit commits[max_sessions];
        for (int j=0;j<n;++j) {
            auto& c=*batch[j];
            auto& p=plans[j];
            int row=0;
            while (c.more()) {
                draw(c,spans[j].first+row);
                int child=row+1;
                while (child<p.size && (p.parent[child]!=row || p.ids[child]!=c.pending)) ++child;
                if (child==p.size || !c.more()) break;
                row=child;
            }
            commits[j]=commit(c,p,spans[j].first,row);
            if (copied[j]) {
                if (!row) c.controller.suffix_cooldown=4;
            } else if (c.more() && p.size>1) {
                bool had_child=std::find(p.parent+row+1,p.parent+p.size,row)!=p.parent+p.size;
                c.controller.observe(p.paths[row].size-1,had_child);
            }
        }
        if (dmtp) {
            for (int j=0;j<n;++j) {
                auto& a=commits[j];
                dmtp->absorb(batch[j]->id,a.start,plans[j].ids,normed+spans[j].first*H,a.rows,anchored[j]);
            }
        } else draft.absorb(commits,n);
        check(cudaStreamSynchronize(s));
        if (opts.profile) collect();
        double total=elapsed(before), verify_ms=elapsed(verify_start);
        schedule.decode_ms[n]=.8*schedule.decode_ms[n]+.2*total;
        for (int j=0;j<n;++j) {
            auto& c=*batch[j];
            c.stats.draft+=draft_ms;
            c.stats.verify+=verify_ms;
            c.stats.joint+=n>1;
            c.stats.peak=std::max(n,c.stats.peak);
            if (n==1 && c.more() && mode(c)=="auto" && !copied[j]) {
                auto& choice=c.controller;
                if (!drafts) choice.plain_ms+=.25*(total-choice.plain_ms);
                else choice.draft_cost+=.25*(total/commits[j].rows-choice.draft_cost);
                for (auto& shape:choice.choices)
                    if (shape.depth==plans[j].size-1) shape.ms+=.2*(total-shape.ms);
            }
        }
    }

    void step(const std::atomic<bool>& incoming) override {
        int n=0;
        for (int i=0;i<opts.parallel;++i) {
            auto& c=sessions[(i+rotation)%opts.parallel];
            if (!c.job) continue;
            if (!c.more()) complete(c);
            else if (c.decoding) batch[n++]=&c;
        }
        rotation=(rotation+1)%opts.parallel;
        // The reference indexer and --compare-placement policy apply to a
        // whole verification batch. Never let the rotating first slot choose
        // those policies for a different request's control or comparison.
        if (opts.check_rows && n>1) {
            auto first=std::stable_partition(batch,batch+n,[&](Session* c){return mode(*c)=="off";});
            if (first!=batch && first!=batch+n) {
                decode(first-batch);
                n=std::copy(first,batch+n,batch)-batch;
            }
        }
        if (n) decode(n);
        int active=0;
        for (auto& c:sessions) if (c.job) {
            if (!c.more()) complete(c);
            else if (c.decoding) ++active;
        }
        int remaining[max_sessions]{};
        double finish_ms[max_sessions]{};
        for (int j=0;j<opts.parallel;++j) {
            auto& c=sessions[j];
            if (!c.job || c.decoding) continue;
            remaining[j]=int(c.req().prompt.size())-c.pos;
            finish_ms[j]=-1;
            // Only expedite a cached extension with a single block left.
            if (!c.stats.reused || remaining[j]>opts.chunk) continue;
            int m=c.layer ? c.chunk :
                prompt_block(std::span<const int>(c.req().prompt).subspan(c.pos),opts.chunk).rows;
            if (m!=remaining[j]) continue;
            double ms=0;
            for (int l=c.layer;l<40;++l) ms+=schedule.estimate(l,m);
            finish_ms[j]=ms;
        }
        int j=schedule.next({remaining,size_t(opts.parallel)},finish_ms,schedule.allowance(active,opts.slice));
        if (j>=0) {
            auto& c=sessions[j];
            prefill(c,active,incoming);
            if (!c.more()) complete(c);
        }
        // At this dispatch boundary no slot is being admitted. resize()
        // fences outstanding work before unmapping KV or moving a spill.
        for (auto& c:sessions) if (!c.job && c.mapped) {
            int keep=idle_pages(c.mapped,c.checkpoint.size(),host_bytes!=0);
            if (keep<c.mapped) resize(c,keep*4096);
        }
        // Repopulate one rank per dispatch after a long sequence is replaced.
        if (int(hot.size())<target_slots) refill(1,opts.compare_placement);
    }
};
}
std::unique_ptr<Engine> load(const Options& opts) {
    auto model=std::make_unique<Model>(opts);
    model->init();
    return model;
}
}
