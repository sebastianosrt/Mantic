// Adapted from TensorFold's NemoChonk DFlash2 forward pass at 864dcba70c.
// Uses cuBLAS BF16 matrices on Ampere and a single best-first selector launch.
#include "runtime.cuh"
#include "scheduler.hpp"
#include "tensorfold/dflash.cuh"
#include <nlohmann/json.hpp>
#include <fstream>

namespace mantic::nemo {
using json = nlohmann::json;

void Draft::load(Arena& arena, const std::string& path, cudaStream_t s, cublasHandle_t b,
                 int chunk, int vocab, int parallel) {
    stream = s;
    blas = b;
    shortlist = vocab;
    std::ifstream config(path + "/config.json");
    auto c = json::parse(config);
    const auto& d = c.at("dflash_config");
    require(c.at("architectures") == json::array({"DFlash2DraftModel"}) &&
            c.at("hidden_size") == H && c.at("num_hidden_layers") == 5 &&
            c.at("num_attention_heads") == 24 && c.at("num_key_value_heads") == 8 &&
            c.at("vocab_size") == V && c.at("draft_vocab_size") == V && c.at("head_dim") == 128 &&
            c.at("num_target_layers") == 40 && c.at("sliding_window") == 4096 &&
            c.at("no_rope_layers") == json::array({4}) && c.at("rope_theta") == 10000 &&
            c.at("is_causal") == false && c.at("rms_norm_eps") == 1e-6 &&
            d.at("target_layer_ids") == json::array({0,10,19,29,39}) && d.at("block_size") == W &&
            d.at("mask_token_id") == 999 && d.at("selector_top_k") == 32 && d.at("selector_rank") == 256 &&
            d.at("tap_mode") == "block_readout" && d.at("conv_group_size") == 16 &&
            d.at("conv_kernel_size") == 4, "incompatible NemoChonk DFlash2 config");
    std::ifstream f(path + "/model.safetensors", std::ios::binary | std::ios::ate);
    auto bytes = f.tellg();
    uint64_t len = 0;
    f.seekg(0);
    f.read(reinterpret_cast<char*>(&len),8);
    require(f && len < 1048576 && len > 0, "bad drafter header");
    std::string header(len, ' ');
    f.read(header.data(),len);
    auto weights = json::parse(header);
    weights.erase("__metadata__");
    require(weights.size() == 81, "expected 81 BF16 draft tensors");
    using Shape = std::vector<int>;
    auto load = [&](std::string key, Shape dims, BF* dest = nullptr) {
        const auto& t = weights.at(key);
        size_t n = 1;
        for (int x : dims) n *= x;
        auto offs = t.at("data_offsets").get<std::vector<uint64_t>>();
        require(t.at("dtype") == "BF16" && t.at("shape") == dims && offs.size() == 2 &&
                offs[1] >= offs[0] && offs[1]-offs[0] == 2*n && offs[1] <= uint64_t(bytes)-8-len,
                "bad drafter tensor " + key);
        std::vector<BF> host(n);
        f.seekg(8+len+offs[0]);
        f.read(reinterpret_cast<char*>(host.data()),2*n);
        require(bool(f), "short drafter read " + key);
        if (!dest) dest = arena.device<BF>(n);
        check(cudaMemcpy(dest,host.data(),2*n,cudaMemcpyHostToDevice));
        return dest;
    };
    fc = load("fc.weight",{H,5*H});
    hidden = load("hidden_norm.weight",{H});
    norm = load("norm.weight",{H});
    predecessor = load("candidate_selector.predecessor_codebook",{V,256});
    successor = load("candidate_selector.successor_codebook",{V,256});
    projection = load("candidate_selector.hidden_projection.weight",{256,H});
    for (int i=0; i<5; ++i) {
        auto& a = layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        a.in = load(p+"input_layernorm.weight",{H});
        a.post = load(p+"post_attention_layernorm.weight",{H});
        a.qn = load(p+"self_attn.q_norm.weight",{128});
        a.kn = load(p+"self_attn.k_norm.weight",{128});
        a.qkv = arena.device<BF>(5120*H);
        load(p+"self_attn.q_proj.weight",{H,H},a.qkv);
        load(p+"self_attn.k_proj.weight",{1024,H},a.qkv+H*H);
        load(p+"self_attn.v_proj.weight",{1024,H},a.qkv+4096*H);
        a.out = load(p+"self_attn.o_proj.weight",{H,H});
        a.gu = arena.device<BF>(24576*H);
        load(p+"mlp.gate_proj.weight",{12288,H},a.gu);
        load(p+"mlp.up_proj.weight",{12288,H},a.gu+12288*H);
        a.down = load(p+"mlp.down_proj.weight",{H,12288});
        for (int j=0; j<2; ++j) {
            std::string name = p + (j ? "mlp_conv." : "attention_conv.");
            a.base[j] = load(name+"base_kernel",{2,4,H});
            a.conv[j] = load(name+"kernel_projection.weight",{1536,H});
        }
        // TensorFold's bounded draft history. This does not truncate target context.
        a.span = i == 4 ? 16384 : 4096;
        // A prompt snapshot may rewind an unfinished prefill block.
        a.ring = a.span + ((chunk+127)/128)*128;
        a.keys = arena.device<BF>(parallel*a.ring*1024);
        a.values = arena.device<BF>(parallel*a.ring*1024);
    }
    features = arena.device<BF>(chunk*H);
    context = arena.device<BF>(chunk*H);
    qkv = arena.device<BF>(std::max(W*parallel*5120,chunk*2048));
    q = arena.device<BF>(W*parallel*H);
    x = arena.device<BF>(W*parallel*H);
    xc = arena.device<BF>(W*parallel*H);
    y = arena.device<BF>(W*parallel*H);
    dyn = arena.device<BF>(W*parallel*1536);
    attn = arena.device<BF>(W*parallel*H);
    gu = arena.device<BF>(W*parallel*24576);
    act = arena.device<BF>(W*parallel*12288);
    residual = arena.device<float>(W*parallel*H);
    constexpr int partials = 24*W*130;
    pm = arena.device<float>(partials);
    pl = arena.device<float>(partials);
    po = arena.device<float>(partials*128);
    logits = arena.device<BF>(15*V);
    hid = arena.device<BF>(15*256);
    ids = arena.device<unsigned>(15*32);
    values = arena.device<float>(15*32);
    indices = arena.device<unsigned>(15*32*128);
    part = arena.device<float>(15*32*128);
    plan = arena.device<Proposal>(parallel);
}

void Draft::absorb(const Commit* commits, int count, unsigned remaining) {
    // At most eight rows use the same per-row GEMV reduction as a solo
    // step. Keep any wider span (including prefill) in its own GEMM.
    for (int first=0;first<count;) {
        int end=first+1;
        unsigned rows=commits[first].rows;
        while (end<count && rows+commits[end].rows<=8) rows+=commits[end++].rows;
        const BF* taps=commits[first].taps;
        if (end-first>1) {
            // The draft MLP scratch is idle until the next proposal.
            BF* out=gu;
            for (int j=first;j<end;++j) {
                size_t size=commits[j].rows*5*H;
                check(cudaMemcpyAsync(out,commits[j].taps,size*sizeof(BF),cudaMemcpyDeviceToDevice,stream));
                out+=size;
            }
            taps=gu;
        }
        nc_bf16_linear(blas,taps,fc,features,rows,H,5*H,stream);
        nc_df2_norm16<<<rows,256,0,stream>>>(features,hidden,{rows,H,1e-6f,0},context);
        for (unsigned i=0;i<5;++i) {
            auto& a=layers[i];
            // A whole padded ring of subsequent prompt writes makes
            // this layer's KV dead, even after an anchor rewind.
            if (!keep_draft_chunk(remaining,a.ring)) continue;
            nc_bf16_linear(blas,context,a.qkv+H*H,qkv,rows,2048,H,stream);
            int offset=0;
            for (int j=first;j<end;++j) {
                auto& c=commits[j];
                unsigned base=c.slot*a.ring*1024;
                Df2PrepArgs args{unsigned(c.rows),0,8,unsigned(c.start),2048,0,0,1024,a.ring,i<4,1e-6f,10000};
                nc_df2_prep<<<dim3(8,c.rows),32,0,stream>>>(qkv+offset,a.qn,a.kn,args,q,a.keys+base,a.values+base);
                offset+=c.rows*2048;
            }
        }
        first=end;
    }
}

// One warp per candidate. Frontier weights are joint path probabilities.
// Every inserted node has an earlier parent, so any prefix is a valid tree.
__global__ void select_paths(const float* scores, const unsigned* ids, const BF* hidden,
                             const BF* pred, const BF* succ, int root, int count, bool tree,
                             Proposal* out) {
    __shared__ float frontier[W][32], raw[32], sum[W], proj[256];
    int tid = threadIdx.x, cand = tid/32, lane = tid%32;
    // The host copies a complete proposal and each child inherits an
    // entire path, including the unused tail. Never copy a previous job.
    if (tid<W) {
        out->ids[tid]=tid ? 0 : root;
        out->parent[tid]=-1;
        out->paths[tid]={};
        out->position[tid]=0;
    }
    if (tid == 0) {
        out->paths[0].size=1;
        out->size=1;
        sum[0]=1;
    }
    for (int n=1; n<=count; ++n) {
        __syncthreads();
        // The last inserted node is the only one not yet expanded.
        const int expand=n-1;
        int slot=out->paths[expand].size-1, prev=out->ids[expand];
        if (unsigned(prev)>=V) {
            if (!tid) out->size=0;
            return;
        }
        if (tid < 256)
            proj[tid]=nc_bf16_round(float(pred[prev*256+tid])*float(hidden[slot*256+tid]));
        __syncthreads();
        unsigned id=ids[slot*32+cand];
        float v=0;
        if (id < V) {
            const BF* b=succ+id*256+lane*8;
            auto p=reinterpret_cast<float4*>(proj+lane*8);
            v=nc_dot4(p[0],nc_load_bf16x4(b))+nc_dot4(p[1],nc_load_bf16x4(b+4));
        }
        v=nc_warp_sum(v);
        float value=id<V ? nc_bf16_round(scores[slot*32+cand]+nc_bf16_round(v)) : -INFINITY;
        if (!lane) raw[cand]=value;
        // A bad top-k partition poisons the row with sentinel IDs.
        // Leave the entire block together before normalizing or expanding it.
        if (__syncthreads_or(!lane && !isfinite(value))) {
            if (!tid) out->size=0;
            return;
        }
        if (tid<32) {
            float peak=nc_warp_max(raw[lane]);
            float w=expf(raw[lane]-peak);
            frontier[expand][lane]=w/nc_warp_sum(w)*sum[expand];
        }
        __syncthreads();
        if (tid<32) {
            float best=-1;
            int parent=expand;
            for (int k=tree ? 0 : expand; k<n; ++k)
                if (frontier[k][lane]>best) { best=frontier[k][lane]; parent=k; }
            float winner=nc_warp_max(best);
            unsigned chosen=nc_warp_min_u32(best==winner ? lane : 32);
            if (lane==chosen) {
                int depth=out->paths[parent].size;
                out->ids[n]=ids[(depth-1)*32+lane];
                out->parent[n]=parent;
                out->paths[n]=out->paths[parent];
                out->paths[n].rows[depth]=n;
                out->paths[n].size=depth+1;
                sum[n]=best;
                frontier[parent][lane]=-1;
                out->size=n+1;
            }
        }
    }
}

// A single projection over batch * 16 rows. Convolution resets at each
// 16-row boundary, and attention sees only that sequence's own ring.
__global__ void draft_embeddings(BF* x, const BF* table, int a, int b, int c, int d) {
    int ids[]={a,b,c,d};
    int row=blockIdx.y, id=row%W ? 999 : ids[row/W];
    int i=blockIdx.x*128+threadIdx.x;
    reinterpret_cast<uint4*>(x)[row*(H/8)+i]=reinterpret_cast<const uint4*>(table)[id*(H/8)+i];
}

void Draft::propose(const DraftInput* in, int batch, const BF* embedding, const BF* head, Proposal* result) {
    unsigned total=batch*W;
    draft_embeddings<<<dim3(3,total),128,0,stream>>>(x,embedding,in[0].token,in[1].token,in[2].token,in[3].token);
    nc_bf16_to_f32(x,residual,total*H,stream);
    nc_df2_norm<<<total,256,0,stream>>>(residual,y,layers[0].in,{total,H,1e-6f,0},x);
    auto mul = [&](BF* input, const BF* weight, BF* output, int n, int k) {
        nc_bf16_linear(blas,input,weight,output,total,n,k,stream);
    };
    for (unsigned i=0; i<5; ++i) {
        auto& a=layers[i];
        auto conv = [&](int side) {
            mul(x,a.conv[side],dyn,1536,H);
            nc_df2_conv<<<dim3(H/256,total),256,0,stream>>>(x,dyn,a.base[side],{total,H,W,192,0,4},xc);
        };
        conv(0);
        mul(xc,a.qkv,qkv,5120,H);
        for (int j=0;j<batch;++j) {
            unsigned off=j*W, anchor=in[j].pos, hi=anchor+W;
            unsigned ring=in[j].slot*a.ring*1024;
            Df2PrepArgs prep{W,24,8,anchor,5120,0,H,4096,a.ring,i<4,1e-6f,10000};
            nc_df2_prep<<<dim3(32,W),32,0,stream>>>(qkv+off*5120,a.qn,a.kn,prep,q,a.keys+ring,a.values+ring);
            unsigned first=(anchor+1>a.span ? anchor+1-a.span : 0)/128;
            unsigned blocks=(hi-1)/128-first+1;
            Df2VecArgs args{W,anchor,24,8,blocks,128,first,1.f/sqrtf(128.f),hi,a.span,a.ring,0};
            nc_df2_attend<<<dim3(8,W,blocks),dim3(32,3),0,stream>>>(q,a.keys+ring,a.values+ring,args,pm,pl,po);
            nc_df2_attend_merge<<<dim3(24,W),32,0,stream>>>(pm,pl,po,args,attn+off*H);
        }
        mul(attn,a.out,y,H,H);
        nc_df2_conv_add_norm<<<total,256,0,stream>>>(residual,y,dyn,a.base[0],a.post,{total,H,W,192,1,4,1e-6f},x);
        conv(1);
        mul(xc,a.gu,gu,24576,H);
        nc_df2_silu<<<dim3(48,total),256,0,stream>>>(gu,{total,12288},act);
        mul(act,a.down,y,H,12288);
        auto next=i==4 ? norm : layers[i+1].in;
        nc_df2_conv_add_norm<<<total,256,0,stream>>>(residual,y,dyn,a.base[1],next,{total,H,W,192,1,4,1e-6f},x);
    }
    unsigned rows=0, vocab=shortlist;
    for (int j=0;j<batch;++j) {
        check(cudaMemcpyAsync(xc+rows*H,x+(j*W+1)*H,in[j].count*H*2,cudaMemcpyDeviceToDevice,stream));
        rows+=in[j].count;
    }
    nc_bf16_linear(blas,xc,head,logits,rows,vocab,H,stream);
    nc_bf16_linear(blas,xc,projection,hid,rows,256,H,stream);
    Df2TopkArgs top{rows,vocab,32,vocab,vocab/2048,0};
    nc_df2_topk32_part<<<dim3(top.chunks,rows),256,0,stream>>>(reinterpret_cast<uint16_t*>(logits),top,part,indices,nullptr);
    nc_df2_topk32_join<<<rows,256,0,stream>>>(part,indices,top,values,ids);
    select(in,batch,result);
}

void Draft::select(const DraftInput* in, int batch, Proposal* result) {
    int base=0;
    for (int j=0;j<batch;++j) {
        auto& d=in[j];
        select_paths<<<1,1024,0,stream>>>(values+base*32,ids+base*32,hid+base*256,
                                         predecessor,successor,d.token,d.count,d.tree,plan+j);
        base+=d.count;
    }
    check(cudaMemcpyAsync(result,plan,batch*sizeof(Proposal),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    for (int j=0;j<batch;++j) {
        // Zero is the selector's invalid-row signal. The target supplied
        // the root, so only this session loses speculation for this step.
        if (!result[j].size) {
            result[j]={};
            result[j].size=1;
            result[j].ids[0]=in[j].token;
            result[j].parent[0]=-1;
            result[j].paths[0].size=1;
            continue;
        }
        require(result[j].size==in[j].count+1,"invalid draft size");
        for (int i=1;i<=in[j].count;++i)
            require(unsigned(result[j].ids[i])<V && unsigned(result[j].parent[i])<unsigned(i), "invalid draft");
    }
}
}
