#include "shards.hpp"
#include "experts.hpp"
#include "strata/nc_gguf.hpp"
#include <nlohmann/json.hpp>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace mantic::nemo {
namespace {
using namespace strata::nemochonk::nc_dq;
using Json = nlohmann::json;
using Shape = std::vector<uint64_t>;

void ensure(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("NemoChonk safetensors: "+why);
}

struct Tensor {
    int shard;
    uint64_t offset;
    std::string dtype;
    Shape shape;
};

enum class Transform { plain, scaled, shuffle, conv, read, write, retention, decay, up, down };
struct Binding {
    std::string key;
    Transform transform;
};

// The source stores BF16 values and one FP32 step per 32 weights.
// Round in E4M3FN space with ties to even, then restore the step.
float round_fp8(float x) {
    if (x==0) return 0;
    float a=std::abs(x);
    if (a>=448) return std::copysign(448.f,x);
    if (a<0x1p-6f) return std::nearbyint(x*512.f)/512.f;
    auto u=std::bit_cast<uint32_t>(x);
    u+=0x7ffffu+((u>>20)&1u);
    return std::bit_cast<float>(u&0xfff00000u);
}

void apply_scales(uint16_t* values, const std::vector<float>& scales) {
    #pragma omp parallel for num_threads(8) schedule(static)
    for (size_t block=0;block<scales.size();++block) {
        float step=scales[block], inv=step>0 ? 1.f/step : 0;
        auto w=values+block*32;
        for (int j=0;j<32;++j)
            w[j]=step>0 ? f32_to_bf16_rn(round_fp8(bf16_to_f32(w[j])*inv)*step) : 0;
    }
}

// Recurrent K, V and beta are stored head-major in the source. Verification
// expects the three Householder stages first, including the convolution taps.
void shuffle(uint16_t* values, size_t count) {
    ensure(count%72==0,"invalid Householder shape");
    size_t width=count/72;
    std::vector<uint16_t> tmp(values,values+count);
    for (int h=0;h<24;++h) for (int j=0;j<3;++j)
        std::copy_n(tmp.data()+(h*3+j)*width,width,values+(j*24+h)*width);
}

void interleave(const uint8_t* codes, const uint8_t* scales, uint8_t* out) {
    // OCP pairs adjacent values. The engine's type-39 importer pairs
    // columns k and k+16, preceded by their shared E8M0 exponent.
    for (size_t i=0;i<matrix_bytes/17;++i) {
        out[0]=scales[i];
        for (int j=0;j<8;++j) {
            out[1+2*j]=(codes[j]&15)|(codes[j+8]<<4);
            out[2+2*j]=(codes[j]>>4)|(codes[j+8]&240);
        }
        codes+=16;
        out+=17;
    }
}
}

struct ShardWeights::Impl {
    std::array<std::ifstream,4> files;
    std::unordered_map<std::string,Tensor> tensors;
    std::unordered_map<std::string,Binding> names;
    std::vector<float> lookup;
    std::vector<uint8_t> scratch;

    void index(const std::filesystem::path& folder) {
        auto manifest=Json::parse(std::ifstream(folder/"consolidated.safetensors.index.json"));
        const auto& map=manifest.at("weight_map");
        uint64_t total=0;
        for (int i=0;i<4;++i) {
            auto name="consolidated-0000"+std::to_string(i+1)+"-of-00004.safetensors";
            auto& in=files[i];
            in.open(folder/name,std::ios::binary|std::ios::ate);
            ensure(bool(in),"cannot open "+name);
            uint64_t length=in.tellg(), bytes=0;
            in.seekg(0);
            in.read(reinterpret_cast<char*>(&bytes),8);
            ensure(in && bytes<=64*1024*1024 && bytes+8<=length,"bad header in "+name);
            std::string header(bytes,' ');
            ensure(bool(in.read(header.data(),bytes)),"short header in "+name);
            const auto records=Json::parse(header);
            uint64_t base=bytes+8;
            std::vector<std::pair<uint64_t,uint64_t>> ranges;
            for (const auto& [key,record]:records.items()) {
                if (key=="__metadata__") continue;
                auto offsets=record.at("data_offsets").get<Shape>();
                ensure(offsets.size()==2 && offsets[0]<offsets[1] && offsets[1]<=length-base,
                       "bad offsets for "+key);
                Tensor t{i,base+offsets[0],record.at("dtype"),record.at("shape").get<Shape>()};
                uint64_t n=t.dtype=="BF16" ? 2 : t.dtype=="U8" ? 1 : t.dtype=="F32" ? 4 : 0;
                for (auto dim:t.shape) {
                    ensure(dim && n<=length/dim,"bad dimensions for "+key);
                    n*=dim;
                }
                ensure(n==offsets[1]-offsets[0] && map.at(key)==name &&
                       tensors.emplace(key,std::move(t)).second,"bad tensor or index for "+key);
                ranges.emplace_back(offsets[0],offsets[1]);
            }
            std::sort(ranges.begin(),ranges.end());
            uint64_t end=0;
            for (auto [a,b]:ranges) {
                ensure(a==end,"noncontiguous tensors in "+name);
                end=b;
            }
            ensure(base+end==length,"incomplete shard "+name);
            total+=end;
        }
        ensure(tensors.size()==map.size() && total==manifest.at("metadata").at("total_size"),
               "index does not match the shards");
    }

    void fetch(const std::string& key, const std::string& dtype, const Shape& shape, void* dst) {
        auto it=tensors.find(key);
        ensure(it!=tensors.end(),"missing "+key);
        auto& t=it->second;
        ensure(t.dtype==dtype && t.shape==shape,"wrong type or shape for "+key);
        size_t bytes=dtype=="U8" ? 1 : dtype=="BF16" ? 2 : 4;
        for (auto dim:shape) bytes*=dim;
        auto& f=files[t.shard];
        f.seekg(t.offset);
        ensure(bool(f.read(static_cast<char*>(dst),bytes)),"short read for "+key);
    }

    void bind(const std::string& pattern) {
        using enum Transform;
        auto add=[&](std::string name,std::string source,Transform op=plain) {
            names.emplace(name,Binding{source,op});
        };
        add("token_embd.weight","tok_embeddings.weight");
        add("output.weight","output.weight");
        add("output_norm.weight","norm.weight");
        add("hc_head_read.weight","wide_residual_readout.read_logit",read);
        int block=0;
        for (size_t i=0;i<pattern.size();++i) {
            if (pattern[i]!='M' && pattern[i]!='*') continue;
            bool gdp=pattern[i]=='M';
            auto p="blk."+std::to_string(block++)+".";
            auto layer="layers."+std::to_string(i)+".";
            auto attn=layer+"attention.";
            auto conn=[&](std::string kind,std::string key) {
                auto dest=p+"hc_"+kind+"_";
                add(dest+"read.weight",key+".reader.read_logit",read);
                add(dest+"write.weight",key+".writer.write_logit",write);
                add(dest+"mix.weight",key+".writer.discount.retention_logit",retention);
            };
            conn("attn",layer+"attention_connection");
            add(p+"attn_norm.weight",layer+"attention_norm.weight");
            add(p+"attn_q.weight",attn+"wq.weight",gdp ? plain : scaled);
            add(p+"attn_k.weight",attn+"wk.weight",gdp ? shuffle : scaled);
            add(p+"attn_v.weight",attn+"wv.weight",gdp ? shuffle : scaled);
            add(p+"attn_output.weight",attn+"wo.weight",gdp ? plain : scaled);
            if (gdp) {
                add(p+"attn_gate.weight",attn+"wo_gate.weight");
                add(p+"ssm_alpha.weight",attn+"w_decay.weight");
                add(p+"ssm_beta.weight",attn+"w_beta.weight",shuffle);
                add(p+"ssm_a.weight",attn+"decay.A_log",decay);
                add(p+"ssm_dt.bias",attn+"decay.dt_bias");
                add(p+"ssm_norm.weight",attn+"o_norm.weight");
                add(p+"ssm_conv1d.weight",attn,conv);
            } else {
                auto x=p+"indexer.", k=attn+"indexer.";
                add(x+"attn_k.weight",k+"wk.weight");
                add(x+"proj.weight",k+"weights_proj.weight");
                add(x+"attn_q_b.weight",k+"wq_b.weight",scaled);
                for (std::string suffix:{"weight","bias"}) {
                    add(x+"q_norm."+suffix,k+"q_input_norm."+suffix);
                    add(x+"k_norm."+suffix,k+"k_norm."+suffix);
                }
            }
            // Dense FFNs live in a separate layer. Shortcut MoE tensors
            // belong to the preceding mixer despite occupying a pattern slot.
            char next=i+1<pattern.size() ? pattern[i+1] : 0;
            if (next!='-' && next!='E') continue;
            auto f=next=='-' ? "layers."+std::to_string(i+1)+"." : layer;
            conn("ffn",f+"ffn_connection");
            add(p+"ffn_norm.weight",f+"ffn_norm.weight");
            if (next=='-') {
                add(p+"ffn_up.weight",f+"ffn.ffn.w1.weight",scaled);
                add(p+"ffn_down.weight",f+"ffn.ffn.w2.weight",scaled);
                continue;
            }
            add(p+"hc_moe_read.weight",f+"shortcut_moe_reader.read_logit",read);
            add(p+"ffn_up_shexp.weight",f+"shared_experts.w1.weight",scaled);
            add(p+"ffn_down_shexp.weight",f+"shared_experts.w2.weight",scaled);
            add(p+"ffn_gate_inp.weight",f+"gate.weight");
            add(p+"exp_probs_b.bias",f+"router_biases");
            add(p+"ffn_pre_exp_norm.weight",f+"shortcut_moe_pre_norm.weight");
            add(p+"ffn_latent_down.weight",f+"routed_expert_down_proj.weight");
            add(p+"ffn_latent_up.weight",f+"routed_expert_up_proj.weight");
            add(p+"ffn_routed_norm.weight",f+"routed_expert_norm.weight");
            add(p+"ffn_up_exps.weight",f+"experts.",up);
            add(p+"ffn_down_exps.weight",f+"experts.",down);
        }
    }
};

ShardWeights::ShardWeights(const std::filesystem::path& folder, std::span<const float> table)
    : data(std::make_unique<Impl>()) {
    auto params=Json::parse(std::ifstream(folder/"params.json"));
    auto pattern=params.at("hybrid_layer_pattern").get<std::string>();
    ensure(pattern=="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" &&
           params.at("dim")==3072 && params.at("vocab_size")==262144 &&
           params.at("converted").at("PackMxfp4RoutedExperts")==true &&
           params.at("residual").at("wide_residual").at("retention").at("max_forget")==0.1,
           "expected the pinned 95B Nano layout");
    ensure(table.size()==factors,"missing residual and decay factors");
    data->lookup.assign(table.begin(),table.end());
    data->index(folder);
    data->bind(pattern);
}
ShardWeights::~ShardWeights()=default;

bool ShardWeights::has(const std::string& name) const {
    return data->names.contains(name);
}

void ShardWeights::matrix(const std::string& name, void* dest, int rows, int cols) {
    auto& [key,op]=data->names.at(name);
    auto values=static_cast<uint16_t*>(dest);
    data->fetch(key,"BF16",{size_t(rows),size_t(cols)},values);
    if (op==Transform::shuffle) shuffle(values,size_t(rows)*cols);
    else if (op==Transform::scaled) {
        std::vector<float> scales(size_t(rows)*cols/32);
        auto scale=key.substr(0,key.size()-6)+"qscale_weight";
        data->fetch(scale,"F32",{size_t(rows),size_t(cols/32)},scales.data());
        ensure(std::all_of(scales.begin(),scales.end(),[](float v){return std::isfinite(v) && v>=0;}),
               "invalid scales for "+key);
        apply_scales(values,scales);
    } else ensure(op==Transform::plain,"bad matrix binding "+name);
}

void ShardWeights::vector(const std::string& name, float* dest, int count) {
    auto& [key,op]=data->names.at(name);
    if (key.ends_with(".router_biases")) {
        data->fetch(key,"F32",{size_t(count)},dest);
        return;
    }
    std::vector<uint16_t> buf(count);
    if (op==Transform::conv) {
        ensure(count==(3072+9216+4608)*4,"invalid convolution size");
        int at=0;
        for (auto [part,n]:{std::pair{"q",3072},{"k",9216},{"v",4608}}) {
            data->fetch(key+part+"_conv1d.weight","BF16",{size_t(n),4},buf.data()+at);
            if (at) shuffle(buf.data()+at,n*4);
            at+=n*4;
        }
    } else {
        if (op==Transform::retention) {
            ensure(count==9,"invalid residual matrix");
            std::fill_n(dest,9,0.f);
            buf.resize(3);
        }
        data->fetch(key,"BF16",{buf.size()},buf.data());
    }
    for (size_t j=0;j<buf.size();++j) {
        if (op==Transform::plain || op==Transform::conv) dest[j]=bf16_to_f32(buf[j]);
        else {
            int plane=int(op)-int(Transform::read);
            ensure(plane>=0 && plane<4,"bad factor binding "+name);
            dest[op==Transform::retention ? 4*j : j]=data->lookup[plane*65536+buf[j]];
        }
    }
}

void ShardWeights::experts(const std::string& name, uint8_t* dest, int first, int count) {
    auto& [prefix,op]=data->names.at(name);
    ensure((op==Transform::up || op==Transform::down) && first>=0 && count>0 && count<=8 &&
           first<=512-count,"bad expert slice "+name);
    bool up=op==Transform::up;
    size_t rows=up ? 4096 : 768, cols=up ? 768 : 4096;
    data->scratch.resize(count*matrix_bytes);
    for (int j=0;j<count;++j) {
        auto key=prefix+std::to_string(first+j)+(up ? ".w1.weight" : ".w2.weight");
        auto p=data->scratch.data()+j*matrix_bytes;
        data->fetch(key,"U8",{rows,cols/2},p);
        data->fetch(key+"_scale","U8",{rows,cols/32},p+rows*cols/2);
    }
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int j=0;j<count;++j) {
        auto p=data->scratch.data()+j*matrix_bytes;
        interleave(p,p+rows*cols/2,dest+j*matrix_bytes);
    }
}
}
