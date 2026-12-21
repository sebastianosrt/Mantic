#include "shards.hpp"
#include "experts.hpp"
#include <nlohmann/json.hpp>
#include <cassert>
#include <fstream>
#include <vector>

using namespace mantic::nemo;
using Json = nlohmann::json;

void check_shards() {
    char tmp[]="/tmp/mantic-shards-XXXXXX";
    auto dir=mkdtemp(tmp);
    assert(dir);
    std::filesystem::path folder(dir);
    Json params={{"hybrid_layer_pattern","M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"},
                 {"dim",3072},{"vocab_size",262144}};
    params["converted"]["PackMxfp4RoutedExperts"]=true;
    params["residual"]["wide_residual"]["retention"]["max_forget"]=.1;
    std::ofstream(folder/"params.json")<<params;

    Json index;
    uint64_t total=0;
    for (int i=1;i<=4;++i) {
        auto file="consolidated-0000"+std::to_string(i)+"-of-00004.safetensors";
        Json records;
        std::string blob;
        auto put=[&](std::string key,std::string dtype,Json dims,const auto& values) {
            auto start=blob.size();
            blob.append(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(values[0]));
            records[key]={{"data_offsets",{start,blob.size()}},{"shape",dims},{"dtype",dtype}};
            index["weight_map"][key]=file;
        };
        if (i==1) {
            std::vector<uint16_t> beta(72);
            for (int j=0;j<72;++j) beta[j]=j;
            put("layers.0.attention.w_beta.weight","BF16",{72,1},beta);
            put("layers.0.attention_connection.writer.discount.retention_logit","BF16",{3},
                std::vector<uint16_t>{7,8,9});
        } else if (i==2) {
            std::vector<uint16_t> dense(32,0);
            dense[0]=0x3f88; dense[1]=0x3f98; dense[2]=0xc3f0;
            put("layers.1.ffn.ffn.w1.weight","BF16",{1,32},dense);
            put("layers.1.ffn.ffn.w1.qscale_weight","F32",{1,1},std::vector<float>{1});
        } else if (i==3) {
            std::vector<uint8_t> codes(4096*384,0);
            codes[0]=0x21; codes[8]=0x43;
            put("layers.5.experts.0.w1.weight","U8",{4096,384},codes);
        } else {
            put("layers.5.experts.0.w1.weight_scale","U8",{4096,24},std::vector<uint8_t>(4096*24,127));
        }
        total+=blob.size();
        auto header=records.dump();
        uint64_t bytes=header.size();
        std::ofstream out(folder/file,std::ios::binary);
        out.write(reinterpret_cast<char*>(&bytes),8);
        out<<header<<blob;
    }
    index["metadata"]["total_size"]=total;
    auto manifest=folder/"consolidated.safetensors.index.json";
    std::ofstream(manifest)<<index;
    std::vector<float> lookup(ShardWeights::factors);
    for (int j=7;j<=9;++j) lookup[2*65536+j]=float(j);
    ShardWeights weights(folder,lookup);
    assert(weights.has("blk.0.ssm_a.weight") && !weights.has("blk.3.ssm_a.weight"));
    assert(!weights.has("blk.2.ffn_norm.weight") && weights.has("blk.3.ffn_norm.weight"));
    uint16_t data[72];
    weights.matrix("blk.0.ssm_beta.weight",data,72,1);
    for (int j=0;j<72;++j) assert(data[j]==j%24*3+j/24);
    weights.matrix("blk.0.ffn_up.weight",data,1,32);
    assert(data[0]==0x3f80 && data[1]==0x3fa0 && data[2]==0xc3e0);
    float mix[9];
    weights.vector("blk.0.hc_attn_mix.weight",mix,9);
    for (int i=0;i<9;++i) assert(mix[i]==(i%4 ? 0.f : float(7+i/4)));
    std::vector<uint8_t> expert(matrix_bytes);
    weights.experts("blk.3.ffn_up_exps.weight",expert.data(),0,1);
    assert(expert[0]==127 && expert[1]==0x31 && expert[2]==0x42);
    auto rejects=[](auto operation) {
        try { operation(); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    assert(rejects([&]{weights.matrix("blk.0.ffn_up.weight",data,2,16);}));
    assert(rejects([&]{weights.experts("blk.3.ffn_up_exps.weight",expert.data(),1,1);}));
    index["weight_map"]["layers.0.attention.w_beta.weight"]="wrong-shard";
    std::ofstream(manifest)<<index;
    assert(rejects([&]{ShardWeights invalid(folder,lookup);}));
    std::filesystem::remove_all(folder);
}
