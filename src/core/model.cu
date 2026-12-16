// DS4.1 geometry, owned GGUF pack loading and model lifetime.
#include "device_map.hpp"
#include "fast_state.hpp"
#include "shard_io.hpp"
#include "shard_manifest.hpp"
#include "execution_pack.hpp"

#include "kernels/cuda/dsa.hpp"
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/ffn.hpp"
#include "kernels/cuda/hc.hpp"
#include "kernels/cuda/kda.hpp"
#include "kernels/cuda/router_sigmoid.hpp"
#include "kernels/cuda/native_mmvq.hpp"
#include "kernels/cuda/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <tuple>
#include <thread>
#include <map>
#include <atomic>
#include <functional>
#include <sstream>
#include <memory>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <numeric>

// the GGUF shards a pack serves from, in order: native_experts.txt's header names shard 1 (they sit NEXT TO the pack;
// the siblings follow its -NNNNN-of-MMMMM pattern)
static bool pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err) {
    shard_names.clear();
    std::ifstream ne(pack_dir + "/native_experts.txt");
    if (!ne) {
        err = "pack: cannot open " + pack_dir + "/native_experts.txt";
        return false;
    }
    std::string line;
    while (std::getline(ne, line)) {
        if (line.rfind("#", 0) == 0 && line.find("absolute offsets in ") != std::string::npos) {
            const std::string key = "absolute offsets in ";
            const size_t a = line.find(key) + key.size();
            const size_t b = line.find(',', a);
            shard_names.push_back(line.substr(a, b == std::string::npos ? line.size() : b - a));
        }
    }
    if (shard_names.empty()) {
        err = "pack: native_experts.txt names no source shards";
        return false;
    }
    // the header names only shard 1; the siblings follow the -NNNNN-of-MMMMM pattern
    const std::string first = shard_names[0];
    const size_t of = first.find("-of-");
    if (of != std::string::npos) {
        const size_t sdash = first.rfind("-", of - 1);   // the dash that starts this shard's number
        const std::string stem = first.substr(0, sdash);
        const int total = std::atoi(first.c_str() + of + 4);
        shard_names.clear();
        // (V4.1: a shard holding only the Engram table may be left undownloaded when engram.txt reads the table from
        // another GGUF - iq_pack.py --engram, e.g. orcarouter's Mix-256G 00002 = unsloth's IQ4_NL table)
        const bool engram_elsewhere = std::ifstream(pack_dir + "/engram.txt").good();
        for (int i = 1; i <= total; ++i) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", stem.c_str(), i, total);
            if (i > 1 && engram_elsewhere && !std::ifstream(pack_dir + "/../" + buf).good()) {
                std::fprintf(stderr, "pack: %s is not there - the Engram table is read from engram.txt's file\n", buf);
                continue;
            }
            shard_names.push_back(buf);
        }
    }
    return true;
}

// a natively served tensor's rows: every dimension past the first (ISTA-DASLab's GSQ-RCO V4.1 GGUFs keep the grouped
// output LoRA as [4096, 1024, 8] where unsloth's is [4096, 8192] - the same bytes; reading shape[1] alone uploaded a
// group of eight and the answers came out as noise)
static int native_rows(const mantic::TensorInfo* t) {
    int64_t n = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) n *= (int64_t) t->shape[i];
    return (int) n;
}

static uint64_t pack_row_vram(const std::string& name, const std::string& kind, const mantic::TensorInfo* t, bool fast,
                              std::string* how = nullptr) {
    if (fast && name == "token_embd.weight") return 0;
    if (t->type == 26) {   // I32 (deepseek4's hash-routing tables): uploaded as they are
        if (how) *how = " i32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (fast && kind == "4" && t->elements() >= 65536) {
        if (how) *how = " bf16";
        return ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    if (kind != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight") {
        if (how) *how = " f32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (how) *how = " q" + std::to_string((int) t->type);
    return (mantic::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t)) + 255u) &
           ~(uint64_t) 255u;
}

// the NextN draft block's dense tensors (blk.<n_layers>.*) as load_mtp keeps them: natively served, BF16, F32
namespace mantic::core {
namespace {

// dequantize one quantized row tensor to F32 using ggml's trait table
static bool pack_dequant_tensor(const mantic::TensorInfo& t, const uint8_t* src, std::vector<float>& dst,
                                std::string& err) {
    const ggml_type ty = (ggml_type) t.type;
    const ggml_type_traits* tt = ggml_get_type_traits(ty);
    if (tt == nullptr || tt->to_float == nullptr) {
        err = "pack: no dequantizer for tensor type " + std::to_string(t.type) + " (" + t.name + ")";
        return false;
    }
    // ONE call for the whole tensor: a GGUF tensor's data is contiguous and to_float dequantizes
    // a run of k elements.  (A per-block loop striding by a full tensor ROW per block was the
    // first attempt - every block past the first read from the wrong offset, which showed up as
    // "token 0 works, token 1 is zeros".)
    dst.resize((size_t) t.elements());
    tt->to_float(src, dst.data(), (int64_t) t.elements());
    return true;
}

}  // namespace

std::string expert_counts_path(const std::string& pack_dir) {
    const std::string p = pack_dir + "/expert_counts.txt";
    if (!pack_dir.empty() && std::ifstream(p).good()) return p;
    const char* v = getenv("MANTIC_PRIOR");
    return v != nullptr && v[0] ? std::string(v) : p;
}

// ================================ geometry ================================

bool Ds41Geometry::from_gguf(const mantic::GgufFile& g, Ds41Geometry& out, std::string& err) {
    const auto* architecture = g.get("general.architecture");
    if (!architecture || architecture->s != "deepseek41" ||
        !(g.get("deepseek41.num_hidden_layers") || g.get("deepseek41.block_count"))) {
        err = "Mantic requires DeepSeek V4.1 Flash"; return false;
    }
    if (!from_gguf_dsv41(g, out, err)) return false;
    // (384 experts a layer, or 192 for the Coder build - ISTA-DASLab's expert-pruned GSQ-RCO checkpoint)
    if (out.n_layers != 40 || out.n_embd != 5120 || (out.n_expert != 384 && out.n_expert != 192) ||
        out.n_exp_used != 6) {
        err = "Mantic requires the 40-layer, top-6 DS4.1 geometry with 384 (or the Coder's 192) experts"; return false;
    }
    return true;
}

bool Ds41Geometry::from_gguf_dsv41(const mantic::GgufFile& g, Ds41Geometry& out, std::string& err) {
    const std::string p = "deepseek41.";
    // two layouts: antirez's / kyuz0's (ds4: HF config names, the layer roles as lists) and llama.cpp's converter
    // (mrfakename's 1017 GGUFs: deepseek4's key names, the roles implied by which tensors a layer has - the default
    // lists below are ds4's fixed ones, and dsv41_bind checks the tensors agree)
    const bool llama = g.get(p + "block_count") != nullptr;
    const auto num2 = [&](const std::string& ds4_key, const std::string& llama_key, double def) -> double {
        const auto* v = g.get(p + (llama ? llama_key : ds4_key));
        if (!v) return def;
        if (v->type == mantic::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const auto ids = [&](const std::string& key, std::vector<int>& o) {
        o.clear();
        const auto* v = g.get(p + key);
        if (!v || v->type != mantic::MetaType::ARRAY) return false;
        for (const auto& it : v->items) o.push_back((int) it.u);
        return !o.empty();
    };
    out = Ds41Geometry{};
    out.n_embd = (int) num2("hidden_size", "embedding_length", 5120);
    out.n_layers = (int) num2("num_hidden_layers", "block_count", 40);
    out.nextn = 0;   // (neither layout ships the MTP block in the trunk file)
    out.n_head = (int) num2("num_attention_heads", "attention.head_count", 64);
    out.head_dim = (int) num2("head_dim", "attention.key_length", 512);
    out.n_rot = (int) num2("qk_rope_head_dim", "rope.dimension_count", 64);
    out.q_lora = (int) num2("q_lora_rank", "attention.q_lora_rank", 1280);
    out.kv_lora = out.head_dim;
    out.n_swa = (int) num2("sliding_window", "attention.sliding_window", 128);
    out.rope_base = (float) num2("rope_theta", "rope.freq_base", 10000.0);
    out.comp_rope_base = (float) num2("compress_rope_theta", "attention.compress_rope_freq_base", 160000.0);
    out.yarn_factor = (float) num2("rope_scaling.factor", "rope.scaling.factor", 16.0);
    out.yarn_orig_ctx = (int) num2("rope_scaling.original_max_position_embeddings", "rope.scaling.original_context_length", 65536);
    out.yarn_beta_fast = (float) num2("rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast", 32.0);
    out.yarn_beta_slow = (float) num2("rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow", 1.0);
    out.o_groups = (int) num2("o_groups", "attention.output_group_count", 8);
    out.o_lora = (int) num2("o_lora_rank", "attention.output_lora_rank", 1024);
    out.idx_heads = (int) num2("index_n_heads", "attention.indexer.head_count", 32);
    out.idx_key = (int) num2("index_head_dim", "attention.indexer.key_length", 128);
    out.idx_top_k = (int) num2("index_topk", "attention.indexer.top_k", 512);
    out.hc = (int) num2("hc_mult", "hyper_connection.count", 4);
    out.sinkhorn_iters = (int) num2("hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations", 20);
    out.hc_eps = (float) num2("hc_eps", "hyper_connection.epsilon", 1e-6);
    out.norm_eps = (float) num2("rms_norm_eps", "attention.layer_norm_rms_epsilon", 1e-20);
    out.n_expert = (int) num2("n_routed_experts", "expert_count", 384);
    out.n_exp_used = (int) num2("num_experts_per_tok", "expert_used_count", 6);
    out.n_ff_exp = (int) num2("moe_intermediate_size", "expert_feed_forward_length", 2304);
    out.n_shared = (int) num2("n_shared_experts", "expert_shared_count", 1);
    out.n_ff_dense = out.n_ff_exp;
    out.dense_lead = 0;
    out.w_scale = (float) num2("routed_scaling_factor", "expert_weights_scale", 1.5);
    out.norm_w = 1;
    out.swiglu_exp = (float) num2("swiglu_limit", "swiglu_clamp_exp", 10.0);
    out.swiglu_shexp = (float) num2("swiglu_limit", "swiglu_clamp_shexp", 10.0);
    out.hash_layers = (int) num2("hash_layer_count", "hash_layer_count", 0);
    out.gating = 1;
    // (llama.cpp PR 30817 - unsloth's 1017 GGUFs - writes the candidate keys and the source lists under attention.*)
    const bool pr = llama && g.get(p + "attention.kv_source_layers") != nullptr;
    out.cand_layer = (int) num2("candidate_source_layer_id", pr ? "attention.indexer.candidate_source_layer" : "candidate_source_layer_id", 20);
    out.cand_blocks = (int) num2("candidate_topk_blocks", pr ? "attention.indexer.candidate_top_k_blocks" : "candidate_topk_blocks", 2048);
    out.cand_bs = (int) num2("candidate_block_size", pr ? "attention.indexer.candidate_block_size" : "candidate_block_size", 8);
    if (out.hash_layers != 0) { err = "deepseek41: hash-routed layers (V4.1 has none)"; return false; }
    if (llama) {
        if ((int) num2("", "expert_gating_func", 4) != 4) { err = "deepseek41: expert_gating_func is not 4"; return false; }
    } else {
        const auto str = [&](const char* key) -> std::string {
            const auto* v = g.get(p + key);
            return v && v->type == mantic::MetaType::STRING ? v->s : std::string();
        };
        if (str("scoring_func") != "sqrtsoftplus" || str("topk_method") != "noaux_tc" || str("hidden_act") != "silu") {
            err = "deepseek41: scoring_func / topk_method / hidden_act are not sqrtsoftplus / noaux_tc / silu";
            return false;
        }
    }
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == mantic::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 129280;
    std::vector<int> ratios, kv_ids, idx_ids, eng_ids;
    if (!ids(llama ? "attention.compress_ratios" : "compress_ratios", ratios) || ratios.size() < (size_t) out.n_layers ||
        !(ids("engram.layer_ids", eng_ids) || ids("ple.layers", eng_ids) || ids("engram.layers", eng_ids))) {
        err = "deepseek41: compress_ratios / engram.layer_ids missing";
        return false;
    }
    if (pr) {
        if (!ids("attention.kv_source_layers", kv_ids) || !ids("attention.indexer.source_layers", idx_ids)) {
            err = "deepseek41: attention.kv_source_layers / attention.indexer.source_layers missing";
            return false;
        }
    } else if (llama) {
        kv_ids = {2, 8, 14, 20};
        idx_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    } else if (!ids("kv_source_layer_ids", kv_ids) || !ids("index_source_layer_ids", idx_ids)) {
        err = "deepseek41: kv_source_layer_ids / index_source_layer_ids missing";
        return false;
    }
    const size_t L = (size_t) out.n_layers;
    out.comp_ratio.assign(L, 0);
    out.kv_slot.assign(L, -1);
    out.kv_src.assign(L, 0);
    out.idx_src.assign(L, 0);
    out.eng_slot.assign(L, -1);
    for (int il = 0; il < out.n_layers; ++il) {
        const int r = ratios[(size_t) il];
        if (r != 0 && r != 1 && r != 2) {
            err = "deepseek41: layer " + std::to_string(il) + " compress ratio " + std::to_string(r) + " (0, 1, 2 only)";
            return false;
        }
        out.comp_ratio[(size_t) il] = r;
    }
    for (size_t k = 0; k < kv_ids.size(); ++k) {
        const int s = kv_ids[k];
        if (s < 0 || s >= out.n_layers || out.comp_ratio[(size_t) s] == 0) {
            err = "deepseek41: kv source layer " + std::to_string(s) + " is not a compressed layer";
            return false;
        }
        out.kv_src[(size_t) s] = 1;
    }
    // a compressed layer reads the last KV source at or before it (llama.cpp's rule; ds4 hard-codes the same 0/1/2/3)
    int slot = -1, last_src = -1;
    for (int il = 0; il < out.n_layers; ++il) {
        if (out.kv_src[(size_t) il]) { ++slot; last_src = il; }
        if (out.comp_ratio[(size_t) il] == 0) continue;
        if (slot < 0 || out.comp_ratio[(size_t) last_src] != out.comp_ratio[(size_t) il]) {
            err = "deepseek41: layer " + std::to_string(il) + " has no KV source of its ratio before it";
            return false;
        }
        out.kv_slot[(size_t) il] = slot;
    }
    for (int s : idx_ids) {
        if (s < 0 || s >= out.n_layers || out.kv_slot[(size_t) s] < 0) {
            err = "deepseek41: index source layer " + std::to_string(s) + " is not a compressed layer";
            return false;
        }
        out.idx_src[(size_t) s] = 1;
    }
    for (int il = 0; il < out.n_layers; ++il)
        if (out.kv_slot[(size_t) il] >= 0 && !out.idx_src[(size_t) il]) {
            bool before = false;   // a reader needs an index source of its slot before it
            for (int j = il - 1; j >= 0 && out.kv_slot[(size_t) j] >= 0; --j) before |= out.idx_src[(size_t) j] != 0;
            if (!before) {
                err = "deepseek41: layer " + std::to_string(il) + " reads a top-k no index source made";
                return false;
            }
        }
    for (size_t k = 0; k < eng_ids.size(); ++k) {
        const int e = eng_ids[k];
        if (e < 0 || e >= out.n_layers || k > 1) { err = "deepseek41: engram.layer_ids"; return false; }
        out.eng_slot[(size_t) e] = (int) k;
    }
    if (out.cand_layer < 0 || out.cand_layer >= out.n_layers || !out.idx_src[(size_t) out.cand_layer]) {
        err = "deepseek41: candidate_source_layer_id is not an index source";
        return false;
    }
    out.n_head_kv.assign(L, 1);
    out.indexer_full.assign(L, 1);
    out.idx_kpool = 4;
    out.qk_nope = out.v_head = out.head_dim;
    out.kda_head_dim = 32;
    if (out.hc != 4 || out.head_dim != 512 || out.n_rot != 64 || out.idx_key != 128 || out.n_head % out.o_groups != 0 ||
        out.n_exp_used > 8 || out.n_expert > 512 || out.n_embd > 5120 || out.n_embd % 512 != 0) {
        err = "deepseek41: unsupported geometry (hc 4, head_dim 512, rope 64, indexer key 128, <= 8 of <= 512 experts, "
              "n_embd <= 5120 are implemented)";
        return false;
    }
    return true;
}

// ================================ the model ================================

Ds41Model::Ds41Model() = default;

Ds41Model::~Ds41Model() {
    if (split_next_) split_next_.reset();   // the tail half first (its service thread, its device)
    cudaSetDevice(dev_);   // every free below belongs to this half's device
    fast_destroy();
    verify_destroy();
    if (!stage_workers_.empty()) {
        // stop the staging pool: without this the workers block in stage_cv_ forever and the
        // process hangs at exit (their std::thread destructors must see joined threads)
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_quit_ = true;
        }
        stage_cv_.notify_all();
        for (auto& w : stage_workers_) w.join();
        stage_workers_.clear();
    }
    if (stream_hop_) {
        cudaStreamDestroy((cudaStream_t) stream_hop_);
        cudaEventDestroy((cudaEvent_t) ev_a_pipe_);
        cudaEventDestroy((cudaEvent_t) ev_h_pipe_);
    }
    for (void* ev : ev_h2d_)
        if (ev) cudaEventDestroy((cudaEvent_t) ev);
    if (hop_side_) cudaFree(hop_side_);
    if (timing_ && t_tokens_ > 0) {
        const double n = (double) t_tokens_;
        std::fprintf(stderr,
                     "glm timing: %lld tokens | dense %.1f ms/tok | expert tail %.1f ms/tok (pool host %.1f) "
                     "| rest %.1f ms/tok | pool hits %llu misses %llu\n",
                     (long long) t_tokens_, t_dense_ / n, t_tail_ / n, t_pool_host_ / n, t_rest_ / n,
                     (unsigned long long) pool_hits_, (unsigned long long) pool_misses_);
    }
    for (void* ev : {tev_a_, tev_b_, tev_c_, tev_d_})
        if (ev) cudaEventDestroy((cudaEvent_t) ev);
    if (d_tok_) cudaFree(d_tok_);
    if (w_arena_) cudaFree(w_arena_);
    if (state_) cudaFree(state_);
    if (sc_) cudaFree(sc_);
    if (d_pos_) cudaFree(d_pos_);
    if (pool_) cudaFree(pool_);
    if (dev_xq_) cudaFree(dev_xq_);
    if (dev_scratch_) cudaFree(dev_scratch_);
    if (dev_hit_out_) cudaFree(dev_hit_out_);
    if (bounce_) cudaFreeHost(bounce_);
    if (plan_host_) cudaFreeHost(plan_host_);
}



void Ds41Model::reset() {
    prefix_snapshots_clear();
    if (!loaded_) return;
    cudaSetDevice(dev_);
    expert_helper_decode_end();
    // The state zeroed on the stream that reads it next, and waited for: the fast path's streams are non-blocking, so
    // nothing orders a legacy-stream memset before them. Windows' HIP runtime submits queued work only when the host
    // waits on it - the next conversation's prompt read the previous one's state, and the memset landed in the middle
    // of it (#133: a conversation taken back from a slot answered the other one's question, then looped).
    if (fast_ != nullptr) {
        cudaMemsetAsync(state_, 0, state_bytes_, fast_->cs);
        if (fast_->md.route_error_d != nullptr) cudaMemsetAsync(fast_->md.route_error_d, 0, sizeof(int), fast_->cs);
        if (cudaStreamSynchronize(fast_->cs) == cudaSuccess && fast_->route_error_h)
            *fast_->route_error_h = 0;   // a failed route belongs to the previous request
    } else {
        cudaMemset(state_, 0, state_bytes_);
        cudaStreamSynchronize(0);
    }
    pos_ = 0;
    dspark_reset();
    if (split_next_) {
        split_next_->reset();
        cudaSetDevice(dev_);
    }
}

bool Ds41Model::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits_out,
                        std::string& err, bool need_argmax) {
    if (!loaded_ || fast_ == nullptr) {
        err = "ds41: model is not loaded";
        return false;
    }
    if (pos_ + (int64_t) tokens.size() > max_ctx_) {
        err = "ds41: the sequence exceeds max_ctx";
        return false;
    }
    return forward_fast(tokens, logits_out, err, need_argmax);
}

int Ds41Model::sample_token(mantic::kernels::SamplerParams& sp, std::string& err) {
    if (fast_ == nullptr) {
        err = "ds41: model is not loaded";
        return -1;
    }
    if (sp.greedy && last_tok_ >= 0) {
        sample_info_[2] = -1.0f;   // (no draw)
        return last_tok_;
    }
    return fast_sample(sp, err);
}

bool Ds41Model::load_pack_env(const std::string& pack_dir, int64_t max_ctx, std::string& err,
                              const std::string& layer_split) {
    const char* split = std::getenv("MANTIC_SPLIT");
    if ((!layer_split.empty() && layer_split != "0") || (split && std::strcmp(split, "0") != 0)) {
        err = "ds41: layer splitting is unsupported on this hardware profile";
        return false;
    }
    return load_pack(pack_dir, max_ctx, err);
}

}  // namespace mantic::core

// ================================ the pack (docs/maya/GLM5-FLASH.md §9) ================================

static bool pack_shard_mmap(const std::string& path, mantic::core::Ds41Model::Shard& s, uint64_t data_start,
                            std::string& err) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "pack: open failed for " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        err = "pack: fstat failed for " + path;
        return false;
    }
    s.size = (uint64_t) st.st_size;
    void* m = mmap(nullptr, s.size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        err = "pack: mmap failed for " + path;
        return false;
    }
    s.base = (uint8_t*) m;
    s.path = path;
    s.data_start = data_start;
    s.fd = fd;   // kept open: the prefetch fadvises its ranges (the mapping itself does not need it)
    // the fast path reads experts with O_DIRECT (no page cache: on a host whose RAM is mostly the pinned
    // expert tier, buffered reads pushed the system into swap); absent where the filesystem refuses it
    s.fd_direct = open(path.c_str(), O_RDONLY | O_DIRECT);
    // MANTIC_MIRROR=<dir>[:<dir>...]: a copy of this shard (same name, same size, the same bytes where sampled) on
    // another SSD - the expert reads then go to both drives, each read worker to one of them (read_slice), so two
    // SSDs add up their speed without a RAID; anything not mirrored is read from here as before
    if (const char* mv = getenv("MANTIC_MIRROR"); mv != nullptr && *mv != 0 && s.fd_direct >= 0) {
        const std::string base_name = path.substr(path.find_last_of('/') + 1);
        std::string dirs = mv;
        for (size_t a = 0; a <= dirs.size() && s.fd_mirror < 0;) {
            const size_t b = std::min(dirs.find(':', a), dirs.size());
            const std::string mp = dirs.substr(a, b - a) + "/" + base_name;
            a = b + 1;
            struct stat ms{};
            if (stat(mp.c_str(), &ms) != 0) continue;
            if ((uint64_t) ms.st_size != s.size) {
                fprintf(stderr, "[mirror] %s: size %llu != %llu, not used\n", mp.c_str(),
                        (unsigned long long) ms.st_size, (unsigned long long) s.size);
                continue;
            }
            const int mf = open(mp.c_str(), O_RDONLY);
            if (mf < 0) continue;
            // the same bytes: head, tail and 32 blocks spread over the file (shard_io::same_content) - a copy that
            // stopped part way or a file only fallocated to the size has the right size and head
            std::string why;
            const bool same = mantic::core::shard_io::same_content(fd, mf, s.size, why);
            close(mf);
            if (!same) {
                fprintf(stderr, "[mirror] %s: not a copy of %s (%s), not used\n", mp.c_str(), path.c_str(), why.c_str());
                continue;
            }
            s.fd_mirror = open(mp.c_str(), O_RDONLY | O_DIRECT);
            if (s.fd_mirror >= 0) fprintf(stderr, "[mirror] %s also read from %s\n", base_name.c_str(), mp.c_str());
        }
    }
    return true;
}

// Windows: while a file has a mapped view, every unbuffered read of it takes NTFS's cache-coherency path - the
// decode's expert reads ran 3x as long (an expert in 24 parallel reads: 5.4 ms with the shards mapped, 1.8 ms
// without; RTX 5090 Laptop, Intel RST RAID 0 of two NVMe drives, Maya-S24).  Once the load is done the fast path
// reads the shards through h_direct only, and token_embd through pack_emb_src_: the table moves to the heap
// (~0.7 GB for GLM-5.3-Flash's Q8_0 rows) and the views go.  Kept when a shard has no unbuffered handle (its reads
// fall back to the view) or with MANTIC_KEEP_MAP=1.
void mantic::core::Ds41Model::pack_release_views() {
}

bool mantic::core::Ds41Model::load_pack(const std::string& pack_dir, int64_t max_ctx, std::string& err, int dev,
                                        int l0, int l1) {
    if (dev != 0 || l0 != 0 || l1 > 0 || std::getenv("MANTIC_SLOW") || std::getenv("MANTIC_MTP") ||
        std::getenv("MANTIC_MTP_GGUF")) {
        err = "ds41: requires the CUDA0 trunk with DSpark; legacy slow, split and NextN modes are unsupported";
        return false;
    }
    dev_ = dev;
    pack_dir_ = pack_dir;
    cudaSetDevice(dev_);
    // 1. the shard names come from native_experts.txt's header; the shards sit NEXT TO the pack
    std::vector<std::string> shard_names;
    std::vector<std::string> shard_paths;
    if (std::ifstream(pack_dir + "/shards.txt").good()) {
        if (!read_shard_manifest(pack_dir + "/shards.txt", shard_names, shard_paths, err)) return false;
    } else {
        if (!pack_shard_names(pack_dir, shard_names, err)) return false;
        for (const auto& name : shard_names) shard_paths.push_back(pack_dir + "/../" + name);
    }
    const std::string dir2 = pack_dir + "/..";   // the shards live beside the pack directory
    mantic::GgufFile gguf(shard_paths[0]);
    if (!Ds41Geometry::from_gguf(gguf, g_, err)) return false;
    max_ctx_ = max_ctx;
    l0_ = l0;
    l1_ = l1 > 0 ? l1 : g_.n_layers;
    if (l0_ < 0 || l1_ > g_.n_layers || l1_ <= l0_) {
        err = "pack: bad layer range [" + std::to_string(l0_) + ", " + std::to_string(l1_) + ")";
        return false;
    }
    // the layer split: this instance carries only ITS layers' rows (token_embd lives on the first
    // half, the head's tensors on the last); every per-layer array stays indexed by the ABSOLUTE
    // layer id, so all offsets and kernels are unchanged
    const auto row_in_range = [&](const std::string& n) {
        if (n.rfind("blk.", 0) == 0) {
            const int il = std::atoi(n.c_str() + 4);
            return il >= l0_ && il < l1_;
        }
        if (n == "token_embd.weight") return l0_ == 0;
        if (n == "output.weight" || n == "output_norm.weight") return l1_ == g_.n_layers;
        return true;
    };

    // 2. mmap the shards AND keep their GGUF directories alive: unsloth's shard 1 carries only
    //    metadata - the tensor directories live in shards 2/3, so lookups must scan them all
    std::vector<std::unique_ptr<mantic::GgufFile>> gfs;
    for (const auto& path : shard_paths) {
        gfs.emplace_back(new mantic::GgufFile(path));
        Shard s;
        if (!pack_shard_mmap(path, s, gfs.back()->data_start(), err)) return false;
        pack_shards_.push_back(s);
    }
    const auto find_tensor = [&](const std::string& name) -> const mantic::TensorInfo* {
        for (const auto& gf : gfs) {
            const mantic::TensorInfo* t = gf->find(name);
            if (t) return t;
        }
        return nullptr;
    };
    const auto find_shard_of = [&](const std::string& name) -> int {
        for (size_t i = 0; i < gfs.size(); ++i)
            if (gfs[i]->find(name)) return (int) i;
        return -1;
    };
    const auto shard_by_name = [&](const std::string& n) -> int {
        for (size_t i = 0; i < shard_names.size(); ++i)
            if (shard_names[i] == n) return (int) i;
        return -1;
    };

    // 3. native_experts.txt: per MoE layer, the expert types and blob offsets
    pack_layers_.assign((size_t) g_.n_layers, NativeLayer{});
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int layer = -1, gu = -1, dty = -1;
            uint64_t off = 0, blob = 0, go = 0, uo = 0, dof = 0;
            ss >> layer >> gu >> dty >> off >> blob >> go >> uo >> dof;
            std::vector<std::string> names;
            std::string w;
            while (ss >> w) names.push_back(w);
            if (layer < 0 || layer >= g_.n_layers) continue;
            NativeLayer nl;
            nl.layer = layer;
            if (!mantic::kernels::cpu::native_fmt(gu, dty, g_.n_embd, g_.n_ff_exp, nl.fmt, err)) return false;
            nl.gate_off = go;
            nl.up_off = uo;
            nl.down_off = dof;
            if (names.empty()) {   // v3: a row without a shard lies in shard 1 (the --gguf file)
                nl.gate_shard = nl.up_shard = nl.down_shard = 0;
            } else if (names.size() == 1) {
                const int si = shard_by_name(names[0]);
                if (si < 0) {
                    err = "pack: unknown shard " + names[0];
                    return false;
                }
                nl.gate_shard = nl.up_shard = nl.down_shard = si;
            } else if (names.size() == 3) {   // v4 straddle row
                nl.gate_shard = names[0].empty() ? 0 : shard_by_name(names[0]);
                nl.up_shard = names[1].empty() ? 0 : shard_by_name(names[1]);
                nl.down_shard = names[2].empty() ? 0 : shard_by_name(names[2]);
                if (nl.gate_shard < 0 || nl.up_shard < 0 || nl.down_shard < 0) {
                    err = "pack: unknown shard name in native_experts row " + std::to_string(layer);
                    return false;
                }
            } else {
                err = "pack: native_experts row " + std::to_string(layer) + " has " +
                      std::to_string(names.size()) + " shard fields";
                return false;
            }
            // fail-closed: every row offset must match the shard directories exactly.  (The
            // v4 packer once computed down_off with the gate role's data_start; the 7616-byte
            // drift dequanted layer 25's experts into NaN - silent at load, fatal at run.)
            const char* role_tn[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            const int role_sh[3] = {nl.gate_shard, nl.up_shard, nl.down_shard};
            const uint64_t role_of[3] = {nl.gate_off, nl.up_off, nl.down_off};
            const int role_ty[3] = {gu, gu, dty};   // gate and up share one type; down is its own
            for (int ri = 0; ri < 3; ++ri) {
                const std::string rn = "blk." + std::to_string(layer) + "." + role_tn[ri];
                const mantic::TensorInfo* ti = gfs[(size_t) role_sh[ri]]->find(rn);
                if (ti == nullptr || (int) ti->type != role_ty[ri] ||
                    (uint64_t) gfs[(size_t) role_sh[ri]]->data_start() + ti->offset != role_of[ri]) {
                    err = "pack: native_experts row " + std::to_string(layer) +
                          " disagrees with the shard directory (" + rn + "; row " +
                          std::to_string(role_of[ri]) + " type " + std::to_string(role_ty[ri]) + " vs " +
                          (ti ? "dir " + std::to_string((uint64_t) gfs[(size_t) role_sh[ri]]->data_start() +
                                                          ti->offset) + " type " + std::to_string((int) ti->type)
                              : "NOT FOUND") + ")";
                    return false;
                }
            }
            pack_layers_[(size_t) layer] = std::move(nl);
        }
    }

    if (const char* path = std::getenv("MANTIC_EXECUTION_PACK"); path && *path) {
        try {
            execution_pack_ = std::make_unique<execution_pack::Reader>(
                path, pack_dir + "/native_experts.txt", MANTIC_CODEBOOK_SHA256);
            std::fprintf(stderr, "MEP: verified native execution pack %s\n", path);
        } catch (const std::exception& e) { err = e.what(); return false; }
    }

    // 4. the dense tensors: dequantize everything into the F32 device arena.  F32 rows come
    //    straight out of dense.bin; every other kind (BF16 rows and the natively-served
    //    quantized rows) is resolved through the GGUF shards and dequantized by ggml's traits.
    struct Row {
        std::string name, kind;
        uint64_t offset = 0, bytes = 0;
    };
    std::vector<Row> rows;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            Row r;
            std::string f;
            if (!(ss >> r.name >> f >> r.kind >> r.offset >> r.bytes)) {
                err = "pack: malformed dense index row: " + line;
                return false;
            }
            if (r.kind != "0" && r.kind != "2" && r.kind != "4" && r.kind != "5") {
                err = "pack: unsupported dense kind '" + r.kind + "' for " + r.name;
                return false;
            }
            row_kind_[r.name] = r.kind;
            rows.push_back(r);
        }
    }
    // dequant-at-load ONLY for the small tensors; everything the device MMVQ serves stays
    // quantized in VRAM (glm5-next's dense side is ~30B params - 129.8 GiB in F32, never fits)
    // token_embd stays QUANTIZED too (Q4_K, 0.36 GB instead of 2.54 GB F32): step() dequantizes
    // the one row it needs per token from the host mapping (pack_emb_*), and the 2.2 GB go to
    // the expert pool instead
    const auto dequant_at_load = [&](const std::string& name) {
        return row_kind_[name] != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight";
    };
    // the fast path keeps the pack's BIG BF16 rows as BF16 on the device (dense.bin stores them BF16,
    // so this is lossless; F32 expansion doubled their bytes and their read time) and does not upload
    // token_embd at all (the embedding row is dequantized on the host from the shard mapping)
    fast_mode_ = true;

    const auto keep16 = [&](const Row& r, const mantic::TensorInfo* t) {
        return fast_mode_ && r.kind == "4" && t->elements() >= 65536;
    };
    const auto skip_upload = [&](const Row& r) { return fast_mode_ && r.name == "token_embd.weight"; };
    uint64_t bytes = 0;
    std::map<std::string, uint64_t> by_kind;   // MANTIC_TIMING: the dense weights' VRAM by kind and storage
    const auto kind_of = [](const std::string& n) -> std::string {
        if (n == "output.weight") return "output head";
        if (n.find("_shexp") != std::string::npos) return "shared experts";
        if (n.find("ffn_gate_inp") != std::string::npos) return "routers";
        if (n.find("attn_k_b") != std::string::npos || n.find("attn_v_b") != std::string::npos) return "mla k_b/v_b";
        if (n.find("attn_q_a") != std::string::npos || n.find("attn_q_b") != std::string::npos ||
            n.find("attn_kv_a") != std::string::npos) return "mla q/kv";
        if (n.find("indexer") != std::string::npos || n.find("idx") != std::string::npos) return "dsa indexer";
        if (n.find("attn_q.") != std::string::npos || n.find("attn_k.") != std::string::npos ||
            n.find("attn_v.") != std::string::npos) return "kda q/k/v";
        if (n.find("attn_output") != std::string::npos) return "attn output";
        if (n.find("ssm_") != std::string::npos) return "kda small";
        if (n.find("hc_") != std::string::npos) return "mhc";
        if (n.find("ffn_") != std::string::npos) return "dense ffn";
        if (n.find("norm") != std::string::npos) return "norms";
        return "other";
    };
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device

        const mantic::TensorInfo* t = find_tensor(r.name);
        if (!t) {
            err = "pack: tensor " + r.name + " is in index.txt but in no shard";
            return false;
        }
        if (skip_upload(r)) continue;
        std::string how;
        const uint64_t b = pack_row_vram(r.name, r.kind, t, fast_mode_, &how);
        bytes += b;
        by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + how] += b;
    }
    if (getenv("MANTIC_TIMING") != nullptr) {
        std::vector<std::pair<uint64_t, std::string>> v;
        for (auto& kv : by_kind) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        std::string s;
        for (auto& e : v) s += " | " + e.second + " " + std::to_string((int) (e.first >> 20)) + " MB";
        std::fprintf(stderr, "glm pack: CUDA%d dense weights %.2f GB:%s\n", dev_, (double) bytes / 1073741824.0, s.c_str());
    }
    { cudaError_t e_ = cudaMalloc(&w_arena_, bytes); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    w_arena_bytes_ = bytes;
    std::ifstream dense(pack_dir + "/dense.bin", std::ios::binary);
    if (!dense) {
        err = "pack: cannot open dense.bin";
        return false;
    }
    uint64_t at = 0;
    std::vector<float> host;
    std::vector<uint8_t> raw;
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device

        const mantic::TensorInfo* t = find_tensor(r.name);
        if (skip_upload(r)) {
            const int si = find_shard_of(r.name);
            const mantic::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: token_embd not found in any shard";
                return false;
            }
            pack_emb_src_ = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            pack_emb_type_ = (int) ti->type;
            continue;
        }
        if (keep16(r, t)) {
            if (r.bytes != (uint64_t) t->elements() * 2) {
                err = "pack: BF16 row " + r.name + " has " + std::to_string(r.bytes) + " bytes";
                return false;
            }
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, raw.data(), (size_t) r.bytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            w16_[r.name] = (const uint16_t*) ((uint8_t*) w_arena_ + at);
            // deepseek4: a projection the GEMVs serve (the compressors', the indexer's q_b) that the GGUF stored as F16
            // comes as a BF16 row (iq_pack.py --compat-bf16) and runs on the BF16 GEMV
            {
                ws_map_[r.name] = mantic::core::WSlot{nullptr, mantic::kernels::fast::kTypeBF16, (const void*) ((uint8_t*) w_arena_ + at),
                                                      (int64_t) t->shape[0], (int64_t) (t->shape.size() > 1 ? t->shape[1] : 1)};
            }
            at += (r.bytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (t->type == 26) {   // I32: deepseek4's hash-routing table, raw
            const int si = find_shard_of(r.name);
            const mantic::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: I32 tensor " + r.name + " not found in any shard";
                return false;
            }
            const size_t nbytes = (size_t) ti->elements() * 4;
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            wi32_[r.name] = (const int*) ((uint8_t*) w_arena_ + at);
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (!dequant_at_load(r.name)) {
            // quantized rows: upload the raw GGUF bytes and serve them by device MMVQ
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const mantic::TensorInfo* ti = gfs[(size_t) si]->find(r.name);
            const size_t nbytes = mantic::kernels::native_mmvq_weight_bytes(ti->type, (int) ti->shape[0], native_rows(ti));
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            ws_map_[r.name] = mantic::core::WSlot{nullptr, (int) ti->type, (const void*) ((uint8_t*) w_arena_ + at),
                                    (int64_t) ti->shape[0], (int64_t) native_rows(ti)};
            if (r.name == "token_embd.weight") {
                pack_emb_src_ = src;
                pack_emb_type_ = (int) ti->type;
            }
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        const uint64_t n_f32 = (uint64_t) t->elements();
        host.resize((size_t) n_f32);
        if (r.kind == "0") {
            // natively served but dequantized at load (the embedding and the 3-D absorbed
            // projections, which the runner indexes by row)
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const mantic::TensorInfo* ti = gfs[(size_t) si]->find(r.name);
            if (!ti) {
                err = "pack: tensor " + r.name + " missing from shard " + std::to_string(si);
                return false;
            }
            if (ti->elements() != t->elements()) {
                err = "pack: element count mismatch for " + r.name + " (dir " +
                      std::to_string(t->elements()) + " vs shard " + std::to_string(ti->elements()) + ")";
                return false;
            }
            if (!pack_dequant_tensor(*ti, pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() +
                                               ti->offset, host, err)) {
                return false;
            }
        } else if (r.kind == "4") {
            // BF16 rows in dense.bin: expand in place (bf16 bits << 16 = f32 bits)
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            const uint16_t* src = (const uint16_t*) raw.data();
            uint32_t* dst = (uint32_t*) host.data();
            for (size_t i = 0; i < (size_t) n_f32; ++i) dst[i] = (uint32_t) src[i] << 16;
        } else if (r.kind == "2") {
            dense.seekg((long long) r.offset);
            dense.read((char*) host.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
        } else if (r.kind == "5") {
            // F16 rows in dense.bin (a GGUF that stores them F16): widened to F32
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense || r.bytes != n_f32 * 2) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            ggml_get_type_traits(GGML_TYPE_F16)->to_float(raw.data(), host.data(), (int64_t) n_f32);
        } else {
            err = "pack: unsupported dense kind '" + r.kind + "' for " + r.name;
            return false;
        }
        { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, host.data(), (size_t) n_f32 * 4,
                            cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
        w_[r.name] = (const float*) ((uint8_t*) w_arena_ + at);
        ws_map_[r.name] = mantic::core::WSlot{(const float*) ((uint8_t*) w_arena_ + at), 0, nullptr, 0, 0};
        at += (n_f32 * 4 + 255u) & ~(uint64_t) 255u;
    }

    lt_ = l1_;

    // 5. the router bias, host-side: the prefetch ranks the next-best experts per layer, and the
    //    ranking needs sigmoid(logits) + this per-layer bias (device-side it stays as it was)
    host_probs_b_.assign((size_t) g_.n_layers * g_.n_expert, 0.0f);
    for (int il = l0_; il < l1_; ++il) {
        const auto it = w_.find("blk." + std::to_string(il) + ".exp_probs_b.bias");
        if (it != w_.end())
            cudaMemcpy(host_probs_b_.data() + (size_t) il * g_.n_expert, it->second,
                       (size_t) g_.n_expert * sizeof(float), cudaMemcpyDeviceToHost);
    }

    // 6. the state and scratch arenas (identical to load()), then the CPU MoE buffers
    const int64_t hc_dim = (int64_t) g_.hc * g_.n_embd;
    const int64_t max_pools = max_ctx / g_.idx_kpool;
    int64_t floats = 2 * hc_dim;
    // the fast path keeps the DSA latent cache in FP16 (half the bytes: at 128k context ~0.8 GB more for experts on
    // each card, and the prompt attention reads half as much); the reference path (MANTIC_SLOW) keeps F32
    lat_q8_ = fast_mode_ && g_.kv_lora % 32 == 0 && getenv("MANTIC_KV_INT8") != nullptr &&
              std::atoi(getenv("MANTIC_KV_INT8")) != 0;
    // (INT8: lat8_rec_bytes per position, a multiple of 16 bytes at kv_lora 512)
    const int64_t lat_floats = lat_q8_      ? (int64_t) mantic::kernels::fast::lat8_rec_bytes(g_.kv_lora) / 4 * max_ctx
                               : fast_mode_ ? (int64_t) g_.kv_lora * max_ctx / 2
                                            : (int64_t) g_.kv_lora * max_ctx;
    if (lat_q8_) std::fprintf(stderr, "glm pack: CUDA%d latent cache INT8 (%d bytes a position and layer)\n", dev_,
                              mantic::kernels::fast::lat8_rec_bytes(g_.kv_lora));
    // (one entry past the trunk: the NextN block's DSA caches, when this half carries it)
    kda_S_.assign((size_t) g_.n_layers + 1, 0);
    kda_conv_.assign((size_t) g_.n_layers + 1, 0);
    dsa_lat_.assign((size_t) g_.n_layers + 1, 0);
    dsa_ik_.assign((size_t) g_.n_layers + 1, 0);
    dsa_ig_.assign((size_t) g_.n_layers + 1, 0);
    dsa_pool_.assign((size_t) g_.n_layers + 1, 0);
    // the indexer key / gate caches: a ring on the fast path (the prompt path's largest sub-batch + 64 positions; see
    // ik_ring_), the whole context on the reference path (whose kernels index them by position)
    ik_ring_ = fast_mode_ ? (int) std::min<int64_t>(max_ctx, 8192 + 64) : (int) max_ctx;

    for (int il = 0; il < g_.n_layers; ++il) {
        if (il < l0_ || il >= l1_) continue;   // the other half's caches stay on the other device
        { continue; } // their caches: dsv4_alloc / qwen35_alloc
        if (g_.is_recr(il)) {
            kda_S_[(size_t) il] = floats;
            floats += (int64_t) g_.d_inner() * g_.kda_head_dim;
            kda_conv_[(size_t) il] = floats;
            floats += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            dsa_lat_[(size_t) il] = floats;
            floats += lat_floats;
            dsa_ik_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * ik_ring_;
            dsa_ig_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * ik_ring_;
            dsa_pool_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * max_pools;
        }
    }
    state_bytes_ = (uint64_t) floats * sizeof(float);
    { cudaError_t e_ = cudaMalloc(&state_, state_bytes_); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }

    const int64_t ff_max = std::max<long long>({g_.n_ff_dense, (int64_t) g_.n_ff_exp * g_.n_shared});
    int64_t s = 0;
    auto take = [&](int64_t n) {
        const int64_t at2 = s;
        s += n;
        return at2;
    };
    sc_mixed = take(g_.n_embd);
    sc_emb = take(g_.n_embd);
    sc_x = take(g_.n_embd);
    sc_pre = take(g_.hc);
    sc_post = take(g_.hc);
    sc_comb = take((int64_t) g_.hc * g_.hc);
    sc_inv = take(1);
    sc_proj = take(g_.d_inner());
    sc_conv[0] = take(g_.d_inner());
    sc_conv[1] = take(g_.d_inner());
    sc_conv[2] = take(g_.d_inner());
    sc_g = take(g_.d_inner());
    sc_g1 = take(g_.d_inner());
    sc_beta = take(g_.n_head);
    sc_tmp = take(std::max<long long>({g_.kda_head_dim, g_.q_lora, g_.idx_key, (int64_t) g_.n_expert}));
    sc_scan = take(g_.d_inner());
    sc_g2 = take(g_.d_inner());
    sc_gated = take(g_.d_inner());
    sc_qr = take(g_.q_lora);
    sc_kv = take(g_.kv_lora);
    sc_q = take((int64_t) g_.n_head * g_.qk_nope);
    sc_qabs = take((int64_t) g_.kv_lora * g_.n_head);
    sc_iq = take((int64_t) g_.idx_heads * g_.idx_key);
    sc_iw = take(g_.idx_heads);
    sc_score = take(max_pools);
    sc_cells = take(g_.n_sel_max());
    sc_attn = take((int64_t) g_.v_head * g_.n_head);
    sc_gate = take(ff_max);
    sc_up = take(ff_max);
    sc_h = take(ff_max);
    sc_dn = take(g_.n_embd);
    sc_moe = take(g_.n_embd);
    sc_sh = take(g_.n_embd);
    sc_ffn = take(g_.n_embd);
    sc_mixer = take(g_.n_embd);
    sc_head = take(g_.n_embd);
    sc_logits = take(g_.n_vocab);
    sc_ids = take(g_.n_exp_used);
    sc_rw = take(g_.n_exp_used);
    sc_bytes_ = (uint64_t) s * sizeof(float);
    { cudaError_t e_ = cudaMalloc(&sc_, sc_bytes_); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    { cudaError_t e_ = cudaMalloc(&d_pos_, sizeof(int)); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }

    // MANTIC_TIMING=1: the phase events (step() records them; ~10 us/token)
    if (getenv("MANTIC_TIMING")) {
        cudaEvent_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
        if (cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess &&
            cudaEventCreate(&c) == cudaSuccess && cudaEventCreate(&d) == cudaSuccess) {
            tev_a_ = a; tev_b_ = b; tev_c_ = c; tev_d_ = d;
            timing_ = true;
        }
    }

    // 6. the device expert pool (M2b): uniform slots sized for the largest per-layer blob, filled
    //    on miss straight from the mmap'd shards, LRU residency.  The grouped kernels read a
    //    host-mapped plan (UVA), so a token needs no plan copies.  MANTIC_CPU_EXPERTS forces
    //    the CPU native path (fallback + A/B).
    // the sampler's output buffer lives on THIS half's device (sample_token switches devices for it)
    if (cudaMalloc(&d_tok_, sizeof(int)) != cudaSuccess) {
        err = "pack: sampler buffer";
        return false;
    }

    host_x_.resize((size_t) g_.n_embd);
    host_moe_.resize((size_t) g_.n_embd);
    host_ff_.resize((size_t) g_.n_ff_exp);
    host_dn_.resize((size_t) g_.n_embd);
    host_act_.resize(mantic::kernels::cpu::kNativeActBytes);
    host_hq_.resize(mantic::kernels::cpu::kNativeHBytes);
    pack_ = true;
    loaded_ = true;
    if (fast_mode_) pack_release_views();   // before fast_setup: its RAM tier sees the embedding's heap copy
    // the weights' uploads above went through the legacy stream, which the fast path's non-blocking streams do not
    // wait for (a pageable copy can return before its last DMA lands): done before anything reads them
    cudaStreamSynchronize(0);
    if (fast_mode_ && !fast_setup(err)) return false;
    reset();
    return true;
}
