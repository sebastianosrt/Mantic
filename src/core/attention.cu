// src/core/attention.cu - the deepseek41 (DeepSeek V4.1 Flash) pieces of the fast decode path (Ds41Model
// members).  A V4.1 layer is a deepseek4 layer (dsv4_fast_path.cu) with these differences (Abyss-tools/worklog/
// 2026-10-18_deepseek41-spec.md):
//   * the compressed rows live in 4 KV slots, written by the KV-source layers (2, 8, 14, 20: rows of 2 tokens pooled
//     by a per-channel gate, or 1 token) with their index keys; the other compressed layers read their slot;
//   * the index sources (the KV sources and 24, 28, 32, 36) compute the top-k, the layers after them reuse it; above
//     the candidate-source layer the scores are masked to its candidate blocks;
//   * no per-head q norm, no hash routing, an F32 router, rms eps 1e-20;
//   * Engram (layers 1 and 14): rows of two n-gram-hashed tables, read from the GGUF per token, projected and gated
//     into the 4 streams before the layer's hyper-connection read;
//   * the hyper-connections collapse with the previous sublayer's pre (fast_path.cu fast_layers), and the head
//     with the last FFN's.
#include "device_map.hpp"
#include "fast_state.hpp"
#include "engram_constants.hpp"
#include "mantic/model.hpp"
#include "mantic/knobs.hpp"
#include "kernels/cuda/attention.hpp"
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/fast.hpp"
#include "prefill/join_cut.hpp"

#include "ggml.h"
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <thread>
#include <mutex>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace mantic::core {

using namespace engram_detail;

namespace gf = mantic::kernels::fast;
namespace ds = mantic::kernels::dsv4;
namespace d41 = mantic::kernels::dsv41;

namespace {
ds::Rope layer_rope(const Ds41Geometry& g, bool comp) {
    if (!comp) return ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    return ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx, g.yarn_beta_fast,
                         g.yarn_beta_slow);
}
size_t al(size_t b) { return (b + 255u) & ~(size_t) 255u; }

}  // namespace

bool Ds41Model::dsv41_bind(std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    std::string missing;
    for (int il = l0_; il < l1_; ++il) {
        auto& Ly = F->L[(size_t) il];
        const std::string P = "blk." + std::to_string(il) + ".";
        const auto f32 = [&](const char* n) -> const float* {
            auto it = w_.find(P + n);
            if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
            return it->second;
        };
        // a quantized slot, or a BF16 tensor the packer converted (served by the BF16 GEMV)
        const auto q = [&](const char* n, int64_t n_in, int64_t n_out) -> WSlot {
            auto it = ws_map_.find(P + n);
            if (it != ws_map_.end() && it->second.type != 0 && gf::mv_supported(it->second.type)) return it->second;
            const auto b = w16_.find(P + n);
            if (b != w16_.end()) return WSlot{nullptr, gf::kTypeBF16, b->second, n_in, n_out};
            missing += P + n + " (quant / bf16) ";
            return WSlot{};
        };
        const auto has = [&](const char* n) {
            return ws_map_.count(P + n) != 0 || w16_.count(P + n) != 0 || w_.count(P + n) != 0;
        };
        // the roles come from the GGUF's lists (ds4) or ds4's fixed ones (llama.cpp's converter): the tensors must agree
        if (has("attn_compressor_kv.weight") != (g.kv_src[(size_t) il] != 0) ||
            has("indexer.attn_q_b.weight") != (g.idx_src[(size_t) il] != 0)) {
            err = "deepseek41: layer " + std::to_string(il) + "'s compressor / indexer tensors disagree with its role "
                  "(KV source " + std::to_string((int) g.kv_src[(size_t) il]) + ", index source " +
                  std::to_string((int) g.idx_src[(size_t) il]) + ")";
            return false;
        }
        Ly.ratio = g.ratio(il);
        Ly.slot = g.kv_slot[(size_t) il];
        Ly.kv_src = g.kv_src[(size_t) il] != 0;
        Ly.idx_src = g.idx_src[(size_t) il] != 0;
        Ly.eng = g.eng_slot[(size_t) il];
        Ly.q_a = q("attn_q_a.weight", g.n_embd, g.q_lora);
        Ly.q_b = q("attn_q_b.weight", g.q_lora, (int64_t) g.n_head * g.head_dim);
        Ly.kv = q("attn_kv.weight", g.n_embd, g.head_dim);
        Ly.out_a = q("attn_output_a.weight", (int64_t) g.n_head / g.o_groups * g.head_dim, (int64_t) g.o_groups * g.o_lora);
        Ly.out_b = q("attn_output_b.weight", (int64_t) g.o_groups * g.o_lora, g.n_embd);
        Ly.q_a_norm = f32("attn_q_a_norm.weight");
        Ly.kv_a_norm = f32("attn_kv_a_norm.weight");
        Ly.sinks = f32("attn_sinks.weight");
        if (Ly.kv_src) {
            Ly.comp_kv = q("attn_compressor_kv.weight", g.n_embd, g.head_dim);
            if (Ly.ratio == 2) Ly.comp_gate = q("attn_compressor_gate.weight", g.n_embd, g.head_dim);
            Ly.comp_norm = f32("attn_compressor_norm.weight");
            Ly.idx_k_w = q("indexer.attn_k.weight", g.head_dim, g.idx_key);
            Ly.idx_k_norm = f32("indexer.k_norm.weight");
            if (Ly.idx_k_w.type != gf::kTypeBF16) missing += P + "indexer.attn_k.weight (must be BF16) ";
        }
        if (Ly.idx_src) {
            Ly.idx_q_b_q = q("indexer.attn_q_b.weight", g.q_lora, (int64_t) g.idx_heads * g.idx_key);
            Ly.idx_proj_f = f32("indexer.proj.weight");
        }
        if (Ly.eng >= 0) {   // (ds4's names, then llama.cpp's)
            const bool l = !has("engram_kv.weight");
            Ly.eng_kv = q(l ? "engram_wkv.weight" : "engram_kv.weight", kEngCols * kEngDim, 5 * (int64_t) g.n_embd);
            if (!l && has("engram_gate.weight")) {
                // llama.cpp PR 30817 (unsloth): the q and k norm weights folded into one gate (q * k); the key's
                // weight is then ones (dsv41_alloc)
                Ly.eng_qn = f32("engram_gate.weight");
                Ly.eng_kn = nullptr;
            } else {
                Ly.eng_qn = f32(l ? "engram_q.weight" : "engram_q_norm.weight");
                Ly.eng_kn = f32(l ? "engram_k.weight" : "engram_k_norm.weight");
            }
        }
    }
    if (!missing.empty()) {
        err = "deepseek41: unresolved weights: " + missing.substr(0, 800);
        return false;
    }
    if (n_parts_ > 1 || l0_ != 0 || l1_ != g.n_layers) {
        err = "deepseek41: layer splits are not implemented";
        return false;
    }
    return dsv41_engram_setup(err);
}

bool Ds41Model::dsv41_alloc(std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const size_t D = (size_t) g.head_dim, K = (size_t) g.idx_key, ctx = (size_t) std::max<int64_t>(max_ctx_, 1);
    ds_ring_ = g.n_swa + kSpecSlack;
    // THE RESIDENT SEQUENCES (cache.cu): kSeqs of them where a sequence's state is all here - one device, the whole
    // trunk, no recurrent layer (those keep their states in state_, which is not per sequence).  Each has its own
    // window rings and pending pairs, and a home of max_ctx positions in the slot rows' addresses.  Addresses only:
    // the rows' memory is mapped under what a conversation holds (elastic_sync).  With pool_dynamic_ it comes out
    // of the expert pool's tail - nothing is taken here for conversations that do not exist, and the pool is sized
    // without them.  Else it is reserved here, for the positions of context_pool, before the pool is sized.
    int n_rec = 0;
    for (int il = 0; il < g.n_layers; ++il) n_rec += g.is_recr(il) ? 1 : 0;
    n_seqs_ = n_rec == 0 && n_parts_ == 1 && l0_ == 0 && l1_ == g.n_layers ? kSeqs : 1;
    // The positions they may hold together.  Dynamic: every home for now - tail_budget settles it once the pool
    // exists.  Reserved: context_pool's, one conversation's at least and never more than the homes.
    const int64_t homes = (int64_t) n_seqs_ * (int64_t) ctx;
    const int64_t pool_pos =
        pool_dynamic_ ? homes : std::min(homes, std::max<int64_t>((int64_t) ctx, n_seqs_ > 1 ? pool_ctx_ : 0));
    arena_ = SeqArena(pool_pos, n_seqs_, (int64_t) ctx, kv_dynamic_);
    // One sequence's own state now - and the others' when they are first needed (seq_prepare).  With a reserved
    // pool larger than one conversation all of it is taken now: the VRAM is planned once, at the load.
    const int eager = !pool_dynamic_ && n_seqs_ > 1 && pool_ctx_ > (int64_t) ctx ? n_seqs_ : 1;
    // the slots' rows: positions / ratio (ds4.c: ctx/2+1 for the ratio-2 slots, ctx+1 for the ratio-1 one)
    int slot_ratio[4] = {0, 0, 0, 0};
    for (int il = 0; il < g.n_layers; ++il)
        if (g.kv_src[(size_t) il]) {
            const int s = g.kv_slot[(size_t) il];
            if (s < 0 || s > 3) { err = "deepseek41: more than 4 KV sources"; return false; }
            if (SeqArena::kAlign % g.ratio(il) != 0) { err = "deepseek41: a KV slot's ratio does not divide the arena's alignment"; return false; }
            slot_ratio[s] = g.ratio(il);
        }
    {
        std::vector<ElasticArray> arrays;
        for (int s = 0; s < 4; ++s) {   // (array 2 s: slot s's rows, 2 s + 1: its index keys; a slot the model lacks: none)
            arrays.push_back({slot_ratio[s] ? D * 2 : 0, std::max(1, slot_ratio[s])});
            arrays.push_back({slot_ratio[s] ? K * 2 : 0, std::max(1, slot_ratio[s])});
        }
        vmap_ = std::make_unique<DeviceMap>();
        if (!vmap_->init(dev_, kElasticGranule, err)) {
            err = "deepseek41: " + err;
            return false;
        }
        rows_ = ElasticRows(kElasticGranule, std::move(arrays), n_seqs_, arena_.home());
    }
    // (reserved: the granules of every row those positions can need, however the sequences share them - the
    //  stock the extents map from, cache.cu)
    size_t reserved = 0;
    if (!pool_dynamic_) {
        reserved = rows_.bound(arena_.pool());
        size_t free0 = 0, free1 = 0, total = 0;
        cudaMemGetInfo(&free0, &total);
        std::string why;
        if (!vmap_->create(reserved, why)) {
            err = "deepseek41: the attention caches (" + std::to_string(reserved * kElasticGranule >> 20) + " MB for " +
                  std::to_string(arena_.pool()) + " tokens) did not allocate: " + why;
            return false;
        }
        // (the expert pool is sized from the free memory the driver reports: what it does not count of granules
        //  that are created and not yet mapped is taken off there - fast_setup)
        cudaMemGetInfo(&free1, &total);
        const size_t want = reserved * kElasticGranule, seen = free0 > free1 ? free0 - free1 : 0;
        pool_reserve_unseen_ = want > seen ? want - seen : 0;
    }
    size_t slot_rows[4] = {0, 0, 0, 0}, row_addr = 0;
    for (int s = 0; s < 4; ++s) {
        if (!slot_ratio[s]) continue;
        slot_rows[s] = rows_.rows(2 * s);
        for (const int a : {2 * s, 2 * s + 1}) {
            row_range_[a] = vmap_->reserve(rows_.bytes(a), err);
            if (row_range_[a] < 0) {
                err = "deepseek41: " + err;
                return false;
            }
            row_addr += rows_.bytes(a);
        }
    }
    const size_t B = ctx / (size_t) g.cand_bs + 2;
    size_t bytes = 0;
    bytes += (size_t) eager * g.n_layers * al((size_t) ds_ring_ * D * 2);
    for (int s = 0; s < 4; ++s)
        if (slot_rows[s]) bytes += (size_t) eager * al(FastState::kV41PendRing * 2 * D * 4);
    const size_t HD = (size_t) g.n_head * D, OL = (size_t) g.o_groups * g.o_lora;
    bytes += 2 * al(D * 4) + al(HD * 4) + al(HD / 32 * 36) + al(OL * 4) + al(OL / 32 * 36) + al((size_t) g.idx_top_k * 4);
    bytes += 2 * al(4 * 4) + al((ctx + 1) * 4) + al(B * 4) + al((size_t) g.cand_blocks * 4) + al(B);
    bytes += al((size_t) g.cand_blocks * 4) + al((size_t) g.cand_blocks * g.cand_bs * 4);   // (v41_bsorted, v41_cscore)
    bytes += al(ds::indexer_refined_work_bytes(FastState::kV41RefineCap));                  // (v41_refine)
    bytes += al((size_t) 2 * kEngCols * kEngDim * 4) + al((size_t) 5 * g.n_embd * 4) + al((size_t) 2 * kEngCols * kEngDim / 32 * 36) +
             al((size_t) kV41Blk * kEngCols * kEngDim * 4) + al((size_t) g.hc * g.n_embd * 4);
    if (cudaMalloc(&dsv41_state_, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "deepseek41: the sequences' own state (" + std::to_string(bytes >> 20) + " MB) did not allocate";
        return false;
    }
    cudaMemset(dsv41_state_, 0, bytes);
    uint8_t* at = (uint8_t*) dsv41_state_;
    const auto take = [&](size_t b) {
        uint8_t* p = at;
        at += al(b);
        return p;
    };
    for (int q = 0; q < eager; ++q) {
        F->seq_raw[q].resize((size_t) g.n_layers);
        for (int il = 0; il < g.n_layers; ++il) F->seq_raw[q][(size_t) il] = (uint16_t*) take((size_t) ds_ring_ * D * 2);
        seqs_[(size_t) q].ready = true;
    }
    for (int s = 0; s < 4; ++s)
        if (slot_rows[s]) {
            F->v41_comp_arena[s] = (uint16_t*) vmap_->base(row_range_[2 * s]);
            F->v41_idx_arena[s] = (uint16_t*) vmap_->base(row_range_[2 * s + 1]);
            F->v41_slot_ratio[s] = slot_ratio[s];
            F->v41_slot_rows[s] = slot_rows[s];
            for (int q = 0; q < eager; ++q) F->seq_pend[q][s] = (float*) take(FastState::kV41PendRing * 2 * D * 4);
        }
    F->seq_D = D;
    F->seq_K = K;
    seq_cur_ = 0;
    seq_point();   // (sequence 0 is bound: its rings, and the slots' arenas at its extent's base)
    F->ds_ckv[0] = (float*) take(D * 4);
    F->ds_csc[0] = (float*) take(D * 4);
    F->ds_o = (float*) take(HD * 4);
    F->ds_oq = take(HD / 32 * 36);
    F->ds_oa = (float*) take(OL * 4);
    F->ds_oaq = take(OL / 32 * 36);
    F->ds_sel = (int*) take((size_t) g.idx_top_k * 4);
    F->v41_pre[0] = (float*) take(4 * 4);
    F->v41_pre[1] = (float*) take(4 * 4);
    F->v41_score = (float*) take((ctx + 1) * 4);
    F->v41_bscore = (float*) take(B * 4);
    F->v41_bsel = (int*) take((size_t) g.cand_blocks * 4);
    F->v41_keep = (unsigned char*) take(B);
    F->v41_bsorted = (int*) take((size_t) g.cand_blocks * 4);
    F->v41_cscore = (float*) take((size_t) g.cand_blocks * g.cand_bs * 4);
    F->v41_refine = take(ds::indexer_refined_work_bytes(FastState::kV41RefineCap));   // (zeroed with the arena)
    // MANTIC_DS41_DECODE_INDEX_CHECK=1 (validation): every selection MANTIC_DS41_DECODE_INDEX makes is made again by
    // the scalar path, on the stream, and compared (the counts are printed when the engine closes)
    if (const char* v = getenv("MANTIC_DS41_DECODE_INDEX_CHECK"); v != nullptr && std::atoi(v) == 1) {
        const size_t cb = al((ctx + 1) * 4) + al(B * 4) + 2 * al((size_t) g.cand_blocks * 4) + al(B) +
                          al((size_t) g.idx_top_k * 4) + al(2 * sizeof(unsigned long long));
        void* chk = nullptr;
        if (cudaMalloc(&chk, cb) != cudaSuccess) {
            cudaGetLastError();
            err = "deepseek41: the index check's buffers did not allocate";
            return false;
        }
        cudaMemset(chk, 0, cb);
        uint8_t* c = (uint8_t*) chk;
        const auto part = [&](size_t b) {
            uint8_t* q = c;
            c += al(b);
            return q;
        };
        F->v41_chk_score = (float*) part((ctx + 1) * 4);
        F->v41_chk_bscore = (float*) part(B * 4);
        F->v41_chk_bsel = (int*) part((size_t) g.cand_blocks * 4);
        F->v41_chk_bsorted = (int*) part((size_t) g.cand_blocks * 4);
        F->v41_chk_keep = (unsigned char*) part(B);
        F->v41_chk_sel = (int*) part((size_t) g.idx_top_k * 4);
        F->v41_chk_bad = (unsigned long long*) part(2 * sizeof(unsigned long long));
    }
    F->v41_eng = (float*) take((size_t) 2 * kEngCols * kEngDim * 4);
    F->v41_eng_kv = (float*) take((size_t) 5 * g.n_embd * 4);
    F->v41_eng_q = take((size_t) 2 * kEngCols * kEngDim / 32 * 36);
    F->v41_pblk = (float*) take((size_t) kV41Blk * kEngCols * kEngDim * 4);
    {   // a folded Engram gate's key weight (dsv41_bind): ones
        float* ones = (float*) take((size_t) g.hc * g.n_embd * 4);
        const std::vector<float> h((size_t) g.hc * g.n_embd, 1.0f);
        cudaMemcpy(ones, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        for (int il = l0_; il < l1_; ++il)
            if (F->L[(size_t) il].eng >= 0 && F->L[(size_t) il].eng_kn == nullptr) F->L[(size_t) il].eng_kn = ones;
    }

    if (cudaMallocHost(&F->v41_pblk_h, (size_t) kV41Blk * kEngCols * kEngDim * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "deepseek41: the prompt path's Engram staging buffer did not allocate";
        return false;
    }
    if (cudaMallocHost(&F->v41_eng_h, (size_t) 2 * kEngCols * kEngDim * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "deepseek41: the Engram staging buffer did not allocate";
        return false;
    }
    if (cudaMallocHost(&F->v41_eng_flag, 2 * sizeof(unsigned int)) != cudaSuccess) {
        cudaGetLastError();
        F->v41_eng_flag = nullptr;   // (the rows are then read before layer 0, as before)
    } else {
        F->v41_eng_flag[0] = F->v41_eng_flag[1] = 0u;
    }
    dsv41_prefix_setup();
    const size_t per_token =
        (size_t) ((slot_ratio[0] ? (D + K) * 2 / slot_ratio[0] : 0) + (slot_ratio[1] ? (D + K) * 2 / slot_ratio[1] : 0) +
                  (slot_ratio[2] ? (D + K) * 2 / slot_ratio[2] : 0) + (slot_ratio[3] ? (D + K) * 2 / slot_ratio[3] : 0));
    if (pool_dynamic_)
        std::fprintf(stderr, "deepseek41: CUDA%d attention caches: addresses for %d conversation%s of up to %lld tokens "
                             "(%.2f GB, KV slots of ratio %d/%d/%d/%d), backed by the expert pool's tail as they grow "
                             "(dynamic_pool), %zu bytes a token in granules of %zu MB; %.2f GB of state now (a second "
                             "sequence's own state is allocated when a conversation first needs it)\n",
                     dev_, n_seqs_, n_seqs_ > 1 ? "s" : "", (long long) ctx, (double) row_addr / 1073741824.0,
                     slot_ratio[0], slot_ratio[1], slot_ratio[2], slot_ratio[3], per_token, kElasticGranule >> 20,
                     (double) bytes / 1073741824.0);
    else
        std::fprintf(stderr, "deepseek41: CUDA%d attention caches %.2f GB reserved for %lld tokens (context_pool; KV "
                             "slots of ratio %d/%d/%d/%d): %d conversation%s share them, one up to %lld; %.2f GB of "
                             "state (%s)\n",
                     dev_, (double) (reserved * kElasticGranule) / 1073741824.0, (long long) arena_.pool(),
                     slot_ratio[0], slot_ratio[1], slot_ratio[2], slot_ratio[3], n_seqs_, n_seqs_ > 1 ? "s" : "",
                     (long long) ctx, (double) bytes / 1073741824.0,
                     eager > 1 ? "every sequence's own state is allocated"
                               : "a second sequence's own state is allocated when a conversation first needs it");
    cudaStreamSynchronize(0);   // (the zeroing and upload above: on the legacy stream, done before any kernel reads)
    return true;
}

bool Ds41Model::fast_dsv41_attn(int il, int64_t p64, std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int p = (int) p64;
    const int D = g.head_dim, r = Ly.ratio;
    const ds::Rope rope = layer_rope(g, r != 0), crope = layer_rope(g, true);

    // 1. the projections of x: q_a, kv, the compressor (KV sources), the indexer's weights (index sources)
    gf::MvJob j[gf::kMaxMvJobs];
    int nj = 0;
    j[nj++] = {Ly.q_a.q, F->xq, F->x, F->qr_raw, nullptr, 1.0f, Ly.q_a.type, g.n_embd, g.q_lora};
    j[nj++] = {Ly.kv.q, F->xq, F->x, F->kv_raw, nullptr, 1.0f, Ly.kv.type, g.n_embd, D};
    if (Ly.kv_src) {
        j[nj++] = {Ly.comp_kv.q, F->xq, F->x, F->ds_ckv[0], nullptr, 1.0f, Ly.comp_kv.type, g.n_embd, D};
        if (r == 2) j[nj++] = {Ly.comp_gate.q, F->xq, F->x, F->ds_csc[0], nullptr, 1.0f, Ly.comp_gate.type, g.n_embd, D};
    }
    if (Ly.idx_src)
        j[nj++] = {Ly.idx_proj_f, nullptr, F->x, F->iw, nullptr, 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads)),
                   gf::kTypeF32, g.n_embd, g.idx_heads};
    if (!gf::mv(j, nj, s)) { err = "deepseek41: attention projections"; return false; }
    if (F->prof_on) F->mark("ds_proj_mv");

    // 2. qr's norm, kv's norm + RoPE into the window ring (deepseek4's prep, no compressor), then the KV source's row
    ds::PrepArgs a;
    a.qr_raw = F->qr_raw;
    a.q_a_norm = Ly.q_a_norm;
    a.qr = F->qr;
    a.qr_q = F->qr_q;
    a.q_lora = g.q_lora;
    a.kv_raw = F->kv_raw;
    a.kv_norm = Ly.kv_a_norm;
    a.raw = Ly.raw;
    a.ring = ds_ring_;
    a.head_dim = D;
    a.n_rot = g.n_rot;
    a.rope = rope;
    a.comp_rope = crope;
    a.p = p;
    a.eps = g.norm_eps;
    ds::prep(a, s);
    if (Ly.kv_src) {
        d41::PublishArgs pa;
        pa.v = F->ds_ckv[0];
        pa.g = r == 2 ? F->ds_csc[0] : nullptr;
        pa.pend = F->v41_pend[Ly.slot] + (size_t) ((p / 2) % FastState::kV41PendRing) * 2 * D;   // (the pair's entry)
        pa.norm = Ly.comp_norm;
        pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
        pa.idx_k_norm = Ly.idx_k_norm;
        pa.comp_cache = Ly.comp_cache;
        pa.idx_cache = Ly.idx_cache;
        pa.ratio = r;
        pa.p = p;
        pa.D = D;
        pa.idx_dim = g.idx_key;
        pa.n_rot = g.n_rot;
        pa.rope = crope;
        pa.eps = g.norm_eps;
        d41::publish(pa, s);
    }
    if (F->prof_on) F->mark("ds_prep");

    // 3. q_b (and the indexer's q) from the normed q_a, RoPE (no per-head norm)
    gf::MvJob j2[2];
    int nj2 = 0;
    j2[nj2++] = {Ly.q_b.q, F->qr_q, F->qr, F->q, nullptr, 1.0f, Ly.q_b.type, g.q_lora, g.n_head * D};
    if (Ly.idx_src)
        j2[nj2++] = {Ly.idx_q_b_q.q, F->qr_q, F->qr, F->iq, nullptr, 1.0f, Ly.idx_q_b_q.type, g.q_lora,
                     g.idx_heads * g.idx_key};
    if (!gf::mv(j2, nj2, s)) { err = "deepseek41: q_b"; return false; }
    d41::q_rope(F->q, g.n_head, D, g.n_rot, rope, Ly.idx_src ? F->iq : nullptr, g.idx_heads, g.idx_key, crope, p, s);
    if (F->prof_on) F->mark("ds_q");

    // 4. the keys: the window, and the slot's visible rows (all of them up to top_k; beyond, the top-k - this layer's
    // own when it is an index source, the last index source's otherwise: ds_sel is only written by index sources)
    const int n_raw = std::min(p + 1, g.n_swa);
    int* const sel_buf = pf_sel_ != nullptr ? pf_sel_ : F->ds_sel;   // (the prompt path: the row's own)
    unsigned char* const keep_buf = pf_keep_ != nullptr ? pf_keep_ : F->v41_keep;
    const bool keep_packed = pf_keep_ != nullptr && pf_keep_packed_;
    int n_comp = 0;
    const int* sel = nullptr;
    if (r != 0) {
        const int n_vis = (p + 1) / r;
        if (n_vis > g.idx_top_k) {
            if (Ly.idx_src) {
                // MANTIC_DS41_DECODE_COMPACT=1: above the candidate layer, score only the candidate blocks' rows
                // (the verify window's compact scoring with one column) instead of every visible row and a mask
                // after it.  The same kernel body a row and -inf outside the blocks either way, so the scores and
                // the selection are bit-identical (tests/ds41_window_test.cu, T = 1, compact); the cost stops
                // growing with the context: 16,384 rows a layer against n_vis.  The token path only: its layers
                // run in order for one position, so v41_bsel is this position's (the candidate layer wrote it);
                // the prompt path's rows keep their own masks (pf_keep_) and the mask kernel.
                static const bool decode_compact = [] {
                    const char* v = getenv("MANTIC_DS41_DECODE_COMPACT");
                    return v != nullptr && std::atoi(v) == 1;
                }();
                const bool cand = n_vis > g.cand_blocks * g.cand_bs;
                // (the window kernel's grid is 2,048 blocks of 8 rows, and 32 heads keep indexer_scores scalar)
                // (and the candidate layer is this part's: a split model's other part holds its own v41_bsel)
                const bool compact_ok = decode_compact && cand && pf_keep_ == nullptr && g.cand_blocks == 2048 &&
                                        g.cand_bs == 8 && g.idx_heads == 32 && g.cand_layer >= l0_ &&
                                        g.cand_layer < l1_;
                // MANTIC_DS41_DECODE_INDEX (bit 0, with DECODE_COMPACT): above the candidate layer the top-k too
                // reads the candidate blocks' rows alone - their scores in a compact array (the blocks ascending,
                // so the ties break by the lower row as over the whole row), where the path above cleared every
                // visible row and the select scanned them all (four passes of one block: the part of a compact
                // layer that still grew with the context).  The same rows in the same order, bit for bit
                // (tests/ds41_decode_index_test.cu); v41_score is not written.  The candidate layer then keeps
                // its blocks as a set (the mask and the blocks ascending - d41::candidates_set): nothing reads
                // their rank order any more, and ordering 2,048 blocks was 130 us a token.
                static const int decode_index = [] {
                    const char* v = getenv("MANTIC_DS41_DECODE_INDEX");
                    return v != nullptr ? std::atoi(v) : 0;
                }();
                // (the candidate layer's blocks are rows of a ratio-1 source, as a layer that selects from them must
                // be; under the set path a layer above of another ratio has no v41_bsel: it takes the masked row)
                const bool set_path = compact_ok && (decode_index & 1) != 0 && g.ratio(g.cand_layer) == 1;
                const bool compact_sel = set_path && r == 1;
                const bool compact = compact_ok && il > g.cand_layer && (!set_path || compact_sel);
                // MANTIC_DS41_DECODE_INDEX (bit 1): the sources that scan every visible row - the ratio-2 sources
                // and the candidate layer - score the rows on tensor cores and then, by the scalar kernel's own
                // arithmetic, every row a selection can turn on (ds::indexer_refined_scores: the top-k's rows and
                // ties, the rows that can be a candidate block's maximum); the rest is -inf.  The selects below
                // read it as they read the scalar row and give the same rows, blocks and order - at 131K tokens
                // 53 us against 249 a ratio-2 source, 96 against 492 at the candidate layer (RTX 3090).
                static const bool refine_on = (decode_index & 2) != 0 && ds::indexer_refined_available(32);
                const bool blocks_here = il == g.cand_layer && cand;
                const bool refined = refine_on && pf_keep_ == nullptr && g.idx_heads == 32 && il <= g.cand_layer &&
                                     n_vis >= FastState::kV41RefineMin && (!blocks_here || g.cand_bs == 8) &&
                                     g.idx_top_k <= 1024 && g.cand_blocks <= 2048;
                const int refine_cap = blocks_here ? FastState::kV41RefineCap : FastState::kV41RefineCap / 2;
                bool checked = false;
                if (compact && compact_sel) {
                    // (with bit 1 the candidate rows too are scored on tensor cores and refined; the groups' maxima
                    // borrow v41_bscore, which the candidate layer is done with)
                    if (refine_on && g.idx_top_k <= 1024)
                        ds::indexer_compact_refined_select(F->iq, Ly.idx_cache, F->iw, n_vis, F->v41_bsorted,
                                                           F->v41_cscore, F->v41_bscore, g.idx_top_k, sel_buf,
                                                           F->v41_refine, FastState::kV41RefineCap / 2, s);
                    else
                        ds::indexer_compact_select(F->iq, Ly.idx_cache, F->iw, g.idx_heads, n_vis, F->v41_bsorted,
                                                   F->v41_cscore, g.idx_top_k, sel_buf, s);
                    checked = true;
                } else {
                    if (compact) {
                        ds::indexer_window_scores(F->iq, Ly.idx_cache, F->iw, g.idx_heads, r, p, 1, F->v41_score, n_vis,
                                                  F->v41_bsel, g.cand_blocks, s);
                    } else {
                        if (refined) {
                            // (the groups' maxima borrow v41_bscore: candidates() rewrites it after)
                            ds::indexer_refined_scores(F->iq, Ly.idx_cache, F->iw, n_vis, g.idx_top_k,
                                                       blocks_here ? g.cand_blocks : 0, F->v41_score, F->v41_bscore,
                                                       F->v41_refine, refine_cap, s);
                            checked = true;
                        } else {
                            ds::indexer_scores(F->iq, Ly.idx_cache, F->iw, g.idx_heads, n_vis, F->v41_score, s);
                        }
                        if (blocks_here) {
                            if (set_path) {   // (the layers above read v41_bsorted and the mask: no v41_bsel)
                                d41::candidates_set(F->v41_score, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore,
                                                    keep_buf, F->v41_bsorted, s);
                                checked = true;
                            } else {
                                d41::candidates(F->v41_score, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore,
                                                F->v41_bsel, keep_buf, s, keep_packed);
                            }
                        }
                        if (il > g.cand_layer && cand)
                            d41::candidate_mask(F->v41_score, n_vis, g.cand_bs, keep_buf, s, keep_packed);
                    }
                    // (a refined row's top-k from its shortlist; the candidates above read the row, not the list)
                    if (refined) ds::indexer_refined_select(F->v41_score, n_vis, g.idx_top_k, sel_buf, F->v41_refine,
                                                            refine_cap, s);
                    else ds::indexer_select(F->v41_score, n_vis, g.idx_top_k, sel_buf, s);
                }
                if (checked && F->v41_chk_score != nullptr) {
                    // the scalar path again, into the check's own buffers: its blocks and its top-k against ours
                    // (above the candidate layer the check scores its OWN blocks of this position: v41_chk_bsel)
                    if (compact) {
                        ds::indexer_window_scores(F->iq, Ly.idx_cache, F->iw, g.idx_heads, r, p, 1, F->v41_chk_score,
                                                  n_vis, F->v41_chk_bsel, g.cand_blocks, s);
                    } else {
                        ds::indexer_scores(F->iq, Ly.idx_cache, F->iw, g.idx_heads, n_vis, F->v41_chk_score, s);
                        if (blocks_here) {
                            d41::candidates(F->v41_chk_score, n_vis, g.cand_bs, g.cand_blocks, F->v41_chk_bscore,
                                            F->v41_chk_bsel, F->v41_chk_keep, s, false);
                            if (set_path) {
                                ds::indexer_blocks_sorted(F->v41_chk_keep, false, n_vis, F->v41_chk_bsorted, s);
                                ds::indexer_compare(F->v41_chk_bsorted, F->v41_bsorted, g.cand_blocks, F->v41_chk_bad + 1, s);
                            } else {
                                ds::indexer_compare(F->v41_chk_bsel, F->v41_bsel, g.cand_blocks, F->v41_chk_bad + 1, s);
                            }
                        }
                    }
                    ds::indexer_select(F->v41_chk_score, n_vis, g.idx_top_k, F->v41_chk_sel, s);
                    ds::indexer_compare(F->v41_chk_sel, sel_buf, g.idx_top_k, F->v41_chk_bad, s);
                    ++F->v41_chk_n;
                }
                if (F->prof_on) F->mark("ds_index");
            }
            n_comp = g.idx_top_k;
            sel = sel_buf;
        } else {
            n_comp = n_vis;
        }
    }
    ds::attend(F->q, Ly.raw, ds_ring_, n_raw, Ly.comp_cache, sel, n_comp, Ly.sinks, g.n_head, D, g.n_rot, rope, p,
               F->ds_o, s, 0, F->ds_oq);
    if (F->prof_on) F->mark("ds_attend");

    // 5. the grouped output LoRA (deepseek4's)
    const int gin = g.n_head / g.o_groups * D;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0 || g.o_groups > gf::kMaxMvJobs) { err = "deepseek41: wo_a type"; return false; }
    gf::MvJob jo[gf::kMaxMvJobs];
    for (int gi = 0; gi < g.o_groups; ++gi)
        jo[gi] = {(const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow,
                  (const uint8_t*) F->ds_oq + (size_t) gi * (gin / 32) * 36, F->ds_o + (size_t) gi * gin,
                  F->ds_oa + (size_t) gi * g.o_lora, nullptr, 1.0f, Ly.out_a.type, gin, g.o_lora};
    if (!gf::mv(jo, g.o_groups, s)) { err = "deepseek41: wo_a"; return false; }
    gf::quantize_q8_1(F->ds_oa, F->ds_oaq, g.o_groups * g.o_lora, s);
    gf::MvJob ob = {Ly.out_b.q, F->ds_oaq, F->ds_oa, F->mixer, nullptr, 1.0f, Ly.out_b.type, g.o_groups * g.o_lora,
                    g.n_embd};
    if (!gf::mv(&ob, 1, s)) { err = "deepseek41: wo_b"; return false; }
    abl_apply(il, 0, F->mixer, 1, g.n_embd, s);
    if (F->prof_on) F->mark("ds_out_mv");
    return true;
}

bool Ds41Model::dsv41_head(std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "deepseek41: output_norm.weight"; return false; }
    // the last sublayer (layer n-1's FFN, sublayer 2n - 1) wrote its pre into v41_pre[1]
    d41::head_prep(state_, F->v41_pre[1], nw->second, g.norm_eps, g.n_embd, F->head_x, F->head_xq, F->cs);
    return true;
}

}  // namespace mantic::core
