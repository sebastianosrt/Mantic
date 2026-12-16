// src/core/verify.cu - deepseek4's verify window: T (1..kVerifyMax) tokens through the fast path at once, for
// speculative decoding (the engine's n-gram drafts, src/program/main.cpp).
//
// The layer loop of fast_layers with T columns.  What is shared by the window:
//   * every dense GEMV (attention projections, q_b, wo_a / wo_b, the router and the shared expert's gate/up, the
//     output head) is one gf::mvn launch over the T columns - the weights are read once (DeepSeek V4 Flash's 6.7 GB
//     of them: 4.99 ms for one token, 5.10 for two on an RTX 5090);
//   * the CPU lane's requests: every token's route of a layer is issued before the first answer is awaited, so the
//     host works through the window's RAM-tier experts while the device runs the resident ones.
// What stays per token: the mHC reads, the attention's prep / compress / q_prep / indexer / attend (in position order:
// token t sees exactly positions <= p0 + t - a later token's ring rows and compressed rows are not visible to it), a
// route each, the resident experts' kernels and the CPU-lane combine.
// MANTIC_DS4_SPEC_PIPE (default 1): the PIPELINED window instead - each token on its own stream through the
// single-token kernels, token t + 1 a stage behind token t: its attention of a layer runs while the CPU lane computes
// token t's RAM-tier experts of that layer, and token t's next layer runs while the lane does token t + 1's.  The
// dense weights are read once a token (no GEMV sharing), but the host's expert work - the window's largest cost -
// overlaps the device's instead of adding to it.  The order that keeps it exact: a token's attention of a layer
// waits for the previous token's (ring rows, compressor state), and the routes run in (layer, token) order (the
// request counter, the tier tables, the host's in-order answers).
// Rejected tokens are dropped by spec_rewind (the position only): the window ring has kSpecSlack spare rows, and the
// compressor rings / compressed caches are rewritten in position order before anything reads them.
// A layer split: the parts one after another (verify_part), as a token's - each part's last layer writes its columns'
// complete residuals, which cross to the next part through a pinned host buffer, the copies ordered by an event; the
// last part runs the head and keeps the logits and the argmax (verify_argmax / _sample / _logits read its buffers).
// deepseek41 (verify_part_v41, verify_attn_v41; the batched kind, one part): fast_dsv41_attn's attention with the
// dense GEMVs over the columns; per column its two lagged pre buffers, its index selection and candidate blocks (a
// later layer of the same column reads them), and its Engram rows - read for every column before the layers, the
// n-gram history advancing over the window's tokens.  A rejected column leaves nothing a later position reads: the
// window ring has kSpecSlack spare rows, a KV slot's rows are written at their position's row and become visible only
// past it, and a ratio-2 slot parks a pair's first token in the pair's own entry (kV41PendRing).
#include "fast_state.hpp"
#include "engram_profile.cuh"
#include "prefill_profile.hpp"
#include "mantic/model.hpp"
#include "kernels/cuda/attention.hpp"
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/elementwise.hpp"
#include "kernels/cuda/ngram.hpp"
#include "kernels/cuda/rope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace mantic::core {

namespace gf = mantic::kernels::fast;
namespace ds = mantic::kernels::dsv4;
namespace d41 = mantic::kernels::dsv41;

namespace {
constexpr size_t kQ8 = 36;   // bytes of a q8_1 block (32 values)

ds::Rope layer_rope_v(const Ds41Geometry& g, bool comp) {
    if (!comp) return ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    return ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx, g.yarn_beta_fast,
                         g.yarn_beta_slow);
}

// the window's buffers: [kVerifyMax] columns of each per-token activation, contiguous (column t at + t * width)
struct VerifyBuf {
    // Diagnostic events do not set FastState::prof_on: column-batched MoE and
    // delayed CPU combines keep their production dispatch. Collected only
    // after the completion event that verify already waits for.
    prefill_detail::DetailSpans<engram_detail::CudaProfileRuntime> detail;
    std::string detail_path;
    int TM = 0;
    float *R = nullptr;                       // [TM][2][hc * n_embd]: each token's residual pair
    float *x = nullptr, *mixer = nullptr, *ffn = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr;
    float* post_defer = nullptr;   // expert deferral: a column's FFN write weights of the layer whose part is deferred
    void* xq = nullptr;
    float *qr_raw = nullptr, *qr = nullptr, *kv_raw = nullptr, *iw = nullptr, *q = nullptr, *iq = nullptr;
    void* qr_q = nullptr;
    float *ckv[2] = {nullptr, nullptr}, *csc[2] = {nullptr, nullptr};
    float *o = nullptr, *oa = nullptr;
    void *oq = nullptr, *oaq = nullptr;
    float *rlog = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_out = nullptr;
    void* sh_hq = nullptr;
    float *head_x = nullptr, *logits = nullptr, *emb = nullptr;
    void* head_xq = nullptr;
    int* tok = nullptr;                       // device argmax per column
    int* tok_h = nullptr;                     // pinned, host-mapped (tok_hd: its device address)
    int* tok_hd = nullptr;
    int* tok_in_h = nullptr;                  // the window's tokens, host-mapped for the embedding kernel
    int* tok_in_d = nullptr;
    float* emb_h = nullptr;                   // pinned [TM][n_embd]
    float* hop_h = nullptr;                   // a split: pinned [TM][hc * n_embd], the columns' residuals to the next part
    cudaEvent_t ev_hop = nullptr;
    std::vector<gf::MoeDev> md;               // a route plan per column (the shared tables, own plan arrays)
    unsigned int* route_turn = nullptr;       // gf::moe_route_cols' hand-over word (device, 0 between launches)
    gf::MoeColArgs* cols_d = nullptr;         // ... their plan / CPU-lane fields on the device (the column-batched experts)
    float* ffn_chk = nullptr;                 // MANTIC_DS4_WIN_COLS_CHECK: the batched launch's FFN rows, then compared
    uint64_t chk_calls = 0, chk_cols = 0, chk_diff = 0;
    // per column, for the pipelined window's concurrent tokens: the mHC partials, the routed experts' h, the
    // indexer's scores / selection, the fetched experts' scratch slots (column 0: the token path's)
    float* hpart = nullptr;
    unsigned int* hcnt = nullptr;
    void* hq = nullptr;
    int* sel = nullptr;
    void* scr = nullptr;
    size_t hpart_n = 0, hq_n = 0;
    bool pipe = false;                        // the per-column scratch slots allocated: the pipelined window possible
    bool pipe_now = true;                     // this window pipelined (verify's choice, MANTIC_DS4_SPEC_PIPE)
    // (the first part's) the kind kept on this machine, a width each (-1: still timing both): the kinds are close at
    // 3 columns and far apart at 6 (61 against 75 ms) - a choice made at one width does not hold at another
    int pipe_choice[Ds41Model::kVerifyMax + 1] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    // ... the timed windows' ms of each kind, by width (windows of different widths are not comparable: DSpark's
    // vary 2..6 columns, and 3 + 3 of mixed widths once kept the batched window at 78 ms against 56)
    std::vector<double> ms_pipe[Ds41Model::kVerifyMax + 1], ms_batch[Ds41Model::kVerifyMax + 1];
    cudaEvent_t done = nullptr;
    bool has_argmax = false;
    int T = 0;                                // the last window's size
    // column t's CPU-lane answer of the last layer, left to its next attention-side hc3 read (verify_moe, as fast_moe's
    // MANTIC_HC_CPU) - and the paced promotion copies, which go out after that read
    bool hc_cpu[Ds41Model::kVerifyMax] = {}, bg_after[Ds41Model::kVerifyMax] = {};
    // the pipelined window's scratch slot sets (8 VRAM slots a set): set 0 the token path's, sets 1..n_scr the
    // window's own - a group of columns runs on one stream, so its columns share their group's set.  deepseek41 (the
    // batched window only): a set a column up to kScrSets + 1 columns, so their SSD reads stay apart until the
    // column-batched expert launches read them (V4's pipelined window keeps 3 sets)
    static constexpr int kScrSets = 5;
    unsigned long long* scr_set[kScrSets + 1] = {};
    int n_scr = 0;
    // deepseek41, a column each: its two pre buffers ([0, 4) the attention side's, [4, 8) the FFN side's - the lagged
    // collapse), its index scores (ctx + 1), block maxima, chosen blocks and candidate mask (fast_dsv41_attn's v41_*)
    float* v41_pre = nullptr;
    float *v41_score = nullptr, *v41_bscore = nullptr;
    int* v41_bsel = nullptr;
    unsigned char* v41_keep = nullptr;
    size_t v41_score_n = 0, v41_b_n = 0;
    bool v41_window = false, v41_compact = false;
    float* v41_attn_part = nullptr;
    // MANTIC_DS41_DECODE_INDEX (bit 2): the window's columns score their full-scan index sources as the token path
    // does under bit 1 (ds::indexer_refined_scores, a column after another on the window's stream: the work area
    // is one column's at a time)
    bool v41_refined = false;
    void* v41_refine = nullptr;
    // THE COLUMNS' SEQUENCES.  A window's columns are runs of consecutive positions of a resident sequence: one run,
    // the bound sequence's, in a draft window; a run a sequence in a joint window (verify_joint).  The kernels that
    // read or write a sequence's rings and rows are launched a run at a time with that sequence's pointers; the dense
    // weights, the mixing, the experts and the head take every column at once, whoever's it is.
    struct Run {
        int c0 = 0, n = 0, seq = 0;
        int64_t p0 = 0;
    };
    std::vector<Run> runs;
    std::array<uint8_t*, Ds41Model::kVerifyMax> plans{};

    // md also holds borrowed pointers into FastState. Only plans and the
    // extra scratch sets belong to this window, even on partial construction.
    ~VerifyBuf() {
        for (auto* p : plans) if (p) cudaFree(p);
        for (int i = 1; i <= kScrSets; ++i) if (scr_set[i]) cudaFree(scr_set[i]);
        void* device[] = {R, x, mixer, ffn, pre, post, comb, post_defer, xq, qr_raw, qr, kv_raw, iw, q, iq, qr_q,
                          ckv[0], ckv[1], csc[0], csc[1], o, oa, oq, oaq, rlog, sh_g, sh_u, sh_out, sh_hq,
                          head_x, logits, emb, head_xq, tok, route_turn, cols_d, ffn_chk, hpart, hcnt, hq,
                          sel, scr, v41_pre, v41_score, v41_bscore, v41_bsel, v41_keep, v41_attn_part, v41_refine};
        for (void* p : device) if (p) cudaFree(p);
        void* pinned[] = {tok_h, tok_in_h, emb_h, hop_h};
        for (void* p : pinned) if (p) cudaFreeHost(p);
        if (ev_hop) cudaEventDestroy(ev_hop);
        if (done) cudaEventDestroy(done);
    }
};
}  // namespace

bool Ds41Model::verify_ready() const {
    // every part of a split (the window runs part after part): the fast path, no draft block, prefetch or lookahead,
    // MoE layers; the head's weights on the last
    for (const Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        const FastState* F = m->fast_;
        if (F == nullptr || !(m->g_.dsv4() || m->g_.qwen35()) || F->max_pf > 0 || F->n_ahead > 0)
            return false;
        if ((m->g_.v41 || m->g_.qwen35()) && (F->defer || m->split_next_ != nullptr || m != this)) return false;   // (one part, no deferral)
        for (int il = m->l0_; il < m->l1_; ++il)
            if (!F->L[(size_t) il].moe) return false;
    }
    const Ds41Model* tail = verify_tail();
    const auto it = tail->ws_map_.find("output.weight");
    return it != tail->ws_map_.end() && it->second.type != 0;
}

const Ds41Model* Ds41Model::verify_tail() const {
    const Ds41Model* t = this;
    while (t->split_next_) t = t->split_next_.get();
    return t;
}

void Ds41Model::verify_destroy() {
    delete static_cast<VerifyBuf*>(vb_);
    vb_ = nullptr;
}

bool Ds41Model::verify_alloc(std::string& err) {
    if (vb_ != nullptr) return true;
    const Ds41Geometry& g = g_;
    auto owner = std::make_unique<VerifyBuf>();
    auto* V = owner.get();
    {
        const char* path = std::getenv("MANTIC_DS41_VERIFY_STATS");
        if (path && path[0]) V->detail_path = path;
    }

    const int TM = kVerifyMax;
    V->TM = TM;
    const size_t E = (size_t) g.n_embd, D = (size_t) g.head_dim, HD = (size_t) g.n_head * D,
                 OL = (size_t) g.o_groups * g.o_lora, FF = (size_t) g.n_ff_exp * g.n_shared;
    bool ok = true;
    const auto f = [&](float*& p, size_t n) { ok = ok && cudaMalloc((void**) &p, n * TM * sizeof(float)) == cudaSuccess; };
    const auto b = [&](void*& p, size_t n) { ok = ok && cudaMalloc(&p, n * TM) == cudaSuccess; };
    ok = cudaMalloc((void**) &V->R, (size_t) TM * 2 * g.hc * E * sizeof(float)) == cudaSuccess;
    f(V->x, E); f(V->mixer, E); f(V->ffn, E); f(V->pre, 8); f(V->post, 8); f(V->comb, 16); f(V->post_defer, 8);
    b(V->xq, E / 32 * kQ8);
    f(V->qr_raw, g.q_lora); f(V->qr, g.q_lora); b(V->qr_q, (size_t) g.q_lora / 32 * kQ8);
    f(V->kv_raw, D); f(V->iw, g.idx_heads); f(V->q, HD); f(V->iq, (size_t) g.idx_heads * g.idx_key);
    for (int i = 0; i < 2; ++i) { f(V->ckv[i], 2 * D); f(V->csc[i], 2 * D); }
    f(V->o, HD); b(V->oq, HD / 32 * kQ8); f(V->oa, OL); b(V->oaq, OL / 32 * kQ8);
    f(V->rlog, g.n_expert); f(V->sh_g, FF); f(V->sh_u, FF); f(V->sh_out, E); b(V->sh_hq, FF / 32 * kQ8);
    f(V->head_x, E); b(V->head_xq, E / 32 * kQ8); f(V->logits, (size_t) g.n_vocab); f(V->emb, E);
    ok = ok && cudaMalloc((void**) &V->tok, 64 * sizeof(int)) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->tok_h, 64 * sizeof(int), cudaHostAllocMapped) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->tok_in_h, 64 * sizeof(int), cudaHostAllocMapped) == cudaSuccess;
    ok = ok && cudaHostGetDevicePointer((void**) &V->tok_hd, V->tok_h, 0) == cudaSuccess;
    ok = ok && cudaHostGetDevicePointer((void**) &V->tok_in_d, V->tok_in_h, 0) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->emb_h, (size_t) TM * E * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&V->done, cudaEventDisableTiming) == cudaSuccess;
    if (split_next_)
        ok = ok && cudaHostAlloc((void**) &V->hop_h, (size_t) TM * g.hc * E * sizeof(float), cudaHostAllocDefault) ==
                       cudaSuccess &&
             cudaEventCreateWithFlags(&V->ev_hop, cudaEventDisableTiming) == cudaSuccess;
    V->hpart_n = (size_t) (4 * E / 512) * 36 + 64;
    const int KS = std::max(8, g.n_exp_used);   // a column's route slots (8, or the top-k above it: qwen4exp 10)
    V->hq_n = (size_t) KS * g.n_ff_exp / 32 * kQ8;
    ok = ok && cudaMalloc((void**) &V->hpart, V->hpart_n * TM * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &V->hcnt, (size_t) 64 * TM) == cudaSuccess;
    ok = ok && cudaMalloc(&V->hq, V->hq_n * TM) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &V->sel, (size_t) g.idx_top_k * TM * sizeof(int)) == cudaSuccess;
    if (ok) ok = cudaMemset(V->hcnt, 0, (size_t) 64 * TM) == cudaSuccess;
    if (ok && g.v41) {
        const char* window = std::getenv("MANTIC_DS41_VERIFY_BATCH");
        const char* compact = std::getenv("MANTIC_DS41_VERIFY_COMPACT");
        V->v41_window = window && std::atoi(window) == 1;
        V->v41_compact = V->v41_window && compact && std::atoi(compact) == 1;
        const size_t ctx = (size_t) std::max<int64_t>(max_ctx_, 1);
        V->v41_score_n = ctx + 1;
        V->v41_b_n = ctx / (size_t) g.cand_bs + 2;
        ok = cudaMalloc((void**) &V->v41_pre, (size_t) TM * 8 * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_score, V->v41_score_n * TM * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_bscore, V->v41_b_n * TM * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_bsel, (size_t) g.cand_blocks * TM * sizeof(int)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_keep, V->v41_b_n * TM) == cudaSuccess;
        if (ok) ok = cudaMemset(V->v41_keep, 0, V->v41_b_n * TM) == cudaSuccess;
        if (const char* di = std::getenv("MANTIC_DS41_DECODE_INDEX");
            ok && V->v41_window && di != nullptr && (std::atoi(di) & 4) != 0 && g.idx_heads == 32 && g.cand_bs == 8 &&
            g.idx_top_k <= 1024 && g.cand_blocks <= 2048 && ds::indexer_refined_available(32)) {
            const size_t wb = ds::indexer_refined_work_bytes(FastState::kV41RefineCap);
            ok = cudaMalloc(&V->v41_refine, wb) == cudaSuccess;
            if (ok) ok = cudaMemset(V->v41_refine, 0, wb) == cudaSuccess;
            V->v41_refined = ok;
        }
        if (ok && V->v41_window)
            ok = cudaMalloc((void**)&V->v41_attn_part, (size_t)TM * g.n_head * 64 * (D+2) * sizeof(float)) == cudaSuccess;
    }
    // the per-column route plans: everything the route / wait / fetch / gate_up / down / cpu_wait kernels write per
    // route; the tables, the request counter, the rings, the scratch slots and the route counts stay shared
    V->md.assign((size_t) TM, fast_->md);
    for (int t = 0; t < TM && ok; ++t) {
        gf::MoeDev& m = V->md[(size_t) t];
        uint8_t* blk = nullptr;
        const size_t u = (size_t) KS * sizeof(unsigned long long);   // (64 bytes at 8 slots, as before)
        const size_t nb = 4 * u + 3 * 64 + E * sizeof(float);
        ok = cudaMalloc((void**) &blk, nb) == cudaSuccess;
        if (!ok) break;
        V->plans[(size_t) t] = blk;
        ok = cudaMemset(blk, 0, nb) == cudaSuccess;
        m.plan_ptr = (unsigned long long*) blk;
        m.fetch_src = (unsigned long long*) (blk + u);
        m.plan_w = (float*) (blk + 2 * u);
        m.plan_id = (int*) (blk + 3 * u);
        m.wait_seq = (unsigned int*) (blk + 4 * u);
        m.cpu_flag = (int*) (blk + 4 * u + 64);
        m.cpu_part = (float*) (blk + 4 * u + 192);
        if (fast_->md.cpu_seq != nullptr) m.cpu_seq = (unsigned int*) (blk + 4 * u + 128);
        m.pf_src = fast_->pf_buf[0];
        m.pf_dst = fast_->pf_buf[0] + 8;
        m.pf_n = fast_->pf_n_buf[0];
    }
    if (ok) {   // the columns' routes in one launch (gf::moe_route_cols, MANTIC_DS41_WIN_ROUTE_COLS): whose turn it is
        ok = cudaMalloc((void**) &V->route_turn, 64) == cudaSuccess;
        if (ok) ok = cudaMemset(V->route_turn, 0, 64) == cudaSuccess;
    }
    if (ok) {   // the columns' plans for the experts in one launch a group (moe_gate_up_cols / moe_down_cols)
        std::vector<gf::MoeColArgs> ca((size_t) TM);
        for (int t = 0; t < TM; ++t) {
            const gf::MoeDev& m = V->md[(size_t) t];
            ca[(size_t) t] = gf::MoeColArgs{m.plan_ptr, m.plan_w, m.cpu_flag, m.cpu_part};
        }
        ok = cudaMalloc((void**) &V->cols_d, ca.size() * sizeof(gf::MoeColArgs)) == cudaSuccess &&
             cudaMemcpy(V->cols_d, ca.data(), ca.size() * sizeof(gf::MoeColArgs), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    // the pipelined window's scratch slots (8 an extra column, an expert blob each): without them, the batched window
    size_t blob_max = 0;
    for (int il = l0_; il < l1_; ++il) blob_max = std::max(blob_max, fast_->L[(size_t) il].blob);
    const size_t sstride = (blob_max + 255u) & ~(size_t) 255u;
    // (sets for up to 4 groups: the 8-column window keeps 4 columns' worth, 192 MB a 8 MB blob)
    // (deepseek41, qwen35moe / qwen4exp: their windows are batched only - a set a column, up to kScrSets + 1 columns)
    const int NS = std::min(TM - 1, g.v41 || g.qwen35() ? (int) VerifyBuf::kScrSets : 3);
    V->scr_set[0] = fast_->md.scratch;
    if (ok && sstride > 0 && cudaMalloc(&V->scr, (size_t) NS * KS * sstride) == cudaSuccess) {
        for (int k = 1; k <= NS && ok; ++k) {
            std::vector<unsigned long long> sp((size_t) KS);
            for (int i = 0; i < KS; ++i)
                sp[(size_t) i] = (unsigned long long) ((uint8_t*) V->scr + ((size_t) (k - 1) * KS + i) * sstride);
            unsigned long long* d = nullptr;
            const size_t spb = sp.size() * sizeof(unsigned long long);
            ok = cudaMalloc((void**) &d, spb) == cudaSuccess &&
                 cudaMemcpy(d, sp.data(), spb, cudaMemcpyHostToDevice) == cudaSuccess;
            V->scr_set[k] = d;
        }
        for (int t = 1; t < TM; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, NS)];
        V->n_scr = NS;
        V->pipe = ok && !g.v41;   // (deepseek41: the batched window only)
    } else {
        cudaGetLastError();
        std::fprintf(stderr, "deepseek4 verify: no VRAM for the pipelined window's scratch slots (%.0f MB) - batched\n",
                     (double) NS * KS * sstride / 1048576.0);
    }
    if (!ok) {
        cudaGetLastError();
        err = "deepseek4 verify: the window's buffers did not allocate";
        return false;
    }
    // the zeroing and uploads above ran on the legacy stream, and this runs the first time a request needs a window:
    // done before the window's kernels on the non-blocking streams read them
    if (!fast::cuda_ok(cudaStreamSynchronize(0), "verify initialization", err)) return false;
    vb_ = owner.release();
    return true;
}

// deepseek41's attention for columns tb.. (fast_dsv41_attn with the dense GEMVs over the columns): the projections,
// then a token at a time in position order the norms, RoPE and window ring rows, a KV source's slot row (its pending
// pair in the pair's own ring entry), q's RoPE, the index scores / candidate blocks / top-k of an index source (into the
// column's own selection: the layers after it read that), the attention; then the output LoRA over the columns
bool Ds41Model::verify_attn_v41(int il, int64_t p0, int tb, int T, cudaStream_t s, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Ds41Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int D = g.head_dim, r = Ly.ratio, E = g.n_embd;
    const ds::Rope rope = layer_rope_v(g, r != 0), crope = layer_rope_v(g, true);
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora;
    const size_t IQ = (size_t) g.idx_heads * g.idx_key;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    void* const xq = (uint8_t*) V->xq + tb * q8e;
    float* const x = V->x + (size_t) tb * E;
    float* const qr_raw = V->qr_raw + (size_t) tb * g.q_lora;
    float* const qr = V->qr + (size_t) tb * g.q_lora;
    void* const qr_qb = (uint8_t*) V->qr_q + (size_t) tb * (g.q_lora / 32) * kQ8;
    float* const kv_raw = V->kv_raw + (size_t) tb * D;
    float* const iwb = V->iw + (size_t) tb * g.idx_heads;
    float* const ckv0 = V->ckv[0] + (size_t) tb * 2 * D;
    float* const csc0 = V->csc[0] + (size_t) tb * 2 * D;
    float* const qb = V->q + (size_t) tb * HD;
    float* const iqb = V->iq + (size_t) tb * IQ;
    float* const ob = V->o + (size_t) tb * HD;
    void* const oqb = (uint8_t*) V->oq + (size_t) tb * (HD / 32) * kQ8;
    float* const oab = V->oa + (size_t) tb * OL;
    void* const oaqb = (uint8_t*) V->oaq + (size_t) tb * (OL / 32) * kQ8;
    float* const mixer = V->mixer + (size_t) tb * E;
    // the columns' sequences: the parts of the window's runs that lie in [tb, tb + T), each with its sequence's ring,
    // rows, index keys and pending pairs (a draft window: one part, the bound sequence's from p0 + tb)
    struct Part {
        int c0, n;
        int64_t p0;
        FastState::SeqView v;
        bool refined, compact_scored, sel_cols;
    };
    Part parts[kVerifyMax];
    int np = 0;
    if (V->runs.empty()) {
        parts[np++] = Part{tb, T, p0 + tb, F->seq_view(seq_cur_, il), false, false, false};
    } else {
        for (const auto& run : V->runs) {
            const int a = std::max(run.c0, tb), b = std::min(run.c0 + run.n, tb + T);
            if (a < b) parts[np++] = Part{a, b - a, run.p0 + (a - run.c0), F->seq_view(run.seq, il), false, false, false};
        }
    }
    // 1. the projections of x: q_a, kv, the compressor (KV sources), the indexer's weights (index sources)
    gf::MvJob j[gf::kMaxMvJobs];
    int nj = 0;
    j[nj++] = {Ly.q_a.q, xq, x, qr_raw, nullptr, 1.0f, Ly.q_a.type, E, g.q_lora};
    j[nj++] = {Ly.kv.q, xq, x, kv_raw, nullptr, 1.0f, Ly.kv.type, E, D};
    if (Ly.kv_src) {
        j[nj++] = {Ly.comp_kv.q, xq, x, ckv0, nullptr, 1.0f, Ly.comp_kv.type, E, D, 0, 2 * D};
        if (r == 2) j[nj++] = {Ly.comp_gate.q, xq, x, csc0, nullptr, 1.0f, Ly.comp_gate.type, E, D, 0, 2 * D};
    }
    if (Ly.idx_src)
        j[nj++] = {Ly.idx_proj_f, nullptr, x, iwb, nullptr, 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads)),
                   gf::kTypeF32, E, g.idx_heads};
    if (!gf::mvn(j, nj, T, s)) { err = "deepseek41 verify: attention projections"; return false; }
    // 2. per token, in position order: qr's norm, kv's norm + RoPE into the window ring, then the KV source's row
    for (int k = 0; k < np; ++k) {
        const Part& P = parts[k];
        for (int i = 0; i < P.n; ++i) {
            const int t = P.c0 - tb + i;
            const int p = (int) (P.p0 + i);
            ds::PrepArgs a;
            a.qr_raw = qr_raw + (size_t) t * g.q_lora;
            a.q_a_norm = Ly.q_a_norm;
            a.qr = qr + (size_t) t * g.q_lora;
            a.qr_q = (uint8_t*) qr_qb + (size_t) t * (g.q_lora / 32) * kQ8;
            a.q_lora = g.q_lora;
            a.kv_raw = kv_raw + (size_t) t * D;
            a.kv_norm = Ly.kv_a_norm;
            a.raw = P.v.raw;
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
                pa.v = ckv0 + (size_t) t * 2 * D;
                pa.g = r == 2 ? csc0 + (size_t) t * 2 * D : nullptr;
                pa.pend = P.v.pend + (size_t) ((p / 2) % FastState::kV41PendRing) * 2 * D;
                pa.norm = Ly.comp_norm;
                pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
                pa.idx_k_norm = Ly.idx_k_norm;
                pa.comp_cache = P.v.comp;
                pa.idx_cache = P.v.idx;
                pa.ratio = r;
                pa.p = p;
                pa.D = D;
                pa.idx_dim = g.idx_key;
                pa.n_rot = g.n_rot;
                pa.rope = crope;
                pa.eps = g.norm_eps;
                d41::publish(pa, s);
            }
        }
    }
    // 3. q_b (and the indexer's q), every column at once
    gf::MvJob j2[2];
    int nj2 = 0;
    j2[nj2++] = {Ly.q_b.q, qr_qb, qr, qb, nullptr, 1.0f, Ly.q_b.type, g.q_lora, HD};
    if (Ly.idx_src)
        j2[nj2++] = {Ly.idx_q_b_q.q, qr_qb, qr, iqb, nullptr, 1.0f, Ly.idx_q_b_q.type, g.q_lora,
                     g.idx_heads * g.idx_key};
    if (!gf::mvn(j2, nj2, T, s)) { err = "deepseek41 verify: q_b"; return false; }
    // MANTIC_DS41_WIN_SELECT_COLS=1: an index source's top-k of every column in one launch (indexer_batch_select: the
    // one-column selector a block, the same rows in the same order) once every column sees more than top_k rows -
    // after the columns' candidate blocks / masks below, before the window's attention.  A launch a column otherwise.
    static const bool sel_cols_on = [] {
        const char* v = getenv("MANTIC_DS41_WIN_SELECT_COLS");
        return v != nullptr && std::atoi(v) == 1;
    }();
    for (int k = 0; k < np; ++k) {
        Part& P = parts[k];
        const size_t t0 = (size_t) (P.c0 - tb);
        // a full-scan source whose every column sees enough rows: the columns' refined scores and shortlist top-k, a
        // column at a time in the loop below (no scalar pass over the window's rows, no select over them)
        P.refined = V->v41_refined && V->v41_window && Ly.idx_src && r != 0 && il <= g.cand_layer &&
                    (int) ((P.p0 + 1) / r) >= FastState::kV41RefineMin;
        // (the columns' scores: their candidate blocks' rows alone, every other row -inf)
        P.compact_scored = false;
        if (V->v41_window) {
            d41::q_rope_batch(qb + t0 * HD, g.n_head, D, g.n_rot, rope, Ly.idx_src ? iqb + t0 * IQ : nullptr,
                             g.idx_heads, g.idx_key, crope, (int) P.p0, P.n, s);
            if (Ly.idx_src && r && !P.refined) {
                const int* blocks = V->v41_compact && il > g.cand_layer &&
                    (P.p0 + 1) / r > g.cand_blocks * g.cand_bs ? V->v41_bsel + (size_t) P.c0 * g.cand_blocks : nullptr;
                ds::indexer_window_scores(iqb + t0 * IQ, P.v.idx, iwb + t0 * g.idx_heads, g.idx_heads, r, (int) P.p0, P.n,
                    V->v41_score + (size_t) P.c0 * V->v41_score_n, (int) V->v41_score_n, blocks, g.cand_blocks, s);
                P.compact_scored = blocks != nullptr;
            }
        }
        P.sel_cols = sel_cols_on && V->v41_window && P.n > 1 && Ly.idx_src && r != 0 && !P.refined &&
                     (int) ((P.p0 + 1) / r) > g.idx_top_k;
    }
    // 4. per token: RoPE (no per-head norm), the keys - the window, and the slot's visible rows (all of them up to
    // top_k; beyond, the column's top-k: this layer's own when it is an index source, its last index source's
    // otherwise) - and the attention
    for (int k = 0; k < np; ++k) {
        const Part& P = parts[k];
        for (int i = 0; i < P.n; ++i) {
            const int c = P.c0 + i, t = c - tb, p = (int) (P.p0 + i);
            float* q = qb + (size_t) t * HD;
            float* iq = iqb + (size_t) t * IQ;
            if (!V->v41_window)
                d41::q_rope(q, g.n_head, D, g.n_rot, rope, Ly.idx_src ? iq : nullptr, g.idx_heads, g.idx_key, crope, p, s);
            const int n_raw = std::min(p + 1, g.n_swa);
            int n_comp = 0;
            const int* sel = nullptr;
            if (r != 0) {
                const int n_vis = (p + 1) / r;
                if (n_vis > g.idx_top_k) {
                    int* cs = V->sel + (size_t) c * g.idx_top_k;
                    if (Ly.idx_src) {
                        float* sc = V->v41_score + (size_t) c * V->v41_score_n;
                        unsigned char* keep = V->v41_keep + (size_t) c * V->v41_b_n;
                        const bool blocks_here = il == g.cand_layer && n_vis > g.cand_blocks * g.cand_bs;
                        const int refine_cap = blocks_here ? FastState::kV41RefineCap : FastState::kV41RefineCap / 2;
                        if (P.refined)   // (the groups' maxima borrow the column's v41_bscore: candidates() rewrites it)
                            ds::indexer_refined_scores(iq, P.v.idx, iwb + (size_t) t * g.idx_heads, n_vis, g.idx_top_k,
                                                       blocks_here ? g.cand_blocks : 0, sc,
                                                       V->v41_bscore + (size_t) c * V->v41_b_n, V->v41_refine, refine_cap, s);
                        if (!V->v41_window)
                            ds::indexer_scores(iq, P.v.idx, iwb + (size_t) t * g.idx_heads, g.idx_heads, n_vis, sc, s);
                        if (blocks_here)
                            d41::candidates(sc, n_vis, g.cand_bs, g.cand_blocks, V->v41_bscore + (size_t) c * V->v41_b_n,
                                            V->v41_bsel + (size_t) c * g.cand_blocks, keep, s);
                        // (the compact scores hold -inf outside the column's candidate blocks already - the window
                        //  scorer cleared its rows first: the mask would store what is there, a launch a column)
                        if (il > g.cand_layer && n_vis > g.cand_blocks * g.cand_bs && !(sel_cols_on && P.compact_scored))
                            d41::candidate_mask(sc, n_vis, g.cand_bs, keep, s);
                        if (P.refined) ds::indexer_refined_select(sc, n_vis, g.idx_top_k, cs, V->v41_refine, refine_cap, s);
                        else if (!P.sel_cols) ds::indexer_select(sc, n_vis, g.idx_top_k, cs, s);
                    }
                    n_comp = g.idx_top_k;
                    sel = cs;
                } else {
                    n_comp = n_vis;
                }
            }
            if (!V->v41_window)
                ds::attend(q, P.v.raw, ds_ring_, n_raw, P.v.comp, sel, n_comp, Ly.sinks, g.n_head, D, g.n_rot, rope, p,
                           ob + (size_t) t * HD, s, c, (uint8_t*) oqb + (size_t) t * (HD / 32) * kQ8);
        }
    }
    for (int k = 0; k < np; ++k) {
        const Part& P = parts[k];
        const size_t t0 = (size_t) (P.c0 - tb);
        if (P.sel_cols)
            ds::indexer_batch_select(V->v41_score + (size_t) P.c0 * V->v41_score_n, (int) V->v41_score_n, r, (int) P.p0,
                                     P.n, g.idx_top_k, V->sel + (size_t) P.c0 * g.idx_top_k, g.idx_top_k, s);
        if (V->v41_window && !ds::attend_window(qb + t0 * HD, P.v.raw, ds_ring_, g.n_swa, P.v.comp,
            V->sel + (size_t) P.c0 * g.idx_top_k, g.idx_top_k, r, Ly.sinks, g.n_head, D, g.n_rot, rope,
            (int) P.p0, P.n, ob + t0 * HD, (uint8_t*) oqb + t0 * (HD / 32) * kQ8, V->v41_attn_part, s)) {
            for (int i = 0; i < P.n; ++i) {
                const int c = P.c0 + i, t = c - tb, p = (int) (P.p0 + i), nv = r ? (p + 1) / r : 0;
                ds::attend(qb + (size_t) t * HD, P.v.raw, ds_ring_, std::min(p + 1, g.n_swa), P.v.comp,
                    nv > g.idx_top_k ? V->sel + (size_t) c * g.idx_top_k : nullptr, std::min(nv, g.idx_top_k),
                    Ly.sinks, g.n_head, D, g.n_rot, rope, p, ob + (size_t) t * HD, s, c,
                    (uint8_t*) oqb + (size_t) t * (HD / 32) * kQ8);
            }
        }
    }
    // 5. the grouped output LoRA, every column at once (a group's rows of column t at o + t * HD + gi * gin)
    const int gin = g.n_head / g.o_groups * D;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0 || g.o_groups > gf::kMaxMvJobs) { err = "deepseek41 verify: wo_a type"; return false; }
    gf::MvJob jo[gf::kMaxMvJobs];
    for (int gi = 0; gi < g.o_groups; ++gi)
        jo[gi] = {(const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow,
                  (const uint8_t*) oqb + (size_t) gi * (gin / 32) * kQ8, ob + (size_t) gi * gin,
                  oab + (size_t) gi * g.o_lora, nullptr, 1.0f, Ly.out_a.type, gin, g.o_lora, HD / 32, OL};
    if (!gf::mvn(jo, g.o_groups, T, s)) { err = "deepseek41 verify: wo_a"; return false; }
    gf::quantize_q8_1(oab, oaqb, T * OL, s);
    gf::MvJob jb = {Ly.out_b.q, oaqb, oab, mixer, nullptr, 1.0f, Ly.out_b.type, OL, E};
    if (!gf::mvn(&jb, 1, T, s)) { err = "deepseek41 verify: wo_b"; return false; }
    abl_apply(il, 0, mixer, T, E, s);
    return true;
}

bool Ds41Model::verify_moe(int il, int tb, int T, const std::vector<int32_t>& toks, cudaStream_t s,
                           cudaEvent_t wait_ev, cudaEvent_t done_ev, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Ds41Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FFs = g.n_ff_exp * g.n_shared, k = g.n_exp_used;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    gf::MvJob j[3];
    j[0] = {Ly.router, nullptr, V->x + (size_t) tb * E, V->rlog + (size_t) tb * g.n_expert, nullptr, 1.0f,
            Ly.router_type, E, g.n_expert};   // (as fast_moe: deepseek4's BF16, deepseek41's F32)
    j[1] = {Ly.sh_gate.q, (uint8_t*) V->xq + tb * q8e, nullptr, V->sh_g + (size_t) tb * FFs, nullptr, 1.0f,
            Ly.sh_gate.type, E, FFs};
    j[2] = {Ly.sh_up.q, (uint8_t*) V->xq + tb * q8e, nullptr, V->sh_u + (size_t) tb * FFs, nullptr, 1.0f,
            Ly.sh_up.type, E, FFs};
    // the shared expert's gate/up after the routes, as the token path does (fast_moe, MANTIC_SH_LATE)
    static const bool sh_late = [] {
        const char* v = getenv("MANTIC_SH_LATE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool late = sh_late && FFs > 0;
    if (!gf::mvn(j, late ? 1 : 3, T, s)) { err = "deepseek4 verify: router / shared expert"; return false; }
    const bool lane = F->cpu_plan != 0ull && F->cpu_fmt[(size_t) il].n_ff > 0;
    static const int promote_min = [] {
        const char* v = getenv("MANTIC_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    static const int pf_rank = [] {
        const char* v = getenv("MANTIC_PREFETCH_RANK");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    // every token's route first: the CPU lane has the whole window's RAM-tier experts queued before any wait
    if (wait_ev != nullptr) cudaStreamWaitEvent(s, wait_ev, 0);
    // the expert helper's experts go to the CPU lane's request too (it hands them to the helper GPU, #24)
    const uint8_t* helper_owned = F->expert_helper && F->expert_helper->active && !F->expert_helper->failed ?
                                  F->expert_helper->owned_d : nullptr;
    const unsigned int helper_promote = helper_owned ? expert_helper_promote() : 0u;
    for (int t = tb; t < tb + T; ++t) {
        V->md[(size_t) t].helper_owned = helper_owned;
        V->md[(size_t) t].helper_promote = helper_promote;
    }
    // MANTIC_DS41_WIN_ROUTE_XQ=1: a column's request carries x's q8_1 as the device computed it (the token path's
    // fast_moe does): the iGPU lane's columns call then skips its own quantize launch a column and copies 5.8 KB
    // instead of 20
    static const bool route_xq_on = [] {
        const char* v = getenv("MANTIC_DS41_WIN_ROUTE_XQ");
        return v != nullptr && std::atoi(v) == 1;
    }();
    const bool route_xq = route_xq_on && lane && F->igpu_experts_q != nullptr;
    // MANTIC_DS41_WIN_ROUTE_COLS=1: the columns' routes in one launch (gf::moe_route_cols) - their scores and top-k
    // side by side, their plans a column at a time in column order (the tables, spares and counts one column leaves
    // are what the next one reads, as with a launch a column), their requests' PCIe stores overlapped: the CPU lane
    // has the window's last request a launch after the first instead of T launches after it
    static const bool route_cols_on = [] {
        const char* v = getenv("MANTIC_DS41_WIN_ROUTE_COLS");
        return v != nullptr && std::atoi(v) == 1;
    }();
    bool routed = false;
    if (route_cols_on && T > 1 && (late || FFs == 0) && Ly.tid2eid == nullptr && V->route_turn != nullptr)
        routed = gf::moe_route_cols(V->rlog + (size_t) tb * g.n_expert, Ly.router_bias, g.n_expert, k, g.w_scale,
                                    g.norm_w != 0, il, V->x + (size_t) tb * E, (size_t) E, E, V->md.data() + tb, T,
                                    V->route_turn, s, lane ? F->cpu_plan : 0ull, promote_min, g.gating,
                                    route_xq ? (const void*) ((const uint8_t*) V->xq + (size_t) tb * q8e) : nullptr, q8e);
    if (routed) F->expected += (unsigned) T;
    for (int t = tb; t < tb + T && !routed; ++t) {
        gf::moe_route(V->rlog + (size_t) t * g.n_expert, Ly.router_bias, g.n_expert, k, g.w_scale, g.norm_w != 0, il,
                      V->x + (size_t) t * E, E, V->md[(size_t) t], late ? nullptr : V->sh_g + (size_t) t * FFs,
                      late ? nullptr : V->sh_u + (size_t) t * FFs, g.swiglu_shexp, late ? 0 : FFs,
                      (uint8_t*) V->sh_hq + (size_t) t * (FFs / 32) * kQ8,
                      s, nullptr, nullptr, 0, nullptr, nullptr, 0, lane ? F->cpu_plan : 0ull, promote_min, pf_rank,
                      g.gating, Ly.tid2eid != nullptr ? Ly.tid2eid + (size_t) toks[(size_t) t] * k : nullptr,
                      route_xq ? (const void*) ((const uint8_t*) V->xq + (size_t) t * q8e) : nullptr,
                      tb + T - 1 - t);   // (the columns after
                                    // this one: the CPU lane answers a batched window's columns together)
        ++F->expected;
    }
    if (late) {
        if (!gf::mvn(j + 1, 2, T, s)) { err = "deepseek4 verify: shared expert"; return false; }
        gf::sh_swiglu(V->sh_g + (size_t) tb * FFs, V->sh_u + (size_t) tb * FFs, g.swiglu_shexp, T * FFs,
                      (uint8_t*) V->sh_hq + (size_t) tb * (FFs / 32) * kQ8, s);
    }
    if (F->prof_on) F->mark("vm_route_shexp");
    // ... then each token's resident experts (its own plan and h) ...
    constexpr bool wait_fetch = false;
    // MANTIC_DS4_WIN_COLS (default 1): the columns' resident experts in one gate/up and one down launch (the same
    // blocks as a launch a column: the same sums) - a column's ~4 resident experts a layer left the GPU half idle
    static const bool win_cols = [] {
        const char* v = getenv("MANTIC_DS4_WIN_COLS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // (deepseek41: its SSD reads land in the column's scratch set - a column a set up to 1 + n_scr columns; a longer
    // window keeps each column's experts right after its own fetch)
    const bool cols = win_cols && T > 1 && V->cols_d != nullptr && !F->prof_on && T <= 1 + V->n_scr;
    // (any model: a fetch with no spare left lands in its column's scratch set, so two columns sharing a set would
    // have the later fetch overwrite the earlier one's experts before the batched launches read them - qwen4exp's
    // 5-column MTP windows shared set 3 among columns 3-5 until 2026-10-31; a launch a column reads each in time)
    // MANTIC_DS4_WIN_COLS_CHECK=1: every 16th group of columns also through a launch a column, compared bit by bit
    static const bool cols_chk = getenv("MANTIC_DS4_WIN_COLS_CHECK") != nullptr && std::atoi(getenv("MANTIC_DS4_WIN_COLS_CHECK")) != 0;
    const bool chk = cols && cols_chk && (V->chk_calls++ % 16) == 0;
    if (chk && V->ffn_chk == nullptr && cudaMalloc((void**) &V->ffn_chk, (size_t) kVerifyMax * E * sizeof(float)) != cudaSuccess) {
        err = "deepseek4 verify: the check buffer";
        return false;
    }
    for (int t = tb; t < tb + T; ++t) {
        const gf::MoeDev& md = V->md[(size_t) t];
        float* sh_out = V->sh_out + (size_t) t * E;
        void* hq = (uint8_t*) V->hq + (size_t) t * V->hq_n;
        if (wait_fetch && !F->prof_on) {   // (one launch: gf::moe_wait_fetch, as fast_moe; streamed as its)
            if (F->stream_fetch) gf::moe_wait_fetch(md, E, k, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks);
            else gf::moe_wait_fetch(md, E, k, Ly.blob, s);
        } else {
            gf::moe_wait(md, E, s);
            if (F->prof_on) F->mark("vm_wait");
            if (F->stream_fetch) gf::moe_fetch(md, k, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks);
            else gf::moe_fetch(md, k, Ly.blob, s);
            if (F->prof_on) F->mark("vm_fetch");
        }
        // the next route may find this one's promotions resident: it goes after their copies have landed
        if (done_ev != nullptr && t == tb + T - 1) cudaEventRecord(done_ev, s);
        if (cols) continue;   // (the batched launches below; the check runs these after them)
        gf::moe_gate_up(Ly.gu_type, md, k, E, g.n_ff_exp, g.swiglu_exp, (const uint8_t*) V->xq + (size_t) t * q8e,
                        hq, Ly.sh_down.q, Ly.sh_down.type, (const uint8_t*) V->sh_hq + (size_t) t * (FFs / 32) * kQ8,
                        FFs, sh_out, s);
        if (Ly.sh_down.q != nullptr) abl_apply(il, 1, sh_out, 1, E, s);
        gf::moe_down(Ly.d_type, md, k, E, g.n_ff_exp, Ly.down_off, hq, Ly.sh_down.q != nullptr ? sh_out : nullptr,
                     V->ffn + (size_t) t * E, s);
        if (F->prof_on) F->mark("vm_experts");
    }
    if (cols) {
        const size_t shq = (size_t) (FFs / 32) * kQ8;
        float* sh_out = V->sh_out + (size_t) tb * E;
        void* hq = (uint8_t*) V->hq + (size_t) tb * V->hq_n;
        gf::moe_gate_up_cols(Ly.gu_type, V->cols_d + tb, T, k, E, g.n_ff_exp, g.swiglu_exp,
                             (const uint8_t*) V->xq + (size_t) tb * q8e, q8e, hq, V->hq_n, Ly.sh_down.q, Ly.sh_down.type,
                             (const uint8_t*) V->sh_hq + (size_t) tb * shq, shq, FFs, sh_out, E, s);
        if (Ly.sh_down.q != nullptr) abl_apply(il, 1, sh_out, T, E, s);
        gf::moe_down_cols(Ly.d_type, V->cols_d + tb, T, k, E, g.n_ff_exp, Ly.down_off, hq, V->hq_n,
                          Ly.sh_down.q != nullptr ? sh_out : nullptr, chk ? V->ffn_chk : V->ffn + (size_t) tb * E, E, s);
        if (chk) {   // the same inputs through a launch a column into V->ffn, then the rows compared
            for (int t = tb; t < tb + T; ++t) {
                const gf::MoeDev& md = V->md[(size_t) t];
                float* sh_o = V->sh_out + (size_t) t * E;
                void* hq1 = (uint8_t*) V->hq + (size_t) t * V->hq_n;
                gf::moe_gate_up(Ly.gu_type, md, k, E, g.n_ff_exp, g.swiglu_exp, (const uint8_t*) V->xq + (size_t) t * q8e,
                                hq1, Ly.sh_down.q, Ly.sh_down.type, (const uint8_t*) V->sh_hq + (size_t) t * shq, FFs, sh_o, s);
                if (Ly.sh_down.q != nullptr) abl_apply(il, 1, sh_o, 1, E, s);
                gf::moe_down(Ly.d_type, md, k, E, g.n_ff_exp, Ly.down_off, hq1, Ly.sh_down.q != nullptr ? sh_o : nullptr,
                             V->ffn + (size_t) t * E, s);
            }
            std::vector<float> a((size_t) T * E), b((size_t) T * E);
            cudaMemcpyAsync(a.data(), V->ffn_chk, a.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b.data(), V->ffn + (size_t) tb * E, b.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            for (int t = 0; t < T; ++t) {
                ++V->chk_cols;
                if (std::memcmp(a.data() + (size_t) t * E, b.data() + (size_t) t * E, (size_t) E * sizeof(float)) != 0) ++V->chk_diff;
            }
            if ((V->chk_calls & 1023) == 1)
                std::fprintf(stderr, "deepseek4 verify: column-batched experts checked - %llu columns, %llu differ\n",
                             (unsigned long long) V->chk_cols, (unsigned long long) V->chk_diff);
        }
    }
    // ... and the CPU lane's answers, in request order.  Deferred (F->defer, as fast_ffn): a column's part is
    // written into its streams after the next layer's attention (verify's hc_defer_add) with these write weights,
    // saved now; the trunk's (or this part's) last layer waits for its own
    static const bool hc_cpu_env = [] {   // MANTIC_HC_CPU, as fast_moe's
        const char* v = getenv("MANTIC_HC_CPU");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool hc_cpu = lane && hc_cpu_env && !F->defer && !F->prof_on && il != l1_ - 1 && !abl_full() &&
                        !(g.v41 && F->L[(size_t)il + 1].eng >= 0) && gf::hc_fuses_cpu(E); // (as fast_moe)
    if (F->defer && Ly.moe && il != l1_ - 1) {
        if (lane)
            for (int t = tb; t < tb + T; ++t) gf::copy_floats(V->post_defer + (size_t) t * 8, V->post + (size_t) t * 8, 8, s);
    } else if (hc_cpu) {
        for (int t = tb; t < tb + T; ++t) V->hc_cpu[t] = true;
    } else if (lane) {
        // MANTIC_DS41_WIN_CPU_COLS=1: every column's CPU-lane answer in one launch (gf::moe_cpu_wait_cols: the same
        // adds) - the window's lane call answers the columns together, and a launch a column read them one after
        // another over PCIe
        static const bool cpu_cols_on = [] {
            const char* v = getenv("MANTIC_DS41_WIN_CPU_COLS");
            return v != nullptr && std::atoi(v) == 1;
        }();
        bool one = cpu_cols_on && T > 1 && T <= gf::kMaxWinCols;
        if (one) {
            gf::CpuWaitCols cw;
            for (int t = 0; t < T; ++t) cw.cpu_seq[t] = V->md[(size_t) (tb + t)].cpu_seq;
            one = gf::moe_cpu_wait_cols(cw, T, V->md[(size_t) tb].cpu_ans, E, V->ffn + (size_t) tb * E, (size_t) E, s);
        }
        if (!one)
            for (int t = tb; t < tb + T; ++t) gf::moe_cpu_wait(V->md[(size_t) t], E, V->ffn + (size_t) t * E, s);
        if (F->prof_on) F->mark("vm_cpu_wait");
    }
    abl_out(il, 1, V->ffn + (size_t) tb * E, T, (int) E, s);   // (complete: an edit keeps hc_cpu off)
    if (hc_cpu) V->bg_after[tb] = true;
    else F->bg_drain(s, F->bg_pace);   // the paced promotions' next bytes, as fast_moe
    return true;
}

bool Ds41Model::verify_prepare(std::string& err) {
    if (!verify_ready()) {
        err = "deepseek4 verify: not available (deepseek4 fast path, no MTP / prefetch / lookahead)";
        return false;
    }
    bool ok = true;
    for (Ds41Model* m = this; ok && m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        ok = m->verify_alloc(err);
    }
    cudaSetDevice(dev_);
    return ok;
}

bool Ds41Model::verify(const std::vector<int32_t>& toks, std::string& err, VerifyOutput output) {
    const JointGroup one{seq_cur_, toks.data(), (int) toks.size()};
    return verify_joint(&one, 1, err, nullptr, output);
}

// A window whose columns are runs of several resident sequences - a group each: its sequence and the tokens that go
// through from that sequence's position.  One group of the bound sequence is the draft window (verify).  With more,
// every sequence advances by its own columns and takes its kept ones in at its own spec_rewind; the last group's
// sequence is the bound one afterwards.  failed_group: the group that had no room (nothing has moved: the caller
// goes on without it).
bool Ds41Model::verify_joint(const JointGroup* groups, int n_groups, std::string& err, int* failed_group,
                              VerifyOutput output) {
    const bool need_logits = output != VerifyOutput::state_only;
    const bool need_argmax = output == VerifyOutput::logits_and_argmax;
    if (failed_group != nullptr) *failed_group = -1;
    seq_full_ = false;   // (seq_full(): this window's own answer, whatever fails first)
    int T = 0;
    for (int k = 0; k < n_groups; ++k) T += groups[k].n;
    if (n_groups < 1 || T < 1 || T > kVerifyMax) {
        err = "deepseek4 verify: 1.." + std::to_string(kVerifyMax) + " tokens";
        return false;
    }
    for (int k = 0; k < n_groups; ++k) {
        bool distinct = groups[k].n >= 1 && groups[k].toks != nullptr && groups[k].seq >= 0 && groups[k].seq < n_seqs_;
        for (int j = 0; distinct && j < k; ++j) distinct = groups[j].seq != groups[k].seq;
        if (!distinct) {
            err = "deepseek41 verify: a joint window takes one run each of distinct resident sequences";
            return false;
        }
        for (int j = 0; j < groups[k].n; ++j)
            if (groups[k].toks[j] < 0) {   // an image row (prefill_image_row): only the prompt path reads them
                err = "deepseek41 verify: an image row reached a verify window";
                return false;
            }
    }
    if (!verify_ready()) {
        err = "deepseek4 verify: not available (deepseek4 fast path, no MTP / prefetch / lookahead)";
        return false;
    }
    // every group's sequence has room for its columns before anything is queued (an extent that has to move is
    // moved here, while nothing reads it)
    // A later group can reclaim slack from an earlier one before pos_ advances.
    // Pin the entire pending write, including the open pair, through this pass.
    int64_t pending[kSeqs] = {};
    for (int k = 0; k < n_groups; ++k) {
        const int seq = groups[k].seq;
        std::string why;
        if (!seq_bind(seq)) why = "verify: sequence binding failed";
        else if (pos_ + groups[k].n > max_ctx_) why = "deepseek4 verify: the window exceeds max_ctx";
        else {
            pending[seq] = pos_ + groups[k].n + 1;
            if (!seq_ensure(pending[seq], why, true, pending) && why.empty()) why = "verify: sequence allocation failed";
        }
        if (!why.empty()) {
            err = why;
            if (failed_group != nullptr) *failed_group = k;
            return false;
        }
    }
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->verify_alloc(err)) return false;
    }
    cudaSetDevice(dev_);
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Ds41Geometry& g = g_;
    cudaStream_t s = F->cs;
    // the window's kind: MANTIC_DS4_SPEC_PIPE=1 pipelined, 0 batched (2: pipelined on one stream, debug), auto: the
    // faster on this machine - the first windows alternate, 3 of each, then the kind with the lower median time a token
    // stays.  Unset: auto on HIP, pipelined on NVIDIA (the timing is not checked on an NVIDIA card yet).  An RTX 5090 +
    // iGPU lane: pipelined (90 against 73 tok/s on swe-bench prompts).  An AI PRO R9700 + iGPU lane: batched (2-token
    // windows 30.6 against 44.5 ms, swe-bench 6 tasks 42 -> 46-50 tok/s) - HIP put every stream in one hardware queue,
    // so the pipelined window's tokens ran one after another, each reading the dense weights
    static const int pipe_env = [] {
        const char* v = getenv("MANTIC_DS4_SPEC_PIPE");
        if (v != nullptr) return std::strcmp(v, "auto") == 0 ? -1 : std::atoi(v);
        return 1;
    }();
    bool timed = pipe_env < 0 && V->pipe_choice[T] < 0 && T > 1 && !F->prof_on && !g.v41 && !g.qwen35();
    const bool use_pipe = g.v41 || g.qwen35() ? false   // (deepseek41, qwen35moe: the batched window)
                        : pipe_env >= 0 ? pipe_env != 0
                        : V->pipe_choice[T] >= 0 ? V->pipe_choice[T] != 0
                        : V->ms_pipe[T].size() <= V->ms_batch[T].size();   // (timing: alternate a width, pipelined first)
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        auto* VM = (VerifyBuf*) m->vb_;
        VM->pipe_now = use_pipe;
        timed = timed && VM->pipe;   // (no scratch slots: every window is batched)
    }
    // the columns: each group's run from its sequence's position, which advances over them (DSpark: the kept columns
    // go into that sequence's context at its spec_rewind)
    std::vector<int32_t> toks((size_t) T);
    int64_t col_pos[kVerifyMax];
    int col_seq[kVerifyMax];
    V->runs.clear();
    for (int k = 0, c = 0; k < n_groups; c += groups[k].n, ++k) {
        seq_bind(groups[k].seq);
        dspark_settle();
        V->runs.push_back(VerifyBuf::Run{c, groups[k].n, groups[k].seq, pos_});
        for (int t = 0; t < groups[k].n; ++t) {
            toks[(size_t) (c + t)] = groups[k].toks[t];
            col_pos[c + t] = pos_ + t;
            col_seq[c + t] = groups[k].seq;
        }
        dspark_window(pos_, groups[k].n, c);
        pos_ += groups[k].n;
    }
    const int64_t p0 = V->runs[0].p0;
    const bool gp = F->gap_on && split_next_ == nullptr;   // (as the token path: one device's events)
    if (gp) {
        cudaEventRecord(F->ev_g0, s);
        if (F->gap_live)
            F->gap_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - F->t_ready).count();
    }
    // between windows (every device idle): finished promotions go live in the device tables
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    const auto t0 = std::chrono::steady_clock::now();
    // MANTIC_DS4_WIN_TIMING=1 (investigation): the host's time a window - to the layers' first launch, the launches,
    // the wait for the device - as means every 32 windows
    static const bool win_timing = getenv("MANTIC_DS4_WIN_TIMING") != nullptr && std::atoi(getenv("MANTIC_DS4_WIN_TIMING")) != 0;
    static double wt_pre = 0.0, wt_eng = 0.0, wt_launch = 0.0, wt_wait = 0.0;
    static int wt_n = 0;
    auto wt_mark = std::chrono::steady_clock::now();
    const auto wt_lap = [&](double& acc) {
        const auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - wt_mark).count();
        wt_mark = now;
    };
    // ---- the embedding rows -> each token's 4 streams (the first part's columns)
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "deepseek4 verify: no embedding dequantizer";
        return false;
    }
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E;
    if (F->emb_tab_d != nullptr) {
        for (int t = 0; t < T; ++t) V->tok_in_h[t] = toks[(size_t) t];
        gf::embed_rows_q(pack_emb_type_, F->emb_tab_d, V->tok_in_d, T, g.n_embd, V->emb, s);
    } else {
        for (int t = 0; t < T; ++t)
            tt->to_float(pack_emb_src_ + (size_t) toks[(size_t) t] * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd),
                         V->emb_h + (size_t) t * E, g.n_embd);
        if (!fast::cuda_ok(cudaMemcpyAsync(V->emb, V->emb_h, (size_t) T * E * sizeof(float),
                                           cudaMemcpyHostToDevice, s), "verify embeddings", err)) return false;
    }
    abl_res(V->emb, T, (int) E, s);
    for (int t = 0; t < T; ++t) {
        gf::embed_streams(V->emb + (size_t)t * E, V->R + (size_t)t * 2 * HCE, g.n_embd, s);
    }

    { // every column's Engram rows (read while the embedding runs), layer 0's one-hot pre
        // The attention read consumes the second half of each row and overwrites the first.
        static constexpr auto onehot = [] {
            std::array<float, kVerifyMax * 8> rows{};
            for (int t = 0; t < kVerifyMax; ++t) rows[t * 8 + 4] = 1.0f;
            return rows;
        }();
        if (!fast::cuda_ok(cudaMemcpyAsync(V->v41_pre, onehot.data(), (size_t) T * 8 * sizeof(float),
                                           cudaMemcpyHostToDevice, s), "verify stream weights", err)) return false;
        wt_lap(wt_pre);
        if (!dsv41_engram_window(toks.data(), p0, T, err, n_groups > 1 ? col_pos : nullptr,
                                 n_groups > 1 ? col_seq : nullptr))
            return false;
        wt_lap(wt_eng);
    }

    if (gp) {
        cudaEventRecord(F->ev_gs, s);
        F->gap_emb += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // ---- the parts in order (one part: this one's layers and the head)
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        m->pos_ = pos_;
        ((VerifyBuf*) m->vb_)->T = T;
        if (!m->verify_part_v41(toks, p0, err, need_logits, need_argmax)) return false;
    }
    wt_lap(wt_launch);
    cudaSetDevice(dev_);
    // The drafter's expert uploads (chosen by the draft that proposed this window): their staging copies are host
    // work, ~1.6 ms an expert.  Here they run under the window, which the host only waits for; after it (where the
    // decode loop calls dspark_upload - a no-op then) they held every window's step ~0.9 ms.
    dspark_upload();
    const Ds41Model* tail = verify_tail();
    auto* VT = (VerifyBuf*) tail->vb_;
    if (gp) cudaEventRecord(F->ev_ge[F->gap_par], s);
    const auto tw = std::chrono::steady_clock::now();
    cudaError_t done;
    while ((done = cudaEventQuery(VT->done)) == cudaErrorNotReady) {
        if (F->token_spin) fast::cpu_relax(); else std::this_thread::yield();
    }
    if (!fast::cuda_ok(done, "deepseek4 verify completion", err)) return false;
    if (g.v41 && !V->detail_path.empty()) {
        FILE* fp = std::fopen(V->detail_path.c_str(), "a");
        if (!fp) { err = "deepseek41 verify: cannot open timing output"; return false; }
        V->detail.collect(true, [&](const auto& span, double ms, bool valid) {
            std::fprintf(fp, "{\"phase\":\"%s\",\"layer\":%d,\"position\":%lld,\"rows\":%d,"
                             "\"ms\":%.9g,\"valid\":%s,\"legacy_profiler\":%s}\n",
                         span.name, span.layer, (long long)span.position, span.rows, ms,
                         valid ? "true" : "false", F->prof_on ? "true" : "false");
        });
        const bool failed = std::ferror(fp) != 0;
        const int close_result = std::fclose(fp);
        if (failed || close_result) { err = "deepseek41 verify: cannot write timing output"; return false; }
    }
    if (win_timing) {
        wt_lap(wt_wait);
        if (++wt_n % 32 == 0)
            std::fprintf(stderr, "deepseek4 verify timing: %d windows, a window: %.2f ms to the layers (Engram rows %.2f), "
                                 "%.2f ms launching them, %.2f ms waiting for the device\n", wt_n, wt_pre / wt_n,
                         wt_eng / wt_n, wt_launch / wt_n, wt_wait / wt_n);
    }
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->fast_->route_ok(err)) return false;
    if (gf::launch_errors() > 0) {
        err = "deepseek4 verify: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    F->ms += wms;
    if (timed) {   // (the window kind still being timed: 3 of each at one width decide)
        (use_pipe ? V->ms_pipe[T] : V->ms_batch[T]).push_back(wms);
        if (V->ms_pipe[T].size() >= 3 && V->ms_batch[T].size() >= 3) {
            const auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double mp = median(V->ms_pipe[T]), mb = median(V->ms_batch[T]);
            V->pipe_choice[T] = mp <= mb ? 1 : 0;
            std::fprintf(stderr, "deepseek4 verify: the %s window here at %d columns (%.1f ms against %.1f %s) - kept "
                                 "(MANTIC_DS4_SPEC_PIPE=0 batched, 1 pipelined)\n",
                         V->pipe_choice[T] ? "pipelined" : "batched", T, std::min(mp, mb), std::max(mp, mb),
                         V->pipe_choice[T] ? "batched" : "pipelined");
        }
    }
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_->prof_on) {
            cudaSetDevice(m->dev_);
            m->fast_->collect();
        }
    cudaSetDevice(dev_);
    VT->has_argmax = need_argmax;
    last_tok_ = need_argmax ? VT->tok_h[T - 1] : -1;
    if (!need_logits) VT->T = 0;  // no rows for verify_logits or verify_samples
    if (gp) fast_gap_mark(tw);
    return true;
}

// deepseek41's window (one part, the batched kind): fast_layers' V4.1 layer loop with the columns side by side -
// an Engram layer writes the previous FFN alone, adds the column's rows, then reads without a write; the reads
// collapse with the previous sublayer's pre (each column's pair of buffers, layer 0's one-hot set by verify); then
// the last write half, the head's collapse with the last FFN's pre, the output rows of every column at once and each
// column's argmax
bool Ds41Model::verify_part_v41(const std::vector<int32_t>& toks, int64_t p0, std::string& err,
                                  bool need_logits, bool need_argmax) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Ds41Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T;
    V->detail.reset();
    const auto begin = [&](const char* phase, int layer) {
        return V->detail.begin(!V->detail_path.empty(), phase, "verify", layer, p0, T, s);
    };
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E, q8e = (E / 32) * kQ8;
    std::vector<float*> Rc((size_t) T), Ro((size_t) T);
    for (int t = 0; t < T; ++t) {
        Rc[(size_t) t] = V->R + (size_t) t * 2 * HCE;
        Ro[(size_t) t] = Rc[(size_t) t] + HCE;
    }
    // column t's read (without a CPU-lane answer: hc_read adds that)
    const auto hc_args = [&](int il, int t, const float* block_out, bool attn) {
        const auto& Ly = F->L[(size_t) il];
        float* pp = V->v41_pre + (size_t) t * 8;   // [0, 4) the attention side's pre, [4, 8) the FFN side's
        gf::HcArgs h;
        h.block_out = block_out;
        h.R_old = Rc[(size_t) t];
        h.R_new = Ro[(size_t) t];
        h.post_in = V->post + (size_t) t * 8;
        h.comb_in = V->comb + (size_t) t * 16;
        h.pre = attn ? pp : pp + 4;
        h.pre_use = attn ? pp + 4 : pp;
        h.post = V->post + (size_t) t * 8;
        h.comb = V->comb + (size_t) t * 16;
        h.w_fn = attn ? Ly.hc_attn_fn : Ly.hc_ffn_fn;
        h.w_scale = attn ? Ly.hc_attn_scale : Ly.hc_ffn_scale;
        h.w_base = attn ? Ly.hc_attn_base : Ly.hc_ffn_base;
        h.norm_w = attn ? Ly.attn_norm : Ly.ffn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = V->x + (size_t) t * E;
        h.xq = (uint8_t*) V->xq + (size_t) t * q8e;
        h.part = V->hpart + (size_t) t * V->hpart_n;
        h.counter = V->hcnt + (size_t) t * 16;
        return h;
    };
    const auto hc_read = [&](int il, int t, const float* block_out, bool attn) {
        gf::HcArgs h = hc_args(il, t, block_out, attn);
        if (attn && block_out != nullptr && V->hc_cpu[t]) {   // the column's last MoE answer, added here
            h.cpu_seq = V->md[(size_t) t].cpu_seq;
            h.cpu_ans = V->md[(size_t) t].cpu_ans;
            V->hc_cpu[t] = false;
        }
        gf::hc(h, s);
        if (block_out != nullptr) std::swap(Rc[(size_t) t], Ro[(size_t) t]);
        if (attn && V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(s, F->bg_pace);
        }
    };
    // MANTIC_DS41_WIN_HC_COLS=1: a read of every column in one launch (gf::hc_cols: the blocks T launches would run,
    // a column each - the same sums) instead of a launch a column.  The reads share nothing but the weights, and they
    // were 2 T launches a layer of ~18 us each.  block_out0: column 0's rows (column t's E floats on), or null.
    // Falls back to a launch a column when the columns' buffers are not a stride apart, a column has a CPU-lane
    // answer to add, or gf::hc_cols does not serve the launch.
    static const bool hc_cols_on = [] {
        const char* v = getenv("MANTIC_DS41_WIN_HC_COLS");
        return v != nullptr && std::atoi(v) == 1;
    }();
    const auto hc_read_all = [&](int il, const float* block_out0, bool attn) {
        bool one = hc_cols_on && T > 1;
        for (int t = 0; one && t < T; ++t)
            one = Rc[(size_t) t] == Rc[0] + (size_t) t * 2 * HCE && Ro[(size_t) t] == Ro[0] + (size_t) t * 2 * HCE &&
                  !(attn && block_out0 != nullptr && V->hc_cpu[t]);
        if (one) {
            gf::HcColStrides cs;
            cs.block_out = E;
            cs.R = 2 * HCE;
            cs.post = 8;
            cs.comb = 16;
            cs.pre = 8;
            cs.x = E;
            cs.xq = q8e;
            cs.part = V->hpart_n;
            cs.counter = 16;
            one = gf::hc_cols(hc_args(il, 0, block_out0, attn), cs, T, s);
        }
        if (!one) {
            for (int t = 0; t < T; ++t)
                hc_read(il, t, block_out0 != nullptr ? block_out0 + (size_t) t * E : nullptr, attn);
            return;
        }
        for (int t = 0; t < T; ++t) {
            if (block_out0 != nullptr) std::swap(Rc[(size_t) t], Ro[(size_t) t]);
            if (attn && V->bg_after[t]) {
                V->bg_after[t] = false;
                F->bg_drain(s, F->bg_pace);
            }
        }
    };
    // MANTIC_PROF (as the token path's): the window's phases, marked v<T>_*
    const bool prof = F->prof_on;
    static std::vector<std::string> names;   // (mark keeps the pointer)
    if (prof && names.empty())
        for (int n = 1; n <= kVerifyMax; ++n)
            for (const char* ph : {"hc_attn", "attn", "hc_ffn", "moe", "head"}) names.push_back("v" + std::to_string(n) + "_" + ph);
    const auto mark = [&](int ph) { if (prof) F->mark(names[(size_t) (T - 1) * 5 + ph].c_str()); };
    if (prof) F->mark("v_start");
    for (int t = 0; t < kVerifyMax; ++t) V->hc_cpu[t] = V->bg_after[t] = false;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        auto span = begin("hc_attn", il);
        // An Engram layer first writes the previous FFN alone and adds each column's rows (a column's own buffers
        // only), then every column reads without a write; the other layers' reads carry the write.
        bool wrote = il != l0_;
        if (Ly.eng >= 0) {
            for (int t = 0; t < T; ++t) {
                if (il != l0_) {   // (verify_moe leaves no answer for a read before an Engram layer)
                    gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8,
                                V->comb + (size_t) t * 16, g.n_embd, Ro[(size_t) t], s);
                    std::swap(Rc[(size_t) t], Ro[(size_t) t]);
                }
                if (!dsv41_engram_window_add(il, t, Rc[(size_t) t], err)) return false;
                abl_res(Rc[(size_t) t], g.hc, g.n_embd, s);   // (Engram's rows are a residual write too)
            }
            wrote = false;
        }
        hc_read_all(il, wrote ? V->ffn : nullptr, true);
        mark(0);
        V->detail.end(span, s);
        span = begin("attn", il);
        if (!verify_attn_v41(il, p0, 0, T, s, err)) return false;
        mark(1);
        V->detail.end(span, s);
        span = begin("hc_ffn", il);
        if (dsp_ != nullptr && il > l0_)   // DSpark's features: the layer before's output, each column's
            for (int t = 0; t < T; ++t) dspark_capture(il - 1, Rc[(size_t) t], t, s);
        abl_out(il, 0, V->mixer, T, (int) E, s);
        hc_read_all(il, V->mixer, false);
        mark(2);
        V->detail.end(span, s);
        span = begin("moe", il);
        if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) return false;
        mark(3);
        V->detail.end(span, s);
    }
    auto head_span = begin("head", l1_ - 1);
    for (int t = 0; t < T; ++t) {   // (verify_moe leaves no answer past the last layer; the check is for safety)
        if (V->hc_cpu[t]) {
            gf::moe_cpu_wait(V->md[(size_t) t], g.n_embd, V->ffn + (size_t) t * E, s);
            V->hc_cpu[t] = false;
        }
        if (V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(s, F->bg_pace);
        }
    }
    // Prompt continuations commit KV and drafter features but never sample
    // these rows. Complete outstanding expert work before skipping the head.
    if (!need_logits) {
        V->detail.end(head_span, s);
        return fast::cuda_ok(cudaEventRecord(V->done, s), "verify prompt completion", err);
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "deepseek41 verify: output_norm.weight"; return false; }
    for (int t = 0; t < T; ++t) {
        gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16,
                    g.n_embd, Ro[(size_t) t], s);
        // the last sublayer (layer n-1's FFN) wrote its pre into the column's FFN-side buffer
        d41::head_prep(Ro[(size_t) t], V->v41_pre + (size_t) t * 8 + 4, nw->second, g.norm_eps, g.n_embd,
                       V->head_x + (size_t) t * E, (uint8_t*) V->head_xq + (size_t) t * q8e, s);
    }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (gf::mvn_supported(ow.type)) {
        if (!gf::mvn(&o, 1, T, s)) { err = "deepseek41 verify: output head"; return false; }
    } else {
        for (int t = 0; t < T; ++t) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) V->head_xq + (size_t) t * q8e;
            ot.xf = V->head_x + (size_t) t * E;
            ot.y = V->logits + (size_t) t * g.n_vocab;
            if (!gf::mv(&ot, 1, s)) { err = "deepseek41 verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    if (need_argmax && F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else if (need_argmax) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        if (!fast::cuda_ok(cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s),
                           "verify argmax", err)) return false;
    }
    mark(4);
    V->detail.end(head_span, s);
    return fast::cuda_ok(cudaEventRecord(V->done, s), "verify completion event", err);
}

int Ds41Model::verify_argmax(int i) const {
    const auto* V = (const VerifyBuf*) verify_tail()->vb_;
    return V != nullptr && V->has_argmax && i >= 0 && i < V->T ? V->tok_h[i] : -1;
}

bool Ds41Model::verify_logits(int i, std::vector<float>& out, std::string& err) {
    const Ds41Model* tail = verify_tail();
    auto* V = (VerifyBuf*) tail->vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "deepseek4 verify: no such column";
        return false;
    }
    cudaSetDevice(tail->dev_);
    out.resize((size_t) g_.n_vocab);
    const bool ok = cudaMemcpy(out.data(), V->logits + (size_t) i * g_.n_vocab, out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaSetDevice(dev_);
    if (!ok) {
        err = "deepseek4 verify: logits copy";
        return false;
    }
    return true;
}

int Ds41Model::verify_sample(int i, mantic::kernels::SamplerParams& sp, std::string& err) {
    Ds41Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    auto* V = (VerifyBuf*) tail->vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "deepseek4 verify: no such column";
        return -1;
    }
    if (sp.greedy && V->has_argmax) return V->tok_h[i];
    cudaSetDevice(tail->dev_);
    const int tok = tail->fast_sample(sp, err, V->logits + (size_t) i * g_.n_vocab);
    cudaSetDevice(dev_);
    return tok;
}

// (col0, n: the rows of a joint window's group - its columns from col0; their draws count from sp.counter as a
//  window of their own would.  n < 0: every row from col0.)
bool Ds41Model::verify_samples(const mantic::kernels::SamplerParams& sp, std::vector<int32_t>& out, std::string& err,
                               std::vector<float>* info, int col0, int n) {
    constexpr int NI = mantic::kernels::SAMPLE_INFO;
    Ds41Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    auto* V = (VerifyBuf*) tail->vb_;
    if (!V || V->T < 1 || V->T > kVerifyMax) { err = "verify samples: no window"; return false; }
    if (n < 0) n = V->T - col0;
    if (col0 < 0 || n < 1 || col0 + n > V->T) { err = "verify samples: no such columns"; return false; }
    out.resize((size_t) n);
    if (info != nullptr) {   // (rank -1: not known - a greedy window, or one whose draws are not recorded)
        info->assign((size_t) n * NI, 0.0f);
        for (int t = 0; t < n; ++t) (*info)[(size_t) t * NI + 2] = -1.0f;
    }
    if (sp.greedy && V->has_argmax) { std::copy(V->tok_h + col0, V->tok_h + col0 + n, out.begin()); return true; }
    cudaSetDevice(tail->dev_);
    FastState* F = tail->fast_;
    // The pinned token allocation has 64 entries. Leave the greedy results
    // intact: verify_argmax remains valid even after a sampled window.
    int* result = V->tok_h + 16 + col0;
    // (how each row's draw fell: the allocation's last 32 words, kVerifyMax rows of SAMPLE_INFO floats, host-mapped)
    static_assert(32 + kVerifyMax * NI <= 64, "the window's token page holds its rows' draw info");
    float* info_h = info != nullptr && F->zero_copy ? (float*) (V->tok_h + 32) + (size_t) col0 * NI : nullptr;
    if (!mantic::kernels::sample_tokens(V->logits + (size_t) col0 * g_.n_vocab, n, (int) g_.n_vocab, nullptr, 0, sp,
                                   F->zero_copy ? V->tok_hd + 16 + col0 : V->tok + col0, F->cs,
                                   info_h != nullptr ? (float*) (V->tok_hd + 32) + (size_t) col0 * NI : nullptr)) {
        err = "verify sampler launch failed";
        cudaSetDevice(dev_);
        return false;
    }
    cudaError_t copy = cudaSuccess;
    if (!F->zero_copy)
        copy = cudaMemcpyAsync(result, V->tok + col0, (size_t) n * sizeof(int), cudaMemcpyDeviceToHost, F->cs);
    const cudaError_t done = cudaStreamSynchronize(F->cs);
    bool ok = fast::cuda_ok(copy, "verify sample copy", err) &&
              fast::cuda_ok(done, "verify sample window", err) && F->route_ok(err);
    if (ok && gf::launch_errors() != 0) { err = "verify sample window: kernel launch failure"; ok = false; }
    if (ok) std::copy(result, result + n, out.begin());
    if (ok && info_h != nullptr) std::copy(info_h, info_h + (size_t) n * NI, info->begin());
    cudaSetDevice(dev_);
    return ok;
}

}  // namespace mantic::core
