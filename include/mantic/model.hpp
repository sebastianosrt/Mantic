// DS4.1 runner for the CUDA trunk and HIP expert lane.
// Model state, Engram history and speculative windows persist between calls.
#pragma once

#include "artifact/gguf_reader.hpp"
#include "kernels/cpu/native_expert.hpp"
#include "kernels/cuda/sampler.hpp"
#include "../../src/core/elastic.hpp"
#include "../../src/core/seq_arena.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

namespace mantic::core {
namespace execution_pack { class Reader; }
class DeviceMap;   // src/core/device_map.hpp

namespace engram_detail { struct CudaProfile; }

/// One served weight: F32 (dequantized at load) or a ggml-quantized row tensor uploaded RAW to
/// VRAM and dotted by the device MMVQ.  type 0 = F32.
struct WSlot {
    const float* f32 = nullptr;
    int type = 0;
    const void* q = nullptr;
    int64_t n_in = 0, n_out = 0;
};

/// DS4.1 metadata and dimensions used by the CUDA coordinator.
struct Ds41Geometry {
    int n_embd = 4096, n_layers = 45, n_head = 64, n_vocab = 154880;
    int nextn = 0;                     // NextN/MTP layers counted INSIDE block_count (unsloth
                                       // ships 46 with nextn 1); tensors of blk.{n_layers}+ are
                                       // skipped at load and MTP stays deferred
    std::vector<int> n_head_kv;        // 0 marks a KDA layer
    int q_lora = 1536, kv_lora = 512, qk_nope = 256, v_head = 256;
    int kda_head_dim = 128, d_conv = 4;
    float kda_lb = -5.0f;
    int idx_heads = 32, idx_key = 128, idx_top_k = 2048, idx_kpool = 4;
    int idx_select_tail = 1;
    std::vector<int> indexer_full;     // per layer; the arch allows a non-full DSA layer to reuse
                                       // the previous full layer's selection (prev_sel) - this
                                       // runner implements full indexers only and REFUSES the rest
    int hc = 4, sinkhorn_iters = 20;
    float hc_eps = 1e-6f, norm_eps = 1e-5f;
    int n_expert = 288, n_exp_used = 8, n_ff_exp = 2048, n_shared = 1, n_ff_dense = 12288, dense_lead = 3;
    float w_scale = 1.0f;
    int norm_w = 1;
    float swiglu_exp = 10.0f, swiglu_shexp = 10.0f;

    // ---- deepseek4 (DeepSeek V4 Flash, docs/deepseek4/SPEC.md): the same mHC residual, MoE tiers and shared expert,
    // a different attention mixer (a 512-wide K=V row with sliding window + compressed rows, sinks, partial RoPE),
    // sqrt(softplus) routing with hash-routed first layers, a gated hyper-connection head
    static constexpr int arch = 1; // DS4.1 attention family
    int head_dim = 512, n_rot = 64, n_swa = 128;
    std::vector<int> comp_ratio;       // per layer: 0 (window only), 4 (CSA: + indexer top-k), 128 (HCA)
    float rope_base = 10000.0f, comp_rope_base = 160000.0f;
    float yarn_factor = 16.0f, yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f;
    int yarn_orig_ctx = 65536;
    int o_groups = 8, o_lora = 1024;
    int hash_layers = 3;
    int gating = 0;                    // the router's probability: 0 sigmoid, 1 sqrt(softplus)
    // ---- deepseek41 (DeepSeek V4.1 Flash, worklog 2026-10-18_deepseek41-spec.md): arch stays 1 (the deepseek4 path)
    // with these differences: ratios 1/2 (rows of 1 or 2 tokens, no overlap / APE), four KV-source layers owning the
    // compressed caches that the layers after them read (kv_slot), index sources computing the top-k that the layers
    // after them reuse, the candidate blocks, Engram on two layers, the hyper-connections' pre lagging one sublayer,
    // no hash layers, no per-head q norm, no output_hc head
    static constexpr bool v41 = true;
    std::vector<int> kv_slot;          // per layer: the compressed cache it reads (0..3), -1 = window only
    std::vector<char> kv_src;          // per layer: it computes (owns) slot kv_slot's rows and index keys
    std::vector<char> idx_src;         // per layer: it computes the top-k (readers reuse the last one's)
    std::vector<int> eng_slot;         // per layer: Engram table 0 / 1, -1 = none
    int cand_layer = 20, cand_blocks = 2048, cand_bs = 8;
    bool dsv4() const { return arch == 1; }
    int ratio(int il) const { return il < (int) comp_ratio.size() ? comp_ratio[(size_t) il] : 0; }
    static bool from_gguf_dsv41(const mantic::GgufFile& g, Ds41Geometry& out, std::string& err);
    // Immutable legacy selectors in shared sizing expressions. Other architectures cannot be enabled.
    static constexpr bool qwen35() { return false; }
    static constexpr bool q4x = false;

    int d_inner() const { return kda_head_dim * n_head; }
    int top_pools_max() const { return idx_top_k / idx_kpool; }
    int n_sel_max() const { return idx_top_k + (idx_select_tail ? idx_kpool - 1 : 0); }
    bool is_recr(int il) const { return n_head_kv[(size_t) il] == 0; }

    static bool from_gguf(const mantic::GgufFile& g, Ds41Geometry& out, std::string& err);
};

/// The routing profile's counts ("layer c0 c1 ..." by expert id, tools/expert_prior.py): the pack's
/// expert_counts.txt, else MANTIC_PRIOR=<file> (the server points it at Abyss's shipped profile for a model it has
/// one for - data/expert_counts/ - when the pack has none)
std::string expert_counts_path(const std::string& pack_dir);

class Ds41Model {
public:
    Ds41Model();
    ~Ds41Model();
    Ds41Model(const Ds41Model&) = delete;
    Ds41Model& operator=(const Ds41Model&) = delete;

    /// Load the owned quantized DS4.1 pack and allocate capacity for max_ctx tokens.
    /// Only CUDA device 0 and the complete trunk are supported; the HIP lane owns experts.
    bool load_pack(const std::string& pack_dir, int64_t max_ctx, std::string& err, int dev = 0, int l0 = 0,
                   int l1 = 0);
    /// Reject legacy layer splitting and load the fixed hardware profile.
    bool load_pack_env(const std::string& pack_dir, int64_t max_ctx, std::string& err,
                       const std::string& layer_split = "");
    static constexpr int kMaxParts = 16;
    bool fast() const { return fast_ != nullptr; }
    /// Skip the per-token logits download (the driver samples on the device).
    void set_host_logits(bool on) { host_logits_ = on; }
    /// Live counters of the fast path (both halves summed), for the driver's STAT lines.
    struct FastStats {
        uint64_t tokens = 0, hits = 0, misses = 0, miss_layers = 0;
        uint64_t ram_hits = 0, disk_reads = 0, promotions = 0, cpu_experts = 0;
        double ms = 0, miss_ms = 0, disk_ms = 0, cpu_ms = 0;
        int64_t pool_slots = 0, pool_used = 0, ram_slots = 0, ram_used = 0;
        double pool_gb = 0, ram_gb = 0;
        uint64_t mirror_b0 = 0, mirror_b1 = 0;   // expert bytes read from the shards' drive / the mirror (MANTIC_MIRROR)
    };
    FastStats fast_stats(bool occupancy = true) const;
    /// The run's facts for the server's INFO line (Abyss Terminal): the lane that computes the RAM tier's experts
    /// ("cpu" / "igpu" / "off"), the drafter ("dspark" / "none"), expert deferral, a shard mirror, an expert helper
    /// card.
    const char* lane_kind() const;
    const char* drafter_kind() const;
    bool defer_on() const;
    bool mirror_configured() const;
    bool helper_configured() const;
    void gap_report();   // MANTIC_GAP_PROF=1: prints and resets the between-tokens profile (nothing otherwise)
    /// The CPU LANE (a decode's RAM-tier experts): the share of them copied over PCIe to the GPU instead of computed
    /// on the CPU - 0: the CPU takes every one, 1: none (of f such experts in a route, f - round(share f) go to the
    /// CPU).  pcie_share(): the split in use, as a share; set_pcie_share(s): this split from the next token on, s < 0
    /// the one the engine started with (MANTIC_PCIE_SHARE, else measured at start).  cpu_lane_threads(): the
    /// threads taking its jobs; set_cpu_lane_threads(n): at most n of the pool's, n <= 0 all of them.  Both are for
    /// setup's calibration (per request, no restart); false when this engine has no CPU lane.
    double pcie_share() const;
    bool set_pcie_share(double share);
    // Decode-only optional expert tier; unsupported or failed helpers leave the CPU lane in charge.
    void expert_helper_decode_begin(bool speculative);
    void expert_helper_decode_end();
    // MANTIC_EXPERT_HELPER_RESYNC (#24): the promotions a helper decode held back, run after DONE (not on the clock);
    // `pending` (when given) is asked between rounds: true = the next request is here, stop
    void expert_helper_resync(const std::function<bool()>& pending = {});
    int cpu_lane_threads() const;
    bool set_cpu_lane_threads(int n);
    /// Conversation reuse (the fast path): save the sequence state at the current position - the recurrent KDA
    /// states and conv histories (the DSA caches are append-only, so the position alone restores them) - and
    /// restore it later to continue a prompt that extends the saved one.  false when unsupported.
    bool snapshot_save();
    // the expert usage profile kept between sessions (the warm-up follows it): written after each request
    bool save_usage();
    std::string usage_path() const;
    bool snapshot_restore();
    int64_t snapshot_pos() const { return snap_pos_; }
    /// V4.1 prefixes at complete, canonical prefill chunks. Only the compressed-cache producers
    /// are complete; the window-only layers require rebuild_tail subsequent prefilled positions.
    struct PrefixCheckpoint {
        int64_t position = -1, rebuild_tail = 0;
        int chunk = 0, skip_layer = -1;
        bool complete = false;
    };
    static constexpr size_t kPartialCheckpoints = 7;
    static constexpr size_t kPrefixCheckpoints = kPartialCheckpoints + 4; // recent prompt/decode boundaries; plus ordinary snapshot
    size_t prefix_snapshot_capacity() const { return dsv41_prefix_arena_ ? kPrefixCheckpoints : 0; }
    const PrefixCheckpoint& prefix_snapshot(size_t slot) const { return dsv41_prefix_meta_.at(slot); }
    bool prefix_snapshot_save(size_t slot, const PrefixCheckpoint& checkpoint);
    bool prefix_snapshot_restore(size_t slot);
    bool prefix_snapshot_retain(size_t slot);
    void prefix_snapshots_clear();
    void prefix_snapshots_prune(int64_t position);
    /// RESIDENT SEQUENCES (cache.cu).  The model keeps kSeqs conversations at once, each with everything a sequence
    /// owns: its position, the window rings and pending pairs, its snapshot and prefix checkpoints, Engram's history,
    /// the drafter's context - and its rows of the KV slots, an extent of its own home in the cache's addresses
    /// (src/core/seq_arena.hpp) whose memory comes from the expert pool's tail as the conversation grows and goes
    /// back when it leaves (src/core/elastic.hpp).  One of them is BOUND: every call that reads or advances a sequence
    /// (forward, prefill, verify, the snapshots, reset) works on the bound one, and seq_bind(i) changes which - a few
    /// dozen pointers, no device work.  A prompt that does not extend the bound conversation therefore costs it
    /// nothing: it goes to another sequence (an agent's side request, a second client), and the first one continues
    /// later exactly where it stopped.  Several sequences' tokens go through one window with verify_joint.
    /// One device, the whole trunk, deepseek41, no recurrent layers; any other model has a single sequence.
    static constexpr int kSeqs = 4;
    int seq_count() const { return n_seqs_; }
    int seq_bound() const { return seq_cur_; }
    /// false: sequence i has no device state and none could be allocated (seq_prepare) - nothing has changed.
    bool seq_bind(int i);
    /// Sequence i's own device state exists (its rings, pending pairs, snapshot, checkpoints, drafter context).
    /// The first sequence has it from the load; a further one gets its state here, the first time a conversation
    /// needs it (about 70 MB of the VRAM kept free). false: no VRAM for it.
    bool seq_prepare(int i);
    /// How the conversations' attention-cache rows get their memory, set before the load (mantic.yaml).
    /// dynamic (dynamic_pool: true): nothing is reserved - a conversation's rows take memory from the expert pool's
    /// tail as it grows and give it back when it leaves, every conversation may reach max_context as far as the
    /// card allows, and `positions` is not used.  Otherwise (context_pool): the memory of `positions` (0: one
    /// conversation's max_context) is reserved at the load, before the expert pool is sized, and the conversations
    /// hold that many positions together - the pool and the prompt chunk never change after the load.
    /// context_pool() is what the load made of it.
    /// dynamic_kv sizes each extent and its prefill masks by demand, independently of the backing pool.
    void set_context_pool(int64_t positions, bool dynamic = false, bool dynamic_kv = false) {
        kv_dynamic_ = dynamic_kv;
        pool_ctx_ = positions;
        pool_dynamic_ = dynamic;
    }
    int64_t context_pool() const { return arena_.pool(); }
    bool dynamic_pool() const { return pool_dynamic_; }
    bool dynamic_kv() const { return kv_dynamic_; }
    /// Room for positions [0, end) of the bound sequence, before they are written (the token path, the windows and
    /// the prompt path ask by themselves): its extent grows, the memory under the new rows comes from the expert
    /// pool's tail, and when the sequences in use leave no room seq_make_room is asked to give one up.  false, with
    /// `err`: no room.
    /// pending holds minimum ends for earlier groups in the same verify window.
    bool seq_ensure(int64_t end, std::string& err, bool decode = false, const int64_t* pending = nullptr);
    /// Sequence i's extent cut back to what it holds (after a request: a conversation that went back to an earlier
    /// state, or stopped far short of what was mapped for it); the memory goes back to the expert pool.
    void seq_trim(int i, int64_t keep = 0);
    /// The last seq_ensure failed because the sequences in use left no room (a forward or a window that returned
    /// false for that reason has changed nothing: the caller may end the answer there instead of failing).
    bool seq_full() const { return seq_full_; }
    /// Called when the arena is full: drop a sequence other than `asking` (seq_drop) and return true, or return false.
    /// `need`: the positions the asking sequence must be able to hold (which one to drop depends on how much).
    std::function<bool(int asking, int64_t need)> seq_make_room;
    /// Sequence i holds nothing any more: its extent is free (its memory back in the expert pool), its position 0,
    /// its snapshot and checkpoints gone.  `keep`: the positions a new prompt is about to write there - the extent
    /// keeps the room for them (what seq_ensure would give) instead of handing it back to be asked for again.
    void seq_drop(int i, int64_t keep = 0);
    /// PARKING (cache.cu).  A conversation's state out of a resident sequence, in host memory: its rows of the KV
    /// slots (about 3 KB a position), its window rings and pending pairs, its snapshot and checkpoints, Engram's
    /// history.  A conversation nobody is using then holds neither cache memory nor one of the kSeqs sequences,
    /// and it comes back by a copy instead of being read again.
    struct Parked {
        int64_t pos = 0, snap_pos = -1, used = 0;
        std::array<PrefixCheckpoint, kPrefixCheckpoints> prefix_meta{};
        std::vector<uint8_t> comp[4], idx[4];     // a KV slot's compressed rows and index keys, positions [0, used)
        std::vector<uint8_t> rings;               // every layer's window ring, then the slots' pending pairs
        std::vector<uint8_t> snap;                // the snapshot (empty: none)
        std::vector<uint8_t> checkpoints[kPrefixCheckpoints];   // (empty: that checkpoint holds nothing)
        std::vector<int32_t> hist;                // Engram's history
        size_t bytes() const;
    };
    /// The host bytes seq_park(i) would take; 0: sequence i cannot be parked (it holds nothing, or the model keeps
    /// no checkpoints - without them a conversation has no saved state to come back to).
    size_t seq_park_bytes(int i) const;
    /// Sequence i's conversation into `out`; sequence i then holds nothing (seq_drop).  i is not in use; when it is
    /// the bound one, another sequence takes the binding first.  false, with `err`: nothing has changed.
    bool seq_park(int i, Parked& out, std::string& err);
    /// `in` back into sequence i, which holds nothing; i is the bound sequence afterwards.  It asks for the room
    /// its rows need (seq_ensure: other idle conversations may have to go).  false, with `err`: sequence i holds
    /// nothing and `in` is as it was.
    bool seq_unpark(int i, Parked& in, std::string& err);
    /// What sequence i holds, bound or not.
    int64_t seq_position(int i) const { return i == seq_cur_ ? pos_ : seqs_[(size_t) i].pos; }
    int64_t seq_snapshot_pos(int i) const { return i == seq_cur_ ? snap_pos_ : seqs_[(size_t) i].snap_pos; }
    int64_t seq_used(int i) const;      // the positions it has rows for (its position, snapshot and checkpoints)
    int64_t seq_capacity(int i) const { return arena_.extent(i).cap; }
    /// Runs the engine's sampler on the last forward's logits and returns the picked token id
    /// (-1 + err on failure).  Handles the device bookkeeping: with a split the logits (and the
    /// sampler buffer) live on the tail half's device, where peer reads are not available.
    int sample_token(mantic::kernels::SamplerParams& sp, std::string& err);
    /// How the draw of the last sample_token() fell (mantic::kernels::SAMPLE_INFO floats: the pick's probability,
    /// the draw's margin, the pick's rank, u).  The rank is -1 when it is not known: a greedy pick, or a path that
    /// does not record it.
    const float* sample_info() const { return sample_info_; }
    /// Zeroes R, every KDA state and every DSA cache: the next `forward` starts a fresh sequence.
    void reset();

    /// Appends `tokens` to the current sequence and writes the LAST token's logits (n_vocab f32)
    /// to `logits_out`.  State persists across calls; call `reset` between sequences.
    bool forward(const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err, bool need_argmax = true);
    /// The DEVICE pointer of the last forward()'s logits (n_vocab floats) - for
    /// mantic::kernels::sample_tokens, which is a kernel and takes device memory (see sampler.hpp).
    const float* device_logits() const { return sc_ + sc_logits; }

    /// The position the next token will occupy (tokens consumed since the last reset).
    int64_t position() const { return pos_; }
    const Ds41Geometry& geometry() const { return g_; }
    /// The next decoded token is `tok` instead of the sampled one (once; -1 clears): the serve loop's thinking budget
    /// closes the reasoning block this way inside the running decode - the speculative loop takes it as the truth
    /// for its position, like a rejected draft, so nothing is read again.
    void force_next(int32_t tok) { force_tok_ = tok; }
    int32_t forced(int32_t sampled) {
        const int32_t t = force_tok_ >= 0 ? force_tok_ : sampled;
        if (force_tok_ >= 0) ++forced_taken_;
        force_tok_ = -1;
        return t;
    }
    /// How many forced tokens forced() has handed out so far (the serve loop's record of a close that came late:
    /// taken but not emitted, or never taken).
    uint64_t forced_taken() const { return forced_taken_; }

private:

    Ds41Geometry g_;
    std::map<std::string, const float*> w_;       // name -> device pointer (the weights arena)
    float* w_arena_ = nullptr;
    uint64_t w_arena_bytes_ = 0;                           // (the VRAM report at load)
    // state and scratch arenas (device), carved in load(); see model.cpp for the layout
    float* state_ = nullptr;
    uint64_t state_bytes_ = 0;
    float* sc_ = nullptr;
    uint64_t sc_bytes_ = 0;
    int* d_pos_ = nullptr;                        // the select kernel reads the position on device
    int64_t pos_ = 0;
    int64_t max_ctx_ = 0;
    bool loaded_ = false;

    // per-layer state offsets, in floats into state_ (-1: the layer has no such state)
    std::vector<int64_t> kda_S_, kda_conv_, dsa_lat_, dsa_ik_, dsa_ig_, dsa_pool_;

public:
    // ---- per-weight serving slots (mantic::core::WSlot below): F32 pointers for the
    // dequantized tensors, typed raw pointers for the quantized ones (device MMVQ)
    std::map<std::string, WSlot> ws_map_;
    std::map<std::string, std::string> row_kind_;

    // ---- the layer split (speed): this instance owns layers [l0_, l1_) on device dev_.  When
    // split_next_ is set, step() runs this half, hands the residual over with one 64 KB host hop
    // (peer access is closed on this driver and not needed for a single boundary copy) and lets the
    // next half continue through its own layers (and, if it is the last, the head).
    int l0_ = 0, l1_ = 0;
    int dev_ = 0;
    int n_parts_ = 1;                                      // the devices the layers are split across (the CPU lane's share)
    int part_ = 0;                                         // ... and which of them this one is (0 = the first layers)
    std::vector<int> split_devs_;                          // ... and the CUDA devices of all of them, part by part
    std::unique_ptr<Ds41Model> split_next_;
    std::vector<float> hop_;                               // the boundary residual staging buffer
    int* d_tok_ = nullptr;                                 // the sampler's one-int output, on dev_
    // ---- the cross-token pipeline: with a split and more than one token to feed (a teacher-forced
    // prompt), the next token's first half is queued on device 0 BEFORE the host waits for this
    // token's residual, so half-A(t+1) runs while half-B(t) runs on device 1.
    void* stream_hop_ = nullptr;                           // the residual D2H stream on dev_
    void* ev_a_pipe_ = nullptr, *ev_h_pipe_ = nullptr;
    void* hop_side_ = nullptr;                             // 2x hop floats on dev_ (the end-copy slots)
    void* ev_h2d_[2] = {nullptr, nullptr};                 // dev1-side H2D completion, per host slot

    // ---- the pack (set by load_pack; empty when load()ing a plain F32 GGUF)
    bool pack_ = false;
    struct Shard {
        std::string path;
        uint8_t* base = nullptr;
        uint64_t size = 0, data_start = 0;
        int fd = -1;                                   // kept open for posix_fadvise reads (prefetch)
        int fd_direct = -1;                            // O_DIRECT: expert reads that bypass the page cache
        int fd_mirror = -1;                            // O_DIRECT: the same file on a 2nd SSD (MANTIC_MIRROR)
        void* h_direct = nullptr;                      // Windows: the same, a FILE_FLAG_NO_BUFFERING HANDLE
    };
    std::vector<Shard> pack_shards_;
    std::unique_ptr<mantic::core::execution_pack::Reader> execution_pack_;
    struct NativeLayer {
        int layer = -1;
        mantic::kernels::cpu::NativeFmt fmt;
        int gate_shard = 0, up_shard = 0, down_shard = 0;
        uint64_t gate_off = 0, up_off = 0, down_off = 0;   // absolute file offsets of the tensors
    };
    std::vector<NativeLayer> pack_layers_;                 // indexed by layer id (dense lead = null)
    std::vector<float> host_x_, host_moe_, host_h_;        // per-token CPU MoE scratch
    std::vector<float> host_probs_b_;                      // the per-layer router bias (prefetch ranking)
    std::vector<float> host_ff_, host_dn_;                 // per-expert gate/up and down outputs
    std::vector<uint8_t> host_act_, host_hq_;              // quantized activations
    // token_embd stays QUANTIZED in the pack arena; step() dequantizes the one row it needs per
    // token from the host mapping (2.2 GB of F32 embedding the expert pool now gets instead).  A row's
    // bytes come from ggml_row_size, which knows every GGUF type: iq_row_bytes knows only the device
    // kernels' and gave 0 for F16 / BF16 / Q2_K / Q4_1 / Q5_1, so every token read row 0
    const uint8_t* pack_emb_src_ = nullptr;
    int pack_emb_type_ = -1;
    std::vector<uint8_t> pack_emb_copy_;                   // Windows: token_embd once the shard views are gone
    void pack_release_views();                             // Windows, fast path: unmap the shards after the load

    // ---- M2b: the device expert pool.  Slots of [gate|up|down] rows (the native blob layout),
    // filled on miss by streaming the rows straight out of the mmap'd shards; LFU-with-aging
    // residency when the working set exceeds VRAM.  SIZE CLASSES: one class per distinct
    // (gu_row, d_row) pair - uniform slots at the largest blob would pad ~20% of the arena
    // (8.78 MB max vs 7.03 MB average).  Class c's slots live at pool_ + class_off_[c] with
    // GLOBAL ids [class_base_[c], class_base_[c] + class_slots_[c]); eviction scans only its own
    // range.  Empty unless load_pack found headroom.
    bool dev_experts_ = false;
    uint8_t* pool_ = nullptr;                              // the compute device's arena
    size_t pool_bytes_ = 0, slot_bytes_ = 0;               // slot_bytes_ = the LARGEST class (staging sizes)
    int pool_nclasses_ = 0;
    size_t class_off_[8] = {};                             // byte offset of each class's sub-arena
    int64_t class_base_[8] = {}, class_slots_[8] = {};     // global slot-id range per class
    size_t class_stride_[8] = {};                          // bytes per slot of that class
    std::vector<int> layer_class_;                         // absolute layer -> class
    std::vector<int32_t> pool_slot_of_;                    // layer*n_expert+expert -> GLOBAL slot, -1 absent
    std::vector<int64_t> pool_key_of_;                     // global slot -> key, -1 free
    std::vector<uint64_t> pool_tick_;                      // recency per global slot
    std::vector<uint32_t> pool_count_;                     // per-slot use count (LFU with aging, see pool_evict)
    uint64_t pool_evictions_ = 0;
    uint64_t pool_clock_ = 0, pool_hits_ = 0, pool_misses_ = 0;
    // ---- MANTIC_TIMING=1: cudaEvent phase accumulators (dense mixer / expert tail / rest),
    // printed once at destruction; pool_host accumulates the host-side miss staging (memcpy from
    // the mmap + issue), which shows up as stream idle inside the expert tail.
    bool timing_ = false;
    bool tail_rec_ = false;   // per layer: the MoE tail recorded b and c (dense layers do not)
    void *tev_a_ = nullptr, *tev_b_ = nullptr, *tev_c_ = nullptr, *tev_d_ = nullptr;
    double t_dense_ = 0, t_tail_ = 0, t_rest_ = 0, t_pool_host_ = 0;
    int64_t t_tokens_ = 0;
    uint8_t* dev_xq_ = nullptr;                            // one q8_1 activation row
    void* dev_scratch_ = nullptr;                          // native_expert_grouped scratch
    float* dev_hit_out_ = nullptr;                         // n_exp_used x n_embd expert outputs
    // the grouped plan, host-written and read by the kernels over UVA (host-mapped)
    struct DevPlan {
        unsigned long long ptr[8];
        int32_t start[9];
        int32_t n_groups[1];
        int32_t dst[8];
        int32_t tok[8];
    };
    DevPlan* plan_host_ = nullptr;
    uint8_t* plan_dev_ = nullptr;
    uint8_t* bounce_ = nullptr;                            // pinned staging ring for miss copies
    int bounce_i_ = 0;
    // ---- the miss staging pool (speed pass): one worker per in-flight miss reads the expert's three
    // ranges IN PARALLEL (the NVMe at multi-queue rate instead of one faulting memcpy on the main
    // thread), then the main thread DMAs each staged blob to its slot with a single pinned copy.
    // MANTIC_NO_STAGE=1 keeps the serial pageable path (A/B).
    bool stage_on_ = false;
    struct StageJob {
        const uint8_t* src[3] = {nullptr, nullptr, nullptr};
        uint64_t len[3] = {0, 0, 0};
        uint8_t* buf = nullptr;
    };
    std::vector<StageJob> stage_q_;
    std::vector<std::thread> stage_workers_;
    std::mutex stage_mu_;
    std::condition_variable stage_cv_, stage_done_cv_;
    int stage_pending_ = 0;
    bool stage_quit_ = false;
    std::vector<uint8_t*> stage_bufs_;                     // one pinned buffer per job row (n_exp_used <= 8)
    uint8_t* staged_dst_[8] = {};                          // per-entry: where the DMA goes once staged
    uint64_t staged_len_[8] = {};

    // ---- the fast path (src/core/decode.cu)
    struct FastState;
    FastState* fast_ = nullptr;
    bool fast_mode_ = false;                               // decided at load (MANTIC_SLOW=1 turns it off)
    bool host_logits_ = true;
    int last_tok_ = -1;                                    // the greedy argmax of the last fast forward
    float sample_info_[4] = {0.0f, 0.0f, -1.0f, 0.0f};     // sample_info(): the last sampled token's draw
    int32_t force_tok_ = -1;                               // force_next()
    uint64_t forced_taken_ = 0;                            // forced(): forced tokens handed out
    std::map<std::string, const uint16_t*> w16_;           // the pack's big BF16 rows, kept BF16 (fast mode)
    std::map<std::string, const int*> wi32_;               // I32 tensors (deepseek4's hash-routing tables)
    // ---- deepseek4 (src/core/dsv4_fast_path.cu)
    void* dsv4_state_ = nullptr;                           // the window rings, compressed caches and compressor rings
    size_t dsv4_state_bytes_ = 0;
    // deepseek4: the raw window ring's rows - the window (n_swa) plus kSpecSlack, so a verify window's rejected tokens
    // (positions past the committed ones) never overwrite a key a later query still reads: rolling them back is then
    // only the position (the compressor rings and compressed caches are rewritten in order anyway)
    static constexpr int kVerifyMax = 8;
    static constexpr int kSpecSlack = kVerifyMax - 1;
    int ds_ring_ = 0;
    // ---- deepseek41 (src/core/attention.cu): the token path, prompt chunks (their attention a token at a time),
    // snapshots and verify windows (dsv4_verify.cu, the batched kind); no layer splits
    void* dsv41_state_ = nullptr;                          // the window rings, the 4 KV slots and the scratch
    void* v41_eng_ = nullptr;                              // the host's Engram state (dsv41_fast_path.cu V41Engram)
    bool dsv41_bind(std::string& err);
    bool dsv41_engram_setup(std::string& err);
    bool dsv41_alloc(std::string& err);
    bool dsv41_image_bias(std::string& err);              // pack/exp_probs_b_vl.f32 -> each MoE layer's router_bias_vl
    bool fast_dsv41_attn(int il, int64_t p, std::string& err);
    bool dsv41_engram_token(int32_t tok, std::string& err);   // before the layers: hash, read and decode both tables'
                                                              // rows of this token, upload them
    // layer il's Engram add into the streams R (rows: that token's 24 x 256 rows on the device; null: the token path's)
    bool dsv41_engram_add(int il, float* R, std::string& err, const float* rows = nullptr);
    bool dsv41_engram_hash(const int32_t* toks, int64_t p0, int T, std::string& err);   // the prompt path: a chunk's
    bool dsv41_engram_prompt(int il, int T, float* R, std::string& err, engram_detail::CudaProfile* profile = nullptr,
                             int segment_cut = 0);
    void dsv41_reset();                                    // a new sequence: the Engram history, the pending pairs
    void dsv41_engram_report() const;                      // MANTIC_TIMING: the Engram rows and the cache's share
    bool dsv41_engram_ok(std::string& err);                // after a token: the async reader's failure, if any, is this token's
    bool dsv41_head(std::string& err);                     // the collapse with the last sublayer's pre -> head_x / xq
    // ---- the refusal-direction edit (src/core/abl.cu; MANTIC_ABL / --uncensor).  Each is a no-op without an
    // edit, past its layers or at a zero strength.  abl_apply: an ABL1 edit's sites - rows of a layer's attention
    // (which 0) or shared-expert (1) output, ld floats apart.  abl_out: an ABL2 edit's - the attention (0) or the
    // whole FFN (1: routed + shared + the CPU lane's) output.  abl_res: an ABL2 edit on rows going into the residual
    // whole (the embedding, a residual after Engram's add).  abl_cap: --abl-build's capture of the residual entering
    // layer `slot` (slot n_layers: the last layer's output), `streams` streams of n_embd averaged
    void abl_apply(int il, int which, float* x, int rows, int ld, cudaStream_t s);
    void abl_out(int il, int which, float* x, int rows, int ld, cudaStream_t s);
    void abl_res(float* x, int rows, int ld, cudaStream_t s);
    void abl_cap(int slot, const float* R, int streams, cudaStream_t s);
    bool abl_full() const;   // an ABL2 edit is loaded: the CPU lane's answer joins the FFN output before the read
    // a verify window's columns (toks[0..T) at p0..): their Engram rows read and uploaded before the layers (the n-gram
    // history advances over them), then column t's add at layer il into its streams R
    bool dsv41_engram_window(const int32_t* toks, int64_t p0, int T, std::string& err, const int64_t* pos = nullptr,
                             const int* seq = nullptr);
    bool dsv41_engram_window_add(int il, int t, float* R, std::string& err);
    void* vb_ = nullptr;                                   // the verify window's buffers (dsv4_verify.cu)
    bool verify_alloc(std::string& err);
    void verify_destroy();
    // columns tb .. tb + n - 1 on stream s (the batched window: all of them on the compute stream; the pipelined one:
    // a token on its own stream; verify_moe's route waits for wait_ev and records done_ev when they are set)
    bool verify_attn_v41(int il, int64_t p0, int tb, int n, cudaStream_t s, std::string& err);   // deepseek41's
    void fast_dump_feat(int il, const float* R);   // MANTIC_DS4_DUMP_FEAT (the DSpark probe)
    // ---- DSpark, DeepSeek V4 Flash's block drafter (src/core/dspark.cu, MANTIC_DS4_DSPARK=<its GGUF>)
    void* dsp_ = nullptr;
    bool dspark_load(std::string& err);            // in fast_setup, before the expert pool takes the VRAM left
    void dspark_destroy();
    size_t dspark_vram_bytes() const;              // the drafter's device memory (the RAM tier is that much smaller)
    void dspark_reset();                           // a new sequence / a restored snapshot: an empty context
    // a target layer's output streams R (4 x n_embd) -> the feature of column col (the token path's: 0); the prompt
    // path's chunk of T rows -> its last rows'
    void dspark_capture(int il_out, const float* R, int col, cudaStream_t s);
    void dspark_capture_rows(int il_out, const float* R, int T, cudaStream_t s);
    // positions p0 .. p0 + n - 1 into the context rings, from the columns' features (prompt: the prompt rows')
    // (col0: the window column that holds position p0 - a joint window's group need not start at column 0)
    bool dspark_commit(int64_t p0, int n, bool prompt, cudaStream_t s, int col0 = 0);
    void dspark_window(int64_t p0, int T, int col0 = 0);   // verify: its columns wait for spec_rewind's position
    void dspark_settle();                          // ... which commits the kept ones
    bool verify_moe(int il, int tb, int n, const std::vector<int32_t>& toks, cudaStream_t s, cudaEvent_t wait_ev,
                    cudaEvent_t done_ev, std::string& err);
    // one part's share of a window (verify): its layers on the columns' residuals in its own buffers, then, a part
    // before the last, the columns' residuals into the next part's (the host hop), else the head, the logits and the
    // argmax; the last part records its buffers' done event
    bool verify_part_v41(const std::vector<int32_t>& toks, int64_t p0, std::string& err, bool need_logits, bool need_argmax);   // deepseek41's (one part)
    const Ds41Model* verify_tail() const;
    // the conversation snapshot's deepseek4 state: every layer's window ring and compressor rings (the compressed
    // caches are append-only by position - a row is written exactly when it becomes visible - so the position alone
    // restores them, as glm5-next's DSA caches)
    void* dsv4_snap_ = nullptr;
    void* dsv41_prefix_arena_ = nullptr;
    size_t dsv41_prefix_stride_ = 0;
    std::array<PrefixCheckpoint, kPrefixCheckpoints> dsv41_prefix_meta_{};
    PrefixCheckpoint dsv41_prefix_resume_{};
    void dsv41_prefix_setup();
    bool dsv4_snap_copy(bool restore, int64_t position, void* storage = nullptr);
    size_t dsv4_snap_bytes() const;
    size_t snap_state_bytes() const;
    // a resident sequence's own state while it is NOT bound (the bound one's lives in the members the code has always
    // used: pos_, snap_pos_, dsv4_snap_, dsv41_prefix_*, force_tok_, V41Engram::hist, the drafter's context)
    struct Seq {
        int64_t pos = 0, snap_pos = -1;
        int32_t force_tok = -1;
        void* snap = nullptr;             // dsv4_snap_
        void* prefix_arena = nullptr;     // dsv41_prefix_arena_
        void* rings = nullptr;            // a sequence prepared after the load: its rings and pending pairs' block
        bool ready = false;               // its device state exists
        std::array<PrefixCheckpoint, kPrefixCheckpoints> prefix_meta{};
        PrefixCheckpoint prefix_resume{};
        std::vector<int32_t> hist;        // Engram's history
    };
    std::array<Seq, kSeqs> seqs_{};
    int n_seqs_ = 1, seq_cur_ = 0;
    bool mapping_failed_ = false;    // a mapping change could not be rolled back
    bool seq_full_ = false;           // seq_ensure's last answer was "no room"
    int64_t pool_ctx_ = 0;
    bool kv_dynamic_ = false;         // tight prompt extents and masks, bounded decode growth
    bool pool_dynamic_ = false;       // the rows' memory comes out of the expert pool's tail (else: reserved at the load)
    size_t pool_reserve_unseen_ = 0;  // ... the part of that reserve the driver's free-memory figure does not show
    SeqArena arena_;
    void seq_point();                                        // the bound sequence's rings and rows into FastState
    // ELASTIC MEMORY (cache.cu; src/core/elastic.hpp).  The expert pool's tail and the attention cache's row arrays
    // are address ranges of vmap_ that share one stock of granules: at the load the tail has them all, a sequence
    // whose extent grows takes them from the tail's end (the slots there are kHeld) and one that shrinks gives
    // them back (kFree: the decode's boundaries refill them).  That is pool_dynamic_.  Without it the stock is
    // made at the load for the positions of context_pool and is the rows' alone: an extent that grows maps
    // granules out of it and one that shrinks puts them back, and the tail keeps every granule it was given.
    std::unique_ptr<DeviceMap> vmap_;
    ElasticRows rows_;                // the row arrays: KV slot s's rows are array 2 s, its index keys 2 s + 1
    int row_range_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};   // ... and their ranges in vmap_ (-1: no such slot)
    ElasticTail tail_;
    int tail_range_ = -1;
    size_t tail_mapped_ = 0;          // the granules backing the tail, from its start
    uint64_t elastic_takes_ = 0, elastic_gives_ = 0;
    bool elastic_sync(std::string& err);                     // the granules under the extents as they are now
    bool tail_take(size_t granules, std::string& err);       // the tail's last granules into the stock
    bool tail_give(std::string& err);                        // the stock back under the tail
    void tail_log(const char* why) const;
    void dspark_bind(int from, int to);                      // the drafter's context rings and counters
    bool dspark_seq_alloc(int seq);                          // ... a sequence's own rings (false: no VRAM)
    void dsv41_engram_bind(std::vector<int32_t>& out, std::vector<int32_t>& in);   // Engram's history
public:
    const PrefixCheckpoint& seq_prefix_snapshot(int i, size_t slot) const {
        return i == seq_cur_ ? dsv41_prefix_meta_.at(slot) : seqs_[(size_t) i].prefix_meta.at(slot);
    }
    // the prompt path's attention mixer over a sub-batch of tn tokens at positions p0.. (prefill.cu)
    // deepseek41's: the projections batched, the caches' order a token at a time (prefill.cu)
    bool prefill_v41_mixer(int il, int64_t p0, int tn, int row0, const uint16_t* x16, const float* xs, float* mixer,
                           bool skip_output, void* uni, std::string& err);
    // ... and one Engram block's adds as a GEMM (false: the token path's GEMV a token at a time)
    bool prefill_v41_engram_block(int il, int bn, int kd, const uint16_t* rows, float* R, std::string& err,
                                 engram_detail::CudaProfile* profile = nullptr);
    bool fast_setup(std::string& err);
    void fast_destroy();
    bool forward_fast(const std::vector<int32_t>& tokens, std::vector<float>& logits_out, std::string& err, bool need_argmax);
    bool fast_token(int32_t token, std::string& err, bool need_argmax);
    void fast_gap_mark(std::chrono::steady_clock::time_point tw);   // MANTIC_GAP_PROF: a token is ready
    bool fast_layers(int64_t p, bool hop_in, std::string& err);
    bool fast_moe(int il, bool& pf_pending, std::string& err);   // one MoE FFN (x -> ffn)
    void fast_service();
    // gate / up / down of one expert from the shards (or its chunk-th of n_chunks pieces)
    void fast_read_part(int il, int e, int role, uint8_t* blob, int chunk = 0, int n_chunks = 1);
    void fast_read_expert(int il, int e, uint8_t* blob);
    void fast_ahead_route(int il, const int* ids, unsigned int miss, const short (*ahead)[16]);   // [fast::kMaxK]   // LOOKAHEAD
    void fast_ahead_reader();
    bool fast_boundary(std::string& err);                  // between tokens: apply finished promotions
    int fast_sample(mantic::kernels::SamplerParams& sp, std::string& err, const float* logits = nullptr);   // this half's logits, sampled on its stream
    int64_t ram_budget_ = -1;                              // bytes of pinned RAM tier for this half (-1: derive)
    float* snap_ = nullptr;                                // the saved KDA states + conv histories (this half)
    // the DSA indexer's key / gate caches (ik, ig) are read only to pool each kpool-position block, so the fast path
    // keeps a RING of ik_ring_ positions (a prompt sub-batch, <= 8192, + one open pool; the NextN block's cache fill goes
    // in pieces of the ring) - 8 KB/position/layer, 1 GB per card saved at 128K; a snapshot keeps the open pool's rows
    // (snap_pool_: per DSA layer kpool-1 ik rows, then kpool-1 ig rows), since later positions overwrite their slots
    int ik_ring_ = 0;
    // the fast path's latent cache in INT8 records (--kv int8 / MANTIC_KV_INT8=1; fast.hpp lat8_rec_bytes):
    // 544 bytes a position and layer against FP16's 1024
    bool lat_q8_ = false;
    int64_t snap_pos_ = -1;
    std::string pack_dir_;
    bool fast_warm(std::string& err);                      // load-time: stream every expert into the tiers
    bool fast_cpu_lane_setup(std::string& err);            // MANTIC_CPU_LANE: the pool, its calibration, the split
    void fast_cpu_experts(int il, int ne, const uint8_t* const* blob, const float* w, const float* x, float* out,
                          const void* xq = nullptr);
    // a batched verify window's n columns of layer il at once on the CPU threads: column t's ne[t] experts at
    // blob / w [8 t + i], its x[t], its sum to out[t] - an expert several columns route decoded once for them
    void fast_cpu_experts_multi(int il, int n, const int* ne, const uint8_t* const* blob, const float* w,
                                const float* const* x, float* const* out, const void* const* xq = nullptr);
    void fast_igpu_setup();   // the iGPU lane (MANTIC_IGPU, src/igpu)
    int lt_ = 0;              // the trunk layers: [l0_, lt_)
  public:
    bool kv_int8() const { return lat_q8_; }   // the latent cache in INT8 (MANTIC_KV_INT8=1)
    /// deepseek4's verify window (src/core/verify.cu): `toks` (1..kVerifyMax) through every layer at once from
    /// position(), each token's logits kept; position() advances by toks.size().  By default the tokens run staggered,
    /// a CUDA stream each (a token's attention of a layer overlaps the previous token's RAM-tier experts of it);
    /// MANTIC_DS4_SPEC_PIPE=0 batches them on one stream (the dense GEMVs read once, every route issued before the
    /// first answer is awaited).  verify_argmax(i): the greedy token after toks[i];
    /// verify_sample(i): the sampler on those logits.  spec_rewind(pos): drop the window's tail (positions >= pos):
    /// only the position moves (kSpecSlack keeps the window ring's older keys).  A layer split runs the window part
    /// after part (each part's columns hop to the next through pinned host memory, as a token's residual does).
    bool verify_ready() const;
    /// The refusal-direction edit (src/core/abl.cu) - uncensoring at run time, on every write into the residual
    /// (or, an ABL1 file, the attention / shared-expert outputs it names).  abl_load: an ABL1 / ABL2 file (--uncensor;
    /// MANTIC_ABL); abl_set: an ABL2 edit from memory (--abl-build tries its candidates); abl_clear drops it.
    /// abl_enable: the per-request switch (on after a load).  abl_capture: --abl-build's residuals - the next
    /// forward() of one token records the residual entering every layer and the last one's output, read with
    /// abl_captured ([n_layers + 1][n_embd]).  A layer split: every part gets the edit; the capture is single-part.
    bool abl_load(const std::string& path, std::string& err);
    bool abl_set(const std::vector<float>& q, int rank, const std::vector<float>& strengths, float emb, std::string& err);
    void abl_clear();
    bool abl_loaded() const;
    void abl_enable(bool on);
    bool abl_capture(bool on, std::string& err);
    bool abl_captured(std::vector<float>& out);
    enum class VerifyOutput { state_only, logits, logits_and_argmax };
    bool verify(const std::vector<int32_t>& toks, std::string& err,
                VerifyOutput output = VerifyOutput::logits_and_argmax);
    /// A JOINT window: columns of several resident sequences in one pass - a group each, its tokens from that
    /// sequence's position.  The dense weights are read once for all of them and the experts are routed together, as
    /// for a draft window's columns; each group reads and writes its own sequence's rings and rows.  Afterwards
    /// every sequence has advanced by its group's size (the last group's is the bound one): bind a sequence, take
    /// its rows with verify_samples(sp, out, err, info, col0, n) - col0 the group's first column, in the order the
    /// groups were given - and settle it with spec_rewind, before any other window runs.
    /// failed_group: a group whose sequence has no room left (nothing has moved; go on without it).
    struct JointGroup {
        int seq = 0;
        const int32_t* toks = nullptr;
        int n = 0;
    };
    bool verify_joint(const JointGroup* groups, int n_groups, std::string& err, int* failed_group = nullptr,
                      VerifyOutput output = VerifyOutput::logits_and_argmax);
    /// The window's buffers now (verify() allocates them at its first call): false, with `err`, when there is no
    /// verify path or they do not fit - nothing has moved, and the caller can take another path.
    bool verify_prepare(std::string& err);
    int verify_argmax(int i) const;
    int verify_sample(int i, mantic::kernels::SamplerParams& sp, std::string& err);
    // Sample all verified rows with counters sp.counter + row, without advancing
    // sp. The caller consumes only the accepted prefix plus its first mismatch.
    // `info` (optional): SAMPLE_INFO floats a row, as sample_info() (rank -1 where it is not known).
    bool verify_samples(const mantic::kernels::SamplerParams& sp, std::vector<int32_t>& out, std::string& err,
                        std::vector<float>* info = nullptr, int col0 = 0, int n = -1);
    bool verify_logits(int i, std::vector<float>& out, std::string& err);   // column i's logits to the host
    void spec_rewind(int64_t pos);                         // (DSpark: the kept columns into its context)
    /// DSpark (src/core/dspark.cu): loaded with MANTIC_DS4_DSPARK=<the drafter GGUF>; its context follows every
    /// token, window (the kept columns) and prompt chunk by itself.  dspark_draft(y): the block at position() with y,
    /// the pending token -> 5 drafts and their confidences (host; waits for the device).  dspark_upload: the expert
    /// cache's copies the last draft planned - after the window is queued, so they run under it.
    bool dspark_ready() const { return dsp_ != nullptr; }
    bool dspark_draft(int32_t y, int32_t* drafts, float* conf, std::string& err);
    void dspark_upload();
    void dspark_report() const;
    uint64_t spec_steps_ = 0, spec_hits_ = 0;              // speculative positions, accepted
    double spec_t_[4] = {0, 0, 0, 0};                      // MANTIC_SPEC_PROF host phases of spec_head/tail
    int64_t spec_n_ = 0;
    cudaEvent_t spec_ev_[3] = {nullptr, nullptr, nullptr}; // ... and the device span of each token
    bool spec_ev_live_ = false;
    double spec_dev_ms_ = 0, spec_gap_ms_ = 0;
    int64_t spec_dev_n_ = 0;
    float* kda_bak_ = nullptr;                             // the head's saved recurrent states
    float* spec_hop_h_[2] = {nullptr, nullptr};            // pinned hop slots by position parity
    cudaEvent_t spec_ev_hop_[2] = {nullptr, nullptr};
    // the speculative decode on a split of more than two parts: the HEAD GROUP is this part and the ones after it
    // up to spec_head_last() (MANTIC_SPEC_HEAD=<parts>, default half), the TAIL GROUP the rest; each group runs
    // its parts one after another and the two groups overlap as the two halves of a two-part split do
    // this part's residual into the next part B (one host hop through this part's pinned hop_h), then B's layers at p
    // ---- the batched prompt path (src/core/prefill.cu)
    struct PrefillState;
    PrefillState* pf_ = nullptr;
    // a long deepseek41 prompt's skip (prefill_run): the chunks before the cut stop at this layer - its attention (its
    // compressed KV and index keys, which the layers after it read) and no FFN, no layer after it (-1: every layer)
    int pf_kv_cut_ = -1;
    // deepseek41's prompt path: the row's own top-k selection and candidate mask (fast_dsv41_attn reads and writes
    // these instead of the token path's ds_sel / v41_keep - the prompt runs a layer over every row before the next
    // layer, and a layer that is no index source reads the selection the last index source made for the same row)
    int* pf_sel_ = nullptr;
    unsigned char* pf_keep_ = nullptr;
    bool pf_keep_packed_ = false;   // only pf_keep_; the decode and verify masks stay byte-addressed
    bool prefill_v41_mask_packed() const;
    size_t prefill_v41_row(int64_t prompt_end = 0) const;   // those two per row, in bytes (0: not deepseek41)
    void prefill_executor_setup();                        // optional bounded host/HIP reservation before READY
    void dsv41_engram_prompt_stop();                       // wake and drain request-local Engram producer
    bool prefill_setup(std::string& err);                  // in fast_setup: sizes, host buffers (no device memory)
    size_t prefill_borrow_bytes() const;                   // device bytes the prompt path borrows from the pool's tail
    int prefill_keep() const;                              // slots a layer the pool keeps from a prompt (issue #23)
    void prefill_fit_pool(int64_t slots);                   // recheck auto sizing after draft/cache allocations
    size_t prefill_trim_prestage(size_t max_borrow);       // ... at most this many: a smaller prestage buffer (the new bytes)
    bool prefill_bind(uint8_t* region, size_t bytes, std::string& err);   // its buffers inside the borrowed region
    size_t prefill_carve(int T, int64_t prompt_end = 0);                           // ... laid out for chunks of T (the bytes it uses)
    bool prefill_lend(std::string& err);                    // the tail slots -> the prompt path (drops their experts)
    bool prefill_return(std::string& err);                  // ... and back to the expert pool
    void prefill_destroy();
    void prefill_cap(int T, const char* why);              // its pinned staging for chunks of at most T
    void prefill_settle(double pinned_share);              // --prefill auto's lend cap from the pinned share (85/90%)
    std::pair<size_t, size_t> prefill_bytes_for(size_t T, int64_t prompt_end = 0) const;   // a chunk's device buffers {kept rows, scratch}
    // the pinned host bytes a part's prompt path takes at its start (the token rows and the disk landing ring) and the
    // residual rows a part that hands on adds - this part's sizes
    struct PinnedPrompt {
        size_t staging = 0, hop = 0;
    };
    PinnedPrompt prefill_pinned() const;
    static size_t pool_avail(size_t free_b, size_t total_b);   // the expert pool's bytes from the free VRAM
    bool lend_tail(size_t limit, uint64_t& moved, uint64_t& dropped, std::string& err);
    // the tail's slots that reach into bytes [lo, hi) of it leave the decode and become `state` (kLent / kHeld)
    bool vacate_tail(size_t lo, size_t hi, char state, uint64_t& moved, uint64_t& dropped, std::string& err);
    /// The pool's tail on vmap_: addresses for `rows` slot rows of `row_bytes`, every granule created and mapped.
    /// The tail's base, or nullptr with `err`.
    uint8_t* tail_setup(size_t row_bytes, int rows, std::string& err);
    /// ... and what the conversations may hold of it: the pool's positions (context_pool()), from what the tail
    /// has beyond `keep_rows` (the prompt path's smallest chunk).  false, with `err`: not one conversation.
    /// (With the rows' memory reserved at the load the positions are settled there: nothing to do.)
    bool tail_budget(int keep_rows, std::string& err);
    void tail_destroy();
    /// The slot rows the tail has now (every layer's slots above its main ones), and at the load.
    int tail_rows_now() const { return tail_.rows_backed(tail_mapped_); }
    int tail_rows() const { return tail_.rows(); }
    /// The slot rows that back one conversation of max_ctx at least (0: the model has no elastic rows, or their
    /// memory is reserved at the load and none of it is the tail's).
    int tail_rows_min(size_t row_bytes) const;
    bool prefill_lent() const;                             // a prompt holds the tail's start right now
    void prefill_fit_now(bool load = false);               // the chunk the tail can lend as it is backed now
    int prefill_floor_rows(int chunk);                     // the tail rows chunks of `chunk` tokens need
    bool prefill_half(int64_t p0, int T, std::string &err, int join_cut_rows = 0, int join_layer = -1,
                      bool trim_tail = false);             // rows in pf_->R
    int32_t prefill_next_ = -1;                            // the token after the prompt's last prefilled position
    /// The prompt path: `tokens` at positions [position(), position() + n) through every layer in chunks, layer by
    /// layer (GEMMs for the projections, MMQ for the routed experts), leaving the state the token path would have
    /// left; no logits.  false with `err` empty when the fast path has no prompt path (feed them to forward()).
    bool prefill(const std::vector<int32_t>& tokens, std::string& err, int32_t next_token = -1);
    bool prefill_run(const std::vector<int32_t>& tokens, std::string& err);   // prefill() between lend and return
    int prefill_chunk() const;                             // tokens per chunk (0: no prompt path)
    /// Called (from any thread) when a chunk has gone through every layer: (positions done, total); false cancels
    /// the prompt (prefill then returns false with err "cancelled" and the sequence must be reset).
    std::function<bool(int64_t, int64_t)> prefill_progress;
    /// Full canonical chunk boundary before the skipped-layer tail, on the caller thread.
    std::function<void(const PrefixCheckpoint&)> prefill_prefix_checkpoint;
    /// Request-scoped, thread-safe stop predicate. Checked within chunks; all
    /// submitted work is drained before prefill returns "cancelled".
    std::function<bool()> prefill_should_stop;
    // Optional, low-frequency serving progress; no prompt contents.
    std::function<void(const char*)> prefill_phase;
    // Optional V4.1 single-device consumer of each prefilled row, in position order.
    std::function<bool(int64_t, const std::vector<float>&, std::string&)> prefill_logits;
    /// IMAGE ROWS (DeepSeek V4.1 image input; src/program/main.cpp, GEN key img=).  A prompt position whose id is
    /// negative holds a row of a picture's block instead of a token: this returns that row (n_embd floats, host
    /// memory, valid until prefill returns) for an absolute position, nullptr when the request has none there.  The
    /// row replaces the embedding, the layers route the position with the image router bias (exp_probs_b_vl) and
    /// Engram gives it nothing.  Only the prompt path reads image rows: the token path and verify windows refuse a
    /// negative id, and prefill() takes a part with one whatever its length.
    std::function<const float*(int64_t position)> prefill_image_row;
    bool image_bias() const;                               // the image router bias is loaded (images can be read)
    /// Debug: every half's sequence state (KDA states + conv histories, DSA caches) to <path>.<half>.bin, with the
    /// per-layer offsets in <path>.<half>.txt - two runs that should agree are compared per layer and component.
    bool dump_state(const std::string& path);

private:
    const std::function<bool()>* pf_stop_ = nullptr;
    bool prefill_stopping() const { return pf_stop_ && *pf_stop_ && (*pf_stop_)(); }
    bool prefill_cancelled(std::string& err) const {
        if (!prefill_stopping()) return false;
        err = "cancelled";
        return true;
    }
    // scratch offsets, in floats into sc_
    int64_t sc_mixed = 0, sc_x = 0, sc_pre = 0, sc_post = 0, sc_comb = 0, sc_inv = 0, sc_proj = 0;
    int64_t sc_emb = 0;
    int64_t sc_conv[3] = {0, 0, 0};
    int64_t sc_g = 0, sc_g1 = 0, sc_beta = 0, sc_tmp = 0, sc_scan = 0, sc_g2 = 0, sc_gated = 0;
    int64_t sc_qr = 0, sc_kv = 0, sc_q = 0, sc_qabs = 0, sc_iq = 0, sc_iw = 0;
    int64_t sc_score = 0, sc_cells = 0, sc_attn = 0, sc_gate = 0, sc_up = 0, sc_h = 0, sc_dn = 0;
    int64_t sc_moe = 0, sc_sh = 0, sc_ffn = 0, sc_mixer = 0, sc_head = 0, sc_logits = 0;
    int64_t sc_ids = 0, sc_rw = 0;
};

/// What a part with these layer kinds lends the prompt path for a chunk of T tokens, its prestage buffer aside
/// (src/core/prefill.cu) - the layer split search's startability gate.
size_t prefill_lend_bytes(const Ds41Geometry& g, size_t T, bool has_kda, bool has_dsa, bool has_dense,
                              bool has_moe, bool mtp, int64_t max_ctx, size_t gstride);

}  // namespace mantic::core
