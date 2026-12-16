// Conversation snapshots and prefix checkpoint ownership.
#include "device_map.hpp"
#include "fast_state.hpp"
#include "mantic/model.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace mantic::core {

// Save only the sliding history. Speculation slack is never part of a checkpoint.
// Both eager and lazy allocations put the layer rings next to each other, aligned to 256 bytes.
bool Ds41Model::dsv4_snap_copy(bool restore, int64_t position, void* storage) {
    FastState* F = fast_;
    const size_t row = (size_t) g_.head_dim * sizeof(uint16_t);
    const size_t pitch = ((size_t) ds_ring_ * row + 255) & ~(size_t) 255;
    const size_t width = (size_t) g_.n_swa * row;
    const size_t layers = (size_t) (l1_ - l0_);
    const size_t pending = FastState::kV41PendRing * 2 * g_.head_dim * sizeof(float);
    if (!storage) {
        if (!dsv4_snap_) {
            if (restore) return false;
            size_t total = layers * width;
            for (int sl = 0; sl < 4; ++sl) if (F->v41_pend[sl]) total += pending;
            if (cudaMalloc(&dsv4_snap_, total) != cudaSuccess) {
                cudaGetLastError();
                dsv4_snap_ = nullptr;
                return false;
            }
        }
        storage = dsv4_snap_;
    }
    auto* at = (uint8_t*) storage;
    const auto copy = [&](void* live, size_t step, void* saved, size_t packed, size_t bytes, size_t count) {
        if (!bytes) return true;
        if (restore) { std::swap(live, saved); std::swap(step, packed); }
        return cudaMemcpy2DAsync(saved, packed, live, step, bytes, count, cudaMemcpyDeviceToDevice, F->cs) == cudaSuccess;
    };
    const size_t start = (size_t) (std::max<int64_t>(0, position - g_.n_swa) % ds_ring_) * row;
    const size_t first = std::min(width, (size_t) ds_ring_ * row - start);
    auto* raw = (uint8_t*) F->L[(size_t) l0_].raw;
    if (!copy(raw + start, pitch, at, width, first, layers) ||
        !copy(raw, pitch, at + first, width, width - first, layers)) return false;
    at += layers * width;
    for (int sl = 0; sl < 4; ++sl) {
        if (!F->v41_pend[sl]) continue;
        if (!copy(F->v41_pend[sl], pending, at, pending, pending, 1)) return false;
        at += pending;
    }
    return true;
}

void Ds41Model::dsv41_prefix_setup() {
    const char* enabled = getenv("MANTIC_DS41_PREFIX_CACHE");
    if (!enabled || std::atoi(enabled) == 0 || !g_.v41 || split_next_ || l0_ != 0 || l1_ != g_.n_layers)
        return;
    const size_t D = (size_t) g_.head_dim;
    size_t stride = (size_t) g_.n_layers * g_.n_swa * D * 2;
    for (int slot = 0; slot < 4; ++slot)
        if (fast_->v41_pend[slot]) stride += FastState::kV41PendRing * 2 * D * 4;
    // Include the ordinary snapshot in the budget. Reserve before expert-cache sizing, so capture
    // never steals its storage during prefill. Unsupported/allocation-limited setups keep exact reuse.
    if (stride == 0 || stride > (64ull << 20) / (kPrefixCheckpoints + 1)) return;
    // every resident sequence that exists has its own checkpoints and final snapshot (all of them, or none); one
    // prepared later gets its own then (seq_prepare)
    bool ok = true;
    for (int q = 0; q < n_seqs_ && ok; ++q) {
        Seq& S = seqs_[(size_t) q];
        if (!S.ready) continue;
        ok = cudaMalloc(&S.prefix_arena, stride * kPrefixCheckpoints) == cudaSuccess &&
             cudaMalloc(&S.snap, stride) == cudaSuccess;
    }
    if (!ok) {
        cudaGetLastError();
        for (Seq& S : seqs_) {
            if (S.prefix_arena != nullptr) cudaFree(S.prefix_arena);
            if (S.snap != nullptr) cudaFree(S.snap);
            S.prefix_arena = S.snap = nullptr;
        }
        std::fprintf(stderr, "deepseek41: prefix checkpoints disabled (allocation failed)\n");
        return;
    }
    dsv41_prefix_arena_ = seqs_[(size_t) seq_cur_].prefix_arena;
    dsv4_snap_ = seqs_[(size_t) seq_cur_].snap;
    dsv41_prefix_stride_ = stride;
    std::fprintf(stderr, "deepseek41: %zu prefix checkpoints, %.2f MiB including final snapshot%s\n",
                 kPrefixCheckpoints, (double) stride * (kPrefixCheckpoints + 1) / 1048576.0,
                 n_seqs_ > 1 ? " (a resident sequence)" : "");
}

void Ds41Model::prefix_snapshots_clear() {
    dsv41_prefix_meta_.fill(PrefixCheckpoint{});
    dsv41_prefix_resume_ = PrefixCheckpoint{};
}

void Ds41Model::prefix_snapshots_prune(int64_t position) {
    // Compressed KV/index keys and Engram history below position remain append-only. No checkpoint
    // beyond it may survive: a new branch is about to overwrite those positional rows.
    if (snap_pos_ > position) snap_pos_ = -1;
    for (auto& checkpoint : dsv41_prefix_meta_)
        if (checkpoint.position > position) checkpoint = PrefixCheckpoint{};
}

bool Ds41Model::prefix_snapshot_save(size_t slot, const PrefixCheckpoint& checkpoint) {
    if (slot >= std::min(kPartialCheckpoints, prefix_snapshot_capacity()) || checkpoint.complete || checkpoint.position != pos_ || checkpoint.chunk <= 0 ||
        checkpoint.position <= 0 || checkpoint.position % checkpoint.chunk || checkpoint.rebuild_tail <= 0 ||
        checkpoint.skip_layer < 0) return false;
    dsv41_prefix_meta_[slot] = PrefixCheckpoint{};
    void* storage = (uint8_t*) dsv41_prefix_arena_ + slot * dsv41_prefix_stride_;
    if (!dsv4_snap_copy(false, checkpoint.position, storage) || cudaStreamSynchronize(fast_->cs) != cudaSuccess) return false;
    dsv41_prefix_meta_[slot] = checkpoint;
    return true;
}

// Retain the saved prompt boundary, never the live (possibly speculative) decode state.
bool Ds41Model::prefix_snapshot_retain(size_t slot) {
    if (slot < kPartialCheckpoints || slot >= prefix_snapshot_capacity() ||
        !dsv4_snap_ || snap_pos_ <= 0) return false;
    dsv41_prefix_meta_[slot] = PrefixCheckpoint{};
    void* storage = (uint8_t*) dsv41_prefix_arena_ + slot * dsv41_prefix_stride_;
    if (cudaMemcpyAsync(storage, dsv4_snap_, dsv41_prefix_stride_, cudaMemcpyDeviceToDevice, fast_->cs) != cudaSuccess ||
        cudaStreamSynchronize(fast_->cs) != cudaSuccess) return false;
    PrefixCheckpoint checkpoint;
    checkpoint.position = snap_pos_;
    checkpoint.complete = true;
    dsv41_prefix_meta_[slot] = checkpoint;
    return true;
}

bool Ds41Model::prefix_snapshot_restore(size_t slot) {
    if (slot >= prefix_snapshot_capacity() || dsv41_prefix_meta_[slot].position < 0) return false;
    dspark_settle();
    void* storage = (uint8_t*) dsv41_prefix_arena_ + slot * dsv41_prefix_stride_;
    if (!dsv4_snap_copy(true, dsv41_prefix_meta_[slot].position, storage) || cudaStreamSynchronize(fast_->cs) != cudaSuccess) {
        prefix_snapshots_clear();
        return false;
    }
    const auto checkpoint = dsv41_prefix_meta_[slot];
    dsv41_prefix_resume_ = checkpoint.complete ? PrefixCheckpoint{} : checkpoint;
    pos_ = checkpoint.position;
    prefix_snapshots_prune(pos_);
    dspark_reset();
    return true;
}

// ---------------------------------------------------------------- the resident sequences
int64_t Ds41Model::seq_used(int i) const {
    int64_t used = std::max<int64_t>(0, std::max(seq_position(i), seq_snapshot_pos(i)));
    for (size_t k = 0; k < kPrefixCheckpoints; ++k) used = std::max(used, seq_prefix_snapshot(i, k).position);
    return std::min(used, std::max<int64_t>(0, arena_.extent(i).cap - SeqArena::kGuard));
}

// The bound sequence's own pointers into the places the kernels' callers read: every layer's window ring, the KV
// slots' rows and index keys at its extent's base, the pending pairs.
void Ds41Model::seq_point() {
    FastState* F = fast_;
    if (F == nullptr || F->seq_raw[0].empty()) return;
    const int q = seq_cur_;
    for (int i = 0; i < n_seqs_; ++i) F->seq_base[i] = arena_.extent(i).base;
    for (int s = 0; s < 4; ++s) {
        if (F->v41_comp_arena[s] == nullptr) continue;
        F->v41_comp[s] = F->seq_comp(q, s, F->seq_D);
        F->v41_idx[s] = F->seq_idx(q, s, F->seq_K);
        F->v41_pend[s] = F->seq_pend[q][s];
    }
    for (int il = l0_; il < l1_; ++il) {
        auto& Ly = F->L[(size_t) il];
        Ly.raw = F->seq_raw[q][(size_t) il];
        if (Ly.slot >= 0) {
            Ly.comp_cache = F->v41_comp[Ly.slot];
            Ly.idx_cache = F->v41_idx[Ly.slot];
        }
    }
}

// A sequence's own device state, for one that did not get it at the load (dsv41_alloc: only the first has): its
// window rings and pending pairs in one block, its snapshot and checkpoints where the model keeps checkpoints, the
// drafter's context rings. All of it or nothing.
bool Ds41Model::seq_prepare(int i) {
    if (i < 0 || i >= n_seqs_) return false;
    Seq& S = seqs_[(size_t) i];
    if (S.ready) return dspark_seq_alloc(i);
    FastState* F = fast_;
    if (F == nullptr) return false;
    const auto al = [](size_t b) { return (b + 255u) & ~(size_t) 255u; };
    const size_t D = (size_t) g_.head_dim;
    const size_t ring_b = al((size_t) ds_ring_ * D * 2), pend_b = al(FastState::kV41PendRing * 2 * D * 4);
    size_t bytes = (size_t) g_.n_layers * ring_b;
    for (int s = 0; s < 4; ++s)
        if (F->v41_comp_arena[s] != nullptr) bytes += pend_b;
    void *block = nullptr, *snap = nullptr, *arena = nullptr;
    // (the zeroing on the compute stream and waited for: the new sequence's rings are read by its first step, on
    //  streams that do not wait for a plain cudaMemset on the legacy stream)
    bool ok = cudaMalloc(&block, bytes) == cudaSuccess && cudaMemsetAsync(block, 0, bytes, F->cs) == cudaSuccess &&
              cudaStreamSynchronize(F->cs) == cudaSuccess;
    if (ok && dsv41_prefix_stride_ > 0)
        ok = cudaMalloc(&arena, dsv41_prefix_stride_ * kPrefixCheckpoints) == cudaSuccess &&
             cudaMalloc(&snap, dsv41_prefix_stride_) == cudaSuccess;
    ok = ok && dspark_seq_alloc(i);
    if (!ok) {
        cudaGetLastError();
        if (block != nullptr) cudaFree(block);
        if (arena != nullptr) cudaFree(arena);
        if (snap != nullptr) cudaFree(snap);
        std::fprintf(stderr, "deepseek41: no VRAM for resident sequence %d's own state (%.0f MB): the conversations "
                             "share the sequences that exist\n", i,
                     (double) (bytes + dsv41_prefix_stride_ * (kPrefixCheckpoints + 1)) / 1048576.0);
        return false;
    }
    uint8_t* at = (uint8_t*) block;
    F->seq_raw[i].resize((size_t) g_.n_layers);
    for (int il = 0; il < g_.n_layers; ++il, at += ring_b) F->seq_raw[i][(size_t) il] = (uint16_t*) at;
    for (int s = 0; s < 4; ++s)
        if (F->v41_comp_arena[s] != nullptr) {
            F->seq_pend[i][s] = (float*) at;
            at += pend_b;
        }
    S.rings = block;
    S.snap = snap;
    S.prefix_arena = arena;
    S.ready = true;
    std::fprintf(stderr, "deepseek41: resident sequence %d has its own state now (%.0f MB of VRAM)\n", i,
                 (double) (bytes + (arena != nullptr ? dsv41_prefix_stride_ * (kPrefixCheckpoints + 1) : 0)) / 1048576.0);
    return true;
}

// Sequence i is the bound one from here on. Host work only: the scalars and the snapshots' pointers change places
// with the outgoing sequence's, Engram's history and the drafter's context with them, and the rings and rows are
// re-pointed. A window of the outgoing sequence that still waits for spec_rewind keeps waiting: its record goes with
// the drafter's context (dspark_bind), and the columns' features stay in the drafter's buffer until then.
bool Ds41Model::seq_bind(int i) {
    if (i == seq_cur_) return true;
    if (i < 0 || i >= n_seqs_ || !seq_prepare(i)) return false;
    Seq& a = seqs_[(size_t) seq_cur_];
    Seq& b = seqs_[(size_t) i];
    a.pos = pos_;
    a.snap_pos = snap_pos_;
    a.force_tok = force_tok_;
    a.snap = dsv4_snap_;
    a.prefix_arena = dsv41_prefix_arena_;
    a.prefix_meta = dsv41_prefix_meta_;
    a.prefix_resume = dsv41_prefix_resume_;
    dsv41_engram_bind(a.hist, b.hist);
    dspark_bind(seq_cur_, i);
    pos_ = b.pos;
    snap_pos_ = b.snap_pos;
    force_tok_ = b.force_tok;
    dsv4_snap_ = b.snap;
    dsv41_prefix_arena_ = b.prefix_arena;
    dsv41_prefix_meta_ = b.prefix_meta;
    dsv41_prefix_resume_ = b.prefix_resume;
    seq_cur_ = i;
    seq_point();
    return true;
}

void Ds41Model::seq_drop(int i, int64_t keep) {
    if (i < 0 || i >= n_seqs_) return;
    if (i < arena_.size() && arena_.extent(i).cap > 0) {
        const bool changed = arena_.trim(i, keep);   // (keep 0: all of it)
        std::string why;   // (the memory of the rows it gave up goes back to the expert pool's tail)
        if (changed && !elastic_sync(why)) {
            mapping_failed_ = true;
            std::fprintf(stderr, "glm cache: %s\n", why.c_str());
        }
    }
    if (i == seq_cur_) {
        pos_ = 0;
        snap_pos_ = -1;
        force_tok_ = -1;
        prefix_snapshots_clear();
        dspark_reset();
        seq_point();
        return;
    }
    Seq& S = seqs_[(size_t) i];
    S.pos = 0;
    S.snap_pos = -1;
    S.force_tok = -1;
    S.prefix_meta.fill(PrefixCheckpoint{});
    S.prefix_resume = PrefixCheckpoint{};
    dspark_bind(-1, i);   // (its context: empty at position 0)
    if (fast_ != nullptr) fast_->seq_base[i] = arena_.extent(i).base;
}

// ---------------------------------------------------------------- parking
size_t Ds41Model::Parked::bytes() const {
    size_t n = rings.size() + snap.size() + hist.size() * sizeof(int32_t);
    for (int s = 0; s < 4; ++s) n += comp[s].size() + idx[s].size();
    for (const auto& c : checkpoints) n += c.size();
    return n;
}

namespace {
// the rows of slot `ratio` a conversation that reaches `used` positions has written: its pairs, and the one still open
size_t slot_rows_used(int64_t used, int ratio) { return (size_t) ((used + ratio - 1) / ratio + 1); }
}  // namespace

size_t Ds41Model::seq_park_bytes(int i) const {
    const FastState* F = fast_;
    if (F == nullptr || i < 0 || i >= n_seqs_ || dsv41_prefix_stride_ == 0 || !seqs_[(size_t) i].ready ||
        F->seq_raw[i].empty())
        return 0;
    const int64_t used = seq_used(i);
    if (used <= 0) return 0;
    const size_t D = (size_t) g_.head_dim;
    size_t n = (size_t) g_.n_layers * ds_ring_ * D * 2 + ((size_t) max_ctx_ + 1) * sizeof(int32_t);
    for (int s = 0; s < 4; ++s)
        if (F->v41_comp_arena[s] != nullptr)
            n += slot_rows_used(used, F->v41_slot_ratio[s]) * (F->seq_D + F->seq_K) * 2 + FastState::kV41PendRing * 2 * D * 4;
    if (seq_snapshot_pos(i) >= 0) n += dsv41_prefix_stride_;
    for (size_t k = 0; k < kPrefixCheckpoints; ++k)
        if (seq_prefix_snapshot(i, k).position >= 0) n += dsv41_prefix_stride_;
    return n;
}

bool Ds41Model::seq_park(int i, Parked& out, std::string& err) {
    FastState* F = fast_;
    if (seq_park_bytes(i) == 0) {
        err = "deepseek41: sequence " + std::to_string(i) + " has nothing that can be parked";
        return false;
    }
    if (i == seq_cur_) {   // (the bound one: another sequence takes the binding, so that its state is at rest)
        int other = -1;
        for (int q = 0; q < n_seqs_ && other < 0; ++q)
            if (q != i && seqs_[(size_t) q].ready) other = q;
        for (int q = 0; q < n_seqs_ && other < 0; ++q)
            if (q != i && seq_prepare(q)) other = q;
        if (other < 0 || !seq_bind(other)) {
            err = "deepseek41: the bound sequence cannot be parked (no other sequence has its own state)";
            return false;
        }
    }
    Seq& S = seqs_[(size_t) i];
    const size_t D = (size_t) g_.head_dim, ring_b = (size_t) ds_ring_ * D * 2, pend_b = FastState::kV41PendRing * 2 * D * 4;
    Parked p;
    p.pos = S.pos;
    p.snap_pos = S.snap_pos;
    p.used = seq_used(i);
    p.prefix_meta = S.prefix_meta;
    bool ok = cudaStreamSynchronize(F->cs) == cudaSuccess;
    const auto get = [&](std::vector<uint8_t>& v, const void* dev, size_t bytes) {
        if (!ok || bytes == 0) return;
        v.resize(bytes);
        ok = cudaMemcpy(v.data(), dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    size_t pends = 0;
    for (int s = 0; s < 4; ++s) {
        if (F->v41_comp_arena[s] == nullptr) continue;
        const size_t rows = std::min(slot_rows_used(p.used, F->v41_slot_ratio[s]),
                                     F->v41_slot_rows[s] - (size_t) (F->seq_base[i] / F->v41_slot_ratio[s]));
        get(p.comp[s], F->seq_comp(i, s, F->seq_D), rows * F->seq_D * 2);
        get(p.idx[s], F->seq_idx(i, s, F->seq_K), rows * F->seq_K * 2);
        ++pends;
    }
    if (ok) p.rings.resize((size_t) g_.n_layers * ring_b + pends * pend_b);
    uint8_t* at = p.rings.data();
    for (int il = 0; ok && il < g_.n_layers; ++il, at += ring_b)
        ok = cudaMemcpy(at, F->seq_raw[i][(size_t) il], ring_b, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int s = 0; ok && s < 4; ++s)
        if (F->v41_comp_arena[s] != nullptr) {
            ok = cudaMemcpy(at, F->seq_pend[i][s], pend_b, cudaMemcpyDeviceToHost) == cudaSuccess;
            at += pend_b;
        }
    if (S.snap_pos >= 0) get(p.snap, S.snap, dsv41_prefix_stride_);
    for (size_t k = 0; k < kPrefixCheckpoints; ++k)
        if (S.prefix_meta[k].position >= 0)
            get(p.checkpoints[k], (const uint8_t*) S.prefix_arena + k * dsv41_prefix_stride_, dsv41_prefix_stride_);
    if (!ok) {
        cudaGetLastError();
        err = "deepseek41: copying sequence " + std::to_string(i) + "'s state to host memory failed";
        return false;
    }
    p.hist = std::move(S.hist);   // (a sequence without one gets a fresh history when it is next bound)
    S.hist.clear();
    out = std::move(p);
    seq_drop(i);
    return true;
}

bool Ds41Model::seq_unpark(int i, Parked& in, std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || i < 0 || i >= n_seqs_ || dsv41_prefix_stride_ == 0 || arena_.extent(i).cap != 0 ||
        seq_position(i) != 0) {
        err = "deepseek41: sequence " + std::to_string(i) + " cannot take a parked conversation";
        return false;
    }
    if (!seq_bind(i)) {
        err = "deepseek41: sequence " + std::to_string(i) + " has no state of its own for a parked conversation";
        return false;
    }
    if (!seq_ensure(in.used + 1, err)) return false;
    const size_t D = (size_t) g_.head_dim, ring_b = (size_t) ds_ring_ * D * 2, pend_b = FastState::kV41PendRing * 2 * D * 4;
    bool ok = cudaStreamSynchronize(F->cs) == cudaSuccess;
    // (on the compute stream, waited for below: a plain cudaMemcpy from pageable memory can return before its last
    //  piece has reached the device, and the engine's non-blocking streams would not wait for it)
    const auto put = [&](void* dev, const std::vector<uint8_t>& v, size_t most = SIZE_MAX) {
        if (ok && !v.empty())
            ok = cudaMemcpyAsync(dev, v.data(), std::min(v.size(), most), cudaMemcpyHostToDevice, F->cs) ==
                 cudaSuccess;
    };
    size_t pends = 0;
    for (int s = 0; s < 4; ++s) {
        if (F->v41_comp_arena[s] == nullptr) continue;
        // (the rows the slot has from this extent's base on: the copy's last row is the one after the pair still
        // open, which the last extent of the arena has no place for and no conversation needs)
        const size_t fit = F->v41_slot_rows[s] - (size_t) (F->seq_base[i] / F->v41_slot_ratio[s]);
        put(F->seq_comp(i, s, F->seq_D), in.comp[s], fit * F->seq_D * 2);
        put(F->seq_idx(i, s, F->seq_K), in.idx[s], fit * F->seq_K * 2);
        ++pends;
    }
    ok = ok && in.rings.size() == (size_t) g_.n_layers * ring_b + pends * pend_b;
    const uint8_t* at = in.rings.data();
    for (int il = 0; ok && il < g_.n_layers; ++il, at += ring_b)
        ok = cudaMemcpyAsync(F->seq_raw[i][(size_t) il], at, ring_b, cudaMemcpyHostToDevice, F->cs) == cudaSuccess;
    for (int s = 0; ok && s < 4; ++s)
        if (F->v41_comp_arena[s] != nullptr) {
            ok = cudaMemcpyAsync(F->seq_pend[i][s], at, pend_b, cudaMemcpyHostToDevice, F->cs) == cudaSuccess;
            at += pend_b;
        }
    put(dsv4_snap_, in.snap);
    for (size_t k = 0; k < kPrefixCheckpoints; ++k)
        put((uint8_t*) dsv41_prefix_arena_ + k * dsv41_prefix_stride_, in.checkpoints[k]);
    ok = ok && cudaStreamSynchronize(F->cs) == cudaSuccess;   // (in's buffers are read until here)
    if (!ok) {
        cudaGetLastError();
        seq_drop(i);   // (half a conversation is none: the sequence holds nothing, the parked copy is as it was)
        err = "deepseek41: copying a parked conversation back to the device failed";
        return false;
    }
    pos_ = in.pos;
    snap_pos_ = in.snap.empty() ? -1 : in.snap_pos;
    force_tok_ = -1;
    dsv41_prefix_meta_ = in.prefix_meta;
    dsv41_prefix_resume_ = PrefixCheckpoint{};
    std::vector<int32_t> fresh;   // (this sequence's own, unused so far)
    dsv41_engram_bind(fresh, in.hist);
    dspark_reset();   // (the drafter's context starts again at this position, as after a restored snapshot)
    in = Parked{};
    return true;
}

// Before positions below `end` of the bound sequence are written. One comparison while its extent holds them; else
// the extent grows (seq_arena.hpp: the others are cut back to what they hold when the pool is short) - and when the
// sequences in use leave no room, the driver is asked to give one up (seq_make_room: the serve loop drops an idle
// conversation).  Then the memory: the granules under the new rows come from the expert pool's tail (elastic_sync),
// before anything is queued that writes them - every caller asks before its work.
bool Ds41Model::seq_ensure(int64_t end, std::string& err, bool decode, const int64_t* pending) {
    seq_full_ = false;
    if (mapping_failed_) {
        err = "engine restart required: context mapping is inconsistent";
        return false;
    }
    if (arena_.pool() == 0 || end <= arena_.usable(seq_cur_)) return true;
    FastState* F = fast_;
    if (F == nullptr) return true;
    SeqArena before;
    for (;;) {
        before = arena_;  // after any eviction and before growing or shrinking any extent
        int64_t used[kSeqs] = {};
        for (int q = 0; q < n_seqs_; ++q)
            used[q] = std::max(seq_used(q), pending ? pending[q] : int64_t{0});
        if (arena_.ensure(seq_cur_, end, used, decode)) break;
        if (!seq_make_room || !seq_make_room(seq_cur_, end)) {
            seq_full_ = true;
            err = "deepseek41: the context pool is full (" + std::to_string(arena_.held()) + " of " +
                  std::to_string(arena_.pool()) + " positions are the resident sequences'; this one needs " +
                  std::to_string(end) + ")";
            return false;
        }
    }
    if (!elastic_sync(err)) {
        arena_ = std::move(before);
        std::string why;
        if (!elastic_sync(why)) {
            mapping_failed_ = true;
            err = "engine restart required: " + err + " (context rollback failed: " + why + ")";
        }
        // Only logical exhaustion sets seq_full_. CUDA failures must reach the client.
        return false;
    }
    seq_point();
    return true;
}

void Ds41Model::seq_trim(int i, int64_t keep) {
    if (i < 0 || i >= n_seqs_ || i >= arena_.size() || arena_.extent(i).cap == 0) return;
    if (!arena_.trim(i, std::max(keep, seq_used(i)))) return;
    std::string why;
    if (!elastic_sync(why)) {
        mapping_failed_ = true;
        std::fprintf(stderr, "glm cache: %s\n", why.c_str());
    }
    if (i == seq_cur_) seq_point();
}

// ---------------------------------------------------------------- elastic memory
// The expert pool's tail on the map: addresses for `rows` slot rows, every granule the conversations and the pool
// will ever share created here - the device's free memory is settled at the load, as it always was - and all of
// them under the tail.
uint8_t* Ds41Model::tail_setup(size_t row_bytes, int rows, std::string& err) {
    if (!vmap_ || rows <= 0) {
        err = "glm fast: no device memory map for the expert pool's tail";
        return nullptr;
    }
    tail_ = ElasticTail(vmap_->granule(), row_bytes, rows);
    const size_t n = tail_.granules();
    const auto t0 = std::chrono::steady_clock::now();
    if (!vmap_->create(n, err)) return nullptr;
    tail_range_ = vmap_->reserve(n * vmap_->granule(), err);
    if (tail_range_ < 0) return nullptr;
    for (size_t g = 0; g < n; ++g)
        if (!vmap_->map(tail_range_, g, err)) return nullptr;
    tail_mapped_ = n;
    std::fprintf(stderr, "glm fast: CUDA%d the expert pool's tail: %d slot rows, %.2f GB in %zu granules of %zu MB "
                         "(%.0f ms)\n", dev_, rows, (double) tail_.bytes() / 1073741824.0, n, vmap_->granule() >> 20,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return vmap_->base(tail_range_);
}

int Ds41Model::tail_rows_min(size_t row_bytes) const {
    if (!vmap_ || !pool_dynamic_ || rows_.arrays() == 0 || row_bytes == 0) return 0;
    return (int) ((rows_.bound(arena_.home()) * vmap_->granule() + row_bytes - 1) / row_bytes);
}

// What the conversations may hold together: the positions whose rows the tail can back while it keeps `keep_rows`
// for the prompt path - never more than the sequences' homes, never fewer than one of them (the prompt path's rows
// give way first), and no more than mantic.yaml's context_pool when that is set.
bool Ds41Model::tail_budget(int keep_rows, std::string& err) {
    if (!vmap_ || !pool_dynamic_ || rows_.arrays() == 0) return true;   // (reserved: settled in dsv41_alloc)
    const int64_t home = arena_.home(), A = SeqArena::kAlign;
    const size_t all = tail_range_ >= 0 ? tail_.granules() : 0;
    const size_t kept = tail_range_ >= 0 ? tail_.granules_for(std::min(keep_rows, tail_.rows())) : 0;
    int64_t most = rows_.positions_for(all > kept ? all - kept : 0, A);
    bool floor_gave = false;
    if (most < home) {
        most = rows_.positions_for(all, A);
        floor_gave = true;
    }
    if (most < home) {
        const size_t need = rows_.bound(home);
        err = "deepseek41: the expert pool's tail (" + std::to_string(all * vmap_->granule() >> 20) +
              " MB) cannot back one conversation of " + std::to_string(max_ctx_) + " tokens (" +
              std::to_string(need * vmap_->granule() >> 20) + " MB) - a smaller --max-context or a lighter dense "
              "pack frees it";
        return false;
    }
    int64_t pool = std::min<int64_t>((int64_t) n_seqs_ * home, most);
    if (n_seqs_ > 1 && pool_ctx_ > 0) pool = std::min(pool, std::max(home, (pool_ctx_ + A - 1) / A * A));
    if (n_seqs_ == 1) pool = home;
    arena_ = SeqArena(pool, n_seqs_, home, kv_dynamic_);
    const size_t at_most = rows_.bound(pool);
    std::fprintf(stderr, "deepseek41: CUDA%d the conversations hold up to %lld positions together%s (%d of %lld tokens "
                         "each): up to %.2f GB of the tail's %.2f, which keeps %d of its %d slot rows then%s\n",
                 dev_, (long long) pool, pool_ctx_ > 0 && n_seqs_ > 1 ? " (context_pool)" : "", n_seqs_,
                 (long long) max_ctx_, (double) (at_most * vmap_->granule()) / 1073741824.0,
                 (double) (all * vmap_->granule()) / 1073741824.0,
                 tail_.rows_backed(all > at_most ? all - at_most : 0), tail_.rows(),
                 floor_gave ? " (the prompt path's rows give way to one conversation's reach)" : "");
    return true;
}

void Ds41Model::tail_destroy() {
    if (vmap_) vmap_->clear();
    vmap_.reset();
    tail_range_ = -1;
    tail_mapped_ = 0;
    for (int& r : row_range_) r = -1;
}

void Ds41Model::tail_log(const char* why) const {
    int64_t held = 0;
    for (int q = 0; q < n_seqs_; ++q) held += arena_.extent(q).cap;
    size_t rows_g = 0;
    for (const int r : row_range_)
        if (r >= 0) rows_g += vmap_->mapped(r);
    std::fprintf(stderr, "glm cache: %s: the sequences' extents hold %lld positions (%.0f MB mapped), the expert pool's "
                         "tail has %d of %d slot rows\n", why, (long long) held,
                 (double) (rows_g * vmap_->granule()) / 1048576.0, tail_rows_now(), tail_.rows());
}

// The tail's last granules into the stock: the slots that reach into them leave the decode first (vacate_tail:
// their experts move over colder ones or go to the RAM tier) and are kHeld from here on.
bool Ds41Model::tail_take(size_t n, std::string& err) {
    if (n == 0) return true;
    if (tail_range_ < 0 || n > tail_mapped_) {
        err = "deepseek41: the expert pool's tail has no memory left for the conversations' rows (" +
              std::to_string(n) + " granules asked, " + std::to_string(tail_mapped_) + " there)";
        return false;
    }
    const size_t keep = tail_mapped_ - n, G = vmap_->granule();
    uint64_t moved = 0, dropped = 0;
    // (the slots that are no longer backed with `keep` granules: every byte of theirs and the guard after it)
    if (!vacate_tail(tail_.backed_bytes(keep), tail_.bytes() + G, FastState::kHeld, moved, dropped, err)) return false;
    // (the experts' copies out of those slots have landed, and nothing queued reads them)
    if (!fast::cuda_ok(cudaDeviceSynchronize(), "glm cache: before the tail's memory leaves", err)) return false;
    for (size_t g = tail_mapped_; g-- > keep;)
        if (!vmap_->unmap(tail_range_, g, err)) {
            tail_mapped_ = g + 1;
            return false;
        }
    tail_mapped_ = keep;
    ++elastic_takes_;
    return true;
}

// ... and the stock back under the tail, from where its backing ends: the slots that are whole again are free, and
// the decode's boundaries refill them (the REFILL of fast_boundary).
bool Ds41Model::tail_give(std::string& err) {
    FastState* F = fast_;
    if (tail_range_ < 0 || vmap_->stock() == 0) return true;
    const size_t all = tail_.granules();
    bool ok = true;
    while (ok && vmap_->stock() > 0 && tail_mapped_ < all) {
        ok = vmap_->map(tail_range_, tail_mapped_, err);
        if (ok) ++tail_mapped_;
    }
    {
        std::lock_guard<std::mutex> lk(F->mu);
        const uint8_t* const end = F->xpool + tail_.backed_bytes(tail_mapped_);
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            for (int s = P.n_main; s < P.n; ++s)
                if (P.st[(size_t) s] == FastState::kHeld && P.slot_ptr(s) + P.stride <= end) P.st[(size_t) s] = FastState::kFree;
        }
    }
    ++elastic_gives_;
    return ok;
}

// The granules under the sequences' extents as they are now: what an extent no longer covers is unmapped, what it
// newly covers is mapped - out of the stock, and the tail's end when the stock is short - and zeroed, and what the
// stock has left goes back under the tail.  (With the rows' memory reserved at the load the stock is that memory
// and stays the rows': the tail is neither asked nor given.)  Called whenever an extent changed, with nothing
// queued that reads or writes rows outside the extents.
bool Ds41Model::elastic_sync(std::string& err) {
    FastState* F = fast_;
    if (!vmap_ || F == nullptr || rows_.arrays() == 0) return true;
    int64_t cap[kSeqs] = {};
    for (int q = 0; q < n_seqs_; ++q) cap[q] = arena_.extent(q).cap;
    struct Run {
        int range;
        size_t g0, g1;
    };
    std::vector<Run> add, drop;
    size_t n_add = 0;
    std::vector<std::pair<size_t, size_t>> need;
    for (int a = 0; a < rows_.arrays(); ++a) {
        const int r = row_range_[a];
        if (r < 0) continue;
        rows_.need(a, cap, need);
        size_t k = 0;
        for (size_t g = 0, N = vmap_->size(r); g < N; ++g) {
            while (k < need.size() && need[k].second <= g) ++k;
            const bool want = k < need.size() && need[k].first <= g;
            if (want == vmap_->mapped(r, g)) continue;
            auto& v = want ? add : drop;
            if (!v.empty() && v.back().range == r && v.back().g1 == g) ++v.back().g1;
            else v.push_back(Run{r, g, g + 1});
            n_add += want;
        }
    }
    if (add.empty() && drop.empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (pool_dynamic_ && pf_ != nullptr && prefill_lent()) {
        err = "deepseek41: the sequences' extents changed while a prompt holds the expert pool's tail";
        return false;
    }
    if (!drop.empty()) {
        if (!fast::cuda_ok(cudaDeviceSynchronize(), "glm cache: before rows' memory leaves", err)) return false;
        for (const Run& d : drop)
            for (size_t g = d.g0; g < d.g1; ++g)
                if (!vmap_->unmap(d.range, g, err)) return false;
    }
    if (n_add > vmap_->stock()) {
        if (!pool_dynamic_) {   // (the reserve covers every extent the arena grants: elastic.hpp's bound)
            err = "deepseek41: the memory reserved for the conversations (" + std::to_string(vmap_->stock()) +
                  " granules left) is short of " + std::to_string(n_add) + " for the sequences' extents";
            return false;
        }
        if (!tail_take(n_add - vmap_->stock(), err)) {
            std::string why;
            tail_give(why);   // (what was unmapped above is the pool's again)
            return false;
        }
    }
    bool ok = true;
    for (const Run& m : add) {
        for (size_t g = m.g0; ok && g < m.g1; ++g) ok = vmap_->map(m.range, g, err);
        // (a granule comes with what its last owner left there - expert bytes, another conversation's rows)
        ok = ok && fast::cuda_ok(cudaMemsetAsync(vmap_->base(m.range) + m.g0 * vmap_->granule(), 0,
                                                 (m.g1 - m.g0) * vmap_->granule(), F->cs),
                                 "glm cache: zeroing new rows", err);
    }
    ok = ok && fast::cuda_ok(cudaStreamSynchronize(F->cs), "glm cache: new rows", err);
    if (!ok) return false;
    if (pool_dynamic_) {
        if (vmap_->stock() > 0 && !tail_give(err)) return false;
        prefill_fit_now();
    }
    {   // (a line a change: a prompt's rows, an answer's next block, a conversation that left)
        size_t n_drop = 0;
        for (const Run& d : drop) n_drop += d.g1 - d.g0;
        char why[112];
        std::snprintf(why, sizeof why, "%zu granules mapped, %zu unmapped (%.1f ms)", n_add, n_drop,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        tail_log(why);
    }
    return true;
}


// Conversation snapshots retain DS4.1 windows and pending compressed rows.
bool Ds41Model::snapshot_save() {
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_ == nullptr) return false;
        const Ds41Geometry& g = m->g_;
        const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        int n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        cudaSetDevice(m->dev_);
        if (m->snap_ == nullptr && n_rec > 0 &&
            cudaMalloc(&m->snap_, (size_t) n_rec * run * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            m->snap_ = nullptr;
            cudaSetDevice(dev_);
            return false;
        }
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                cudaMemcpyAsync(m->snap_ + (size_t) k++ * run, m->state_ + m->kda_S_[(size_t) il], run * sizeof(float),
                                cudaMemcpyDeviceToDevice, m->fast_->cs);
        m->snap_pos_ = pos_;
        {
            const bool ok = m->dsv4_snap_copy(false, pos_);
            const bool synced = cudaStreamSynchronize(m->fast_->cs) == cudaSuccess;
            if (!ok || !synced) {
                m->snap_pos_ = -1;
                cudaSetDevice(dev_);
                return false;
            }
            continue;
        }

    }
    cudaSetDevice(dev_);
    return true;
}

bool Ds41Model::snapshot_restore() {
    dsv41_prefix_resume_ = PrefixCheckpoint{};
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ == nullptr || m->snap_pos_ < 0) return false;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        const Ds41Geometry& g = m->g_;
        const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        cudaSetDevice(m->dev_);
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                cudaMemcpyAsync(m->state_ + m->kda_S_[(size_t) il], m->snap_ + (size_t) k++ * run, run * sizeof(float),
                                cudaMemcpyDeviceToDevice, m->fast_->cs);
        {
            if (!m->dsv4_snap_copy(true, m->snap_pos_)) { cudaSetDevice(dev_); return false; }
        }

        if (cudaStreamSynchronize(m->fast_->cs) != cudaSuccess) { cudaSetDevice(dev_); return false; }
        m->pos_ = m->snap_pos_;
    }
    cudaSetDevice(dev_);
    dspark_reset();   // (its rings were written past the snapshot: the next prompt fills them again)
    return true;
}

}  // namespace mantic::core
