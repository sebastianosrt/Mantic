// src/core/seq_arena.hpp - what each resident sequence holds of the attention cache.
//
// The KV slots' compressed rows and index keys are arrays of positions.  A resident sequence (a conversation the
// engine keeps: Ds41Model::kSeqs of them) has a HOME there: `home` positions of addresses that are its own for good.
// Its rows never move, and the kernels are handed the arrays at its home's base, so a sequence starts at row 0
// wherever it lies.  Addresses cost nothing; memory does, and it is mapped under what the sequences hold
// (src/core/elastic.hpp).  So this file counts: a sequence's EXTENT is the first `cap` positions of its home; it
// asks for room before it writes (`ensure`) and gets it while the extents together stay inside `pool` positions
// (mantic.yaml `context_pool`, or what the card can give) - the other sequences' extents are cut back to what they
// hold when that makes the room.  What the arena cannot do is decide which conversation to forget: when the
// positions in use leave no room, `ensure` says so and changes nothing - the caller drops a sequence (`release`)
// and asks again.
//
// Host-only and deterministic (tests/seq_arena_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace mantic::core {

class SeqArena {
public:
    static constexpr int64_t kAlign = 1024;    // an extent's capacity is a multiple of this many positions
    // positions an extent keeps past the last one its sequence may use: a ratio-2 slot's row of the pair still open
    // lies there. Four keep that row inside the extent, and stay inside the eight a request's budget reserves - so a
    // lone conversation reaches what it reached when the arena was its own.
    static constexpr int64_t kGuard = 4;
    static constexpr int64_t kGrow = 16384;    // legacy lookahead, when there is room
    static constexpr int64_t kDecodeStep = 4096;
    struct Extent {
        int64_t base = 0, cap = 0;             // cap 0: the sequence holds nothing (its base is its home's all the same)
    };

    SeqArena() = default;
    /// n sequences that hold `pool` positions together at most and `home` each (0: the pool - one sequence's reach).
    SeqArena(int64_t pool, int n, int64_t home = 0, bool dynamic_kv = false)
        : pool_(up(pool)), home_(home > 0 ? up(home) : up(pool)), ext_((size_t) std::max(0, n)), dynamic_kv_(dynamic_kv) {
        for (size_t i = 0; i < ext_.size(); ++i) ext_[i].base = (int64_t) i * home_;
    }

    int64_t pool() const { return pool_; }
    int64_t home() const { return home_; }
    int size() const { return (int) ext_.size(); }
    const Extent& extent(int i) const { return ext_[(size_t) i]; }
    /// The positions sequence i may use: [0, usable(i)).
    int64_t usable(int i) const { return std::max<int64_t>(0, ext_[(size_t) i].cap - kGuard); }
    int64_t held() const {
        int64_t sum = 0;
        for (const Extent& e : ext_) sum += e.cap;
        return sum;
    }
    void release(int i) { ext_[(size_t) i].cap = 0; }

    /// Sequence i's extent cut back to positions [0, used) and room to grow.  true: it shrank.
    bool trim(int i, int64_t used) {
        Extent& e = ext_[(size_t) i];
        const int64_t keep = used > 0 ? std::min(e.cap, up(used + kGuard + (dynamic_kv_ ? 0 : kGrow))) : 0;
        if (keep == e.cap) return false;
        e.cap = keep;
        return true;
    }

    /// Room for positions [0, need) of sequence i.  used[j]: the positions sequence j holds data in (0: none) -
    /// what its extent may be cut back to.  false: the sequences in use leave no room (nothing has changed; drop one
    /// and ask again).  true: sequence i's extent holds them, and other extents may have shrunk.
    bool ensure(int i, int64_t need, const int64_t* used, bool decode = false) {
        const size_t n = ext_.size();
        Extent& mine = ext_[(size_t) i];
        const int64_t want = up(need + kGuard);
        if (want > pool_ || want > home_) return false;
        if (mine.cap >= want) return true;
        int64_t others = 0;
        for (size_t j = 0; j < n; ++j)
            if ((int) j != i) others += ext_[j].cap;
        if (others + want > pool_) {
            // the others cut back to what they hold: with room to grow where that leaves enough, without where not
            bool fits = false;
            for (int64_t slack = dynamic_kv_ ? 0 : kGrow; slack >= 0; slack -= kGrow) {
                std::vector<int64_t> keep(n, 0);
                int64_t sum = 0;
                for (size_t j = 0; j < n; ++j) {
                    if ((int) j == i || ext_[j].cap == 0) continue;
                    keep[j] = used[j] > 0 ? std::min(ext_[j].cap, up(used[j] + kGuard + slack)) : 0;
                    sum += keep[j];
                }
                if (sum + want > pool_) continue;
                for (size_t j = 0; j < n; ++j)
                    if ((int) j != i) ext_[j].cap = keep[j];
                others = sum;
                fits = true;
                break;
            }
            if (!fits) return false;
        }
        // Prompt and restore sizes are known. During generation amortize mapping across
        // a few thousand tokens, only when this step actually crosses the old extent.
        const int64_t target = dynamic_kv_ ? (decode ? std::max(want, mine.cap + kDecodeStep) : want)
                                           : want + kGrow;
        mine.cap = std::min({home_, target, pool_ - others});
        return true;
    }

private:
    static int64_t up(int64_t positions) { return (std::max<int64_t>(positions, 1) + kAlign - 1) / kAlign * kAlign; }
    int64_t pool_ = 0, home_ = 0;
    std::vector<Extent> ext_;
    bool dynamic_kv_ = false;
};

}  // namespace mantic::core
