// src/program/pool_admission.hpp - whether the requests in flight leave room in the context pool for one more.
//
// The resident sequences share one arena of cache positions (src/core/seq_arena.hpp; mantic.yaml `context_pool`,
// else `max_context`).  An idle conversation can be given up when another needs its positions; a BUSY one cannot.
// So before a request touches the model it RESERVES positions - as the extent the arena would give a sequence of
// that length - and it starts only when the reservations of the requests in flight, with its own, fit in the pool.
// Until then it waits, and the requests behind it wait with it: they start in the order they arrived, so a long
// prompt is not overtaken for ever by short ones.
//
// WHAT IT RESERVES: its prompt and the first kAllowance tokens of its answer - not all it may generate.  (It used
// to be prompt + max_new, and clients ask for 256,000 tokens to write a few hundred: two requests in flight then
// held a 1M pool between them and a third waited for a whole answer.)  An answer that goes on past its reservation
// asks for more before the step that gets there (`grow`, kStep positions at a time), and is given it whenever the
// pool has it - a request in flight grows before one that has not started may start.  When the pool has none it
// waits at that step for another request to end.  When every request in flight waits like that, none of them will
// make room: the one that started last ends there (`stuck`), as an answer ends at its token limit.
//
// What that buys: the busy conversations' positions never exceed the pool (the arena packs their extents and the
// idle ones are dropped), so a step that was given its room always finds it.  A request alone always fits: one
// conversation is bounded by max_context, which the pool is never smaller than.
//
// Host-only; tests/pool_admission_test.cpp.
#pragma once

#include "../core/seq_arena.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

namespace mantic::program {

class PoolAdmission {
public:
    /// The tokens of its answer a request reserves when it starts (an answer this long never waits for room), and
    /// how many more a longer one asks for at a time.
    static constexpr int64_t kAllowance = 32768;
    static constexpr int64_t kStep = 8192;

    PoolAdmission(int64_t pool, int workers)
        : pool_(mantic::core::SeqArena(pool, 0).pool()), need_((size_t) std::max(1, workers), 0),
          order_((size_t) std::max(1, workers), 0), started_((size_t) std::max(1, workers), false),
          growing_((size_t) std::max(1, workers), false), ended_((size_t) std::max(1, workers), false) {}

    int64_t pool() const { return pool_; }

    /// The arena positions a sequence that reaches `positions` takes: its guard, rounded up as its extent is.
    static int64_t extent(int64_t positions) {
        const int64_t a = mantic::core::SeqArena::kAlign;
        return (std::max<int64_t>(positions, 1) + mantic::core::SeqArena::kGuard + a - 1) / a * a;
    }
    /// The positions a request asks for when it arrives: its prompt, the first `allowance` tokens of its answer and
    /// `margin` (a step's width) - never past `reach`, the most the request can come to.
    static int64_t first(int64_t prompt, int64_t max_new, int64_t margin, int64_t reach, int64_t allowance = kAllowance) {
        return std::min(prompt + std::min(max_new, std::max<int64_t>(allowance, 1)) + margin, reach);
    }

    /// Worker w's request has arrived and reserves `positions` (calls are in arrival order).
    void arrive(int w, int64_t positions) {
        need_[(size_t) w] = extent(positions);
        started_[(size_t) w] = growing_[(size_t) w] = ended_[(size_t) w] = false;
        line_.push_back(w);
    }
    /// It is first in line, its reservation fits beside the ones of the requests that have started, and none of
    /// those waits to grow (a request in flight comes before one that is not).
    bool may_start(int w, bool exclusive = false) const {
        return exclusive_ < 0 && (!exclusive || !reserved()) &&
               !line_.empty() && line_.front() == w && reserved() + need_[(size_t) w] <= pool_ && !any_growing();
    }
    void start(int w, bool exclusive = false) {
        if (exclusive) exclusive_ = w;
        leave_line(w);
        started_[(size_t) w] = true;
        order_[(size_t) w] = ++clock_;
    }
    /// Its request is over (or gave up waiting): the reservation and its place in line are released.
    void finish(int w) {
        if (exclusive_ == w) exclusive_ = -1;
        leave_line(w);
        started_[(size_t) w] = growing_[(size_t) w] = ended_[(size_t) w] = false;
        need_[(size_t) w] = 0;
    }

    /// Worker w's started request is about to reach `positions`.  true: its reservation covers them - it did, or
    /// the pool had the room and the reservation has grown.  false: the pool has not (nothing has changed).
    bool grow(int w, int64_t positions) {
        const int64_t e = extent(positions);
        int64_t& mine = need_[(size_t) w];
        if (e <= mine) return true;
        if (!started_[(size_t) w] || reserved() - mine + e > pool_) return false;
        mine = e;
        return true;
    }
    /// It waits for that room (on) / waits no longer.
    void waiting_to_grow(int w, bool on) { growing_[(size_t) w] = on && started_[(size_t) w]; }
    /// The worker whose request has to end for the others to go on: every started request waits to grow - none
    /// will end by itself and make room - and this is the one that started last.  -1: some started request is
    /// still running (or none has started); the ones that wait will be given room when it ends.
    int stuck() const {
        int last = -1;
        for (size_t i = 0; i < need_.size(); ++i) {
            if (!started_[i]) continue;
            if (!growing_[i]) return -1;
            if (last < 0 || order_[i] > order_[(size_t) last]) last = (int) i;
        }
        return last;
    }
    /// Worker w's request was picked by stuck(): it ends when it wakes (ended(w) tells it so).
    void end(int w) { ended_[(size_t) w] = started_[(size_t) w]; }
    bool ended(int w) const { return ended_[(size_t) w]; }

    /// The positions reserved by the requests that have started.
    int64_t reserved() const {
        int64_t sum = 0;
        for (size_t i = 0; i < need_.size(); ++i) sum += started_[i] ? need_[i] : 0;
        return sum;
    }
    int64_t need(int w) const { return need_[(size_t) w]; }
    int waiting() const { return (int) line_.size(); }

private:
    void leave_line(int w) { line_.erase(std::remove(line_.begin(), line_.end(), w), line_.end()); }
    bool any_growing() const {
        for (size_t i = 0; i < growing_.size(); ++i)
            if (started_[i] && growing_[i] && !ended_[i]) return true;
        return false;
    }
    int exclusive_ = -1;  // calibration changes the global CPU lane
    int64_t pool_;
    std::vector<int64_t> need_;
    std::vector<uint64_t> order_;   // when each started (stuck: the last one ends)
    std::vector<bool> started_, growing_, ended_;
    std::deque<int> line_;
    uint64_t clock_ = 0;
};

}  // namespace mantic::program
