// src/program/scheduler.hpp - whose turn it is: the serve loop's requests share one model.
//
// Each request in flight runs on its own worker thread, and exactly one worker runs at a time - the one holding the
// BATON.  Everything a request touches that is shared (the model, the device, stdout, the sessions' bookkeeping) is
// touched only by the baton's holder, so the request path stays the sequential code it was; what changes is where it
// may be suspended:
//
//   enter / leave   a request starts / ends.  Between them a worker gives the baton away only inside pause and step.
//   pause           "the others' turn": the workers waiting to run go first, then this one continues.  A decode loop
//                   that keeps its own steps calls it once an iteration - requests then take turns step by step.
//   step            a decode step that can be computed TOGETHER with the other requests' steps.  The worker hands its
//                   request over and waits; when no worker is left that could still add one, the last to arrive runs
//                   them all (`run`, with the baton) and everyone gets its result.  A request alone runs its own step
//                   at once, with no hand-over at all.
//   wait_change     "not until another request has ended": the worker sleeps until one has (or signal() says that
//                   something else it may wait for has happened), then lines up again.
//
// Order.  Workers waiting to run are served first come, first served.  The workers of a step just computed go to the
// FRONT of that line: each still has to take its result in (which of its drafted tokens held, the drafter's context),
// and that reads device buffers the next window overwrites - so nothing else may run a window before they have.
// A prompt read is ordinary held time: its worker never calls pause or step while it reads, so the others wait
// (the read borrows most of the expert pool - nothing could decode beside it).
//
// Host-only; tests/scheduler_test.cpp runs it with plain threads.
#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace mantic::program {

class Turns {
public:
    explicit Turns(int workers) : slot_((size_t) std::max(1, workers)) {}

    int workers() const { return (int) slot_.size(); }

    /// Wait for the baton (first come, first served).
    void enter(int w) {
        line_up(w);
        wait_turn(w);
    }
    /// enter in two halves, for a caller that must fix its place before anyone else can take one (the serve loop
    /// hands requests out in the order they arrived: a worker lines up while it still holds the job queue, so the
    /// requests run their prompts in arrival order whichever worker thread wakes first).
    void line_up(int w) {
        std::lock_guard<std::mutex> lk(mu_);
        ++active_;
        if (owner_ < 0) owner_ = w;
        else ready_.push_back(w);
    }
    void wait_turn(int w) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return owner_ == w; });
    }

    /// Give the baton away for good (the request is over).
    void leave(int w) {
        std::unique_lock<std::mutex> lk(mu_);
        (void) w;
        --active_;
        ++changes_;
        pass();
    }

    /// WAITING FOR ROOM.  A request that cannot go on until another one ends (the context pool is reserved by the
    /// requests in flight, no session is free) gives the baton away and sleeps until something it may be waiting for
    /// has happened: a request left, or signal() said so (a request was admitted, a STOP arrived).  It then takes a
    /// place in line again and returns with the baton - to look again, and to wait again if need be.
    ///   seen: changes() as it was BEFORE the caller looked; a change since then returns without sleeping.
    ///   false, at once: no other worker is in flight - nothing will change, the caller must not wait.
    /// (pause is not a way to wait: two waiters would hand the baton to each other and no step would ever run.)
    uint64_t changes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return changes_;
    }
    bool wait_change(int w, uint64_t seen) {
        std::unique_lock<std::mutex> lk(mu_);
        if (active_ <= 1) return false;
        pass();
        cv_.wait(lk, [&] { return changes_ != seen; });
        if (owner_ < 0) owner_ = w;
        else ready_.push_back(w);
        cv_.wait(lk, [&] { return owner_ == w; });
        return true;
    }
    /// Something a waiting request may depend on has changed (any thread may say so).
    void signal() {
        std::lock_guard<std::mutex> lk(mu_);
        ++changes_;
        cv_.notify_all();
    }

    /// The others' turn, then this worker's again.  Returns at once when nobody else wants to run.
    void pause(int w) {
        std::unique_lock<std::mutex> lk(mu_);
        if (ready_.empty() && !any_pending()) return;
        if (ready_.empty()) {
            // only workers waiting for a step: theirs is computed now (one of them runs it), then it is this one's turn
            ready_.push_back(w);
            owner_ = first_pending();
            force_ = true;
            cv_.notify_all();
        } else {
            ready_.push_back(w);
            pass();
        }
        cv_.wait(lk, [&] { return owner_ == w; });
    }

    /// One decode step.  `run(batch)` computes every request of `batch` (pairs of worker and its `request`, in the
    /// order they were handed over); it is called by exactly one of their workers, holding the baton.  Returns, with
    /// the baton, once this worker's request has been computed.
    template <class Run>
    void step(int w, void* request, Run&& run) {
        std::unique_lock<std::mutex> lk(mu_);
        Slot& mine = slot_[(size_t) w];
        mine.request = request;
        mine.pending = true;
        mine.done = false;
        mine.order = ++order_;
        for (;;) {
            if (mine.done) {
                mine.done = false;
                return;
            }
            if (ready_.empty() || force_) {
                force_ = false;
                std::vector<std::pair<int, void*>> batch;
                for (size_t i = 0; i < slot_.size(); ++i)
                    if (slot_[i].pending) batch.emplace_back((int) i, slot_[i].request);
                std::sort(batch.begin(), batch.end(), [&](const auto& a, const auto& b) {
                    return slot_[(size_t) a.first].order < slot_[(size_t) b.first].order;
                });
                lk.unlock();
                run(batch);
                lk.lock();
                ++batches_;
                for (size_t k = batch.size(); k-- > 0;) {
                    const int p = batch[k].first;
                    slot_[(size_t) p].pending = false;
                    if (p == w) continue;
                    slot_[(size_t) p].done = true;
                    ready_.push_front(p);
                }
                return;
            }
            pass();
            cv_.wait(lk, [&] { return owner_ == w; });
        }
    }

    /// The requests in their decode phase: a decode loop asks before a step whether it has company.
    void decoding(int w, bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        slot_[(size_t) w].decoding = on;
    }
    int decoders() const {
        std::lock_guard<std::mutex> lk(mu_);
        int n = 0;
        for (const Slot& s : slot_) n += s.decoding ? 1 : 0;
        return n;
    }
    uint64_t batches() const {
        std::lock_guard<std::mutex> lk(mu_);
        return batches_;
    }
    /// The workers in line for the baton right now (the ones waiting for a step are not in it).
    int waiting() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (int) ready_.size();
    }

private:
    struct Slot {
        void* request = nullptr;
        uint64_t order = 0;
        bool pending = false, done = false, decoding = false;
    };
    bool any_pending() const {
        for (const Slot& s : slot_)
            if (s.pending) return true;
        return false;
    }
    int first_pending() const {
        int best = -1;
        for (size_t i = 0; i < slot_.size(); ++i)
            if (slot_[i].pending && (best < 0 || slot_[i].order < slot_[(size_t) best].order)) best = (int) i;
        return best;
    }
    // the baton to the next worker waiting to run; with none, to a worker waiting for a step (it computes the steps
    // handed over so far); with neither, to nobody
    void pass() {
        if (!ready_.empty()) {
            owner_ = ready_.front();
            ready_.pop_front();
        } else {
            owner_ = first_pending();
            force_ = owner_ >= 0;
        }
        cv_.notify_all();
    }

    mutable std::mutex mu_;
    std::condition_variable cv_;
    int owner_ = -1;
    bool force_ = false;          // the baton's holder computes the steps handed over, whoever else waits to run
    std::deque<int> ready_;
    std::vector<Slot> slot_;
    uint64_t order_ = 0, batches_ = 0;
    int active_ = 0;              // workers between line_up and leave
    uint64_t changes_ = 0;        // leaves and signals: what wait_change sleeps on
};

}  // namespace mantic::program
