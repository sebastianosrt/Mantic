// Room in the context pool for the requests in flight (src/program/pool_admission.hpp): a request starts when the
// reservations fit, waits in arrival order when they do not - and, with the baton (scheduler.hpp), such waiters
// sleep through the others' steps and wake when one of them ends.
#include "../src/program/pool_admission.hpp"
#include "../src/program/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using mantic::core::SeqArena;
using mantic::program::PoolAdmission;
using mantic::program::Turns;

namespace {

// a test that deadlocks must fail, not hang
struct Watchdog {
    std::atomic<bool> done{false};
    std::thread th;
    explicit Watchdog(const char* what) : th([this, what] {
        for (int i = 0; i < 6000 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!done.load()) {
            std::fprintf(stderr, "pool_admission_test: %s did not finish\n", what);
            std::abort();
        }
    }) {}
    ~Watchdog() {
        done.store(true);
        th.join();
    }
};

}  // namespace

int main() {
    const int64_t K = SeqArena::kAlign;
    {   // Only three sessions could be allocated. The fourth remains first
        // in line and must recheck room after a decoder grew in the meantime.
        PoolAdmission a(262144, 4);
        for (int w = 0; w < 4; ++w) {
            a.arrive(w, PoolAdmission::first(32756, 200000, 8, 232764));
            assert(a.may_start(w));
            if (w < 3) a.start(w);
        }
        assert(a.reserved() == 3 * 65536 && a.grow(0, 65533));
        assert(!a.may_start(3));
        a.finish(0);
        assert(a.may_start(3) && !a.may_start(3, true));
        a.finish(1);
        a.finish(2);
        assert(a.may_start(3, true));
        a.start(3, true);
        a.arrive(0, 50);
        assert(!a.may_start(0));
        a.finish(3);
        assert(a.may_start(0));
    }
    {   // the arithmetic: a reservation is the extent the arena gives a sequence of that length
        assert(PoolAdmission::extent(1) == K);
        assert(PoolAdmission::extent(K - SeqArena::kGuard) == K);
        assert(PoolAdmission::extent(K - SeqArena::kGuard + 1) == 2 * K);
        PoolAdmission a(524288, 5);
        assert(a.pool() == 524288);
        // one conversation at the context's limit fits alone (the pool is never smaller than max_context)
        a.arrive(0, 524288 - SeqArena::kGuard);
        assert(a.may_start(0));
        a.start(0);
        assert(a.reserved() == 524288 && a.waiting() == 0);
        a.arrive(1, 1);
        assert(!a.may_start(1));           // nothing fits beside it
        a.finish(0);
        assert(a.may_start(1));
        a.finish(1);
        assert(a.reserved() == 0 && a.waiting() == 0);
    }
    {   // what the sessions round could not do: two agents at 270K in the 524,288 the conversations share
        PoolAdmission a(524288, 5);
        a.arrive(0, 270000 + 32768);
        a.arrive(1, 270000 + 32768);
        a.arrive(2, 20000 + 4096);
        assert(a.may_start(0));
        a.start(0);
        assert(!a.may_start(1));           // the second waits for the first ...
        assert(!a.may_start(2));           // ... and the short one behind it does not overtake it
        a.finish(0);
        assert(a.may_start(1) && !a.may_start(2));
        a.start(1);
        assert(a.may_start(2));            // beside the second there is room for the short one
        a.start(2);
        a.finish(1);
        a.finish(2);
        // four at 100K with 32K answers: three run, the fourth waits; with a 1M pool all four run
        PoolAdmission b(524288, 5), c(1048576, 5);
        for (int w = 0; w < 4; ++w) {
            b.arrive(w, 100000 + 32768);
            c.arrive(w, 100000 + 32768);
        }
        int started_b = 0, started_c = 0;
        for (int w = 0; w < 4; ++w) {
            if (b.may_start(w)) { b.start(w); ++started_b; }
            if (c.may_start(w)) { c.start(w); ++started_c; }
        }
        assert(started_b == 3 && started_c == 4);
        // a request that gives up waiting (a STOP) leaves the line: the one behind it is first
        PoolAdmission d(8192, 5);
        d.arrive(0, 6000);
        d.start(0);
        d.arrive(1, 6000);
        d.arrive(2, 1000);
        assert(!d.may_start(2));
        d.finish(1);
        assert(d.may_start(2));
    }
    {   // with the baton: the waiters sleep while the admitted requests step, and start as those end - every
        // request runs, never more reserved than the pool holds, in the order they arrived
        Turns t(5);
        PoolAdmission a(8 * K, 5);
        Watchdog dog("the waiting requests");
        std::atomic<int> stage{0};
        std::vector<int> started;          // (written by the baton's holder only)
        int64_t most = 0;
        int steps = 0;
        const auto request = [&](int w, int64_t positions, int own_steps) {
            while (stage.load() < w) std::this_thread::yield();   // arrival order: worker 0, 1, 2, 3
            t.line_up(w);
            stage.store(w + 1);
            t.wait_turn(w);
            a.arrive(w, positions);
            for (;;) {
                const uint64_t seen = t.changes();
                if (a.may_start(w)) break;
                const bool waited = t.wait_change(w, seen);
                assert(waited);            // (somebody else is in flight whenever it has to wait)
            }
            a.start(w);
            t.signal();
            started.push_back(w);
            most = std::max(most, a.reserved());
            assert(a.reserved() <= a.pool());
            for (int i = 0; i < own_steps; ++i) {
                ++steps;
                t.pause(w);                // (the others' steps: a waiter must not be handed the baton to spin)
            }
            a.finish(w);
            t.signal();
            t.leave(w);
        };
        std::vector<std::thread> th;
        th.emplace_back(request, 0, 5 * K - 8, 400);   // 5 of the 8 extents
        th.emplace_back(request, 1, 5 * K - 8, 300);   // waits for 0
        th.emplace_back(request, 2, 2 * K - 8, 200);   // fits beside 0, but is behind 1: waits, then runs beside 1
        th.emplace_back(request, 3, 1 * K - 8, 100);   // fits beside 1 and 2
        for (auto& x : th) x.join();
        assert((started == std::vector<int>{0, 1, 2, 3}));
        assert(steps == 1000 && most <= 8 * K && a.reserved() == 0 && a.waiting() == 0);
    }
    {   // a waiter alone is told so instead of sleeping for ever; a signal from a thread that holds no baton (the
        // engine's reader, on a STOP) wakes the ones that wait, and each gets the baton back in turn
        Turns t(3);
        Watchdog dog("the signalled waiters");
        t.enter(0);
        assert(!t.wait_change(0, t.changes()));
        std::atomic<int> asleep{0}, woke{0};
        std::thread other([&] {
            t.enter(1);                                // (0 holds the baton: 1 gets it when 0 waits)
            const uint64_t seen = t.changes();
            asleep.fetch_add(1);
            const bool waited = t.wait_change(1, seen);
            assert(waited);
            woke.fetch_add(1);
            t.leave(1);
        });
        while (t.waiting() < 1) std::this_thread::yield();
        std::thread reader([&] {
            while (asleep.load() < 2) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            t.signal();
        });
        const uint64_t seen = t.changes();
        asleep.fetch_add(1);
        const bool waited = t.wait_change(0, seen);
        assert(waited);
        woke.fetch_add(1);
        t.leave(0);
        other.join();
        reader.join();
        assert(woke.load() == 2);
    }
    {   // WHAT A REQUEST RESERVES: its prompt and the first kAllowance tokens of its answer, not all it may write
        const int64_t R = PoolAdmission::kAllowance, margin = 8, ctx = 524288 - SeqArena::kGuard;
        const auto reach = [&](int64_t prompt, int64_t max_new) { return std::min(prompt + max_new + margin, ctx); };
        assert(PoolAdmission::first(100000, 256000, margin, reach(100000, 256000)) == 100000 + R + margin);
        assert(PoolAdmission::first(100000, 64, margin, reach(100000, 64)) == 100000 + 64 + margin);   // a short limit
        assert(PoolAdmission::first(510000, 256000, margin, reach(510000, 256000)) == ctx);          // the context's end
        // the three agents of 24 November (42K, 143K and 207K, each asking for 256,000 tokens): with the whole
        // answer reserved two of them held a 1M pool and the third waited for an answer to end; now all three run,
        // in the 524,288 positions conversations share by default too
        for (const int64_t pool : {(int64_t) 1048576, (int64_t) 524288}) {
            PoolAdmission a(pool, 5);
            const int64_t prompts[3] = {42000, 143000, 207000};
            for (int w = 0; w < 3; ++w) a.arrive(w, PoolAdmission::first(prompts[w], 256000, margin, reach(prompts[w], 256000)));
            for (int w = 0; w < 3; ++w) {
                assert(a.may_start(w));
                a.start(w);
            }
            assert(a.reserved() <= a.pool());
            PoolAdmission old(pool, 5);          // (as it was: prompt + max_new)
            for (int w = 0; w < 3; ++w) old.arrive(w, reach(prompts[w], 256000));
            int started = 0;
            for (int w = 0; w < 3; ++w)
                if (old.may_start(w)) { old.start(w); ++started; }
            assert(started == (pool == 1048576 ? 2 : 1));
        }
    }
    {   // AN ANSWER GROWS: covered positions cost nothing, more is given while the pool has it, and never beyond
        PoolAdmission a(8 * K, 5);
        a.arrive(0, 3 * K - 8);
        assert(!a.grow(0, 3 * K));              // (not started: it holds nothing yet)
        a.start(0);
        assert(a.need(0) == 3 * K && a.grow(0, 3 * K - 8) && a.grow(0, 1) && a.need(0) == 3 * K);
        assert(a.grow(0, 3 * K) && a.need(0) == 4 * K);     // (the guard takes it into the next extent)
        a.arrive(1, 4 * K - 8);
        a.start(1);
        assert(a.reserved() == 8 * K);
        assert(!a.grow(0, 4 * K) && a.need(0) == 4 * K);    // the pool is held: nothing changes
        assert(a.stuck() == -1);                // 1 is running: it will end and make room
        a.waiting_to_grow(0, true);
        assert(a.stuck() == -1);
        // a request in flight grows before one that has not started may start
        a.arrive(2, 1);
        a.finish(1);
        assert(!a.may_start(2));
        assert(a.grow(0, 4 * K));
        a.waiting_to_grow(0, false);
        assert(a.may_start(2));
        a.start(2);
        // every request in flight waits to grow: the one that started last ends, the others then go on
        a.arrive(3, 2 * K - 8);
        a.start(3);                             // 5 K + 1 K + 2 K = the pool
        assert(a.reserved() == 8 * K);
        assert(!a.grow(0, 5 * K) && !a.grow(2, K) && !a.grow(3, 2 * K));
        a.waiting_to_grow(0, true);
        a.waiting_to_grow(2, true);
        assert(a.stuck() == -1);                // 3 still runs
        a.waiting_to_grow(3, true);
        assert(a.stuck() == 3);
        a.end(3);
        assert(a.ended(3) && !a.ended(0) && a.stuck() == 3);   // (until it has gone, it is still the one)
        a.finish(3);
        assert(!a.ended(3) && a.stuck() == 2);  // (2 and 0 still wait: had nothing been freed, 2 would be next)
        assert(a.grow(0, 5 * K));               // ... but 3's positions are free
        a.waiting_to_grow(0, false);
        assert(a.stuck() == -1);
        a.finish(0);
        a.finish(2);
        assert(a.reserved() == 0 && a.waiting() == 0 && a.stuck() == -1);
    }
    {   // with the baton, the engine's own loop (main.cpp room_ahead): answers that outgrow their reservations wait
        // for each other's end, the last started of a set that all wait ends early, nobody sleeps for ever
        Turns t(4);
        PoolAdmission a(8 * K, 4);
        Watchdog dog("the growing requests");
        std::atomic<int> stage{0};
        int cut[3] = {0, 0, 0};                 // (written by the baton's holder only)
        int64_t wrote[3] = {0, 0, 0}, most = 0;
        const auto request = [&](int w, int64_t prompt, int64_t tokens) {
            while (stage.load() < w) std::this_thread::yield();
            t.line_up(w);
            stage.store(w + 1);
            // pause() returns immediately with an empty queue. Keep worker 0
            // from finishing before its two competitors have lined up.
            while (stage.load() < 3) std::this_thread::yield();
            t.wait_turn(w);
            a.arrive(w, prompt);
            for (;;) {
                const uint64_t seen = t.changes();
                if (a.may_start(w)) break;
                const bool waited = t.wait_change(w, seen);
                assert(waited);
            }
            a.start(w);
            t.signal();
            int64_t at = prompt;
            for (int64_t i = 0; i < tokens && !cut[w]; ++i) {
                bool slept = false;
                for (;;) {                      // room for the next position
                    const uint64_t seen = t.changes();
                    if (a.ended(w)) { cut[w] = 1; break; }
                    if (a.grow(w, at + 1)) break;
                    a.waiting_to_grow(w, true);
                    const int last = a.stuck();
                    if (last == w) { cut[w] = 1; break; }
                    if (last >= 0 && !a.ended(last)) {
                        a.end(last);
                        t.signal();
                    }
                    slept = true;
                    const bool waited = t.wait_change(w, seen);
                    assert(waited);
                }
                a.waiting_to_grow(w, false);
                if (slept) t.signal();
                if (cut[w]) break;
                ++at;
                ++wrote[w];
                most = std::max(most, a.reserved());
                assert(a.reserved() <= a.pool());
                t.pause(w);
            }
            a.finish(w);
            t.signal();
            t.leave(w);
        };
        // 0 and 1 hold 3 extents each and want 3 more each (the pool has 2 left); 2 holds 1 and its short answer
        // fits in it.  2 ends by itself - while it runs nobody is cut - then 0 and 1 both wait with the pool full:
        // 1 started last and ends early, 0 completes.
        std::vector<std::thread> th;
        th.emplace_back(request, 0, 3 * K - 8, 3 * K);
        th.emplace_back(request, 1, 3 * K - 8, 3 * K);
        th.emplace_back(request, 2, K / 2, 64);
        for (auto& x : th) x.join();
        assert(!cut[0] && wrote[0] == 3 * K);
        assert(cut[1] && wrote[1] > 0 && wrote[1] < 3 * K);
        assert(!cut[2] && wrote[2] == 64);
        assert(most <= 8 * K && a.reserved() == 0 && a.waiting() == 0);
    }
    std::printf("pool_admission_test: ok\n");
    return 0;
}
