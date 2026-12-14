// The serve loop's baton (src/program/scheduler.hpp) with plain threads: one runner at a time, steps computed
// together, no worker left waiting, and a step's workers served before anyone else.
#include "../src/program/scheduler.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using mantic::program::Turns;

namespace {

std::atomic<int> inside{0};       // workers running right now: never more than one
struct Guard {
    Guard() { assert(inside.fetch_add(1) == 0); }
    ~Guard() { assert(inside.fetch_sub(1) == 1); }
};

struct Request {
    int worker = -1, value = 0, result = -1;
};

// a test that deadlocks must fail, not hang
struct Watchdog {
    std::atomic<bool> done{false};
    std::thread th;
    explicit Watchdog(const char* what) : th([this, what] {
        for (int i = 0; i < 6000 && !done.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!done.load()) {
            std::fprintf(stderr, "scheduler_test: %s did not finish\n", what);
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
    {   // a request alone: its step runs at once, a batch of one
        Turns t(4);
        t.enter(0);
        int ran = 0;
        Request r{0, 7};
        t.step(0, &r, [&](const std::vector<std::pair<int, void*>>& b) {
            assert(b.size() == 1 && b[0].first == 0 && b[0].second == &r);
            ++ran;
        });
        t.pause(0);
        t.leave(0);
        assert(ran == 1 && t.batches() == 1);
    }
    {   // four requests stepping: every step is computed, together once they are all there
        Turns t(4);
        Watchdog dog("the joint steps");
        std::atomic<int> computed{0}, largest{0};
        const int steps = 2000;
        std::vector<std::thread> th;
        for (int w = 0; w < 4; ++w)
            th.emplace_back([&, w] {
                t.enter(w);
                t.decoding(w, true);
                for (int i = 0; i < steps; ++i) {
                    Guard g;
                    Request r{w, i};
                    inside.fetch_sub(1);   // (the baton is given away inside step)
                    t.step(w, &r, [&](const std::vector<std::pair<int, void*>>& b) {
                        Guard run;
                        largest.store(std::max(largest.load(), (int) b.size()));
                        for (const auto& [worker, p] : b) {
                            auto* q = (Request*) p;
                            assert(q->worker == worker && q->result < 0);
                            q->result = q->value * 2;
                            computed.fetch_add(1);
                        }
                    });
                    inside.fetch_add(1);
                    assert(r.result == 2 * i);
                }
                t.decoding(w, false);
                t.leave(w);
            });
        for (auto& x : th) x.join();
        assert(computed.load() == 4 * steps && largest.load() == 4);
        assert(t.batches() < (uint64_t) (4 * steps));   // (not one batch a step)
        std::printf("scheduler_test: %d steps in %llu batches\n", 4 * steps, (unsigned long long) t.batches());
    }
    {   // a worker that keeps its own steps (pause) beside workers that hand theirs over: nobody starves
        Turns t(4);
        Watchdog dog("the mixed loops");
        std::atomic<int> turns{0}, computed{0};
        std::vector<std::thread> th;
        th.emplace_back([&] {
            t.enter(0);
            for (int i = 0; i < 500; ++i) {
                { Guard g; turns.fetch_add(1); }
                t.pause(0);
            }
            t.leave(0);
        });
        for (int w = 1; w < 4; ++w)
            th.emplace_back([&, w] {
                t.enter(w);
                for (int i = 0; i < 300; ++i) {
                    Request r{w, i};
                    t.step(w, &r, [&](const std::vector<std::pair<int, void*>>& b) {
                        Guard run;
                        for (const auto& item : b) {
                            ((Request*) item.second)->result = 1;
                            computed.fetch_add(1);
                        }
                    });
                    assert(r.result == 1);
                }
                t.leave(w);
            });
        for (auto& x : th) x.join();
        assert(turns.load() == 500 && computed.load() == 900);
    }
    {   // a step's workers take their results in before a newcomer runs
        Turns t(4);
        Watchdog dog("the order after a step");
        std::atomic<int> stage{0};
        std::vector<int> order;   // (written by the baton's holder only)
        std::thread a([&] {
            t.enter(0);
            stage.store(1);
            while (t.waiting() < 1) std::this_thread::yield();    // worker 1 is in line for the baton
            Request r{0, 0};
            t.step(0, &r, [](const auto&) {});                    // -> worker 1 runs, hands its step over, 0 and 1 computed
            order.push_back(0);
            t.leave(0);
        });
        std::thread b([&] {
            while (stage.load() < 1) std::this_thread::yield();
            t.enter(1);
            Request r{1, 0};
            t.step(1, &r, [&](const std::vector<std::pair<int, void*>>& batch) {
                assert(batch.size() == 2);
                stage.store(3);
                while (t.waiting() < 1) std::this_thread::yield();    // the newcomer joins the line during the step
            });
            order.push_back(1);
            t.leave(1);
        });
        std::thread c([&] {
            while (stage.load() < 3) std::this_thread::yield();
            t.enter(2);
            order.push_back(2);
            t.leave(2);
        });
        a.join();
        b.join();
        c.join();
        assert(order.size() == 3 && order[2] == 2);   // 0 and 1 first, whatever their order; the newcomer last
    }
    std::printf("scheduler_test: ok\n");
    return 0;
}
