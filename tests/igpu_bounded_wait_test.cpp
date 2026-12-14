#include "igpu/bounded_wait.hpp"

#include <cassert>
#include <cstdio>
#include <stdexcept>

int main() {
    using namespace mantic::igpu;
    using Clock = std::chrono::steady_clock;
    std::atomic<unsigned> waiters{0};
    Clock::time_point time{};
    int tries = 0, clocks = 0, pauses = 0;
    const auto now = [&] { ++clocks; return time; };
    const auto pause = [&] { ++pauses; time += std::chrono::microseconds(1); };
    assert(rows_wait_env(nullptr) == 0 && rows_wait_env("") == 0 && rows_wait_env("no") == 0);
    assert(rows_wait_env("-1") == 0 && rows_wait_env("2x") == 0 && rows_wait_env("0") == 0);
    assert(rows_wait_env("2000") == 2000 && rows_wait_env("99999999999999999999999") == 2000);
    assert(rows_wait_us(-1) == 0 && rows_wait_us(2001) == 2000);
    // Disabled means exactly one attempt and no waiter registration/clock read.
    assert(!bounded_rows_lock(0, waiters, [&] { ++tries; assert(waiters == 0); return false; }, now, pause));
    assert(tries == 1 && clocks == 0 && pauses == 0 && waiters == 0);
    // Deterministic injected contention, then release. Pokes see a waiter for
    // every acquisition attempt; the caller submits once after acquisition.
    tries = 0;
    int submissions = 0;
    const bool acquired = bounded_rows_lock(20, waiters, [&] {
        assert(waiters.load() == 1);
        return ++tries == 5;
    }, now, pause);
    if (acquired) ++submissions;
    assert(acquired && tries == 5 && submissions == 1 && waiters == 0);
    // No attempt may run after the deadline, even if the pause advances beyond it.
    time = {}; tries = 0;
    assert(!bounded_rows_lock(2001, waiters, [&] { ++tries; assert(waiters == 1); return false; }, now,
        [&] { time += std::chrono::microseconds(2000); }));
    assert(tries == 1 && time == Clock::time_point{} + std::chrono::microseconds(2000) && waiters == 0);
    // Existing waiters are neither stolen nor reset; scope exit handles failure.
    waiters = 2; time = {};
    try {
        bounded_rows_lock(1, waiters, [&]() -> bool { assert(waiters == 3); throw std::runtime_error("fault"); }, now, pause);
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(waiters == 2);
    std::puts("PASS bounded wait: legacy single try, contention, one submission, deadline, clamp, scoped waiters");
}
