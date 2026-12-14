#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>

namespace mantic::igpu {

inline int rows_wait_us(int value) { return std::clamp(value, 0, 2000); }
inline int rows_wait_env(const char* value) {
    if (!value || !value[0]) return 0;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end || parsed <= 0) return 0;
    return int(std::min(parsed, 2000L));
}

// Acquires only the host mutex. The caller performs validation/submission once
// after success; neither queued GPU work nor a live reservation is retried.
// Injected clock/pause operations keep the deadline tests deterministic.
template<class TryLock, class Now, class Pause>
bool bounded_rows_lock(int requested_us, std::atomic<unsigned>& waiters,
                       TryLock&& try_lock, Now&& now, Pause&& pause) {
    const int limit = rows_wait_us(requested_us);
    if (limit == 0) return try_lock(); // exact legacy single try, no clock/counter
    struct Waiting {
        std::atomic<unsigned>& count;
        explicit Waiting(std::atomic<unsigned>& c) : count(c) { count.fetch_add(1, std::memory_order_acq_rel); }
        ~Waiting() { count.fetch_sub(1, std::memory_order_acq_rel); }
    } waiting(waiters);
    const auto deadline = now() + std::chrono::microseconds(limit);
    if (try_lock()) return true;
    while (now() < deadline) {
        pause();
        if (now() >= deadline) break;
        if (try_lock()) return true;
    }
    return false;
}

} // namespace mantic::igpu
