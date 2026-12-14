#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace mantic::program {

enum class NativeRequestPhase : unsigned {
    conversation_restore_reset, snapshot_restore, slot_save, slot_restore, reset,
    batch_prefill, snapshot_save, prompt_token_forward, final_prompt_forward,
    dspark_prepare, post_done, count
};
inline constexpr const char* native_request_phase_names[] = {
    "conversation_restore_reset", "snapshot_restore", "slot_save", "slot_restore", "reset",
    "batch_prefill", "snapshot_save", "prompt_token_forward", "final_prompt_forward",
    "dspark_prepare", "post_done"
};

// A request ID here identifies one native run_request invocation, not a CUDA
// prefill call. One native request can contain no prefill, or several such calls.
// Host intervals include waits already performed by the measured API; this
// profiler adds no GPU event or synchronization. Parent/child intervals overlap.
template<class Clock = std::chrono::steady_clock> class NativeRequestProfile {
public:
    using TimePoint = typename Clock::time_point;
    NativeRequestProfile(const char* path, size_t tokens, int64_t capacity, int64_t max_new)
        : tokens_(tokens), capacity_(capacity), max_new_(max_new) {
        if (!path || !path[0]) return;
        file_ = std::fopen(path, "a");
        if (file_ && aliases_protocol(file_)) {
            std::fclose(file_);
            file_ = nullptr;
        }
        if (!file_) {
            std::fputs("native request profile: statistics destination unavailable or aliases protocol stdout\n", stderr);
            return;
        }
        std::setvbuf(file_, nullptr, _IOLBF, 0);
        id_ = next_id_.fetch_add(1, std::memory_order_relaxed) + 1;
        start_ = Clock::now();
    }
    NativeRequestProfile(const NativeRequestProfile&) = delete;
    NativeRequestProfile& operator=(const NativeRequestProfile&) = delete;
    ~NativeRequestProfile() {
        if (!file_) return;
        const double wall_ms = elapsed(start_);
        for (size_t i = 0; i < phases_.size(); ++i) {
            const auto& p = phases_[i];
            if (!p.calls) continue;
            std::fprintf(file_, "{\"kind\":\"native_request_phase\",\"native_request\":%llu,"
                "\"phase\":\"%s\",\"calls\":%llu,\"wall_ms\":%.6f}\n",
                (unsigned long long) id_, native_request_phase_names[i],
                (unsigned long long) p.calls, p.wall_ms);
        }
        char done[64] = "null";
        if (done_) std::snprintf(done, sizeof done, "%.6f", done_ms_);
        std::fprintf(file_, "{\"kind\":\"native_request\",\"native_request\":%llu,\"tokens\":%zu,"
            "\"capacity\":%lld,\"max_new\":%lld,\"reused\":%zu,\"generated\":%lld,"
            "\"outcome\":\"%s\",\"finish\":\"%s\",\"wall_ms\":%.6f,\"done_ms\":%s}\n",
            (unsigned long long) id_, tokens_, (long long) capacity_, (long long) max_new_,
            reused_, (long long) generated_, outcome_, finish_, wall_ms, done);
        std::fclose(file_);
    }
    bool enabled() const { return file_ != nullptr; }
    void reused(size_t value) { if (file_) reused_ = value; }
    void generated(int64_t value) { if (file_) generated_ = value; }
    void done() {
        if (!file_) return;
        done_ms_ = elapsed(start_);
        done_ = true;
    }
    void complete(const char* finish) {
        if (!file_) return;
        // Only known native finish labels are emitted, never raw error/model text.
        finish_ = std::strcmp(finish, "cancel") == 0 ? "cancel" :
                  std::strcmp(finish, "stop") == 0 ? "stop" : "length";
        outcome_ = std::strcmp(finish_, "cancel") == 0 ? "cancel" : "complete";
    }
    void add(NativeRequestPhase phase, TimePoint start) {
        if (!file_) return;
        auto& p = phases_[(size_t) phase];
        p.wall_ms += elapsed(start);
        ++p.calls;
    }
private:
    // Opening a path such as /dev/stdout (or a symlink to it) must not add JSON
    // to the native token protocol. Failure to inspect the descriptor fails shut.
    static bool aliases_protocol(FILE* file) {
#if defined(_WIN32)
        struct _stat64 target{}, protocol{};
        if (_fstat64(_fileno(file), &target) != 0 || _fstat64(_fileno(stdout), &protocol) != 0) return true;
#else
        struct stat target{}, protocol{};
        if (fstat(fileno(file), &target) != 0 || fstat(fileno(stdout), &protocol) != 0) return true;
#endif
        return target.st_dev == protocol.st_dev && target.st_ino == protocol.st_ino;
    }
    static double elapsed(TimePoint start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    struct PhaseTotal { uint64_t calls = 0; double wall_ms = 0; };
    std::array<PhaseTotal, (size_t) NativeRequestPhase::count> phases_{};
    inline static std::atomic<uint64_t> next_id_{0};
    FILE* file_ = nullptr;
    size_t tokens_, reused_ = 0;
    int64_t capacity_, max_new_, generated_ = 0;
    uint64_t id_ = 0;
    TimePoint start_{};
    double done_ms_ = 0;
    bool done_ = false;
    const char* outcome_ = "error";
    const char* finish_ = "error";
};

// A null/disabled profile performs no clock read or counter update, including
// its destructor. finish() allows an inclusive parent interval to end in place.
template<class Clock = std::chrono::steady_clock> class NativeRequestSpan {
public:
    using Profile = NativeRequestProfile<Clock>;
    NativeRequestSpan(Profile* p, NativeRequestPhase phase)
        : profile_(p && p->enabled() ? p : nullptr), phase_(phase) {
        if (profile_) start_ = Clock::now();
    }
    NativeRequestSpan(const NativeRequestSpan&) = delete;
    ~NativeRequestSpan() { finish(); }
    void finish() {
        if (!profile_) return;
        profile_->add(phase_, start_);
        profile_ = nullptr;
    }
private:
    Profile* profile_;
    NativeRequestPhase phase_;
    typename Clock::time_point start_{};
};

} // namespace mantic::program
