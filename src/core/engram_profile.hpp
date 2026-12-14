#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace mantic::core::engram_detail {
// Foreground work only: background table prefetch has a separate lifetime and
// must not be attributed to whichever layer happens to run concurrently.
struct HostCounters {
    std::atomic<uint64_t> cache_hits{0}, cache_misses{0}, read_bytes{0}, zero_rows{0};
    std::atomic<uint64_t> read_ns{0}, dequant_ns{0};
};

// A null destination does not consult the clock. These timers are also used by
// reader workers, whose accumulated times are deliberately distinct from wall time.
template<class Clock = std::chrono::steady_clock> class HostTimer {
    double* wall_;
    std::atomic<uint64_t>* worker_;
    typename Clock::time_point start_{};
public:
    explicit HostTimer(double* wall = nullptr, std::atomic<uint64_t>* worker = nullptr)
        : wall_(wall), worker_(worker) { if (wall_ || worker_) start_ = Clock::now(); }
    HostTimer(const HostTimer&) = delete;
    ~HostTimer() { finish(); }
    void finish() {
        if (!wall_ && !worker_) return;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
        if (wall_) *wall_ += (double) ns / 1e6;
        if (worker_) worker_->fetch_add((uint64_t) ns, std::memory_order_relaxed);
        wall_ = nullptr; worker_ = nullptr;
    }
};

enum class Phase : unsigned { upload, row_decode, projection_decode, projection, add, token_projection_add, count };
inline constexpr const char* phase_names[] = {
    "upload_stream_ms", "row_decode_stream_ms", "projection_decode_stream_ms",
    "projection_stream_ms", "add_stream_ms", "token_projection_add_stream_ms"
};

// Runtime is injectable so event ordering, incomplete spans and all failure
// paths can be checked without a CUDA device. Only opt-in profiling creates it.
template<class Runtime> class Profile : public HostCounters {
public:
    using Stream = typename Runtime::Stream;
    using Event = typename Runtime::Event;
    struct Span { Event begin{}, end{}; Phase phase{}; bool closed = false; };
    static constexpr size_t absent = (size_t) -1;
    uint64_t blocks = 0, raw_blocks = 0, input_rows = 0, raw_unique_rows = 0, upload_bytes = 0;
    uint64_t projection_cache_hits = 0, projection_cache_misses = 0, projection_uncached_blocks = 0;
    uint64_t projection_decoded_bytes = 0, projection_cache_bytes = 0, staging_fallbacks = 0;
    uint64_t block_waits = 0;
    double host_total_ms = 0, host_rows_wall_ms = 0, block_wait_wall_ms = 0, profiling_wait_wall_ms = 0;
    bool coordinated_io = false;
    uint64_t io_windows = 0, io_unique_rows = 0, io_submitted_rows = 0, io_completed_rows = 0;
    uint64_t io_peak_workspace_bytes = 0, io_cache_hits = 0, io_cache_misses = 0, io_read_bytes = 0;
    double io_demand_wait_ms = 0;
    std::array<double, (size_t) Phase::count> stream_ms{};
    bool timing_valid = true;
    Profile() = default;
    Profile(const Profile&) = delete;
    ~Profile() {
        // CUDA event destruction is deferred safely for recorded events; this
        // owner never owns or frees the buffers/streams used by inference.
        for (const auto& v : spans_) { Runtime::destroy(v.begin); Runtime::destroy(v.end); }
    }
    size_t begin(Phase phase, Stream stream) {
        if (!timing_valid || collected_) return absent;
        Span v{}; v.phase = phase;
        if (!Runtime::create(&v.begin)) { timing_valid = false; return absent; }
        if (!Runtime::create(&v.end)) { Runtime::destroy(v.begin); timing_valid = false; return absent; }
        if (!Runtime::record(v.begin, stream)) {
            Runtime::destroy(v.begin); Runtime::destroy(v.end); timing_valid = false; return absent;
        }
        spans_.push_back(v);
        return spans_.size() - 1;
    }
    void end(size_t index, Stream stream) {
        if (index == absent) return;
        auto& v = spans_[index];
        if (v.closed || !Runtime::record(v.end, stream)) { timing_valid = false; return; }
        v.closed = true;
    }
    bool collect() {
        if (collected_) return timing_valid;
        collected_ = true;
        HostTimer<> wait(&profiling_wait_wall_ms);
        for (const auto& v : spans_) {
            float ms = 0;
            if (!v.closed || !Runtime::synchronize(v.end) || !Runtime::elapsed(&ms, v.begin, v.end)) {
                timing_valid = false;
                continue;
            }
            stream_ms[(size_t) v.phase] += ms;
        }
        return timing_valid;
    }
    void write(FILE* file, uint64_t request, int device, int layer, int table, int64_t position, int tokens, bool completed) const {
        if (!file) return;
        const auto value = [](const std::atomic<uint64_t>& n) { return (unsigned long long) n.load(std::memory_order_relaxed); };
        std::fprintf(file, "{\"kind\":\"engram\",\"request\":%llu,\"device\":%d,\"layer\":%d,\"table\":%d,"
            "\"position\":%lld,\"rows\":%d,\"completed\":%s,\"timing_valid\":%s,"
            "\"foreground_cache_hits\":%llu,\"foreground_cache_misses\":%llu,\"foreground_read_bytes\":%llu,"
            "\"zero_rows\":%llu,\"blocks\":%llu,\"raw_blocks\":%llu,\"input_rows\":%llu,\"raw_unique_rows\":%llu,"
            "\"upload_bytes\":%llu,\"projection_cache_hits\":%llu,\"projection_cache_misses\":%llu,"
            "\"projection_uncached_blocks\":%llu,\"projection_decoded_bytes\":%llu,\"projection_cache_bytes\":%llu,"
            "\"staging_fallbacks\":%llu,\"block_waits\":%llu,\"host_total_ms\":%.6f,\"host_rows_wall_ms\":%.6f,"
            "\"foreground_read_worker_ms\":%.6f,\"host_dequant_worker_ms\":%.6f,\"block_wait_wall_ms\":%.6f,"
            "\"profiling_wait_wall_ms\":%.6f",
            (unsigned long long) request, device, layer, table, (long long) position, tokens,
            completed ? "true" : "false", timing_valid && collected_ ? "true" : "false",
            value(cache_hits), value(cache_misses), value(read_bytes), value(zero_rows),
            (unsigned long long) blocks, (unsigned long long) raw_blocks, (unsigned long long) input_rows,
            (unsigned long long) raw_unique_rows, (unsigned long long) upload_bytes,
            (unsigned long long) projection_cache_hits, (unsigned long long) projection_cache_misses,
            (unsigned long long) projection_uncached_blocks, (unsigned long long) projection_decoded_bytes,
            (unsigned long long) projection_cache_bytes, (unsigned long long) staging_fallbacks,
            (unsigned long long) block_waits, host_total_ms, host_rows_wall_ms,
            (double) read_ns.load(std::memory_order_relaxed) / 1e6,
            (double) dequant_ns.load(std::memory_order_relaxed) / 1e6, block_wait_wall_ms, profiling_wait_wall_ms);
        for (size_t i = 0; i < stream_ms.size(); ++i) std::fprintf(file, ",\"%s\":%.6f", phase_names[i], stream_ms[i]);
        if (coordinated_io)
            std::fprintf(file, ",\"coordinated_io\":true,\"io_counter_scope\":\"chunk_cumulative\","
                "\"io_windows\":%llu,\"io_unique_rows\":%llu,\"io_submitted_rows\":%llu,\"io_completed_rows\":%llu,"
                "\"io_peak_workspace_bytes\":%llu,\"io_cache_hits\":%llu,\"io_cache_misses\":%llu,"
                "\"io_read_bytes\":%llu,\"io_demand_wait_ms\":%.6f",
                (unsigned long long) io_windows, (unsigned long long) io_unique_rows,
                (unsigned long long) io_submitted_rows, (unsigned long long) io_completed_rows,
                (unsigned long long) io_peak_workspace_bytes, (unsigned long long) io_cache_hits,
                (unsigned long long) io_cache_misses, (unsigned long long) io_read_bytes, io_demand_wait_ms);
        std::fputs("}\n", file);
        std::fflush(file);
    }
private:
    std::vector<Span> spans_;
    bool collected_ = false;
};

template<class Profiler> class GpuTimer {
    Profiler* p_;
    typename Profiler::Stream stream_;
    size_t index_;
public:
    GpuTimer(Profiler* p, Phase phase, typename Profiler::Stream stream)
        : p_(p), stream_(stream), index_(p ? p->begin(phase, stream) : Profiler::absent) {}
    GpuTimer(const GpuTimer&) = delete;
    ~GpuTimer() { finish(); }
    void finish() { if (p_) { p_->end(index_, stream_); p_ = nullptr; } }
};
} // namespace mantic::core::engram_detail
