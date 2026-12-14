#include "../src/core/engram_profile.hpp"
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
namespace ed = mantic::core::engram_detail;
void demand(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
struct FakeClock {
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<FakeClock>;
    static inline int calls = 0;
    static time_point now() { return time_point(duration(++calls * 1000000)); }
};
struct Runtime {
    using Stream = unsigned;
    using Event = unsigned;
    struct Value { Stream stream = 0; float time = 0; bool recorded = false; };
    static inline std::map<Event, Value> live;
    static inline std::map<Stream, float> clock;
    static inline unsigned next = 0, calls = 0, fail = 0, syncs = 0;
    static void reset(unsigned fault = 0) {
        demand(live.empty(), "event leaked across profiles");
        clock.clear(); next = calls = syncs = 0; fail = fault;
    }
    static bool ok() { return ++calls != fail; }
    static bool create(Event* e) {
        if (!ok()) return false;
        *e = ++next; live.emplace(*e, Value{}); return true;
    }
    static bool record(Event e, Stream s) {
        if (!ok()) return false;
        auto& v = live.at(e); v = {s, clock[s], true}; return true;
    }
    static bool synchronize(Event e) { ++syncs; return ok() && live.at(e).recorded; }
    static bool elapsed(float* ms, Event a, Event b) {
        if (!ok()) return false;
        const auto& x = live.at(a); const auto& y = live.at(b);
        demand(x.recorded && y.recorded && x.stream == y.stream, "invalid cross-stream event subtraction");
        *ms = y.time - x.time; return true;
    }
    static void destroy(Event e) { demand(live.erase(e) == 1, "event destroyed twice"); }
};
using Profile = ed::Profile<Runtime>;
using Timer = ed::GpuTimer<Profile>;
std::string record(Profile& p, bool complete) {
    FILE* f = std::tmpfile(); demand(f != nullptr, "tmpfile failed");
    p.write(f, 17, 1, 14, 1, 32768, 513, complete);
    std::rewind(f); std::string text; char buffer[4096];
    for (size_t n; (n = std::fread(buffer, 1, sizeof buffer, f)) != 0;) text.append(buffer, n);
    std::fclose(f); return text;
}
void contains(const std::string& s, const char* field) { demand(s.find(field) != std::string::npos, field); }
}

int main() {
    try {
        Runtime::reset(); FakeClock::calls = 0;
        { ed::HostTimer<FakeClock> off; Timer gpu(nullptr, ed::Phase::upload, 1); }
        demand(FakeClock::calls == 0 && Runtime::calls == 0, "disabled profiling did work");
        double wall = 0;
        std::atomic<uint64_t> worker{0};
        { ed::HostTimer<FakeClock> t(&wall, &worker); t.finish(); t.finish(); }
        demand(wall == 1 && worker == 1000000 && FakeClock::calls == 2, "host timer counted twice or used wrong units");

        {
            Profile p;
            { Timer t(&p, ed::Phase::upload, 1); Runtime::clock[1] += 2; }
            { Timer t(&p, ed::Phase::row_decode, 2); Runtime::clock[2] += 3; }
            { Timer t(&p, ed::Phase::projection_decode, 2); Runtime::clock[2] += 5; }
            { Timer t(&p, ed::Phase::projection, 2); Runtime::clock[2] += 7; }
            { Timer t(&p, ed::Phase::projection, 2); Runtime::clock[2] += 11; t.finish(); }
            { Timer t(&p, ed::Phase::add, 2); Runtime::clock[2] += 13; }
            // Workers share only atomic counters, not event state. A cold row is
            // one miss/read; raw dedup need not make input_rows == hits+misses.
            std::vector<std::thread> workers;
            for (int j = 0; j < 4; ++j) workers.emplace_back([&] {
                for (int i = 0; i < 1000; ++i) {
                    p.cache_hits.fetch_add(2, std::memory_order_relaxed);
                    p.cache_misses.fetch_add(1, std::memory_order_relaxed);
                    p.read_bytes.fetch_add(144, std::memory_order_relaxed);
                    p.dequant_ns.fetch_add(1000, std::memory_order_relaxed);
                }
            });
            for (auto& t : workers) t.join();
            p.input_rows = 12312; p.raw_unique_rows = 12000; p.zero_rows = 12;
            p.blocks = p.raw_blocks = 3; p.upload_bytes = 12000 * 144 + 12312 * 4;
            p.projection_cache_misses = 1; p.projection_cache_hits = 2; p.block_waits = 1;
            demand(p.collect(), "valid spans rejected");
            const unsigned syncs = Runtime::syncs;
            demand(p.collect() && Runtime::syncs == syncs, "collect repeated GPU synchronization");
            demand(p.stream_ms[(size_t) ed::Phase::upload] == 2 &&
                   p.stream_ms[(size_t) ed::Phase::projection] == 18, "stream spans attributed incorrectly");
            const auto json = record(p, true);
            contains(json, "\"kind\":\"engram\",\"request\":17,\"device\":1,\"layer\":14,\"table\":1");
            contains(json, "\"position\":32768,\"rows\":513,\"completed\":true,\"timing_valid\":true");
            contains(json, "\"foreground_cache_hits\":8000,\"foreground_cache_misses\":4000,\"foreground_read_bytes\":576000");
            contains(json, "\"host_dequant_worker_ms\":4.000000");
            contains(json, "\"projection_cache_hits\":2,\"projection_cache_misses\":1");
            contains(json, "\"projection_stream_ms\":18.000000");
            demand(json.back() == '\n', "record is not a JSONL line");
        }
        demand(Runtime::live.empty(), "successful profile leaked events");

        // Both allocations, both records, event completion and elapsed-time
        // queries are fallible. Never publish these as valid zero-duration work.
        for (unsigned fault = 1; fault <= 6; ++fault) {
            Runtime::reset(fault);
            {
                Profile p;
                { Timer t(&p, ed::Phase::upload, 1); Runtime::clock[1] += 2; }
                demand(!p.collect(), "injected event failure accepted");
                contains(record(p, true), "\"timing_valid\":false");
            }
            demand(Runtime::live.empty(), "failed event setup leaked resources");
        }
        Runtime::reset();
        {
            Profile p; (void) p.begin(ed::Phase::upload, 1);
            demand(!p.collect() && Runtime::syncs == 0, "unfinished span synchronized an unrecorded event");
            contains(record(p, false), "\"completed\":false,\"timing_valid\":false");
        }
        Runtime::reset();
        {
            Profile p;
            { Timer early_return(&p, ed::Phase::projection, 2); Runtime::clock[2] += 5; }
            demand(p.collect(), "early-return timer did not close span");
            const auto json = record(p, false);
            contains(json, "\"completed\":false,\"timing_valid\":true");
            contains(json, "\"projection_stream_ms\":5.000000");
        }
        demand(Runtime::live.empty(), "early return leaked events");
        std::puts("Engram profiling: disabled path, concurrent counters, stream attribution, JSON, six event faults, early exits passed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
