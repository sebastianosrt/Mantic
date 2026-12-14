#include "../src/core/prefill_profile.hpp"
#include "../src/core/engram_profile.hpp"
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
struct FakeClock {
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<FakeClock>;
    static inline unsigned calls = 0;
    static time_point now() { return time_point(duration(++calls * 1000000)); }
};
struct Runtime {
    using Stream = unsigned;
    using Event = unsigned;
    struct Value { Stream stream = 0; float time = 0; bool recorded = false; };
    static inline std::map<Event, Value> live;
    static inline std::map<Stream, float> clock;
    static inline unsigned next = 0, calls = 0, fail = 0, creates = 0;
    static inline bool nonfinite = false;
    static void reset(unsigned fault = 0) {
        require(live.empty(), "event leaked");
        clock.clear(); next = calls = creates = 0; fail = fault; nonfinite = false;
    }
    static bool ok() { return ++calls != fail; }
    static bool create(Event* event) {
        if (!ok()) return false;
        ++creates; *event = ++next; live.emplace(*event, Value{}); return true;
    }
    static bool record(Event event, Stream stream) {
        if (!ok()) return false;
        live.at(event) = {stream, clock[stream], true}; return true;
    }
    static bool elapsed(float* ms, Event begin, Event end) {
        if (!ok()) return false;
        const auto& a = live.at(begin); const auto& b = live.at(end);
        require(a.recorded && b.recorded && a.stream == b.stream, "invalid event ordering");
        *ms = nonfinite ? std::numeric_limits<float>::infinity() : b.time - a.time;
        return true;
    }
    static void destroy(Event event) { require(live.erase(event) == 1, "duplicate event destruction"); }
    // Intentionally no synchronization or error-clearing API: the production
    // helper must rely only on the caller's already-existing completion point.
};
using Spans = mantic::core::prefill_detail::DetailSpans<Runtime>;
struct Observed { Spans::Span span; double ms; bool valid; };
std::vector<Observed> collect(Spans& spans, bool ready = true) {
    std::vector<Observed> out;
    spans.collect(ready, [&](const auto& s, double ms, bool valid) { out.push_back({s, ms, valid}); });
    return out;
}
void one_span(Spans& spans, float duration = 4.f, bool finish = true) {
    const auto id = spans.begin(true, "score", "index", 20, 262137, 7, 3);
    Runtime::clock[3] += duration;
    if (finish) { spans.end(id, 3); spans.end(id, 3); }
}
}

int main() {
    try {
        Runtime::reset(); FakeClock::calls = 0;
        {
            Spans spans;
            const auto id = spans.begin(false, "score", "index", 20, 0, 7, 3);
            require(id == Spans::absent, "disabled span created an identity");
            spans.end(id, 3); spans.reset();
            require(collect(spans).empty(), "disabled span emitted records");
            mantic::core::engram_detail::HostTimer<FakeClock> timer;
            timer.finish();
        }
        require(Runtime::calls == 0 && FakeClock::calls == 0, "disabled profiling read clocks/events");
        double host_ms = 0;
        {
            mantic::core::engram_detail::HostTimer<FakeClock> timer(&host_ms);
            timer.finish(); timer.finish();
        }
        require(host_ms == 1 && FakeClock::calls == 2, "host timer added twice or used wrong units");
        {
            Spans spans; one_span(spans);
            auto rows = collect(spans);
            require(rows.size() == 1 && rows[0].valid && rows[0].ms == 4, "incorrect nested span");
            require(rows[0].span.layer == 20 && rows[0].span.position == 262137 && rows[0].span.rows == 7,
                    "long-position identity changed");
            require(collect(spans).empty(), "span emitted twice");
            const unsigned created = Runtime::creates;
            one_span(spans, 9);
            rows = collect(spans);
            require(rows.size() == 1 && rows[0].ms == 9 && Runtime::creates == created,
                    "events not reused or duration accumulated across chunks");
            one_span(spans, 2, false);
            rows = collect(spans);
            require(rows.size() == 1 && !rows[0].valid && rows[0].ms == 0, "open span accepted");
            one_span(spans);
            rows = collect(spans, false);
            require(rows.size() == 1 && !rows[0].valid, "incomplete stream accepted");
            one_span(spans, 2, false); spans.reset();
            require(collect(spans).empty(), "failed prior half leaked into next request");
            one_span(spans); Runtime::nonfinite = true;
            rows = collect(spans);
            require(rows.size() == 1 && !rows[0].valid, "nonfinite timing accepted");
        }
        // Both creates, both records and elapsed-time lookup can fail. None
        // may turn an incomplete diagnostic into a valid zero-duration span.
        for (unsigned failure = 1; failure <= 5; ++failure) {
            Runtime::reset(failure);
            {
                Spans spans; one_span(spans);
                const auto rows = collect(spans);
                require(rows.size() == 1 && !rows[0].valid && rows[0].ms == 0, "event failure accepted");
            }
        }
        require(Runtime::live.empty(), "failed span leaked events");
        std::puts("PASS: prefill nested profiling, disabled clocks/events, reuse, incomplete spans and failures");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1;
    }
    return 0;
}
