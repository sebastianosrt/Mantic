#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mantic::core::prefill_detail {

// Additional spans inside an existing aggregate phase. The caller's existing
// end-of-chunk event wait must finish their stream before collect(); this helper
// never synchronizes, clears a runtime error, or contributes to legacy totals.
// Runtime injection tests ordering/failure/disabled behavior without a GPU.
template<class Runtime> class DetailSpans {
public:
    using Event = typename Runtime::Event;
    using Stream = typename Runtime::Stream;
    struct Span {
        Event begin{}, end{};
        const char* name = nullptr;
        const char* parent = nullptr;
        int layer = -1, rows = 0;
        int64_t position = 0;
        bool opened = false, ended = false, closed = false;
    };
    static constexpr size_t absent = (size_t) -1;

    DetailSpans() = default;
    DetailSpans(const DetailSpans&) = delete;
    ~DetailSpans() {
        for (const auto& s : spans_) {
            if (s.begin) Runtime::destroy(s.begin);
            if (s.end) Runtime::destroy(s.end);
        }
    }

    size_t begin(bool enabled, const char* name, const char* parent, int layer,
                 int64_t position, int rows, Stream stream) {
        if (!enabled) return absent;
        if (used_ == spans_.size()) spans_.emplace_back();
        const size_t id = used_++;
        auto& s = spans_[id];
        s.name = name; s.parent = parent; s.layer = layer; s.position = position; s.rows = rows;
        s.opened = s.ended = s.closed = false;
        if (!s.begin && !Runtime::create(&s.begin)) return id;
        if (!s.end && !Runtime::create(&s.end)) return id;
        s.opened = Runtime::record(s.begin, stream);
        return id;
    }
    void end(size_t id, Stream stream) {
        if (id == absent || id >= used_) return;
        auto& s = spans_[id];
        if (s.opened && !s.ended) {
            s.ended = true;
            s.closed = Runtime::record(s.end, stream);
        }
    }
    template<class Emit> void collect(bool stream_complete, Emit emit) {
        for (size_t i = 0; i < used_; ++i) {
            const auto& s = spans_[i];
            float ms = 0;
            const bool valid = stream_complete && s.opened && s.closed &&
                               Runtime::elapsed(&ms, s.begin, s.end) && std::isfinite(ms) && ms >= 0;
            emit(s, valid ? (double) ms : 0.0, valid);
        }
        used_ = 0;
    }
    // Drop incomplete diagnostic records after an earlier failed half. The
    // normal error/return path owns draining; no new lifecycle action occurs.
    void reset() { used_ = 0; }

private:
    std::vector<Span> spans_;
    size_t used_ = 0;
};

} // namespace mantic::core::prefill_detail
