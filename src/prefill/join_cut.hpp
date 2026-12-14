#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mantic::prefill {

struct JoinCutPlan {
    int64_t start = 0;
    int prefix_rows = 0, total_rows = 0;
    explicit operator bool() const { return prefix_rows > 0; }
};

// Only the final partial prefix and its complete tail may share one existing
// arena. Canonical prefix chunks and checkpoint resumes retain their old plan.
inline JoinCutPlan join_cut_plan(int64_t tokens, int64_t cut, int capacity, bool eligible) {
    if (!eligible || capacity <= 0 || cut <= 0 || cut >= tokens || cut % capacity == 0) return {};
    const int64_t start = cut / capacity * capacity;
    const int64_t rows = tokens - start;
    if (rows > capacity) return {};
    return {start, int(cut - start), int(rows)};
}

// When JOIN falls back to separate physical prefix/tail chunks, retain that
// original tail's FFN geometry too. Short cached continuations have no prefix
// cut and can still trim. Explicit TRIM-only experiments remain independent.
inline bool trim_tail_for_join(bool trim, bool join, int64_t cut, bool joined) {
    return trim && (!join || cut <= 0 || joined);
}

// Before the cache-only prefix is dropped, retain the original mixer batch
// boundary in every layer. Only the source layer skips the prefix's queries;
// lower layers still query every row on both sides of the cut.
inline int join_cut_mixer_prefix(int prefix, int layer, int source_layer) {
    return prefix > 0 && layer >= 0 && layer <= source_layer ? prefix : 0;
}

// The original cut applies only while both physical row segments are present.
// Source-layer rebasing and later tail crops must not split the tail again.
inline int join_cut_active_prefix(int total, int prefix, bool prefix_dropped) {
    return !prefix_dropped && prefix > 0 && prefix < total ? prefix : 0;
}

// No stage batch crosses the original prefix/tail boundary. Tail batches begin
// at exactly the original cut position, including an odd ratio-2 pair boundary.
// Also used for dense-stage SGEMM columns and shared/Engram sub-batch grids.
inline int join_cut_mixer_rows(int total, int row, int batch, int prefix) {
    if (row < 0 || row >= total || batch <= 0) return 0;
    const int end = prefix > row && prefix < total ? prefix : total;
    return std::min(batch, end - row);
}

struct JoinExpertSpan {
    int first = 0, rows = 0, prefix = 0, expert = 0;
};

// The count kernel ranks routes in token order. Consequently each expert's
// sorted slice contains all prefix rows before its tail rows, independent of
// the planner's final resident/staged/host ordering. Ignore unused stale bases.
inline bool join_expert_spans(const int* counts, const int* prefixes, const int* bases, int experts,
                              int total_rows, std::vector<JoinExpertSpan>& out) {
    out.clear();
    if (!counts || !prefixes || !bases || experts < 0 || total_rows < 0) return false;
    out.reserve(size_t(experts));
    for (int e = 0; e < experts; ++e) {
        const int64_t count = counts[e] < 0 ? -int64_t(counts[e]) : counts[e];
        if (prefixes[e] < 0 || prefixes[e] > count || count > total_rows) return false;
        if (!count) continue;
        if (bases[e] < 0 || int64_t(bases[e]) + count > total_rows) return false;
        out.push_back({bases[e], int(count), prefixes[e], e});
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    int next = 0;
    for (const auto& span : out) {
        if (span.first != next) return false;
        next += span.rows;
    }
    return next == total_rows;
}

inline const JoinExpertSpan* join_expert_span(const std::vector<JoinExpertSpan>& spans, int first, int rows) {
    const auto at = std::lower_bound(spans.begin(), spans.end(), first,
                                    [](const auto& span, int row) { return span.first < row; });
    return at != spans.end() && at->first == first && at->rows == rows ? &*at : nullptr;
}

// Each segment retains its original GEMM N dimensions. Reverse traversal is
// tail before prefix, including reverse pieces within each segment: E-wide
// down outputs expand over packed 2*FF-wide GU rows in the same allocation.
template<class Emit>
bool join_expert_pieces(int total, int prefix, int batch, bool reverse, Emit emit) {
    if (total < 0 || prefix < 0 || prefix > total || batch <= 0) return false;
    for (int step = 0; step < 2; ++step) {
        const int segment = reverse ? 1 - step : step;
        const int begin = segment ? prefix : 0, count = segment ? total - prefix : prefix;
        if (!count) continue;
        if (reverse) {
            for (int first = (count - 1) / batch * batch; first >= 0; first -= batch)
                emit(segment, begin + first, std::min(batch, count - first));
        } else {
            for (int first = 0; first < count;) {
                const int rows = std::min(batch, count - first);
                emit(segment, begin + first, rows);
                first += rows;
            }
        }
    }
    return true;
}

// Every retained FFN row needs its preceding window in this layer. Keeping
// one additional window per remaining layer leaves the final window's KV and
// outputs intact; skipped query outputs are discarded before the next FFN.
inline int tail_keep_rows(int total, int layer, int layers, int window) {
    if (total <= 0 || layer < 0 || layer >= layers || window <= 0) return total;
    const int64_t keep = int64_t(window) + int64_t(layers - layer - 1) * (window - 1);
    return int(std::min<int64_t>(total, keep));
}

// Pointer rebasing needs no allocation or device copy. Submitted kernels retain
// their argument values; all storage remains owned until the outer GPU drain.
// Destruction restores every pointer on cancellation and ordinary failure too.
template<size_t Capacity> class ScopedRowPointers {
    struct Entry {
        void* address = nullptr;
        void* original = nullptr;
        void (*restore)(const Entry&) = nullptr;
    };
    std::array<Entry, Capacity> entries_{};
    size_t count_ = 0;
    template<class T> static void restore(const Entry& e) {
        *static_cast<T**>(e.address) = static_cast<T*>(e.original);
    }
public:
    ScopedRowPointers() = default;
    ScopedRowPointers(const ScopedRowPointers&) = delete;
    ScopedRowPointers& operator=(const ScopedRowPointers&) = delete;
    ~ScopedRowPointers() {
        while (count_) { const auto& e = entries_[--count_]; e.restore(e); }
    }
    template<class T> bool shift(T*& pointer, size_t rows, size_t width) {
        if (!pointer) return true;
        if (width == 0 || rows > std::numeric_limits<size_t>::max() / width) return false;
        bool saved = false;
        for (size_t i = 0; i < count_; ++i) saved |= entries_[i].address == &pointer;
        if (!saved) {
            if (count_ == Capacity) return false;
            entries_[count_++] = {&pointer, pointer, &restore<T>};
        }
        pointer += rows * width;
        return true;
    }
};

} // namespace mantic::prefill
