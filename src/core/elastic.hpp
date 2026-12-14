// src/core/elastic.hpp - which granules of device memory the conversations' rows need, and what the expert pool's
// tail keeps.
//
// The expert pool's tail and the attention cache's row arrays share one stock of granules
// (src/core/device_map.hpp): at the load the tail has them all, and a conversation that grows takes granules from
// the tail's END for the rows its extent (src/core/seq_arena.hpp) now holds; a conversation that leaves gives them
// back.  This file is the arithmetic of that, host-only: the granules an extent needs in each array (ElasticRows),
// and which of the tail's slots a backed prefix still holds (ElasticTail).  tests/elastic_test.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace mantic::core {

/// A granule of the shared stock: every map and unmap moves this much.  Small, so that a conversation holds little
/// more than its rows; a multiple of the driver's minimum (2 MiB), whose calls cost the same whatever the size.
constexpr size_t kElasticGranule = (size_t) 2 << 20;

/// One row array of the attention cache: a KV slot's compressed rows, or its index keys.
struct ElasticArray {
    size_t row_bytes = 0;   // bytes a row
    int ratio = 1;          // positions a row
};

class ElasticRows {
public:
    /// Rows past an extent's last that a kernel may read and never writes (a scoring tile's over-read): backed, so
    /// that the read finds memory - zeros, or another sequence's first rows, which every such read ignores.  (In
    /// one allocation such a read found the next array; here it would find nothing at all.)
    static constexpr int64_t kPadRows = 1024;

    ElasticRows() = default;
    /// n sequences with homes of `home` positions each (a multiple of every array's ratio).
    ElasticRows(size_t granule, std::vector<ElasticArray> arrays, int n, int64_t home)
        : gran_(granule), arr_(std::move(arrays)), n_(n), home_(home) {}

    int arrays() const { return (int) arr_.size(); }
    size_t granule() const { return gran_; }
    /// The rows array a has addresses for: every home, the row after the last home's (its pair still open) and the pad.
    size_t rows(int a) const { return (size_t) ((int64_t) n_ * home_ / arr_[(size_t) a].ratio + 1 + kPadRows); }
    size_t bytes(int a) const { return rows(a) * arr_[(size_t) a].row_bytes; }

    /// The granules [first, last) of array a under the first `cap` positions of sequence i's home (none: first == last).
    std::pair<size_t, size_t> span(int a, int i, int64_t cap) const {
        if (cap <= 0) return {0, 0};
        const ElasticArray& A = arr_[(size_t) a];
        const size_t r0 = (size_t) ((int64_t) i * home_ / A.ratio);
        const size_t r1 = std::min(rows(a), (size_t) (((int64_t) i * home_ + cap) / A.ratio + 1 + kPadRows));
        return {r0 * A.row_bytes / gran_, (r1 * A.row_bytes + gran_ - 1) / gran_};
    }

    /// The granules of array a that extents of cap[0..n) need, as disjoint ranges in rising order (a granule two
    /// neighbours share is in one range).
    void need(int a, const int64_t* cap, std::vector<std::pair<size_t, size_t>>& out) const {
        out.clear();
        for (int i = 0; i < n_; ++i) {
            const auto s = span(a, i, cap[i]);
            if (s.first == s.second) continue;
            if (!out.empty() && s.first <= out.back().second) out.back().second = std::max(out.back().second, s.second);
            else out.push_back(s);
        }
    }

    /// The granules all the arrays need for these extents.
    size_t granules(const int64_t* cap) const {
        size_t sum = 0;
        std::vector<std::pair<size_t, size_t>> v;
        for (int a = 0; a < arrays(); ++a) {
            need(a, cap, v);
            for (const auto& s : v) sum += s.second - s.first;
        }
        return sum;
    }

    /// ... at most, for extents of `positions` together, however the sequences share them.
    size_t bound(int64_t positions) const {
        size_t sum = 0;
        for (const ElasticArray& A : arr_) {
            const size_t rows = (size_t) ((positions + A.ratio - 1) / A.ratio);
            // a sequence's rows, the open pair's and the pad, a granule begun at either end
            sum += (rows * A.row_bytes + gran_ - 1) / gran_ +
                   (size_t) n_ * (((size_t) (1 + kPadRows) * A.row_bytes + gran_ - 1) / gran_ + 2);
        }
        return sum;
    }

    /// The most positions, a multiple of `align`, whose bound fits in `granules` (0: not even `align`).
    int64_t positions_for(size_t granules, int64_t align) const {
        int64_t lo = 0, hi = (int64_t) n_ * home_ / align;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo + 1) / 2;
            if (bound(mid * align) <= granules) lo = mid;
            else hi = mid - 1;
        }
        return lo * align;
    }

private:
    size_t gran_ = 1;
    std::vector<ElasticArray> arr_;
    int n_ = 0;
    int64_t home_ = 0;
};

/// The expert pool's tail: `rows` slot rows of `row_bytes` - slot j of every layer side by side, so a row is one
/// slot a layer - backed from its start.  A slot is the pool's while every byte of it is backed, and kGuard bytes
/// after it: a kernel's last tile may read past an expert's end (into the next slot, as it always could), and past
/// the last backed slot there must be memory for that read too.  So the tail has the guard's granules after its
/// last row.
class ElasticTail {
public:
    static constexpr size_t kGuard = 65536;

    ElasticTail() = default;
    ElasticTail(size_t granule, size_t row_bytes, int rows) : gran_(granule), row_(row_bytes), rows_(rows) {}

    size_t row_bytes() const { return row_; }
    int rows() const { return rows_; }
    size_t bytes() const { return (size_t) rows_ * row_; }                       // the rows' own
    size_t granules() const { return granules_for(rows_); }                      // the whole tail's, its guard's too
    /// The bytes of slots `mapped` granules back.
    size_t backed_bytes(size_t mapped) const {
        return std::min(bytes(), mapped * gran_ > kGuard ? mapped * gran_ - kGuard : 0);
    }
    /// Whether the slot at [off, off + len) of row j is backed.
    bool backed(int row, size_t off, size_t len, size_t mapped) const {
        return (size_t) row * row_ + off + len <= backed_bytes(mapped);
    }
    /// The rows that are backed whole.
    int rows_backed(size_t mapped) const { return row_ ? (int) (backed_bytes(mapped) / row_) : 0; }
    /// The granules that back `rows` whole rows from the start.
    size_t granules_for(int rows) const {
        return gran_ && rows > 0 ? ((size_t) rows * row_ + kGuard + gran_ - 1) / gran_ : 0;
    }

private:
    size_t gran_ = 1, row_ = 0;
    int rows_ = 0;
};

}  // namespace mantic::core
