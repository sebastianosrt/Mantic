#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>

namespace mantic::prefill {
// Completion costs include input readiness and host/driver delays. Device
// events alone cannot price a host lane that holds up the CUDA combine.
class HostCost {
    struct Samples {
        std::array<double, 8> per_row{};
        unsigned next = 0;
        void add(double value) { per_row[next++ % per_row.size()] = value; }
        double upper() const { return *std::max_element(per_row.begin(), per_row.end()); }
    };
    using Key = std::tuple<int, int, int>;
    std::map<Key, Samples> costs_;
    std::map<std::pair<int, int>, int> validated_rows_;
    bool blocked_ = false, recovery_ = false, probe_used_ = false;
    static Key key(int gu, int down, int rows) {
        int bucket = 0;
        for (int n = std::max(1, rows); n > 1; n >>= 1) ++bucket;
        return {gu, down, bucket};
    }
public:
    void begin_request() { blocked_ = probe_used_ = false; }
    bool recovering() const { return recovery_; }
    int row_limit(int usual, int gu, int down) const {
        const auto it = validated_rows_.find({gu, down});
        const int validated = it == validated_rows_.end() ? 0 : it->second;
        // A one-token calibration cannot price a multi-hundred-MB host batch.
        // Grow at most twice the successfully completed size for this format pair.
        return std::min(usual, recovery_ ? 256 : std::max(256, validated * 2));
    }
    bool allow(int gu, int down, int rows, double legacy_ms, double overlap_ms) {
        if (blocked_ || rows <= 0 || !std::isfinite(legacy_ms) ||
            !std::isfinite(overlap_ms) || overlap_ms <= 0 || legacy_ms > overlap_ms ||
            rows > row_limit(rows, gu, down)) return false;
        if (recovery_) {
            if (probe_used_ || rows > 256) return false;
            probe_used_ = true;
            return true;
        }
        const auto it = costs_.find(key(gu, down, rows));
        const double measured = it == costs_.end() ? 0 : it->second.upper() * rows * 1.1;
        return std::max(legacy_ms, measured) <= overlap_ms;
    }
    void observe(int gu, int down, int rows, double wall_ms, double overlap_ms) {
        if (rows <= 0) return;
        const bool miss = !std::isfinite(wall_ms) || wall_ms > std::max(overlap_ms * 1.2, overlap_ms + 2.0);
        if (miss) {
            blocked_ = recovery_ = true;
            validated_rows_.clear();
        } else if (recovery_ && probe_used_) {
            // A bounded successful probe permits relearning after a transient
            // driver stall; stale outliers must not prohibit recovery forever.
            costs_.clear();
            recovery_ = false;
        }
        if (!miss) {
            auto& validated = validated_rows_[{gu, down}];
            validated = std::max(validated, std::min(rows, 1 << 28));
        }
        if (std::isfinite(wall_ms) && wall_ms >= 0) costs_[key(gu, down, rows)].add(wall_ms / rows);
    }
};
} // namespace mantic::prefill
