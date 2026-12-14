#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace mantic::prefill {

// Counts routed experts, not resident cache slots. The last bucket is >1024
// rows; zero-row experts do not contribute to either the counts or histogram.
struct RouteProfile {
    static constexpr std::array<int, 11> limits = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};
    uint64_t experts = 0, rows = 0;
    std::array<uint64_t, 12> row_bins = {};

    void add(int count) {
        if (count <= 0) return;
        ++experts;
        rows += static_cast<uint64_t>(count);
        std::size_t bucket = 0;
        while (bucket < limits.size() && count > limits[bucket]) ++bucket;
        ++row_bins[bucket];
    }
};

} // namespace mantic::prefill
