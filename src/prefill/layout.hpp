#pragma once

#include <algorithm>
#include <cstddef>

namespace mantic::prefill::dsv41 {

inline constexpr size_t kScoreBytes = (size_t) 256 * 1024 * 1024;

inline constexpr size_t row_bytes(size_t context, size_t block, size_t top_k, bool packed) {
    const size_t blocks = context / block + 1;  // include a final partial candidate block
    const size_t bytes = packed ? (blocks + 31) / 32 * sizeof(unsigned int) : blocks;
    return top_k * sizeof(int) + (bytes + 15) / 16 * 16;
}

// All chunks of one request share a stride. Cached prefixes count towards the
// largest visible index. A zero end is the load-time, worst-case layout.
inline constexpr size_t prompt_context(size_t capacity, size_t end, bool dynamic_kv) {
    return dynamic_kv && end ? std::min(capacity, end) : capacity;
}

inline constexpr size_t score_rows(size_t tokens, size_t ld) {
    return std::min(std::max(tokens, (size_t) 6), kScoreBytes / sizeof(float) / ld);
}

// All three scratch regions share one allocation. Zero means even one query cannot fit.
inline constexpr size_t group_rows(size_t capacity, size_t visible, size_t block, size_t top_blocks,
                                   size_t remaining, bool candidates) {
    const size_t per = visible + (candidates ? (visible + block - 1) / block + top_blocks : 0);
    return per == 0 ? 0 : std::min(remaining, capacity / per);
}

} // namespace mantic::prefill::dsv41
