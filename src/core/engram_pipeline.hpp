#pragma once
#include "mantic/knobs.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>
namespace mantic::core {
// One 300 MiB FP16 projection plus the bounded two-slot row pipeline. The
// reserve includes both pinned and device buffers, and the existing F32 block.
inline constexpr size_t kEngramPipelineReserve = 20u * 1024u * 1024u;
inline size_t engram_gpu_cap_bytes() {
    static const size_t bytes = (size_t) env_num("MANTIC_DS41_ENGRAM_GPU_MB", 320, 0, 320) * 1024u * 1024u;
    return bytes;
}
// IDs belong to one model-owned table at a time. Preserve the first occurrence
// order, and exclude image sentinels entirely from the compact transfer.
template<class RowId>
std::vector<uint64_t> compact_engram_rows(int rows, RowId row_id, int* map) {
    std::vector<uint64_t> unique;
    unique.reserve(rows);
    std::unordered_map<uint64_t, int> ids;
    ids.reserve(rows);
    for (int r = 0; r < rows; ++r) {
        const uint64_t id = row_id(r);
        if (id == UINT64_MAX) { map[r] = -1; continue; }
        const auto at = ids.emplace(id, (int) unique.size());
        if (at.second) unique.push_back(id);
        map[r] = at.first->second;
    }
    return unique;
}
} // namespace mantic::core
