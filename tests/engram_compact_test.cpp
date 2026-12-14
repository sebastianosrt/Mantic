#include "../src/core/engram_pipeline.hpp"
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        std::mt19937_64 rng(1017);
        for (int n : {0,1,24,257,6144}) for (int trial = 0; trial < 8; ++trial) {
            std::vector<uint64_t> rows(n);
            for (auto& id : rows) id = (rng() & 3) ? (1ull << 40) + rng() % 97 : UINT64_MAX;
            std::vector<int> map(n);
            const auto unique = mantic::core::compact_engram_rows(n, [&](int r) { return rows[r]; }, map.data());
            std::set<uint64_t> expected;
            for (int r = 0; r < n; ++r) {
                if (rows[r] == UINT64_MAX) { if (map[r] != -1) throw std::runtime_error("zero row transferred"); }
                else {
                    if (map[r] < 0 || (size_t) map[r] >= unique.size() || unique[map[r]] != rows[r])
                        throw std::runtime_error("logical row reconstruction failed");
                    expected.insert(rows[r]);
                }
            }
            if (expected.size() != unique.size()) throw std::runtime_error("compact rows contain duplicates");
        }
        if (mantic::core::engram_gpu_cap_bytes() > 320u * 1024u * 1024u)
            throw std::runtime_error("GPU cap exceeds bound");
        if (argc == 2 && mantic::core::engram_gpu_cap_bytes() != (size_t) std::atoi(argv[1]) * 1024u * 1024u)
            throw std::runtime_error("GPU cap did not match requested setting");
        std::puts("Engram compaction: 40 cases, image sentinels, repeated and 64-bit row IDs passed");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
