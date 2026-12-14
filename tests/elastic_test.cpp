// The granules the conversations' rows need (src/core/elastic.hpp) against a byte-by-byte count: every row an
// extent may touch - its positions' rows, the open pair's row and the pad - lies in a granule of its span, granules
// two neighbours share are counted once, no set of extents needs more than `bound` says, and the tail's slots are
// the pool's exactly while every byte of them is backed.
#include "../src/core/elastic.hpp"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using mantic::core::ElasticArray;
using mantic::core::ElasticRows;
using mantic::core::ElasticTail;

namespace {

// the granules of array a that the extents touch, counted on a map of granules
size_t brute(const ElasticRows& R, const std::vector<ElasticArray>& arr, int a, int n, int64_t home,
             const std::vector<int64_t>& cap, std::vector<char>* map_out = nullptr) {
    const size_t G = R.granule();
    std::vector<char> map((R.bytes(a) + G - 1) / G, 0);
    for (int i = 0; i < n; ++i) {
        if (cap[(size_t) i] <= 0) continue;
        const size_t r0 = (size_t) ((int64_t) i * home / arr[(size_t) a].ratio);
        size_t r1 = (size_t) (((int64_t) i * home + cap[(size_t) i]) / arr[(size_t) a].ratio + 1 + ElasticRows::kPadRows);
        r1 = std::min(r1, R.rows(a));
        for (size_t b = r0 * arr[(size_t) a].row_bytes; b < r1 * arr[(size_t) a].row_bytes; b += 64) map[b / G] = 1;
        map[(r1 * arr[(size_t) a].row_bytes - 1) / G] = 1;
    }
    size_t sum = 0;
    for (char c : map) sum += c;
    if (map_out) *map_out = map;
    return sum;
}

}  // namespace

int main() {
    {   // the deployment's shapes: 4 KV slots of ratio 2/2/2/1, rows of 512 x 2 and keys of 128 x 2 bytes, four homes of
        // 524,288 positions, 2 MiB granules - 3,200 bytes a position, 6.25 GiB for everything
        const std::vector<ElasticArray> arr = {{1024, 2}, {256, 2}, {1024, 2}, {256, 2}, {1024, 2}, {256, 2}, {1024, 1}, {256, 1}};
        const size_t G = 2 << 20;
        const int64_t home = 524288;
        const ElasticRows R(G, arr, 4, home);
        const int64_t none[4] = {0, 0, 0, 0};
        assert(R.granules(none) == 0);
        const int64_t all[4] = {home, home, home, home};
        const size_t full = R.granules(all);
        size_t whole = 0;
        for (int a = 0; a < R.arrays(); ++a) whole += (R.bytes(a) + G - 1) / G;
        assert(full == whole);                                   // everything held: every granule of every array
        assert(full * G >= 4 * (size_t) home * 3200 && full * G < 4 * (size_t) home * 3200 + 64 * G);
        assert(R.bound(4 * home) >= full);
        // a conversation of 131K: ~400 MiB
        const int64_t one[4] = {132096, 0, 0, 0};
        const size_t g1 = R.granules(one);
        assert(g1 * G >= (size_t) 132096 * 3200 && g1 * G < (size_t) 132096 * 3200 + 32 * G);
        // the positions a number of granules pays for, whoever holds them
        const int64_t p = R.positions_for(1024, 1024);           // 2 GiB
        assert(p > 0 && R.bound(p) <= 1024 && R.bound(p + 1024) > 1024);
        assert(p > 600000 && p < 2147483648ll / 3200);
        assert(R.positions_for(0, 1024) == 0);
        assert(R.positions_for(1u << 20, 1024) == 4 * home);     // (more memory than the homes can hold)
        std::printf("elastic_test: everything %zu granules, one 131K conversation %zu, 2 GiB pays for %lld positions\n",
                    full, g1, (long long) p);
    }
    {   // random shapes and extents against the map
        std::mt19937_64 rng(20261126);
        for (int round = 0; round < 400; ++round) {
            const int n = 1 + (int) (rng() % 4);
            const int64_t home = 1024 * (int64_t) (1 + rng() % 48);
            const size_t G = (size_t) 4096 << (rng() % 6);
            std::vector<ElasticArray> arr;
            const int na = 1 + (int) (rng() % 4);
            for (int a = 0; a < na; ++a) arr.push_back({(size_t) (8 + 8 * (rng() % 40)), 1 << (int) (rng() % 3)});
            const ElasticRows R(G, arr, n, home);
            for (int k = 0; k < 20; ++k) {
                std::vector<int64_t> cap((size_t) n, 0);
                int64_t held = 0;
                for (int i = 0; i < n; ++i) {
                    cap[(size_t) i] = rng() % 3 == 0 ? 0 : 1024 * (int64_t) (1 + rng() % (home / 1024));
                    held += cap[(size_t) i];
                }
                size_t sum = 0;
                for (int a = 0; a < na; ++a) {
                    std::vector<char> map;
                    const size_t want = brute(R, arr, a, n, home, cap, &map);
                    std::vector<std::pair<size_t, size_t>> v;
                    R.need(a, cap.data(), v);
                    size_t got = 0, last = 0;
                    for (const auto& s : v) {
                        assert(s.first < s.second && (got == 0 || s.first > last));   // disjoint, rising, never touching
                        for (size_t g = s.first; g < s.second; ++g) assert(map[g]);   // every granule of it is needed
                        got += s.second - s.first;
                        last = s.second;
                    }
                    assert(got == want);                                             // ... and nothing needed is left out
                    assert(v.empty() || v.back().second <= (R.bytes(a) + G - 1) / G);
                    sum += got;
                }
                assert(sum == R.granules(cap.data()));
                assert(sum <= R.bound(held));
            }
        }
    }
    {   // the tail: 3 rows of 1,000,000 bytes on granules of 65,536 - and the guard after the last slot that counts
        const size_t G = 65536;
        const ElasticTail T(G, 1000000, 3);
        assert(ElasticTail::kGuard == G);
        assert(T.bytes() == 3000000 && T.granules() == 47);                 // 46 for the rows (45.8), one for the guard
        assert(T.backed_bytes(47) == 3000000 && T.backed_bytes(46) == 45 * G && T.backed_bytes(1) == 0 && T.backed_bytes(0) == 0);
        assert(T.rows_backed(47) == 3 && T.rows_backed(46) == 2 && T.rows_backed(32) == 2 && T.rows_backed(31) == 1);
        assert(T.granules_for(2) == 32 && T.granules_for(0) == 0 && T.granules_for(3) == 47);
        assert(T.rows_backed(T.granules_for(2)) == 2 && T.rows_backed(T.granules_for(1)) == 1);
        assert(T.backed(2, 900000, 100000, 47) && !T.backed(2, 900000, 100000, 46));   // the last slot of the last row
        assert(T.backed(2, 0, 45 * G - 2000000, 46) && !T.backed(2, 0, 45 * G - 2000000 + 1, 46));   // a row begun
        assert(!T.backed(0, 0, 1, 1) && T.backed(0, 0, 1, 2));
    }
    std::printf("elastic_test: ok\n");
    return 0;
}
