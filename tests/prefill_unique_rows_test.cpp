#include "prefill/unique_rows.hpp"
#include <cassert>
#include <random>
#include <vector>

int main() {
    std::mt19937 random(1017);
    std::vector<int> scratch;
    for (int tokens : {1, 7, 256, 32768}) for (int routes : {0, 1, 6, 513, 8192}) {
        std::vector<int> original(routes), compact(routes), unique(routes);
        for (int& v : original) v = random() % tokens;
        compact = original;
        int n = mantic::prefill::compact_rows(compact.data(), routes, tokens, unique.data(), scratch);
        assert(n >= 0 && n <= std::min(tokens, routes));
        std::vector<bool> seen(tokens, false);
        int expected = 0;
        for (int r = 0; r < routes; ++r) {
            assert(compact[r] >= 0 && compact[r] < n);
            assert(unique[compact[r]] == original[r]);
            if (!seen[original[r]]) { seen[original[r]] = true; assert(unique[expected++] == original[r]); }
        }
        assert(expected == n);
    }
    for (int bad : {-1, 8}) {
        int route[] = {1, bad, 3}, unique[] = {7, 7, 7};
        assert(mantic::prefill::compact_rows(route, 3, 8, unique, scratch) == -1);
        assert(route[0] == 1 && route[1] == bad && unique[0] == 7);
    }
}
