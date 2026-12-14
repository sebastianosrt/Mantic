#pragma once
#include <algorithm>
#include <vector>

namespace mantic::prefill {
// Replaces route token ids with compact input indices, preserving route order.
// unique_tokens receives the original token ids in first-use order. Invalid input
// is rejected before either output changes, so callers can safely fail a request.
inline int compact_rows(int* route_tokens, int routes, int tokens, int* unique_tokens,
                        std::vector<int>& token_to_compact) {
    if (routes < 0 || tokens <= 0 || (routes && (!route_tokens || !unique_tokens))) return -1;
    for (int r = 0; r < routes; ++r)
        if (route_tokens[r] < 0 || route_tokens[r] >= tokens) return -1;
    token_to_compact.assign((size_t) tokens, -1);
    int count = 0;
    for (int r = 0; r < routes; ++r) {
        const int token = route_tokens[r];
        int& compact = token_to_compact[(size_t) token];
        if (compact < 0) { compact = count; unique_tokens[count++] = token; }
        route_tokens[r] = compact;
    }
    return count;
}
} // namespace mantic::prefill
