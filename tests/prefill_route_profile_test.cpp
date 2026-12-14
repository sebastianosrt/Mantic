#include "prefill/route_profile.hpp"
#include <cassert>
#include <numeric>

int main() {
    mantic::prefill::RouteProfile p;
    p.add(0);
    p.add(-1);
    assert(p.experts == 0 && p.rows == 0);
    for (int n : p.limits) p.add(n);
    p.add(1025);
    p.add(32768);
    assert(p.experts == 13 && p.rows == 2047 + 1025 + 32768);
    for (std::size_t i = 0; i < p.limits.size(); ++i) assert(p.row_bins[i] == 1);
    assert(p.row_bins.back() == 2);
    assert(std::accumulate(p.row_bins.begin(), p.row_bins.end(), uint64_t{0}) == p.experts);
    mantic::prefill::RouteProfile skew;
    for (int i = 0; i < 383; ++i) skew.add(1);
    skew.add(8192);
    assert(skew.experts == 384 && skew.rows == 8575);
    assert(skew.row_bins[0] == 383 && skew.row_bins.back() == 1);
}
