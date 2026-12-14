#include "prefill/host_cost.hpp"
#include <cassert>
#include <limits>

int main() {
    mantic::prefill::HostCost cost;
    cost.begin_request();
    assert(cost.row_limit(32768, 16, 21) == 256);
    assert(!cost.allow(16, 21, 19167, 170, 180)); // the observed uncalibrated first-chunk stall
    assert(cost.allow(16, 21, 256, 2, 20));
    cost.observe(16, 21, 256, 3, 20);
    assert(cost.row_limit(32768, 16, 21) == 512);
    assert(!cost.allow(16, 21, 1024, 10, 20));
    assert(cost.allow(16, 21, 512, 5, 20));
    cost.observe(16, 21, 512, 8, 20);
    assert(cost.allow(16, 21, 1024, 10, 20));
    cost.observe(16, 21, 1024, 18, 20);
    assert(!cost.allow(16, 21, 1024, 10, 15));
    assert(cost.allow(16, 21, 1024, 10, 25));
    assert(!cost.allow(17, 21, 1024, 10, 15)); // another quant pair must qualify its own sizes
    assert(cost.allow(17, 21, 128, 1, 15));
    assert(cost.allow(16, 21, 32, 1, 2));
    cost.observe(16, 21, 1024, 1000, 20);
    assert(!cost.allow(17, 21, 32, 1, 20));
    cost.begin_request();
    assert(cost.recovering() && cost.row_limit(4096, 16, 21) == 256);
    assert(!cost.allow(16, 21, 1024, 10, 2000));
    assert(cost.allow(16, 21, 64, 1, 20));
    assert(!cost.allow(16, 21, 64, 1, 20));
    cost.observe(16, 21, 64, 3, 20);
    assert(!cost.recovering());
    assert(!cost.allow(16, 21, 1024, 10, 20)); // recovery cannot jump straight back to a large batch
    assert(cost.row_limit(4096, 16, 21) == 256);
    cost.observe(16, 21, 1024, std::numeric_limits<double>::infinity(), 20);
    assert(cost.recovering());
    assert(!cost.allow(16, 21, 0, 1, 20));
}
