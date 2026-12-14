#include "../src/core/expert_policy.hpp"
#include <cassert>
using namespace mantic::core;
int main() {
    PhaseExpertPolicy a, b;
    a.init(2, 4); b.init(2, 4);
    std::vector<uint32_t> ca(8, 64), cb = ca;
    std::vector<int> ids(300);
    for (int r = 0; r < 300; ++r) ids[r] = r < 172 ? 0 : 1 + r % 3;
    a.begin_prefill(); b.begin_prefill();
    a.append(0, ids.data(), 300, 1);
    for (int offset = 0; offset < 300; offset += 20) b.append(0, ids.data() + offset, 20, 1);
    a.commit(ca); b.commit(cb);
    assert(ca == cb && ca[0] == 32 && ca[4] == 64);
    // A cancelled prefix cannot seed the next successful request.
    a.begin_prefill(); a.append(0, ids.data(), 100, 1); a.begin_prefill(); a.commit(ca);
    assert(ca == cb);
    for (int i = 0; i < 128; ++i) a.route(1, ca);
    assert(ca[4] == 32 && ca[1] == cb[1]);
}
