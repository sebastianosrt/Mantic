#include "../src/program/score_reference.hpp"

#include <cassert>
#include <initializer_list>

int main() {
    using namespace mantic::program;
    const auto row = [](std::initializer_list<int32_t> ids, std::initializer_list<float> logp) {
        auto* f = std::tmpfile();
        assert(f);
        assert(std::fwrite(ids.begin(), sizeof(int32_t), ids.size(), f) == ids.size());
        assert(std::fwrite(logp.begin(), sizeof(float), logp.size(), f) == logp.size());
        std::rewind(f);
        TopKReference ref(2, 4);
        const bool ok = ref.read(f, 1) && reference_complete(f, 1, 1);
        assert(!reference_complete(f, 1, 2));
        assert(!ref.read(f, 2));
        std::fclose(f);
        return ok;
    };
    assert(row({3, 0}, {-1, -2}));
    assert(!row({3, 0}, {-1}));
    assert(!row({3, 0}, {-1, -2, -3}));
    assert(!row({3, 3}, {-1, -2}));
    assert(!row({0, 4}, {-1, -2}));
    assert(!row({1, 2}, {-2, -1}));
    assert(!row({1, 2}, {-1, NAN}));
    assert(!row({1, 2}, {0, 0}));
}
