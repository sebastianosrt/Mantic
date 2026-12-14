// A protocol line's id list (src/program/token_list.hpp): token ids everywhere, image rows (negative ids) on GEN
// lines only.
#include "../src/program/token_list.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using mantic::program::parse_i64_list;

namespace {

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "token_list_test: %s\n", what);
        std::abort();
    }
}

}  // namespace

int main() {
    std::vector<int64_t> ids;
    std::string err;
    expect(parse_i64_list("1,2,3", ids, err) && ids == std::vector<int64_t>{1, 2, 3}, "token ids");
    expect(parse_i64_list("0,2147483647", ids, err) && ids.back() == 2147483647, "the range's ends");
    // a GEN line with a picture: its rows are negative ids (serve/vision.py image_ids)
    expect(parse_i64_list("128803,-1234567,-2147483647,-2,1", ids, err, true) &&
               ids == std::vector<int64_t>{128803, -1234567, -2147483647, -2, 1}, "image rows on a GEN line");
    expect(parse_i64_list("-2147483648", ids, err, true) && ids[0] == INT32_MIN, "the smallest int32");
    // anywhere else a negative id is no token
    expect(!parse_i64_list("1,-5,3", ids, err) && ids.empty(), "a negative id outside GEN");
    for (const char* bad : {"", ",", "1,,x", "1.5", "2147483648", "-2147483649", "12a", "--3"}) {
        expect(!parse_i64_list(bad, ids, err, true), bad);
        expect(!parse_i64_list(bad, ids, err), bad);
    }
    std::puts("token_list_test: ok");
    return 0;
}
