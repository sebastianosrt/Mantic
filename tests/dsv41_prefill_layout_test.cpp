#include "prefill/layout.hpp"

#include <cstdio>

int main() {
    namespace layout = mantic::prefill::dsv41;
    int bad = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++bad; }
    };
    check(layout::prompt_context(1048576, 0, true) == 1048576, "load plan includes full capacity");
    check(layout::prompt_context(1048576, 262144, false) == 1048576, "legacy capacity");
    for (bool packed : {false, true}) {
        for (size_t end : {1023u, 1024u, 1025u, 245760u, 262143u, 262144u, 262145u, 1048576u}) {
            const size_t stride = layout::row_bytes(layout::prompt_context(1048576, end, true), 8, 512, packed);
            const size_t blocks = (end + 7) / 8;
            const size_t bytes = packed ? (blocks + 31) / 32 * 4 : blocks;
            check(stride % 16 == 0 && stride >= 512 * 4 + bytes, "complete candidate mask");
            check(stride <= layout::row_bytes(1048576, 8, 512, packed), "inside planned layout");
        }
    }
    check(layout::row_bytes(131072, 8, 512, false) == 18448, "128K legacy row");
    check(layout::row_bytes(262144, 8, 512, false) == 34832, "256K legacy row");
    check(layout::row_bytes(262144, 8, 512, true) == 6160, "256K packed row");
    check(layout::row_bytes(262144, 8, 512, true) * 32768 == 201850880, "256K 32K-chunk allocation");
    check(layout::row_bytes(524288, 8, 512, false) == 67600, "512K legacy row");
    check(layout::row_bytes(1048576, 8, 512, false) == 133136, "1M legacy row");
    check(layout::row_bytes(1048576, 8, 512, true) == 18448, "1M packed row");
    check(layout::row_bytes(1048576, 8, 512, false) * 32768 > size_t(4) * 1024 * 1024 * 1024,
          "1M 32K-chunk allocation exceeds 32-bit sizing");
    for (size_t context : {size_t(1024), size_t(16384), size_t(131072), size_t(262144), size_t(524288), size_t(1048576)}) {
        const size_t ld = context / 4;
        for (size_t tokens : {size_t(1), size_t(6), size_t(256), size_t(2048), size_t(4096)}) {
            const size_t rows = layout::score_rows(tokens, ld), capacity = rows * ld;
            check(capacity * sizeof(float) <= layout::kScoreBytes, "scratch cap");
            for (bool candidates : {false, true}) {
                const size_t per = context + (candidates ? (context + 7) / 8 + 2048 : 0);
                const size_t group = layout::group_rows(capacity, context, 8, 2048, tokens, candidates);
                check(group <= tokens && group * per <= capacity, "complete group fits");
                check(group == tokens || (group + 1) * per > capacity, "maximal bounded group");
            }
        }
    }
    check(layout::group_rows(0, 262144, 8, 2048, 1, true) == 0, "empty scratch refuses a row");
    check(layout::group_rows(294911, 262144, 8, 2048, 1, true) == 0, "candidate scratch included");
    check(layout::group_rows(296960, 262144, 8, 2048, 1, true) == 1, "exact candidate scratch fit");
    std::printf("DS4.1 prefill layout: %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad != 0;
}
