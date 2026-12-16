// src/program/token_list.hpp - a protocol line's comma-separated id list ("1,2,3").
//
// Ids are token ids, 0 to 2^31 - 1.  A GEN line may also carry image rows (program/image_rows.hpp): negative ids,
// which only it accepts (`image_rows`); every other list - LOGP's, the --abl-prompts file's - stays token ids.
//
// Host-only; tests/token_list_test.cpp.
#pragma once

#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <system_error>
#include <vector>

namespace mantic::program {

inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err, bool image_rows = false) {
    out.clear();
    const char* end = s + std::strlen(s);
    const auto separator = [](char c) { return c == ',' || c == ' ' || (c >= '\t' && c <= '\r'); };
    while (s != end) {
        if (separator(*s)) { ++s; continue; }
        int32_t id = 0;
        const auto parsed = std::from_chars(s, end, id);
        if (parsed.ec != std::errc{} || (parsed.ptr != end && !separator(*parsed.ptr)) || (id < 0 && !image_rows)) {
            err = image_rows ? "invalid id: expected an integer in [-2147483648, 2147483647]"
                             : "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
        s = parsed.ptr;
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

}  // namespace mantic::program
