#pragma once

#include <cstddef>
#include <cstdint>

namespace mantic::program {

// Keep native GEN admission consistent with serve/server.py's CTX_SLACK.
inline constexpr int64_t kContextReserve = 8;

// Subtract only after range checks: adversarial sizes must not wrap a signed
// prompt + output sum or convert a negative output budget to an unsigned value.
inline constexpr bool context_budget_fits(size_t prompt, int64_t output, int64_t capacity) {
    if (prompt == 0 || output <= 0 || capacity <= kContextReserve) return false;
    const uint64_t room = static_cast<uint64_t>(capacity - kContextReserve);
    return prompt < room && static_cast<uint64_t>(output) <= room - prompt;
}

} // namespace mantic::program
