#pragma once

namespace mantic::prefill {

// A skipped prediction can advance the consumer frontier before its read has
// finished. Reusing that slot early races the old read and can overwrite the
// completion marker needed to advance the contiguous landed frontier forever.
// Both frontiers are counts (the next unfinished entry). The caller must still
// wait for the slot's CUDA copy event after this permits reuse.
inline bool disk_slot_ready(int sequence, int slots, int landed, int copied) noexcept {
    return sequence < slots || (landed > sequence - slots && copied > sequence - slots);
}

}  // namespace mantic::prefill
