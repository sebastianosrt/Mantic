#pragma once
#include "mantic/igpu_lane.h"
#include <cstdio>
#include <cstdlib>

namespace mantic::igpu {
// A failed drain gives no safe lifetime boundary for registered host memory.
// Exit without unwinding: ordinary cleanup would free buffers still in use.
// The serving supervisor must start a fresh worker after this terminal failure.
[[noreturn]] inline void rows_drain_fatal() {
    std::fprintf(stderr, "iGPU lane: HIP queue could not be drained safely; worker restart required (exit 3)\n");
    std::fflush(stderr);
    std::_Exit(3);
}
// Owns one optional start/finish reservation, including early return/cancellation.
class RowsCall {
    mantic_igpu_rows_finish_fn finish_;
    bool pending_ = false;
public:
    mantic_igpu_rows_result result{};
    explicit RowsCall(mantic_igpu_rows_finish_fn finish) : finish_(finish) {}
    RowsCall(const RowsCall&) = delete;
    RowsCall& operator=(const RowsCall&) = delete;
    ~RowsCall() { if (pending_) drain(); }
    void submitted(int status) {
        if (status == -2) rows_drain_fatal();
        pending_ = status == 0;
    }
    bool pending() const { return pending_; }
    int drain() {
        if (!pending_) return 1;
        pending_ = false;
        int rc = finish_ ? finish_(&result) : -2;
        if (rc == -2 || rc > 0) rows_drain_fatal(); // also fail closed if ownership was lost
        return rc;
    }
};
} // namespace mantic::igpu
