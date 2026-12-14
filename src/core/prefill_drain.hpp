#pragma once
#include <cstdio>
#include <cstdlib>

namespace mantic::core::prefill_detail {
// A stream error does not establish that its consumers have stopped. Never
// publish the expert pool, reset a cancelled request, or unwind buffer owners
// after an unconfirmed drain. The supervisor must replace this worker.
[[noreturn]] inline void drain_failed(int device, const char* phase, const char* operation,
                                     int status, const char* detail) {
    std::fprintf(stderr,
        "glm prefill: CUDA%d %s: %s failed (%d: %s); cannot confirm queue completion; "
        "refusing pool reuse or buffer release; worker restart required (exit 3)\n",
        device, phase, operation, status, detail ? detail : "unknown error");
    std::fflush(stderr);
    std::_Exit(3);
}

// Runtime is a compile-time adapter so CPU subprocess tests exercise the same
// guard and fatal path without injecting production environment controls.
template<class Runtime>
class DrainGuard {
    int device_;
    const char* phase_;
    void check(int status, const char* operation) const {
        if (status != 0) drain_failed(device_, phase_, operation, status, Runtime::error_string(status));
    }
public:
    DrainGuard(int device, const char* phase) : device_(device), phase_(phase) {
        check(Runtime::set_device(device), "select device");
    }
    void stream(typename Runtime::Stream stream, const char* name) const {
        check(Runtime::synchronize(stream), name);
    }
};
} // namespace mantic::core::prefill_detail
