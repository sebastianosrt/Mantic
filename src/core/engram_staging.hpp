#pragma once
#include "engram_pipeline.hpp"
#include <cstdint>

namespace mantic::core::engram_detail {
inline constexpr size_t kStageRows = 256u * 24u;
inline constexpr int kStageRowBytes = 210;   // the widest raw row a slot holds (Q6_K; IQ4_NL: 144 - engram_rows.cuh)

// Runtime is a compile-time adapter. Tests substitute allocation and stream
// failures while exercising this exact owner, including every partial setup.
// One staging serves every prompt read of a model: opened once for the table's
// row size, drained (never released) when a read ends, reused by the next.
template<class Runtime>
struct Staging {
    using Stream = typename Runtime::Stream;
    using Event = typename Runtime::Event;
    struct Slot {
        uint8_t *raw_h = nullptr, *raw_d = nullptr;
        int *map_h = nullptr, *map_d = nullptr;
        uint16_t* half_d = nullptr;
        Event ready{}, done{};
        bool busy = false;
    } slot[2];
    Stream copy{}, compute;
    bool attempted = false, opened = false;
    int row_bytes = 0;
    explicit Staging(Stream cs) : compute(cs) {}
    Staging(const Staging&) = delete;
    Staging& operator=(const Staging&) = delete;
    // A read has ended, well or not: nothing it queued may still use a slot when
    // the next read (or the release) takes it. A failed copy/launch can still
    // have queued a consumer; if completion cannot be confirmed, never reuse or
    // release buffers, nor continue unwinding.
    void drain() {
        if (copy && !Runtime::synchronize(copy)) Runtime::drain_failed("copy");
        if (copy && !Runtime::synchronize(compute)) Runtime::drain_failed("compute");
        for (auto& b : slot) b.busy = false;
    }
    ~Staging() {
        drain();
        for (auto& b : slot) {
            if (b.ready) Runtime::destroy_event(b.ready);
            if (b.done) Runtime::destroy_event(b.done);
            if (b.raw_h) Runtime::free_host(b.raw_h);
            if (b.map_h) Runtime::free_host(b.map_h);
            if (b.raw_d) Runtime::free_device(b.raw_d);
            if (b.map_d) Runtime::free_device(b.map_d);
            if (b.half_d) Runtime::free_device(b.half_d);
        }
        if (copy) Runtime::destroy_stream(copy);
    }
    // bytes: one raw row of the table (144, 176 or 210). Once: a failed open is not retried on this object.
    bool open(int bytes) {
        static_assert(2 * kStageRows * (2 * kStageRowBytes + 2 * sizeof(int) + 256 * sizeof(uint16_t)) +
                      kStageRows * 256 * sizeof(float) <= kEngramPipelineReserve);
        if (attempted || bytes <= 0 || bytes > kStageRowBytes) return false;
        attempted = true;
        row_bytes = bytes;
        if (!Runtime::create_stream(&copy)) return false;
        for (auto& b : slot)
            if (!Runtime::alloc_host((void**) &b.raw_h, kStageRows * (size_t) bytes) ||
                !Runtime::alloc_host((void**) &b.map_h, kStageRows * sizeof(int)) ||
                !Runtime::alloc_device((void**) &b.raw_d, kStageRows * (size_t) bytes) ||
                !Runtime::alloc_device((void**) &b.map_d, kStageRows * sizeof(int)) ||
                !Runtime::alloc_device((void**) &b.half_d, kStageRows * 256 * sizeof(uint16_t)) ||
                !Runtime::create_event(&b.ready) || !Runtime::create_event(&b.done)) return false;
        opened = true;
        return true;
    }
};
} // namespace mantic::core::engram_detail
