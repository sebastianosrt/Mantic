#pragma once
#include "engram_profile.hpp"
#include <cuda_runtime.h>

namespace mantic::core::engram_detail {
struct CudaProfileRuntime {
    using Event = cudaEvent_t;
    using Stream = cudaStream_t;
    static bool create(Event* e) { return cudaEventCreate(e) == cudaSuccess; }
    static bool record(Event e, Stream s) { return cudaEventRecord(e, s) == cudaSuccess; }
    static bool synchronize(Event e) { return cudaEventSynchronize(e) == cudaSuccess; }
    static bool elapsed(float* ms, Event a, Event b) { return cudaEventElapsedTime(ms, a, b) == cudaSuccess; }
    static void destroy(Event e) { (void) cudaEventDestroy(e); }
};
struct CudaProfile : Profile<CudaProfileRuntime> {};
using CudaTimer = GpuTimer<CudaProfile>;
} // namespace mantic::core::engram_detail
