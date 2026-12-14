#pragma once
#include "engram_staging.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace mantic::core::engram_detail {
struct CudaStagingRuntime {
    using Stream = cudaStream_t;
    using Event = cudaEvent_t;
    static bool create_stream(Stream* p) { return cudaStreamCreateWithFlags(p, cudaStreamNonBlocking) == cudaSuccess; }
    static bool create_event(Event* p) { return cudaEventCreateWithFlags(p, cudaEventDisableTiming) == cudaSuccess; }
    static bool alloc_host(void** p, size_t n) { return cudaMallocHost(p, n) == cudaSuccess; }
    static bool alloc_device(void** p, size_t n) { return cudaMalloc(p, n) == cudaSuccess; }
    static bool synchronize(Stream s) { return cudaStreamSynchronize(s) == cudaSuccess; }
    static void destroy_event(Event e) { (void) cudaEventDestroy(e); }
    static void destroy_stream(Stream s) { (void) cudaStreamDestroy(s); }
    static void free_host(void* p) { (void) cudaFreeHost(p); }
    static void free_device(void* p) { (void) cudaFree(p); }
    [[noreturn]] static void drain_failed(const char* stream) {
        std::fprintf(stderr, "deepseek41 Engram: cannot confirm %s stream completion; refusing to release in-flight buffers\n", stream);
        std::_Exit(3);
    }
};
using CudaStaging = Staging<CudaStagingRuntime>;
} // namespace mantic::core::engram_detail
