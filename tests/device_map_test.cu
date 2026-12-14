// Device memory whose backing changes places (src/core/device_map.hpp) on the real device: a range keeps its
// address while granules are mapped under it and taken away, what a kernel, cuBLAS and the copies read and write
// there is what they read and write in cudaMalloc memory, a range with holes works where it is mapped, and a granule
// that moves from one range to another is usable there.
//
// --bench: what the calls cost for granules of 2 .. 64 MiB, and whether mapped memory is as fast as cudaMalloc
// memory (a streaming read, a gather that misses the TLB, GEMV, host copies) - the numbers the granule size of the
// engine's elastic memory was chosen from.
//
// Exit 77 (skipped) when the device has less than 3 GiB free.
//
// CUDA only: the driver's virtual memory calls have no HIP counterpart here, and the engine that uses them is the
// CUDA trunk.
#ifndef MANTIC_USE_HIP
#include "../src/core/device_map.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using mantic::core::DeviceMap;

namespace {
constexpr size_t kMiB = 1048576;
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void require(bool v, const std::string& msg) {
    if (!v) throw std::runtime_error(msg);
}
double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// a[i] = seed + i (64-bit words)
__global__ void fill_k(unsigned long long* a, size_t n, unsigned long long seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        a[i] = seed + i;
}
// out[block] = the sum of the words the block read (a streaming read of the whole buffer)
__global__ void sum_k(const unsigned long long* a, size_t n, unsigned long long* out) {
    unsigned long long s = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) s += a[i];
    atomicAdd(out + blockIdx.x, s);
}
// ... and of words at scattered places (every read in another page)
__global__ void gather_k(const unsigned long long* a, size_t n, size_t reads, unsigned long long* out) {
    unsigned long long s = 0, x = 0x9E3779B97F4A7C15ull * ((size_t) blockIdx.x * blockDim.x + threadIdx.x + 1);
    for (size_t i = 0; i < reads; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s += a[x % n];
    }
    atomicAdd(out + blockIdx.x, s);
}

constexpr int kBlocks = 1024, kThreads = 256;

unsigned long long sum_of(const void* dev, size_t words) {
    unsigned long long* out = nullptr;
    ck(cudaMalloc(&out, kBlocks * sizeof(unsigned long long)), "sum buffer");
    ck(cudaMemset(out, 0, kBlocks * sizeof(unsigned long long)), "sum zero");
    sum_k<<<kBlocks, kThreads>>>((const unsigned long long*) dev, words, out);
    std::vector<unsigned long long> h(kBlocks);
    ck(cudaMemcpy(h.data(), out, kBlocks * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "sum read");
    cudaFree(out);
    unsigned long long s = 0;
    for (auto v : h) s += v;
    return s;
}
unsigned long long expect_sum(size_t words, unsigned long long seed) {
    // sum of seed + i for i in [0, words), modulo 2^64
    const unsigned long long n = words;
    return seed * n + (n % 2 ? n * ((n - 1) / 2) : (n / 2) * (n - 1));
}

void correctness(int dev) {
    std::string err;
    const size_t G = DeviceMap::minimum(dev);
    require(G > 0, "the driver has no allocation granularity: device memory mapping is not available");
    std::printf("device_map_test: the driver's minimum granule is %zu MiB\n", G / kMiB);
    DeviceMap M;
    require(M.init(dev, G, err), err);
    const size_t N = 64 * kMiB / G;                   // two ranges of 64 MiB
    const int A = M.reserve(N * G, err);
    require(A >= 0, err);
    const int B = M.reserve(N * G, err);
    require(B >= 0, err);
    require(M.create(N, err), err);                   // memory for one of them
    require(M.stock() == N && M.mapped(A) == 0, "a fresh stock");

    // 1. the first half of A: written by a kernel, read by a kernel and by a host copy
    for (size_t g = 0; g < N / 2; ++g) require(M.map(A, g, err), err);
    const size_t half_words = N / 2 * G / 8;
    fill_k<<<kBlocks, kThreads>>>((unsigned long long*) M.base(A), half_words, 7);
    ck(cudaDeviceSynchronize(), "fill in a mapped range");
    require(sum_of(M.base(A), half_words) == expect_sum(half_words, 7), "a kernel reads what a kernel wrote");
    {
        std::vector<unsigned long long> h(1024);
        ck(cudaMemcpy(h.data(), M.base(A) + (half_words - 1024) * 8, 1024 * 8, cudaMemcpyDeviceToHost), "D2H");
        for (size_t i = 0; i < 1024; ++i) require(h[i] == 7 + half_words - 1024 + i, "a host copy reads it");
    }
    // 2. a range with a hole: the last quarter of A mapped too, the third quarter not - both mapped parts work
    for (size_t g = 3 * N / 4; g < N; ++g) require(M.map(A, g, err), err);
    {
        unsigned long long* q = (unsigned long long*) (M.base(A) + 3 * N / 4 * G);
        const size_t words = N / 4 * G / 8;
        fill_k<<<kBlocks, kThreads>>>(q, words, 1000);
        ck(cudaDeviceSynchronize(), "fill past a hole");
        require(sum_of(q, words) == expect_sum(words, 1000), "the part past a hole");
        require(sum_of(M.base(A), half_words) == expect_sum(half_words, 7), "the part before the hole is as it was");
    }
    // 3. device copies and a memset between mapped and cudaMalloc memory, across granule borders
    {
        void* plain = nullptr;
        const size_t bytes = 3 * G + 4096;
        ck(cudaMalloc(&plain, bytes), "plain buffer");
        ck(cudaMemcpy(plain, M.base(A) + G / 2, bytes, cudaMemcpyDeviceToDevice), "mapped -> plain");
        ck(cudaDeviceSynchronize(), "copy");
        std::vector<unsigned long long> h(bytes / 8);
        ck(cudaMemcpy(h.data(), plain, bytes, cudaMemcpyDeviceToHost), "plain -> host");
        for (size_t i = 0; i < h.size(); ++i) require(h[i] == 7 + G / 16 + i, "a device copy out of a mapped range");
        ck(cudaMemset(M.base(A) + G / 2, 0, bytes), "memset in a mapped range");
        ck(cudaMemcpy(M.base(A) + G / 2, plain, bytes, cudaMemcpyDeviceToDevice), "plain -> mapped");
        ck(cudaDeviceSynchronize(), "copy back");
        require(sum_of(M.base(A), half_words) == expect_sum(half_words, 7), "a device copy into a mapped range");
        cudaFree(plain);
    }
    // 4. granules change places: A's first quarter leaves, B's first quarter takes that memory; A's second quarter
    //    is untouched, and the unmapped part of A can be mapped again
    ck(cudaDeviceSynchronize(), "before unmapping");
    for (size_t g = 0; g < N / 4; ++g) require(M.unmap(A, g, err), err);
    require(M.stock() == N / 4 + N / 4, "the stock after an unmap");   // (N/4 never mapped + N/4 returned)
    for (size_t g = 0; g < N / 4; ++g) require(M.map(B, g, err), err);
    {
        const size_t words = N / 4 * G / 8;
        fill_k<<<kBlocks, kThreads>>>((unsigned long long*) M.base(B), words, 55);
        ck(cudaDeviceSynchronize(), "fill in the second range");
        require(sum_of(M.base(B), words) == expect_sum(words, 55), "moved granules work in their new range");
        const unsigned long long* q = (const unsigned long long*) (M.base(A) + N / 4 * G);
        require(sum_of(q, words) == expect_sum(half_words, 7) - expect_sum(words, 7), "the neighbours of an unmapped part");
    }
    for (size_t g = 0; g < N / 4; ++g) require(M.map(A, g, err), err);
    require(M.stock() == 0 && M.mapped(A) == N - N / 4 && M.mapped(B) == N / 4, "every granule is in a range");
    require(!M.map(A, N / 2, err), "an empty stock maps nothing");
    // 5. cuBLAS on mapped memory: y = A x with the matrix in a mapped range equals the same in cudaMalloc memory
    {
        const int rows = 1024, cols = 2048;   // 8 MiB of floats: across granule borders at 2 MiB
        std::vector<float> a((size_t) rows * cols), x((size_t) cols);
        std::mt19937 rng(20261126);
        for (auto& v : a) v = (int(rng() % 2001) - 1000) * .001f;
        for (auto& v : x) v = (int(rng() % 2001) - 1000) * .001f;
        float *pa = nullptr, *px = nullptr, *py = nullptr;
        ck(cudaMalloc(&pa, a.size() * 4), "matrix");
        ck(cudaMalloc(&px, x.size() * 4), "x");
        ck(cudaMalloc(&py, (size_t) rows * 4), "y");
        float* ma = (float*) (M.base(A) + G / 2);
        ck(cudaMemcpy(pa, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "matrix up");
        ck(cudaMemcpy(ma, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "matrix up (mapped)");
        ck(cudaMemcpy(px, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
        cublasHandle_t bh = nullptr;
        require(cublasCreate(&bh) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
        const float one = 1.f, zero = 0.f;
        std::vector<float> y0((size_t) rows), y1((size_t) rows);
        require(cublasSgemv(bh, CUBLAS_OP_T, cols, rows, &one, pa, cols, px, 1, &zero, py, 1) == CUBLAS_STATUS_SUCCESS, "gemv");
        ck(cudaMemcpy(y0.data(), py, (size_t) rows * 4, cudaMemcpyDeviceToHost), "y");
        require(cublasSgemv(bh, CUBLAS_OP_T, cols, rows, &one, ma, cols, px, 1, &zero, py, 1) == CUBLAS_STATUS_SUCCESS, "gemv (mapped)");
        ck(cudaMemcpy(y1.data(), py, (size_t) rows * 4, cudaMemcpyDeviceToHost), "y (mapped)");
        require(std::memcmp(y0.data(), y1.data(), (size_t) rows * 4) == 0, "cuBLAS gives the same bits on mapped memory");
        cublasDestroy(bh);
        cudaFree(pa);
        cudaFree(px);
        cudaFree(py);
    }
    std::printf("device_map_test: mapped ranges behave as device memory (kernels, copies, holes, moved granules, cuBLAS)\n");
}

struct Speed {
    double stream_ms = 0, gather_ms = 0, gemv_ms = 0, h2d_ms = 0, d2h_ms = 0;
};

Speed speed_of(void* buf, size_t bytes, void* pinned, size_t pin_bytes, cublasHandle_t bh, float* px, float* py) {
    Speed s;
    const size_t words = bytes / 8;
    unsigned long long* out = nullptr;
    ck(cudaMalloc(&out, kBlocks * sizeof(unsigned long long)), "out");
    ck(cudaMemset(out, 0, kBlocks * sizeof(unsigned long long)), "out zero");
    fill_k<<<kBlocks, kThreads>>>((unsigned long long*) buf, words, 3);
    ck(cudaDeviceSynchronize(), "fill");
    const auto best = [&](auto&& run) {
        double b = 1e30;
        for (int i = 0; i < 7; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            run();
            ck(cudaDeviceSynchronize(), "bench");
            b = std::min(b, ms_since(t0));
        }
        return b;
    };
    s.stream_ms = best([&] { sum_k<<<kBlocks, kThreads>>>((const unsigned long long*) buf, words, out); });
    s.gather_ms = best([&] { gather_k<<<kBlocks, kThreads>>>((const unsigned long long*) buf, words, 256, out); });
    {
        const int rows = 4096, cols = (int) std::min<size_t>(bytes / 4 / 4096, 60000);   // a matrix over most of it
        const float one = 1.f, zero = 0.f;
        s.gemv_ms = best([&] { cublasSgemv(bh, CUBLAS_OP_N, rows, cols, &one, (const float*) buf, rows, px, 1, &zero, py, 1); });
    }
    s.h2d_ms = best([&] { ck(cudaMemcpyAsync(buf, pinned, pin_bytes, cudaMemcpyHostToDevice, 0), "H2D"); });
    s.d2h_ms = best([&] { ck(cudaMemcpyAsync(pinned, buf, pin_bytes, cudaMemcpyDeviceToHost, 0), "D2H"); });
    cudaFree(out);
    return s;
}

void bench(int dev) {
    std::string err;
    const size_t bytes = 1024 * kMiB, pin_bytes = 256 * kMiB;
    void* pinned = nullptr;
    ck(cudaHostAlloc(&pinned, pin_bytes, cudaHostAllocDefault), "pinned buffer");
    std::memset(pinned, 1, pin_bytes);
    cublasHandle_t bh = nullptr;
    require(cublasCreate(&bh) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
    float *px = nullptr, *py = nullptr;
    ck(cudaMalloc(&px, 65536 * 4), "x");
    ck(cudaMalloc(&py, 4096 * 4), "y");
    ck(cudaMemset(px, 0, 65536 * 4), "x zero");
    Speed plain;
    {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "1 GiB of cudaMalloc memory");
        plain = speed_of(p, bytes, pinned, pin_bytes, bh, px, py);
        cudaFree(p);
    }
    std::printf("device_map_test: 1 GiB, best of 7 (ms): %-10s stream %7.3f  gather %7.3f  gemv %7.3f  H2D 256M %7.2f  D2H 256M %7.2f\n",
                "cudaMalloc", plain.stream_ms, plain.gather_ms, plain.gemv_ms, plain.h2d_ms, plain.d2h_ms);
    const size_t min = DeviceMap::minimum(dev);
    for (size_t g_mib : {2, 4, 8, 16, 32, 64}) {
        const size_t G = g_mib * kMiB;
        if (G % min != 0) continue;
        DeviceMap M;
        require(M.init(dev, G, err), err);
        const size_t N = bytes / G;
        const int A = M.reserve(bytes, err);
        require(A >= 0, err);
        const int B = M.reserve(bytes, err);
        require(B >= 0, err);
        auto t0 = std::chrono::steady_clock::now();
        require(M.create(N, err), err);
        const double create_ms = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        for (size_t g = 0; g < N; ++g) require(M.map(A, g, err), err);
        const double map_ms = ms_since(t0);
        const Speed s = speed_of(M.base(A), bytes, pinned, pin_bytes, bh, px, py);
        ck(cudaDeviceSynchronize(), "before the moves");
        // every granule changes range and comes back: unmap + map, as a slot row leaves the pool for the cache
        t0 = std::chrono::steady_clock::now();
        for (size_t g = 0; g < N; ++g) require(M.unmap(A, g, err), err);
        const double unmap_ms = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        for (size_t g = 0; g < N; ++g) require(M.map(B, g, err), err);
        const double remap_ms = ms_since(t0);
        t0 = std::chrono::steady_clock::now();
        ck(cudaMemsetAsync(M.base(B), 0, bytes, 0), "zeroing");
        ck(cudaDeviceSynchronize(), "zeroing");
        const double zero_ms = ms_since(t0);
        std::printf("device_map_test: granule %2zu MiB: stream %7.3f (%+5.1f%%)  gather %7.3f (%+5.1f%%)  gemv %7.3f (%+5.1f%%)  "
                    "H2D %7.2f  D2H %7.2f | a GiB: create %7.1f ms, map %7.1f, unmap %7.1f, map again %7.1f, zero %6.1f "
                    "(%zu granules; a call: map %.0f us, unmap %.0f us)\n",
                    g_mib, s.stream_ms, 100.0 * (s.stream_ms / plain.stream_ms - 1.0), s.gather_ms,
                    100.0 * (s.gather_ms / plain.gather_ms - 1.0), s.gemv_ms, 100.0 * (s.gemv_ms / plain.gemv_ms - 1.0),
                    s.h2d_ms, s.d2h_ms, create_ms, map_ms, unmap_ms, remap_ms, zero_ms, N, 1000.0 * remap_ms / (double) N,
                    1000.0 * unmap_ms / (double) N);
    }
    cublasDestroy(bh);
    cudaFree(px);
    cudaFree(py);
    cudaFreeHost(pinned);
}
}  // namespace

int main(int argc, char** argv) {
    const bool only_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    try {
        const int dev = 0;
        ck(cudaSetDevice(dev), "cudaSetDevice");
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");   // (the context exists from here on)
        if (free_b < 3 * 1024 * kMiB) {
            std::printf("device_map_test: skipped (%.1f GiB free on the device, 3 needed)\n", (double) free_b / (1024.0 * kMiB));
            return 77;
        }
        if (!only_bench) correctness(dev);
        if (only_bench || (argc > 1 && std::strcmp(argv[1], "--all") == 0)) bench(dev);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "device_map_test: FAILED: %s\n", e.what());
        return 1;
    }
    std::printf("device_map_test: ok\n");
    return 0;
}
#endif  // MANTIC_USE_HIP
