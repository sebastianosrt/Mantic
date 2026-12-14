#pragma once

// Opt-in, bounded capture of real DS4.1 scorer inputs. No allocations, CUDA
// calls, or filesystem access when disabled. Captures deliberately synchronize;
// they are diagnostic fixtures and must never count as throughput observations.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace mantic::core::index_replay {
inline bool capture(const char* phase, int layer, const float* q, const uint16_t* keys,
                    const float* weights, const float* scores, int heads, int ratio,
                    int p0, int T, int ld, cudaStream_t stream, std::string& err) {
    const char* directory = std::getenv("MANTIC_DS41_INDEX_CAPTURE");
    if (!directory || !*directory || heads != 32 || T <= 0) return true;
    const char* min_env = std::getenv("MANTIC_DS41_INDEX_CAPTURE_MIN");
    const int min_pos = min_env ? std::max(0, std::atoi(min_env)) : 0;
    if (p0 < min_pos) return true;
    static std::set<std::string> captured;
    const std::string key = std::string(directory) + "/" + phase + "-l" + std::to_string(layer);
    if (captured.count(key)) return true;
    const char* count_env = std::getenv("MANTIC_DS41_INDEX_CAPTURE_ROWS");
    const int rows = std::min(T, count_env ? std::clamp(std::atoi(count_env), 1, 32) : 4);
    const int visible = (p0 + rows) / ratio;
    if (visible <= 0 || visible > ld) { err = "index replay: invalid visible rows"; return false; }
    std::vector<float> hq((size_t) rows * heads * 128), hw((size_t) rows * heads), hs((size_t) rows * visible);
    std::vector<uint16_t> hk((size_t) visible * 128);
    cudaError_t e = cudaMemcpyAsync(hq.data(), q, hq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(hw.data(), weights, hw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaMemcpyAsync(hk.data(), keys, hk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaMemcpy2DAsync(hs.data(), (size_t) visible * 4, scores, (size_t) ld * 4,
                                              (size_t) visible * 4, rows, cudaMemcpyDeviceToHost, stream);
    // Even on a failed enqueue, earlier copies own the host buffers until drained.
    const cudaError_t drained = cudaStreamSynchronize(stream);
    if (e != cudaSuccess || drained != cudaSuccess) {
        err = std::string("index replay copy: ") + cudaGetErrorString(e != cudaSuccess ? e : drained);
        return false;
    }
    const std::string path = key + "-p" + std::to_string(p0) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wbx");
    if (!f) { err = "index replay: cannot exclusively create " + path; return false; }
    const std::array<uint32_t, 8> header = {(uint32_t) heads, 128u, (uint32_t) ratio, (uint32_t) p0,
                                          (uint32_t) rows, (uint32_t) visible, (uint32_t) layer, 0u};
    bool ok = std::fwrite("DS41IDX1", 1, 8, f) == 8 && std::fwrite(header.data(), 4, 8, f) == 8;
    ok = ok && std::fwrite(hq.data(), 4, hq.size(), f) == hq.size();
    ok = ok && std::fwrite(hk.data(), 2, hk.size(), f) == hk.size();
    ok = ok && std::fwrite(hw.data(), 4, hw.size(), f) == hw.size();
    ok = ok && std::fwrite(hs.data(), 4, hs.size(), f) == hs.size();
    ok = std::fclose(f) == 0 && ok;
    if (!ok) { std::remove(path.c_str()); err = "index replay: incomplete " + path; return false; }
    captured.insert(key);
    std::fprintf(stderr, "index replay: %s (%d rows, %d keys)\n", path.c_str(), rows, visible);
    return true;
}
} // namespace mantic::core::index_replay
