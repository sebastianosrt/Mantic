#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace mantic::nemo {
// Read the pinned Mistral 5 consolidated checkpoint directly into the
// existing text engine's layouts. The vision and MTP branches are unused.
class ShardWeights {
    struct Impl;
    std::unique_ptr<Impl> data;
public:
    // The four planes contain read, write, retention and decay factors
    // indexed by the original BF16 bits. Generated with target CUDA math.
    static constexpr int factors = 4*65536;
    ShardWeights(const std::filesystem::path& folder, std::span<const float> table);
    ~ShardWeights();
    bool has(const std::string& name) const;
    void matrix(const std::string& name, void* dest, int rows, int cols);
    void vector(const std::string& name, float* dest, int count);
    void experts(const std::string& name, uint8_t* dest, int first, int count);
};
}
