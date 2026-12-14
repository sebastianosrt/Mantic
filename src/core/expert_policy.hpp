#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <vector>

namespace mantic::core {
// Host-owned replacement scores only: routing and numerical weights are untouched.
class PhaseExpertPolicy {
    struct Layer {
        unsigned routes = 0;
        std::deque<std::vector<int>> tail;
    };
    std::vector<Layer> layers_;
    int experts_ = 0;
public:
    void init(int layers, int experts) { layers_.resize(layers); experts_ = experts; }
    void begin_prefill() { for (auto& layer : layers_) layer.tail.clear(); }
    void append(int layer, const int* ids, int rows, int routes) {
        auto& tail = layers_.at(layer).tail;
        if (rows >= 128) tail.clear();
        for (int r = std::max(0, rows - 128); r < rows; ++r) {
            tail.emplace_back(ids + r * routes, ids + (r + 1) * routes);
            if (tail.size() > 128) tail.pop_front();
        }
    }
    void commit(std::vector<uint32_t>& counts) {
        for (size_t l = 0; l < layers_.size(); ++l) {
            auto& layer = layers_[l];
            if (layer.tail.empty()) continue;
            std::vector<uint32_t> histogram(experts_, 0);
            for (const auto& row : layer.tail) for (int e : row)
                if (e >= 0 && e < experts_) ++histogram[e];
            const auto maximum = *std::max_element(histogram.begin(), histogram.end());
            for (int e = 0; e < experts_; ++e)
                counts[l * experts_ + e] = counts[l * experts_ + e] / 2 +
                    (maximum ? uint64_t(histogram[e]) * 32 / maximum : 0);
            layer.tail.clear();
        }
    }
    void route(int layer, std::vector<uint32_t>& counts) {
        if (++layers_.at(layer).routes != 128) return;
        layers_[layer].routes = 0;
        for (int e = 0; e < experts_; ++e) counts[size_t(layer) * experts_ + e] >>= 1;
    }
};
} // namespace mantic::core
