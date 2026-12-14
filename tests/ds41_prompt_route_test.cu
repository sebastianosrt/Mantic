// tests/ds41_prompt_route_test.cu - the prompt path's router (gb::route): a row's ids are the stable top-k of
// sigmoid(logit) + bias, and its weights are the chosen experts' probabilities, renormalised - the bias selects and
// weighs nothing.
#include "kernels/cuda/batch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gb = mantic::kernels::batch;

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
template<class T> struct Buffer {
    T* p = nullptr;
    size_t n = 0;
    explicit Buffer(size_t count) : n(std::max<size_t>(1, count)) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<T>& x) { ck(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        std::vector<T> x(n);
        ck(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

constexpr int E = 384, K = 6, T = 257;
constexpr float kScale = 2.5f;

// the router's selection, checked against scores computed here: the device's exp may differ from this one in the
// last bit, so a row passes when its ids are the k largest scores in order to within kTie (and nothing else)
constexpr float kTie = 2e-5f;
void check_row(const std::vector<float>& sel, const int* ids, const std::string& where) {
    std::vector<char> chosen((size_t) E, 0);
    float low = INFINITY;
    for (int j = 0; j < K; ++j) {
        require(ids[j] >= 0 && ids[j] < E && !chosen[(size_t) ids[j]], "an id is invalid or repeated: " + where);
        chosen[(size_t) ids[j]] = 1;
        if (j > 0) require(sel[(size_t) ids[j]] <= sel[(size_t) ids[j - 1]] + kTie, "the ids are not in score order: " + where);
        low = std::min(low, sel[(size_t) ids[j]]);
    }
    for (int e = 0; e < E; ++e)
        require(chosen[(size_t) e] || sel[(size_t) e] <= low + kTie, "an expert outside the selection scores higher: " + where);
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        std::mt19937 rng(41);
        std::normal_distribution<float> logit(-2.0f, 1.5f);
        std::normal_distribution<float> spread(0.0f, 0.08f);
        std::vector<float> logits((size_t) T * E), bias((size_t) E);
        for (auto& v : logits) v = logit(rng);
        for (auto& v : bias) v = 31.0f + spread(rng);   // (the pack's: a large common value, a small spread)
        Buffer<float> d_logits((size_t) T * E), d_bias((size_t) E), d_w((size_t) T * K);
        Buffer<int> d_ids((size_t) T * K);
        d_logits.put(logits);
        d_bias.put(bias);
        gb::route(d_logits.p, d_bias.p, E, K, kScale, true, T, d_ids.p, d_w.p, nullptr);
        ck(cudaDeviceSynchronize());
        const auto ids = d_ids.get();
        const auto w = d_w.get();
        long by_bias = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<float> p((size_t) E), sel((size_t) E);
            for (int e = 0; e < E; ++e) {
                // (the kernel's own float expressions, so that the scores agree to the bit)
                p[(size_t) e] = 1.0f / (1.0f + std::exp(-logits[(size_t) t * E + e]));
                sel[(size_t) e] = p[(size_t) e] + bias[(size_t) e];
            }
            const std::string row = "row " + std::to_string(t);
            check_row(sel, ids.data() + (size_t) t * K, row);
            double sum = 0.0;
            for (int j = 0; j < K; ++j) sum += (double) p[(size_t) ids[(size_t) t * K + j]];
            for (int j = 0; j < K; ++j) {
                // the weight: the chosen expert's own probability over the chosen set's - never the bias
                const size_t i = (size_t) t * K + j;
                const float expect = (float) ((double) p[(size_t) ids[i]] / std::max(sum, 6.103515625e-5) * kScale);
                require(std::fabs(w[i] - expect) <= 1e-5f * std::max(1.0f, std::fabs(expect)), "a weight is not the probability's share: " + row);
            }
            // (the bias must decide some picks, or the check above would pass on probabilities alone)
            std::vector<int> order((size_t) E);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + K, order.end(),
                              [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
            for (int j = 0; j < K; ++j)
                by_bias += std::find(order.begin(), order.begin() + K, ids[(size_t) t * K + j]) == order.begin() + K;
        }
        require(by_bias > 0, "the bias decided no pick: the selection was not tested");
        std::printf("PASS: %d rows x top-%d of %d - ids by sigmoid + bias (%ld picks the bias decided), weights the "
                    "probabilities' shares\n", T, K, E, by_bias);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
