#include "kernels/cuda/batch.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    try {
        constexpr int T = 3, K = 6, E = 257, N = T * K;
        Buffer<float> output(N * E), weight(N), sum(T * E), residual(T * E);
        Buffer<int> position(N);
        std::mt19937 rng(41);
        std::vector<float> weights(N), terms(N * E), shared(T * E), reference(T * E);
        for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) {
            shared[t * E + e] = .125f;
            double value = shared[t * E + e];
            for (int j = 0; j < K; ++j) {
                // Cancellation stresses both accumulation order and the window boundary.
                const float x = j == 0 ? 1.e7f : j == 2 ? -1.e7f : (e + j + 1) * .0007f;
                const int r = t * K + j;
                weights[r] = .375f;
                terms[r * E + e] = x;
                value += (double) weights[r] * x;
            }
            reference[t * E + e] = (float) value;
        }
        weight.put(weights);
        for (int trial = 0; trial < 24; ++trial) {
            std::vector<int> pos(N);
            std::iota(pos.begin(), pos.end(), 0);
            std::shuffle(pos.begin(), pos.end(), rng);
            std::vector<float> sorted(N * E);
            for (int r = 0; r < N; ++r)
                std::copy_n(terms.data() + r * E, E, sorted.data() + pos[r] * E);
            output.put(sorted); position.put(pos); sum.put(shared);
            residual.put(std::vector<float>(T * E, 0));
            const int window = 1 + trial % N;
            for (int lo = 0; lo < N; lo += window) {
                const int hi = std::min(N, lo + window);
                mantic::kernels::batch::moe_combine_add(output.p + lo * E, lo, lo, hi,
                    position.p, weight.p, T, K, E, sum.p, nullptr, residual.p);
            }
            mantic::kernels::batch::moe_combine_add(output.p, 0, 0, 0,
                position.p, weight.p, T, K, E, sum.p, nullptr, residual.p);
            const auto got = sum.get(T * E);
            for (size_t i = 0; i < got.size(); ++i)
                if (std::abs(got[i] - reference[i]) > 2.e-7f)
                    throw std::runtime_error("residency/window order changed the compensated sum");
        }
        std::puts("DS4.1 compensated combine: 24 permutations and window sizes passed");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what()); return 1;
    }
}
