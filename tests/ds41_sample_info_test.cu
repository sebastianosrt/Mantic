// tests/ds41_sample_info_test.cu - the sampler's optional per-row draw information (sample_tokens' `info`):
//   * asking for it does not change a pick;
//   * the pick's probability, rank and margin are the ones a host recomputation of the kept list gives for the
//     draw the kernel reports (top_k by descending logit, ties to the lower id; top_p; min_p; temperature);
//   * a greedy launch leaves the buffer alone.
// The drafter's coupled picks and the draft policy read these (Ds41Model::dspark_draft, Ds41Policy::draw_bin).
#include "kernels/cuda/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace mk = mantic::kernels;

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        constexpr int V = 4096, T = 96, NI = mk::SAMPLE_INFO;
        std::vector<float> lh((size_t) T * V);
        std::mt19937 rng(1017);
        std::normal_distribution<float> normal(0.0f, 3.0f);
        for (auto& v : lh) v = normal(rng);
        for (int t = 0; t < 8; ++t) lh[(size_t) t * V + 5 * t] = 40.0f;   // rows with one sure token
        float *logits = nullptr, *info = nullptr;
        int *a = nullptr, *b = nullptr;
        ck(cudaMalloc(&logits, lh.size() * sizeof(float)));
        ck(cudaMalloc(&info, (size_t) T * NI * sizeof(float)));
        ck(cudaMalloc(&a, T * sizeof(int)));
        ck(cudaMalloc(&b, T * sizeof(int)));
        ck(cudaMemcpy(logits, lh.data(), lh.size() * sizeof(float), cudaMemcpyHostToDevice));
        cudaStream_t s;
        ck(cudaStreamCreate(&s));
        int checked = 0, lower = 0;
        for (const auto& [temperature, top_k, top_p, min_p] :
             {std::tuple{1.0f, 64, 1.0f, 0.0f}, std::tuple{0.7f, 40, 0.9f, 0.0f}, std::tuple{1.3f, 20, 0.95f, 0.02f}}) {
            mk::SamplerParams p;
            p.temperature = temperature;
            p.top_k = top_k;
            p.top_p = top_p;
            p.min_p = min_p;
            p.seed = 7;
            p.counter = 1000;
            std::vector<float> sentinel((size_t) T * NI, -7.0f), ih((size_t) T * NI);
            ck(cudaMemcpy(info, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice));
            mk::sample_tokens(logits, T, V, nullptr, 0, p, a, s);
            mk::sample_tokens(logits, T, V, nullptr, 0, p, b, s, info);
            ck(cudaStreamSynchronize(s));
            std::vector<int> ah(T), bh(T);
            ck(cudaMemcpy(ah.data(), a, T * sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(bh.data(), b, T * sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(ih.data(), info, ih.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                require(ah[t] == bh[t], "asking for the draw's information changed a pick");
                const float* row = lh.data() + (size_t) t * V;
                std::vector<int> order(V);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                                  [&](int x, int y) { return row[x] > row[y] || (row[x] == row[y] && x < y); });
                int keep = top_k;
                if (top_p < 1.0f) {
                    double sum = 0.0, cum = 0.0;
                    for (int i = 0; i < top_k; ++i) sum += std::exp((double) row[order[i]] - (double) row[order[0]]);
                    for (int i = 0; i < top_k; ++i) {
                        cum += std::exp((double) row[order[i]] - (double) row[order[0]]) / sum;
                        if (cum >= (double) top_p) { keep = i + 1; break; }
                    }
                }
                if (min_p > 0.0f)
                    for (int i = 0; i < keep; ++i)
                        if (row[order[i]] < row[order[0]] + std::log(min_p)) { keep = i; break; }
                std::vector<double> pr(keep);
                double sum = 0.0;
                for (int i = 0; i < keep; ++i) sum += pr[i] = std::exp(((double) row[order[i]] - (double) row[order[0]]) / temperature);
                const float* r = ih.data() + (size_t) t * NI;
                const double u = r[3];
                require(u >= 0.0 && u < 1.0, "the draw is not in [0, 1)");
                const int rank = (int) std::lround(r[2]);
                require(rank >= 0 && rank < keep, "the rank is outside the kept list");
                require(order[rank] == bh[t], "the rank does not name the pick");
                double lo = 0.0;
                for (int i = 0; i < rank; ++i) lo += pr[i] / sum;
                const double prob = pr[rank] / sum, hi = lo + prob;
                require(u >= lo - 1e-5 && (u < hi + 1e-5 || rank == keep - 1), "the draw is outside the pick's interval");
                require(std::fabs(r[0] - (rank == keep - 1 && u >= hi ? 1.0 - lo : prob)) < 2e-4, "the pick's probability");
                const double margin = rank == 0 ? hi - u : std::min(hi - u, u - lo);
                require(std::fabs(r[1] - std::max(0.0, margin)) < 2e-4 || (rank == keep - 1 && u >= hi - 1e-5), "the draw's margin");
                ++checked;
                lower += rank > 0;
            }
            for (int t = 0; t < 8; ++t)   // the rows with one sure token: the top token, a margin near its whole share
                require(bh[t] == 5 * t && ih[(size_t) t * NI + 2] == 0.0f && ih[(size_t) t * NI + 0] > 0.999f,
                        "a sure token is the top pick with all the probability");
            // a greedy launch writes no information
            mk::SamplerParams g = p;
            g.temperature = 0.0f;
            ck(cudaMemcpy(info, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice));
            mk::sample_tokens(logits, T, V, nullptr, 0, g, b, s, info);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(ih.data(), info, ih.size() * sizeof(float), cudaMemcpyDeviceToHost));
            require(std::all_of(ih.begin(), ih.end(), [](float v) { return v == -7.0f; }), "a greedy launch wrote the buffer");
        }
        require(lower > checked / 10, "the cases must include picks below the top token");
        std::printf("PASS: %d sampled rows - the same picks with and without the information, probability, rank and margin "
                    "as recomputed (%d picks below the top token); greedy launches leave the buffer alone\n", checked, lower);
        cudaStreamDestroy(s);
        for (void* p : {(void*) logits, (void*) info, (void*) a, (void*) b}) cudaFree(p);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
