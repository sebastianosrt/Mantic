// tests/ds41_sampler_whole_test.cu - the sampler's whole-vocabulary draw (top_k 0, top_p 1, min_p 0: DeepSeek's
// recommended sampling for V4.1), on a vocabulary of the checkpoint's size:
//   * the picks follow the full softmax, the tokens outside the 64-token shortlist included (a distribution with
//     about half its mass there: the share of tail picks and of every bucket of ids against the exact probabilities);
//   * each pick's reported probability, rank and draw are the ones its place in the cumulative distribution gives
//     (the shortlist descending, ties to the lower id, then every other token in id order);
//   * asking for the draw's information does not change a pick;
//   * top_k 64, and top_k 0 under a nucleus, still draw from the shortlist only;
//   * a row with one sure token picks it.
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
        constexpr int V = 129280, T = 256, K = 64, NI = mk::SAMPLE_INFO, LAUNCHES = 96;
        // the row: 64 strong tokens at random ids (logit 8 +- 0.5), the rest N(0, 1) - about half the mass in each part
        std::vector<float> row(V);
        std::mt19937 rng(41017);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (auto& v : row) v = normal(rng);
        std::vector<int> ids(V);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int i = 0; i < K; ++i) row[ids[i]] = 8.0f + 0.5f * normal(rng);
        // the cumulative distribution in the kernel's order: the shortlist descending (ties to the lower id), then id order
        std::vector<int> order(V);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [&](int x, int y) { return row[x] > row[y] || (row[x] == row[y] && x < y); });
        std::vector<char> in_list(V, 0);
        for (int i = 0; i < K; ++i) in_list[order[i]] = 1;
        {
            std::vector<int> tail;
            for (int v = 0; v < V; ++v) if (!in_list[v]) tail.push_back(v);
            std::copy(tail.begin(), tail.end(), order.begin() + K);
        }
        std::vector<int> place(V);
        for (int i = 0; i < V; ++i) place[order[i]] = i;
        const double head = row[order[0]];
        std::vector<double> prob(V), cum(V + 1, 0.0);
        double z = 0.0;
        for (int v = 0; v < V; ++v) z += prob[v] = std::exp((double) row[v] - head);
        for (auto& q : prob) q /= z;
        for (int i = 0; i < V; ++i) cum[i + 1] = cum[i] + prob[order[i]];
        const double tail_share = 1.0 - cum[K];
        require(tail_share > 0.3 && tail_share < 0.7, "the test row must put a real share outside the shortlist");

        std::vector<float> lh((size_t) T * V);
        for (int t = 0; t < T; ++t) std::copy(row.begin(), row.end(), lh.begin() + (size_t) t * V);
        float *logits = nullptr, *info = nullptr;
        int *a = nullptr, *b = nullptr;
        ck(cudaMalloc(&logits, lh.size() * sizeof(float)));
        ck(cudaMalloc(&info, (size_t) T * NI * sizeof(float)));
        ck(cudaMalloc(&a, T * sizeof(int)));
        ck(cudaMalloc(&b, T * sizeof(int)));
        ck(cudaMemcpy(logits, lh.data(), lh.size() * sizeof(float), cudaMemcpyHostToDevice));
        cudaStream_t s;
        ck(cudaStreamCreate(&s));

        mk::SamplerParams p;
        p.temperature = 1.0f;
        p.top_k = 0;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        p.seed = 20261118;
        constexpr int B = 64;                       // buckets of ids (id % 64) for the frequency check
        std::vector<double> want(B, 0.0);
        for (int v = 0; v < V; ++v) want[v % B] += prob[v];
        std::vector<long> got(B, 0);
        long n = 0, tail_picks = 0;
        std::vector<int> ah(T), bh(T);
        std::vector<float> ih((size_t) T * NI);
        for (int l = 0; l < LAUNCHES; ++l) {
            p.counter = (uint64_t) l * T;
            mk::sample_tokens(logits, T, V, nullptr, 0, p, a, s);
            mk::sample_tokens(logits, T, V, nullptr, 0, p, b, s, info);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(ah.data(), a, T * sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(bh.data(), b, T * sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(ih.data(), info, ih.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                require(ah[t] == bh[t], "asking for the draw's information changed a pick");
                const int v = bh[t];
                require(v >= 0 && v < V, "a pick outside the vocabulary");
                const float* r = ih.data() + (size_t) t * NI;
                const double u = r[3], lo = cum[place[v]], hi = cum[place[v] + 1];
                require(u >= 0.0 && u < 1.0, "the draw is not in [0, 1)");
                require(u >= lo - 1e-5 && u < hi + 1e-5, "the draw is outside the pick's interval");
                require(std::fabs(r[0] - prob[v]) <= 1e-3 * prob[v] + 1e-9, "the pick's probability");
                const int rank = (int) std::lround(r[2]);
                require(in_list[v] ? rank == place[v] : rank == K, "the rank (the shortlist's place, or past it)");
                ++got[v % B];
                tail_picks += !in_list[v];
                ++n;
            }
        }
        // the share of tail picks and every bucket against its probability (binomial z-scores)
        const double zt = (tail_picks - n * tail_share) / std::sqrt(n * tail_share * (1.0 - tail_share));
        require(std::fabs(zt) < 5.0, "the share of picks outside the shortlist does not follow the distribution");
        double worst = 0.0;
        for (int i = 0; i < B; ++i) {
            const double e = n * want[i], zi = (got[i] - e) / std::sqrt(e * (1.0 - want[i]));
            worst = std::max(worst, std::fabs(zi));
        }
        require(worst < 5.5, "a bucket of ids does not follow the distribution");

        // top_k 64, and top_k 0 under a nucleus: the shortlist only
        for (const auto& [top_k, top_p] : {std::pair{64, 1.0f}, std::pair{0, 0.999f}}) {
            mk::SamplerParams q = p;
            q.top_k = top_k;
            q.top_p = top_p;
            for (int l = 0; l < 8; ++l) {
                q.counter = 1000000 + (uint64_t) l * T;
                mk::sample_tokens(logits, T, V, nullptr, 0, q, b, s);
                ck(cudaStreamSynchronize(s));
                ck(cudaMemcpy(bh.data(), b, T * sizeof(int), cudaMemcpyDeviceToHost));
                for (int t = 0; t < T; ++t) require(in_list[bh[t]], "a shortlist-only setting picked outside the shortlist");
            }
        }
        auto invalid = p;
        invalid.penalty_last_n = 1;
        require(!mk::sample_tokens(logits, 1, V, nullptr, 0, invalid, b, s), "missing history must fail");
        // a sure token
        {
            std::vector<float> sure(row);
            sure[12345] = 60.0f;
            ck(cudaMemcpy(logits, sure.data(), V * sizeof(float), cudaMemcpyHostToDevice));
            p.counter = 7;
            mk::sample_tokens(logits, 1, V, nullptr, 0, p, b, s, info);
            ck(cudaStreamSynchronize(s));
            ck(cudaMemcpy(bh.data(), b, sizeof(int), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(ih.data(), info, NI * sizeof(float), cudaMemcpyDeviceToHost));
            require(bh[0] == 12345 && ih[2] == 0.0f && ih[0] > 0.999f, "a sure token is the pick, with all the probability");
        }
        std::printf("PASS: %ld whole-vocabulary draws over %d tokens: %.4f of them past the 64-token shortlist (%.4f "
                    "expected, z %.2f), worst id bucket z %.2f; draws, probabilities and ranks as the cumulative "
                    "distribution gives them; top_k 64 and a nucleus keep to the shortlist\n",
                    n, V, (double) tail_picks / (double) n, tail_share, zt, worst);
        cudaStreamDestroy(s);
        for (void* q : {(void*) logits, (void*) info, (void*) a, (void*) b}) cudaFree(q);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
