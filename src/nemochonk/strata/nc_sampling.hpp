// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

inline float nc_min_cutoff(float peak, const NcSamplingParams& sp) {
    return sp.min_p > 0 ? peak + sp.temp * std::log(sp.min_p) : -INFINITY;
}

// For an uncapped or wider draw the last observed score must be strictly
// below the inclusive min-p threshold. A tie may extend past the shortlist.
inline bool nc_shortlist_complete(const NcSamplingParams& sp, float peak, float last) {
    return (sp.top_k > 0 && sp.top_k <= 64) ||
           (sp.min_p > 0 && last < nc_min_cutoff(peak, sp));
}

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite target logits");
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

float nc_sample_candidates(const float* logits, int V, const NcSamplingParams& sp,
                           std::vector<std::pair<float, int>>& out);

inline void nc_finish_dist(const std::vector<std::pair<float, int>>& cands, float max_l,
                           const NcSamplingParams& sp, NcSamplingDist& d) {
    const float inv_t = 1.0f / sp.temp;

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    d.total = 0.0;
    d.greedy = false;
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    auto set_greedy = [&]() {
        d.ids.assign(1, nc_argmax_logits(logits, V));
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
    };
    if (sp.temp <= 0.0f) { set_greedy(); return; }

    std::vector<std::pair<float, int>> cands;
    const float max_l = nc_sample_candidates(logits, V, sp, cands);
    if (cands.empty()) { set_greedy(); return; }
    nc_finish_dist(cands,max_l,sp,d);
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}
}
