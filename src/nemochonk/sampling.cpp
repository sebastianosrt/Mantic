// CPU candidate selection. Keep the Strata distribution's final summation
// and draws in nc_sampling.hpp, in exactly the original order.
#include "strata/nc_sampling.hpp"
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <stdexcept>

namespace strata::nemochonk {
namespace {
using Candidates = std::vector<std::pair<float, int>>;

float cutoff(float peak, const NcSamplingParams& sp) {
    return sp.min_p > 0 ? peak + sp.temp * std::log(sp.min_p) : -1e30f;
}

// Runtime dispatch keeps the sampler usable by host tests on older CPUs.
// Visit qualifying lanes in token-ID order, including ties.
__attribute__((target("avx2")))
float filter_avx2(const float* logits, int V, const NcSamplingParams& sp, Candidates& out) {
    __m256 best = _mm256_set1_ps(logits[0]);
    __m256 invalid = _mm256_setzero_ps();
    const auto infinity = _mm256_set1_ps(INFINITY);
    const auto sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < V; i += 8) {
        auto row = _mm256_loadu_ps(logits + i);
        best = _mm256_max_ps(best, row);
        auto magnitude = _mm256_andnot_ps(sign, row);
        invalid = _mm256_or_ps(invalid, _mm256_cmp_ps(magnitude, infinity, _CMP_NLT_UQ));
    }
    if (_mm256_movemask_ps(invalid)) throw std::runtime_error("nonfinite target logits");
    float lanes[8];
    _mm256_storeu_ps(lanes, best);
    float peak = *std::max_element(lanes, lanes + 8);
    const auto cut = _mm256_set1_ps(cutoff(peak, sp));
    for (int i = 0; i < V; i += 8) {
        auto row = _mm256_loadu_ps(logits + i);
        unsigned mask = _mm256_movemask_ps(_mm256_cmp_ps(row, cut, _CMP_GE_OQ));
        for (; mask; mask &= mask - 1) {
            int id = i + std::countr_zero(mask);
            out.emplace_back(logits[id], id);
        }
    }
    return peak;
}

// Stable least-significant byte passes, descending by finite float. Both
// zero encodings have the same key. Original token order breaks all ties.
void radix_sort(Candidates& items) {
    auto key = [](float x) {
        uint32_t bits = std::bit_cast<uint32_t>(x == 0 ? 0.f : x);
        return (bits >> 31) ? bits : bits ^ 0x7fffffffu;
    };
    Candidates tmp(items.size());
    for (int shift = 0; shift < 32; shift += 8) {
        unsigned bins[256]{};
        auto digit = [&](const auto& item) { return (key(item.first) >> shift) & 255; };
        for (auto& item : items) ++bins[digit(item)];
        unsigned offset = 0;
        for (auto& bin : bins) {
            unsigned size = bin;
            bin = offset;
            offset += size;
        }
        for (auto& item : items) tmp[bins[digit(item)]++] = item;
        items.swap(tmp);
    }
}
}

float nc_sample_candidates(const float* logits, int V, const NcSamplingParams& sp, Candidates& out) {
    out.clear();
    out.reserve(sp.min_p > 0 ? std::min(V, 4096) : V);
    float peak;
    if (V % 8 == 0 && __builtin_cpu_supports("avx2")) {
        peak = filter_avx2(logits, V, sp, out);
    } else {
        peak = logits[0];
        for (int i = 0; i < V; ++i) {
            if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite target logits");
            peak = std::max(peak, logits[i]);
        }
        const float cut = cutoff(peak, sp);
        for (int i = 0; i < V; ++i)
            if (logits[i] >= cut) out.emplace_back(logits[i], i);
    }
    auto compare = [](const auto& a, const auto& b) {
        return a.first == b.first ? a.second < b.second : a.first > b.first;
    };
    if (sp.top_k > 0 && size_t(sp.top_k) * 8 < out.size())
        std::partial_sort(out.begin(), out.begin() + sp.top_k, out.end(), compare);
    else if (out.size() > 8192)
        radix_sort(out);
    else
        std::sort(out.begin(), out.end(), compare);
    if (sp.top_k > 0 && size_t(sp.top_k) < out.size()) out.resize(sp.top_k);
    return peak;
}
}
