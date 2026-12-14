// Link with src/kernels/cuda/attention.cu and include the pinned ggml-common.h directory.
#include "kernels/cuda/attention.hpp"
#include "prefill/layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); }
}
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc((void**) &p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
};

static std::vector<unsigned char> reference(const float* scores, int visible) {
    const int blocks = (visible + 7) / 8;
    std::vector<float> maxima(blocks, -INFINITY);
    std::vector<int> ids(blocks);
    std::iota(ids.begin(), ids.end(), 0);
    for (int j = 0; j < visible; ++j) maxima[j / 8] = std::max(maxima[j / 8], scores[j]);
    maxima.back() = INFINITY;  // newest partial block is always a candidate
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return maxima[a] > maxima[b]; });
    std::vector<unsigned char> keep(blocks, 0);
    for (int i = 0; i < std::min(blocks, 2048); ++i) keep[ids[i]] = 1;
    return keep;
}

static bool bit(const unsigned char* data, int i, bool packed) {
    if (!packed) return data[i] != 0;
    unsigned int word;
    std::memcpy(&word, data + (i / 32) * 4, sizeof(word));
    return (word & (1u << (i % 32))) != 0;
}

static int run(int p0, int rows, int ratio, int kind, bool batch) {
    namespace d41 = mantic::kernels::dsv41;
    const int ld = (p0 + rows) / ratio + 3;  // non-visible poison columns must stay unchanged
    const int max_blocks = (ld + 7) / 8;
    const size_t elements = (size_t) rows * ld;
    std::vector<float> input(elements);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < ld; ++j)
            input[(size_t) t * ld + j] = kind == 1 ? 0.0f
                : (float) ((j * 1009u + t * 101u) % 7919u) / 100.0f - 40.0f;
    Device<float> scores(elements), maxima((size_t) rows * max_blocks);
    Device<int> selected((size_t) rows * 2048);
    int bad = 0;
    for (bool packed : {false, true}) {
        const int mask_bytes = packed ? ((max_blocks + 31) / 32) * 4 : max_blocks;
        const int prefix = 512 * 4, row_bytes = (prefix + mask_bytes + 31) / 16 * 16;
        const int sel_ld = row_bytes / 4;
        // One guard at each end, and unused selection/padding bytes on each row.
        std::vector<unsigned char> initial((size_t) rows * row_bytes + 32, 0xa5);
        Device<unsigned char> storage(initial.size());
        ck(cudaMemcpy(storage.p, initial.data(), initial.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(scores.p, input.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
        int* slots = reinterpret_cast<int*>(storage.p + 16);
        if (batch) {
            d41::candidates_batch(scores.p, ld, ratio, p0, rows, 16384, 8, 2048,
                                  maxima.p, max_blocks, selected.p, slots, sel_ld, 512, nullptr, packed);
            d41::candidate_mask_batch(scores.p, ld, ratio, p0, rows, 16384, 8, slots, sel_ld, 512, nullptr, packed);
        } else {
            for (int t = 0; t < rows; ++t) {
                const int visible = (p0 + t + 1) / ratio;
                auto* keep = reinterpret_cast<unsigned char*>(slots + (size_t) t * sel_ld + 512);
                d41::candidates(scores.p + (size_t) t * ld, visible, 8, 2048,
                                maxima.p + (size_t) t * max_blocks, selected.p + (size_t) t * 2048, keep, nullptr, packed);
                d41::candidate_mask(scores.p + (size_t) t * ld, visible, 8, keep, nullptr, packed);
            }
        }
        ck(cudaDeviceSynchronize());
        std::vector<unsigned char> masks(initial.size());
        std::vector<float> got(elements);
        ck(cudaMemcpy(masks.data(), storage.p, masks.size(), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(got.data(), scores.p, elements * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t j = 0; j < 16; ++j)
            bad += masks[j] != 0xa5 || masks[masks.size() - 1 - j] != 0xa5;
        for (int t = 0; t < rows; ++t) {
            const int visible = (p0 + t + 1) / ratio;
            const bool active = !batch || visible > 16384;
            const auto expected = reference(input.data() + (size_t) t * ld, visible);
            const auto* slot = masks.data() + 16 + (size_t) t * row_bytes;
            const auto* mask = slot + prefix;
            const int written = active ? (packed ? ((int(expected.size()) + 31) / 32) * 4 : int(expected.size())) : 0;
            for (int j = 0; j < prefix; ++j) bad += slot[j] != 0xa5;
            for (int j = prefix + written; j < row_bytes; ++j) bad += slot[j] != 0xa5;
            if (active) {
                for (int b = 0; b < int(expected.size()); ++b) bad += bit(mask, b, packed) != (expected[b] != 0);
                if (packed)
                    for (int b = int(expected.size()); b < written * 8; ++b) bad += bit(mask, b, true);
            }
            for (int j = 0; j < ld; ++j) {
                const float want = active && j < visible && !expected[j / 8] ? -INFINITY : input[(size_t) t * ld + j];
                bad += got[(size_t) t * ld + j] != want;
            }
        }
    }
    if (bad) std::printf("FAIL p0=%d rows=%d ratio=%d kind=%d batch=%d mismatches=%d\n", p0, rows, ratio, kind, batch, bad);
    return bad;
}

int main() {
    int bad = 0, cases = 0;
    const int starts[] = {0, 7, 255, 16380, 16384, 131065, 196601, 262127, 524271, 1048559};
    for (int p0 : starts)
        for (int ratio : {1, 2})
            for (int kind : {0, 1})
                for (bool batch : {false, true}) {
                    // ratio-2 position zero sees no compressed row yet; start at position one.
                    bad += run(p0 == 0 && ratio == 2 ? 1 : p0, 17, ratio, kind, batch);
                    ++cases;
                }
    std::printf("DS4.1 candidate masks: %d cases, %d mismatches\n", cases, bad);
    return bad != 0;
}
