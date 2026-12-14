// Batch publication must consume old pending pairs before parking a new one in
// the same ring slot. No model weights; compare against ordered token publish.
#include "kernels/cuda/attention.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace d41 = mantic::kernels::dsv41;
constexpr int D = 512, I = 128, Guard = 32;
constexpr uint16_t CacheGuard = 0x3555;

void ck(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p = nullptr;
    size_t count;
    explicit Device(size_t n) : count(n) { ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& values, cudaStream_t stream) {
        ck(cudaMemcpyAsync(p, values.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    void download(std::vector<T>& values, cudaStream_t stream) const {
        ck(cudaMemcpyAsync(values.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    }
};

struct HostState {
    std::vector<uint16_t> comp, index;
    std::vector<float> pending;
};

struct State {
    Device<uint16_t> comp, index;
    Device<float> pending;
    explicit State(const HostState& state) : comp(state.comp.size()), index(state.index.size()), pending(state.pending.size()) {}
    void upload(const HostState& state, cudaStream_t stream) {
        comp.upload(state.comp, stream); index.upload(state.index, stream); pending.upload(state.pending, stream);
    }
    HostState download(cudaStream_t stream) const {
        HostState state{std::vector<uint16_t>(comp.count), std::vector<uint16_t>(index.count),
                        std::vector<float>(pending.count)};
        comp.download(state.comp, stream); index.download(state.index, stream); pending.download(state.pending, stream);
        ck(cudaStreamSynchronize(stream));
        return state;
    }
};

template<class T> void exact(const std::vector<T>& actual, const std::vector<T>& expected, const char* what) {
    if (actual.size() == expected.size() &&
        std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)) == 0) return;
    for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "%s differs at element %zu\n", what, i);
            break;
        }
    }
    throw std::runtime_error(what);
}

void cache_guards(const std::vector<uint16_t>& values) {
    for (int i = 0; i < Guard; ++i)
        if (values[size_t(i)] != CacheGuard || values[values.size() - 1 - size_t(i)] != CacheGuard)
            throw std::runtime_error("cache guard overwritten");
}

struct Case { int position, rows, ratio, ring; };

void run(const Case& test, unsigned seed, cudaStream_t stream) {
    // Two additional tokens test that both paths can continue from the state
    // left by the batch, whether its final pair is complete or still pending.
    const int input_rows = test.rows + 2;
    const int cache_rows = (test.position + input_rows) / test.ratio + 2;
    std::mt19937 random(seed);
    const auto sample = [&] { return float(int(random() % 8193) - 4096) / 1024.0f; };
    std::vector<float> v(size_t(input_rows) * D), g(v.size()), norm(D), index_norm(I);
    std::vector<uint16_t> weights(size_t(I) * D);
    for (auto& value : v) value = sample();
    for (auto& value : g) value = sample();
    for (int i = 0; i < D; ++i) norm[size_t(i)] = .75f + float(i % 19) / 32.0f;
    for (int i = 0; i < I; ++i) index_norm[size_t(i)] = .5f + float(i % 13) / 16.0f;
    for (auto& value : weights) {
        const float weight = sample() / 16.0f;
        uint32_t bits;
        std::memcpy(&bits, &weight, sizeof(bits));
        value = uint16_t(bits >> 16); // finite, nontrivial BF16 index projection
    }
    HostState initial{std::vector<uint16_t>(size_t(cache_rows) * D + 2 * Guard, CacheGuard),
                      std::vector<uint16_t>(size_t(cache_rows) * I + 2 * Guard, CacheGuard),
                      std::vector<float>(size_t(test.ring) * 2 * D + 2 * Guard)};
    for (auto& value : initial.pending) value = sample();
    Device<float> dv(v.size()), dg(g.size()), dn(norm.size()), din(index_norm.size());
    Device<uint16_t> dw(weights.size());
    dv.upload(v, stream); dg.upload(g, stream); dn.upload(norm, stream); din.upload(index_norm, stream); dw.upload(weights, stream);
    State batch(initial), oracle(initial);
    batch.upload(initial, stream); oracle.upload(initial, stream);
    const auto arguments = [&](State& state) {
        d41::PublishArgs a;
        a.v = dv.p;
        // Ratio one never consumes gates or pending storage, including pointer
        // arithmetic on them. Pass null to exercise that contract explicitly.
        a.g = test.ratio == 2 ? dg.p : nullptr;
        a.pend = test.ratio == 2 ? state.pending.p + Guard : nullptr;
        a.norm = dn.p; a.idx_k = dw.p; a.idx_k_norm = din.p;
        a.comp_cache = state.comp.p + Guard; a.idx_cache = state.index.p + Guard;
        a.ratio = test.ratio; a.p = test.position; a.D = D; a.idx_dim = I; a.n_rot = 64;
        a.rope = mantic::kernels::dsv4::make_rope(64, 10000.0f, .125f, 1.0f, 4096, 32.0f, 1.0f);
        a.eps = 1e-6f;
        return a;
    };
    const auto token = [&](State& state, int row) {
        auto a = arguments(state);
        a.p += row;
        a.v += size_t(row) * D;
        if (test.ratio == 2) {
            a.g += size_t(row) * D;
            a.pend += size_t((a.p / 2) % test.ring) * 2 * D;
        }
        d41::publish(a, stream);
    };
    auto expected_pending = initial.pending;
    const auto expect_park = [&](int row) {
        const int position = test.position + row;
        if (test.ratio != 2 || (position & 1)) return;
        const size_t offset = Guard + size_t((position / 2) % test.ring) * 2 * D;
        std::copy_n(v.data() + size_t(row) * D, D, expected_pending.data() + offset);
        std::copy_n(g.data() + size_t(row) * D, D, expected_pending.data() + offset + D);
    };
    const auto compare = [&](int last_row) {
        const auto actual = batch.download(stream);
        const auto reference = oracle.download(stream);
        exact(actual.comp, reference.comp, "compressed cache");
        exact(actual.index, reference.index, "index cache");
        cache_guards(actual.comp); cache_guards(actual.index);
        cache_guards(reference.comp); cache_guards(reference.index);
        // Batch publication deliberately leaves completed pairs' inactive ring
        // slots alone. Check the entire documented write footprint, including
        // seeded untouched slots and guards, rather than adding token-history
        // writes to the production batch API just to match the oracle.
        exact(actual.pending, expected_pending, "pending batch footprint");
        const int position = test.position + last_row;
        if (last_row >= 0 && test.ratio == 2 && (position & 1) == 0) {
            const size_t offset = Guard + size_t((position / 2) % test.ring) * 2 * D;
            if (std::memcmp(actual.pending.data() + offset, reference.pending.data() + offset, 2 * D * sizeof(float)))
                throw std::runtime_error("live pending pair differs from sequential oracle");
        }
    };
    d41::publish_batch(arguments(batch), test.position, test.rows, test.ring, stream);
    for (int row = 0; row < test.rows; ++row) token(oracle, row);
    if (test.rows > 0) expect_park(test.rows - 1);
    compare(test.rows - 1);
    for (int row = test.rows; row < input_rows; ++row) {
        token(batch, row); token(oracle, row); expect_park(row);
        compare(row);
    }
    ck(cudaGetLastError());
}
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP DS4.1 publish: no CUDA device");
        return 77;
    }
    cudaStream_t nondefault = nullptr;
    try {
        ck(cudaStreamCreateWithFlags(&nondefault, cudaStreamNonBlocking));
        const Case cases[] = {
            {0,0,1,8}, {17207,0,2,8}, {0,1,1,8}, {17207,1,1,8},
            {0,1,2,8}, {1,1,2,8}, {17207,1,2,8}, {17207,2,2,8},
            {1,16,2,8}, {17207,16,2,8}, {17207,1024,2,8}, {17207,2048,2,8},
            {17208,2048,2,8}, {17207,17,2,8}, {17208,17,2,8}, {11,16,2,1},
            {17207,16,1,8}, {17207,1024,1,8}, {17207,2048,1,8}
        };
        int passed = 0;
        for (auto stream : {cudaStream_t(nullptr), nondefault}) {
            for (unsigned seed : {1017u, 2099u}) {
                for (const auto& test : cases) {
                    try { run(test, seed, stream); }
                    catch (...) {
                        std::fprintf(stderr, "publish case failed: p0=%d T=%d ratio=%d ring=%d seed=%u nondefault=%d\n",
                                     test.position, test.rows, test.ratio, test.ring, seed, stream != nullptr);
                        throw;
                    }
                    ++passed;
                }
            }
        }
        ck(cudaStreamDestroy(nondefault)); nondefault = nullptr;
        std::printf("PASS DS4.1 publish: %d cases, exact full caches, pending footprint/live pair and continuation; both streams\n", passed);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        if (nondefault) cudaStreamDestroy(nondefault);
        return 1;
    }
}
