// tests/ds41_hc3_test.cu - hc3 against hc2 at DeepSeek V4.1's width (5120: 40 blocks) on CUDA.
// MANTIC_HC3_V41=1 lets the token path's mHC read run hc3, which loads its weights before it computes the
// residual and reduces the partial sums by whole warps.  The arithmetic is hc2's and the order of the sums is not:
// the residual it writes must match bit for bit, everything derived from a reduced sum to rounding.
//   ds41_hc3_test           the comparison
//   ds41_hc3_test --bench   microseconds a launch of each kernel
#include "kernels/cuda/fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gf = mantic::kernels::fast;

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
    explicit Buffer(size_t count) : n(std::max<size_t>(1, count)) {
        ck(cudaMalloc(&p, n * sizeof(T)));
        ck(cudaMemset(p, 0, n * sizeof(T)));
    }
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
std::mt19937 rng(5120);
std::vector<float> floats(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> x(n);
    for (auto& v : x) v = d(rng);
    return x;
}
// BF16 words (the high half of the float's bits) of values small enough that a sum of 20,480 products stays of
// order one: the gates' sigmoids and the softmax then run on their slopes, where a different rounding shows
std::vector<uint16_t> bf16(size_t n) {
    std::vector<uint16_t> x(n);
    const auto f = floats(n, -0.02f, 0.02f);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[i], 4);
        x[i] = (uint16_t) (u >> 16);
    }
    return x;
}
float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, exp = (h >> 10) & 31u, man = h & 1023u;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            int e = -1;
            uint32_t m = man;
            do { ++e; m <<= 1; } while ((m & 1024u) == 0);
            u = sign | (uint32_t) (112 - e) << 23 | (m & 1023u) << 13;
        }
    } else if (exp == 31) u = sign | 0x7f800000u | man << 13;
    else u = sign | (exp + 112) << 23 | man << 13;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr int E = 5120, HC = 4, MIX = 24, kQ8 = 36;
constexpr size_t kPart = (size_t) (4 * E / 512) * 36 + 64;

// One mHC read's buffers (the token path's: R holds the old residual then the new one).
struct Set {
    Buffer<float> block_out, R, post, comb, pre, x, part;
    Buffer<uint8_t> xq;
    Buffer<unsigned int> counter;
    Set() : block_out(E), R((size_t) 2 * HC * E), post(8), comb(16), pre(8), x(E), part(kPart), xq((size_t) (E / 32) * kQ8),
            counter(16) {}
};
struct Weights {
    Buffer<uint16_t> w_fn;
    Buffer<float> w_scale, w_base, norm_w;
    Weights() : w_fn((size_t) MIX * HC * E), w_scale(3), w_base(MIX), norm_w(E) {
        w_fn.put(bf16((size_t) MIX * HC * E));
        w_scale.put(floats(3, 0.5f, 1.5f));
        w_base.put(floats(MIX));
        norm_w.put(floats(E, 0.5f, 1.5f));
    }
};
gf::HcArgs args(Set& set, const Weights& w, bool write, bool lagged, int gram) {
    gf::HcArgs h;
    h.block_out = write ? set.block_out.p : nullptr;
    h.R_old = set.R.p;
    h.R_new = set.R.p + (size_t) HC * E;
    h.post_in = set.post.p;
    h.comb_in = set.comb.p;
    h.pre = set.pre.p;
    h.pre_use = lagged ? set.pre.p + 4 : nullptr;
    h.post = set.post.p;
    h.comb = set.comb.p;
    h.w_fn = w.w_fn.p;
    h.w_scale = w.w_scale.p;
    h.w_base = w.w_base.p;
    h.norm_w = w.norm_w.p;
    h.norm_eps = 1e-20f;
    h.hc_eps = 1e-6f;
    h.iters = 20;
    h.n_embd = E;
    h.x = set.x.p;
    h.xq = set.xq.p;
    h.part = set.part.p;
    h.counter = set.counter.p;
    h.gram = gram;
    return h;
}
// the largest |a - b| over the largest |a| (0 when both are zero)
double relative(const std::vector<float>& a, const std::vector<float>& b, size_t lo, size_t hi) {
    double worst = 0.0, scale = 0.0;
    for (size_t i = lo; i < hi; ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "a value is not finite");
        worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
        scale = std::max(scale, std::fabs((double) a[i]));
    }
    return scale > 0.0 ? worst / scale : worst;
}
double worst_seen = 0.0;

void compare(bool write, bool lagged, int gram) {
    const std::string where = std::string(write ? "write" : "read only") + (lagged ? ", lagged pre" : ", own pre") +
                              (gram ? ", gram" : "");
    Weights w;
    Set a, b;
    const auto block_out = floats(E), R = floats((size_t) 2 * HC * E);
    const auto post = floats(8, 0.0f, 2.0f), comb = floats(16, 0.0f, 1.0f), pre = floats(8, 0.0f, 1.0f);
    for (Set* set : {&a, &b}) {
        set->block_out.put(block_out);
        set->R.put(R);
        set->post.put(post);
        set->comb.put(comb);
        set->pre.put(pre);
    }
    require(gf::hc_as(args(a, w, write, lagged, 0), 2, nullptr), "hc2 does not serve this device");
    require(gf::hc_as(args(b, w, write, lagged, gram), 3, nullptr), "hc3 does not serve this device");
    ck(cudaDeviceSynchronize());
    const auto Ra = a.R.get(), Rb = b.R.get();
    // the residual is one expression a value, computed before any reduction: the same bits
    require(std::memcmp(Ra.data(), Rb.data(), Ra.size() * sizeof(float)) == 0, "the residual differs: " + where);
    // the barrier counter only grows: every block adds one at a barrier, so a finished launch leaves a whole number
    // of grids on it (hc2 two barriers, hc3 two, or one when the Gram partials replace the second)
    const auto ca = a.counter.get(), cb = b.counter.get();
    unsigned long long na = 0, nb = 0;
    std::memcpy(&na, ca.data(), sizeof na);
    std::memcpy(&nb, cb.data(), sizeof nb);
    const unsigned long long grid = E / 128;
    require(na == 2 * grid, "hc2 left its barrier counter at " + std::to_string(na) + ": " + where);
    require(nb == (gram ? 1 : 2) * grid, "hc3 left its barrier counter at " + std::to_string(nb) + ": " + where);
    // the mixing weights and the read: sums of 20,480 products in another order (measured: up to 4e-7)
    const double tol = 1e-5;
    const auto pa = a.pre.get(), pb = b.pre.get(), qa = a.post.get(), qb = b.post.get(), ma = a.comb.get(), mb = b.comb.get();
    const auto xa = a.x.get(), xb = b.x.get();
    const double e_pre = relative(pa, pb, 0, 4), e_post = relative(qa, qb, 0, 4), e_comb = relative(ma, mb, 0, 16);
    const double e_x = relative(xa, xb, 0, E);
    require(e_pre <= tol && e_post <= tol && e_comb <= tol, "the mixing weights differ beyond rounding: " + where);
    require(e_x <= tol, "the read differs beyond rounding: " + where);
    if (lagged) require(std::memcmp(pa.data() + 4, pb.data() + 4, 4 * sizeof(float)) == 0, "the lagged pre was written: " + where);
    worst_seen = std::max({worst_seen, e_pre, e_post, e_comb, e_x});
    // hc3's q8_1 of its own read: every value within one step of the float it stands for
    const auto q = b.xq.get();
    for (int blk = 0; blk < E / 32; ++blk) {
        uint16_t dh;
        std::memcpy(&dh, q.data() + (size_t) blk * kQ8, 2);
        const float d = half_to_float(dh);
        require(std::isfinite(d) && d >= 0.0f, "a q8_1 scale is invalid: " + where);
        for (int j = 0; j < 32; ++j) {
            const float v = d * (float) (int8_t) q[(size_t) blk * kQ8 + 4 + j];
            require(std::fabs(v - xb[(size_t) blk * 32 + j]) <= d * 1.01f + 1e-12f, "q8_1 is not the read's: " + where);
        }
    }
    std::printf("hc3 %-34s pre %.1e post %.1e comb %.1e x %.1e\n", where.c_str(), e_pre, e_post, e_comb, e_x);
}

void bench() {
    Weights w;
    Set set;
    set.block_out.put(floats(E));
    set.R.put(floats((size_t) 2 * HC * E));
    set.post.put(floats(8, 0.0f, 2.0f));
    set.comb.put(floats(16, 0.0f, 1.0f));
    set.pre.put(floats(8, 0.0f, 1.0f));
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    const int n = 4000;
    const int cases[3][2] = {{2, 0}, {3, 0}, {3, 1}};   // {kernel, gram}
    for (const auto& c : cases) {
        const gf::HcArgs h = args(set, w, true, true, c[1]);
        for (int i = 0; i < 200; ++i) require(gf::hc_as(h, c[0], s), "the kernel does not serve this device");
        ck(cudaStreamSynchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) gf::hc_as(h, c[0], s);
        ck(cudaStreamSynchronize(s));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("hc%d%s: %.2f us a launch (back to back, write + lagged pre)\n", c[0], c[1] ? " gram" : "", us);
    }
    cudaStreamDestroy(s);
}
}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
            bench();
            return 0;
        }
        for (bool write : {false, true})
            for (bool lagged : {false, true})
                for (int gram : {0, 1}) compare(write, lagged, gram);
        std::printf("PASS: hc3 matches hc2 at n_embd %d to rounding (worst relative difference %.1e)\n", E, worst_seen);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
