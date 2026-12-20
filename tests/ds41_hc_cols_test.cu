// tests/ds41_hc_cols_test.cu - the verify window's one-launch-per-layer forms against a launch a column:
// gf::hc_cols against gf::hc, gf::moe_cpu_wait_cols against gf::moe_cpu_wait.  Every output must match bit for bit:
// the column forms only regroup launches, they may not change a sum.
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/attention_common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
// Both V4.1 draft formats use a rank-256 Markov correction. The BF16
// checkpoint has no bias, and the previous token selects the row of w1.
void markov_case(bool bf16) {
    constexpr int rank = 256, vocab = 3, width = 32;
    Buffer<uint16_t> w1(vocab * rank), w2(vocab * rank);
    Buffer<float> logits(vocab), hidden(width), cp(width + rank), bias(1), out(vocab), conf(1);
    Buffer<int> previous(1);
    std::vector<uint16_t> left(vocab * rank), right(vocab * rank);
    const uint16_t one = bf16 ? 0x3f80 : 0x3c00;
    left[rank + 255] = one;
    right[255] = one;
    right[rank + 255] = one | 0x8000;
    w1.put(left);
    w2.put(right);
    std::vector<float> projection(width + rank);
    projection.back() = 1;
    cp.put(projection);
    previous.put({1});
    logits.put({1, 2, 3});
    bias.put({-1});
    mantic::kernels::dsv4::dspark_markov_f16(logits.p, w2.p, w1.p, vocab, previous.p, cp.p,
                                            bf16 ? nullptr : bias.p, hidden.p, width, out.p, conf.p, nullptr, bf16);
    require(out.get() == std::vector<float>({2, 1, 3}), "DSpark Markov logits");
    require(std::abs(conf.get()[0] - (bf16 ? 0.7310586f : 0.5f)) < 1e-6f, "DSpark confidence");
}

std::mt19937 rng(4141);
std::vector<float> floats(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> x(n);
    for (auto& v : x) v = d(rng);
    return x;
}
// BF16 words of values in [-1, 1): the high half of the float's bits
std::vector<uint16_t> bf16(size_t n) {
    std::vector<uint16_t> x(n);
    const auto f = floats(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[i], 4);
        x[i] = (uint16_t) (u >> 16);
    }
    return x;
}
template<class T> void same(const Buffer<T>& a, const Buffer<T>& b, const char* what, const std::string& where) {
    const auto x = a.get(), y = b.get();
    require(x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0,
            std::string(what) + " differs: " + where);
}

constexpr int E = 5120, HC = 4, MIX = 24, kQ8 = 36;

// The Maya feature projection consumes three 5120-wide captures in Q8_1.
// A single nonzero weight at each capture boundary tests the strides exactly.
void maya_projection() {
    constexpr int width = 3 * E, rows = 32, cols = 5, blocks = width / 32;
    std::vector<uint8_t> weights(rows * blocks * 34);
    for (int r = 0; r < rows; ++r) {
        const int offset = (r * blocks + (r % 3) * E / 32) * 34;
        weights[offset + 1] = 0x3c;  // F16 unit scale
        weights[offset + 2] = r + 1;
    }
    std::vector<float> input(width * cols);
    for (int c = 0; c < cols; ++c)
        for (int i = 0; i < 3; ++i) input[c * width + i * E] = 127.0f * (1 << (i + c));
    Buffer<float> x(input.size()), y(rows * cols);
    Buffer<uint8_t> w(weights.size()), q(cols * blocks * kQ8);
    x.put(input);
    w.put(weights);
    gf::quantize_q8_1(x.p, q.p, width * cols, nullptr);
    gf::MvJob job = {w.p, q.p, x.p, y.p, nullptr, 1.0f, 8, width, rows};
    require(gf::mvn(&job, 1, cols, nullptr), "Q8_0 feature projection");
    const auto got = y.get();
    for (int c = 0; c < cols; ++c)
        for (int r = 0; r < rows; ++r)
            require(got[c * rows + r] == input[c * width + (r % 3) * E] * (r + 1), "Q8_0 projection value");
}

// One mHC read's buffers for nc columns, laid out as the verify window's (a column a stride on).
struct HcSet {
    int nc;
    Buffer<float> block_out, R, post, comb, pre, x, part;
    Buffer<uint8_t> xq;
    Buffer<unsigned int> counter;
    static constexpr size_t kPart = (size_t) (4 * E / 512) * 36 + 64;
    explicit HcSet(int columns)
        : nc(columns), block_out((size_t) columns * E), R((size_t) columns * 2 * HC * E), post((size_t) columns * 8),
          comb((size_t) columns * 16), pre((size_t) columns * 8), x((size_t) columns * E), part((size_t) columns * kPart),
          xq((size_t) columns * (E / 32) * kQ8), counter((size_t) columns * 16) {}
    gf::HcColStrides strides() const {
        gf::HcColStrides cs;
        cs.block_out = E;
        cs.R = 2 * HC * E;
        cs.post = 8;
        cs.comb = 16;
        cs.pre = 8;
        cs.x = E;
        cs.xq = (size_t) (E / 32) * kQ8;
        cs.part = kPart;
        cs.counter = 16;
        return cs;
    }
};

void hc_case(int nc, bool write, bool lagged) {
    const std::string where = "columns " + std::to_string(nc) + (write ? ", write" : ", read only") +
                              (lagged ? ", lagged pre" : ", own pre");
    Buffer<uint16_t> w_fn((size_t) MIX * HC * E);
    Buffer<float> w_scale(3), w_base(MIX), norm_w(E);
    w_fn.put(bf16((size_t) MIX * HC * E));
    w_scale.put(floats(3, 0.5f, 1.5f));
    w_base.put(floats(MIX));
    norm_w.put(floats(E, 0.5f, 1.5f));
    HcSet a(nc), b(nc);
    const auto block_out = floats((size_t) nc * E), R = floats((size_t) nc * 2 * HC * E);
    const auto post = floats((size_t) nc * 8, 0.0f, 2.0f), comb = floats((size_t) nc * 16, 0.0f, 1.0f);
    const auto pre = floats((size_t) nc * 8, 0.0f, 1.0f);
    for (HcSet* set : {&a, &b}) {
        set->block_out.put(block_out);
        set->R.put(R);
        set->post.put(post);
        set->comb.put(comb);
        set->pre.put(pre);
    }
    const auto args = [&](HcSet& set, int c) {
        const gf::HcColStrides cs = set.strides();
        gf::HcArgs h;
        h.block_out = write ? set.block_out.p + (size_t) c * cs.block_out : nullptr;
        h.R_old = set.R.p + (size_t) c * cs.R;
        h.R_new = set.R.p + (size_t) c * cs.R + (size_t) HC * E;
        h.post_in = set.post.p + (size_t) c * cs.post;
        h.comb_in = set.comb.p + (size_t) c * cs.comb;
        h.pre = set.pre.p + (size_t) c * cs.pre;                         // (the window's: [0, 4) one side's pre,
        h.pre_use = lagged ? set.pre.p + (size_t) c * cs.pre + 4 : nullptr;   // [4, 8) the other's)
        h.post = h.post_in == nullptr ? nullptr : const_cast<float*>(h.post_in);
        h.comb = h.comb_in == nullptr ? nullptr : const_cast<float*>(h.comb_in);
        h.w_fn = w_fn.p;
        h.w_scale = w_scale.p;
        h.w_base = w_base.p;
        h.norm_w = norm_w.p;
        h.norm_eps = 1e-20f;
        h.hc_eps = 1e-6f;
        h.iters = 20;
        h.n_embd = E;
        h.x = set.x.p + (size_t) c * cs.x;
        h.xq = set.xq.p + (size_t) c * cs.xq;
        h.part = set.part.p + (size_t) c * cs.part;
        h.counter = set.counter.p + (size_t) c * cs.counter;
        return h;
    };
    for (int c = 0; c < nc; ++c) gf::hc(args(a, c), nullptr);
    require(gf::hc_cols(args(b, 0), b.strides(), nc, nullptr), "hc_cols was not served: " + where);
    ck(cudaDeviceSynchronize());
    require(gf::launch_errors() == 0, "a launch failed: " + where);
    same(a.x, b.x, "x", where);
    same(a.xq, b.xq, "xq", where);
    same(a.R, b.R, "R", where);
    same(a.pre, b.pre, "pre", where);
    same(a.post, b.post, "post", where);
    same(a.comb, b.comb, "comb", where);
    same(a.counter, b.counter, "barrier counter", where);
    // the reads must have done something: x is not all zero
    const auto x = b.x.get();
    require(std::any_of(x.begin(), x.end(), [](float v) { return v != 0.0f; }), "x was not written: " + where);
    std::printf("hc_cols %s exact\n", where.c_str());
}

void cpu_wait_case(int nc) {
    const std::string where = "columns " + std::to_string(nc);
    // the host's answers (host-mapped, as the engine's) and each column's seq word in device memory
    gf::CpuAnswer* ans_h = nullptr;
    ck(cudaHostAlloc((void**) &ans_h, gf::kCpuAnswers * sizeof(gf::CpuAnswer), cudaHostAllocMapped));
    void* ans_d = nullptr;
    ck(cudaHostGetDevicePointer(&ans_d, ans_h, 0));
    std::memset(ans_h, 0, gf::kCpuAnswers * sizeof(gf::CpuAnswer));
    std::vector<Buffer<unsigned int>*> seqs;
    Buffer<float> a((size_t) nc * E), b((size_t) nc * E);
    const auto out = floats((size_t) nc * E);
    a.put(out);
    b.put(out);
    gf::CpuWaitCols cols;
    for (int c = 0; c < nc; ++c) {
        // column 1 sent nothing to the host (seq 0): its row must stay as it was
        const unsigned int seq = c == 1 ? 0u : 100u + (unsigned int) c;
        seqs.push_back(new Buffer<unsigned int>(4));
        seqs.back()->put({seq, 0u, 0u, 0u});
        cols.cpu_seq[c] = seqs.back()->p;
        if (seq != 0u) {
            gf::CpuAnswer& r = ans_h[seq % gf::kCpuAnswers];
            const auto part = floats(E);
            std::copy(part.begin(), part.end(), r.part);
            r.seq = seq;
        }
    }
    for (int c = 0; c < nc; ++c) {
        gf::MoeDev d;
        d.cpu_seq = seqs[(size_t) c]->p;
        d.cpu_ans = ans_d;
        gf::moe_cpu_wait(d, E, a.p + (size_t) c * E, nullptr);
    }
    require(gf::moe_cpu_wait_cols(cols, nc, ans_d, E, b.p, (size_t) E, nullptr), "moe_cpu_wait_cols was not served: " + where);
    ck(cudaDeviceSynchronize());
    require(gf::launch_errors() == 0, "a launch failed: " + where);
    same(a, b, "the lane's answers", where);
    const auto got = b.get();
    require(std::memcmp(got.data() + E, out.data() + E, (size_t) E * sizeof(float)) == 0,
            "a column without lane experts changed: " + where);
    require(std::memcmp(got.data(), out.data(), (size_t) E * sizeof(float)) != 0, "column 0 was not added: " + where);
    for (auto* s : seqs) delete s;
    cudaFreeHost(ans_h);
    std::printf("moe_cpu_wait_cols %s exact\n", where.c_str());
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        // (5: the drafter's block; 6, 8: windows; 16: more columns than one launch holds - several launches)
        for (int nc : {2, 3, 5, 6, 8, 16})
            for (bool write : {false, true})
                for (bool lagged : {false, true}) hc_case(nc, write, lagged);
        for (int nc : {2, 5, 8}) cpu_wait_case(nc);
        maya_projection();
        for (bool bf16 : {false, true}) markov_case(bf16);
        std::puts("PASS: the window's column launches match a launch a column exactly");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
