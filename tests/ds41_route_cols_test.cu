// tests/ds41_route_cols_test.cu - gf::moe_route_cols (a verify window's routes in one launch, a block a column)
// against gf::moe_route a column, from identical routing state.  Everything a route leaves must match bit for bit:
// the columns' plans, the tier table / spares / route counts, the request counter, and every request in the ring
// (ids, weights, masks, promotions, x, xq, win_more).  The cases lean on what one column leaves for the next - an
// expert a column promotes is resident for the columns after it, the counts a column bumps order the next one's host
// set, the counts' aging falls between two columns, an invalid route fails the routes after it.
#include "kernels/cuda/fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
// pinned, host-mapped (the request ring, the error flag): the host's view h, the device's d
template<class T> struct Mapped {
    T* h = nullptr;
    T* d = nullptr;
    size_t n = 0;
    explicit Mapped(size_t count) : n(count) {
        ck(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocMapped));
        ck(cudaHostGetDevicePointer((void**) &d, (void*) h, 0));
        std::memset((void*) h, 0, n * sizeof(T));
    }
    ~Mapped() { cudaFreeHost((void*) h); }
    Mapped(const Mapped&) = delete;
    Mapped& operator=(const Mapped&) = delete;
};

constexpr int NE = 5120, NX = 384, K = 6, L = 4, kQ8 = 36;
constexpr int NKEY = L * NX;
constexpr size_t kXq = (size_t) (NE / 32) * kQ8;
constexpr size_t kColBlk = 4 * 64 + 3 * 64;   // a column's plan block, as verify_alloc lays it out (8 route slots)
constexpr int MAXC = gf::kMaxWinCols;

// one device's routing state: what the routes of a window share, and each column's own plan block
struct State {
    Buffer<unsigned long long> tab;       // tab, rtab, spares
    Buffer<unsigned int> dcnt, seq, turn;
    Buffer<int> err_d, pf_n;
    Buffer<unsigned long long> pf, scratch;
    Buffer<uint8_t> colblk;
    Mapped<gf::MoeRequest> ring;
    Mapped<int> err_h;
    std::vector<gf::MoeDev> md;
    State()
        : tab((size_t) 2 * NKEY + (size_t) L * gf::kSpares), dcnt(NKEY), seq(4), turn(16), err_d(4), pf_n(4),
          pf(2 * gf::kMaxK), scratch((size_t) MAXC * gf::kMaxK), colblk((size_t) MAXC * kColBlk), ring(gf::kRingSize),
          err_h(4), md((size_t) MAXC) {
        std::vector<unsigned long long> sc((size_t) MAXC * gf::kMaxK);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = 0x500000000000ull + 0x1000ull * i;   // (never dereferenced)
        scratch.put(sc);
        for (int c = 0; c < MAXC; ++c) {
            gf::MoeDev& m = md[(size_t) c];
            uint8_t* blk = colblk.p + (size_t) c * kColBlk;
            m.tab = tab.p;
            m.n_keys = NKEY;
            m.scratch = scratch.p + (size_t) c * gf::kMaxK;
            m.plan_ptr = (unsigned long long*) blk;
            m.fetch_src = (unsigned long long*) (blk + 64);
            m.plan_w = (float*) (blk + 128);
            m.plan_id = (int*) (blk + 192);
            m.wait_seq = (unsigned int*) (blk + 256);
            m.cpu_flag = (int*) (blk + 320);
            m.cpu_seq = (unsigned int*) (blk + 384);
            m.pf_src = pf.p;
            m.pf_dst = pf.p + gf::kMaxK;
            m.pf_n = pf_n.p;
            m.seq = seq.p;
            m.ring = ring.d;
            m.dcnt = dcnt.p;
            m.route_error = err_h.d;
            m.route_error_d = err_d.p;
        }
    }
    void reset(const std::vector<unsigned long long>& tab0, const std::vector<unsigned int>& dcnt0, unsigned int seq0) {
        tab.put(tab0);
        dcnt.put(dcnt0);
        seq.put({seq0, 0u, 0u, 0u});
        ck(cudaMemset(colblk.p, 0, colblk.n));
        ck(cudaMemset(err_d.p, 0, 4 * sizeof(int)));
        ck(cudaMemset(pf_n.p, 0, 4 * sizeof(int)));
        std::memset((void*) ring.h, 0, ring.n * sizeof(gf::MoeRequest));
        std::memset((void*) err_h.h, 0, 4 * sizeof(int));
    }
};

struct Case {
    int nc = 6;
    unsigned long long cpu_plan = 0xFEDCBA9876543210ull;
    int promote_min = 0;
    int gating = 1;
    bool xq = true;
    bool bias = true;
    float noise = 0.3f;         // the columns' logits: a shared base + this much of their own (small: the same experts)
    float p_res = 0.5f;         // of the experts, in VRAM
    float p_ram = 0.85f;        // of the others, in the RAM tier (the rest: on disk only)
    unsigned int seq0 = 100;
    int bad_col = -1;           // this column's logits hold a NaN (-1: none)
    std::string name() const {
        char b[256];
        std::snprintf(b, sizeof b,
                      "columns %d plan %llx promote_min %d gating %d xq %d bias %d noise %.2f tiers "
                      "%.1f/%.2f seq0 %u bad %d",
                      nc, cpu_plan, promote_min, gating, xq ? 1 : 0, bias ? 1 : 0,
                      (double) noise, (double) p_res, (double) p_ram, seq0, bad_col);
        return b;
    }
};

struct Inputs {
    Buffer<float> logits, x, bias;
    Buffer<uint8_t> xq;
    Inputs() : logits((size_t) MAXC * NX), x((size_t) MAXC * NE), bias(NX), xq((size_t) MAXC * kXq) {}
};

struct Totals {
    uint64_t routes = 0, promo = 0, cpu = 0, miss = 0, hits_after_promo = 0, errors = 0;
};

void run_case(const Case& c, std::mt19937& rng, State& A, State& B, Inputs& in, Totals& tot) {
    const std::string where = c.name();
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), u01(0.0f, 1.0f);
    // the tiers: VRAM slots, RAM-tier blobs, the layers' spares (addresses the route only copies)
    std::vector<unsigned long long> tab0((size_t) 2 * NKEY + (size_t) L * gf::kSpares, 0ull);
    for (int key = 0; key < NKEY; ++key) {
        if (u01(rng) < c.p_res) tab0[(size_t) key] = 0x100000000000ull + 0x100ull * (unsigned) key;
        if (u01(rng) < c.p_ram) tab0[(size_t) NKEY + key] = 0x700000000000ull + 0x100ull * (unsigned) key;
    }
    for (int i = 0; i < L * gf::kSpares; ++i)
        if (u01(rng) < 0.8f) tab0[(size_t) 2 * NKEY + i] = 0x300000000000ull + 0x100ull * (unsigned) i;
    std::vector<unsigned int> dcnt0((size_t) NKEY);
    for (auto& v : dcnt0) v = (unsigned int) (rng() % 7u);
    A.reset(tab0, dcnt0, c.seq0);
    B.reset(tab0, dcnt0, c.seq0);
    std::vector<float> bias((size_t) NX);
    for (auto& v : bias) v = 0.1f * u(rng);
    in.bias.put(bias);
    for (int layer = 0; layer < L; ++layer) {
        std::vector<float> base((size_t) NX), logits((size_t) c.nc * NX), x((size_t) c.nc * NE);
        for (auto& v : base) v = 4.0f * u(rng);
        for (int col = 0; col < c.nc; ++col)
            for (int e = 0; e < NX; ++e) logits[(size_t) col * NX + e] = base[(size_t) e] + c.noise * u(rng);
        if (c.bad_col >= 0 && c.bad_col < c.nc && layer == 1)
            logits[(size_t) c.bad_col * NX + 17] = std::numeric_limits<float>::quiet_NaN();
        for (auto& v : x) v = u(rng);
        std::vector<uint8_t> xq((size_t) c.nc * kXq);
        for (auto& v : xq) v = (uint8_t) rng();
        in.logits.put(logits);
        in.x.put(x);
        in.xq.put(xq);
        const float* bs = c.bias ? in.bias.p : nullptr;
        for (int col = 0; col < c.nc; ++col)
            gf::moe_route(in.logits.p + (size_t) col * NX, bs, NX, K, 1.5f, true, layer, in.x.p + (size_t) col * NE, NE,
                          A.md[(size_t) col], nullptr, nullptr, 0.0f, 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr,
                          nullptr, 0, c.cpu_plan, c.promote_min, 0, c.gating, nullptr,
                          c.xq ? (const void*) (in.xq.p + (size_t) col * kXq) : nullptr, c.nc - 1 - col);
        require(gf::moe_route_cols(in.logits.p, bs, NX, K, 1.5f, true, layer, in.x.p, (size_t) NE, NE, B.md.data(), c.nc,
                                   B.turn.p, nullptr, c.cpu_plan, c.promote_min, c.gating,
                                   c.xq ? (const void*) in.xq.p : nullptr, kXq),
                "moe_route_cols was not served: " + where);
        ck(cudaDeviceSynchronize());
        require(gf::launch_errors() == 0, "a launch failed: " + where);
        const std::string at = where + ", layer " + std::to_string(layer);
        require(B.turn.get()[0] == 0u, "the turn word was not left at 0: " + at);
        const auto sa = A.seq.get(), sb = B.seq.get();
        require(sa[0] == sb[0] && sa[0] == c.seq0 + (unsigned) ((layer + 1) * c.nc), "the request counter differs: " + at);
        const auto ta = A.tab.get(), tb = B.tab.get();
        require(ta == tb, "the tier tables / spares differ: " + at);
        require(A.dcnt.get() == B.dcnt.get(), "the route counts differ: " + at);
        require(A.colblk.get() == B.colblk.get(), "a column's plan differs: " + at);
        require(A.err_d.get() == B.err_d.get() && A.err_h.h[0] == B.err_h.h[0], "the route error differs: " + at);
        for (int col = 0; col < c.nc; ++col) {
            const unsigned int seq = c.seq0 + (unsigned) (layer * c.nc + col + 1);
            const gf::MoeRequest& ra = A.ring.h[seq % gf::kRingSize];
            const gf::MoeRequest& rb = B.ring.h[seq % gf::kRingSize];
            const std::string rc = at + ", column " + std::to_string(col);
            require(ra.seq == seq && rb.seq == seq, "a request was not published: " + rc);
            require(std::memcmp((const void*) &ra, (const void*) &rb, sizeof(gf::MoeRequest)) == 0,
                    "a request differs: " + rc);
            ++tot.routes;
            if (ra.error != 0) {   // (an invalid route's request: its layer, error and seq alone)
                ++tot.errors;
                continue;
            }
            require(ra.win_more == c.nc - 1 - col, "win_more: " + rc);
            tot.promo += (uint64_t) __builtin_popcount(ra.promo_mask);
            tot.cpu += (uint64_t) __builtin_popcount(ra.cpu_mask);
            tot.miss += (uint64_t) __builtin_popcount(ra.miss_mask);
            // every entry is computed somewhere, with the router's weights: the six sum to w_scale (1.5 here)
            double all = 0.0;
            for (int i = 0; i < K; ++i) all += (double) ra.w[i];
            require(std::fabs(all - 1.5) < 1e-4, "the route's weights are not the router's: " + rc);
            // an expert an earlier column of this layer promoted, routed again: it must be found in its spare
            for (int e2 = 0; e2 < col; ++e2) {
                const gf::MoeRequest& rp = B.ring.h[(c.seq0 + (unsigned) (layer * c.nc + e2 + 1)) % gf::kRingSize];
                if (rp.error != 0) continue;
                for (int i = 0; i < K; ++i) {
                    if (((rp.promo_mask >> i) & 1u) == 0u) continue;
                    for (int j = 0; j < K; ++j)
                        if (rb.ids[j] == rp.ids[i]) {
                            require(((rb.promo_mask | rb.fetch_mask | rb.miss_mask | rb.cpu_mask) >> j & 1u) == 0u,
                                    "an expert an earlier column promoted was not seen resident: " + rc);
                            ++tot.hits_after_promo;
                        }
                }
            }
        }
        // the ring as a whole (nothing but the routes' own requests was written)
        require(std::memcmp((const void*) A.ring.h, (const void*) B.ring.h, A.ring.n * sizeof(gf::MoeRequest)) == 0,
                "the request ring differs: " + at);
    }
}

// the launches' wall time a window layer (informative): T launches against one
void timing(State& A, State& B, Inputs& in, std::mt19937& rng, int nc) {
    Case c;
    c.nc = nc;
    Totals t;
    run_case(c, rng, A, B, in, t);   // (a valid state and inputs for nc columns)
    const int reps = 2000;
    const auto run = [&](bool cols) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            const int layer = r % L;
            if (cols) {
                gf::moe_route_cols(in.logits.p, in.bias.p, NX, K, 1.5f, true, layer, in.x.p, (size_t) NE, NE, B.md.data(), nc,
                                   B.turn.p, nullptr, c.cpu_plan, 0, 1, in.xq.p, kXq);
            } else {
                for (int col = 0; col < nc; ++col)
                    gf::moe_route(in.logits.p + (size_t) col * NX, in.bias.p, NX, K, 1.5f, true, layer,
                                  in.x.p + (size_t) col * NE, NE, A.md[(size_t) col], nullptr, nullptr, 0.0f, 0, nullptr,
                                  nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, c.cpu_plan, 0, 0, 1, nullptr,
                                  in.xq.p + (size_t) col * kXq, nc - 1 - col);
            }
            ck(cudaDeviceSynchronize());
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    run(false);
    run(true);
    const double a = run(false), b = run(true);
    std::printf("timing, %d columns (launch + run + sync, us a window layer): a launch a column %.1f | one launch %.1f\n",
                nc, a, b);
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    try {
        State A, B;
        Inputs in;
        std::mt19937 rng(41006);
        Totals tot;
        int cases = 0;
        // (plans: every RAM-tier expert to the host - the iGPU lane's; none - every miss fetched and promoted while
        //  spares last; half of them - the coldest by the route counts)
        const unsigned long long plans[] = {0xFEDCBA9876543210ull, 0ull, 0x7766554433221100ull};
        const int promote[] = {0, 2, -1};
        for (int round = 0; round < 5; ++round)   // (five draws of every combination)
            for (unsigned long long plan : plans)
                for (int pm : promote)
                    for (int nc : {2, 3, 5, 6, 8, 16})
                        for (int rep = 0; rep < 3; ++rep) {
                            Case c;
                            c.nc = nc;
                            c.cpu_plan = plan;
                            c.promote_min = pm;
                            c.xq = rep != 1;
                            c.bias = rep != 2;
                            c.noise = rep == 0 ? 0.05f : rep == 1 ? 0.5f : 3.0f;
                            c.p_res = rep == 0 ? 0.0f : rep == 1 ? 0.3f : 0.6f;
                            c.p_ram = rep == 0 ? 0.5f : rep == 1 ? 0.9f : 0.0f;
                            c.gating = rep == 2 && nc == 5 ? 0 : rep == 1 && nc == 3 ? 2 : 1;
                            run_case(c, rng, A, B, in, tot);
                            ++cases;
                        }
        // the counts' aging (every 4096 routes) between two columns of a window, in each layer's window in turn
        for (int nc : {2, 6, 8, 16})
            for (unsigned int back = 1; back <= 40; back += 3) {
                Case c;
                c.nc = nc;
                c.cpu_plan = 0x7766554433221100ull;
                c.promote_min = 2;
                c.seq0 = 4096u * 3u - back;
                c.noise = 0.05f;
                c.p_res = 0.1f;
                run_case(c, rng, A, B, in, tot);
                ++cases;
            }
        // an invalid route in a window: it and every route after it fail, the ones before it stand
        for (int nc : {2, 6, 8})
            for (int bad = 0; bad < nc; bad += (nc > 2 ? 2 : 1)) {
                Case c;
                c.nc = nc;
                c.bad_col = bad;
                run_case(c, rng, A, B, in, tot);
                ++cases;
            }
        require(tot.errors > 0, "no invalid route was exercised");
        // the hand-over under load: nearly the same experts in every column, nothing resident, every miss promoted
        // while spares last - each column's plan rests on the tables the column before it left
        const uint64_t before = tot.hits_after_promo;
        for (int it = 0; it < 1500; ++it) {
            Case c;
            c.nc = it % 3 == 0 ? 16 : 8;
            c.cpu_plan = it % 2 == 0 ? 0ull : 0x7766554433221100ull;
            c.promote_min = 0;
            c.noise = 0.02f;
            c.p_res = 0.0f;
            c.p_ram = it % 5 == 0 ? 0.5f : 1.0f;
            c.seq0 = 100u + 977u * (unsigned) it;
            run_case(c, rng, A, B, in, tot);
            ++cases;
        }
        require(tot.hits_after_promo - before > 10000, "the hand-over cases promoted too little to test it");
        require(tot.miss > 10000, "too few disk misses were exercised");
        std::printf("moe_route_cols: %d cases, %llu routes exact (%llu promotions, %llu found resident by a later column, "
                    "%llu to the host, %llu disk misses, %llu invalid)\n",
                    cases, (unsigned long long) tot.routes, (unsigned long long) tot.promo,
                    (unsigned long long) tot.hits_after_promo, (unsigned long long) tot.cpu, (unsigned long long) tot.miss,
                    (unsigned long long) tot.errors);
        for (int nc : {3, 6, 8}) timing(A, B, in, rng, nc);
        std::puts("PASS: a window's routes in one launch match a launch a column exactly");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
