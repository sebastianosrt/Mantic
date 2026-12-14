// C ABI parity for the prompt expert lane against its established one-token kernels.
// Build: c++ -std=c++20 -O2 -Iinclude -Ithird_party/ggml tests/hip/igpu_rows_parity.cpp -ldl -o igpu_rows_parity
// Run both MANTIC_IGPU_FUSED=0 and =1 against ./libmantic_igpu.so.
// No service management: arrange exclusive GPU access before running.
#include "mantic/igpu_lane.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
struct Api {
    void* lib;
    mantic_igpu_open_fn open;
    mantic_igpu_register_fn reg;
    mantic_igpu_unregister_fn unreg;
    mantic_igpu_experts_fn one;
    mantic_igpu_rows_fn rows;
    mantic_igpu_close_fn close;
    template<class T> T symbol(const char* name) {
        void* p = dlsym(lib, name);
        if (!p) throw std::runtime_error(name);
        return reinterpret_cast<T>(p);
    }
    explicit Api(const char* path) : lib(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!lib) throw std::runtime_error(dlerror());
        open = symbol<mantic_igpu_open_fn>("mantic_igpu_open");
        reg = symbol<mantic_igpu_register_fn>("mantic_igpu_register");
        unreg = symbol<mantic_igpu_unregister_fn>("mantic_igpu_unregister");
        one = symbol<mantic_igpu_experts_fn>("mantic_igpu_experts");
        rows = symbol<mantic_igpu_rows_fn>("mantic_igpu_rows");
        close = symbol<mantic_igpu_close_fn>("mantic_igpu_close");
        char err[512] = {};
        if (open(5120, 2304, err, sizeof err)) throw std::runtime_error(err);
    }
    ~Api() { close(); dlclose(lib); }
};
struct Host {
    Api& api;
    void* p = nullptr;
    size_t bytes;
    Host(Api& a, size_t n) : api(a), bytes((n + 4095) / 4096 * 4096) {
        if (posix_memalign(&p, 4096, bytes)) throw std::bad_alloc();
        std::memset(p, 0, bytes);
        char err[512] = {};
        if (api.reg(p, bytes, err, sizeof err)) { std::free(p); p = nullptr; throw std::runtime_error(err); }
    }
    ~Host() { if (p) { api.unreg(p); std::free(p); } }
    Host(const Host&) = delete;
    template<class T> T* as() { return static_cast<T*>(p); }
};
size_t block_bytes(int t) {
    switch (t) {
        case 16: return sizeof(block_iq2_xxs);
        case 17: return sizeof(block_iq2_xs);
        case 18: return sizeof(block_iq3_xxs);
        case 20: return sizeof(block_iq4_nl);
        case 21: return sizeof(block_iq3_s);
        case 22: return sizeof(block_iq2_s);
        case 23: return sizeof(block_iq4_xs);
        case 29: return sizeof(block_iq1_m);
        default: throw std::runtime_error("unsupported fixture type");
    }
}
size_t row_bytes(int type, int cols) { return (cols / (type == 20 ? 32 : 256)) * block_bytes(type); }
void weights(uint8_t* p, size_t bytes, int type, std::mt19937& rng) {
    const size_t bs = block_bytes(type);
    for (size_t at = 0; at < bytes; at += bs) {
        uint8_t* b = p + at;
        for (size_t j = 0; j < bs; ++j) b[j] = uint8_t(rng());
        const float scale = float(1 + rng() % 128) / 65536.f * ((rng() & 1) ? 1.f : -1.f);
        const uint16_t d = std::bit_cast<uint16_t>((_Float16) scale);
        if (type == 29) {
            uint16_t sc[4];
            std::memcpy(sc, b + bs - 8, 8);
            for (int j = 0; j < 4; ++j) sc[j] = uint16_t((sc[j] & 0x0FFF) | (((d >> (4 * j)) & 15) << 12));
            std::memcpy(b + bs - 8, sc, 8);
        } else std::memcpy(b, &d, 2);
    }
}
bool run(Api& api, int gu, int dn, int emb, int ff, bool alias, int large_rows, bool tight = false) {
    constexpr int NE = 3, NT = 11, LO = 2;
    const std::array<int, NE> nr = {0, 1, large_rows};
    const std::array<int, NE> r0 = {LO, LO, LO + 1};
    const int hi = LO + 1 + large_rows, ld = alias || tight ? emb : emb + 16, nt = alias ? hi : NT;
    const size_t gu_bytes = size_t(ff) * row_bytes(gu, emb);
    const size_t dn_bytes = size_t(emb) * row_bytes(dn, ff), stride = 2 * gu_bytes + dn_bytes;
    Host blob(api, NE * stride), x(api, size_t(nt) * emb * sizeof(float));
    Host out(api, size_t(hi + 1) * ld * sizeof(float)), map(api, size_t(hi) * sizeof(int));
    std::mt19937 rng(1017 + gu * 31 + dn);
    std::array<const void*, NE> ptrs;
    for (int e = 0; e < NE; ++e) {
        uint8_t* b = blob.as<uint8_t>() + e * stride;
        ptrs[e] = b;
        weights(b, 2 * gu_bytes, gu, rng);
        weights(b + 2 * gu_bytes, dn_bytes, dn, rng);
    }
    constexpr float sentinel = 123456.f;
    std::fill_n(out.as<float>(), size_t(hi + 1) * ld, sentinel);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < size_t(nt) * emb; ++i) x.as<float>()[i] = dist(rng);
    for (int r = 0; r < hi; ++r) map.as<int>()[r] = alias ? r : (r * 7 + 3) % nt;
    if (alias) std::memcpy(out.p, x.p, size_t(nt) * emb * sizeof(float));
    const float* input = alias ? out.as<float>() : x.as<float>();
    std::vector<float> saved(input, input + size_t(nt) * emb);
    std::vector<float> before(out.as<float>(), out.as<float>() + size_t(hi + 1) * ld);
    if (api.rows(gu, dn, emb, ff, 2 * gu_bytes, 10.f, NE, ptrs.data(), r0.data(), nr.data(), map.as<int>(),
                 input, nt, LO, hi, out.as<float>(), ld) != 0) {
        std::fprintf(stderr, "rows refused pair %d/%d shape %d/%d\n", gu, dn, emb, ff); return false;
    }
    double err2 = 0, ref2 = 0, max_abs = 0, worst_row = 0;
    std::vector<float> ref(emb);
    for (int e = 0; e < NE; ++e) for (int r = r0[e]; r < r0[e] + nr[e]; ++r) {
        const float w = 1.f;
        const void* b = ptrs[e];
        if (api.one(gu, dn, emb, ff, 2 * gu_bytes, 10.f, 1, &b, &w,
                    saved.data() + size_t(map.as<int>()[r]) * emb, ref.data()) != 0)
            throw std::runtime_error("one-token reference failed");
        double row_err2 = 0, row_ref2 = 0;
        for (int c = 0; c < emb; ++c) {
            const double a = out.as<float>()[size_t(r) * ld + c], bval = ref[c], d = a - bval;
            if (!std::isfinite(a) || !std::isfinite(bval)) return false;
            err2 += d * d; ref2 += bval * bval; max_abs = std::max(max_abs, std::abs(d));
            row_err2 += d * d; row_ref2 += bval * bval;
        }
        worst_row = std::max(worst_row, std::sqrt(row_err2 / std::max(row_ref2, 1e-30)));
    }
    for (int r = 0; r <= hi; ++r) for (int c = 0; c < ld; ++c)
        if (r < LO || r >= hi || c >= emb)
            if (out.as<float>()[size_t(r) * ld + c] != before[size_t(r) * ld + c])
                throw std::runtime_error("output guard overwritten");
    if (!alias && std::memcmp(x.p, saved.data(), saved.size() * sizeof(float)))
        throw std::runtime_error("input overwritten");
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
    std::printf("pair %d/%d shape %d/%d rows %d alias %d tight %d: rel %.6g worst-row %.6g max %.6g\n", gu, dn, emb, ff,
                hi - LO, alias, tight, rel, worst_row, max_abs);
    // The native WMMA path retains FP32 activation scales; the reference stores
    // those scales as FP16 in Q8_1. Swiglu then magnifies this rounding slightly.
    const char* fused = std::getenv("MANTIC_IGPU_FUSED");
    const double tolerance = fused && std::atoi(fused) != 0 && ld == emb ? 5e-3 : 1e-3;
    return rel <= tolerance && worst_row <= 2 * tolerance;
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s libmantic_igpu.so\n", argv[0]); return 2; }
    setenv("MANTIC_IGPU_TIMEOUT_MS", "0", 1);
    if (!std::getenv("MANTIC_IGPU_FUSED")) setenv("MANTIC_IGPU_FUSED", "0", 1);
    try {
        Api api(argv[1]);
        bool ok = true;
        constexpr std::array<std::array<int, 2>, 8> pairs = {{{29,29},{29,16},{16,29},{17,29},{16,16},{16,17},{17,16},{17,17}}};
        for (const auto& shape : {std::array<int,2>{4096,2048}, std::array<int,2>{5120,2304}})
            for (auto pair : pairs) {
                ok = run(api, pair[0], pair[1], shape[0], shape[1], false, 9) && ok;
                ok = run(api, pair[0], pair[1], shape[0], shape[1], true, 65) && ok;
                ok = run(api, pair[0], pair[1], shape[0], shape[1], false, 13, true) && ok;
            }
        // Cover the original DS4 geometry and every pre-existing fused format.
        constexpr std::array<std::array<int, 2>, 5> legacy = {{{17,18},{16,20},{22,22},{21,18},{23,20}}};
        if (std::atoi(std::getenv("MANTIC_IGPU_FUSED")) != 0)
            for (auto pair : legacy)
                ok = run(api, pair[0], pair[1], 4096, 2048, false, 13, true) && ok;
        // Exercise both sides of the wave boundary for per-16 and per-32 scales.
        if (std::atoi(std::getenv("MANTIC_IGPU_FUSED")) != 0)
            for (int type : {16, 17, 29})
                for (int rows : {31, 32, 33, 63})
                    ok = run(api, type, type, 5120, 2304, false, rows, true) && ok;
        return ok ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
