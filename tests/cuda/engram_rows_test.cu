// The prompt path's Engram row decoders (IQ4_NL, Q5_K, Q6_K) against ggml's own: exact native row -> GGML FP32 -> FP16
// parity, including dedup maps and image rows.
#include "../../src/core/engram_rows.cuh"
#include "ggml.h"
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
struct Device {
    void* p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, n)); }
    ~Device() { if (p) (void) cudaFree(p); }
    template<class T> T* as() { return static_cast<T*>(p); }
};
// zero and the smallest and largest halves of either sign, powers of two, and values with a full mantissa
constexpr std::array<uint16_t, 14> scales = {0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x8400, 0x3c00, 0xbc00,
                                              0x3555, 0xb555, 0x7bff, 0xfbff, 0x03ff, 0x2aab};

// U compact rows of `type` with every scale above: random codes (all 64 of Q6_K's, all 16 of IQ4_NL's come up), and
// for Q6_K the group scales' ends as well (-128, 0, 127).
std::vector<uint8_t> table(ggml_type type, int U, int RB, unsigned seed) {
    std::vector<uint8_t> raw((size_t) U * RB);
    std::mt19937 rng(seed);
    for (auto& v : raw) v = (uint8_t) rng();
    for (int r = 0; r < U; ++r) {
        uint8_t* row = raw.data() + (size_t) r * RB;
        if (type == GGML_TYPE_IQ4_NL) {
            for (int b = 0; b < 8; ++b) {   // 8 blocks of 32: a half scale, then 16 bytes of codes
                const uint16_t d = scales[(size_t) (r * 8 + b) % scales.size()];
                std::memcpy(row + b * 18, &d, 2);
            }
        } else if (type == GGML_TYPE_Q5_K) {
            const uint16_t d = scales[(size_t) r % scales.size()];
            const uint16_t dmin = scales[(size_t) (r + 3) % scales.size()];
            std::memcpy(row, &d, 2);
            std::memcpy(row + 2, &dmin, 2);
        } else {                            // one block of 256: ql[128] qh[64] scales[16] d
            const uint16_t d = scales[(size_t) r % scales.size()];
            std::memcpy(row + 208, &d, 2);
            if (r % 5 == 0) row[192 + r % 16] = (uint8_t) (int8_t) -128;
            if (r % 5 == 1) row[192 + r % 16] = 0;
            if (r % 5 == 2) row[192 + r % 16] = 127;
        }
    }
    return raw;
}

void parity(ggml_type type) {
    constexpr int U = 97, GUARD = 32;
    const int RB = mantic::core::engram_detail::engram_row_bytes((int) type);
    const std::string name = ggml_type_name(type);
    if (RB <= 0 || (size_t) RB != ggml_row_size(type, 256)) throw std::runtime_error(name + ": row bytes differ from ggml's");
    const std::vector<uint8_t> raw = table(type, U, RB, 1017u + (unsigned) type);
    std::vector<uint16_t> ref((size_t) U * 256);
    std::array<float, 256> decoded;
    int distinct = 0;
    for (int r = 0; r < U; ++r) {
        ggml_get_type_traits(type)->to_float(raw.data() + (size_t) r * RB, decoded.data(), 256);
        for (int c = 0; c < 256; ++c) ref[(size_t) r * 256 + c] = __half_as_ushort(__float2half_rn(decoded[c]));
        distinct += ref[(size_t) r * 256] != ref[(size_t) r * 256 + 255];
    }
    if (distinct < U / 2) throw std::runtime_error(name + ": the reference rows are degenerate");
    Device rd(raw.size()); ck(cudaMemcpy(rd.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    for (int rows : {1, 13, 255, 256, 257, 6144}) {
        std::vector<int> map((size_t) rows);
        for (int r = 0; r < rows; ++r) map[(size_t) r] = r % 11 == 0 ? -1 : (r * 37 + 9) % U;
        std::vector<uint16_t> out((size_t) rows * 256 + 2 * GUARD, 0x5a5a);
        Device md(map.size() * sizeof(int)), od(out.size() * sizeof(uint16_t));
        ck(cudaMemcpy(md.p, map.data(), map.size() * sizeof(int), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(od.p, out.data(), out.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        ck(mantic::core::engram_detail::engram_rows_f16((int) type, rd.as<uint8_t>(), md.as<int>(), rows,
                                                        od.as<uint16_t>() + GUARD, nullptr));
        ck(cudaMemcpy(out.data(), od.p, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (int c = 0; c < GUARD; ++c)
            if (out[(size_t) c] != 0x5a5a || out[out.size() - 1 - (size_t) c] != 0x5a5a)
                throw std::runtime_error(name + ": guard overwritten");
        for (int r = 0; r < rows; ++r) for (int c = 0; c < 256; ++c) {
            const uint16_t want = map[(size_t) r] < 0 ? 0 : ref[(size_t) map[(size_t) r] * 256 + c];
            const uint16_t got = out[GUARD + (size_t) r * 256 + c];
            if (got != want) {
                std::fprintf(stderr, "%s mismatch row %d col %d: got %04x want %04x\n", name.c_str(), r, c, got, want);
                throw std::runtime_error(name + ": the GPU rows differ from ggml's");
            }
        }
        std::printf("%s rows %d: exact GGML FP32-to-FP16 parity, guards intact\n", name.c_str(), rows);
    }
}
}
int main() {
    try {
        using namespace mantic::core::engram_detail;
        static_assert(engram_row_bytes(kRowsIq4nl) == 144 && engram_row_bytes(kRowsQ6k) == 210);
        static_assert(engram_row_bytes(8) == 0 && engram_row_bytes(10) == 0 && engram_row_bytes(-1) == 0);   // Q8_0, Q2_K
        static_assert(kRowsIq4nl == (int) GGML_TYPE_IQ4_NL && kRowsQ6k == (int) GGML_TYPE_Q6_K);
        parity(GGML_TYPE_IQ4_NL);
        static_assert(kRowsQ5k == (int) GGML_TYPE_Q5_K && engram_row_bytes(kRowsQ5k) == 176);
        parity(GGML_TYPE_Q5_K);
        parity(GGML_TYPE_Q6_K);
        // a format without a decoder is an error, never rows of something else
        Device raw(4096), map(sizeof(int)), out(256 * sizeof(uint16_t));
        if (engram_rows_f16((int) GGML_TYPE_Q8_0, raw.as<uint8_t>(), map.as<int>(), 1, out.as<uint16_t>(), nullptr) !=
            cudaErrorInvalidValue) throw std::runtime_error("a row format without a decoder was accepted");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
