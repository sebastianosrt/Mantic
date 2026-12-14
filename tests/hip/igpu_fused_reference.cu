// Matched-activation WMMA reference: established scalar dp4a decoders, FP32 scales.
// Compile this TU (which includes fast.cu), igpu_fused.cu and row_conversion.cu with the same HIP flags/includes as libmantic_igpu.so.
// Unlike igpu_rows_parity, this removes Q8_1's FP16 activation-scale rounding.
#include "../../src/kernels/cuda/fast.cu"
#include "../../src/igpu/fused.h"
#include "../../src/core/tile64.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gf = mantic::kernels::fast;
namespace fz = abyss::igpu_fused;
namespace {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(&p, n)); }
    ~Buffer() { if (p) (void) hipFree(p); }
    template<class T> T* as() { return static_cast<T*>(p); }
    void upload(const void* src, size_t n) { check(hipMemcpy(p, src, n, hipMemcpyHostToDevice)); }
};
template<int T> __device__ const uint32_t* table() {
    if constexpr (T == 16) return (const uint32_t*) iq2xxs_grid;
    if constexpr (T == 17) return (const uint32_t*) iq2xs_grid;
    return iq1s_grid_gpu;
}
template<int T> __device__ float exact_dot(const uint8_t* w, int chunk, const gf::XV& x) {
    if constexpr (T == 29) return gf::dw<29>(w, chunk / 8, chunk % 8, x, table<29>());
    // The row kernels truncate an integer division by eight. Preserve the
    // native weight's fractional scale here, as GGML float dequantization does.
    // Otherwise threshold crossings at H quantization mask the WMMA comparison.
    gf::Dec q;
    gf::dec_sub<T>(w, chunk / 8, 2 * (chunk % 8), table<T>(), q);
    int lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo = __dp4a(q.g[j], x.u[j], lo);
        hi = __dp4a(q.g[j + 4], x.u[j + 4], hi);
    }
    if constexpr (T == 16) return q.a * x.d * ((lo + hi) * q.ls * 0.125f);
    return q.a * x.d * ((lo * (2 * q.ls + 1) + hi * (2 * q.ls1 + 1)) * 0.125f);
}
// A warp per output; no WMMA or fused decoder is used in this reference.
template<int T>
__global__ void scalar_product(const uint8_t* w, size_t wrow, const uint8_t* a, int k,
                               const int* map, int rows, int cols, float* out) {
    const int index = blockIdx.x * 4 + threadIdx.x / 32;
    if (index >= rows * cols) return;
    const int row = index / cols, col = index % cols, lane = threadIdx.x & 31;
    const int src = map ? map[row] : row;
    const uint8_t* ar = a + (size_t) src * (k / 64) * 80;
    float sum = 0;
    for (int chunk = lane; chunk < k / 32; chunk += 32) {
        const uint8_t* b = ar + (chunk / 2) * 80;
        const int* q = (const int*) (b + (chunk & 1) * 32);
        gf::XV x;
#pragma unroll
        for (int j = 0; j < 8; ++j) x.u[j] = q[j];
        x.d = ((const float*) (b + 64))[chunk & 1];
        x.s = 0; // the covered types consume codes and d, never the Q8_1 sum
        sum += exact_dot<T>(w + (size_t) col * wrow, chunk, x);
    }
    sum = gf::warp_sum(sum);
    if (lane == 0) out[index] = sum;
}
void product(int type, const uint8_t* w, size_t wrow, const void* a, int k,
             const int* map, int rows, int cols, float* out) {
    const int grid = (rows * cols + 3) / 4;
#define LAUNCH(T) scalar_product<T><<<grid, 128>>>(w, wrow, (const uint8_t*) a, k, map, rows, cols, out)
    switch (type) { case 16: LAUNCH(16); break; case 17: LAUNCH(17); break; case 29: LAUNCH(29); break; }
#undef LAUNCH
    check(hipGetLastError());
}
__global__ void reference_swiglu(const float* gu, int rows, int ff, float limit, uint8_t* h) {
    const int index = blockIdx.x * 4 + threadIdx.x / 32;
    if (index >= rows * (ff / 32)) return;
    const int row = index / (ff / 32), chunk = index % (ff / 32), lane = threadIdx.x & 31;
    const int col = chunk * 32 + lane;
    const float gate = fminf(gu[(size_t) row * 2 * ff + col], limit);
    const float up = fminf(fmaxf(gu[(size_t) row * 2 * ff + ff + col], -limit), limit);
    const float value = gate / (1.f + __expf(-gate)) * up;
    float amax = fabsf(value);
    for (int mask = 16; mask; mask >>= 1) amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
    uint8_t* dst = h + (size_t) row * (ff / 64) * 80 + (chunk / 2) * 80;
    const int code = amax > 0 ? __float2int_rn(value * (127.f / amax)) : 0;
    dst[(chunk & 1) * 32 + lane] = (uint8_t) (int8_t) code;
    if (lane == 0) ((float*) (dst + 64))[chunk & 1] = amax / 127.f;
}
size_t block_bytes(int t) { return t == 16 ? sizeof(block_iq2_xxs) : t == 17 ? sizeof(block_iq2_xs) : sizeof(block_iq1_m); }
void fill_weights(uint8_t* p, size_t bytes, int type, std::mt19937& rng) {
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
std::vector<float> floats(Buffer& p, size_t count) {
    std::vector<float> v(count);
    check(hipMemcpy(v.data(), p.p, count * sizeof(float), hipMemcpyDeviceToHost));
    return v;
}
std::vector<float> activations(Buffer& p, int rows, int cols) {
    std::vector<uint8_t> raw(fz::act_bytes(rows, cols));
    check(hipMemcpy(raw.data(), p.p, raw.size(), hipMemcpyDeviceToHost));
    std::vector<float> v((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) {
        const uint8_t* b = raw.data() + (size_t) r * (cols / 64) * 80 + (c / 64) * 80;
        float d;
        std::memcpy(&d, b + 64 + 4 * ((c % 64) / 32), sizeof d);
        v[(size_t) r * cols + c] = (int8_t) b[c % 64] * d;
    }
    return v;
}
struct Error { double total, worst; };
Error error(const std::vector<float>& a, const std::vector<float>& b, int cols) {
    double n = 0, d = 0, worst = 0;
    for (size_t r = 0; r < a.size(); r += cols) {
        double rn = 0, rd = 0;
        for (int c = 0; c < cols; ++c) {
            const double x = a[r + c], y = b[r + c];
            if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite result");
            rn += (x - y) * (x - y); rd += y * y;
        }
        n += rn; d += rd; worst = std::max(worst, std::sqrt(rn / std::max(rd, 1e-30)));
    }
    return {std::sqrt(n / std::max(d, 1e-30)), worst};
}
bool run(int gu, int dn, int emb, int ff, int rows, bool tile64, bool bench) {
    constexpr int NT = 17;
    const size_t gb = (size_t) ff * fz::row_bytes(gu, emb), db = (size_t) emb * fz::row_bytes(dn, ff);
    std::vector<uint8_t> blob(2 * gb + db);
    std::mt19937 rng(1017 + 31 * gu + dn);
    fill_weights(blob.data(), 2 * gb, gu, rng); fill_weights(blob.data() + 2 * gb, db, dn, rng);
    std::vector<float> x((size_t) NT * emb);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float& v : x) v = dist(rng);
    std::vector<int> map(rows); for (int r = 0; r < rows; ++r) map[r] = (r * 7 + 3) % NT;
    Buffer wd(blob.size()), xd(x.size() * 4), md(rows * 4), ptr(sizeof(unsigned long long)), bd(2 * sizeof(int));
    Buffer tiles(((rows + 63) / 64) * sizeof(int2)), xa(fz::act_bytes(NT, emb));
    Buffer ha(fz::act_bytes(rows, ff)), href(fz::act_bytes(rows, ff)), gref((size_t) rows * 2 * ff * 4);
    Buffer out((size_t) rows * emb * 4), dref((size_t) rows * emb * 4), fullref((size_t) rows * emb * 4);
    wd.upload(blob.data(), blob.size()); xd.upload(x.data(), x.size() * 4); md.upload(map.data(), rows * 4);
    const unsigned long long wptr = (unsigned long long) wd.p; ptr.upload(&wptr, sizeof wptr);
    const int bounds[2] = {0, rows}; bd.upload(bounds, sizeof bounds);
    std::vector<int2> ht((rows + 63) / 64);
    const int ntiles = fz::make_tiles(bounds, 1, ht.data(), (int) ht.size()); tiles.upload(ht.data(), ht.size() * sizeof(int2));
    fz::Geometry geo{gu, dn, fz::row_bytes(gu, emb), fz::row_bytes(dn, ff), gb, 2 * gb, 10.f};
    fz::quantize(xd.as<float>(), NT, emb, xa.p, nullptr);
    if (!fz::experts(ptr.as<unsigned long long>(), 1, bd.as<int>(), tiles.as<int2>(), ntiles, geo, xa.p,
                     md.as<int>(), ha.p, out.as<float>(), nullptr)) throw std::runtime_error("fused refused");
    product(gu, wd.as<uint8_t>(), geo.gu_row, xa.p, emb, md.as<int>(), rows, 2 * ff, gref.as<float>());
    reference_swiglu<<<(rows * (ff / 32) + 3) / 4, 128>>>(gref.as<float>(), rows, ff, 10.f, href.as<uint8_t>());
    check(hipGetLastError());
    product(dn, wd.as<uint8_t>() + 2 * gb, geo.d_row, ha.p, ff, nullptr, rows, emb, dref.as<float>());
    product(dn, wd.as<uint8_t>() + 2 * gb, geo.d_row, href.p, ff, nullptr, rows, emb, fullref.as<float>());
    check(hipDeviceSynchronize());
    const auto actual = floats(out, (size_t) rows * emb);
    const auto h = error(activations(ha, rows, ff), activations(href, rows, ff), ff);
    const auto d = error(actual, floats(dref, (size_t) rows * emb), emb);
    const auto full = error(actual, floats(fullref, (size_t) rows * emb), emb);
    std::printf("matched %d/%d %d/%d rows%d: H %.3e/%.3e down %.3e/%.3e full %.3e/%.3e (NRMSE/worst row)\n",
                gu, dn, emb, ff, rows, h.total, h.worst, d.total, d.worst, full.total, full.worst);
    if (tile64) {
        std::vector<uint8_t> encoded(blob.size());
        for (int role = 0; role < 3; ++role) {
            const size_t off = role * gb;
            mantic::core::execution_pack::tile64_pack(blob.data()+off, encoded.data()+off,
                role == 2 ? dn : gu, role == 2 ? emb : ff, role == 2 ? ff : emb);
        }
        Buffer packed(encoded.size()); packed.upload(encoded.data(), encoded.size());
        const unsigned long long tile_ptr = (unsigned long long) packed.p;
        const auto call = [&] {
            if (!fz::experts(ptr.as<unsigned long long>(), 1, bd.as<int>(), tiles.as<int2>(), ntiles, geo, xa.p,
                             md.as<int>(), ha.p, out.as<float>(), nullptr)) throw std::runtime_error("tile fused refused");
        };
        geo.layout = 1; ptr.upload(&tile_ptr, sizeof tile_ptr); call(); check(hipDeviceSynchronize());
        const auto tiled = floats(out, actual.size());
        if (std::memcmp(actual.data(), tiled.data(), actual.size()*sizeof(float)))
            throw std::runtime_error("tile64 changed HIP fused output");
        if (bench) {
            const auto measure = [&] {
                call(); check(hipDeviceSynchronize());
                hipEvent_t start, end; check(hipEventCreate(&start)); check(hipEventCreate(&end));
                std::vector<float> ms;
                for (int i = 0; i < 7; ++i) {
                    check(hipEventRecord(start)); call(); check(hipEventRecord(end)); check(hipEventSynchronize(end));
                    float time; check(hipEventElapsedTime(&time, start, end)); ms.push_back(time);
                }
                check(hipEventDestroy(start)); check(hipEventDestroy(end)); std::sort(ms.begin(), ms.end()); return ms[3];
            };
            const float tiled_ms = measure();
            geo.layout = 0; ptr.upload(&wptr, sizeof wptr);
            const float native_ms = measure();
            std::printf("tile_bench types=%d/%d rows=%d native_ms=%.4f tile_ms=%.4f speedup=%.4f\n",
                        gu, dn, rows, native_ms, tiled_ms, native_ms/tiled_ms);
        }
    }
    return h.worst <= 1e-3 && d.worst <= 1e-3 && full.worst <= 1e-3;
}
} // namespace
int main(int argc, char** argv) {
    try {
        bool tile64 = false, bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--tile64") tile64 = true;
            else if (std::string(argv[i]) == "--bench") bench = true;
            else return 2;
        }
        if (!fz::available(0)) throw std::runtime_error("fused WMMA unavailable");
        constexpr std::array<std::array<int,2>,8> pairs = {{{29,29},{29,16},{16,29},{17,29},{16,16},{16,17},{17,16},{17,17}}};
        bool ok = true;
        for (const auto shape : {std::array<int,2>{4096,2048}, std::array<int,2>{5120,2304}}) {
            if (tile64 && shape[0] != 5120) continue;
            for (auto pair : pairs) for (int rows : {1,13,33,65})
                ok = run(pair[0], pair[1], shape[0], shape[1], rows, tile64, bench) && ok;
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
