#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace mantic::core::execution_pack {
// CPU reference for the on-disk codec, also used by the CUDA qualification test.
// Source and destination must not overlap. No floating-point operations occur.
inline void tile64_pack(const uint8_t* src, uint8_t* dst, int type, int rows, int cols) {
    const int size = type == 29 ? 56 : type == 16 ? 66 : type == 17 ? 74 : 0;
    if (!size || rows <= 0 || cols <= 0 || rows % 64 || cols % 256)
        throw std::invalid_argument("Unsupported tile64 geometry");
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols / 256; ++c) {
        const uint8_t* b = src + (size_t(r) * (cols / 256) + c) * size;
        uint8_t* t = dst + (size_t(r / 64) * (cols / 256) + c) * 64 * size;
        const int row = r % 64;
        if (type == 29) {
            for (int ib = 0; ib < 8; ++ib) {
                std::memcpy(t + (ib * 64 + row) * 4, b + ib * 4, 4);
                std::memcpy(t + 2048 + (ib * 64 + row) * 2, b + 32 + ib * 2, 2);
            }
            uint64_t low = 0; uint16_t scale = 0;
            for (int i = 0; i < 4; ++i) {
                const uint16_t word = b[48 + i * 2] | (uint16_t(b[49 + i * 2]) << 8);
                low |= uint64_t(word & 4095) << (12 * i);
                scale |= (word >> 12) << (4 * i);
            }
            for (int i = 0; i < 6; ++i) t[3072 + i * 64 + row] = uint8_t(low >> (8 * i));
            t[3456 + 2 * row] = uint8_t(scale); t[3457 + 2 * row] = uint8_t(scale >> 8);
        } else {
            for (int ib = 0; ib < 8; ++ib) for (int plane = 0; plane < 2; ++plane)
                std::memcpy(t + plane * 2048 + (ib * 64 + row) * 4, b + 2 + ib * 8 + plane * 4, 4);
            if (type == 17) for (int ib = 0; ib < 8; ++ib) t[4096 + ib * 64 + row] = b[66 + ib];
            std::memcpy(t + size * 64 - 128 + 2 * row, b, 2);
        }
    }
}
}
