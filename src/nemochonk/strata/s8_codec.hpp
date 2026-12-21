#pragma once
// Strata nemochonk_codecs.hpp, S8_K subset. Copyright (c) 2026 Niko1221 and
// the Strata contributors. SPDX-License-Identifier: MIT. See LICENSE.
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>

namespace mantic::nemo::s8codec {
inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 15u + 1u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t b    = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = b & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift    = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t sticky   = (mant & (half_bit - 1u)) | ((mant >> shift) & 1u);
        uint32_t       m16      = mant >> shift;
        if ((mant & half_bit) && sticky) {
            ++m16;
        }
        return static_cast<uint16_t>(sign | m16);
    }
    if (exp >= 31) {
        if (((b >> 23) & 0xFFu) == 0xFFu && mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky    = (mant & 0x00000FFFu) | ((mant >> 13) & 1u);
    uint32_t       m16       = mant >> 13;
    int32_t        e16       = exp;
    if ((mant & round_bit) && sticky) {
        ++m16;
        if (m16 == 0x0400u) {
            m16 = 0u;
            ++e16;
            if (e16 >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e16) << 10) | static_cast<uint16_t>(m16));
}

inline void fwht128_inplace(float* x, size_t total_elems) noexcept {
    if (!x || total_elems < 128u) {
        return;
    }
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    const size_t n_blocks = total_elems / 128u;
    for (size_t b = 0; b < n_blocks; ++b) {
        float* blk = x + b * 128u;
        for (size_t len = 1u; len < 128u; len <<= 1) {
            const size_t step = len << 1;
            for (size_t i = 0; i < 128u; i += step) {
                for (size_t j = 0; j < len; ++j) {
                    const float u = blk[i + j];
                    const float v = blk[i + j + len];
                    blk[i + j]       = u + v;
                    blk[i + j + len] = u - v;
                }
            }
        }
        for (size_t i = 0; i < 128u; ++i) {
            blk[i] *= inv_sqrt128;
        }
    }
}

inline void encode_sk_header(
    const float  sub_scales[4],
    float        half_or_one,
    uint8_t      bp[6],
    float        eff_out[4]
) noexcept {
    float amax_s = 0.0f;
    for (int g = 0; g < 4; ++g) {
        amax_s = std::max(amax_s, sub_scales[g]);
    }
    if (amax_s <= 0.0f) {
        std::memset(bp, 0, 6);
        for (int g = 0; g < 4; ++g) {
            eff_out[g] = 0.0f;
        }
        return;
    }
    const uint16_t d_f16 = fp32_to_fp16(amax_s / half_or_one);
    const float    d_eff = fp16_to_fp32(d_f16);
    std::memcpy(bp, &d_f16, sizeof(uint16_t));
    for (int g = 0; g < 4; ++g) {
        int u_val = static_cast<int>(std::nearbyint((sub_scales[g] / amax_s) * 255.0f));
        u_val     = std::clamp(u_val, 0, 255);
        if (sub_scales[g] > 0.0f && u_val == 0) {
            u_val = 1;
        }
        bp[2 + g]  = static_cast<uint8_t>(u_val);
        eff_out[g] = d_eff * (static_cast<float>(u_val) / 255.0f);
    }
}

inline void encode_s8k_sb(const float w[256], uint8_t bp[262]) noexcept {
    float amax_sub[4]{};
    for (int g = 0; g < 4; ++g) {
        float m = 0.0f;
        for (int i = 0; i < 64; ++i) {
            m = std::max(m, std::fabs(w[g * 64 + i]));
        }
        amax_sub[g] = m;
    }
    float eff[4]{};
    encode_sk_header(amax_sub, 127.0f, bp, eff);
    int8_t* q_dst = reinterpret_cast<int8_t*>(bp + 6);
    for (int g = 0; g < 4; ++g) {
        const float inv = (eff[g] > 0.0f) ? (1.0f / eff[g]) : 0.0f;
        for (int i = 0; i < 64; ++i) {
            int qi = static_cast<int>(std::nearbyint(w[g * 64 + i] * inv));
            qi     = std::clamp(qi, -127, 127);
            q_dst[g * 64 + i] = static_cast<int8_t>(qi);
        }
    }
}

inline void decode_s8k_sb(const uint8_t bp[262], float dst[256]) noexcept {
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float    d_eff  = fp16_to_fp32(d_bits);
    const int8_t*  q_src  = reinterpret_cast<const int8_t*>(bp + 6);
    for (int g = 0; g < 4; ++g) {
        const float eff = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
        for (int i = 0; i < 64; ++i) {
            const int idx = g * 64 + i;
            dst[idx] = static_cast<float>(q_src[idx]) * eff;
        }
    }
}

}
