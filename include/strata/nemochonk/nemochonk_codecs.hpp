#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_codecs.hpp
//
// Strata NemoChonk first-party scalar & portable codec primitives:
//   - Bit-exact IEEE FP16 / BF16 conversions, unaligned-safe `ld32_u16`,
//     carry-free SWAR `signed8_e8p`, and OCP MXFP4 `UE8M0` / `E2M1` LUTs
//   - Deterministic 256-entry 8D Gosset `2*E8` shell table builder
//   - Full round-trip `encode_matrix` / `dequant_matrix` across:
//       CODEC_MXFP4 (9), CODEC_S2_E8P (7), CODEC_S2_K (2), CODEC_S3_K (3),
//       CODEC_S4_K (4), CODEC_S5_K (5), CODEC_S6_K (6), CODEC_S8_K (8),
//       CODEC_BF16 (16), CODEC_F32 (17)
//   - Exact `2 * E2M1` INT8 isomorphism verifier
//   - Normalized 128-wide Walsh-Hadamard transform (`fwht128_inplace`)
//   - Deterministic per-row `Q8_1` (`G32` & `G64`) activation quantizers
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Bit-Exact Scalar & Unaligned-Safe Load Primitives
// -----------------------------------------------------------------------------
STRATA_NC_HD uint32_t ld32_u16(const uint8_t* p) noexcept {
    uint16_t lo = 0;
    uint16_t hi = 0;
    std::memcpy(&lo, p, sizeof(uint16_t));
    std::memcpy(&hi, p + 2, sizeof(uint16_t));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

STRATA_NC_HD uint32_t signed8_e8p(uint32_t gx, uint32_t s4) noexcept {
    const uint32_t sp = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t nz = ((gx + 0x03030303u) >> 2) & 0x01010101u;
    const uint32_t c  = sp & nz;
    return (gx ^ (c * 0xFFu)) + c;
}

#ifndef STRATA_NC_SCALAR_CONVERSIONS_DEFINED
#define STRATA_NC_SCALAR_CONVERSIONS_DEFINED 1
STRATA_NC_HD float fp16_to_fp32(uint16_t h) noexcept {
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

STRATA_NC_HD uint16_t fp32_to_fp16(float f) noexcept {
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

STRATA_NC_HD float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

STRATA_NC_HD uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

STRATA_NC_HD float ue8m0_to_scale(uint8_t e) noexcept {
    if (e == 255u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

// OCP MXFP4 (`CODEC_MXFP4 = 9`) exact lookup tables
alignas(16) inline constexpr float kMxfp4E2m1Lut[16] = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
#endif // STRATA_NC_SCALAR_CONVERSIONS_DEFINED

alignas(16) inline constexpr int8_t kMxfp4DoubledInt8Lut[16] = {
     0, +1, +2, +3, +4, +6, +8, +12,
     0, -1, -2, -3, -4, -6, -8, -12
};

// -----------------------------------------------------------------------------
// 2. Canonical 256-Entry 8D Gosset `2*E8` Non-Negative Shell Table (`2,048 B`)
// -----------------------------------------------------------------------------
inline void fill_canonical_e8p_table(uint8_t out[256][8]) noexcept {
    int n = 0;
    auto put = [&](const std::array<uint8_t, 8>& v) noexcept {
        for (int j = 0; j < 8; ++j) {
            out[n][j] = v[static_cast<size_t>(j)];
        }
        ++n;
    };

    // 0. Origin (1)
    put({0, 0, 0, 0, 0, 0, 0, 0});

    // 1. Norm^2 = 8: 2 twos, 6 zeros -> C(8,2) = 28
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            std::array<uint8_t, 8> v{};
            v[static_cast<size_t>(a)] = 2;
            v[static_cast<size_t>(b)] = 2;
            put(v);
        }
    }

    // 2. Norm^2 = 8: all ones (1)
    put({1, 1, 1, 1, 1, 1, 1, 1});

    // 3. Norm^2 = 16: single 4, 7 zeros (8)
    for (int p = 0; p < 8; ++p) {
        std::array<uint8_t, 8> v{};
        v[static_cast<size_t>(p)] = 4;
        put(v);
    }

    // 4. Norm^2 = 16: 4 twos, 4 zeros -> C(8,4) = 70
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            for (int c = b + 1; c < 8; ++c) {
                for (int d = c + 1; d < 8; ++d) {
                    std::array<uint8_t, 8> v{};
                    v[static_cast<size_t>(a)] = 2;
                    v[static_cast<size_t>(b)] = 2;
                    v[static_cast<size_t>(c)] = 2;
                    v[static_cast<size_t>(d)] = 2;
                    put(v);
                }
            }
        }
    }

    // 5. Norm^2 = 16: one 3, seven 1s (8)
    for (int p = 0; p < 8; ++p) {
        std::array<uint8_t, 8> v{1, 1, 1, 1, 1, 1, 1, 1};
        v[static_cast<size_t>(p)] = 3;
        put(v);
    }

    // 6. Norm^2 = 24: 6 twos, 2 zeros -> C(8,6) = 28
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            for (int c = b + 1; c < 8; ++c) {
                for (int d = c + 1; d < 8; ++d) {
                    for (int e = d + 1; e < 8; ++e) {
                        for (int f = e + 1; f < 8; ++f) {
                            std::array<uint8_t, 8> v{};
                            v[static_cast<size_t>(a)] = 2;
                            v[static_cast<size_t>(b)] = 2;
                            v[static_cast<size_t>(c)] = 2;
                            v[static_cast<size_t>(d)] = 2;
                            v[static_cast<size_t>(e)] = 2;
                            v[static_cast<size_t>(f)] = 2;
                            put(v);
                        }
                    }
                }
            }
        }
    }

    // 7. Norm^2 = 24: two 3s, six 1s -> C(8,2) = 28
    for (int a = 0; a < 8; ++a) {
        for (int b = a + 1; b < 8; ++b) {
            std::array<uint8_t, 8> v{1, 1, 1, 1, 1, 1, 1, 1};
            v[static_cast<size_t>(a)] = 3;
            v[static_cast<size_t>(b)] = 3;
            put(v);
        }
    }

    // 8. Norm^2 = 24: one 4, two 2s, balanced even coordinate parity (84)
    for (int p4 = 0; p4 < 8; ++p4) {
        int rem[7]{};
        int k = 0;
        for (int i = 0; i < 8; ++i) {
            if (i != p4) {
                rem[k++] = i;
            }
        }
        for (int i = 0; i < 7; ++i) {
            for (int j = i + 1; j < 7; ++j) {
                if (((p4 + rem[i] + rem[j]) & 1) == 0) {
                    std::array<uint8_t, 8> v{};
                    v[static_cast<size_t>(p4)]     = 4;
                    v[static_cast<size_t>(rem[i])] = 2;
                    v[static_cast<size_t>(rem[j])] = 2;
                    put(v);
                }
            }
        }
    }
}

using E8pTableRef = const uint8_t (*)[8];

inline E8pTableRef default_e8p_table() noexcept {
    struct Holder {
        alignas(64) uint8_t tbl[256][8]{};
        Holder() noexcept { fill_canonical_e8p_table(tbl); }
    };
    static const Holder kDefault;
    return kDefault.tbl;
}

// -----------------------------------------------------------------------------
// 3. Normalized 128-Wide Walsh-Hadamard Transform (`fwht128_inplace`)
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// 4. Deterministic Per-Row `Q8_1` Activation Quantizers (`G32` & `G64`)
// -----------------------------------------------------------------------------
struct alignas(8) BlockQ8_1_G32 {
    int8_t qs[32]{};
    float  d     = 0.0f;
    float  sum_q = 0.0f;
};
static_assert(sizeof(BlockQ8_1_G32) == 40);

struct alignas(8) BlockQ8_1_G64 {
    int8_t qs[64]{};
    float  d     = 0.0f;
    float  sum_q = 0.0f;
};
static_assert(sizeof(BlockQ8_1_G64) == 72);

inline void quantize_row_q8_1_g32(
    const float*   x,
    BlockQ8_1_G32* out,
    size_t         cols
) noexcept {
    if (!x || !out) {
        return;
    }
    const size_t n_blocks = cols / 32u;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * 32u;
        float amax = 0.0f;
        for (size_t i = 0; i < 32u; ++i) {
            const float ax = std::fabs(xb[i]);
            if (ax > amax) {
                amax = ax;
            }
        }
        const float d   = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t     sum = 0;
        for (size_t i = 0; i < 32u; ++i) {
            int q = static_cast<int>(std::nearbyint(xb[i] * inv));
            q     = std::clamp(q, -127, 127);
            out[b].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        out[b].d     = d;
        out[b].sum_q = static_cast<float>(sum);
    }
}

inline void quantize_row_q8_1_g64(
    const float*   x,
    BlockQ8_1_G64* out,
    size_t         cols
) noexcept {
    if (!x || !out) {
        return;
    }
    const size_t n_blocks = cols / 64u;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * 64u;
        float amax = 0.0f;
        for (size_t i = 0; i < 64u; ++i) {
            const float ax = std::fabs(xb[i]);
            if (ax > amax) {
                amax = ax;
            }
        }
        const float d   = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t     sum = 0;
        for (size_t i = 0; i < 64u; ++i) {
            int q = static_cast<int>(std::nearbyint(xb[i] * inv));
            q     = std::clamp(q, -127, 127);
            out[b].qs[i] = static_cast<int8_t>(q);
            sum += q;
        }
        out[b].d     = d;
        out[b].sum_q = static_cast<float>(sum);
    }
}

// -----------------------------------------------------------------------------
// 5. OCP `CODEC_MXFP4 = 9` Planar Encode / Dequantize / `2*E2M1` INT8 Isomorphism
// -----------------------------------------------------------------------------
inline void dequant_mxfp4_int8x2_isomorphism(
    const uint8_t* weight_u8,
    const uint8_t* scale_u8,
    size_t         rows,
    size_t         cols,
    float*         dst
) noexcept {
    if (!weight_u8 || !scale_u8 || !dst || (cols % kMxfp4BlockWeights) != 0u) {
        return;
    }
    const size_t k_half = cols / 2u;
    const size_t k_blk  = cols / kMxfp4BlockWeights;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* w_row = weight_u8 + r * k_half;
        const uint8_t* s_row = scale_u8  + r * k_blk;
        float*         o_row = dst       + r * cols;
        for (size_t b = 0; b < k_blk; ++b) {
            const uint8_t e = s_row[b];
            const float half_sc = (e == 255u)
                ? std::numeric_limits<float>::quiet_NaN()
                : std::ldexp(1.0f, static_cast<int>(e) - 128);
            const uint8_t* wb = w_row + b * 16u;
            float*         ob = o_row + b * 32u;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                ob[2u * j + 0u] = static_cast<float>(kMxfp4DoubledInt8Lut[bv & 0x0Fu]) * half_sc;
                ob[2u * j + 1u] = static_cast<float>(kMxfp4DoubledInt8Lut[(bv >> 4) & 0x0Fu]) * half_sc;
            }
        }
    }
}

inline void dequant_mxfp4_int8x2_isomorphism(
    const uint8_t* packed_planar,
    size_t         rows,
    size_t         cols,
    float*         dst
) noexcept {
    if (!packed_planar) {
        return;
    }
    const size_t plane0_bytes = (rows * cols) / 2u;
    dequant_mxfp4_int8x2_isomorphism(packed_planar, packed_planar + plane0_bytes, rows, cols, dst);
}

namespace detail {

inline void encode_mxfp4_planar(
    const float* src,
    size_t       rows,
    size_t       cols,
    uint8_t*     dst
) noexcept {
    constexpr float kThresh[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const size_t k_half       = cols / 2u;
    const size_t k_blk        = cols / kMxfp4BlockWeights;
    uint8_t*     weight_plane = dst;
    uint8_t*     scale_plane  = dst + rows * k_half;

    for (size_t r = 0; r < rows; ++r) {
        const float* s_row = src + r * cols;
        uint8_t*     w_row = weight_plane + r * k_half;
        uint8_t*     sc_row = scale_plane + r * k_blk;
        for (size_t b = 0; b < k_blk; ++b) {
            const float* x = s_row + b * 32u;
            float amax = 0.0f;
            for (size_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(x[i]));
            }
            if (amax == 0.0f) {
                sc_row[b] = 0u;
                std::memset(w_row + b * 16u, 0, 16u);
                continue;
            }
            int e_base = static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-30f) / 6.0f) + 127.0f));
            e_base = std::clamp(e_base, 1, 254);

            float   best_err = std::numeric_limits<float>::infinity();
            int     best_e   = e_base;
            uint8_t best_nib[32]{};

            for (int de = -1; de <= 1; ++de) {
                const int   e_cand = std::clamp(e_base + de, 0, 254);
                const float sc     = std::ldexp(1.0f, e_cand - 127);
                const float inv_sc = 1.0f / std::max(sc, 1e-38f);
                uint8_t     cand_nib[32]{};
                float       err = 0.0f;
                for (size_t i = 0; i < 32u; ++i) {
                    const float xn = std::fabs(x[i]) * inv_sc;
                    uint8_t mag = 0u;
                    while (mag < 7u && xn > kThresh[mag]) {
                        ++mag;
                    }
                    const uint8_t sgn = (x[i] < 0.0f) ? 0x08u : 0x00u;
                    const uint8_t nib = static_cast<uint8_t>(mag | sgn);
                    cand_nib[i] = nib;
                    const float diff = x[i] - kMxfp4E2m1Lut[nib] * sc;
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_e   = e_cand;
                    std::memcpy(best_nib, cand_nib, 32u);
                }
            }

            sc_row[b] = static_cast<uint8_t>(best_e);
            uint8_t* dst_w = w_row + b * 16u;
            for (size_t j = 0; j < 16u; ++j) {
                dst_w[j] = static_cast<uint8_t>(best_nib[2u * j] | (best_nib[2u * j + 1u] << 4));
            }
        }
    }
}

inline void dequant_mxfp4_planar(
    const uint8_t* src,
    size_t         rows,
    size_t         cols,
    float*         dst
) noexcept {
    const size_t   k_half       = cols / 2u;
    const size_t   k_blk        = cols / kMxfp4BlockWeights;
    const uint8_t* weight_plane = src;
    const uint8_t* scale_plane  = src + rows * k_half;

    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* w_row = weight_plane + r * k_half;
        const uint8_t* s_row = scale_plane  + r * k_blk;
        float*         o_row = dst          + r * cols;
        for (size_t b = 0; b < k_blk; ++b) {
            const float    sc = ue8m0_to_scale(s_row[b]);
            const uint8_t* wb = w_row + b * 16u;
            float*         ob = o_row + b * 32u;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                ob[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu] * sc;
                ob[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * sc;
            }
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

inline void encode_s2_e8p_sb(
    const float   w[256],
    uint8_t       bp[70],
    const uint8_t tab[256][8]
) noexcept {
    float e8_n2[256]{};
    for (int idx = 0; idx < 256; ++idx) {
        float s = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const float v = static_cast<float>(tab[idx][k]);
            s += v * v;
        }
        e8_n2[idx] = s;
    }

    constexpr float kRatios[5] = {0.24f, 0.28f, 0.32f, 0.36f, 0.42f};
    float best_s[4]{};
    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            amax = std::max(amax, std::fabs(wg[i]));
        }
        if (amax == 0.0f) {
            best_s[g] = 0.0f;
            continue;
        }
        float best_err = std::numeric_limits<float>::infinity();
        float chosen_s = amax * 0.32f;
        for (float r : kRatios) {
            const float cand_s = std::max(amax * r, 1e-12f);
            const float inv_s  = 1.0f / cand_s;
            float err_sum = 0.0f;
            for (int b8 = 0; b8 < 8; ++b8) {
                float wn[8];
                for (int k = 0; k < 8; ++k) {
                    wn[k] = std::fabs(wg[b8 * 8 + k]) * inv_s;
                }
                int   best_idx   = 0;
                float best_score = -std::numeric_limits<float>::infinity();
                for (int idx = 0; idx < 256; ++idx) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        dot += wn[k] * static_cast<float>(tab[idx][k]);
                    }
                    const float score = 2.0f * dot - e8_n2[idx];
                    if (score > best_score) {
                        best_score = score;
                        best_idx   = idx;
                    }
                }
                for (int k = 0; k < 8; ++k) {
                    const float diff = std::fabs(wg[b8 * 8 + k]) - static_cast<float>(tab[best_idx][k]) * cand_s;
                    err_sum += diff * diff;
                }
            }
            if (err_sum < best_err) {
                best_err = err_sum;
                chosen_s = cand_s;
            }
        }
        best_s[g] = chosen_s;
    }

    float eff[4]{};
    encode_sk_header(best_s, 1.0f, bp, eff);

    uint8_t* pl = bp + 6;
    for (int b = 0; b < 32; ++b) {
        const int    g   = b >> 3;
        const float* wb  = w + b * 8;
        const float  sc  = eff[g];
        if (sc <= 0.0f) {
            pl[2 * b + 0] = 0u;
            pl[2 * b + 1] = 0u;
            continue;
        }
        const float inv_s = 1.0f / sc;
        uint8_t     sgn8  = 0u;
        float       wn[8];
        for (int k = 0; k < 8; ++k) {
            if (wb[k] < 0.0f) {
                sgn8 |= static_cast<uint8_t>(1u << k);
            }
            wn[k] = std::fabs(wb[k]) * inv_s;
        }
        int   best_idx   = 0;
        float best_score = -std::numeric_limits<float>::infinity();
        for (int idx = 0; idx < 256; ++idx) {
            float dot = 0.0f;
            for (int k = 0; k < 8; ++k) {
                dot += wn[k] * static_cast<float>(tab[idx][k]);
            }
            const float score = 2.0f * dot - e8_n2[idx];
            if (score > best_score) {
                best_score = score;
                best_idx   = idx;
            }
        }
        pl[2 * b + 0] = static_cast<uint8_t>(best_idx);
        pl[2 * b + 1] = sgn8;
    }
}

inline void decode_s2_e8p_sb(
    const uint8_t bp[70],
    float         dst[256],
    const uint8_t tab[256][8]
) noexcept {
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float    d_eff  = fp16_to_fp32(d_bits);
    float eff[4]{};
    for (int g = 0; g < 4; ++g) {
        eff[g] = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
    }
    const uint8_t* pl = bp + 6;
    for (int b = 0; b < 32; ++b) {
        const uint8_t  idx8  = pl[2 * b + 0];
        const uint8_t  sgn8  = pl[2 * b + 1];
        const uint32_t gx_lo = ld32_u16(&tab[idx8][0]);
        const uint32_t gx_hi = ld32_u16(&tab[idx8][4]);
        const uint32_t sx_lo = signed8_e8p(gx_lo, static_cast<uint32_t>(sgn8 & 0x0Fu));
        const uint32_t sx_hi = signed8_e8p(gx_hi, static_cast<uint32_t>(sgn8 >> 4));
        const float    sc    = eff[b >> 3];
        float*         out8  = dst + b * 8;
        for (int k = 0; k < 4; ++k) {
            const int8_t q_lo = static_cast<int8_t>((sx_lo >> (8 * k)) & 0xFFu);
            const int8_t q_hi = static_cast<int8_t>((sx_hi >> (8 * k)) & 0xFFu);
            out8[k]     = static_cast<float>(q_lo) * sc;
            out8[4 + k] = static_cast<float>(q_hi) * sc;
        }
    }
}

inline void encode_sk_unsigned_sb(
    const float w[256],
    uint8_t     bits,
    uint8_t*    bp
) noexcept {
    const int   levels = 1 << bits;
    const float half   = static_cast<float>(levels - 1) * 0.5f;

    float best_clip[4]{};
    for (int g = 0; g < 4; ++g) {
        const float* wg = w + g * 64;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            amax = std::max(amax, std::fabs(wg[i]));
        }
        if (amax == 0.0f) {
            best_clip[g] = 0.0f;
            continue;
        }
        const float r_lo[5] = {0.64f, 0.74f, 0.84f, 0.92f, 1.00f};
        const float r_hi[4] = {0.80f, 0.88f, 0.94f, 1.00f};
        const float* grid   = (bits <= 3) ? r_lo : r_hi;
        const int    ng     = (bits <= 3) ? 5 : 4;

        float best_err = std::numeric_limits<float>::infinity();
        float chosen   = amax;
        for (int ri = 0; ri < ng; ++ri) {
            const float cand = amax * grid[ri];
            const float s    = (cand > 0.0f) ? (cand / half) : 1.0f;
            const float inv  = (cand > 0.0f) ? (half / cand) : 0.0f;
            float err = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const int   q  = std::clamp(static_cast<int>(std::floor(wg[i] * inv + half + 0.5f)), 0, levels - 1);
                const float dq = (static_cast<float>(q) - half) * s;
                const float df = wg[i] - dq;
                err += df * df;
            }
            if (err < best_err) {
                best_err = err;
                chosen   = cand;
            }
        }
        best_clip[g] = chosen;
    }

    float eff[4]{};
    encode_sk_header(best_clip, half, bp, eff);

    uint8_t q_u8[256]{};
    for (int g = 0; g < 4; ++g) {
        const float inv = (eff[g] > 0.0f) ? (1.0f / eff[g]) : 0.0f;
        for (int i = 0; i < 64; ++i) {
            const int idx = g * 64 + i;
            if (eff[g] <= 0.0f) {
                q_u8[idx] = static_cast<uint8_t>(levels / 2);
            } else {
                const int q = std::clamp(static_cast<int>(std::floor(w[idx] * inv + half + 0.5f)), 0, levels - 1);
                q_u8[idx] = static_cast<uint8_t>(q);
            }
        }
    }

    uint8_t* pl = bp + 6;
    if (bits == 2) {
        for (int i = 0; i < 64; ++i) {
            pl[i] = static_cast<uint8_t>(
                (q_u8[4 * i + 0] & 0x03u) |
                ((q_u8[4 * i + 1] & 0x03u) << 2) |
                ((q_u8[4 * i + 2] & 0x03u) << 4) |
                ((q_u8[4 * i + 3] & 0x03u) << 6));
        }
    } else if (bits == 3) {
        uint8_t* p_lo = pl;
        uint8_t* p_hi = pl + 64;
        for (int i = 0; i < 64; ++i) {
            p_lo[i] = static_cast<uint8_t>(
                (q_u8[4 * i + 0] & 0x03u) |
                ((q_u8[4 * i + 1] & 0x03u) << 2) |
                ((q_u8[4 * i + 2] & 0x03u) << 4) |
                ((q_u8[4 * i + 3] & 0x03u) << 6));
        }
        for (int m = 0; m < 32; ++m) {
            uint8_t h = 0u;
            for (int c = 0; c < 8; ++c) {
                h |= static_cast<uint8_t>(((q_u8[8 * m + c] >> 2) & 0x01u) << c);
            }
            p_hi[m] = h;
        }
    } else if (bits == 4) {
        for (int i = 0; i < 128; ++i) {
            pl[i] = static_cast<uint8_t>((q_u8[2 * i + 0] & 0x0Fu) | ((q_u8[2 * i + 1] & 0x0Fu) << 4));
        }
    } else if (bits == 5) {
        uint8_t* p_lo = pl;
        uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            p_lo[i] = static_cast<uint8_t>((q_u8[2 * i + 0] & 0x0Fu) | ((q_u8[2 * i + 1] & 0x0Fu) << 4));
        }
        for (int m = 0; m < 32; ++m) {
            uint8_t h = 0u;
            for (int c = 0; c < 8; ++c) {
                h |= static_cast<uint8_t>(((q_u8[8 * m + c] >> 4) & 0x01u) << c);
            }
            p_hi[m] = h;
        }
    } else if (bits == 6) {
        uint8_t* p_lo = pl;
        uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            p_lo[i] = static_cast<uint8_t>((q_u8[2 * i + 0] & 0x0Fu) | ((q_u8[2 * i + 1] & 0x0Fu) << 4));
        }
        for (int m = 0; m < 64; ++m) {
            p_hi[m] = static_cast<uint8_t>(
                ((q_u8[4 * m + 0] >> 4) & 0x03u) |
                (((q_u8[4 * m + 1] >> 4) & 0x03u) << 2) |
                (((q_u8[4 * m + 2] >> 4) & 0x03u) << 4) |
                (((q_u8[4 * m + 3] >> 4) & 0x03u) << 6));
        }
    }
}

inline void decode_sk_unsigned_sb(
    const uint8_t* bp,
    uint8_t        bits,
    float*         dst
) noexcept {
    const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float    d_eff  = fp16_to_fp32(d_bits);
    const float    half   = static_cast<float>((1 << bits) - 1) * 0.5f;
    float eff[4]{};
    for (int g = 0; g < 4; ++g) {
        eff[g] = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
    }

    const uint8_t* pl = bp + 6;
    uint8_t q_u8[256]{};
    if (bits == 2) {
        for (int i = 0; i < 64; ++i) {
            const uint8_t b = pl[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
    } else if (bits == 3) {
        const uint8_t* p_lo = pl;
        const uint8_t* p_hi = pl + 64;
        for (int i = 0; i < 64; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
        for (int m = 0; m < 32; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 2);
            }
        }
    } else if (bits == 4) {
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = pl[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
    } else if (bits == 5) {
        const uint8_t* p_lo = pl;
        const uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 32; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 4);
            }
        }
    } else if (bits == 6) {
        const uint8_t* p_lo = pl;
        const uint8_t* p_hi = pl + 128;
        for (int i = 0; i < 128; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 64; ++m) {
            const uint8_t h = p_hi[m];
            q_u8[4 * m + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q_u8[4 * m + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q_u8[4 * m + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q_u8[4 * m + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    }

    for (int g = 0; g < 4; ++g) {
        const float sc = eff[g];
        for (int i = 0; i < 64; ++i) {
            const int idx = g * 64 + i;
            dst[idx] = (static_cast<float>(q_u8[idx]) - half) * sc;
        }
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

} // namespace detail

// -----------------------------------------------------------------------------
// 6. Unified Full Round-Trip Matrix Encoder & Dequantizer
// -----------------------------------------------------------------------------
inline bool encode_matrix(
    const float*  src,
    size_t        rows,
    size_t        cols,
    uint8_t       code_id,
    uint8_t*      dst,
    const uint8_t e8p_tab[256][8] = nullptr
) noexcept {
    if (!src || !dst || rows == 0u || cols == 0u) {
        return false;
    }
    const size_t n = rows * cols;
    switch (code_id) {
        case CODEC_F32:
            std::memcpy(dst, src, n * sizeof(float));
            return true;
        case CODEC_BF16:
            for (size_t i = 0; i < n; ++i) {
                const uint16_t b = fp32_to_bf16(src[i]);
                std::memcpy(dst + i * 2u, &b, sizeof(uint16_t));
            }
            return true;
        case CODEC_MXFP4:
            if ((cols % kMxfp4BlockWeights) != 0u) {
                return false;
            }
            detail::encode_mxfp4_planar(src, rows, cols, dst);
            return true;
        case CODEC_S2_E8P: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();
            const size_t n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::encode_s2_e8p_sb(src + sb * 256u, dst + sb * 70u, tab);
            }
            return true;
        }
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const uint8_t  bits = static_cast<uint8_t>(code_id);
            const uint32_t sb_b = codec_bytes_per_256(code_id);
            const size_t   n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::encode_sk_unsigned_sb(src + sb * 256u, bits, dst + sb * sb_b);
            }
            return true;
        }
        case CODEC_S8_K: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const size_t n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::encode_s8k_sb(src + sb * 256u, dst + sb * 262u);
            }
            return true;
        }
        default:
            return false;
    }
}

inline bool dequant_matrix(
    const uint8_t* src,
    size_t         rows,
    size_t         cols,
    uint8_t        code_id,
    float*         dst,
    const uint8_t  e8p_tab[256][8] = nullptr
) noexcept {
    if (!src || !dst || rows == 0u || cols == 0u) {
        return false;
    }
    const size_t n = rows * cols;
    switch (code_id) {
        case CODEC_F32:
            std::memcpy(dst, src, n * sizeof(float));
            return true;
        case CODEC_BF16:
            for (size_t i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, src + i * 2u, sizeof(uint16_t));
                dst[i] = bf16_to_fp32(b);
            }
            return true;
        case CODEC_MXFP4:
            if ((cols % kMxfp4BlockWeights) != 0u) {
                return false;
            }
            detail::dequant_mxfp4_planar(src, rows, cols, dst);
            return true;
        case CODEC_S2_E8P: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();
            const size_t n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::decode_s2_e8p_sb(src + sb * 70u, dst + sb * 256u, tab);
            }
            return true;
        }
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const uint8_t  bits = static_cast<uint8_t>(code_id);
            const uint32_t sb_b = codec_bytes_per_256(code_id);
            const size_t   n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::decode_sk_unsigned_sb(src + sb * sb_b, bits, dst + sb * 256u);
            }
            return true;
        }
        case CODEC_S8_K: {
            if ((n % kSuperblockWeights) != 0u) {
                return false;
            }
            const size_t n_sb = n / kSuperblockWeights;
            for (size_t sb = 0; sb < n_sb; ++sb) {
                detail::decode_s8k_sb(src + sb * 262u, dst + sb * 256u);
            }
            return true;
        }
        default:
            return false;
    }
}

} // namespace strata::nemochonk
