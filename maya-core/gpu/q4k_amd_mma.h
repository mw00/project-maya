// Project Maya - Maya-Core
//
// gpu/q4k_amd_mma.h - the pieces the AMD matrix-unit prompt bodies share (docs/maya-core/GPU_DESIGN.md 4.3): the
// 16 x 16 x 16 product of the wave32 RDNA matrix units, a weight row staged straight from its GGUF blocks into F16,
// and an upper bound of a row's largest |value| from the blocks' own scale fields.
//
//   q4p_mma / q4p_mma_row / q4p_frag   the product, the row of a lane's result, the staged 16 values as the builtin's
//                                      operand type (gfx11 takes 16 values a lane, gfx12 8)
//   q4p_row16                          sixteen F16 values of a weight row: IQ1_S and IQ2_XXS through a three-entry
//                                      LUT of pre-converted F16 values (8 values per lattice lookup), Q8_0 through
//                                      one conversion per value, every other type through the canonical
//                                      q4k_row_to_f16 (the tested decoder)
//   q4p_row_absmax                     a power-of-two row scale's bound from the blocks' scale fields (a second full
//                                      decode of the row for the types it does not know), so a body that only needs
//                                      an upper bound pays no decode
//
// Numerics: the values are the decoder's (exact), the LUT holds F16 conversions of three exact products; the scales
// are exact powers of two that the epilogues divide out, so a bound that is not tight changes no value (an F16
// conversion of v * 2^-e keeps its 11-bit significand as long as it does not reach the subnormal range).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the quant block formats and the per-block scales are
// 4.1's and 4.3's. The code here is written for this engine.

#pragma once

#include "q4k_pfil.h"

#include "q4k_mma_amd.h"  // Q4_MMA_AMD_WMMA, Q4_MMA_AMD_RK / _STRIDE, the operand types

#if defined(Q4_MMA_AMD_WMMA)

// Fast branchless FP32 -> FP16 conversion for finite scaled values on AMD HIP (1 hardware v_cvt_f16_f32 / v_pack_b32_f16)
typedef _Float16 q4_amd_h2 __attribute__((ext_vector_type(2)));

Q4_DEV uint16_t q4p_f16_fast(float f) {
    return __builtin_bit_cast(uint16_t, (_Float16) f);
}

Q4_DEV uint32_t q4p_pack_h2_amd(float a, float b) {
    const q4_amd_h2 h = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, h);
}

// three F16 values in one 64-bit word (value i at bit 16 i): a lattice entry's three possible values
Q4_DEV uint64_t q4p_lut3(float a, float b, float c) {
    return (uint64_t) q4p_f16_fast(a) | ((uint64_t) q4p_f16_fast(b) << 16) | ((uint64_t) q4p_f16_fast(c) << 32);
}

// IQ1_S: the eight values of a lattice entry n (its nibbles are grid + 1 = 0, 1, 2; values 0 .. 3 the low nibbles
// of its bytes, 4 .. 7 the high ones) under the three values of lut, as four words (eight F16)
Q4_DEV void q4p_iq1_8(uint32_t n, uint64_t lut, uint32_t * o) {
    Q4_UNROLL
    for (int p = 0; p < 4; ++p) {
        const int      s0 = 16 * (p & 1) + 4 * (p >> 1);
        const uint32_t n0 = (n >> s0) & 3u, n1 = (n >> (s0 + 8)) & 3u;
        o[p]              = ((uint32_t) (lut >> (16 * n0)) & 0xFFFFu) | (((uint32_t) (lut >> (16 * n1)) & 0xFFFFu) << 16);
    }
}

// IQ2_XXS: the eight values of a lattice entry g (a byte is its value: 8, 25 or 43; the high nibble is the bucket)
// under the three values of lut, sg the entry's eight sign bits (q4d_sign's), as four words
Q4_DEV void q4p_iq2_8(uint64_t g, uint32_t sg, uint64_t lut, uint32_t * o) {
    Q4_UNROLL
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (uint32_t) (g >> (16 * p)) & 0x30u, b1 = (uint32_t) (g >> (16 * p + 8)) & 0x30u;
        const uint32_t h0 = ((uint32_t) (lut >> b0) & 0xFFFFu) ^ (((sg >> (2 * p)) & 1u) << 15);
        const uint32_t h1 = ((uint32_t) (lut >> b1) & 0xFFFFu) ^ (((sg >> (2 * p + 1)) & 1u) << 15);
        o[p]              = h0 | (h1 << 16);
    }
}

// sixteen F16 values of a weight row into dst: values k0 .. k0 + nv - 1 of the row (k0 % 8 == 0, nv <= 16) scaled by
// s, the rest of dst zero (the round's last step may be short)
template <uint32_t TYPE>
Q4_DEV void q4p_row16(const uint8_t * row, int k0, int nv, float s, uint16_t * dst) {
    uint32_t * o = (uint32_t *) dst;
    if (nv < 16) {
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            o[i] = 0;
        }
        if (nv <= 0) {
            return;
        }
        q4k_row_to_f16<TYPE>(row, k0, k0 + nv, s, dst);  // the short tail: the canonical decoder, value by value
        return;
    }
    if constexpr (TYPE == q4::T_IQ1_S) {
        const int      ib  = (k0 >> 5) & 7, half = (k0 >> 4) & 1;  // the block's 32-value sub-block, its first or second 16
        const uint8_t * b   = row + (uint64_t) (k0 >> 8) * 50;
        const float    d    = q4d_f16(q4d_le16(b)) * s;
        const uint32_t h    = q4d_le16(b + 34 + 2 * ib);
        const float    dl   = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
        const float    dd   = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const uint64_t lut  = q4p_lut3(dl * (-1.0f + dd), dl * (0.0f + dd), dl * (1.0f + dd));
        uint32_t       g[8];
        Q4_UNROLL
        for (int e = 0; e < 2; ++e) {
            const int      l = 2 * half + e;
            const uint32_t n = mq::packed.ternaryPairs[(uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];
            q4p_iq1_8(n, lut, g + 4 * e);
        }
        Q4_UNROLL
        for (int e = 0; e < 2; ++e) {
            *(uint4 *) (o + 4 * e) = make_uint4(g[4 * e], g[4 * e + 1], g[4 * e + 2], g[4 * e + 3]);
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int      ib   = (k0 >> 5) & 7, half = (k0 >> 4) & 1;
        const uint8_t * b    = row + (uint64_t) (k0 >> 8) * 66;
        const float    d    = q4d_f16(q4d_le16(b)) * s;
        const uint32_t aux  = q4d_le32(b + 2 + 8 * ib + 4);
        const float    db   = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint64_t lut  = q4p_lut3(db * 8.0f, db * 25.0f, db * 43.0f);
        uint32_t       g[8];
        Q4_UNROLL
        for (int e = 0; e < 2; ++e) {
            const int      l    = 2 * half + e;
            const uint64_t grid = mq::grids.twoRows256[b[2 + 8 * ib + l]];
            q4p_iq2_8(grid, mq::signs.evenMask[(aux >> (7 * l)) & 127u], lut, g + 4 * e);
        }
        Q4_UNROLL
        for (int e = 0; e < 2; ++e) {
            *(uint4 *) (o + 4 * e) = make_uint4(g[4 * e], g[4 * e + 1], g[4 * e + 2], g[4 * e + 3]);
        }
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const uint8_t * b = row + (uint64_t) (k0 >> 5) * 34;
        const float     d = q4d_f16(q4d_le16(b)) * s;
        const int8_t *  q = (const int8_t *) (b + 2 + (k0 & 31));
        Q4_UNROLL
        for (int p = 0; p < 8; ++p) {
            o[p] = (uint32_t) q4_f32_to_f16(d * (float) q[2 * p]) |
                   ((uint32_t) q4_f32_to_f16(d * (float) q[2 * p + 1]) << 16);
        }
    } else {
        q4k_row_to_f16<TYPE>(row, k0, k0 + 16, s, dst);
    }
}

// an upper bound of the row's largest |value| from the blocks' own scale fields: the power-of-two scale the caller
// makes from it is divided out exactly, so a bound that is not tight changes no value (the types it does not know
// run the canonical q4k_row_absmax4)
template <uint32_t TYPE>
Q4_DEV float q4p_row_absmax(const uint8_t * row, int n) {
    if constexpr (TYPE == q4::T_IQ1_S) {
        float m = 0.0f;
        for (int kb = 0; kb * 256 < n; ++kb) {
            const uint8_t * b = row + (uint64_t) kb * 50;
            const float     d = q4_f16_to_f32(q4d_le16(b));
            Q4_UNROLL
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t h = q4d_le16(b + 34 + 2 * ib);
                m                = q4_max(m, d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * (1.0f + mq::ternaryShift));
            }
        }
        return m;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        float m = 0.0f;
        for (int kb = 0; kb * 256 < n; ++kb) {
            const uint8_t * b = row + (uint64_t) kb * 66;
            const float     d = q4_f16_to_f32(q4d_le16(b));
            Q4_UNROLL
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = q4d_le32(b + 2 + 8 * ib + 4);
                m                  = q4_max(m, d * (0.5f + (float) (aux >> 28)) * 0.25f * 43.0f);
            }
        }
        return m;
    } else if constexpr (TYPE == q4::T_Q8_0) {
        float m = 0.0f;
        for (int kb = 0; kb * 32 < n; ++kb) {
            m = q4_max(m, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) kb * 34))) * 127.0f);
        }
        return m;
    }
    return q4_max(q4_max(q4k_row_absmax4<TYPE>(row, n, 0), q4k_row_absmax4<TYPE>(row, n, 1)),
                  q4_max(q4k_row_absmax4<TYPE>(row, n, 2), q4k_row_absmax4<TYPE>(row, n, 3)));
}

// the matrix unit of this target: c += a . b (16 x 16 x 16, F16 in, F32 sums); gfx12's builtin takes the lane's
// half of the operands' 16 values
Q4_DEV q4_wmma_f8 q4p_mma(q4_wmma_h16 a, q4_wmma_h16 b, q4_wmma_f8 c, int hi) {
#    if Q4_MMA_AMD_WMMA == 12
    q4_wmma_h8 aa, bb;
    const int  k0 = 8 * hi;  // this lane's half of the operands' 16 values
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#    else
    (void) hi;  // gfx11 takes both halves from the same 16 values
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#    endif
}

// the row of a lane's result value i (hi: the lane's half of the wave, l / 16)
Q4_DEV int q4p_mma_row(int i, int hi) {
#    if Q4_MMA_AMD_WMMA == 12
    return 8 * hi + i;
#    else
    return 2 * i + hi;
#    endif
}

// the staged tile's 16 values of a row / column at K step k, as the operand type
Q4_DEV q4_wmma_h16 q4p_frag(const uint16_t * p) {
    q4_wmma_h16 r;
    __builtin_memcpy(&r, p, sizeof(r));
    return r;
}

// Native per-lane operand fragment for wave32 WMMA: 16 halfs on gfx11, 8 halfs on gfx12 (saves 8 VGPRs/frag on RDNA4)
#    if Q4_MMA_AMD_WMMA == 12
typedef q4_wmma_h8 q4_wmma_frag;
#    else
typedef q4_wmma_h16 q4_wmma_frag;
#    endif

// Load a 16-half K-slice from a 32-half-stride XOR-swizzled LDS panel: chunk c = ((ks >> 3) + sub) ^ ((r >> 1) & 3)
Q4_DEV q4_wmma_frag q4p_frag_swz32(const uint16_t * sm, int r, int ks, int hi) {
    const int swz = (r >> 1) & 3;
    const int c0  = (ks >> 3);
#    if Q4_MMA_AMD_WMMA == 12
    q4_wmma_frag res;
    __builtin_memcpy(&res, sm + (size_t) r * 32u + (size_t) (((c0 + hi) ^ swz) * 8), sizeof(res));
    return res;
#    else
    (void) hi;
    uint32_t tmp[8];
    __builtin_memcpy(tmp, sm + (size_t) r * 32u + (size_t) ((c0 ^ swz) * 8), 16);
    __builtin_memcpy(tmp + 4, sm + (size_t) r * 32u + (size_t) (((c0 + 1) ^ swz) * 8), 16);
    q4_wmma_frag res;
    __builtin_memcpy(&res, tmp, sizeof(res));
    return res;
#    endif
}

// Load a 16-half K-slice from a 64-half-stride XOR-swizzled LDS panel: chunk c = ((ks >> 3) + sub) ^ (r & 7)
Q4_DEV q4_wmma_frag q4p_frag_swz64(const uint16_t * sm, int r, int ks, int hi) {
    const int swz = r & 7;
    const int c0  = ks >> 3;
#    if Q4_MMA_AMD_WMMA == 12
    q4_wmma_frag res;
    __builtin_memcpy(&res, sm + (size_t) r * 64u + (size_t) (((c0 + hi) ^ swz) * 8), sizeof(res));
    return res;
#    else
    (void) hi;
    uint32_t tmp[8];
    __builtin_memcpy(tmp, sm + (size_t) r * 64u + (size_t) ((c0 ^ swz) * 8), 16);
    __builtin_memcpy(tmp + 4, sm + (size_t) r * 64u + (size_t) (((c0 + 1) ^ swz) * 8), 16);
    q4_wmma_frag res;
    __builtin_memcpy(&res, tmp, sizeof(res));
    return res;
#    endif
}

// Load a 16-half K-slice from an arbitrary-stride row-major LDS panel (16 halfs on gfx11, 8 halfs on gfx12)
Q4_DEV q4_wmma_frag q4p_frag_str(const uint16_t * sm, int r, int stride, int ks, int hi) {
#    if Q4_MMA_AMD_WMMA == 12
    q4_wmma_frag res;
    __builtin_memcpy(&res, sm + (size_t) r * (size_t) stride + (size_t) (ks + 8 * hi), sizeof(res));
    return res;
#    else
    (void) hi;
    q4_wmma_frag res;
    __builtin_memcpy(&res, sm + (size_t) r * (size_t) stride + (size_t) ks, sizeof(res));
    return res;
#    endif
}

Q4_DEV q4_wmma_f8 q4p_mma_fast(q4_wmma_frag a, q4_wmma_frag b, q4_wmma_f8 c) {
#    if Q4_MMA_AMD_WMMA == 12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#    else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#    endif
}

#    if Q4_MMA_AMD_WMMA == 12
typedef short q4_wmma_bf16_frag __attribute__((ext_vector_type(8)));
#    else
typedef short q4_wmma_bf16_frag __attribute__((ext_vector_type(16)));
#    endif

Q4_DEV q4_wmma_f8 q4p_mma_bf16(q4_wmma_frag a, q4_wmma_frag b, q4_wmma_f8 c) {
    const q4_wmma_bf16_frag ba = __builtin_bit_cast(q4_wmma_bf16_frag, a);
    const q4_wmma_bf16_frag bb = __builtin_bit_cast(q4_wmma_bf16_frag, b);
#    if Q4_MMA_AMD_WMMA == 12
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ba, bb, c);
#    else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ba, bb, c);
#    endif
}

#endif  // Q4_MMA_AMD_WMMA
