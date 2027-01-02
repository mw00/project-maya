// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_exl3_fast.h - High-speed clean-room EXL3 GPU kernels (1.5..8.0 bpw) for
// ds4 & glm53 (H6): dequant, bandwidth-bound 16-lane/row GEMV (0 spills,
// >= 80% memory-bandwidth ceiling), and multi-token register-tiled GEMM.
//
// Written strictly against q4_gpu.h for CUDA (sm_70/80/86/120), HIP, SYCL, Metal,
// and Q4_GPU_EMU.
#pragma once

#include "q4_gpu.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

#include <cstdint>

constexpr int q4k_exl3f_nt = 256;

struct q4a_exl3_fast {
    const uint8_t * w       = nullptr;  // [n_out, (n_in/256) * tile_bytes(bits_x2)]
    const float *   x       = nullptr;  // [T, n_in] FP32 activations (GEMV/GEMM)
    float *         y       = nullptr;  // [T, n_out] (GEMV/GEMM) or [n_out, n_in] (dequant)
    uint32_t        T       = 1u;
    uint32_t        n_out   = 0u;
    uint32_t        n_in    = 0u;       // multiple of 256
    uint32_t        bits_x2 = 8u;       // 3, 4, 5, 6, 7, 8, 10, 12, 16
};

Q4_HD size_t q4k_exl3f_tile_bytes(uint32_t bits_x2) {
    return 4u + (size_t) bits_x2 * 16u;
}

Q4_DEV uint32_t q4k_exl3_ldg_u32(const uint32_t *p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __ldg(p);
#else
    return *p;
#endif
}

Q4_DEV float q4k_exl3_ldg_f32(const float *p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __ldg(p);
#else
    return *p;
#endif
}

Q4_DEV float4 q4k_exl3_ldg_f4(const float4 *p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __ldg(p);
#else
    return *p;
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// #2008: Coherent 256-bit global load on Blackwell (sm_120+) for 32-byte aligned pre-rotated
// activation tiles (emits LDG.E.ENL2.256, halving load instructions vs 2x float4).
Q4_DEV void q4k_exl3_ld256_u32(const void *p, uint4 &lo, uint4 &hi) {
    asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(p));
}
#endif

Q4_DEV void q4k_exl3_load_f32x8(const float *p, float4 &lo, float4 &hi) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if (((uintptr_t) p & 31u) == 0u) {
        uint4 u0, u1;
        q4k_exl3_ld256_u32(p, u0, u1);
        lo.x = __uint_as_float(u0.x); lo.y = __uint_as_float(u0.y);
        lo.z = __uint_as_float(u0.z); lo.w = __uint_as_float(u0.w);
        hi.x = __uint_as_float(u1.x); hi.y = __uint_as_float(u1.y);
        hi.z = __uint_as_float(u1.z); hi.w = __uint_as_float(u1.w);
        return;
    }
#endif
    if (((uintptr_t) p & 15u) == 0u) {
        lo = q4k_exl3_ldg_f4(reinterpret_cast<const float4 *>(p));
        hi = q4k_exl3_ldg_f4(reinterpret_cast<const float4 *>(p + 4));
    } else {
        lo.x = q4k_exl3_ldg_f32(p + 0); lo.y = q4k_exl3_ldg_f32(p + 1);
        lo.z = q4k_exl3_ldg_f32(p + 2); lo.w = q4k_exl3_ldg_f32(p + 3);
        hi.x = q4k_exl3_ldg_f32(p + 4); hi.y = q4k_exl3_ldg_f32(p + 5);
        hi.z = q4k_exl3_ldg_f32(p + 6); hi.w = q4k_exl3_ldg_f32(p + 7);
    }
}

Q4_DEV uint32_t q4k_exl3f_read_bits(const uint8_t *bits, uint32_t bit_off, uint32_t width) {
    const uint32_t bp    = bit_off >> 3;
    const uint32_t shift = bit_off & 7u;
    uint32_t v = (uint32_t) bits[bp];
    if (shift + width > 8u) {
        v |= ((uint32_t) bits[bp + 1u]) << 8;
    }
    return (v >> shift) & ((1u << width) - 1u);
}

Q4_DEV float q4k_exl3f_decode_elem(const uint8_t *bits, uint32_t idx, uint32_t bits_x2) {
    uint32_t w = bits_x2 >> 1;
    uint32_t bit_off = 0u;
    if ((bits_x2 & 1u) == 0u) {
        bit_off = idx * w;
    } else {
        const uint32_t w_lo = w;
        const uint32_t w_hi = w_lo + 1u;
        if (idx < 128u) {
            w       = w_lo;
            bit_off = idx * w_lo;
        } else {
            w       = w_hi;
            bit_off = 128u * w_lo + (idx - 128u) * w_hi;
        }
    }
    const uint32_t code = q4k_exl3f_read_bits(bits, bit_off, w);
    const float    half = 0.5f * (float) ((1u << w) - 1u);
    return ((float) code - half) / half;
}

Q4_DEV float q4k_exl3f_sign(uint16_t salt, uint32_t idx) {
    uint32_t h = ((uint32_t) salt * 2654435761u) ^ (idx * 2246822519u);
    h ^= (h >> 13);
    return (h & 1u) != 0u ? -1.0f : 1.0f;
}

// In-place 16x16 separable Walsh-Hadamard transform on 256-float LDS tile (256 threads).
template <int NT>
Q4_DEV void q4k_exl3f_inv_hadamard_2d(const q4_item & it, float *tile, uint16_t salt) {
    static_assert(NT == 256, "q4k_exl3f_inv_hadamard_2d: NT must be 256");
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t r   = tid >> 4;
    const uint32_t c   = tid & 15u;

    // Row 16-pt FWHT across lanes [0..15] inside each aligned group of 16 lanes!
    float v = tile[tid];
    q4_sync(it);  // ensure all warps finish reading tile[] before transposed write
    Q4_UNROLL
    for (int s = 1; s < 16; s <<= 1) {
        const float o = q4_shfl_xor(it, v, s);
        v = ((c & (uint32_t) s) == 0u) ? (v + o) : (o - v);
    }
    tile[c * 16u + r] = v * 0.25f;  // transpose into LDS for coalesced column pass
    q4_sync(it);

    // Column 16-pt FWHT (now contiguous along rows after transpose)
    v = tile[tid];
    q4_sync(it);  // ensure all warps finish reading transposed tile[] before final write
    Q4_UNROLL
    for (int s = 1; s < 16; s <<= 1) {
        const float o = q4_shfl_xor(it, v, s);
        v = ((c & (uint32_t) s) == 0u) ? (v + o) : (o - v);
    }
    // Transpose back & apply post sign-flip
    const uint32_t orig_idx = c * 16u + r;
    tile[orig_idx] = (v * 0.25f) * q4k_exl3f_sign(salt, orig_idx);
    q4_sync(it);
}

// ------------------------------------------------------------------------------------------------
// 1. Dequantization Kernel: 1 work-group (256 threads) per 256-element tile
// ------------------------------------------------------------------------------------------------

Q4_HD size_t q4a_exl3f_dequant_lds() {
    return 256u * sizeof(float);
}

template <int NT>
Q4_DEV void q4k_exl3_fast_dequant(const q4_item & it, unsigned char * lds, const q4a_exl3_fast a) {
    static_assert(NT == 256, "q4k_exl3_fast_dequant: NT must be 256");
    float * tile = q4_lds_take<float>(lds, 256u);

    const uint32_t nt  = a.n_in / 256u;
    const uint32_t ti  = (uint32_t) it.bx();
    const uint32_t row = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (ti >= nt || row >= a.n_out) return;

    const size_t tb = q4k_exl3f_tile_bytes(a.bits_x2);
    const uint8_t * tp = a.w + ((size_t) row * (size_t) nt + (size_t) ti) * tb;
    const uint16_t sc_h  = (uint16_t) tp[0] | ((uint16_t) tp[1] << 8);
    const uint16_t flags = (uint16_t) tp[2] | ((uint16_t) tp[3] << 8);
    const float    sc    = q4_f16_to_f32(sc_h);
    const bool     had   = (flags & 1u) != 0u;
    const uint16_t salt  = (uint16_t) (flags >> 1);

    const float val = q4k_exl3f_decode_elem(tp + 4, tid, a.bits_x2) * sc;
    if (!had) {
        a.y[(size_t) row * (size_t) a.n_in + (size_t) ti * 256u + (size_t) tid] = val;
        return;
    }
    tile[tid] = val;
    q4_sync(it);
    q4k_exl3f_inv_hadamard_2d<NT>(it, tile, salt);
    a.y[(size_t) row * (size_t) a.n_in + (size_t) ti * 256u + (size_t) tid] = tile[tid];
}

// ------------------------------------------------------------------------------------------------
// 2. High-Speed Bandwidth-Ceiling GEMV / Small-Batch GEMM (16 lanes/row, 0 spills)
//    Specialized fast path for non-Hadamard (direct register-only dot, >= 80% VRAM BW ceiling!)
//    plus full Hadamard-tile path (1 block per output row, LDS 16x16 inverse FWHT).
// ------------------------------------------------------------------------------------------------

template <int NT, int MAX_T>
Q4_DEV void q4k_exl3_fast_gemv_plain(const q4_item & it, unsigned char * /*lds*/, const q4a_exl3_fast a) {
    static_assert(NT == 256, "q4k_exl3_fast_gemv_plain: NT must be 256");
    const uint32_t lane16 = (uint32_t) q4_lane16(it);
    const uint32_t grp16  = (uint32_t) q4_group16(it);
    const uint32_t row    = (uint32_t) it.bx() * 16u + grp16;
    const uint32_t t0     = (uint32_t) it.by() * (uint32_t) MAX_T;
    const uint32_t nt     = a.n_in / 256u;
    const size_t   tb     = q4k_exl3f_tile_bytes(a.bits_x2);
    const size_t   rb     = (size_t) nt * tb;

    float acc[MAX_T];
    Q4_UNROLL
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const uint32_t rem_t = (t0 < a.T) ? (a.T - t0) : 0u;
    const uint32_t n_tok = rem_t < (uint32_t) MAX_T ? rem_t : (uint32_t) MAX_T;

    if (row < a.n_out && n_tok > 0u) {
        const uint8_t * const wrow   = a.w + (size_t) row * rb;
        const float * const   x_base = a.x + (size_t) t0 * (size_t) a.n_in;
        const uint32_t        bx2    = a.bits_x2;

        if (bx2 == 8u) {
            // 4.0 bpw fast coalesced 32-bit path: 32 u32 words per tile (2 u32 words per lane16)
            // Lane l reads w0 = u32[l] (elements 8*l..8*l+7) and w1 = u32[16+l] (128+8*l..128+8*l+7) -> 100% coalesced!
            constexpr float inv4 = 1.0f / 7.5f;
            const uint32_t e0 = lane16 * 8u;
            const uint32_t e1 = 128u + e0;
            for (uint32_t ti = 0; ti < nt; ++ti) {
                const uint32_t * const u32p = reinterpret_cast<const uint32_t *>(wrow + (size_t) ti * tb);
                const float sc = q4_f16_to_f32((uint16_t) (u32p[0] & 0xffffu)) * inv4;
                const uint32_t w0 = u32p[1u + lane16];
                const uint32_t w1 = u32p[17u + lane16];
                const size_t x0 = (size_t) ti * 256u + (size_t) e0;
                const size_t x1 = (size_t) ti * 256u + (size_t) e1;
                Q4_UNROLL
                for (int t = 0; t < MAX_T; ++t) {
                    if ((uint32_t) t < n_tok) {
                        const float * xr0 = x_base + (size_t) t * (size_t) a.n_in + x0;
                        const float * xr1 = x_base + (size_t) t * (size_t) a.n_in + x1;
                        float4 v0a, v0b, v1a, v1b;
                        q4k_exl3_load_f32x8(xr0, v0a, v0b);
                        q4k_exl3_load_f32x8(xr1, v1a, v1b);
                        float s = ((float) ((w0 >> 0)  & 15u) - 7.5f) * v0a.x
                                + ((float) ((w0 >> 4)  & 15u) - 7.5f) * v0a.y
                                + ((float) ((w0 >> 8)  & 15u) - 7.5f) * v0a.z
                                + ((float) ((w0 >> 12) & 15u) - 7.5f) * v0a.w
                                + ((float) ((w0 >> 16) & 15u) - 7.5f) * v0b.x
                                + ((float) ((w0 >> 20) & 15u) - 7.5f) * v0b.y
                                + ((float) ((w0 >> 24) & 15u) - 7.5f) * v0b.z
                                + ((float) ((w0 >> 28) & 15u) - 7.5f) * v0b.w
                                + ((float) ((w1 >> 0)  & 15u) - 7.5f) * v1a.x
                                + ((float) ((w1 >> 4)  & 15u) - 7.5f) * v1a.y
                                + ((float) ((w1 >> 8)  & 15u) - 7.5f) * v1a.z
                                + ((float) ((w1 >> 12) & 15u) - 7.5f) * v1a.w
                                + ((float) ((w1 >> 16) & 15u) - 7.5f) * v1b.x
                                + ((float) ((w1 >> 20) & 15u) - 7.5f) * v1b.y
                                + ((float) ((w1 >> 24) & 15u) - 7.5f) * v1b.z
                                + ((float) ((w1 >> 28) & 15u) - 7.5f) * v1b.w;
                        acc[t] = acc[t] + s * sc;
                    }
                }
            }
        } else if (bx2 == 7u) {
            // 3.5 bpw fast coalesced 32-bit path:
            // First 128 elements @ 3-bit = 48 bytes = 12 u32 words (8 elems = 24 bits -> 16 lanes * 8 elems)
            // Next  128 elements @ 4-bit = 64 bytes = 16 u32 words (16 lanes * 1 u32 word = 8 elems each!)
            constexpr float inv3 = 1.0f / 3.5f;
            constexpr float inv4 = 1.0f / 7.5f;
            const uint32_t e0 = lane16 * 8u;
            const uint32_t e1 = 128u + e0;
            const uint32_t b3_off = lane16 * 3u;  // 24 bits per 8 elements = exact 3 bytes!
            for (uint32_t ti = 0; ti < nt; ++ti) {
                const uint32_t * const u32p = reinterpret_cast<const uint32_t *>(wrow + (size_t) ti * tb);
                const float raw_sc = q4_f16_to_f32((uint16_t) (u32p[0] & 0xffffu));
                const uint8_t * const p3 = reinterpret_cast<const uint8_t *>(u32p + 1) + b3_off;
                const uint32_t bits3 = (uint32_t) p3[0] | ((uint32_t) p3[1] << 8) | ((uint32_t) p3[2] << 16);
                const uint32_t w4    = u32p[13u + lane16];  // 1 (hdr) + 12 (3-bit section) = 13!
                const size_t x0 = (size_t) ti * 256u + (size_t) e0;
                const size_t x1 = (size_t) ti * 256u + (size_t) e1;
                Q4_UNROLL
                for (int t = 0; t < MAX_T; ++t) {
                    if ((uint32_t) t < n_tok) {
                        const float * xr0 = x_base + (size_t) t * (size_t) a.n_in + x0;
                        const float * xr1 = x_base + (size_t) t * (size_t) a.n_in + x1;
                        float4 v0a, v0b, v1a, v1b;
                        q4k_exl3_load_f32x8(xr0, v0a, v0b);
                        q4k_exl3_load_f32x8(xr1, v1a, v1b);
                        const float s3 = ((float) ((bits3 >> 0)  & 7u) - 3.5f) * v0a.x
                                       + ((float) ((bits3 >> 3)  & 7u) - 3.5f) * v0a.y
                                       + ((float) ((bits3 >> 6)  & 7u) - 3.5f) * v0a.z
                                       + ((float) ((bits3 >> 9)  & 7u) - 3.5f) * v0a.w
                                       + ((float) ((bits3 >> 12) & 7u) - 3.5f) * v0b.x
                                       + ((float) ((bits3 >> 15) & 7u) - 3.5f) * v0b.y
                                       + ((float) ((bits3 >> 18) & 7u) - 3.5f) * v0b.z
                                       + ((float) ((bits3 >> 21) & 7u) - 3.5f) * v0b.w;
                        const float s4 = ((float) ((w4 >> 0)  & 15u) - 7.5f) * v1a.x
                                       + ((float) ((w4 >> 4)  & 15u) - 7.5f) * v1a.y
                                       + ((float) ((w4 >> 8)  & 15u) - 7.5f) * v1a.z
                                       + ((float) ((w4 >> 12) & 15u) - 7.5f) * v1a.w
                                       + ((float) ((w4 >> 16) & 15u) - 7.5f) * v1b.x
                                       + ((float) ((w4 >> 20) & 15u) - 7.5f) * v1b.y
                                       + ((float) ((w4 >> 24) & 15u) - 7.5f) * v1b.z
                                       + ((float) ((w4 >> 28) & 15u) - 7.5f) * v1b.w;
                        acc[t] = acc[t] + (s3 * inv3 + s4 * inv4) * raw_sc;
                    }
                }
            }
        } else {
            // General arbitrary-bpw path (1.5, 2.0, 2.5, 3.0, 5.0, 6.0, 8.0 bpw)
            const bool     even   = (bx2 & 1u) == 0u;
            const uint32_t w_lo   = bx2 >> 1;
            const uint32_t w_hi   = w_lo + 1u;
            const float    h_lo   = 0.5f * (float) ((1u << w_lo) - 1u);
            const float    inv_lo = 1.0f / h_lo;
            const float    h_hi   = even ? h_lo   : (0.5f * (float) ((1u << w_hi) - 1u));
            const float    inv_hi = even ? inv_lo : (1.0f / h_hi);
            const uint32_t off_hi = 128u * w_lo;

            const uint32_t e0       = lane16 * 16u;
            const uint32_t w_use    = (even || e0 < 128u) ? w_lo : w_hi;
            const float    inv_use  = (even || e0 < 128u) ? inv_lo : inv_hi;
            const float    h_use    = (even || e0 < 128u) ? h_lo : h_hi;
            const uint32_t bit_base = (even || e0 < 128u) ? (e0 * w_lo) : (off_hi + (e0 - 128u) * w_hi);
            const uint32_t mask_use = (1u << w_use) - 1u;

            for (uint32_t ti = 0; ti < nt; ++ti) {
                const uint8_t * const tp   = wrow + (size_t) ti * tb;
                const uint16_t        sc_h = (uint16_t) tp[0] | ((uint16_t) tp[1] << 8);
                const float           sc   = q4_f16_to_f32(sc_h) * inv_use;
                const uint8_t * const bp   = tp + 4 + (bit_base >> 3);
                uint32_t              bpos = bit_base & 7u;

                float loc[MAX_T];
                Q4_UNROLL
                for (int t = 0; t < MAX_T; ++t) loc[t] = 0.0f;

                Q4_UNROLL
                for (uint32_t k = 0; k < 16u; ++k) {
                    const uint32_t bi = bpos >> 3;
                    const uint32_t sh = bpos & 7u;
                    uint32_t word = (uint32_t) bp[bi];
                    if (sh + w_use > 8u) word |= ((uint32_t) bp[bi + 1u]) << 8;
                    const float wv = (float) ((word >> sh) & mask_use) - h_use;
                    bpos += w_use;
                    const size_t x_col = (size_t) ti * 256u + (size_t) e0 + (size_t) k;
                    Q4_UNROLL
                    for (int t = 0; t < MAX_T; ++t) {
                        if ((uint32_t) t < n_tok) {
                            loc[t] = loc[t] + wv * x_base[(size_t) t * (size_t) a.n_in + x_col];
                        }
                    }
                }
                Q4_UNROLL
                for (int t = 0; t < MAX_T; ++t) {
                    if ((uint32_t) t < n_tok) acc[t] = acc[t] + loc[t] * sc;
                }
            }
        }
    }

    Q4_UNROLL
    for (int t = 0; t < MAX_T; ++t) {
        const float tot = q4_sum16(it, acc[t]);
        if (row < a.n_out && lane16 == 0u && (uint32_t) t < n_tok) {
            a.y[(size_t) (t0 + (uint32_t) t) * (size_t) a.n_out + (size_t) row] = tot;
        }
    }
}

// Hadamard-aware GEMV/GEMM: 1 block (256 threads) per output row, performs inverse 16x16 FWHT in LDS.
Q4_HD size_t q4a_exl3f_had_gemm_lds() {
    return (256u + (size_t) Q4_RED_FLOATS(q4k_exl3f_nt)) * sizeof(float);
}

template <int NT, int MAX_T>
Q4_DEV void q4k_exl3_fast_gemv_had(const q4_item & it, unsigned char * lds, const q4a_exl3_fast a) {
    static_assert(NT == 256, "q4k_exl3_fast_gemv_had: NT must be 256");
    float * tile = q4_lds_take<float>(lds, 256u);
    float * red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const uint32_t row = (uint32_t) it.bx();
    const uint32_t t0  = (uint32_t) it.by() * (uint32_t) MAX_T;
    const uint32_t tid = (uint32_t) it.tid();
    if (row >= a.n_out || t0 >= a.T) return;

    const uint32_t nt = a.n_in / 256u;
    const size_t   tb = q4k_exl3f_tile_bytes(a.bits_x2);
    const size_t   rb = (size_t) nt * tb;
    const uint8_t * const wrow   = a.w + (size_t) row * rb;
    const float * const   x_base = a.x + (size_t) t0 * (size_t) a.n_in;
    const uint32_t rem_t = a.T - t0;
    const uint32_t n_tok = rem_t < (uint32_t) MAX_T ? rem_t : (uint32_t) MAX_T;

    float acc[MAX_T];
    Q4_UNROLL
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (uint32_t ti = 0; ti < nt; ++ti) {
        const uint8_t * const tp    = wrow + (size_t) ti * tb;
        const uint16_t        sc_h  = (uint16_t) tp[0] | ((uint16_t) tp[1] << 8);
        const uint16_t        flags = (uint16_t) tp[2] | ((uint16_t) tp[3] << 8);
        const float           sc    = q4_f16_to_f32(sc_h);
        const bool            had   = (flags & 1u) != 0u;
        const uint16_t        salt  = (uint16_t) (flags >> 1);

        float wv = q4k_exl3f_decode_elem(tp + 4, tid, a.bits_x2) * sc;
        if (had) {
            tile[tid] = wv;
            q4_sync(it);
            q4k_exl3f_inv_hadamard_2d<NT>(it, tile, salt);
            wv = tile[tid];
        }
        const size_t x_col = (size_t) ti * 256u + (size_t) tid;
        Q4_UNROLL
        for (int t = 0; t < MAX_T; ++t) {
            if ((uint32_t) t < n_tok) {
                acc[t] = acc[t] + wv * x_base[(size_t) t * (size_t) a.n_in + x_col];
            }
        }
    }

    Q4_UNROLL
    for (int t = 0; t < MAX_T; ++t) {
        const float tot = q4_block_sum16<NT>(it, acc[t], red);
        q4_sync(it);
        if (tid == 0u && (uint32_t) t < n_tok) {
            a.y[(size_t) (t0 + (uint32_t) t) * (size_t) a.n_out + (size_t) row] = tot;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 3. Public EXL3 Trellis Safetensors Kernels (H40d):
//    - q4k_exl3_trellis_had128<128>: pre-scale + Had128 + FP16 round (mode 0) or
//      Had128 + post-scale + optional alpha/accumulate (mode 1).
//    - q4k_exl3_trellis_mm<256, BT>: 16x16 trellis tile matmul supporting mul1/mcg/3inst
//      and all EXL3 bitrates (k2 in {2,3,4,5,6,7,8,10,12,14,16}), 0B register spills.
// ------------------------------------------------------------------------------------------------

struct q4a_exl3_trellis {
    const uint32_t * trellis    = nullptr;  // [K/16, N/16, 4*k2] little-endian uint32 words
    const uint16_t * scales     = nullptr;  // FP16[dim] suh (mode 0) or svh (mode 1)
    const float *    x          = nullptr;
    float *          y          = nullptr;
    uint32_t         T          = 1u;
    uint32_t         K          = 0u;       // dim for had128, n_in for mm (multiple of 128)
    uint32_t         N          = 0u;       // n_out for mm (multiple of 128)
    uint32_t         ldx        = 0u;
    uint32_t         ldy        = 0u;
    uint32_t         k2         = 8u;       // 2 * bpw (e.g. 6, 7, 8, 12)
    uint32_t         codebook   = 2u;       // 0=3inst, 1=mcg, 2=mul1
    uint32_t         mode       = 0u;       // had128: 0=pre(suh+Had128+f16), 1=post(Had128+svh), 2=post+accum
    float            alpha      = 1.0f;     // post scale or accumulate weight
};

Q4_DEV uint32_t q4k_exl3_fshr(uint32_t lo_w, uint32_t hi_w, uint32_t sh) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __funnelshift_r(lo_w, hi_w, sh);
#else
    return (lo_w >> sh) | ((sh == 0u) ? 0u : (hi_w << (32u - sh)));
#endif
}

Q4_DEV uint32_t q4k_exl3_fshl(uint32_t lo_w, uint32_t hi_w, uint32_t sh) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __funnelshift_l(lo_w, hi_w, sh);
#else
    return (hi_w << sh) | ((sh == 0u) ? 0u : (lo_w >> (32u - sh)));
#endif
}

Q4_DEV uint32_t q4k_exl3_sum_u8x4(uint32_t x) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t s;
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 0;" : "=r"(s) : "r"(x));
    return s;
#else
    const uint32_t p = (x & 0x00ff00ffu) + ((x >> 8) & 0x00ff00ffu);
    return (p & 0xffffu) + (p >> 16);
#endif
}

template <bool CB_MUL1>
Q4_DEV float q4k_exl3_trellis_cb_decode_t(uint32_t state16, uint32_t codebook) {
    const uint32_t st = state16 & 0xffffu;
    if constexpr (CB_MUL1) {
        (void) codebook;
        const uint32_t sum = q4k_exl3_sum_u8x4(st * 0x83DCD12Du);
        return q4_fma((float) sum, 0.00676727294921875f, -3.453125f);
    } else {
        if (codebook == 2u) {
            const uint32_t sum = q4k_exl3_sum_u8x4(st * 0x83DCD12Du);
            return q4_fma((float) sum, 0.00676727294921875f, -3.453125f);
        }
        const uint32_t mul = (codebook == 1u) ? (st * 0xCBAC1FEDu) : (st * 89226354u + 64248484u);
        const uint32_t x   = (mul & 0x8fff8fffu) ^ 0x3b603b60u;
        const float    sum = q4_f16_to_f32((uint16_t) (x & 0xffffu)) + q4_f16_to_f32((uint16_t) (x >> 16));
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        return __half2float(__float2half_rn(sum));
#else
        return q4_f16_to_f32(q4_f32_to_f16(sum));
#endif
    }
}

Q4_DEV float q4k_exl3_trellis_cb_decode(uint32_t state16, uint32_t codebook) {
    return q4k_exl3_trellis_cb_decode_t<false>(state16, codebook);
}

Q4_DEV float q4k_exl3_had128_step(const q4_item & it, float * smem, float v) {
    const uint32_t tid = (uint32_t) it.tid();
    // Stages 1, 2, 4, 8 within 16-lane sub-warp via shuffle.
    Q4_UNROLL
    for (int s = 1; s <= 8; s <<= 1) {
        const float o = q4_shfl_xor(it, v, s);
        v = ((tid & (uint32_t) s) == 0u) ? (v + o) : (o - v);
    }
    smem[tid] = v;
    q4_sync(it);

    // Stages 16, 32, 64 in LDS.
    Q4_UNROLL
    for (int s = 16; s <= 64; s <<= 1) {
        const float a_v = smem[tid];
        const float b_v = smem[tid ^ (uint32_t) s];
        q4_sync(it);
        smem[tid] = ((tid & (uint32_t) s) == 0u) ? (a_v + b_v) : (b_v - a_v);
        q4_sync(it);
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    return smem[tid] * inv_sqrt128;
}

Q4_HD size_t q4a_exl3_trellis_had128_lds() {
    return 128u * sizeof(float);
}

template <int NT>
Q4_DEV void q4k_exl3_trellis_had128(const q4_item & it, unsigned char * lds, const q4a_exl3_trellis a) {
    static_assert(NT == 128, "q4k_exl3_trellis_had128: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);

    const uint32_t blk = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t col = blk * 128u + tid;
    if (t >= a.T) return;
    const bool active = (col < a.K);

    float v = active ? a.x[(size_t) t * (size_t) a.ldx + (size_t) col] : 0.0f;
    if (active && a.mode == 0u && a.scales != nullptr) {
        v = v * q4_f16_to_f32(a.scales[col]);
    }

    float out_v = q4k_exl3_had128_step(it, smem, v);

    if (active) {
        const size_t y_idx = (size_t) t * (size_t) a.ldy + (size_t) col;
        if (a.mode == 0u) {
            a.y[y_idx] = q4_f16_to_f32(q4_f32_to_f16(out_v));
        } else {
            if (a.scales != nullptr) out_v = out_v * q4_f16_to_f32(a.scales[col]);
            if (a.mode == 2u) {
                a.y[y_idx] = q4_fma(a.alpha, out_v, a.y[y_idx]);
            } else {
                a.y[y_idx] = out_v * a.alpha;
            }
        }
    }
}

template <int BT>
Q4_HD size_t q4a_exl3_trellis_mm_lds() {
    return 64u * sizeof(uint32_t) + ((size_t) BT * 16u + 256u) * sizeof(float);
}

template <int NT, int BT>
Q4_DEV void q4k_exl3_trellis_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_trellis a) {
    static_assert(NT == 256, "q4k_exl3_trellis_mm: NT must be 256");
    uint32_t * s_tile = q4_lds_take<uint32_t>(lds, 64u);
    float *    s_x    = q4_lds_take<float>(lds, (size_t) BT * 16u);
    float *    s_out  = q4_lds_take<float>(lds, 256u);

    const uint32_t tc      = (uint32_t) it.bx();
    const uint32_t t0      = (uint32_t) it.by() * (uint32_t) BT;
    const uint32_t p       = (uint32_t) it.tid();
    const uint32_t K_tiles = a.K >> 4;
    const uint32_t N_tiles = a.N >> 4;
    if (tc >= N_tiles || t0 >= a.T) return;

    const uint32_t lane = p >> 3;
    const uint32_t j    = p & 7u;
    const uint32_t r_in = ((lane & 3u) << 1) + (j & 1u) + (((j >> 1) & 1u) << 3);
    const uint32_t c_in = (lane >> 2) + ((j >> 2) << 3);

    const uint32_t W    = a.k2 << 2;
    const uint32_t b1   = (((p + 1u) * a.k2) >> 1) + (a.k2 << 7);
    const uint32_t raw1 = (b1 - 1u) >> 5;
    const uint32_t raw0 = (b1 - 16u) >> 5;
    const uint32_t i1   = (raw1 >= W) ? (raw1 - W) : raw1;
    const uint32_t i0   = (raw0 >= W) ? (raw0 - W) : raw0;
    const uint32_t sh   = ((raw1 + 1u) << 5) - b1;

    float acc[BT];
    Q4_UNROLL
    for (int bt = 0; bt < BT; ++bt) acc[bt] = 0.0f;

    const uint32_t x_load_n = (uint32_t) (BT * 16);
    for (uint32_t ks = 0; ks < K_tiles; ++ks) {
        if (p < W) {
            s_tile[p] = a.trellis[((size_t) ks * (size_t) N_tiles + (size_t) tc) * (size_t) W + (size_t) p];
        }
        if (p < x_load_n) {
            const uint32_t lt = p >> 4;
            const uint32_t lr = p & 15u;
            const uint32_t tg = t0 + lt;
            s_x[p] = (tg < a.T) ? a.x[(size_t) tg * (size_t) a.K + (size_t) (ks << 4) + (size_t) lr] : 0.0f;
        }
        q4_sync(it);

        const uint64_t m  = ((uint64_t) s_tile[i0] << 32) | (uint64_t) s_tile[i1];
        const uint32_t st = (uint32_t) ((m >> sh) & 0xffffu);
        const float    wv = q4k_exl3_trellis_cb_decode(st, a.codebook);
        Q4_UNROLL
        for (int bt = 0; bt < BT; ++bt) {
            acc[bt] = q4_fma(wv, s_x[(uint32_t) bt * 16u + r_in], acc[bt]);
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int bt = 0; bt < BT; ++bt) {
        const uint32_t tg = t0 + (uint32_t) bt;
        if (tg < a.T) {
            s_out[c_in * 16u + r_in] = acc[bt];
            q4_sync(it);
            if (p < 16u) {
                float sum = 0.0f;
                const float * rowp = s_out + p * 16u;
                Q4_UNROLL
                for (int r = 0; r < 16; ++r) sum += rowp[r];
                a.y[(size_t) tg * (size_t) a.N + (size_t) (tc << 4) + (size_t) p] = sum;
            }
            q4_sync(it);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 4. H42c3 High-Throughput EXL3 Trellis Kernels (0B spills on sm_75/86/120):
//    - q4k_exl3_trellis_gemv_warp<128, BT>: 4 warps/block, 1 warp per 16x16 tc tile,
//      register-only accumulators + warp-shuffle reduction (T=1..7 decode / small batch).
//    - q4k_exl3_trellis_mm_tc<256>: 8 warps/block, 32x64 tile using WMMA 16x16x16 FP16->FP32
//      Tensor Cores for T >= 8 batched prefill (8x fewer weight reads + HMMA throughput).
// ------------------------------------------------------------------------------------------------

template <class T>
Q4_DEV T * q4k_exl3_lds_take32(unsigned char *& p, size_t n) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    T * r = reinterpret_cast<T *>(p);
    p += (n * sizeof(T) + 31u) & ~(size_t) 31u;
    return r;
#else
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
#endif
}

template <int NT, int BT>
Q4_HD size_t q4a_exl3_trellis_warp_lds() {
    // (NT/32) warps * 16 output cols * BT tokens for final cross-warp reduction (ZERO LDS used inside ks loop!).
    return (size_t) ((NT / 32) * 16 * BT) * sizeof(float);
}

// High-bandwidth K-parallel register-shuffle EXL3 trellis GEMV/small-batch kernel:
//   - grid.x = N_tiles, NT in {256 (8 warps), 512 (16 warps for small-N T=1 latency hiding)}
//   - All NW warps split K_tiles in parallel with 2-deep software pipelining & ZERO block barriers in loop!
//   - W32 (k2 <= 8) uses 3-shuffle contiguous-word fetch (u0,u1,u2) + 1-cycle funnel shift instead of 16 shuffles!
template <int NT, int BT, bool W32, bool CB_MUL1>
Q4_DEV void q4k_exl3_trellis_gemv_warp_core(const q4_item & it, float * s_red,
                                            const uint32_t * trellis, const float * x_in, float * y_out,
                                            uint32_t T, uint32_t K, uint32_t N, uint32_t k2, uint32_t codebook,
                                            uint32_t tc, uint32_t t0) {
    static_assert(NT == 128 || NT == 256 || NT == 512, "q4k_exl3_trellis_gemv_warp: NT must be 128, 256, or 512");
    constexpr uint32_t NW = (uint32_t) (NT / 32);

    const uint32_t K_tiles = K >> 4;
    const uint32_t N_tiles = N >> 4;
    if (tc >= N_tiles || t0 >= T) return;

    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t w_id  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t q     = lane & 3u;
    const uint32_t g     = lane >> 2;
    const uint32_t W     = k2 << 2;
    const int shfl_base  = (Q4_WARP == 64) ? (int) (tid & 32u) : 0;

    // Both W32 (k2 <= 8 -> 3 consecutive words u0..u2) and W64 (k2 <= 16 -> 4 consecutive words u0..u3)
    // align all 8 elements j=0..7 of one lane by lead_bits with WARP-UNIFORM bit offsets d1..d7 (ZERO metadata array!).
    const uint32_t p_base    = lane << 3;
    const uint32_t b1_0      = (((p_base + 1u) * k2) >> 1) + (k2 << 7);
    const uint32_t b0_start  = b1_0 - 16u;
    const uint32_t raw_base  = b0_start >> 5;
    const uint32_t lead_bits = b0_start & 31u;
    const uint32_t w0_idx    = (raw_base >= W) ? (raw_base - W) : raw_base;
    const uint32_t w1_idx    = (w0_idx + 1u >= W) ? (w0_idx + 1u - W) : (w0_idx + 1u);
    const uint32_t w2_idx    = (w1_idx + 1u >= W) ? (w1_idx + 1u - W) : (w1_idx + 1u);
    const uint32_t w3_idx    = (w2_idx + 1u >= W) ? (w2_idx + 1u - W) : (w2_idx + 1u);

    float acc_lo[BT];
    float acc_hi[BT];
    float x_bias[CB_MUL1 ? BT : 1];
    Q4_UNROLL
    for (int bt = 0; bt < BT; ++bt) {
        acc_lo[bt] = 0.0f;
        acc_hi[bt] = 0.0f;
        if constexpr (CB_MUL1) x_bias[bt] = 0.0f;
    }
    if constexpr (!CB_MUL1) x_bias[0] = 0.0f;

    const uint32_t r0 = q << 1;
    const uint32_t r1 = r0 + 1u;
    const uint32_t r8 = r0 + 8u;
    const uint32_t r9 = r0 + 9u;
    const size_t   row_stride_w = (size_t) N_tiles * (size_t) W;
    const uint32_t * tile_base  = trellis + (size_t) tc * (size_t) W;

    // 2-deep software-pipelined K-tile loop: keep 2 global tile loads in flight per warp!
    uint32_t ks = w_id;
    uint32_t w_lo0 = 0u, w_hi0 = 0u;
    uint32_t w_lo1 = 0u, w_hi1 = 0u;
    if (ks < K_tiles) {
        const uint32_t * src = tile_base + (size_t) ks * row_stride_w;
        w_lo0 = (lane < W) ? q4k_exl3_ldg_u32(src + lane) : 0u;
        w_hi0 = (!W32 && (lane + 32u < W)) ? q4k_exl3_ldg_u32(src + lane + 32u) : 0u;
    }
    const uint32_t ks_init1 = ks + NW;
    if (ks_init1 < K_tiles) {
        const uint32_t * src = tile_base + (size_t) ks_init1 * row_stride_w;
        w_lo1 = (lane < W) ? q4k_exl3_ldg_u32(src + lane) : 0u;
        w_hi1 = (!W32 && (lane + 32u < W)) ? q4k_exl3_ldg_u32(src + lane + 32u) : 0u;
    }

    const uint32_t d1 = ((2u * k2) >> 1) - (k2 >> 1);
    const uint32_t d2 = ((3u * k2) >> 1) - (k2 >> 1);
    const uint32_t d3 = ((4u * k2) >> 1) - (k2 >> 1);
    const uint32_t d4 = ((5u * k2) >> 1) - (k2 >> 1);
    const uint32_t d5 = ((6u * k2) >> 1) - (k2 >> 1);
    const uint32_t d6 = ((7u * k2) >> 1) - (k2 >> 1);
    const uint32_t d7 = ((8u * k2) >> 1) - (k2 >> 1);

    for (; ks < K_tiles; ks += NW) {
        const uint32_t cur_lo = w_lo0;
        const uint32_t cur_hi = w_hi0;
        w_lo0 = w_lo1;
        w_hi0 = w_hi1;
        const uint32_t ks_pf = ks + 2u * NW;
        if (ks_pf < K_tiles) {
            const uint32_t * src_n = tile_base + (size_t) ks_pf * row_stride_w;
            w_lo1 = (lane < W) ? q4k_exl3_ldg_u32(src_n + lane) : 0u;
            w_hi1 = (!W32 && (lane + 32u < W)) ? q4k_exl3_ldg_u32(src_n + lane + 32u) : 0u;
        }

        float x0[BT], x1[BT], x8[BT], x9[BT];
        const size_t k_off = (size_t) (ks << 4);
        Q4_UNROLL
        for (int bt = 0; bt < BT; ++bt) {
            const uint32_t tg = t0 + (uint32_t) bt;
            if (tg < T) {
                const float * xp = x_in + (size_t) tg * (size_t) K + k_off;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (((uintptr_t) xp & 7u) == 0u) {
                    const float2 p0 = __ldg(reinterpret_cast<const float2 *>(xp + r0));
                    const float2 p8 = __ldg(reinterpret_cast<const float2 *>(xp + r8));
                    x0[bt] = p0.x;
                    x1[bt] = p0.y;
                    x8[bt] = p8.x;
                    x9[bt] = p8.y;
                } else
#endif
                {
                    x0[bt] = q4k_exl3_ldg_f32(xp + r0);
                    x1[bt] = q4k_exl3_ldg_f32(xp + r1);
                    x8[bt] = q4k_exl3_ldg_f32(xp + r8);
                    x9[bt] = q4k_exl3_ldg_f32(xp + r9);
                }
            } else {
                x0[bt] = 0.0f;
                x1[bt] = 0.0f;
                x8[bt] = 0.0f;
                x9[bt] = 0.0f;
            }
            if constexpr (CB_MUL1) {
                x_bias[bt] += (x0[bt] + x1[bt]) + (x8[bt] + x9[bt]);
            }
        }

        uint32_t st0, st1, st2, st3, st4, st5, st6, st7;
        if constexpr (W32) {
            // 3 warp shuffles + 2 funnel shifts align all 8 states into (hi32, lo32) with ZERO selects!
            const uint32_t u0   = q4_shfl(it, cur_lo, shfl_base + (int) w0_idx);
            const uint32_t u1   = q4_shfl(it, cur_lo, shfl_base + (int) w1_idx);
            const uint32_t u2   = q4_shfl(it, cur_lo, shfl_base + (int) w2_idx);
            const uint32_t hi32 = q4k_exl3_fshl(u1, u0, lead_bits);
            const uint32_t lo32 = q4k_exl3_fshl(u2, u1, lead_bits);
            st0 = hi32 >> 16;
            st1 = q4k_exl3_fshl(lo32, hi32, d1) >> 16;
            st2 = q4k_exl3_fshl(lo32, hi32, d2) >> 16;
            st3 = q4k_exl3_fshl(lo32, hi32, d3) >> 16;
            st4 = q4k_exl3_fshl(lo32, hi32, d4) >> 16;
            st5 = q4k_exl3_fshl(lo32, hi32, d5) >> 16;
            st6 = q4k_exl3_fshl(lo32, hi32, d6) >> 16;
            st7 = q4k_exl3_fshl(lo32, hi32, d7) >> 16;
        } else {
            // W64 (k2 in 9..16, e.g. 6.0 bpw shared experts): 8 shuffles -> 4 contiguous words -> 3 aligned words!
            auto fetch_w64 = [&](uint32_t wi) -> uint32_t {
                const uint32_t lo = q4_shfl(it, cur_lo, shfl_base + (int) (wi & 31u));
                const uint32_t hi = q4_shfl(it, cur_hi, shfl_base + (int) (wi & 31u));
                return (wi < 32u) ? lo : hi;
            };
            const uint32_t u0 = fetch_w64(w0_idx);
            const uint32_t u1 = fetch_w64(w1_idx);
            const uint32_t u2 = fetch_w64(w2_idx);
            const uint32_t u3 = fetch_w64(w3_idx);
            const uint32_t a0 = q4k_exl3_fshl(u1, u0, lead_bits);
            const uint32_t a1 = q4k_exl3_fshl(u2, u1, lead_bits);
            const uint32_t a2 = q4k_exl3_fshl(u3, u2, lead_bits);
            auto extr = [&](uint32_t d) -> uint32_t {
                return (d < 32u) ? (q4k_exl3_fshl(a1, a0, d) >> 16)
                                 : (q4k_exl3_fshl(a2, a1, d - 32u) >> 16);
            };
            st0 = a0 >> 16;
            st1 = extr(d1);
            st2 = extr(d2);
            st3 = extr(d3);
            st4 = extr(d4);
            st5 = extr(d5);
            st6 = extr(d6);
            st7 = extr(d7);
        }

        if constexpr (CB_MUL1) {
            const float w0 = (float) q4k_exl3_sum_u8x4(st0 * 0x83DCD12Du);
            const float w1 = (float) q4k_exl3_sum_u8x4(st1 * 0x83DCD12Du);
            const float w2 = (float) q4k_exl3_sum_u8x4(st2 * 0x83DCD12Du);
            const float w3 = (float) q4k_exl3_sum_u8x4(st3 * 0x83DCD12Du);
            const float w4 = (float) q4k_exl3_sum_u8x4(st4 * 0x83DCD12Du);
            const float w5 = (float) q4k_exl3_sum_u8x4(st5 * 0x83DCD12Du);
            const float w6 = (float) q4k_exl3_sum_u8x4(st6 * 0x83DCD12Du);
            const float w7 = (float) q4k_exl3_sum_u8x4(st7 * 0x83DCD12Du);
            Q4_UNROLL
            for (int bt = 0; bt < BT; ++bt) {
                acc_lo[bt] = q4_fma(w0, x0[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w1, x1[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w2, x8[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w3, x9[bt], acc_lo[bt]);
                acc_hi[bt] = q4_fma(w4, x0[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w5, x1[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w6, x8[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w7, x9[bt], acc_hi[bt]);
            }
        } else {
            const float w0 = q4k_exl3_trellis_cb_decode_t<false>(st0, codebook);
            const float w1 = q4k_exl3_trellis_cb_decode_t<false>(st1, codebook);
            const float w2 = q4k_exl3_trellis_cb_decode_t<false>(st2, codebook);
            const float w3 = q4k_exl3_trellis_cb_decode_t<false>(st3, codebook);
            const float w4 = q4k_exl3_trellis_cb_decode_t<false>(st4, codebook);
            const float w5 = q4k_exl3_trellis_cb_decode_t<false>(st5, codebook);
            const float w6 = q4k_exl3_trellis_cb_decode_t<false>(st6, codebook);
            const float w7 = q4k_exl3_trellis_cb_decode_t<false>(st7, codebook);
            Q4_UNROLL
            for (int bt = 0; bt < BT; ++bt) {
                acc_lo[bt] = q4_fma(w0, x0[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w1, x1[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w2, x8[bt], acc_lo[bt]);
                acc_lo[bt] = q4_fma(w3, x9[bt], acc_lo[bt]);
                acc_hi[bt] = q4_fma(w4, x0[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w5, x1[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w6, x8[bt], acc_hi[bt]);
                acc_hi[bt] = q4_fma(w7, x9[bt], acc_hi[bt]);
            }
        }
    }

    if constexpr (CB_MUL1) {
        Q4_UNROLL
        for (int bt = 0; bt < BT; ++bt) {
            const float xb = x_bias[bt] * (-3.453125f);
            acc_lo[bt] = q4_fma(acc_lo[bt], 0.00676727294921875f, xb);
            acc_hi[bt] = q4_fma(acc_hi[bt], 0.00676727294921875f, xb);
        }
    }

    // Step 1: Warp-uniform 4-lane reduction across q in {0,1,2,3} (sm_70+ safe), store to s_red.
    Q4_UNROLL
    for (int bt = 0; bt < BT; ++bt) {
        float slo = acc_lo[bt];
        slo = slo + q4_shfl_xor(it, slo, 1);
        slo = slo + q4_shfl_xor(it, slo, 2);
        float shi = acc_hi[bt];
        shi = shi + q4_shfl_xor(it, shi, 1);
        shi = shi + q4_shfl_xor(it, shi, 2);
        if (q == 0u) {
            float * wr = s_red + ((size_t) bt * NW + (size_t) w_id) * 16u;
            wr[g]      = slo;
            wr[g + 8u] = shi;
        }
    }
    q4_sync(it);

    // Step 2: Deterministic fixed-order sum across all NW warps by threads 0..15.
    if (tid < 16u) {
        const size_t col_base = (size_t) (tc << 4) + (size_t) tid;
        Q4_UNROLL
        for (int bt = 0; bt < BT; ++bt) {
            const uint32_t tg = t0 + (uint32_t) bt;
            if (tg < T) {
                float sum = 0.0f;
                const float * bp = s_red + (size_t) bt * NW * 16u + (size_t) tid;
                Q4_UNROLL
                for (uint32_t w = 0; w < NW; ++w) {
                    sum += bp[w * 16u];
                }
                y_out[(size_t) tg * (size_t) N + col_base] = sum;
            }
        }
    }
}

template <int NT, int BT, bool W32, bool CB_MUL1 = false>
Q4_DEV void q4k_exl3_trellis_gemv_warp(const q4_item & it, unsigned char * lds, const q4a_exl3_trellis a) {
    constexpr uint32_t NW = (uint32_t) (NT / 32);
    float * s_red = q4_lds_take<float>(lds, (size_t) (NW * 16u * (uint32_t) BT));
    q4k_exl3_trellis_gemv_warp_core<NT, BT, W32, CB_MUL1>(
        it, s_red, a.trellis, a.x, a.y, a.T, a.K, a.N, a.k2, a.codebook,
        (uint32_t) it.bx(), (uint32_t) it.by() * (uint32_t) BT);
}

Q4_HD size_t q4a_exl3_trellis_tc_lds() {
    // W32 64x64 K=32 uses: s_x[64][40] half (5120B) + s_w[8][16][24] half (6144B) = 11264B (reused for s_out 8192B).
    // W64 32x64 K=16 uses: s_x(1536B) + s_w(3072B) + s_tr(1024B) + s_out(8192B) = 13824B.
    return 14080u;
}

template <int NT, bool W32 = true, bool CB_MUL1 = false>
Q4_DEV void q4k_exl3_trellis_mm_tc(const q4_item & it, unsigned char * lds, const q4a_exl3_trellis a) {
    static_assert(NT == 256, "q4k_exl3_trellis_mm_tc: NT must be 256");
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t wrp     = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wt      = wrp >> 2;        // 0..1
    const uint32_t wn      = wrp & 3u;        // 0..3 (4 output tiles of 16 -> 64 cols)
    const uint32_t tc_base = (uint32_t) it.bx() * 4u;
    const uint32_t K_tiles = a.K >> 4;
    const uint32_t N_tiles = a.N >> 4;
    const uint32_t W       = a.k2 << 2;

    if constexpr (W32) {
        // High-throughput 64x64, K_step=32 WMMA Tensor-Core kernel (0 s_tr LDS, 2 barriers / K=32):
        // Each of the 8 warps decodes 1 of the 8 (2 K-tiles x 4 N-tiles) 16x16 trellis tiles directly in
        // warp registers via 3 shuffles + fshl + dp4a, then computes 4 WMMA 16x16x16 ops (32x16 output)!
        unsigned char * p_lds = lds;
        uint16_t * s_x = q4k_exl3_lds_take32<uint16_t>(p_lds, 64u * 40u);
        uint16_t * s_w = q4k_exl3_lds_take32<uint16_t>(p_lds, 8u * 16u * 24u);

        const uint32_t t0 = (uint32_t) it.by() * 64u;
        const uint32_t q  = lane & 3u;
        const uint32_t g  = lane >> 2;
        const uint32_t r0 = q << 1;
        const uint32_t r1 = r0 + 1u;
        const uint32_t r8 = r0 + 8u;
        const uint32_t r9 = r0 + 9u;
        const uint32_t c_lo = g;
        const uint32_t c_hi = g + 8u;

        const uint32_t p_base    = lane << 3;
        const uint32_t b0_start  = (((p_base + 1u) * a.k2) >> 1) + (a.k2 << 7) - 16u;
        const uint32_t raw_base  = b0_start >> 5;
        const uint32_t lead_bits = b0_start & 31u;
        const uint32_t w0_idx    = (raw_base >= W) ? (raw_base - W) : raw_base;
        const uint32_t w1_idx    = (w0_idx + 1u >= W) ? (w0_idx + 1u - W) : (w0_idx + 1u);
        const uint32_t w2_idx    = (w1_idx + 1u >= W) ? (w1_idx + 1u - W) : (w1_idx + 1u);
        const uint32_t d1 = ((2u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d2 = ((3u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d3 = ((4u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d4 = ((5u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d5 = ((6u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d6 = ((7u * a.k2) >> 1) - (a.k2 >> 1);
        const uint32_t d7 = ((8u * a.k2) >> 1) - (a.k2 >> 1);

        const uint32_t x_row0 = tid >> 3;         // 0..31
        const uint32_t x_row1 = x_row0 + 32u;     // 32..63
        const uint32_t x_col4 = (tid & 7u) << 2;  // 0,4,..,28
        const uint32_t tg0    = t0 + x_row0;
        const uint32_t tg1    = t0 + x_row1;

        const uint32_t w_dk = wt;  // 0..1 (K-tile offset 0 or 1)
        const uint32_t w_ti = wn;  // 0..3 (N-tile offset 0..3)
        const uint32_t tc_l = tc_base + w_ti;
        uint16_t * sw_dst   = s_w + (w_dk * 4u + w_ti) * 16u * 24u;

        wm::fragment<wm::accumulator, 16, 16, 16, float> c0, c1;
        wm::fill_fragment(c0, 0.0f);
        wm::fill_fragment(c1, 0.0f);

        for (uint32_t ks = 0; ks < K_tiles; ks += 2u) {
            // 1. Vectorized load of 64x32 pre-rotated FP32 activations into s_x[64][40]:
            //    on sm_120+ uses 256-bit ld.global.v8.u32 (1 load/thread across all 64 rows x 32 cols).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            if (((uintptr_t) a.x & 31u) == 0u && (a.K & 7u) == 0u) {
                const uint32_t x_row8 = tid >> 2;         // 0..63
                const uint32_t x_col8 = (tid & 3u) << 3;  // 0, 8, 16, 24
                const uint32_t tg8    = t0 + x_row8;
                const size_t   k_off8 = (size_t) (ks << 4) + (size_t) x_col8;
                uint16_t *     dp     = s_x + x_row8 * 40u + x_col8;
                if (tg8 < a.T) {
                    uint4 u0, u1;
                    q4k_exl3_ld256_u32(a.x + (size_t) tg8 * (size_t) a.K + k_off8, u0, u1);
                    dp[0] = q4_f32_to_f16(q4_as_f32(u0.x)); dp[1] = q4_f32_to_f16(q4_as_f32(u0.y));
                    dp[2] = q4_f32_to_f16(q4_as_f32(u0.z)); dp[3] = q4_f32_to_f16(q4_as_f32(u0.w));
                    dp[4] = q4_f32_to_f16(q4_as_f32(u1.x)); dp[5] = q4_f32_to_f16(q4_as_f32(u1.y));
                    dp[6] = q4_f32_to_f16(q4_as_f32(u1.z)); dp[7] = q4_f32_to_f16(q4_as_f32(u1.w));
                } else {
                    dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
                    dp[4] = 0u; dp[5] = 0u; dp[6] = 0u; dp[7] = 0u;
                }
            } else
#endif
            {
                const size_t k_off = (size_t) (ks << 4) + (size_t) x_col4;
                if (tg0 < a.T) {
                    const float4 v0 = q4k_exl3_ldg_f4(reinterpret_cast<const float4 *>(a.x + (size_t) tg0 * (size_t) a.K + k_off));
                    uint16_t * dp0  = s_x + x_row0 * 40u + x_col4;
                    dp0[0] = q4_f32_to_f16(v0.x); dp0[1] = q4_f32_to_f16(v0.y);
                    dp0[2] = q4_f32_to_f16(v0.z); dp0[3] = q4_f32_to_f16(v0.w);
                } else {
                    uint16_t * dp0 = s_x + x_row0 * 40u + x_col4;
                    dp0[0] = 0u; dp0[1] = 0u; dp0[2] = 0u; dp0[3] = 0u;
                }
                if (tg1 < a.T) {
                    const float4 v1 = q4k_exl3_ldg_f4(reinterpret_cast<const float4 *>(a.x + (size_t) tg1 * (size_t) a.K + k_off));
                    uint16_t * dp1  = s_x + x_row1 * 40u + x_col4;
                    dp1[0] = q4_f32_to_f16(v1.x); dp1[1] = q4_f32_to_f16(v1.y);
                    dp1[2] = q4_f32_to_f16(v1.z); dp1[3] = q4_f32_to_f16(v1.w);
                } else {
                    uint16_t * dp1 = s_x + x_row1 * 40u + x_col4;
                    dp1[0] = 0u; dp1[1] = 0u; dp1[2] = 0u; dp1[3] = 0u;
                }
            }

            // 2. Warp-direct trellis load & decode (1 tile per warp, ZERO s_tr LDS, ZERO extra sync!).
            uint32_t cur_lo = 0u;
            if (tc_l < N_tiles && (ks + w_dk) < K_tiles && lane < W) {
                cur_lo = q4k_exl3_ldg_u32(
                    a.trellis + ((size_t) (ks + w_dk) * (size_t) N_tiles + (size_t) tc_l) * (size_t) W + (size_t) lane);
            }
            const uint32_t u0   = q4_shfl(it, cur_lo, (int) w0_idx);
            const uint32_t u1   = q4_shfl(it, cur_lo, (int) w1_idx);
            const uint32_t u2   = q4_shfl(it, cur_lo, (int) w2_idx);
            const uint32_t hi32 = q4k_exl3_fshl(u1, u0, lead_bits);
            const uint32_t lo32 = q4k_exl3_fshl(u2, u1, lead_bits);

            if (tc_l < N_tiles && (ks + w_dk) < K_tiles) {
                sw_dst[r0 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(hi32 >> 16, a.codebook));
                sw_dst[r1 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d1) >> 16, a.codebook));
                sw_dst[r8 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d2) >> 16, a.codebook));
                sw_dst[r9 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d3) >> 16, a.codebook));
                sw_dst[r0 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d4) >> 16, a.codebook));
                sw_dst[r1 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d5) >> 16, a.codebook));
                sw_dst[r8 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d6) >> 16, a.codebook));
                sw_dst[r9 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(q4k_exl3_fshl(lo32, hi32, d7) >> 16, a.codebook));
            } else {
                sw_dst[r0 * 24u + c_lo] = 0u; sw_dst[r1 * 24u + c_lo] = 0u;
                sw_dst[r8 * 24u + c_lo] = 0u; sw_dst[r9 * 24u + c_lo] = 0u;
                sw_dst[r0 * 24u + c_hi] = 0u; sw_dst[r1 * 24u + c_hi] = 0u;
                sw_dst[r8 * 24u + c_hi] = 0u; sw_dst[r9 * 24u + c_hi] = 0u;
            }
            q4_sync(it);

            // 3. 4x WMMA 16x16x16 Tensor Core ops per warp (2 K-tiles x 2 M-tiles, reusing B!).
            Q4_UNROLL
            for (uint32_t dk = 0u; dk < 2u; ++dk) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b_frag;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a0_frag, a1_frag;
                wm::load_matrix_sync(b_frag, reinterpret_cast<const __half *>(s_w + (dk * 4u + wn) * 16u * 24u), 24);
                wm::load_matrix_sync(a0_frag, reinterpret_cast<const __half *>(s_x + (wt * 32u) * 40u + dk * 16u), 40);
                wm::load_matrix_sync(a1_frag, reinterpret_cast<const __half *>(s_x + (wt * 32u + 16u) * 40u + dk * 16u), 40);
                wm::mma_sync(c0, a0_frag, b_frag, c0);
                wm::mma_sync(c1, a1_frag, b_frag, c1);
            }
            q4_sync(it);
        }

        // Reuse lds for s_out[8][256] float (8192 B < 11264 B already allocated).
        unsigned char * p_out = lds;
        float * s_out = q4k_exl3_lds_take32<float>(p_out, 8u * 256u);
        float * w_out = s_out + wrp * 256u;
        const uint32_t tc_w = tc_base + wn;

        wm::store_matrix_sync(w_out, c0, 16, wm::mem_row_major);
        q4_sync(it);
        if (tc_w < N_tiles) {
            const uint32_t col_base = tc_w << 4;
            for (uint32_t o = lane; o < 256u; o += 32u) {
                const uint32_t tg = t0 + wt * 32u + (o >> 4);
                const uint32_t c  = o & 15u;
                if (tg < a.T) a.y[(size_t) tg * (size_t) a.N + (size_t) (col_base + c)] = w_out[o];
            }
        }
        q4_sync(it);
        wm::store_matrix_sync(w_out, c1, 16, wm::mem_row_major);
        q4_sync(it);
        if (tc_w < N_tiles) {
            const uint32_t col_base = tc_w << 4;
            for (uint32_t o = lane; o < 256u; o += 32u) {
                const uint32_t tg = t0 + wt * 32u + 16u + (o >> 4);
                const uint32_t c  = o & 15u;
                if (tg < a.T) a.y[(size_t) tg * (size_t) a.N + (size_t) (col_base + c)] = w_out[o];
            }
        }
        return;
    }

    // General W64 (k2 > 8, e.g. 6.0 bpw) 32x64 WMMA fallback.
    unsigned char * p_lds = lds;
    uint16_t * s_x   = q4k_exl3_lds_take32<uint16_t>(p_lds, 32u * 24u);
    uint16_t * s_w   = q4k_exl3_lds_take32<uint16_t>(p_lds, 4u * 16u * 24u);
    uint32_t * s_tr  = q4k_exl3_lds_take32<uint32_t>(p_lds, 4u * 64u);
    float *    s_out = q4k_exl3_lds_take32<float>(p_lds, 8u * 256u);

    const uint32_t t0      = (uint32_t) it.by() * 32u;

    // Precompute per-thread trellis unpack offsets for position p = tid in [0..255].
    const uint32_t p_lane = tid >> 3;
    const uint32_t p_j    = tid & 7u;
    const uint32_t r_in   = ((p_lane & 3u) << 1) + (p_j & 1u) + (((p_j >> 1) & 1u) << 3);
    const uint32_t c_in   = (p_lane >> 2) + ((p_j >> 2) << 3);
    const uint32_t b1     = (((tid + 1u) * a.k2) >> 1) + (a.k2 << 7);
    const uint32_t raw1   = (b1 - 1u) >> 5;
    const uint32_t raw0   = (b1 - 16u) >> 5;
    const uint32_t i1     = (raw1 >= W) ? (raw1 - W) : raw1;
    const uint32_t i0     = (raw0 >= W) ? (raw0 - W) : raw0;
    const uint32_t sh     = ((raw1 + 1u) << 5) - b1;

    wm::fragment<wm::accumulator, 16, 16, 16, float> c_frag;
    wm::fill_fragment(c_frag, 0.0f);

    const uint32_t tr_ti = tid >> 6;  // 0..3
    const uint32_t tr_wi = tid & 63u; // 0..63

    for (uint32_t ks = 0; ks < K_tiles; ++ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if (((uintptr_t) a.x & 31u) == 0u && (a.K & 7u) == 0u) {
            if (tid < 64u) {
                const uint32_t r8   = tid >> 1;          // 0..31
                const uint32_t c8   = (tid & 1u) << 3;   // 0, 8
                const uint32_t tg8  = t0 + r8;
                const size_t   koff = (size_t) (ks << 4) + (size_t) c8;
                uint16_t *     dp   = s_x + r8 * 24u + c8;
                if (tg8 < a.T) {
                    uint4 u0, u1;
                    q4k_exl3_ld256_u32(a.x + (size_t) tg8 * (size_t) a.K + koff, u0, u1);
                    dp[0] = q4_f32_to_f16(q4_as_f32(u0.x)); dp[1] = q4_f32_to_f16(q4_as_f32(u0.y));
                    dp[2] = q4_f32_to_f16(q4_as_f32(u0.z)); dp[3] = q4_f32_to_f16(q4_as_f32(u0.w));
                    dp[4] = q4_f32_to_f16(q4_as_f32(u1.x)); dp[5] = q4_f32_to_f16(q4_as_f32(u1.y));
                    dp[6] = q4_f32_to_f16(q4_as_f32(u1.z)); dp[7] = q4_f32_to_f16(q4_as_f32(u1.w));
                } else {
                    dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
                    dp[4] = 0u; dp[5] = 0u; dp[6] = 0u; dp[7] = 0u;
                }
            }
        } else
#endif
        {
            const uint32_t x_t0 = tid >> 4;
            const uint32_t x_k  = tid & 15u;
            const uint32_t tg0  = t0 + x_t0;
            const uint32_t tg1  = t0 + x_t0 + 16u;
            const size_t   koff = (size_t) (ks << 4) + (size_t) x_k;
            s_x[x_t0 * 24u + x_k]         = (tg0 < a.T) ? q4_f32_to_f16(q4k_exl3_ldg_f32(a.x + (size_t) tg0 * (size_t) a.K + koff)) : 0u;
            s_x[(x_t0 + 16u) * 24u + x_k] = (tg1 < a.T) ? q4_f32_to_f16(q4k_exl3_ldg_f32(a.x + (size_t) tg1 * (size_t) a.K + koff)) : 0u;
        }

        const uint32_t tc_l = tc_base + tr_ti;
        if (tr_wi < W && tc_l < N_tiles) {
            s_tr[tr_ti * 64u + tr_wi] =
                q4k_exl3_ldg_u32(a.trellis + ((size_t) ks * (size_t) N_tiles + (size_t) tc_l) * (size_t) W + (size_t) tr_wi);
        }
        q4_sync(it);

        Q4_UNROLL
        for (uint32_t ti = 0; ti < 4u; ++ti) {
            const uint32_t tc_c = tc_base + ti;
            uint16_t hval = 0u;
            if (tc_c < N_tiles) {
                const uint32_t * tp = s_tr + ti * 64u;
                const uint32_t   st = q4k_exl3_fshr(tp[i1], tp[i0], sh) & 0xffffu;
                hval                = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st, a.codebook));
            }
            s_w[(ti * 16u + r_in) * 24u + c_in] = hval;
        }
        q4_sync(it);

        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a_frag;
        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b_frag;
        wm::load_matrix_sync(a_frag, reinterpret_cast<const __half *>(s_x + wt * 16u * 24u), 24);
        wm::load_matrix_sync(b_frag, reinterpret_cast<const __half *>(s_w + wn * 16u * 24u), 24);
        wm::mma_sync(c_frag, a_frag, b_frag, c_frag);
        q4_sync(it);
    }

    float * w_out = s_out + wrp * 256u;
    wm::store_matrix_sync(w_out, c_frag, 16, wm::mem_row_major);
    q4_sync(it);

    const uint32_t tc_w = tc_base + wn;
    if (tc_w < N_tiles) {
        const uint32_t col_base = tc_w << 4;
        for (uint32_t o = lane; o < 256u; o += 32u) {
            const uint32_t tg = t0 + wt * 16u + (o >> 4);
            const uint32_t c  = o & 15u;
            if (tg < a.T) {
                a.y[(size_t) tg * (size_t) a.N + (size_t) (col_base + c)] = w_out[o];
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

Q4_HD size_t q4a_exl3_trellis_tc16_lds() {
    // Warp-direct 16x64 WMMA: s_x[16][24] half (768B) + s_w[4][16][24] half (3072B) = 3840B,
    // reused as s_out[4][256] float (4096B) after K-loop (ZERO s_tr LDS, <= 4224B total!).
    return 4224u;
}

// Warp-direct 16x64 WMMA Tensor-Core EXL3 trellis GEMM core (4 warps/block, NT=128, 0B spills).
// Each of the 4 warps decodes 1 of the 4 N-tiles (16x16) directly in warp registers via 3 shuffles
// (W32) or 8 shuffles (W64) + funnel-shift + dp4a with ZERO s_tr LDS and 2 syncs/K-tile!
template <int NT, bool W32, bool CB_MUL1>
Q4_DEV void q4k_exl3_trellis_mm_tc16_core(const q4_item & it, unsigned char * lds,
                                          const uint32_t * trellis, const float * x_in, float * y_out,
                                          uint32_t T, uint32_t K, uint32_t N, uint32_t k2, uint32_t codebook,
                                          uint32_t tc_base, uint32_t t0) {
    static_assert(NT == 128, "q4k_exl3_trellis_mm_tc16_core: NT must be 128");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    unsigned char * p_lds = lds;
    uint16_t * s_x = q4k_exl3_lds_take32<uint16_t>(p_lds, 16u * 24u);
    uint16_t * s_w = q4k_exl3_lds_take32<uint16_t>(p_lds, 4u * 16u * 24u);

    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t wrp     = tid >> 5;   // 0..3 (4 output tiles of 16 -> 64 cols)
    const uint32_t lane    = tid & 31u;
    const uint32_t K_tiles = K >> 4;
    const uint32_t N_tiles = N >> 4;
    const uint32_t W       = k2 << 2;
    const uint32_t tc_l    = tc_base + wrp;
    uint16_t * sw_dst      = s_w + wrp * 16u * 24u;

    const uint32_t q    = lane & 3u;
    const uint32_t g    = lane >> 2;
    const uint32_t r0   = q << 1;
    const uint32_t r1   = r0 + 1u;
    const uint32_t r8   = r0 + 8u;
    const uint32_t r9   = r0 + 9u;
    const uint32_t c_lo = g;
    const uint32_t c_hi = g + 8u;

    const uint32_t p_base    = lane << 3;
    const uint32_t b0_start  = (((p_base + 1u) * k2) >> 1) + (k2 << 7) - 16u;
    const uint32_t raw_base  = b0_start >> 5;
    const uint32_t lead_bits = b0_start & 31u;
    const uint32_t w0_idx    = (raw_base >= W) ? (raw_base - W) : raw_base;
    const uint32_t w1_idx    = (w0_idx + 1u >= W) ? (w0_idx + 1u - W) : (w0_idx + 1u);
    const uint32_t w2_idx    = (w1_idx + 1u >= W) ? (w1_idx + 1u - W) : (w1_idx + 1u);
    const uint32_t w3_idx    = (w2_idx + 1u >= W) ? (w2_idx + 1u - W) : (w2_idx + 1u);
    const uint32_t d1 = ((2u * k2) >> 1) - (k2 >> 1);
    const uint32_t d2 = ((3u * k2) >> 1) - (k2 >> 1);
    const uint32_t d3 = ((4u * k2) >> 1) - (k2 >> 1);
    const uint32_t d4 = ((5u * k2) >> 1) - (k2 >> 1);
    const uint32_t d5 = ((6u * k2) >> 1) - (k2 >> 1);
    const uint32_t d6 = ((7u * k2) >> 1) - (k2 >> 1);
    const uint32_t d7 = ((8u * k2) >> 1) - (k2 >> 1);

    const uint32_t x_t0 = tid >> 4;
    const uint32_t x_k  = tid & 15u;
    const uint32_t tg0  = t0 + x_t0;
    const uint32_t tg1  = t0 + x_t0 + 8u;

    wm::fragment<wm::accumulator, 16, 16, 16, float> c_frag;
    wm::fill_fragment(c_frag, 0.0f);

    const size_t row_stride_w = (size_t) N_tiles * (size_t) W;
    const uint32_t * tr_col   = trellis + (size_t) tc_l * (size_t) W;

    for (uint32_t ks = 0; ks < K_tiles; ++ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if (((uintptr_t) x_in & 31u) == 0u && (K & 7u) == 0u) {
            if (tid < 32u) {
                const uint32_t r8   = tid >> 1;         // 0..15
                const uint32_t c8   = (tid & 1u) << 3;  // 0, 8
                const uint32_t tg8  = t0 + r8;
                const size_t   koff = (size_t) (ks << 4) + (size_t) c8;
                uint16_t *     dp   = s_x + r8 * 24u + c8;
                if (tg8 < T) {
                    uint4 u0, u1;
                    q4k_exl3_ld256_u32(x_in + (size_t) tg8 * (size_t) K + koff, u0, u1);
                    dp[0] = q4_f32_to_f16(q4_as_f32(u0.x)); dp[1] = q4_f32_to_f16(q4_as_f32(u0.y));
                    dp[2] = q4_f32_to_f16(q4_as_f32(u0.z)); dp[3] = q4_f32_to_f16(q4_as_f32(u0.w));
                    dp[4] = q4_f32_to_f16(q4_as_f32(u1.x)); dp[5] = q4_f32_to_f16(q4_as_f32(u1.y));
                    dp[6] = q4_f32_to_f16(q4_as_f32(u1.z)); dp[7] = q4_f32_to_f16(q4_as_f32(u1.w));
                } else {
                    dp[0] = 0u; dp[1] = 0u; dp[2] = 0u; dp[3] = 0u;
                    dp[4] = 0u; dp[5] = 0u; dp[6] = 0u; dp[7] = 0u;
                }
            }
        } else
#endif
        {
            const size_t koff = (size_t) (ks << 4) + (size_t) x_k;
            s_x[x_t0 * 24u + x_k]        = (tg0 < T) ? q4_f32_to_f16(q4k_exl3_ldg_f32(x_in + (size_t) tg0 * (size_t) K + koff)) : 0u;
            s_x[(x_t0 + 8u) * 24u + x_k] = (tg1 < T) ? q4_f32_to_f16(q4k_exl3_ldg_f32(x_in + (size_t) tg1 * (size_t) K + koff)) : 0u;
        }

        uint32_t cur_lo = 0u, cur_hi = 0u;
        if (tc_l < N_tiles) {
            const uint32_t * src = tr_col + (size_t) ks * row_stride_w;
            if (lane < W) cur_lo = q4k_exl3_ldg_u32(src + lane);
            if (!W32 && (lane + 32u < W)) cur_hi = q4k_exl3_ldg_u32(src + lane + 32u);
        }

        uint32_t st0, st1, st2, st3, st4, st5, st6, st7;
        if constexpr (W32) {
            const uint32_t u0   = q4_shfl(it, cur_lo, (int) w0_idx);
            const uint32_t u1   = q4_shfl(it, cur_lo, (int) w1_idx);
            const uint32_t u2   = q4_shfl(it, cur_lo, (int) w2_idx);
            const uint32_t hi32 = q4k_exl3_fshl(u1, u0, lead_bits);
            const uint32_t lo32 = q4k_exl3_fshl(u2, u1, lead_bits);
            st0 = hi32 >> 16;
            st1 = q4k_exl3_fshl(lo32, hi32, d1) >> 16;
            st2 = q4k_exl3_fshl(lo32, hi32, d2) >> 16;
            st3 = q4k_exl3_fshl(lo32, hi32, d3) >> 16;
            st4 = q4k_exl3_fshl(lo32, hi32, d4) >> 16;
            st5 = q4k_exl3_fshl(lo32, hi32, d5) >> 16;
            st6 = q4k_exl3_fshl(lo32, hi32, d6) >> 16;
            st7 = q4k_exl3_fshl(lo32, hi32, d7) >> 16;
        } else {
            auto fetch_w64 = [&](uint32_t wi) -> uint32_t {
                const uint32_t lo = q4_shfl(it, cur_lo, (int) (wi & 31u));
                const uint32_t hi = q4_shfl(it, cur_hi, (int) (wi & 31u));
                return (wi < 32u) ? lo : hi;
            };
            const uint32_t u0 = fetch_w64(w0_idx);
            const uint32_t u1 = fetch_w64(w1_idx);
            const uint32_t u2 = fetch_w64(w2_idx);
            const uint32_t u3 = fetch_w64(w3_idx);
            const uint32_t a0 = q4k_exl3_fshl(u1, u0, lead_bits);
            const uint32_t a1 = q4k_exl3_fshl(u2, u1, lead_bits);
            const uint32_t a2 = q4k_exl3_fshl(u3, u2, lead_bits);
            auto extr = [&](uint32_t d) -> uint32_t {
                return (d < 32u) ? (q4k_exl3_fshl(a1, a0, d) >> 16)
                                 : (q4k_exl3_fshl(a2, a1, d - 32u) >> 16);
            };
            st0 = a0 >> 16;
            st1 = extr(d1);
            st2 = extr(d2);
            st3 = extr(d3);
            st4 = extr(d4);
            st5 = extr(d5);
            st6 = extr(d6);
            st7 = extr(d7);
        }

        if (tc_l < N_tiles) {
            sw_dst[r0 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st0, codebook));
            sw_dst[r1 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st1, codebook));
            sw_dst[r8 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st2, codebook));
            sw_dst[r9 * 24u + c_lo] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st3, codebook));
            sw_dst[r0 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st4, codebook));
            sw_dst[r1 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st5, codebook));
            sw_dst[r8 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st6, codebook));
            sw_dst[r9 * 24u + c_hi] = q4_f32_to_f16(q4k_exl3_trellis_cb_decode_t<CB_MUL1>(st7, codebook));
        } else {
            sw_dst[r0 * 24u + c_lo] = 0u; sw_dst[r1 * 24u + c_lo] = 0u;
            sw_dst[r8 * 24u + c_lo] = 0u; sw_dst[r9 * 24u + c_lo] = 0u;
            sw_dst[r0 * 24u + c_hi] = 0u; sw_dst[r1 * 24u + c_hi] = 0u;
            sw_dst[r8 * 24u + c_hi] = 0u; sw_dst[r9 * 24u + c_hi] = 0u;
        }
        q4_sync(it);

        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a_frag;
        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b_frag;
        wm::load_matrix_sync(a_frag, reinterpret_cast<const __half *>(s_x), 24);
        wm::load_matrix_sync(b_frag, reinterpret_cast<const __half *>(sw_dst), 24);
        wm::mma_sync(c_frag, a_frag, b_frag, c_frag);
        q4_sync(it);
    }

    unsigned char * p_out = lds;
    float * s_out = q4k_exl3_lds_take32<float>(p_out, 4u * 256u);
    float * w_out = s_out + wrp * 256u;
    wm::store_matrix_sync(w_out, c_frag, 16, wm::mem_row_major);
    q4_sync(it);

    if (tc_l < N_tiles) {
        const uint32_t col_base = tc_l << 4;
        for (uint32_t o = lane; o < 256u; o += 32u) {
            const uint32_t tg = t0 + (o >> 4);
            const uint32_t c  = o & 15u;
            if (tg < T) {
                y_out[(size_t) tg * (size_t) N + (size_t) (col_base + c)] = w_out[o];
            }
        }
    }
#else
    unsigned char * p_lds = lds;
    float * s_red = q4_lds_take<float>(p_lds, 4u * 16u);
    const uint32_t N_tiles = N >> 4;
    for (uint32_t off = 0u; off < 4u; ++off) {
        const uint32_t tc = tc_base + off;
        if (tc >= N_tiles) break;
        for (uint32_t bt = 0u; bt < 16u && (t0 + bt) < T; ++bt) {
            q4k_exl3_trellis_gemv_warp_core<128, 1, W32, CB_MUL1>(
                it, s_red, trellis, x_in, y_out, T, K, N, k2, codebook, tc, t0 + bt);
            q4_sync(it);
        }
    }
#endif
}

template <int NT, bool W32 = true, bool CB_MUL1 = false>
Q4_DEV void q4k_exl3_trellis_mm_tc16(const q4_item & it, unsigned char * lds, const q4a_exl3_trellis a) {
    q4k_exl3_trellis_mm_tc16_core<NT, W32, CB_MUL1>(
        it, lds, a.trellis, a.x, a.y, a.T, a.K, a.N, a.k2, a.codebook,
        (uint32_t) it.bx() * 4u, (uint32_t) it.by() * 16u);
}

// ------------------------------------------------------------------------------------------------
// 5. H42c3b Fused Grouped T=1 EXL3 MoE Kernels (Shared + up to 7 VRAM Hot Experts in 5 launches!)
//    Eliminates 45 kernel launches/layer + intermediate d_mg/d_mu/d_mh global traffic + wave tails!
// ------------------------------------------------------------------------------------------------

struct q4a_exl3_moe_slot {
    const uint32_t * w1_tr;
    const uint16_t * w1_suh;
    const uint16_t * w1_svh;
    const uint32_t * w3_tr;
    const uint16_t * w3_suh;
    const uint16_t * w3_svh;
    const uint32_t * w2_tr;
    const uint16_t * w2_suh;
    const uint16_t * w2_svh;
    uint32_t         k2_1;
    uint32_t         k2_3;
    uint32_t         k2_2;
    uint32_t         cb_1;
    uint32_t         cb_3;
    uint32_t         cb_2;
    float            weight;
};

struct q4a_exl3_moe_batch {
    const float *      x;
    float *            xrot_gu;
    float *            yrot_gu;
    float *            xrot_dn;
    float *            yrot_dn;
    float *            y_out;
    uint32_t           n_exp;
    uint32_t           E;
    uint32_t           FF;
    float              swiglu_lim;
    uint32_t           add_to_out;
    q4a_exl3_moe_slot  slots[8];
};

// Kernel 1: Pre-Had128(suh * x) -> FP16-rounded xrot_gu[2 * n_exp, E] in 1 launch.
template <int NT>
Q4_DEV void q4k_exl3_moe_pre_had128(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_batch a) {
    static_assert(NT == 128, "q4k_exl3_moe_pre_had128: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk   = (uint32_t) it.bx();
    const uint32_t mat   = (uint32_t) it.by();
    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t e_idx = mat >> 1;
    const uint32_t is_w3 = mat & 1u;
    if (e_idx >= a.n_exp) return;
    const uint32_t col = blk * 128u + tid;
    const uint16_t * sc = is_w3 ? a.slots[e_idx].w3_suh : a.slots[e_idx].w1_suh;
    float v = (col < a.E) ? a.x[col] : 0.0f;
    if (col < a.E && sc != nullptr) v = v * q4_f16_to_f32(sc[col]);
    const float out_v = q4k_exl3_had128_step(it, smem, v);
    if (col < a.E) {
        a.xrot_gu[(size_t) mat * (size_t) a.E + (size_t) col] = q4_f16_to_f32(q4_f32_to_f16(out_v));
    }
}

// Kernel 2: Grouped Gate+Up EXL3 trellis GEMV across all n_exp experts (grid = (FF/16, 2*n_exp)).
template <int NT, bool W32, bool CB_MUL1>
Q4_DEV void q4k_exl3_moe_gu_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_batch a) {
    constexpr uint32_t NW = (uint32_t) (NT / 32);
    float * s_red = q4_lds_take<float>(lds, (size_t) (NW * 16u));
    const uint32_t tc    = (uint32_t) it.bx();
    const uint32_t mat   = (uint32_t) it.by();
    const uint32_t e_idx = mat >> 1;
    const uint32_t is_w3 = mat & 1u;
    if (e_idx >= a.n_exp) return;
    const q4a_exl3_moe_slot & sl = a.slots[e_idx];
    q4k_exl3_trellis_gemv_warp_core<NT, 1, W32, CB_MUL1>(
        it, s_red,
        is_w3 ? sl.w3_tr : sl.w1_tr,
        a.xrot_gu + (size_t) mat * (size_t) a.E,
        a.yrot_gu + (size_t) mat * (size_t) a.FF,
        1u, a.E, a.FF,
        is_w3 ? sl.k2_3 : sl.k2_1,
        is_w3 ? sl.cb_3 : sl.cb_1, tc, 0u);
}

// Kernel 3: LDS-Fused post-Had128(w1) + post-Had128(w3) + SwiGLU-clamp + pre-Had128(w2) in 1 launch!
template <int NT>
Q4_DEV void q4k_exl3_moe_swiglu_pre_had128(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_batch a) {
    static_assert(NT == 128, "q4k_exl3_moe_swiglu_pre_had128: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk   = (uint32_t) it.bx();
    const uint32_t e_idx = (uint32_t) it.by();
    const uint32_t tid   = (uint32_t) it.tid();
    if (e_idx >= a.n_exp) return;
    const uint32_t col = blk * 128u + tid;
    const bool active  = (col < a.FF);
    const q4a_exl3_moe_slot & sl = a.slots[e_idx];

    const float raw_g = active ? a.yrot_gu[(size_t) (e_idx << 1) * (size_t) a.FF + (size_t) col] : 0.0f;
    float gv = q4k_exl3_had128_step(it, smem, raw_g);
    if (active && sl.w1_svh != nullptr) gv = gv * q4_f16_to_f32(sl.w1_svh[col]);

    const float raw_u = active ? a.yrot_gu[(size_t) ((e_idx << 1) + 1u) * (size_t) a.FF + (size_t) col] : 0.0f;
    float uv = q4k_exl3_had128_step(it, smem, raw_u);
    if (active && sl.w3_svh != nullptr) uv = uv * q4_f16_to_f32(sl.w3_svh[col]);

    float hv = 0.0f;
    if (active) {
        if (a.swiglu_lim > 0.0f) {
            if (gv > a.swiglu_lim) gv = a.swiglu_lim;
            if (uv > a.swiglu_lim) uv = a.swiglu_lim;
            if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
        }
        hv = gv * q4x_sigmoid(gv) * uv;
        if (sl.w2_suh != nullptr) hv = hv * q4_f16_to_f32(sl.w2_suh[col]);
    }
    const float x2_rot = q4k_exl3_had128_step(it, smem, hv);
    if (active) {
        a.xrot_dn[(size_t) e_idx * (size_t) a.FF + (size_t) col] = q4_f16_to_f32(q4_f32_to_f16(x2_rot));
    }
}

// Kernel 4: Grouped Down EXL3 trellis GEMV across all n_exp experts (grid = (E/16, n_exp)).
template <int NT, bool W32, bool CB_MUL1>
Q4_DEV void q4k_exl3_moe_dn_mm(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_batch a) {
    constexpr uint32_t NW = (uint32_t) (NT / 32);
    float * s_red = q4_lds_take<float>(lds, (size_t) (NW * 16u));
    const uint32_t tc    = (uint32_t) it.bx();
    const uint32_t e_idx = (uint32_t) it.by();
    if (e_idx >= a.n_exp) return;
    const q4a_exl3_moe_slot & sl = a.slots[e_idx];
    q4k_exl3_trellis_gemv_warp_core<NT, 1, W32, CB_MUL1>(
        it, s_red,
        sl.w2_tr,
        a.xrot_dn + (size_t) e_idx * (size_t) a.FF,
        a.yrot_dn + (size_t) e_idx * (size_t) a.E,
        1u, a.FF, a.E,
        sl.k2_2,
        sl.cb_2, tc, 0u);
}

// Kernel 5: Fused Post-Had128(w2) + svh + deterministic slot-order weighted accumulation into y_out[E].
template <int NT>
Q4_DEV void q4k_exl3_moe_post_accum(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_batch a) {
    static_assert(NT == 128, "q4k_exl3_moe_post_accum: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t col = blk * 128u + tid;
    const bool active  = (col < a.E);
    float acc = (active && a.add_to_out != 0u) ? a.y_out[col] : 0.0f;
    for (uint32_t e_idx = 0u; e_idx < a.n_exp; ++e_idx) {
        const float raw = active ? a.yrot_dn[(size_t) e_idx * (size_t) a.E + (size_t) col] : 0.0f;
        float v = q4k_exl3_had128_step(it, smem, raw);
        if (active) {
            const q4a_exl3_moe_slot & sl = a.slots[e_idx];
            if (sl.w2_svh != nullptr) v = v * q4_f16_to_f32(sl.w2_svh[col]);
            acc = q4_fma(sl.weight, v, acc);
        }
    }
    if (active) {
        a.y_out[col] = acc;
    }
}

// ------------------------------------------------------------------------------------------------
// 6. Batched Grouped EXL3 MoE Prefill Kernels (eliminates ~184K scalar p512 launches -> 5 launches/group!)
//    1. q4k_exl3_moe_pf_pre_had128: fused gather + pre-Had128(w1_suh, w3_suh) across all M_tot rows
//    2. q4k_exl3_moe_pf_mm_tc16 (IS_DOWN=false): grouped 16x64 WMMA TC Gate+Up GEMM across all experts
//    3. q4k_exl3_moe_pf_swiglu_pre_had128: fused post-Had128(w1/w3) + SwiGLU-clamp + pre-Had128(w2_suh)
//    4. q4k_exl3_moe_pf_mm_tc16 (IS_DOWN=true): grouped 16x64 WMMA TC Down GEMM across all experts
//    5. q4k_exl3_moe_pf_post_accum: fused post-Had128(w2_svh) + deterministic CSR weighted accum
// ------------------------------------------------------------------------------------------------

struct q4a_exl3_moe_pf_exp {
    const uint32_t * w1_tr;
    const uint16_t * w1_suh;
    const uint16_t * w1_svh;
    const uint32_t * w3_tr;
    const uint16_t * w3_suh;
    const uint16_t * w3_svh;
    const uint32_t * w2_tr;
    const uint16_t * w2_suh;
    const uint16_t * w2_svh;
    uint32_t         k2_1;
    uint32_t         k2_3;
    uint32_t         k2_2;
    uint32_t         cb_1;
    uint32_t         cb_3;
    uint32_t         cb_2;
    uint32_t         row_begin;
    uint32_t         row_count;
};

struct q4a_exl3_moe_pf {
    const float *               x;
    float *                     xrot_gu;
    float *                     yrot_gu;
    float *                     xrot_dn;
    float *                     yrot_dn;
    float *                     y_out;
    const q4a_exl3_moe_pf_exp * experts;
    const int32_t *             tok_idx;
    const float *               tok_wt;
    const int32_t *             row_exp;
    const uint32_t *            tile_map;
    const uint32_t *            tok_off;
    const uint32_t *            tok_rows;
    uint32_t                    T;
    uint32_t                    M_tot;
    uint32_t                    n_exp;
    uint32_t                    n_m_tiles;
    uint32_t                    E;
    uint32_t                    FF;
    float                       swiglu_lim;
    uint32_t                    add_to_out;
    uint32_t                    flags;  // bit0=all_w32_gu, bit1=all_w32_dn, bit2=all_mul1_gu, bit3=all_mul1_dn
};

// Kernel 1: Fused gather_rows + pre-Had128(suh) for w1 (z=0) and w3 (z=1) across all M_tot rows.
template <int NT>
Q4_DEV void q4k_exl3_moe_pf_pre_had128(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_pf a) {
    static_assert(NT == 128, "q4k_exl3_moe_pf_pre_had128: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk   = (uint32_t) it.bx();
    const uint32_t m     = (uint32_t) it.by();
    const uint32_t is_w3 = (uint32_t) it.bz();
    const uint32_t tid   = (uint32_t) it.tid();
    if (m >= a.M_tot) return;
    const uint32_t col = blk * 128u + tid;
    const bool active  = (col < a.E);
    const size_t dst_i = ((size_t) is_w3 * (size_t) a.M_tot + (size_t) m) * (size_t) a.E + (size_t) col;
    const int32_t  ei  = a.row_exp[m];
    const int32_t  tok = a.tok_idx[m];
    bool row_ok = (ei >= 0 && (uint32_t) ei < a.n_exp && tok >= 0 && (uint32_t) tok < a.T);
    const uint16_t * sc = nullptr;
    if (row_ok) {
        const q4a_exl3_moe_pf_exp & sl = a.experts[ei];
        if (sl.row_begin >= a.M_tot || sl.row_count == 0u ||
            sl.row_count > a.M_tot - sl.row_begin ||
            m < sl.row_begin || m >= sl.row_begin + sl.row_count) {
            row_ok = false;
        } else {
            sc = (is_w3 != 0u) ? sl.w3_suh : sl.w1_suh;
        }
    }
    if (!row_ok) {
        if (active) a.xrot_gu[dst_i] = 0.0f;
        return;
    }
    float v = active ? a.x[(size_t) tok * (size_t) a.E + (size_t) col] : 0.0f;
    if (active && sc != nullptr) v = v * q4_f16_to_f32(sc[col]);
    const float out_v = q4k_exl3_had128_step(it, smem, v);
    if (active) {
        a.xrot_gu[dst_i] = q4_f16_to_f32(q4_f32_to_f16(out_v));
    }
}

// Kernel 2 & 4: Grouped 16x64 WMMA Tensor-Core EXL3 trellis GEMM across all experts & M-tiles.
// IS_DOWN == false: grid = (ceil(FF/64), n_m_tiles, 2) for w1 (z=0) and w3 (z=1).
// IS_DOWN == true:  grid = (ceil(E/64),  n_m_tiles, 1) for w2.
template <int NT, bool W32, bool CB_MUL1, bool IS_DOWN>
Q4_DEV void q4k_exl3_moe_pf_mm_tc16(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_pf a) {
    static_assert(NT == 128, "q4k_exl3_moe_pf_mm_tc16: NT must be 128");
    const uint32_t mt = (uint32_t) it.by();
    if (mt >= a.n_m_tiles) return;
    const uint32_t packed = a.tile_map[mt];
    const uint32_t ei     = packed >> 16;
    const uint32_t t0     = (packed & 0xffffu) * 16u;
    if (ei >= a.n_exp) return;
    const q4a_exl3_moe_pf_exp & sl = a.experts[ei];
    if (sl.row_begin >= a.M_tot || sl.row_count == 0u ||
        sl.row_count > a.M_tot - sl.row_begin || t0 >= sl.row_count) {
        return;
    }
    const uint32_t tc_base = (uint32_t) it.bx() * 4u;
    const uint32_t max_k2  = W32 ? 8u : 16u;

    auto zero_tile = [&](float * y_base, uint32_t N_dim) {
        const uint32_t tid   = (uint32_t) it.tid();
        const uint32_t col0  = tc_base << 4;
        const uint32_t rows  = (t0 + 16u <= sl.row_count) ? 16u : (sl.row_count - t0);
        for (uint32_t idx = tid; idx < rows * 64u; idx += NT) {
            const uint32_t r = idx >> 6;
            const uint32_t c = col0 + (idx & 63u);
            if (c < N_dim) y_base[(size_t) (t0 + r) * (size_t) N_dim + (size_t) c] = 0.0f;
        }
    };

    if constexpr (!IS_DOWN) {
        const uint32_t is_w3 = (uint32_t) it.bz();
        const uint32_t * tr  = (is_w3 != 0u) ? sl.w3_tr : sl.w1_tr;
        const uint32_t   k2  = (is_w3 != 0u) ? sl.k2_3 : sl.k2_1;
        const uint32_t   cb  = (is_w3 != 0u) ? sl.cb_3 : sl.cb_1;
        const size_t base_r  = (size_t) is_w3 * (size_t) a.M_tot + (size_t) sl.row_begin;
        float * const y_ptr  = a.yrot_gu + base_r * (size_t) a.FF;
        if (tr == nullptr || k2 < 2u || k2 > max_k2 || (CB_MUL1 && cb != 2u)) {
            zero_tile(y_ptr, a.FF);
            return;
        }
        q4k_exl3_trellis_mm_tc16_core<NT, W32, CB_MUL1>(
            it, lds,
            tr,
            a.xrot_gu + base_r * (size_t) a.E,
            y_ptr,
            sl.row_count, a.E, a.FF,
            k2, cb, tc_base, t0);
    } else {
        const size_t base_r = (size_t) sl.row_begin;
        float * const y_ptr = a.yrot_dn + base_r * (size_t) a.E;
        if (sl.w2_tr == nullptr || sl.k2_2 < 2u || sl.k2_2 > max_k2 || (CB_MUL1 && sl.cb_2 != 2u)) {
            zero_tile(y_ptr, a.E);
            return;
        }
        q4k_exl3_trellis_mm_tc16_core<NT, W32, CB_MUL1>(
            it, lds,
            sl.w2_tr,
            a.xrot_dn + base_r * (size_t) a.FF,
            y_ptr,
            sl.row_count, a.FF, a.E,
            sl.k2_2, sl.cb_2, tc_base, t0);
    }
}

// Kernel 3: Fused post-Had128(w1/w3) + svh + SwiGLU-clamp + w2_suh + pre-Had128(w2) across all M_tot rows.
template <int NT>
Q4_DEV void q4k_exl3_moe_pf_swiglu_pre_had128(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_pf a) {
    static_assert(NT == 128, "q4k_exl3_moe_pf_swiglu_pre_had128: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk = (uint32_t) it.bx();
    const uint32_t m   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (m >= a.M_tot) return;
    const uint32_t col = blk * 128u + tid;
    const bool active  = (col < a.FF);
    const int32_t ei = a.row_exp[m];
    const uint32_t max_k2_gu = ((a.flags & 1u) != 0u) ? 8u : 16u;
    const bool mul1_gu       = ((a.flags & 4u) != 0u);
    bool row_ok = (ei >= 0 && (uint32_t) ei < a.n_exp);
    if (row_ok) {
        const q4a_exl3_moe_pf_exp & sl = a.experts[ei];
        if (sl.row_begin >= a.M_tot || sl.row_count == 0u ||
            sl.row_count > a.M_tot - sl.row_begin ||
            m < sl.row_begin || m >= sl.row_begin + sl.row_count ||
            sl.w1_tr == nullptr || sl.w3_tr == nullptr ||
            sl.k2_1 < 2u || sl.k2_1 > max_k2_gu || sl.k2_3 < 2u || sl.k2_3 > max_k2_gu ||
            (mul1_gu && (sl.cb_1 != 2u || sl.cb_3 != 2u))) {
            row_ok = false;
        }
    }
    if (!row_ok) {
        if (active) a.xrot_dn[(size_t) m * (size_t) a.FF + (size_t) col] = 0.0f;
        return;
    }
    const q4a_exl3_moe_pf_exp & sl = a.experts[ei];

    const float raw_g = active ? a.yrot_gu[(size_t) m * (size_t) a.FF + (size_t) col] : 0.0f;
    float gv = q4k_exl3_had128_step(it, smem, raw_g);
    if (active && sl.w1_svh != nullptr) gv = gv * q4_f16_to_f32(sl.w1_svh[col]);

    const float raw_u = active ? a.yrot_gu[((size_t) a.M_tot + (size_t) m) * (size_t) a.FF + (size_t) col] : 0.0f;
    float uv = q4k_exl3_had128_step(it, smem, raw_u);
    if (active && sl.w3_svh != nullptr) uv = uv * q4_f16_to_f32(sl.w3_svh[col]);

    float hv = 0.0f;
    if (active) {
        if (a.swiglu_lim > 0.0f) {
            if (gv > a.swiglu_lim) gv = a.swiglu_lim;
            if (uv > a.swiglu_lim) uv = a.swiglu_lim;
            if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
        }
        hv = gv * q4x_sigmoid(gv) * uv;
        if (sl.w2_suh != nullptr) hv = hv * q4_f16_to_f32(sl.w2_suh[col]);
    }
    const float x2_rot = q4k_exl3_had128_step(it, smem, hv);
    if (active) {
        a.xrot_dn[(size_t) m * (size_t) a.FF + (size_t) col] = q4_f16_to_f32(q4_f32_to_f16(x2_rot));
    }
}

// Kernel 5: Fused post-Had128(w2) + svh + deterministic per-token CSR weighted accum into y_out[T, E].
template <int NT>
Q4_DEV void q4k_exl3_moe_pf_post_accum(const q4_item & it, unsigned char * lds, const q4a_exl3_moe_pf a) {
    static_assert(NT == 128, "q4k_exl3_moe_pf_post_accum: NT must be 128");
    float * smem = q4_lds_take<float>(lds, 128u);
    const uint32_t blk = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (t >= a.T) return;
    const uint32_t col = blk * 128u + tid;
    const bool active  = (col < a.E);
    const uint32_t raw_r0 = a.tok_off[t];
    const uint32_t raw_r1 = a.tok_off[t + 1u];
    const bool off_ok     = (a.tok_off[0] == 0u && a.tok_off[a.T] == a.M_tot &&
                             raw_r0 <= raw_r1 && raw_r1 <= a.M_tot);
    const uint32_t r0     = off_ok ? raw_r0 : 0u;
    const uint32_t r1     = off_ok ? raw_r1 : 0u;
    if (r0 >= r1 && a.add_to_out != 0u) return;

    const uint32_t max_k2_gu = ((a.flags & 1u) != 0u) ? 8u : 16u;
    const uint32_t max_k2_dn = ((a.flags & 2u) != 0u) ? 8u : 16u;
    const bool mul1_gu       = ((a.flags & 4u) != 0u);
    const bool mul1_dn       = ((a.flags & 8u) != 0u);

    float acc = (active && a.add_to_out != 0u) ? a.y_out[(size_t) t * (size_t) a.E + (size_t) col] : 0.0f;
    for (uint32_t k = r0; k < r1; ++k) {
        const uint32_t m  = a.tok_rows[k];
        const bool m_ok   = (m < a.M_tot);
        const bool tok_ok = (m_ok && a.tok_idx[m] == (int32_t) t);
        const int32_t  ei = tok_ok ? a.row_exp[m] : -1;
        bool valid_row    = (tok_ok && ei >= 0 && (uint32_t) ei < a.n_exp);
        if (valid_row) {
            const q4a_exl3_moe_pf_exp & sl = a.experts[ei];
            if (sl.row_begin >= a.M_tot || sl.row_count == 0u ||
                sl.row_count > a.M_tot - sl.row_begin ||
                m < sl.row_begin || m >= sl.row_begin + sl.row_count ||
                sl.w1_tr == nullptr || sl.w3_tr == nullptr || sl.w2_tr == nullptr ||
                sl.k2_1 < 2u || sl.k2_1 > max_k2_gu || sl.k2_3 < 2u || sl.k2_3 > max_k2_gu ||
                sl.k2_2 < 2u || sl.k2_2 > max_k2_dn ||
                (mul1_gu && (sl.cb_1 != 2u || sl.cb_3 != 2u)) ||
                (mul1_dn && sl.cb_2 != 2u)) {
                valid_row = false;
            }
        }
        const float raw = (active && valid_row) ? a.yrot_dn[(size_t) m * (size_t) a.E + (size_t) col] : 0.0f;
        float v = q4k_exl3_had128_step(it, smem, raw);
        if (active && valid_row) {
            const q4a_exl3_moe_pf_exp & sl = a.experts[ei];
            if (sl.w2_svh != nullptr) v = v * q4_f16_to_f32(sl.w2_svh[col]);
            acc = q4_fma(a.tok_wt[m], v, acc);
        }
    }
    if (active) {
        a.y_out[(size_t) t * (size_t) a.E + (size_t) col] = acc;
    }
}
