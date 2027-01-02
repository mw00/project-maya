// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_gemvf.h - the fast GEMV family, T = 1 to 8 columns (repeatable off; docs/maya-core/GPU_DESIGN.md 4.2 "fast"):
// y[t][r] = epilogue(row r of w . x[t]) like q4k_gemv (gpu/q4k_gemv.h, the canonical path), built for bandwidth.
//
//   q4k_quantf<NT, P>           the activations, once per step: blocks of 32 values of a column, int8 codes against
//                               the block's max |x|. P = 1: q = rint(x * 127 / m), d = m / 127 (the layout and the
//                               bits of q4k_quant_q8). P = 2: a second int8 code holds the rounding rest, so the pair
//                               is one 16-bit code q16 = 254 * hi + lo = rint-ish(x * 32258 / m), d = m / 32258.
//                               Row layout (q4_xq_row_floats(n, P) floats, n % 32 == 0, nb = n / 32): nb blocks of
//                               8 * P int32 words (P = 2: the 8 words of hi codes, then the 8 of lo codes), nb FP32
//                               scales d, nb FP32 sums of the block's codes (q, or q16; integers, exact in a float).
//   q4k_gemvf<NT, TYPE, TC, P>  the GEMV. Integer types (Q4_WFTYPES): the weights' integer codes (q4fq<TYPE>, per 32
//                               values: eight int8x4 words, one or two scales, an optional offset) against the codes
//                               of x through q4_dp4a, exact in int32; per block of 32 one FP32 scale chain. Float types
//                               (F32, F16, BF16): FP32 x, one q4_fma per value. Bandwidth: a work-group stages the
//                               bytes of its rows into group-local memory with 16-byte loads (every warp reads 512
//                               contiguous bytes), then each lane decodes from there.
//
// Work split (the plan, q4f_plan_of, a function of the shape only): NT = 256 threads are 16 groups of 16; G groups
// (1, 2, 4, 8 or 16) share a row, so a work-group owns R = 16 / G consecutive rows. The bytes of the R rows are staged
// whole (nck = 1) or in nck equal chunks of every row (rows too long for the 16 KB budget), each chunk a whole number
// of blocks. Member u = 16 * (group within the row) + lane takes the 32-value units u, u + 16G, ... of a chunk in
// increasing order into one FP32 accumulator per column (acc = fma(d_b, v_b, acc), v_b the block's scaled integer dot
// [+ offset * sum]); then q4_sum16 per group and, for G > 1, the G partial sums of a row added in group order through
// group-local memory. Every order is fixed: the same bits on every run, at every sub-group width (only 16-lane
// operations) and on every backend (exact integer dots, explicit FMAs, no contraction, no atomics).
//
// Not bit-exact with the canonical path. Bar against it (tests/maya-core/gpu/test_gemvf.cpp):
//   |y - y_c| <= e_P * sum_i |w_i| m_b(i) + 2^-18 * sum_i |w_i x_i|,  e_1 = 2^-8 * 1.01, e_2 = 2^-16 * 1.01 (+2^-20)
// (m_b: max |x| of the 32-block of x_i; e_P is the rounding of x to its code, at most d / 2 per value; the second term
// covers the FP32 scale chains). Float types: P plays no part and the bar is the second term alone.
//
// Columns, epilogues, the cols gather / scatter and the F8 scale: as q4k_gemv (q4k_mm_store, q4k_mm_col).
//
// The formats are those of ggml (llama.cpp ggml-quants.c, MIT) as our canonical decoders q4d<TYPE> (gpu/
// q4k_decode.h) read them; the code here is written for this engine.

#pragma once

#include "q4k_gemv.h"

#include <cstdint>
#include <string>

// the weight types with an integer fast GEMV, and the float types with an FP32 one
#define Q4_WFTYPES(X)                                                                                                 \
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ4_NL) X(IQ3_S) X(IQ3_XXS) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ1_M)   \
    X(IQ1_S) X(Q5_1) X(Q4_0)
#define Q4_WFFLOATS(X) X(F32) X(F16) X(BF16)

// floats of one activation row of n values at precision P (n % 32 == 0), rounded up to whole 16-byte steps so that
// rows of a [T][ld] buffer stay 16-byte aligned
Q4_HD int64_t q4_xq_row_floats(int64_t n, int P) {
    const int64_t f = (int64_t) P * (n / 4) + 2 * (n / 32);
    return (f + 3) & ~(int64_t) 3;
}

// the arguments of q4k_gemvf: the GEMV's and its plan (set by the launcher)
struct q4a_gemvf {
    q4a_mm  mm;
    int32_t G     = 1;  // 16-groups per row (1, 2, 4, 8, 16); R = 16 / G rows per work-group
    int32_t nck   = 1;  // chunks per row
    int32_t stage = 0;  // bytes of the staging area at the start of the group-local memory
    int32_t tpw   = 1;  // tiles (of R rows) per work-group
};

// ----------------------------------------------------------------------------------------------------------------
// 16-byte moves

struct q4f_w4 {
    uint32_t v[4];
};

Q4_DEV q4f_w4 q4f_ld16(const void * p) {
#if defined(Q4_GPU_SYCL)
    struct alignas(16) S {
        uint32_t v[4];
    };
    const S s = *(const S *) p;
    return {{s.v[0], s.v[1], s.v[2], s.v[3]}};
#else
    const uint4 u = *(const uint4 *) p;
    return {{u.x, u.y, u.z, u.w}};
#endif
}

Q4_DEV void q4f_st16(void * p, const q4f_w4 & w) {
#if defined(Q4_GPU_SYCL)
    struct alignas(16) S {
        uint32_t v[4];
    };
    *(S *) p = S{{w.v[0], w.v[1], w.v[2], w.v[3]}};
#else
    *(uint4 *) p = make_uint4(w.v[0], w.v[1], w.v[2], w.v[3]);
#endif
}

// The staging copy of one item (a tile of R rows, or one chunk of each of its rows): nseg segments, segment k the
// bytes [s0 + k * step, + len) of global memory, each covered by n16 16-byte chunks from floor16(its start); chunk c of
// segment k goes to group-local memory at 16 * (k * n16 + c), so byte g of segment k lands at
// lds + 16 * k * n16 + (g - floor16(start)). q4f_fetch reads thread tid's chunks tid + k * NT (k < q4f_kmax: a tile is
// at most q4f_budget bytes) into registers, q4f_put stores them; between the two the loads are in flight while the
// work-group computes the previous item. Chunks a segment covers only in part (its first and last) are read in 16-bit
// words (segments start and end 2-byte aligned) and zero-filled: nothing outside the segments is read.
constexpr int q4f_kmax = 4;

template <int NT>
Q4_DEV void q4f_fetch(const q4_item & it, q4f_w4 (&v)[q4f_kmax], const uint8_t * s0, uint64_t step, int nseg,
                      uint32_t len, int n16) {
    const int total = nseg * n16;
    Q4_UNROLL
    for (int k = 0; k < q4f_kmax; ++k) {
        const int i = it.tid() + k * NT;
        v[k]        = {{0u, 0u, 0u, 0u}};
        if (i < total) {
            const int       seg = nseg == 1 ? 0 : i / n16;
            const uint8_t * s   = s0 + (uint64_t) seg * step;
            const uint8_t * e   = s + len;
            const uint8_t * a   = (const uint8_t *) ((uintptr_t) s & ~(uintptr_t) 15) + 16 * (i - seg * n16);
            if (a >= s && a + 16 <= e) {
                v[k] = q4f_ld16(a);
            } else if (a < e && a + 16 > s) {
                for (int h = 0; h < 8; ++h) {
                    const uint8_t * p = a + 2 * h;
                    if (p >= s && p < e) {
                        v[k].v[h >> 1] |= q4q_ld16(p) << (16 * (h & 1));
                    }
                }
            }
        }
    }
}

template <int NT>
Q4_DEV void q4f_put(const q4_item & it, unsigned char * lds, const q4f_w4 (&v)[q4f_kmax], int total) {
    Q4_UNROLL
    for (int k = 0; k < q4f_kmax; ++k) {
        const int i = it.tid() + k * NT;
        if (i < total) {
            q4f_st16(lds + 16 * i, v[k]);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// integer codes of the weights: q4fq<TYPE>::run(block, i0, c, sc, off), the 32 values i0 .. i0 + 31 of a block
// (i0 % 32 == 0) as  value 4m + j ~ sc[m / (8 / NS)] * int8(byte j of c[m]) (+ off when OFF). The types of the
// canonical fast path (q4q of q4k_gemv.h) are taken as they are, IQ1_S gets the offset-free form of IQ1_M below,
// the others are new here.

template <uint32_t TYPE> struct q4fq : q4q<TYPE> {};

// the int8 codes 8 * g + 1 (delta +1/8) or 8 * g - 1 (delta -1/8) of four IQ1 lattice values g = n - 1, from e = 8n
// in each byte (n = 0, 1, 2): e + 0x79 (or 0x77) has no carry out of its byte and the top bit flipped is the code
Q4_DEV uint32_t q4f_iq1_codes(uint32_t e, bool neg) {
    return (e + (neg ? 0x77777777u : 0x79797979u)) ^ 0x80808080u;
}

// eight little-endian words at a 4-byte aligned address: two 16-byte reads when it is 16-byte aligned (group-local
// memory reads them without bank conflicts in quarter-warps), else eight 4-byte reads
Q4_DEV void q4f_ld32x8(const uint8_t * p, uint32_t (&w)[8]) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const bool aligned16 = (__isShared(p) ? (static_cast<uint32_t>(__cvta_generic_to_shared(p)) & 15u)
                                          : (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)) & 15u)) == 0u;
    if (aligned16) {
#else
    if (((uintptr_t) p & 15u) == 0u) {
#endif
        const q4f_w4 a = q4f_ld16(p);
        const q4f_w4 b = q4f_ld16(p + 16);
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            w[k]     = a.v[k];
            w[k + 4] = b.v[k];
        }
    } else {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            w[k] = q4q_ld32(p + 4 * k);
        }
    }
}

// Alignment-safe and aliasing-safe fixed-size little-endian loads from packed quant bytes.
Q4_DEV uint16_t q4f_gld16_u16(const uint8_t * p) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    uint16_t v = 0u;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
#endif
}
Q4_DEV uint32_t q4f_gld32_u16(const uint8_t * p) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    uint32_t v = 0u;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    return q4q_ld32h(p);
#endif
}
Q4_DEV uint64_t q4f_gld64_u16(const uint8_t * p) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    uint64_t v = 0u;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    return (uint64_t) q4q_ld32h(p) | ((uint64_t) q4q_ld32h(p + 4) << 32);
#endif
}

// 32-bit little-endian load at a 2-byte aligned address (single dword load on AMD HIP).
Q4_DEV uint32_t q4f_ld32_u16_fast(const uint8_t * p) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    uint32_t u;
    __builtin_memcpy(&u, p, 4);
    return u;
#else
    return q4q_ld32h(p);
#endif
}

// FP16 at a 2-byte aligned address, converted by the hardware where it has it (exact)
Q4_DEV float q4f_h16(const uint8_t * p) {
    return q4_f16_to_f32((uint16_t) q4q_ld16(p));
}

// byte permutation: byte j of the result is byte (s >> 4j) & 7 of the 8 bytes of (x, y) (x the low word)
Q4_DEV uint32_t q4f_perm(uint32_t x, uint32_t y, uint32_t s) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __byte_perm(x, y, s);
#else
    const uint64_t xy = (uint64_t) x | ((uint64_t) y << 32);
    uint32_t       r  = 0;
    for (int j = 0; j < 4; ++j) {
        r |= (uint32_t) ((xy >> (8 * ((s >> (4 * j)) & 7u))) & 0xffu) << (8 * j);
    }
    return r;
#endif
}

// the mq::grids.curveLevels entries of the four nibbles (w >> sh) & 15 of a word, as int8 bytes: the 16 table bytes in four
// words, two byte permutations and a select on the nibbles' top bits
Q4_DEV uint32_t q4f_iq4nl4(uint32_t w, int sh) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t t  = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t s  = (t | (t >> 4)) & 0x00ff00ffu;
    const uint32_t sl = (s | (s >> 8)) & 0xffffu;  // the four nibbles as selectors 0 .. 15
    const uint32_t k0 = 0xbfad9881u, k1 = 0xf6eaddcfu, k2 = 0x26190d01u, k3 = 0x71594535u;  // mq::grids.curveLevels
    const uint32_t lo = q4f_perm(k0, k1, sl & 0x7777u);
    const uint32_t hi = q4f_perm(k2, k3, sl & 0x7777u);
    const uint32_t m  = q4q_bytemask(((sl >> 3) & 1u) | ((sl >> 6) & 2u) | ((sl >> 9) & 4u) | ((sl >> 12) & 8u));
    return (lo & ~m) | (hi & m);
#else
    const uint32_t t  = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t b0 = (uint8_t) mq::grids.curveLevels[t & 15u];
    const uint32_t b1 = (uint8_t) mq::grids.curveLevels[(t >> 8) & 15u];
    const uint32_t b2 = (uint8_t) mq::grids.curveLevels[(t >> 16) & 15u];
    const uint32_t b3 = (uint8_t) mq::grids.curveLevels[(t >> 24) & 15u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// four signed grid bytes: byte j of g, negated where bit j of the 4-bit mask s is set (the grid bytes are never 0, so
// -v = (v ^ 0xff) + 1 per byte without a carry)
Q4_DEV uint32_t q4f_signed4(uint32_t g, uint32_t s) {
    const uint32_t m = q4q_bytemask(s);
    return (g ^ m) + (m & 0x01010101u);
}

// eight little-endian words at a 2-byte aligned address (32 bytes strictly within [p, p+32)):
// branchless 7x aligned 32-bit loads + endpoint 16-bit loads (zero warp divergence across alternating
// even/odd Q8_0 and Q6_K blocks, zero out-of-bounds reads).
Q4_DEV void q4f_ld32x8_u16(const uint8_t * p, uint32_t (&w)[8]) {
#if defined(Q4_GPU_EMU)
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        w[m] = q4q_ld32h(p + 4 * m);
    }
#else
    const uint32_t  mis = (uint32_t) ((uintptr_t) p & 2u);
    const uint8_t * mp  = p + mis;
    uint32_t        m[7];
    Q4_UNROLL
    for (int k = 0; k < 7; ++k) {
        m[k] = q4q_ld32(mp + 4 * k);
    }
    const uint32_t h0   = q4q_ld16(p);
    const uint32_t hi28 = q4q_ld16(p + 28);
    const uint32_t h1   = q4q_ld16(p + 30);
    w[0]                = mis ? (h0 | (m[0] << 16)) : m[0];
    Q4_UNROLL
    for (int k = 1; k < 7; ++k) {
        w[k] = mis ? ((m[k - 1] >> 16) | (m[k] << 16)) : m[k];
    }
    w[7] = hi28 | (h1 << 16);
#endif
}

// Q8_0: the codes; d
template <> struct q4fq<q4::T_Q8_0> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float &) {
        sc[0] = q4f_h16(b);
        uint32_t w[8];
        q4f_ld32x8_u16(b + 2, w);
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) w[m];
        }
    }
};

// IQ4_NL: mq::grids.curveLevels[q]; d
template <> struct q4fq<q4::T_IQ4_NL> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float &) {
        sc[0] = q4f_h16(b);
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32h(b + 2 + 4 * m);
            c[m]             = (int) q4f_iq4nl4(w, 0);
            c[m + 4]         = (int) q4f_iq4nl4(w, 4);
        }
    }
};

// IQ4_XS: mq::grids.curveLevels[q]; d * (ls - 32)
template <> struct q4fq<q4::T_IQ4_XS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const uint32_t shi = q4q_ld16(b + 2);
        const int      ib  = i0 >> 5;
        const uint32_t ls  = (((uint32_t) b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        sc[0]              = q4f_h16(b) * (float) ((int) ls - 32);
        const uint8_t * qs = b + 8 + 16 * ib;
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32(qs + 4 * m);
            c[m]             = (int) q4f_iq4nl4(w, 0);
            c[m + 4]         = (int) q4f_iq4nl4(w, 4);
        }
    }
};

// Q4_K: q; d * sc, offset -(dmin * mn)
template <> struct q4fq<q4::T_Q4_K> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float & off) {
        const int jb = i0 >> 5;
        int       s, mn;
        q4d_k4_scale_min(b + 4, jb, s, mn);
        sc[0]              = q4f_h16(b) * (float) s;
        off                = -(q4f_h16(b + 2) * (float) mn);
        const uint8_t * qs = b + 16 + 32 * (jb >> 1);
        const int       sh = (jb & 1) << 2;
        uint32_t        w[8];
        q4f_ld32x8(qs, w);
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) ((w[m] >> sh) & 0x0f0f0f0fu);
        }
    }
};

// Q5_K: q (five bits); d * sc, offset -(dmin * mn)
template <> struct q4fq<q4::T_Q5_K> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float & off) {
        const int jb = i0 >> 5;
        int       s, mn;
        q4d_k4_scale_min(b + 4, jb, s, mn);
        sc[0]              = q4f_h16(b) * (float) s;
        off                = -(q4f_h16(b + 2) * (float) mn);
        const int sh = (jb & 1) << 2;
        uint32_t  w[8], h[8];
        q4f_ld32x8(b + 48 + 32 * (jb >> 1), w);
        q4f_ld32x8(b + 16, h);
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) (((w[m] >> sh) & 0x0f0f0f0fu) | (((h[m] >> jb) & 0x01010101u) << 4));
        }
    }
};

// Q6_K: q - 32 (six bits); d * scale per 16 values
template <> struct q4fq<q4::T_Q6_K> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 2;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float     d  = q4f_h16(b + 208);
        sc[0]              = d * (float) (int) (int8_t) b[192 + (i0 >> 4)];
        sc[1]              = d * (float) (int) (int8_t) b[193 + (i0 >> 4)];
        const int       h  = i0 >> 7;
        const int       qq = (i0 >> 5) & 3;
        const uint8_t * lo = b + 64 * h + ((qq & 1) << 5);
        const uint8_t * hi = b + 128 + 32 * h;
        const int       ls = (qq >> 1) << 2;
        uint32_t        wlo[8], whi[8];
        q4f_ld32x8_u16(lo, wlo);
        q4f_ld32x8_u16(hi, whi);
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            const uint32_t v = ((wlo[m] >> ls) & 0x0f0f0f0fu) |
                               (((whi[m] >> (2 * qq)) & 0x03030303u) << 4);
            c[m] = (int) q4q_sext6(v ^ 0x20202020u);
        }
    }
};

// IQ2_XXS: signed grid bytes; d * (0.5 + s) * 0.25
template <> struct q4fq<q4::T_IQ2_XXS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const uint8_t * g   = b + 2 + 8 * (i0 >> 5);
        const uint32_t  idx = q4f_ld32_u16_fast(g);
        const uint32_t  aux = q4f_ld32_u16_fast(g + 4);
        sc[0]               = q4f_h16(b) * (0.5f + (float) (aux >> 28)) * 0.25f;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = mq::grids.twoRows256[(idx >> (8 * l)) & 0xffu];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
#else
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
#endif
            c[2 * l]             = (int) q4f_signed4((uint32_t) grid, signs);
            c[2 * l + 1]         = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
        }
    }
};

// IQ1_S: 8 * (grid + delta), the delta per 32 values; d * (2s + 1) / 8
template <> struct q4fq<q4::T_IQ1_S> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d   = q4f_h16(b);
        const int      ib  = i0 >> 5;
        const uint32_t h   = q4q_ld16(b + 34 + 2 * ib);
        sc[0]              = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * 0.125f;
        const bool     neg = (h & 0x8000u) != 0u;
        const uint32_t idx = q4f_ld32_u16_fast(b + 2 + 4 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t grid = mq::packed.ternaryPairs[((idx >> (8 * l)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8)];
            c[2 * l]            = (int) q4f_iq1_codes((grid << 3) & 0x78787878u, neg);
            c[2 * l + 1]        = (int) q4f_iq1_codes((grid >> 1) & 0x78787878u, neg);
        }
    }
};

// IQ1_M: 8 * (grid + delta), the delta per 8 values; d * (2s + 1) / 8 per 16 values
template <> struct q4fq<q4::T_IQ1_M> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 2;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const uint32_t s0  = q4q_ld16(b + 48);
        const uint32_t s1  = q4q_ld16(b + 50);
        const uint32_t s2  = q4q_ld16(b + 52);
        const uint32_t s3  = q4q_ld16(b + 54);
        const float    d   = q4_f16_to_f32((uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u)));
        const int      ib  = i0 >> 5;
        const uint32_t sw  = q4q_ld16(b + 48 + 2 * (ib >> 1));
        const int      sh  = 6 * (ib & 1);
        sc[0]              = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * 0.125f;
        sc[1]              = d * (float) (int) (2u * ((sw >> (sh + 3)) & 7u) + 1u) * 0.125f;
        const uint32_t idx = q4q_ld32(b + 4 * ib);
        const uint32_t hq  = q4q_ld16(b + 32 + 2 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t h    = (hq >> (8 * (l >> 1))) & 0xffu;
            const uint32_t hi   = (l & 1) != 0 ? (h >> 4) : h;
            const uint32_t grid = mq::packed.ternaryPairs[((idx >> (8 * l)) & 0xffu) | ((hi & 7u) << 8)];
            const bool     neg  = (hi & 8u) != 0u;
            c[2 * l]            = (int) q4f_iq1_codes((grid << 3) & 0x78787878u, neg);
            c[2 * l + 1]        = (int) q4f_iq1_codes((grid >> 1) & 0x78787878u, neg);
        }
    }
};

// Q5_1: q (five bits); d, offset m
template <> struct q4fq<q4::T_Q5_1> {
    static constexpr bool ok = true, OFF = true;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int, int (&c)[8], float (&sc)[NS], float & off) {
        sc[0]             = q4f_h16(b);
        off               = q4f_h16(b + 2);
        const uint32_t qh = q4q_ld32(b + 4);
        Q4_UNROLL
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = q4q_ld32(b + 8 + 4 * m);
            c[m]     = (int) ((w & 0x0f0f0f0fu) | (q4q_bytemask(qh >> (4 * m)) & 0x10101010u));
            c[m + 4] = (int) (((w >> 4) & 0x0f0f0f0fu) | (q4q_bytemask(qh >> (16 + 4 * m)) & 0x10101010u));
        }
    }
};

// IQ2_XS: signed grid bytes; d * (0.5 + s) * 0.25 per 16 values
template <> struct q4fq<q4::T_IQ2_XS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 2;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d  = q4f_h16(b);
        const int      ib = i0 >> 5;
        const uint32_t s  = b[66 + ib];
        sc[0]             = d * (0.5f + (float) (s & 15u)) * 0.25f;
        sc[1]             = d * (0.5f + (float) (s >> 4)) * 0.25f;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t q     = q4q_ld16(b + 2 + 2 * (4 * ib + l));
            const uint64_t grid  = mq::grids.twoRows512[q & 511u];
            const uint32_t signs = mq::signs.evenMask[q >> 9];
            c[2 * l]             = (int) q4f_signed4((uint32_t) grid, signs);
            c[2 * l + 1]         = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
        }
    }
};

// IQ2_S: signed grid bytes (10-bit index); d * (0.5 + s) * 0.25 per 16 values
template <> struct q4fq<q4::T_IQ2_S> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 2;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d   = q4f_h16(b);
        const int      ib  = i0 >> 5;
        const uint32_t s   = b[74 + ib];
        const uint32_t qh  = b[66 + ib];
        sc[0]              = d * (0.5f + (float) (s & 15u)) * 0.25f;
        sc[1]              = d * (0.5f + (float) (s >> 4)) * 0.25f;
        const uint32_t idx = q4f_ld32_u16_fast(b + 2 + 4 * ib);
        const uint32_t sg  = q4f_ld32_u16_fast(b + 34 + 4 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = mq::grids.twoRows1024[((idx >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u)];
            const uint32_t sgn  = (sg >> (8 * l)) & 0xffu;
            c[2 * l]            = (int) q4f_signed4((uint32_t) grid, sgn);
            c[2 * l + 1]        = (int) q4f_signed4((uint32_t) (grid >> 32), sgn >> 4);
        }
    }
};

// IQ3_XXS: signed grid bytes (two 4-value grid words per 8 values); d * (0.5 + s) * 0.5
template <> struct q4fq<q4::T_IQ3_XXS> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d   = q4f_h16(b);
        const int      ib  = i0 >> 5;
        const uint32_t aux = q4f_ld32_u16_fast(b + 66 + 4 * ib);
        sc[0]              = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint32_t q0  = q4f_ld32_u16_fast(b + 2 + 8 * ib);
        const uint32_t q1  = q4f_ld32_u16_fast(b + 6 + 8 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
#else
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
#endif
            const uint32_t q     = l < 2 ? q0 : q1;
            const int      sh    = 16 * (l & 1);
            c[2 * l]             = (int) q4f_signed4(mq::grids.threeRows256[(q >> sh) & 0xffu], signs);
            c[2 * l + 1]         = (int) q4f_signed4(mq::grids.threeRows256[(q >> (sh + 8)) & 0xffu], signs >> 4);
        }
    }
};

// IQ3_S: signed grid bytes (9-bit index); d * (1 + 2s)
template <> struct q4fq<q4::T_IQ3_S> {
    static constexpr bool ok = true, OFF = false;
    static constexpr int  NS = 1;
    static Q4_DEV void run(const uint8_t * b, int i0, int (&c)[8], float (&sc)[NS], float &) {
        const float    d  = q4f_h16(b);
        const int      p  = i0 >> 6;
        const int      t  = (i0 >> 5) & 1;
        const uint32_t s4 = ((uint32_t) b[106 + p] >> (4 * t)) & 15u;
        sc[0]             = d * (float) (int) (1u + 2u * s4);
        const uint32_t hb = b[66 + 2 * p + t];
        const uint32_t q0 = q4q_ld32h(b + 2 + 16 * p + 8 * t);
        const uint32_t q1 = q4q_ld32h(b + 6 + 16 * p + 8 * t);
        const uint32_t sg = q4q_ld32h(b + 74 + 8 * p + 4 * t);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t q   = l < 2 ? q0 : q1;
            const int      sh  = 16 * (l & 1);
            const uint32_t sgn = (sg >> (8 * l)) & 0xffu;
            const uint32_t i0g = ((q >> sh) & 0xffu) | ((hb << (8 - 2 * l)) & 256u);
            const uint32_t i1g = ((q >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * l)) & 256u);
            c[2 * l]           = (int) q4f_signed4(mq::grids.threeRows512[i0g], sgn);
            c[2 * l + 1]       = (int) q4f_signed4(mq::grids.threeRows512[i1g], sgn >> 4);
        }
    }
};

// the float types: value j of a 32-value unit
template <uint32_t TYPE> Q4_DEV float q4f_fval(const uint8_t * p, int j) {
    if constexpr (TYPE == q4::T_F32) {
        return q4_as_f32(q4q_ld32(p + 4 * j));
    } else if constexpr (TYPE == q4::T_F16) {
        return q4f_h16(p + 2 * j);
    } else {
        return q4_as_f32(q4q_ld16(p + 2 * j) << 16);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the activations: one 16-group per block of 32 values of a column (grid (ceil(nb / (NT / 16)), T, 1)); lane l takes
// values 2l and 2l + 1, lanes 2m and 2m + 1 join their codes into word m (and word 8 + m, P = 2) of the block

template <int NT, int P>
Q4_DEV void q4k_quantf(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_quantf: NT is a multiple of 64, at most Q4_NT_MAX");
    static_assert(P == 1 || P == 2, "q4k_quantf: P is 1 or 2");
    (void) lds;
    const int     n    = a.w.n_in;
    const int     nb   = n / 32;
    const int     blk  = it.bx() * (NT / 16) + q4_group16(it);
    const int     l    = q4_lane16(it);
    const int     ct   = a.cols != nullptr ? a.cols[it.by()] : it.by();
    const bool    live = blk < nb;
    const float * x    = a.x + (int64_t) ct * a.ldx + 32 * blk + 2 * l;
    const float   v0   = live ? x[0] : 0.0f;
    const float   v1   = live ? x[1] : 0.0f;
    const float   m    = q4_max16(it, q4_max(q4_fabsf(v0), q4_fabsf(v1)));
    const float   id   = m > 0.0f ? 127.0f / m : 0.0f;
    const float   e0   = v0 * id;
    const float   e1   = v1 * id;
    const int     h0   = (int) q4_rintf(e0);
    const int     h1   = (int) q4_rintf(e1);
    int           l0 = 0, l1 = 0;
    if constexpr (P == 2) {
        l0 = (int) q4_rintf((e0 - (float) h0) * 254.0f);
        l1 = (int) q4_rintf((e1 - (float) h1) * 254.0f);
    }
    int s = P == 2 ? 254 * (h0 + h1) + l0 + l1 : h0 + h1;
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        s += q4_shfl_xor(it, s, o);
    }
    const int ph = (h0 & 0xff) | ((h1 & 0xff) << 8);
    const int oh = q4_shfl_xor(it, ph, 1);
    const int pl = (l0 & 0xff) | ((l1 & 0xff) << 8);
    const int ol = q4_shfl_xor(it, pl, 1);
    if (live) {
        int * row = (int *) (a.y + (int64_t) ct * a.ldy);
        if ((l & 1) == 0) {
            row[8 * P * blk + (l >> 1)] = ph | (int) ((uint32_t) oh << 16);
            if constexpr (P == 2) {
                row[16 * blk + 8 + (l >> 1)] = pl | (int) ((uint32_t) ol << 16);
            }
        }
        if (l == 0) {
            float * ds   = (float *) (row + P * (n / 4));
            ds[blk]      = P == 2 ? m / 32258.0f : m / 127.0f;
            ds[nb + blk] = (float) s;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the GEMV

// the integer dot of one 32-value unit with one column's codes q (8 * P words), as a float scaled by the weight's
// scale(s), plus the offset times the column's code sum
template <typename Q, int P>
Q4_DEV float q4f_unit_dot(const int (&c)[8], const float (&sc)[Q::NS], float off, const int * q, float s) {
    float v;
    if constexpr (Q::NS == 1) {
        int ih = 0;
        Q4_UNROLL
        for (int k = 0; k < 2; ++k) {
            const q4f_w4 u = q4f_ld16(q + 4 * k);
            ih             = q4_dp4a(c[4 * k + 0], (int) u.v[0], ih);
            ih             = q4_dp4a(c[4 * k + 1], (int) u.v[1], ih);
            ih             = q4_dp4a(c[4 * k + 2], (int) u.v[2], ih);
            ih             = q4_dp4a(c[4 * k + 3], (int) u.v[3], ih);
        }
        if constexpr (P == 2) {
            int il = 0;
            Q4_UNROLL
            for (int k = 0; k < 2; ++k) {
                const q4f_w4 u = q4f_ld16(q + 8 + 4 * k);
                il             = q4_dp4a(c[4 * k + 0], (int) u.v[0], il);
                il             = q4_dp4a(c[4 * k + 1], (int) u.v[1], il);
                il             = q4_dp4a(c[4 * k + 2], (int) u.v[2], il);
                il             = q4_dp4a(c[4 * k + 3], (int) u.v[3], il);
            }
            ih = 254 * ih + il;
        }
        v = sc[0] * (float) ih;
    } else {
        int i0 = 0, i1 = 0;
        {
            const q4f_w4 u0 = q4f_ld16(q);
            const q4f_w4 u1 = q4f_ld16(q + 4);
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                i0 = q4_dp4a(c[m], (int) u0.v[m], i0);
                i1 = q4_dp4a(c[m + 4], (int) u1.v[m], i1);
            }
        }
        if constexpr (P == 2) {
            int          j0 = 0, j1 = 0;
            const q4f_w4 u0 = q4f_ld16(q + 8);
            const q4f_w4 u1 = q4f_ld16(q + 12);
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                j0 = q4_dp4a(c[m], (int) u0.v[m], j0);
                j1 = q4_dp4a(c[m + 4], (int) u1.v[m], j1);
            }
            i0 = 254 * i0 + j0;
            i1 = 254 * i1 + j1;
        }
        v = q4_fma(sc[1], (float) i1, sc[0] * (float) i0);
    }
    if constexpr (Q::OFF) {
        v = q4_fma(off, s, v);
    }
    return v;
}

template <int NT, uint32_t TYPE, int TC, int P>
Q4_DEV void q4k_gemvf(const q4_item & it, unsigned char * lds, const q4a_gemvf & g, int bx0 = 0) {
    static_assert(NT == 256, "q4k_gemvf: NT is 256 (16 groups of 16)");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvf: TC is 1, 2, 4 or 8");
    static_assert(P == 1 || P == 2, "q4k_gemvf: P is 1 or 2");
    using D                = q4d<TYPE>;
    constexpr bool  FLOATS = D::QK == 1;
    const q4a_mm &  a      = g.mm;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const int       G      = g.G;
    const int       R      = 16 / G;
    const int       nck    = g.nck;
    const int       n_out  = a.w.n_out;
    const int       nitems = (n_out + R - 1) / R * nck;  // (tile, chunk) pairs, tile-major
    const int       item0  = (it.bx() - bx0) * g.tpw * nck;
    const int       item1  = item0 + g.tpw * nck < nitems ? item0 + g.tpw * nck : nitems;
    if (base == nullptr || item0 >= item1) {
        return;  // the same for the whole work-group
    }
    const int      g16  = q4_group16(it);
    const int      rho  = g16 / G;
    const int      gi   = g16 - rho * G;
    const int      l    = q4_lane16(it);
    const int      u    = 16 * gi + l;
    const int      n    = a.w.n_in;
    const int      nb   = n / 32;
    const int      nuc  = nb / nck;                         // units per chunk
    const uint64_t rb   = a.w.row_bytes;
    const uint32_t rbc  = (uint32_t) (rb / (uint64_t) nck);  // bytes of a row's chunk
    const int      n16c = (int) ((rbc + 30u) / 16u);         // 16-byte chunks of a row's chunk (nck > 1)
    const int      xoff = FLOATS ? 0 : P * (n / 4);          // floats from a column's row to its scales
    // the segments of an item: nck == 1, the R rows of the tile as one; else chunk ck of each row
    auto seg = [&](int item, const uint8_t *& s0, int & nseg, uint32_t & len, int & n16) {
        const int tile  = item / nck;
        const int ck    = item - tile * nck;
        const int r0    = tile * R;
        const int nrows = n_out - r0 < R ? n_out - r0 : R;
        s0              = base + (uint64_t) r0 * rb + (uint64_t) ck * rbc;
        nseg            = nck == 1 ? 1 : nrows;
        len             = nck == 1 ? (uint32_t) nrows * rbc : rbc;
        n16             = nck == 1 ? (int) ((len + 30u) / 16u) : n16c;
    };
    q4f_w4          pf[q4f_kmax];
    const uint8_t * s0;
    int             nseg, n16;
    uint32_t        len;
    seg(item0, s0, nseg, len, n16);
    q4f_fetch<NT>(it, pf, s0, rb, nseg, len, n16);
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int item = item0; item < item1; ++item) {
        const int tile  = item / nck;
        const int ck    = item - tile * nck;
        const int r0    = tile * R;
        const int nrows = n_out - r0 < R ? n_out - r0 : R;
        const int r     = r0 + rho;
        const bool live = rho < nrows;
        const uint8_t * cs0 = s0;  // this item's segments
        if (item > item0) {
            q4_sync(it);  // every lane is done with the previous item's group-local memory
        }
        q4f_put<NT>(it, lds, pf, nseg * n16);
        q4_sync(it);
        if (item + 1 < item1) {
            seg(item + 1, s0, nseg, len, n16);
            q4f_fetch<NT>(it, pf, s0, rb, nseg, len, n16);  // in flight while this item is computed
        }
        if (ck == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                acc[t] = 0.0f;
            }
        }
        if (live) {
            const uint8_t * rowl = nck == 1 ? lds + ((uintptr_t) cs0 & 15u) + (uint64_t) rho * rbc
                                            : lds + 16 * rho * n16c + ((uintptr_t) (cs0 + (uint64_t) rho * rb) & 15u);
            for (int j = u; j < nuc; j += 16 * G) {
                const int ub = ck * nuc + j;  // the unit in the row
                if constexpr (FLOATS) {
                    const uint8_t * const p       = rowl + (uint64_t) j * 32u * (uint32_t) D::BYTES;
                    const float * const   x_at_ub = a.x + (int64_t) (32 * ub);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        const float * const xp = x_at_ub + (int64_t) q4k_mm_col(a, t) * a.ldx;
                        float               at = acc[t];
#if defined(__HIP_DEVICE_COMPILE__)
#    pragma nounroll
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
#    pragma unroll 1
#endif
                        for (int k = 0; k < 8; ++k) {
                            const q4f_w4 xv = q4f_ld16(xp + 4 * k);
                            at              = q4_fma(q4f_fval<TYPE>(p, 4 * k), q4_as_f32(xv.v[0]), at);
                            at              = q4_fma(q4f_fval<TYPE>(p, 4 * k + 1), q4_as_f32(xv.v[1]), at);
                            at              = q4_fma(q4f_fval<TYPE>(p, 4 * k + 2), q4_as_f32(xv.v[2]), at);
                            at              = q4_fma(q4f_fval<TYPE>(p, 4 * k + 3), q4_as_f32(xv.v[3]), at);
                        }
                        acc[t] = at;
                    }
                } else {
                    using Q = q4fq<TYPE>;
                    static_assert(Q::ok, "q4k_gemvf: no integer decoder for this type");
                    const int e0 = 32 * j;
                    int       c[8];
                    float     sc[Q::NS];
                    float     off = 0.0f;
                    Q::run(rowl + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                    const float * const x_at_ub = a.x + (int64_t) (8 * P * ub);
                    const float * const d_at_ub = a.x + (int64_t) (xoff + ub);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        const int64_t off_t = (int64_t) q4k_mm_col(a, t) * a.ldx;
                        const int *   q     = (const int *) (x_at_ub + off_t);
                        const float * ds    = d_at_ub + off_t;
                        const float   v     = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? ds[nb] : 0.0f);
                        acc[t]              = q4_fma(ds[0], v, acc[t]);
                    }
                }
            }
        }
        if (ck < nck - 1) {
            continue;
        }
        // the tile is done: every lane reduces (rule R5), rows past the end included
        float sum[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            sum[t] = q4_sum16(it, acc[t]);
        }
        if (G == 1) {
            if (live) {
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (l == t && t < a.T) {
                        q4k_mm_store<TYPE>(a, r, t, sum[t]);
                    }
                }
            }
            continue;
        }
        float * red = (float *) (lds + g.stage);  // [16 groups][TC]
        if (l == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                red[g16 * TC + t] = sum[t];
            }
        }
        q4_sync(it);
        if (live && gi == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (l == t && t < a.T) {
                    float v = red[g16 * TC + t];
                    for (int k = 1; k < G; ++k) {
                        v += red[(g16 + k) * TC + t];
                    }
                    q4k_mm_store<TYPE>(a, r, t, v);
                }
            }
        }
    }
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
// Direct-load 0-SMEM, 0-barrier T=1..8 fast GEMV for quantized matrices (Q4_K, Q5_K, Q6_K, Q8_0).
// G = 1: 16 lanes/row, 4 rows/CTA (bit-identical to q4k_gemvf G = 1).
// G = 2: 32 lanes/row, 2 rows/CTA, 0-SMEM warp-shuffle reduction (bit-identical to q4k_gemvf G = 2).
template <int NT, uint32_t TYPE, int P, int TC = 1, int G = 1>
Q4_DEV void q4k_gemvf_direct(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(NT == 64, "q4k_gemvf_direct: NT is 64 (4 groups of 16)");
    static_assert(P == 1 || P == 2, "q4k_gemvf_direct: P is 1 or 2");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvf_direct: TC is 1, 2, 4 or 8");
    static_assert(G == 1 || G == 2, "q4k_gemvf_direct: G is 1 or 2");
    static_assert(Q::ok, "q4k_gemvf_direct: integer decoder required");
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       g16  = q4_group16(it);
    const int       rho  = g16 / G;
    const int       gi   = g16 - rho * G;
    const int       r    = ((NT / 16) / G) * (it.bx() - bx0) + rho;
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const int       l    = q4_lane16(it);
    const int       u0   = 16 * gi + l;
    const int       n    = a.w.n_in;
    const int       nb   = n / 32;
    const int       xoff = P * (n / 4);
    const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    const float *   xrs[TC];
    const float *   dss[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t]       = 0.0f;
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        xrs[t]       = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        dss[t]       = xrs[t] + xoff;
    }
    if constexpr (TYPE == q4::T_Q8_0 && G == 1) {
        const uint64_t rb            = a.w.row_bytes;
        const bool     aligned_pairs = (((uintptr_t) row & 3u) == 0u) && ((rb & 3u) == 0u);
        if (aligned_pairs) {
            auto load_q8_even = [](const uint8_t * blk, int (&c)[8], float (&sc)[1]) {
                const uint32_t * const p = (const uint32_t *) blk;
                uint32_t prev = p[0];
                sc[0] = q4_f16_to_f32((uint16_t) (prev & 0xffffu));
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const uint32_t cur = p[m + 1];
                    c[m] = (int) ((prev >> 16) | (cur << 16));
                    prev = cur;
                }
            };
            auto load_q8_odd = [](const uint8_t * blk, int (&c)[8], float (&sc)[1]) {
                sc[0] = q4_f16_to_f32(*(const uint16_t *) blk);
                const uint32_t * const p = (const uint32_t *) (blk + 2);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    c[m] = (int) p[m];
                }
            };
            const int nb2 = nb & ~1;
            for (int u = 2 * l; u < nb2; u += 32) {
                {
                    int   c[8];
                    float sc[1];
                    load_q8_even(row + (uint64_t) u * 34u, c, sc);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            const int * q = (const int *) xrs[t] + 8 * P * u;
                            acc[t]        = q4_fma(dss[t][u], q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f), acc[t]);
                        }
                    }
                }
                {
                    const int u1 = u + 1;
                    int       c[8];
                    float     sc[1];
                    load_q8_odd(row + (uint64_t) u1 * 34u, c, sc);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            const int * q = (const int *) xrs[t] + 8 * P * u1;
                            acc[t]        = q4_fma(dss[t][u1], q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f), acc[t]);
                        }
                    }
                }
            }
            if ((nb & 1) != 0 && l == 0) {
                const int u = nb - 1;
                int       c[8];
                float     sc[1];
                float     off = 0.0f;
                Q::run(row + (uint64_t) u * 34u, 0, c, sc, off);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const int * q = (const int *) xrs[t] + 8 * P * u;
                        acc[t]        = q4_fma(dss[t][u], q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f), acc[t]);
                    }
                }
            }
        } else {
            for (int u = l; u < nb; u += 16) {
                int   c[8];
                float sc[1];
                float off = 0.0f;
                Q::run(row + (uint64_t) u * 34u, 0, c, sc, off);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const int * q = (const int *) xrs[t] + 8 * P * u;
                        acc[t]        = q4_fma(dss[t][u], q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f), acc[t]);
                    }
                }
            }
        }
    } else if constexpr (TYPE == q4::T_Q6_K) {
        // Coalesced 16-lane-per-superblock Q6_K direct GEMV: each lane decodes 4 contiguous
        // values in all 4 quarters of a 128-value half (192 payload bytes loaded once across
        // 16 lanes via 3 coalesced 32-bit loads/lane instead of 32 scalar uint16 loads/lane).
        const int nblk   = n >> 8;
        const int h      = l >> 3;      // 0..1
        const int m      = l & 7;       // 0..7
        const int half16 = m >> 2;      // 0..1
        const int sb_off = 192 + 8 * h + half16;
        for (int blk = gi; blk < nblk; blk += G) {
            const uint8_t * const b   = row + (uint64_t) blk * 210u;
            const uint32_t        ql0 = q4f_ld32_u16_fast(b + 64 * h + 4 * m);
            const uint32_t        ql1 = q4f_ld32_u16_fast(b + 64 * h + 32 + 4 * m);
            const uint32_t        qh0 = q4f_ld32_u16_fast(b + 128 + 32 * h + 4 * m);
            const float           d   = q4f_h16(b + 208);
            const float           s0  = d * (float) (int) (int8_t) b[sb_off + 0];
            const float           s1  = d * (float) (int) (int8_t) b[sb_off + 2];
            const float           s2  = d * (float) (int) (int8_t) b[sb_off + 4];
            const float           s3  = d * (float) (int) (int8_t) b[sb_off + 6];
            const int c0 = (int) q4q_sext6(((ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4)) ^ 0x20202020u);
            const int c1 = (int) q4q_sext6(((ql1 & 0x0f0f0f0fu) | (((qh0 >> 2) & 0x03030303u) << 4)) ^ 0x20202020u);
            const int c2 = (int) q4q_sext6((((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 4) & 0x03030303u) << 4)) ^ 0x20202020u);
            const int c3 = (int) q4q_sext6((((ql1 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 6) & 0x03030303u) << 4)) ^ 0x20202020u);
            const int ub = 8 * blk + 4 * h;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const int * const   qb = (const int *) xrs[t] + 8 * P * ub + m;
                    const float * const db = dss[t] + ub;
                    int d0 = q4_dp4a(c0, qb[0 * 8 * P], 0);
                    int d1 = q4_dp4a(c1, qb[1 * 8 * P], 0);
                    int d2 = q4_dp4a(c2, qb[2 * 8 * P], 0);
                    int d3 = q4_dp4a(c3, qb[3 * 8 * P], 0);
                    if constexpr (P == 2) {
                        d0 = 254 * d0 + q4_dp4a(c0, qb[0 * 8 * P + 8], 0);
                        d1 = 254 * d1 + q4_dp4a(c1, qb[1 * 8 * P + 8], 0);
                        d2 = 254 * d2 + q4_dp4a(c2, qb[2 * 8 * P + 8], 0);
                        d3 = 254 * d3 + q4_dp4a(c3, qb[3 * 8 * P + 8], 0);
                    }
                    acc[t] = q4_fma(db[0], s0 * (float) d0, acc[t]);
                    acc[t] = q4_fma(db[1], s1 * (float) d1, acc[t]);
                    acc[t] = q4_fma(db[2], s2 * (float) d2, acc[t]);
                    acc[t] = q4_fma(db[3], s3 * (float) d3, acc[t]);
                }
            }
        }
    } else {
        for (int u = u0; u < nb; u += 16 * G) {
            const int e0 = 32 * u;
            int       c[8];
            float     sc[Q::NS];
            float     off = 0.0f;
            Q::run(row + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const int * q = (const int *) xrs[t] + 8 * P * u;
                    const float v = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? dss[t][nb + u] : 0.0f);
                    acc[t]        = q4_fma(dss[t][u], v, acc[t]);
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            float sum = q4_sum16(it, acc[t]);
            if constexpr (G == 2) {
                sum = sum + q4_shfl_xor(it, sum, 16);
            }
            if (gi == 0 && l == 0) {
                q4k_mm_store<TYPE>(a, r, t, sum);
            }
        }
    }
}
// H42f 4-row-per-group direct Q6_K GEMV for T=1 (G=1: 16 rows/CTA; G=2: 8 rows/CTA; NT=64, 0 SMEM, 0 barriers):
//   Loads quantized x (8 int32s + 4 scales for P=2) ONCE per superblock and dots against 4 contiguous rows,
//   cutting L1/L2 activation traffic 4x while keeping exact per-row accumulation order (bit-exact with q4k_gemvf_direct).
template <int NT, int P, int G = 1>
Q4_DEV void q4k_gemvf_direct_q6k_r4(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 64 && (P == 1 || P == 2) && (G == 1 || G == 2), "q4k_gemvf_direct_q6k_r4: invalid params");
    const uint8_t * const base = q4d_expert(a.w, 0);
    const int             g16  = q4_group16(it);
    const int             rho  = g16 / G;
    const int             gi   = g16 - rho * G;
    const int             r0   = (((NT / 16) / G) * (it.bx() - bx0) + rho) * 4;
    if (base == nullptr || r0 >= a.w.n_out) return;

    const int      l      = q4_lane16(it);
    const int      n      = a.w.n_in;
    const int      nblk   = n >> 8;
    const int      h      = l >> 3;      // 0..1
    const int      m      = l & 7;       // 0..7
    const int      half16 = m >> 2;      // 0..1
    const int      sh_s   = 8 * half16;
    const int      xoff   = P * (n / 4);
    const uint64_t rb     = a.w.row_bytes;
    const float * const xr = a.x + (int64_t) q4k_mm_col(a, 0) * a.ldx;
    const float * const ds = xr + xoff;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool  live[4];
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        live[k] = (r0 + k < a.w.n_out);
    }
    const uint64_t r_off0 = (uint64_t) r0 * rb;
    const uint64_t r_off1 = live[1] ? (r_off0 + rb) : r_off0;
    const uint64_t r_off2 = live[2] ? (r_off0 + 2u * rb) : r_off0;
    const uint64_t r_off3 = live[3] ? (r_off0 + 3u * rb) : r_off0;
    const int      ql0_d  = 64 * h + 4 * m;
    const int      ql1_d  = ql0_d + 32;
    const int      qh0_d  = 128 + 32 * h + 4 * m;
    const int      sc_d   = 192 + 8 * h;

    for (int blk = gi; blk < nblk; blk += G) {
        const uint64_t boff = (uint64_t) blk * 210u;
        const uint8_t * const b0 = base + r_off0 + boff;
        const uint8_t * const b1 = base + r_off1 + boff;
        const uint8_t * const b2 = base + r_off2 + boff;
        const uint8_t * const b3 = base + r_off3 + boff;

        const uint32_t ql0_0 = q4f_ld32_u16_fast(b0 + ql0_d);
        const uint32_t ql1_0 = q4f_ld32_u16_fast(b0 + ql1_d);
        const uint32_t qh0_0 = q4f_ld32_u16_fast(b0 + qh0_d);
        uint64_t sc8_0 = 0u; memcpy(&sc8_0, b0 + sc_d, 8);
        const uint16_t dh_0  = (uint16_t) q4q_ld16(b0 + 208);

        const uint32_t ql0_1 = q4f_ld32_u16_fast(b1 + ql0_d);
        const uint32_t ql1_1 = q4f_ld32_u16_fast(b1 + ql1_d);
        const uint32_t qh0_1 = q4f_ld32_u16_fast(b1 + qh0_d);
        uint64_t sc8_1 = 0u; memcpy(&sc8_1, b1 + sc_d, 8);
        const uint16_t dh_1  = (uint16_t) q4q_ld16(b1 + 208);

        const uint32_t ql0_2 = q4f_ld32_u16_fast(b2 + ql0_d);
        const uint32_t ql1_2 = q4f_ld32_u16_fast(b2 + ql1_d);
        const uint32_t qh0_2 = q4f_ld32_u16_fast(b2 + qh0_d);
        uint64_t sc8_2 = 0u; memcpy(&sc8_2, b2 + sc_d, 8);
        const uint16_t dh_2  = (uint16_t) q4q_ld16(b2 + 208);

        const uint32_t ql0_3 = q4f_ld32_u16_fast(b3 + ql0_d);
        const uint32_t ql1_3 = q4f_ld32_u16_fast(b3 + ql1_d);
        const uint32_t qh0_3 = q4f_ld32_u16_fast(b3 + qh0_d);
        uint64_t sc8_3 = 0u; memcpy(&sc8_3, b3 + sc_d, 8);
        const uint16_t dh_3  = (uint16_t) q4q_ld16(b3 + 208);

        const int           ub = 8 * blk + 4 * h;
        const int * const   qb = (const int *) xr + 8 * P * ub + m;
        const float * const db = ds + ub;
        const int q0h = qb[0 * 8 * P];
        const int q1h = qb[1 * 8 * P];
        const int q2h = qb[2 * 8 * P];
        const int q3h = qb[3 * 8 * P];
        int q0l = 0, q1l = 0, q2l = 0, q3l = 0;
        int neg0, neg1, neg2, neg3;
        if constexpr (P == 2) {
            q0l = qb[0 * 8 * P + 8];
            q1l = qb[1 * 8 * P + 8];
            q2l = qb[2 * 8 * P + 8];
            q3l = qb[3 * 8 * P + 8];
            const int sh0 = q4_dp4a(0x01010101, q0h, 0);
            const int sh1 = q4_dp4a(0x01010101, q1h, 0);
            const int sh2 = q4_dp4a(0x01010101, q2h, 0);
            const int sh3 = q4_dp4a(0x01010101, q3h, 0);
            neg0 = -(((sh0 << 8) - (sh0 << 1) + q4_dp4a(0x01010101, q0l, 0)) << 5);
            neg1 = -(((sh1 << 8) - (sh1 << 1) + q4_dp4a(0x01010101, q1l, 0)) << 5);
            neg2 = -(((sh2 << 8) - (sh2 << 1) + q4_dp4a(0x01010101, q2l, 0)) << 5);
            neg3 = -(((sh3 << 8) - (sh3 << 1) + q4_dp4a(0x01010101, q3l, 0)) << 5);
        } else {
            neg0 = -(q4_dp4a(0x01010101, q0h, 0) << 5);
            neg1 = -(q4_dp4a(0x01010101, q1h, 0) << 5);
            neg2 = -(q4_dp4a(0x01010101, q2h, 0) << 5);
            neg3 = -(q4_dp4a(0x01010101, q3h, 0) << 5);
        }
        const float db0 = db[0], db1 = db[1], db2 = db[2], db3 = db[3];
        auto do_row = [&](int k, uint32_t ql0, uint32_t ql1, uint32_t qh0, uint64_t sc8, uint16_t dh) {
            if (!live[k]) return;
            const float d  = q4_f16_to_f32(dh);
            const float s0 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 0)) & 0xffu);
            const float s1 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 16)) & 0xffu);
            const float s2 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 32)) & 0xffu);
            const float s3 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 48)) & 0xffu);
            const int u0 = (int) ((ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4));
            const int u1 = (int) ((ql1 & 0x0f0f0f0fu) | (((qh0 >> 2) & 0x03030303u) << 4));
            const int u2 = (int) (((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 4) & 0x03030303u) << 4));
            const int u3 = (int) (((ql1 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 6) & 0x03030303u) << 4));
            const int d0 = q4_dp4a(u0, q0h, 0);
            const int d1 = q4_dp4a(u1, q1h, 0);
            const int d2 = q4_dp4a(u2, q2h, 0);
            const int d3 = q4_dp4a(u3, q3h, 0);
            float f0, f1, f2, f3;
            if constexpr (P == 2) {
                f0 = q4_fma(254.0f, (float) d0, (float) q4_dp4a(u0, q0l, neg0));
                f1 = q4_fma(254.0f, (float) d1, (float) q4_dp4a(u1, q1l, neg1));
                f2 = q4_fma(254.0f, (float) d2, (float) q4_dp4a(u2, q2l, neg2));
                f3 = q4_fma(254.0f, (float) d3, (float) q4_dp4a(u3, q3l, neg3));
            } else {
                f0 = (float) (d0 + neg0);
                f1 = (float) (d1 + neg1);
                f2 = (float) (d2 + neg2);
                f3 = (float) (d3 + neg3);
            }
            acc[k] = q4_fma(db0, s0 * f0, acc[k]);
            acc[k] = q4_fma(db1, s1 * f1, acc[k]);
            acc[k] = q4_fma(db2, s2 * f2, acc[k]);
            acc[k] = q4_fma(db3, s3 * f3, acc[k]);
        };
        do_row(0, ql0_0, ql1_0, qh0_0, sc8_0, dh_0);
        do_row(1, ql0_1, ql1_1, qh0_1, sc8_1, dh_1);
        do_row(2, ql0_2, ql1_2, qh0_2, sc8_2, dh_2);
        do_row(3, ql0_3, ql1_3, qh0_3, sc8_3, dh_3);
    }

    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        if (!live[k]) continue;
        float sum = q4_sum16(it, acc[k]);
        if constexpr (G == 2) {
            sum = sum + q4_shfl_xor(it, sum, 16);
        }
        if (gi == 0 && l == 0) {
            q4k_mm_store<q4::T_Q6_K>(a, r0 + k, 0, sum);
        }
    }
}

// H42f 2-row-per-group direct Q6_K GEMV for T=2..8 verify windows (bit-exact with q4k_gemvf_direct).
template <int NT, int P, int TC, int G = 1>
Q4_DEV void q4k_gemvf_direct_q6k_r2(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 64 && (P == 1 || P == 2) && (G == 1 || G == 2), "q4k_gemvf_direct_q6k_r2: invalid params");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvf_direct_q6k_r2: TC is 1, 2, 4 or 8");
    const uint8_t * const base = q4d_expert(a.w, 0);
    const int             g16  = q4_group16(it);
    const int             rho  = g16 / G;
    const int             gi   = g16 - rho * G;
    const int             r0   = (((NT / 16) / G) * (it.bx() - bx0) + rho) * 2;
    if (base == nullptr || r0 >= a.w.n_out) return;

    const int      l      = q4_lane16(it);
    const int      n      = a.w.n_in;
    const int      nblk   = n >> 8;
    const int      h      = l >> 3;
    const int      m      = l & 7;
    const int      half16 = m >> 2;
    const int      xoff   = P * (n / 4);
    const uint64_t rb     = a.w.row_bytes;
    const bool     has1   = (r0 + 1 < a.w.n_out);
    const uint8_t * row0  = base + (uint64_t) r0 * rb;
    const uint8_t * row1  = has1 ? (row0 + rb) : row0;

    float acc0[TC], acc1[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int blk = gi; blk < nblk; blk += G) {
        const uint64_t        boff = (uint64_t) blk * 210u;
        const uint8_t * const b0   = row0 + boff;
        const uint32_t        ql0a = q4f_ld32_u16_fast(b0 + 64 * h + 4 * m);
        const uint32_t        ql1a = q4f_ld32_u16_fast(b0 + 64 * h + 32 + 4 * m);
        const uint32_t        qh0a = q4f_ld32_u16_fast(b0 + 128 + 32 * h + 4 * m);
        const float           da   = q4f_h16(b0 + 208);
        uint64_t              sca  = 0u;
        memcpy(&sca, b0 + 192 + 8 * h, 8);
        const int             sh_s = 8 * half16;
        const float           s0a  = da * (float) (int) (int8_t) ((sca >> (sh_s + 0)) & 0xffu);
        const float           s1a  = da * (float) (int) (int8_t) ((sca >> (sh_s + 16)) & 0xffu);
        const float           s2a  = da * (float) (int) (int8_t) ((sca >> (sh_s + 32)) & 0xffu);
        const float           s3a  = da * (float) (int) (int8_t) ((sca >> (sh_s + 48)) & 0xffu);
        const int c0a = (int) q4q_sext6(((ql0a & 0x0f0f0f0fu) | ((qh0a & 0x03030303u) << 4)) ^ 0x20202020u);
        const int c1a = (int) q4q_sext6(((ql1a & 0x0f0f0f0fu) | (((qh0a >> 2) & 0x03030303u) << 4)) ^ 0x20202020u);
        const int c2a = (int) q4q_sext6((((ql0a >> 4) & 0x0f0f0f0fu) | (((qh0a >> 4) & 0x03030303u) << 4)) ^ 0x20202020u);
        const int c3a = (int) q4q_sext6((((ql1a >> 4) & 0x0f0f0f0fu) | (((qh0a >> 6) & 0x03030303u) << 4)) ^ 0x20202020u);

        int c0b = 0, c1b = 0, c2b = 0, c3b = 0;
        float s0b = 0.0f, s1b = 0.0f, s2b = 0.0f, s3b = 0.0f;
        if (has1) {
            const uint8_t * const b1   = row1 + boff;
            const uint32_t        ql0b = q4f_ld32_u16_fast(b1 + 64 * h + 4 * m);
            const uint32_t        ql1b = q4f_ld32_u16_fast(b1 + 64 * h + 32 + 4 * m);
            const uint32_t        qh0b = q4f_ld32_u16_fast(b1 + 128 + 32 * h + 4 * m);
            const float           dbw  = q4f_h16(b1 + 208);
            uint64_t              scb  = 0u;
            memcpy(&scb, b1 + 192 + 8 * h, 8);
            s0b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 0)) & 0xffu);
            s1b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 16)) & 0xffu);
            s2b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 32)) & 0xffu);
            s3b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 48)) & 0xffu);
            c0b = (int) q4q_sext6(((ql0b & 0x0f0f0f0fu) | ((qh0b & 0x03030303u) << 4)) ^ 0x20202020u);
            c1b = (int) q4q_sext6(((ql1b & 0x0f0f0f0fu) | (((qh0b >> 2) & 0x03030303u) << 4)) ^ 0x20202020u);
            c2b = (int) q4q_sext6((((ql0b >> 4) & 0x0f0f0f0fu) | (((qh0b >> 4) & 0x03030303u) << 4)) ^ 0x20202020u);
            c3b = (int) q4q_sext6((((ql1b >> 4) & 0x0f0f0f0fu) | (((qh0b >> 6) & 0x03030303u) << 4)) ^ 0x20202020u);
        }

        const int ub = 8 * blk + 4 * h;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t >= a.T) continue;
            const float * const xr  = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
            const int * const   qb  = (const int *) xr + 8 * P * ub + m;
            const float * const db  = xr + xoff + ub;
            const int           q0h = qb[0 * 8 * P];
            const int           q1h = qb[1 * 8 * P];
            const int           q2h = qb[2 * 8 * P];
            const int           q3h = qb[3 * 8 * P];
            int d0a = q4_dp4a(c0a, q0h, 0), d1a = q4_dp4a(c1a, q1h, 0), d2a = q4_dp4a(c2a, q2h, 0), d3a = q4_dp4a(c3a, q3h, 0);
            int d0b = has1 ? q4_dp4a(c0b, q0h, 0) : 0;
            int d1b = has1 ? q4_dp4a(c1b, q1h, 0) : 0;
            int d2b = has1 ? q4_dp4a(c2b, q2h, 0) : 0;
            int d3b = has1 ? q4_dp4a(c3b, q3h, 0) : 0;
            if constexpr (P == 2) {
                const int q0l = qb[0 * 8 * P + 8];
                const int q1l = qb[1 * 8 * P + 8];
                const int q2l = qb[2 * 8 * P + 8];
                const int q3l = qb[3 * 8 * P + 8];
                d0a = 254 * d0a + q4_dp4a(c0a, q0l, 0);
                d1a = 254 * d1a + q4_dp4a(c1a, q1l, 0);
                d2a = 254 * d2a + q4_dp4a(c2a, q2l, 0);
                d3a = 254 * d3a + q4_dp4a(c3a, q3l, 0);
                if (has1) {
                    d0b = 254 * d0b + q4_dp4a(c0b, q0l, 0);
                    d1b = 254 * d1b + q4_dp4a(c1b, q1l, 0);
                    d2b = 254 * d2b + q4_dp4a(c2b, q2l, 0);
                    d3b = 254 * d3b + q4_dp4a(c3b, q3l, 0);
                }
            }
            const float db0 = db[0], db1 = db[1], db2 = db[2], db3 = db[3];
            acc0[t] = q4_fma(db0, s0a * (float) d0a, acc0[t]);
            acc0[t] = q4_fma(db1, s1a * (float) d1a, acc0[t]);
            acc0[t] = q4_fma(db2, s2a * (float) d2a, acc0[t]);
            acc0[t] = q4_fma(db3, s3a * (float) d3a, acc0[t]);
            if (has1) {
                acc1[t] = q4_fma(db0, s0b * (float) d0b, acc1[t]);
                acc1[t] = q4_fma(db1, s1b * (float) d1b, acc1[t]);
                acc1[t] = q4_fma(db2, s2b * (float) d2b, acc1[t]);
                acc1[t] = q4_fma(db3, s3b * (float) d3b, acc1[t]);
            }
        }
    }

    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (t >= a.T) continue;
        float sum0 = q4_sum16(it, acc0[t]);
        if constexpr (G == 2) sum0 = sum0 + q4_shfl_xor(it, sum0, 16);
        if (gi == 0 && l == 0) q4k_mm_store<q4::T_Q6_K>(a, r0, t, sum0);
        if (has1) {
            float sum1 = q4_sum16(it, acc1[t]);
            if constexpr (G == 2) sum1 = sum1 + q4_shfl_xor(it, sum1, 16);
            if (gi == 0 && l == 0) q4k_mm_store<q4::T_Q6_K>(a, r0 + 1, t, sum1);
        }
    }
}

// Cooperative LDS-staged 2-row-per-group direct Q6_K GEMV for verify windows (TC = 2, 4, 8; NT = 128).
// Stages quantized activations (qh, ql, precomputed -32 offset neg, and db scales) once per superblock
// across all 8 groups (16/G rows per CTA) in a zero-bank-conflict [TC][4][G][16] layout, overlaps global
// weight loads with cooperative activation loads before q4_sync, and preserves exact integer dot + FP32 FMA
// reduction order (100% bit-exact with q4k_gemvf_direct_q6k_r4 at the same G).
template <int NT, int P, int TC, int G = 1>
Q4_DEV void q4k_gemvf_direct_q6k_r2_lds(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 128 && (P == 1 || P == 2) && (G == 1 || G == 2), "q4k_gemvf_direct_q6k_r2_lds: invalid params");
    static_assert(TC == 2 || TC == 4 || TC == 8, "q4k_gemvf_direct_q6k_r2_lds: TC is 2, 4 or 8");
    const uint8_t * const base = q4d_expert(a.w, 0);
    if (base == nullptr) return;

    const int      tid    = it.tid();
    const int      g16    = q4_group16(it);
    const int      rho    = g16 / G;
    const int      gi     = g16 - rho * G;
    const int      r0     = (((NT / 16) / G) * (it.bx() - bx0) + rho) * 2;
    const bool     live0  = (r0 < a.w.n_out);
    const bool     live1  = (r0 + 1 < a.w.n_out);

    const int      l      = q4_lane16(it);
    const int      n      = a.w.n_in;
    const int      nblk   = n >> 8;
    const int      h      = l >> 3;
    const int      m      = l & 7;
    const int      half16 = m >> 2;
    const int      sh_s   = 8 * half16;
    const int      xoff   = P * (n >> 2);
    const uint64_t rb     = a.w.row_bytes;
    const uint8_t * const row0 = live0 ? (base + (uint64_t) r0 * rb) : base;
    const uint8_t * const row1 = live1 ? (row0 + rb) : row0;
    const int      ql0_d  = 64 * h + 4 * m;
    const int      ql1_d  = ql0_d + 32;
    const int      qh0_d  = 128 + 32 * h + 4 * m;
    const int      sc_d   = 192 + 8 * h;

    __shared__ int   s_qh[TC][4][G][16];
    __shared__ int   s_ql[P == 2 ? TC : 1][4][G][16];
    __shared__ int   s_neg[TC][4][G][16];
    __shared__ float s_db[TC][G][8];

    const float * xrs[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const int ct = (t < a.T) ? t : 0;
        xrs[t]       = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
    }

    float acc0[TC], acc1[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (int blk0 = 0; blk0 < nblk; blk0 += G) {
        const int g_cnt = (G == 2 && blk0 + 1 < nblk) ? 2 : 1;
        const int tot_w = g_cnt * a.T * 64;
        for (int idx = tid; idx < tot_w; idx += NT) {
            const int w     = idx & 63;
            const int st    = idx >> 6;
            const int sg    = (G == 2 && g_cnt == 2) ? (st & 1) : 0;
            const int t     = (G == 2 && g_cnt == 2) ? (st >> 1) : st;
            const int u     = w >> 3;
            const int mw    = w & 7;
            const int ub    = 8 * (blk0 + sg) + u;
            const float * xr = xrs[t];
            const int * qb  = (const int *) xr + 8 * P * ub + mw;
            const int qh    = qb[0];
            int ql = 0, neg = 0;
            if constexpr (P == 2) {
                ql = qb[8];
                const int sh = q4_dp4a(0x01010101, qh, 0);
                neg = -(((sh << 8) - (sh << 1) + q4_dp4a(0x01010101, ql, 0)) << 5);
            } else {
                neg = -(q4_dp4a(0x01010101, qh, 0) << 5);
            }
            const int hw   = u >> 2;
            const int qtrw = u & 3;
            const int lw   = (hw << 3) | mw;
            s_qh[t][qtrw][sg][lw]  = qh;
            if constexpr (P == 2) {
                s_ql[t][qtrw][sg][lw] = ql;
            }
            s_neg[t][qtrw][sg][lw] = neg;
            if (mw == 0) {
                s_db[t][sg][u] = xr[xoff + ub];
            }
        }

        // Overlap global weight loads with cooperative activation loads before q4_sync.
        // row0/row1 clamp out-of-bounds rows to valid base memory so the inner loop has zero live1 divergence.
        const int blk = blk0 + gi;
        uint32_t ql0a = 0u, ql1a = 0u, qh0a = 0u;
        uint64_t sca  = 0u;
        uint16_t dha  = 0u;
        uint32_t ql0b = 0u, ql1b = 0u, qh0b = 0u;
        uint64_t scb  = 0u;
        uint16_t dhb  = 0u;
        if (blk < nblk) {
            const uint64_t boff = (uint64_t) blk * 210u;
            const uint8_t * const b0 = row0 + boff;
            ql0a = q4f_ld32_u16_fast(b0 + ql0_d);
            ql1a = q4f_ld32_u16_fast(b0 + ql1_d);
            qh0a = q4f_ld32_u16_fast(b0 + qh0_d);
            memcpy(&sca, b0 + sc_d, 8);
            dha = (uint16_t) q4q_ld16(b0 + 208);

            const uint8_t * const b1 = row1 + boff;
            ql0b = q4f_ld32_u16_fast(b1 + ql0_d);
            ql1b = q4f_ld32_u16_fast(b1 + ql1_d);
            qh0b = q4f_ld32_u16_fast(b1 + qh0_d);
            memcpy(&scb, b1 + sc_d, 8);
            dhb = (uint16_t) q4q_ld16(b1 + 208);
        }

        q4_sync(it);

        if (blk < nblk) {
            const float da  = q4_f16_to_f32(dha);
            const float s0a = da * (float) (int) (int8_t) ((sca >> (sh_s + 0)) & 0xffu);
            const float s1a = da * (float) (int) (int8_t) ((sca >> (sh_s + 16)) & 0xffu);
            const float s2a = da * (float) (int) (int8_t) ((sca >> (sh_s + 32)) & 0xffu);
            const float s3a = da * (float) (int) (int8_t) ((sca >> (sh_s + 48)) & 0xffu);
            const int u0a = (int) ((ql0a & 0x0f0f0f0fu) | ((qh0a & 0x03030303u) << 4));
            const int u1a = (int) ((ql1a & 0x0f0f0f0fu) | (((qh0a >> 2) & 0x03030303u) << 4));
            const int u2a = (int) (((ql0a >> 4) & 0x0f0f0f0fu) | (((qh0a >> 4) & 0x03030303u) << 4));
            const int u3a = (int) (((ql1a >> 4) & 0x0f0f0f0fu) | (((qh0a >> 6) & 0x03030303u) << 4));

            const float dbw = q4_f16_to_f32(dhb);
            const float s0b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 0)) & 0xffu);
            const float s1b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 16)) & 0xffu);
            const float s2b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 32)) & 0xffu);
            const float s3b = dbw * (float) (int) (int8_t) ((scb >> (sh_s + 48)) & 0xffu);
            const int u0b = (int) ((ql0b & 0x0f0f0f0fu) | ((qh0b & 0x03030303u) << 4));
            const int u1b = (int) ((ql1b & 0x0f0f0f0fu) | (((qh0b >> 2) & 0x03030303u) << 4));
            const int u2b = (int) (((ql0b >> 4) & 0x0f0f0f0fu) | (((qh0b >> 4) & 0x03030303u) << 4));
            const int u3b = (int) (((ql1b >> 4) & 0x0f0f0f0fu) | (((qh0b >> 6) & 0x03030303u) << 4));

            const int db_base = 4 * h;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (t >= a.T) continue;
                const int q0h  = s_qh[t][0][gi][l];
                const int q1h  = s_qh[t][1][gi][l];
                const int q2h  = s_qh[t][2][gi][l];
                const int q3h  = s_qh[t][3][gi][l];
                const int neg0 = s_neg[t][0][gi][l];
                const int neg1 = s_neg[t][1][gi][l];
                const int neg2 = s_neg[t][2][gi][l];
                const int neg3 = s_neg[t][3][gi][l];
                const int d0a = q4_dp4a(u0a, q0h, 0);
                const int d1a = q4_dp4a(u1a, q1h, 0);
                const int d2a = q4_dp4a(u2a, q2h, 0);
                const int d3a = q4_dp4a(u3a, q3h, 0);
                const int d0b = q4_dp4a(u0b, q0h, 0);
                const int d1b = q4_dp4a(u1b, q1h, 0);
                const int d2b = q4_dp4a(u2b, q2h, 0);
                const int d3b = q4_dp4a(u3b, q3h, 0);
                float f0a, f1a, f2a, f3a, f0b, f1b, f2b, f3b;
                if constexpr (P == 2) {
                    const int q0l = s_ql[t][0][gi][l];
                    const int q1l = s_ql[t][1][gi][l];
                    const int q2l = s_ql[t][2][gi][l];
                    const int q3l = s_ql[t][3][gi][l];
                    // Bit-exact in FP32: |254*d| <= 8.19e6 < 2^23, |dl+neg| <= 4.21e6 < 2^23, |sum| <= 4.18e6 < 2^23.
                    // Avoids quarter-rate 64-bit v_mad_u64_u32 on RDNA3 while keeping full-rate dual-issue FMA.
                    f0a = q4_fma(254.0f, (float) d0a, (float) q4_dp4a(u0a, q0l, neg0));
                    f1a = q4_fma(254.0f, (float) d1a, (float) q4_dp4a(u1a, q1l, neg1));
                    f2a = q4_fma(254.0f, (float) d2a, (float) q4_dp4a(u2a, q2l, neg2));
                    f3a = q4_fma(254.0f, (float) d3a, (float) q4_dp4a(u3a, q3l, neg3));
                    f0b = q4_fma(254.0f, (float) d0b, (float) q4_dp4a(u0b, q0l, neg0));
                    f1b = q4_fma(254.0f, (float) d1b, (float) q4_dp4a(u1b, q1l, neg1));
                    f2b = q4_fma(254.0f, (float) d2b, (float) q4_dp4a(u2b, q2l, neg2));
                    f3b = q4_fma(254.0f, (float) d3b, (float) q4_dp4a(u3b, q3l, neg3));
                } else {
                    f0a = (float) (d0a + neg0); f1a = (float) (d1a + neg1);
                    f2a = (float) (d2a + neg2); f3a = (float) (d3a + neg3);
                    f0b = (float) (d0b + neg0); f1b = (float) (d1b + neg1);
                    f2b = (float) (d2b + neg2); f3b = (float) (d3b + neg3);
                }
                const float db0 = s_db[t][gi][db_base + 0];
                const float db1 = s_db[t][gi][db_base + 1];
                const float db2 = s_db[t][gi][db_base + 2];
                const float db3 = s_db[t][gi][db_base + 3];
                acc0[t] = q4_fma(db0, s0a * f0a, acc0[t]);
                acc0[t] = q4_fma(db1, s1a * f1a, acc0[t]);
                acc0[t] = q4_fma(db2, s2a * f2a, acc0[t]);
                acc0[t] = q4_fma(db3, s3a * f3a, acc0[t]);
                acc1[t] = q4_fma(db0, s0b * f0b, acc1[t]);
                acc1[t] = q4_fma(db1, s1b * f1b, acc1[t]);
                acc1[t] = q4_fma(db2, s2b * f2b, acc1[t]);
                acc1[t] = q4_fma(db3, s3b * f3b, acc1[t]);
            }
        }
        if (blk0 + G < nblk) {
            q4_sync(it);
        }
    }

    if (!live0) return;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (t >= a.T) continue;
        float sum0 = q4_sum16(it, acc0[t]);
        if constexpr (G == 2) sum0 = sum0 + q4_shfl_xor(it, sum0, 16);
        if (gi == 0 && l == 0) q4k_mm_store<q4::T_Q6_K>(a, r0, t, sum0);
        if (live1) {
            float sum1 = q4_sum16(it, acc1[t]);
            if constexpr (G == 2) sum1 = sum1 + q4_shfl_xor(it, sum1, 16);
            if (gi == 0 && l == 0) q4k_mm_store<q4::T_Q6_K>(a, r0 + 1, t, sum1);
        }
    }
}

// CU-aware and warp-width-aware Q6_K G selection (invariant across T so T=1 and T=2..8 remain bit-exact).
// Keeps G=1 whenever 16 rows/CTA already fills >= 4 CTAs/CU (wave32) or >= 3 CTAs/CU (wave64), cutting
// cooperative LDS activation traffic and LDS footprint in half while preserving full wave occupancy.
static inline bool q4f_q6k_use_g2(int total_rows, int n_in, int scale_cu, int dev_cu, int warp_size) {
    if (n_in < 512) return false;
    const int eff_cu = (scale_cu > 0) ? scale_cu : (dev_cu > 0 ? dev_cu : 40);
    const int target_ctas = eff_cu * (warp_size >= 64 ? 3 : 4);
    const int ctas_g1 = (total_rows + 15) / 16;
    return ctas_g1 < target_ctas;
}

// H29f / H42c2 2-row-per-group direct Q8_0 GEMV for T=1..8 (8 rows/CTA, 16 lanes/row, NT=64, 0 SMEM, 0 barriers):
//   Shares x quantization loads across 2 output rows and reads Q8_0 weights once across TC tokens using zero-divergence
//   even/odd Q8_0 block pairing (68B = 17x aligned uint32 loads vs 34x uint16 loads). Bit-exact across T=1 and T=2..8.
template <int NT, int P, int TC = 1>
Q4_DEV void q4k_gemvf_direct_q8_r2(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    using Q = q4fq<q4::T_Q8_0>;
    static_assert(NT == 64 && (P == 1 || P == 2) && (TC == 1 || TC == 2 || TC == 4 || TC == 8),
                  "q4k_gemvf_direct_q8_r2: NT=64, P in {1,2}, TC in {1,2,4,8}");
    const uint8_t * const base = q4d_expert(a.w, 0);
    const int             g16  = q4_group16(it);
    const int             r0   = 8 * (it.bx() - bx0) + 2 * g16;
    const int             r1   = r0 + 1;
    if (base == nullptr || r0 >= a.w.n_out) return;
    const bool has_r1 = (r1 < a.w.n_out);
    const int  l      = q4_lane16(it);
    const int  n      = a.w.n_in;
    const int  nb     = n >> 5;
    const int  xoff   = P * (n >> 2);
    const uint64_t rb = a.w.row_bytes;
    const uint8_t * const row0 = base + (uint64_t) r0 * rb;
    const uint8_t * const row1 = has_r1 ? (row0 + rb) : row0;
    const bool aligned_pairs = (((uintptr_t) row0 & 3u) == 0u) && ((rb & 3u) == 0u);

    auto load_q8_even = [](const uint8_t * blk, int (&c)[8], float (&sc)[1]) {
        const uint32_t * const p = (const uint32_t *) blk;
        uint32_t prev = p[0];
        sc[0] = q4_f16_to_f32((uint16_t) (prev & 0xffffu));
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            const uint32_t cur = p[m + 1];
            c[m] = (int) ((prev >> 16) | (cur << 16));
            prev = cur;
        }
    };
    auto load_q8_odd = [](const uint8_t * blk, int (&c)[8], float (&sc)[1]) {
        sc[0] = q4_f16_to_f32(*(const uint16_t *) blk);
        const uint32_t * const p = (const uint32_t *) (blk + 2);
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            c[m] = (int) p[m];
        }
    };

    float acc0[TC];
    float acc1[TC];
    const float * xrs[TC];
    const float * dss[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
        const int ct = (TC == 1 || t < a.T) ? t : 0;
        xrs[t]       = a.x + (int64_t) q4k_mm_col(a, ct) * a.ldx;
        dss[t]       = xrs[t] + xoff;
    }

    auto dot_block_all_t = [&](int u, const int (&c0)[8], const float (&sc0)[1],
                               const int (&c1)[8], const float (&sc1)[1]) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const int * const q = (const int *) xrs[t] + 8 * P * u;
                const float       d = dss[t][u];
                const q4f_w4      qh0 = q4f_ld16(q);
                const q4f_w4      qh1 = q4f_ld16(q + 4);
                const int         qh[8] = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                           (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                int ih0 = 0, ih1 = 0;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    ih0 = q4_dp4a(c0[m], qh[m], ih0);
                    if (has_r1) ih1 = q4_dp4a(c1[m], qh[m], ih1);
                }
                if constexpr (P == 2) {
                    const q4f_w4 ql0 = q4f_ld16(q + 8);
                    const q4f_w4 ql1 = q4f_ld16(q + 12);
                    const int    ql[8] = {(int) ql0.v[0], (int) ql0.v[1], (int) ql0.v[2], (int) ql0.v[3],
                                          (int) ql1.v[0], (int) ql1.v[1], (int) ql1.v[2], (int) ql1.v[3]};
                    int il0 = 0, il1 = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        il0 = q4_dp4a(c0[m], ql[m], il0);
                        if (has_r1) il1 = q4_dp4a(c1[m], ql[m], il1);
                    }
                    ih0 = 254 * ih0 + il0;
                    if (has_r1) ih1 = 254 * ih1 + il1;
                }
                acc0[t] = q4_fma(d, sc0[0] * (float) ih0, acc0[t]);
                if (has_r1) {
                    acc1[t] = q4_fma(d, sc1[0] * (float) ih1, acc1[t]);
                }
            }
        }
    };

    if (aligned_pairs) {
        const int nb2 = nb & ~1;
        for (int u = 2 * l; u < nb2; u += 32) {
            // Even block u
            {
                int c0[8], c1[8]; float sc0[1], sc1[1];
                load_q8_even(row0 + (uint64_t) u * 34u, c0, sc0);
                if (has_r1) load_q8_even(row1 + (uint64_t) u * 34u, c1, sc1);
                dot_block_all_t(u, c0, sc0, c1, sc1);
            }
            // Odd block u + 1
            {
                const int u1 = u + 1;
                int c0[8], c1[8]; float sc0[1], sc1[1];
                load_q8_odd(row0 + (uint64_t) u1 * 34u, c0, sc0);
                if (has_r1) load_q8_odd(row1 + (uint64_t) u1 * 34u, c1, sc1);
                dot_block_all_t(u1, c0, sc0, c1, sc1);
            }
        }
        if ((nb & 1) != 0 && l == 0) {
            const int u = nb - 1;
            int c0[8], c1[8]; float sc0[1], sc1[1]; float off = 0.0f;
            Q::run(row0 + (uint64_t) u * 34u, 0, c0, sc0, off);
            if (has_r1) Q::run(row1 + (uint64_t) u * 34u, 0, c1, sc1, off);
            dot_block_all_t(u, c0, sc0, c1, sc1);
        }
    } else {
        for (int u = l; u < nb; u += 16) {
            int c0[8], c1[8]; float sc0[1], sc1[1]; float off = 0.0f;
            Q::run(row0 + (uint64_t) u * 34u, 0, c0, sc0, off);
            if (has_r1) Q::run(row1 + (uint64_t) u * 34u, 0, c1, sc1, off);
            dot_block_all_t(u, c0, sc0, c1, sc1);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float sum0 = q4_sum16(it, acc0[t]);
            const float sum1 = q4_sum16(it, acc1[t]);
            if (l == 0) {
                q4k_mm_store<q4::T_Q8_0>(a, r0, t, sum0);
                if (has_r1) q4k_mm_store<q4::T_Q8_0>(a, r1, t, sum1);
            }
        }
    }
}

#if defined(Q4_GPU_CUDA)
// Ultra-lean 1-warp-per-row coalesced LDG.E.128 LDS Q8_0 P=1 GEMV (NT=128 = 4 rows/CTA, 4.25 KiB SMEM/CTA).
// Requires 16B-aligned row base and row_bytes, nb % 32 == 0 (n_in % 1024 == 0).
// Achieves 100% HBM2 sector efficiency, zero SMEM bank conflicts (stride 17 coprime to 32), <=40 regs, bit-exact TC=1..8.
template <int NT, int TC = 1>
Q4_DEV void q4k_gemvf_q8_p1_w32(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 128 && (TC == 1 || TC == 2 || TC == 4 || TC == 8),
                  "q4k_gemvf_q8_p1_w32: NT=128, TC in {1,2,4,8}");
#if defined(__CUDA_ARCH__)
    const int w    = it.tid() >> 5;
    const int lane = it.tid() & 31;
    const int r    = 4 * (it.bx() - bx0) + w;
    const uint8_t * const base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) return;

    const int      n    = a.w.n_in;
    const int      nb   = n >> 5;
    const int      xoff = n >> 2;
    const uint8_t * const row = base + (uint64_t) r * a.w.row_bytes;

    __shared__ uint32_t s_q8[4][272];
    uint4 * const       d4     = reinterpret_cast<uint4 *>(s_q8[w]);
    const uint32_t * const p   = s_q8[w] + (lane >> 1) * 17 + ((lane & 1) ? 8 : 0);
    const bool          is_odd = ((lane & 1) != 0);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const uint4 * const v4 = reinterpret_cast<const uint4 *>(row + (uint64_t) b0 * 34u);
        d4[lane]      = __ldg(v4 + lane);
        d4[32 + lane] = __ldg(v4 + 32 + lane);
        if (lane < 4) d4[64 + lane] = __ldg(v4 + 64 + lane);
        __syncwarp();

        const int   u  = b0 + lane;
        const float sc = q4_f16_to_f32((uint16_t) (is_odd ? (p[0] >> 16) : (p[0] & 0xffffu)));
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const float * const xr = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
                const int * const   q  = (const int *) xr + 8 * u;
                const float         d  = xr[xoff + u];
                int id = 0;
                if (is_odd) {
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        id = q4_dp4a((int) p[m + 1], q[m], id);
                    }
                } else {
                    uint32_t prev = p[0];
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        const uint32_t cur = p[m + 1];
                        id                 = q4_dp4a((int) ((prev >> 16) | (cur << 16)), q[m], id);
                        prev               = cur;
                    }
                }
                acc[t] = q4_fma(d * sc, (float) id, acc[t]);
            }
        }
        __syncwarp();
    }

    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            float sum = q4_sum16(it, acc[t]);
            sum       = sum + q4_shfl_xor(it, sum, 16);
            if (lane == 0) {
                q4k_mm_store<q4::T_Q8_0>(a, r, t, sum);
            }
        }
    }
#else
    (void) it; (void) a; (void) bx0;
#endif
}
#endif
#endif

// ----------------------------------------------------------------------------------------------------------------
// the routed experts at T <= 8 (the decode MoE, 4.7): the integer body above, one work-group per 16-row tile of an
// expert matrix and one token, the k_il slots of the token looped inside the work-group in slot order (no atomics,
// one launch per pass, the weights of every slot read once).
//
//   q4k_moevf_rows   y[slot][r] = row r of the slot's expert . x[t]        (the gate and the up products: one launch
//                    per weight, then q4_elem_swiglu, as the canonical path)
//   q4k_moevf_down   out[t][r] = sum_j wts[t][j] * (src[slot] . row r of the slot's expert) + sh[t][r], the slots
//                    summed in slot order
//
// A slot's expert that is not resident (q4d_expert nullptr: the CPU lane's) writes nothing in the rows pass and takes
// its d row from the lane buffer in the down pass, as the canonical kernels do (q4k_moe.h). A row longer than the
// staging budget (q4f_budget bytes for the 16 rows of a tile) is refused by the launcher, which keeps the canonical
// path.
struct q4a_moevf {
    q4a_mm          mm;                       // w: the expert matrix (3-D, q4d_expert)
    const float *   x = nullptr;    int32_t ldx = 0;   // rows: the tokens' activation codes ([T][ldx])
    const int32_t * sel = nullptr;  int32_t lsel = 0, k0 = 0, k_il = 0;  // [T][lsel]: the slots of a token
    const float *   wts = nullptr;  int32_t lwt = 0;                     // down: the slots' weights [T][lwt]
    float *         y = nullptr;    int32_t ldy = 0;                     // rows: y[slot][n_out]; down: out[t][n_embd]
    const float *   src = nullptr;  int32_t ldq = 0;                     // down: the slots' activation codes
    const float *   sh = nullptr;   int32_t ldsh = 0;                    // down: the shared expert's row [T][n_embd]
    const float *   lane = nullptr; int32_t ldlane = 0;                  // down: a slot outside VRAM's d row [slots][n_embd]
};

// the work-group's place in a MoE pass: the 16-row tile bx, the token by, group g16 -> row rho, lane l; the staged
// bytes of the tile in `lds` (q4f_fetch/q4f_put), the row of this group at lds + off + rho * rb
template <int NT, uint32_t TYPE, int P, bool DOWN>
Q4_DEV void q4k_moevf_body(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    using D                = q4d<TYPE>;
    constexpr bool  FLOATS = D::QK == 1;
    const q4a_mm &  a      = g.mm;
    // the rows pass runs one work-group per (tile, slot, token) - k_il times the work-groups; the down pass sums the
    // slots inside the work-group (in slot order), so it is one per (tile, token)
    const int       t      = DOWN ? it.by() : it.by() / g.k_il;
    const int       ju     = DOWN ? 0 : it.by() - t * g.k_il;
    const int       r0     = 16 * it.bx();
    const int       n      = a.w.n_in;
    const int       n_out  = a.w.n_out;
    if (r0 >= n_out || t >= a.T) {
        return;  // the same for the whole work-group
    }
    const int      nrows = n_out - r0 < 16 ? n_out - r0 : 16;
    const uint64_t rb    = a.w.row_bytes;
    const int      n16   = (int) ((uint64_t) nrows * rb + 30u) / 16;  // 16-byte words of the tile
    const int      g16   = q4_group16(it);
    const int      rho   = g16;
    const int      l     = q4_lane16(it);
    const bool     live  = rho < nrows;
    const int      nb    = n / 32;
    const int      xoff  = P * (n / 4);
    const int64_t  s0    = (int64_t) t * g.k0;  // the token's first slot
    q4f_w4         pf[q4f_kmax];
    float          v = 0.0f;
    for (int j = ju; j < (DOWN ? g.k_il : ju + 1); ++j) {
        const int       e    = g.sel[s0 + j];
        const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
        if (base == nullptr) {
            // not resident (the CPU lane's) or masked slot (e < 0): a non-resident slot's d row comes from the lane
            // buffer, as the canonical down pass takes it (q4k_moe.h q4m_down_rows); a masked slot (e < 0) contributes
            // zero on GPU while the CPU lane computes it. Nothing is clamped to expert 0 or dropped silently.
            if constexpr (DOWN) {
                if (live && e >= 0 && g.lane != nullptr) {
                    v = q4_fma(g.wts[(int64_t) t * g.lwt + j], g.lane[(int64_t) (s0 + j) * g.ldlane + r0 + rho], v);
                }
            }
            continue;
        }
        const uint8_t * bs = base + (uint64_t) r0 * rb;
        q4_sync(it);
        q4f_fetch<NT>(it, pf, bs, rb, 1, (uint32_t) ((uint64_t) nrows * rb), n16);
        q4f_put<NT>(it, lds, pf, n16);
        q4_sync(it);
        float acc = 0.0f;
        if (live) {
            const uint8_t * rowl = lds + ((uintptr_t) bs & 15u) + (uint64_t) rho * rb;
            const float *   xr   = DOWN ? g.src + (int64_t) (s0 + j) * g.ldq : g.x + (int64_t) t * g.ldx;
            for (int u = l; u < nb; u += 16) {
                const int ub = u;
                if constexpr (FLOATS) {
                    const uint8_t * p = rowl + (uint64_t) u * 32u * (uint32_t) D::BYTES;
                    float           wv[32];
                    Q4_UNROLL
                    for (int k = 0; k < 32; ++k) {
                        wv[k] = q4f_fval<TYPE>(p, k);
                    }
                    const float * xp = xr + 32 * ub;
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        const q4f_w4 xv = q4f_ld16(xp + 4 * k);
                        acc = q4_fma(wv[4 * k], q4_as_f32(xv.v[0]), acc);
                        acc = q4_fma(wv[4 * k + 1], q4_as_f32(xv.v[1]), acc);
                        acc = q4_fma(wv[4 * k + 2], q4_as_f32(xv.v[2]), acc);
                        acc = q4_fma(wv[4 * k + 3], q4_as_f32(xv.v[3]), acc);
                    }
                } else {
                    using Q = q4fq<TYPE>;
                    static_assert(Q::ok, "q4k_moevf: no integer decoder for this type");
                    const int e0 = 32 * u;
                    int       c[8];
                    float     sc[Q::NS];
                    float     off = 0.0f;
                    Q::run(rowl + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                    const int *   q  = (const int *) xr + 8 * P * ub;
                    const float * ds = xr + xoff;
                    const float   wv = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? ds[nb + ub] : 0.0f);
                    acc              = q4_fma(ds[ub], wv, acc);
                }
            }
        }
        const float s = q4_sum16(it, acc);  // every lane: the reduction is group-wide
        if (DOWN) {
            v = q4_fma(g.wts[(int64_t) t * g.lwt + j], s, v);
        } else if (live && l == 0) {
            g.y[(s0 + j) * g.ldy + r0 + rho] = s;
        }
    }
    if (DOWN && live && l == 0) {
        float o = v;
        if (g.sh != nullptr) {
            o = o + g.sh[(int64_t) t * g.ldsh + r0 + rho];
        }
        g.y[(int64_t) t * g.ldy + r0 + rho] = o;
    }
}

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_rows(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    q4k_moevf_body<NT, TYPE, P, false>(it, lds, g);
}

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_down(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    q4k_moevf_body<NT, TYPE, P, true>(it, lds, g);
}

// H29f direct zero-LDS-weight-staging Q4_0 MoE down projection:
//   8 rows/block (16 lanes/row, NT=128 -> 2x blocks/SM on Ampere & Blackwell),
//   0 barriers, 0 weight SMEM copy, aligned 4-byte Q4_0 loads, bit-exact q4f_unit_dot math.
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
Q4_DEV void q4k_moevf_ld_q4_0_blk(const uint8_t * blk, bool has_next, uint16_t & dh, uint32_t w[4]) {
    const uintptr_t addr = (uintptr_t) blk;
    if ((addr & 3u) == 0u) {
        const uint32_t * p = reinterpret_cast<const uint32_t *>(blk);
        const uint32_t   u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        const uint16_t   lo4 = *reinterpret_cast<const uint16_t *>(blk + 16);
        dh   = (uint16_t) (u0 & 0xffffu);
        w[0] = (u0 >> 16) | (u1 << 16);
        w[1] = (u1 >> 16) | (u2 << 16);
        w[2] = (u2 >> 16) | (u3 << 16);
        w[3] = (u3 >> 16) | ((uint32_t) lo4 << 16);
    } else if ((addr & 1u) == 0u) {
        dh = *reinterpret_cast<const uint16_t *>(blk);
        const uint32_t * p = reinterpret_cast<const uint32_t *>(blk + 2);
        w[0] = p[0]; w[1] = p[1]; w[2] = p[2]; w[3] = p[3];
    } else {
        (void) has_next;
        dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const uint8_t * q = blk + 2 + k * 4;
            w[k] = (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) | ((uint32_t) q[3] << 24);
        }
    }
}

template <int NT, int P, int LANES = 16>
Q4_DEV void q4k_moevf_down_q4_0_fast_body(const q4_item & it, const q4a_moevf & g) {
    static_assert(NT == 128 && (P == 1 || P == 2) && (LANES == 8 || LANES == 16),
                  "q4k_moevf_down_q4_0_fast_body: NT=128, P=1..2, LANES=8..16");
    constexpr int  RPC   = NT / LANES;
    const q4a_mm & a     = g.mm;
    const int      t     = it.by();
    const int      r     = RPC * it.bx() + (it.tid() / LANES);
    const int      l     = it.tid() & (LANES - 1);
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    const bool     on    = (t < a.T && r < n_out);

    const uint64_t rb   = a.w.row_bytes;
    const int      nb   = n >> 5;
    const int      xoff = P * (n >> 2);
    const int64_t  s0   = (int64_t) t * g.k0;
    float          v    = 0.0f;
    for (int j = 0; j < g.k_il; ++j) {
        float acc = 0.0f;
        const int e = on ? g.sel[s0 + j] : -1;
        const uint8_t * base = (on && e >= 0) ? q4d_expert(a.w, e) : nullptr;
        if (on && base == nullptr) {
            if (e >= 0 && g.lane != nullptr) {
                v = q4_fma(g.wts[(int64_t) t * g.lwt + j], g.lane[(int64_t) (s0 + j) * g.ldlane + r], v);
            }
        } else if (on) {
            const uint8_t * const row = base + (uint64_t) r * rb;
            const float * const   xr  = g.src + (int64_t) (s0 + j) * g.ldq;
            const float * const   ds  = xr + xoff;
            for (int u = l; u < nb; u += LANES) {
                const uint8_t * const blk = row + (uint64_t) u * 18u;
                uint16_t dh;
                uint32_t w[4];
                q4k_moevf_ld_q4_0_blk(blk, u + 1 < nb, dh, w);
                int c[8];
                c[0] = (int) q4q_sext4((w[0] & 0x0f0f0f0fu) ^ 0x08080808u);
                c[1] = (int) q4q_sext4((w[1] & 0x0f0f0f0fu) ^ 0x08080808u);
                c[2] = (int) q4q_sext4((w[2] & 0x0f0f0f0fu) ^ 0x08080808u);
                c[3] = (int) q4q_sext4((w[3] & 0x0f0f0f0fu) ^ 0x08080808u);
                c[4] = (int) q4q_sext4(((w[0] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u);
                c[5] = (int) q4q_sext4(((w[1] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u);
                c[6] = (int) q4q_sext4(((w[2] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u);
                c[7] = (int) q4q_sext4(((w[3] >> 4) & 0x0f0f0f0fu) ^ 0x08080808u);
                float sc[1];
                sc[0]               = q4_f16_to_f32(dh);
                const int * const q = (const int *) xr + 8 * P * u;
                const float wv      = q4f_unit_dot<q4fq<q4::T_Q4_0>, P>(c, sc, 0.0f, q, 0.0f);
                acc                 = q4_fma(ds[u], wv, acc);
            }
        }
        // Warp-uniform reduction across LANES (Volta sm_70 safe).
        if constexpr (LANES == 16) {
            acc += q4_shfl_xor(it, acc, 8);
        }
        acc += q4_shfl_xor(it, acc, 4);
        acc += q4_shfl_xor(it, acc, 2);
        acc += q4_shfl_xor(it, acc, 1);
        if (on && base != nullptr) {
            v = q4_fma(g.wts[(int64_t) t * g.lwt + j], acc * a.w.scale, v);
        }
    }
    if (on && l == 0) {
        float o = v;
        if (g.sh != nullptr) {
            o = o + g.sh[(int64_t) t * g.ldsh + r];
        }
        g.y[(int64_t) t * g.ldy + r] = o;
    }
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_gemvf.cu, sycl/q4s_gemvf.cpp)

// the type has a fast GEMV; it reads quantised rows (q4k_quantf) rather than FP32 x
inline bool q4f_has(uint32_t type) {
    switch (type) {
#define Q4_CASE(T) \
    case q4::T_##T: return true;
        Q4_WFTYPES(Q4_CASE) Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            return false;
    }
}

inline bool q4f_quantised(uint32_t type) {
    return q4f_has(type) && type != q4::T_F32 && type != q4::T_F16 && type != q4::T_BF16;
}

// the plan of a launch (a function of the shape: the same bits for the same shape). force_g / force_nck (0 = free)
// pin G and the chunk count for the tests; a forced value that does not fit is refused.
struct q4f_plan {
    int G = 1, nck = 1, stage = 0, lds = 0, tpw = 1, grid = 0;
};

inline uint32_t q4f_stage_bytes(int R, uint64_t rb, int nck) {
    if (nck == 1) {
        return 16u * (uint32_t) (((uint64_t) R * rb + 30u) / 16u);
    }
    return (uint32_t) R * 16u * (uint32_t) ((rb / (uint64_t) nck + 30u) / 16u);
}

constexpr uint32_t q4f_budget = 16384;  // staging bytes per work-group (rows longer than this are chunked)

// n_sm: the device's multiprocessors, 0 = one tile per work-group (the launchers pass 0: on the V100 that measured
// faster than about four resident work-groups per multiprocessor each streaming its next tile while it computes one).
// Each work-group takes tpw consecutive tiles; the results do not depend on it.
inline q4f_plan q4f_plan_of(const q4a_mm & a, int TC, int force_g = 0, int force_nck = 0, int n_sm = 0,
                            int scale_cu = 0) {
    int qk = 0, bytes = 0;
    q4d_block_of(a.w.type, qk, bytes);
    const int nb           = a.w.n_in / 32;
    const int unit         = qk > 32 ? qk : 32;  // a chunk holds whole blocks and whole units
    const int target_ctas  = scale_cu > 80 ? 2 * scale_cu : 160;
    const int min_nb_per_g = scale_cu > 80 ? 16 : 32;
    int       G            = 1;
    while (G < 16 && nb > 64 * G) {
        G *= 2;  // at most 4 units per lane
    }
    while (G < 16 && (a.w.n_out + 16 / G - 1) / (16 / G) < target_ctas && nb >= min_nb_per_g * G) {
        G *= 2;  // small matrices: more lanes per row while every lane keeps a unit
    }
    if (force_g > 0) {
        G = force_g;
    }
    q4f_plan p;
    for (;;) {
        const int R   = 16 / G;
        int       nck = force_nck > 0 ? force_nck : 1;
        if (force_nck <= 0) {
            while (q4f_stage_bytes(R, a.w.row_bytes, nck) > q4f_budget && a.w.n_in % (2 * nck * unit) == 0) {
                nck *= 2;
            }
        }
        if (q4f_stage_bytes(R, a.w.row_bytes, nck) <= q4f_budget || G == 16 || force_g > 0) {
            p.G   = G;
            p.nck = nck;
            break;
        }
        G *= 2;
    }
    p.stage = (int) q4f_stage_bytes(16 / p.G, a.w.row_bytes, p.nck);
    p.lds   = p.stage + (p.G > 1 ? 16 * TC * 4 : 0);
    const int n_tiles = (a.w.n_out + 16 / p.G - 1) / (16 / p.G);
    if (n_sm > 0) {
        const int slots = 4 * n_sm;
        p.tpw           = (n_tiles + slots - 1) / slots;
        p.tpw           = p.tpw < 1 ? 1 : p.tpw > 32 ? 32 : p.tpw;
    }
    p.grid = (n_tiles + p.tpw - 1) / p.tpw;
    return p;
}

// the checks of a launch, before anything is queued; what: "gemv_fast" or "quant_fast". Throws q4::error naming what
// is wrong.
inline void q4f_check(const q4a_mm & a, int P, const char * what, const q4f_plan * p = nullptr) {
    const bool  quant = what[0] == 'q';
    int         qk = 0, bytes = 0;
    std::string why;
    const bool  known = q4d_block_of(a.w.type, qk, bytes);
    const bool  xq    = quant || q4f_quantised(a.w.type);
    if (P != 1 && P != 2) {
        why = "precision must be 1 or 2";
    } else if (!quant && (!known || !q4f_has(a.w.type))) {
        why = "no fast GEMV for this type (the canonical path reads it)";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % 32 != 0 || (!quant && a.w.n_in % qk != 0)) {
        why = "n_in must be a positive multiple of 32 and of the block size";
    } else if (!quant && a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || (!quant && a.T > 8) || a.T > 65535) {
        why = quant ? "T must be 1 to 65535" : "T must be 1 to 8 (the GEMM takes more)";
    } else if (a.tiles != nullptr || a.n_tiles != 0) {
        why = "tiles belong to the grouped GEMM";
    } else if (a.x == nullptr || a.y == nullptr || (!quant && a.w.data == nullptr && a.w.experts == nullptr)) {
        why = "missing x, y or weight";
    } else if (a.ldx < 0 || a.ldx < (xq && !quant ? (int32_t) q4_xq_row_floats(a.w.n_in, P) : a.w.n_in)) {
        why = "ldx is smaller than a row of x";
    } else if (!quant && (((uintptr_t) a.x & 15u) != 0u || a.ldx % 4 != 0)) {
        why = "x must be 16-byte aligned with ldx a multiple of 4";
    } else if (quant && (a.ldy < (int32_t) q4_xq_row_floats(a.w.n_in, P) || ((uintptr_t) a.y & 3u) != 0u)) {
        why = "ldy is smaller than a quantised row (q4_xq_row_floats)";
    } else if (!quant && a.w.data != nullptr && ((uintptr_t) a.w.data & 3u) != 0u) {
        why = "the fast path needs a 4-byte aligned weight";
    } else if (!quant && (a.epi < q4_epi_none || a.epi > q4_epi_scale_silu_lo)) {
        why = "unknown epilogue";
    } else if (!quant && a.epi == q4_epi_col && a.col_scale == nullptr) {
        why = "q4_epi_col needs col_scale";
    } else if (!quant && a.epi == q4_epi_scale_silu_lo && (a.n_lo < 0 || a.n_lo > a.w.n_out)) {
        why = "n_lo must be 0 to n_out";
    } else if (!quant && a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr &&
               (a.ldy < a.n_lo || a.ldy2 < a.w.n_out - a.n_lo)) {
        why = "ldy or ldy2 is smaller than its rows of y";
    } else if (!quant && !(a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr) && a.ldy < a.w.n_out) {
        why = "ldy is smaller than a row of y";
    } else if (p != nullptr && (p->G < 1 || p->G > 16 || (p->G & (p->G - 1)) != 0 || p->nck < 1 ||
                                a.w.n_in % (p->nck * (qk > 32 ? qk : 32)) != 0 || p->stage > (int) q4f_budget)) {
        why = "no plan fits (G " + std::to_string(p->G) + ", chunks " + std::to_string(p->nck) + ", " +
              std::to_string(p->lds) + " bytes of group-local memory)";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ")");
    }
}

// the group-local memory of a pass: the staged tile
inline int q4f_moe_lds(uint64_t rb) {
    const uint64_t n16 = (16u * rb + 30u) / 16u;
    return (int) (16u * n16);
}

// the checks of a MoE pass before anything is queued; what: "moevf_rows" or "moevf_down"
inline void q4f_moe_check(const q4a_moevf & g, int P, const char * what, bool check_lds = true) {
    std::string    why;
    const q4a_mm & a  = g.mm;
    int            qk = 0, bytes = 0;
    const bool     known = q4d_block_of(a.w.type, qk, bytes);
    if (P != 1 && P != 2) {
        why = "precision must be 1 or 2";
    } else if (!known || !q4f_has(a.w.type)) {
        why = "no fast GEMV for this type (the canonical path reads it)";
    } else if (a.w.n_in <= 0 || a.w.n_out <= 0 || a.w.n_in % 32 != 0 || a.w.n_in % qk != 0) {
        why = "n_in must be a positive multiple of 32 and of the block size";
    } else if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || a.T > 8) {
        why = "T must be 1 to 8 (the GEMM takes more)";
    } else if (g.sel == nullptr || g.y == nullptr || g.k_il < 1 || g.k_il > g.k0 || g.k0 < 1 || g.lsel < g.k0) {
        why = "missing sel, y or the slot counts";
    } else if (std::string(what) == "moevf_rows" &&
               (g.x == nullptr ||
                g.ldx < (q4f_quantised(a.w.type) ? (int32_t) q4_xq_row_floats(a.w.n_in, P) : a.w.n_in))) {
        why = "rows: missing x or ldx is smaller than a row of codes";
    } else if (std::string(what) == "moevf_down" &&
               (g.src == nullptr || g.wts == nullptr || g.ldq < (int32_t) q4_xq_row_floats(a.w.n_in, P) ||
                g.lwt < g.k0)) {
        why = "down: missing src, wts or a stride";
    } else if (check_lds && (16u * a.w.row_bytes > (uint64_t) q4f_budget || q4f_moe_lds(a.w.row_bytes) > (int) 48 * 1024)) {
        why = "a 16-row tile of this weight does not fit the staging budget (the canonical path takes it)";
    } else if (g.ldy < a.w.n_out && std::string(what) == "moevf_rows") {
        why = "ldy is smaller than a row of y";
    } else if (std::string(what) == "moevf_down" && g.ldy < a.w.n_out) {
        why = "ldy is smaller than a row of out";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ", k_il " + std::to_string(g.k_il) + ")");
    }
}

// the launchers. prec: 1 or 2, the precision of the activation rows (q4k_quantf); the float types read FP32 x and
// ignore it. quant_fast reads x [T][ldx] floats (n_in values per row) and writes the rows into y [T][ldy floats],
// ldy >= q4_xq_row_floats(n_in, prec); gemv_fast reads them as its x, ldx >= the same, x 16-byte aligned.
#if defined(Q4_GPU_SYCL)
void q4s_gemv_fast(sycl::queue & q, const q4a_mm & a, int prec, int force_g = 0, int force_nck = 0);
void q4s_quant_fast(sycl::queue & q, const q4a_mm & a, int prec);
bool q4s_gemv_fast_supported(uint32_t type);
void q4s_gemv_fast_check(sycl::queue & q);  // at context creation (rule R4)
void q4s_moevf_rows(sycl::queue & q, const q4a_moevf & a, int prec);
void q4s_moevf_down(sycl::queue & q, const q4a_moevf & a, int prec);
bool q4s_moevf_supported(uint32_t type, uint64_t row_bytes);
void q4s_moevf_check(sycl::queue & q);  // every moevf instance, at context creation (rule R4)
#else
void q4g_gemv_fast(q4g_stream_t s, const q4a_mm & a, int prec, int force_g = 0, int force_nck = 0, int scale_cu = 0);
void q4g_gemv_fast_q8_multi(q4g_stream_t s, const q4a_mm * a, int n, int prec);
void q4g_quant_fast(q4g_stream_t s, const q4a_mm & a, int prec);
bool q4g_gemv_fast_supported(uint32_t type);
void q4g_gemv_fast_check();  // at context creation (rule R4)
// the routed experts at T <= 8 (q4k_moevf_rows / q4k_moevf_down above)
void q4g_moevf_rows(q4g_stream_t s, const q4a_moevf & a, int prec);
void q4g_moevf_down(q4g_stream_t s, const q4a_moevf & a, int prec);
bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes);
void q4g_moevf_check();  // every moevf instance, at context creation (rule R4)
#endif
