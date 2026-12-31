// Project Maya - Maya-Core
//
// q4k_decode.h - the weight decoders of the GPU kernels (docs/maya-core/GPU_DESIGN.md 4.1), and the test kernel
// q4k_decode_rows. Weights stay in their GGUF blocks on the device (decision D3); a kernel decodes the values it needs
// in registers:
//
//   q4d<TYPE>::run<N>(block, i0, v)   values i0 .. i0 + N - 1 of the block at `block` into v[0 .. N - 1]
//
// N is 1, 2, 4, 8, 16 or 32, i0 % N == 0, and the N values lie inside one block (QK values of BYTES bytes). For the
// element types (F32, F16, BF16, F8_E4M3: QK = 1) `block` is the first value's address and the N values follow it.
// The canonical GEMV calls it with N = q4_seg_len(n_in) on segments that start at multiples of N, so a segment never
// crosses a block (N divides 32 and 256).
//
// Every value has the same bits as q4::dequantize_row (maya-core/q4_quant.cpp) gives for it: the same IEEE
// single-precision operations in the same order. In these formats every product of a scale and a code is exact
// (an FP16 scale has 11 significant bits, the codes and sub-scales 13 at most together), so a fused multiply-add
// would round the same way; the flags of the design's R8 keep contraction off anyway. FP16 fields are converted with
// q4d_f16 (integer code), not the hardware conversion, so that NaN payloads and subnormals come out as on the CPU.
// A NaN scale gives a NaN value on every backend; which NaN (sign, payload) arithmetic makes from it is the
// device's business, so the tests treat any NaN as equal to any NaN (as tests/maya-core/test_quant.cpp does).
//
// Blocks are read byte by byte (little-endian fields assembled from bytes): a block may sit at any address (MXFP4
// blocks are 17 bytes, Q5_0's 32-bit field is at offset 2). On Metal the decoders of the element types, Q8_0 and
// Q6_K read runs of bytes with the widest load their address allows (q4d_bytes: 4- or 2-byte words, else bytes): the
// same bytes, so the same values; an Apple GPU spends an instruction per byte load, and a byte at a time left the
// GEMV and the expert passes waiting on loads.
//
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Device IQ1 rows hold two biased nibbles per byte. Both representations are generated from the same eight lanes.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml/src/ggml-quants.c dequantize_row_* and
// ggml/src/ggml-impl.h (FP16, BF16, FP8 E4M3, UE4M3, E8M0), which q4::dequantize_row reproduces bit for bit
// (tests/maya-core/quant_goldens.bin). The code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"

#include "../q4_gguf.h"  // ggml type ids q4::T_*

#include "../src/quant/iq_tables.h"

#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// fields

Q4_DEV uint32_t q4d_le16(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8);
}

Q4_DEV uint32_t q4d_le32(const uint8_t * p) {
    return q4d_le16(p) | (q4d_le16(p + 2) << 16);
}

// K consecutive bytes at p into o (K a multiple of 4). Metal: the widest aligned loads p allows (Apple GPUs issue one
// load per byte otherwise); elsewhere byte by byte.
template <int K>
Q4_DEV void q4d_bytes(const uint8_t * p, uint8_t (&o)[K]) {
#if defined(Q4_GPU_METAL)
    if ((((uintptr_t) p) & 3u) == 0u) {
        Q4_UNROLL
        for (int k = 0; k < K / 4; ++k) {
            const uint32_t w = reinterpret_cast<const uint32_t *>(p)[k];
            o[4 * k]         = (uint8_t) w;
            o[4 * k + 1]     = (uint8_t) (w >> 8);
            o[4 * k + 2]     = (uint8_t) (w >> 16);
            o[4 * k + 3]     = (uint8_t) (w >> 24);
        }
        return;
    }
    if ((((uintptr_t) p) & 1u) == 0u) {
        Q4_UNROLL
        for (int k = 0; k < K / 2; ++k) {
            const uint32_t w = reinterpret_cast<const uint16_t *>(p)[k];
            o[2 * k]         = (uint8_t) w;
            o[2 * k + 1]     = (uint8_t) (w >> 8);
        }
        return;
    }
#endif
    Q4_UNROLL
    for (int k = 0; k < K; ++k) {
        o[k] = p[k];
    }
}

// FP16 bits to FP32, exact; the same bits as q4::fp16_to_fp32: a NaN keeps its payload and is made quiet, a
// subnormal is m * 2^-24 (a normal FP32 number)
Q4_DEV float q4d_f16(uint32_t h) {
    const uint32_t s  = (h & 0x8000u) << 16;
    const uint32_t em = h & 0x7fffu;
    if (em >= 0x7c00u) {
        const uint32_t m = em & 0x3ffu;
        return q4_as_f32(s | 0x7f800000u | (m << 13) | (m != 0u ? 0x400000u : 0u));
    }
    if (em < 0x400u) {
        return q4_as_f32(s | q4_as_u32((float) em * 5.9604644775390625e-8f));  // em * 2^-24
    }
    return q4_as_f32(s | ((em + (112u << 10)) << 13));
}

// the 7-bit magnitude of an E4M3 code: (8 + m) * 2^(e - 10) for an exponent field e > 0, m * 2^-9 for e = 0
// (exact); the bits are built directly for e > 0
Q4_DEV float q4d_e4m3_mag(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u;
    const uint32_t m = c & 7u;
    return e != 0u ? q4_as_f32(((e + 120u) << 23) | (m << 20)) : (float) m * 0.001953125f;
}

// FP8 E4M3 value as q4::e4m3_to_fp32: codes 0x7f and 0xff are a positive quiet NaN, no infinities
Q4_DEV float q4d_e4m3(uint32_t c) {
    if ((c & 0x7fu) == 0x7fu) {
        return q4_as_f32(0x7fc00000u);
    }
    return q4_as_f32(q4_as_u32(q4d_e4m3_mag(c & 0x7fu)) | ((c & 0x80u) << 24));
}

// E8M0 scale of an MXFP4 block, halved (the FP4 codes hold doubled values): 2^(c - 128); codes 0 and 1 give the
// subnormals 2^-128 and 2^-127
Q4_DEV float q4d_e8m0_half(uint32_t c) {
    return q4_as_f32(c >= 2u ? (c - 1u) << 23 : 1u << (21u + c));
}

// UE4M3 sub-block scale of an NVFP4 block, halved: the top bit is ignored, and 0x7f (the E4M3 NaN) reads as zero
Q4_DEV float q4d_ue4m3_half(uint32_t c) {
    return c == 0x7fu ? 0.0f : 0.5f * q4d_e4m3_mag(c & 0x7fu);
}

// the sign of lattice value j under an 8-bit sign mask, as a factor
Q4_DEV float q4d_sign(uint32_t mask, int j) {
    return ((mask >> j) & 1u) != 0u ? -1.0f : 1.0f;
}

// byte j of a packed lattice entry, as a float
Q4_DEV float q4d_byte(uint64_t g, int j) {
    return (float) (uint32_t) ((g >> (8 * j)) & 0xffu);
}

// value j (-1, 0, 1) of an IQ1 lattice entry of mq::packed.ternaryPairs
Q4_DEV float q4d_iq1(uint32_t g, int j) {
    return (float) ((int) ((g >> (8 * (j & 3) + 4 * (j >> 2))) & 15u) - 1);
}

// the 6-bit (scale, min) pair j of the 12 packed scale bytes of Q4_K and Q5_K
Q4_DEV void q4d_k4_scale_min(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// nibble i (0 .. 31) of a 32-value block whose 16 bytes hold value j in the low nibble and value j + 16 in the high
// one (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, and each 32-value group of IQ4_XS)
Q4_DEV uint32_t q4d_nib32(const uint8_t * qs, int i) {
    return ((uint32_t) qs[i & 15] >> ((i >> 4) << 2)) & 15u;
}

// ----------------------------------------------------------------------------------------------------------------
// the decoders

template <uint32_t TYPE> struct q4d;  // one specialisation per type of Q4_WTYPES

// values per call that share one scale: min(N, RUN)
template <int N, int RUN> struct q4d_runs {
    static_assert(N == 1 || N == 2 || N == 4 || N == 8 || N == 16 || N == 32, "q4d: N is 1, 2, 4, 8, 16 or 32");
    static constexpr int R = N < RUN ? N : RUN;
};

// --- element types (QK = 1) --------------------------------------------------------------------------------------

template <> struct q4d<q4::T_F32> {
    static constexpr int QK = 1, BYTES = 4, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const uint8_t * p = b + 4 * i0;
#if defined(Q4_GPU_METAL)
        if ((((uintptr_t) p) & 3u) == 0u) {  // a float at a time (see q4d_bytes)
            Q4_UNROLL
            for (int j = 0; j < N; ++j) {
                v[j] = reinterpret_cast<const float *>(p)[j];
            }
            return;
        }
#endif
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = q4_as_f32(q4d_le32(p + 4 * j));
        }
    }
};

template <> struct q4d<q4::T_F16> {
    static constexpr int QK = 1, BYTES = 2, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const uint8_t * p = b + 2 * i0;
#if defined(Q4_GPU_METAL)
        if ((((uintptr_t) p) & 1u) == 0u) {  // a half's bits at a time (see q4d_bytes)
            Q4_UNROLL
            for (int j = 0; j < N; ++j) {
                v[j] = q4d_f16(reinterpret_cast<const uint16_t *>(p)[j]);
            }
            return;
        }
#endif
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = q4d_f16(q4d_le16(p + 2 * j));
        }
    }
};

template <> struct q4d<q4::T_BF16> {
    static constexpr int QK = 1, BYTES = 2, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const uint8_t * p = b + 2 * i0;
#if defined(Q4_GPU_METAL)
        if ((((uintptr_t) p) & 1u) == 0u) {  // a BF16's bits at a time (see q4d_bytes)
            Q4_UNROLL
            for (int j = 0; j < N; ++j) {
                v[j] = q4_as_f32((uint32_t) reinterpret_cast<const uint16_t *>(p)[j] << 16);
            }
            return;
        }
#endif
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = q4_as_f32(q4d_le16(p + 2 * j) << 16);
        }
    }
};

template <> struct q4d<q4::T_F8_E4M3> {
    static constexpr int QK = 1, BYTES = 1, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = q4d_e4m3(b[i0 + j]);
        }
    }
};

// --- 32-value blocks with one FP16 scale -------------------------------------------------------------------------

// Q4_0: [d f16][16 nibble bytes]; (q - 8) * d
template <> struct q4d<q4::T_Q4_0> {
    static constexpr int QK = 32, BYTES = 18, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d = q4d_f16(q4d_le16(b));
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = (float) ((int) q4d_nib32(b + 2, i0 + j) - 8) * d;
        }
    }
};

// Q4_1: [d f16][m f16][16 nibble bytes]; q * d + m
template <> struct q4d<q4::T_Q4_1> {
    static constexpr int QK = 32, BYTES = 20, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d = q4d_f16(q4d_le16(b));
        const float m = q4d_f16(q4d_le16(b + 2));
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = (float) q4d_nib32(b + 4, i0 + j) * d + m;
        }
    }
};

// Q5_0: [d f16][32 high bits][16 nibble bytes]; (q - 16) * d
template <> struct q4d<q4::T_Q5_0> {
    static constexpr int QK = 32, BYTES = 22, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float    d  = q4d_f16(q4d_le16(b));
        const uint32_t hi = q4d_le32(b + 2);
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            const int      i = i0 + j;
            const uint32_t q = q4d_nib32(b + 6, i) | (((hi >> i) & 1u) << 4);
            v[j]             = (float) ((int) q - 16) * d;
        }
    }
};

// Q5_1: [d f16][m f16][32 high bits][16 nibble bytes]; q * d + m
template <> struct q4d<q4::T_Q5_1> {
    static constexpr int QK = 32, BYTES = 24, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float    d  = q4d_f16(q4d_le16(b));
        const float    m  = q4d_f16(q4d_le16(b + 2));
        const uint32_t hi = q4d_le32(b + 4);
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            const int      i = i0 + j;
            const uint32_t q = q4d_nib32(b + 8, i) | (((hi >> i) & 1u) << 4);
            v[j]             = (float) q * d + m;
        }
    }
};

// Q8_0: [d f16][32 int8]; q * d
template <> struct q4d<q4::T_Q8_0> {
    static constexpr int QK = 32, BYTES = 34, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d = q4d_f16(q4d_le16(b));
#if defined(Q4_GPU_METAL)
        if constexpr (N % 4 == 0) {  // the codes in words (see q4d_bytes)
            uint8_t q[N];
            q4d_bytes<N>(b + 2 + i0, q);
            Q4_UNROLL
            for (int j = 0; j < N; ++j) {
                v[j] = (float) (int) (int8_t) q[j] * d;
            }
            return;
        }
#endif
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = (float) (int) (int8_t) b[2 + i0 + j] * d;
        }
    }
};

// IQ4_NL: [d f16][16 nibble bytes indexing mq::grids.curveLevels]; d * value
template <> struct q4d<q4::T_IQ4_NL> {
    static constexpr int QK = 32, BYTES = 18, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d = q4d_f16(q4d_le16(b));
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = d * (float) mq::grids.curveLevels[q4d_nib32(b + 2, i0 + j)];
        }
    }
};

// MXFP4: [E8M0 scale][16 nibble bytes of FP4 codes]; value * 2^(e - 128)
template <> struct q4d<q4::T_MXFP4> {
    static constexpr int QK = 32, BYTES = 17, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
#if defined(Q4_GPU_METAL)
        // codes 0 and 1 make a subnormal scale, which an Apple GPU reads as zero: there the scale is two normal
        // factors, 2^(c - 64) * 2^-64 (both products exact, so the same bits wherever the value itself is normal)
        const uint32_t c  = b[0];
        const float    d  = q4d_e8m0_half(c >= 2u ? c : c + 64u);
        const float    d2 = c >= 2u ? 1.0f : q4_as_f32(0x1f800000u);  // 2^-64
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = ((float) kvalues_mxfp4[q4d_nib32(b + 1, i0 + j)] * d) * d2;
        }
#else
        const float d = q4d_e8m0_half(b[0]);
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = (float) mq::fp4.twiceE2M1[q4d_nib32(b + 1, i0 + j)] * d;
        }
#endif
    }
};

// NVFP4: [4 UE4M3 scales][4 x 8 nibble bytes]: four sub-blocks of 16 values, value j of a sub-block in the low
// nibble of byte j (j < 8) or the high nibble of byte j - 8
template <> struct q4d<q4::T_NVFP4> {
    static constexpr int QK = 64, BYTES = 36, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int R = q4d_runs<N, RUN>::R;
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const int       s  = (i0 + r) >> 4;
            const float     d  = q4d_ue4m3_half(b[s]);
            const uint8_t * qs = b + 4 + 8 * s;
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int i = (i0 + r + j) & 15;
                v[r + j]    = (float) mq::fp4.twiceE2M1[((uint32_t) qs[i & 7] >> ((i >> 3) << 2)) & 15u] * d;
            }
        }
    }
};

// Q2_0 (ggml type 42): [d f16][16 bytes = 64 x 2-bit codes, four per byte from low bits up], value (q - 1) * d.
template <> struct q4d<q4::T_Q2_0> {
    static constexpr int QK = 64, BYTES = 18, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float     d  = q4d_f16(q4d_le16(b));
        const uint8_t * qs = b + 2;
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            const int i = i0 + j;
            const int q = (int) (((uint32_t) qs[i >> 2] >> (2 * (i & 3))) & 3u);
            v[j]        = (float) (q - 1) * d;
        }
    }
};

// --- K-quants (256-value super-blocks) ----------------------------------------------------------------------------

// Q2_K: [16 scale bytes: low nibble scale, high nibble min][64 bytes of 2-bit codes][d f16][dmin f16]. Value i:
// half h = i / 128 uses code bytes 32h .. 32h + 31; bits 2k of byte i % 32 of that half, k = (i / 32) % 4;
// scale byte i / 16. (d * sc) * q - dmin * m.
template <> struct q4d<q4::T_Q2_K> {
    static constexpr int QK = 256, BYTES = 84, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int R    = q4d_runs<N, RUN>::R;
        const float   d    = q4d_f16(q4d_le16(b + 80));
        const float   dmin = q4d_f16(q4d_le16(b + 82));
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const uint32_t s  = b[(i0 + r) >> 4];
            const float    dl = d * (float) (s & 15u);
            const float    ml = dmin * (float) (s >> 4);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int      i = i0 + r + j;
                const uint32_t q = ((uint32_t) b[16 + 32 * (i >> 7) + (i & 31)] >> (2 * ((i >> 5) & 3))) & 3u;
                v[r + j]         = dl * (float) q - ml;
            }
        }
    }
};

// Q3_K: [32 bytes of high bits][64 bytes of 2-bit codes][12 bytes: sixteen 6-bit scales][d f16]. Scale si = i / 16:
// 4 low bits from byte si & 7 (low nibble for si < 8, high nibble after), 2 high bits from byte 8 + (si & 3) at
// bit 2 * (si / 4); value i: code bits as Q2_K, minus 4 unless bit 4h + k of high byte i % 32 is set.
template <> struct q4d<q4::T_Q3_K> {
    static constexpr int QK = 256, BYTES = 110, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int   R = q4d_runs<N, RUN>::R;
        const uint8_t * s = b + 96;
        const float     d = q4d_f16(q4d_le16(b + 108));
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const int si = (i0 + r) >> 4;
            const int lo = si < 8 ? (s[si] & 15) : (s[si - 8] >> 4);
            const int up = (s[8 + (si & 3)] >> (2 * (si >> 2))) & 3;
            const float dl = d * (float) ((lo | (up << 4)) - 32);
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int i  = i0 + r + j;
                const int h  = i >> 7;
                const int k  = (i >> 5) & 3;
                const int l  = i & 31;
                const int q2 = (b[32 + 32 * h + l] >> (2 * k)) & 3;
                const int q  = q2 - (((b[l] >> (4 * h + k)) & 1) != 0 ? 0 : 4);
                v[r + j]     = dl * (float) q;
            }
        }
    }
};

// Q4_K: [d f16][dmin f16][12 scale bytes][128 bytes: each 64 values are 32 bytes, low nibbles first]. Sub-block
// jb = i / 32 has the 6-bit pair (sc, mn) jb; (d * sc) * q - dmin * mn.
template <> struct q4d<q4::T_Q4_K> {
    static constexpr int QK = 256, BYTES = 144, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d    = q4d_f16(q4d_le16(b));
        const float dmin = q4d_f16(q4d_le16(b + 2));
        const int   jb   = i0 >> 5;
        int         sc, mn;
        q4d_k4_scale_min(b + 4, jb, sc, mn);
        const float     dl = d * (float) sc;
        const float     ml = dmin * (float) mn;
        const uint8_t * qs = b + 16 + 32 * (jb >> 1);
        const int       sh = (jb & 1) << 2;
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = dl * (float) (((uint32_t) qs[(i0 + j) & 31] >> sh) & 15u) - ml;
        }
    }
};

// Q5_K: [d f16][dmin f16][12 scale bytes][32 bytes of high bits][128 nibble bytes]; as Q4_K, the code's fifth bit
// is bit jb of high byte i % 32.
template <> struct q4d<q4::T_Q5_K> {
    static constexpr int QK = 256, BYTES = 176, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float d    = q4d_f16(q4d_le16(b));
        const float dmin = q4d_f16(q4d_le16(b + 2));
        const int   jb   = i0 >> 5;
        int         sc, mn;
        q4d_k4_scale_min(b + 4, jb, sc, mn);
        const float     dl = d * (float) sc;
        const float     ml = dmin * (float) mn;
        const uint8_t * qh = b + 16;
        const uint8_t * qs = b + 48 + 32 * (jb >> 1);
        const int       sh = (jb & 1) << 2;
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            const int      l = (i0 + j) & 31;
            const uint32_t q = (((uint32_t) qs[l] >> sh) & 15u) + ((((uint32_t) qh[l] >> jb) & 1u) << 4);
            v[j]             = dl * (float) q - ml;
        }
    }
};

// Q6_K: [128 bytes of low nibbles][64 bytes of 2-bit highs][16 int8 scales][d f16]. Value i: half h = i / 128,
// quarter qq = (i / 32) % 4, l = i % 32: low nibble (qq < 2) or high nibble (qq >= 2) of byte 64h + l + 32 (qq & 1),
// high bits 2qq of byte 128 + 32h + l; scale i / 16. (d * scale) * (q - 32).
template <> struct q4d<q4::T_Q6_K> {
    static constexpr int QK = 256, BYTES = 210, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int R = q4d_runs<N, RUN>::R;
        const float   d = q4d_f16(q4d_le16(b + 208));
#if defined(Q4_GPU_METAL)
        if constexpr (R % 4 == 0) {  // a run's low and high bytes in words (see q4d_bytes); R values share h, qq
            Q4_UNROLL
            for (int r = 0; r < N; r += R) {
                const float ds = d * (float) (int) (int8_t) b[192 + ((i0 + r) >> 4)];
                const int   i  = i0 + r;
                const int   h  = i >> 7;
                const int   qq = (i >> 5) & 3;
                const int   l  = i & 31;
                uint8_t     lo[R], hi[R];
                q4d_bytes<R>(b + 64 * h + l + ((qq & 1) << 5), lo);
                q4d_bytes<R>(b + 128 + 32 * h + l, hi);
                Q4_UNROLL
                for (int j = 0; j < R; ++j) {
                    const uint32_t lo4 = ((uint32_t) lo[j] >> ((qq >> 1) << 2)) & 15u;
                    const uint32_t hi2 = ((uint32_t) hi[j] >> (2 * qq)) & 3u;
                    v[r + j]           = ds * (float) ((int) (lo4 | (hi2 << 4)) - 32);
                }
            }
            return;
        }
#endif
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const float ds = d * (float) (int) (int8_t) b[192 + ((i0 + r) >> 4)];
            Q4_UNROLL
            for (int j = 0; j < R; ++j) {
                const int      i   = i0 + r + j;
                const int      h   = i >> 7;
                const int      qq  = (i >> 5) & 3;
                const int      l   = i & 31;
                const uint32_t lo  = ((uint32_t) b[64 * h + l + ((qq & 1) << 5)] >> ((qq >> 1) << 2)) & 15u;
                const uint32_t hi2 = ((uint32_t) b[128 + 32 * h + l] >> (2 * qq)) & 3u;
                v[r + j]           = ds * (float) ((int) (lo | (hi2 << 4)) - 32);
            }
        }
    }
};

// --- IQ types (256-value super-blocks, lattice codes) -------------------------------------------------------------

// IQ2_XXS: [d f16] then per 32 values 8 bytes: four grid indices, then a u32 of four 7-bit sign codes and a 4-bit
// scale (top bits). Each index gives 8 values. (d * (0.5 + s) * 0.25) * grid * sign.
template <> struct q4d<q4::T_IQ2_XXS> {
    static constexpr int QK = 256, BYTES = 66, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int   G   = N < 8 ? N : 8;
        const float     d   = q4d_f16(q4d_le16(b));
        const uint8_t * g   = b + 2 + 8 * (i0 >> 5);
        const uint32_t  aux = q4d_le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        Q4_UNROLL
        for (int k = 0; k < N; k += G) {
            const int      l     = ((i0 + k) >> 3) & 3;
            const uint64_t grid  = mq::grids.twoRows256[g[l]];
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
            Q4_UNROLL
            for (int j = 0; j < G; ++j) {
                const int jj = (i0 + k + j) & 7;
                v[k + j]     = db * q4d_byte(grid, jj) * q4d_sign(signs, jj);
            }
        }
    }
};

// IQ2_XS: [d f16][32 x u16: 9-bit grid index + 7-bit sign code][8 scale bytes, a 4-bit scale per 16 values]
template <> struct q4d<q4::T_IQ2_XS> {
    static constexpr int QK = 256, BYTES = 74, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int R  = q4d_runs<N, RUN>::R;
        constexpr int G  = N < 8 ? N : 8;
        const float   d  = q4d_f16(q4d_le16(b));
        const int     ib = i0 >> 5;
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const uint32_t sc = ((uint32_t) b[66 + ib] >> (4 * (((i0 + r) >> 4) & 1))) & 15u;
            const float    db = d * (0.5f + (float) sc) * 0.25f;
            Q4_UNROLL
            for (int k = 0; k < R; k += G) {
                const int      l     = ((i0 + r + k) >> 3) & 3;
                const uint32_t q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
                const uint64_t grid  = mq::grids.twoRows512[q & 511u];
                const uint32_t signs = mq::signs.evenMask[q >> 9];
                Q4_UNROLL
                for (int j = 0; j < G; ++j) {
                    const int jj = (i0 + r + k + j) & 7;
                    v[r + k + j] = db * q4d_byte(grid, jj) * q4d_sign(signs, jj);
                }
            }
        }
    }
};

// IQ2_S: [d f16][32 grid index bytes][32 sign bytes][8 bytes: 2 high index bits x 4][8 scale bytes, 4 bits per 16
// values]
template <> struct q4d<q4::T_IQ2_S> {
    static constexpr int QK = 256, BYTES = 82, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int  R  = q4d_runs<N, RUN>::R;
        constexpr int  G  = N < 8 ? N : 8;
        const float    d  = q4d_f16(q4d_le16(b));
        const int      ib = i0 >> 5;
        const uint32_t qh = b[66 + ib];
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const uint32_t sc = ((uint32_t) b[74 + ib] >> (4 * (((i0 + r) >> 4) & 1))) & 15u;
            const float    db = d * (0.5f + (float) sc) * 0.25f;
            Q4_UNROLL
            for (int k = 0; k < R; k += G) {
                const int      l    = ((i0 + r + k) >> 3) & 3;
                const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t grid = mq::grids.twoRows1024[idx];
                const uint32_t sgn  = b[34 + 4 * ib + l];
                Q4_UNROLL
                for (int j = 0; j < G; ++j) {
                    const int jj = (i0 + r + k + j) & 7;
                    v[r + k + j] = db * q4d_byte(grid, jj) * q4d_sign(sgn, jj);
                }
            }
        }
    }
};

// IQ3_XXS: [d f16][64 grid index bytes][8 x u32: four 7-bit sign codes + 4-bit scale]; each index gives 4 values,
// two indices and one sign code per 8 values. (d * (0.5 + s) * 0.5) * grid * sign.
template <> struct q4d<q4::T_IQ3_XXS> {
    static constexpr int QK = 256, BYTES = 98, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int  G   = N < 4 ? N : 4;
        const float    d   = q4d_f16(q4d_le16(b));
        const int      ib  = i0 >> 5;
        const uint32_t aux = q4d_le32(b + 66 + 4 * ib);
        const float    db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        Q4_UNROLL
        for (int k = 0; k < N; k += G) {
            const int      i     = i0 + k;
            const int      l     = (i >> 3) & 3;
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
            const uint32_t grid  = mq::grids.threeRows256[b[2 + 8 * ib + 2 * l + ((i >> 2) & 1)]];
            Q4_UNROLL
            for (int j = 0; j < G; ++j) {
                const int jj = (i + j) & 7;
                v[k + j]     = db * q4d_byte(grid, jj & 3) * q4d_sign(signs, jj);
            }
        }
    }
};

// IQ3_S: [d f16][64 index bytes][8 bytes: ninth index bits][32 sign bytes][4 scale bytes, 4 bits per 32 values];
// d * (1 + 2s) * grid * sign
template <> struct q4d<q4::T_IQ3_S> {
    static constexpr int QK = 256, BYTES = 110, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int  G  = N < 4 ? N : 4;
        const float    d  = q4d_f16(q4d_le16(b));
        const int      p  = i0 >> 6;
        const int      t  = (i0 >> 5) & 1;
        const uint32_t sc = ((uint32_t) b[106 + p] >> (4 * t)) & 15u;
        const float    db = d * (float) (int) (1u + 2u * sc);
        const uint32_t hb = b[66 + 2 * p + t];
        Q4_UNROLL
        for (int k = 0; k < N; k += G) {
            const int      i     = i0 + k;
            const int      l     = (i >> 3) & 3;
            const int      hsel  = (i >> 2) & 1;
            const uint32_t idx   = (uint32_t) b[2 + 16 * p + 8 * t + 2 * l + hsel] | ((hb << (8 - 2 * l - hsel)) & 256u);
            const uint32_t grid  = mq::grids.threeRows512[idx];
            const uint32_t signs = b[74 + 8 * p + 4 * t + l];
            Q4_UNROLL
            for (int j = 0; j < G; ++j) {
                const int jj = (i + j) & 7;
                v[k + j]     = db * q4d_byte(grid, jj & 3) * q4d_sign(signs, jj);
            }
        }
    }
};

// IQ1_S: [d f16][32 index bytes][8 x u16: 4 x 3 high index bits, 3-bit scale, delta sign]; (d * (2s + 1)) *
// (grid + delta), delta = +-mq::ternaryShift per 32 values
template <> struct q4d<q4::T_IQ1_S> {
    static constexpr int QK = 256, BYTES = 50, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int  G     = N < 8 ? N : 8;
        const float    d     = q4d_f16(q4d_le16(b));
        const int      ib    = i0 >> 5;
        const uint32_t h     = q4d_le16(b + 34 + 2 * ib);
        const float    dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
        const float    delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        Q4_UNROLL
        for (int k = 0; k < N; k += G) {
            const int      l    = ((i0 + k) >> 3) & 3;
            const uint32_t grid = mq::packed.ternaryPairs[(uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];
            Q4_UNROLL
            for (int j = 0; j < G; ++j) {
                v[k + j] = dl * (q4d_iq1(grid, (i0 + k + j) & 7) + delta);
            }
        }
    }
};

// IQ1_M: [32 index bytes][16 bytes: per 8 values 3 high index bits + a delta sign bit][4 x u16: 3-bit scales per
// 16 values, the FP16 super-scale spread over their top nibbles]; (d * (2s + 1)) * (grid + delta)
template <> struct q4d<q4::T_IQ1_M> {
    static constexpr int QK = 256, BYTES = 56, RUN = 16;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        constexpr int  R     = q4d_runs<N, RUN>::R;
        constexpr int  G     = N < 8 ? N : 8;
        const uint32_t s0    = q4d_le16(b + 48);
        const uint32_t s1    = q4d_le16(b + 50);
        const uint32_t s2    = q4d_le16(b + 52);
        const uint32_t s3    = q4d_le16(b + 54);
        const float    d     = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const int      ib    = i0 >> 5;
        const uint32_t sw    = q4d_le16(b + 48 + 2 * (ib >> 1));
        Q4_UNROLL
        for (int r = 0; r < N; r += R) {
            const int   sh = 6 * (ib & 1) + 3 * (((i0 + r) >> 4) & 1);
            const float dl = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u);
            Q4_UNROLL
            for (int k = 0; k < R; k += G) {
                const int      l     = ((i0 + r + k) >> 3) & 3;
                const uint32_t hq    = b[32 + 2 * ib + (l >> 1)];
                const uint32_t idx   = (uint32_t) b[4 * ib + l] | (((l & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
                const float    delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -mq::ternaryShift : mq::ternaryShift;
                const uint32_t grid  = mq::packed.ternaryPairs[idx];
                Q4_UNROLL
                for (int j = 0; j < G; ++j) {
                    v[r + k + j] = dl * (q4d_iq1(grid, (i0 + r + k + j) & 7) + delta);
                }
            }
        }
    }
};

// IQ4_XS: [d f16][u16: 2 high scale bits x 8][4 bytes: 4 low scale bits x 8][128 nibble bytes: 16 per 32 values];
// (d * (ls - 32)) * mq::grids.curveLevels[q]
template <> struct q4d<q4::T_IQ4_XS> {
    static constexpr int QK = 256, BYTES = 136, RUN = 32;
    template <int N> static Q4_DEV void run(const uint8_t * b, int i0, float (&v)[N]) {
        const float    d   = q4d_f16(q4d_le16(b));
        const uint32_t shi = q4d_le16(b + 2);
        const int      ib  = i0 >> 5;
        const uint32_t ls  = (((uint32_t) b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        const float    dl  = d * (float) ((int) ls - 32);
        const uint8_t * qs = b + 8 + 16 * ib;
        Q4_UNROLL
        for (int j = 0; j < N; ++j) {
            v[j] = dl * (float) mq::grids.curveLevels[q4d_nib32(qs, (i0 + j) & 31)];
        }
    }
};

// ----------------------------------------------------------------------------------------------------------------
// weights: where a row is

// the first byte of expert e of w (2-D weights: e is 0), or nullptr when the expert is not resident
Q4_DEV const uint8_t * q4d_expert(const q4_wdesc & w, int e) {
    if (e < 0) {
        return nullptr;
    }
    if (w.experts != nullptr) {
        return w.experts[e];
    }
    if (w.data == nullptr) {
        return nullptr;
    }
    return w.data + (uint64_t) e * w.expert_stride;
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_decode_rows: the decoders' test kernel (q4a_mm.h, q4a_decode). Work-group (row, expert) of NT threads; thread
// t decodes the segments t, t + NT, ... of L values.

template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4k_decode_row(const q4_item & it, const uint8_t * row, int n, float * y) {
    using D        = q4d<TYPE>;
    const int nseg = (n + L - 1) / L;
    for (int s = it.tid(); s < nseg; s += NT) {
        const int e0 = s * L;
        if (e0 + L <= n) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                y[e0 + j] = v[j];
            }
        } else {
            for (int e = e0; e < n; ++e) {  // the tail of an element-type row
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                y[e] = v1[0];
            }
        }
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_decode_rows(const q4_item & it, unsigned char * lds, const q4a_decode & a) {
    static_assert(NT % 64 == 0 && NT <= 1024, "q4k_decode_rows: NT is a multiple of 64");
    (void) lds;
    const uint8_t * base = q4d_expert(a.w, a.expert0 + it.by());
    if (base == nullptr) {
        return;  // the whole work-group: the expert is not on this device
    }
    const int       r   = a.row0 + it.bx();
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float *         y   = a.y + ((int64_t) it.by() * a.n_rows + it.bx()) * a.ldy;
    const int       n   = a.w.n_in;
    switch (a.seg > 0 ? a.seg : q4_seg_len(n)) {
        case 1: q4k_decode_row<NT, TYPE, 1>(it, row, n, y); break;
        case 2: q4k_decode_row<NT, TYPE, 2>(it, row, n, y); break;
        case 4: q4k_decode_row<NT, TYPE, 4>(it, row, n, y); break;
        case 8: q4k_decode_row<NT, TYPE, 8>(it, row, n, y); break;
        case 16: q4k_decode_row<NT, TYPE, 16>(it, row, n, y); break;
        default: q4k_decode_row<NT, TYPE, 32>(it, row, n, y); break;
    }
}

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_decode.cu, sycl/q4s_decode.cpp)

// values and bytes per block of a type with a decoder; false for any other type
inline bool q4d_block_of(uint32_t type, int & qk, int & bytes) {
    switch (type) {
#define Q4_CASE(T)                         \
    case q4::T_##T:                        \
        qk    = q4d<q4::T_##T>::QK;        \
        bytes = q4d<q4::T_##T>::BYTES;     \
        return true;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            return false;
    }
}

// q4_dev_ops::decode_rows takes a q4a_mm (q4_dev.h): every row of a.w into a.y, row r of the k-th expert at
// a.y + (k * n_out + r) * ldy, for the experts 0 .. T - 1 of a 3-D weight (T <= 1: one, expert 0 or the 2-D weight),
// segments of q4_seg_len(n_in) values. The other fields of q4a_mm are not read.
inline q4a_decode q4a_decode_all(const q4a_mm & a) {
    q4a_decode d;
    d.w         = a.w;
    d.y         = a.y;
    d.ldy       = a.ldy;
    d.row0      = 0;
    d.n_rows    = a.w.n_out;
    d.expert0   = 0;
    d.n_experts = a.T > 1 ? a.T : 1;
    d.seg       = 0;
    return d;
}

// the checks of a launch, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_decode(const q4a_decode & a) {
    int         qk = 0, bytes = 0;
    std::string why;
    if (!q4d_block_of(a.w.type, qk, bytes)) {
        why = "no decoder for this type";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % qk != 0) {
        why = "n_in must be a positive multiple of the block size";
    } else if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.row0 < 0 || a.n_rows < 0 || (int64_t) a.row0 + a.n_rows > (int64_t) a.w.n_out) {
        why = "the rows are outside the weight";
    } else if (a.expert0 < 0 || a.n_experts < 0 || a.n_experts > 65535) {
        why = "the experts are out of range (at most 65535 per launch)";
    } else if (a.n_experts + a.expert0 > 1 && a.w.experts == nullptr && a.w.expert_stride == 0) {
        why = "a 2-D weight has only expert 0";
    } else if (a.seg != 0 && a.seg != 1 && a.seg != 2 && a.seg != 4 && a.seg != 8 && a.seg != 16 && a.seg != 32) {
        why = "the segment length must be 0, 1, 2, 4, 8, 16 or 32";
    } else if (a.n_rows > 0 && a.n_experts > 0 &&
               (a.y == nullptr || a.ldy < a.w.n_in || (a.w.data == nullptr && a.w.experts == nullptr))) {
        why = "missing output, weight, or ldy < n_in";
    }
    if (!why.empty()) {
        throw q4::error("decode_rows: " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ")");
    }
}

// the launchers (gpu/q4g_decode.cu for CUDA, HIP and the emulation; sycl/q4s_decode.cpp for SYCL)
#if defined(Q4_GPU_SYCL)
void q4s_decode_rows(sycl::queue & q, const q4a_decode & a);
void q4s_decode_rows(sycl::queue & q, const q4a_mm & a);
bool q4s_decode_supported(uint32_t type);
void q4s_decode_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
void q4g_decode_rows(q4g_stream_t s, const q4a_decode & a);
void q4g_decode_rows(q4g_stream_t s, const q4a_mm & a);
bool q4g_decode_supported(uint32_t type);
void q4g_decode_check();  // at context creation (rule R4): every instance runs NT threads on the current device
#endif
#endif  // !__METAL_VERSION__
