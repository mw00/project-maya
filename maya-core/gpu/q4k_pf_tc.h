// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4k_pf_tc.h - grouped MoE Tensor Core kernel for batched prompt reading on NVIDIA sm_70+ (with an Ampere+
// sm_80+ cp.async + ldmatrix + mma.sync.m16n8k16 pipeline) and AMD RDNA WMMA.
//
// Design (Ampere sm_80+):
//   Stage 1: q4k_pftc_x_to_f16<256> converts grouped input X[a.T, n_in] -> X_f16[a.T, ldk] + inv_cs[a.T] using
//            vectorized 128-bit loads and packed half2 stores (no SMEM sync for n_in <= 512).
//   Stage 2: q4k_pf_tc_ampere<256, 128, TYPE> runs one 256-thread (8-warp) CTA per (128-row weight block, tile):
//     - Computes per-row power-of-two weight scales wr[128] and inv_wr[128] reading only quant block headers (no
//       redundant pass decoding full weight payloads).
//     - Double-buffered BK = 32 pipeline (25.5 KiB SMEM -> 3 CTAs/SM):
//       * Asynchronous cp.async.cg.shared.global 16-byte loads for X_f16 into bank-conflict-free XOR-swizzled smX.
//       * Raw weight block prefetch into registers overlapped with mma.sync.aligned.m16n8k16, then vectorized
//         half2 conversion and 128-bit stores into XOR-swizzled smW.
//       * All 8 warps split the 128 weight rows (16 rows/warp, MR = 2) and iterate over active token columns
//         (MT = ceil(ncol / 16) <= 4), eliminating warp idleness on partial/small tiles.
//     - Direct register-to-global epilogue (float2 stores when aligned) with zero SMEM bounce or extra barriers.

#pragma once

#include "q4k_gemm_tc.h"

#define Q4_PFTC_NT 256
#define Q4_PFTC_BM 128
#define Q4_PFTC_BN 64
#define Q4_PFTC_BK 64

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Exact IEEE-754 binary16 bit encoding of (float)(uint8_t b) * 2^(-shift_down) for b in 0..255.
// Bit-identical to (_Float16)((float)b * scale) while eliminating 4 KiB lut_lds on T_IQ2_XXS
// (BM128 BN32: 24,832 -> 20,736 B = 3 WGs/WGP by LDS; BM128 BN64: 29,184 -> 25,088 B = 2 WGs/WGP by LDS).
static constexpr uint16_t q4p_u8_to_f16_bits(uint32_t b, int shift_down) {
    if (b == 0u) return 0u;
    int msb = 0;
    uint32_t t = b;
    while (t >>= 1u) ++msb;
    const int exp16 = msb - shift_down + 15;
    if (exp16 <= 0) return 0u;
    const uint32_t rem = b ^ (1u << msb);
    const uint32_t mant = (msb <= 10) ? (rem << (10 - msb)) : (rem >> (msb - 10));
    return (uint16_t) (((uint32_t) exp16 << 10) | (mant & 0x3ffu));
}

static constexpr uint32_t q4p_pack_u8x2_f16(uint32_t b0, uint32_t b1, int shift_down) {
    return (uint32_t) q4p_u8_to_f16_bits(b0, shift_down) |
           ((uint32_t) q4p_u8_to_f16_bits(b1, shift_down) << 16);
}

struct alignas(16) q4p_iq2xxs_h16_lut_t {
    alignas(16) uint32_t e[256][4];
};
struct alignas(16) q4p_iq2s_h16_lut_t {
    alignas(16) uint32_t e[1024][4];
};
struct q4p_iq3xxs_h16_lut_t {
    uint64_t e[256];
};
struct q4p_iq3s_h16_lut_t {
    uint64_t e[512];
};

static constexpr q4p_iq2xxs_h16_lut_t q4p_make_iq2xxs_h16_lut() {
    q4p_iq2xxs_h16_lut_t out{};
    for (int i = 0; i < 256; ++i) {
        const uint64_t g = mq::books.magnitudes.twoRows256[i];
        out.e[i][0] = q4p_pack_u8x2_f16((uint32_t) ((g >> 0) & 0xffu), (uint32_t) ((g >> 8) & 0xffu), 2);
        out.e[i][1] = q4p_pack_u8x2_f16((uint32_t) ((g >> 16) & 0xffu), (uint32_t) ((g >> 24) & 0xffu), 2);
        out.e[i][2] = q4p_pack_u8x2_f16((uint32_t) ((g >> 32) & 0xffu), (uint32_t) ((g >> 40) & 0xffu), 2);
        out.e[i][3] = q4p_pack_u8x2_f16((uint32_t) ((g >> 48) & 0xffu), (uint32_t) ((g >> 56) & 0xffu), 2);
    }
    return out;
}

static constexpr q4p_iq2s_h16_lut_t q4p_make_iq2s_h16_lut() {
    q4p_iq2s_h16_lut_t out{};
    for (int i = 0; i < 1024; ++i) {
        const uint64_t g = mq::books.magnitudes.twoRows1024[i];
        out.e[i][0] = q4p_pack_u8x2_f16((uint32_t) ((g >> 0) & 0xffu), (uint32_t) ((g >> 8) & 0xffu), 2);
        out.e[i][1] = q4p_pack_u8x2_f16((uint32_t) ((g >> 16) & 0xffu), (uint32_t) ((g >> 24) & 0xffu), 2);
        out.e[i][2] = q4p_pack_u8x2_f16((uint32_t) ((g >> 32) & 0xffu), (uint32_t) ((g >> 40) & 0xffu), 2);
        out.e[i][3] = q4p_pack_u8x2_f16((uint32_t) ((g >> 48) & 0xffu), (uint32_t) ((g >> 56) & 0xffu), 2);
    }
    return out;
}

static constexpr q4p_iq3xxs_h16_lut_t q4p_make_iq3xxs_h16_lut() {
    q4p_iq3xxs_h16_lut_t out{};
    for (int i = 0; i < 256; ++i) {
        const uint32_t g3 = mq::books.magnitudes.threeRows256[i];
        const uint32_t p0 = q4p_pack_u8x2_f16((g3 >> 0) & 0xffu, (g3 >> 8) & 0xffu, 1);
        const uint32_t p1 = q4p_pack_u8x2_f16((g3 >> 16) & 0xffu, (g3 >> 24) & 0xffu, 1);
        out.e[i]          = (uint64_t) p0 | ((uint64_t) p1 << 32);
    }
    return out;
}

static constexpr q4p_iq3s_h16_lut_t q4p_make_iq3s_h16_lut() {
    q4p_iq3s_h16_lut_t out{};
    for (int i = 0; i < 512; ++i) {
        const uint32_t g3 = mq::books.magnitudes.threeRows512[i];
        const uint32_t p0 = q4p_pack_u8x2_f16((g3 >> 0) & 0xffu, (g3 >> 8) & 0xffu, 0);
        const uint32_t p1 = q4p_pack_u8x2_f16((g3 >> 16) & 0xffu, (g3 >> 24) & 0xffu, 0);
        out.e[i]          = (uint64_t) p0 | ((uint64_t) p1 << 32);
    }
    return out;
}

__device__ static constexpr q4p_iq2xxs_h16_lut_t q4p_iq2xxs_h16_const = q4p_make_iq2xxs_h16_lut();
__device__ static constexpr q4p_iq2s_h16_lut_t   q4p_iq2s_h16_const   = q4p_make_iq2s_h16_lut();
__device__ static constexpr q4p_iq3xxs_h16_lut_t q4p_iq3xxs_h16_const = q4p_make_iq3xxs_h16_lut();
__device__ static constexpr q4p_iq3s_h16_lut_t   q4p_iq3s_h16_const   = q4p_make_iq3s_h16_lut();
#endif
#define Q4_PFTC_STR 72  // 64 + 8 halfs = 144 bytes (16-byte aligned, bank-conflict-free for WMMA)

#define Q4_PFTC_A_BM 128
#define Q4_PFTC_A_BN 64
#define Q4_PFTC_A_BK 32
#define Q4_PFTC_A_STAGES 2
#define Q4_PFTC_V_STR 40  // 32 + 8 halfs = 80 bytes (16-byte aligned, bank-conflict-free for Volta WMMA)

struct q4a_pf_tc {
    q4a_mm           mm;
    const uint16_t * x16;
    const float *    inv_cs;
    int32_t          ldk;
    int32_t          is_f8;
    int32_t          x_div       = 1;     // >1: x16/inv_cs are indexed by slot / x_div (un-duplicated B_CUR[T, n_in])
    int32_t          fuse_swiglu = 0;     // 1: clamped SwiGLU in place; 2: clamped squared-ReLU
    int32_t          min_ncol    = 0;     // >0: skip tiles with ncol < min_ncol
    int32_t          max_ncol    = 0;     // >0: skip tiles with ncol > max_ncol
    float            clamp_limit = 0.0f;  // >0: clamp limit for fused swiglu/sqrelu epilogue
    const float *    down_wts    = nullptr; // !=nullptr: weighted atomicAdd into out[sl / down_k0, r] (elides lane buf)
    int32_t          down_k0     = 0;
    const int *      xq          = nullptr;  // optional pre-quantized Q8_1 int8x4 words [n_xr, n_in/4]
    const float *    xd          = nullptr;  // optional pre-quantized Q8_1 scales [n_xr, n_in/32]
    int32_t          max_experts = 0;        // >0: upper bound on tile expert id e < max_experts
    int32_t          max_x_rows  = 0;        // >0: upper bound on activation row xr < max_x_rows
};

struct q4a_pf_tc_gu {
    q4a_mm           mm;
    q4_wdesc         w_up;
    const uint16_t * x16;
    const float *    inv_cs;
    int32_t          ldk;
    int32_t          is_f8_g;
    int32_t          is_f8_u;
    int32_t          x_div       = 1;
    int32_t          max_experts = 0;
};

constexpr size_t q4k_pf_tc_amd_gu_lds() {
    // 64 gate rows + 64 up rows + 64 token rows = 192 x 64 halfs = 24 KiB + per-row/col metadata
    return (size_t) (64 + 64 + Q4_PFTC_BN) * (size_t) Q4_PFTC_BK * sizeof(uint16_t) +
           (size_t) (2 * 128 + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

#if defined(Q4_MMA_AMD_WMMA)
template <uint32_t TYPE>
Q4_DEV void q4k_pftc_decode32(const uint8_t * row, int k0, int n, float s, uint16_t * dst);

Q4_DEV q4_v4u q4p_ld16_u_amd(const uint8_t * p) {
    q4_v4u r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

Q4_DEV uint64_t q4p_ld8_u_amd(const uint8_t * p) {
    uint64_t r;
    __builtin_memcpy(&r, p, 8);
    return r;
}

Q4_DEV void q4p_k4_scale_min_reg(const q4_v4u & hdr, int j, int & sc, int & mn) {
    if (j < 4) {
        const int sh = j << 3;
        sc           = (int) ((hdr[1] >> sh) & 63u);
        mn           = (int) ((hdr[2] >> sh) & 63u);
    } else {
        const int sh      = (j - 4) << 3;
        const uint32_t hi = (hdr[3] >> sh) & 0xffu;
        sc                = (int) ((hi & 15u) | (((hdr[1] >> sh) & 0xc0u) >> 2));
        mn                = (int) ((hi >> 4) | (((hdr[2] >> sh) & 0xc0u) >> 2));
    }
}

template <uint32_t TYPE>
static constexpr bool q4p_amd_has_prefetch =
    (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K || TYPE == q4::T_IQ4_XS ||
     TYPE == q4::T_IQ4_NL || TYPE == q4::T_Q8_0);

template <uint32_t TYPE>
struct q4p_amd_raw {
    uint32_t dummy;
};

template <> struct q4p_amd_raw<q4::T_Q4_K> {
    q4_v4u hdr;
    q4_v4u qs0;
    q4_v4u qs1;
};

template <> struct q4p_amd_raw<q4::T_Q5_K> {
    q4_v4u hdr;
    q4_v4u qh0;
    q4_v4u qh1;
    q4_v4u qs0;
    q4_v4u qs1;
};

template <> struct q4p_amd_raw<q4::T_Q6_K> {
    q4_v4u   ql0;
    q4_v4u   ql1;
    q4_v4u   qh0;
    q4_v4u   qh1;
    uint32_t sc2;
    uint32_t d16;
};

template <> struct q4p_amd_raw<q4::T_IQ4_XS> {
    uint64_t hdr;
    q4_v4u   qs;
};

template <> struct q4p_amd_raw<q4::T_IQ4_NL> {
    uint32_t d16;
    q4_v4u   qs;
};

template <> struct q4p_amd_raw<q4::T_Q8_0> {
    uint32_t d16;
    q4_v4u   qs0;
    q4_v4u   qs1;
};

template <uint32_t TYPE>
Q4_DEV void q4p_amd_prefetch32(const uint8_t * wrow, int ks32, q4p_amd_raw<TYPE> & r) {
    if constexpr (TYPE == q4::T_Q4_K) {
        const int       jb = (ks32 >> 5) & 7;
        const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 144;
        const uint8_t * qp = b + 16 + 32 * (jb >> 1);
        r.hdr              = q4p_ld16_u_amd(b);
        r.qs0              = q4p_ld16_u_amd(qp);
        r.qs1              = q4p_ld16_u_amd(qp + 16);
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const int       jb = (ks32 >> 5) & 7;
        const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 176;
        const uint8_t * qs = b + 48 + 32 * (jb >> 1);
        r.hdr              = q4p_ld16_u_amd(b);
        r.qh0              = q4p_ld16_u_amd(b + 16);
        r.qh1              = q4p_ld16_u_amd(b + 32);
        r.qs0              = q4p_ld16_u_amd(qs);
        r.qs1              = q4p_ld16_u_amd(qs + 16);
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 210;
        const int       ib = ks32 & 255;
        const int       h  = ib >> 7;
        const int       qq = (ib >> 5) & 3;
        const uint8_t * ql = b + 64 * h + ((qq & 1) << 5);
        const uint8_t * qh = b + 128 + 32 * h;
        r.ql0              = q4p_ld16_u_amd(ql);
        r.ql1              = q4p_ld16_u_amd(ql + 16);
        r.qh0              = q4p_ld16_u_amd(qh);
        r.qh1              = q4p_ld16_u_amd(qh + 16);
        r.sc2              = q4d_le16(b + 192 + (ib >> 4));
        r.d16              = q4d_le16(b + 208);
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        const int       ib = (ks32 >> 5) & 7;
        const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 136;
        r.hdr              = q4p_ld8_u_amd(b);
        r.qs               = q4p_ld16_u_amd(b + 8 + 16 * ib);
    } else if constexpr (TYPE == q4::T_IQ4_NL) {
        const uint8_t * b = wrow + (uint64_t) (ks32 >> 5) * 18;
        r.d16             = q4d_le16(b);
        r.qs              = q4p_ld16_u_amd(b + 2);
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const uint8_t * b = wrow + (uint64_t) (ks32 >> 5) * 34;
        r.d16             = q4d_le16(b);
        r.qs0             = q4p_ld16_u_amd(b + 2);
        r.qs1             = q4p_ld16_u_amd(b + 18);
    } else {
        (void) wrow;
        (void) ks32;
        (void) r;
    }
}

template <uint32_t TYPE>
Q4_DEV void q4p_amd_unpack32(const q4p_amd_raw<TYPE> & r, int ks32, float w_sc, q4_v4u out[4]) {
    if constexpr (TYPE == q4::T_Q4_K) {
        const int      jb   = (ks32 >> 5) & 7;
        const float    d    = q4d_f16(r.hdr[0] & 0xffffu) * w_sc;
        const float    dmin = q4d_f16(r.hdr[0] >> 16) * w_sc;
        int            sc, mn;
        q4p_k4_scale_min_reg(r.hdr, jb, sc, mn);
        const float    dl    = d * (float) sc;
        const float    ml    = -(dmin * (float) mn);
        const int      sh    = (jb & 1) << 2;
        const uint32_t qw[8] = {r.qs0[0], r.qs0[1], r.qs0[2], r.qs0[3], r.qs1[0], r.qs1[1], r.qs1[2], r.qs1[3]};
        Q4_UNROLL
        for (int g = 0; g < 4; ++g) {
            const uint32_t q0 = (qw[2 * g + 0] >> sh) & 0x0f0f0f0fu;
            const uint32_t q1 = (qw[2 * g + 1] >> sh) & 0x0f0f0f0fu;
            const uint32_t o0 = q4p_pack_h2_amd(dl * (float) (q0 & 15u) + ml, dl * (float) ((q0 >> 8) & 15u) + ml);
            const uint32_t o1 = q4p_pack_h2_amd(dl * (float) ((q0 >> 16) & 15u) + ml, dl * (float) ((q0 >> 24) & 15u) + ml);
            const uint32_t o2 = q4p_pack_h2_amd(dl * (float) (q1 & 15u) + ml, dl * (float) ((q1 >> 8) & 15u) + ml);
            const uint32_t o3 = q4p_pack_h2_amd(dl * (float) ((q1 >> 16) & 15u) + ml, dl * (float) ((q1 >> 24) & 15u) + ml);
            out[g]            = q4_v4u{o0, o1, o2, o3};
        }
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const int      jb   = (ks32 >> 5) & 7;
        const float    d    = q4d_f16(r.hdr[0] & 0xffffu) * w_sc;
        const float    dmin = q4d_f16(r.hdr[0] >> 16) * w_sc;
        int            sc, mn;
        q4p_k4_scale_min_reg(r.hdr, jb, sc, mn);
        const float    dl    = d * (float) sc;
        const float    ml    = -(dmin * (float) mn);
        const int      sh    = (jb & 1) << 2;
        const uint32_t qw[8] = {r.qs0[0], r.qs0[1], r.qs0[2], r.qs0[3], r.qs1[0], r.qs1[1], r.qs1[2], r.qs1[3]};
        const uint32_t hw[8] = {r.qh0[0], r.qh0[1], r.qh0[2], r.qh0[3], r.qh1[0], r.qh1[1], r.qh1[2], r.qh1[3]};
        Q4_UNROLL
        for (int g = 0; g < 4; ++g) {
            const uint32_t c0 = ((qw[2 * g + 0] >> sh) & 0x0f0f0f0fu) | (((hw[2 * g + 0] >> jb) & 0x01010101u) << 4);
            const uint32_t c1 = ((qw[2 * g + 1] >> sh) & 0x0f0f0f0fu) | (((hw[2 * g + 1] >> jb) & 0x01010101u) << 4);
            const uint32_t o0 = q4p_pack_h2_amd(dl * (float) (c0 & 31u) + ml, dl * (float) ((c0 >> 8) & 31u) + ml);
            const uint32_t o1 = q4p_pack_h2_amd(dl * (float) ((c0 >> 16) & 31u) + ml, dl * (float) ((c0 >> 24) & 31u) + ml);
            const uint32_t o2 = q4p_pack_h2_amd(dl * (float) (c1 & 31u) + ml, dl * (float) ((c1 >> 8) & 31u) + ml);
            const uint32_t o3 = q4p_pack_h2_amd(dl * (float) ((c1 >> 16) & 31u) + ml, dl * (float) ((c1 >> 24) & 31u) + ml);
            out[g]            = q4_v4u{o0, o1, o2, o3};
        }
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const float    d     = q4d_f16(r.d16) * w_sc;
        const int      qq    = (ks32 >> 5) & 3;
        const int      lo_sh = (qq >> 1) << 2;
        const int      hi_sh = 2 * qq;
        const uint32_t lw[8] = {r.ql0[0], r.ql0[1], r.ql0[2], r.ql0[3], r.ql1[0], r.ql1[1], r.ql1[2], r.ql1[3]};
        const uint32_t hw[8] = {r.qh0[0], r.qh0[1], r.qh0[2], r.qh0[3], r.qh1[0], r.qh1[1], r.qh1[2], r.qh1[3]};
        Q4_UNROLL
        for (int hf = 0; hf < 2; ++hf) {
            const float ds = d * (float) (int) (int8_t) ((r.sc2 >> (8 * hf)) & 0xffu);
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                const int      idx = 4 * hf + 2 * g;
                const uint32_t c0  = ((lw[idx + 0] >> lo_sh) & 0x0f0f0f0fu) | (((hw[idx + 0] >> hi_sh) & 0x03030303u) << 4);
                const uint32_t c1  = ((lw[idx + 1] >> lo_sh) & 0x0f0f0f0fu) | (((hw[idx + 1] >> hi_sh) & 0x03030303u) << 4);
                const uint32_t o0  = q4p_pack_h2_amd(ds * (float) ((int) (c0 & 63u) - 32), ds * (float) ((int) ((c0 >> 8) & 63u) - 32));
                const uint32_t o1  = q4p_pack_h2_amd(ds * (float) ((int) ((c0 >> 16) & 63u) - 32), ds * (float) ((int) ((c0 >> 24) & 63u) - 32));
                const uint32_t o2  = q4p_pack_h2_amd(ds * (float) ((int) (c1 & 63u) - 32), ds * (float) ((int) ((c1 >> 8) & 63u) - 32));
                const uint32_t o3  = q4p_pack_h2_amd(ds * (float) ((int) ((c1 >> 16) & 63u) - 32), ds * (float) ((int) ((c1 >> 24) & 63u) - 32));
                out[2 * hf + g]    = q4_v4u{o0, o1, o2, o3};
            }
        }
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        auto iq4nl_f32 = [](uint32_t idx) -> float {
            const uint32_t lo = (idx & 4u) ? 0xf6eaddcfu : 0xbfad9881u;
            const uint32_t hi = (idx & 4u) ? 0x71594535u : 0x26190d01u;
            const uint32_t w  = (idx & 8u) ? hi : lo;
            return (float) (int) (int8_t) ((w >> ((idx & 3u) << 3)) & 0xffu);
        };
        const int      ib  = (ks32 >> 5) & 7;
        const uint32_t h0  = (uint32_t) r.hdr;
        const uint32_t h1  = (uint32_t) (r.hdr >> 32);
        const float    d   = q4d_f16(h0 & 0xffffu) * w_sc;
        const uint32_t shi = h0 >> 16;
        const uint32_t ls  = ((h1 >> (ib << 2)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        const float    dl  = d * (float) ((int) ls - 32);
        const uint32_t qw[4] = {r.qs[0], r.qs[1], r.qs[2], r.qs[3]};
        Q4_UNROLL
        for (int hf = 0; hf < 2; ++hf) {
            const int sh = hf << 2;
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                const uint32_t q0 = qw[2 * g + 0] >> sh;
                const uint32_t q1 = qw[2 * g + 1] >> sh;
                const uint32_t o0 = q4p_pack_h2_amd(dl * iq4nl_f32(q0 & 15u), dl * iq4nl_f32((q0 >> 8) & 15u));
                const uint32_t o1 = q4p_pack_h2_amd(dl * iq4nl_f32((q0 >> 16) & 15u), dl * iq4nl_f32((q0 >> 24) & 15u));
                const uint32_t o2 = q4p_pack_h2_amd(dl * iq4nl_f32(q1 & 15u), dl * iq4nl_f32((q1 >> 8) & 15u));
                const uint32_t o3 = q4p_pack_h2_amd(dl * iq4nl_f32((q1 >> 16) & 15u), dl * iq4nl_f32((q1 >> 24) & 15u));
                out[2 * hf + g]   = q4_v4u{o0, o1, o2, o3};
            }
        }
    } else if constexpr (TYPE == q4::T_IQ4_NL) {
        auto iq4nl_f32 = [](uint32_t idx) -> float {
            const uint32_t lo = (idx & 4u) ? 0xf6eaddcfu : 0xbfad9881u;
            const uint32_t hi = (idx & 4u) ? 0x71594535u : 0x26190d01u;
            const uint32_t w  = (idx & 8u) ? hi : lo;
            return (float) (int) (int8_t) ((w >> ((idx & 3u) << 3)) & 0xffu);
        };
        const float    d     = q4d_f16(r.d16) * w_sc;
        const uint32_t qw[4] = {r.qs[0], r.qs[1], r.qs[2], r.qs[3]};
        Q4_UNROLL
        for (int hf = 0; hf < 2; ++hf) {
            const int sh = hf << 2;
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                const uint32_t q0 = qw[2 * g + 0] >> sh;
                const uint32_t q1 = qw[2 * g + 1] >> sh;
                const uint32_t o0 = q4p_pack_h2_amd(d * iq4nl_f32(q0 & 15u), d * iq4nl_f32((q0 >> 8) & 15u));
                const uint32_t o1 = q4p_pack_h2_amd(d * iq4nl_f32((q0 >> 16) & 15u), d * iq4nl_f32((q0 >> 24) & 15u));
                const uint32_t o2 = q4p_pack_h2_amd(d * iq4nl_f32(q1 & 15u), d * iq4nl_f32((q1 >> 8) & 15u));
                const uint32_t o3 = q4p_pack_h2_amd(d * iq4nl_f32((q1 >> 16) & 15u), d * iq4nl_f32((q1 >> 24) & 15u));
                out[2 * hf + g]   = q4_v4u{o0, o1, o2, o3};
            }
        }
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const float    d     = q4d_f16(r.d16) * w_sc;
        const uint32_t qw[8] = {r.qs0[0], r.qs0[1], r.qs0[2], r.qs0[3], r.qs1[0], r.qs1[1], r.qs1[2], r.qs1[3]};
        Q4_UNROLL
        for (int g = 0; g < 4; ++g) {
            const uint32_t c0 = qw[2 * g + 0];
            const uint32_t c1 = qw[2 * g + 1];
            const uint32_t o0 = q4p_pack_h2_amd(d * (float) (int) (int8_t) (c0 & 0xffu), d * (float) (int) (int8_t) ((c0 >> 8) & 0xffu));
            const uint32_t o1 = q4p_pack_h2_amd(d * (float) (int) (int8_t) ((c0 >> 16) & 0xffu), d * (float) (int) (int8_t) ((c0 >> 24) & 0xffu));
            const uint32_t o2 = q4p_pack_h2_amd(d * (float) (int) (int8_t) (c1 & 0xffu), d * (float) (int) (int8_t) ((c1 >> 8) & 0xffu));
            const uint32_t o3 = q4p_pack_h2_amd(d * (float) (int) (int8_t) ((c1 >> 16) & 0xffu), d * (float) (int) (int8_t) ((c1 >> 24) & 0xffu));
            out[g]            = q4_v4u{o0, o1, o2, o3};
        }
    }
}

template <uint32_t TYPE>
Q4_DEV void q4p_decode32_amd(const uint8_t * wrow, int ks32, int n, float w_sc, q4_v4u out[4]) {
    if constexpr (q4p_amd_has_prefetch<TYPE>) {
        q4p_amd_raw<TYPE> r{};
        q4p_amd_prefetch32<TYPE>(wrow, ks32, r);
        q4p_amd_unpack32<TYPE>(r, ks32, w_sc, out);
    } else {
        uint16_t tmp[32];
        q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
        const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
        out[0]            = t4[0];
        out[1]            = t4[1];
        out[2]            = t4[2];
        out[3]            = t4[3];
    }
}
#endif

constexpr size_t q4k_pf_tc_lds() {
    return (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * (size_t) Q4_PFTC_STR * sizeof(uint16_t) +
           (size_t) (2 * Q4_PFTC_BM + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

constexpr size_t q4k_pf_tc_amd_lds() {
    return (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * (size_t) Q4_PFTC_BK * sizeof(uint16_t) +
           (size_t) (2 * Q4_PFTC_BM + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

template <uint32_t TYPE>
constexpr bool q4k_pf_tc_amd_unit_scale() {
    return TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4 || TYPE == q4::T_MXFP4 ||
           TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_XS ||
           TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ3_S || TYPE == q4::T_IQ4_XS ||
           TYPE == q4::T_IQ4_NL || TYPE == q4::T_Q4_0 || TYPE == q4::T_Q4_K ||
           TYPE == q4::T_Q6_K || TYPE == q4::T_Q8_0;
}

template <int BM, int BN, uint32_t TYPE>
constexpr size_t q4k_pf_tc_amd_base_lds() {
    return (size_t) (BM + BN) * (size_t) Q4_PFTC_BK * sizeof(uint16_t) +
           (q4k_pf_tc_amd_unit_scale<TYPE>() ? 0u : (size_t) (2 * BM) * sizeof(float)) +
           (size_t) BN * sizeof(float) + (size_t) BN * sizeof(int32_t);
}

template <int BN, uint32_t TYPE>
constexpr size_t q4k_pf_tc_amd_grid_bytes_bn() {
    if constexpr (TYPE == q4::T_IQ4_XS) {
        return 16 * sizeof(int8_t);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        return 256 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        return 512 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        return 0;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        return 512 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        return 0;
    } else if constexpr (TYPE == q4::T_IQ1_S && BN <= 32) {
        return 2048 * sizeof(uint32_t);
    } else {
        return 0;
    }
}

template <uint32_t TYPE>
constexpr size_t q4k_pf_tc_amd_grid_bytes() {
    return q4k_pf_tc_amd_grid_bytes_bn<Q4_PFTC_BN, TYPE>();
}

template <int BM, int BN, uint32_t TYPE>
constexpr size_t q4k_pf_tc_amd_lds_bn() {
    return q4k_pf_tc_amd_base_lds<BM, BN, TYPE>() + q4k_pf_tc_amd_grid_bytes_bn<BN, TYPE>();
}

template <uint32_t TYPE>
constexpr size_t q4k_pf_tc_amd_lds_t() {
    return q4k_pf_tc_amd_lds_bn<Q4_PFTC_BM, Q4_PFTC_BN, TYPE>();
}

template <uint32_t TYPE>
constexpr size_t q4k_pf_tc_ampere_grid_bytes() {
    if constexpr (TYPE == q4::T_IQ4_XS) {
        return 16 * sizeof(float);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        return 256 * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        return 512 * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        return 256 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        return 512 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        return 1024 * sizeof(uint64_t);
    } else {
        return 0;
    }
}

template <int BM, uint32_t TYPE>
constexpr size_t q4k_pf_tc_ampere_lds() {
    return (size_t) Q4_PFTC_A_STAGES * (size_t) (BM + Q4_PFTC_A_BN) * (size_t) Q4_PFTC_A_BK * sizeof(uint16_t) +
           (size_t) (BM + Q4_PFTC_A_BN) * sizeof(float) + (size_t) Q4_PFTC_A_BN * sizeof(int32_t) +
           q4k_pf_tc_ampere_grid_bytes<TYPE>();
}

template <int NT, int BM, int BN, uint32_t TYPE>
constexpr size_t q4k_pf_tc_volta_bn_lds() {
    constexpr size_t pipe =
        (size_t) Q4_PFTC_A_STAGES * (size_t) (BM + BN) * (size_t) Q4_PFTC_V_STR * sizeof(uint16_t);
    constexpr size_t epi  = (size_t) (NT / 32) * (size_t) (BN / 16) * 256u * sizeof(float);
    constexpr size_t main = pipe > epi ? pipe : epi;
    return main + (size_t) (BM + BN) * sizeof(float) + (size_t) BN * sizeof(int32_t) +
           q4k_pf_tc_ampere_grid_bytes<TYPE>();
}

template <int NT, int BM, uint32_t TYPE>
constexpr size_t q4k_pf_tc_volta_lds() {
    return q4k_pf_tc_volta_bn_lds<NT, BM, Q4_PFTC_A_BN, TYPE>();
}

// Fast block-header absmax bound for a subset of blocks (lane hf of 2 threads per row, stride 2).
// Exact upper bounds derived from GGUF lattice and scale limits so weights never overflow FP16.
template <uint32_t TYPE>
Q4_DEV float q4k_pftc_fast_bound_half(const uint8_t * row, int n, int hf) {
    if constexpr (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4) {
        (void) row;
        (void) n;
        (void) hf;
        return 0.0f;
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 50))));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * 56;
            const uint32_t  s0 = q4d_le16(bp + 48);
            const uint32_t  s1 = q4d_le16(bp + 50);
            const uint32_t  s2 = q4d_le16(bp + 52);
            const uint32_t  s3 = q4d_le16(bp + 54);
            const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            dm                 = q4_max(dm, q4_fabsf(d));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 66))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 74))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 82))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 98))));
        }
        return dm * 481.0f;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 110))));
        }
        return dm * 465.0f;
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 136))));
        }
        return dm * 4064.0f;
    } else if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT  = (TYPE == q4::T_Q4_K) ? 945.0f : 1953.0f;
        const int       nb    = n >> 8;
        float           dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * BYTES;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 2))));
        }
        return dm * MULT + mm * 63.0f;
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 210 + 208))));
        }
        return dm * 4096.0f;
    } else if constexpr (TYPE == q4::T_Q2_K) {
        const int nb = n >> 8;
        float     dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * 84;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp + 80))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 82))));
        }
        return dm * 45.0f + mm * 15.0f;
    } else if constexpr (TYPE == q4::T_Q3_K) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 110 + 108))));
        }
        return dm * 128.0f;
    } else if constexpr (TYPE == q4::T_Q8_0 || TYPE == q4::T_Q4_0 || TYPE == q4::T_Q5_0 || TYPE == q4::T_IQ4_NL) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT =
            (TYPE == q4::T_Q8_0) ? 128.0f : (TYPE == q4::T_Q4_0) ? 8.0f : (TYPE == q4::T_Q5_0) ? 16.0f : 127.0f;
        const int nb = n >> 5;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * BYTES))));
        }
        return dm * MULT;
    } else if constexpr (TYPE == q4::T_Q4_1 || TYPE == q4::T_Q5_1) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT  = (TYPE == q4::T_Q4_1) ? 15.0f : 31.0f;
        const int       nb    = n >> 5;
        float           dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * BYTES;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 2))));
        }
        return dm * MULT + mm;
    } else if constexpr (TYPE == q4::T_MXFP4) {
        const int nb = n >> 5;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_e8m0_half(row[(uint64_t) b * 17])));
        }
        return dm * 12.0f;
    } else if constexpr (TYPE == q4::T_Q2_0) {
        const int nb = n >> 6;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 18))));
        }
        return dm * 2.0f;
    } else {
        return q4_max(q4k_row_absmax4<TYPE>(row, n, hf), q4k_row_absmax4<TYPE>(row, n, hf + 2));
    }
}

// Fast upper-bound absmax for low-bit 256-value superblock types (used by sm_70 / AMD WMMA paths).
template <uint32_t TYPE>
Q4_DEV float q4k_pftc_fast_bound(const uint8_t * row, int n) {
    if constexpr (TYPE == q4::T_IQ1_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 50))));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 66))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * bp = row + (uint64_t) b * 56;
            const uint32_t  s0 = q4d_le16(bp + 48);
            const uint32_t  s1 = q4d_le16(bp + 50);
            const uint32_t  s2 = q4d_le16(bp + 52);
            const uint32_t  s3 = q4d_le16(bp + 54);
            const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            dm                 = q4_max(dm, q4_fabsf(d));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 74))));
        }
        return dm * 167.0f;
    } else {
        return 0.0f;
    }
}

// Fused squared-ReLU epilogue with optional soft tanh clamp (fuse_swiglu == 2): y = (max(0, c * tanh(v / c)))^2,
// or max(0, v)^2 when c <= 0. Same operation order as q4k_moe_pf_sqrelu_clamp_body, so both paths agree bitwise.
Q4_DEV float q4k_pftc_sqrelu_clamp(float v, float c) {
    if (!(v > 0.0f)) {
        return 0.0f;
    }
    if (c > 0.0f) {
        const float e2 = q4x_expf(-2.0f * (v / c));
        const float u  = c * ((1.0f - e2) / (1.0f + e2));
        return u * u;
    }
    return v * v;
}

template <uint32_t TYPE>
constexpr bool q4k_pftc_has_fast_bound =
    TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XS;

// ----------------------------------------------------------------------------------------------------------------
// Stage 1: fast X[a.T, n_in] -> X_f16[a.T, ldk] + inv_cs[a.T]

#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
Q4_DEV void q4k_pftc_store4_f16(uint16_t * dst, int k, bool d8, float x0, float x1, float x2, float x3, int expo,
                                float sc) {
    const float f0 = expo != 0 ? x0 * sc : x0;
    const float f1 = expo != 0 ? x1 * sc : x1;
    const float f2 = expo != 0 ? x2 * sc : x2;
    const float f3 = expo != 0 ? x3 * sc : x3;
#    if defined(Q4_GPU_CUDA)
    const __half2 h0 = __float22half2_rn(make_float2(f0, f1));
    const __half2 h1 = __float22half2_rn(make_float2(f2, f3));
    uint32_t      u0, u1;
    memcpy(&u0, &h0, 4);
    memcpy(&u1, &h1, 4);
#    elif defined(Q4_GPU_HIP)
    typedef _Float16 q4_pftc_h2 __attribute__((ext_vector_type(2)));
    const uint32_t u0 = __builtin_bit_cast(uint32_t, q4_pftc_h2{(_Float16) f0, (_Float16) f1});
    const uint32_t u1 = __builtin_bit_cast(uint32_t, q4_pftc_h2{(_Float16) f2, (_Float16) f3});
#    endif
    if (d8) {
#    if defined(Q4_GPU_HIP)
        *reinterpret_cast<q4_v2u *>(dst + k) = q4_v2u{u0, u1};
#    else
        *reinterpret_cast<uint2 *>(dst + k) = make_uint2(u0, u1);
#    endif
    } else {
        dst[k + 0] = (uint16_t) (u0 & 0xffffu);
        dst[k + 1] = (uint16_t) (u0 >> 16);
        dst[k + 2] = (uint16_t) (u1 & 0xffffu);
        dst[k + 3] = (uint16_t) (u1 >> 16);
    }
}
#endif

// n_in <= 512: 32 threads (1 warp) per token, 8 tokens/CTA, 4 float4s/thread -> 0 SMEM, 0 sync, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_512(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_512: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 512 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int g = tid >> 5;
        const int l = tid & 31;
        const int t = it.bx() * 8 + g;
        if (!q4k_tc_x_row_live(a, t)) {
            return;
        }
        const float * src = a.x + (int64_t) t * a.ldx;
        uint16_t *    dst = a.x16 + (int64_t) t * ldk;
        const bool    a16 = (((uintptr_t) src & 15u) == 0u);
        float         rv[4][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = l * 4 + i * 128;
            if (k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16  = q4_max16(it, m);
        const float amax = q4_max(m16, q4_shfl_xor(it, m16, 16));
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (l == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        const bool d8 = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = l * 4 + i * 128;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + l; k < ldk; k += 32) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// 512 < n_in <= 2048: 128 threads/token, 2 tokens/CTA, 4 float4s/thread -> 16 regs, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_2048(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_2048: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 2048 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int     g    = tid >> 7;
        const int     lt   = tid & 127;
        const int     t    = it.bx() * 2 + g;
        float *       sm   = q4_lds_take<float>(lds, 16);
        const bool    live = q4k_tc_x_row_live(a, t);
        const float * src  = live ? (a.x + (int64_t) t * a.ldx) : a.x;
        const bool    a16  = (((uintptr_t) src & 15u) == 0u);
        float         rv[4][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = lt * 4 + i * 512;
            if (live && k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16 = q4_max16(it, m);
        if ((tid & 15) == 0) {
            sm[tid >> 4] = m16;
        }
        q4_sync(it);
        if (!live) {
            return;
        }
        const int   sb   = 8 * g;
        const float lo   = q4_max(q4_max(sm[sb + 0], sm[sb + 1]), q4_max(sm[sb + 2], sm[sb + 3]));
        const float hi   = q4_max(q4_max(sm[sb + 4], sm[sb + 5]), q4_max(sm[sb + 6], sm[sb + 7]));
        const float amax = q4_max(lo, hi);
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (lt == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint16_t * dst = a.x16 + (int64_t) t * ldk;
        const bool d8  = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = lt * 4 + i * 512;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + lt; k < ldk; k += 128) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// 2048 < n_in <= 8192: 256 threads/token, 1 token/CTA, 8 float4s/thread -> 32 regs, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_8192(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_8192: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 8192 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int t = it.bx();
        if (!q4k_tc_x_row_live(a, t)) {
            return;
        }
        float *       sm  = q4_lds_take<float>(lds, 16);
        const float * src = a.x + (int64_t) t * a.ldx;
        const bool    a16 = (((uintptr_t) src & 15u) == 0u);
        float         rv[8][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int k = tid * 4 + i * 1024;
            if (k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16 = q4_max16(it, m);
        if ((tid & 15) == 0) {
            sm[tid >> 4] = m16;
        }
        q4_sync(it);
        float amax = 0.0f;
        Q4_UNROLL
        for (int s = 0; s < 16; ++s) {
            amax = q4_max(amax, sm[s]);
        }
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint16_t * dst = a.x16 + (int64_t) t * ldk;
        const bool d8  = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int k = tid * 4 + i * 1024;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + tid; k < ldk; k += NT) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// ----------------------------------------------------------------------------------------------------------------
// CUDA (sm_70+) vectorized weight decoders and Ampere (sm_80+) swizzle, cp.async, ldmatrix, mma.sync

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

// Bank-conflict-free swizzle for BK = 32 halfs (64 bytes/row):
// XORs 8-half chunk (k >> 3) with ((row >> 1) & 3) * 8 so all 8 rows of an m8n8 ldmatrix tile hit 8 disjoint 4-bank groups.
Q4_DEV int q4k_pftc_swizzle32(int row, int k) {
    return row * 32 + (k ^ (((row >> 1) & 3) * 8));
}

template <bool SWIZZLE>
Q4_DEV int q4p_smw_off(int row, int k) {
    if constexpr (SWIZZLE) {
        return q4k_pftc_swizzle32(row, k);
    } else {
        return row * Q4_PFTC_V_STR + k;
    }
}

#if __CUDA_ARCH__ >= 800
struct q4p_frag_a {
    uint32_t v[4];
};
struct q4p_frag_b {
    uint32_t v[2];
};

Q4_DEV q4p_frag_a q4p_load_a(const uint16_t * p) {
    q4p_frag_a a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.v[0]), "=r"(a.v[1]), "=r"(a.v[2]), "=r"(a.v[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return a;
}

Q4_DEV q4p_frag_b q4p_load_b(const uint16_t * p) {
    q4p_frag_b b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.v[0]), "=r"(b.v[1])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return b;
}

Q4_DEV void q4p_mma(const q4p_frag_a & a, const q4p_frag_b & b, float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}
#endif

// Parity bit 7 added to 7-bit sign pattern, exact equivalent of mq::signs.evenMask[idx].
Q4_DEV uint32_t q4p_iq2xs_sign(uint32_t idx) {
    return idx | (((uint32_t) __popc(idx) & 1u) << 7);
}


Q4_DEV uint32_t q4p_pack_h2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    uint32_t      u;
    memcpy(&u, &h, 4);
    return u;
}

Q4_DEV uint32_t q4p_ld_u32_unaligned(const uint8_t * p) {
    if ((((uintptr_t) p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    return q4d_le32(p);
}

Q4_DEV uint16_t q4p_ld_u16_aligned2(const uint8_t * p) {
    if ((((uintptr_t) p) & 1u) == 0u) {
        return *reinterpret_cast<const uint16_t *>(p);
    }
    return (uint16_t) q4d_le16(p);
}

Q4_DEV uint2 q4p_ld_u2(const uint8_t * p) {
    if ((((uintptr_t) p) & 7u) == 0u) {
        return *reinterpret_cast<const uint2 *>(p);
    }
    return make_uint2(q4p_ld_u32_unaligned(p), q4p_ld_u32_unaligned(p + 4));
}

Q4_DEV uint4 q4p_ld_u4(const uint8_t * p) {
    if ((((uintptr_t) p) & 15u) == 0u) {
        return *reinterpret_cast<const uint4 *>(p);
    }
    if ((((uintptr_t) p) & 7u) == 0u) {
        const uint2 lo = *reinterpret_cast<const uint2 *>(p);
        const uint2 hi = *reinterpret_cast<const uint2 *>(p + 8);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    return make_uint4(q4p_ld_u32_unaligned(p), q4p_ld_u32_unaligned(p + 4), q4p_ld_u32_unaligned(p + 8),
                      q4p_ld_u32_unaligned(p + 12));
}

struct q4p_raw16 {
    uint4 a;
    uint4 b;
    uint4 c;
};

// Prefetch raw quantized bytes for 16 weights starting at k0 + hf * 16 into registers (overlapped with mma.sync).
// Both half-row threads (hf = 0, 1) load shared block headers unconditionally so L1 broadcasts with zero warp shuffles.
template <uint32_t TYPE>
Q4_DEV void q4p_prefetch16(const uint8_t * wrow, int k0, int hf, q4p_raw16 & r) {
    if constexpr (TYPE == q4::T_IQ4_XS) {
        const uint8_t * b   = wrow + (uint64_t) (k0 >> 8) * 136;
        const int       ib  = (k0 >> 5) & 7;
        const uint8_t * qs  = b + 8 + 16 * ib;
        r.a                 = q4p_ld_u4(qs);
        const uint2 hdr     = q4p_ld_u2(b);
        r.b.x               = hdr.x;
        r.b.y               = hdr.y;
    } else if constexpr (TYPE == q4::T_Q4_K) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 144;
        const int       jb = (k0 >> 5) & 7;
        r.a                = q4p_ld_u4(b + 16 + 32 * (jb >> 1) + 16 * hf);
        r.b                = q4p_ld_u4(b);
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 176;
        const int       jb = (k0 >> 5) & 7;
        r.a                = q4p_ld_u4(b + 48 + 32 * (jb >> 1) + 16 * hf);
        r.b                = q4p_ld_u4(b + 16 + 16 * hf);
        r.c                = q4p_ld_u4(b);
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const uint8_t * b   = wrow + (uint64_t) (k0 >> 8) * 210;
        const int       i0  = (k0 & 255) + 16 * hf;
        const int       h   = i0 >> 7;
        const int       qq  = (i0 >> 5) & 3;
        r.a                 = q4p_ld_u4(b + 64 * h + ((qq & 1) << 5) + 16 * hf);
        r.b                 = q4p_ld_u4(b + 128 + 32 * h + 16 * hf);
        r.c.x               = (uint32_t) q4p_ld_u16_aligned2(b + 208);
        r.c.y               = (uint32_t) (uint8_t) b[192 + (i0 >> 4)];
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const uint8_t * b = wrow + (uint64_t) (k0 >> 5) * 34;
        r.a               = q4p_ld_u4(b + 2 + 16 * hf);
        r.b.x             = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_Q4_0) {
        const uint8_t * b    = wrow + (uint64_t) (k0 >> 5) * 18;
        const uintptr_t addr = (uintptr_t) b;
        if ((addr & 3u) == 0u) {
            const uint32_t * p = reinterpret_cast<const uint32_t *>(b);
            const uint32_t   u0 = p[0];
            const uint32_t   u1 = p[1];
            const uint32_t   u2 = p[2];
            const uint32_t   u3 = p[3];
            const uint32_t   u4 = p[4];
            r.b.x               = u0 & 0xffffu;
            r.a.x               = (u0 >> 16) | (u1 << 16);
            r.a.y               = (u1 >> 16) | (u2 << 16);
            r.a.z               = (u2 >> 16) | (u3 << 16);
            r.a.w               = (u3 >> 16) | (u4 << 16);
        } else if ((addr & 3u) == 2u) {
            r.b.x              = (uint32_t) *reinterpret_cast<const uint16_t *>(b);
            const uint32_t * p = reinterpret_cast<const uint32_t *>(b + 2);
            r.a                = make_uint4(p[0], p[1], p[2], p[3]);
        } else {
            r.b.x = (uint32_t) q4d_le16(b);
            r.a   = q4p_ld_u4(b + 2);
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 110;
        const int       ib = (k0 >> 5) & 7;
        const int       p  = ib >> 1;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.a.z              = (uint32_t) q4p_ld_u16_aligned2(b + 74 + 4 * ib + 2 * hf);
        r.a.w              = ((uint32_t) b[66 + ib]) | ((uint32_t) b[106 + p] << 8);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 98;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = q4p_ld_u32_unaligned(b + 66 + 4 * ib);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 82;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 4 * ib + 2 * hf);
        r.a.y              = (uint32_t) q4p_ld_u16_aligned2(b + 34 + 4 * ib + 2 * hf);
        r.a.z              = ((uint32_t) b[66 + ib]) | ((uint32_t) b[74 + ib] << 8);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 74;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.a.z              = (uint32_t) b[66 + ib];
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 66;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 8 * ib + 2 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4);
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 50;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 4 * ib + 2 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = (uint32_t) q4p_ld_u16_aligned2(b + 34 + 2 * ib);
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 56;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 4 * ib + 2 * hf);
        r.a.y              = (uint32_t) b[32 + 2 * ib + hf];
        r.a.z              = (uint32_t) q4p_ld_u16_aligned2(b + 48 + 2 * (ib >> 1));
        const uint2 s01    = q4p_ld_u2(b + 48);
        r.b.x              = s01.x;
        r.b.y              = s01.y;
    } else if constexpr (TYPE == q4::T_NVFP4) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 6) * 36;
        const int       sb = ((k0 >> 4) + hf) & 3;
        const uint2     qw = q4p_ld_u2(b + 4 + 8 * sb);
        r.a.x              = qw.x;
        r.a.y              = qw.y;
        r.b.x              = (uint32_t) b[sb];
    } else if constexpr (TYPE == q4::T_MXFP4) {
        const uint8_t * b = wrow + (uint64_t) (k0 >> 5) * 17;
        r.a               = q4p_ld_u4(b + 1);
        r.b.x             = (uint32_t) b[0];
    } else if constexpr (TYPE == q4::T_F16) {
        const uint8_t * p = wrow + (uint64_t) (k0 + 16 * hf) * 2;
        r.a               = q4p_ld_u4(p);
        r.b               = q4p_ld_u4(p + 16);
    }
}

template <uint32_t TYPE>
constexpr bool q4p_has_fast_prefetch =
    TYPE == q4::T_IQ4_XS || TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K || TYPE == q4::T_Q8_0 ||
    TYPE == q4::T_Q4_0 || TYPE == q4::T_IQ3_S || TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ2_XS ||
    TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_NVFP4 || TYPE == q4::T_MXFP4 ||
    TYPE == q4::T_F16;

Q4_DEV void q4p_unpack_e2m1_hmul2(uint32_t q, bool hi_nib, __half2 dh2, uint32_t & o0, uint32_t & o1) {
    const uint32_t qn  = hi_nib ? (q >> 4) : q;
    const uint32_t sel = (qn & 7u) | ((qn >> 4) & 0x70u) | ((qn >> 8) & 0x700u) | ((qn >> 12) & 0x7000u);
    const uint32_t sgn = (qn << 4) & 0x80808080u;
    const uint32_t hi4 = __byte_perm(0x42403c00u, 0x4a484644u, sel) | sgn;
    const uint32_t h01 = __byte_perm(0u, hi4, 0x5040u);
    const uint32_t h23 = __byte_perm(0u, hi4, 0x7060u);
    __half2        p0, p1;
    memcpy(&p0, &h01, 4);
    memcpy(&p1, &h23, 4);
    p0 = __hmul2(p0, dh2);
    p1 = __hmul2(p1, dh2);
    memcpy(&o0, &p0, 4);
    memcpy(&o1, &p1, 4);
}

// Decode prefetched raw registers (or direct fallback for rare types / unaligned tails) into smW.
template <uint32_t TYPE, bool SWIZZLE = true>
Q4_DEV void q4p_decode16_store(const uint8_t * wrow, bool w_ok, int k0, int n, int hf, float w_sc, const q4p_raw16 & r,
                               const void * smGrid, uint16_t * smW, int rl) {
    const int  k_base = hf * 16;
    const bool full16 = w_ok && (k0 + k_base + 16 <= n);

    if constexpr (q4p_has_fast_prefetch<TYPE>) {
        if (!full16 && TYPE != q4::T_F16) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = z;
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = z;
            return;
        }
    }

    if constexpr (TYPE == q4::T_Q4_0) {
        const float    d    = q4d_f16(r.b.x & 0xffffu) * w_sc;
        const int      sh   = hf << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = d * (float) ((int) ((qw >> sh) & 15u) - 8);
                const float    v1 = d * (float) ((int) ((qw >> (8 + sh)) & 15u) - 8);
                const float    v2 = d * (float) ((int) ((qw >> (16 + sh)) & 15u) - 8);
                const float    v3 = d * (float) ((int) ((qw >> (24 + sh)) & 15u) - 8);
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        const float *  lut = reinterpret_cast<const float *>(smGrid);
        const float    d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t shi = r.b.x >> 16;
        const int      ib  = (k0 >> 5) & 7;
        const uint32_t ls  = ((r.b.y >> (4 * ib)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        const float    dl  = (d * (float) ((int) ls - 32)) * w_sc;
        const int      sh  = hf << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = dl * lut[(qw >> sh) & 15u];
                const float    v1 = dl * lut[(qw >> (8 + sh)) & 15u];
                const float    v2 = dl * lut[(qw >> (16 + sh)) & 15u];
                const float    v3 = dl * lut[(qw >> (24 + sh)) & 15u];
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q4_K) {
        const int   jb   = (k0 >> 5) & 7;
        const float d    = q4d_f16(r.b.x & 0xffffu);
        const float dmin = q4d_f16(r.b.x >> 16);
        uint32_t    sc, mn;
        if (jb < 4) {
            sc = (r.b.y >> (8 * jb)) & 63u;
            mn = (r.b.z >> (8 * jb)) & 63u;
        } else {
            const int j4 = jb - 4;
            sc = ((r.b.w >> (8 * j4)) & 15u) | (((r.b.y >> (8 * j4 + 6)) & 3u) << 4);
            mn = (((r.b.w >> (8 * j4)) >> 4) & 15u) | (((r.b.z >> (8 * j4 + 6)) & 3u) << 4);
        }
        const float    dl   = (d * (float) (int) sc) * w_sc;
        const float    ml   = (dmin * (float) (int) mn) * w_sc;
        const int      sh   = (jb & 1) << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = dl * (float) ((qw >> sh) & 15u) - ml;
                const float    v1 = dl * (float) ((qw >> (8 + sh)) & 15u) - ml;
                const float    v2 = dl * (float) ((qw >> (16 + sh)) & 15u) - ml;
                const float    v3 = dl * (float) ((qw >> (24 + sh)) & 15u) - ml;
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const int   jb   = (k0 >> 5) & 7;
        const float d    = q4d_f16(r.c.x & 0xffffu);
        const float dmin = q4d_f16(r.c.x >> 16);
        uint32_t    sc, mn;
        if (jb < 4) {
            sc = (r.c.y >> (8 * jb)) & 63u;
            mn = (r.c.z >> (8 * jb)) & 63u;
        } else {
            const int j4 = jb - 4;
            sc = ((r.c.w >> (8 * j4)) & 15u) | (((r.c.y >> (8 * j4 + 6)) & 3u) << 4);
            mn = (((r.c.w >> (8 * j4)) >> 4) & 15u) | (((r.c.z >> (8 * j4 + 6)) & 3u) << 4);
        }
        const float    dl   = (d * (float) (int) sc) * w_sc;
        const float    ml   = (dmin * (float) (int) mn) * w_sc;
        const int      sh   = (jb & 1) << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        const uint32_t h[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const uint32_t hw = h[2 * g + i];
                const uint32_t q0 = ((qw >> sh) & 15u) + (((hw >> jb) & 1u) << 4);
                const uint32_t q1 = ((qw >> (8 + sh)) & 15u) + (((hw >> (8 + jb)) & 1u) << 4);
                const uint32_t q2 = ((qw >> (16 + sh)) & 15u) + (((hw >> (16 + jb)) & 1u) << 4);
                const uint32_t q3 = ((qw >> (24 + sh)) & 15u) + (((hw >> (24 + jb)) & 1u) << 4);
                p[2 * i + 0]      = q4p_pack_h2(dl * (float) q0 - ml, dl * (float) q1 - ml);
                p[2 * i + 1]      = q4p_pack_h2(dl * (float) q2 - ml, dl * (float) q3 - ml);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const float    d    = q4d_f16(r.c.x & 0xffffu);
        const float    ds   = (d * (float) (int) (int8_t) (uint8_t) r.c.y) * w_sc;
        const int      i0   = (k0 & 255) + 16 * hf;
        const int      qq   = (i0 >> 5) & 3;
        const int      lsh  = (qq >> 1) << 2;
        const int      hsh  = 2 * qq;
        const uint32_t wl[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        const uint32_t wh[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t ql = wl[2 * g + i];
                const uint32_t qh = wh[2 * g + i];
                const int      q0 = (int) (((ql >> lsh) & 15u) | (((qh >> hsh) & 3u) << 4)) - 32;
                const int      q1 = (int) (((ql >> (8 + lsh)) & 15u) | (((qh >> (8 + hsh)) & 3u) << 4)) - 32;
                const int      q2 = (int) (((ql >> (16 + lsh)) & 15u) | (((qh >> (16 + hsh)) & 3u) << 4)) - 32;
                const int      q3 = (int) (((ql >> (24 + lsh)) & 15u) | (((qh >> (24 + hsh)) & 3u) << 4)) - 32;
                p[2 * i + 0]      = q4p_pack_h2(ds * (float) q0, ds * (float) q1);
                p[2 * i + 1]      = q4p_pack_h2(ds * (float) q2, ds * (float) q3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const float    d    = q4d_f16(r.b.x & 0xffffu) * w_sc;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = (float) (int) (int8_t) (qw & 0xffu) * d;
                const float    v1 = (float) (int) (int8_t) ((qw >> 8) & 0xffu) * d;
                const float    v2 = (float) (int) (int8_t) ((qw >> 16) & 0xffu) * d;
                const float    v3 = (float) (int) (int8_t) ((qw >> 24) & 0xffu) * d;
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q4_0) {
        // Fast vectorized Q4_0 decode from prefetched r.b.x (fp16 d) & r.a (16 nibble bytes).
        // Low nibbles = elements 0..15 (hf == 0), high nibbles = elements 16..31 (hf == 1).
        const float    d    = q4d_f16(r.b.x & 0xffffu) * w_sc;
        const int      sh   = hf << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = (float) ((int) ((qw >> sh) & 15u) - 8) * d;
                const float    v1 = (float) ((int) ((qw >> (8 + sh)) & 15u) - 8) * d;
                const float    v2 = (float) ((int) ((qw >> (16 + sh)) & 15u) - 8) * d;
                const float    v3 = (float) ((int) ((qw >> (24 + sh)) & 15u) - 8) * d;
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const uint32_t * smG = reinterpret_cast<const uint32_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const int        ib  = (k0 >> 5) & 7;
        const int        t   = ib & 1;
        const uint32_t   hb  = r.a.w & 0xffu;
        const uint32_t   sc  = ((r.a.w >> 8) >> (4 * t)) & 15u;
        const float      db  = (d * (float) (int) (1u + 2u * sc)) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t qw   = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint32_t idx0 = (qw & 0xffu) | (((hb >> (2 * l)) & 1u) << 8);
            const uint32_t idx1 = ((qw >> 8) & 0xffu) | (((hb >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sgn  = (r.a.z >> (8 * kk)) & 0xffu;
            const uint32_t g0   = smG[idx0];
            const uint32_t g1   = smG[idx1];
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 1)) & 1u) << 31));
                const float v0 = s0 * (float) ((g0 >> (8 * (2 * m + 0))) & 0xffu);
                const float v1 = s1 * (float) ((g0 >> (8 * (2 * m + 1))) & 0xffu);
                p[m]           = q4p_pack_h2(v0, v1);
            }
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (4 + 2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (4 + 2 * m + 1)) & 1u) << 31));
                const float v0 = s0 * (float) ((g1 >> (8 * (2 * m + 0))) & 0xffu);
                const float v1 = s1 * (float) ((g1 >> (8 * (2 * m + 1))) & 0xffu);
                p[2 + m]       = q4p_pack_h2(v0, v1);
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const uint32_t * smG = reinterpret_cast<const uint32_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   aux = r.b.y;
        const float      db  = (d * (0.5f + (float) (aux >> 28)) * 0.5f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l     = 2 * hf + kk;
            const uint32_t qw    = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint32_t signs = q4p_iq2xs_sign((aux >> (7 * l)) & 127u);
            const uint32_t g0    = smG[qw & 0xffu];
            const uint32_t g1    = smG[(qw >> 8) & 0xffu];
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) ((g0 >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) ((g0 >> (8 * (2 * m + 1))) & 0xffu));
            }
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (4 + 2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (4 + 2 * m + 1)) & 1u) << 31));
                p[2 + m]       = q4p_pack_h2(s0 * (float) ((g1 >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) ((g1 >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   qh  = r.a.z & 0xffu;
        const uint32_t   sc  = ((r.a.z >> 8) >> (4 * hf)) & 15u;
        const float      db  = (d * (0.5f + (float) sc) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t idx  = ((r.a.x >> (8 * kk)) & 0xffu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = smG[idx];
            const uint32_t sgn  = (r.a.y >> (8 * kk)) & 0xffu;
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   sc  = (r.a.z >> (4 * hf)) & 15u;
        const float      db  = (d * (0.5f + (float) sc) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t q     = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint64_t grid  = smG[q & 511u];
            const uint32_t signs = q4p_iq2xs_sign(q >> 9);
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   aux = r.b.y;
        const float      db  = (d * (0.5f + (float) (aux >> 28)) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l     = 2 * hf + kk;
            const uint64_t grid  = smG[(r.a.x >> (8 * kk)) & 0xffu];
            const uint32_t signs = q4p_iq2xs_sign((aux >> (7 * l)) & 127u);
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const float    d     = q4d_f16(r.b.x & 0xffffu);
        const uint32_t h     = r.b.y;
        const float    dl    = (d * (float) (int) (2u * ((h >> 12) & 7u) + 1u)) * w_sc;
        const float    delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const uint16_t lut[3] = {
            q4_f32_to_f16(dl * (-1.0f + delta)),
            q4_f32_to_f16(dl * delta),
            q4_f32_to_f16(dl * (1.0f + delta)),
        };
        uint4 u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t idx  = ((r.a.x >> (8 * kk)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = mq::packed.ternaryPairs[idx];
            u[kk].x = (uint32_t) lut[grid & 3u] | ((uint32_t) lut[(grid >> 8) & 3u] << 16);
            u[kk].y = (uint32_t) lut[(grid >> 16) & 3u] | ((uint32_t) lut[(grid >> 24) & 3u] << 16);
            u[kk].z = (uint32_t) lut[(grid >> 4) & 3u] | ((uint32_t) lut[(grid >> 12) & 3u] << 16);
            u[kk].w = (uint32_t) lut[(grid >> 20) & 3u] | ((uint32_t) lut[(grid >> 28) & 3u] << 16);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint32_t s0    = r.b.x & 0xffffu;
        const uint32_t s1    = r.b.x >> 16;
        const uint32_t s2    = r.b.y & 0xffffu;
        const uint32_t s3    = r.b.y >> 16;
        const float    d     = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const int      ib    = (k0 >> 5) & 7;
        const int      sh    = 6 * (ib & 1) + 3 * hf;
        const float    dl    = (d * (float) (int) (2u * ((r.a.z >> sh) & 7u) + 1u)) * w_sc;
        const uint32_t hq    = r.a.y;
        uint4          u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t idx   = ((r.a.x >> (8 * kk)) & 0xffu) | (((kk & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
            const float    delta = (hq & ((kk & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -mq::ternaryShift : mq::ternaryShift;
            const uint16_t lut[3] = {
                q4_f32_to_f16(dl * (-1.0f + delta)),
                q4_f32_to_f16(dl * delta),
                q4_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t grid = mq::packed.ternaryPairs[idx];
            u[kk].x = (uint32_t) lut[grid & 3u] | ((uint32_t) lut[(grid >> 8) & 3u] << 16);
            u[kk].y = (uint32_t) lut[(grid >> 16) & 3u] | ((uint32_t) lut[(grid >> 24) & 3u] << 16);
            u[kk].z = (uint32_t) lut[(grid >> 4) & 3u] | ((uint32_t) lut[(grid >> 12) & 3u] << 16);
            u[kk].w = (uint32_t) lut[(grid >> 20) & 3u] | ((uint32_t) lut[(grid >> 28) & 3u] << 16);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_NVFP4) {
        const float   d   = q4d_ue4m3_half(r.b.x) * w_sc;
        const __half2 dh2 = __float2half2_rn(d);
        uint32_t      lo[4], hi[4];
        q4p_unpack_e2m1_hmul2(r.a.x, false, dh2, lo[0], lo[1]);
        q4p_unpack_e2m1_hmul2(r.a.y, false, dh2, lo[2], lo[3]);
        q4p_unpack_e2m1_hmul2(r.a.x, true, dh2, hi[0], hi[1]);
        q4p_unpack_e2m1_hmul2(r.a.y, true, dh2, hi[2], hi[3]);
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        return;
    } else if constexpr (TYPE == q4::T_MXFP4) {
        const float    d    = q4d_e8m0_half(r.b.x) * w_sc;
        const bool     hi   = (hf != 0);
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        if (d >= 6.103515625e-5f) {
            const __half2 dh2 = __float2half2_rn(d);
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                uint32_t p[4];
                Q4_UNROLL
                for (int i = 0; i < 2; ++i) {
                    q4p_unpack_e2m1_hmul2(w[2 * g + i], hi, dh2, p[2 * i + 0], p[2 * i + 1]);
                }
                u[g] = make_uint4(p[0], p[1], p[2], p[3]);
            }
        } else {
            const int sh = hi ? 4 : 0;
            Q4_UNROLL
            for (int g = 0; g < 2; ++g) {
                uint32_t p[4];
                Q4_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint32_t qw = w[2 * g + i];
                    const float    v0 = (float) mq::fp4.twiceE2M1[(qw >> sh) & 15u] * d;
                    const float    v1 = (float) mq::fp4.twiceE2M1[(qw >> (8 + sh)) & 15u] * d;
                    const float    v2 = (float) mq::fp4.twiceE2M1[(qw >> (16 + sh)) & 15u] * d;
                    const float    v3 = (float) mq::fp4.twiceE2M1[(qw >> (24 + sh)) & 15u] * d;
                    p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                    p[2 * i + 1]      = q4p_pack_h2(v2, v3);
                }
                u[g] = make_uint4(p[0], p[1], p[2], p[3]);
            }
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_F16) {
        if (full16) {
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = r.a;
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = r.b;
            return;
        }
    }

    // Generic fallback for remaining types or partial last K block (n_in not a multiple of 32).
    uint16_t tmp[16];
    const int k_start = k0 + k_base;
    if (w_ok && k_start < n) {
        const int k1 = (k_start + 16 < n) ? (k_start + 16) : n;
        q4k_row_to_f16<TYPE>(wrow, k_start, k1, w_sc, tmp);
        for (int j = k1 - k_start; j < 16; ++j) {
            tmp[j] = 0;
        }
    } else {
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            tmp[j] = 0;
        }
    }
    *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = *reinterpret_cast<const uint4 *>(tmp);
    *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = *reinterpret_cast<const uint4 *>(tmp + 8);
}

#if __CUDA_ARCH__ >= 800
template <int NT, int BM, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_ampere(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    static_assert(NT == 256 || NT == 128, "q4k_pf_tc_ampere: NT is 128 or 256");
    static_assert(BM == 128 || BM == 64, "q4k_pf_tc_ampere: BM is 64 or 128");
    constexpr int BN     = Q4_PFTC_A_BN;
    constexpr int BK     = Q4_PFTC_A_BK;
    constexpr int STAGES = Q4_PFTC_A_STAGES;
    constexpr int WR     = NT / 32;  // 8 warps for NT=256 (16 rows/warp), 4 warps for NT=128 (16 rows/warp)
    static_assert(BM == WR * 16, "q4k_pf_tc_ampere: each warp handles 16 weight rows (MR=2)");

    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.mm.T || ncol <= 0 || ncol > BN ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) {
        return;
    }

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }

    unsigned char * p        = lds;
    uint16_t *      smX      = q4_lds_take<uint16_t>(p, (size_t) STAGES * BN * BK);
    uint16_t *      smW      = q4_lds_take<uint16_t>(p, (size_t) STAGES * BM * BK);
    float *         inv_wr   = q4_lds_take<float>(p, BM);
    float *         inv_cs_c = q4_lds_take<float>(p, BN);
    int32_t *       slot_c   = q4_lds_take<int32_t>(p, BN);
    void *          smGrid   = nullptr;
    if constexpr (TYPE == q4::T_IQ4_XS) {
        float * sg = q4_lds_take<float>(p, 16);
        smGrid     = sg;
        if (tid < 16) {
            sg[tid] = (float) mq::grids.curveLevels[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = mq::grids.threeRows256[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = mq::grids.threeRows512[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = mq::grids.twoRows256[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = mq::grids.twoRows512[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 1024);
        smGrid        = sg;
        for (int i = tid; i < 1024; i += NT) {
            sg[i] = mq::grids.twoRows1024[i];
        }
    }

    if (tid < BN) {
        const int     t        = col0 + tid;
        const int32_t raw_sl   = (tid < ncol && t >= 0 && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t slot_lim = (a.mm.max_slots > 0) ? a.mm.max_slots : a.mm.T;
        const int32_t sl       = (raw_sl >= 0 && raw_sl < slot_lim) ? raw_sl : -1;
        const int32_t raw_xr   = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
        const int32_t xsl      = (raw_xr >= 0 && (a.max_x_rows <= 0 || raw_xr < a.max_x_rows)) ? raw_xr : -1;
        slot_c[tid]            = (xsl >= 0) ? sl : -1;
        inv_cs_c[tid]          = (xsl >= 0) ? a.inv_cs[xsl] : 1.0f;
    }

    // Per-row power-of-two scale via block-header fast bound (2 threads per row, warp shuffle combine).
    const int       rl_w = tid >> 1;
    const int       hf_w = tid & 1;
    const bool      w_ok = (row0 + rl_w < a.mm.w.n_out);
    const uint8_t * wrow = w_ok ? (base + (uint64_t) (row0 + rl_w) * a.mm.w.row_bytes) : base;

    float m_w = 0.0f;
    if constexpr (TYPE != q4::T_F16 && TYPE != q4::T_F8_E4M3 && TYPE != q4::T_NVFP4 && TYPE != q4::T_Q4_0) {
        if (w_ok) {
            m_w = q4k_pftc_fast_bound_half<TYPE>(wrow, n, hf_w);
        }
    }
    const float m_other = q4_shfl_xor(it, m_w, 1);
    const int   expo_w  = (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4 || TYPE == q4::T_Q4_0)
                              ? 0
                              : q4k_f16_expo(q4_max(m_w, m_other));
    const float w_sc    = (expo_w != 0) ? q4k_pow2(-expo_w) : 1.0f;
    if (hf_w == 0) {
        inv_wr[rl_w] = (expo_w != 0) ? q4k_pow2(expo_w) : 1.0f;
    }

    q4_sync(it);

    // Cache X cp.async coordinates in registers (for NT=256: 1 cp.async/thread; for NT=128: 2 cp.async/thread).
    constexpr int XV_PER_T = (BN * BK / 8) / NT;
    int32_t       sl_x[XV_PER_T];
    int           cx_x[XV_PER_T];
    int           kx_x[XV_PER_T];
    Q4_UNROLL
    for (int v = 0; v < XV_PER_T; ++v) {
        const int     idx = tid + v * NT;
        cx_x[v]           = idx >> 2;
        kx_x[v]           = (idx & 3) * 8;
        const int32_t sl  = slot_c[cx_x[v]];
        sl_x[v]           = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
    }

    const int n_act_col = (ncol + 15) & ~15;
    auto stage_x = [&](int stage, int k) {
        uint16_t * dst_base = smX + (size_t) stage * (BN * BK);
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            if (cx_x[v] < n_act_col) {
                const bool       ok  = (sl_x[v] >= 0) && (k + kx_x[v] < ldk);
                const uint16_t * src = ok ? (a.x16 + (int64_t) sl_x[v] * ldk + k + kx_x[v]) : a.x16;
                const unsigned   dst = (unsigned) __cvta_generic_to_shared(dst_base + q4k_pftc_swizzle32(cx_x[v], kx_x[v]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             ::"r"(dst), "l"(src), "r"(ok ? 16 : 0)
                             : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Accumulator registers: scalarized across MT = 0..3 and MR = 0..1 to guarantee zero spills.
    float c00[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c10[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c11[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c20[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c21[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c30[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c31[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    // Prologue: Stage 0
    q4p_raw16 raw{};
    if (n > 0) {
        stage_x(0, 0);
        if constexpr (q4p_has_fast_prefetch<TYPE>) {
            if (w_ok && 16 * hf_w + 16 <= n) {
                q4p_prefetch16<TYPE>(wrow, 0, hf_w, raw);
            }
        }
        q4p_decode16_store<TYPE>(wrow, w_ok, 0, n, hf_w, w_sc, raw, smGrid, smW, rl_w);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
    }

    const int rr_w = wrp * 16;

    // Main double-buffered loop
    for (int k0 = 0, step = 0; k0 < n; k0 += BK, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int kn  = k0 + BK;

        if (kn < n) {
            stage_x(nxt, kn);
            if constexpr (q4p_has_fast_prefetch<TYPE>) {
                if (w_ok && kn + 16 * hf_w + 16 <= n) {
                    q4p_prefetch16<TYPE>(wrow, kn, hf_w, raw);
                }
            }
        }

        const uint16_t * sx = smX + (size_t) cur * (BN * BK);
        const uint16_t * sw = smW + (size_t) cur * (BM * BK);

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const int kb = ks + (((lane >> 3) & 1) * 8);
            const int ka = ks + ((lane >> 4) * 8);
            const q4p_frag_b b0 = q4p_load_b(sw + q4k_pftc_swizzle32(rr_w + 0 + (lane & 7), kb));
            const q4p_frag_b b1 = q4p_load_b(sw + q4k_pftc_swizzle32(rr_w + 8 + (lane & 7), kb));

            {
                const q4p_frag_a a0 = q4p_load_a(sx + q4k_pftc_swizzle32(0 + (lane & 15), ka));
                q4p_mma(a0, b0, c00);
                q4p_mma(a0, b1, c01);
            }
            if (ncol > 16) {
                const q4p_frag_a a1 = q4p_load_a(sx + q4k_pftc_swizzle32(16 + (lane & 15), ka));
                q4p_mma(a1, b0, c10);
                q4p_mma(a1, b1, c11);
            }
            if (ncol > 32) {
                const q4p_frag_a a2 = q4p_load_a(sx + q4k_pftc_swizzle32(32 + (lane & 15), ka));
                q4p_mma(a2, b0, c20);
                q4p_mma(a2, b1, c21);
            }
            if (ncol > 48) {
                const q4p_frag_a a3 = q4p_load_a(sx + q4k_pftc_swizzle32(48 + (lane & 15), ka));
                q4p_mma(a3, b0, c30);
                q4p_mma(a3, b1, c31);
            }
        }

        if (kn < n) {
            q4p_decode16_store<TYPE>(wrow, w_ok, kn, n, hf_w, w_sc, raw, smGrid, smW + (size_t) nxt * (BM * BK), rl_w);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);
        }
    }

    // Direct register-to-global epilogue (no SMEM bounce, no extra barriers).
    const bool  is_f8    = (a.is_f8 != 0);
    const bool  fsw      = (a.fuse_swiglu == 1);
    const bool  fsq      = (a.fuse_swiglu == 2);
    const bool  use_atom = (a.down_wts != nullptr && a.down_k0 > 0);
    const float w_sc_epi = (a.mm.epi == q4_epi_scale) ? a.mm.alpha : (is_f8 ? a.mm.w.scale : 1.0f);
    const bool  fast_st  = (a.mm.epi == q4_epi_none) && !is_f8 && !fsw && !fsq && !use_atom;
    const bool  can_f2   = fast_st && (((uintptr_t) a.mm.y & 7u) == 0u) && ((a.mm.ldy & 1) == 0);

    const int rl0 = rr_w + 0 + (lane & 3) * 2;
    const int rl1 = rr_w + 8 + (lane & 3) * 2;
    const int rg0 = row0 + rl0;
    const int rg1 = row0 + rl1;

    const float iw00 = inv_wr[rl0 + 0];
    const float iw01 = inv_wr[rl0 + 1];
    const float iw10 = inv_wr[rl1 + 0];
    const float iw11 = inv_wr[rl1 + 1];

    const int tc_a = lane >> 2;
    const int tc_b = 8 + (lane >> 2);

    auto emit_pair = [&](int sl, int col_g, int rg, float x0, float x1) {
        if (fsw) {
            float * const dst = a.mm.y + (int64_t) sl * a.mm.ldy + rg;
            float g0 = dst[0];
            float u0 = x0 * w_sc_epi;
            if (a.clamp_limit > 0.0f) {
                g0 = fminf(g0, a.clamp_limit);
                u0 = fminf(fmaxf(u0, -a.clamp_limit), a.clamp_limit);
            }
            dst[0] = q4x_silu(g0) * u0;
            if (rg + 1 < a.mm.w.n_out) {
                float g1 = dst[1];
                float u1 = x1 * w_sc_epi;
                if (a.clamp_limit > 0.0f) {
                    g1 = fminf(g1, a.clamp_limit);
                    u1 = fminf(fmaxf(u1, -a.clamp_limit), a.clamp_limit);
                }
                dst[1] = q4x_silu(g1) * u1;
            }
        } else if (fsq) {
            float * const dst = a.mm.y + (int64_t) sl * a.mm.ldy + rg;
            dst[0]            = q4k_pftc_sqrelu_clamp(x0 * w_sc_epi, a.clamp_limit);
            if (rg + 1 < a.mm.w.n_out) {
                dst[1] = q4k_pftc_sqrelu_clamp(x1 * w_sc_epi, a.clamp_limit);
            }
        } else if (use_atom) {
            const float   wt  = a.down_wts[sl] * w_sc_epi;
            const int     tok = sl / a.down_k0;
            float * const dst = a.mm.y + (int64_t) tok * a.mm.ldy + rg;
            atomicAdd(dst + 0, x0 * wt);
            if (rg + 1 < a.mm.w.n_out) {
                atomicAdd(dst + 1, x1 * wt);
            }
        } else if (can_f2 && rg + 1 < a.mm.w.n_out) {
            *reinterpret_cast<float2 *>(a.mm.y + (int64_t) sl * a.mm.ldy + rg) = make_float2(x0, x1);
        } else {
            q4k_tc_store(a.mm, rg, col_g, x0, is_f8);
            if (rg + 1 < a.mm.w.n_out) {
                q4k_tc_store(a.mm, rg + 1, col_g, x1, is_f8);
            }
        }
    };

    auto store_tile = [&](int t_off, const float (&d0)[4], const float (&d1)[4]) {
        const int ca  = t_off + tc_a;
        const int cb  = t_off + tc_b;
        const int sla = (ca < ncol) ? slot_c[ca] : -1;
        const int slb = (cb < ncol) ? slot_c[cb] : -1;
        if (sla >= 0) {
            const float ic = inv_cs_c[ca];
            if (rg0 < a.mm.w.n_out) emit_pair(sla, col0 + ca, rg0, d0[0] * iw00 * ic, d0[1] * iw01 * ic);
            if (rg1 < a.mm.w.n_out) emit_pair(sla, col0 + ca, rg1, d1[0] * iw10 * ic, d1[1] * iw11 * ic);
        }
        if (slb >= 0) {
            const float ic = inv_cs_c[cb];
            if (rg0 < a.mm.w.n_out) emit_pair(slb, col0 + cb, rg0, d0[2] * iw00 * ic, d0[3] * iw01 * ic);
            if (rg1 < a.mm.w.n_out) emit_pair(slb, col0 + cb, rg1, d1[2] * iw10 * ic, d1[3] * iw11 * ic);
        }
    };

    store_tile(0, c00, c01);
    if (ncol > 16) {
        store_tile(16, c10, c11);
    }
    if (ncol > 32) {
        store_tile(32, c20, c21);
    }
    if (ncol > 48) {
        store_tile(48, c30, c31);
    }
}
#endif  // __CUDA_ARCH__ >= 800

#if __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
// Volta/Turing (sm_70 / sm_75) grouped MoE Tensor Core kernel:
//   - All WR = NT/32 warps split BM weight rows (16 rows/warp, M_FRAGS = 1) and iterate only active token tiles
//     n_mt = ceil(ncol / 16) <= 4, eliminating warp idleness on partial tiles.
//   - Double-buffered BK = 32 pipeline (1 barrier/step) overlapping x16 loads and q4p_prefetch16 raw weight fetches
//     with WMMA, using SMEM-cached lattice grids and vectorized half2 decoding (q4p_decode16_store<TYPE, false>).
//   - Disjoint per-warp per-tile epilogue buffer (4 x 256 floats/warp) -> zero barriers inside the epilogue.
template <int NT, int BM, int BN, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_volta_bn(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    static_assert(NT == 256 || NT == 128, "q4k_pf_tc_volta_bn: NT is 128 or 256");
    static_assert(BM == 128 || BM == 64, "q4k_pf_tc_volta_bn: BM is 64 or 128");
    static_assert(BN == 16 || BN == 32 || BN == 64, "q4k_pf_tc_volta_bn: BN is 16, 32, or 64");
    namespace wm            = nvcuda::wmma;
    constexpr int    NMT    = BN / 16;
    constexpr int    BK     = Q4_PFTC_A_BK;
    constexpr int    STR    = Q4_PFTC_V_STR;
    constexpr int    STAGES = Q4_PFTC_A_STAGES;
    constexpr int    WR     = NT / 32;
    static_assert(BM == WR * 16, "q4k_pf_tc_volta_bn: each warp handles 16 weight rows");

    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.mm.T || ncol <= 0 || ncol > BN ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) {
        return;
    }
    if (a.min_ncol > 0 && ncol < a.min_ncol) {
        return;
    }
    if (a.max_ncol > 0 && ncol > a.max_ncol) {
        return;
    }

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }

    constexpr size_t pipe_b   = (size_t) STAGES * (size_t) (BM + BN) * (size_t) STR * sizeof(uint16_t);
    constexpr size_t epi_b    = (size_t) WR * (size_t) NMT * 256u * sizeof(float);
    constexpr size_t main_b   = pipe_b > epi_b ? pipe_b : epi_b;
    uint16_t *       smX      = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smW      = smX + (size_t) STAGES * BN * STR;
    unsigned char *  p        = lds + main_b;
    float *          inv_wr   = q4_lds_take<float>(p, BM);
    float *          inv_cs_c = q4_lds_take<float>(p, BN);
    int32_t *        slot_c   = q4_lds_take<int32_t>(p, BN);
    void *           smGrid   = nullptr;
    if constexpr (TYPE == q4::T_IQ4_XS) {
        float * sg = q4_lds_take<float>(p, 16);
        smGrid     = sg;
        if (tid < 16) {
            sg[tid] = (float) mq::grids.curveLevels[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = mq::grids.threeRows256[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = mq::grids.threeRows512[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = mq::grids.twoRows256[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = mq::grids.twoRows512[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 1024);
        smGrid        = sg;
        for (int i = tid; i < 1024; i += NT) {
            sg[i] = mq::grids.twoRows1024[i];
        }
    }

    if (tid < BN) {
        const int     t        = col0 + tid;
        const int32_t raw_sl   = (tid < ncol && t >= 0 && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t slot_lim = (a.mm.max_slots > 0) ? a.mm.max_slots : a.mm.T;
        const int32_t sl       = (raw_sl >= 0 && raw_sl < slot_lim) ? raw_sl : -1;
        const int32_t raw_xr   = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
        const int32_t xsl      = (raw_xr >= 0 && (a.max_x_rows <= 0 || raw_xr < a.max_x_rows)) ? raw_xr : -1;
        slot_c[tid]            = (xsl >= 0) ? sl : -1;
        inv_cs_c[tid]          = (xsl >= 0) ? a.inv_cs[xsl] : 1.0f;
    }

    const int       rl_w = tid >> 1;
    const int       hf_w = tid & 1;
    const bool      w_ok = (row0 + rl_w < a.mm.w.n_out);
    const uint8_t * wrow = w_ok ? (base + (uint64_t) (row0 + rl_w) * a.mm.w.row_bytes) : base;

    float m_w = 0.0f;
    if constexpr (TYPE != q4::T_F16 && TYPE != q4::T_F8_E4M3 && TYPE != q4::T_NVFP4 && TYPE != q4::T_Q4_0) {
        if (w_ok) {
            m_w = q4k_pftc_fast_bound_half<TYPE>(wrow, n, hf_w);
        }
    }
    const float m_other = q4_shfl_xor(it, m_w, 1);
    const int   expo_w  = (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4 || TYPE == q4::T_Q4_0)
                              ? 0
                              : q4k_f16_expo(q4_max(m_w, m_other));
    const float w_sc    = (expo_w != 0) ? q4k_pow2(-expo_w) : 1.0f;
    if (hf_w == 0) {
        inv_wr[rl_w] = (expo_w != 0) ? q4k_pow2(expo_w) : 1.0f;
    }
    q4_sync(it);

    constexpr int XV_TOT   = BN * BK / 8;
    constexpr int XV_PER_T = (XV_TOT + NT - 1) / NT;
    int32_t       sl_x[XV_PER_T];
    int           cx_x[XV_PER_T];
    int           kx_x[XV_PER_T];
    Q4_UNROLL
    for (int v = 0; v < XV_PER_T; ++v) {
        const int idx = tid + v * NT;
        if (idx < XV_TOT) {
            cx_x[v]          = idx >> 2;
            kx_x[v]          = (idx & 3) * 8;
            const int32_t sl = slot_c[cx_x[v]];
            sl_x[v]          = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
        } else {
            cx_x[v] = -1;
            kx_x[v] = 0;
            sl_x[v] = -1;
        }
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       xb[XV_PER_T];
    q4p_raw16   raw{};

    auto prefetch_x = [&](int k0) {
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            if (cx_x[v] >= 0) {
                const bool ok = (sl_x[v] >= 0) && (k0 + kx_x[v] < ldk);
                xb[v]         = ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl_x[v] * ldk + k0 + kx_x[v]) : zero4;
            }
        }
    };
    auto store_x = [&](int stage) {
        uint16_t * dst = smX + (size_t) stage * (BN * STR);
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            if (cx_x[v] >= 0) {
                *reinterpret_cast<uint4 *>(dst + (size_t) cx_x[v] * STR + kx_x[v]) = xb[v];
            }
        }
    };

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[NMT];
    Q4_UNROLL
    for (int ni = 0; ni < NMT; ++ni) {
        wm::fill_fragment(acc[ni], 0.0f);
    }

    if (n > 0) {
        prefetch_x(0);
        if constexpr (q4p_has_fast_prefetch<TYPE>) {
            if (w_ok && 16 * hf_w + 16 <= n) {
                q4p_prefetch16<TYPE>(wrow, 0, hf_w, raw);
            }
        }
        store_x(0);
        q4p_decode16_store<TYPE, false>(wrow, w_ok, 0, n, hf_w, w_sc, raw, smGrid, smW, rl_w);
        q4_sync(it);
    }

    const int n_mt   = (ncol + 15) >> 4;
    const int r_warp = wrp * 16;
    int       buf    = 0;

    for (int k0 = 0; k0 < n; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < n) {
            prefetch_x(kn);
            if constexpr (q4p_has_fast_prefetch<TYPE>) {
                if (w_ok && kn + 16 * hf_w + 16 <= n) {
                    q4p_prefetch16<TYPE>(wrow, kn, hf_w, raw);
                }
            }
        }

        const uint16_t * curW = smW + (size_t) buf * (BM * STR);
        const uint16_t * curX = smX + (size_t) buf * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(curW + (size_t) r_warp * STR + ks), STR);
            Q4_UNROLL
            for (int ni = 0; ni < NMT; ++ni) {
                if (NMT == 1 || ni < n_mt) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                    wm::load_matrix_sync(bf, reinterpret_cast<const __half *>(curX + (size_t) (ni * 16) * STR + ks),
                                         STR);
                    wm::mma_sync(acc[ni], af, bf, acc[ni]);
                }
            }
        }

        if (kn < n) {
            const int nxt = buf ^ 1;
            store_x(nxt);
            q4p_decode16_store<TYPE, false>(wrow, w_ok, kn, n, hf_w, w_sc, raw, smGrid,
                                            smW + (size_t) nxt * (BM * STR), rl_w);
            q4_sync(it);
            buf = nxt;
        }
    }

    q4_sync(it);
    float *     wbuf     = reinterpret_cast<float *>(lds) + (size_t) wrp * (size_t) (NMT * 256);
    const bool  is_f8    = a.is_f8 != 0;
    const bool  fsw      = (a.fuse_swiglu == 1);
    const bool  fsq      = (a.fuse_swiglu == 2);
    const float w_sc_epi = (a.mm.epi == q4_epi_scale) ? a.mm.alpha : (is_f8 ? a.mm.w.scale : 1.0f);
    Q4_UNROLL
    for (int ni = 0; ni < NMT; ++ni) {
        if (NMT == 1 || ni < n_mt) {
            wm::store_matrix_sync(wbuf + (size_t) ni * 256, acc[ni], 16, wm::mem_col_major);
        }
    }
    // J02: WMMA store has weak memory semantics and unspecified lane-to-element ownership;
    // fence the warp unconditionally before scalar epilogue readers consume wb[o].
    __syncwarp();
    Q4_UNROLL
    for (int ni = 0; ni < NMT; ++ni) {
        if (NMT == 1 || ni < n_mt) {
            const float * wb = wbuf + (size_t) ni * 256;
            const int     cb = ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = r_warp + (o & 15);
                const int c  = cb + (o >> 4);
                if (row0 + rl < a.mm.w.n_out && c < ncol && slot_c[c] >= 0) {
                    const float v = wb[o] * inv_wr[rl] * inv_cs_c[c];
                    if (fsw) {
                        float * const dst = a.mm.y + (int64_t) slot_c[c] * a.mm.ldy + (row0 + rl);
                        float g0 = *dst;
                        float u0 = v * w_sc_epi;
                        if (a.clamp_limit > 0.0f) {
                            g0 = fminf(g0, a.clamp_limit);
                            u0 = fminf(fmaxf(u0, -a.clamp_limit), a.clamp_limit);
                        }
                        *dst = q4x_silu(g0) * u0;
                    } else if (fsq) {
                        a.mm.y[(int64_t) slot_c[c] * a.mm.ldy + (row0 + rl)] =
                            q4k_pftc_sqrelu_clamp(v * w_sc_epi, a.clamp_limit);
                    } else {
                        q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                    }
                }
            }
        }
    }
}

template <int NT, int BM, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_volta(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    q4k_pf_tc_volta_bn<NT, BM, Q4_PFTC_A_BN, TYPE>(it, lds, a);
}
#endif  // __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800

#endif  // Q4_GPU_CUDA && __CUDA_ARCH__ >= 700

// ----------------------------------------------------------------------------------------------------------------
// Decode 32 weights of row starting at element k0 (multiple of 32) straight into dst[0..31] as F16 (sm_70 / AMD WMMA).
template <uint32_t TYPE>
Q4_DEV void q4k_pftc_decode32(const uint8_t * row, int k0, int n, float s, uint16_t * dst) {
    if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b     = row + (uint64_t) (k0 >> 8) * 50;
        const int       ib    = (k0 >> 5) & 7;
        const float     d     = q4d_f16(q4d_le16(b));
        const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
        const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * s;
        const float     delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const uint16_t  lut[3] = {
            q4_f32_to_f16(dl * (-1.0f + delta)),
            q4_f32_to_f16(dl * delta),
            q4_f32_to_f16(dl * (1.0f + delta)),
        };
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = mq::packed.ternaryPairs[idx];
            dst[8 * l + 0]      = lut[grid & 3u];
            dst[8 * l + 1]      = lut[(grid >> 8) & 3u];
            dst[8 * l + 2]      = lut[(grid >> 16) & 3u];
            dst[8 * l + 3]      = lut[(grid >> 24) & 3u];
            dst[8 * l + 4]      = lut[(grid >> 4) & 3u];
            dst[8 * l + 5]      = lut[(grid >> 12) & 3u];
            dst[8 * l + 6]      = lut[(grid >> 20) & 3u];
            dst[8 * l + 7]      = lut[(grid >> 28) & 3u];
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b   = row + (uint64_t) (k0 >> 8) * 66;
        const int       ib  = (k0 >> 5) & 7;
        const float     d   = q4d_f16(q4d_le16(b));
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = q4d_le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f * s;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = mq::grids.twoRows256[g[l]];
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                dst[8 * l + j] = q4_f32_to_f16(db * q4d_byte(grid, j) * q4d_sign(signs, j));
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b  = row + (uint64_t) (k0 >> 8) * 56;
        const int       ib = (k0 >> 5) & 7;
        const uint32_t  s0 = q4d_le16(b + 48);
        const uint32_t  s1 = q4d_le16(b + 50);
        const uint32_t  s2 = q4d_le16(b + 52);
        const uint32_t  s3 = q4d_le16(b + 54);
        const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const uint32_t  sw = q4d_le16(b + 48 + 2 * (ib >> 1));
        Q4_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int   sh = 6 * (ib & 1) + 3 * r;
            const float dl = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * s;
            Q4_UNROLL
            for (int kk = 0; kk < 2; ++kk) {
                const int      l     = 2 * r + kk;
                const uint32_t hq    = b[32 + 2 * ib + r];
                const uint32_t idx   = (uint32_t) b[4 * ib + l] | (((l & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
                const float    delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -mq::ternaryShift : mq::ternaryShift;
                const uint16_t lut[3] = {
                    q4_f32_to_f16(dl * (-1.0f + delta)),
                    q4_f32_to_f16(dl * delta),
                    q4_f32_to_f16(dl * (1.0f + delta)),
                };
                const uint32_t grid = mq::packed.ternaryPairs[idx];
                dst[8 * l + 0]      = lut[grid & 3u];
                dst[8 * l + 1]      = lut[(grid >> 8) & 3u];
                dst[8 * l + 2]      = lut[(grid >> 16) & 3u];
                dst[8 * l + 3]      = lut[(grid >> 24) & 3u];
                dst[8 * l + 4]      = lut[(grid >> 4) & 3u];
                dst[8 * l + 5]      = lut[(grid >> 12) & 3u];
                dst[8 * l + 6]      = lut[(grid >> 20) & 3u];
                dst[8 * l + 7]      = lut[(grid >> 28) & 3u];
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint8_t * b  = row + (uint64_t) (k0 >> 8) * 74;
        const int       ib = (k0 >> 5) & 7;
        const float     d  = q4d_f16(q4d_le16(b));
        Q4_UNROLL
        for (int r = 0; r < 2; ++r) {
            const uint32_t sc = ((uint32_t) b[66 + ib] >> (4 * r)) & 15u;
            const float    db = d * (0.5f + (float) sc) * 0.25f * s;
            Q4_UNROLL
            for (int kk = 0; kk < 2; ++kk) {
                const int      l     = 2 * r + kk;
                const uint32_t q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
                const uint64_t grid  = mq::grids.twoRows512[q & 511u];
                const uint32_t signs = mq::signs.evenMask[q >> 9];
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    dst[8 * l + j] = q4_f32_to_f16(db * q4d_byte(grid, j) * q4d_sign(signs, j));
                }
            }
        }
        return;
    } else {
        const int k1 = (k0 + 32 < n) ? (k0 + 32) : n;
        if (k0 < k1) {
            q4k_row_to_f16<TYPE>(row, k0, k1, s, dst);
        }
        for (int j = (k1 > k0 ? k1 - k0 : 0); j < 32; ++j) {
            dst[j] = 0;
        }
    }
}



template <int NT, int BM, int BN, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_wmma_rdna(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert((NT == 128 && BM == 64 && (BN == 16 || BN == 32)) ||
                      (NT == 256 && BM == 128 && (BN == 16 || BN == 32 || BN == 64)),
                  "q4k_pf_tc_wmma_rdna: unsupported (NT, BM, BN)");
    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.mm.T || ncol <= 0 || ncol > BN ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) {
        return;
    }
    if (a.min_ncol > 0 && ncol < a.min_ncol) {
        return;
    }
    if (a.max_ncol > 0 && ncol > a.max_ncol) {
        return;
    }

    constexpr bool   UNIT_SC  = q4k_pf_tc_amd_unit_scale<TYPE>();
    constexpr int    MT_MAX   = BN / 16;
    const int        tid      = it.tid();
    const int        wrp      = q4_warp_id(it);
    const int        lane     = (int) q4_lane(it);
    const int        row      = lane & 15;
    const int        hi       = lane >> 4;
    const int        row0     = it.bx() * BM;
    const int        n        = a.mm.w.n_in;
    const int        ldk      = a.ldk;
    const uint8_t *  base     = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }
    const int        x_div    = a.x_div > 1 ? a.x_div : 1;

    uint16_t *       sm       = reinterpret_cast<uint16_t *>(lds);
    constexpr size_t SM_B_OFF = (size_t) BM * Q4_PFTC_BK;
    constexpr size_t META_OFF = (size_t) (BM + BN) * Q4_PFTC_BK * sizeof(uint16_t);
    float *          wr       = UNIT_SC ? nullptr : reinterpret_cast<float *>(lds + META_OFF);
    float *          inv_wr   = UNIT_SC ? nullptr : (wr + BM);
    float *          inv_cs_c = reinterpret_cast<float *>(lds + META_OFF + (UNIT_SC ? 0u : (size_t) (2 * BM) * sizeof(float)));
    int32_t *        slot_c   = reinterpret_cast<int32_t *>(inv_cs_c + BN);
    unsigned char *  lut_lds  = lds + q4k_pf_tc_amd_base_lds<BM, BN, TYPE>();

    if constexpr (TYPE == q4::T_IQ2_XXS) {
        // L1-cached precomputed constexpr FP16 table for IQ2_XXS (0 B LDS).
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        uint64_t * g512 = reinterpret_cast<uint64_t *>(lut_lds);
        for (int i = tid; i < 512; i += NT) {
            g512[i] = mq::grids.twoRows512[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        uint64_t * g3l = reinterpret_cast<uint64_t *>(lut_lds);
        for (int i = tid; i < 256; i += NT) {
            g3l[i] = q4p_iq3xxs_h16_const.e[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        uint64_t * g512 = reinterpret_cast<uint64_t *>(lut_lds);
        for (int i = tid; i < 512; i += NT) {
            g512[i] = q4p_iq3s_h16_const.e[i];
        }
    } else if constexpr (TYPE == q4::T_IQ1_S && BN <= 32) {
        uint32_t * tp = reinterpret_cast<uint32_t *>(lut_lds);
        for (int i = tid; i < 2048; i += NT) {
            tp[i] = mq::packed.ternaryPairs[i];
        }
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        if (tid < 16) reinterpret_cast<int8_t *>(lut_lds)[tid] = mq::grids.curveLevels[tid];
    }

    if (tid < BN) {
        const int     t        = col0 + tid;
        const int32_t raw_sl   = (tid < ncol && t >= 0 && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t slot_lim = (a.mm.max_slots > 0) ? a.mm.max_slots : a.mm.T;
        const int32_t sl       = (raw_sl >= 0 && raw_sl < slot_lim) ? raw_sl : -1;
        const int32_t raw_xr   = (sl >= 0) ? (x_div > 1 ? (sl / x_div) : sl) : -1;
        const int32_t xr       = (raw_xr >= 0 && (a.max_x_rows <= 0 || raw_xr < a.max_x_rows)) ? raw_xr : -1;
        slot_c[tid]            = (xr >= 0) ? sl : -1;
        inv_cs_c[tid]          = (xr >= 0) ? a.inv_cs[xr] : 1.0f;
    }

    if constexpr (!UNIT_SC) {
        const int rl = tid >> 1;
        const int h  = tid & 1;
        const int r  = row0 + rl;
        float     m  = 0.0f;
        if (r < a.mm.w.n_out && base != nullptr) {
            m = q4k_pftc_fast_bound_half<TYPE>(base + (uint64_t) r * a.mm.w.row_bytes, n, h);
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (h == 0) {
            const int expo = q4k_f16_expo(q4_max(m, m_other));
            wr[rl]         = q4k_pow2(-expo);
            inv_wr[rl]     = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    const int  mt = (BN == 16) ? 1 : ((ncol + 15) >> 4);
    q4_wmma_f8 acc[MT_MAX];
    Q4_UNROLL
    for (int ni = 0; ni < MT_MAX; ++ni) {
        acc[ni] = q4_wmma_f8{};
    }

    const int       rl_load = tid >> 1;  // 0..BM-1
    const int       hf_load = tid & 1;   // 0..1 (32 values each -> 64 values per row)
    const bool      w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float     w_sc    = UNIT_SC ? 1.0f : wr[rl_load];
    const int       w_swz   = rl_load & 7;

    constexpr bool  TWO_B   = (BN == 64) || (NT == 128 && BN == 32);
    constexpr int   C_HALF  = BN / 2;
    const int       c_load  = tid >> 3;  // 0..15 (NT=128) or 0..31 (NT=256)
    const int       k_chk   = tid & 7;   // 0..7
    const int       k_vec   = k_chk * 8;
    const bool      b0_ok   = (c_load < BN);
    const int       b_swz0  = (k_chk ^ (c_load & 7)) * 8;
    const int       b_swz1  = (k_chk ^ ((c_load + C_HALF) & 7)) * 8;
    const int32_t   sl0     = b0_ok ? slot_c[c_load] : -1;
    const int32_t   sl1     = TWO_B ? slot_c[c_load + C_HALF] : -1;
    const int32_t   xr0     = (sl0 >= 0) ? (x_div > 1 ? (sl0 / x_div) : sl0) : -1;
    const int32_t   xr1     = (sl1 >= 0) ? (x_div > 1 ? (sl1 / x_div) : sl1) : -1;
    const q4_v4u    zero4   = {0u, 0u, 0u, 0u};

    const int  r_warp      = wrp * 16;
    const bool has_hi_cols = TWO_B && (ncol > C_HALF);

    q4_v4u xb0 = (b0_ok && xr0 >= 0 && k_vec < ldk)
                     ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + k_vec)
                     : zero4;
    q4_v4u xb1 = (TWO_B && has_hi_cols && xr1 >= 0 && k_vec < ldk)
                     ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + k_vec)
                     : zero4;

    auto store_w_swz1 = [&](int c_idx, const q4_v4u & v) {
        uint16_t * dst = sm + (size_t) rl_load * Q4_PFTC_BK;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) ((c_idx ^ w_swz) * 8)) = v;
    };
    auto store_w_swz = [&](int c_base, const q4_v4u & v0, const q4_v4u & v1, const q4_v4u & v2, const q4_v4u & v3) {
        store_w_swz1(c_base + 0, v0);
        store_w_swz1(c_base + 1, v1);
        store_w_swz1(c_base + 2, v2);
        store_w_swz1(c_base + 3, v3);
    };
    auto ld_u32_raw = [](const uint8_t * ptr) -> uint32_t {
        uint32_t v;
        __builtin_memcpy(&v, ptr, 4);
        return v;
    };
    auto ld_u16_raw = [](const uint8_t * ptr) -> uint16_t {
        uint16_t v;
        __builtin_memcpy(&v, ptr, 2);
        return v;
    };
    auto ld_v4u_raw = [](const uint8_t * ptr) -> q4_v4u {
        q4_v4u v;
        __builtin_memcpy(&v, ptr, 16);
        return v;
    };

    // Superblock-level register cache for IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S / IQ1_S: loads each
    // 256-weight superblock once per 4 BK=64 iterations using coalesced 128-bit bursts overlapped with
    // 4x WMMA, eliminating 4x L1 cache-line thrashing and redundant scattered sub-block loads.
    constexpr bool SB_CACHE = (TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ3_XXS ||
                               TYPE == q4::T_IQ3_S || TYPE == q4::T_IQ1_S);
    uint16_t       sb_d_raw = 0u;
    q4_v4u         sb_r0 = zero4, sb_r1 = zero4, sb_r2 = zero4, sb_r3 = zero4;
    uint32_t       sb_a0 = 0u, sb_a1 = 0u, sb_a2 = 0u, sb_a3 = 0u;
    uint32_t       sb_b0 = 0u, sb_b1 = 0u, sb_b2 = 0u, sb_b3 = 0u;
    uint32_t       sb_c0 = 0u, sb_c1 = 0u, sb_c2 = 0u, sb_c3 = 0u;
    uint32_t       sb_h0 = 0u, sb_sc = 0u;

    // Software-pipelined raw weight registers for the remaining MoE quant types (overlap DRAM latency with WMMA)
    uint16_t pf_d  = 0u;
    uint32_t pf_w0 = 0u, pf_w1 = 0u, pf_w2 = 0u, pf_w3 = 0u;
    auto prefetch_w = [&](int k_start) {
        if constexpr (SB_CACHE) {
            if ((k_start & 255) != 0) return;
            if (!w_ok || k_start + 256 > n) return;
            if constexpr (TYPE == q4::T_IQ1_S) {
                const uint8_t * b = wrow + (uint64_t) (k_start >> 8) * 50u;
                if (hf_load == 0) {
                    sb_d_raw = ld_u16_raw(b);
                    sb_r0    = ld_v4u_raw(b + 2);
                    sb_r1    = ld_v4u_raw(b + 34);
                } else {
                    sb_r0 = ld_v4u_raw(b + 18);
                }
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                const uint8_t * b = wrow + (uint64_t) (k_start >> 8) * 66u;
                if (hf_load == 0) {
                    sb_d_raw = ld_u16_raw(b);
                    sb_r0    = ld_v4u_raw(b + 2);
                    sb_r1    = ld_v4u_raw(b + 18);
                } else {
                    sb_r0 = ld_v4u_raw(b + 34);
                    sb_r1 = ld_v4u_raw(b + 50);
                }
            } else if constexpr (TYPE == q4::T_IQ2_S) {
                const uint8_t * b = wrow + (uint64_t) (k_start >> 8) * 82u;
                if (hf_load == 0) {
                    sb_d_raw = ld_u16_raw(b);
                    sb_r0    = ld_v4u_raw(b + 2);
                    sb_r1    = ld_v4u_raw(b + 18);
                    sb_r2.x  = ld_u32_raw(b + 66);
                    sb_r2.y  = ld_u32_raw(b + 70);
                } else {
                    sb_r0   = ld_v4u_raw(b + 34);
                    sb_r1   = ld_v4u_raw(b + 50);
                    sb_r2.x = ld_u32_raw(b + 74);
                    sb_r2.y = ld_u32_raw(b + 78);
                }
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                const uint8_t * b = wrow + (uint64_t) (k_start >> 8) * 98u;
                if (hf_load == 0) {
                    sb_d_raw = ld_u16_raw(b);
                    sb_r0    = ld_v4u_raw(b + 2);
                    sb_r1    = ld_v4u_raw(b + 18);
                    sb_r2    = ld_v4u_raw(b + 66);
                } else {
                    sb_r0 = ld_v4u_raw(b + 34);
                    sb_r1 = ld_v4u_raw(b + 50);
                    sb_r2 = ld_v4u_raw(b + 82);
                }
            } else if constexpr (TYPE == q4::T_IQ3_S) {
                const uint8_t * b = wrow + (uint64_t) (k_start >> 8) * 110u;
                if (hf_load == 0) {
                    sb_d_raw = ld_u16_raw(b);
                    sb_r0    = ld_v4u_raw(b + 2);
                    sb_r1    = ld_v4u_raw(b + 18);
                    sb_r2    = ld_v4u_raw(b + 74);
                    sb_r3.x  = ld_u32_raw(b + 66);
                    sb_r3.y  = ld_u32_raw(b + 70);
                    sb_r3.z  = ld_u32_raw(b + 106);
                } else {
                    sb_r0 = ld_v4u_raw(b + 34);
                    sb_r1 = ld_v4u_raw(b + 50);
                    sb_r2 = ld_v4u_raw(b + 90);
                }
            }
            return;
        }
        const int ks32 = k_start + hf_load * 32;
        if (!w_ok || ks32 + 32 > n) return;
        if constexpr (TYPE == q4::T_NVFP4) {
            const uint8_t * b  = wrow + (uint64_t) (ks32 >> 6) * 36u;
            const int       s0 = hf_load * 2;
            pf_d               = ld_u16_raw(b + s0);
            q4_v4u          qv;
            __builtin_memcpy(&qv, b + 4 + 8 * s0, 16);
            pf_w0              = qv.x;
            pf_w1              = qv.y;
            pf_w2              = qv.z;
            pf_w3              = qv.w;
        } else if constexpr (TYPE == q4::T_MXFP4) {
            const uint8_t * b  = wrow + (uint64_t) (ks32 >> 5) * 17u;
            pf_d               = (uint16_t) b[0];
            const q4_v4u    qv = ld_v4u_raw(b + 1);
            pf_w0              = qv.x;
            pf_w1              = qv.y;
            pf_w2              = qv.z;
            pf_w3              = qv.w;
        }
    };
    if (n > 0) {
        prefetch_w(0);
    }

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        const int ks32 = k0 + hf_load * 32;
        const int cb   = hf_load * 4;
        if constexpr (SB_CACHE) {
            if ((k0 & 255) == 0) {
                const uint32_t d_ex = (uint32_t) q4_shfl_xor(it, (int) sb_d_raw, 1);
                if (hf_load == 1) sb_d_raw = (uint16_t) d_ex;
                if constexpr (TYPE == q4::T_IQ1_S) {
                    const uint32_t sx0  = (hf_load == 0) ? sb_r0.y : sb_r0.x;
                    const uint32_t sx1  = (hf_load == 0) ? sb_r0.w : sb_r0.z;
                    const uint32_t qho0 = (sb_r1.x >> 16) | (sb_r1.y & 0xffff0000u);
                    const uint32_t qho1 = (sb_r1.z >> 16) | (sb_r1.w & 0xffff0000u);
                    const uint32_t rx0  = (uint32_t) q4_shfl_xor(it, (int) sx0, 1);
                    const uint32_t rx1  = (uint32_t) q4_shfl_xor(it, (int) sx1, 1);
                    const uint32_t rh0  = (uint32_t) q4_shfl_xor(it, (int) qho0, 1);
                    const uint32_t rh1  = (uint32_t) q4_shfl_xor(it, (int) qho1, 1);
                    if (hf_load == 0) {
                        sb_a0 = sb_r0.x; sb_a1 = sb_r0.z; sb_a2 = rx0; sb_a3 = rx1;
                        sb_b0 = (sb_r1.x & 0xffffu) | ((sb_r1.y & 0xffffu) << 16);
                        sb_b1 = (sb_r1.z & 0xffffu) | ((sb_r1.w & 0xffffu) << 16);
                    } else {
                        sb_a0 = rx0; sb_a1 = rx1; sb_a2 = sb_r0.y; sb_a3 = sb_r0.w;
                        sb_b0 = rh0;
                        sb_b1 = rh1;
                    }
                } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                    const uint32_t sx0 = (hf_load == 0) ? sb_r0.z : sb_r0.x;
                    const uint32_t sy0 = (hf_load == 0) ? sb_r0.w : sb_r0.y;
                    const uint32_t sx1 = (hf_load == 0) ? sb_r1.z : sb_r1.x;
                    const uint32_t sy1 = (hf_load == 0) ? sb_r1.w : sb_r1.y;
                    const uint32_t rx0 = (uint32_t) q4_shfl_xor(it, (int) sx0, 1);
                    const uint32_t ry0 = (uint32_t) q4_shfl_xor(it, (int) sy0, 1);
                    const uint32_t rx1 = (uint32_t) q4_shfl_xor(it, (int) sx1, 1);
                    const uint32_t ry1 = (uint32_t) q4_shfl_xor(it, (int) sy1, 1);
                    if (hf_load == 0) {
                        sb_a0 = sb_r0.x; sb_b0 = sb_r0.y;
                        sb_a1 = sb_r1.x; sb_b1 = sb_r1.y;
                        sb_a2 = rx0;     sb_b2 = ry0;
                        sb_a3 = rx1;     sb_b3 = ry1;
                    } else {
                        sb_a0 = rx0;     sb_b0 = ry0;
                        sb_a1 = rx1;     sb_b1 = ry1;
                        sb_a2 = sb_r0.z; sb_b2 = sb_r0.w;
                        sb_a3 = sb_r1.z; sb_b3 = sb_r1.w;
                    }
                } else if constexpr (TYPE == q4::T_IQ2_S) {
                    const uint32_t ev  = (sb_r2.x & 0xffu) | ((sb_r2.x >> 8) & 0xff00u) |
                                         ((sb_r2.y & 0xffu) << 16) | (((sb_r2.y >> 16) & 0xffu) << 24);
                    const uint32_t od  = ((sb_r2.x >> 8) & 0xffu) | ((sb_r2.x >> 16) & 0xff00u) |
                                         (((sb_r2.y >> 8) & 0xffu) << 16) | (sb_r2.y & 0xff000000u);
                    const uint32_t sx0 = (hf_load == 0) ? sb_r0.y : sb_r0.x;
                    const uint32_t sx1 = (hf_load == 0) ? sb_r0.w : sb_r0.z;
                    const uint32_t sx2 = (hf_load == 0) ? sb_r1.y : sb_r1.x;
                    const uint32_t sx3 = (hf_load == 0) ? sb_r1.w : sb_r1.z;
                    const uint32_t sx4 = (hf_load == 0) ? od : ev;
                    const uint32_t rx0 = (uint32_t) q4_shfl_xor(it, (int) sx0, 1);
                    const uint32_t rx1 = (uint32_t) q4_shfl_xor(it, (int) sx1, 1);
                    const uint32_t rx2 = (uint32_t) q4_shfl_xor(it, (int) sx2, 1);
                    const uint32_t rx3 = (uint32_t) q4_shfl_xor(it, (int) sx3, 1);
                    const uint32_t rx4 = (uint32_t) q4_shfl_xor(it, (int) sx4, 1);
                    if (hf_load == 0) {
                        sb_a0 = sb_r0.x; sb_a1 = sb_r0.z; sb_a2 = sb_r1.x; sb_a3 = sb_r1.z;
                        sb_b0 = rx0;     sb_b1 = rx1;     sb_b2 = rx2;     sb_b3 = rx3;
                        sb_c0 = ev;      sb_c1 = rx4;
                    } else {
                        sb_a0 = rx0;     sb_a1 = rx1;     sb_a2 = rx2;     sb_a3 = rx3;
                        sb_b0 = sb_r0.y; sb_b1 = sb_r0.w; sb_b2 = sb_r1.y; sb_b3 = sb_r1.w;
                        sb_c0 = rx4;     sb_c1 = od;
                    }
                } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                    const uint32_t sx0 = (hf_load == 0) ? sb_r0.z : sb_r0.x;
                    const uint32_t sx1 = (hf_load == 0) ? sb_r0.w : sb_r0.y;
                    const uint32_t sx2 = (hf_load == 0) ? sb_r2.y : sb_r2.x;
                    const uint32_t sx3 = (hf_load == 0) ? sb_r1.z : sb_r1.x;
                    const uint32_t sx4 = (hf_load == 0) ? sb_r1.w : sb_r1.y;
                    const uint32_t sx5 = (hf_load == 0) ? sb_r2.w : sb_r2.z;
                    const uint32_t rx0 = (uint32_t) q4_shfl_xor(it, (int) sx0, 1);
                    const uint32_t rx1 = (uint32_t) q4_shfl_xor(it, (int) sx1, 1);
                    const uint32_t rx2 = (uint32_t) q4_shfl_xor(it, (int) sx2, 1);
                    const uint32_t rx3 = (uint32_t) q4_shfl_xor(it, (int) sx3, 1);
                    const uint32_t rx4 = (uint32_t) q4_shfl_xor(it, (int) sx4, 1);
                    const uint32_t rx5 = (uint32_t) q4_shfl_xor(it, (int) sx5, 1);
                    if (hf_load == 0) {
                        sb_a0 = sb_r0.x; sb_b0 = sb_r0.y; sb_c0 = sb_r2.x;
                        sb_a1 = sb_r1.x; sb_b1 = sb_r1.y; sb_c1 = sb_r2.z;
                        sb_a2 = rx0;     sb_b2 = rx1;     sb_c2 = rx2;
                        sb_a3 = rx3;     sb_b3 = rx4;     sb_c3 = rx5;
                    } else {
                        sb_a0 = rx0;     sb_b0 = rx1;     sb_c0 = rx2;
                        sb_a1 = rx3;     sb_b1 = rx4;     sb_c1 = rx5;
                        sb_a2 = sb_r0.z; sb_b2 = sb_r0.w; sb_c2 = sb_r2.y;
                        sb_a3 = sb_r1.z; sb_b3 = sb_r1.w; sb_c3 = sb_r2.w;
                    }
                } else if constexpr (TYPE == q4::T_IQ3_S) {
                    const uint32_t sx0 = (hf_load == 0) ? sb_r0.z : sb_r0.x;
                    const uint32_t sx1 = (hf_load == 0) ? sb_r0.w : sb_r0.y;
                    const uint32_t sx2 = (hf_load == 0) ? sb_r2.y : sb_r2.x;
                    const uint32_t sx3 = (hf_load == 0) ? sb_r1.z : sb_r1.x;
                    const uint32_t sx4 = (hf_load == 0) ? sb_r1.w : sb_r1.y;
                    const uint32_t sx5 = (hf_load == 0) ? sb_r2.w : sb_r2.z;
                    const uint32_t qhe = (sb_r3.x & 0xffu) | ((sb_r3.x >> 8) & 0xff00u) |
                                         ((sb_r3.y & 0xffu) << 16) | (((sb_r3.y >> 16) & 0xffu) << 24);
                    const uint32_t qho = ((sb_r3.x >> 8) & 0xffu) | ((sb_r3.x >> 16) & 0xff00u) |
                                         (((sb_r3.y >> 8) & 0xffu) << 16) | (sb_r3.y & 0xff000000u);
                    const uint32_t rx0 = (uint32_t) q4_shfl_xor(it, (int) sx0, 1);
                    const uint32_t rx1 = (uint32_t) q4_shfl_xor(it, (int) sx1, 1);
                    const uint32_t rx2 = (uint32_t) q4_shfl_xor(it, (int) sx2, 1);
                    const uint32_t rx3 = (uint32_t) q4_shfl_xor(it, (int) sx3, 1);
                    const uint32_t rx4 = (uint32_t) q4_shfl_xor(it, (int) sx4, 1);
                    const uint32_t rx5 = (uint32_t) q4_shfl_xor(it, (int) sx5, 1);
                    const uint32_t rqh = (uint32_t) q4_shfl_xor(it, (int) qho, 1);
                    const uint32_t rsc = (uint32_t) q4_shfl_xor(it, (int) sb_r3.z, 1);
                    if (hf_load == 0) {
                        sb_a0 = sb_r0.x; sb_b0 = sb_r0.y; sb_c0 = sb_r2.x;
                        sb_a1 = sb_r1.x; sb_b1 = sb_r1.y; sb_c1 = sb_r2.z;
                        sb_a2 = rx0;     sb_b2 = rx1;     sb_c2 = rx2;
                        sb_a3 = rx3;     sb_b3 = rx4;     sb_c3 = rx5;
                        sb_h0 = qhe;
                        sb_sc = sb_r3.z;
                    } else {
                        sb_a0 = rx0;     sb_b0 = rx1;     sb_c0 = rx2;
                        sb_a1 = rx3;     sb_b1 = rx4;     sb_c1 = rx5;
                        sb_a2 = sb_r0.z; sb_b2 = sb_r0.w; sb_c2 = sb_r2.y;
                        sb_a3 = sb_r1.z; sb_b3 = sb_r1.w; sb_c3 = sb_r2.w;
                        sb_h0 = rqh;
                        sb_sc = rsc;
                    }
                }
            }
        }
        if (w_ok && ks32 + 32 <= n) {
            if constexpr (TYPE == q4::T_IQ1_S) {
                const int      sub = (k0 >> 6) & 3;
                const float    d   = q4d_f16(sb_d_raw) * w_sc;
                const uint32_t q32 = (sub == 0) ? sb_a0 : ((sub == 1) ? sb_a1 : ((sub == 2) ? sb_a2 : sb_a3));
                const uint32_t hp  = (sub < 2) ? sb_b0 : sb_b1;
                const uint32_t h   = ((sub & 1) == 0) ? (hp & 0xffffu) : (hp >> 16);
                const float    dl  = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
                const float    dd  = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
                const uint64_t lut = q4p_lut3(dl * (-1.0f + dd), dl * dd, dl * (1.0f + dd));
                const uint32_t * tp = (BN <= 32) ? reinterpret_cast<const uint32_t *>(lut_lds) : mq::packed.ternaryPairs;
                q4_v4u          v[4];
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gn = tp[((q32 >> (8 * l)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8)];
                    uint32_t       o[4];
                    q4p_iq1_8(gn, lut, o);
                    v[l] = q4_v4u{o[0], o[1], o[2], o[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                typedef _Float16 q4p_h2 __attribute__((ext_vector_type(2)));
                const int      sub  = (k0 >> 6) & 3;
                const float    d    = q4d_f16(sb_d_raw) * w_sc;
                const uint32_t q32  = (sub == 0) ? sb_a0 : ((sub == 1) ? sb_a1 : ((sub == 2) ? sb_a2 : sb_a3));
                const uint32_t aux  = (sub == 0) ? sb_b0 : ((sub == 1) ? sb_b1 : ((sub == 2) ? sb_b2 : sb_b3));
                const _Float16 dbh  = (_Float16) (d * (0.5f + (float) (aux >> 28)));
                const q4p_h2   dh2{dbh, dbh};
                const q4_v4u * g256 = reinterpret_cast<const q4_v4u *>(q4p_iq2xxs_h16_const.e);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const q4_v4u   gv = g256[(q32 >> (8 * l)) & 0xffu];
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t sg = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    const uint32_t m0 = ((sg & 1u) << 15) | (((sg >> 1) & 1u) << 31);
                    const uint32_t m1 = (((sg >> 2) & 1u) << 15) | (((sg >> 3) & 1u) << 31);
                    const uint32_t m2 = (((sg >> 4) & 1u) << 15) | (((sg >> 5) & 1u) << 31);
                    const uint32_t m3 = (((sg >> 6) & 1u) << 15) | (((sg >> 7) & 1u) << 31);
                    const q4p_h2   r0 = __builtin_bit_cast(q4p_h2, gv.x ^ m0) * dh2;
                    const q4p_h2   r1 = __builtin_bit_cast(q4p_h2, gv.y ^ m1) * dh2;
                    const q4p_h2   r2 = __builtin_bit_cast(q4p_h2, gv.z ^ m2) * dh2;
                    const q4p_h2   r3 = __builtin_bit_cast(q4p_h2, gv.w ^ m3) * dh2;
                    store_w_swz1(cb + l, q4_v4u{__builtin_bit_cast(uint32_t, r0), __builtin_bit_cast(uint32_t, r1),
                                                __builtin_bit_cast(uint32_t, r2), __builtin_bit_cast(uint32_t, r3)});
                }
            } else if constexpr (TYPE == q4::T_IQ1_M) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 56;
                const uint32_t  s0  = ld_u16_raw(b + 48);
                const uint32_t  s1  = ld_u16_raw(b + 50);
                const uint32_t  s2  = ld_u16_raw(b + 52);
                const uint32_t  s3  = ld_u16_raw(b + 54);
                const float     d   = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u)) * w_sc;
                const uint32_t  scw = ld_u16_raw(b + 48 + 2 * (ib >> 1));
                const uint32_t  q32 = ld_u32_raw(b + 4 * ib);
                const uint32_t  hq2 = ld_u16_raw(b + 32 + 2 * ib);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const int      sh    = 6 * (ib & 1) + 3 * hf;
                    const float    dl    = d * (float) (int) (2u * ((scw >> sh) & 7u) + 1u);
                    const uint64_t lut_p = q4p_lut3(dl * (-1.0f + mq::ternaryShift), dl * mq::ternaryShift, dl * (1.0f + mq::ternaryShift));
                    const uint64_t lut_n = q4p_lut3(dl * (-1.0f - mq::ternaryShift), dl * (-mq::ternaryShift), dl * (1.0f - mq::ternaryShift));
                    const uint32_t hq    = (hq2 >> (8 * hf)) & 0xffu;
                    Q4_UNROLL
                    for (int kk = 0; kk < 2; ++kk) {
                        const int      l   = 2 * hf + kk;
                        const uint32_t idx = ((q32 >> (8 * l)) & 0xffu) | (((kk != 0) ? (hq << 4) : (hq << 8)) & 0x700u);
                        const uint64_t lut = (hq & ((kk != 0) ? 0x80u : 0x08u)) != 0u ? lut_n : lut_p;
                        uint32_t       o[4];
                        q4p_iq1_8(mq::packed.ternaryPairs[idx], lut, o);
                        v[l] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ2_XS) {
                const int        ib   = (ks32 >> 5) & 7;
                const uint8_t *  b    = wrow + (uint64_t) (ks32 >> 8) * 74;
                const float      d    = q4d_f16(ld_u16_raw(b)) * w_sc;
                const uint32_t   sc   = b[66 + ib];
                const uint64_t * g512 = reinterpret_cast<const uint64_t *>(lut_lds);
                q4_v4u           v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const float    db  = d * (0.5f + (float) ((sc >> (4 * hf)) & 15u)) * 0.25f;
                    const uint32_t dbu = q4_as_u32(db);
                    const uint32_t q32 = ld_u32_raw(b + 2 + 8 * ib + 4 * hf);
                    Q4_UNROLL
                    for (int kk = 0; kk < 2; ++kk) {
                        const uint32_t q    = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
                        const uint64_t grid = g512[q & 511u];
                        const uint32_t s7   = q >> 9;
                        const uint32_t sg   = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                        uint32_t       o[4];
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const float s0 = q4_as_f32(dbu ^ (((sg >> (2 * m + 0)) & 1u) << 31));
                            const float s1 = q4_as_f32(dbu ^ (((sg >> (2 * m + 1)) & 1u) << 31));
                            const float f0 = s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu);
                            const float f1 = s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu);
                            o[m]           = q4p_pack_h2_amd(f0, f1);
                        }
                        v[2 * hf + kk] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_Q4_K) {
                const int       jb   = (ks32 >> 5) & 7;
                const uint8_t * b    = wrow + (uint64_t) (ks32 >> 8) * 144;
                const float     d    = q4d_f16(ld_u16_raw(b)) * w_sc;
                const float     dmin = q4d_f16(ld_u16_raw(b + 2)) * w_sc;
                int             sc, mn;
                q4d_k4_scale_min(b + 4, jb, sc, mn);
                const float     dl  = d * (float) sc;
                const float     ml  = dmin * (float) mn;
                const int       sh  = (jb & 1) << 2;
                const uint8_t * qp  = b + 16 + 32 * (jb >> 1);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int g = 0; g < 4; ++g) {
                    uint32_t o[4];
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const float f0 = dl * (float) ((qp[8 * g + 2 * i + 0] >> sh) & 15u) - ml;
                        const float f1 = dl * (float) ((qp[8 * g + 2 * i + 1] >> sh) & 15u) - ml;
                        o[i]           = q4p_pack_h2_amd(f0, f1);
                    }
                    v[g] = q4_v4u{o[0], o[1], o[2], o[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ4_XS) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 136;
                const float     d   = q4d_f16(ld_u16_raw(b)) * w_sc;
                const uint32_t  shi = ld_u16_raw(b + 2);
                const uint32_t  ls  = (((uint32_t) b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
                const float     dl  = d * (float) ((int) ls - 32);
                const uint8_t * qp  = b + 8 + 16 * ib;
                const int8_t *  cl  = reinterpret_cast<const int8_t *>(lut_lds);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const int sh = hf << 2;
                    Q4_UNROLL
                    for (int g = 0; g < 2; ++g) {
                        uint32_t o[4];
                        Q4_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            const float f0 = dl * (float) cl[(qp[8 * g + 2 * i + 0] >> sh) & 15u];
                            const float f1 = dl * (float) cl[(qp[8 * g + 2 * i + 1] >> sh) & 15u];
                            o[i]           = q4p_pack_h2_amd(f0, f1);
                        }
                        v[2 * hf + g] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_NVFP4) {
                q4_v4u v[4];
                const uint32_t raw_w[4] = {pf_w0, pf_w1, pf_w2, pf_w3};
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const float    d  = q4d_ue4m3_half((uint8_t) ((pf_d >> (hf * 8)) & 0xffu)) * w_sc;
                    const uint32_t w0 = raw_w[2 * hf + 0];
                    const uint32_t w1 = raw_w[2 * hf + 1];
#if defined(__HIP_DEVICE_COMPILE__)
                    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
                    const _Float16 df16 = (_Float16) d;
                    const f16x2_t  dh2  = {df16, df16};
                    auto unpack_mul = [&](uint32_t q, bool hi_nib, uint32_t & o0, uint32_t & o1) {
                        const uint32_t sel = (hi_nib ? (q >> 4) : q) & 0x07070707u;
                        const uint32_t sgn = (hi_nib ? q : (q << 4)) & 0x80808080u;
                        const uint32_t hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel) | sgn;
                        const uint32_t h01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
                        const uint32_t h23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
                        f16x2_t p0, p1;
                        __builtin_memcpy(&p0, &h01, 4);
                        __builtin_memcpy(&p1, &h23, 4);
                        p0 = p0 * dh2;
                        p1 = p1 * dh2;
                        __builtin_memcpy(&o0, &p0, 4);
                        __builtin_memcpy(&o1, &p1, 4);
                    };
                    uint32_t ol[4], oh[4];
                    unpack_mul(w0, false, ol[0], ol[1]);
                    unpack_mul(w1, false, ol[2], ol[3]);
                    unpack_mul(w0, true,  oh[0], oh[1]);
                    unpack_mul(w1, true,  oh[2], oh[3]);
#else
                    uint32_t ol[4], oh[4];
                    ol[0] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[w0 & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 8) & 15u] * d);
                    ol[1] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 16) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 24) & 15u] * d);
                    ol[2] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[w1 & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 8) & 15u] * d);
                    ol[3] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 16) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 24) & 15u] * d);
                    oh[0] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 4) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 12) & 15u] * d);
                    oh[1] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 20) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 28) & 15u] * d);
                    oh[2] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 4) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 12) & 15u] * d);
                    oh[3] = q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 20) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 28) & 15u] * d);
#endif
                    v[2 * hf + 0] = q4_v4u{ol[0], ol[1], ol[2], ol[3]};
                    v[2 * hf + 1] = q4_v4u{oh[0], oh[1], oh[2], oh[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_MXFP4) {
                const float d = q4d_e8m0_half((uint8_t) pf_d) * w_sc;
                q4_v4u      v[4];
#if defined(__HIP_DEVICE_COMPILE__)
                if (d >= 6.103515625e-5f && d <= 4096.0f) {
                    using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
                    const _Float16 df16 = (_Float16) d;
                    const f16x2_t  dh2  = {df16, df16};
                    auto unpack_mul = [&](uint32_t q, bool hi_nib, uint32_t & o0, uint32_t & o1) {
                        const uint32_t sel = (hi_nib ? (q >> 4) : q) & 0x07070707u;
                        const uint32_t sgn = (hi_nib ? q : (q << 4)) & 0x80808080u;
                        const uint32_t hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel) | sgn;
                        const uint32_t h01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
                        const uint32_t h23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
                        f16x2_t p0, p1;
                        __builtin_memcpy(&p0, &h01, 4);
                        __builtin_memcpy(&p1, &h23, 4);
                        p0 = p0 * dh2;
                        p1 = p1 * dh2;
                        __builtin_memcpy(&o0, &p0, 4);
                        __builtin_memcpy(&o1, &p1, 4);
                    };
                    uint32_t ol0[4], ol1[4], oh0[4], oh1[4];
                    unpack_mul(pf_w0, false, ol0[0], ol0[1]);
                    unpack_mul(pf_w1, false, ol0[2], ol0[3]);
                    unpack_mul(pf_w2, false, ol1[0], ol1[1]);
                    unpack_mul(pf_w3, false, ol1[2], ol1[3]);
                    unpack_mul(pf_w0, true,  oh0[0], oh0[1]);
                    unpack_mul(pf_w1, true,  oh0[2], oh0[3]);
                    unpack_mul(pf_w2, true,  oh1[0], oh1[1]);
                    unpack_mul(pf_w3, true,  oh1[2], oh1[3]);
                    v[0] = q4_v4u{ol0[0], ol0[1], ol0[2], ol0[3]};
                    v[1] = q4_v4u{ol1[0], ol1[1], ol1[2], ol1[3]};
                    v[2] = q4_v4u{oh0[0], oh0[1], oh0[2], oh0[3]};
                    v[3] = q4_v4u{oh1[0], oh1[1], oh1[2], oh1[3]};
                } else
#endif
                {
                    const uint32_t raw_w[4] = {pf_w0, pf_w1, pf_w2, pf_w3};
                    Q4_UNROLL
                    for (int g = 0; g < 2; ++g) {
                        const uint32_t w0 = raw_w[2 * g + 0];
                        const uint32_t w1 = raw_w[2 * g + 1];
                        v[g] = q4_v4u{
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[w0 & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 8) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 16) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 24) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[w1 & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 8) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 16) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 24) & 15u] * d),
                        };
                        v[2 + g] = q4_v4u{
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 4) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 12) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w0 >> 20) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w0 >> 28) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 4) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 12) & 15u] * d),
                            q4p_pack_h2_amd((float) mq::fp4.twiceE2M1[(w1 >> 20) & 15u] * d,
                                            (float) mq::fp4.twiceE2M1[(w1 >> 28) & 15u] * d),
                        };
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_Q8_0) {
                const uint8_t * b = wrow + (uint64_t) (ks32 >> 5) * 34;
                const float     d = q4d_f16(ld_u16_raw(b)) * w_sc;
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w0 = ld_u32_raw(b + 2 + 8 * g);
                    const uint32_t w1 = ld_u32_raw(b + 6 + 8 * g);
                    const q4_v4u   vg = q4_v4u{
                        q4p_pack_h2_amd((float) (int) (int8_t) (w0 & 0xffu) * d,
                                        (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * d),
                        q4p_pack_h2_amd((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * d,
                                        (float) (int) (int8_t) (w0 >> 24) * d),
                        q4p_pack_h2_amd((float) (int) (int8_t) (w1 & 0xffu) * d,
                                        (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * d),
                        q4p_pack_h2_amd((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * d,
                                        (float) (int) (int8_t) (w1 >> 24) * d),
                    };
                    store_w_swz1(cb + g, vg);
                }
            } else if constexpr (TYPE == q4::T_IQ2_S) {
                typedef _Float16 q4p_h2 __attribute__((ext_vector_type(2)));
                const int      sub   = (k0 >> 6) & 3;
                const float    d     = q4d_f16(sb_d_raw) * w_sc;
                const uint32_t q32   = (sub == 0) ? sb_a0 : ((sub == 1) ? sb_a1 : ((sub == 2) ? sb_a2 : sb_a3));
                const uint32_t s32   = (sub == 0) ? sb_b0 : ((sub == 1) ? sb_b1 : ((sub == 2) ? sb_b2 : sb_b3));
                const uint32_t qh    = (sb_c0 >> (8 * sub)) & 0xffu;
                const uint32_t scb   = (sb_c1 >> (8 * sub)) & 0xffu;
                const _Float16 dbh0  = (_Float16) (d * (0.5f + (float) (scb & 15u)));
                const _Float16 dbh1  = (_Float16) (d * (0.5f + (float) ((scb >> 4) & 15u)));
                const q4p_h2   dh2_0{dbh0, dbh0};
                const q4p_h2   dh2_1{dbh1, dbh1};
                const q4_v4u * g1024 = reinterpret_cast<const q4_v4u *>(q4p_iq2s_h16_const.e);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const q4p_h2   dh2 = (l < 2) ? dh2_0 : dh2_1;
                    const uint32_t idx = ((q32 >> (8 * l)) & 0xffu) | (((qh >> (2 * l)) & 3u) << 8);
                    const q4_v4u   gv  = g1024[idx];
                    const uint32_t sg  = (s32 >> (8 * l)) & 0xffu;
                    const uint32_t m0  = ((sg & 1u) << 15) | (((sg >> 1) & 1u) << 31);
                    const uint32_t m1  = (((sg >> 2) & 1u) << 15) | (((sg >> 3) & 1u) << 31);
                    const uint32_t m2  = (((sg >> 4) & 1u) << 15) | (((sg >> 5) & 1u) << 31);
                    const uint32_t m3  = (((sg >> 6) & 1u) << 15) | (((sg >> 7) & 1u) << 31);
                    const q4p_h2   r0  = __builtin_bit_cast(q4p_h2, gv.x ^ m0) * dh2;
                    const q4p_h2   r1  = __builtin_bit_cast(q4p_h2, gv.y ^ m1) * dh2;
                    const q4p_h2   r2  = __builtin_bit_cast(q4p_h2, gv.z ^ m2) * dh2;
                    const q4p_h2   r3  = __builtin_bit_cast(q4p_h2, gv.w ^ m3) * dh2;
                    store_w_swz1(cb + l, q4_v4u{__builtin_bit_cast(uint32_t, r0), __builtin_bit_cast(uint32_t, r1),
                                                __builtin_bit_cast(uint32_t, r2), __builtin_bit_cast(uint32_t, r3)});
                }
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                typedef _Float16 q4p_h2 __attribute__((ext_vector_type(2)));
                const int        sub = (k0 >> 6) & 3;
                const float      d   = q4d_f16(sb_d_raw) * w_sc;
                const uint32_t   q0  = (sub == 0) ? sb_a0 : ((sub == 1) ? sb_a1 : ((sub == 2) ? sb_a2 : sb_a3));
                const uint32_t   q1  = (sub == 0) ? sb_b0 : ((sub == 1) ? sb_b1 : ((sub == 2) ? sb_b2 : sb_b3));
                const uint32_t   aux = (sub == 0) ? sb_c0 : ((sub == 1) ? sb_c1 : ((sub == 2) ? sb_c2 : sb_c3));
                const _Float16   dbh = (_Float16) (d * (0.5f + (float) (aux >> 28)));
                const q4p_h2     dh2{dbh, dbh};
                const uint64_t * g3  = reinterpret_cast<const uint64_t *>(lut_lds);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t sg = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    const uint32_t qw = (l < 2) ? q0 : q1;
                    const int      sh = 16 * (l & 1);
                    const uint64_t v0 = g3[(qw >> sh) & 0xffu];
                    const uint64_t v1 = g3[(qw >> (sh + 8)) & 0xffu];
                    const uint32_t m0 = ((sg & 1u) << 15) | (((sg >> 1) & 1u) << 31);
                    const uint32_t m1 = (((sg >> 2) & 1u) << 15) | (((sg >> 3) & 1u) << 31);
                    const uint32_t m2 = (((sg >> 4) & 1u) << 15) | (((sg >> 5) & 1u) << 31);
                    const uint32_t m3 = (((sg >> 6) & 1u) << 15) | (((sg >> 7) & 1u) << 31);
                    const q4p_h2   r0 = __builtin_bit_cast(q4p_h2, (uint32_t) v0 ^ m0) * dh2;
                    const q4p_h2   r1 = __builtin_bit_cast(q4p_h2, (uint32_t) (v0 >> 32) ^ m1) * dh2;
                    const q4p_h2   r2 = __builtin_bit_cast(q4p_h2, (uint32_t) v1 ^ m2) * dh2;
                    const q4p_h2   r3 = __builtin_bit_cast(q4p_h2, (uint32_t) (v1 >> 32) ^ m3) * dh2;
                    store_w_swz1(cb + l, q4_v4u{__builtin_bit_cast(uint32_t, r0), __builtin_bit_cast(uint32_t, r1),
                                                __builtin_bit_cast(uint32_t, r2), __builtin_bit_cast(uint32_t, r3)});
                }
            } else if constexpr (TYPE == q4::T_IQ3_S) {
                typedef _Float16 q4p_h2 __attribute__((ext_vector_type(2)));
                const int        sub  = (k0 >> 6) & 3;
                const float      d    = q4d_f16(sb_d_raw) * w_sc;
                const uint32_t   q0   = (sub == 0) ? sb_a0 : ((sub == 1) ? sb_a1 : ((sub == 2) ? sb_a2 : sb_a3));
                const uint32_t   q1   = (sub == 0) ? sb_b0 : ((sub == 1) ? sb_b1 : ((sub == 2) ? sb_b2 : sb_b3));
                const uint32_t   s32  = (sub == 0) ? sb_c0 : ((sub == 1) ? sb_c1 : ((sub == 2) ? sb_c2 : sb_c3));
                const uint32_t   hb   = (sb_h0 >> (8 * sub)) & 0xffu;
                const uint32_t   sc   = (sb_sc >> (8 * sub + 4 * hf_load)) & 15u;
                const _Float16   dbh  = (_Float16) (d * (float) (int) (1u + 2u * sc));
                const q4p_h2     dh2{dbh, dbh};
                const uint64_t * g512 = reinterpret_cast<const uint64_t *>(lut_lds);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t qw   = (l < 2) ? q0 : q1;
                    const int      sh   = 16 * (l & 1);
                    const uint32_t idx0 = ((qw >> sh) & 0xffu) | (((hb >> (2 * l + 0)) & 1u) << 8);
                    const uint32_t idx1 = ((qw >> (sh + 8)) & 0xffu) | (((hb >> (2 * l + 1)) & 1u) << 8);
                    const uint64_t v0   = g512[idx0];
                    const uint64_t v1   = g512[idx1];
                    const uint32_t sg   = (s32 >> (8 * l)) & 0xffu;
                    const uint32_t m0   = ((sg & 1u) << 15) | (((sg >> 1) & 1u) << 31);
                    const uint32_t m1   = (((sg >> 2) & 1u) << 15) | (((sg >> 3) & 1u) << 31);
                    const uint32_t m2   = (((sg >> 4) & 1u) << 15) | (((sg >> 5) & 1u) << 31);
                    const uint32_t m3   = (((sg >> 6) & 1u) << 15) | (((sg >> 7) & 1u) << 31);
                    const q4p_h2   r0   = __builtin_bit_cast(q4p_h2, (uint32_t) v0 ^ m0) * dh2;
                    const q4p_h2   r1   = __builtin_bit_cast(q4p_h2, (uint32_t) (v0 >> 32) ^ m1) * dh2;
                    const q4p_h2   r2   = __builtin_bit_cast(q4p_h2, (uint32_t) v1 ^ m2) * dh2;
                    const q4p_h2   r3   = __builtin_bit_cast(q4p_h2, (uint32_t) (v1 >> 32) ^ m3) * dh2;
                    store_w_swz1(cb + l, q4_v4u{__builtin_bit_cast(uint32_t, r0), __builtin_bit_cast(uint32_t, r1),
                                                __builtin_bit_cast(uint32_t, r2), __builtin_bit_cast(uint32_t, r3)});
                }
            } else if constexpr (TYPE == q4::T_Q4_0) {
                const uint8_t * b = wrow + (uint64_t) (ks32 >> 5) * 18;
                const float     d = q4d_f16(q4d_le16(b)) * w_sc;
                q4_v4u          v[4];
                Q4_UNROLL
                for (int g = 0; g < 2; ++g) {
                    const uint32_t w0 = q4d_le32(b + 2 + 8 * g);
                    const uint32_t w1 = q4d_le32(b + 6 + 8 * g);
                    uint32_t       ol[4], oh[4];
                    ol[0] = q4p_pack_h2_amd((float) ((int) (w0 & 15u) - 8) * d,
                                            (float) ((int) ((w0 >> 8) & 15u) - 8) * d);
                    ol[1] = q4p_pack_h2_amd((float) ((int) ((w0 >> 16) & 15u) - 8) * d,
                                            (float) ((int) ((w0 >> 24) & 15u) - 8) * d);
                    ol[2] = q4p_pack_h2_amd((float) ((int) (w1 & 15u) - 8) * d,
                                            (float) ((int) ((w1 >> 8) & 15u) - 8) * d);
                    ol[3] = q4p_pack_h2_amd((float) ((int) ((w1 >> 16) & 15u) - 8) * d,
                                            (float) ((int) ((w1 >> 24) & 15u) - 8) * d);
                    oh[0] = q4p_pack_h2_amd((float) ((int) ((w0 >> 4) & 15u) - 8) * d,
                                            (float) ((int) ((w0 >> 12) & 15u) - 8) * d);
                    oh[1] = q4p_pack_h2_amd((float) ((int) ((w0 >> 20) & 15u) - 8) * d,
                                            (float) ((int) ((w0 >> 28) & 15u) - 8) * d);
                    oh[2] = q4p_pack_h2_amd((float) ((int) ((w1 >> 4) & 15u) - 8) * d,
                                            (float) ((int) ((w1 >> 12) & 15u) - 8) * d);
                    oh[3] = q4p_pack_h2_amd((float) ((int) ((w1 >> 20) & 15u) - 8) * d,
                                            (float) ((int) ((w1 >> 28) & 15u) - 8) * d);
                    v[g]     = q4_v4u{ol[0], ol[1], ol[2], ol[3]};
                    v[2 + g] = q4_v4u{oh[0], oh[1], oh[2], oh[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_Q6_K) {
                const int       h  = (ks32 >> 7) & 1;
                const int       qq = (ks32 >> 5) & 3;
                const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 210;
                const float     d  = q4d_f16(q4d_le16(b + 208)) * w_sc;
                const uint8_t * lo = b + 64 * h + ((qq & 1) << 5);
                const uint8_t * hi = b + 128 + 32 * h;
                const int       ls = (qq >> 1) << 2;
                const int       hs = 2 * qq;
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const float ds = d * (float) (int) (int8_t) b[192 + ((ks32 & 255) >> 4) + hf];
                    Q4_UNROLL
                    for (int g = 0; g < 2; ++g) {
                        const int bj = 16 * hf + 8 * g;
                        uint32_t  o[4];
                        Q4_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            const int j0 = bj + 2 * i;
                            const int j1 = j0 + 1;
                            const int q0 = (int) ((((uint32_t) lo[j0] >> ls) & 15u) | ((((uint32_t) hi[j0] >> hs) & 3u) << 4)) - 32;
                            const int q1 = (int) ((((uint32_t) lo[j1] >> ls) & 15u) | ((((uint32_t) hi[j1] >> hs) & 3u) << 4)) - 32;
                            o[i]         = q4p_pack_h2_amd(ds * (float) q0, ds * (float) q1);
                        }
                        store_w_swz1(cb + 2 * hf + g, q4_v4u{o[0], o[1], o[2], o[3]});
                    }
                }
            } else if constexpr (TYPE == q4::T_Q5_K || TYPE == q4::T_IQ4_NL) {
                q4_v4u v[4];
                q4p_decode32_amd<TYPE>(wrow, ks32, n, w_sc, v);
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else {
                uint16_t tmp[32];
                q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
                const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
                store_w_swz(cb, t4[0], t4[1], t4[2], t4[3]);
            }
        } else if (w_ok && ks32 < n) {
            if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XS ||
                          TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_IQ4_XS || TYPE == q4::T_IQ4_NL ||
                          TYPE == q4::T_NVFP4 || TYPE == q4::T_MXFP4 || TYPE == q4::T_Q8_0 || TYPE == q4::T_IQ2_S ||
                          TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ3_S || TYPE == q4::T_Q4_0 || TYPE == q4::T_Q6_K) {
                store_w_swz(cb, zero4, zero4, zero4, zero4);
            } else {
                uint16_t tmp[32];
                q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
                const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
                store_w_swz(cb, t4[0], t4[1], t4[2], t4[3]);
            }
        } else {
            store_w_swz(cb, zero4, zero4, zero4, zero4);
        }
        if (b0_ok) {
            *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) c_load * Q4_PFTC_BK + b_swz0) = xb0;
        }
        if constexpr (TWO_B) {
            if (has_hi_cols) {
                *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) (c_load + C_HALF) * Q4_PFTC_BK + b_swz1) = xb1;
            }
        }
        q4_sync(it);

        const int kn = k0 + Q4_PFTC_BK;
        if (kn < n) {
            prefetch_w(kn);
            if (b0_ok) {
                xb0 = (xr0 >= 0 && kn + k_vec < ldk)
                          ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + kn + k_vec)
                          : zero4;
            }
            if constexpr (TWO_B) {
                if (has_hi_cols) {
                    xb1 = (xr1 >= 0 && kn + k_vec < ldk)
                              ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + kn + k_vec)
                              : zero4;
                }
            }
        }

        Q4_UNROLL
        for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
            const q4_wmma_frag af = q4p_frag_swz64(sm, r_warp + row, ks, hi);
            Q4_UNROLL
            for (int ni = 0; ni < MT_MAX; ++ni) {
                if (BN == 16 || ni < mt) {
                    const q4_wmma_frag bf = q4p_frag_swz64(sm + SM_B_OFF, ni * 16 + row, ks, hi);
                    acc[ni]               = q4p_mma_fast(bf, af, acc[ni]);
                }
            }
        }
        if (kn < n) {
            q4_sync(it);
        }
    }

    const int rl = r_warp + row;
    if (row0 + rl < a.mm.w.n_out) {
        const float iwr   = UNIT_SC ? 1.0f : inv_wr[rl];
        const bool  is_f8 = a.is_f8 != 0;
        const int   fmode = a.fuse_swiglu;
        const float clim  = a.clamp_limit;
        const int   r_out = row0 + rl;
        if (fmode == 1) {
            Q4_UNROLL
            for (int ni = 0; ni < MT_MAX; ++ni) {
                if (BN != 16 && ni >= mt) break;
                const q4_wmma_f8 ac = acc[ni];
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const int c = ni * 16 + q4p_mma_row(i, hi);
                    if (c < ncol) {
                        const int32_t sl = slot_c[c];
                        if (sl >= 0) {
                            float v = ac[i] * iwr * inv_cs_c[c];
                            if (is_f8) v *= a.mm.w.scale;
                            if (a.mm.epi == q4_epi_scale) v *= a.mm.alpha;
                            float * dst  = a.mm.y + (int64_t) sl * a.mm.ldy + r_out;
                            float   gval = *dst;
                            if (clim > 0.0f) {
                                if (gval > clim) gval = clim;
                                if (v > clim) v = clim;
                                if (v < -clim) v = -clim;
                            }
                            *dst = q4x_silu(gval) * v;
                        }
                    }
                }
            }
        } else if (fmode == 2) {
            Q4_UNROLL
            for (int ni = 0; ni < MT_MAX; ++ni) {
                if (BN != 16 && ni >= mt) break;
                const q4_wmma_f8 ac = acc[ni];
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const int c = ni * 16 + q4p_mma_row(i, hi);
                    if (c < ncol) {
                        const int32_t sl = slot_c[c];
                        if (sl >= 0) {
                            float v = ac[i] * iwr * inv_cs_c[c];
                            if (is_f8) v *= a.mm.w.scale;
                            if (a.mm.epi == q4_epi_scale) v *= a.mm.alpha;
                            float yv = 0.0f;
                            if (v > 0.0f) {
                                if (clim > 0.0f) {
                                    const float ax = v / clim;
                                    const float e2 = q4x_expf(-2.0f * ax);
                                    const float u  = clim * ((1.0f - e2) / (1.0f + e2));
                                    yv             = u * u;
                                } else {
                                    yv = v * v;
                                }
                            }
                            a.mm.y[(int64_t) sl * a.mm.ldy + r_out] = yv;
                        }
                    }
                }
            }
        } else {
            Q4_UNROLL
            for (int ni = 0; ni < MT_MAX; ++ni) {
                if (BN != 16 && ni >= mt) break;
                const q4_wmma_f8 ac = acc[ni];
#pragma unroll 1
                for (int i = 0; i < 8; ++i) {
                    const int c = ni * 16 + q4p_mma_row(i, hi);
                    if (c < ncol) {
                        const int32_t sl = slot_c[c];
                        if (sl >= 0) {
                            const float v = ac[i] * iwr * inv_cs_c[c];
                            q4k_tc_store(a.mm, r_out, col0 + c, v, is_f8);
                        }
                    }
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_wmma(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == Q4_PFTC_NT, "q4k_pf_tc_wmma: NT is 256");
    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.mm.T || ncol <= 0 || ncol > Q4_PFTC_BN ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) {
        return;
    }

    namespace wm          = nvcuda::wmma;
    constexpr int WN      = 2;
    constexpr int M_FRAGS = 2;  // 128 / (4 * 16)
    constexpr int N_FRAGS = 2;  // 64 / (2 * 16)

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * Q4_PFTC_BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }

    unsigned char * p        = lds;
    uint16_t *      smA      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BM * Q4_PFTC_STR);
    uint16_t *      smB      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BN * Q4_PFTC_STR);
    float *         wr       = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_wr   = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_cs_c = q4_lds_take<float>(p, Q4_PFTC_BN);
    int32_t *       slot_c   = q4_lds_take<int32_t>(p, Q4_PFTC_BN);

    if (tid < Q4_PFTC_BN) {
        const int     t        = col0 + tid;
        const int32_t raw_sl   = (tid < ncol && t >= 0 && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t slot_lim = (a.mm.max_slots > 0) ? a.mm.max_slots : a.mm.T;
        const int32_t sl       = (raw_sl >= 0 && raw_sl < slot_lim && (a.max_x_rows <= 0 || raw_sl < a.max_x_rows))
                                     ? raw_sl
                                     : -1;
        slot_c[tid]            = sl;
        inv_cs_c[tid]          = sl >= 0 ? a.inv_cs[sl] : 1.0f;
    }

    // Per-row power-of-two weight scales wr[0..127] and inv_wr[0..127]
    if constexpr (TYPE == q4::T_F16) {
        if (tid < Q4_PFTC_BM) {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    } else if constexpr (q4k_pftc_has_fast_bound<TYPE>) {
        if (tid < Q4_PFTC_BM) {
            const int r = row0 + tid;
            float     m = 0.0f;
            if (r < a.mm.w.n_out && base != nullptr) {
                m = q4k_pftc_fast_bound<TYPE>(base + (uint64_t) r * a.mm.w.row_bytes, n);
            }
            const int expo = q4k_f16_expo(m);
            wr[tid]        = q4k_pow2(-expo);
            inv_wr[tid]    = q4k_pow2(expo);
        }
    } else {
        const int rl = tid >> 1;
        const int h  = tid & 1;
        const int r  = row0 + rl;
        float     m  = 0.0f;
        if (r < a.mm.w.n_out && base != nullptr) {
            const uint8_t * wrow = base + (uint64_t) r * a.mm.w.row_bytes;
            m = q4_max(q4k_row_absmax4<TYPE>(wrow, n, h), q4k_row_absmax4<TYPE>(wrow, n, h + 2));
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (h == 0) {
            const int expo = q4k_f16_expo(q4_max(m, m_other));
            wr[rl]         = q4k_pow2(-expo);
            inv_wr[rl]     = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc[mi][ni], 0.0f);
        }
    }

    const int       rl_load = tid >> 1;
    const int       hf_load = tid & 1;
    const bool      w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float     w_sc    = wr[rl_load];

    const int     c_load = tid >> 3;
    const int     k_vec  = (tid & 7) * 8;
    const int32_t sl0    = slot_c[c_load];
    const int32_t sl1    = slot_c[c_load + 32];
    const uint4   zero4  = make_uint4(0u, 0u, 0u, 0u);

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        uint16_t * dstA = smA + (size_t) rl_load * Q4_PFTC_STR + hf_load * 32;
        if (w_ok && k0 + hf_load * 32 < n) {
            q4k_pftc_decode32<TYPE>(wrow, k0 + hf_load * 32, n, w_sc, dstA);
        } else {
            uint4 * d4 = reinterpret_cast<uint4 *>(dstA);
            d4[0]      = zero4;
            d4[1]      = zero4;
            d4[2]      = zero4;
            d4[3]      = zero4;
        }

        *reinterpret_cast<uint4 *>(smB + (size_t) c_load * Q4_PFTC_STR + k_vec) =
            (sl0 >= 0 && k0 + k_vec < ldk)
                ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl0 * ldk + k0 + k_vec)
                : zero4;
        *reinterpret_cast<uint4 *>(smB + (size_t) (c_load + 32) * Q4_PFTC_STR + k_vec) =
            (sl1 >= 0 && k0 + k_vec < ldk)
                ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl1 * ldk + k0 + k_vec)
                : zero4;

        q4_sync(it);

        if (c_warp < ncol) {
            Q4_UNROLL
            for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af[M_FRAGS];
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf[N_FRAGS];
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    wm::load_matrix_sync(
                        af[mi], reinterpret_cast<const __half *>(smA + (size_t) (r_warp + mi * 16) * Q4_PFTC_STR + ks),
                        Q4_PFTC_STR);
                }
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::load_matrix_sync(
                        bf[ni], reinterpret_cast<const __half *>(smB + (size_t) (c_warp + ni * 16) * Q4_PFTC_STR + ks),
                        Q4_PFTC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
                    }
                }
            }
        }

        q4_sync(it);
    }

    float *    wbuf  = reinterpret_cast<float *>(smA) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::store_matrix_sync(wbuf, acc[mi][ni], 16, wm::mem_col_major);
            q4_sync(it);
            const int rb = r_warp + mi * 16;
            const int cb = c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int c  = cb + (o >> 4);
                if (row0 + rl < a.mm.w.n_out && c < ncol && slot_c[c] >= 0) {
                    const float v = wbuf[o] * inv_wr[rl] * inv_cs_c[c];
                    q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    q4k_pf_tc_wmma_rdna<NT, Q4_PFTC_BM, Q4_PFTC_BN, TYPE>(it, lds, a);
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// H42c2b: Grouped Q4_0 INT8 Tensor-Core IMMA MoE Prefill (sm_80+):
//   - Fuses gate + up + SwiGLU + clamp into a single m16n8k32 IMMA launch (zero intermediate DRAM traffic).
//   - Fuses down + weighted atomicAdd directly into output (eliminating [T*K, n_out] lane buffer & combine launch).
//   - Strictly guarded under __CUDA_ARCH__ >= 800 && !__HIP_PLATFORM_AMD__ (0B stack / 0B spill).
struct q4a_pftc_x_q8 {
    const float * x      = nullptr;
    int8_t *      xq     = nullptr;
    float *       xd     = nullptr;
    int32_t       ldx    = 0;
    int32_t       n_in   = 0;
    int32_t       n_rows = 0;
};

struct q4a_pftc_q4_imma {
    q4_wdesc        w_g{};
    q4_wdesc        w_u{};
    const int8_t *  xq          = nullptr;
    const float *   xd          = nullptr;
    const int32_t * cols        = nullptr;
    const int32_t * tiles       = nullptr;
    const float *   down_wts    = nullptr;
    float *         y           = nullptr;
    uint16_t *      y_bf16      = nullptr;
    int32_t         ldy         = 0;
    int32_t         T_slots     = 0;
    int32_t         n_tiles     = 0;
    int32_t         x_div       = 1;
    int32_t         down_k0     = 0;
    float           clamp_limit = 0.0f;
    float           scale_g     = 1.0f;
    float           scale_u     = 1.0f;
    int32_t         max_experts = 0;
    int32_t         max_x_rows  = 0;
};

template <int NT>
Q4_DEV void q4k_pftc_x_q8_p1(const q4_item & it, unsigned char * /*lds*/, const q4a_pftc_x_q8 a) {
    static_assert(NT == 256, "q4k_pftc_x_q8_p1: NT must be 256");
    const int nb     = a.n_in >> 5;
    const int tot_b  = a.n_rows * nb;
    const int warp   = it.tid() >> 5;
    const int lane   = it.tid() & 31;
    const int blk_id = it.bx() * (NT >> 5) + warp;
    const bool valid = (blk_id < tot_b);
    const int row    = valid ? (blk_id / nb) : 0;
    const int b      = valid ? (blk_id - row * nb) : 0;

    float v = 0.0f;
    if (valid) {
        v = a.x[(size_t) row * (size_t) a.ldx + (size_t) b * 32u + (size_t) lane];
    }
    float am = q4_fabsf(v);
    am = q4_max(am, q4_shfl_xor(it, am, 16));
    am = q4_max(am, q4_shfl_xor(it, am, 8));
    am = q4_max(am, q4_shfl_xor(it, am, 4));
    am = q4_max(am, q4_shfl_xor(it, am, 2));
    am = q4_max(am, q4_shfl_xor(it, am, 1));
    const float d   = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    if (valid) {
        int q = (int) q4_rintf(v * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        a.xq[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) q;
        if (lane == 0) {
            a.xd[blk_id] = d;
        }
    }
}

#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
Q4_DEV int32_t q4p_q4_0_s8_unpack4(uint32_t nib4) {
    const uint32_t v = (nib4 & 0x0f0f0f0fu) ^ 0x08080808u;
    return (int32_t) (v | (((v & 0x08080808u) >> 3) * 0xf0u));
}

Q4_DEV void q4p_load_q4_0_to_s8_swz(const uint8_t * blk, uint8_t * sm_dst, int swz, float & scale_out) {
    uint16_t dh = 0u;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    const uintptr_t addr = (uintptr_t) blk;
    if ((addr & 3u) == 0u) {
        const uint32_t * p = reinterpret_cast<const uint32_t *>(blk);
        const uint32_t   u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
        dh = (uint16_t) (u0 & 0xffffu);
        w0 = (u0 >> 16) | (u1 << 16);
        w1 = (u1 >> 16) | (u2 << 16);
        w2 = (u2 >> 16) | (u3 << 16);
        w3 = (u3 >> 16) | (u4 << 16);
    } else if ((addr & 3u) == 2u) {
        dh = *reinterpret_cast<const uint16_t *>(blk);
        const uint32_t * p = reinterpret_cast<const uint32_t *>(blk + 2);
        w0 = p[0]; w1 = p[1]; w2 = p[2]; w3 = p[3];
    } else {
        dh = q4d_le16(blk);
        const uint4 u = q4p_ld_u4(blk + 2);
        w0 = u.x; w1 = u.y; w2 = u.z; w3 = u.w;
    }
    scale_out = q4d_f16(dh);
    *reinterpret_cast<int4 *>(sm_dst + (0 ^ swz)) = make_int4(
        q4p_q4_0_s8_unpack4(w0), q4p_q4_0_s8_unpack4(w1), q4p_q4_0_s8_unpack4(w2), q4p_q4_0_s8_unpack4(w3));
    *reinterpret_cast<int4 *>(sm_dst + (16 ^ swz)) = make_int4(
        q4p_q4_0_s8_unpack4(w0 >> 4), q4p_q4_0_s8_unpack4(w1 >> 4), q4p_q4_0_s8_unpack4(w2 >> 4),
        q4p_q4_0_s8_unpack4(w3 >> 4));
}

template <int NT>
Q4_DEV void q4k_pftc_q4_0_imma_gu(const q4_item & it, unsigned char * lds, const q4a_pftc_q4_imma a) {
    static_assert(NT == 128, "q4k_pftc_q4_0_imma_gu: NT must be 128");
    constexpr int BM    = 64;
    constexpr int BN    = 32;
    constexpr int KB    = 2;     // BK = 64 = 2 x Q4_0 blocks per stage
    constexpr int STR   = 32;
    constexpr int STG_B = KB * (BM * STR + BM * STR + BN * STR + (BM + BM + BN) * (int) sizeof(float));  // 11520 B/stage (22.5 KiB x2)

    const int ti = it.by();
    if (a.tiles == nullptr || ti >= a.n_tiles) return;
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.T_slots || ncol <= 0 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T_slots) return;

    const uint8_t * const base_g = q4d_expert(a.w_g, e);
    const uint8_t * const base_u = q4d_expert(a.w_u, e);
    if (base_g == nullptr || base_u == nullptr) return;

    const int tid   = it.tid();
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int m0    = it.bx() * BM;
    const int n_out = a.w_g.n_out;
    const int n_in  = a.w_g.n_in;
    const int nb    = n_in >> 5;
    const int wm    = warp * 16;

    int32_t * const slot_c = reinterpret_cast<int32_t *>(lds + 2 * STG_B);
    int32_t * const xsl_c  = slot_c + BN;
    const int4      zero4  = make_int4(0, 0, 0, 0);

    const int n_loc_x = tid >> 2;
    const int c16_x   = tid & 3;
    const int bl_x    = c16_x >> 1;
    const int hf_x    = c16_x & 1;

    const int r_loc_w = tid >> 1;
    const int bl_w    = tid & 1;
    const int r_g_w   = m0 + r_loc_w;
    const uint8_t * const wg_row_ptr = (r_g_w < n_out) ? (base_g + (uint64_t) r_g_w * a.w_g.row_bytes) : nullptr;
    const uint8_t * const wu_row_ptr = (r_g_w < n_out) ? (base_u + (uint64_t) r_g_w * a.w_u.row_bytes) : nullptr;

    for (int c_base = 0; c_base < ncol; c_base += BN) {
        const int nc_sub = (ncol - c_base) < BN ? (ncol - c_base) : BN;
        if (tid < BN) {
            const int     t      = col0 + c_base + tid;
            const int32_t raw_sl = (tid < nc_sub && t >= 0 && t < a.T_slots) ? a.cols[t] : -1;
            const int32_t sl     = (raw_sl >= 0 && raw_sl < a.T_slots) ? raw_sl : -1;
            const int32_t raw_xr = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
            const int32_t xr     = (raw_xr >= 0 && (a.max_x_rows <= 0 || raw_xr < a.max_x_rows)) ? raw_xr : -1;
            slot_c[tid]          = (xr >= 0) ? sl : -1;
            xsl_c[tid]           = xr;
        }
        q4_sync(it);

        float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
        float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
        float g20 = 0.0f, g21 = 0.0f, g22 = 0.0f, g23 = 0.0f;
        float g30 = 0.0f, g31 = 0.0f, g32 = 0.0f, g33 = 0.0f;
        float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
        float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;
        float u20 = 0.0f, u21 = 0.0f, u22 = 0.0f, u23 = 0.0f;
        float u30 = 0.0f, u31 = 0.0f, u32 = 0.0f, u33 = 0.0f;

        const int32_t xsl_x = xsl_c[n_loc_x];
        const int32_t xsl_d = (tid < 64) ? xsl_c[tid >> 1] : -1;

        auto load_stage = [&](int st, int kb0) {
            uint8_t * const smWg  = lds + st * STG_B;
            uint8_t * const smWu  = smWg + KB * BM * STR;
            uint8_t * const smXh  = smWu + KB * BM * STR;
            float * const   smWdg = reinterpret_cast<float *>(smXh + KB * BN * STR);
            float * const   smWdu = smWdg + KB * BM;
            float * const   smXdh = smWdu + KB * BM;

            if (n_loc_x < nc_sub) {
                const int      kb  = kb0 + bl_x;
                const bool     ok  = (xsl_x >= 0) && (kb < nb);
                const void *   src = ok ? (a.xq + (size_t) xsl_x * (size_t) n_in + (size_t) kb * 32u + (size_t) (hf_x << 4)) : a.xq;
                const int      swz = (hf_x ^ ((n_loc_x >> 2) & 1)) << 4;
                const unsigned dst = (unsigned) __cvta_generic_to_shared(smXh + (bl_x * BN + n_loc_x) * STR + swz);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int kb = kb0 + bl_w;
            const int w_swz = ((r_loc_w >> 2) & 1) << 4;
            uint8_t * const dst_g = smWg + (bl_w * BM + r_loc_w) * STR;
            uint8_t * const dst_u = smWu + (bl_w * BM + r_loc_w) * STR;
            if (wg_row_ptr != nullptr && kb < nb) {
                float scg = 0.0f, scu = 0.0f;
                q4p_load_q4_0_to_s8_swz(wg_row_ptr + (uint64_t) kb * 18u, dst_g, w_swz, scg);
                q4p_load_q4_0_to_s8_swz(wu_row_ptr + (uint64_t) kb * 18u, dst_u, w_swz, scu);
                smWdg[bl_w * BM + r_loc_w] = scg;
                smWdu[bl_w * BM + r_loc_w] = scu;
            } else {
                *reinterpret_cast<int4 *>(dst_g + 0)  = zero4;
                *reinterpret_cast<int4 *>(dst_g + 16) = zero4;
                *reinterpret_cast<int4 *>(dst_u + 0)  = zero4;
                *reinterpret_cast<int4 *>(dst_u + 16) = zero4;
                smWdg[bl_w * BM + r_loc_w]            = 0.0f;
                smWdu[bl_w * BM + r_loc_w]            = 0.0f;
            }
            if (tid < 64) {
                const int col_d = tid >> 1;
                const int bl_d  = tid & 1;
                const int kb_d  = kb0 + bl_d;
                smXdh[bl_d * BN + col_d] = (xsl_d >= 0 && kb_d < nb) ? a.xd[(size_t) xsl_d * (size_t) nb + (size_t) kb_d] : 0.0f;
            }
        };

        if (nb > 0) {
            load_stage(0, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);
        }

        for (int kb0 = 0, step = 0; kb0 < nb; kb0 += KB, ++step) {
            const int st      = step & 1;
            const int next_kb = kb0 + KB;
            if (next_kb < nb) load_stage(st ^ 1, next_kb);

            const uint8_t * const stg   = lds + st * STG_B;
            const uint8_t * const smWg  = stg;
            const uint8_t * const smWu  = stg + KB * BM * STR;
            const uint8_t * const smXh  = stg + 2 * KB * BM * STR;
            const float * const   smWdg = reinterpret_cast<const float *>(smXh + KB * BN * STR);
            const float * const   smWdu = smWdg + KB * BM;
            const float * const   smXdh = smWdu + KB * BM;

            const int g_swz0 = ((g >> 2) & 1) << 4;
            const int g_swz1 = 16 ^ g_swz0;
            const int bl_lim = (nb - kb0) < KB ? (nb - kb0) : KB;
            auto step_one = [&](int nc, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float wd0, float wd1,
                                const uint8_t * sx, const float * xd, float & c0, float & c1, float & c2, float & c3) {
                if (nc >= nc_sub) return;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz0 + t4 * 4);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz1 + t4 * 4);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
                const float xh0 = xd[nc + t4 * 2 + 0], xh1 = xd[nc + t4 * 2 + 1];
                c0 = q4_fma(wd0 * xh0, (float) d0, c0);
                c1 = q4_fma(wd0 * xh1, (float) d1, c1);
                c2 = q4_fma(wd1 * xh0, (float) d2, c2);
                c3 = q4_fma(wd1 * xh1, (float) d3, c3);
            };
            for (int bl = 0; bl < bl_lim; ++bl) {
                const uint8_t * const sw = smWg + bl * BM * STR;
                const uint8_t * const sx = smXh + bl * BN * STR;
                const float * const   sd = smWdg + bl * BM;
                const float * const   xd = smXdh + bl * BN;
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
                const float    d0 = sd[wm + g], d1 = sd[wm + g + 8];
                step_one(0, a0, a1, a2, a3, d0, d1, sx, xd, g00, g01, g02, g03);
                step_one(8, a0, a1, a2, a3, d0, d1, sx, xd, g10, g11, g12, g13);
                step_one(16, a0, a1, a2, a3, d0, d1, sx, xd, g20, g21, g22, g23);
                step_one(24, a0, a1, a2, a3, d0, d1, sx, xd, g30, g31, g32, g33);
            }
            for (int bl = 0; bl < bl_lim; ++bl) {
                const uint8_t * const sw = smWu + bl * BM * STR;
                const uint8_t * const sx = smXh + bl * BN * STR;
                const float * const   sd = smWdu + bl * BM;
                const float * const   xd = smXdh + bl * BN;
                const uint32_t a0 = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
                const uint32_t a1 = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
                const uint32_t a2 = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
                const uint32_t a3 = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
                const float    d0 = sd[wm + g], d1 = sd[wm + g + 8];
                step_one(0, a0, a1, a2, a3, d0, d1, sx, xd, u00, u01, u02, u03);
                step_one(8, a0, a1, a2, a3, d0, d1, sx, xd, u10, u11, u12, u13);
                step_one(16, a0, a1, a2, a3, d0, d1, sx, xd, u20, u21, u22, u23);
                step_one(24, a0, a1, a2, a3, d0, d1, sx, xd, u30, u31, u32, u33);
            }
            if (next_kb < nb) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                q4_sync(it);
            }
        }

        const float sg  = a.scale_g;
        const float su  = a.scale_u;
        const float lim = a.clamp_limit;
        auto act_fn = [&](float gv, float uv) -> float {
            gv *= sg;
            uv *= su;
            if (lim > 0.0f) {
                gv = fminf(gv, lim);
                uv = fminf(fmaxf(uv, -lim), lim);
            }
            return q4x_silu(gv) * uv;
        };
        q4_sync(it);
        float * const smOut = reinterpret_cast<float *>(lds);  // 32 * 64 * 4 = 8192B <= 2 * STG_B (23040B)
        auto store_j = [&](int nc, float cg0, float cg1, float cg2, float cg3,
                           float cu0, float cu1, float cu2, float cu3) {
            if (nc >= nc_sub) return;
            const int c0  = nc + t4 * 2;
            const int c1  = c0 + 1;
            const int lr0 = wm + g;
            const int lr1 = lr0 + 8;
            if (c0 < nc_sub) {
                smOut[c0 * BM + lr0] = act_fn(cg0, cu0);
                smOut[c0 * BM + lr1] = act_fn(cg2, cu2);
            }
            if (c1 < nc_sub) {
                smOut[c1 * BM + lr0] = act_fn(cg1, cu1);
                smOut[c1 * BM + lr1] = act_fn(cg3, cu3);
            }
        };
        store_j(0, g00, g01, g02, g03, u00, u01, u02, u03);
        store_j(8, g10, g11, g12, g13, u10, u11, u12, u13);
        store_j(16, g20, g21, g22, g23, u20, u21, u22, u23);
        store_j(24, g30, g31, g32, g33, u30, u31, u32, u33);
        q4_sync(it);
        const bool full_m = (m0 + BM <= n_out) && (((uintptr_t) a.y & 7u) == 0u) && ((a.ldy & 1) == 0);
        for (int col = warp; col < nc_sub; col += 4) {
            const int32_t sl = slot_c[col];
            if (sl < 0) continue;
            if (full_m) {
                reinterpret_cast<float2 *>(a.y + (size_t) sl * (size_t) a.ldy + (size_t) m0)[lane] =
                    reinterpret_cast<const float2 *>(smOut + col * BM)[lane];
            } else {
                const float * const src_c = smOut + col * BM;
                float * const       dst_c = a.y + (size_t) sl * (size_t) a.ldy + (size_t) m0;
                if (m0 + lane < n_out) dst_c[lane] = src_c[lane];
                if (m0 + lane + 32 < n_out) dst_c[lane + 32] = src_c[lane + 32];
            }
        }
        if (c_base + BN < ncol) q4_sync(it);
    }
}

Q4_DEV uint16_t q4p_f32_to_bf16_rne(float v) {
    const uint32_t u = q4_as_u32(v);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (r >> 16);
}

// High-throughput BM=128, NT=256 Q4_0 IMMA down projection specialized for nb == 6 (n_in == 192, row_bytes == 108):
// halves CTAs and X reads vs BM=64, coalesced 13.8 KiB linear W load into 41.4 KiB SMEM (2 CTAs/SM), optional BF16 lane!
template <int NT>
Q4_DEV void q4k_pftc_q4_0_imma_down_nb6(const q4_item & it, unsigned char * lds, const q4a_pftc_q4_imma a) {
    static_assert(NT == 256, "q4k_pftc_q4_0_imma_down_nb6: NT must be 256");
    constexpr int BM  = 128;
    constexpr int BN  = 32;
    constexpr int STR = 32;

    const int ti = it.by();
    if (a.tiles == nullptr || ti >= a.n_tiles) return;
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.T_slots || ncol <= 0 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T_slots) return;

    const uint8_t * const base_d = q4d_expert(a.w_g, e);
    if (base_d == nullptr) return;

    const int tid   = it.tid();
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int m0    = it.bx() * BM;
    const int n_out = a.w_g.n_out;
    const int wm    = warp * 16;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    uint8_t * const  smW_all   = lds;                                               // 6 * 128 * 32 = 24576B
    float * const    smWd_all  = reinterpret_cast<float *>(smW_all + 6 * BM * STR); // 6 * 128 * 4  =  3072B
    uint8_t * const  smXh_all  = reinterpret_cast<uint8_t *>(smWd_all + 6 * BM);    // max(13824, 8192) = 13824B
    float * const    smXdh_all = reinterpret_cast<float *>(smXh_all + 13824);       // 6 * 32 * 4   =   768B
    int32_t * const  sc_fast   = reinterpret_cast<int32_t *>(smXdh_all + 6 * BN);   // 32 * 4       =   128B (total 42368B)
    uint32_t * const sm_raw    = reinterpret_cast<uint32_t *>(smXh_all);

    const int valid_rows = (n_out - m0) < BM ? (n_out - m0) : BM;
    const int tot_u32    = (valid_rows > 0) ? (valid_rows * 27) : 0;
    const uint32_t * const g_raw = reinterpret_cast<const uint32_t *>(base_d + (uint64_t) m0 * 108u);
    for (int wi = tid; wi < tot_u32; wi += NT) {
        sm_raw[wi] = g_raw[wi];
    }
    q4_sync(it);

    const uint8_t * const raw_b = reinterpret_cast<const uint8_t *>(sm_raw);
    for (int bi = tid; bi < 6 * BM; bi += NT) {
        const int rr  = bi / 6;
        const int bl  = bi - rr * 6;
        const int swz = ((rr >> 2) & 1) << 4;
        uint8_t * const dst_w = smW_all + (bl * BM + rr) * STR;
        if (rr < valid_rows) {
            float sc = 0.0f;
            q4p_load_q4_0_to_s8_swz(raw_b + rr * 108 + bl * 18, dst_w, swz, sc);
            smWd_all[bl * BM + rr] = sc;
        } else {
            *reinterpret_cast<int4 *>(dst_w + 0)  = zero4;
            *reinterpret_cast<int4 *>(dst_w + 16) = zero4;
            smWd_all[bl * BM + rr]                = 0.0f;
        }
    }
    q4_sync(it);

    const int g_swz0 = ((g >> 2) & 1) << 4;
    const int g_swz1 = 16 ^ g_swz0;
    for (int c_base = 0; c_base < ncol; c_base += BN) {
        const int nc_sub = (ncol - c_base) < BN ? (ncol - c_base) : BN;
        if (tid < BN) {
            const int     t      = col0 + c_base + tid;
            const int32_t raw_sl = (tid < nc_sub && t >= 0 && t < a.T_slots) ? a.cols[t] : -1;
            sc_fast[tid] = (raw_sl >= 0 && raw_sl < a.T_slots && (a.max_x_rows <= 0 || raw_sl < a.max_x_rows))
                               ? raw_sl
                               : -1;
        }
        q4_sync(it);

        for (int idx = tid; idx < 384; idx += NT) {
            const int col = idx / 12;
            const int rem = idx - col * 12;
            const int bl  = rem >> 1;
            const int hf  = rem & 1;
            if (col < nc_sub) {
                const int32_t  sl  = sc_fast[col];
                const bool     ok  = (sl >= 0);
                const void *   src = ok ? (a.xq + (size_t) sl * 192u + (size_t) bl * 32u + (size_t) (hf << 4)) : a.xq;
                const int      swz = (hf ^ ((col >> 2) & 1)) << 4;
                const unsigned dst = (unsigned) __cvta_generic_to_shared(smXh_all + (bl * BN + col) * STR + swz);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (tid < 6 * BN) {
            const int col = tid / 6;
            const int bl  = tid - col * 6;
            const int32_t sl = (col < nc_sub) ? sc_fast[col] : -1;
            smXdh_all[bl * BN + col] = (sl >= 0) ? a.xd[(size_t) sl * 6u + (size_t) bl] : 0.0f;
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);

        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
        float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
        float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
        for (int bl = 0; bl < 6; ++bl) {
            const uint8_t * const sw = smW_all + bl * BM * STR;
            const uint8_t * const sx = smXh_all + bl * BN * STR;
            const float * const   sd = smWd_all + bl * BM;
            const float * const   xd = smXdh_all + bl * BN;
            const uint32_t a0  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
            const uint32_t a1  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
            const uint32_t a2  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
            const uint32_t a3  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
            const float    wd0 = sd[wm + g], wd1 = sd[wm + g + 8];
            auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
                if (nc >= nc_sub) return;
                const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz0 + t4 * 4);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz1 + t4 * 4);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
                const float xh0 = xd[nc + t4 * 2 + 0], xh1 = xd[nc + t4 * 2 + 1];
                c0 = q4_fma(wd0 * xh0, (float) d0, c0);
                c1 = q4_fma(wd0 * xh1, (float) d1, c1);
                c2 = q4_fma(wd1 * xh0, (float) d2, c2);
                c3 = q4_fma(wd1 * xh1, (float) d3, c3);
            };
            step_j(0, acc00, acc01, acc02, acc03);
            step_j(8, acc10, acc11, acc12, acc13);
            step_j(16, acc20, acc21, acc22, acc23);
            step_j(24, acc30, acc31, acc32, acc33);
        }
        const int   r0 = m0 + wm + g;
        const int   r1 = r0 + 8;
        const float sc = a.scale_g;
        if (a.y_bf16 != nullptr) {
            q4_sync(it);
            uint16_t * const smOut = reinterpret_cast<uint16_t *>(smXh_all);
            auto stage_j = [&](int nc, float c0, float c1, float c2, float c3) {
                if (nc >= nc_sub) return;
                const int col_a = nc + t4 * 2;
                const int col_b = col_a + 1;
                const int lr0   = wm + g;
                const int lr1   = lr0 + 8;
                if (col_a < nc_sub) {
                    smOut[col_a * BM + lr0] = q4p_f32_to_bf16_rne(c0 * sc);
                    smOut[col_a * BM + lr1] = q4p_f32_to_bf16_rne(c2 * sc);
                }
                if (col_b < nc_sub) {
                    smOut[col_b * BM + lr0] = q4p_f32_to_bf16_rne(c1 * sc);
                    smOut[col_b * BM + lr1] = q4p_f32_to_bf16_rne(c3 * sc);
                }
            };
            stage_j(0, acc00, acc01, acc02, acc03);
            stage_j(8, acc10, acc11, acc12, acc13);
            stage_j(16, acc20, acc21, acc22, acc23);
            stage_j(24, acc30, acc31, acc32, acc33);
            q4_sync(it);
            const bool full_m = (m0 + BM <= n_out) && (((uintptr_t) a.y_bf16 & 7u) == 0u) && ((a.ldy & 3) == 0);
            for (int col = warp; col < nc_sub; col += 8) {
                const int32_t sl = sc_fast[col];
                if (sl < 0) continue;
                if (full_m) {
                    reinterpret_cast<uint2 *>(a.y_bf16 + (size_t) sl * (size_t) a.ldy + (size_t) m0)[lane] =
                        reinterpret_cast<const uint2 *>(smOut + col * BM)[lane];
                } else {
                    const uint16_t * const src_c = smOut + col * BM;
                    uint16_t * const       dst_c = a.y_bf16 + (size_t) sl * (size_t) a.ldy + (size_t) m0;
                    for (int rr = lane; rr < BM; rr += 32) {
                        if (m0 + rr < n_out) dst_c[rr] = src_c[rr];
                    }
                }
            }
        } else {
            auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
                if (nc >= nc_sub) return;
                const int     col_a = nc + t4 * 2;
                const int     col_b = col_a + 1;
                const int32_t sl0   = (col_a < nc_sub) ? sc_fast[col_a] : -1;
                const int32_t sl1   = (col_b < nc_sub) ? sc_fast[col_b] : -1;
                if (r0 < n_out) {
                    if (sl0 >= 0) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r0] = c0 * sc;
                    if (sl1 >= 0) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r0] = c1 * sc;
                }
                if (r1 < n_out) {
                    if (sl0 >= 0) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r1] = c2 * sc;
                    if (sl1 >= 0) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r1] = c3 * sc;
                }
            };
            store_j(0, acc00, acc01, acc02, acc03);
            store_j(8, acc10, acc11, acc12, acc13);
            store_j(16, acc20, acc21, acc22, acc23);
            store_j(24, acc30, acc31, acc32, acc33);
        }
        if (c_base + BN < ncol) q4_sync(it);
    }
}

// 100% deterministic Q4_0 IMMA down projection writing directly to per-slot lane buffer (zero atomicAdd!).
template <int NT>
Q4_DEV void q4k_pftc_q4_0_imma_down(const q4_item & it, unsigned char * lds, const q4a_pftc_q4_imma a) {
    static_assert(NT == 128, "q4k_pftc_q4_0_imma_down: NT must be 128");
    constexpr int BM    = 64;
    constexpr int BN    = 32;
    constexpr int KB    = 2;     // BK = 64 = 2 x Q4_0 blocks per stage
    constexpr int STR   = 32;
    constexpr int STG_B = KB * (BM * STR + BN * STR + (BM + BN) * (int) sizeof(float));  // 6912 B/stage (13.5 KiB x2)

    const int ti = it.by();
    if (a.tiles == nullptr || ti >= a.n_tiles) return;
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.T_slots || ncol <= 0 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T_slots) return;

    const uint8_t * const base_d = q4d_expert(a.w_g, e);
    if (base_d == nullptr) return;

    const int tid   = it.tid();
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int m0    = it.bx() * BM;
    const int n_out = a.w_g.n_out;
    const int n_in  = a.w_g.n_in;
    const int nb    = n_in >> 5;
    const int wm    = warp * 16;

    int32_t * const slot_c = reinterpret_cast<int32_t *>(lds + 2 * STG_B);
    const int4      zero4  = make_int4(0, 0, 0, 0);

    const int n_loc_x = tid >> 2;
    const int c16_x   = tid & 3;
    const int bl_x    = c16_x >> 1;
    const int hf_x    = c16_x & 1;

    const int r_loc_w = tid >> 1;
    const int bl_w    = tid & 1;
    const int r_g_w   = m0 + r_loc_w;
    const uint8_t * const w_row_ptr = (r_g_w < n_out) ? (base_d + (uint64_t) r_g_w * a.w_g.row_bytes) : nullptr;

    // Fast path for nb == 6 (n_in == 192, e.g. TP=8 Hy4 MoE down): 64 rows x 108B = 6912B = 1728 uint32s
    // loaded in ONE 100%-coalesced linear DRAM pass, unpacked into SMEM once and reused across all c_base tiles!
    if (nb == 6 && a.w_g.row_bytes == 108u && (((uintptr_t) base_d & 3u) == 0u)) {
        uint8_t * const  smW_all  = lds;                                                    // 6 * 64 * 32 = 12288B
        float * const    smWd_all = reinterpret_cast<float *>(smW_all + 6 * BM * STR);      // 6 * 64 * 4  =  1536B
        uint8_t * const  smXh_all = reinterpret_cast<uint8_t *>(smWd_all + 6 * BM);         // 6 * 32 * 32 =  6144B (also holds 6912B raw!)
        float * const    smXdh_all = reinterpret_cast<float *>(smXh_all + 6912);            // 6 * 32 * 4  =   768B
        int32_t * const  sc_fast  = reinterpret_cast<int32_t *>(smXdh_all + 6 * BN);        // 32 * 4      =   128B (total 21632B < 27776B)
        uint32_t * const sm_raw   = reinterpret_cast<uint32_t *>(smXh_all);

        const int valid_rows = (n_out - m0) < BM ? (n_out - m0) : BM;
        const int tot_u32    = (valid_rows > 0) ? (valid_rows * 27) : 0;
        const uint32_t * const g_raw = reinterpret_cast<const uint32_t *>(base_d + (uint64_t) m0 * 108u);
        for (int wi = tid; wi < tot_u32; wi += NT) {
            sm_raw[wi] = g_raw[wi];
        }
        q4_sync(it);

        // Unpack all 6 blocks x 64 rows = 384 blocks from SMEM (3 passes of 128 threads, zero global reads!).
        const uint8_t * const raw_b = reinterpret_cast<const uint8_t *>(sm_raw);
        for (int bi = tid; bi < 6 * BM; bi += NT) {
            const int rr  = bi / 6;
            const int bl  = bi - rr * 6;
            const int swz = ((rr >> 2) & 1) << 4;
            uint8_t * const dst_w = smW_all + (bl * BM + rr) * STR;
            if (rr < valid_rows) {
                float sc = 0.0f;
                q4p_load_q4_0_to_s8_swz(raw_b + rr * 108 + bl * 18, dst_w, swz, sc);
                smWd_all[bl * BM + rr] = sc;
            } else {
                *reinterpret_cast<int4 *>(dst_w + 0)  = zero4;
                *reinterpret_cast<int4 *>(dst_w + 16) = zero4;
                smWd_all[bl * BM + rr]                = 0.0f;
            }
        }
        q4_sync(it);

        const int g_swz0 = ((g >> 2) & 1) << 4;
        const int g_swz1 = 16 ^ g_swz0;
        for (int c_base = 0; c_base < ncol; c_base += BN) {
            const int nc_sub = (ncol - c_base) < BN ? (ncol - c_base) : BN;
            if (tid < BN) {
                const int     t      = col0 + c_base + tid;
                const int32_t raw_sl = (tid < nc_sub && t >= 0 && t < a.T_slots && a.cols != nullptr) ? a.cols[t] : -1;
                sc_fast[tid] = (raw_sl >= 0 && raw_sl < a.T_slots && (a.max_x_rows <= 0 || raw_sl < a.max_x_rows))
                                   ? raw_sl
                                   : -1;
            }
            q4_sync(it);

            // Load all 6 x BN=32 x 32B = 384 x 16B X chunks via cp.async (3 passes of 128 threads).
            Q4_UNROLL
            for (int xp = 0; xp < 3; ++xp) {
                const int idx = xp * NT + tid;
                const int col = idx / 12;
                const int rem = idx - col * 12;
                const int bl  = rem >> 1;
                const int hf  = rem & 1;
                if (col < nc_sub) {
                    const int32_t  sl  = sc_fast[col];
                    const bool     ok  = (sl >= 0 && sl < a.T_slots);
                    const void *   src = ok ? (a.xq + (size_t) sl * 192u + (size_t) bl * 32u + (size_t) (hf << 4)) : a.xq;
                    const int      swz = (hf ^ ((col >> 2) & 1)) << 4;
                    const unsigned dst = (unsigned) __cvta_generic_to_shared(smXh_all + (bl * BN + col) * STR + swz);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            for (int di = tid; di < 6 * BN; di += NT) {
                const int col = di / 6;
                const int bl  = di - col * 6;
                const int32_t sl = (col < nc_sub) ? sc_fast[col] : -1;
                smXdh_all[bl * BN + col] = (sl >= 0 && sl < a.T_slots) ? a.xd[(size_t) sl * 6u + (size_t) bl] : 0.0f;
            }
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);

            float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
            float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
            float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
            float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
            for (int bl = 0; bl < 6; ++bl) {
                const uint8_t * const sw = smW_all + bl * BM * STR;
                const uint8_t * const sx = smXh_all + bl * BN * STR;
                const float * const   sd = smWd_all + bl * BM;
                const float * const   xd = smXdh_all + bl * BN;
                const uint32_t a0  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
                const uint32_t a1  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
                const uint32_t a2  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
                const uint32_t a3  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
                const float    wd0 = sd[wm + g], wd1 = sd[wm + g + 8];
                auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
                    if (nc >= nc_sub) return;
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz0 + t4 * 4);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz1 + t4 * 4);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
                    const float xh0 = xd[nc + t4 * 2 + 0], xh1 = xd[nc + t4 * 2 + 1];
                    c0 = q4_fma(wd0 * xh0, (float) d0, c0);
                    c1 = q4_fma(wd0 * xh1, (float) d1, c1);
                    c2 = q4_fma(wd1 * xh0, (float) d2, c2);
                    c3 = q4_fma(wd1 * xh1, (float) d3, c3);
                };
                step_j(0, acc00, acc01, acc02, acc03);
                step_j(8, acc10, acc11, acc12, acc13);
                step_j(16, acc20, acc21, acc22, acc23);
                step_j(24, acc30, acc31, acc32, acc33);
            }
            const int   r0 = m0 + wm + g;
            const int   r1 = r0 + 8;
            const float sc = a.scale_g;
            auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
                if (nc >= nc_sub) return;
                const int     col_a = nc + t4 * 2;
                const int     col_b = col_a + 1;
                const int32_t sl0   = (col_a < nc_sub) ? sc_fast[col_a] : -1;
                const int32_t sl1   = (col_b < nc_sub) ? sc_fast[col_b] : -1;
                if (a.y_bf16 != nullptr) {
                    if (r0 < n_out) {
                        if (sl0 >= 0 && sl0 < a.T_slots) a.y_bf16[(size_t) sl0 * (size_t) a.ldy + (size_t) r0] = q4p_f32_to_bf16_rne(c0 * sc);
                        if (sl1 >= 0 && sl1 < a.T_slots) a.y_bf16[(size_t) sl1 * (size_t) a.ldy + (size_t) r0] = q4p_f32_to_bf16_rne(c1 * sc);
                    }
                    if (r1 < n_out) {
                        if (sl0 >= 0 && sl0 < a.T_slots) a.y_bf16[(size_t) sl0 * (size_t) a.ldy + (size_t) r1] = q4p_f32_to_bf16_rne(c2 * sc);
                        if (sl1 >= 0 && sl1 < a.T_slots) a.y_bf16[(size_t) sl1 * (size_t) a.ldy + (size_t) r1] = q4p_f32_to_bf16_rne(c3 * sc);
                    }
                } else {
                    if (r0 < n_out) {
                        if (sl0 >= 0 && sl0 < a.T_slots) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r0] = c0 * sc;
                        if (sl1 >= 0 && sl1 < a.T_slots) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r0] = c1 * sc;
                    }
                    if (r1 < n_out) {
                        if (sl0 >= 0 && sl0 < a.T_slots) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r1] = c2 * sc;
                        if (sl1 >= 0 && sl1 < a.T_slots) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r1] = c3 * sc;
                    }
                }
            };
            store_j(0, acc00, acc01, acc02, acc03);
            store_j(8, acc10, acc11, acc12, acc13);
            store_j(16, acc20, acc21, acc22, acc23);
            store_j(24, acc30, acc31, acc32, acc33);
            if (c_base + BN < ncol) q4_sync(it);
        }
        return;
    }

    for (int c_base = 0; c_base < ncol; c_base += BN) {
        const int nc_sub = (ncol - c_base) < BN ? (ncol - c_base) : BN;
        if (tid < BN) {
            const int     t      = col0 + c_base + tid;
            const int32_t raw_sl = (tid < nc_sub && t >= 0 && t < a.T_slots) ? a.cols[t] : -1;
            slot_c[tid] = (raw_sl >= 0 && raw_sl < a.T_slots && (a.max_x_rows <= 0 || raw_sl < a.max_x_rows))
                              ? raw_sl
                              : -1;
        }
        q4_sync(it);

        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
        float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
        float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

        const int32_t sl_x = slot_c[n_loc_x];
        const int32_t sl_d = (tid < 64) ? slot_c[tid >> 1] : -1;

        auto load_stage = [&](int st, int kb0) {
            uint8_t * const smW   = lds + st * STG_B;
            uint8_t * const smXh  = smW + KB * BM * STR;
            float * const   smWd  = reinterpret_cast<float *>(smXh + KB * BN * STR);
            float * const   smXdh = smWd + KB * BM;

            if (n_loc_x < nc_sub) {
                const int      kb  = kb0 + bl_x;
                const bool     ok  = (sl_x >= 0) && (kb < nb);
                const void *   src = ok ? (a.xq + (size_t) sl_x * (size_t) n_in + (size_t) kb * 32u + (size_t) (hf_x << 4)) : a.xq;
                const int      swz = (hf_x ^ ((n_loc_x >> 2) & 1)) << 4;
                const unsigned dst = (unsigned) __cvta_generic_to_shared(smXh + (bl_x * BN + n_loc_x) * STR + swz);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int kb = kb0 + bl_w;
            const int w_swz = ((r_loc_w >> 2) & 1) << 4;
            uint8_t * const dst_w = smW + (bl_w * BM + r_loc_w) * STR;
            if (w_row_ptr != nullptr && kb < nb) {
                float sc = 0.0f;
                q4p_load_q4_0_to_s8_swz(w_row_ptr + (uint64_t) kb * 18u, dst_w, w_swz, sc);
                smWd[bl_w * BM + r_loc_w] = sc;
            } else {
                *reinterpret_cast<int4 *>(dst_w + 0)  = zero4;
                *reinterpret_cast<int4 *>(dst_w + 16) = zero4;
                smWd[bl_w * BM + r_loc_w]             = 0.0f;
            }
            if (tid < 64) {
                const int col_d = tid >> 1;
                const int bl_d  = tid & 1;
                const int kb_d  = kb0 + bl_d;
                smXdh[bl_d * BN + col_d] = (sl_d >= 0 && kb_d < nb) ? a.xd[(size_t) sl_d * (size_t) nb + (size_t) kb_d] : 0.0f;
            }
        };

        if (nb > 0) {
            load_stage(0, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);
        }

        for (int kb0 = 0, step = 0; kb0 < nb; kb0 += KB, ++step) {
            const int st      = step & 1;
            const int next_kb = kb0 + KB;
            if (next_kb < nb) load_stage(st ^ 1, next_kb);

            const uint8_t * const smW   = lds + st * STG_B;
            const uint8_t * const smXh  = smW + KB * BM * STR;
            const float * const   smWd  = reinterpret_cast<const float *>(smXh + KB * BN * STR);
            const float * const   smXdh = smWd + KB * BM;

            const int g_swz0 = ((g >> 2) & 1) << 4;
            const int g_swz1 = 16 ^ g_swz0;
            const int bl_lim = (nb - kb0) < KB ? (nb - kb0) : KB;
            for (int bl = 0; bl < bl_lim; ++bl) {
                const uint8_t * const sw = smW + bl * BM * STR;
                const uint8_t * const sx = smXh + bl * BN * STR;
                const float * const   sd = smWd + bl * BM;
                const float * const   xd = smXdh + bl * BN;

                const uint32_t a0  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
                const uint32_t a1  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
                const uint32_t a2  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
                const uint32_t a3  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
                const float    wd0 = sd[wm + g], wd1 = sd[wm + g + 8];

                auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
                    if (nc >= nc_sub) return;
                    const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz0 + t4 * 4);
                    const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz1 + t4 * 4);
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
                    const float xh0 = xd[nc + t4 * 2 + 0], xh1 = xd[nc + t4 * 2 + 1];
                    c0 = q4_fma(wd0 * xh0, (float) d0, c0);
                    c1 = q4_fma(wd0 * xh1, (float) d1, c1);
                    c2 = q4_fma(wd1 * xh0, (float) d2, c2);
                    c3 = q4_fma(wd1 * xh1, (float) d3, c3);
                };
                step_j(0, acc00, acc01, acc02, acc03);
                step_j(8, acc10, acc11, acc12, acc13);
                step_j(16, acc20, acc21, acc22, acc23);
                step_j(24, acc30, acc31, acc32, acc33);
            }
            if (next_kb < nb) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                q4_sync(it);
            }
        }

        const int   r0 = m0 + wm + g;
        const int   r1 = r0 + 8;
        const float sc = a.scale_g;
        auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
            if (nc >= nc_sub) return;
            const int     col_a = nc + t4 * 2;
            const int     col_b = col_a + 1;
            const int32_t sl0   = (col_a < nc_sub) ? slot_c[col_a] : -1;
            const int32_t sl1   = (col_b < nc_sub) ? slot_c[col_b] : -1;
            if (a.y_bf16 != nullptr) {
                if (r0 < n_out) {
                    if (sl0 >= 0) a.y_bf16[(size_t) sl0 * (size_t) a.ldy + (size_t) r0] = q4p_f32_to_bf16_rne(c0 * sc);
                    if (sl1 >= 0) a.y_bf16[(size_t) sl1 * (size_t) a.ldy + (size_t) r0] = q4p_f32_to_bf16_rne(c1 * sc);
                }
                if (r1 < n_out) {
                    if (sl0 >= 0) a.y_bf16[(size_t) sl0 * (size_t) a.ldy + (size_t) r1] = q4p_f32_to_bf16_rne(c2 * sc);
                    if (sl1 >= 0) a.y_bf16[(size_t) sl1 * (size_t) a.ldy + (size_t) r1] = q4p_f32_to_bf16_rne(c3 * sc);
                }
            } else {
                if (r0 < n_out) {
                    if (sl0 >= 0) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r0] = c0 * sc;
                    if (sl1 >= 0) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r0] = c1 * sc;
                }
                if (r1 < n_out) {
                    if (sl0 >= 0) a.y[(size_t) sl0 * (size_t) a.ldy + (size_t) r1] = c2 * sc;
                    if (sl1 >= 0) a.y[(size_t) sl1 * (size_t) a.ldy + (size_t) r1] = c3 * sc;
                }
            }
        };
        store_j(0, acc00, acc01, acc02, acc03);
        store_j(8, acc10, acc11, acc12, acc13);
        store_j(16, acc20, acc21, acc22, acc23);
        store_j(24, acc30, acc31, acc32, acc33);
        if (c_base + BN < ncol) q4_sync(it);
    }
}
#endif


// Stage-1 cooperative FP32 -> Q8_1 pre-quantizer for RDNA dp4a grouped MoE prefill.
// Grid: (n_xr, 1, 1), block: 256 (8 threads per 32-element sub-block, 32 sub-blocks per pass).
template <int NT>
Q4_DEV void q4k_pftc_x_to_q8p1(const q4_item & it, const float * x, int32_t ldx, int32_t n_in, int32_t n_xr,
                               int * xq, float * xd) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_pftc_x_to_q8p1: NT is 256");
    const int xr = it.bx();
    if (xr >= n_xr) return;
    const int nb   = n_in >> 5;
    const int u0   = it.tid() >> 3;  // 0..31
    const int l8   = it.tid() & 7;   // 0..7 (4 floats each)
    const float * const xrow = x + (int64_t) xr * ldx;
    int * const         qrow = xq + (int64_t) xr * (n_in >> 2);
    float * const       drow = xd + (int64_t) xr * nb;
    const bool          al16 = (((uintptr_t) xrow) & 15u) == 0u;
    for (int b0 = 0; b0 < nb; b0 += (NT >> 3)) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            const float * xp = xrow + (size_t) (u * 32 + l8 * 4);
            if (al16) {
                const q4f_w4 v = q4f_ld16(xp);
                x0 = q4_as_f32(v.v[0]); x1 = q4_as_f32(v.v[1]);
                x2 = q4_as_f32(v.v[2]); x3 = q4_as_f32(v.v[3]);
            } else {
                x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
            }
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        const float d   = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q0 = (int) q4_rintf(x0 * inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
        int q1 = (int) q4_rintf(x1 * inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
        int q2 = (int) q4_rintf(x2 * inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
        int q3 = (int) q4_rintf(x3 * inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
        if (active) {
            qrow[8 * u + l8] = (int) (((uint32_t) (q0 & 0xff)) |
                                      (((uint32_t) (q1 & 0xff)) << 8) |
                                      (((uint32_t) (q2 & 0xff)) << 16) |
                                      (((uint32_t) (q3 & 0xff)) << 24));
            if (l8 == 0) drow[u] = d;
        }
    }
#else
    (void) it; (void) x; (void) ldx; (void) n_in; (void) n_xr; (void) xq; (void) xd;
#endif
}

// Coalesced 8-lanes-per-row (32 rows/WG, 4 consecutive rows/wave32) RDNA int8 dp4a grouped MoE prefill
// for tiles with 1 <= ncol <= 32 on IQ1_S / IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S.
// Reads pre-quantized Q8_1 activations (zero per-WG re-quantization!), keeps full LUT tables in LDS
// (total <= 17.5 KiB -> 3 WGs/CU), and streams weights at full coalesced DRAM bandwidth.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_dp4a_rdna(const q4_item & it, const q4a_pf_tc & a) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_pf_tc_dp4a_rdna: NT is 256");
    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles || a.xq == nullptr || a.xd == nullptr) return;
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.mm.T || ncol <= 0 || ncol > 16 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) return;
    if (ti > 0 && (int) a.mm.tiles[3 * (ti - 1) + 0] == e) return;

    const uint8_t * const base = q4d_expert(a.mm.w, e);
    if (base == nullptr) return;
    const int n     = a.mm.w.n_in;
    const int n_out = a.mm.w.n_out;
    const int nb    = n >> 5;
    const int ldqi  = n >> 2;
    const int x_div = a.x_div > 1 ? a.x_div : 1;
    const int tid   = it.tid();

    __shared__ int32_t  s_slot[16];
    __shared__ int32_t  s_xr[16];
    __shared__ int      s_xq[16][64];  // 16 tokens x 8 sub-blocks x 8 ints (4 KiB)
    __shared__ float    s_xd[16][8];   // 16 tokens x 8 sub-blocks (512 B)
    __shared__ uint32_t s_tp[TYPE == q4::T_IQ1_S ? 2048 : 1];
    __shared__ uint64_t s_g256[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    __shared__ uint64_t s_g1024[TYPE == q4::T_IQ2_S ? 1024 : 1];
    __shared__ uint32_t s_g3_256[TYPE == q4::T_IQ3_XXS ? 256 : 1];
    __shared__ uint32_t s_g3_512[TYPE == q4::T_IQ3_S ? 512 : 1];

    if (tid < 16) {
        const int     t        = col0 + tid;
        const int32_t raw_sl   = (tid < ncol && t >= 0 && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t slot_lim = (a.mm.max_slots > 0) ? a.mm.max_slots : a.mm.T;
        const int32_t sl       = (raw_sl >= 0 && raw_sl < slot_lim) ? raw_sl : -1;
        const int32_t raw_xr   = (sl >= 0) ? (x_div > 1 ? (sl / x_div) : sl) : -1;
        const int32_t xr       = (raw_xr >= 0 && (a.max_x_rows <= 0 || raw_xr < a.max_x_rows)) ? raw_xr : -1;
        s_slot[tid]            = (xr >= 0) ? sl : -1;
        s_xr[tid]              = xr;
    }
    if constexpr (TYPE == q4::T_IQ1_S) {
        for (int i = tid; i < 2048; i += NT) s_tp[i] = mq::packed.ternaryPairs[i];
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        s_g256[tid] = mq::grids.twoRows256[tid];
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        for (int i = tid; i < 1024; i += NT) s_g1024[i] = mq::grids.twoRows1024[i];
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        s_g3_256[tid] = mq::grids.threeRows256[tid];
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        s_g3_512[tid]       = mq::grids.threeRows512[tid];
        s_g3_512[tid + 256] = mq::grids.threeRows512[tid + 256];
    }
    q4_sync(it);

    const int             r    = it.bx() * 32 + (tid >> 3);
    const int             ib   = tid & 7;  // 0..7
    const bool            w_ok = (r < n_out);
    const uint8_t * const wrow = w_ok ? (base + (uint64_t) r * a.mm.w.row_bytes) : base;

    const int     l_ci  = tid >> 4;  // 0..15
    const int     l_v4  = tid & 15;  // 0..15 (4 ints = 16 bytes each -> 64 ints/token!)
    const int32_t xr_lo = s_xr[l_ci];

    float acc[16];
    Q4_UNROLL
    for (int ci = 0; ci < 16; ++ci) acc[ci] = 0.0f;

    auto ld_u32 = [](const uint8_t * ptr) -> uint32_t {
        uint32_t v;
        __builtin_memcpy(&v, ptr, 4);
        return v;
    };
    auto ld_u16 = [](const uint8_t * ptr) -> uint16_t {
        uint16_t v;
        __builtin_memcpy(&v, ptr, 2);
        return v;
    };

    const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
    for (int k0 = 0; k0 < n; k0 += 256) {
        const int sb = k0 >> 8;
        // Stage pre-quantized Q8_1 tokens into LDS via 128-bit coalesced loads (ZERO quantization math!).
        if (l_ci < ncol && xr_lo >= 0) {
            q4f_st16(s_xq[l_ci] + l_v4 * 4, q4f_ld16(a.xq + (int64_t) xr_lo * ldqi + sb * 64 + l_v4 * 4));
            if (l_v4 < 8) s_xd[l_ci][l_v4] = a.xd[(int64_t) xr_lo * nb + sb * 8 + l_v4];
        } else if (l_ci < ncol) {
            q4f_st16(s_xq[l_ci] + l_v4 * 4, z4);
            if (l_v4 < 8) s_xd[l_ci][l_v4] = 0.0f;
        }

        q4_sync(it);

        if (w_ok) {
            int   c[8];
            float sc0 = 0.0f;
            float sc1 = 0.0f;
            if constexpr (TYPE == q4::T_IQ1_S) {
                const uint8_t * b   = wrow + (uint64_t) sb * 50u;
                const float     d   = q4_f16_to_f32(ld_u16(b));
                const uint32_t  h   = ld_u16(b + 34 + 2 * ib);
                sc0                 = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * 0.125f;
                const bool      neg = (h & 0x8000u) != 0u;
                const uint32_t  idx = ld_u32(b + 2 + 4 * ib);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g = s_tp[((idx >> (8 * l)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8)];
                    c[2 * l]         = (int) q4f_iq1_codes((g << 3) & 0x78787878u, neg);
                    c[2 * l + 1]     = (int) q4f_iq1_codes((g >> 1) & 0x78787878u, neg);
                }
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                const uint8_t * b   = wrow + (uint64_t) sb * 66u;
                const uint32_t  idx = ld_u32(b + 2 + 8 * ib);
                const uint32_t  aux = ld_u32(b + 6 + 8 * ib);
                sc0                 = q4_f16_to_f32(ld_u16(b)) * (0.5f + (float) (aux >> 28)) * 0.25f;
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g  = s_g256[(idx >> (8 * l)) & 0xffu];
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t sg = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    c[2 * l]          = (int) q4f_signed4((uint32_t) g, sg);
                    c[2 * l + 1]      = (int) q4f_signed4((uint32_t) (g >> 32), sg >> 4);
                }
            } else if constexpr (TYPE == q4::T_IQ2_S) {
                const uint8_t * b   = wrow + (uint64_t) sb * 82u;
                const float     d   = q4_f16_to_f32(ld_u16(b));
                const uint32_t  s   = b[74 + ib];
                const uint32_t  qh  = b[66 + ib];
                sc0                 = d * (0.5f + (float) (s & 15u)) * 0.25f;
                sc1                 = d * (0.5f + (float) (s >> 4)) * 0.25f;
                const uint32_t  idx = ld_u32(b + 2 + 4 * ib);
                const uint32_t  sg  = ld_u32(b + 34 + 4 * ib);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g   = s_g1024[((idx >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u)];
                    const uint32_t sgn = (sg >> (8 * l)) & 0xffu;
                    c[2 * l]           = (int) q4f_signed4((uint32_t) g, sgn);
                    c[2 * l + 1]       = (int) q4f_signed4((uint32_t) (g >> 32), sgn >> 4);
                }
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                const uint8_t * b   = wrow + (uint64_t) sb * 98u;
                const uint32_t  aux = ld_u32(b + 66 + 4 * ib);
                sc0                 = q4_f16_to_f32(ld_u16(b)) * (0.5f + (float) (aux >> 28)) * 0.5f;
                const uint32_t  q0  = ld_u32(b + 2 + 8 * ib);
                const uint32_t  q1  = ld_u32(b + 6 + 8 * ib);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7 = (aux >> (7 * l)) & 127u;
                    const uint32_t sg = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    const uint32_t q  = l < 2 ? q0 : q1;
                    const int      sh = 16 * (l & 1);
                    c[2 * l]          = (int) q4f_signed4(s_g3_256[(q >> sh) & 0xffu], sg);
                    c[2 * l + 1]      = (int) q4f_signed4(s_g3_256[(q >> (sh + 8)) & 0xffu], sg >> 4);
                }
            } else if constexpr (TYPE == q4::T_IQ3_S) {
                const uint8_t * b  = wrow + (uint64_t) sb * 110u;
                const int       pp = ib >> 1;
                const int       tt = ib & 1;
                const uint32_t  s4 = ((uint32_t) b[106 + pp] >> (4 * tt)) & 15u;
                sc0                = q4_f16_to_f32(ld_u16(b)) * (float) (int) (1u + 2u * s4);
                const uint32_t  hb = b[66 + ib];
                const uint32_t  q0 = ld_u32(b + 2 + 8 * ib);
                const uint32_t  q1 = ld_u32(b + 6 + 8 * ib);
                const uint32_t  sg = ld_u32(b + 74 + 4 * ib);
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t q   = l < 2 ? q0 : q1;
                    const int      sh  = 16 * (l & 1);
                    const uint32_t sgn = (sg >> (8 * l)) & 0xffu;
                    const uint32_t i0g = ((q >> sh) & 0xffu) | ((hb << (8 - 2 * l)) & 256u);
                    const uint32_t i1g = ((q >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * l)) & 256u);
                    c[2 * l]           = (int) q4f_signed4(s_g3_512[i0g], sgn);
                    c[2 * l + 1]       = (int) q4f_signed4(s_g3_512[i1g], sgn >> 4);
                }
            }

            for (int ci = 0; ci < ncol; ++ci) {
                const float  xd = s_xd[ci][ib];
                const q4f_w4 q0 = q4f_ld16(s_xq[ci] + 8 * ib);
                const q4f_w4 q1 = q4f_ld16(s_xq[ci] + 8 * ib + 4);
                if constexpr (TYPE == q4::T_IQ2_S) {
                    int id0 = 0, id1 = 0;
                    id0 = q4_dp4a(c[0], (int) q0.v[0], id0);
                    id0 = q4_dp4a(c[1], (int) q0.v[1], id0);
                    id0 = q4_dp4a(c[2], (int) q0.v[2], id0);
                    id0 = q4_dp4a(c[3], (int) q0.v[3], id0);
                    id1 = q4_dp4a(c[4], (int) q1.v[0], id1);
                    id1 = q4_dp4a(c[5], (int) q1.v[1], id1);
                    id1 = q4_dp4a(c[6], (int) q1.v[2], id1);
                    id1 = q4_dp4a(c[7], (int) q1.v[3], id1);
                    acc[ci] = q4_fma(xd, q4_fma(sc0, (float) id0, sc1 * (float) id1), acc[ci]);
                } else {
                    int id = 0;
                    id = q4_dp4a(c[0], (int) q0.v[0], id);
                    id = q4_dp4a(c[1], (int) q0.v[1], id);
                    id = q4_dp4a(c[2], (int) q0.v[2], id);
                    id = q4_dp4a(c[3], (int) q0.v[3], id);
                    id = q4_dp4a(c[4], (int) q1.v[0], id);
                    id = q4_dp4a(c[5], (int) q1.v[1], id);
                    id = q4_dp4a(c[6], (int) q1.v[2], id);
                    id = q4_dp4a(c[7], (int) q1.v[3], id);
                    acc[ci] = q4_fma(xd * sc0, (float) id, acc[ci]);
                }
            }
        }
        if (k0 + 256 < n) q4_sync(it);
    }

    const bool is_f8 = a.is_f8 != 0;
    const bool fsw   = a.fuse_swiglu != 0;
    for (int ci = 0; ci < ncol; ++ci) {
        float sum = acc[ci];
        sum += q4_shfl_xor(it, sum, 4);
        sum += q4_shfl_xor(it, sum, 2);
        sum += q4_shfl_xor(it, sum, 1);
        if (w_ok && ib == 0) {
            const int32_t sl = s_slot[ci];
            if (sl >= 0) {
                if (fsw) {
                    float * dst      = a.mm.y + (int64_t) sl * a.mm.ldy + r;
                    const float gval = *dst;
                    *dst             = q4x_silu(gval) * (is_f8 ? (sum * a.mm.w.scale) : sum);
                } else {
                    q4k_tc_store(a.mm, r, col0 + ci, sum, is_f8);
                }
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// Fused gate + up + SwiGLU grouped MoE WMMA kernel on AMD RDNA3/3.5/4 (BM=64 gate + 64 up rows, BN=64, BK=64):
// reads X_f16 ONCE into LDS, computes gate and up together in registers, and writes silu(gate) * up directly to y.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_wmma_gu(const q4_item & it, unsigned char * lds, const q4a_pf_tc_gu & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert(NT == Q4_PFTC_NT, "q4k_pf_tc_wmma_gu: NT is 256");
    constexpr int BM_GU = 64;
    const int     ti    = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || (a.max_experts > 0 && e >= a.max_experts) || ncol <= 0 || ncol > Q4_PFTC_BN) {
        return;
    }

    const int       tid    = it.tid();
    const int       wrp    = q4_warp_id(it);
    const int       lane   = (int) q4_lane(it);
    const int       row    = lane & 15;
    const int       hi     = lane >> 4;
    const int       row0   = it.bx() * BM_GU;
    const int       n      = a.mm.w.n_in;
    const int       ldk    = a.ldk;
    const uint8_t * base_g = q4d_expert(a.mm.w, e);
    const uint8_t * base_u = q4d_expert(a.w_up, e);
    const int       x_div  = a.x_div > 1 ? a.x_div : 1;

    uint16_t *       sm        = reinterpret_cast<uint16_t *>(lds);
    constexpr size_t SM_U_OFF  = (size_t) BM_GU * Q4_PFTC_BK;
    constexpr size_t SM_B_OFF  = (size_t) (2 * BM_GU) * Q4_PFTC_BK;
    constexpr size_t META_OFF  = (size_t) (2 * BM_GU + Q4_PFTC_BN) * Q4_PFTC_BK * sizeof(uint16_t);
    float *          wr        = reinterpret_cast<float *>(lds + META_OFF);
    float *          inv_wr    = wr + 128;
    float *          inv_cs_c  = inv_wr + 128;
    int32_t *        slot_c    = reinterpret_cast<int32_t *>(inv_cs_c + Q4_PFTC_BN);

    if (tid < Q4_PFTC_BN) {
        const int     t  = col0 + tid;
        const int32_t sl = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        slot_c[tid]      = sl;
        const int32_t xr = (sl >= 0) ? (x_div > 1 ? (sl / x_div) : sl) : -1;
        inv_cs_c[tid]    = xr >= 0 ? a.inv_cs[xr] : 1.0f;
    }

    const int       rl_load = tid >> 1;
    const int       hf_load = tid & 1;
    const bool      is_up   = (rl_load >= BM_GU);
    const int       rl_sub  = rl_load & (BM_GU - 1);
    const uint8_t * base    = is_up ? base_u : base_g;
    const uint64_t  rb      = is_up ? a.w_up.row_bytes : a.mm.w.row_bytes;
    const bool      w_ok    = (row0 + rl_sub < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_sub) * rb) : nullptr;

    if constexpr (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4) {
        if (tid < 128) {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    } else {
        float m = 0.0f;
        if (w_ok) {
            m = q4k_pftc_fast_bound_half<TYPE>(wrow, n, hf_load);
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (hf_load == 0) {
            const int expo  = q4k_f16_expo(q4_max(m, m_other));
            wr[rl_load]     = q4k_pow2(-expo);
            inv_wr[rl_load] = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    const float w_sc  = wr[rl_load];
    const int   w_swz = rl_sub & 7;

    const int     c_load = tid >> 3;
    const int     k_chk  = tid & 7;
    const int     k_vec  = k_chk * 8;
    const int     b_swz0 = (k_chk ^ (c_load & 7)) * 8;
    const int     b_swz1 = (k_chk ^ ((c_load + 32) & 7)) * 8;
    const int32_t sl0    = slot_c[c_load];
    const int32_t sl1    = slot_c[c_load + 32];
    const int32_t xr0    = (sl0 >= 0) ? (x_div > 1 ? (sl0 / x_div) : sl0) : -1;
    const int32_t xr1    = (sl1 >= 0) ? (x_div > 1 ? (sl1 / x_div) : sl1) : -1;
    const q4_v4u  zero4  = {0u, 0u, 0u, 0u};

    q4_v4u xb0 = (xr0 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + k_vec) : zero4;
    q4_v4u xb1 = (xr1 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + k_vec) : zero4;
    q4p_amd_raw<TYPE> rw{};
    if constexpr (q4p_amd_has_prefetch<TYPE>) {
        if (w_ok && hf_load * 32 + 32 <= n) {
            q4p_amd_prefetch32<TYPE>(wrow, hf_load * 32, rw);
        }
    }

    const int  warp_m = wrp >> 1;
    const int  warp_n = wrp & 1;
    const int  r_warp = warp_m * 16;
    const int  c_warp = warp_n * 32;
    const bool w_live = (c_warp < ncol);

    q4_wmma_f8 acc_g0 = q4_wmma_f8{};
    q4_wmma_f8 acc_g1 = q4_wmma_f8{};
    q4_wmma_f8 acc_u0 = q4_wmma_f8{};
    q4_wmma_f8 acc_u1 = q4_wmma_f8{};

    auto store_w_swz = [&](int c_base, const q4_v4u & v0, const q4_v4u & v1, const q4_v4u & v2, const q4_v4u & v3) {
        uint16_t * dst = sm + (size_t) rl_load * Q4_PFTC_BK;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 0) ^ w_swz) * 8)) = v0;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 1) ^ w_swz) * 8)) = v1;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 2) ^ w_swz) * 8)) = v2;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 3) ^ w_swz) * 8)) = v3;
    };

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        const int ks32 = k0 + hf_load * 32;
        const int cb   = hf_load * 4;
        if (w_ok && ks32 + 32 <= n) {
            q4_v4u v[4];
            if constexpr (q4p_amd_has_prefetch<TYPE>) {
                q4p_amd_unpack32<TYPE>(rw, ks32, w_sc, v);
            } else {
                q4p_decode32_amd<TYPE>(wrow, ks32, n, w_sc, v);
            }
            store_w_swz(cb, v[0], v[1], v[2], v[3]);
        } else if (w_ok && ks32 < n) {
            if constexpr (q4d<TYPE>::QK == 1) {
                uint16_t tmp[32];
                q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
                const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
                store_w_swz(cb, t4[0], t4[1], t4[2], t4[3]);
            } else {
                store_w_swz(cb, zero4, zero4, zero4, zero4);
            }
        } else {
            store_w_swz(cb, zero4, zero4, zero4, zero4);
        }
        *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) c_load * Q4_PFTC_BK + b_swz0)        = xb0;
        *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) (c_load + 32) * Q4_PFTC_BK + b_swz1) = xb1;
        q4_sync(it);

        const int kn = k0 + Q4_PFTC_BK;
        if (kn < n) {
            if constexpr (q4p_amd_has_prefetch<TYPE>) {
                if (w_ok && kn + hf_load * 32 + 32 <= n) {
                    q4p_amd_prefetch32<TYPE>(wrow, kn + hf_load * 32, rw);
                }
            }
            xb0 = (xr0 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + kn + k_vec)
                      : zero4;
            xb1 = (xr1 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + kn + k_vec)
                      : zero4;
        }

        if (w_live) {
            const bool do_hi = (c_warp + 16 < ncol);
            Q4_UNROLL_N(1)
            for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
                const q4_wmma_frag af_g = q4p_frag_swz64(sm, r_warp + row, ks, hi);
                const q4_wmma_frag af_u = q4p_frag_swz64(sm + SM_U_OFF, r_warp + row, ks, hi);
                const q4_wmma_frag bf0  = q4p_frag_swz64(sm + SM_B_OFF, c_warp + 0 + row, ks, hi);
                acc_g0                  = q4p_mma_fast(bf0, af_g, acc_g0);
                acc_u0                  = q4p_mma_fast(bf0, af_u, acc_u0);
                if (do_hi) {
                    const q4_wmma_frag bf1 = q4p_frag_swz64(sm + SM_B_OFF, c_warp + 16 + row, ks, hi);
                    acc_g1                 = q4p_mma_fast(bf1, af_g, acc_g1);
                    acc_u1                 = q4p_mma_fast(bf1, af_u, acc_u1);
                }
            }
        }
        if (kn < n) {
            q4_sync(it);
        }
    }

    const int rl = r_warp + row;
    if (w_live && row0 + rl < a.mm.w.n_out) {
        const float iwr_g = inv_wr[rl] * (a.is_f8_g != 0 ? a.mm.w.scale : 1.0f);
        const float iwr_u = inv_wr[BM_GU + rl] * (a.is_f8_u != 0 ? a.w_up.scale : 1.0f);
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int c0 = c_warp + q4p_mma_row(i, hi);
            if (c0 < ncol) {
                const int32_t sl = slot_c[c0];
                if (sl >= 0) {
                    const float ics = inv_cs_c[c0];
                    const float g   = acc_g0[i] * iwr_g * ics;
                    const float u   = acc_u0[i] * iwr_u * ics;
                    a.mm.y[(int64_t) sl * a.mm.ldy + (row0 + rl)] = q4x_silu(g) * u;
                }
            }
            const int c1 = c_warp + 16 + q4p_mma_row(i, hi);
            if (c1 < ncol) {
                const int32_t sl = slot_c[c1];
                if (sl >= 0) {
                    const float ics = inv_cs_c[c1];
                    const float g   = acc_g1[i] * iwr_g * ics;
                    const float u   = acc_u1[i] * iwr_u * ics;
                    a.mm.y[(int64_t) sl * a.mm.ldy + (row0 + rl)] = q4x_silu(g) * u;
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

#if !defined(Q4_GPU_SYCL)
bool q4g_pf_tc_supported();
bool q4g_pf_tc_ampere_enabled();
void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x = false, int32_t x_div = 1,
               bool fuse_swiglu = false, int32_t x_rows = 0, float clamp_limit = 0.0f, bool fuse_sqrelu = false,
               const float * down_wts = nullptr, int32_t down_k0 = 0, int32_t max_experts = 0,
               const int32_t * x_sel = nullptr);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_pf_tc_gu(q4g_stream_t s, const q4a_mm & a, const q4_wdesc & w_up, const q4g_tc_bufs & b,
                  bool reuse_x = false, int32_t x_div = 1, int32_t x_rows = 0, int32_t max_experts = 0);
#endif
void q4g_pf_tc_q4_0_imma_gu(q4g_stream_t s, const q4_wdesc & w_g, const q4_wdesc & w_u, const float * x, int32_t ldx,
                            int32_t x_rows, int32_t x_div, float * out, int32_t ldy, int32_t T_slots,
                            const int32_t * cols, const int32_t * tiles, int32_t n_tiles, float clamp_limit,
                            const q4g_tc_bufs & b, int32_t max_experts = 0);
void q4g_pf_tc_q4_0_imma_down(q4g_stream_t s, const q4_wdesc & w_d, const float * act, int32_t lda, int32_t T_slots,
                              const int32_t * cols, const int32_t * tiles, int32_t n_tiles, const float * down_wts,
                              int32_t down_k0, float * out, int32_t ldo, bool apply_w_scale, const q4g_tc_bufs & b,
                              uint16_t * out_bf16 = nullptr, int32_t max_experts = 0);
void q4g_pf_tc_check();
void q4g_pf_tc_test_set_fail_dev(int dev);
#endif
