// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_mma_amd.h - AMD HIP INT8 WMMA / MFMA prefill GEMM kernels for FITQ 1.0:
//   - q4k_fitq_mma_amd_dense128x128: 128x128x64 cooperative LDS-staged pipelined GEMM with bank-conflict-free swizzle,
//     aspect-adaptive CTA swizzle, zero weight-decode duplication, and fused 4-pass 128-pt output FWHT epilogue.
//   - q4k_fitq_mma_amd_slab128:      128x64x64 cooperative LDS-staged pipelined GEMM for grouped MoE and dense T < 128,
//     supporting shared-input gather (shared_x_div) and fused 128-pt output FWHT epilogue.
//   - q4k_fitq_mma_amd_gemm:         64x64x64 fallback when rot_out != 128 or N % 128 != 0.
// Dispatches to RDNA3/3.5 (gfx11 WMMA), RDNA4 (gfx12 WMMA), CDNA2/3/4 (MFMA), or RDNA2 (dp4a). Zero FP64.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_amd_dec.h"
#include "q4k_fitq_dp4a.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_mma_amd {
    q4a_mm          mm{};
    const int32_t * xq           = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *   x_scale      = nullptr;  // per-row activation scale [rows]
    const int32_t * x_sum        = nullptr;  // per-row exact int8 sum [rows]
    const int32_t * w_i8         = nullptr;  // optional materialized signed int8 weights [N][K / 4] (raw row order)
    float *         part_f32     = nullptr;  // pre-FWHT float buffer [rows][N] (nullptr when direct_out == 1)
    int32_t         t_off        = 0;        // starting token (grouped == 0) or tile (grouped == 1)
    int32_t         t_count      = 0;        // tokens in chunk (grouped == 0) or tiles in batch (grouped == 1)
    int32_t         gm           = 1;        // CTA swizzle strip width
    int32_t         grouped      = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out   = 0;        // 1 = write final output directly (skip finalize)
    int32_t         shared_x_div = 0;        // >0 (grouped only): xq row = mm.cols[c0 + c] / shared_x_div
};

struct q4a_fitq_amd_deq_w {
    q4_wdesc  w{};
    int32_t * w_i8 = nullptr;  // destination signed int8 weights [N][K / 4] (raw row order)
};

Q4_HD size_t q4k_fitq_amd_deq_w_lds() {
    // 16 rows x 256 bytes = 4096 B transpose staging for 100% coalesced 128 B global stores
    return q4k_fitq_align16(16u * 64u * sizeof(int32_t));
}

constexpr int q4k_fitq_amd_nt  = 256;
constexpr int q4k_fitq_amd_bm  = 64;
constexpr int q4k_fitq_amd_bn  = 64;
constexpr int q4k_fitq_amd_bk4 = 16;  // 64 int8 elements = 16 int32 words per K-step
constexpr int q4k_fitq_amd_ld4 = 18;  // padded stride (odd-half banks) for legacy 64x64 kernel

Q4_HD size_t q4k_fitq_mma_amd_lds() {
    return q4k_fitq_align16((size_t) q4k_fitq_amd_bm * (size_t) q4k_fitq_amd_ld4 * sizeof(int32_t)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * (size_t) q4k_fitq_amd_ld4 * sizeof(int32_t)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bm * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * sizeof(float));
}

// 128x64x64 register-WMMA slab LDS: double-buffered xs (2 * 4 KiB = 8 KiB) + plain8 ws_i (8 KiB) = 16 KiB.
// Epilogue reuses the first 8 KiB as epi[16][128] int32_t.
Q4_HD size_t q4k_fitq_mma_amd_slab128_lds() {
    return q4k_fitq_align16(64u * 16u * sizeof(int32_t)) + q4k_fitq_align16(64u * 16u * sizeof(int32_t)) +
           q4k_fitq_align16(128u * 16u * sizeof(int32_t));
}

// 128x128x64 double-buffered LDS for materialized int8 WMMA: 2 x (ws_i[128*16] + xs_i[128*16]) = 32 KiB.
// Epilogue reuses the first 16 KiB as epi[32][128] int32_t (4 passes for 128 columns).
Q4_HD size_t q4k_fitq_mma_amd_dense128x128_lds() {
    return 2u * (q4k_fitq_align16(128u * 16u * sizeof(int32_t)) + q4k_fitq_align16(128u * 16u * sizeof(int32_t)));
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

#    if defined(__GFX11__)
#        define Q4_FITQ_AMD_I8_WMMA 11
#    elif defined(__GFX12__)
#        define Q4_FITQ_AMD_I8_WMMA 12
#    elif defined(__gfx90a__)
#        define Q4_FITQ_AMD_I8_MFMA 16
#    elif defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#        define Q4_FITQ_AMD_I8_MFMA 32
#    endif

#    if defined(Q4_FITQ_AMD_I8_WMMA)
using q4_fitq_i2 = int __attribute__((ext_vector_type(2)));
using q4_fitq_i4 = int __attribute__((ext_vector_type(4)));
using q4_fitq_i8 = int __attribute__((ext_vector_type(8)));
#    elif defined(Q4_FITQ_AMD_I8_MFMA)
using q4_fitq_i4 = int __attribute__((ext_vector_type(4)));
#    endif
using q4_fitq_u4 = uint32_t __attribute__((ext_vector_type(4)));
#    if defined(__HIP_DEVICE_COMPILE__)
using q4_amd_gptr_vu4 = const q4_fitq_u4 __attribute__((address_space(1))) *;
Q4_DEV q4_amd_gptr_vu4 q4_amd_as_global_vu4(const void * p) {
    return reinterpret_cast<q4_amd_gptr_vu4>(reinterpret_cast<uintptr_t>(p));
}
#    else
using q4_amd_gptr_vu4 = const q4_fitq_u4 *;
Q4_DEV q4_amd_gptr_vu4 q4_amd_as_global_vu4(const void * p) {
    return reinterpret_cast<const q4_fitq_u4 *>(p);
}
#    endif

// Bank-conflict-free 16-byte LDS swizzle for 64-byte rows (16 int32s/row, 32 4-byte banks):
// Rows 0..7 map to 8 distinct 4-bank groups {0,16,4,20,8,24,12,28} -> 0% bank conflicts on ds_write_b128 / ds_read_b128.
Q4_DEV int q4k_fitq_amd_swz16(int row, int seg) {
    return (seg ^ ((row >> 1) & 3)) << 2;
}

// Split raw global load + pure-register decode for packed FITQ tiles (codes 2..6).
// Keeps global weight loads strictly on global_load (vmcnt only) for overlap with WMMA + ds_load (lgkmcnt only).
template <int CODE>
Q4_DEV void q4k_fitq_amd_load_row4_raw(q4_amd_gptr_u32 w, int32_t rr, uint32_t & c0, uint32_t & c1, uint32_t & f0,
                                       uint32_t & f1, uint32_t & f2) {
    if constexpr (CODE == 2) {
        const int32_t s0  = rr == 0 ? 748 : (48 * rr - 20);
        const int32_t wi  = s0 >> 5;
        const int32_t w1i = wi + 1 < 24 ? wi + 1 : 0;
        const int32_t w2i = wi + 2 < 24 ? wi + 2 : wi - 22;
        c0                = w[wi];
        c1                = w[w1i];
        f0                = w[w2i];
        f1                = 0u;
        f2                = 0u;
    } else if constexpr (CODE == 3) {
        const int32_t s0  = rr == 0 ? 366 : (24 * rr - 18);
        const int32_t wi  = s0 >> 5;
        const int32_t w1i = wi + 1 < 12 ? wi + 1 : 0;
        const int32_t w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
        c0                = w[wi];
        c1                = w[w1i];
        f0                = w[w2i];
        f1                = w[12 + rr];
        f2                = 0u;
    } else {
        c0 = w[(rr - 1) & 15];
        c1 = w[rr];
        if constexpr (CODE == 4) {
            f0 = w[16 + rr];
            f1 = 0u;
            f2 = 0u;
        } else if constexpr (CODE == 5) {
            q4_amd_gptr_u32 wf = w + 16 + 3 * (rr >> 1);
            f0                 = wf[0];
            f1                 = wf[1];
            f2                 = (rr & 1) ? wf[2] : 0u;
        } else {
            f0 = w[16 + (rr << 1)];
            f1 = w[16 + (rr << 1) + 1];
            f2 = 0u;
        }
    }
}

template <int CODE>
Q4_DEV void q4k_fitq_amd_decode_row4_raw(int32_t rr, uint32_t c0, uint32_t c1, uint32_t f0, uint32_t f1, uint32_t f2,
                                         uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    if constexpr (CODE == 2) {
        const int32_t  s0 = rr == 0 ? 748 : (48 * rr - 20);
        const int32_t  bo = s0 & 31;
        const uint32_t p0 = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
        const uint32_t p1 = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
        const uint32_t p2 = f0 << bo;
        const uint32_t x0 = p0;
        const uint32_t x1 = (p0 << 12) | (p1 >> 20);
        const uint32_t x2 = (p0 << 24) | (p1 >> 8);
        const uint32_t x3 = (p1 << 4) | (p2 >> 28);
        const uint32_t m0 = x0 * 0x229C08B7u;
        const uint32_t m1 = x1 * 0x1721C301u;
        const uint32_t m2 = x2 * 0x1CBE79B1u;
        const uint32_t m3 = x3 * 0xEF93FDEDu;
        q0                = (m0 & 0x87878787u) * 0x11u + m0;
        q1                = (m1 & 0x87878787u) * 0x11u + m1;
        q2                = (m2 & 0x87878787u) * 0x11u + m2;
        q3                = (m3 & 0x87878787u) * 0x11u + m3;
    } else if constexpr (CODE == 3) {
        const int32_t  s0 = rr == 0 ? 366 : (24 * rr - 18);
        const int32_t  bo = s0 & 31;
        const uint32_t p0 = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
        const uint32_t p1 = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
        const uint32_t x0 = p0 >> 8;
        const uint32_t x1 = ((p0 << 6) | (p1 >> 26)) >> 8;
        const uint32_t x2 = ((p0 << 12) | (p1 >> 20)) >> 8;
        const uint32_t x3 = ((p0 << 18) | (p1 >> 14)) >> 8;
        const uint32_t a0 = x0 * 0xA4B0A0D3u;
        const uint32_t a1 = x1 * 0x56A38BFBu;
        const uint32_t a2 = x2 * 0x67BC822Du;
        const uint32_t a3 = x3 * 0xED744423u;
        q0                = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (f1 & 0x03030303u);
        q1                = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 2) & 0x03030303u);
        q2                = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 4) & 0x03030303u);
        q3                = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 6) & 0x03030303u);
    } else {
        const uint32_t x0  = (c0 << 8) | (c1 >> 24);
        const uint32_t x1  = (c0 << 16) | (c1 >> 16);
        const uint32_t x2  = (c0 << 24) | (c1 >> 8);
        const uint32_t x3  = c1;
        const uint32_t a0  = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
        const uint32_t a1  = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
        const uint32_t a2  = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
        const uint32_t a3  = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;
        const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
        const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
        const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
        const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
        if constexpr (CODE == 4) {
            q0 = cv0 + 4u * (f0 & 0x03030303u);
            q1 = cv1 + 4u * ((f0 >> 2) & 0x03030303u);
            q2 = cv2 + 4u * ((f0 >> 4) & 0x03030303u);
            q3 = cv3 + 4u * ((f0 >> 6) & 0x03030303u);
        } else if constexpr (CODE == 5) {
            uint32_t g0, g1, g2, g3;
            if ((rr & 1) == 0) {
                g0 = f0 & 0x07070707u;
                g1 = (f0 >> 3) & 0x07070707u;
                g2 = f1 & 0x07070707u;
                g3 = (f1 >> 3) & 0x07070707u;
            } else {
                g0 = f2 & 0x07070707u;
                g1 = (f2 >> 3) & 0x07070707u;
                g2 = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
                g3 = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * g0;
            q1 = 4u * cv1 + 7u * g1;
            q2 = 4u * cv2 + 7u * g2;
            q3 = 4u * cv3 + 7u * g3;
        } else {
            q0 = 4u * cv0 + 3u * (f0 & 0x0F0F0F0Fu);
            q1 = 4u * cv1 + 3u * ((f0 >> 4) & 0x0F0F0F0Fu);
            q2 = 4u * cv2 + 3u * (f1 & 0x0F0F0F0Fu);
            q3 = 4u * cv3 + 3u * ((f1 >> 4) & 0x0F0F0F0Fu);
        }
    }
    (void) rr;
    (void) f1;
    (void) f2;
}

// Decodes 16 consecutive weights (1 row x 16 cols) of a packed FITQ tile into signed int8 (XOR 0x80808080).
// Kept fully inline (no ABI call frame / scratch stack on AMDGPU).
Q4_DEV int4 q4k_fitq_amd_load_packed16(int8_t code, const uint8_t * sp, int32_t tb, int32_t kt, int32_t rr) {
    const uint8_t * const tp = sp + (uint64_t) kt * (uint64_t) tb;
    uint32_t              q0, q1, q2, q3;
    uint32_t              c0, c1, f0, f1, f2;
    if (code == 4) {
        q4k_fitq_amd_load_row4_raw<4>(q4_amd_as_global_u32(tp), rr, c0, c1, f0, f1, f2);
        q4k_fitq_amd_decode_row4_raw<4>(rr, c0, c1, f0, f1, f2, q0, q1, q2, q3);
    } else if (code == 6) {
        q4k_fitq_amd_load_row4_raw<6>(q4_amd_as_global_u32(tp), rr, c0, c1, f0, f1, f2);
        q4k_fitq_amd_decode_row4_raw<6>(rr, c0, c1, f0, f1, f2, q0, q1, q2, q3);
    } else if (code == 5) {
        q4k_fitq_amd_load_row4_raw<5>(q4_amd_as_global_u32(tp), rr, c0, c1, f0, f1, f2);
        q4k_fitq_amd_decode_row4_raw<5>(rr, c0, c1, f0, f1, f2, q0, q1, q2, q3);
    } else if (code == 3) {
        q4k_fitq_amd_load_row4_raw<3>(q4_amd_as_global_u32(tp), rr, c0, c1, f0, f1, f2);
        q4k_fitq_amd_decode_row4_raw<3>(rr, c0, c1, f0, f1, f2, q0, q1, q2, q3);
    } else if (code == 2) {
        q4k_fitq_amd_load_row4_raw<2>(q4_amd_as_global_u32(tp), rr, c0, c1, f0, f1, f2);
        q4k_fitq_amd_decode_row4_raw<2>(rr, c0, c1, f0, f1, f2, q0, q1, q2, q3);
    } else {
        const uint32_t * const tw = reinterpret_cast<const uint32_t *>(tp);
        const int32_t          t0 = rr << 2;
        q0                        = q4k_fitq_decode_step(code, tw, t0 + 0);
        q1                        = q4k_fitq_decode_step(code, tw, t0 + 1);
        q2                        = q4k_fitq_decode_step(code, tw, t0 + 2);
        q3                        = q4k_fitq_decode_step(code, tw, t0 + 3);
    }
    return {(int32_t) (q0 ^ 0x80808080u), (int32_t) (q1 ^ 0x80808080u), (int32_t) (q2 ^ 0x80808080u),
            (int32_t) (q3 ^ 0x80808080u)};
}

// Bank-conflict-free 16-byte LDS swizzle for 128-byte rows (32 int32s/row, 32 4-byte banks):
// Rows 0..7 map to 8 distinct 4-bank groups {0,4,8,12,16,20,24,28} -> 0% bank conflicts on ds_write_b128 / ds_read_b128.
Q4_DEV int q4k_fitq_amd_swz32(int row, int seg) {
    return (seg ^ (row & 7)) << 2;
}

// ================================================================================================================
// Kernel 0: Materialize packed FITQ dense weight matrix into contiguous signed int8 w_i8[N][K/4] (raw row order).
// Grid: (N / 16, (K + 255) / 256, 1), NT = 256. No-op for plain8 (d.code < 0); dense GEMM reads plain8 directly.
template <int NT>
Q4_DEV void q4k_fitq_amd_deq_w_i8(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_deq_w & a) {
    static_assert(NT == 256, "q4k_fitq_amd_deq_w_i8: requires NT == 256");
    const q4_fitq_slice_desc d = a.w.fitq[0];
    if (d.code < 0) {
        return;
    }
    const int32_t strip  = it.bx();
    const int32_t kt0    = it.by() * 16;
    const int32_t N      = a.w.n_out;
    const int32_t K      = a.w.n_in;
    const int32_t n_kt   = K >> 4;
    if (strip * 16 >= N || kt0 >= n_kt) {
        return;
    }
    const int32_t         tid = it.tid();
    const int32_t         rr  = tid & 15;
    const int32_t         ktc = tid >> 4;  // 0..15
    const int32_t         kt  = kt0 + ktc;
    const int32_t         tb  = q4k_fitq_tile_words(d.code) * 4;
    const uint8_t * const sp  = a.w.data + d.off_streams + (uint64_t) strip * (uint64_t) n_kt * (uint64_t) tb;

    int32_t * const stg = reinterpret_cast<int32_t *>(lds);  // 16 rows x 64 int32s (4 KiB)
    if (kt < n_kt) {
        *reinterpret_cast<int4 *>(stg + rr * 64 + (ktc << 2)) =
            q4k_fitq_amd_load_packed16(d.code, sp, tb, kt, rr);
    }
    q4_sync(it);

    // Coalesced 128-byte stores: wr = 0..15, wc = 0..15 (16 lanes write 256 contiguous bytes of row wr)
    const int32_t wr = tid >> 4;
    const int32_t wc = tid & 15;
    if (kt0 + wc < n_kt) {
        const int32_t   k4_stride = K >> 2;
        int32_t * const dst       = a.w_i8 + (int64_t) (strip * 16 + wr) * k4_stride + ((kt0 + wc) << 2);
        *reinterpret_cast<int4 *>(dst) = *reinterpret_cast<const int4 *>(stg + wr * 64 + (wc << 2));
    }
}

// ================================================================================================================
// Kernel 1: 128x128x128 pure-INT8 pipelined WMMA/MFMA GEMM for dense prefill (tn >= 128, K % 128 == 0, rot_out == 128)
//   - Zero packed decoding inside the GEMM kernel -> minimal VGPRs, zero scratch spills, 64 WMMAs/wave per K128!
//   - 32 KiB single-buffered LDS (ws_i 16 KiB + xs_i 16 KiB), 128-byte coalesced cacheline loads, 0% LDS bank conflicts,
//     register-prefetched wa[4]+xb[4] overlapped with all 64 WMMAs, aspect-adaptive CTA swizzle, fused 4-pass 128-pt FWHT.
template <int NT>
Q4_DEV void q4k_fitq_mma_amd_dense128x128(const q4_item & it, unsigned char * lds, const q4a_fitq_mma_amd & a) {
    static_assert(NT == q4k_fitq_amd_nt, "q4k_fitq_mma_amd_dense128x128: requires NT == 256");

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();
    const int32_t n_m = N / 128;
    const int32_t n_n = (a.t_count + 127) / 128;
    const int32_t lin = it.bx();
    if (lin >= n_m * n_n) {
        return;
    }

    // Aspect-adaptive CTA swizzle driven by a.gm (derived from caps->l2_bytes)
    const int32_t gm_cap = a.gm > 1 ? (a.gm << 1) : 2;
    int32_t       m_slab, n_tile;
    if (n_m >= n_n) {
        const int32_t swz      = n_n < gm_cap ? n_n : gm_cap;
        const int32_t strip_sz = swz * n_m;
        const int32_t strip    = lin / strip_sz;
        const int32_t rem      = lin - strip * strip_sz;
        const int32_t n0       = strip * swz;
        const int32_t h_strip  = (n_n - n0) < swz ? (n_n - n0) : swz;
        n_tile                 = n0 + (rem % h_strip);
        m_slab                 = rem / h_strip;
    } else {
        const int32_t gm_half  = gm_cap > 2 ? (gm_cap >> 1) : 2;
        const int32_t swz      = n_m < gm_half ? n_m : gm_half;
        const int32_t strip_sz = swz * n_n;
        const int32_t strip    = lin / strip_sz;
        const int32_t rem      = lin - strip * strip_sz;
        const int32_t m0       = strip * swz;
        const int32_t w_strip  = (n_m - m0) < swz ? (n_m - m0) : swz;
        m_slab                 = m0 + (rem % w_strip);
        n_tile                 = rem / w_strip;
    }

    const int32_t            col_base = n_tile * 128;
    const int32_t            nc       = (a.t_count - col_base) < 128 ? (a.t_count - col_base) : 128;
    const int32_t            rid_base = col_base;
    const int32_t            out_base = a.t_off + col_base;
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            log_r0   = m_slab * 128;
    if (base == nullptr || log_r0 >= N || nc <= 0) {
        return;
    }

    const int32_t log_blk   = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk   = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0    = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const int32_t k4_stride = K >> 2;
    const bool    is_plain  = (d.code < 0);
    const uint32_t w_xor    = is_plain ? 0x80808080u : 0u;
    const int32_t * const w_base =
        is_plain ? reinterpret_cast<const int32_t *>(base + d.off_streams + (uint64_t) raw_r0 * (uint64_t) K)
                 : (a.w_i8 + (int64_t) raw_r0 * k4_stride);
    const int32_t * const x_base = a.xq + (int64_t) rid_base * k4_stride;

    unsigned char * p     = lds;
    int32_t * const ws_b0 = q4_lds_take<int32_t>(p, 128u * 16u);
    int32_t * const xs_b0 = q4_lds_take<int32_t>(p, 128u * 16u);
    int32_t * const ws_b1 = q4_lds_take<int32_t>(p, 128u * 16u);
    int32_t * const xs_b1 = q4_lds_take<int32_t>(p, 128u * 16u);

    // 64-byte row coalesced loader: 64 rows/pass (r_vec = 0..63) x 4 threads/row (k_chk = 0..3, 16 B each = 64 B)
    const int32_t r_vec = tid >> 2;
    const int32_t k_chk = tid & 3;
    const int32_t k4_c  = k_chk << 2;
    const int32_t k_swz = q4k_fitq_amd_swz16(r_vec, k_chk);
    const bool    x0_ok = (r_vec < nc);
    const bool    x1_ok = (r_vec + 64 < nc);

    // Explicit global address-space pointers decouple global_load_b128 (vmcnt) from ds_load_b128 (lgkmcnt).
    const q4_amd_gptr_vu4 wg0 = q4_amd_as_global_vu4(w_base + (int64_t) r_vec * k4_stride + k4_c);
    const q4_amd_gptr_vu4 wg1 = q4_amd_as_global_vu4(w_base + (int64_t) (r_vec + 64) * k4_stride + k4_c);
    const q4_amd_gptr_vu4 xg0 = q4_amd_as_global_vu4(x_base + (int64_t) r_vec * k4_stride + k4_c);
    const q4_amd_gptr_vu4 xg1 = q4_amd_as_global_vu4(x_base + (int64_t) (r_vec + 64) * k4_stride + k4_c);

    // 0-ULP exact K-block rotation (int32 addition is strictly associative) breaks power-of-two L2/MALL set conflicts.
    const int32_t n_kb  = K >> 6;
    const int32_t k_rot = (n_kb > 1) ? ((m_slab * 3 + n_tile * 7) % n_kb) : 0;
    auto          kb_of = [&](int32_t ki) -> int32_t {
        const int32_t b = ki + k_rot;
        return b >= n_kb ? (b - n_kb) : b;
    };

    // Prologue: load first rotated K64 tile into buf0
    {
        const int32_t    kb0 = kb_of(0) << 2;  // offset in 16 B vector units
        const q4_fitq_u4 v0  = wg0[kb0];
        const q4_fitq_u4 v1  = wg1[kb0];
        q4_fitq_u4       x0  = {0u, 0u, 0u, 0u};
        q4_fitq_u4       x1  = {0u, 0u, 0u, 0u};
        if (x0_ok) {
            x0 = xg0[kb0];
        }
        if (x1_ok) {
            x1 = xg1[kb0];
        }
        const q4_fitq_u4 xmask                                            = {w_xor, w_xor, w_xor, w_xor};
        *reinterpret_cast<q4_fitq_u4 *>(ws_b0 + r_vec * 16 + k_swz)       = v0 ^ xmask;
        *reinterpret_cast<q4_fitq_u4 *>(ws_b0 + (r_vec + 64) * 16 + k_swz) = v1 ^ xmask;
        *reinterpret_cast<q4_fitq_u4 *>(xs_b0 + r_vec * 16 + k_swz)       = x0;
        *reinterpret_cast<q4_fitq_u4 *>(xs_b0 + (r_vec + 64) * 16 + k_swz) = x1;
    }
    q4_sync(it);

    const int wv   = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;
    (void) row;
    (void) hi;

#    if defined(Q4_FITQ_AMD_I8_WMMA)
    const int  warp_m = wv >> 2;  // 0..1
    const int  warp_n = wv & 3;   // 0..3
    const int  r_warp = warp_m * 64;
    const int  c_warp = warp_n * 32;
    q4_fitq_i8 acc[4][2];
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
#    elif defined(Q4_FITQ_AMD_I8_MFMA)
    const int  warp_m = wv >> 1;  // 0..1
    const int  warp_n = wv & 1;   // 0..1
    const int  r_warp = warp_m * 64;
    const int  c_warp = warp_n * 64;
    q4_fitq_i4 acc[4][4];
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = {0, 0, 0, 0};
        }
    }
#    else
    const int tx = tid & 15;
    const int ty = tid >> 4;
    int32_t   acc[8][8];
    Q4_UNROLL for (int mi = 0; mi < 8; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni] = 0;
        }
    }
#    endif

    // Double-buffered software-pipelined BK=64 K-loop:
    //   - Issue all 4 global_load_b128 for ki+1 BEFORE the 32 WMMAs of ki (100% latency overlap, vmcnt != lgkmcnt)
    //   - Single q4_sync per K64 iteration.
    int cur = 0;
    for (int32_t ki = 0; ki < n_kb; ++ki) {
        const bool has_next = (ki + 1 < n_kb);
        q4_fitq_u4 nw0 = {0u, 0u, 0u, 0u}, nw1 = {0u, 0u, 0u, 0u};
        q4_fitq_u4 nx0 = {0u, 0u, 0u, 0u}, nx1 = {0u, 0u, 0u, 0u};
        if (has_next) {
            const int32_t kbn = kb_of(ki + 1) << 2;
            nw0               = wg0[kbn];
            nw1               = wg1[kbn];
            if (x0_ok) {
                nx0 = xg0[kbn];
            }
            if (x1_ok) {
                nx1 = xg1[kbn];
            }
        }
        const int32_t * const ws_i = cur ? ws_b1 : ws_b0;
        const int32_t * const xs_i = cur ? xs_b1 : xs_b0;

#    if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#    endif

#    if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
#        if (defined(__gfx1151__) || defined(__gfx1100__))
        Q4_UNROLL
#        else
        Q4_UNROLL_N(1)
#        endif
        for (int seg = 0; seg < 4; ++seg) {
            q4_fitq_i4 bf[2];
            Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                const int  c  = c_warp + ni * 16 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(xs_i + c * 16 + q4k_fitq_amd_swz16(c, seg));
                bf[ni]        = {bv.x, bv.y, bv.z, bv.w};
            }
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int        r  = r_warp + mi * 16 + row;
                const int4       av = *reinterpret_cast<const int4 *>(ws_i + r * 16 + q4k_fitq_amd_swz16(r, seg));
                const q4_fitq_i4 af = {av.x, av.y, av.z, av.w};
                Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf[ni], acc[mi][ni], false);
                }
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            q4_fitq_i2 bf[2];
            Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                const int             c  = c_warp + ni * 16 + row;
                const int32_t * const bp = xs_i + c * 16 + q4k_fitq_amd_swz16(c, seg) + 2 * hi;
                bf[ni]                   = {bp[0], bp[1]};
            }
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int             r  = r_warp + mi * 16 + row;
                const int32_t * const ap = ws_i + r * 16 + q4k_fitq_amd_swz16(r, seg) + 2 * hi;
                const q4_fitq_i2      af = {ap[0], ap[1]};
                Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni] =
                        __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf[ni], acc[mi][ni], false);
                }
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 16
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            int32_t bf[4];
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                const int c = c_warp + ni * 16 + row;
                bf[ni]      = xs_i[c * 16 + q4k_fitq_amd_swz16(c, seg) + hi];
            }
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int     r  = r_warp + mi * 16 + row;
                const int32_t af = ws_i[r * 16 + q4k_fitq_amd_swz16(r, seg) + hi];
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni] = __builtin_amdgcn_mfma_i32_16x16x16i8(af, bf[ni], acc[mi][ni], 0, 0, 0);
                }
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 32
        Q4_UNROLL for (int p2 = 0; p2 < 2; ++p2) {
            int64_t bf[4];
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                const int             c  = c_warp + ni * 16 + row;
                const int32_t * const bp = xs_i + c * 16;
                const int             s0 = q4k_fitq_amd_swz16(c, 2 * p2 + 0);
                const int             s1 = q4k_fitq_amd_swz16(c, 2 * p2 + 1);
                const int32_t         b0 = hi < 2 ? bp[s0 + 2 * hi] : bp[s1 + 2 * (hi - 2)];
                const int32_t         b1 = hi < 2 ? bp[s0 + 2 * hi + 1] : bp[s1 + 2 * (hi - 2) + 1];
                bf[ni]                   = (int64_t) ((uint64_t) (uint32_t) b0 | ((uint64_t) (uint32_t) b1 << 32));
            }
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int             r  = r_warp + mi * 16 + row;
                const int32_t * const ap = ws_i + r * 16;
                const int             s0 = q4k_fitq_amd_swz16(r, 2 * p2 + 0);
                const int             s1 = q4k_fitq_amd_swz16(r, 2 * p2 + 1);
                const int32_t         a0 = hi < 2 ? ap[s0 + 2 * hi] : ap[s1 + 2 * (hi - 2)];
                const int32_t         a1 = hi < 2 ? ap[s0 + 2 * hi + 1] : ap[s1 + 2 * (hi - 2) + 1];
                const int64_t         af = (int64_t) ((uint64_t) (uint32_t) a0 | ((uint64_t) (uint32_t) a1 << 32));
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni] = __builtin_amdgcn_mfma_i32_16x16x32_i8(af, bf[ni], acc[mi][ni], 0, 0, 0);
                }
            }
        }
#    else
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            Q4_UNROLL for (int s4 = 0; s4 < 4; ++s4) {
                int32_t av[8], bv[8];
                Q4_UNROLL for (int mi = 0; mi < 8; ++mi) {
                    const int r = ty * 8 + mi;
                    av[mi]      = ws_i[r * 16 + q4k_fitq_amd_swz16(r, seg) + s4];
                }
                Q4_UNROLL for (int ni = 0; ni < 8; ++ni) {
                    const int c = tx * 8 + ni;
                    bv[ni]      = xs_i[c * 16 + q4k_fitq_amd_swz16(c, seg) + s4];
                }
                Q4_UNROLL for (int mi = 0; mi < 8; ++mi) {
                    Q4_UNROLL for (int ni = 0; ni < 8; ++ni) {
                        acc[mi][ni] = q4_dp4a(av[mi], bv[ni], acc[mi][ni]);
                    }
                }
            }
        }
#    endif

        if (has_next) {
#    if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#    endif
            int32_t * const  ws_nxt                                           = cur ? ws_b0 : ws_b1;
            int32_t * const  xs_nxt                                           = cur ? xs_b0 : xs_b1;
            if (is_plain) {
                const q4_fitq_u4 xmask                                            = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};
                *reinterpret_cast<q4_fitq_u4 *>(ws_nxt + r_vec * 16 + k_swz)      = nw0 ^ xmask;
                *reinterpret_cast<q4_fitq_u4 *>(ws_nxt + (r_vec + 64) * 16 + k_swz) = nw1 ^ xmask;
            } else {
                *reinterpret_cast<q4_fitq_u4 *>(ws_nxt + r_vec * 16 + k_swz)      = nw0;
                *reinterpret_cast<q4_fitq_u4 *>(ws_nxt + (r_vec + 64) * 16 + k_swz) = nw1;
            }
            *reinterpret_cast<q4_fitq_u4 *>(xs_nxt + r_vec * 16 + k_swz)      = nx0;
            *reinterpret_cast<q4_fitq_u4 *>(xs_nxt + (r_vec + 64) * 16 + k_swz) = nx1;
            q4_sync(it);
            cur ^= 1;
        }
    }

    // Fused deterministic 128-pt output FWHT epilogue reusing ws_b0+xs_b0 (16 KiB = epi[32][128] -> 4 passes)
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const float     centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float     unit      = is_plain ? 1.0f : d.unit;
    int32_t * const epi       = ws_b0;  // 4096 int32_t = 32 cols x 128 rows
    constexpr int   nw_e      = NT / Q4_WARP;
    constexpr int   rpl_e     = 128 / Q4_WARP;

    q4_sync(it);
    Q4_UNROLL_N(1)
    for (int pass = 0; pass < 4; ++pass) {
        const int32_t col0 = pass * 32;
        if (col0 < nc) {
            if (pass > 0) {
                q4_sync(it);
            }
#    if defined(Q4_FITQ_AMD_I8_WMMA)
            if (warp_n == pass) {
                Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                    const int32_t lc = ni * 16 + row;
                    if (col0 + lc < nc) {
                        Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                            int32_t * const dst = epi + lc * 128 + r_warp + mi * 16;
                            Q4_UNROLL for (int i = 0; i < 8; ++i) {
#        if Q4_FITQ_AMD_I8_WMMA == 11
                                dst[2 * i + hi] = acc[mi][ni][i];
#        else
                                dst[8 * hi + i] = acc[mi][ni][i];
#        endif
                            }
                        }
                    }
                }
            }
#    elif defined(Q4_FITQ_AMD_I8_MFMA)
            const int target_wn = pass >> 1;
            const int ni_off    = (pass & 1) * 2;
            if (warp_n == target_wn) {
                Q4_UNROLL for (int ni = 0; ni < 2; ++ni) {
                    const int32_t lc = ni * 16 + row;
                    if (col0 + lc < nc) {
                        Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                            int32_t * const dst = epi + lc * 128 + r_warp + mi * 16;
                            Q4_UNROLL for (int i = 0; i < 4; ++i) {
                                dst[4 * hi + i] = acc[mi][ni_off + ni][i];
                            }
                        }
                    }
                }
            }
#    else
            if ((tx >> 2) == pass) {
                const int32_t lc0 = (tx & 3) * 8;
                Q4_UNROLL for (int ni = 0; ni < 8; ++ni) {
                    if (col0 + lc0 + ni < nc) {
                        int32_t * const dst = epi + (lc0 + ni) * 128 + ty * 8;
                        Q4_UNROLL for (int mi = 0; mi < 8; ++mi) {
                            dst[mi] = acc[mi][ni];
                        }
                    }
                }
            }
#    endif
            q4_sync(it);

    Q4_UNROLL_N(1)
            for (int sub = 0; sub < 32 / nw_e; ++sub) {
                const int32_t lc = wv + sub * nw_e;
                const int32_t c  = col0 + lc;
                if (c < nc) {
                    int32_t dv[rpl_e];
                    Q4_UNROLL for (int i = 0; i < rpl_e; ++i) {
                        dv[i] = epi[lc * 128 + lane * rpl_e + i];
                    }
                    const int32_t rid = rid_base + c;
                    q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                              a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm, nullptr,
                                              0);
                }
            }
        }
    }
}

// ================================================================================================================
// Kernel 2: 128x64x64 register-WMMA slab GEMM for grouped MoE and dense T < 128 (rot_out == 128)
//   - On gfx11 (RDNA3/3.5): 0 weight LDS for packed codes, 1 barrier per K64, double-buffered bank-conflict-free xs,
//     direct register-operand decode + __shfl_xor(16), nstep empty-column skip, shared_x_div gather, fused 128-pt FWHT.
//   - On gfx12 / CDNA / RDNA2: cooperative LDS staging + fused 128-pt FWHT.
#    if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
// Software-pipelined packed K-loop for RDNA 3/3.5 register-direct slab128 (codes 2..6):
//   - Split global_load_b32 (vmcnt) + register decode overlaps 100% of weight & activation loads with WMMA + ds_load.
//   - 0-ULP exact K-block rotation breaks power-of-two L2/MALL set conflicts.
//   - nxt_x is loaded only during p=1, keeping VGPRs compact and eliminating all scratch spills.
template <int CODE>
Q4_DEV void q4k_fitq_mma11_slab128_packed_fast(const q4_item & it, int32_t * xs_buf0, int32_t * xs_buf1,
                                               const uint8_t * streams, int32_t tb, int32_t K, const int32_t * xsrc,
                                               bool x_ok, int32_t nc, int x_col, int x_seg4, int row, int hi,
                                               int32_t m_slab, int32_t tile_idx, q4_fitq_i8 & acc0, q4_fitq_i8 & acc1,
                                               q4_fitq_i8 & acc2, q4_fitq_i8 & acc3) {
    const int              xswz  = q4k_fitq_amd_swz16(x_col, x_seg4);
    const int32_t          nstep = __builtin_amdgcn_readfirstlane((nc + 15) >> 4);
    const int32_t          tb_u  = __builtin_amdgcn_readfirstlane(tb);
    const int32_t          n_kb  = __builtin_amdgcn_readfirstlane(K >> 6);
    const int32_t          k_rot = __builtin_amdgcn_readfirstlane((n_kb > 1) ? ((m_slab * 3 + tile_idx * 7) % n_kb) : 0);
    const q4_amd_gptr_vu4  xg    = x_ok ? q4_amd_as_global_vu4(xsrc + (x_seg4 << 2)) : nullptr;

    auto kb_of = [&](int32_t ki) -> int32_t {
        const int32_t b = ki + k_rot;
        return b >= n_kb ? (b - n_kb) : b;
    };

    auto run_wmma_pair = [&](const int32_t * xcur, int p, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
        const int32_t s0 = (int32_t) (q0 ^ 0x80808080u);
        const int32_t s1 = (int32_t) (q1 ^ 0x80808080u);
        const int32_t s2 = (int32_t) (q2 ^ 0x80808080u);
        const int32_t s3 = (int32_t) (q3 ^ 0x80808080u);
        const int32_t o0 = q4_shfl_xor(it, s0, 16);
        const int32_t o1 = q4_shfl_xor(it, s1, 16);
        const int32_t o2 = q4_shfl_xor(it, s2, 16);
        const int32_t o3 = q4_shfl_xor(it, s3, 16);

        const q4_fitq_i4 af0 = hi ? q4_fitq_i4{o0, o1, o2, o3} : q4_fitq_i4{s0, s1, s2, s3};
        const q4_fitq_i4 af1 = hi ? q4_fitq_i4{s0, s1, s2, s3} : q4_fitq_i4{o0, o1, o2, o3};
        const int        sw0 = q4k_fitq_amd_swz16(row, 2 * p + 0);
        const int        sw1 = q4k_fitq_amd_swz16(row, 2 * p + 1);
        {
            const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (0 + row) * 16 + sw0);
            const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (0 + row) * 16 + sw1);
            acc0          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc0, false);
            acc0          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc0, false);
        }
        if (nstep > 1) {
            const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (16 + row) * 16 + sw0);
            const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (16 + row) * 16 + sw1);
            acc1          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc1, false);
            acc1          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc1, false);
        }
        if (nstep > 2) {
            const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (32 + row) * 16 + sw0);
            const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (32 + row) * 16 + sw1);
            acc2          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc2, false);
            acc2          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc2, false);
        }
        if (nstep > 3) {
            const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (48 + row) * 16 + sw0);
            const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (48 + row) * 16 + sw1);
            acc3          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc3, false);
            acc3          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc3, false);
        }
    };

    // Prologue: load x(kb0) and raw weights for (kb0, p=0) in parallel
    const int32_t kb0 = kb_of(0);
#    if (defined(__gfx1151__) || defined(__gfx1100__))
    auto load_tile_w32 = [&](q4_amd_gptr_u32 w, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3) {
        if constexpr (CODE == 2) {
            r0 = w[row];
            r1 = (row < 8) ? w[16 + row] : 0u;
            r2 = 0u;
            r3 = 0u;
        } else if constexpr (CODE == 3) {
            r0 = (row < 12) ? w[row] : 0u;
            r1 = w[12 + row];
            r2 = 0u;
            r3 = 0u;
        } else if constexpr (CODE == 4) {
            r0 = w[row];
            r1 = w[16 + row];
            r2 = 0u;
            r3 = 0u;
        } else if constexpr (CODE == 5) {
            r0                 = w[row];
            q4_amd_gptr_u32 wf = w + 16 + 3 * (row >> 1);
            r1                 = wf[0];
            r2                 = wf[1];
            r3                 = (row & 1) ? wf[2] : 0u;
        } else {
            r0             = w[row];
            const uint2 fv = *q4_amd_as_global_u2(w + 16 + (row << 1));
            r1             = fv.x;
            r2             = fv.y;
            r3             = 0u;
        }
    };
    auto decode_tile_w32 = [&](uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t & q0, uint32_t & q1,
                               uint32_t & q2, uint32_t & q3) {
        if constexpr (CODE == 2) {
            const int32_t  s0  = row == 0 ? 748 : (48 * row - 20);
            const int32_t  wi  = s0 >> 5;
            const int32_t  w1i = wi + 1 < 24 ? wi + 1 : 0;
            const int32_t  w2i = wi + 2 < 24 ? wi + 2 : wi - 22;
            auto           p24 = [&](int32_t idx) -> uint32_t {
                const uint32_t a = q4_shfl(it, r0, (hi << 4) | (idx & 15));
                const uint32_t b = q4_shfl(it, r1, (hi << 4) | (idx & 7));
                return idx < 16 ? a : b;
            };
            q4k_fitq_amd_decode_row4_raw<2>(row, p24(wi), p24(w1i), p24(w2i), 0u, 0u, q0, q1, q2, q3);
        } else if constexpr (CODE == 3) {
            const int32_t  s0  = row == 0 ? 366 : (24 * row - 18);
            const int32_t  wi  = s0 >> 5;
            const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
            const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
            const uint32_t c0  = q4_shfl(it, r0, (hi << 4) | wi);
            const uint32_t c1  = q4_shfl(it, r0, (hi << 4) | w1i);
            const uint32_t f0  = q4_shfl(it, r0, (hi << 4) | w2i);
            q4k_fitq_amd_decode_row4_raw<3>(row, c0, c1, f0, r1, 0u, q0, q1, q2, q3);
        } else {
            const uint32_t c0 = q4_shfl(it, r0, (hi << 4) | ((row - 1) & 15));
            q4k_fitq_amd_decode_row4_raw<CODE>(row, c0, r0, r1, r2, r3, q0, q1, q2, q3);
        }
    };
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    load_tile_w32(q4_amd_as_global_u32(streams + (uint64_t) ((kb0 << 2) + hi) * (uint64_t) tb_u), r0, r1, r2, r3);
#    else
    uint32_t      c0 = 0u, c1 = 0u, f0 = 0u, f1 = 0u, f2 = 0u;
    q4k_fitq_amd_load_row4_raw<CODE>(q4_amd_as_global_u32(streams + (uint64_t) ((kb0 << 2) + hi) * (uint64_t) tb_u),
                                     row, c0, c1, f0, f1, f2);
#    endif
    {
        q4_fitq_u4 xv0 = {0u, 0u, 0u, 0u};
        if (x_ok) {
            xv0 = xg[kb0 << 2];
        }
        *reinterpret_cast<q4_fitq_u4 *>(xs_buf0 + x_col * 16 + xswz) = xv0;
    }
    q4_sync(it);

    int cur = 0;
    for (int32_t ki = 0; ki < n_kb; ++ki) {
        const int32_t         kb      = kb_of(ki);
        const int32_t         kt_base = kb << 2;
        const int32_t * const xcur    = cur ? xs_buf1 : xs_buf0;

        // Pass p = 0: prefetch raw weights for (kb, p=1) overlapped with decode + WMMAs of p=0
#    if (defined(__gfx1151__) || defined(__gfx1100__))
        uint32_t nr0 = 0u, nr1 = 0u, nr2 = 0u, nr3 = 0u;
        load_tile_w32(q4_amd_as_global_u32(streams + (uint64_t) (kt_base + 2 + hi) * (uint64_t) tb_u), nr0, nr1, nr2,
                      nr3);
#    else
        uint32_t nc0 = 0u, nc1 = 0u, nf0 = 0u, nf1 = 0u, nf2 = 0u;
        q4k_fitq_amd_load_row4_raw<CODE>(
            q4_amd_as_global_u32(streams + (uint64_t) (kt_base + 2 + hi) * (uint64_t) tb_u), row, nc0, nc1, nf0, nf1,
            nf2);
#    endif
#    if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#    endif
        {
            uint32_t q0, q1, q2, q3;
#    if (defined(__gfx1151__) || defined(__gfx1100__))
            decode_tile_w32(r0, r1, r2, r3, q0, q1, q2, q3);
#    else
            q4k_fitq_amd_decode_row4_raw<CODE>(row, c0, c1, f0, f1, f2, q0, q1, q2, q3);
#    endif
            run_wmma_pair(xcur, 0, q0, q1, q2, q3);
        }

        // Pass p = 1: prefetch raw weights for (kbn, p=0) + nxt_x overlapped with decode + WMMAs of p=1
        const bool has_next = (ki + 1 < n_kb);
        q4_fitq_u4 nxt_x    = {0u, 0u, 0u, 0u};
        if (has_next) {
            const int32_t kbn = kb_of(ki + 1);
#    if (defined(__gfx1151__) || defined(__gfx1100__))
            load_tile_w32(q4_amd_as_global_u32(streams + (uint64_t) ((kbn << 2) + hi) * (uint64_t) tb_u), r0, r1, r2,
                          r3);
#    else
            q4k_fitq_amd_load_row4_raw<CODE>(
                q4_amd_as_global_u32(streams + (uint64_t) ((kbn << 2) + hi) * (uint64_t) tb_u), row, c0, c1, f0, f1,
                f2);
#    endif
            if (x_ok) {
                nxt_x = xg[kbn << 2];
            }
        }
#    if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#    endif
        {
            uint32_t q0, q1, q2, q3;
#    if (defined(__gfx1151__) || defined(__gfx1100__))
            decode_tile_w32(nr0, nr1, nr2, nr3, q0, q1, q2, q3);
#    else
            q4k_fitq_amd_decode_row4_raw<CODE>(row, nc0, nc1, nf0, nf1, nf2, q0, q1, q2, q3);
#    endif
            run_wmma_pair(xcur, 1, q0, q1, q2, q3);
        }

        if (has_next) {
#    if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#    endif
            int32_t * const xnxt                                      = cur ? xs_buf0 : xs_buf1;
            *reinterpret_cast<q4_fitq_u4 *>(xnxt + x_col * 16 + xswz) = nxt_x;
            q4_sync(it);
            cur ^= 1;
        }
    }
}

// Fallback for rare codes 0 / 1
Q4_DEV void q4k_fitq_mma11_slab128_packed_fallback(const q4_item & it, int32_t * xs_buf0, int32_t * xs_buf1,
                                                   int8_t code, const uint8_t * streams, int32_t tb, int32_t K,
                                                   const int32_t * xsrc, bool x_ok, int32_t nc, int x_col, int x_seg4,
                                                   int row, int hi, q4_fitq_i8 & acc0, q4_fitq_i8 & acc1,
                                                   q4_fitq_i8 & acc2, q4_fitq_i8 & acc3) {
    const int             xswz  = q4k_fitq_amd_swz16(x_col, x_seg4);
    const int             nstep = (nc + 15) >> 4;
    const q4_amd_gptr_vu4 xg    = x_ok ? q4_amd_as_global_vu4(xsrc + (x_seg4 << 2)) : nullptr;

    {
        q4_fitq_u4 xv0 = {0u, 0u, 0u, 0u};
        if (x_ok) {
            xv0 = xg[0];
        }
        *reinterpret_cast<q4_fitq_u4 *>(xs_buf0 + x_col * 16 + xswz) = xv0;
    }
    q4_sync(it);

    int cur = 0;
    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t * const xcur    = cur ? xs_buf1 : xs_buf0;
        const int32_t         kt_base = k0 >> 4;

    Q4_UNROLL_N(1)
        for (int p = 0; p < 2; ++p) {
            const int32_t          my_kt = kt_base + 2 * p + hi;
            const uint32_t * const tw    = reinterpret_cast<const uint32_t *>(streams + (uint64_t) my_kt * (uint64_t) tb);
            uint32_t               q0 = 0, q1 = 0, q2 = 0, q3 = 0;
            if (code == 1) {
                q4k_fitq_decode_row4<1>(tw, row, q0, q1, q2, q3);
            } else {
                q4k_fitq_decode_row4<0>(tw, row, q0, q1, q2, q3);
            }
            const int32_t s0 = (int32_t) (q0 ^ 0x80808080u);
            const int32_t s1 = (int32_t) (q1 ^ 0x80808080u);
            const int32_t s2 = (int32_t) (q2 ^ 0x80808080u);
            const int32_t s3 = (int32_t) (q3 ^ 0x80808080u);
            const int32_t o0 = q4_shfl_xor(it, s0, 16);
            const int32_t o1 = q4_shfl_xor(it, s1, 16);
            const int32_t o2 = q4_shfl_xor(it, s2, 16);
            const int32_t o3 = q4_shfl_xor(it, s3, 16);

            const q4_fitq_i4 af0 = hi ? q4_fitq_i4{o0, o1, o2, o3} : q4_fitq_i4{s0, s1, s2, s3};
            const q4_fitq_i4 af1 = hi ? q4_fitq_i4{s0, s1, s2, s3} : q4_fitq_i4{o0, o1, o2, o3};
            const int        sw0 = q4k_fitq_amd_swz16(row, 2 * p + 0);
            const int        sw1 = q4k_fitq_amd_swz16(row, 2 * p + 1);
            {
                const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (0 + row) * 16 + sw0);
                const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (0 + row) * 16 + sw1);
                acc0          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc0, false);
                acc0          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc0, false);
            }
            if (nstep > 1) {
                const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (16 + row) * 16 + sw0);
                const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (16 + row) * 16 + sw1);
                acc1          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc1, false);
                acc1          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc1, false);
            }
            if (nstep > 2) {
                const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (32 + row) * 16 + sw0);
                const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (32 + row) * 16 + sw1);
                acc2          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc2, false);
                acc2          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc2, false);
            }
            if (nstep > 3) {
                const int4 b0 = *reinterpret_cast<const int4 *>(xcur + (48 + row) * 16 + sw0);
                const int4 b1 = *reinterpret_cast<const int4 *>(xcur + (48 + row) * 16 + sw1);
                acc3          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, q4_fitq_i4{b0.x, b0.y, b0.z, b0.w}, acc3, false);
                acc3          = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, q4_fitq_i4{b1.x, b1.y, b1.z, b1.w}, acc3, false);
            }
        }

        if (k0 + 64 < K) {
            q4_fitq_u4 nxt_x = {0u, 0u, 0u, 0u};
            if (x_ok) {
                nxt_x = xg[((k0 + 64) >> 4)];
            }
            int32_t * const xnxt                                      = cur ? xs_buf0 : xs_buf1;
            *reinterpret_cast<q4_fitq_u4 *>(xnxt + x_col * 16 + xswz) = nxt_x;
            q4_sync(it);
            cur ^= 1;
        }
    }
}

Q4_DEV void q4k_fitq_mma11_slab128_plain8_kloop(const q4_item & it, int32_t * xs_buf0, int32_t * ws_i,
                                                const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t K,
                                                const int32_t * xsrc, bool x_ok, int32_t nc, int x_col, int x_seg4,
                                                int wv, int row, q4_fitq_i8 & acc0, q4_fitq_i8 & acc1,
                                                q4_fitq_i8 & acc2, q4_fitq_i8 & acc3) {
    const int             xswz  = q4k_fitq_amd_swz16(x_col, x_seg4);
    const int             nstep = (nc + 15) >> 4;
    const int             wr0   = x_col;
    const int             wr1   = x_col + 64;
    const q4_amd_gptr_vu4 rp0   = q4_amd_as_global_vu4(
        reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + wr0) * (uint64_t) K) + (x_seg4 << 2));
    const q4_amd_gptr_vu4 rp1   = q4_amd_as_global_vu4(
        reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + wr1) * (uint64_t) K) + (x_seg4 << 2));
    const q4_amd_gptr_vu4 xg    = x_ok ? q4_amd_as_global_vu4(xsrc + (x_seg4 << 2)) : nullptr;
    const q4_fitq_u4      xmask = {0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u};

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t    k4v = k0 >> 4;
        const q4_fitq_u4 w0  = rp0[k4v];
        const q4_fitq_u4 w1  = rp1[k4v];
        q4_fitq_u4       xv  = {0u, 0u, 0u, 0u};
        if (x_ok) {
            xv = xg[k4v];
        }
        *reinterpret_cast<q4_fitq_u4 *>(ws_i + wr0 * 16 + xswz)    = w0 ^ xmask;
        *reinterpret_cast<q4_fitq_u4 *>(ws_i + wr1 * 16 + xswz)    = w1 ^ xmask;
        *reinterpret_cast<q4_fitq_u4 *>(xs_buf0 + x_col * 16 + xswz) = xv;
        q4_sync(it);

        const int             r  = wv * 16 + row;
        const int32_t * const wa = ws_i + r * 16;
    Q4_UNROLL_N(1)
        for (int seg = 0; seg < 4; ++seg) {
            const int        sw = q4k_fitq_amd_swz16(r, seg);
            const int4       av = *reinterpret_cast<const int4 *>(wa + sw);
            const q4_fitq_i4 af = {av.x, av.y, av.z, av.w};
            {
                const int c = 0 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(xs_buf0 + c * 16 + q4k_fitq_amd_swz16(c, seg));
                acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, q4_fitq_i4{bv.x, bv.y, bv.z, bv.w}, acc0, false);
            }
            if (nstep > 1) {
                const int c = 16 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(xs_buf0 + c * 16 + q4k_fitq_amd_swz16(c, seg));
                acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, q4_fitq_i4{bv.x, bv.y, bv.z, bv.w}, acc1, false);
            }
            if (nstep > 2) {
                const int c = 32 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(xs_buf0 + c * 16 + q4k_fitq_amd_swz16(c, seg));
                acc2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, q4_fitq_i4{bv.x, bv.y, bv.z, bv.w}, acc2, false);
            }
            if (nstep > 3) {
                const int c = 48 + row;
                const int4 bv = *reinterpret_cast<const int4 *>(xs_buf0 + c * 16 + q4k_fitq_amd_swz16(c, seg));
                acc3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, q4_fitq_i4{bv.x, bv.y, bv.z, bv.w}, acc3, false);
            }
        }
        q4_sync(it);
    }
}

Q4_DEV void q4k_fitq_mma11_slab128_epi_col16(const q4_item & it, int32_t * epi, const q4_fitq_i8 & acc_j, int32_t col0,
                                             int32_t nc, int wv, int lane, int row, int hi, const uint16_t * s_row_ptr,
                                             const uint32_t * out_signs, int32_t raw_r0, int32_t log_r0,
                                             float centre_s8, float unit, int32_t rid_base, int32_t out_base,
                                             const q4a_fitq_mma_amd & a) {
    if (col0 >= nc) {
        return;
    }
    q4_sync(it);
    if (col0 + row < nc) {
        int32_t * const dst = epi + row * 128 + wv * 16;
        Q4_UNROLL for (int i = 0; i < 8; ++i) {
            dst[2 * i + hi] = acc_j[i];
        }
    }
    q4_sync(it);

    Q4_UNROLL_N(1)
    for (int sub = 0; sub < 2; ++sub) {
        const int32_t lc = wv + sub * 8;
        const int32_t c  = col0 + lc;
        if (c < nc) {
            const int4    dv4   = *reinterpret_cast<const int4 *>(epi + lc * 128 + lane * 4);
            const int32_t dv[4] = {dv4.x, dv4.y, dv4.z, dv4.w};
            if (a.grouped != 0 && a.shared_x_div > 0) {
                const int32_t raw_c = (a.mm.cols != nullptr) ? a.mm.cols[out_base + c] : -1;
                if (raw_c < 0 || raw_c >= a.mm.T) {
                    continue;
                }
                const int32_t rid = raw_c / a.shared_x_div;
                q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                          a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm, nullptr, 0);
            } else {
                const int32_t rid = rid_base + c;
                q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                          a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm, nullptr, 0);
            }
        }
    }
}
#    endif

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_mma_amd & a) {
    static_assert(NT == q4k_fitq_amd_nt, "q4k_fitq_mma_amd_slab128: requires NT == 256");

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();

    int32_t            m_slab   = 0;
    int32_t            tile_idx = 0;
    int32_t            nc       = 0;
    int32_t            rid_base = 0;
    int32_t            out_base = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_m = N / 128;
        const int32_t n_n = (a.t_count + 63) / 64;
        const int32_t lin = it.bx();
        if (lin >= n_m * n_n) {
            return;
        }
        const int32_t gm       = a.gm > 1 ? a.gm : 1;
        const int32_t grp_size = gm * n_n;
        const int32_t grp      = lin / grp_size;
        const int32_t rem      = lin - grp * grp_size;
        const int32_t m0       = grp * gm;
        const int32_t cur_gm   = (n_m - m0) < gm ? (n_m - m0) : gm;
        const int32_t n_tile   = rem / cur_gm;
        m_slab                 = m0 + (rem - n_tile * cur_gm);
        tile_idx               = n_tile;
        const int32_t col_base = n_tile * 64;
        nc                     = (a.t_count - col_base) < 64 ? (a.t_count - col_base) : 64;
        rid_base               = col_base;
        out_base               = a.t_off + col_base;
        base                   = a.mm.w.data;
        d                      = a.mm.w.fitq[0];
    } else {
        m_slab            = it.bx();
        const int32_t lti = it.by();
        if (m_slab * 128 >= N || lti >= a.t_count) {
            return;
        }
        tile_idx         = lti;
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        nc               = a.mm.tiles[3 * ti + 2];
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64)) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        rid_base = lti * 64;
        out_base = c0;
    }

    const int32_t log_r0 = m_slab * 128;
    if (base == nullptr || log_r0 >= N || nc <= 0) {
        return;
    }

    const int32_t log_blk   = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk   = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0    = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const int32_t n_kt      = K >> 4;
    const int32_t k4_stride = K >> 2;
    const int8_t  code      = d.code;
    const int32_t tb        = code >= 0 ? (q4k_fitq_tile_words(code) * 4) : 0;

    unsigned char * p       = lds;
    int32_t * const xs_buf0 = q4_lds_take<int32_t>(p, 64u * 16u);
    int32_t * const xs_buf1 = q4_lds_take<int32_t>(p, 64u * 16u);
    int32_t * const ws_i    = q4_lds_take<int32_t>(p, 128u * 16u);
    (void) xs_buf1;

    const int32_t xc0       = tid >> 2;  // 0..63
    const int32_t xseg      = tid & 3;   // 0..3
    const int32_t x_raw_col = (xc0 < nc && a.grouped != 0 && a.shared_x_div > 0 && a.mm.cols != nullptr)
                                  ? a.mm.cols[out_base + xc0]
                                  : 0;
    const bool    x0_ok     = (xc0 < nc) &&
                              (!(a.grouped != 0 && a.shared_x_div > 0) ||
                               (a.mm.cols != nullptr && x_raw_col >= 0 && x_raw_col < a.mm.T));
    const int32_t x_rid     = x0_ok ? ((a.grouped != 0 && a.shared_x_div > 0) ? (x_raw_col / a.shared_x_div)
                                                                              : (rid_base + xc0))
                                    : 0;
    const int32_t * const xsrc0 = x0_ok ? (a.xq + (int64_t) x_rid * k4_stride) : nullptr;
    const int             wv    = q4_warp_id(it);
    const int             lane  = (int) q4_lane(it);
    const int             row   = lane & 15;
    const int             hi    = lane >> 4;
    (void) tile_idx;
    (void) row;
    (void) hi;

#    if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
    q4_fitq_i8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_fitq_i8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_fitq_i8 acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    q4_fitq_i8 acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    if (code < 0) {
        q4k_fitq_mma11_slab128_plain8_kloop(it, xs_buf0, ws_i, base, d.off_streams, raw_r0, K, xsrc0, x0_ok, nc, xc0,
                                            xseg, wv, row, acc0, acc1, acc2, acc3);
    } else {
        const int32_t         raw_rt  = (raw_r0 >> 4) + wv;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        switch (code) {
            case 4:
                q4k_fitq_mma11_slab128_packed_fast<4>(it, xs_buf0, xs_buf1, streams, tb, K, xsrc0, x0_ok, nc, xc0, xseg,
                                                      row, hi, m_slab, tile_idx, acc0, acc1, acc2, acc3);
                break;
            case 3:
                q4k_fitq_mma11_slab128_packed_fast<3>(it, xs_buf0, xs_buf1, streams, tb, K, xsrc0, x0_ok, nc, xc0, xseg,
                                                      row, hi, m_slab, tile_idx, acc0, acc1, acc2, acc3);
                break;
            case 5:
                q4k_fitq_mma11_slab128_packed_fast<5>(it, xs_buf0, xs_buf1, streams, tb, K, xsrc0, x0_ok, nc, xc0, xseg,
                                                      row, hi, m_slab, tile_idx, acc0, acc1, acc2, acc3);
                break;
            case 2:
                q4k_fitq_mma11_slab128_packed_fast<2>(it, xs_buf0, xs_buf1, streams, tb, K, xsrc0, x0_ok, nc, xc0, xseg,
                                                      row, hi, m_slab, tile_idx, acc0, acc1, acc2, acc3);
                break;
            case 6:
                q4k_fitq_mma11_slab128_packed_fast<6>(it, xs_buf0, xs_buf1, streams, tb, K, xsrc0, x0_ok, nc, xc0, xseg,
                                                      row, hi, m_slab, tile_idx, acc0, acc1, acc2, acc3);
                break;
            default:
                q4k_fitq_mma11_slab128_packed_fallback(it, xs_buf0, xs_buf1, code, streams, tb, K, xsrc0, x0_ok, nc,
                                                       xc0, xseg, row, hi, acc0, acc1, acc2, acc3);
                break;
        }
    }

    // Fused deterministic 128-pt output FWHT epilogue reusing xs_buf0+xs_buf1 (8 KiB = 16 cols x 128 int32s)
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const bool      is_plain  = (code < 0);
    const float     centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float     unit      = is_plain ? 1.0f : d.unit;
    int32_t * const epi       = xs_buf0;

    Q4_UNROLL_N(1)
    for (int j = 0; j < 4; ++j) {
        const int32_t col0 = j * 16;
        if (col0 >= nc) {
            break;
        }
        const q4_fitq_i8 cur_acc = (j == 0) ? acc0 : (j == 1) ? acc1 : (j == 2) ? acc2 : acc3;
        q4k_fitq_mma11_slab128_epi_col16(it, epi, cur_acc, col0, nc, wv, lane, row, hi, s_row_ptr, out_signs, raw_r0,
                                         log_r0, centre_s8, unit, rid_base, out_base, a);
    }
#    else
    int32_t * const        xs_i   = xs_buf0;
    const int32_t          xswz   = q4k_fitq_amd_swz16(xc0, xseg);
    const int32_t          rr     = tid & 15;
    const int32_t          kt_off = (tid >> 4) & 3;
    const int32_t          mp     = tid >> 6;
    const int32_t          wr0    = code < 0 ? xc0 : (mp * 32 + rr);
    const int32_t          wr1    = code < 0 ? (xc0 + 64) : (mp * 32 + 16 + rr);
    const int32_t          wseg   = code < 0 ? xseg : kt_off;
    const int32_t          wswz   = q4k_fitq_amd_swz16(wr0, wseg);
    const uint8_t * const  sp0 =
        code >= 0 ? (base + d.off_streams + (uint64_t) ((raw_r0 >> 4) + mp * 2) * (uint64_t) n_kt * (uint64_t) tb)
                  : nullptr;
    const uint8_t * const  sp1 =
        code >= 0 ? (base + d.off_streams + (uint64_t) ((raw_r0 >> 4) + mp * 2 + 1) * (uint64_t) n_kt * (uint64_t) tb)
                  : nullptr;
    const uint32_t * const rp0 =
        code < 0 ? reinterpret_cast<const uint32_t *>(base + d.off_streams + (uint64_t) (raw_r0 + xc0) * (uint64_t) K)
                 : nullptr;
    const uint32_t * const rp1 =
        code < 0
            ? reinterpret_cast<const uint32_t *>(base + d.off_streams + (uint64_t) (raw_r0 + xc0 + 64) * (uint64_t) K)
            : nullptr;
    const int4    z4    = {0, 0, 0, 0};
    const int32_t nstep = (nc + 15) >> 4;
    (void) nstep;

#        if defined(Q4_FITQ_AMD_I8_WMMA)
    q4_fitq_i8 acc[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
#        elif defined(Q4_FITQ_AMD_I8_MFMA)
    q4_fitq_i4 acc[2][4];
    Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[r2][j] = {0, 0, 0, 0};
        }
    }
#        else
    const int tx = tid & 15;
    const int ty = tid >> 4;
    int32_t   acc[8][4];
    Q4_UNROLL for (int i = 0; i < 8; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0;
        }
    }
#        endif

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t k4 = (k0 >> 2) + (xseg << 2);
        if (code < 0) {
            const uint4 v0 = *reinterpret_cast<const uint4 *>(rp0 + k4);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(rp1 + k4);
            *reinterpret_cast<int4 *>(ws_i + wr0 * 16 + wswz) = {
                (int32_t) (v0.x ^ 0x80808080u), (int32_t) (v0.y ^ 0x80808080u),
                (int32_t) (v0.z ^ 0x80808080u), (int32_t) (v0.w ^ 0x80808080u)};
            *reinterpret_cast<int4 *>(ws_i + wr1 * 16 + wswz) = {
                (int32_t) (v1.x ^ 0x80808080u), (int32_t) (v1.y ^ 0x80808080u),
                (int32_t) (v1.z ^ 0x80808080u), (int32_t) (v1.w ^ 0x80808080u)};
        } else {
            const int32_t kt = (k0 >> 4) + kt_off;
            *reinterpret_cast<int4 *>(ws_i + wr0 * 16 + wswz) = q4k_fitq_amd_load_packed16(code, sp0, tb, kt, rr);
            *reinterpret_cast<int4 *>(ws_i + wr1 * 16 + wswz) = q4k_fitq_amd_load_packed16(code, sp1, tb, kt, rr);
        }
        *reinterpret_cast<int4 *>(xs_i + xc0 * 16 + xswz) =
            x0_ok ? *reinterpret_cast<const int4 *>(xsrc0 + k4) : z4;
        q4_sync(it);

#        if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
        const int             r  = wv * 16 + row;
        const int32_t * const wa = ws_i + r * 16;
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            const int        sw = q4k_fitq_amd_swz16(r, seg);
            const q4_fitq_i2 af = {wa[sw + 2 * hi + 0], wa[sw + 2 * hi + 1]};
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                if (j < nstep) {
                    const int             c  = 16 * j + row;
                    const int32_t * const xb = xs_i + c * 16 + q4k_fitq_amd_swz16(c, seg) + 2 * hi;
                    const q4_fitq_i2      bf = {xb[0], xb[1]};
                    acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf, acc[j], false);
                }
            }
        }
#        elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 16
        Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
            const int             r  = wv * 32 + r2 * 16 + row;
            const int32_t * const wa = ws_i + r * 16;
            Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
                const int32_t af = wa[q4k_fitq_amd_swz16(r, seg) + hi];
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    if (j < nstep) {
                        const int     c  = 16 * j + row;
                        const int32_t bf = xs_i[c * 16 + q4k_fitq_amd_swz16(c, seg) + hi];
                        acc[r2][j]       = __builtin_amdgcn_mfma_i32_16x16x16i8(af, bf, acc[r2][j], 0, 0, 0);
                    }
                }
            }
        }
#        elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 32
        Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
            const int             r  = wv * 32 + r2 * 16 + row;
            const int32_t * const wa = ws_i + r * 16;
            Q4_UNROLL for (int p2 = 0; p2 < 2; ++p2) {
                const int     s0 = q4k_fitq_amd_swz16(r, 2 * p2 + 0);
                const int     s1 = q4k_fitq_amd_swz16(r, 2 * p2 + 1);
                const int32_t a0 = hi < 2 ? wa[s0 + 2 * hi] : wa[s1 + 2 * (hi - 2)];
                const int32_t a1 = hi < 2 ? wa[s0 + 2 * hi + 1] : wa[s1 + 2 * (hi - 2) + 1];
                const int64_t af = (int64_t) ((uint64_t) (uint32_t) a0 | ((uint64_t) (uint32_t) a1 << 32));
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    if (j < nstep) {
                        const int             c  = 16 * j + row;
                        const int32_t * const xb = xs_i + c * 16;
                        const int             b0 = hi < 2 ? xb[q4k_fitq_amd_swz16(c, 2 * p2 + 0) + 2 * hi]
                                                          : xb[q4k_fitq_amd_swz16(c, 2 * p2 + 1) + 2 * (hi - 2)];
                        const int             b1 = hi < 2 ? xb[q4k_fitq_amd_swz16(c, 2 * p2 + 0) + 2 * hi + 1]
                                                          : xb[q4k_fitq_amd_swz16(c, 2 * p2 + 1) + 2 * (hi - 2) + 1];
                        const int64_t         bf = (int64_t) ((uint64_t) (uint32_t) b0 | ((uint64_t) (uint32_t) b1 << 32));
                        acc[r2][j]               = __builtin_amdgcn_mfma_i32_16x16x32_i8(af, bf, acc[r2][j], 0, 0, 0);
                    }
                }
            }
        }
#        else
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            Q4_UNROLL for (int s4 = 0; s4 < 4; ++s4) {
                int32_t av[8], bv[4];
                Q4_UNROLL for (int i = 0; i < 8; ++i) {
                    const int r = ty * 8 + i;
                    av[i]       = ws_i[r * 16 + q4k_fitq_amd_swz16(r, seg) + s4];
                }
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const int c = tx * 4 + j;
                    bv[j]       = xs_i[c * 16 + q4k_fitq_amd_swz16(c, seg) + s4];
                }
                Q4_UNROLL for (int i = 0; i < 8; ++i) {
                    Q4_UNROLL for (int j = 0; j < 4; ++j) {
                        acc[i][j] = q4_dp4a(av[i], bv[j], acc[i][j]);
                    }
                }
            }
        }
#        endif
        if (k0 + 64 < K) {
            q4_sync(it);
        }
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const bool      is_plain  = (code < 0);
    const float     centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float     unit      = is_plain ? 1.0f : d.unit;
    int32_t * const epi       = xs_buf0;
    constexpr int   nw_e      = NT / Q4_WARP;
    constexpr int   rpl_e     = 128 / Q4_WARP;

    q4_sync(it);
    Q4_UNROLL_N(1)
    for (int j = 0; j < 4; ++j) {
        const int32_t col0 = 16 * j;
        if (col0 < nc) {
            if (j > 0) {
                q4_sync(it);
            }
#        if defined(Q4_FITQ_AMD_I8_WMMA)
            if (col0 + row < nc) {
                int32_t * const dst = epi + row * 128 + wv * 16;
                Q4_UNROLL for (int i = 0; i < 8; ++i) {
                    dst[8 * hi + i] = acc[j][i];
                }
            }
#        elif defined(Q4_FITQ_AMD_I8_MFMA)
            if (col0 + row < nc) {
                Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
                    int32_t * const dst = epi + row * 128 + wv * 32 + r2 * 16;
                    Q4_UNROLL for (int i = 0; i < 4; ++i) {
                        dst[4 * hi + i] = acc[r2][j][i];
                    }
                }
            }
#        else
            if ((tx >> 2) == j) {
                const int lc0 = (tx & 3) * 4;
                Q4_UNROLL for (int c4 = 0; c4 < 4; ++c4) {
                    if (col0 + lc0 + c4 < nc) {
                        int32_t * const dst = epi + (lc0 + c4) * 128 + ty * 8;
                        Q4_UNROLL for (int i = 0; i < 8; ++i) {
                            dst[i] = acc[i][c4];
                        }
                    }
                }
            }
#        endif
            q4_sync(it);

            for (int sub = 0; sub < 16 / nw_e; ++sub) {
                const int32_t lc = wv + sub * nw_e;
                const int32_t c  = col0 + lc;
                if (c < nc) {
                    int32_t dv[rpl_e];
                    Q4_UNROLL for (int i = 0; i < rpl_e; ++i) {
                        dv[i] = epi[lc * 128 + lane * rpl_e + i];
                    }
                    if (a.grouped != 0 && a.shared_x_div > 0) {
                        const int32_t raw_c = (a.mm.cols != nullptr) ? a.mm.cols[out_base + c] : -1;
                        if (raw_c < 0 || raw_c >= a.mm.T) {
                            continue;
                        }
                        const int32_t rid = raw_c / a.shared_x_div;
                        q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                                  a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm,
                                                  nullptr, 0);
                    } else {
                        const int32_t rid = rid_base + c;
                        q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                                  a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm,
                                                  nullptr, 0);
                    }
                }
            }
        }
    }
#    endif
}

// ================================================================================================================
// Kernel 3: Legacy 64x64x64 INT8 MMA fallback (rot_out != 128 or N % 128 != 0)
template <int NT>
Q4_DEV void q4k_fitq_mma_amd_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_mma_amd & a) {
    static_assert(NT == q4k_fitq_amd_nt, "q4k_fitq_mma_amd_gemm: requires NT == 256");

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();

    int32_t            m_tile   = 0;
    int32_t            nc       = 0;
    int32_t            rid_base = 0;
    int32_t            out_base = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_m = (N + 63) / 64;
        const int32_t n_n = (a.t_count + 63) / 64;
        const int32_t lin = it.bx();
        if (lin >= n_m * n_n) {
            return;
        }
        const int32_t gm       = a.gm > 1 ? a.gm : 1;
        const int32_t grp_size = gm * n_n;
        const int32_t grp      = lin / grp_size;
        const int32_t rem      = lin - grp * grp_size;
        const int32_t m0       = grp * gm;
        const int32_t cur_gm   = (n_m - m0) < gm ? (n_m - m0) : gm;
        const int32_t n_tile   = rem / cur_gm;
        m_tile                 = m0 + (rem - n_tile * cur_gm);
        const int32_t col_base = n_tile * 64;
        nc                     = (a.t_count - col_base) < 64 ? (a.t_count - col_base) : 64;
        rid_base               = col_base;
        out_base               = a.t_off + col_base;
        base                   = a.mm.w.data;
        d                      = a.mm.w.fitq[0];
    } else {
        m_tile            = it.bx();
        const int32_t lti = it.by();
        if (m_tile * 64 >= N || lti >= a.t_count) {
            return;
        }
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        nc               = a.mm.tiles[3 * ti + 2];
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64)) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        rid_base = lti * 64;
        out_base = c0;
    }

    const int32_t m_base = m_tile * 64;
    if (base == nullptr || m_base >= N || nc <= 0) {
        return;
    }

    unsigned char * p    = lds;
    int32_t * const ws_i = q4_lds_take<int32_t>(p, (size_t) q4k_fitq_amd_bm * (size_t) q4k_fitq_amd_ld4);
    int32_t * const xs_i = q4_lds_take<int32_t>(p, (size_t) q4k_fitq_amd_bn * (size_t) q4k_fitq_amd_ld4);
    float * const   sr_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bm);
    float * const   xs_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bn);
    float * const   xm_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bn);

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const int32_t          n_kt      = K >> 4;
    const int32_t          k4_stride = K >> 2;
    const int32_t          nw        = is_plain ? 0 : q4k_fitq_tile_words(d.code);
    const int32_t          tb        = nw * 4;

    if (tid < 64) {
        const int32_t gr = m_base + tid;
        if (gr < N) {
            const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
            const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
            const int32_t raw_r   = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
            sr_s[tid]             = q4_f16_to_f32(s_row_ptr[raw_r]);
        } else {
            sr_s[tid] = 0.0f;
        }
    } else if (tid < 128) {
        const int32_t c = tid - 64;
        if (c < nc) {
            xs_s[c] = a.x_scale[rid_base + c];
            xm_s[c] = (float) a.x_sum[rid_base + c];
        } else {
            xs_s[c] = 0.0f;
            xm_s[c] = 0.0f;
        }
    }
    q4_sync(it);

#    if defined(Q4_FITQ_AMD_I8_MFMA)
    const int  wv   = q4_warp_id(it);
    const int  lane = (int) q4_lane(it);
    const int  row  = lane & 15;
    const int  hi   = lane >> 4;
    const int  rt   = wv * 16;
    const int  ct   = 0;
    q4_fitq_i4 acc[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        acc[j] = {0, 0, 0, 0};
    }
#    elif defined(Q4_FITQ_AMD_I8_WMMA)
    const int  wv   = q4_warp_id(it);
    const int  lane = (int) q4_lane(it);
    const int  row  = lane & 15;
    const int  hi   = lane >> 4;
    const int  rt   = (wv >> 1) * 16;
    const int  ct   = (wv & 1) * 32;
    q4_fitq_i8 acc[2];
    acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};
#    else
    const int tx = tid & 15;
    const int ty = tid >> 4;
    int32_t   acc[4][4];
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0;
        }
    }
#    endif

    const int32_t tg     = tid >> 4;
    const int32_t rr     = tid & 15;
    const int32_t m_st   = tg >> 2;
    const int32_t kt_off = tg & 3;
    const int32_t x_col  = tid >> 2;
    const int32_t x_seg4 = tid & 3;

    const int32_t log_r0  = m_base + m_st * 16;
    const bool    st_ok   = (log_r0 < N);
    const int32_t log_blk = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0  = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const uint8_t * const st_ptr =
        (!is_plain && st_ok)
            ? (base + d.off_streams + (uint64_t) (raw_r0 >> 4) * (uint64_t) n_kt * (uint64_t) tb)
            : nullptr;

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t kt   = (k0 >> 4) + kt_off;
        int32_t *     wdst = ws_i + (m_st * 16 + rr) * q4k_fitq_amd_ld4 + (kt_off << 2);
        if (!st_ok || log_r0 + rr >= N || kt >= n_kt) {
            wdst[0] = 0;
            wdst[1] = 0;
            wdst[2] = 0;
            wdst[3] = 0;
        } else if (is_plain) {
            const uint32_t * rp = reinterpret_cast<const uint32_t *>(
                base + d.off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K + (uint64_t) (kt << 4));
            wdst[0] = (int32_t) (rp[0] ^ 0x80808080u);
            wdst[1] = (int32_t) (rp[1] ^ 0x80808080u);
            wdst[2] = (int32_t) (rp[2] ^ 0x80808080u);
            wdst[3] = (int32_t) (rp[3] ^ 0x80808080u);
        } else {
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(st_ptr + (uint64_t) kt * (uint64_t) tb);
            uint32_t         q0, q1, q2, q3;
            switch (d.code) {
                case 4: q4k_fitq_decode_row4<4>(tw, rr, q0, q1, q2, q3); break;
                case 5: q4k_fitq_decode_row4<5>(tw, rr, q0, q1, q2, q3); break;
                case 6: q4k_fitq_decode_row4<6>(tw, rr, q0, q1, q2, q3); break;
                case 2: q4k_fitq_decode_row4<2>(tw, rr, q0, q1, q2, q3); break;
                case 3: q4k_fitq_decode_row4<3>(tw, rr, q0, q1, q2, q3); break;
                default:
                    q0 = q4k_fitq_decode_step(d.code, tw, (rr << 2) + 0);
                    q1 = q4k_fitq_decode_step(d.code, tw, (rr << 2) + 1);
                    q2 = q4k_fitq_decode_step(d.code, tw, (rr << 2) + 2);
                    q3 = q4k_fitq_decode_step(d.code, tw, (rr << 2) + 3);
                    break;
            }
            wdst[0] = (int32_t) (q0 ^ 0x80808080u);
            wdst[1] = (int32_t) (q1 ^ 0x80808080u);
            wdst[2] = (int32_t) (q2 ^ 0x80808080u);
            wdst[3] = (int32_t) (q3 ^ 0x80808080u);
        }

        int32_t * xdst = xs_i + x_col * q4k_fitq_amd_ld4 + (x_seg4 << 2);
        const int32_t x_k4 = (k0 >> 2) + (x_seg4 << 2);
        if (x_col < nc && x_k4 < k4_stride) {
            const int32_t * xsrc = a.xq + (int64_t) (rid_base + x_col) * k4_stride + x_k4;
            xdst[0]              = xsrc[0];
            xdst[1]              = xsrc[1];
            xdst[2]              = xsrc[2];
            xdst[3]              = xsrc[3];
        } else {
            xdst[0] = 0;
            xdst[1] = 0;
            xdst[2] = 0;
            xdst[3] = 0;
        }
        q4_sync(it);

#    if defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 16
        const int32_t * wa = ws_i + (rt + row) * q4k_fitq_amd_ld4;
        Q4_UNROLL for (int k4_i = 0; k4_i < q4k_fitq_amd_bk4; k4_i += 4) {
            const int32_t af = wa[k4_i + hi];
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int32_t bf = xs_i[(ct + 16 * j + row) * q4k_fitq_amd_ld4 + k4_i + hi];
                acc[j]           = __builtin_amdgcn_mfma_i32_16x16x16i8(af, bf, acc[j], 0, 0, 0);
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 32
        const int32_t * wa = ws_i + (rt + row) * q4k_fitq_amd_ld4;
        Q4_UNROLL for (int k4_i = 0; k4_i < q4k_fitq_amd_bk4; k4_i += 8) {
            const uint64_t au = (uint64_t) (uint32_t) wa[k4_i + 2 * hi + 0] |
                                ((uint64_t) (uint32_t) wa[k4_i + 2 * hi + 1] << 32);
            const int64_t  af = (int64_t) au;
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int32_t * xb = xs_i + (ct + 16 * j + row) * q4k_fitq_amd_ld4 + k4_i + 2 * hi;
                const uint64_t  bu = (uint64_t) (uint32_t) xb[0] | ((uint64_t) (uint32_t) xb[1] << 32);
                acc[j]             = __builtin_amdgcn_mfma_i32_16x16x32_i8(af, (int64_t) bu, acc[j], 0, 0, 0);
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
        const int32_t * wa = ws_i + (rt + row) * q4k_fitq_amd_ld4;
        Q4_UNROLL for (int k4_i = 0; k4_i < q4k_fitq_amd_bk4; k4_i += 4) {
            const q4_fitq_i4 af = {wa[k4_i + 0], wa[k4_i + 1], wa[k4_i + 2], wa[k4_i + 3]};
            Q4_UNROLL for (int j = 0; j < 2; ++j) {
                const int32_t *  xb = xs_i + (ct + 16 * j + row) * q4k_fitq_amd_ld4 + k4_i;
                const q4_fitq_i4 bf = {xb[0], xb[1], xb[2], xb[3]};
                acc[j]              = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, acc[j], false);
            }
        }
#    elif defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
        const int32_t * wa = ws_i + (rt + row) * q4k_fitq_amd_ld4;
        Q4_UNROLL for (int k4_i = 0; k4_i < q4k_fitq_amd_bk4; k4_i += 4) {
            const q4_fitq_i2 af = {wa[k4_i + 2 * hi + 0], wa[k4_i + 2 * hi + 1]};
            Q4_UNROLL for (int j = 0; j < 2; ++j) {
                const int32_t *  xb = xs_i + (ct + 16 * j + row) * q4k_fitq_amd_ld4 + k4_i + 2 * hi;
                const q4_fitq_i2 bf = {xb[0], xb[1]};
                acc[j]              = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf, acc[j], false);
            }
        }
#    else
        Q4_UNROLL for (int k4_i = 0; k4_i < q4k_fitq_amd_bk4; ++k4_i) {
            int32_t av[4], bv[4];
            Q4_UNROLL for (int i = 0; i < 4; ++i) {
                av[i] = ws_i[(ty * 4 + i) * q4k_fitq_amd_ld4 + k4_i];
            }
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                bv[j] = xs_i[(tx * 4 + j) * q4k_fitq_amd_ld4 + k4_i];
            }
            Q4_UNROLL for (int i = 0; i < 4; ++i) {
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    acc[i][j] = q4_dp4a(av[i], bv[j], acc[i][j]);
                }
            }
        }
#    endif
        q4_sync(it);
    }

    auto emit = [&](int32_t lr, int32_t lc, int32_t dot) {
        const int32_t gr = m_base + lr;
        if (gr >= N || lc >= nc) {
            return;
        }
        const float val = ((float) dot - centre_s8 * xm_s[lc]) * (unit * xs_s[lc] * sr_s[lr]);
        if (a.direct_out != 0) {
            q4k_fitq_store_epi(a.mm, gr, out_base + lc, val);
        } else {
            a.part_f32[(int64_t) (rid_base + lc) * N + gr] = val;
        }
    };

#    if defined(Q4_FITQ_AMD_I8_MFMA)
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        const int32_t lc = ct + 16 * j + row;
        Q4_UNROLL for (int i = 0; i < 4; ++i) {
            emit(rt + 4 * hi + i, lc, acc[j][i]);
        }
    }
#    elif defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
    Q4_UNROLL for (int j = 0; j < 2; ++j) {
        const int32_t lc = ct + 16 * j + row;
        Q4_UNROLL for (int i = 0; i < 8; ++i) {
            emit(rt + 2 * i + hi, lc, acc[j][i]);
        }
    }
#    elif defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
    Q4_UNROLL for (int j = 0; j < 2; ++j) {
        const int32_t lc = ct + 16 * j + row;
        Q4_UNROLL for (int i = 0; i < 8; ++i) {
            emit(rt + 8 * hi + i, lc, acc[j][i]);
        }
    }
#    else
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            emit(ty * 4 + i, tx * 4 + j, acc[i][j]);
        }
    }
#    endif
}

#else

template <int NT>
Q4_DEV void q4k_fitq_amd_deq_w_i8(const q4_item &, unsigned char *, const q4a_fitq_amd_deq_w &) {}

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_dense128x128(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_slab128(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_gemm(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

#endif
