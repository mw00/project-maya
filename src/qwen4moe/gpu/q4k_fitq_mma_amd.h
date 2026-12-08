// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_mma_amd.h - AMD HIP INT8 matrix-unit GEMM for FITQ 1.0 prompt prefill (2-D dense and grouped MoE):
//   - RDNA 3 / 3.5 (__GFX11__, wave32): 128x64x64 slab GEMM with direct register-operand weight decoding
//     (zero weight LDS for packed codes t2..t6), XOR-swizzled double-buffered activation LDS (ds_read_b128 /
//     ds_write_b128, 1 barrier per 64-col K-round), coalesced plain8 staging, and fused in-wave 128-pt output FWHT
//     epilogue (eliminating part_f32 and finalize launches).
//   - RDNA 4 (__GFX12__, wave32):       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12
//   - CDNA 2/3/4 (gfx90a/942/950, w64): __builtin_amdgcn_mfma_i32_16x16x16i8 / 16x16x32_i8
//   - RDNA 2 / GCN5 fallback:           tiled q4_dp4a over staged int8 LDS tiles
// Zero host-side arch-name checks, zero Q4_WARP in host launch code, zero FP64, zero fixed GPU grids.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_amd_dec.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_tc_f16.h"  // q4k_fitq_plan_swizzle

#include <cstddef>
#include <cstdint>

struct q4a_fitq_mma_amd {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;  // packed int8 rotated activations [t_count or bt*64][K / 4]
    const float *   x_scale    = nullptr;  // per-row activation scale [t_count or bt*64]
    const int32_t * x_sum      = nullptr;  // per-row exact sum of int8 xq [t_count or bt*64]
    float *         part_f32   = nullptr;  // pre-FWHT float output [rows][N] when direct_out == 0
    int32_t         t_off      = 0;        // starting token (grouped == 0) or starting tile (grouped == 1)
    int32_t         t_count    = 0;        // tokens in chunk (grouped == 0) or tiles in batch (grouped == 1)
    int32_t         gm         = 1;        // L2 CTA swizzle width (from q4k_fitq_plan_swizzle)
    int32_t         grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out = 0;        // 1 when rot_out <= 1 (or fused 128-pt epilogue)
};

constexpr int q4k_fitq_amd_nt  = 256;
constexpr int q4k_fitq_amd_bm  = 64;
constexpr int q4k_fitq_amd_bn  = 64;
constexpr int q4k_fitq_amd_bk  = 64;
constexpr int q4k_fitq_amd_bk4 = q4k_fitq_amd_bk / 4;   // 16 int32s (64 int8s) per K-round
constexpr int q4k_fitq_amd_ld4 = q4k_fitq_amd_bk4 + 1;  // 17 int32s padded stride (avoids LDS bank conflicts)

Q4_HD size_t q4k_fitq_mma_amd_lds() {
    // ws_i[64*17] + xs_i[64*17] (8704 B) + sr_s[64] + xs_s[64] + xm_s[64] (768 B) = 9472 B
    return q4k_fitq_align16((size_t) q4k_fitq_amd_bm * q4k_fitq_amd_ld4 * sizeof(int32_t)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * q4k_fitq_amd_ld4 * sizeof(int32_t)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bm * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_amd_bn * sizeof(float));
}

// LDS for 128x64x64 slab GEMM with fused 128-pt output FWHT:
//   xs_i[2][64 * 16] = 8192 B (also reused as epi[16][128] int32 = 8192 B)
//   ws_i[128 * 16]   = 8192 B (used by plain8 and non-gfx11 targets)
//   Total = 16384 B (4 WGs fit in 64 KiB LDS)
Q4_HD size_t q4k_fitq_mma_amd_slab128_lds() {
    return 16384u;
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

#    if defined(__HIP_DEVICE_COMPILE__)
#        if defined(__gfx90a__)
#            define Q4_FITQ_AMD_I8_MFMA 16
#        elif defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#            define Q4_FITQ_AMD_I8_MFMA 32
#        elif defined(__GFX11__)
#            define Q4_FITQ_AMD_I8_WMMA 11
#        elif defined(__GFX12__)
#            define Q4_FITQ_AMD_I8_WMMA 12
#        endif
#    endif

typedef int32_t q4_fitq_i2 __attribute__((ext_vector_type(2)));
typedef int32_t q4_fitq_i4 __attribute__((ext_vector_type(4)));
typedef int32_t q4_fitq_i8 __attribute__((ext_vector_type(8)));

// ----------------------------------------------------------------------------------------------------------------
// Fast 128x64x64 slab GEMM with fused 128-pt output FWHT epilogue (rot_out == 128, N % 128 == 0, K % 64 == 0).
// On RDNA 3/3.5 (__GFX11__):
//   - Packed codes t2..t6: 0 weight LDS! Each wave w (0..7) owns 16-row strip w, decodes 2 K-tiles per step
//     directly into WMMA operand registers via q4k_fitq_decode_row4<CODE> + __shfl_xor(16), and multiplies against
//     4 token-16 columns (BN=64) from XOR-swizzled double-buffered activation LDS (ds_read_b128, 1 barrier/64-col).
//   - Plain8 (d.code < 0): coalesced 64-byte-per-row uint4 loads into XOR-swizzled ws_i + WMMA.
//   - Epilogue reuses xs_i (8192 B = 16 cols x 128 rows) and runs q4k_fitq_amd_epi_128_wave (0 extra barriers).

#    if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11

template <int CODE>
Q4_DEV void q4k_fitq_mma11_slab128_packed_kloop(const q4_item & it, int32_t * xs_buf0, int32_t * xs_buf1,
                                                const uint8_t * streams, int32_t tb, int32_t K, const int32_t * xq_base,
                                                int32_t k4_stride, int32_t nc, int x_col, int x_seg4, int row, int hi,
                                                q4_fitq_i8 (&acc)[4]) {
    const bool      x_ok = (x_col < nc);
    const int32_t * xsrc = x_ok ? (xq_base + (int64_t) x_col * k4_stride) : nullptr;
    const int       xswz = (x_seg4 ^ (x_col & 3)) << 2;

    // Prologue: load K-round 0 of activations into xs_buf0
    {
        int4 xv = {0, 0, 0, 0};
        if (x_ok) {
            xv = *reinterpret_cast<const int4 *>(xsrc + (x_seg4 << 2));
        }
        *reinterpret_cast<int4 *>(xs_buf0 + x_col * 16 + xswz) = xv;
    }
    q4_sync(it);

    int cur = 0;
    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        // Overlap next K-round's activation fetch into registers under this round's WMMAs
        int4 nxt_x = {0, 0, 0, 0};
        if (k0 + 64 < K && x_ok) {
            nxt_x = *reinterpret_cast<const int4 *>(xsrc + ((k0 + 64) >> 2) + (x_seg4 << 2));
        }

        const int32_t * const xcur    = cur ? xs_buf1 : xs_buf0;
        const int32_t         kt_base = k0 >> 4;

        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            const int32_t    my_kt = kt_base + 2 * p + hi;
            const uint32_t * tw    = reinterpret_cast<const uint32_t *>(streams + (uint64_t) my_kt * (uint64_t) tb);
            uint32_t         q0, q1, q2, q3;
            q4k_fitq_decode_row4<CODE>(tw, row, q0, q1, q2, q3);
            const int32_t s0 = (int32_t) (q0 ^ 0x80808080u);
            const int32_t s1 = (int32_t) (q1 ^ 0x80808080u);
            const int32_t s2 = (int32_t) (q2 ^ 0x80808080u);
            const int32_t s3 = (int32_t) (q3 ^ 0x80808080u);
            const int32_t o0 = __shfl_xor(s0, 16, 32);
            const int32_t o1 = __shfl_xor(s1, 16, 32);
            const int32_t o2 = __shfl_xor(s2, 16, 32);
            const int32_t o3 = __shfl_xor(s3, 16, 32);

            const q4_fitq_i4 af0 = hi ? q4_fitq_i4{o0, o1, o2, o3} : q4_fitq_i4{s0, s1, s2, s3};
            const q4_fitq_i4 af1 = hi ? q4_fitq_i4{s0, s1, s2, s3} : q4_fitq_i4{o0, o1, o2, o3};

            const int sw0 = ((2 * p + 0) ^ (row & 3)) << 2;
            const int sw1 = ((2 * p + 1) ^ (row & 3)) << 2;

            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int32_t * const xb = xcur + (16 * j + row) * 16;
                const int4            b0 = *reinterpret_cast<const int4 *>(xb + sw0);
                const q4_fitq_i4      bf0 = {b0.x, b0.y, b0.z, b0.w};
                acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, acc[j], false);
                const int4            b1 = *reinterpret_cast<const int4 *>(xb + sw1);
                const q4_fitq_i4      bf1 = {b1.x, b1.y, b1.z, b1.w};
                acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, acc[j], false);
            }
        }

        if (k0 + 64 < K) {
            int32_t * const xnxt                           = cur ? xs_buf0 : xs_buf1;
            *reinterpret_cast<int4 *>(xnxt + x_col * 16 + xswz) = nxt_x;
            q4_sync(it);
            cur ^= 1;
        }
    }
}

Q4_DEV void q4k_fitq_mma11_slab128_plain8_kloop(const q4_item & it, int32_t * xs_buf0, int32_t * ws_i,
                                                const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t K,
                                                const int32_t * xq_base, int32_t k4_stride, int32_t nc, int x_col,
                                                int x_seg4, int wv, int row, q4_fitq_i8 (&acc)[4]) {
    const bool      x_ok = (x_col < nc);
    const int32_t * xsrc = x_ok ? (xq_base + (int64_t) x_col * k4_stride) : nullptr;
    const int       xswz = (x_seg4 ^ (x_col & 3)) << 2;
    const int       wr0  = x_col;       // 0..63
    const int       wr1  = x_col + 64;  // 64..127
    const uint32_t * rp0 =
        reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + wr0) * (uint64_t) K);
    const uint32_t * rp1 =
        reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + wr1) * (uint64_t) K);

    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        const int32_t k4 = (k0 >> 2) + (x_seg4 << 2);
        // 4 threads read 64 contiguous bytes of each row -> 100% coalesced cache-line loads
        const uint4 w0 = *reinterpret_cast<const uint4 *>(rp0 + k4);
        const uint4 w1 = *reinterpret_cast<const uint4 *>(rp1 + k4);
        const int4  s0 = {(int32_t) (w0.x ^ 0x80808080u), (int32_t) (w0.y ^ 0x80808080u),
                          (int32_t) (w0.z ^ 0x80808080u), (int32_t) (w0.w ^ 0x80808080u)};
        const int4  s1 = {(int32_t) (w1.x ^ 0x80808080u), (int32_t) (w1.y ^ 0x80808080u),
                          (int32_t) (w1.z ^ 0x80808080u), (int32_t) (w1.w ^ 0x80808080u)};
        *reinterpret_cast<int4 *>(ws_i + wr0 * 16 + xswz) = s0;
        *reinterpret_cast<int4 *>(ws_i + wr1 * 16 + xswz) = s1;

        int4 xv = {0, 0, 0, 0};
        if (x_ok) {
            xv = *reinterpret_cast<const int4 *>(xsrc + k4);
        }
        *reinterpret_cast<int4 *>(xs_buf0 + x_col * 16 + xswz) = xv;

        q4_sync(it);

        const int32_t * const wa = ws_i + (wv * 16 + row) * 16;
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            const int        sw = (seg ^ (row & 3)) << 2;
            const int4       av = *reinterpret_cast<const int4 *>(wa + sw);
            const q4_fitq_i4 af = {av.x, av.y, av.z, av.w};
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int4       bv = *reinterpret_cast<const int4 *>(xs_buf0 + (16 * j + row) * 16 + sw);
                const q4_fitq_i4 bf = {bv.x, bv.y, bv.z, bv.w};
                acc[j]              = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, acc[j], false);
            }
        }

        q4_sync(it);
    }
}

#    endif  // Q4_FITQ_AMD_I8_WMMA == 11

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_mma_amd & a) {
    static_assert(NT == q4k_fitq_amd_nt, "q4k_fitq_mma_amd_slab128: requires NT == 256");

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();

    int32_t            m_slab   = 0;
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
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        nc               = a.mm.tiles[3 * ti + 2];
        if (e < 0 || nc <= 0) {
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
    const int32_t x_col     = tid >> 2;  // 0..63
    const int32_t x_seg4    = tid & 3;   // 0..3

    unsigned char * p       = lds;
    int32_t * const xs_buf0 = q4_lds_take<int32_t>(p, 64u * 16u);
    int32_t * const xs_buf1 = q4_lds_take<int32_t>(p, 64u * 16u);
    int32_t * const ws_i    = q4_lds_take<int32_t>(p, 128u * 16u);

    const int32_t * const xq_base = a.xq + (int64_t) rid_base * k4_stride;

#    if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 11
    const int wv   = q4_warp_id(it);  // 0..7
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;  // 0..1

    q4_fitq_i8 acc[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    if (d.code < 0) {
        q4k_fitq_mma11_slab128_plain8_kloop(it, xs_buf0, ws_i, base, d.off_streams, raw_r0, K, xq_base, k4_stride, nc,
                                            x_col, x_seg4, wv, row, acc);
    } else {
        const int32_t         nw      = q4k_fitq_tile_words(d.code);
        const int32_t         tb      = nw * 4;
        const int32_t         raw_rt  = (raw_r0 >> 4) + wv;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        switch (d.code) {
            case 4:
                q4k_fitq_mma11_slab128_packed_kloop<4>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            case 5:
                q4k_fitq_mma11_slab128_packed_kloop<5>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            case 6:
                q4k_fitq_mma11_slab128_packed_kloop<6>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            case 2:
                q4k_fitq_mma11_slab128_packed_kloop<2>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            case 3:
                q4k_fitq_mma11_slab128_packed_kloop<3>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            case 1:
                q4k_fitq_mma11_slab128_packed_kloop<1>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
            default:
                q4k_fitq_mma11_slab128_packed_kloop<0>(it, xs_buf0, xs_buf1, streams, tb, K, xq_base, k4_stride, nc,
                                                       x_col, x_seg4, row, hi, acc);
                break;
        }
    }

    // Fused deterministic 128-pt output FWHT epilogue reusing xs_buf0+xs_buf1 (8192 B = 16 cols x 128 int32s)
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const bool  is_plain  = (d.code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;
    int32_t * const epi   = xs_buf0;  // 2048 int32_t contiguous across xs_buf0 and xs_buf1

    q4_sync(it);
    for (int j = 0; j < 4; ++j) {
        const int32_t col0 = 16 * j;
        if (col0 >= nc) {
            break;
        }
        if (j > 0) {
            q4_sync(it);
        }
        if (col0 + row < nc) {
            int32_t * const dst = epi + row * 128 + wv * 16;
            Q4_UNROLL for (int i = 0; i < 8; ++i) {
                dst[2 * i + hi] = acc[j][i];
            }
        }
        q4_sync(it);

        // Each of the 8 waves finishes 2 columns via zero-barrier in-wave 128-pt FWHT
        Q4_UNROLL for (int sub = 0; sub < 2; ++sub) {
            const int32_t lc = wv + sub * 8;
            const int32_t c  = col0 + lc;
            if (c < nc) {
                const int4    dv4  = *reinterpret_cast<const int4 *>(epi + lc * 128 + lane * 4);
                const int32_t dv[4] = {dv4.x, dv4.y, dv4.z, dv4.w};
                const int32_t rid   = rid_base + c;
                q4k_fitq_amd_epi_128_wave(lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                          a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm, nullptr, 0);
            }
        }
    }
#    else
    // Generic 128-row slab GEMM for non-gfx11 AMD targets (RDNA4, CDNA2/3/4, RDNA2)
    // Uses ws_i[128*16] + xs_buf0[64*16] (swizzled) and the same fused in-wave 128-pt epilogue.
    const int wv   = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;
    const bool x_ok = (x_col < nc);
    const int32_t * xsrc = x_ok ? (xq_base + (int64_t) x_col * k4_stride) : nullptr;
    const int xswz = (x_seg4 ^ (x_col & 3)) << 2;

#        if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
    q4_fitq_i8 acc[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
#        elif defined(Q4_FITQ_AMD_I8_MFMA)
    // 4 waves of 64 lanes: wave wv owns 32 rows (2 strips of 16) x 64 cols (4 strips of 16)
    q4_fitq_i4 acc[2][4];
    Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[r2][j] = {0, 0, 0, 0};
        }
    }
#        else
    // RDNA2/GCN5 dp4a fallback: 16x16 threads, each owns 8 rows x 4 cols
    const int tx = tid & 15;
    const int ty = tid >> 4;
    int32_t   acc[8][4];
    Q4_UNROLL for (int i = 0; i < 8; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0;
        }
    }
#        endif

    const int32_t nw = d.code >= 0 ? q4k_fitq_tile_words(d.code) : 0;
    const int32_t tb = nw * 4;
    for (int32_t k0 = 0; k0 < K; k0 += 64) {
        // Stage 128 rows of weights (2 rows per 4-thread group for plain8, or 2 strips per 16-thread group for packed)
        if (d.code < 0) {
            const int32_t    k4  = (k0 >> 2) + (x_seg4 << 2);
            const uint32_t * rp0 = reinterpret_cast<const uint32_t *>(base + d.off_streams + (uint64_t) (raw_r0 + x_col) * K);
            const uint32_t * rp1 = reinterpret_cast<const uint32_t *>(base + d.off_streams + (uint64_t) (raw_r0 + x_col + 64) * K);
            const uint4      w0  = *reinterpret_cast<const uint4 *>(rp0 + k4);
            const uint4      w1  = *reinterpret_cast<const uint4 *>(rp1 + k4);
            *reinterpret_cast<int4 *>(ws_i + x_col * 16 + xswz) = {
                (int32_t) (w0.x ^ 0x80808080u), (int32_t) (w0.y ^ 0x80808080u),
                (int32_t) (w0.z ^ 0x80808080u), (int32_t) (w0.w ^ 0x80808080u)};
            *reinterpret_cast<int4 *>(ws_i + (x_col + 64) * 16 + xswz) = {
                (int32_t) (w1.x ^ 0x80808080u), (int32_t) (w1.y ^ 0x80808080u),
                (int32_t) (w1.z ^ 0x80808080u), (int32_t) (w1.w ^ 0x80808080u)};
        } else {
            const int32_t tg     = tid >> 4;  // 0..15: 4 strip-pairs x 4 K-tiles
            const int32_t rr     = tid & 15;
            const int32_t mp     = tg >> 2;  // 0..3
            const int32_t kt_off = tg & 3;
            const int32_t kt     = (k0 >> 4) + kt_off;
            Q4_UNROLL for (int h2 = 0; h2 < 2; ++h2) {
                const int32_t         st  = mp * 2 + h2;
                const int32_t         rrw = st * 16 + rr;
                const uint8_t * const sp  = base + d.off_streams + (uint64_t) ((raw_r0 >> 4) + st) * (uint64_t) n_kt * (uint64_t) tb;
                const uint32_t *      tw  = reinterpret_cast<const uint32_t *>(sp + (uint64_t) kt * (uint64_t) tb);
                const int             sw  = (kt_off ^ (rrw & 3)) << 2;
                *reinterpret_cast<int4 *>(ws_i + rrw * 16 + sw) = {
                    (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 0) ^ 0x80808080u),
                    (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 1) ^ 0x80808080u),
                    (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 2) ^ 0x80808080u),
                    (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 3) ^ 0x80808080u)};
            }
        }
        int4 xv = {0, 0, 0, 0};
        if (x_ok) {
            xv = *reinterpret_cast<const int4 *>(xsrc + (k0 >> 2) + (x_seg4 << 2));
        }
        *reinterpret_cast<int4 *>(xs_buf0 + x_col * 16 + xswz) = xv;
        q4_sync(it);

#        if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
        const int32_t * const wa = ws_i + (wv * 16 + row) * 16;
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            const int        sw = (seg ^ (row & 3)) << 2;
            const q4_fitq_i2 af = {wa[sw + 2 * hi + 0], wa[sw + 2 * hi + 1]};
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int32_t *  xb = xs_buf0 + (16 * j + row) * 16 + sw + 2 * hi;
                const q4_fitq_i2 bf = {xb[0], xb[1]};
                acc[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af, true, bf, acc[j], false);
            }
        }
#        elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 16
        Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
            const int32_t * const wa = ws_i + (wv * 32 + r2 * 16 + row) * 16;
            Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
                const int     sw = (seg ^ (row & 3)) << 2;
                const int32_t af = wa[sw + hi];
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const int32_t bf = xs_buf0[(16 * j + row) * 16 + sw + hi];
                    acc[r2][j]       = __builtin_amdgcn_mfma_i32_16x16x16i8(af, bf, acc[r2][j], 0, 0, 0);
                }
            }
        }
#        elif defined(Q4_FITQ_AMD_I8_MFMA) && Q4_FITQ_AMD_I8_MFMA == 32
        Q4_UNROLL for (int r2 = 0; r2 < 2; ++r2) {
            const int32_t * const wa = ws_i + (wv * 32 + r2 * 16 + row) * 16;
            Q4_UNROLL for (int p = 0; p < 2; ++p) {
                const int      s0 = ((2 * p + 0) ^ (row & 3)) << 2;
                const int      s1 = ((2 * p + 1) ^ (row & 3)) << 2;
                const int32_t  a0 = hi < 2 ? wa[s0 + 2 * hi] : wa[s1 + 2 * (hi - 2)];
                const int32_t  a1 = hi < 2 ? wa[s0 + 2 * hi + 1] : wa[s1 + 2 * (hi - 2) + 1];
                const int64_t  af = (int64_t) ((uint64_t) (uint32_t) a0 | ((uint64_t) (uint32_t) a1 << 32));
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const int32_t * xb = xs_buf0 + (16 * j + row) * 16;
                    const int32_t   b0 = hi < 2 ? xb[s0 + 2 * hi] : xb[s1 + 2 * (hi - 2)];
                    const int32_t   b1 = hi < 2 ? xb[s0 + 2 * hi + 1] : xb[s1 + 2 * (hi - 2) + 1];
                    const int64_t   bf = (int64_t) ((uint64_t) (uint32_t) b0 | ((uint64_t) (uint32_t) b1 << 32));
                    acc[r2][j]         = __builtin_amdgcn_mfma_i32_16x16x32_i8(af, bf, acc[r2][j], 0, 0, 0);
                }
            }
        }
#        else
        Q4_UNROLL for (int seg = 0; seg < 4; ++seg) {
            Q4_UNROLL for (int s4 = 0; s4 < 4; ++s4) {
                int32_t av[8], bv[4];
                Q4_UNROLL for (int i = 0; i < 8; ++i) {
                    const int r = ty * 8 + i;
                    av[i]       = ws_i[r * 16 + ((seg ^ (r & 3)) << 2) + s4];
                }
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const int c = tx * 4 + j;
                    bv[j]       = xs_buf0[c * 16 + ((seg ^ (c & 3)) << 2) + s4];
                }
                Q4_UNROLL for (int i = 0; i < 8; ++i) {
                    Q4_UNROLL for (int j = 0; j < 4; ++j) {
                        acc[i][j] = q4_dp4a(av[i], bv[j], acc[i][j]);
                    }
                }
            }
        }
#        endif
        q4_sync(it);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const bool  is_plain  = (d.code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;
    int32_t * const epi   = xs_buf0;
    constexpr int   nw_e  = NT / Q4_WARP;
    constexpr int   rpl_e = 128 / Q4_WARP;

    for (int j = 0; j < 4; ++j) {
        const int32_t col0 = 16 * j;
        if (col0 >= nc) {
            break;
        }
        if (j > 0) {
            q4_sync(it);
        }
#        if defined(Q4_FITQ_AMD_I8_WMMA) && Q4_FITQ_AMD_I8_WMMA == 12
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
            Q4_UNROLL for (int jj = 0; jj < 4; ++jj) {
                if (col0 + lc0 + jj < nc) {
                    int32_t * const dst = epi + (lc0 + jj) * 128 + ty * 8;
                    Q4_UNROLL for (int i = 0; i < 8; ++i) {
                        dst[i] = acc[i][jj];
                    }
                }
            }
        }
#        endif
        q4_sync(it);
        for (int lc = wv; lc < 16; lc += nw_e) {
            const int32_t c = col0 + lc;
            if (c < nc) {
                int32_t dv[rpl_e];
                Q4_UNROLL for (int i = 0; i < rpl_e; ++i) {
                    dv[i] = epi[lc * 128 + lane * rpl_e + i];
                }
                const int32_t rid = rid_base + c;
                q4k_fitq_amd_epi_128_wave(lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit,
                                          a.x_scale[rid], (float) a.x_sum[rid], out_base + c, true, a.mm, nullptr, 0);
            }
        }
    }
#    endif
}

// ----------------------------------------------------------------------------------------------------------------
// Generic 64x64x64 GEMM (used when rot_out != 128 or N % 128 != 0 or K % 64 != 0).

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_mma_amd & a) {
    static_assert(NT == q4k_fitq_amd_nt, "q4k_fitq_mma_amd_gemm: requires NT == 256");

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();

    int32_t               m_tile   = 0;
    int32_t               col_base = 0;
    int32_t               nc       = 0;
    int32_t               rid_base = 0;
    int32_t               out_base = 0;
    const uint8_t *       base     = nullptr;
    q4_fitq_slice_desc    d{};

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
        col_base               = n_tile * 64;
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
        if (e < 0 || nc <= 0) {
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
    int32_t * const ws_i = q4_lds_take<int32_t>(p, (size_t) q4k_fitq_amd_bm * q4k_fitq_amd_ld4);
    int32_t * const xs_i = q4_lds_take<int32_t>(p, (size_t) q4k_fitq_amd_bn * q4k_fitq_amd_ld4);
    float * const   sr_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bm);
    float * const   xs_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bn);
    float * const   xm_s = q4_lds_take<float>(p, (size_t) q4k_fitq_amd_bn);

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const int32_t          n_kt      = K >> 4;
    const int32_t          k4_stride = K >> 2;
    const int32_t          nw        = !is_plain ? q4k_fitq_tile_words(d.code) : 0;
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
        const int32_t lc = tid - 64;
        if (lc < nc) {
            xs_s[lc] = a.x_scale[rid_base + lc];
            xm_s[lc] = (float) a.x_sum[rid_base + lc];
        } else {
            xs_s[lc] = 0.0f;
            xm_s[lc] = 0.0f;
        }
    }

    int32_t raw_r0_strip[4];
    Q4_UNROLL for (int s = 0; s < 4; ++s) {
        const int32_t gr      = m_base + s * 16;
        const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
        raw_r0_strip[s]       = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
    }

    const int32_t tg     = tid >> 4;
    const int32_t rr     = tid & 15;
    const int32_t mr     = tg >> 2;
    const int32_t kt_off = tg & 3;
    const int32_t gr_s   = m_base + mr * 16;
    const int32_t raw_r0 = raw_r0_strip[mr];
    const int32_t raw_rt = raw_r0 >> 4;

    const int32_t x_col = tid >> 2;
    const int32_t x_seg = (tid & 3) << 2;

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
    const int  rt   = (wv & 3) * 16;
    const int  ct   = (wv >> 2) * 32;
    q4_fitq_i8 acc[2];
    Q4_UNROLL for (int j = 0; j < 2; ++j) {
        acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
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

    for (int32_t k0 = 0; k0 < K; k0 += q4k_fitq_amd_bk) {
        const int32_t kt = (k0 >> 4) + kt_off;
        int32_t *     wd = ws_i + (mr * 16 + rr) * q4k_fitq_amd_ld4 + (kt_off << 2);
        if (gr_s < N && kt < n_kt) {
            if (!is_plain) {
                const uint8_t * const streams =
                    base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
                const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
                Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                    wd[c4] = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + c4) ^ 0x80808080u);
                }
            } else {
                const uint8_t * const rptr = base + d.off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
                const uint32_t *      qw   = reinterpret_cast<const uint32_t *>(rptr + (uint64_t) (kt << 4));
                Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                    wd[c4] = (int32_t) (qw[c4] ^ 0x80808080u);
                }
            }
        } else {
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                wd[c4] = 0;
            }
        }

        int32_t *     xd = xs_i + x_col * q4k_fitq_amd_ld4 + x_seg;
        const int32_t k4 = (k0 >> 2) + x_seg;
        if (x_col < nc && k4 < k4_stride) {
            const int32_t * src = a.xq + (int64_t) (rid_base + x_col) * k4_stride + k4;
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                xd[c4] = (k4 + c4 < k4_stride) ? src[c4] : 0;
            }
        } else {
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                xd[c4] = 0;
            }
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
            int32_t av[4];
            int32_t bv[4];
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
Q4_DEV void q4k_fitq_mma_amd_slab128(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

template <int NT>
Q4_DEV void q4k_fitq_mma_amd_gemm(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

#endif
