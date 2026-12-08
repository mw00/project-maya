// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_mma_amd.h - AMD HIP INT8 matrix-unit GEMM for FITQ 1.0 prompt prefill (2-D dense T > 32 and grouped
// MoE tiles). Uses exact int8 x int8 -> int32 matrix instructions:
//   - RDNA 3 / 3.5 (__GFX11__, wave32): __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32
//   - RDNA 4 (__GFX12__, wave32):       __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12
//   - CDNA 2/3/4 (gfx90a/942/950, w64): __builtin_amdgcn_mfma_i32_16x16x16i8
//   - RDNA 2 / GCN5 fallback:           tiled q4_dp4a over the same staged int8 LDS tiles
// Consumes packed int8 activations xq + x_scale + x_sum from q4k_fitq_rot_a8 (no FP16 staging buffer needed) and
// feeds q4k_fitq_a8_finalize when rot_out > 1 (or stores directly via q4k_fitq_store_epi when rot_out <= 1).
// Zero host-side arch-name checks, zero Q4_WARP in host launch code, zero FP64, zero fixed GPU grids.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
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
    int32_t         direct_out = 0;        // 1 when rot_out <= 1 (store via q4k_fitq_store_epi directly)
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

    // Precompute the 4 raw row-strip bases for this 64-row block
    int32_t raw_r0_strip[4];
    Q4_UNROLL for (int s = 0; s < 4; ++s) {
        const int32_t gr      = m_base + s * 16;
        const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
        raw_r0_strip[s]       = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
    }

    const int32_t tg     = tid >> 4;  // 0..15: 4 row-strips x 4 K-tiles
    const int32_t rr     = tid & 15;  // 0..15: row within 16-row strip
    const int32_t mr     = tg >> 2;   // 0..3: strip index
    const int32_t kt_off = tg & 3;    // 0..3: K-tile offset within 64-col K-round
    const int32_t gr_s   = m_base + mr * 16;
    const int32_t raw_r0 = raw_r0_strip[mr];
    const int32_t raw_rt = raw_r0 >> 4;

    const int32_t x_col = tid >> 2;        // 0..63: activation column
    const int32_t x_seg = (tid & 3) << 2;  // 0, 4, 8, 12: 4 int32s per thread

    // Accumulators per backend wave geometry
#    if defined(Q4_FITQ_AMD_I8_MFMA)
    const int  wv   = q4_warp_id(it);
    const int  lane = (int) q4_lane(it);
    const int  row  = lane & 15;
    const int  hi   = lane >> 4;   // 0..3
    const int  rt   = wv * 16;     // 0, 16, 32, 48
    const int  ct   = 0;
    q4_fitq_i4 acc[4];
    Q4_UNROLL for (int j = 0; j < 4; ++j) {
        acc[j] = {0, 0, 0, 0};
    }
#    elif defined(Q4_FITQ_AMD_I8_WMMA)
    const int  wv   = q4_warp_id(it);
    const int  lane = (int) q4_lane(it);
    const int  row  = lane & 15;
    const int  hi   = lane >> 4;        // 0..1
    const int  rt   = (wv & 3) * 16;    // 0, 16, 32, 48
    const int  ct   = (wv >> 2) * 32;   // 0 or 32
    q4_fitq_i8 acc[2];
    Q4_UNROLL for (int j = 0; j < 2; ++j) {
        acc[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
#    else
    // Portable dp4a fallback for non-MMA AMD targets (RDNA 2 / GCN5): 16x16 grid of threads, each owns 4x4 outputs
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
Q4_DEV void q4k_fitq_mma_amd_gemm(const q4_item &, unsigned char *, const q4a_fitq_mma_amd &) {}

#endif
