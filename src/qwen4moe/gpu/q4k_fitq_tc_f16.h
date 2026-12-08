// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_tc_f16.h - CUDA Volta/Turing/Ampere+ (sm_70..120) FP16 Tensor Core GEMM for FITQ 1.0 fast prefill
// (T > 8, both 2-D dense and grouped MoE tiles). Uses nvcuda::wmma 16x16x16 FP16 inputs with FP32 accumulation.
// Tile swizzle width is sized from q4_gpu_caps::l2_bytes (no arch-name checks, no fixed grids).
// Compiles cleanly as a no-op stub under HIP, SYCL, and -DQ4_GPU_EMU.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"

#include <cstddef>
#include <cstdint>

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

struct q4a_fitq_tc_f16 {
    q4a_mm         mm{};
    const uint16_t * xh         = nullptr;  // scaled FP16 rotated activations [rows][K] (in [-127, 127])
    const float *    x_scale    = nullptr;  // per-row activation scale [rows]
    float *          part_f32   = nullptr;  // pre-FWHT float output [rows][N] (nullptr when direct_out)
    int32_t          t_off      = 0;        // starting token (mode 0) or tile offset (mode 1)
    int32_t          t_count    = 0;        // tokens in chunk (mode 0) or tiles in batch (mode 1)
    int32_t          gm         = 4;        // L2-scaled M-swizzle group width (mode 0)
    int32_t          grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t          direct_out = 0;        // mode 0 only: 1 when rot_out <= 1 (write mm.y directly)
};

constexpr int q4k_fitq_tc_nt = 128;  // 4 warps = 2x2 warp grid covering BM=64 x BN=64
constexpr int q4k_fitq_tc_bm = 64;
constexpr int q4k_fitq_tc_bn = 64;
constexpr int q4k_fitq_tc_bk = 16;

Q4_HD size_t q4k_fitq_tc_f16_lds() {
    // Reused between K-loop (ws[64][24] + xh[64][24] = 6144 B) and epilogue (c[64][64] float = 16384 B).
    return 16384u;
}

// L2-scaled CTA swizzle width in M-tiles (clamped to [2, 16]).
inline int32_t q4k_fitq_plan_swizzle(int32_t K, const q4_gpu_caps * caps) {
    const size_t l2 = (caps != nullptr && caps->l2_bytes > 0) ? caps->l2_bytes : (4u << 20);
    // One 64-row FITQ weight strip is roughly 64 * K * 0.5 bytes (~4 bpw); fit gm strips in ~0.5 * L2.
    const size_t strip = (size_t) (K > 0 ? K : 2048) * 32u;
    int32_t      gm    = (int32_t) ((l2 / 2u) / (strip > 0u ? strip : 1u));
    if (gm < 2) {
        gm = 2;
    } else if (gm > 16) {
        gm = 16;
    }
    return gm;
}

// Grid:
//   grouped == 0: (ceil(N/64) * ceil(t_count/64), 1, 1)  [swizzled by gm]
//   grouped == 1: (ceil(N/64), t_count, 1)               [each tile has nc <= 64 columns!]
template <int NT>
Q4_DEV void q4k_fitq_tc_f16_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_tc_f16 & a) {
    static_assert(NT == 128, "q4k_fitq_tc_f16_gemm: requires NT == 128 (4 warps)");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t n_m = (N + 63) >> 6;
    const int32_t tid = it.tid();
    const int32_t wid = tid >> 5;
    const int32_t wm  = (wid >> 1) * 32;  // 0 or 32
    const int32_t wn  = (wid & 1) * 32;   // 0 or 32

    int32_t           mb       = 0;
    int32_t           col_base = 0;  // base row index in xh / x_scale / part_f32
    int32_t           col_n    = 0;  // valid columns in [0, 64]
    int32_t           out_col0 = 0;  // base column index for q4k_fitq_store_epi
    const uint8_t *   base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_n = (a.t_count + 63) >> 6;
        const int32_t bid = it.bx();
        if (bid >= n_m * n_n) {
            return;
        }
        const int32_t gm        = a.gm > 0 ? a.gm : 4;
        const int32_t grp_tiles = gm * n_n;
        const int32_t grp       = bid / grp_tiles;
        const int32_t first_m   = grp * gm;
        const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
        const int32_t rem       = bid - grp * grp_tiles;
        mb                      = first_m + (rem % gm_cur);
        const int32_t nb        = rem / gm_cur;
        col_base                = nb * 64;
        col_n                   = (a.t_count - col_base) < 64 ? (a.t_count - col_base) : 64;
        out_col0                = a.t_off + col_base;
        base                    = a.mm.w.data;
        d                       = a.mm.w.fitq[0];
    } else {
        mb                = it.bx();
        const int32_t lti = it.by();
        if (mb >= n_m || lti >= a.t_count) {
            return;
        }
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        const int32_t nc = a.mm.tiles[3 * ti + 2];
        if (e < 0 || nc <= 0) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        col_base = lti * 64;
        col_n    = nc;
        out_col0 = c0;
    }

    const int32_t log_m0 = mb * 64;
    if (base == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    const int32_t m_valid = (N - log_m0) < 64 ? (N - log_m0) : 64;

    // LDS partitions during K-loop (total 6144 + 768 = 6912 B <= 16384 B)
    // ws_lds[64][24] half (3072 B), xh_lds[64][24] half (3072 B), tile_lds[4][48] uint32 (768 B)
    constexpr int  STR      = 24;
    __half * const ws_lds   = reinterpret_cast<__half *>(lds);
    __half * const xh_lds   = ws_lds + 64 * STR;
    uint32_t *     tile_lds = reinterpret_cast<uint32_t *>(xh_lds + 64 * STR);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(c_frag[i][j], 0.0f);
        }
    }

    // Precompute raw row base for each of the 4 16-row strips in [log_m0, log_m0 + 64)
    int32_t raw_r0_strip[4];
    Q4_UNROLL for (int st = 0; st < 4; ++st) {
        const int32_t lr = log_m0 + st * 16;
        if (lr < N) {
            const int32_t lb = (d.row_block > 0) ? (lr / d.row_block) : 0;
            const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
            raw_r0_strip[st] = (d.row_block > 0) ? (rb * d.row_block + (lr - lb * d.row_block)) : lr;
        } else {
            raw_r0_strip[st] = -1;
        }
    }

    const int32_t n_kt     = K >> 4;
    const bool    is_plain = (d.code < 0);
    const int32_t nw       = is_plain ? 0 : q4k_fitq_tile_words(d.code);
    const int32_t tb       = nw * 4;
    const float   ci       = is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f));
    const float   unit     = is_plain ? 1.0f : d.unit;

    for (int32_t kt = 0; kt < n_kt; ++kt) {
        // 1. Load 4 FITQ 16x16 tiles into tile_lds (coalesced: 32 threads per strip load up to 48 words)
        if (d.code >= 0) {
            const int32_t st   = tid >> 5;  // 0..3
            const int32_t lane = tid & 31;  // 0..31
            if (raw_r0_strip[st] >= 0) {
                const int32_t    raw_rt = raw_r0_strip[st] >> 4;
                const uint32_t * tw     = reinterpret_cast<const uint32_t *>(
                    base + d.off_streams + ((uint64_t) raw_rt * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb);
                if (lane < nw) {
                    tile_lds[st * 48 + lane] = tw[lane];
                }
                if (lane + 32 < nw) {
                    tile_lds[st * 48 + lane + 32] = tw[lane + 32];
                }
            }
        }

        // 2. Load xh_lds[0..63][0..15] (128 threads x 8 halves = 1024 halves = 64 x 16)
        // Each thread loads 8 consecutive halves (one uint4 = 16 bytes) for one (n_row, half_idx)
        {
            const int32_t nr  = tid >> 1;          // 0..63
            const int32_t kh8 = (tid & 1) << 3;    // 0 or 8
            if (nr < col_n) {
                const uint16_t * src = a.xh + (int64_t) (col_base + nr) * K + kt * 16 + kh8;
                __half *         dst = xh_lds + nr * STR + kh8;
                *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
            } else {
                __half * dst = xh_lds + nr * STR + kh8;
                Q4_UNROLL for (int u = 0; u < 8; ++u) {
                    dst[u] = __ushort_as_half(0u);
                }
            }
        }
        q4_sync(it);

        // 3. Decode 4 FITQ 16x16 tiles -> ws_lds[64][24] as FP16 (q - centre256)
        // 4 strips x 64 steps = 256 steps -> 2 steps per thread
        Q4_UNROLL for (int pass = 0; pass < 2; ++pass) {
            const int32_t gstep = pass * 128 + tid;  // 0..255
            const int32_t st    = gstep >> 6;        // 0..3
            const int32_t step  = gstep & 63;        // 0..63
            const int32_t rr    = step >> 2;         // 0..15
            const int32_t c4    = (step & 3) << 2;   // 0, 4, 8, 12
            __half *      dst   = ws_lds + (st * 16 + rr) * STR + c4;
            if (raw_r0_strip[st] >= 0) {
                uint32_t q;
                if (d.code >= 0) {
                    q = q4k_fitq_decode_step(d.code, tile_lds + st * 48, step);
                } else {
                    const uint32_t * qw = reinterpret_cast<const uint32_t *>(
                        base + d.off_streams + (uint64_t) (raw_r0_strip[st] + rr) * (uint64_t) K + kt * 16 + c4);
                    q = qw[0];
                }
                dst[0] = __float2half_rn((float) (q & 0xffu) - ci);
                dst[1] = __float2half_rn((float) ((q >> 8) & 0xffu) - ci);
                dst[2] = __float2half_rn((float) ((q >> 16) & 0xffu) - ci);
                dst[3] = __float2half_rn((float) (q >> 24) - ci);
            } else {
                dst[0] = __ushort_as_half(0u);
                dst[1] = __ushort_as_half(0u);
                dst[2] = __ushort_as_half(0u);
                dst[3] = __ushort_as_half(0u);
            }
        }
        q4_sync(it);

        // 4. 2x2 FP16 WMMA with FP32 accumulate
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag[2];
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            wmma::load_matrix_sync(a_frag[i], ws_lds + (wm + i * 16) * STR, STR);
        }
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            wmma::load_matrix_sync(b_frag[j], xh_lds + (wn + j * 16) * STR, STR);
        }
        Q4_UNROLL for (int i = 0; i < 2; ++i) {
            Q4_UNROLL for (int j = 0; j < 2; ++j) {
                wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
            }
        }
        q4_sync(it);
    }

    // Store 64x64 FP32 accumulator into LDS (16384 B)
    float * const c_lds = reinterpret_cast<float *>(lds);
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(c_lds + (wm + i * 16) * 64 + (wn + j * 16), c_frag[i][j], 64, wmma::mem_row_major);
        }
    }
    q4_sync(it);

    // Scale by unit * s_row * x_scale and write to part_f32 (or direct mm.y when rot_out <= 1)
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t          total     = m_valid * col_n;
    for (int32_t idx = tid; idx < total; idx += NT) {
        const int32_t nc_i  = idx / m_valid;
        const int32_t mr    = idx - nc_i * m_valid;
        const int32_t st    = mr >> 4;
        const int32_t raw_r = raw_r0_strip[st] + (mr & 15);
        const float   sr    = q4_f16_to_f32(s_row_ptr[raw_r]);
        const float   xs    = a.x_scale[col_base + nc_i];
        const float   val   = c_lds[mr * 64 + nc_i] * (unit * xs * sr);
        if (a.direct_out != 0) {
            q4k_fitq_store_epi(a.mm, log_m0 + mr, out_col0 + nc_i, val);
        } else {
            a.part_f32[(int64_t) (col_base + nc_i) * N + log_m0 + mr] = val;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
