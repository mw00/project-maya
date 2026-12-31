// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_tc_f16.h - CUDA integer-exact FP16 Tensor Core GEMM for FITQ 1.0 (gated by per-device capability check).
// Computes bit-identical int32 dot products to q4k_fitq_dp4a_mm by feeding exact integer FP16 operands
// (w_u8 - 128 in [-128, 127], x_s8 in [-127, 127]) to nvcuda::wmma 16x16x16 FP32-accumulated MMA in bounded
// K-chunks of <= 1024 columns (1024 * 128 * 127 = 16,646,144 < 2^24, exact in IEEE-754 float).
// Pipeline: BM=128 (one rot_out=128 slab), BN=64, BK=64, NT=256 (8 warps = 4x2), double-buffered SMEM
// (1 barrier per 64 K-columns; bank-conflict-free STR=72 = 54 KiB when caps->smem_bytes >= 55296, else STR=64 = 48 KiB),
// uniform-per-CTA q4k_fitq_decode_row4<CODE>, uniform col_n warp skip for narrow MoE tiles, zero-spill lo_lds
// exact int32 recovery, and fused zero-barrier in-warp 128-pt FWHT epilogue (bit-identical to q4k_fitq_a8_finalize).
// Tile swizzle width and SMEM stride are sized from q4_gpu_caps (no arch-name checks, no fixed grids).
// Compiles cleanly as a no-op stub under HIP, SYCL, and -DQ4_GPU_EMU.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"

#include <cstddef>
#include <cstdint>

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

struct q4a_fitq_tc_f16 {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *   x_scale    = nullptr;  // per-row activation scale [rows]
    const int32_t * x_sum      = nullptr;  // per-row exact int32 sum of int8 xq [rows]
    float *         part_f32   = nullptr;  // pre-FWHT float output [rows][N] (only when rot_out != 1 && rot_out != 128)
    int32_t *       fold_buf   = nullptr;  // per-CTA non-atomic int32 fold scratch when K > 1024 (v70 HMMA.884)
    int32_t         t_off      = 0;        // starting token (mode 0) or tile offset (mode 1)
    int32_t         t_count    = 0;        // tokens in chunk (mode 0) or tiles in batch (mode 1)
    int32_t         gm         = 4;        // L2-scaled M-swizzle group width (mode 0)
    int32_t         grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out = 0;        // 1 when epilogue (rot_out <= 1 or rot_out == 128) is fused in
    int32_t         k0_div     = 0;        // >0 when grouped MoE shares rotated xq per token: x_row = cols[c0+t] / k0_div
    const uint16_t * w_f16     = nullptr;  // optional pre-dequantized [m_count][K] FP16 weights (logical rows from m_off)
    int32_t         m_off      = 0;        // starting logical row offset when w_f16 != nullptr (multiple of 128)
    int32_t         m_count    = 0;        // logical rows in current w_f16 strip (0 -> full N)
    int32_t         skip_code  = -2;       // when CODE == -2, skip CTAs with dp->code == skip_code (minority pass)
};

struct q4a_fitq_v70_deq_w {
    q4_wdesc   w{};
    uint16_t * dst     = nullptr;  // [n_rows][K] FP16 in logical row order starting at row_off
    int32_t    row_off = 0;        // multiple of 128
    int32_t    n_rows  = 0;
};

constexpr int q4k_fitq_tc_nt           = 256;  // 8 warps = 4x2 warp grid covering BM=128 x BN=64 (WMMA)
constexpr int q4k_fitq_tc_v70_bn64_nt  = 256;  // 8 warps = 4x2 (8x1 when col_n<=32) covering BM=128 x BN=64 (HMMA.884)
constexpr int q4k_fitq_tc_v70_bn128_nt = 256;  // 8 warps = 4x2 covering BM=128 x BN=128 (HMMA.884)
constexpr int q4k_fitq_tc_bm           = 128;
constexpr int q4k_fitq_tc_bn           = 64;
constexpr int q4k_fitq_tc_bk           = 64;

Q4_HD size_t q4k_fitq_tc_v70_bn64_lds() {
    // Double-buffered BK=32 swizzled SMEM: 2 * (128 + 64) * 32 * 2 B = 24576 B (24 KiB).
    // Epilogue reuses 32 KiB (c_lds[64][128] int32 in one pass) -> 32768 B (2-3 CTAs/SM in 96 KiB).
    return (size_t) (64 * 128) * sizeof(int32_t);
}

Q4_HD size_t q4k_fitq_tc_v70_bn128_lds() {
    // Double-buffered BK=32 swizzled SMEM: 2 * (128 + 128) * 32 * 2 B = 32768 B (32 KiB -> 2 CTAs/SM in 96 KiB).
    // Epilogue reuses 32 KiB (c_lds[64][128] int32 in 2 halves).
    return (size_t) (2 * (128 + 128) * 32) * 2u;
}

Q4_HD size_t q4k_fitq_tc_f16_lds_str(int32_t str, int32_t bn = 64) {
    // Double-buffered K-loop: 2 * (128*str + bn*str) * 2 B.
    //   bn=64: 49152 B (str=64) / 55296 B (str=72); epilogue c_lds[64][128]+lo_lds[64][128] = 48 KiB.
    //   bn=32: 40960 B (str=64) / 46080 B (str=72); epilogue c_lds[32][128]+lo_lds[32][128] = 24 KiB.
    return (size_t) (2 * (128 + bn) * str) * 2u;
}

Q4_HD size_t q4k_fitq_tc_f16_lds() {
    return q4k_fitq_tc_f16_lds_str(64, 64);
}

// Adaptive token-tile width BN in {32, 64} chosen from q4_gpu_caps: shrinks BN to 32 when BN=64 would
// under-populate the device's units (doubles CTAs and fits 2 CTAs/SM in 96 KiB SMEM); integer sums are bit-identical.
inline int32_t q4k_fitq_tc_pick_bn(int32_t N, int32_t T, const q4_gpu_caps * caps) {
    if (T <= 32) {
        return 32;
    }
    const int32_t eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int64_t ctas64 = (int64_t) ((N + 127) / 128) * (int64_t) ((T + 63) / 64);
    return ctas64 < (int64_t) eff_cu ? 32 : 64;
}

inline int32_t q4k_fitq_tc_plan_str(const q4_gpu_caps * caps) {
    if (caps == nullptr) {
        return 64;
    }
    const size_t lds72 = q4k_fitq_tc_f16_lds_str(72);
    const size_t avail = caps->smem_optin > caps->smem_per_block ? caps->smem_optin : caps->smem_per_block;
    const size_t per_sm = caps->smem_per_sm > 0 ? caps->smem_per_sm : avail;
    // STR=72 eliminates 8-way SMEM bank conflicts on WMMA fragment loads; require opt-in AND per-SM SMEM fit.
    return (avail >= lds72 && per_sm >= lds72) ? 72 : 64;
}

// LLC/L2-scaled CTA swizzle width in M-tiles (1 when cache size is unknown, else clamped to [2, 16]).
inline int32_t q4k_fitq_plan_swizzle(int32_t K, const q4_gpu_caps * caps) {
    const size_t l2 = caps != nullptr ? caps->cache_bytes() : 0u;
    if (l2 == 0u) {
        return 1;
    }
    const size_t strip = (size_t) (K > 0 ? K : 2048) * 64u;
    int32_t      gm    = (int32_t) ((l2 / 2u) / (strip > 0u ? strip : 1u));
    if (gm < 2) {
        gm = 2;
    } else if (gm > 16) {
        gm = 16;
    }
    return gm;
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

// Exact conversion of 8 unsigned bytes (in q0, q1) into 4 __half2 values holding (u - 128) in [-128..127].
// IEEE-754 FP16 0x6400 is exact 1024.0; (0x6400 | u) - 1152.0 (0x6480) is exact integer (u - 128) with zero rounding.
static __device__ __forceinline__ uint4 q4k_fitq_u8x8_to_h8(uint32_t q0, uint32_t q1) {
    const __half2  bias = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
    const uint32_t p0   = __byte_perm(q0, 0x64006400u, 0x5150u);
    const uint32_t p1   = __byte_perm(q0, 0x64006400u, 0x5352u);
    const uint32_t p2   = __byte_perm(q1, 0x64006400u, 0x5150u);
    const uint32_t p3   = __byte_perm(q1, 0x64006400u, 0x5352u);
    const __half2  h0   = __hsub2(*reinterpret_cast<const __half2 *>(&p0), bias);
    const __half2  h1   = __hsub2(*reinterpret_cast<const __half2 *>(&p1), bias);
    const __half2  h2   = __hsub2(*reinterpret_cast<const __half2 *>(&p2), bias);
    const __half2  h3   = __hsub2(*reinterpret_cast<const __half2 *>(&p3), bias);
    uint4          out;
    out.x = *reinterpret_cast<const uint32_t *>(&h0);
    out.y = *reinterpret_cast<const uint32_t *>(&h1);
    out.z = *reinterpret_cast<const uint32_t *>(&h2);
    out.w = *reinterpret_cast<const uint32_t *>(&h3);
    return out;
}

template <int STR>
static __device__ __forceinline__ void q4k_fitq_tc_stage_chunk(
    int32_t tid, int32_t k0, int32_t K, int32_t n_kt, int32_t col_base, int32_t col_n, int32_t col_pad16,
    int32_t code, int32_t tb, const uint8_t * base, uint64_t off_streams, int32_t my_raw_r0, const int32_t * xq,
    __half * ws_buf, __half * xh_buf) {
    // 1. Decode 32 file tiles (8 row-strips x 4 K-tiles = 128 x 64) -> ws_buf[128][STR]
    const int32_t tile_id = tid >> 3;        // 0..31
    const int32_t sub     = tid & 7;         // 0..7
    const int32_t st      = tile_id >> 2;    // 0..7
    const int32_t kt_sub  = tile_id & 3;     // 0..3
    const int32_t kt      = (k0 >> 4) + kt_sub;

    if (my_raw_r0 >= 0 && kt < n_kt) {
        if (code < 0) {
            const uint8_t * row_base =
                base + off_streams + (uint64_t) (my_raw_r0 + sub * 2) * (uint64_t) K + (uint64_t) kt * 16u;
            Q4_UNROLL for (int p = 0; p < 2; ++p) {
                const uint4 qv  = *reinterpret_cast<const uint4 *>(row_base + (uint64_t) p * (uint64_t) K);
                uint4 *     dst = reinterpret_cast<uint4 *>(ws_buf + (st * 16 + sub * 2 + p) * STR + kt_sub * 16);
                dst[0]          = q4k_fitq_u8x8_to_h8(qv.x, qv.y);
                dst[1]          = q4k_fitq_u8x8_to_h8(qv.z, qv.w);
            }
        } else {
            const int32_t    raw_rt = my_raw_r0 >> 4;
            const uint32_t * tw     = reinterpret_cast<const uint32_t *>(
                base + off_streams + ((uint64_t) raw_rt * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb);
            Q4_UNROLL for (int p = 0; p < 2; ++p) {
                const int32_t rr = sub * 2 + p;
                uint32_t      q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                // Uniform across the entire CTA (all threads share one expert/tensor code): zero divergence!
                switch (code) {
                    case 4: q4k_fitq_decode_row4<4>(tw, rr, q0, q1, q2, q3); break;
                    case 5: q4k_fitq_decode_row4<5>(tw, rr, q0, q1, q2, q3); break;
                    case 3: q4k_fitq_decode_row4<3>(tw, rr, q0, q1, q2, q3); break;
                    case 2: q4k_fitq_decode_row4<2>(tw, rr, q0, q1, q2, q3); break;
                    case 6: q4k_fitq_decode_row4<6>(tw, rr, q0, q1, q2, q3); break;
                    case 1: q4k_fitq_decode_row4<1>(tw, rr, q0, q1, q2, q3); break;
                    default: q4k_fitq_decode_row4<0>(tw, rr, q0, q1, q2, q3); break;
                }
                uint4 * dst = reinterpret_cast<uint4 *>(ws_buf + (st * 16 + rr) * STR + kt_sub * 16);
                dst[0]      = q4k_fitq_u8x8_to_h8(q0, q1);
                dst[1]      = q4k_fitq_u8x8_to_h8(q2, q3);
            }
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            uint4 * dst = reinterpret_cast<uint4 *>(ws_buf + (st * 16 + sub * 2 + p) * STR + kt_sub * 16);
            dst[0]      = z;
            dst[1]      = z;
        }
    }

    // 2. Load active tokens x 64 K-cols of int8 xq -> xh_buf[64][STR] (skip rows beyond col_pad16!)
    const int32_t tok   = tid >> 2;        // 0..63
    const int32_t col16 = (tid & 3) << 4;  // 0, 16, 32, 48
    if (tok < col_pad16) {
        uint4 * xdst = reinterpret_cast<uint4 *>(xh_buf + tok * STR + col16);
        if (tok < col_n && (k0 + col16) < K) {
            const uint4 xv = *reinterpret_cast<const uint4 *>(
                xq + (int64_t) (col_base + tok) * (int64_t) (K >> 2) + ((k0 + col16) >> 2));
            xdst[0] = q4k_fitq_u8x8_to_h8(xv.x ^ 0x80808080u, xv.y ^ 0x80808080u);
            xdst[1] = q4k_fitq_u8x8_to_h8(xv.z ^ 0x80808080u, xv.w ^ 0x80808080u);
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            xdst[0]       = z;
            xdst[1]       = z;
        }
    }
}

#endif  // CUDA >= 700

// Grid:
//   grouped == 0: (ceil(N/128) * ceil(t_count/BN), 1, 1)  [swizzled by gm]
//   grouped == 1: (ceil(N/128), t_count, 1)               [BN=64; each tile has nc <= 64 columns]
template <int NT, int STR, bool FOLD, int BN = 64>
Q4_DEV void q4k_fitq_tc_f16_gemm_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_tc_f16 & a) {
    static_assert(NT == 256, "q4k_fitq_tc_f16_gemm: requires NT == 256 (8 warps)");
    static_assert(BN == 32 || BN == 64, "q4k_fitq_tc_f16_gemm: BN must be 32 or 64");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int WM_N = (BN == 32) ? 1 : 2;
    const int32_t N    = a.mm.w.n_out;
    const int32_t K    = a.mm.w.n_in;
    const int32_t n_m  = (N + 127) >> 7;
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wm   = (BN == 32) ? (wid * 16) : ((wid >> 1) * 32);
    const int32_t wn   = (BN == 32) ? 0 : ((wid & 1) * 32);

    int32_t            mb       = 0;
    int32_t            col_base = 0;
    int32_t            col_n    = 0;
    int32_t            out_col0 = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_n = (a.t_count + BN - 1) / BN;
        const int32_t bid = it.bx();
        if (bid >= n_m * n_n) {
            return;
        }
        const int32_t gm        = a.gm > 0 ? a.gm : 1;
        const int32_t grp_tiles = gm * n_n;
        const int32_t grp       = bid / grp_tiles;
        const int32_t first_m   = grp * gm;
        const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
        const int32_t rem       = bid - grp * grp_tiles;
        mb                      = first_m + (rem % gm_cur);
        const int32_t nb        = rem / gm_cur;
        col_base                = nb * BN;
        col_n                   = (a.t_count - col_base) < BN ? (a.t_count - col_base) : BN;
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
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64)) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        col_base = lti * 64;
        col_n    = nc;
        out_col0 = c0;
    }

    const int32_t log_m0 = mb * 128;
    if (base == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    const int32_t m_valid   = (N - log_m0) < 128 ? (N - log_m0) : 128;
    const int32_t col_pad16 = (col_n + 15) & ~15;

    auto strip_raw_r0 = [&](int32_t st) -> int32_t {
        const int32_t lr = log_m0 + st * 16;
        if (lr >= N) {
            return -1;
        }
        const int32_t lb = (d.row_block > 0) ? (lr / d.row_block) : 0;
        const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
        return (d.row_block > 0) ? (rb * d.row_block + (lr - lb * d.row_block)) : lr;
    };
    const int32_t my_stage_raw_r0 = strip_raw_r0(tid >> 5);
    const int32_t ep_strip_raw_r0 = strip_raw_r0(lane >> 2);

    // Double-buffered SMEM layout: ws_lds[2][128*STR] + xh_lds[2][BN*STR]
    __half * const ws_lds = reinterpret_cast<__half *>(lds);
    __half * const xh_lds = ws_lds + 2 * (128 * STR);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[WM_N][2];
    int32_t                                              acc_i[WM_N][2][8];
    (void) acc_i;
    Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
        Q4_UNROLL for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(c_frag[i][j], 0.0f);
            if constexpr (FOLD) {
                Q4_UNROLL for (int e = 0; e < 8; ++e) {
                    acc_i[i][j][e] = 0;
                }
            }
        }
    }

    const int32_t n_kt    = K >> 4;
    const int32_t n_k64   = (K + 63) >> 6;
    const int32_t code    = d.code;
    const int32_t tb      = (code >= 0) ? (q4k_fitq_tile_words(code) * 4) : 0;
    const bool    warp_on = (wn < col_n);
    const bool    col1_on = (wn + 16 < col_n);

    q4k_fitq_tc_stage_chunk<STR>(tid, 0, K, n_kt, col_base, col_n, col_pad16, code, tb, base, d.off_streams,
                                 my_stage_raw_r0, a.xq, ws_lds, xh_lds);
    q4_sync(it);

    for (int32_t ks64 = 0; ks64 < n_k64; ++ks64) {
        const int      cur    = ks64 & 1;
        const int      nxt    = cur ^ 1;
        const __half * ws_cur = ws_lds + cur * (128 * STR);
        const __half * xh_cur = xh_lds + cur * (BN * STR);

        if (warp_on) {
            Q4_UNROLL for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[WM_N];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
                Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                    wmma::load_matrix_sync(a_frag[i], ws_cur + (wm + i * 16) * STR + kk, STR);
                }
                wmma::load_matrix_sync(b_frag0, xh_cur + (wn + 0) * STR + kk, STR);
                Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                    wmma::mma_sync(c_frag[i][0], a_frag[i], b_frag0, c_frag[i][0]);
                }
                if (col1_on) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
                    wmma::load_matrix_sync(b_frag1, xh_cur + (wn + 16) * STR + kk, STR);
                    Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                        wmma::mma_sync(c_frag[i][1], a_frag[i], b_frag1, c_frag[i][1]);
                    }
                }
            }
        }

        if (ks64 + 1 < n_k64) {
            q4k_fitq_tc_stage_chunk<STR>(tid, (ks64 + 1) * 64, K, n_kt, col_base, col_n, col_pad16, code, tb, base,
                                         d.off_streams, my_stage_raw_r0, a.xq, ws_lds + nxt * (128 * STR),
                                         xh_lds + nxt * (BN * STR));
        }

        if (warp_on) {
            Q4_UNROLL for (int kk = 32; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[WM_N];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
                Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                    wmma::load_matrix_sync(a_frag[i], ws_cur + (wm + i * 16) * STR + kk, STR);
                }
                wmma::load_matrix_sync(b_frag0, xh_cur + (wn + 0) * STR + kk, STR);
                Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                    wmma::mma_sync(c_frag[i][0], a_frag[i], b_frag0, c_frag[i][0]);
                }
                if (col1_on) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
                    wmma::load_matrix_sync(b_frag1, xh_cur + (wn + 16) * STR + kk, STR);
                    Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                        wmma::mma_sync(c_frag[i][1], a_frag[i], b_frag1, c_frag[i][1]);
                    }
                }
            }
        }

        if constexpr (FOLD) {
            if (warp_on && (((ks64 + 1) & 15) == 0 || ks64 + 1 == n_k64)) {
                Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                    Q4_UNROLL for (int e = 0; e < 8; ++e) {
                        acc_i[i][0][e] += __float2int_rn(c_frag[i][0].x[e]);
                        c_frag[i][0].x[e] = 0.0f;
                    }
                    if (col1_on) {
                        Q4_UNROLL for (int e = 0; e < 8; ++e) {
                            acc_i[i][1][e] += __float2int_rn(c_frag[i][1].x[e]);
                            c_frag[i][1].x[e] = 0.0f;
                        }
                    }
                }
            }
        }

        if (ks64 + 1 < n_k64) {
            q4_sync(it);
        }
    }
    q4_sync(it);

    // Epilogue: reuse SMEM as float c_lds[BN][128] + int16 lo_lds[BN][128] - zero spills!
    float * const   c_lds  = reinterpret_cast<float *>(lds);
    int16_t * const lo_lds = reinterpret_cast<int16_t *>(lds + (size_t) BN * 128u * sizeof(float));
    (void) lo_lds;

    if constexpr (!FOLD) {
        if (warp_on) {
            Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                wmma::store_matrix_sync(c_lds + (wn + 0) * 128 + (wm + i * 16), c_frag[i][0], 128, wmma::mem_col_major);
                if (col1_on) {
                    wmma::store_matrix_sync(c_lds + (wn + 16) * 128 + (wm + i * 16), c_frag[i][1], 128,
                                            wmma::mem_col_major);
                }
            }
        }
        q4_sync(it);
    } else {
        if (warp_on) {
            Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                Q4_UNROLL for (int e = 0; e < 8; ++e) {
                    c_frag[i][0].x[e] = (float) (int32_t) (int16_t) (acc_i[i][0][e] & 0xFFFF);
                }
                wmma::store_matrix_sync(c_lds + (wn + 0) * 128 + (wm + i * 16), c_frag[i][0], 128, wmma::mem_col_major);
                if (col1_on) {
                    Q4_UNROLL for (int e = 0; e < 8; ++e) {
                        c_frag[i][1].x[e] = (float) (int32_t) (int16_t) (acc_i[i][1][e] & 0xFFFF);
                    }
                    wmma::store_matrix_sync(c_lds + (wn + 16) * 128 + (wm + i * 16), c_frag[i][1], 128,
                                            wmma::mem_col_major);
                }
            }
        }
        q4_sync(it);
        const int32_t n_elems = col_n * 128;
        for (int32_t idx = tid; idx < n_elems; idx += NT) {
            lo_lds[idx] = (int16_t) __float2int_rn(c_lds[idx]);
        }
        q4_sync(it);
        if (warp_on) {
            Q4_UNROLL for (int i = 0; i < WM_N; ++i) {
                Q4_UNROLL for (int e = 0; e < 8; ++e) {
                    const int32_t v   = acc_i[i][0][e];
                    const int32_t lo  = (int32_t) (int16_t) (v & 0xFFFF);
                    c_frag[i][0].x[e] = (float) ((v - lo) >> 16);
                }
                wmma::store_matrix_sync(c_lds + (wn + 0) * 128 + (wm + i * 16), c_frag[i][0], 128, wmma::mem_col_major);
                if (col1_on) {
                    Q4_UNROLL for (int e = 0; e < 8; ++e) {
                        const int32_t v   = acc_i[i][1][e];
                        const int32_t lo  = (int32_t) (int16_t) (v & 0xFFFF);
                        c_frag[i][1].x[e] = (float) ((v - lo) >> 16);
                    }
                    wmma::store_matrix_sync(c_lds + (wn + 16) * 128 + (wm + i * 16), c_frag[i][1], 128,
                                            wmma::mem_col_major);
                }
            }
        }
        q4_sync(it);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t          rr_in_st  = (lane & 3) << 2;
    const int32_t          r_base    = lane << 2;
    const int32_t          raw_base  = ep_strip_raw_r0 >= 0 ? (ep_strip_raw_r0 + rr_in_st) : -1;
    float                  sr[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    if (raw_base >= 0) {
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[raw_base + k]);
            }
        }
    }

    const bool             is_plain  = (code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const bool             fused_128 = (a.direct_out != 0 && d.rot_out == 128 && m_valid == 128);
    const uint32_t * const out_signs =
        (fused_128 && d.off_out_signs != UINT64_MAX) ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    uint32_t sign_mask = 0u;
    if (out_signs != nullptr && raw_base >= 0) {
        sign_mask = (out_signs[raw_base >> 5] >> (raw_base & 31)) & 0xFu;
    }

    for (int32_t t = wid; t < col_n; t += 8) {
        const float4 fv = *reinterpret_cast<const float4 *>(c_lds + t * 128 + r_base);
        int32_t      d0, d1, d2, d3;
        if constexpr (!FOLD) {
            d0 = __float2int_rn(fv.x);
            d1 = __float2int_rn(fv.y);
            d2 = __float2int_rn(fv.z);
            d3 = __float2int_rn(fv.w);
        } else {
            const int16_t * lp = lo_lds + t * 128 + r_base;
            d0                 = (__float2int_rn(fv.x) << 16) + (int32_t) lp[0];
            d1                 = (__float2int_rn(fv.y) << 16) + (int32_t) lp[1];
            d2                 = (__float2int_rn(fv.z) << 16) + (int32_t) lp[2];
            d3                 = (__float2int_rn(fv.w) << 16) + (int32_t) lp[3];
        }

        const float xs     = a.x_scale[col_base + t];
        const float xsum_f = (float) a.x_sum[col_base + t];
        const float us     = unit * xs;
        const float bias   = centre_s8 * xsum_f;

        float v0, v1, v2, v3;
        q4k_fitq_epi_128_warp32(it, lane, d0, d1, d2, d3, bias, us, sr[0], sr[1], sr[2], sr[3], fused_128, sign_mask, v0,
                                v1, v2, v3);

        if (fused_128) {
            const int32_t oc = out_col0 + t;
            if (a.mm.epi == q4_epi_bf16) {
                q4k_fitq_store_epi4_bf16(a.mm, log_m0 + r_base, oc, v0, v1, v2, v3);
            } else {
                q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
            }
        } else if (a.direct_out != 0) {
            const int32_t oc = out_col0 + t;
            if (a.mm.epi == q4_epi_bf16 && r_base + 3 < m_valid) {
                q4k_fitq_store_epi4_bf16(a.mm, log_m0 + r_base, oc, v0, v1, v2, v3);
            } else {
                if (r_base + 0 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                if (r_base + 1 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                if (r_base + 2 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                if (r_base + 3 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
            }
        } else {
            float * dst = a.part_f32 + (int64_t) (col_base + t) * N + log_m0 + r_base;
            if (r_base + 0 < m_valid) dst[0] = v0;
            if (r_base + 1 < m_valid) dst[1] = v1;
            if (r_base + 2 < m_valid) dst[2] = v2;
            if (r_base + 3 < m_valid) dst[3] = v3;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Volta (sm_70) native HMMA.884 (mma.sync.aligned.m8n8k4) pipelined FITQ prompt GEMM kernels:
//   - XOR-swizzled bank-conflict-free 128-bit LDS (24 KiB for BN=64 -> 4 CTAs/SM; 32 KiB for BN=128 -> 2 CTAs/SM)
//   - Software-pipelined global prefetch (coalesced warp-shuffle loads for t3/t3p5/t4/t5/t6 + uint4 plain8)
//   - Exact int32 folding per 1024 K-columns (1024 * 128 * 127 < 2^24) via vectorized int4 per-CTA fold_buf when K > 1024
//   - Dynamic 4x1 warp remap on BN=64 when col_n <= 32 (all 4 warps active on narrow grouped MoE tiles)
//   - Shared-input grouped MoE indexing (k0_div > 0) and exact fused 128-pt FWHT epilogue (q4k_fitq_epi_128_warp32)

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750

static __device__ __forceinline__ void q4k_fitq_v70_mma884(
    float & d0, float & d1, float & d2, float & d3, float & d4, float & d5, float & d6, float & d7,
    uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ int32_t q4k_fitq_v70_swz32(int32_t row, int32_t col8) {
    return (row << 5) + ((col8 ^ (row & 3)) << 3);
}

template <int CODE = -2>
static __device__ __forceinline__ void q4k_fitq_v70_prefetch_tile(
    int32_t code, int32_t tb, const uint8_t * base, uint64_t off_streams, int32_t K, int32_t n_kt,
    int32_t raw_r0, int32_t kt, int32_t rr, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3) {
    r0 = 0u;
    r1 = 0u;
    r2 = 0u;
    r3 = 0u;
    if (raw_r0 < 0 || kt >= n_kt) {
        return;
    }
    if constexpr (CODE == -1) {
        (void) code;
        (void) tb;
        (void) n_kt;
        const uint4 qv = *reinterpret_cast<const uint4 *>(
            base + off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K + (uint64_t) kt * 16u);
        r0 = qv.x;
        r1 = qv.y;
        r2 = qv.z;
        r3 = qv.w;
        return;
    } else if constexpr (CODE >= 0) {
        (void) code;
        (void) tb;
        (void) K;
        constexpr uint64_t ct_tb  = (CODE == 0) ? 64ull : (CODE == 1) ? 80ull : (CODE == 2) ? 96ull
                                  : (CODE == 3) ? 112ull : (CODE == 4) ? 128ull : (CODE == 5) ? 160ull : 192ull;
        const int32_t      raw_rt = raw_r0 >> 4;
        const uint32_t *   tw     = reinterpret_cast<const uint32_t *>(
            base + off_streams + ((uint64_t) raw_rt * (uint64_t) n_kt + (uint64_t) kt) * ct_tb);
        if constexpr (CODE == 4) {
            r0 = tw[rr];
            r1 = tw[16 + rr];
        } else if constexpr (CODE == 5) {
            r0 = tw[rr];
            r1 = tw[16 + rr];
            if (rr < 8) {
                r2 = tw[32 + rr];
            }
        } else if constexpr (CODE == 6) {
            r0             = tw[rr];
            const uint2 uv = *reinterpret_cast<const uint2 *>(tw + 16 + (rr << 1));
            r1             = uv.x;
            r2             = uv.y;
        } else if constexpr (CODE == 3) {
            if (rr < 12) {
                r0 = tw[rr];
            }
            r1 = tw[12 + rr];
        } else if constexpr (CODE == 2) {
            r0 = tw[rr];
            if (rr < 8) {
                r1 = tw[16 + rr];
            }
        } else if constexpr (CODE == 1) {
            r0 = tw[rr];
            if (rr < 4) {
                r1 = tw[16 + rr];
            }
        } else {
            r0 = tw[rr];
        }
        return;
    } else {
        if (code < 0) {
            const uint4 qv = *reinterpret_cast<const uint4 *>(
                base + off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K + (uint64_t) kt * 16u);
            r0 = qv.x;
            r1 = qv.y;
            r2 = qv.z;
            r3 = qv.w;
            return;
        }
        const int32_t    raw_rt = raw_r0 >> 4;
        const uint32_t * tw     = reinterpret_cast<const uint32_t *>(
            base + off_streams + ((uint64_t) raw_rt * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb);
        if (code == 4) {
            r0 = tw[rr];
            r1 = tw[16 + rr];
        } else if (code == 5) {
            r0 = tw[rr];
            r1 = tw[16 + rr];
            if (rr < 8) {
                r2 = tw[32 + rr];
            }
        } else if (code == 2) {
            r0 = tw[rr];
            if (rr < 8) {
                r1 = tw[16 + rr];
            }
        } else if (code == 3) {
            if (rr < 12) {
                r0 = tw[rr];
            }
            r1 = tw[12 + rr];
        } else if (code == 6) {
            r0             = tw[rr];
            const uint2 uv = *reinterpret_cast<const uint2 *>(tw + 16 + (rr << 1));
            r1             = uv.x;
            r2             = uv.y;
        } else if (code == 1) {
            r0 = tw[rr];
            if (rr < 4) {
                r1 = tw[16 + rr];
            }
        } else {
            r0 = tw[rr];
        }
    }
}

template <int CODE = -2>
static __device__ __forceinline__ void q4k_fitq_v70_decode_store(
    const q4_item & it, int32_t code, bool valid, int32_t rr, int32_t kh, uint32_t r0, uint32_t r1, uint32_t r2,
    uint32_t r3, __half * ws_buf, int32_t wr) {
    const int32_t hb = kh << 4;
    uint32_t      q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    if constexpr (CODE == -1) {
        (void) it;
        (void) code;
        (void) rr;
        (void) hb;
        q0 = r0;
        q1 = r1;
        q2 = r2;
        q3 = r3;
    } else if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        (void) code;
        (void) r3;
        const uint32_t c1  = r0;
        const uint32_t c0  = q4_shfl(it, c1, hb | ((rr - 1) & 15));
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
            (void) r2;
            q0 = cv0 + 4u * (r1 & 0x03030303u);
            q1 = cv1 + 4u * ((r1 >> 2) & 0x03030303u);
            q2 = cv2 + 4u * ((r1 >> 4) & 0x03030303u);
            q3 = cv3 + 4u * ((r1 >> 6) & 0x03030303u);
        } else if constexpr (CODE == 5) {
            auto pick24 = [&](int32_t idx) -> uint32_t {
                const uint32_t lo = q4_shfl(it, r1, hb | (idx & 15));
                const uint32_t hi = q4_shfl(it, r2, hb | (idx & 7));
                return idx < 16 ? lo : hi;
            };
            const int32_t  fb = 3 * (rr >> 1);
            const uint32_t u0 = pick24(fb + 0);
            const uint32_t u1 = pick24(fb + 1);
            const uint32_t u2 = pick24(fb + 2);
            uint32_t       f0, f1, f2, f3;
            if ((rr & 1) == 0) {
                f0 = u0 & 0x07070707u;
                f1 = (u0 >> 3) & 0x07070707u;
                f2 = u1 & 0x07070707u;
                f3 = (u1 >> 3) & 0x07070707u;
            } else {
                f0 = u2 & 0x07070707u;
                f1 = (u2 >> 3) & 0x07070707u;
                f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * f0;
            q1 = 4u * cv1 + 7u * f1;
            q2 = 4u * cv2 + 7u * f2;
            q3 = 4u * cv3 + 7u * f3;
        } else {
            q0 = 4u * cv0 + 3u * (r1 & 0x0F0F0F0Fu);
            q1 = 4u * cv1 + 3u * ((r1 >> 4) & 0x0F0F0F0Fu);
            q2 = 4u * cv2 + 3u * (r2 & 0x0F0F0F0Fu);
            q3 = 4u * cv3 + 3u * ((r2 >> 4) & 0x0F0F0F0Fu);
        }
    } else if constexpr (CODE == 3) {
        (void) code;
        (void) r2;
        (void) r3;
        const int32_t  s0  = rr == 0 ? 366 : (24 * rr - 18);
        const int32_t  wi  = s0 >> 5;
        const int32_t  bo  = s0 & 31;
        const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
        const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
        const uint32_t w0  = q4_shfl(it, r0, hb | wi);
        const uint32_t w1  = q4_shfl(it, r0, hb | w1i);
        const uint32_t w2  = q4_shfl(it, r0, hb | w2i);
        const uint32_t p0  = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
        const uint32_t p1  = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
        const uint32_t x0  = p0 >> 8;
        const uint32_t x1  = ((p0 << 6) | (p1 >> 26)) >> 8;
        const uint32_t x2  = ((p0 << 12) | (p1 >> 20)) >> 8;
        const uint32_t x3  = ((p0 << 18) | (p1 >> 14)) >> 8;
        const uint32_t a0  = x0 * 0xA4B0A0D3u;
        const uint32_t a1  = x1 * 0x56A38BFBu;
        const uint32_t a2  = x2 * 0x67BC822Du;
        const uint32_t a3  = x3 * 0xED744423u;
        q0                 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (r1 & 0x03030303u);
        q1                 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 2) & 0x03030303u);
        q2                 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 4) & 0x03030303u);
        q3                 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 6) & 0x03030303u);
    } else if constexpr (CODE == 0 || CODE == 1 || CODE == 2) {
        (void) code;
        (void) r2;
        (void) r3;
        uint32_t x0, x1, x2, x3;
        if constexpr (CODE == 0) {
            (void) r1;
            const uint32_t c1 = r0;
            const uint32_t c0 = q4_shfl(it, c1, hb | ((rr - 1) & 15));
            x0                = (c0 << 8) | (c1 >> 24);
            x1                = (c0 << 16) | (c1 >> 16);
            x2                = (c0 << 24) | (c1 >> 8);
            x3                = c1;
        } else {
            constexpr int32_t nw = (CODE == 2) ? 24 : 20;
            const int32_t     s0 = (CODE == 2) ? (rr == 0 ? 748 : (48 * rr - 20)) : (rr == 0 ? 618 : (40 * rr - 22));
            const int32_t     wi = s0 >> 5;
            const int32_t     bo = s0 & 31;
            const int32_t     w1i = wi + 1 < nw ? wi + 1 : 0;
            const int32_t     w2i = wi + 2 < nw ? wi + 2 : (wi + 2 - nw);
            auto pick = [&](int32_t idx) -> uint32_t {
                const uint32_t lo = q4_shfl(it, r0, hb | (idx & 15));
                const uint32_t hi = q4_shfl(it, r1, hb | (idx & 7));
                return idx < 16 ? lo : hi;
            };
            const uint32_t w0 = pick(wi);
            const uint32_t w1 = pick(w1i);
            const uint32_t w2 = pick(w2i);
            const uint32_t p0 = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
            const uint32_t p1 = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
            if constexpr (CODE == 2) {
                const uint32_t p2 = w2 << bo;
                x0                = p0;
                x1                = (p0 << 12) | (p1 >> 20);
                x2                = (p0 << 24) | (p1 >> 8);
                x3                = (p1 << 4) | (p2 >> 28);
            } else {
                x0 = p0;
                x1 = (p0 << 10) | (p1 >> 22);
                x2 = (p0 << 20) | (p1 >> 12);
                x3 = (p0 << 30) | (p1 >> 2);
            }
        }
        const uint32_t m0 = x0 * 0x229C08B7u;
        const uint32_t m1 = x1 * 0x1721C301u;
        const uint32_t m2 = x2 * 0x1CBE79B1u;
        const uint32_t m3 = x3 * 0xEF93FDEDu;
        q0                = (m0 & 0x87878787u) * 0x11u + m0;
        q1                = (m1 & 0x87878787u) * 0x11u + m1;
        q2                = (m2 & 0x87878787u) * 0x11u + m2;
        q3                = (m3 & 0x87878787u) * 0x11u + m3;
    } else {
        if (code >= 4) {
            const uint32_t c1  = r0;
            const uint32_t c0  = q4_shfl(it, c1, hb | ((rr - 1) & 15));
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
            if (code == 4) {
                q0 = cv0 + 4u * (r1 & 0x03030303u);
                q1 = cv1 + 4u * ((r1 >> 2) & 0x03030303u);
                q2 = cv2 + 4u * ((r1 >> 4) & 0x03030303u);
                q3 = cv3 + 4u * ((r1 >> 6) & 0x03030303u);
            } else if (code == 5) {
                auto pick24 = [&](int32_t idx) -> uint32_t {
                    const uint32_t lo = q4_shfl(it, r1, hb | (idx & 15));
                    const uint32_t hi = q4_shfl(it, r2, hb | (idx & 7));
                    return idx < 16 ? lo : hi;
                };
                const int32_t  fb = 3 * (rr >> 1);
                const uint32_t u0 = pick24(fb + 0);
                const uint32_t u1 = pick24(fb + 1);
                const uint32_t u2 = pick24(fb + 2);
                uint32_t       f0, f1, f2, f3;
                if ((rr & 1) == 0) {
                    f0 = u0 & 0x07070707u;
                    f1 = (u0 >> 3) & 0x07070707u;
                    f2 = u1 & 0x07070707u;
                    f3 = (u1 >> 3) & 0x07070707u;
                } else {
                    f0 = u2 & 0x07070707u;
                    f1 = (u2 >> 3) & 0x07070707u;
                    f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                }
                q0 = 4u * cv0 + 7u * f0;
                q1 = 4u * cv1 + 7u * f1;
                q2 = 4u * cv2 + 7u * f2;
                q3 = 4u * cv3 + 7u * f3;
            } else {
                q0 = 4u * cv0 + 3u * (r1 & 0x0F0F0F0Fu);
                q1 = 4u * cv1 + 3u * ((r1 >> 4) & 0x0F0F0F0Fu);
                q2 = 4u * cv2 + 3u * (r2 & 0x0F0F0F0Fu);
                q3 = 4u * cv3 + 3u * ((r2 >> 4) & 0x0F0F0F0Fu);
            }
        } else if (code == 3) {
            const int32_t  s0  = rr == 0 ? 366 : (24 * rr - 18);
            const int32_t  wi  = s0 >> 5;
            const int32_t  bo  = s0 & 31;
            const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
            const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
            const uint32_t w0  = q4_shfl(it, r0, hb | wi);
            const uint32_t w1  = q4_shfl(it, r0, hb | w1i);
            const uint32_t w2  = q4_shfl(it, r0, hb | w2i);
            const uint32_t p0  = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
            const uint32_t p1  = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
            const uint32_t x0  = p0 >> 8;
            const uint32_t x1  = ((p0 << 6) | (p1 >> 26)) >> 8;
            const uint32_t x2  = ((p0 << 12) | (p1 >> 20)) >> 8;
            const uint32_t x3  = ((p0 << 18) | (p1 >> 14)) >> 8;
            const uint32_t a0  = x0 * 0xA4B0A0D3u;
            const uint32_t a1  = x1 * 0x56A38BFBu;
            const uint32_t a2  = x2 * 0x67BC822Du;
            const uint32_t a3  = x3 * 0xED744423u;
            q0                 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (r1 & 0x03030303u);
            q1                 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 2) & 0x03030303u);
            q2                 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 4) & 0x03030303u);
            q3                 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 6) & 0x03030303u);
        } else if (code >= 0) {
            // Monolithic SyAv: t2 (code=0, kS=8), t2p5 (code=1, kS=10), t3 (code=2, kS=12)
            uint32_t x0, x1, x2, x3;
            if (code == 0) {
                const uint32_t c1 = r0;
                const uint32_t c0 = q4_shfl(it, c1, hb | ((rr - 1) & 15));
                x0                = (c0 << 8) | (c1 >> 24);
                x1                = (c0 << 16) | (c1 >> 16);
                x2                = (c0 << 24) | (c1 >> 8);
                x3                = c1;
            } else {
                const int32_t nw  = (code == 2) ? 24 : 20;
                const int32_t s0  = (code == 2) ? (rr == 0 ? 748 : (48 * rr - 20)) : (rr == 0 ? 618 : (40 * rr - 22));
                const int32_t wi  = s0 >> 5;
                const int32_t bo  = s0 & 31;
                const int32_t w1i = wi + 1 < nw ? wi + 1 : 0;
                const int32_t w2i = wi + 2 < nw ? wi + 2 : (wi + 2 - nw);
                auto pick = [&](int32_t idx) -> uint32_t {
                    const uint32_t lo = q4_shfl(it, r0, hb | (idx & 15));
                    const uint32_t hi = q4_shfl(it, r1, hb | (idx & 7));
                    return idx < 16 ? lo : hi;
                };
                const uint32_t w0 = pick(wi);
                const uint32_t w1 = pick(w1i);
                const uint32_t w2 = pick(w2i);
                const uint32_t p0 = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
                const uint32_t p1 = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
                if (code == 2) {
                    const uint32_t p2 = w2 << bo;
                    x0                = p0;
                    x1                = (p0 << 12) | (p1 >> 20);
                    x2                = (p0 << 24) | (p1 >> 8);
                    x3                = (p1 << 4) | (p2 >> 28);
                } else {
                    x0 = p0;
                    x1 = (p0 << 10) | (p1 >> 22);
                    x2 = (p0 << 20) | (p1 >> 12);
                    x3 = (p0 << 30) | (p1 >> 2);
                }
            }
            const uint32_t m0 = x0 * 0x229C08B7u;
            const uint32_t m1 = x1 * 0x1721C301u;
            const uint32_t m2 = x2 * 0x1CBE79B1u;
            const uint32_t m3 = x3 * 0xEF93FDEDu;
            q0                = (m0 & 0x87878787u) * 0x11u + m0;
            q1                = (m1 & 0x87878787u) * 0x11u + m1;
            q2                = (m2 & 0x87878787u) * 0x11u + m2;
            q3                = (m3 & 0x87878787u) * 0x11u + m3;
        } else {
            q0 = r0;
            q1 = r1;
            q2 = r2;
            q3 = r3;
        }
    }
    const uint4 z  = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(ws_buf + q4k_fitq_v70_swz32(wr, kh * 2 + 0)) = valid ? q4k_fitq_u8x8_to_h8(q0, q1) : z;
    *reinterpret_cast<uint4 *>(ws_buf + q4k_fitq_v70_swz32(wr, kh * 2 + 1)) = valid ? q4k_fitq_u8x8_to_h8(q2, q3) : z;
}

template <bool FOLD, int CODE>
static __device__ __forceinline__ void q4k_fitq_tc_v70_bn64_kloop(
    const q4_item & it, int32_t K, int32_t n_kt, int32_t n_k32, int32_t code, int32_t tb,
    const uint8_t * base, uint64_t d_off_str, int32_t my_raw_r0, const int32_t * x_base,
    int32_t tok, int32_t col8, int32_t wid, int32_t rr, int32_t kh, int32_t wm, int32_t wn,
    int32_t a_row_off, int32_t b_row_off, bool narrow, bool col1_on, bool wide,
    int32_t col_n, int32_t m_valid, int32_t d_r_base, int32_t d_c_base, int32_t r_base,
    const q4a_fitq_tc_f16 & a, int32_t log_m0, int32_t N, int32_t col_base, int32_t out_col0,
    __half * ws_lds, __half * xh_lds, float (&c)[2][4][8]) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    auto fold_ptr = [&](int32_t t_abs) -> int32_t * {
        if (a.direct_out != 0) {
            const int32_t oc = out_col0 + t_abs;
            if (oc < 0 || oc >= a.mm.T) {
                return nullptr;
            }
            const int32_t ct = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
            if (ct < 0 || ct >= a.mm.T) {
                return nullptr;
            }
            return reinterpret_cast<int32_t *>(a.mm.y) + (int64_t) ct * a.mm.ldy + log_m0;
        }
        return reinterpret_cast<int32_t *>(a.part_f32) + (int64_t) (col_base + t_abs) * N + log_m0;
    };
    auto decode_stage = [&](int buf, int32_t kt, int32_t k_abs,
                            uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint4 xv) {
        __half * const ws_b = ws_lds + buf * (128 * 32);
        q4k_fitq_v70_decode_store<CODE>(it, code, my_raw_r0 >= 0 && kt < n_kt, rr, kh, r0, r1, r2, r3, ws_b,
                                        wid * 16 + rr);
        if (wide) {
            __half * const xh_b = xh_lds + buf * (128 * 32);
            const bool     xok  = (x_base != nullptr && (k_abs + col8) < K);
            *reinterpret_cast<uint4 *>(xh_b + q4k_fitq_v70_swz32(tok, (col8 >> 3) + 0)) =
                xok ? q4k_fitq_u8x8_to_h8(xv.x ^ 0x80808080u, xv.y ^ 0x80808080u) : zero4;
            *reinterpret_cast<uint4 *>(xh_b + q4k_fitq_v70_swz32(tok, (col8 >> 3) + 1)) =
                xok ? q4k_fitq_u8x8_to_h8(xv.z ^ 0x80808080u, xv.w ^ 0x80808080u) : zero4;
        } else {
            __half * const xh_b = xh_lds + buf * (64 * 32);
            const bool     xok  = (x_base != nullptr && (k_abs + col8) < K);
            *reinterpret_cast<uint4 *>(xh_b + q4k_fitq_v70_swz32(tok, col8 >> 3)) =
                xok ? q4k_fitq_u8x8_to_h8(xv.x ^ 0x80808080u, xv.y ^ 0x80808080u) : zero4;
        }
    };

    {
        uint32_t r0, r1, r2, r3;
        q4k_fitq_v70_prefetch_tile<CODE>(code, tb, base, d_off_str, K, n_kt, my_raw_r0, kh, rr, r0, r1, r2, r3);
        uint4 xv = zero4;
        if (x_base != nullptr && col8 < K) {
            if (wide) {
                xv = *reinterpret_cast<const uint4 *>(x_base);
            } else {
                const uint2 x2 = *reinterpret_cast<const uint2 *>(x_base);
                xv             = make_uint4(x2.x, x2.y, 0u, 0u);
            }
        }
        decode_stage(0, kh, 0, r0, r1, r2, r3, xv);
    }
    q4_sync(it);

    for (int32_t ks = 0; ks < n_k32; ++ks) {
        const int      cur    = ks & 1;
        const int      nxt    = cur ^ 1;
        const __half * ws_cur = ws_lds + cur * (128 * 32);
        const __half * xh_cur = xh_lds + cur * (wide ? (128 * 32) : (64 * 32));

        uint32_t      r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        uint4         xv_n   = zero4;
        const int32_t k_nxt  = (ks + 1) * 32;
        const int32_t kt_nxt = (ks + 1) * 2 + kh;
        if (ks + 1 < n_k32) {
            q4k_fitq_v70_prefetch_tile<CODE>(code, tb, base, d_off_str, K, n_kt, my_raw_r0, kt_nxt, rr, r0, r1, r2, r3);
            if (x_base != nullptr && (k_nxt + col8) < K) {
                if (wide) {
                    xv_n = *reinterpret_cast<const uint4 *>(x_base + (k_nxt >> 2));
                } else {
                    const uint2 x2 = *reinterpret_cast<const uint2 *>(x_base + (k_nxt >> 2));
                    xv_n           = make_uint4(x2.x, x2.y, 0u, 0u);
                }
            }
        }

        if (wide) {
            #pragma unroll 1
            for (int kc = 0; kc < 4; ++kc) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 0 + a_row_off, kc));
                const uint4 a1 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 16 + a_row_off, kc));
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    if (wn + j * 16 < col_n) {
                        const uint4 bj = *reinterpret_cast<const uint4 *>(xh_cur + q4k_fitq_v70_swz32(wn + j * 16 + b_row_off, kc));
                        q4k_fitq_v70_mma884(c[0][j][0], c[0][j][1], c[0][j][2], c[0][j][3], c[0][j][4], c[0][j][5], c[0][j][6], c[0][j][7], a0.x, a0.y, bj.x, bj.y);
                        q4k_fitq_v70_mma884(c[1][j][0], c[1][j][1], c[1][j][2], c[1][j][3], c[1][j][4], c[1][j][5], c[1][j][6], c[1][j][7], a1.x, a1.y, bj.x, bj.y);
                        q4k_fitq_v70_mma884(c[0][j][0], c[0][j][1], c[0][j][2], c[0][j][3], c[0][j][4], c[0][j][5], c[0][j][6], c[0][j][7], a0.z, a0.w, bj.z, bj.w);
                        q4k_fitq_v70_mma884(c[1][j][0], c[1][j][1], c[1][j][2], c[1][j][3], c[1][j][4], c[1][j][5], c[1][j][6], c[1][j][7], a1.z, a1.w, bj.z, bj.w);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int kc = 0; kc < 4; ++kc) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 0 + a_row_off, kc));
                const uint4 b0 = *reinterpret_cast<const uint4 *>(xh_cur + q4k_fitq_v70_swz32(wn + 0 + b_row_off, kc));
                q4k_fitq_v70_mma884(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3], c[0][0][4], c[0][0][5], c[0][0][6], c[0][0][7], a0.x, a0.y, b0.x, b0.y);
                q4k_fitq_v70_mma884(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3], c[0][0][4], c[0][0][5], c[0][0][6], c[0][0][7], a0.z, a0.w, b0.z, b0.w);
                if (!narrow) {
                    const uint4 a1 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 16 + a_row_off, kc));
                    q4k_fitq_v70_mma884(c[1][0][0], c[1][0][1], c[1][0][2], c[1][0][3], c[1][0][4], c[1][0][5], c[1][0][6], c[1][0][7], a1.x, a1.y, b0.x, b0.y);
                    q4k_fitq_v70_mma884(c[1][0][0], c[1][0][1], c[1][0][2], c[1][0][3], c[1][0][4], c[1][0][5], c[1][0][6], c[1][0][7], a1.z, a1.w, b0.z, b0.w);
                    if (col1_on) {
                        const uint4 b1 = *reinterpret_cast<const uint4 *>(xh_cur + q4k_fitq_v70_swz32(wn + 16 + b_row_off, kc));
                        q4k_fitq_v70_mma884(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3], c[0][1][4], c[0][1][5], c[0][1][6], c[0][1][7], a0.x, a0.y, b1.x, b1.y);
                        q4k_fitq_v70_mma884(c[1][1][0], c[1][1][1], c[1][1][2], c[1][1][3], c[1][1][4], c[1][1][5], c[1][1][6], c[1][1][7], a1.x, a1.y, b1.x, b1.y);
                        q4k_fitq_v70_mma884(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3], c[0][1][4], c[0][1][5], c[0][1][6], c[0][1][7], a0.z, a0.w, b1.z, b1.w);
                        q4k_fitq_v70_mma884(c[1][1][0], c[1][1][1], c[1][1][2], c[1][1][3], c[1][1][4], c[1][1][5], c[1][1][6], c[1][1][7], a1.z, a1.w, b1.z, b1.w);
                    }
                } else if (col1_on) {
                    const uint4 b1 = *reinterpret_cast<const uint4 *>(xh_cur + q4k_fitq_v70_swz32(16 + b_row_off, kc));
                    q4k_fitq_v70_mma884(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3], c[0][1][4], c[0][1][5], c[0][1][6], c[0][1][7], a0.x, a0.y, b1.x, b1.y);
                    q4k_fitq_v70_mma884(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3], c[0][1][4], c[0][1][5], c[0][1][6], c[0][1][7], a0.z, a0.w, b1.z, b1.w);
                }
            }
        }

        if constexpr (FOLD) {
            if (((ks + 1) & 31) == 0 && ks + 1 < n_k32) {
                const bool      first_fold = (ks == 31);
                int32_t * const c_lds      = reinterpret_cast<int32_t *>(ws_lds);
                const int       n_halves   = wide ? 2 : 1;
                q4_sync(it);
                for (int half = 0; half < n_halves; ++half) {
                    if (wide) {
                        if ((wid & 1) == half) {
                            Q4_UNROLL for (int i = 0; i < 2; ++i) {
                                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                                    const int32_t r0 = wm + i * 16 + d_r_base;
                                    const int32_t c0 = j * 16 + d_c_base;
                                    c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                                    c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                                    c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                                    c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                                    c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                                    c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                                    c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                                    c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                                    Q4_UNROLL for (int e = 0; e < 8; ++e) {
                                        c[i][j][e] = 0.0f;
                                    }
                                }
                            }
                        }
                    } else {
                        Q4_UNROLL for (int i = 0; i < 2; ++i) {
                            if (i == 0 || !narrow) {
                                Q4_UNROLL for (int j = 0; j < 2; ++j) {
                                    if (j == 0 || col1_on) {
                                        const int32_t r0 = wm + i * 16 + d_r_base;
                                        const int32_t c0 = wn + j * 16 + d_c_base;
                                        c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                                        c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                                        c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                                        c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                                        c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                                        c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                                        c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                                        c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                                        Q4_UNROLL for (int e = 0; e < 8; ++e) {
                                            c[i][j][e] = 0.0f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    q4_sync(it);
                    const int32_t h_off = half * 64;
                    const int32_t h_n   = (col_n - h_off) < 64 ? (col_n - h_off) : 64;
                    for (int32_t t = wid; t < h_n; t += 8) {
                        int32_t * const row_dst = fold_ptr(h_off + t);
                        if (row_dst == nullptr) {
                            continue;
                        }
                        int4      dv  = *reinterpret_cast<const int4 *>(c_lds + t * 128 + r_base);
                        int32_t * dst = row_dst + r_base;
                        if (r_base + 3 < m_valid && (((uintptr_t) dst) & 15u) == 0u) {
                            if (!first_fold) {
                                const int4 prev = *reinterpret_cast<const int4 *>(dst);
                                dv.x += prev.x;
                                dv.y += prev.y;
                                dv.z += prev.z;
                                dv.w += prev.w;
                            }
                            *reinterpret_cast<int4 *>(dst) = dv;
                        } else {
                            if (r_base + 0 < m_valid) dst[0] = first_fold ? dv.x : (dst[0] + dv.x);
                            if (r_base + 1 < m_valid) dst[1] = first_fold ? dv.y : (dst[1] + dv.y);
                            if (r_base + 2 < m_valid) dst[2] = first_fold ? dv.z : (dst[2] + dv.z);
                            if (r_base + 3 < m_valid) dst[3] = first_fold ? dv.w : (dst[3] + dv.w);
                        }
                    }
                    q4_sync(it);
                }
            }
        }

        if (ks + 1 < n_k32) {
            decode_stage(nxt, kt_nxt, k_nxt, r0, r1, r2, r3, xv_n);
            q4_sync(it);
        }
    }
}

static __device__ __forceinline__ uint64_t q4k_v70_f32_argmax_key(float v, int32_t r) {
    if (v == 0.0f) {
        v = 0.0f;
    }
    uint32_t u = __float_as_uint(v);
    u          = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) u << 32) | (uint64_t) (uint32_t) (~r);
}

static __device__ __forceinline__ int32_t q4k_v70_u4b1(uint32_t nib) {
    return (int32_t) (((nib & 0xFu) * 0x00204081u) & 0x01010101u);
}

template <int TC>
static __device__ __forceinline__ void q4k_v70_split_p8_s1(const q4_item & it, unsigned char * lds,
                                                           const q4a_fitq_tc_f16 & a, const uint8_t * hi4_plane,
                                                           const uint8_t * b3_plane, const uint16_t * s_row_ptr,
                                                           int32_t r0_base, int32_t K, int32_t k4, int32_t slab,
                                                           int32_t tid, int32_t wid, int32_t lane) {
    const int32_t log_m0   = slab * 128;
    const int32_t sub      = lane & 7;
    const int32_t r_grp    = lane >> 3;
    const int32_t z_tile   = it.bz();
    const int32_t t_base   = z_tile * TC;
    const int32_t tn       = (a.t_count - t_base) < TC ? (a.t_count - t_base) : TC;
    const int32_t out_col0 = a.t_off + t_base;
    if (slab == 0) {
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t < tn) {
                const int32_t * const xp = a.xq + (int64_t) (t_base + t) * k4;
                int32_t               lp = 0, ln = 0;
                for (int32_t i = tid; i < k4; i += 256) {
                    const int32_t xv = xp[i];
                    const int32_t b0 = (int32_t) (int8_t) (xv & 0xff);
                    const int32_t b1 = (int32_t) (int8_t) ((xv >> 8) & 0xff);
                    const int32_t b2 = (int32_t) (int8_t) ((xv >> 16) & 0xff);
                    const int32_t b3 = (int32_t) (int8_t) (xv >> 24);
                    lp += (b0 > 0 ? b0 : 0) + (b1 > 0 ? b1 : 0) + (b2 > 0 ? b2 : 0) + (b3 > 0 ? b3 : 0);
                    ln += (b0 < 0 ? b0 : 0) + (b1 < 0 ? b1 : 0) + (b2 < 0 ? b2 : 0) + (b3 < 0 ? b3 : 0);
                }
                Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                    lp += q4_shfl_xor(it, lp, d);
                    ln += q4_shfl_xor(it, ln, d);
                }
                int32_t * const s_pn = reinterpret_cast<int32_t *>(lds);
                if (lane == 0) {
                    s_pn[wid]     = lp;
                    s_pn[8 + wid] = ln;
                }
                q4_sync(it);
                if (tid == 0) {
                    int32_t tp = 0, tn_s = 0;
                    Q4_UNROLL for (int w = 0; w < 8; ++w) {
                        tp += s_pn[w];
                        tn_s += s_pn[8 + w];
                    }
                    reinterpret_cast<int32_t *>(a.mm.y2)[32 + out_col0 + t] = tp;
                    reinterpret_cast<int32_t *>(a.mm.y2)[40 + out_col0 + t] = tn_s;
                    if (!isfinite(a.x_scale[t_base + t])) {
                        reinterpret_cast<int32_t *>(a.mm.y2)[16] = 1;
                    }
                }
                q4_sync(it);
            }
        }
    }
    uint64_t t_best[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        t_best[t] = 0ull;
    }
    int32_t bad_f = 0;
    for (int32_t grp = 0; grp < 4; ++grp) {
        const int32_t          row   = log_m0 + wid * 16 + grp * 4 + r_grp;
        const int32_t          row_p = r0_base + row;
        const uint8_t * const  wp_h4 = hi4_plane + (uint64_t) row_p * (uint64_t) (K >> 1);
        const uint32_t * const wp_b3 =
            reinterpret_cast<const uint32_t *>(b3_plane + (uint64_t) row_p * (uint64_t) (K >> 3));
        int32_t ph_a[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            ph_a[t] = 0;
        }
        for (int32_t k = sub * 32; k < K; k += 256) {
            const uint4    ph = *reinterpret_cast<const uint4 *>(wp_h4 + (k >> 1));
            const uint32_t m3 = wp_b3[k >> 5];
            const int32_t  h0 = ((int32_t) (ph.x & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3);
            const int32_t  h1 = ((int32_t) ((ph.x >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 4);
            const int32_t  h2 = ((int32_t) (ph.y & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 8);
            const int32_t  h3 = ((int32_t) ((ph.y >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 12);
            const int32_t  h4 = ((int32_t) (ph.z & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 16);
            const int32_t  h5 = ((int32_t) ((ph.z >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 20);
            const int32_t  h6 = ((int32_t) (ph.w & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 24);
            const int32_t  h7 = ((int32_t) ((ph.w >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 28);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t * const xp = a.xq + (int64_t) (t_base + t) * k4;
                    const int4            xa = *reinterpret_cast<const int4 *>(xp + (k >> 2));
                    const int4            xb = *reinterpret_cast<const int4 *>(xp + ((k + 16) >> 2));
                    ph_a[t]                  = __dp4a(h0, xa.x, ph_a[t]);
                    ph_a[t]                  = __dp4a(h1, xa.y, ph_a[t]);
                    ph_a[t]                  = __dp4a(h2, xa.z, ph_a[t]);
                    ph_a[t]                  = __dp4a(h3, xa.w, ph_a[t]);
                    ph_a[t]                  = __dp4a(h4, xb.x, ph_a[t]);
                    ph_a[t]                  = __dp4a(h5, xb.y, ph_a[t]);
                    ph_a[t]                  = __dp4a(h6, xb.z, ph_a[t]);
                    ph_a[t]                  = __dp4a(h7, xb.w, ph_a[t]);
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 4);
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 2);
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 1);
        }
        if (sub == 0) {
            const float sr = q4_f16_to_f32(s_row_ptr[row]);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t sum_x  = a.x_sum[t_base + t];
                    const int32_t base_i = (ph_a[t] << 3) - (sum_x << 7);
                    reinterpret_cast<int32_t *>(a.mm.y)[(int64_t) (out_col0 + t) * a.mm.ldy + row] = base_i;
                    const float y_mid = ((float) base_i + 3.5f * (float) sum_x) * (a.x_scale[t_base + t] * sr);
                    if (!isfinite(y_mid)) {
                        bad_f = 1;
                    } else {
                        const uint64_t ky = q4k_v70_f32_argmax_key(y_mid, row);
                        if (ky > t_best[t]) {
                            t_best[t] = ky;
                        }
                    }
                }
            }
        }
    }
    if (bad_f != 0) {
        reinterpret_cast<int32_t *>(a.mm.y2)[16] = 1;
    }
    uint64_t * const s_bk = reinterpret_cast<uint64_t *>(lds + 64u);
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        if (t < tn) {
            uint64_t bk = t_best[t];
            Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                const uint32_t hi_o = __shfl_xor_sync(0xffffffffu, (uint32_t) (bk >> 32), d);
                const uint32_t lo_o = __shfl_xor_sync(0xffffffffu, (uint32_t) bk, d);
                const uint64_t o    = ((uint64_t) hi_o << 32) | (uint64_t) lo_o;
                if (o > bk) {
                    bk = o;
                }
            }
            if (lane == 0) {
                s_bk[t * 8 + wid] = bk;
            }
        }
    }
    q4_sync(it);
    if (tid == 0) {
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t < tn) {
                uint64_t bk = s_bk[t * 8 + 0];
                Q4_UNROLL for (int w = 1; w < 8; ++w) {
                    if (s_bk[t * 8 + w] > bk) {
                        bk = s_bk[t * 8 + w];
                    }
                }
                reinterpret_cast<uint64_t *>(a.mm.y2)[32 + (out_col0 + t) * 2048 + slab] = bk;
            }
        }
    }
}

template <int TC>
static __device__ __forceinline__ void q4k_v70_split_p8_multi(const q4_item & it, const q4a_fitq_tc_f16 & a,
                                                              const uint8_t * hi4_plane, const uint8_t * b3_plane,
                                                              const uint8_t * lo2_plane, const uint8_t * b2_plane,
                                                              const uint16_t * s_row_ptr, int32_t r0_base, int32_t K,
                                                              int32_t k4, int32_t log_m0, int32_t tid, int32_t wid,
                                                              int32_t lane) {
    const int32_t sub      = lane & 7;
    const int32_t r_grp    = lane >> 3;
    const int32_t z_tile   = it.bz();
    const int32_t t_base   = z_tile * TC;
    const int32_t tn       = (a.t_count - t_base) < TC ? (a.t_count - t_base) : TC;
    const int32_t out_col0 = a.t_off + t_base;
    for (int32_t grp = 0; grp < 4; ++grp) {
        const int32_t          row   = log_m0 + wid * 16 + grp * 4 + r_grp;
        const int32_t          row_p = r0_base + row;
        const uint8_t * const  wp_h4 = hi4_plane + (uint64_t) row_p * (uint64_t) (K >> 1);
        const uint32_t * const wp_b3 = reinterpret_cast<const uint32_t *>(b3_plane + (uint64_t) row_p * (uint64_t) (K >> 3));
        const uint8_t * const  wp_l2 = lo2_plane + (uint64_t) row_p * (uint64_t) (K >> 2);
        const uint32_t * const wp_b2 = reinterpret_cast<const uint32_t *>(b2_plane + (uint64_t) row_p * (uint64_t) (K >> 3));
        int32_t                ph_a[TC];
        int32_t                pl_a[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            ph_a[t] = 0;
            pl_a[t] = 0;
        }
        for (int32_t k = sub * 32; k < K; k += 256) {
            const uint4    ph = *reinterpret_cast<const uint4 *>(wp_h4 + (k >> 1));
            const uint32_t m3 = wp_b3[k >> 5];
            const uint2    pl = *reinterpret_cast<const uint2 *>(wp_l2 + (k >> 2));
            const uint32_t m2 = wp_b2[k >> 5];
            const int32_t  h0 = ((int32_t) (ph.x & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3);
            const int32_t  h1 = ((int32_t) ((ph.x >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 4);
            const int32_t  h2 = ((int32_t) (ph.y & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 8);
            const int32_t  h3 = ((int32_t) ((ph.y >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 12);
            const int32_t  h4 = ((int32_t) (ph.z & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 16);
            const int32_t  h5 = ((int32_t) ((ph.z >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 20);
            const int32_t  h6 = ((int32_t) (ph.w & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 24);
            const int32_t  h7 = ((int32_t) ((ph.w >> 4) & 0x0F0F0F0Fu) << 1) | q4k_v70_u4b1(m3 >> 28);
            const int32_t  l0 = (int32_t) (pl.x & 0x03030303u) | (q4k_v70_u4b1(m2) << 2);
            const int32_t  l1 = (int32_t) ((pl.x >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 4) << 2);
            const int32_t  l2 = (int32_t) ((pl.x >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 8) << 2);
            const int32_t  l3 = (int32_t) ((pl.x >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 12) << 2);
            const int32_t  l4 = (int32_t) (pl.y & 0x03030303u) | (q4k_v70_u4b1(m2 >> 16) << 2);
            const int32_t  l5 = (int32_t) ((pl.y >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 20) << 2);
            const int32_t  l6 = (int32_t) ((pl.y >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 24) << 2);
            const int32_t  l7 = (int32_t) ((pl.y >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 28) << 2);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t * const xp = a.xq + (int64_t) (t_base + t) * k4;
                    const int4            xa = *reinterpret_cast<const int4 *>(xp + (k >> 2));
                    const int4            xb = *reinterpret_cast<const int4 *>(xp + ((k + 16) >> 2));
                    ph_a[t] = __dp4a(h0, xa.x, ph_a[t]); pl_a[t] = __dp4a(l0, xa.x, pl_a[t]);
                    ph_a[t] = __dp4a(h1, xa.y, ph_a[t]); pl_a[t] = __dp4a(l1, xa.y, pl_a[t]);
                    ph_a[t] = __dp4a(h2, xa.z, ph_a[t]); pl_a[t] = __dp4a(l2, xa.z, pl_a[t]);
                    ph_a[t] = __dp4a(h3, xa.w, ph_a[t]); pl_a[t] = __dp4a(l3, xa.w, pl_a[t]);
                    ph_a[t] = __dp4a(h4, xb.x, ph_a[t]); pl_a[t] = __dp4a(l4, xb.x, pl_a[t]);
                    ph_a[t] = __dp4a(h5, xb.y, ph_a[t]); pl_a[t] = __dp4a(l5, xb.y, pl_a[t]);
                    ph_a[t] = __dp4a(h6, xb.z, ph_a[t]); pl_a[t] = __dp4a(l6, xb.z, pl_a[t]);
                    ph_a[t] = __dp4a(h7, xb.w, ph_a[t]); pl_a[t] = __dp4a(l7, xb.w, pl_a[t]);
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 4);
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 2);
            ph_a[t] += q4_shfl_xor(it, ph_a[t], 1);
            pl_a[t] += q4_shfl_xor(it, pl_a[t], 4);
            pl_a[t] += q4_shfl_xor(it, pl_a[t], 2);
            pl_a[t] += q4_shfl_xor(it, pl_a[t], 1);
        }
        if (sub == 0) {
            const float sr = q4_f16_to_f32(s_row_ptr[row]);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t oc = out_col0 + t;
                    if (oc < 0 || oc >= a.mm.T) {
                        continue;
                    }
                    const int32_t col = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
                    if (col < 0 || col >= a.mm.T) {
                        continue;
                    }
                    const int32_t pacc = (ph_a[t] << 3) + pl_a[t] - (a.x_sum[t_base + t] << 7);
                    const float   val  = (float) pacc * (a.x_scale[t_base + t] * sr);
                    a.mm.y[(int64_t) col * a.mm.ldy + row] = val;
                }
            }
        }
    }
}

#endif  // CUDA == 700

// Volta native HMMA.884 kernel for BM=128, BN=64/128, BK=32, NT=256 (8 warps, 32 KiB SMEM -> 2 CTAs/SM = 16 warps/SM).
// Supports dense (grouped==0) and grouped MoE (grouped==1, including shared-input k0_div > 0 and 128-token tiles),
// with in-place output-buffer int32 folding (zero fold_buf scratch, 1 launch for all grouped MoE tiles) and dynamic
// 8x1 warp remap when col_n <= 32 (all 8 warps active on narrow grouped MoE tiles).
template <int NT, bool FOLD, int CODE = -2>
Q4_DEV void q4k_fitq_tc_v70_bn64_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_tc_f16 & a) {
    static_assert(NT == 256, "q4k_fitq_tc_v70_bn64: requires NT == 256 (8 warps)");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int32_t N    = a.mm.w.n_out;
    const int32_t K    = a.mm.w.n_in;
    const int32_t n_m  = (N + 127) >> 7;
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    // Volta split-plane (hi5 = hi4|b3, lo3 = b2|lo2) plain8 output head + 2-stage exact greedy argmax.
    // Supports T=1..8 (single-token decode and speculative verify windows) with zero extra VRAM and STACK:0.
    if constexpr (!FOLD && CODE == -1) {
        if (a.mm.n_lo == 12) {
            const int32_t                    slab      = it.bx();
            const int32_t                    k4        = K >> 2;
            const q4_fitq_slice_desc * const dp        = a.mm.w.fitq;
            const int32_t                    r0_base   = dp->row_block;
            const uint64_t                   b_hi4     = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 1);
            const uint8_t * const            hi4_plane = a.mm.w.data + dp->off_streams;
            const uint8_t * const            b3_plane  = hi4_plane + b_hi4;
            const uint16_t * const           s_row_ptr = reinterpret_cast<const uint16_t *>(a.mm.w.data + dp->off_s_row);
            if (a.gm <= 1) {
                q4k_v70_split_p8_s1<1>(it, lds, a, hi4_plane, b3_plane, s_row_ptr, r0_base, K, k4, slab, tid, wid, lane);
            } else {
                q4k_v70_split_p8_s1<4>(it, lds, a, hi4_plane, b3_plane, s_row_ptr, r0_base, K, k4, slab, tid, wid, lane);
            }
            return;
        }
    }
    if constexpr (FOLD && CODE == -1) {
        if (a.mm.n_lo == 13 || a.mm.n_lo == 14) {
            const int32_t                    k4        = K >> 2;
            const q4_fitq_slice_desc * const dp        = a.mm.w.fitq;
            const int32_t                    r0_base   = dp->row_block;
            const uint64_t                   b_hi4     = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 1);
            const uint64_t                   b_b3      = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 3);
            const uint64_t                   b_lo2     = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 2);
            const uint8_t * const            lo2_plane = a.mm.w.data + dp->off_streams + b_hi4 + b_b3;
            const uint8_t * const            b2_plane  = lo2_plane + b_lo2;
            const uint16_t * const           s_row_ptr = reinterpret_cast<const uint16_t *>(a.mm.w.data + dp->off_s_row);
            if (a.mm.n_lo == 13) {
                const int32_t          tl   = it.bx();
                const int32_t          t_ab = a.t_off + tl;
                const int32_t * const  x0p  = a.xq + (int64_t) tl * k4;
                const int32_t          n_sl = N / 128;
                const uint64_t * const bks  = reinterpret_cast<const uint64_t *>(a.mm.y2) + 32 + t_ab * 2048;
                uint64_t               bk   = 0ull;
                for (int32_t s = tid; s < n_sl; s += NT) {
                    const uint64_t v = bks[s];
                    if (v > bk) {
                        bk = v;
                    }
                }
                Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                    const uint32_t hi_o = __shfl_xor_sync(0xffffffffu, (uint32_t) (bk >> 32), d);
                    const uint32_t lo_o = __shfl_xor_sync(0xffffffffu, (uint32_t) bk, d);
                    const uint64_t o    = ((uint64_t) hi_o << 32) | (uint64_t) lo_o;
                    if (o > bk) {
                        bk = o;
                    }
                }
                uint64_t * const s_bk = reinterpret_cast<uint64_t *>(lds);
                if (lane == 0) {
                    s_bk[wid] = bk;
                }
                q4_sync(it);
                if (tid == 0) {
                    uint64_t g = s_bk[0];
                    Q4_UNROLL for (int w = 1; w < 8; ++w) {
                        if (s_bk[w] > g) {
                            g = s_bk[w];
                        }
                    }
                    s_bk[0] = g;
                }
                q4_sync(it);
                const uint64_t         seed_k = s_bk[0];
                const int32_t          r_top  = (seed_k != 0ull) ? (int32_t) ~(uint32_t) (seed_k & 0xffffffffu) : 0;
                const int32_t          rp_top = r0_base + r_top;
                const uint8_t * const  wp_l2  = lo2_plane + (uint64_t) rp_top * (uint64_t) (K >> 2);
                const uint32_t * const wp_b2 =
                    reinterpret_cast<const uint32_t *>(b2_plane + (uint64_t) rp_top * (uint64_t) (K >> 3));
                int32_t pl_a = 0;
                for (int32_t c = tid; c < (K >> 5); c += NT) {
                    const uint2    pl = *reinterpret_cast<const uint2 *>(wp_l2 + c * 8);
                    const uint32_t m2 = wp_b2[c];
                    const int4     xa = *reinterpret_cast<const int4 *>(x0p + c * 8);
                    const int4     xb = *reinterpret_cast<const int4 *>(x0p + c * 8 + 4);
                    pl_a              = __dp4a((int32_t) (pl.x & 0x03030303u) | (q4k_v70_u4b1(m2) << 2), xa.x, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.x >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 4) << 2), xa.y, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.x >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 8) << 2), xa.z, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.x >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 12) << 2), xa.w, pl_a);
                    pl_a              = __dp4a((int32_t) (pl.y & 0x03030303u) | (q4k_v70_u4b1(m2 >> 16) << 2), xb.x, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.y >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 20) << 2), xb.y, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.y >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 24) << 2), xb.z, pl_a);
                    pl_a              = __dp4a((int32_t) ((pl.y >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 28) << 2), xb.w, pl_a);
                }
                Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                    pl_a += q4_shfl_xor(it, pl_a, d);
                }
                int32_t * const s_pl = reinterpret_cast<int32_t *>(lds + 64u);
                if (lane == 0) {
                    s_pl[wid] = pl_a;
                }
                q4_sync(it);
                if (tid == 0) {
                    int32_t tot = 0;
                    Q4_UNROLL for (int w = 0; w < 8; ++w) {
                        tot += s_pl[w];
                    }
                    const int32_t bi     = reinterpret_cast<const int32_t *>(a.mm.y)[(int64_t) t_ab * a.mm.ldy + r_top];
                    const float   sr     = q4_f16_to_f32(s_row_ptr[r_top]);
                    const float   thresh = (float) (bi + tot) * (a.x_scale[tl] * sr);
                    if (isfinite(thresh)) {
                        reinterpret_cast<uint64_t *>(a.mm.y2)[t_ab] = q4k_v70_f32_argmax_key(thresh, r_top);
                        a.mm.y2[24 + t_ab]                          = thresh;
                    } else {
                        reinterpret_cast<int32_t *>(a.mm.y2)[16] = 1;
                        a.mm.y2[24 + t_ab]                       = -3.402823466e38f;
                    }
                }
                return;
            }
            // Stage 2 (n_lo == 14): warp-cooperative survivor lo3 scan + global atomicMax (token tl = blockIdx.y)
            const int32_t         tl   = it.by();
            const int32_t         t_ab = a.t_off + tl;
            const int32_t * const x0p  = a.xq + (int64_t) tl * k4;
            int32_t * const       s_xq = reinterpret_cast<int32_t *>(lds);
            for (int32_t i = tid; i < k4; i += NT) {
                s_xq[i] = x0p[i];
            }
            q4_sync(it);
            const float           thresh  = a.mm.y2[24 + t_ab];
            const int32_t         sum_pos = reinterpret_cast<const int32_t *>(a.mm.y2)[32 + t_ab];
            const int32_t         sum_neg = reinterpret_cast<const int32_t *>(a.mm.y2)[40 + t_ab];
            const float           xs_p    = a.x_scale[tl];
            const int32_t * const y_bi    = reinterpret_cast<const int32_t *>(a.mm.y) + (int64_t) t_ab * a.mm.ldy;
            uint64_t              w_best  = 0ull;
            const int32_t         nwg     = (int32_t) gridDim.x * 8;
            for (int32_t r_blk = (it.bx() * 8 + wid) * 32; r_blk < N; r_blk += nwg * 32) {
                const int32_t r    = r_blk + lane;
                int32_t       bi   = 0;
                float         sc   = 0.0f;
                bool          surv = false;
                if (r < N) {
                    bi                  = y_bi[r];
                    sc                  = xs_p * q4_f16_to_f32(s_row_ptr[r]);
                    const int64_t l_max = (sc >= 0.0f) ? (7ll * (int64_t) sum_pos) : (7ll * (int64_t) sum_neg);
                    const float   ub    = (float) ((int64_t) bi + l_max) * sc;
                    surv                = (ub + 1e-4f * fabsf(ub) + 1e-5f >= thresh);
                }
                uint32_t mask = __ballot_sync(0xffffffffu, surv);
                while (mask != 0u) {
                    const int              bit   = __ffs(mask) - 1;
                    mask                        &= (mask - 1u);
                    const int32_t          r_s   = r_blk + bit;
                    const int32_t          rp_s  = r0_base + r_s;
                    const int32_t          bi_s  = __shfl_sync(0xffffffffu, bi, bit);
                    const float            sc_s  = __shfl_sync(0xffffffffu, sc, bit);
                    const uint8_t * const  wp_l2 = lo2_plane + (uint64_t) rp_s * (uint64_t) (K >> 2);
                    const uint32_t * const wp_b2 =
                        reinterpret_cast<const uint32_t *>(b2_plane + (uint64_t) rp_s * (uint64_t) (K >> 3));
                    int32_t pl_a = 0;
                    for (int32_t k = lane * 32; k < K; k += 1024) {
                        const uint2    pl = *reinterpret_cast<const uint2 *>(wp_l2 + (k >> 2));
                        const uint32_t m2 = wp_b2[k >> 5];
                        const int4     xa = *reinterpret_cast<const int4 *>(s_xq + (k >> 2));
                        const int4     xb = *reinterpret_cast<const int4 *>(s_xq + ((k + 16) >> 2));
                        pl_a              = __dp4a((int32_t) (pl.x & 0x03030303u) | (q4k_v70_u4b1(m2) << 2), xa.x, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.x >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 4) << 2), xa.y, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.x >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 8) << 2), xa.z, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.x >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 12) << 2), xa.w, pl_a);
                        pl_a              = __dp4a((int32_t) (pl.y & 0x03030303u) | (q4k_v70_u4b1(m2 >> 16) << 2), xb.x, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.y >> 2) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 20) << 2), xb.y, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.y >> 4) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 24) << 2), xb.z, pl_a);
                        pl_a              = __dp4a((int32_t) ((pl.y >> 6) & 0x03030303u) | (q4k_v70_u4b1(m2 >> 28) << 2), xb.w, pl_a);
                    }
                    Q4_UNROLL for (int d = 16; d > 0; d >>= 1) {
                        pl_a += q4_shfl_xor(it, pl_a, d);
                    }
                    if (lane == 0) {
                        const float val = (float) (bi_s + pl_a) * sc_s;
                        if (!isfinite(val)) {
                            reinterpret_cast<int32_t *>(a.mm.y2)[16] = 1;
                        } else {
                            const uint64_t ky = q4k_v70_f32_argmax_key(val, r_s);
                            if (ky > w_best) {
                                w_best = ky;
                            }
                        }
                    }
                }
            }
            if (lane == 0 && w_best != 0ull) {
                atomicMax(reinterpret_cast<unsigned long long *>(a.mm.y2) + t_ab, (unsigned long long) w_best);
            }
            return;
        }
    }
    if constexpr (!FOLD && CODE == 6) {
        if (a.mm.n_lo == 11) {
            const int32_t                    k4        = K >> 2;
            const int32_t                    log_m0    = it.bx() * 128;
            const q4_fitq_slice_desc * const dp        = a.mm.w.fitq;
            const int32_t                    r0_base   = dp->row_block;
            const uint64_t                   b_hi4     = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 1);
            const uint64_t                   b_b3      = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 3);
            const uint64_t                   b_lo2     = (uint64_t) dp->raw_n_out * (uint64_t) (K >> 2);
            const uint8_t * const            hi4_plane = a.mm.w.data + dp->off_streams;
            const uint8_t * const            b3_plane  = hi4_plane + b_hi4;
            const uint8_t * const            lo2_plane = b3_plane + b_b3;
            const uint8_t * const            b2_plane  = lo2_plane + b_lo2;
            const uint16_t * const           s_row_ptr = reinterpret_cast<const uint16_t *>(a.mm.w.data + dp->off_s_row);
            if (a.gm <= 1) {
                q4k_v70_split_p8_multi<1>(it, a, hi4_plane, b3_plane, lo2_plane, b2_plane, s_row_ptr, r0_base, K, k4,
                                          log_m0, tid, wid, lane);
            } else {
                q4k_v70_split_p8_multi<4>(it, a, hi4_plane, b3_plane, lo2_plane, b2_plane, s_row_ptr, r0_base, K, k4,
                                          log_m0, tid, wid, lane);
            }
            return;
        }
    }
    const int32_t rr   = lane & 15;
    const int32_t kh   = lane >> 4;

    int32_t            mb       = 0;
    int32_t            col_base = 0;
    int32_t            col_n    = 0;
    int32_t            out_col0 = 0;
    const uint8_t *            base = nullptr;
    const q4_fitq_slice_desc * dp   = nullptr;

    if (a.grouped == 0) {
        const int32_t n_n = (a.t_count + 63) >> 6;
        const int32_t bid = it.bx();
        if (bid >= n_m * n_n) {
            return;
        }
        const int32_t gm        = a.gm > 0 ? a.gm : 1;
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
        dp                      = a.mm.w.fitq;
    } else {
        mb                = it.bx();
        const int32_t lti = it.by();
        if (mb >= n_m || lti >= a.t_count) {
            return;
        }
        const int32_t ti     = a.t_off + lti;
        const int32_t e      = a.mm.tiles[3 * ti + 0];
        const int32_t c0     = a.mm.tiles[3 * ti + 1];
        const int32_t nc     = a.mm.tiles[3 * ti + 2];
        const int32_t max_nc = (a.m_count == 128) ? 128 : 64;
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, max_nc)) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        dp       = a.mm.w.fitq + e;
        col_base = lti * (a.m_count == 128 ? 128 : 64);
        col_n    = nc;
        out_col0 = c0;
    }

    const int32_t log_m0 = mb * 128;
    if (base == nullptr || dp == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    if constexpr (CODE != -2) {
        if (dp->code != CODE) {
            return;
        }
    } else if (a.skip_code != -2 && dp->code == a.skip_code) {
        return;
    }
    const int32_t m_valid = (N - log_m0) < 128 ? (N - log_m0) : 128;
    const bool    wide    = (col_n > 64);
    const bool    narrow  = (col_n <= 32);
    const int32_t wm      = narrow ? (wid * 16) : ((wid >> 1) * 32);
    const int32_t wn      = wide ? ((wid & 1) * 64) : (narrow ? 0 : ((wid & 1) * 32));

    const uint64_t d_off_str = dp->off_streams;
    int32_t        my_raw_r0 = -1;
    {
        const int32_t lr = log_m0 + wid * 16;
        if (lr < N) {
            const int32_t         d_rb = dp->row_block;
            const int32_t * const rmap = dp->rows_map;
            const int32_t         lb   = (d_rb > 0) ? (lr / d_rb) : 0;
            const int32_t         rb   = (rmap != nullptr) ? rmap[lb] : lb;
            my_raw_r0                  = (d_rb > 0) ? (rb * d_rb + (lr - lb * d_rb)) : lr;
        }
    }

    const int32_t tok      = wide ? (tid >> 1) : (tid >> 2);
    const int32_t col8     = wide ? ((tid & 1) << 4) : ((tid & 3) << 3);
    int32_t       x_row_st = -1;
    if (tok < col_n) {
        if (a.grouped != 0 && a.k0_div > 0) {
            const int32_t rc = (a.mm.cols != nullptr) ? a.mm.cols[out_col0 + tok] : -1;
            if (rc >= 0 && rc < a.mm.T) x_row_st = rc / a.k0_div;
        } else {
            x_row_st = col_base + tok;
        }
    }
    const int32_t * const x_base =
        (x_row_st >= 0) ? (a.xq + (int64_t) x_row_st * (int64_t) (K >> 2) + (col8 >> 2)) : nullptr;

    __half * const ws_lds = reinterpret_cast<__half *>(lds);
    __half * const xh_lds = ws_lds + 2 * (128 * 32);

    const int32_t n_kt      = K >> 4;
    const int32_t n_k32     = (K + 31) >> 5;
    const int32_t code      = (CODE != -2) ? CODE : dp->code;
    const int32_t tb        = (code >= 0) ? (q4k_fitq_tile_words(code) * 4) : 0;
    const int32_t a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int32_t b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const bool    col1_on   = (wn + 16 < col_n);
    const int32_t d_r_base  = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int32_t d_c_base  = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    const int32_t r_base    = lane << 2;

    float c[2][4][8];
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            Q4_UNROLL for (int e = 0; e < 8; ++e) {
                c[i][j][e] = 0.0f;
            }
        }
    }

    q4k_fitq_tc_v70_bn64_kloop<FOLD, CODE>(it, K, n_kt, n_k32, code, tb, base, d_off_str, my_raw_r0, x_base, tok,
                                           col8, wid, rr, kh, wm, wn, a_row_off, b_row_off, narrow, col1_on, wide,
                                           col_n, m_valid, d_r_base, d_c_base, r_base, a, log_m0, N, col_base,
                                           out_col0, ws_lds, xh_lds, c);
    q4_sync(it);

    int32_t ep_strip_raw_r0 = -1;
    {
        const int32_t lr = log_m0 + (lane >> 2) * 16;
        if (lr < N) {
            const int32_t         d_rb = dp->row_block;
            const int32_t * const rmap = dp->rows_map;
            const int32_t         lb   = (d_rb > 0) ? (lr / d_rb) : 0;
            const int32_t         rb   = (rmap != nullptr) ? rmap[lb] : lb;
            ep_strip_raw_r0            = (d_rb > 0) ? (rb * d_rb + (lr - lb * d_rb)) : lr;
        }
    }
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + dp->off_s_row);
    const int32_t          rr_in_st  = (lane & 3) << 2;
    const int32_t          raw_base  = ep_strip_raw_r0 >= 0 ? (ep_strip_raw_r0 + rr_in_st) : -1;
    float                  sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f, sr3 = 0.0f;
    if (raw_base >= 0) {
        if (r_base + 0 < m_valid) sr0 = q4_f16_to_f32(s_row_ptr[raw_base + 0]);
        if (r_base + 1 < m_valid) sr1 = q4_f16_to_f32(s_row_ptr[raw_base + 1]);
        if (r_base + 2 < m_valid) sr2 = q4_f16_to_f32(s_row_ptr[raw_base + 2]);
        if (r_base + 3 < m_valid) sr3 = q4_f16_to_f32(s_row_ptr[raw_base + 3]);
    }
    const bool             is_plain  = (code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) dp->centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : dp->unit;
    const bool             fused_128 = (a.direct_out != 0 && dp->rot_out == 128 && m_valid == 128);
    const uint32_t * const out_signs =
        (fused_128 && dp->off_out_signs != UINT64_MAX)
            ? reinterpret_cast<const uint32_t *>(base + dp->off_out_signs)
            : nullptr;
    uint32_t sign_mask = 0u;
    if (out_signs != nullptr && raw_base >= 0) {
        sign_mask = (out_signs[raw_base >> 5] >> (raw_base & 31)) & 0xFu;
    }

    int32_t * const c_lds      = reinterpret_cast<int32_t *>(lds);
    const bool      has_folded = FOLD && (n_k32 > 32);
    const int       n_halves   = wide ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        if (wide) {
            if ((wid & 1) == half) {
                Q4_UNROLL for (int i = 0; i < 2; ++i) {
                    Q4_UNROLL for (int j = 0; j < 4; ++j) {
                        const int32_t r0 = wm + i * 16 + d_r_base;
                        const int32_t c0 = j * 16 + d_c_base;
                        c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                        c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                        c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                        c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                        c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                        c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                        c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                        c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                    }
                }
            }
        } else {
            Q4_UNROLL for (int i = 0; i < 2; ++i) {
                if (i == 0 || !narrow) {
                    Q4_UNROLL for (int j = 0; j < 2; ++j) {
                        if (j == 0 || col1_on) {
                            const int32_t r0 = wm + i * 16 + d_r_base;
                            const int32_t c0 = wn + j * 16 + d_c_base;
                            c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                            c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                            c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                            c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                            c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                            c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                            c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                            c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                        }
                    }
                }
            }
        }
        q4_sync(it);

        const int32_t h_off = half * 64;
        const int32_t h_n   = (col_n - h_off) < 64 ? (col_n - h_off) : 64;
        for (int32_t t = wid; t < h_n; t += 8) {
            const int32_t t_abs = h_off + t;
            int4          dv    = *reinterpret_cast<const int4 *>(c_lds + t * 128 + r_base);
            if (has_folded) {
                const int32_t * prev_p = nullptr;
                if (a.direct_out != 0) {
                    const int32_t oc = out_col0 + t_abs;
                    if (oc < 0 || oc >= a.mm.T) {
                        continue;
                    }
                    const int32_t ct = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
                    if (ct < 0 || ct >= a.mm.T) {
                        continue;
                    }
                    prev_p = reinterpret_cast<const int32_t *>(a.mm.y) + (int64_t) ct * a.mm.ldy + log_m0 + r_base;
                } else {
                    prev_p = reinterpret_cast<const int32_t *>(a.part_f32) + (int64_t) (col_base + t_abs) * N + log_m0 + r_base;
                }
                if (r_base + 3 < m_valid && (((uintptr_t) prev_p) & 15u) == 0u) {
                    const int4 prev = *reinterpret_cast<const int4 *>(prev_p);
                    dv.x += prev.x;
                    dv.y += prev.y;
                    dv.z += prev.z;
                    dv.w += prev.w;
                } else {
                    if (r_base + 0 < m_valid) dv.x += prev_p[0];
                    if (r_base + 1 < m_valid) dv.y += prev_p[1];
                    if (r_base + 2 < m_valid) dv.z += prev_p[2];
                    if (r_base + 3 < m_valid) dv.w += prev_p[3];
                }
            }
            int32_t x_idx = col_base + t_abs;
            if (a.grouped != 0 && a.k0_div > 0) {
                const int32_t rc = (a.mm.cols != nullptr) ? a.mm.cols[out_col0 + t_abs] : -1;
                if (rc < 0 || rc >= a.mm.T) {
                    continue;
                }
                x_idx = rc / a.k0_div;
            }
            const float   xs     = a.x_scale[x_idx];
            const float   xsum_f = (float) a.x_sum[x_idx];
            const float   us     = unit * xs;
            const float   bias   = centre_s8 * xsum_f;

            float v0, v1, v2, v3;
            q4k_fitq_epi_128_warp32(it, lane, dv.x, dv.y, dv.z, dv.w, bias, us, sr0, sr1, sr2, sr3,
                                    fused_128, sign_mask, v0, v1, v2, v3);

            if (fused_128) {
                const int32_t oc = out_col0 + t_abs;
                if (a.mm.epi == q4_epi_bf16) {
                    q4k_fitq_store_epi4_bf16(a.mm, log_m0 + r_base, oc, v0, v1, v2, v3);
                } else if (a.mm.epi == q4_epi_none) {
                    if (oc < 0 || oc >= a.mm.T) {
                        continue;
                    }
                    const int32_t ct  = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
                    if (ct < 0 || ct >= a.mm.T) {
                        continue;
                    }
                    float *       dst = a.mm.y + (int64_t) ct * a.mm.ldy + log_m0 + r_base;
                    if ((((uintptr_t) dst) & 15u) == 0u) {
                        *reinterpret_cast<float4 *>(dst) = make_float4(v0, v1, v2, v3);
                    } else {
                        dst[0] = v0;
                        dst[1] = v1;
                        dst[2] = v2;
                        dst[3] = v3;
                    }
                } else {
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
                }
            } else if (a.direct_out != 0) {
                const int32_t oc = out_col0 + t_abs;
                if (a.mm.epi == q4_epi_bf16 && r_base + 3 < m_valid) {
                    q4k_fitq_store_epi4_bf16(a.mm, log_m0 + r_base, oc, v0, v1, v2, v3);
                } else {
                    if (r_base + 0 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                    if (r_base + 1 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                    if (r_base + 2 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                    if (r_base + 3 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
                }
            } else {
                float * dst = a.part_f32 + (int64_t) (col_base + t_abs) * N + log_m0 + r_base;
                if (r_base + 0 < m_valid) dst[0] = v0;
                if (r_base + 1 < m_valid) dst[1] = v1;
                if (r_base + 2 < m_valid) dst[2] = v2;
                if (r_base + 3 < m_valid) dst[3] = v3;
            }
        }
        if (half + 1 < n_halves) {
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Standalone Volta weight pre-dequantizer: decodes compressed FITQ lattice weights ONCE into logical-row-order
// with zero decode ALU inside the inner GEMM loop. Grid: (ceil(n_rows/128), K/32, 1), NT=256 (0 SMEM, 0 barriers).
template <int NT>
Q4_DEV void q4k_fitq_v70_deq_w_f16_impl(const q4_item & it, const q4a_fitq_v70_deq_w & a) {
    static_assert(NT == 256, "q4k_fitq_v70_deq_w_f16: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t rr    = lane & 15;
    const int32_t kh    = lane >> 4;
    const int32_t N     = a.w.n_out;
    const int32_t K     = a.w.n_in;
    const int32_t loc_r0 = it.bx() * 128 + wid * 16;
    const int32_t log_r0 = a.row_off + loc_r0;
    const int32_t k0     = it.by() * 32;
    if (loc_r0 >= a.n_rows || log_r0 >= N || k0 >= K) {
        return;
    }
    const q4_fitq_slice_desc * const dp = a.w.fitq;
    const uint8_t * const            base = a.w.data;
    const int32_t                    d_rb = dp->row_block;
    const int32_t * const            rmap = dp->rows_map;
    const int32_t                    lb   = (d_rb > 0) ? (log_r0 / d_rb) : 0;
    const int32_t                    rb   = (rmap != nullptr) ? rmap[lb] : lb;
    const int32_t                    raw_r0 = (d_rb > 0) ? (rb * d_rb + (log_r0 - lb * d_rb)) : log_r0;
    const int32_t                    code = dp->code;
    const int32_t                    tb   = (code >= 0) ? (q4k_fitq_tile_words(code) * 4) : 0;
    const int32_t                    n_kt = K >> 4;
    const int32_t                    kt   = (k0 >> 4) + kh;
    uint32_t                         r0, r1, r2, r3;
    q4k_fitq_v70_prefetch_tile(code, tb, base, dp->off_streams, K, n_kt, raw_r0, kt, rr, r0, r1, r2, r3);
    const int32_t hb = kh << 4;
    uint32_t      q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    if (code >= 4) {
        const uint32_t c1  = r0;
        const uint32_t c0  = q4_shfl(it, c1, hb | ((rr - 1) & 15));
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
        if (code == 4) {
            q0 = cv0 + 4u * (r1 & 0x03030303u);
            q1 = cv1 + 4u * ((r1 >> 2) & 0x03030303u);
            q2 = cv2 + 4u * ((r1 >> 4) & 0x03030303u);
            q3 = cv3 + 4u * ((r1 >> 6) & 0x03030303u);
        } else if (code == 5) {
            auto pick24 = [&](int32_t idx) -> uint32_t {
                const uint32_t lo = q4_shfl(it, r1, hb | (idx & 15));
                const uint32_t hi = q4_shfl(it, r2, hb | (idx & 7));
                return idx < 16 ? lo : hi;
            };
            const int32_t  fb = 3 * (rr >> 1);
            const uint32_t u0 = pick24(fb + 0);
            const uint32_t u1 = pick24(fb + 1);
            const uint32_t u2 = pick24(fb + 2);
            uint32_t       f0, f1, f2, f3;
            if ((rr & 1) == 0) {
                f0 = u0 & 0x07070707u;
                f1 = (u0 >> 3) & 0x07070707u;
                f2 = u1 & 0x07070707u;
                f3 = (u1 >> 3) & 0x07070707u;
            } else {
                f0 = u2 & 0x07070707u;
                f1 = (u2 >> 3) & 0x07070707u;
                f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * f0;
            q1 = 4u * cv1 + 7u * f1;
            q2 = 4u * cv2 + 7u * f2;
            q3 = 4u * cv3 + 7u * f3;
        } else {
            q0 = 4u * cv0 + 3u * (r1 & 0x0F0F0F0Fu);
            q1 = 4u * cv1 + 3u * ((r1 >> 4) & 0x0F0F0F0Fu);
            q2 = 4u * cv2 + 3u * (r2 & 0x0F0F0F0Fu);
            q3 = 4u * cv3 + 3u * ((r2 >> 4) & 0x0F0F0F0Fu);
        }
    } else if (code == 3) {
        const int32_t  s0  = rr == 0 ? 366 : (24 * rr - 18);
        const int32_t  wi  = s0 >> 5;
        const int32_t  bo  = s0 & 31;
        const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
        const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
        const uint32_t w0  = q4_shfl(it, r0, hb | wi);
        const uint32_t w1  = q4_shfl(it, r0, hb | w1i);
        const uint32_t w2  = q4_shfl(it, r0, hb | w2i);
        const uint32_t p0  = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
        const uint32_t p1  = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
        const uint32_t x0  = p0 >> 8;
        const uint32_t x1  = ((p0 << 6) | (p1 >> 26)) >> 8;
        const uint32_t x2  = ((p0 << 12) | (p1 >> 20)) >> 8;
        const uint32_t x3  = ((p0 << 18) | (p1 >> 14)) >> 8;
        const uint32_t a0  = x0 * 0xA4B0A0D3u;
        const uint32_t a1  = x1 * 0x56A38BFBu;
        const uint32_t a2  = x2 * 0x67BC822Du;
        const uint32_t a3  = x3 * 0xED744423u;
        q0                 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (r1 & 0x03030303u);
        q1                 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 2) & 0x03030303u);
        q2                 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 4) & 0x03030303u);
        q3                 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 6) & 0x03030303u);
    } else if (code >= 0) {
        uint32_t x0, x1, x2, x3;
        if (code == 0) {
            const uint32_t c1 = r0;
            const uint32_t c0 = q4_shfl(it, c1, hb | ((rr - 1) & 15));
            x0                = (c0 << 8) | (c1 >> 24);
            x1                = (c0 << 16) | (c1 >> 16);
            x2                = (c0 << 24) | (c1 >> 8);
            x3                = c1;
        } else {
            const int32_t nw  = (code == 2) ? 24 : 20;
            const int32_t s0  = (code == 2) ? (rr == 0 ? 748 : (48 * rr - 20)) : (rr == 0 ? 618 : (40 * rr - 22));
            const int32_t wi  = s0 >> 5;
            const int32_t bo  = s0 & 31;
            const int32_t w1i = wi + 1 < nw ? wi + 1 : 0;
            const int32_t w2i = wi + 2 < nw ? wi + 2 : (wi + 2 - nw);
            auto pick = [&](int32_t idx) -> uint32_t {
                const uint32_t lo = q4_shfl(it, r0, hb | (idx & 15));
                const uint32_t hi = q4_shfl(it, r1, hb | (idx & 7));
                return idx < 16 ? lo : hi;
            };
            const uint32_t w0 = pick(wi);
            const uint32_t w1 = pick(w1i);
            const uint32_t w2 = pick(w2i);
            const uint32_t p0 = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
            const uint32_t p1 = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
            if (code == 2) {
                const uint32_t p2 = w2 << bo;
                x0                = p0;
                x1                = (p0 << 12) | (p1 >> 20);
                x2                = (p0 << 24) | (p1 >> 8);
                x3                = (p1 << 4) | (p2 >> 28);
            } else {
                x0 = p0;
                x1 = (p0 << 10) | (p1 >> 22);
                x2 = (p0 << 20) | (p1 >> 12);
                x3 = (p0 << 30) | (p1 >> 2);
            }
        }
        const uint32_t m0 = x0 * 0x229C08B7u;
        const uint32_t m1 = x1 * 0x1721C301u;
        const uint32_t m2 = x2 * 0x1CBE79B1u;
        const uint32_t m3 = x3 * 0xEF93FDEDu;
        q0                = (m0 & 0x87878787u) * 0x11u + m0;
        q1                = (m1 & 0x87878787u) * 0x11u + m1;
        q2                = (m2 & 0x87878787u) * 0x11u + m2;
        q3                = (m3 & 0x87878787u) * 0x11u + m3;
    } else {
        q0 = r0;
        q1 = r1;
        q2 = r2;
        q3 = r3;
    }
    if (loc_r0 + rr < a.n_rows && log_r0 + rr < N && kt < n_kt) {
        uint16_t * dst_p = a.dst + (int64_t) (loc_r0 + rr) * K + k0 + kh * 16;
        *reinterpret_cast<uint4 *>(dst_p + 0) = q4k_fitq_u8x8_to_h8(q0, q1);
        *reinterpret_cast<uint4 *>(dst_p + 8) = q4k_fitq_u8x8_to_h8(q2, q3);
    }
#else
    (void) it;
    (void) a;
#endif
}

// Volta native HMMA.884 kernel for BM=128, BN=128, BK=32, NT=256 (8 warps, 32 KiB SMEM, 2x weight reuse).
// Dense mode (grouped == 0) with in-register int32 folding (zero fold_buf traffic) and optional PREDEQ mode
// reading pre-dequantized logical-row FP16 weights (zero decode ALU inside the inner GEMM loop).
template <int NT, bool FOLD = true, bool PREDEQ = false>
Q4_DEV void q4k_fitq_tc_v70_bn128_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_tc_f16 & a) {
    static_assert(NT == 256, "q4k_fitq_tc_v70_bn128: requires NT == 256 (8 warps)");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int32_t N       = a.mm.w.n_out;
    const int32_t K       = a.mm.w.n_in;
    const int32_t m_off   = PREDEQ ? a.m_off : 0;
    const int32_t m_rows  = (PREDEQ && a.m_count > 0) ? a.m_count : N;
    const int32_t n_m     = (m_rows + 127) >> 7;
    const int32_t n_n     = (a.t_count + 127) >> 7;
    const int32_t bid     = it.bx();
    if (bid >= n_m * n_n) {
        return;
    }
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t rr   = lane & 15;
    const int32_t kh   = lane >> 4;
    const int32_t wm   = (wid >> 1) * 32;
    const int32_t wn   = (wid & 1) * 64;

    const int32_t gm        = a.gm > 0 ? a.gm : 1;
    const int32_t grp_tiles = gm * n_n;
    const int32_t grp       = bid / grp_tiles;
    const int32_t first_m   = grp * gm;
    const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
    const int32_t rem       = bid - grp * grp_tiles;
    const int32_t mb        = first_m + (rem % gm_cur);
    const int32_t nb        = rem / gm_cur;
    const int32_t col_base  = nb * 128;
    const int32_t col_n     = (a.t_count - col_base) < 128 ? (a.t_count - col_base) : 128;
    const int32_t out_col0  = a.t_off + col_base;
    const uint8_t * const            base   = a.mm.w.data;
    const q4_fitq_slice_desc * const dp     = a.mm.w.fitq;
    const int32_t                    loc_m0 = mb * 128;
    const int32_t                    log_m0 = m_off + loc_m0;
    if (base == nullptr || dp == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    const int32_t m_valid = (N - log_m0) < 128 ? (N - log_m0) : 128;

    const int32_t         d_row_block = dp->row_block;
    const int32_t * const d_rows_map  = dp->rows_map;
    const uint64_t        d_off_str   = dp->off_streams;
    auto strip_raw_r0 = [&](int32_t st) -> int32_t {
        const int32_t lr = log_m0 + st * 16;
        if (lr >= N) {
            return -1;
        }
        const int32_t lb = (d_row_block > 0) ? (lr / d_row_block) : 0;
        const int32_t rb = (d_rows_map != nullptr) ? d_rows_map[lb] : lb;
        return (d_row_block > 0) ? (rb * d_row_block + (lr - lb * d_row_block)) : lr;
    };
    const int32_t my_raw_r0 = PREDEQ ? 0 : strip_raw_r0(wid);

    const int32_t tok   = tid >> 1;          // 0..127
    const int32_t col16 = (tid & 1) << 4;    // 0 or 16
    const int32_t * const x_base =
        (tok < col_n) ? (a.xq + (int64_t) (col_base + tok) * (int64_t) (K >> 2) + (col16 >> 2)) : nullptr;
    const uint16_t * const wf_base =
        (PREDEQ && tok < m_valid) ? (a.w_f16 + (int64_t) (loc_m0 + tok) * K + col16) : nullptr;

    __half * const ws_lds = reinterpret_cast<__half *>(lds);
    __half * const xh_lds = ws_lds + 2 * (128 * 32);

    const int32_t n_kt      = K >> 4;
    const int32_t n_k32     = (K + 31) >> 5;
    const int32_t code      = dp->code;
    const int32_t tb        = (code >= 0) ? (q4k_fitq_tile_words(code) * 4) : 0;
    const int32_t a_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int32_t b_row_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const bool    warp_on   = (wn < col_n);

    float c[2][4][8];
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            Q4_UNROLL for (int e = 0; e < 8; ++e) {
                c[i][j][e] = 0.0f;
            }
        }
    }

    const int32_t   d_r_base = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int32_t   d_c_base = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    int32_t * const c_lds    = reinterpret_cast<int32_t *>(lds);  // 64 * 128 * 4 = 32 KiB
    const int32_t   r_base   = lane << 2;
    const int       n_halves = (col_n > 64) ? 2 : 1;
    auto fold_ptr = [&](int32_t t_abs) -> int32_t * {
        if (a.direct_out != 0) {
            const int32_t oc = out_col0 + t_abs;
            if (oc < 0 || oc >= a.mm.T) {
                return nullptr;
            }
            const int32_t ct = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
            if (ct < 0 || ct >= a.mm.T) {
                return nullptr;
            }
            return reinterpret_cast<int32_t *>(a.mm.y) + (int64_t) ct * a.mm.ldy + log_m0;
        }
        return reinterpret_cast<int32_t *>(a.part_f32) + (int64_t) (col_base + t_abs) * N + log_m0;
    };

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    auto store_x = [&](int buf, int32_t k_abs, uint4 xv) {
        __half * const xh_b = xh_lds + buf * (128 * 32);
        const bool     xok  = (x_base != nullptr && (k_abs + col16) < K);
        *reinterpret_cast<uint4 *>(xh_b + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 0)) =
            xok ? q4k_fitq_u8x8_to_h8(xv.x ^ 0x80808080u, xv.y ^ 0x80808080u) : zero4;
        *reinterpret_cast<uint4 *>(xh_b + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 1)) =
            xok ? q4k_fitq_u8x8_to_h8(xv.z ^ 0x80808080u, xv.w ^ 0x80808080u) : zero4;
    };

    if constexpr (PREDEQ) {
        const bool  wok = (wf_base != nullptr && col16 < K);
        const uint4 w0  = wok ? *reinterpret_cast<const uint4 *>(wf_base + 0) : zero4;
        const uint4 w1  = wok ? *reinterpret_cast<const uint4 *>(wf_base + 8) : zero4;
        const uint4 xv  = (x_base != nullptr && col16 < K) ? *reinterpret_cast<const uint4 *>(x_base) : zero4;
        *reinterpret_cast<uint4 *>(ws_lds + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 0)) = w0;
        *reinterpret_cast<uint4 *>(ws_lds + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 1)) = w1;
        store_x(0, 0, xv);
    } else {
        uint32_t r0, r1, r2, r3;
        q4k_fitq_v70_prefetch_tile(code, tb, base, d_off_str, K, n_kt, my_raw_r0, kh, rr, r0, r1, r2, r3);
        const uint4 xv = (x_base != nullptr && col16 < K) ? *reinterpret_cast<const uint4 *>(x_base) : zero4;
        q4k_fitq_v70_decode_store(it, code, my_raw_r0 >= 0 && kh < n_kt, rr, kh, r0, r1, r2, r3, ws_lds, wid * 16 + rr);
        store_x(0, 0, xv);
    }
    q4_sync(it);

    for (int32_t ks = 0; ks < n_k32; ++ks) {
        const int      cur    = ks & 1;
        const int      nxt    = cur ^ 1;
        const __half * ws_cur = ws_lds + cur * (128 * 32);
        const __half * xh_cur = xh_lds + cur * (128 * 32);

        uint4         w0_n   = zero4, w1_n = zero4;
        uint32_t      r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        uint4         xv_n   = zero4;
        const int32_t k_nxt  = (ks + 1) * 32;
        const int32_t kt_nxt = (ks + 1) * 2 + kh;
        if (ks + 1 < n_k32) {
            if constexpr (PREDEQ) {
                if (wf_base != nullptr && (k_nxt + col16) < K) {
                    w0_n = *reinterpret_cast<const uint4 *>(wf_base + k_nxt + 0);
                    w1_n = *reinterpret_cast<const uint4 *>(wf_base + k_nxt + 8);
                }
            } else {
                q4k_fitq_v70_prefetch_tile(code, tb, base, d_off_str, K, n_kt, my_raw_r0, kt_nxt, rr, r0, r1, r2, r3);
            }
            if (x_base != nullptr && (k_nxt + col16) < K) {
                xv_n = *reinterpret_cast<const uint4 *>(x_base + (k_nxt >> 2));
            }
        }

        if (warp_on) {
            #pragma unroll 1
            for (int kc = 0; kc < 4; ++kc) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 0 + a_row_off, kc));
                const uint4 a1 = *reinterpret_cast<const uint4 *>(ws_cur + q4k_fitq_v70_swz32(wm + 16 + a_row_off, kc));
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const uint4 bj = *reinterpret_cast<const uint4 *>(xh_cur + q4k_fitq_v70_swz32(wn + j * 16 + b_row_off, kc));
                    q4k_fitq_v70_mma884(c[0][j][0], c[0][j][1], c[0][j][2], c[0][j][3], c[0][j][4], c[0][j][5], c[0][j][6], c[0][j][7], a0.x, a0.y, bj.x, bj.y);
                    q4k_fitq_v70_mma884(c[1][j][0], c[1][j][1], c[1][j][2], c[1][j][3], c[1][j][4], c[1][j][5], c[1][j][6], c[1][j][7], a1.x, a1.y, bj.x, bj.y);
                    q4k_fitq_v70_mma884(c[0][j][0], c[0][j][1], c[0][j][2], c[0][j][3], c[0][j][4], c[0][j][5], c[0][j][6], c[0][j][7], a0.z, a0.w, bj.z, bj.w);
                    q4k_fitq_v70_mma884(c[1][j][0], c[1][j][1], c[1][j][2], c[1][j][3], c[1][j][4], c[1][j][5], c[1][j][6], c[1][j][7], a1.z, a1.w, bj.z, bj.w);
                }
            }
        }

        if constexpr (FOLD) {
            if (((ks + 1) & 31) == 0 && ks + 1 < n_k32) {
                const bool first_fold = (ks == 31);
                q4_sync(it);
                for (int half = 0; half < n_halves; ++half) {
                    if ((wid & 1) == half && warp_on) {
                        Q4_UNROLL for (int i = 0; i < 2; ++i) {
                            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                                const int32_t r0 = wm + i * 16 + d_r_base;
                                const int32_t c0 = j * 16 + d_c_base;
                                c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                                c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                                c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                                c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                                c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                                c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                                c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                                c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                                Q4_UNROLL for (int e = 0; e < 8; ++e) {
                                    c[i][j][e] = 0.0f;
                                }
                            }
                        }
                    }
                    q4_sync(it);
                    const int32_t h_off = half * 64;
                    const int32_t h_n   = (col_n - h_off) < 64 ? (col_n - h_off) : 64;
                    for (int32_t t = wid; t < h_n; t += 8) {
                        int32_t * const row_dst = fold_ptr(h_off + t);
                        if (row_dst == nullptr) {
                            continue;
                        }
                        int4      dv  = *reinterpret_cast<const int4 *>(c_lds + t * 128 + r_base);
                        int32_t * dst = row_dst + r_base;
                        if (r_base + 3 < m_valid && (((uintptr_t) dst) & 15u) == 0u) {
                            if (!first_fold) {
                                const int4 prev = *reinterpret_cast<const int4 *>(dst);
                                dv.x += prev.x;
                                dv.y += prev.y;
                                dv.z += prev.z;
                                dv.w += prev.w;
                            }
                            *reinterpret_cast<int4 *>(dst) = dv;
                        } else {
                            if (r_base + 0 < m_valid) dst[0] = first_fold ? dv.x : (dst[0] + dv.x);
                            if (r_base + 1 < m_valid) dst[1] = first_fold ? dv.y : (dst[1] + dv.y);
                            if (r_base + 2 < m_valid) dst[2] = first_fold ? dv.z : (dst[2] + dv.z);
                            if (r_base + 3 < m_valid) dst[3] = first_fold ? dv.w : (dst[3] + dv.w);
                        }
                    }
                    q4_sync(it);
                }
            }
        }

        if (ks + 1 < n_k32) {
            __half * const ws_b = ws_lds + nxt * (128 * 32);
            if constexpr (PREDEQ) {
                *reinterpret_cast<uint4 *>(ws_b + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 0)) = w0_n;
                *reinterpret_cast<uint4 *>(ws_b + q4k_fitq_v70_swz32(tok, (col16 >> 3) + 1)) = w1_n;
            } else {
                q4k_fitq_v70_decode_store(it, code, my_raw_r0 >= 0 && kt_nxt < n_kt, rr, kh, r0, r1, r2, r3, ws_b,
                                          wid * 16 + rr);
            }
            store_x(nxt, k_nxt, xv_n);
            q4_sync(it);
        }
    }
    q4_sync(it);

    const int32_t          ep_strip_raw_r0 = strip_raw_r0(lane >> 2);
    const uint16_t * const s_row_ptr       = reinterpret_cast<const uint16_t *>(base + dp->off_s_row);
    const int32_t          rr_in_st        = (lane & 3) << 2;
    const int32_t          raw_base        = ep_strip_raw_r0 >= 0 ? (ep_strip_raw_r0 + rr_in_st) : -1;
    float                  sr0 = 0.0f, sr1 = 0.0f, sr2 = 0.0f, sr3 = 0.0f;
    if (raw_base >= 0) {
        if (r_base + 0 < m_valid) sr0 = q4_f16_to_f32(s_row_ptr[raw_base + 0]);
        if (r_base + 1 < m_valid) sr1 = q4_f16_to_f32(s_row_ptr[raw_base + 1]);
        if (r_base + 2 < m_valid) sr2 = q4_f16_to_f32(s_row_ptr[raw_base + 2]);
        if (r_base + 3 < m_valid) sr3 = q4_f16_to_f32(s_row_ptr[raw_base + 3]);
    }
    const bool             is_plain  = (code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) dp->centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : dp->unit;
    const bool             fused_128 = (a.direct_out != 0 && dp->rot_out == 128 && m_valid == 128);
    const uint32_t * const out_signs =
        (fused_128 && dp->off_out_signs != UINT64_MAX)
            ? reinterpret_cast<const uint32_t *>(base + dp->off_out_signs)
            : nullptr;
    uint32_t sign_mask = 0u;
    if (out_signs != nullptr && raw_base >= 0) {
        sign_mask = (out_signs[raw_base >> 5] >> (raw_base & 31)) & 0xFu;
    }

    const bool has_folded = FOLD && (n_k32 > 32);
    for (int half = 0; half < n_halves; ++half) {
        if ((wid & 1) == half && warp_on) {
            Q4_UNROLL for (int i = 0; i < 2; ++i) {
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    const int32_t r0 = wm + i * 16 + d_r_base;
                    const int32_t c0 = j * 16 + d_c_base;
                    c_lds[(c0 + 0) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][0]);
                    c_lds[(c0 + 1) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][1]);
                    c_lds[(c0 + 0) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][2]);
                    c_lds[(c0 + 1) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][3]);
                    c_lds[(c0 + 4) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][4]);
                    c_lds[(c0 + 5) * 128 + (r0 + 0)] = __float2int_rn(c[i][j][5]);
                    c_lds[(c0 + 4) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][6]);
                    c_lds[(c0 + 5) * 128 + (r0 + 2)] = __float2int_rn(c[i][j][7]);
                }
            }
        }
        q4_sync(it);

        const int32_t h_off = half * 64;
        const int32_t h_n   = (col_n - h_off) < 64 ? (col_n - h_off) : 64;
        for (int32_t t = wid; t < h_n; t += 8) {
            const int32_t t_abs = h_off + t;
            int4          dv    = *reinterpret_cast<const int4 *>(c_lds + t * 128 + r_base);
            if (has_folded) {
                const int32_t * const row_prev = fold_ptr(t_abs);
                if (row_prev == nullptr) {
                    continue;
                }
                const int32_t * prev_p = row_prev + r_base;
                if (r_base + 3 < m_valid && (((uintptr_t) prev_p) & 15u) == 0u) {
                    const int4 prev = *reinterpret_cast<const int4 *>(prev_p);
                    dv.x += prev.x;
                    dv.y += prev.y;
                    dv.z += prev.z;
                    dv.w += prev.w;
                } else {
                    if (r_base + 0 < m_valid) dv.x += prev_p[0];
                    if (r_base + 1 < m_valid) dv.y += prev_p[1];
                    if (r_base + 2 < m_valid) dv.z += prev_p[2];
                    if (r_base + 3 < m_valid) dv.w += prev_p[3];
                }
            }
            const float   xs     = a.x_scale[col_base + t_abs];
            const float   xsum_f = (float) a.x_sum[col_base + t_abs];
            const float   us     = unit * xs;
            const float   bias   = centre_s8 * xsum_f;

            float v0, v1, v2, v3;
            q4k_fitq_epi_128_warp32(it, lane, dv.x, dv.y, dv.z, dv.w, bias, us, sr0, sr1, sr2, sr3,
                                    fused_128, sign_mask, v0, v1, v2, v3);

            if (fused_128) {
                const int32_t oc = out_col0 + t_abs;
                if (a.mm.epi == q4_epi_none) {
                    if (oc < 0 || oc >= a.mm.T) {
                        continue;
                    }
                    const int32_t ct  = (a.mm.cols != nullptr) ? a.mm.cols[oc] : oc;
                    if (ct < 0 || ct >= a.mm.T) {
                        continue;
                    }
                    float *       dst = a.mm.y + (int64_t) ct * a.mm.ldy + log_m0 + r_base;
                    if ((((uintptr_t) dst) & 15u) == 0u) {
                        *reinterpret_cast<float4 *>(dst) = make_float4(v0, v1, v2, v3);
                    } else {
                        dst[0] = v0;
                        dst[1] = v1;
                        dst[2] = v2;
                        dst[3] = v3;
                    }
                } else {
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                    q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
                }
            } else if (a.direct_out != 0) {
                const int32_t oc = out_col0 + t_abs;
                if (r_base + 0 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
                if (r_base + 1 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
                if (r_base + 2 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
                if (r_base + 3 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
            } else {
                float * dst = a.part_f32 + (int64_t) (col_base + t_abs) * N + log_m0 + r_base;
                if (r_base + 0 < m_valid) dst[0] = v0;
                if (r_base + 1 < m_valid) dst[1] = v1;
                if (r_base + 2 < m_valid) dst[2] = v2;
                if (r_base + 3 < m_valid) dst[3] = v3;
            }
        }
        if (half + 1 < n_halves) {
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
