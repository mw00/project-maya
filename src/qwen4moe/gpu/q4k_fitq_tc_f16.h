// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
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
#    include <cuda_fp16.h>
#    include <mma.h>
#endif

struct q4a_fitq_tc_f16 {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *   x_scale    = nullptr;  // per-row activation scale [rows]
    const int32_t * x_sum      = nullptr;  // per-row exact int32 sum of int8 xq [rows]
    float *         part_f32   = nullptr;  // pre-FWHT float output [rows][N] (only when rot_out != 1 && rot_out != 128)
    int32_t         t_off      = 0;        // starting token (mode 0) or tile offset (mode 1)
    int32_t         t_count    = 0;        // tokens in chunk (mode 0) or tiles in batch (mode 1)
    int32_t         gm         = 4;        // L2-scaled M-swizzle group width (mode 0)
    int32_t         grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out = 0;        // 1 when epilogue (rot_out <= 1 or rot_out == 128) is fused in
};

constexpr int q4k_fitq_tc_nt = 256;  // 8 warps = 4x2 warp grid covering BM=128 x BN=64
constexpr int q4k_fitq_tc_bm = 128;
constexpr int q4k_fitq_tc_bn = 64;
constexpr int q4k_fitq_tc_bk = 64;

Q4_HD size_t q4k_fitq_tc_f16_lds_str(int32_t str) {
    // Double-buffered K-loop: 2 * (128*str + 64*str) * 2 B (49152 B for str=64, 55296 B for str=72).
    // Epilogue uses float c_lds[64][128] (32 KiB) + int16 lo_lds[64][128] (16 KiB) = 48 KiB <= lds.
    return (size_t) (2 * (128 + 64) * str) * 2u;
}

Q4_HD size_t q4k_fitq_tc_f16_lds() {
    return q4k_fitq_tc_f16_lds_str(64);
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

// L2-scaled CTA swizzle width in M-tiles (1 when L2 size is unknown, else clamped to [2, 16]).
inline int32_t q4k_fitq_plan_swizzle(int32_t K, const q4_gpu_caps * caps) {
    if (caps == nullptr || caps->l2_bytes == 0) {
        return 1;
    }
    const size_t l2    = caps->l2_bytes;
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
//   grouped == 0: (ceil(N/128) * ceil(t_count/64), 1, 1)  [swizzled by gm]
//   grouped == 1: (ceil(N/128), t_count, 1)               [each tile has nc <= 64 columns]
template <int NT, int STR, bool FOLD>
Q4_DEV void q4k_fitq_tc_f16_gemm_impl(const q4_item & it, unsigned char * lds, const q4a_fitq_tc_f16 & a) {
    static_assert(NT == 256, "q4k_fitq_tc_f16_gemm: requires NT == 256 (8 warps)");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int32_t N    = a.mm.w.n_out;
    const int32_t K    = a.mm.w.n_in;
    const int32_t n_m  = (N + 127) >> 7;
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t wm   = (wid >> 1) * 32;  // 0, 32, 64, 96
    const int32_t wn   = (wid & 1) * 32;   // 0, 32

    int32_t            mb       = 0;
    int32_t            col_base = 0;
    int32_t            col_n    = 0;
    int32_t            out_col0 = 0;
    const uint8_t *    base     = nullptr;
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

    // Double-buffered SMEM layout: ws_lds[2][128*STR] + xh_lds[2][64*STR]
    __half * const ws_lds = reinterpret_cast<__half *>(lds);
    __half * const xh_lds = ws_lds + 2 * (128 * STR);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag[2][2];
    int32_t                                              acc_i[2][2][8];
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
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
        const __half * xh_cur = xh_lds + cur * (64 * STR);

        if (warp_on) {
            Q4_UNROLL for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
                wmma::load_matrix_sync(a_frag[0], ws_cur + (wm + 0) * STR + kk, STR);
                wmma::load_matrix_sync(a_frag[1], ws_cur + (wm + 16) * STR + kk, STR);
                wmma::load_matrix_sync(b_frag0, xh_cur + (wn + 0) * STR + kk, STR);
                wmma::mma_sync(c_frag[0][0], a_frag[0], b_frag0, c_frag[0][0]);
                wmma::mma_sync(c_frag[1][0], a_frag[1], b_frag0, c_frag[1][0]);
                if (col1_on) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
                    wmma::load_matrix_sync(b_frag1, xh_cur + (wn + 16) * STR + kk, STR);
                    wmma::mma_sync(c_frag[0][1], a_frag[0], b_frag1, c_frag[0][1]);
                    wmma::mma_sync(c_frag[1][1], a_frag[1], b_frag1, c_frag[1][1]);
                }
            }
        }

        if (ks64 + 1 < n_k64) {
            q4k_fitq_tc_stage_chunk<STR>(tid, (ks64 + 1) * 64, K, n_kt, col_base, col_n, col_pad16, code, tb, base,
                                         d.off_streams, my_stage_raw_r0, a.xq, ws_lds + nxt * (128 * STR),
                                         xh_lds + nxt * (64 * STR));
        }

        if (warp_on) {
            Q4_UNROLL for (int kk = 32; kk < 64; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[2];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
                wmma::load_matrix_sync(a_frag[0], ws_cur + (wm + 0) * STR + kk, STR);
                wmma::load_matrix_sync(a_frag[1], ws_cur + (wm + 16) * STR + kk, STR);
                wmma::load_matrix_sync(b_frag0, xh_cur + (wn + 0) * STR + kk, STR);
                wmma::mma_sync(c_frag[0][0], a_frag[0], b_frag0, c_frag[0][0]);
                wmma::mma_sync(c_frag[1][0], a_frag[1], b_frag0, c_frag[1][0]);
                if (col1_on) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
                    wmma::load_matrix_sync(b_frag1, xh_cur + (wn + 16) * STR + kk, STR);
                    wmma::mma_sync(c_frag[0][1], a_frag[0], b_frag1, c_frag[0][1]);
                    wmma::mma_sync(c_frag[1][1], a_frag[1], b_frag1, c_frag[1][1]);
                }
            }
        }

        if constexpr (FOLD) {
            if (warp_on && (((ks64 + 1) & 15) == 0 || ks64 + 1 == n_k64)) {
                Q4_UNROLL for (int i = 0; i < 2; ++i) {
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

    // Epilogue: reuse SMEM as float c_lds[64][128] (32 KiB) + int16 lo_lds[64][128] (16 KiB) — zero spills!
    float * const   c_lds  = reinterpret_cast<float *>(lds);
    int16_t * const lo_lds = reinterpret_cast<int16_t *>(lds + 32768u);

    if constexpr (!FOLD) {
        if (warp_on) {
            wmma::store_matrix_sync(c_lds + (wn + 0) * 128 + (wm + 0), c_frag[0][0], 128, wmma::mem_col_major);
            wmma::store_matrix_sync(c_lds + (wn + 0) * 128 + (wm + 16), c_frag[1][0], 128, wmma::mem_col_major);
            if (col1_on) {
                wmma::store_matrix_sync(c_lds + (wn + 16) * 128 + (wm + 0), c_frag[0][1], 128, wmma::mem_col_major);
                wmma::store_matrix_sync(c_lds + (wn + 16) * 128 + (wm + 16), c_frag[1][1], 128, wmma::mem_col_major);
            }
        }
        q4_sync(it);
    } else {
        if (warp_on) {
            Q4_UNROLL for (int i = 0; i < 2; ++i) {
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
            Q4_UNROLL for (int i = 0; i < 2; ++i) {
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
    const float            inv_s128  = q4k_fitq_inv_sqrt_pow2(128);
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

        float v0 = ((float) d0 - bias) * (us * sr[0]);
        float v1 = ((float) d1 - bias) * (us * sr[1]);
        float v2 = ((float) d2 - bias) * (us * sr[2]);
        float v3 = ((float) d3 - bias) * (us * sr[3]);

        if (fused_128) {
            {
                const float a0 = v0 + v1, a1 = v0 - v1;
                const float a2 = v2 + v3, a3 = v2 - v3;
                v0 = a0 + a2;
                v2 = a0 - a2;
                v1 = a1 + a3;
                v3 = a1 - a3;
            }
            Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
                const bool  hi = (lane & s) != 0;
                const float o0 = __shfl_xor_sync(0xffffffffu, v0, s);
                const float o1 = __shfl_xor_sync(0xffffffffu, v1, s);
                const float o2 = __shfl_xor_sync(0xffffffffu, v2, s);
                const float o3 = __shfl_xor_sync(0xffffffffu, v3, s);
                v0             = hi ? (o0 - v0) : (v0 + o0);
                v1             = hi ? (o1 - v1) : (v1 + o1);
                v2             = hi ? (o2 - v2) : (v2 + o2);
                v3             = hi ? (o3 - v3) : (v3 + o3);
            }
            v0 *= inv_s128;
            v1 *= inv_s128;
            v2 *= inv_s128;
            v3 *= inv_s128;
            if (sign_mask & 1u) v0 = -v0;
            if (sign_mask & 2u) v1 = -v1;
            if (sign_mask & 4u) v2 = -v2;
            if (sign_mask & 8u) v3 = -v3;

            const int32_t oc = out_col0 + t;
            q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
            q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
            q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
            q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
        } else if (a.direct_out != 0) {
            const int32_t oc = out_col0 + t;
            if (r_base + 0 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
            if (r_base + 1 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
            if (r_base + 2 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
            if (r_base + 3 < m_valid) q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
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
