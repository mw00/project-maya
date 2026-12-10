// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_fitq_xmx.h - Intel INT8 XMX 128-row slab GEMM for FITQ 1.0 (dense and grouped MoE):
//   - Exact int8 x int8 -> int32 joint_matrix<8, 16, 32> (sub-group 16), bit-identical int32 dot products to dp4a.
//   - BM=128 (one rot_out=128 slab), BN in {64, 32} (chosen from q4_gpu_caps::n_cu and shape), BK=64.
//   - Double-buffered SLM (1 barrier per 64 K-columns), code-specialised outer K-loops with SG=16 coalesced Q3 row4
//     decoding (select_from_group c0 reuse), coalesced 64B plain8 loads, uniform col_n sub-group skip, and fused
//     zero-barrier in-subgroup 128-pt output FWHT epilogue (zero part_f32 and zero finalize launch for rot_out in {1, 128}).
//   - Capability-probed via SYCL matrix_combinations + is_compatible (no arch-name checks, no FP64, no fixed grids).

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4k_fitq_canon.h"
#include "../gpu/q4k_fitq_dp4a.h"
#include "../gpu/q4k_fitq_rot_a8.h"
#include "../gpu/q4k_fitq_tc_f16.h"  // q4k_fitq_plan_swizzle
#include "../q4_fitq_scratch.h"
#include "q4s_ctx.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_xmx {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;  // packed int8 rotated activations [t_count or bt*64][K / 4]
    const float *   x_scale    = nullptr;  // per-row activation scale [t_count or bt*64]
    const int32_t * x_sum      = nullptr;  // per-row exact sum of int8 xq [t_count or bt*64]
    const int32_t * w_i8       = nullptr;  // pre-dequantized signed int8 dense weights [n_pad][K / 4] (logical order)
    float *         part_f32   = nullptr;  // pre-FWHT float output [rows][N] when direct_out == 0
    int32_t         t_off      = 0;        // starting token (grouped == 0) or starting tile (grouped == 1)
    int32_t         t_count    = 0;        // tokens in chunk (grouped == 0) or tiles in batch (grouped == 1)
    int32_t         gm         = 1;        // L2 CTA swizzle width (from q4k_fitq_plan_swizzle)
    int32_t         grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out  = 0;        // 1 when rot_out <= 1 or fused rot_out == 128
    int32_t         shared_k0   = 0;        // >0 in grouped mode: xq indexed by tok = cols[c0 + col] / shared_k0
    int32_t         compact_rid = 0;        // 1 in grouped mode: xq indexed compactly by c0 + col (allows nc > 64)
};

struct q4a_fitq_deq_w {
    q4_wdesc  w{};
    int32_t * w_i8  = nullptr;  // destination signed int8 weights [n_pad][K / 4] (logical row order)
    int32_t   n_pad = 0;        // N rounded up to multiple of 128
};

constexpr int q4k_fitq_xmx_nt = 256;  // 16 sub-groups of 16
constexpr int q4k_fitq_xmx_bm = 128;  // 1 full rot_out=128 slab (8 strips of 16)
constexpr int q4k_fitq_xmx_bk = 64;   // 4 file tiles (64 int8s = 16 int32s) per K-round

inline size_t q4k_fitq_deq_w_lds() {
    // 16 rows x 64 int32s (4096 B) XOR-swizzled transpose staging for coalesced 256 B stores
    return 16u * 64u * sizeof(int32_t);
}

inline size_t q4k_fitq_xmx_dense_lds() {
    // Epilogue-only SLM: epi_lds[32][128] int32 (16384 B); K-loop uses direct-global 2D block loads (0 SLM)
    return 32u * (size_t) q4k_fitq_xmx_bm * sizeof(int32_t);
}

inline size_t q4k_fitq_xmx_lds(int32_t bn) {
    // Double-buffered K-loop: 2 * (128 * 64 + bn * 64) bytes (24576 B for bn=64, 20480 B for bn=32).
    // Epilogue reuses the same SLM as int32_t epi_lds[32 * 128] = 16384 B (<= 20480 B).
    const size_t kloop_b = 2u * (size_t) (q4k_fitq_xmx_bm + bn) * (size_t) q4k_fitq_xmx_bk;
    const size_t epi_b   = 32u * (size_t) q4k_fitq_xmx_bm * sizeof(int32_t);
    return kloop_b > epi_b ? kloop_b : epi_b;
}

inline int32_t q4s_fitq_xmx_pick_bn(int32_t N, int32_t tn, bool grouped, const q4_gpu_caps * caps) {
    if (grouped) {
        return 64;  // grouped tiles carry up to 64 slots each
    }
    if (tn <= 32) {
        return 32;
    }
    const int32_t n_m    = (N + q4k_fitq_xmx_bm - 1) / q4k_fitq_xmx_bm;
    const int32_t eff_cu = q4_fitq_eff_cu(caps);
    const int64_t cta64  = (int64_t) n_m * (int64_t) ((tn + 63) / 64);
    if (cta64 < (int64_t) eff_cu * 2) {
        return 32;
    }
    return 64;
}

inline int32_t q4s_fitq_xmx_dense_pick_bn(int32_t N, int32_t tn, const q4_gpu_caps * caps) {
    if (tn <= 64) {
        return 64;
    }
    const int32_t n_m    = (N + q4k_fitq_xmx_bm - 1) / q4k_fitq_xmx_bm;
    const int32_t eff_cu = q4_fitq_eff_cu(caps);
    const int64_t cta128 = (int64_t) n_m * (int64_t) ((tn + 127) / 128);
    if (cta128 >= (int64_t) eff_cu * 2) {
        return 128;
    }
    return 64;
}

// Shared deterministic in-subgroup 128-pt output FWHT + sign + store epilogue for SYCL fast kernels.
// Exact same float arithmetic and Sylvester butterfly order (h = 1, 2, 4, 8, 16, 32, 64) as q4k_fitq_a8_finalize.
// For Q4_SYCL_SG == 16: each lane holds 8 consecutive rows (r_base = ln * 8).
// For Q4_SYCL_SG == 32: each lane holds 4 consecutive rows (r_base = ln * 4).
template <int R_PER_LANE>
Q4_DEV void q4s_fitq_epi128_sg(const q4_item & it, const int32_t dot[R_PER_LANE], const float sr[R_PER_LANE],
                               uint32_t sign_bits, float centre_s8, float unit, float xs, float xsum_f,
                               int32_t m_base, int32_t r_base, int32_t N, int32_t out_col, int32_t rid,
                               bool fused_128, bool direct_out, bool use_mm_epi, const q4a_mm & mm, float * y_moe,
                               int32_t ldy_moe, float * part_f32) {
    static_assert((Q4_SYCL_SG == 16 && R_PER_LANE == 8) || (Q4_SYCL_SG == 32 && R_PER_LANE == 4),
                  "q4s_fitq_epi128_sg: R_PER_LANE * Q4_SYCL_SG must equal 128");
    const int   ln   = (int) q4_lane(it);
    const float us   = unit * xs;
    const float bias = centre_s8 * xsum_f;

    float v[R_PER_LANE];
    Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
        v[k] = ((float) dot[k] - bias) * (us * sr[k]);
    }

    if (fused_128) {
        if constexpr (R_PER_LANE == 8) {
            q4k_fitq_fwht8(v);
            Q4_UNROLL for (int s = 1; s <= 8; s <<= 1) {
                const bool hi = (ln & s) != 0;
                Q4_UNROLL for (int k = 0; k < 8; ++k) {
                    const float o = q4_shfl_xor(it, v[k], s);
                    v[k]          = hi ? (o - v[k]) : (v[k] + o);
                }
            }
        } else {
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
            Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
                const bool hi = (ln & s) != 0;
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float o = q4_shfl_xor(it, v[k], s);
                    v[k]          = hi ? (o - v[k]) : (v[k] + o);
                }
            }
        }
        const float inv_s128 = q4k_fitq_inv_sqrt_pow2(128);
        Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
            float out = v[k] * inv_s128;
            if ((sign_bits >> k) & 1u) {
                out = -out;
            }
            v[k] = out;
        }
        if (use_mm_epi && mm.epi == q4_epi_bf16) {
            if constexpr (R_PER_LANE == 8) {
                const int      ct  = mm.cols != nullptr ? mm.cols[out_col] : out_col;
                uint16_t *     dst = reinterpret_cast<uint16_t *>(mm.y) + (int64_t) ct * mm.ldy + m_base + r_base;
                const uint32_t p0  = (uint32_t) q4_f32_to_bf16(v[0]) | ((uint32_t) q4_f32_to_bf16(v[1]) << 16);
                const uint32_t p1  = (uint32_t) q4_f32_to_bf16(v[2]) | ((uint32_t) q4_f32_to_bf16(v[3]) << 16);
                const uint32_t p2  = (uint32_t) q4_f32_to_bf16(v[4]) | ((uint32_t) q4_f32_to_bf16(v[5]) << 16);
                const uint32_t p3  = (uint32_t) q4_f32_to_bf16(v[6]) | ((uint32_t) q4_f32_to_bf16(v[7]) << 16);
                if ((((uintptr_t) dst) & 15u) == 0u) {
                    *reinterpret_cast<sycl::uint4 *>(dst) = sycl::uint4{p0, p1, p2, p3};
                } else {
                    q4k_fitq_store_epi4_bf16(mm, m_base + r_base + 0, out_col, v[0], v[1], v[2], v[3]);
                    q4k_fitq_store_epi4_bf16(mm, m_base + r_base + 4, out_col, v[4], v[5], v[6], v[7]);
                }
            } else {
                q4k_fitq_store_epi4_bf16(mm, m_base + r_base, out_col, v[0], v[1], v[2], v[3]);
            }
            return;
        }
        Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
            if (use_mm_epi) {
                q4k_fitq_store_epi(mm, m_base + r_base + k, out_col, v[k]);
            } else {
                y_moe[(int64_t) out_col * ldy_moe + m_base + r_base + k] = v[k];
            }
        }
        return;
    }

    if (direct_out) {
        if (use_mm_epi && mm.epi == q4_epi_bf16 && m_base + r_base + R_PER_LANE - 1 < N) {
            if constexpr (R_PER_LANE == 8) {
                const int      ct  = mm.cols != nullptr ? mm.cols[out_col] : out_col;
                uint16_t *     dst = reinterpret_cast<uint16_t *>(mm.y) + (int64_t) ct * mm.ldy + m_base + r_base;
                const uint32_t p0  = (uint32_t) q4_f32_to_bf16(v[0]) | ((uint32_t) q4_f32_to_bf16(v[1]) << 16);
                const uint32_t p1  = (uint32_t) q4_f32_to_bf16(v[2]) | ((uint32_t) q4_f32_to_bf16(v[3]) << 16);
                const uint32_t p2  = (uint32_t) q4_f32_to_bf16(v[4]) | ((uint32_t) q4_f32_to_bf16(v[5]) << 16);
                const uint32_t p3  = (uint32_t) q4_f32_to_bf16(v[6]) | ((uint32_t) q4_f32_to_bf16(v[7]) << 16);
                if ((((uintptr_t) dst) & 15u) == 0u) {
                    *reinterpret_cast<sycl::uint4 *>(dst) = sycl::uint4{p0, p1, p2, p3};
                } else {
                    q4k_fitq_store_epi4_bf16(mm, m_base + r_base + 0, out_col, v[0], v[1], v[2], v[3]);
                    q4k_fitq_store_epi4_bf16(mm, m_base + r_base + 4, out_col, v[4], v[5], v[6], v[7]);
                }
            } else {
                q4k_fitq_store_epi4_bf16(mm, m_base + r_base, out_col, v[0], v[1], v[2], v[3]);
            }
            return;
        }
        Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
            const int32_t gr = m_base + r_base + k;
            if (gr < N) {
                if (use_mm_epi) {
                    q4k_fitq_store_epi(mm, gr, out_col, v[k]);
                } else {
                    y_moe[(int64_t) out_col * ldy_moe + gr] = v[k];
                }
            }
        }
        return;
    }

    float * dst = part_f32 + (int64_t) rid * N + m_base + r_base;
    Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
        if (m_base + r_base + k < N) {
            dst[k] = v[k];
        }
    }
}

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
bool q4s_fitq_xmx_ready(sycl::queue & q, const q4_gpu_caps * caps = nullptr);
bool q4s_fitq_xmx_ready_128(sycl::queue & q, const q4_gpu_caps * caps = nullptr);
bool q4s_fitq_xmx_dense_ready(sycl::queue & q, const q4_gpu_caps * caps = nullptr);
void q4s_fitq_xmx_launch(sycl::queue & q, const q4a_fitq_xmx & a, int32_t bn, size_t gx, size_t gy);
void q4s_fitq_xmx_deq_w_launch(sycl::queue & q, const q4a_fitq_deq_w & a, size_t gx, size_t gy);
void q4s_fitq_xmx_dense_launch(sycl::queue & q, const q4a_fitq_xmx & a, int32_t bn, size_t gx);
void q4s_fitq_xmx_check(sycl::queue & q);
#else
inline bool q4s_fitq_xmx_ready(sycl::queue &, const q4_gpu_caps * = nullptr) { return false; }
inline bool q4s_fitq_xmx_ready_128(sycl::queue &, const q4_gpu_caps * = nullptr) { return false; }
inline bool q4s_fitq_xmx_dense_ready(sycl::queue &, const q4_gpu_caps * = nullptr) { return false; }
inline void q4s_fitq_xmx_launch(sycl::queue &, const q4a_fitq_xmx &, int32_t, size_t, size_t) {
    throw q4::error("q4s_fitq_xmx_launch: XMX not built");
}
inline void q4s_fitq_xmx_deq_w_launch(sycl::queue &, const q4a_fitq_deq_w &, size_t, size_t) {
    throw q4::error("q4s_fitq_xmx_deq_w_launch: XMX not built");
}
inline void q4s_fitq_xmx_dense_launch(sycl::queue &, const q4a_fitq_xmx &, int32_t, size_t) {
    throw q4::error("q4s_fitq_xmx_dense_launch: XMX not built");
}
inline void q4s_fitq_xmx_check(sycl::queue &) {}
#endif

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

#    include <sycl/ext/oneapi/matrix/matrix.hpp>

// SG=16 coalesced row-4 decoder for Q3 codes (4, 5, 6): all 16 lanes of the sub-group decode the same 16x16 file tile
// (rr = lane 0..15), reading w[rr] as one 64B coalesced load and obtaining c0 = w[(rr-1)&15] via select_from_group.
template <int CODE>
inline void q4s_fitq_decode_row4_sg16(const sycl::sub_group & sg, const uint32_t * w, int32_t rr, uint32_t & q0,
                                      uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        const uint32_t c1 = w[rr];
        const uint32_t c0 = sycl::select_from_group(sg, c1, (uint32_t) ((rr - 1) & 15));
        const uint32_t x0 = (c0 << 8) | (c1 >> 24);
        const uint32_t x1 = (c0 << 16) | (c1 >> 16);
        const uint32_t x2 = (c0 << 24) | (c1 >> 8);
        const uint32_t x3 = c1;

        const uint32_t a0 = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
        const uint32_t a1 = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
        const uint32_t a2 = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
        const uint32_t a3 = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;

        const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
        const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
        const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
        const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);

        if constexpr (CODE == 4) {
            const uint32_t f = w[16 + rr];
            q0               = cv0 + 4u * (f & 0x03030303u);
            q1               = cv1 + 4u * ((f >> 2) & 0x03030303u);
            q2               = cv2 + 4u * ((f >> 4) & 0x03030303u);
            q3               = cv3 + 4u * ((f >> 6) & 0x03030303u);
        } else if constexpr (CODE == 5) {
            const uint32_t * wf = w + 16 + 3 * (rr >> 1);
            uint32_t         f0, f1, f2, f3;
            if ((rr & 1) == 0) {
                const uint32_t u0 = wf[0];
                const uint32_t u1 = wf[1];
                f0                = u0 & 0x07070707u;
                f1                = (u0 >> 3) & 0x07070707u;
                f2                = u1 & 0x07070707u;
                f3                = (u1 >> 3) & 0x07070707u;
            } else {
                const uint32_t u0 = wf[0];
                const uint32_t u1 = wf[1];
                const uint32_t u2 = wf[2];
                f0                = u2 & 0x07070707u;
                f1                = (u2 >> 3) & 0x07070707u;
                f2                = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f3                = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * f0;
            q1 = 4u * cv1 + 7u * f1;
            q2 = 4u * cv2 + 7u * f2;
            q3 = 4u * cv3 + 7u * f3;
        } else {
            const uint32_t u0 = w[16 + (rr << 1)];
            const uint32_t u1 = w[16 + (rr << 1) + 1];
            q0                = 4u * cv0 + 3u * (u0 & 0x0F0F0F0Fu);
            q1                = 4u * cv1 + 3u * ((u0 >> 4) & 0x0F0F0F0Fu);
            q2                = 4u * cv2 + 3u * (u1 & 0x0F0F0F0Fu);
            q3                = 4u * cv3 + 3u * ((u1 >> 4) & 0x0F0F0F0Fu);
        }
    } else {
        q4k_fitq_decode_row4<CODE>(w, rr, q0, q1, q2, q3);
    }
}

template <int CODE>
Q4S_ALWAYS_INLINE void q4s_fitq_decode_row4_sg16_preloaded(const sycl::sub_group & sg, uint32_t c1, uint32_t e0,
                                                           uint32_t e1, uint32_t e2, int32_t rr, uint32_t & q0,
                                                           uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    (void) e1;
    (void) e2;
    const uint32_t c0 = sycl::select_from_group(sg, c1, (uint32_t) ((rr - 1) & 15));
    const uint32_t x0 = (c0 << 8) | (c1 >> 24);
    const uint32_t x1 = (c0 << 16) | (c1 >> 16);
    const uint32_t x2 = (c0 << 24) | (c1 >> 8);
    const uint32_t x3 = c1;

    const uint32_t a0 = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
    const uint32_t a1 = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
    const uint32_t a2 = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
    const uint32_t a3 = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;

    const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);

    if constexpr (CODE == 4) {
        q0 = cv0 + 4u * (e0 & 0x03030303u);
        q1 = cv1 + 4u * ((e0 >> 2) & 0x03030303u);
        q2 = cv2 + 4u * ((e0 >> 4) & 0x03030303u);
        q3 = cv3 + 4u * ((e0 >> 6) & 0x03030303u);
    } else if constexpr (CODE == 5) {
        uint32_t f0, f1, f2, f3;
        if ((rr & 1) == 0) {
            f0 = e0 & 0x07070707u;
            f1 = (e0 >> 3) & 0x07070707u;
            f2 = e1 & 0x07070707u;
            f3 = (e1 >> 3) & 0x07070707u;
        } else {
            f0 = e2 & 0x07070707u;
            f1 = (e2 >> 3) & 0x07070707u;
            f2 = ((e0 >> 6) & 0x03030303u) | ((e1 >> 4) & 0x04040404u);
            f3 = ((e1 >> 7) & 0x01010101u) | ((e2 >> 5) & 0x06060606u);
        }
        q0 = 4u * cv0 + 7u * f0;
        q1 = 4u * cv1 + 7u * f1;
        q2 = 4u * cv2 + 7u * f2;
        q3 = 4u * cv3 + 7u * f3;
    } else {
        q0 = 4u * cv0 + 3u * (e0 & 0x0F0F0F0Fu);
        q1 = 4u * cv1 + 3u * ((e0 >> 4) & 0x0F0F0F0Fu);
        q2 = 4u * cv2 + 3u * (e1 & 0x0F0F0F0Fu);
        q3 = 4u * cv3 + 3u * ((e1 >> 4) & 0x0F0F0F0Fu);
    }
}

// CODE >= 0: compile-time trellis code; CODE == -1: plain8; CODE == -2: runtime fallback for rare codes (0, 1, 2).
template <int CODE, int BN>
Q4S_ALWAYS_INLINE void q4s_fitq_xmx_stage(const sycl::sub_group & sg, int32_t tid, int32_t sgi, int32_t ln, int32_t k0, int32_t K,
                               int32_t n_kt, int32_t k4_stride, int32_t nc, int32_t rt_code, int32_t tb,
                               const uint8_t * base, uint64_t off_streams, const int32_t my_raw_r0[2],
                               const int32_t my_plain_r[2], const int32_t * xq_all, int32_t my_x_row0,
                               int32_t my_x_row1, int32_t * ws_i, int32_t * xs_i) {
    (void) my_x_row1;
    (void) nc;
    if constexpr (CODE != -1) {
        const int32_t st_pair = sgi >> 2;  // 0..3 -> strips (2*st_pair, 2*st_pair + 1)
        const int32_t kt_off  = sgi & 3;   // 0..3
        const int32_t kt      = (k0 >> 4) + kt_off;
        if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
            // Overlap both strips' global loads before select_from_group so PCIe/GDDR6 requests fly concurrently.
            const bool       ok0 = (my_raw_r0[0] >= 0 && kt < n_kt);
            const bool       ok1 = (my_raw_r0[1] >= 0 && kt < n_kt);
            const uint32_t * tw0 =
                ok0 ? reinterpret_cast<const uint32_t *>(
                          base + off_streams +
                          ((uint64_t) (my_raw_r0[0] >> 4) * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb)
                    : nullptr;
            const uint32_t * tw1 =
                ok1 ? reinterpret_cast<const uint32_t *>(
                          base + off_streams +
                          ((uint64_t) (my_raw_r0[1] >> 4) * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb)
                    : nullptr;
            const uint32_t c1_0 = ok0 ? tw0[ln] : 0u;
            const uint32_t c1_1 = ok1 ? tw1[ln] : 0u;
            uint32_t       e0_0 = 0u, e0_1 = 0u, e0_2 = 0u;
            uint32_t       e1_0 = 0u, e1_1 = 0u, e1_2 = 0u;
            if constexpr (CODE == 4) {
                if (ok0) {
                    e0_0 = tw0[16 + ln];
                }
                if (ok1) {
                    e1_0 = tw1[16 + ln];
                }
            } else if constexpr (CODE == 5) {
                const int32_t foff = 16 + 3 * (ln >> 1);
                if (ok0) {
                    e0_0 = tw0[foff + 0];
                    e0_1 = tw0[foff + 1];
                    if ((ln & 1) != 0) {
                        e0_2 = tw0[foff + 2];
                    }
                }
                if (ok1) {
                    e1_0 = tw1[foff + 0];
                    e1_1 = tw1[foff + 1];
                    if ((ln & 1) != 0) {
                        e1_2 = tw1[foff + 2];
                    }
                }
            } else {
                const int32_t foff = 16 + (ln << 1);
                if (ok0) {
                    e0_0 = tw0[foff + 0];
                    e0_1 = tw0[foff + 1];
                }
                if (ok1) {
                    e1_0 = tw1[foff + 0];
                    e1_1 = tw1[foff + 1];
                }
            }
            sycl::int4 v0{0, 0, 0, 0};
            if (ok0) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                q4s_fitq_decode_row4_sg16_preloaded<CODE>(sg, c1_0, e0_0, e0_1, e0_2, ln, q0, q1, q2, q3);
                v0 = sycl::int4{(int32_t) (q0 ^ 0x80808080u), (int32_t) (q1 ^ 0x80808080u),
                                (int32_t) (q2 ^ 0x80808080u), (int32_t) (q3 ^ 0x80808080u)};
            }
            sycl::int4 v1{0, 0, 0, 0};
            if (ok1) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                q4s_fitq_decode_row4_sg16_preloaded<CODE>(sg, c1_1, e1_0, e1_1, e1_2, ln, q0, q1, q2, q3);
                v1 = sycl::int4{(int32_t) (q0 ^ 0x80808080u), (int32_t) (q1 ^ 0x80808080u),
                                (int32_t) (q2 ^ 0x80808080u), (int32_t) (q3 ^ 0x80808080u)};
            }
            *reinterpret_cast<sycl::int4 *>(ws_i + ((st_pair * 2 + 0) * 16 + ln) * 16 + (kt_off << 2)) = v0;
            *reinterpret_cast<sycl::int4 *>(ws_i + ((st_pair * 2 + 1) * 16 + ln) * 16 + (kt_off << 2)) = v1;
        } else {
            Q4_UNROLL for (int p = 0; p < 2; ++p) {
                const int32_t st     = st_pair * 2 + p;
                const int32_t raw_r0 = my_raw_r0[p];
                sycl::int4    v{0, 0, 0, 0};
                if (raw_r0 >= 0 && kt < n_kt) {
                    const uint32_t * tw = reinterpret_cast<const uint32_t *>(
                        base + off_streams + ((uint64_t) (raw_r0 >> 4) * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb);
                    uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                    if constexpr (CODE >= 0) {
                        q4s_fitq_decode_row4_sg16<CODE>(sg, tw, ln, q0, q1, q2, q3);
                    } else {
                        const int32_t t0 = ln << 2;
                        q0               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 0);
                        q1               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 1);
                        q2               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 2);
                        q3               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 3);
                    }
                    v = sycl::int4{(int32_t) (q0 ^ 0x80808080u), (int32_t) (q1 ^ 0x80808080u),
                                   (int32_t) (q2 ^ 0x80808080u), (int32_t) (q3 ^ 0x80808080u)};
                }
                *reinterpret_cast<sycl::int4 *>(ws_i + (st * 16 + ln) * 16 + (kt_off << 2)) = v;
            }
        }
    } else {
        const int32_t wr0  = tid >> 2;  // 0..63
        const int32_t seg4 = tid & 3;   // 0..3
        const int32_t k_b  = k0 + (seg4 << 4);
        Q4_UNROLL for (int h = 0; h < 2; ++h) {
            const int32_t raw_r = my_plain_r[h];
            sycl::int4    v{0, 0, 0, 0};
            if (raw_r >= 0 && k_b < K) {
                const sycl::uint4 qv = *reinterpret_cast<const sycl::uint4 *>(
                    base + off_streams + (uint64_t) raw_r * (uint64_t) K + (uint64_t) k_b);
                v = sycl::int4{(int32_t) (qv.x() ^ 0x80808080u), (int32_t) (qv.y() ^ 0x80808080u),
                               (int32_t) (qv.z() ^ 0x80808080u), (int32_t) (qv.w() ^ 0x80808080u)};
            }
            *reinterpret_cast<sycl::int4 *>(ws_i + (wr0 + h * 64) * 16 + (seg4 << 2)) = v;
        }
    }

    const int32_t x_col  = tid >> 2;  // 0..63 (for BN=32 only tid < 128 active)
    const int32_t x_seg4 = tid & 3;   // 0..3
    const int32_t k4     = (k0 >> 2) + (x_seg4 << 2);
    if (x_col < BN) {
        sycl::int4 xv{0, 0, 0, 0};
        if (my_x_row0 >= 0 && k4 < k4_stride) {
            xv = *reinterpret_cast<const sycl::int4 *>(xq_all + (int64_t) my_x_row0 * k4_stride + k4);
        }
        *reinterpret_cast<sycl::int4 *>(xs_i + x_col * 16 + (x_seg4 << 2)) = xv;
    }
    if constexpr (BN == 128) {
        if (nc > 64) {
            sycl::int4 xv1{0, 0, 0, 0};
            if (my_x_row1 >= 0 && k4 < k4_stride) {
                xv1 = *reinterpret_cast<const sycl::int4 *>(xq_all + (int64_t) my_x_row1 * k4_stride + k4);
            }
            *reinterpret_cast<sycl::int4 *>(xs_i + (x_col + 64) * 16 + (x_seg4 << 2)) = xv1;
        }
    }
}

template <int CODE, int BN, int RM, int RN>
Q4S_ALWAYS_INLINE void q4s_fitq_xmx_kloop(
    const q4_item & it, const sycl::sub_group & sg, int32_t tid, int32_t sgi, int32_t ln, int32_t K, int32_t n_kt,
    int32_t k4_stride, int32_t nc, int32_t rt_code, int32_t tb, const uint8_t * base, uint64_t off_streams,
    const int32_t my_raw_r0[2], const int32_t my_plain_r[2], const int32_t * xq_all, int32_t my_x_row0,
    int32_t my_x_row1, int32_t * ws_lds, int32_t * xs_lds, int32_t rt, int32_t ct,
    sycl::ext::oneapi::experimental::matrix::joint_matrix<
        sycl::sub_group, int32_t, sycl::ext::oneapi::experimental::matrix::use::accumulator, 8, 16,
        sycl::ext::oneapi::experimental::matrix::layout::dynamic> (&acc)[RM][RN]) {
    namespace mx              = sycl::ext::oneapi::experimental::matrix;
    constexpr int ws_stride_i = 128 * 16;  // 2048 int32 = 8192 B
    constexpr int xs_stride_i = BN * 16;   // 2048, 1024 or 512 int32
    const int32_t n_k64       = (K + 63) >> 6;
    const bool    n_act0      = (ct < nc);
    const bool    n_act1      = (RN > 1) && (ct + 16 < nc);

    q4s_fitq_xmx_stage<CODE, BN>(sg, tid, sgi, ln, 0, K, n_kt, k4_stride, nc, rt_code, tb, base, off_streams,
                                 my_raw_r0, my_plain_r, xq_all, my_x_row0, my_x_row1, ws_lds, xs_lds);
    q4_sync(it);

    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major>  fa;
    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 32, 16, mx::layout::col_major> fb[RN];

    for (int32_t ks64 = 0; ks64 < n_k64; ++ks64) {
        const int      cur  = ks64 & 1;
        const int      nxt  = cur ^ 1;
        const int8_t * ws_b = reinterpret_cast<const int8_t *>(ws_lds + cur * ws_stride_i);
        const int8_t * xs_b = reinterpret_cast<const int8_t *>(xs_lds + cur * xs_stride_i);

        // First K-half (kk = 0)
        if (n_act0) {
            mx::joint_matrix_load(
                sg, fb[0],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    xs_b + ct * 64),
                64);
            if constexpr (RN > 1) {
                if (n_act1) {
                    mx::joint_matrix_load(
                        sg, fb[1],
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            xs_b + (ct + 16) * 64),
                        64);
                }
            }
            Q4_UNROLL for (int m = 0; m < RM; ++m) {
                mx::joint_matrix_load(
                    sg, fa,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        ws_b + (rt + 8 * m) * 64),
                    64);
                mx::joint_matrix_mad(sg, acc[m][0], fa, fb[0], acc[m][0]);
                if constexpr (RN > 1) {
                    if (n_act1) {
                        mx::joint_matrix_mad(sg, acc[m][1], fa, fb[1], acc[m][1]);
                    }
                }
            }
        }

        // Overlap staging of next K-chunk into alternate buffer
        if (ks64 + 1 < n_k64) {
            q4s_fitq_xmx_stage<CODE, BN>(sg, tid, sgi, ln, (ks64 + 1) * 64, K, n_kt, k4_stride, nc, rt_code, tb, base,
                                         off_streams, my_raw_r0, my_plain_r, xq_all, my_x_row0, my_x_row1,
                                         ws_lds + nxt * ws_stride_i, xs_lds + nxt * xs_stride_i);
        }

        // Second K-half (kk = 32)
        if (n_act0) {
            mx::joint_matrix_load(
                sg, fb[0],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    xs_b + ct * 64 + 32),
                64);
            if constexpr (RN > 1) {
                if (n_act1) {
                    mx::joint_matrix_load(
                        sg, fb[1],
                        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                            xs_b + (ct + 16) * 64 + 32),
                        64);
                }
            }
            Q4_UNROLL for (int m = 0; m < RM; ++m) {
                mx::joint_matrix_load(
                    sg, fa,
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        ws_b + (rt + 8 * m) * 64 + 32),
                    64);
                mx::joint_matrix_mad(sg, acc[m][0], fa, fb[0], acc[m][0]);
                if constexpr (RN > 1) {
                    if (n_act1) {
                        mx::joint_matrix_mad(sg, acc[m][1], fa, fb[1], acc[m][1]);
                    }
                }
            }
        }

        if (ks64 + 1 < n_k64) {
            q4_sync(it);
        }
    }
}

template <int NT, int BN>
Q4S_ALWAYS_INLINE void q4s_fitq_xmx_slab_body(const q4_item & it, unsigned char * lds, const q4a_fitq_xmx & a) {
    static_assert(NT == q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab_body: requires NT == 256");
    static_assert(BN == 128 || BN == 64 || BN == 32, "q4s_fitq_xmx_slab_body: BN must be 128, 64 or 32");
    namespace mx = sycl::ext::oneapi::experimental::matrix;

    constexpr int RM = (BN >= 64) ? 4 : 2;   // 4x4 SGs for BN=128/64; 8x2 SGs for BN=32
    constexpr int RN = (BN == 128) ? 2 : 1;  // 32 cols/SG for BN=128; 16 cols/SG for BN=64/32

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();
    const int32_t sgi = tid >> 4;  // 0..15
    const int32_t ln  = tid & 15;  // 0..15

    int32_t            m_slab    = 0;
    int32_t            nc        = 0;
    int32_t            rid_base  = 0;
    int32_t            out_base  = 0;
    const int32_t *    cols_tile = nullptr;
    const uint8_t *    base      = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_m = (N + 127) >> 7;
        const int32_t n_n = (a.t_count + BN - 1) / BN;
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
        const int32_t col_base = n_tile * BN;
        nc                     = (a.t_count - col_base) < BN ? (a.t_count - col_base) : BN;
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
        base      = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d         = a.mm.w.fitq[e];
        rid_base  = (a.compact_rid != 0) ? c0 : (lti * 64);
        out_base  = c0;
        cols_tile = (a.shared_k0 > 0 && a.mm.cols != nullptr) ? (a.mm.cols + c0) : nullptr;
    }

    const int32_t m_base = m_slab * 128;
    if (base == nullptr || m_base >= N || nc <= 0) {
        return;
    }
    const int32_t m_valid = (N - m_base) < 128 ? (N - m_base) : 128;

    auto map_row = [&](int32_t gr) -> int32_t {
        if (gr >= N) {
            return -1;
        }
        const int32_t lb = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
        return (d.row_block > 0) ? (rb * d.row_block + (gr - lb * d.row_block)) : gr;
    };

    const int32_t st_pair = sgi >> 2;
    int32_t       my_raw_r0[2];
    my_raw_r0[0] = map_row(m_base + (st_pair * 2 + 0) * 16);
    my_raw_r0[1] = map_row(m_base + (st_pair * 2 + 1) * 16);

    const int32_t wr0 = tid >> 2;
    int32_t       my_plain_r[2];
    my_plain_r[0] = map_row(m_base + wr0);
    my_plain_r[1] = map_row(m_base + wr0 + 64);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int32_t         sg_m = (BN >= 64) ? (sgi & 3) : (sgi & 7);
    const int32_t         sg_n = (BN >= 64) ? (sgi >> 2) : (sgi >> 3);
    const int32_t         rt   = sg_m * (RM * 8);
    const int32_t         ct   = sg_n * (RN * 16);

    int32_t * const ws_lds = reinterpret_cast<int32_t *>(lds);
    int32_t * const xs_lds = ws_lds + 2 * (128 * 16);

    mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc[RM][RN];
    Q4_UNROLL for (int m = 0; m < RM; ++m) {
        Q4_UNROLL for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_fill(sg, acc[m][n], 0);
        }
    }

    const int32_t n_kt      = K >> 4;
    const int32_t k4_stride = K >> 2;
    const int32_t tb        = (d.code >= 0) ? (q4k_fitq_tile_words(d.code) * 4) : 0;
    const int32_t sh_k0     = (cols_tile != nullptr) ? a.shared_k0 : 0;
    const int32_t x_col     = tid >> 2;
    const int32_t my_x_row0 =
        (x_col < BN && x_col < nc) ? ((sh_k0 > 0) ? (cols_tile[x_col] / sh_k0) : (rid_base + x_col)) : -1;
    const int32_t my_x_row1 =
        (BN == 128 && (x_col + 64) < nc)
            ? ((sh_k0 > 0) ? (cols_tile[x_col + 64] / sh_k0) : (rid_base + x_col + 64))
            : -1;

    // Outer code dispatch: keeps live registers tight per code (zero spill on Xe2 GRFs)
    if (d.code < 0) {
        q4s_fitq_xmx_kloop<-1, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                           d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1, ws_lds,
                                           xs_lds, rt, ct, acc);
    } else {
        switch (d.code) {
            case 4:
                q4s_fitq_xmx_kloop<4, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                                  d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1,
                                                  ws_lds, xs_lds, rt, ct, acc);
                break;
            case 5:
                q4s_fitq_xmx_kloop<5, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                                  d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1,
                                                  ws_lds, xs_lds, rt, ct, acc);
                break;
            case 6:
                q4s_fitq_xmx_kloop<6, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                                  d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1,
                                                  ws_lds, xs_lds, rt, ct, acc);
                break;
            case 3:
                q4s_fitq_xmx_kloop<3, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                                  d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1,
                                                  ws_lds, xs_lds, rt, ct, acc);
                break;
            default:
                q4s_fitq_xmx_kloop<-2, BN, RM, RN>(it, sg, tid, sgi, ln, K, n_kt, k4_stride, nc, d.code, tb, base,
                                                   d.off_streams, my_raw_r0, my_plain_r, a.xq, my_x_row0, my_x_row1,
                                                   ws_lds, xs_lds, rt, ct, acc);
                break;
        }
    }

    // Preload per-lane row scales sr[0..7] and 8 output sign bits once for all columns
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const int32_t r_base   = ln << 3;
    const int32_t ep_raw_r = map_row(m_base + r_base);
    float         sr[8]    = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t      sign_b   = 0u;
    if (ep_raw_r >= 0) {
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[ep_raw_r + k]);
            }
        }
        if (out_signs != nullptr) {
            sign_b = (out_signs[ep_raw_r >> 5] >> (ep_raw_r & 31)) & 0xFFu;
        }
    }

    const bool  is_plain   = (d.code < 0);
    const float centre_s8  = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit       = is_plain ? 1.0f : d.unit;
    const bool  fused_128  = (a.direct_out != 0 && d.rot_out == 128 && m_valid == 128);
    const bool  direct_out = (a.direct_out != 0);

    // Epilogue: reuse SLM as epi_lds[32][128] int32 (16 KiB <= 20 KiB), 1 pass if nc <= 32 else 2 passes
    int32_t * const epi_lds = reinterpret_cast<int32_t *>(lds);
    q4_sync(it);

    for (int32_t c_blk = 0; c_blk < BN; c_blk += 32) {
        if (c_blk >= nc) {
            break;
        }
        if (c_blk > 0) {
            q4_sync(it);
        }
        if (ct >= c_blk && ct < c_blk + 32 && ct < nc) {
            Q4_UNROLL for (int n = 0; n < RN; ++n) {
                if (ct + 16 * n < nc) {
                    Q4_UNROLL for (int m = 0; m < RM; ++m) {
                        int32_t * dst = epi_lds + (ct + 16 * n - c_blk) * 128 + rt + 8 * m;
                        mx::joint_matrix_store(
                            sg, acc[m][n],
                            sycl::address_space_cast<sycl::access::address_space::local_space,
                                                     sycl::access::decorated::no>(dst),
                            128, mx::layout::col_major);
                    }
                }
            }
        }
        q4_sync(it);

        // All 16 sub-groups finish 32 columns (2 columns per SG), zero barriers inside FWHT
        Q4_UNROLL for (int sub = 0; sub < 2; ++sub) {
            const int32_t lc  = sgi + sub * 16;
            const int32_t col = c_blk + lc;
            if (col < nc) {
                const int32_t *  src   = epi_lds + lc * 128 + r_base;
                const sycl::int4 d0    = *reinterpret_cast<const sycl::int4 *>(src + 0);
                const sycl::int4 d1    = *reinterpret_cast<const sycl::int4 *>(src + 4);
                const int32_t    dv[8] = {d0.x(), d0.y(), d0.z(), d0.w(), d1.x(), d1.y(), d1.z(), d1.w()};
                const int32_t    rid   = rid_base + col;
                const int32_t    xrid  = (sh_k0 > 0) ? (cols_tile[col] / sh_k0) : rid;
                q4s_fitq_epi128_sg<8>(it, dv, sr, sign_b, centre_s8, unit, a.x_scale[xrid], (float) a.x_sum[xrid],
                                      m_base, r_base, N, out_base + col, rid, fused_128, direct_out, true, a.mm,
                                      nullptr, 0, a.part_f32);
            }
        }
    }
}

// Pre-dequantize dense FITQ weight matrix once into contiguous signed int8 w_i8[n_pad][K / 4] (logical row order).
// Grid: (n_pad / 16, (n_kt + 15) / 16, 1), NT = 256. Each SG=16 decodes one 16x16 file tile with c0 reuse, stages
// through XOR-swizzled bank-conflict-free 4 KiB SLM, and writes 256 B coalesced global stores.
template <int NT>
Q4S_ALWAYS_INLINE void q4s_fitq_deq_w_i8_body(const q4_item & it, unsigned char * lds, const q4a_fitq_deq_w & a) {
    static_assert(NT == q4k_fitq_xmx_nt, "q4s_fitq_deq_w_i8_body: requires NT == 256");
    const int32_t strip     = it.bx();
    const int32_t kt0       = it.by() * 16;
    const int32_t N         = a.w.n_out;
    const int32_t K         = a.w.n_in;
    const int32_t n_kt      = K >> 4;
    const int32_t k4_stride = K >> 2;
    const int32_t log_r0    = strip * 16;
    if (log_r0 >= a.n_pad || kt0 >= n_kt || a.w.data == nullptr || a.w_i8 == nullptr) {
        return;
    }

    const int32_t tid = it.tid();
    const int32_t wr  = tid >> 4;  // 0..15
    const int32_t wc  = tid & 15;  // 0..15

    if (log_r0 >= N) {
        if (kt0 + wc < n_kt) {
            *reinterpret_cast<sycl::int4 *>(a.w_i8 + (int64_t) (log_r0 + wr) * k4_stride + ((kt0 + wc) << 2)) =
                sycl::int4{0, 0, 0, 0};
        }
        return;
    }

    const uint8_t * const    base = a.w.data;
    const q4_fitq_slice_desc d    = a.w.fitq[0];
    auto map_row = [&](int32_t gr) -> int32_t {
        const int32_t lb = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
        return (d.row_block > 0) ? (rb * d.row_block + (gr - lb * d.row_block)) : gr;
    };

    if (d.code < 0) {
        if (kt0 + wc < n_kt) {
            const int32_t     gr    = log_r0 + wr;
            const int32_t     raw_r = map_row(gr);
            const sycl::uint4 qv    = *reinterpret_cast<const sycl::uint4 *>(
                base + d.off_streams + (uint64_t) raw_r * (uint64_t) K + (uint64_t) ((kt0 + wc) << 4));
            *reinterpret_cast<sycl::int4 *>(a.w_i8 + (int64_t) gr * k4_stride + ((kt0 + wc) << 2)) =
                sycl::int4{(int32_t) (qv.x() ^ 0x80808080u), (int32_t) (qv.y() ^ 0x80808080u),
                           (int32_t) (qv.z() ^ 0x80808080u), (int32_t) (qv.w() ^ 0x80808080u)};
        }
        return;
    }

    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const int32_t         sgi    = tid >> 4;  // 0..15 = ktc
    const int32_t         ln     = tid & 15;  // 0..15 = rr
    const int32_t         kt     = kt0 + sgi;
    const int32_t         raw_rt = map_row(log_r0) >> 4;
    const int32_t         tb     = q4k_fitq_tile_words(d.code) * 4;
    int32_t * const       stg    = reinterpret_cast<int32_t *>(lds);

    if (kt < n_kt) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(
            base + d.off_streams + ((uint64_t) raw_rt * (uint64_t) n_kt + (uint64_t) kt) * (uint64_t) tb);
        uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
        switch (d.code) {
            case 4:
                q4s_fitq_decode_row4_sg16<4>(sg, tw, ln, q0, q1, q2, q3);
                break;
            case 5:
                q4s_fitq_decode_row4_sg16<5>(sg, tw, ln, q0, q1, q2, q3);
                break;
            case 6:
                q4s_fitq_decode_row4_sg16<6>(sg, tw, ln, q0, q1, q2, q3);
                break;
            case 3:
                q4s_fitq_decode_row4_sg16<3>(sg, tw, ln, q0, q1, q2, q3);
                break;
            default: {
                const int32_t t0 = ln << 2;
                q0               = q4k_fitq_decode_step(d.code, tw, t0 + 0);
                q1               = q4k_fitq_decode_step(d.code, tw, t0 + 1);
                q2               = q4k_fitq_decode_step(d.code, tw, t0 + 2);
                q3               = q4k_fitq_decode_step(d.code, tw, t0 + 3);
                break;
            }
        }
        *reinterpret_cast<sycl::int4 *>(stg + ln * 64 + ((sgi ^ ln) << 2)) =
            sycl::int4{(int32_t) (q0 ^ 0x80808080u), (int32_t) (q1 ^ 0x80808080u),
                       (int32_t) (q2 ^ 0x80808080u), (int32_t) (q3 ^ 0x80808080u)};
    }
    q4_sync(it);

    if (kt0 + wc < n_kt) {
        *reinterpret_cast<sycl::int4 *>(a.w_i8 + (int64_t) (log_r0 + wr) * k4_stride + ((kt0 + wc) << 2)) =
            *reinterpret_cast<const sycl::int4 *>(stg + wr * 64 + ((wc ^ wr) << 2));
    }
}

// Direct-global 2D-block-load INT8 XMX dense GEMM reading pre-dequantized w_i8[n_pad][K] and xq[tn_pad][K]:
//   - Zero SLM traffic and zero work-group barriers in the K-loop (16 KiB epilogue-only SLM).
//   - BM=128, BN in {128, 64}, 16 sub-groups (4x4 SG grid: 32x32/SG for BN=128, 32x16/SG for BN=64).
//   - Exact int32 dot products and identical q4s_fitq_epi128_sg<8> output FWHT epilogue (bit-identical to dp4a).
template <int NT, int BN>
Q4S_ALWAYS_INLINE void q4s_fitq_xmx_dense_body(const q4_item & it, unsigned char * lds, const q4a_fitq_xmx & a) {
    static_assert(NT == q4k_fitq_xmx_nt, "q4s_fitq_xmx_dense_body: requires NT == 256");
    static_assert(BN == 128 || BN == 64, "q4s_fitq_xmx_dense_body: BN must be 128 or 64");
    namespace mx = sycl::ext::oneapi::experimental::matrix;

    constexpr int RM = 4;                  // 32 rows per SG (4 * 8)
    constexpr int RN = (BN == 128) ? 2 : 1;  // 32 cols per SG for BN=128, 16 cols per SG for BN=64

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t n_m = (N + 127) >> 7;
    const int32_t n_n = (a.t_count + BN - 1) / BN;
    const int32_t lin = it.bx();
    if (lin >= n_m * n_n || a.w_i8 == nullptr || a.mm.w.data == nullptr) {
        return;
    }

    const int32_t gm       = a.gm > 1 ? a.gm : 1;
    const int32_t grp_size = gm * n_n;
    const int32_t grp      = lin / grp_size;
    const int32_t rem      = lin - grp * grp_size;
    const int32_t m0       = grp * gm;
    const int32_t cur_gm   = (n_m - m0) < gm ? (n_m - m0) : gm;
    const int32_t n_tile   = rem / cur_gm;
    const int32_t m_slab   = m0 + (rem - n_tile * cur_gm);
    const int32_t col_base = n_tile * BN;
    const int32_t nc       = (a.t_count - col_base) < BN ? (a.t_count - col_base) : BN;
    const int32_t m_base   = m_slab * 128;
    if (m_base >= N || nc <= 0) {
        return;
    }
    const int32_t m_valid  = (N - m_base) < 128 ? (N - m_base) : 128;
    const int32_t out_base = a.t_off + col_base;

    const int32_t         tid  = it.tid();
    const int32_t         sgi  = tid >> 4;
    const int32_t         ln   = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int32_t         sg_m = sgi & 3;
    const int32_t         sg_n = sgi >> 2;
    const int32_t         rt   = sg_m * 32;
    const int32_t         ct   = sg_n * (RN * 16);

    const int8_t * const A      = reinterpret_cast<const int8_t *>(a.w_i8) + (int64_t) m_base * K;
    const int8_t * const B      = reinterpret_cast<const int8_t *>(a.xq) + (int64_t) col_base * K;
    const bool           n_act0 = (ct < nc);
    const bool           n_act1 = (RN > 1) && (ct + 16 < nc);

    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major>  fa[RM];
    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 32, 16, mx::layout::col_major> fb[RN];
    mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc[RM][RN];
    Q4_UNROLL for (int m = 0; m < RM; ++m) {
        Q4_UNROLL for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_fill(sg, acc[m][n], 0);
        }
    }

    if (n_act0) {
        for (int32_t k0 = 0; k0 < K; k0 += 64) {
            Q4_UNROLL for (int kk = 0; kk < 64; kk += 32) {
                const int32_t k = k0 + kk;
                mx::joint_matrix_load(
                    sg, fb[0],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) ct * K + k),
                    K);
                if constexpr (RN > 1) {
                    if (n_act1) {
                        mx::joint_matrix_load(
                            sg, fb[1],
                            sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(
                                B + (int64_t) (ct + 16) * K + k),
                            K);
                    }
                }
                Q4_UNROLL for (int m = 0; m < RM; ++m) {
                    mx::joint_matrix_load(
                        sg, fa[m],
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            A + (int64_t) (rt + 8 * m) * K + k),
                        K);
                }
                Q4_UNROLL for (int m = 0; m < RM; ++m) {
                    mx::joint_matrix_mad(sg, acc[m][0], fa[m], fb[0], acc[m][0]);
                    if constexpr (RN > 1) {
                        if (n_act1) {
                            mx::joint_matrix_mad(sg, acc[m][1], fa[m], fb[1], acc[m][1]);
                        }
                    }
                }
            }
        }
    }

    const uint8_t * const    base = a.mm.w.data;
    const q4_fitq_slice_desc d    = a.mm.w.fitq[0];
    auto map_row = [&](int32_t gr) -> int32_t {
        if (gr >= N) {
            return -1;
        }
        const int32_t lb = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
        return (d.row_block > 0) ? (rb * d.row_block + (gr - lb * d.row_block)) : gr;
    };

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const int32_t r_base   = ln << 3;
    const int32_t ep_raw_r = map_row(m_base + r_base);
    float         sr[8]    = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t      sign_b   = 0u;
    if (ep_raw_r >= 0) {
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[ep_raw_r + k]);
            }
        }
        if (out_signs != nullptr) {
            sign_b = (out_signs[ep_raw_r >> 5] >> (ep_raw_r & 31)) & 0xFFu;
        }
    }

    const bool  is_plain   = (d.code < 0);
    const float centre_s8  = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit       = is_plain ? 1.0f : d.unit;
    const bool  fused_128  = (a.direct_out != 0 && d.rot_out == 128 && m_valid == 128);
    const bool  direct_out = (a.direct_out != 0);

    int32_t * const epi_lds = reinterpret_cast<int32_t *>(lds);
    for (int32_t c_blk = 0; c_blk < BN; c_blk += 32) {
        if (c_blk >= nc) {
            break;
        }
        if (c_blk > 0) {
            q4_sync(it);
        }
        if (ct >= c_blk && ct < c_blk + 32 && ct < nc) {
            Q4_UNROLL for (int n = 0; n < RN; ++n) {
                if (ct + 16 * n < nc) {
                    Q4_UNROLL for (int m = 0; m < RM; ++m) {
                        int32_t * dst = epi_lds + (ct + 16 * n - c_blk) * 128 + rt + 8 * m;
                        mx::joint_matrix_store(
                            sg, acc[m][n],
                            sycl::address_space_cast<sycl::access::address_space::local_space,
                                                     sycl::access::decorated::no>(dst),
                            128, mx::layout::col_major);
                    }
                }
            }
        }
        q4_sync(it);

        Q4_UNROLL for (int sub = 0; sub < 2; ++sub) {
            const int32_t lc  = sgi + sub * 16;
            const int32_t col = c_blk + lc;
            if (col < nc) {
                const int32_t *  src   = epi_lds + lc * 128 + r_base;
                const sycl::int4 d0    = *reinterpret_cast<const sycl::int4 *>(src + 0);
                const sycl::int4 d1    = *reinterpret_cast<const sycl::int4 *>(src + 4);
                const int32_t    dv[8] = {d0.x(), d0.y(), d0.z(), d0.w(), d1.x(), d1.y(), d1.z(), d1.w()};
                const int32_t    rid   = col_base + col;
                q4s_fitq_epi128_sg<8>(it, dv, sr, sign_b, centre_s8, unit, a.x_scale[rid], (float) a.x_sum[rid],
                                      m_base, r_base, N, out_base + col, rid, fused_128, direct_out, true, a.mm,
                                      nullptr, 0, a.part_f32);
            }
        }
    }
}

#endif
