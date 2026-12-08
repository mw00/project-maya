// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_k2_dec.cpp - SYCL rebuilt shared (non-FITQ) decode kernels behind MAYA_Q4_GPU_KERNELS2.
// Portable across Q4_SYCL_SG == 16 and Q4_SYCL_SG == 32; zero FP64; no hardcoded card constants.

#include "q4s_k2_dec.h"

using q4g_stream_t = void *;

#include "../gpu/q4k_dec_mm.h"
#include "../gpu/q4k_hcfast.h"
#include "../gpu/q4k_moe.h"

#include <cstdint>
#include <string>

template <int TC> class q4s_k2_k_hc_up_mix_bf16;
template <int TC> class q4s_k2_k_hc_up_mix_i8g128;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_bf16;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_bf16_multi;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_bf16_swiglu;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_i8g128;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_i8g128_multi;
template <int LPR, int RPB, int TC> class q4s_k2_k_dec_i8g128_swiglu;
template <int LPR, int RPB, int TC> class q4s_k2_k_shexp_gu_swiglu_bf16;
class q4s_k2_k_router;

namespace {

constexpr int q4s_k2_hc_nt = 128;

// Unpack 8 BF16 weights from a 16-byte sycl::uint4 into 8 FP32 floats (exact bit-shift).
inline void q4s_k2_bf16_u4_to_f8(const sycl::uint4 & qv, float w[8]) {
    w[0] = q4_as_f32((qv.x() & 0xffffu) << 16);
    w[1] = q4_as_f32(qv.x() & 0xffff0000u);
    w[2] = q4_as_f32((qv.y() & 0xffffu) << 16);
    w[3] = q4_as_f32(qv.y() & 0xffff0000u);
    w[4] = q4_as_f32((qv.z() & 0xffffu) << 16);
    w[5] = q4_as_f32(qv.z() & 0xffff0000u);
    w[6] = q4_as_f32((qv.w() & 0xffffu) << 16);
    w[7] = q4_as_f32(qv.w() & 0xffff0000u);
}

inline sycl::uint4 q4s_k2_ld16_u4(const uint8_t * p, bool a16) {
    if (a16) {
        return *reinterpret_cast<const sycl::uint4 *>(p);
    }
    return sycl::uint4(q4d_le32(p + 0), q4d_le32(p + 4), q4d_le32(p + 8), q4d_le32(p + 12));
}

inline void q4s_k2_ld8_x(const float * p, bool a16, float x[8]) {
    if (a16) {
        const sycl::float4 v0 = *reinterpret_cast<const sycl::float4 *>(p + 0);
        const sycl::float4 v1 = *reinterpret_cast<const sycl::float4 *>(p + 4);
        x[0] = v0.x(); x[1] = v0.y(); x[2] = v0.z(); x[3] = v0.w();
        x[4] = v1.x(); x[5] = v1.y(); x[6] = v1.z(); x[7] = v1.w();
    } else {
        Q4_UNROLL for (int k = 0; k < 8; ++k) {
            x[k] = p[k];
        }
    }
}

inline float q4s_k2_dot8(const float w[8], const float x[8], float acc) {
    acc = q4_fma(w[0], x[0], acc);
    acc = q4_fma(w[1], x[1], acc);
    acc = q4_fma(w[2], x[2], acc);
    acc = q4_fma(w[3], x[3], acc);
    acc = q4_fma(w[4], x[4], acc);
    acc = q4_fma(w[5], x[5], acc);
    acc = q4_fma(w[6], x[6], acc);
    acc = q4_fma(w[7], x[7], acc);
    return acc;
}

inline void q4s_k2_ld8_swiglu(const float * gp, const float * up, bool a16, float x[8]) {
    float g[8], u[8];
    q4s_k2_ld8_x(gp, a16, g);
    q4s_k2_ld8_x(up, a16, u);
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        x[k] = q4x_silu(g[k]) * u[k];
    }
}

// Dot 16 signed int8 weights packed in sycl::uint4 against 16 FP32 activations, scaled by group scale sg.
inline float q4s_k2_i8_u4_dot16(const sycl::uint4 & qv, const float * xp, bool xa16, float sg, float acc) {
    float x0[8], x1[8];
    q4s_k2_ld8_x(xp + 0, xa16, x0);
    q4s_k2_ld8_x(xp + 8, xa16, x1);
    const uint32_t u0 = qv.x(), u1 = qv.y(), u2 = qv.z(), u3 = qv.w();
    float s = 0.0f;
    s = q4_fma((float) (int8_t) (u0 & 0xffu), x0[0], s);
    s = q4_fma((float) (int8_t) ((u0 >> 8) & 0xffu), x0[1], s);
    s = q4_fma((float) (int8_t) ((u0 >> 16) & 0xffu), x0[2], s);
    s = q4_fma((float) (int8_t) ((u0 >> 24) & 0xffu), x0[3], s);
    s = q4_fma((float) (int8_t) (u1 & 0xffu), x0[4], s);
    s = q4_fma((float) (int8_t) ((u1 >> 8) & 0xffu), x0[5], s);
    s = q4_fma((float) (int8_t) ((u1 >> 16) & 0xffu), x0[6], s);
    s = q4_fma((float) (int8_t) ((u1 >> 24) & 0xffu), x0[7], s);
    s = q4_fma((float) (int8_t) (u2 & 0xffu), x1[0], s);
    s = q4_fma((float) (int8_t) ((u2 >> 8) & 0xffu), x1[1], s);
    s = q4_fma((float) (int8_t) ((u2 >> 16) & 0xffu), x1[2], s);
    s = q4_fma((float) (int8_t) ((u2 >> 24) & 0xffu), x1[3], s);
    s = q4_fma((float) (int8_t) (u3 & 0xffu), x1[4], s);
    s = q4_fma((float) (int8_t) ((u3 >> 8) & 0xffu), x1[5], s);
    s = q4_fma((float) (int8_t) ((u3 >> 16) & 0xffu), x1[6], s);
    s = q4_fma((float) (int8_t) ((u3 >> 24) & 0xffu), x1[7], s);
    return q4_fma(s, sg, acc);
}

inline float q4s_k2_i8_u4_dot16_swiglu(const sycl::uint4 & qv, const float * gp, const float * up, bool xa16, float sg,
                                       float acc) {
    float x0[8], x1[8];
    q4s_k2_ld8_swiglu(gp + 0, up + 0, xa16, x0);
    q4s_k2_ld8_swiglu(gp + 8, up + 8, xa16, x1);
    const uint32_t u0 = qv.x(), u1 = qv.y(), u2 = qv.z(), u3 = qv.w();
    float s = 0.0f;
    s = q4_fma((float) (int8_t) (u0 & 0xffu), x0[0], s);
    s = q4_fma((float) (int8_t) ((u0 >> 8) & 0xffu), x0[1], s);
    s = q4_fma((float) (int8_t) ((u0 >> 16) & 0xffu), x0[2], s);
    s = q4_fma((float) (int8_t) ((u0 >> 24) & 0xffu), x0[3], s);
    s = q4_fma((float) (int8_t) (u1 & 0xffu), x0[4], s);
    s = q4_fma((float) (int8_t) ((u1 >> 8) & 0xffu), x0[5], s);
    s = q4_fma((float) (int8_t) ((u1 >> 16) & 0xffu), x0[6], s);
    s = q4_fma((float) (int8_t) ((u1 >> 24) & 0xffu), x0[7], s);
    s = q4_fma((float) (int8_t) (u2 & 0xffu), x1[0], s);
    s = q4_fma((float) (int8_t) ((u2 >> 8) & 0xffu), x1[1], s);
    s = q4_fma((float) (int8_t) ((u2 >> 16) & 0xffu), x1[2], s);
    s = q4_fma((float) (int8_t) ((u2 >> 24) & 0xffu), x1[3], s);
    s = q4_fma((float) (int8_t) (u3 & 0xffu), x1[4], s);
    s = q4_fma((float) (int8_t) ((u3 >> 8) & 0xffu), x1[5], s);
    s = q4_fma((float) (int8_t) ((u3 >> 16) & 0xffu), x1[6], s);
    s = q4_fma((float) (int8_t) ((u3 >> 24) & 0xffu), x1[7], s);
    return q4_fma(s, sg, acc);
}

// ============================================================================================================
// 1. Multi-token BF16 HC up+mix (TC = 1, 2, 4, 8):
//    Stages T * K bottleneck floats once into SLM, then each sub-group computes one output element e across all
//    hc streams and all TC tokens with 16-byte pipelined coalesced BF16 loads (256B/burst on SG=16).
// ============================================================================================================
template <int TC>
inline void q4s_k2_hc_up_mix_bf16_body(const q4_item & it, const q4a_hc_mix & a) {
    constexpr int RPB = q4s_k2_hc_nt / Q4_SYCL_SG;
    const int     tid = it.tid();
    const int     sgi = tid / Q4_SYCL_SG;
    const int     ln  = tid - sgi * Q4_SYCL_SG;
    const int     i   = it.bx() * RPB + sgi;
    if (i >= a.n_embd) {
        return;
    }

    const sycl::sub_group sg    = it.ndi.get_sub_group();
    const int             K8    = a.w_up.n_in >> 3;
    const bool            a16   = (((uintptr_t) a.w_up.data & 15u) == 0u) && ((a.w_up.row_bytes & 15u) == 0u);
    const bool            loa16 = (((uintptr_t) a.lo & 15u) == 0u) && ((a.ldl & 3) == 0);
    float                 sum[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }

    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + i) * a.w_up.row_bytes;
        float           acc[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        // Zero-barrier, zero-SLM: a.lo (<= 1 KiB/token) stays L1-cached while BF16 rows stream in 16B bursts.
        if (ln < K8) {
            sycl::uint4 cur_q = q4s_k2_ld16_u4(row + (size_t) ln * 16u, a16);
            for (int p = ln; p < K8; p += Q4_SYCL_SG) {
                const int   np = p + Q4_SYCL_SG;
                sycl::uint4 nxt_q{0u, 0u, 0u, 0u};
                if (np < K8) {
                    nxt_q = q4s_k2_ld16_u4(row + (size_t) np * 16u, a16);
                }
                float w[8];
                q4s_k2_bf16_u4_to_f8(cur_q, w);
                const int k0 = p << 3;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int ct = (TC == 1 || t < a.T) ? t : 0;
                    float     x[8];
                    q4s_k2_ld8_x(a.lo + (int64_t) ct * a.ldl + k0, loa16, x);
                    acc[t] = q4s_k2_dot8(w, x, acc[t]);
                }
                cur_q = nxt_q;
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float g = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (ln == 0 && (TC == 1 || t < a.T)) {
                const float gate = g * a.w_up.scale;
                sum[t]           = sum[t] + a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + i] * q4x_sigmoid(gate);
            }
        }
    }

    if (ln == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.ldm + i] = sum[t] * inv_hc;
            }
        }
    }
}

template <int TC>
void launch_k2_hc_up_mix_bf16(sycl::queue & q, const q4a_hc_mix & a) {
    constexpr int RPB = q4s_k2_hc_nt / Q4_SYCL_SG;
    const size_t  gx  = (size_t) ((a.n_embd + RPB - 1) / RPB);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k2_k_hc_up_mix_bf16<TC>>(
            q4s_range(gx, 1, 1, q4s_k2_hc_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_k2_hc_nt) {
                q4s_k2_hc_up_mix_bf16_body<TC>(q4_item(ndi), a);
            });
    });
}

template <int TC>
inline void q4s_k2_hc_up_mix_i8g128_body(const q4_item & it, const q4a_hc_mix & a) {
    constexpr int RPB = q4s_k2_hc_nt / Q4_SYCL_SG;
    const int     tid = it.tid();
    const int     sgi = tid / Q4_SYCL_SG;
    const int     ln  = tid - sgi * Q4_SYCL_SG;
    const int     i   = it.bx() * RPB + sgi;
    if (i >= a.n_embd) {
        return;
    }

    const sycl::sub_group sg    = it.ndi.get_sub_group();
    const int             K     = a.w_up.n_in;
    const int             K16   = K >> 4;
    const bool            a16   = (((uintptr_t) a.w_up.data & 15u) == 0u) && ((a.w_up.row_bytes & 15u) == 0u);
    const bool            loa16 = (((uintptr_t) a.lo & 15u) == 0u) && ((a.ldl & 3) == 0);
    float                 sum[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }

    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * row = a.w_up.data + (uint64_t) (s * a.n_embd + i) * a.w_up.row_bytes;
        const float *   sc  = reinterpret_cast<const float *>(row + K);
        float           acc[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        if (ln < K16) {
            sycl::uint4 cur_q = q4s_k2_ld16_u4(row + (size_t) ln * 16u, a16);
            for (int p = ln; p < K16; p += Q4_SYCL_SG) {
                const int   np = p + Q4_SYCL_SG;
                sycl::uint4 nxt_q{0u, 0u, 0u, 0u};
                if (np < K16) {
                    nxt_q = q4s_k2_ld16_u4(row + (size_t) np * 16u, a16);
                }
                const float gsc = sc[p >> 3];
                const int   k0  = p << 4;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int ct = (TC == 1 || t < a.T) ? t : 0;
                    acc[t]       = q4s_k2_i8_u4_dot16(cur_q, a.lo + (int64_t) ct * a.ldl + k0, loa16, gsc, acc[t]);
                }
                cur_q = nxt_q;
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float g = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (ln == 0 && (TC == 1 || t < a.T)) {
                const float xval = a.xn[(int64_t) t * a.ldx + (int64_t) s * a.n_embd + i];
                sum[t]           = q4_fma(q4x_sigmoid(g), xval, sum[t]);
            }
        }
    }

    if (ln == 0) {
        const float inv = 1.0f / (float) a.hc;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.ldm + i] = sum[t] * inv;
            }
        }
    }
}

template <int TC>
void launch_k2_hc_up_mix_i8g128(sycl::queue & q, const q4a_hc_mix & a) {
    constexpr int RPB = q4s_k2_hc_nt / Q4_SYCL_SG;
    const size_t  gx  = (size_t) ((a.n_embd + RPB - 1) / RPB);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k2_k_hc_up_mix_i8g128<TC>>(
            q4s_range(gx, 1, 1, q4s_k2_hc_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_k2_hc_nt) {
                q4s_k2_hc_up_mix_i8g128_body<TC>(q4_item(ndi), a);
            });
    });
}

// ============================================================================================================
// 2. Pipelined 16-byte BF16 dense decode GEMV (single and 2/3-way multi-projection):
//    LPR (lanes per row: Q4_SYCL_SG, 64, or 128) depends ONLY on tensor shape (n_in, n_out) so float reduction
//    order is 100% invariant to n_cu (36 == 170 exact) and TC (off == mtp == on exact).
//    RPB (rows per WG) scales from q4_gpu_caps::n_cu to saturate all units without changing per-row reduction.
// ============================================================================================================
inline int q4s_k2_bf16_pick_lpr(int32_t n_in, int32_t n_out) {
    if (n_in >= 4096 && n_out <= 512) {
        return 128;  // e.g. mixer down 260x8192 -> 8 passes of 16B loads
    }
    if (n_in >= 1024 && n_out <= 512) {
        return 64;   // e.g. router 257x2048, k/v 512x2048, shexp_gu 512x2048, beta/alpha 64x2048
    }
    return Q4_SYCL_SG;  // e.g. gdn_out 2048x4096, qkv 4096x2048, shexp_down 2048x512 -> 0 barriers, 0 SLM
}

inline int q4s_k2_bf16_pick_rpb(int lpr, int32_t total_rows, const q4_gpu_caps * caps) {
    if (lpr == 128) {
        return 1;
    }
    if (lpr == 64) {
        const int eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
        return ((total_rows + 1) / 2 >= eff_cu * 2) ? 2 : 1;
    }
    // lpr == Q4_SYCL_SG (16 or 32): NT <= 128 (or 256 on SG=32)
    const int eff_cu  = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int max_rpb = (Q4_SYCL_SG == 16) ? 8 : 4;
    if ((total_rows + max_rpb - 1) / max_rpb >= eff_cu * 2) {
        return max_rpb;
    }
    if ((total_rows + (max_rpb / 2) - 1) / (max_rpb / 2) >= eff_cu * 2) {
        return max_rpb / 2;
    }
    return (max_rpb >= 4) ? (max_rpb / 4) : 1;
}

struct q4s_k2_proj {
    const uint8_t * base      = nullptr;
    float *         y         = nullptr;
    float *         y2        = nullptr;
    const float *   col_scale = nullptr;
    uint64_t        row_bytes = 0;
    int32_t         n_out     = 0;
    int32_t         ldy       = 0;
    int32_t         ldy2      = 0;
    int32_t         epi       = 0;
    int32_t         n_lo      = 0;
    float           alpha     = 1.0f;
};

inline q4s_k2_proj q4s_k2_make_proj(const q4a_mm & a) {
    q4s_k2_proj p{};
    p.base      = q4d_expert(a.w, 0);
    p.y         = a.y;
    p.y2        = a.y2;
    p.col_scale = a.col_scale;
    p.row_bytes = a.w.row_bytes;
    p.n_out     = a.w.n_out;
    p.ldy       = a.ldy;
    p.ldy2      = a.ldy2;
    p.epi       = a.epi;
    p.n_lo      = a.n_lo;
    p.alpha     = a.alpha;
    return p;
}

inline void q4s_k2_proj_store(const q4s_k2_proj & p, int r, int t, float v) {
    if (p.epi == q4_epi_scale) {
        v = v * p.alpha;
    } else if (p.epi == q4_epi_col) {
        v = v * p.col_scale[t];
    } else if (p.epi == q4_epi_scale_silu_lo) {
        v = v * p.alpha;
        if (r < p.n_lo) {
            v = q4x_silu(v);
        } else if (p.y2 != nullptr) {
            p.y2[(int64_t) t * p.ldy2 + (r - p.n_lo)] = v;
            return;
        }
    }
    p.y[(int64_t) t * p.ldy + r] = v;
}

template <int LPR, int RPB, int TC, bool SWIGLU = false>
inline void q4s_k2_dec_bf16_proj_body(const q4_item & it, unsigned char * lds, const q4s_k2_proj & pr,
                                      const float * x_ptr, int32_t ldx, int32_t T, int32_t n_in, int bx0) {
    static_assert(LPR == Q4_SYCL_SG || LPR == 64 || LPR == 128, "q4s_k2_dec_bf16: invalid LPR");
    constexpr int SGR  = LPR / Q4_SYCL_SG;
    const int     tid  = it.tid();
    const int     rho  = tid / LPR;
    const int     rl   = tid - rho * LPR;
    const int     r    = (it.bx() - bx0) * RPB + rho;
    const bool    live = (pr.base != nullptr && r < pr.n_out);

    float acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row  = pr.base + (uint64_t) r * pr.row_bytes;
        const bool      a16  = ((uintptr_t) row & 15u) == 0u;
        const bool      xa16 = ((uintptr_t) x_ptr & 15u) == 0u && ((ldx & 3) == 0);
        const int       n8   = n_in >> 3;
        if (rl < n8) {
            sycl::uint4 cur_q = q4s_k2_ld16_u4(row + (size_t) rl * 16u, a16);
            for (int p = rl; p < n8; p += LPR) {
                const int   np = p + LPR;
                sycl::uint4 nxt_q{0u, 0u, 0u, 0u};
                if (np < n8) {
                    nxt_q = q4s_k2_ld16_u4(row + (size_t) np * 16u, a16);
                }
                float w[8];
                q4s_k2_bf16_u4_to_f8(cur_q, w);
                const int k0 = p << 3;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int ct = (TC == 1 || t < T) ? t : 0;
                    float     x[8];
                    if constexpr (SWIGLU) {
                        const float * gp = x_ptr + (int64_t) ct * ldx + k0;
                        q4s_k2_ld8_swiglu(gp, gp + n_in, xa16, x);
                    } else {
                        q4s_k2_ld8_x(x_ptr + (int64_t) ct * ldx + k0, xa16, x);
                    }
                    acc[t] = q4s_k2_dot8(w, x, acc[t]);
                }
                cur_q = nxt_q;
            }
        }
    }

    const sycl::sub_group sg = it.ndi.get_sub_group();
    if constexpr (SGR == 1) {
        (void) lds;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (live && rl == 0 && (TC == 1 || t < T)) {
                q4s_k2_proj_store(pr, r, t, v);
            }
        }
    } else {
        float *   red = reinterpret_cast<float *>(lds);
        const int sgi = rl / Q4_SYCL_SG;
        const int ln  = rl - sgi * Q4_SYCL_SG;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float sv = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (ln == 0) {
                red[(rho * TC + t) * SGR + sgi] = sv;
            }
        }
        q4_sync(it);
        if (live && rl == 0) {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    float v = red[(rho * TC + t) * SGR + 0];
                    Q4_UNROLL for (int k = 1; k < SGR; ++k) {
                        v = v + red[(rho * TC + t) * SGR + k];
                    }
                    q4s_k2_proj_store(pr, r, t, v);
                }
            }
        }
    }
}

template <int LPR, int RPB, int TC>
void launch_k2_dec_bf16_t(sycl::queue & q, const q4a_mm & a) {
    constexpr int     NT    = LPR * RPB;
    constexpr int     SGR   = LPR / Q4_SYCL_SG;
    const size_t      gx    = (size_t) ((a.w.n_out + RPB - 1) / RPB);
    const size_t      lds   = (SGR > 1) ? ((size_t) RPB * (size_t) TC * (size_t) SGR * sizeof(float)) : 0u;
    const q4s_k2_proj pr    = q4s_k2_make_proj(a);
    const float *     x_ptr = a.x;
    const int32_t     ldx   = a.ldx;
    const int32_t     T     = a.T;
    const int32_t     n_in  = a.w.n_in;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k2_k_dec_bf16<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_k2_dec_bf16_proj_body<LPR, RPB, TC>(q4_item(ndi), q4s_lds_ptr(l), pr, x_ptr, ldx, T, n_in, 0);
            });
    });
}

// Separate scalar fields (not an array) so IGC keeps the WG-uniform projection choice in GRFs with zero stack spill.
struct q4s_k2_dec_multi {
    q4s_k2_proj   p0{};
    q4s_k2_proj   p1{};
    q4s_k2_proj   p2{};
    q4s_k2_proj   p3{};
    const float * x    = nullptr;
    int32_t       ldx  = 0;
    int32_t       T    = 0;
    int32_t       n_in = 0;
    int           n    = 0;
    int           bx1  = 0;
    int           bx2  = 0;
    int           bx3  = 0;
};

template <int LPR, int RPB, int TC>
void launch_k2_dec_bf16_multi_t(sycl::queue & q, const q4s_k2_dec_multi & m, size_t gx) {
    constexpr int NT  = LPR * RPB;
    constexpr int SGR = LPR / Q4_SYCL_SG;
    const size_t  lds = (SGR > 1) ? ((size_t) RPB * (size_t) TC * (size_t) SGR * sizeof(float)) : 0u;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k2_k_dec_bf16_multi<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                q4s_k2_proj   pr = m.p0;
                int           bx0 = 0;
                if (m.n >= 2 && bx >= m.bx1) {
                    if (m.n >= 4 && bx >= m.bx3) {
                        pr  = m.p3;
                        bx0 = m.bx3;
                    } else if (m.n >= 3 && bx >= m.bx2) {
                        pr  = m.p2;
                        bx0 = m.bx2;
                    } else {
                        pr  = m.p1;
                        bx0 = m.bx1;
                    }
                }
                q4s_k2_dec_bf16_proj_body<LPR, RPB, TC>(it, q4s_lds_ptr(l), pr, m.x, m.ldx, m.T, m.n_in, bx0);
            });
    });
}

template <int LPR, int RPB>
void dispatch_k2_dec_bf16_tc(sycl::queue & q, const q4a_mm & a, int tc) {
    switch (tc) {
        case 1: launch_k2_dec_bf16_t<LPR, RPB, 1>(q, a); break;
        case 2: launch_k2_dec_bf16_t<LPR, RPB, 2>(q, a); break;
        case 4: launch_k2_dec_bf16_t<LPR, RPB, 4>(q, a); break;
        default: launch_k2_dec_bf16_t<LPR, RPB, 8>(q, a); break;
    }
}

template <int LPR, int RPB>
void dispatch_k2_dec_bf16_multi_tc(sycl::queue & q, const q4s_k2_dec_multi & m, size_t gx, int tc) {
    switch (tc) {
        case 1: launch_k2_dec_bf16_multi_t<LPR, RPB, 1>(q, m, gx); break;
        case 2: launch_k2_dec_bf16_multi_t<LPR, RPB, 2>(q, m, gx); break;
        case 4: launch_k2_dec_bf16_multi_t<LPR, RPB, 4>(q, m, gx); break;
        default: launch_k2_dec_bf16_multi_t<LPR, RPB, 8>(q, m, gx); break;
    }
}

template <int LPR, int RPB, int TC>
void launch_k2_dec_bf16_swiglu_t(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu) {
    constexpr int     NT   = LPR * RPB;
    const size_t      gx   = (size_t) ((down.w.n_out + RPB - 1) / RPB);
    const q4s_k2_proj pr   = q4s_k2_make_proj(down);
    const int32_t     T    = down.T;
    const int32_t     n_in = down.w.n_in;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k2_k_dec_bf16_swiglu<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_k2_dec_bf16_proj_body<LPR, RPB, TC, true>(q4_item(ndi), q4s_lds_ptr(l), pr, shgu, ld_shgu, T, n_in,
                                                              0);
            });
    });
}

template <int LPR, int RPB>
void dispatch_k2_dec_bf16_swiglu_tc(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu, int tc) {
    switch (tc) {
        case 1: launch_k2_dec_bf16_swiglu_t<LPR, RPB, 1>(q, down, shgu, ld_shgu); break;
        case 2: launch_k2_dec_bf16_swiglu_t<LPR, RPB, 2>(q, down, shgu, ld_shgu); break;
        case 4: launch_k2_dec_bf16_swiglu_t<LPR, RPB, 4>(q, down, shgu, ld_shgu); break;
        default: launch_k2_dec_bf16_swiglu_t<LPR, RPB, 8>(q, down, shgu, ld_shgu); break;
    }
}

// ============================================================================================================
// 2b. Pipelined 16-byte T_I8G128 (MAYA_Q4_GPU_DENSE8) dense decode GEMV (single, 2..4-way multi, SwiGLU-down):
//     W8A32: reads 16 signed int8 weights per uint4 load with 1 group scale per 128 elements (exact FP32 x).
//     Zero extra activation-quantization launches, zero stack spills, n_cu-invariant float reduction order.
// ============================================================================================================
inline int q4s_k2_i8_pick_lpr(int32_t n_in, int32_t n_out) {
    if (n_in >= 4096 && n_out <= 512) {
        return 64;
    }
    if (n_in >= 1024 && n_out <= 128) {
        return 64;
    }
    return Q4_SYCL_SG;
}

template <int LPR, int RPB, int TC, bool SWIGLU = false>
inline void q4s_k2_dec_i8g128_proj_body(const q4_item & it, unsigned char * lds, const q4s_k2_proj & pr,
                                        const float * x_ptr, int32_t ldx, int32_t T, int32_t n_in, int bx0) {
    static_assert(LPR == Q4_SYCL_SG || LPR == 64, "q4s_k2_dec_i8g128: invalid LPR");
    constexpr int SGR  = LPR / Q4_SYCL_SG;
    const int     tid  = it.tid();
    const int     rho  = tid / LPR;
    const int     rl   = tid - rho * LPR;
    const int     r    = (it.bx() - bx0) * RPB + rho;
    const bool    live = (pr.base != nullptr && r < pr.n_out);

    float acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row  = pr.base + (uint64_t) r * pr.row_bytes;
        const float *   sc   = reinterpret_cast<const float *>(row + n_in);
        const bool      a16  = ((uintptr_t) row & 15u) == 0u;
        const bool      xa16 = ((uintptr_t) x_ptr & 15u) == 0u && ((ldx & 3) == 0);
        const int       n16  = n_in >> 4;
        if (rl < n16) {
            sycl::uint4 cur_q = q4s_k2_ld16_u4(row + (size_t) rl * 16u, a16);
            for (int p = rl; p < n16; p += LPR) {
                const int   np = p + LPR;
                sycl::uint4 nxt_q{0u, 0u, 0u, 0u};
                if (np < n16) {
                    nxt_q = q4s_k2_ld16_u4(row + (size_t) np * 16u, a16);
                }
                const float gsc = sc[p >> 3];
                const int   k0  = p << 4;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int ct = (TC == 1 || t < T) ? t : 0;
                    if constexpr (SWIGLU) {
                        const float * gp = x_ptr + (int64_t) ct * ldx + k0;
                        acc[t]           = q4s_k2_i8_u4_dot16_swiglu(cur_q, gp, gp + n_in, xa16, gsc, acc[t]);
                    } else {
                        acc[t] = q4s_k2_i8_u4_dot16(cur_q, x_ptr + (int64_t) ct * ldx + k0, xa16, gsc, acc[t]);
                    }
                }
                cur_q = nxt_q;
            }
        }
    }

    const sycl::sub_group sg = it.ndi.get_sub_group();
    if constexpr (SGR == 1) {
        (void) lds;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (live && rl == 0 && (TC == 1 || t < T)) {
                q4s_k2_proj_store(pr, r, t, v);
            }
        }
    } else {
        float *   red = reinterpret_cast<float *>(lds);
        const int sgi = rl / Q4_SYCL_SG;
        const int ln  = rl - sgi * Q4_SYCL_SG;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float sv = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (ln == 0) {
                red[(rho * TC + t) * SGR + sgi] = sv;
            }
        }
        q4_sync(it);
        if (live && rl == 0) {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    float v = red[(rho * TC + t) * SGR + 0];
                    Q4_UNROLL for (int k = 1; k < SGR; ++k) {
                        v = v + red[(rho * TC + t) * SGR + k];
                    }
                    q4s_k2_proj_store(pr, r, t, v);
                }
            }
        }
    }
}

template <int LPR, int RPB, int TC>
void launch_k2_dec_i8g128_t(sycl::queue & q, const q4a_mm & a) {
    constexpr int     NT    = LPR * RPB;
    constexpr int     SGR   = LPR / Q4_SYCL_SG;
    const size_t      gx    = (size_t) ((a.w.n_out + RPB - 1) / RPB);
    const size_t      lds   = (SGR > 1) ? ((size_t) RPB * (size_t) TC * (size_t) SGR * sizeof(float)) : 0u;
    const q4s_k2_proj pr    = q4s_k2_make_proj(a);
    const float *     x_ptr = a.x;
    const int32_t     ldx   = a.ldx;
    const int32_t     T     = a.T;
    const int32_t     n_in  = a.w.n_in;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k2_k_dec_i8g128<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_k2_dec_i8g128_proj_body<LPR, RPB, TC>(q4_item(ndi), q4s_lds_ptr(l), pr, x_ptr, ldx, T, n_in, 0);
            });
    });
}

template <int LPR, int RPB, int TC>
void launch_k2_dec_i8g128_multi_t(sycl::queue & q, const q4s_k2_dec_multi & m, size_t gx) {
    constexpr int NT  = LPR * RPB;
    constexpr int SGR = LPR / Q4_SYCL_SG;
    const size_t  lds = (SGR > 1) ? ((size_t) RPB * (size_t) TC * (size_t) SGR * sizeof(float)) : 0u;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k2_k_dec_i8g128_multi<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int     bx  = it.bx();
                q4s_k2_proj   pr  = m.p0;
                int           bx0 = 0;
                if (m.n >= 2 && bx >= m.bx1) {
                    if (m.n >= 4 && bx >= m.bx3) {
                        pr  = m.p3;
                        bx0 = m.bx3;
                    } else if (m.n >= 3 && bx >= m.bx2) {
                        pr  = m.p2;
                        bx0 = m.bx2;
                    } else {
                        pr  = m.p1;
                        bx0 = m.bx1;
                    }
                }
                q4s_k2_dec_i8g128_proj_body<LPR, RPB, TC>(it, q4s_lds_ptr(l), pr, m.x, m.ldx, m.T, m.n_in, bx0);
            });
    });
}

template <int LPR, int RPB, int TC>
void launch_k2_dec_i8g128_swiglu_t(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu) {
    constexpr int     NT   = LPR * RPB;
    const size_t      gx   = (size_t) ((down.w.n_out + RPB - 1) / RPB);
    const q4s_k2_proj pr   = q4s_k2_make_proj(down);
    const int32_t     T    = down.T;
    const int32_t     n_in = down.w.n_in;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k2_k_dec_i8g128_swiglu<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_k2_dec_i8g128_proj_body<LPR, RPB, TC, true>(q4_item(ndi), q4s_lds_ptr(l), pr, shgu, ld_shgu, T,
                                                                n_in, 0);
            });
    });
}

template <int LPR, int RPB>
void dispatch_k2_dec_i8g128_tc(sycl::queue & q, const q4a_mm & a, int tc) {
    switch (tc) {
        case 1: launch_k2_dec_i8g128_t<LPR, RPB, 1>(q, a); break;
        case 2: launch_k2_dec_i8g128_t<LPR, RPB, 2>(q, a); break;
        case 4: launch_k2_dec_i8g128_t<LPR, RPB, 4>(q, a); break;
        default: launch_k2_dec_i8g128_t<LPR, RPB, 8>(q, a); break;
    }
}

template <int LPR, int RPB>
void dispatch_k2_dec_i8g128_multi_tc(sycl::queue & q, const q4s_k2_dec_multi & m, size_t gx, int tc) {
    switch (tc) {
        case 1: launch_k2_dec_i8g128_multi_t<LPR, RPB, 1>(q, m, gx); break;
        case 2: launch_k2_dec_i8g128_multi_t<LPR, RPB, 2>(q, m, gx); break;
        case 4: launch_k2_dec_i8g128_multi_t<LPR, RPB, 4>(q, m, gx); break;
        default: launch_k2_dec_i8g128_multi_t<LPR, RPB, 8>(q, m, gx); break;
    }
}

template <int LPR, int RPB>
void dispatch_k2_dec_i8g128_swiglu_tc(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu,
                                      int tc) {
    switch (tc) {
        case 1: launch_k2_dec_i8g128_swiglu_t<LPR, RPB, 1>(q, down, shgu, ld_shgu); break;
        case 2: launch_k2_dec_i8g128_swiglu_t<LPR, RPB, 2>(q, down, shgu, ld_shgu); break;
        case 4: launch_k2_dec_i8g128_swiglu_t<LPR, RPB, 4>(q, down, shgu, ld_shgu); break;
        default: launch_k2_dec_i8g128_swiglu_t<LPR, RPB, 8>(q, down, shgu, ld_shgu); break;
    }
}

// ============================================================================================================
// 3. Fused BF16 shared-expert gate + up + SwiGLU (1 launch, reads x once for gate and up):
// ============================================================================================================
template <int LPR, int RPB, int TC>
inline void q4s_k2_shexp_gu_swiglu_bf16_body(const q4_item & it, unsigned char * lds, const q4a_mm & gate,
                                             const q4a_mm & up, float * y) {
    constexpr int   SGR = LPR / Q4_SYCL_SG;
    const int       tid = it.tid();
    const int       rho = tid / LPR;
    const int       rl  = tid - rho * LPR;
    const int       r   = it.bx() * RPB + rho;
    const uint8_t * bg  = q4d_expert(gate.w, 0);
    const uint8_t * bu  = q4d_expert(up.w, 0);
    const bool      live = (bg != nullptr && bu != nullptr && r < gate.w.n_out);

    float ag[TC], au[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }

    if (live) {
        const uint8_t * rg   = bg + (uint64_t) r * gate.w.row_bytes;
        const uint8_t * ru   = bu + (uint64_t) r * up.w.row_bytes;
        const bool      ag16 = ((uintptr_t) rg & 15u) == 0u;
        const bool      au16 = ((uintptr_t) ru & 15u) == 0u;
        const bool      xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
        const int       n8   = gate.w.n_in >> 3;
        if (rl < n8) {
            sycl::uint4 cg = q4s_k2_ld16_u4(rg + (size_t) rl * 16u, ag16);
            sycl::uint4 cu = q4s_k2_ld16_u4(ru + (size_t) rl * 16u, au16);
            for (int p = rl; p < n8; p += LPR) {
                const int   np = p + LPR;
                sycl::uint4 ng{0u, 0u, 0u, 0u}, nu{0u, 0u, 0u, 0u};
                if (np < n8) {
                    ng = q4s_k2_ld16_u4(rg + (size_t) np * 16u, ag16);
                    nu = q4s_k2_ld16_u4(ru + (size_t) np * 16u, au16);
                }
                float wg[8], wu[8];
                q4s_k2_bf16_u4_to_f8(cg, wg);
                q4s_k2_bf16_u4_to_f8(cu, wu);
                const int k0 = p << 3;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int ct = (TC == 1 || t < gate.T) ? t : 0;
                    float     x[8];
                    q4s_k2_ld8_x(gate.x + (int64_t) ct * gate.ldx + k0, xa16, x);
                    ag[t] = q4s_k2_dot8(wg, x, ag[t]);
                    au[t] = q4s_k2_dot8(wu, x, au[t]);
                }
                cg = ng;
                cu = nu;
            }
        }
    }

    const sycl::sub_group sg = it.ndi.get_sub_group();
    if constexpr (SGR == 1) {
        (void) lds;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float gv = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>()) * gate.w.scale;
            const float uv = sycl::reduce_over_group(sg, au[t], sycl::plus<float>()) * up.w.scale;
            if (live && rl == 0 && (TC == 1 || t < gate.T)) {
                y[(int64_t) t * gate.w.n_out + r] = q4x_silu(gv) * uv;
            }
        }
    } else {
        float *   red = reinterpret_cast<float *>(lds);
        const int sgi = rl / Q4_SYCL_SG;
        const int ln  = rl - sgi * Q4_SYCL_SG;
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            const float sgv = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>());
            const float suv = sycl::reduce_over_group(sg, au[t], sycl::plus<float>());
            if (ln == 0) {
                red[((rho * TC + t) * 2 + 0) * SGR + sgi] = sgv;
                red[((rho * TC + t) * 2 + 1) * SGR + sgi] = suv;
            }
        }
        q4_sync(it);
        if (live && rl == 0) {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < gate.T) {
                    float gv = red[((rho * TC + t) * 2 + 0) * SGR + 0];
                    float uv = red[((rho * TC + t) * 2 + 1) * SGR + 0];
                    Q4_UNROLL for (int k = 1; k < SGR; ++k) {
                        gv = gv + red[((rho * TC + t) * 2 + 0) * SGR + k];
                        uv = uv + red[((rho * TC + t) * 2 + 1) * SGR + k];
                    }
                    gv                                = gv * gate.w.scale;
                    uv                                = uv * up.w.scale;
                    y[(int64_t) t * gate.w.n_out + r] = q4x_silu(gv) * uv;
                }
            }
        }
    }
}

template <int LPR, int RPB, int TC>
void launch_k2_shexp_t(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y) {
    constexpr int NT  = LPR * RPB;
    constexpr int SGR = LPR / Q4_SYCL_SG;
    const size_t  gx  = (size_t) ((gate.w.n_out + RPB - 1) / RPB);
    const size_t  lds = (SGR > 1) ? ((size_t) RPB * (size_t) TC * 2u * (size_t) SGR * sizeof(float)) : 0u;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k2_k_shexp_gu_swiglu_bf16<LPR, RPB, TC>>(
            q4s_range(gx, 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_k2_shexp_gu_swiglu_bf16_body<LPR, RPB, TC>(q4_item(ndi), q4s_lds_ptr(l), gate, up, y);
            });
    });
}

template <int LPR, int RPB>
void dispatch_k2_shexp_tc(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, int tc) {
    switch (tc) {
        case 1: launch_k2_shexp_t<LPR, RPB, 1>(q, gate, up, y); break;
        case 2: launch_k2_shexp_t<LPR, RPB, 2>(q, gate, up, y); break;
        case 4: launch_k2_shexp_t<LPR, RPB, 4>(q, gate, up, y); break;
        default: launch_k2_shexp_t<LPR, RPB, 8>(q, gate, up, y); break;
    }
}

// ============================================================================================================
// 4. Single-WG, zero-barrier, zero-SLM all-tokens router (T <= 8, ne == 256, k0 <= 16, n_groups <= 1):
//    One sub-group per token; selects top-k0 directly on logits (lowest-index tie break), takes exp over ONLY
//    the k0 selected logits (8 exps instead of 256), normalizes, and computes shared-gate sigmoid.
// ============================================================================================================
constexpr int q4s_k2_router_nt = 8 * Q4_SYCL_SG;

inline void q4s_k2_router_body(const q4_item & it, const q4a_router & a) {
    constexpr int E_PER_LANE = 256 / Q4_SYCL_SG;  // 16 on SG=16, 8 on SG=32
    const int     t          = q4_warp_id(it);
    if (t >= a.T) {
        return;
    }
    const sycl::sub_group sg  = it.ndi.get_sub_group();
    const int             ln  = (int) q4_lane(it);
    const float *         lr  = a.logits + (int64_t) t * a.ld;
    const bool            a16 = ((uintptr_t) lr & 15u) == 0u;

    float v[E_PER_LANE];
    const int base = ln * E_PER_LANE;
    Q4_UNROLL for (int g = 0; g < E_PER_LANE; g += 4) {
        if (a16) {
            const sycl::float4 fv = *reinterpret_cast<const sycl::float4 *>(lr + base + g);
            v[g + 0] = fv.x(); v[g + 1] = fv.y(); v[g + 2] = fv.z(); v[g + 3] = fv.w();
        } else {
            v[g + 0] = lr[base + g + 0];
            v[g + 1] = lr[base + g + 1];
            v[g + 2] = lr[base + g + 2];
            v[g + 3] = lr[base + g + 3];
        }
    }

    int32_t sel_id[16];
    float   sel_val[16];
    for (int j = 0; j < a.k0; ++j) {
        float best_v = v[0];
        int   best_k = 0;
        Q4_UNROLL for (int k = 1; k < E_PER_LANE; ++k) {
            if (v[k] > best_v) {
                best_v = v[k];
                best_k = k;
            }
        }
        const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
        const int   cand_i = (best_v == sg_max) ? (base + best_k) : 256;
        const int   win_i  = sycl::reduce_over_group(sg, cand_i, sycl::minimum<int>());
        if (win_i >= base && win_i < base + E_PER_LANE) {
            v[win_i - base] = q4_neg_inf();
        }
        sel_id[j]  = win_i;
        sel_val[j] = sg_max;
    }

    if (ln == 0) {
        const float mx = sel_val[0];
        float       ew[16];
        for (int j = 0; j < a.k0; ++j) {
            ew[j] = q4x_expf(sel_val[j] - mx);
        }
        float sp = ew[0];
        float c2 = 0.0f;
        for (int j = 1; j < a.k0; ++j) {
            const float wv  = ew[j];
            const float tt  = sp + wv;
            const float z   = tt - sp;
            const float err = (sp - (tt - z)) + (wv - z);
            c2              = c2 + err;
            sp              = tt;
        }
        const float wclamp = fmaxf(sp + c2, q4m_weight_sum_floor);
        const int   k_il   = a.k_il > 0 ? a.k_il : a.k0;
        for (int j = 0; j < a.k0; ++j) {
            a.sel[(int64_t) t * a.k0 + j] = sel_id[j];
            a.wts[(int64_t) t * a.k0 + j] = ew[j] / wclamp;
            if (a.counts != nullptr && j < k_il) {
                q4_atomic_add(&a.counts[sel_id[j]], 1);
            }
        }
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
}

}  // namespace

bool q4s_k2_hc_up_mix_bf16_supported(const q4a_hc_mix & a) {
    return a.w_up.type == q4::T_BF16 && a.w_up.data != nullptr && a.T >= 1 && a.T <= 8 && a.hc >= 1 && a.hc <= 8 &&
           a.n_embd > 0 && a.w_up.n_in >= 8 && (a.w_up.n_in & 7) == 0 && a.w_up.n_in <= 1024;
}

void q4s_k2_hc_up_mix_bf16(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int tc = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    switch (tc) {
        case 1: launch_k2_hc_up_mix_bf16<1>(q, a); break;
        case 2: launch_k2_hc_up_mix_bf16<2>(q, a); break;
        case 4: launch_k2_hc_up_mix_bf16<4>(q, a); break;
        default: launch_k2_hc_up_mix_bf16<8>(q, a); break;
    }
}

bool q4s_k2_hc_up_mix_i8g128_supported(const q4a_hc_mix & a) {
    return a.w_up.type == q4::T_I8G128 && a.w_up.data != nullptr && a.T >= 1 && a.hc >= 1 && a.hc <= 8 &&
           a.n_embd > 0 && a.w_up.n_in >= 128 && (a.w_up.n_in % 128) == 0;
}

void q4s_k2_hc_up_mix_i8g128(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
        q4a_hc_mix sub = a;
        const int  ts  = (a.T - t0) < 8 ? (a.T - t0) : 8;
        sub.T          = ts;
        sub.xn         = a.xn + (int64_t) t0 * a.ldx;
        sub.lo         = a.lo + (int64_t) t0 * a.ldl;
        sub.mixed      = a.mixed + (int64_t) t0 * a.ldm;
        const int tc   = ts <= 1 ? 1 : (ts <= 2 ? 2 : (ts <= 4 ? 4 : 8));
        switch (tc) {
            case 1: launch_k2_hc_up_mix_i8g128<1>(q, sub); break;
            case 2: launch_k2_hc_up_mix_i8g128<2>(q, sub); break;
            case 4: launch_k2_hc_up_mix_i8g128<4>(q, sub); break;
            default: launch_k2_hc_up_mix_i8g128<8>(q, sub); break;
        }
    }
}

bool q4s_k2_dec_bf16_supported(const q4a_mm & a) {
    return a.w.type == q4::T_BF16 && a.w.data != nullptr && a.w.experts == nullptr && a.cols == nullptr &&
           a.tiles == nullptr && a.T >= 1 && a.T <= 8 && a.w.n_out > 0 && a.w.n_in >= 8 && (a.w.n_in & 7) == 0;
}

void q4s_k2_dec_bf16(sycl::queue & q, const q4a_mm & a, const q4_gpu_caps * caps) {
    const int tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const int lpr = q4s_k2_bf16_pick_lpr(a.w.n_in, a.w.n_out);
    const int rpb = q4s_k2_bf16_pick_rpb(lpr, a.w.n_out, caps);
    if (lpr == 128) {
        dispatch_k2_dec_bf16_tc<128, 1>(q, a, tc);
    } else if (lpr == 64) {
        if (rpb == 2) {
            dispatch_k2_dec_bf16_tc<64, 2>(q, a, tc);
        } else {
            dispatch_k2_dec_bf16_tc<64, 1>(q, a, tc);
        }
    } else {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_dec_bf16_tc<16, 8>(q, a, tc);
        } else if (rpb == 4) {
            dispatch_k2_dec_bf16_tc<16, 4>(q, a, tc);
        } else {
            dispatch_k2_dec_bf16_tc<16, 2>(q, a, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_dec_bf16_tc<32, 4>(q, a, tc);
        } else if (rpb == 2) {
            dispatch_k2_dec_bf16_tc<32, 2>(q, a, tc);
        } else {
            dispatch_k2_dec_bf16_tc<32, 1>(q, a, tc);
        }
#endif
    }
}

bool q4s_k2_dec_bf16_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4s_k2_dec_bf16_supported(a[i]) || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
            a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
            return false;
        }
    }
    return true;
}

void q4s_k2_dec_bf16_multi(sycl::queue & q, const q4a_mm * a, int n, const q4_gpu_caps * caps) {
    const int tc = a[0].T <= 1 ? 1 : (a[0].T <= 2 ? 2 : (a[0].T <= 4 ? 4 : 8));
    int32_t   tot_rows = 0;
    for (int i = 0; i < n; ++i) {
        tot_rows += a[i].w.n_out;
    }
    const int lpr = q4s_k2_bf16_pick_lpr(a[0].w.n_in, tot_rows);
    const int rpb = q4s_k2_bf16_pick_rpb(lpr, tot_rows, caps);

    q4s_k2_dec_multi m{};
    m.x    = a[0].x;
    m.ldx  = a[0].ldx;
    m.T    = a[0].T;
    m.n_in = a[0].w.n_in;
    m.n    = n;
    int bx = 0;
    for (int i = 0; i < n; ++i) {
        const q4s_k2_proj pr = q4s_k2_make_proj(a[i]);
        if (i == 0) {
            m.p0 = pr;
        } else if (i == 1) {
            m.p1  = pr;
            m.bx1 = bx;
        } else if (i == 2) {
            m.p2  = pr;
            m.bx2 = bx;
        } else {
            m.p3  = pr;
            m.bx3 = bx;
        }
        bx += (a[i].w.n_out + rpb - 1) / rpb;
    }
    const size_t gx = (size_t) bx;

    if (lpr == 128) {
        dispatch_k2_dec_bf16_multi_tc<128, 1>(q, m, gx, tc);
    } else if (lpr == 64) {
        if (rpb == 2) {
            dispatch_k2_dec_bf16_multi_tc<64, 2>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_bf16_multi_tc<64, 1>(q, m, gx, tc);
        }
    } else {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_dec_bf16_multi_tc<16, 8>(q, m, gx, tc);
        } else if (rpb == 4) {
            dispatch_k2_dec_bf16_multi_tc<16, 4>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_bf16_multi_tc<16, 2>(q, m, gx, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_dec_bf16_multi_tc<32, 4>(q, m, gx, tc);
        } else if (rpb == 2) {
            dispatch_k2_dec_bf16_multi_tc<32, 2>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_bf16_multi_tc<32, 1>(q, m, gx, tc);
        }
#endif
    }
}

bool q4s_k2_dec_i8g128_supported(const q4a_mm & a) {
    return a.w.type == q4::T_I8G128 && a.w.data != nullptr && a.w.experts == nullptr && a.cols == nullptr &&
           a.tiles == nullptr && a.T >= 1 && a.w.n_out > 0 && a.w.n_in >= 128 && (a.w.n_in % 128) == 0;
}

void q4s_k2_dec_i8g128(sycl::queue & q, const q4a_mm & a, const q4_gpu_caps * caps) {
    const int lpr = q4s_k2_i8_pick_lpr(a.w.n_in, a.w.n_out);
    const int rpb = q4s_k2_bf16_pick_rpb(lpr, a.w.n_out, caps);
    for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
        q4a_mm    sub = a;
        const int ts  = (a.T - t0) < 8 ? (a.T - t0) : 8;
        sub.T         = ts;
        sub.x         = a.x + (int64_t) t0 * a.ldx;
        sub.y         = a.y + (int64_t) t0 * a.ldy;
        if (a.y2 != nullptr) {
            sub.y2 = a.y2 + (int64_t) t0 * a.ldy2;
        }
        if (a.col_scale != nullptr) {
            sub.col_scale = a.col_scale + t0;
        }
        const int tc = ts <= 1 ? 1 : (ts <= 2 ? 2 : (ts <= 4 ? 4 : 8));
        if (lpr == 64) {
            if (rpb == 2) {
                dispatch_k2_dec_i8g128_tc<64, 2>(q, sub, tc);
            } else {
                dispatch_k2_dec_i8g128_tc<64, 1>(q, sub, tc);
            }
        } else {
#if Q4_SYCL_SG == 16
            if (rpb == 8) {
                dispatch_k2_dec_i8g128_tc<16, 8>(q, sub, tc);
            } else if (rpb == 4) {
                dispatch_k2_dec_i8g128_tc<16, 4>(q, sub, tc);
            } else {
                dispatch_k2_dec_i8g128_tc<16, 2>(q, sub, tc);
            }
#else
            if (rpb == 4) {
                dispatch_k2_dec_i8g128_tc<32, 4>(q, sub, tc);
            } else if (rpb == 2) {
                dispatch_k2_dec_i8g128_tc<32, 2>(q, sub, tc);
            } else {
                dispatch_k2_dec_i8g128_tc<32, 1>(q, sub, tc);
            }
#endif
        }
    }
}

bool q4s_k2_dec_i8g128_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4 || a[0].T > 8) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4s_k2_dec_i8g128_supported(a[i]) || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
            a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
            return false;
        }
    }
    return true;
}

void q4s_k2_dec_i8g128_multi(sycl::queue & q, const q4a_mm * a, int n, const q4_gpu_caps * caps) {
    const int tc = a[0].T <= 1 ? 1 : (a[0].T <= 2 ? 2 : (a[0].T <= 4 ? 4 : 8));
    int32_t   tot_rows = 0;
    for (int i = 0; i < n; ++i) {
        tot_rows += a[i].w.n_out;
    }
    const int lpr = q4s_k2_i8_pick_lpr(a[0].w.n_in, tot_rows);
    const int rpb = q4s_k2_bf16_pick_rpb(lpr, tot_rows, caps);

    q4s_k2_dec_multi m{};
    m.x    = a[0].x;
    m.ldx  = a[0].ldx;
    m.T    = a[0].T;
    m.n_in = a[0].w.n_in;
    m.n    = n;
    int bx = 0;
    for (int i = 0; i < n; ++i) {
        const q4s_k2_proj pr = q4s_k2_make_proj(a[i]);
        if (i == 0) {
            m.p0 = pr;
        } else if (i == 1) {
            m.p1  = pr;
            m.bx1 = bx;
        } else if (i == 2) {
            m.p2  = pr;
            m.bx2 = bx;
        } else {
            m.p3  = pr;
            m.bx3 = bx;
        }
        bx += (a[i].w.n_out + rpb - 1) / rpb;
    }
    const size_t gx = (size_t) bx;

    if (lpr == 64) {
        if (rpb == 2) {
            dispatch_k2_dec_i8g128_multi_tc<64, 2>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_i8g128_multi_tc<64, 1>(q, m, gx, tc);
        }
    } else {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_dec_i8g128_multi_tc<16, 8>(q, m, gx, tc);
        } else if (rpb == 4) {
            dispatch_k2_dec_i8g128_multi_tc<16, 4>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_i8g128_multi_tc<16, 2>(q, m, gx, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_dec_i8g128_multi_tc<32, 4>(q, m, gx, tc);
        } else if (rpb == 2) {
            dispatch_k2_dec_i8g128_multi_tc<32, 2>(q, m, gx, tc);
        } else {
            dispatch_k2_dec_i8g128_multi_tc<32, 1>(q, m, gx, tc);
        }
#endif
    }
}

bool q4s_k2_shexp_down_swiglu_supported(const q4a_mm & down, const float * shgu, int32_t ld_shgu) {
    if (shgu == nullptr || down.T < 1 || down.T > 8 || ld_shgu < 2 * down.w.n_in || down.w.n_out <= 512) {
        return false;
    }
    if (down.w.type == q4::T_BF16) {
        return q4s_k2_dec_bf16_supported(down);
    }
    if (down.w.type == q4::T_I8G128) {
        return q4s_k2_dec_i8g128_supported(down);
    }
    return false;
}

void q4s_k2_shexp_down_swiglu(sycl::queue & q, const q4a_mm & down, const float * shgu, int32_t ld_shgu,
                              const q4_gpu_caps * caps) {
    const int tc  = down.T <= 1 ? 1 : (down.T <= 2 ? 2 : (down.T <= 4 ? 4 : 8));
    const int rpb = q4s_k2_bf16_pick_rpb(Q4_SYCL_SG, down.w.n_out, caps);
    if (down.w.type == q4::T_I8G128) {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_dec_i8g128_swiglu_tc<16, 8>(q, down, shgu, ld_shgu, tc);
        } else if (rpb == 4) {
            dispatch_k2_dec_i8g128_swiglu_tc<16, 4>(q, down, shgu, ld_shgu, tc);
        } else {
            dispatch_k2_dec_i8g128_swiglu_tc<16, 2>(q, down, shgu, ld_shgu, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_dec_i8g128_swiglu_tc<32, 4>(q, down, shgu, ld_shgu, tc);
        } else if (rpb == 2) {
            dispatch_k2_dec_i8g128_swiglu_tc<32, 2>(q, down, shgu, ld_shgu, tc);
        } else {
            dispatch_k2_dec_i8g128_swiglu_tc<32, 1>(q, down, shgu, ld_shgu, tc);
        }
#endif
    } else {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_dec_bf16_swiglu_tc<16, 8>(q, down, shgu, ld_shgu, tc);
        } else if (rpb == 4) {
            dispatch_k2_dec_bf16_swiglu_tc<16, 4>(q, down, shgu, ld_shgu, tc);
        } else {
            dispatch_k2_dec_bf16_swiglu_tc<16, 2>(q, down, shgu, ld_shgu, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_dec_bf16_swiglu_tc<32, 4>(q, down, shgu, ld_shgu, tc);
        } else if (rpb == 2) {
            dispatch_k2_dec_bf16_swiglu_tc<32, 2>(q, down, shgu, ld_shgu, tc);
        } else {
            dispatch_k2_dec_bf16_swiglu_tc<32, 1>(q, down, shgu, ld_shgu, tc);
        }
#endif
    }
}

bool q4s_k2_shexp_gu_swiglu_bf16_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return y != nullptr && q4s_k2_dec_bf16_supported(gate) && q4s_k2_dec_bf16_supported(up) &&
           gate.T == up.T && gate.w.n_in == up.w.n_in && gate.w.n_out == up.w.n_out &&
           gate.x == up.x && gate.ldx == up.ldx && gate.epi == q4_epi_none && up.epi == q4_epi_none;
}

void q4s_k2_shexp_gu_swiglu_bf16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y,
                                 const q4_gpu_caps * caps) {
    const int tc  = gate.T <= 1 ? 1 : (gate.T <= 2 ? 2 : (gate.T <= 4 ? 4 : 8));
    const int lpr = q4s_k2_bf16_pick_lpr(gate.w.n_in, gate.w.n_out);
    const int rpb = q4s_k2_bf16_pick_rpb(lpr, gate.w.n_out, caps);
    if (lpr == 128) {
        dispatch_k2_shexp_tc<128, 1>(q, gate, up, y, tc);
    } else if (lpr == 64) {
        if (rpb == 2) {
            dispatch_k2_shexp_tc<64, 2>(q, gate, up, y, tc);
        } else {
            dispatch_k2_shexp_tc<64, 1>(q, gate, up, y, tc);
        }
    } else {
#if Q4_SYCL_SG == 16
        if (rpb == 8) {
            dispatch_k2_shexp_tc<16, 8>(q, gate, up, y, tc);
        } else if (rpb == 4) {
            dispatch_k2_shexp_tc<16, 4>(q, gate, up, y, tc);
        } else {
            dispatch_k2_shexp_tc<16, 2>(q, gate, up, y, tc);
        }
#else
        if (rpb == 4) {
            dispatch_k2_shexp_tc<32, 4>(q, gate, up, y, tc);
        } else if (rpb == 2) {
            dispatch_k2_shexp_tc<32, 2>(q, gate, up, y, tc);
        } else {
            dispatch_k2_shexp_tc<32, 1>(q, gate, up, y, tc);
        }
#endif
    }
}

bool q4s_k2_router_supported(const q4a_router & a) {
    return a.T >= 1 && a.T <= 8 && a.ne == 256 && a.k0 >= 1 && a.k0 <= 16 && a.n_groups <= 1;
}

void q4s_k2_router(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k2_k_router>(q4s_range(1, 1, 1, q4s_k2_router_nt),
                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_k2_router_nt) {
                                            q4s_k2_router_body(q4_item(ndi), a);
                                        });
    });
}

void q4s_k2_dec_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k2_k_hc_up_mix_bf16<1>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_bf16<1>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_bf16<2>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_bf16<2>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_bf16<4>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_bf16<4>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_bf16<8>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_bf16<8>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_i8g128<1>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_i8g128<1>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_i8g128<2>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_i8g128<2>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_i8g128<4>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_i8g128<4>");
    q4s_check_kernel<q4s_k2_k_hc_up_mix_i8g128<8>>(q, q4s_k2_hc_nt, "q4s_k2_hc_up_mix_i8g128<8>");
    q4s_check_kernel<q4s_k2_k_router>(q, q4s_k2_router_nt, "q4s_k2_router");
#define Q4S_K2_CHK_BF16(LPR, RPB)                                                                                       \
    q4s_check_kernel<q4s_k2_k_dec_bf16<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16<" #LPR "," #RPB ",1>");         \
    q4s_check_kernel<q4s_k2_k_dec_bf16<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16<" #LPR "," #RPB ",2>");         \
    q4s_check_kernel<q4s_k2_k_dec_bf16<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16<" #LPR "," #RPB ",4>");         \
    q4s_check_kernel<q4s_k2_k_dec_bf16<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16<" #LPR "," #RPB ",8>");         \
    q4s_check_kernel<q4s_k2_k_dec_bf16_multi<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16_m<" #LPR "," #RPB ",1>"); \
    q4s_check_kernel<q4s_k2_k_dec_bf16_multi<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16_m<" #LPR "," #RPB ",2>"); \
    q4s_check_kernel<q4s_k2_k_dec_bf16_multi<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16_m<" #LPR "," #RPB ",4>"); \
    q4s_check_kernel<q4s_k2_k_dec_bf16_multi<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_dec_bf16_m<" #LPR "," #RPB ",8>"); \
    q4s_check_kernel<q4s_k2_k_shexp_gu_swiglu_bf16<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_shexp<" #LPR "," #RPB ",1>"); \
    q4s_check_kernel<q4s_k2_k_shexp_gu_swiglu_bf16<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_shexp<" #LPR "," #RPB ",2>"); \
    q4s_check_kernel<q4s_k2_k_shexp_gu_swiglu_bf16<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_shexp<" #LPR "," #RPB ",4>"); \
    q4s_check_kernel<q4s_k2_k_shexp_gu_swiglu_bf16<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_shexp<" #LPR "," #RPB ",8>");
#define Q4S_K2_CHK_I8(LPR, RPB)                                                                                           \
    q4s_check_kernel<q4s_k2_k_dec_i8g128<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_dec_i8<" #LPR "," #RPB ",1>");           \
    q4s_check_kernel<q4s_k2_k_dec_i8g128<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_dec_i8<" #LPR "," #RPB ",2>");           \
    q4s_check_kernel<q4s_k2_k_dec_i8g128<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_dec_i8<" #LPR "," #RPB ",4>");           \
    q4s_check_kernel<q4s_k2_k_dec_i8g128<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_dec_i8<" #LPR "," #RPB ",8>");           \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_multi<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_dec_i8_m<" #LPR "," #RPB ",1>");   \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_multi<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_dec_i8_m<" #LPR "," #RPB ",2>");   \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_multi<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_dec_i8_m<" #LPR "," #RPB ",4>");   \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_multi<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_dec_i8_m<" #LPR "," #RPB ",8>");
#define Q4S_K2_CHK_SW(LPR, RPB)                                                                                              \
    q4s_check_kernel<q4s_k2_k_dec_bf16_swiglu<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_bf16_sw<" #LPR "," #RPB ",1>");        \
    q4s_check_kernel<q4s_k2_k_dec_bf16_swiglu<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_bf16_sw<" #LPR "," #RPB ",2>");        \
    q4s_check_kernel<q4s_k2_k_dec_bf16_swiglu<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_bf16_sw<" #LPR "," #RPB ",4>");        \
    q4s_check_kernel<q4s_k2_k_dec_bf16_swiglu<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_bf16_sw<" #LPR "," #RPB ",8>");        \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_swiglu<LPR, RPB, 1>>(q, (LPR) * (RPB), "q4s_k2_i8_sw<" #LPR "," #RPB ",1>");        \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_swiglu<LPR, RPB, 2>>(q, (LPR) * (RPB), "q4s_k2_i8_sw<" #LPR "," #RPB ",2>");        \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_swiglu<LPR, RPB, 4>>(q, (LPR) * (RPB), "q4s_k2_i8_sw<" #LPR "," #RPB ",4>");        \
    q4s_check_kernel<q4s_k2_k_dec_i8g128_swiglu<LPR, RPB, 8>>(q, (LPR) * (RPB), "q4s_k2_i8_sw<" #LPR "," #RPB ",8>");
    Q4S_K2_CHK_BF16(128, 1)
    Q4S_K2_CHK_BF16(64, 1)
    Q4S_K2_CHK_BF16(64, 2)
    Q4S_K2_CHK_I8(64, 1)
    Q4S_K2_CHK_I8(64, 2)
#if Q4_SYCL_SG == 16
    Q4S_K2_CHK_BF16(16, 2)
    Q4S_K2_CHK_BF16(16, 4)
    Q4S_K2_CHK_BF16(16, 8)
    Q4S_K2_CHK_I8(16, 2)
    Q4S_K2_CHK_I8(16, 4)
    Q4S_K2_CHK_I8(16, 8)
    Q4S_K2_CHK_SW(16, 2)
    Q4S_K2_CHK_SW(16, 4)
    Q4S_K2_CHK_SW(16, 8)
#else
    Q4S_K2_CHK_BF16(32, 1)
    Q4S_K2_CHK_BF16(32, 2)
    Q4S_K2_CHK_BF16(32, 4)
    Q4S_K2_CHK_I8(32, 1)
    Q4S_K2_CHK_I8(32, 2)
    Q4S_K2_CHK_I8(32, 4)
    Q4S_K2_CHK_SW(32, 1)
    Q4S_K2_CHK_SW(32, 2)
    Q4S_K2_CHK_SW(32, 4)
#endif
#undef Q4S_K2_CHK_SW
#undef Q4S_K2_CHK_I8
#undef Q4S_K2_CHK_BF16
}
