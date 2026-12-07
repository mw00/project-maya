// Project Maya - qwen4moe
//
// gpu/q4k_dec_mm.h - high-bandwidth T = 1..8 coalesced exact FP32 GEMV kernels for dense decode projections
// (F32, BF16, Q5_K, Q8_0), single and 2/3-way multi-projection, plus fused Q5_K shared-expert gate+up+SwiGLU.
// Reads each weight block once across TC = 1, 2, 4 or 8 tokens with direct L1/L2 float4 loads of x (64-1024 B SMEM
// -> 100% SM occupancy), hardware q4_f16_to_f32, zero quant_fast launches, and deterministic q4_sum16 reductions
// portable across sub-group widths 16, 32 and 64.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4k_decode.h"
#include "q4k_gemv.h"
#include "q4k_gemvf.h"

#include <cstdint>

constexpr int q4k_dec_nt = 256;

Q4_DEV void q4d_ld4_x(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
    if (a16) {
        const q4f_w4 u = q4f_ld16(p);
        v0             = q4_as_f32(u.v[0]);
        v1             = q4_as_f32(u.v[1]);
        v2             = q4_as_f32(u.v[2]);
        v3             = q4_as_f32(u.v[3]);
    } else {
        v0 = p[0];
        v1 = p[1];
        v2 = p[2];
        v3 = p[3];
    }
}

template <int G32, uint32_t TYPE, int TC>
Q4_DEV void q4d_reduce_store(const q4_item & it, float * red, const q4a_mm & a, int r, int rho, int gi, int lane,
                             bool live, const float (&acc)[TC]) {
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = q4_sum16(it, acc[t]);
        if (l16 == 0) {
            red[t * 16 + g16] = s16;
        }
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < a.T) {
                float v = red[t * 16 + g0];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    v = v + red[t * 16 + g0 + k];
                }
                q4k_mm_store<TYPE>(a, r, t, v);
            }
        }
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_f32(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_f32: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_f32: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const float * row = (const float *) (base + (uint64_t) r * a.w.row_bytes);
        const bool    a16 = ((uintptr_t) row & 15u) == 0u;
        const int     n4  = n >> 2;
        for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
            float w0, w1, w2, w3;
            q4d_ld4_x(row + 4 * i, a16, w0, w1, w2, w3);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * x  = a.x + (int64_t) ct * a.ldx;
                float         x0, x1, x2, x3;
                q4d_ld4_x(x + 4 * i, xa16, x0, x1, x2, x3);
                acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
            }
        }
    }
    q4d_reduce_store<G32, q4::T_F32, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
}

template <int G32, int TC>
Q4_DEV void q4k_dec_bf16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 4, "q4k_dec_bf16: G32 is 1 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_bf16: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a4  = ((uintptr_t) row & 3u) == 0u;
        const int       n4  = n >> 2;
        for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
            const uint8_t * p  = row + 8 * i;
            const uint32_t  u0 = a4 ? q4q_ld32(p) : q4d_le32(p);
            const uint32_t  u1 = a4 ? q4q_ld32(p + 4) : q4d_le32(p + 4);
            const float     w0 = q4_as_f32((u0 & 0xffffu) << 16);
            const float     w1 = q4_as_f32(u0 & 0xffff0000u);
            const float     w2 = q4_as_f32((u1 & 0xffffu) << 16);
            const float     w3 = q4_as_f32(u1 & 0xffff0000u);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * x  = a.x + (int64_t) ct * a.ldx;
                float         x0, x1, x2, x3;
                q4d_ld4_x(x + 4 * i, xa16, x0, x1, x2, x3);
                acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
            }
        }
    }
    q4d_reduce_store<G32, q4::T_BF16, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
}

template <int G32, int TC>
Q4_DEV void q4k_dec_f16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_f16: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_f16: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a16 = ((uintptr_t) row & 15u) == 0u;
        const int       n8  = n >> 3;
        if (a16 && (n & 7) == 0) {
            const uint4 * row4 = reinterpret_cast<const uint4 *>(row);
            for (int i = gi * 32 + lane; i < n8; i += 32 * G32) {
                const uint4  pk = q4_ldcs_u4(row4 + i);
                const float2 f0 = q4_f16x2_to_f32x2(pk.x);
                const float2 f1 = q4_f16x2_to_f32x2(pk.y);
                const float2 f2 = q4_f16x2_to_f32x2(pk.z);
                const float2 f3 = q4_f16x2_to_f32x2(pk.w);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const int     ct = t < a.T ? t : 0;
                    const float * x  = a.x + (int64_t) ct * a.ldx + 8 * i;
                    float         x0, x1, x2, x3, x4, x5, x6, x7;
                    q4d_ld4_x(x, xa16, x0, x1, x2, x3);
                    q4d_ld4_x(x + 4, xa16, x4, x5, x6, x7);
                    float v = acc[t];
                    v       = q4_fma(f0.x, x0, v);
                    v       = q4_fma(f0.y, x1, v);
                    v       = q4_fma(f1.x, x2, v);
                    v       = q4_fma(f1.y, x3, v);
                    v       = q4_fma(f2.x, x4, v);
                    v       = q4_fma(f2.y, x5, v);
                    v       = q4_fma(f3.x, x6, v);
                    v       = q4_fma(f3.y, x7, v);
                    acc[t]  = v;
                }
            }
        } else {
            const bool a4 = ((uintptr_t) row & 3u) == 0u;
            const int  n4 = n >> 2;
            for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
                const uint8_t * p  = row + 8 * i;
                const uint32_t  u0 = a4 ? q4q_ld32(p) : q4d_le32(p);
                const uint32_t  u1 = a4 ? q4q_ld32(p + 4) : q4d_le32(p + 4);
                const float2    f0 = q4_f16x2_to_f32x2(u0);
                const float2    f1 = q4_f16x2_to_f32x2(u1);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const int     ct = t < a.T ? t : 0;
                    const float * x  = a.x + (int64_t) ct * a.ldx;
                    float         x0, x1, x2, x3;
                    q4d_ld4_x(x + 4 * i, xa16, x0, x1, x2, x3);
                    acc[t] = q4_fma(f0.x, x0, q4_fma(f0.y, x1, q4_fma(f1.x, x2, q4_fma(f1.y, x3, acc[t]))));
                }
            }
        }
    }
    q4d_reduce_store<G32, q4::T_F16, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
}

struct q4d_q5k_blk {
    float ql0, ql1, ql2, ql3;
    float qh0, qh1, qh2, qh3;
    float dsc0, dmn0, dsc1, dmn1;
};

Q4_DEV q4d_q5k_blk q4d_q5k_decode(const uint8_t * b, bool aligned4, int lane, int o, int s0_idx, int s1_idx) {
    const uint32_t dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
    const float    d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float    dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
    const uint32_t qh4  = aligned4 ? q4q_ld32(b + 16 + o) : q4d_le32(b + 16 + o);
    const uint32_t q4   = aligned4 ? q4q_ld32(b + 48 + 4 * lane) : q4d_le32(b + 48 + 4 * lane);
    int            sc0, mn0, sc1, mn1;
    q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
    q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
    q4d_q5k_blk w;
    w.ql0  = (float) ((q4 & 15u) + (((qh4 >> s0_idx) & 1u) << 4));
    w.ql1  = (float) (((q4 >> 8) & 15u) + (((qh4 >> (8 + s0_idx)) & 1u) << 4));
    w.ql2  = (float) (((q4 >> 16) & 15u) + (((qh4 >> (16 + s0_idx)) & 1u) << 4));
    w.ql3  = (float) (((q4 >> 24) & 15u) + (((qh4 >> (24 + s0_idx)) & 1u) << 4));
    w.qh0  = (float) (((q4 >> 4) & 15u) + (((qh4 >> s1_idx) & 1u) << 4));
    w.qh1  = (float) (((q4 >> 12) & 15u) + (((qh4 >> (8 + s1_idx)) & 1u) << 4));
    w.qh2  = (float) (((q4 >> 20) & 15u) + (((qh4 >> (16 + s1_idx)) & 1u) << 4));
    w.qh3  = (float) (((q4 >> 28) & 15u) + (((qh4 >> (24 + s1_idx)) & 1u) << 4));
    w.dsc0 = d * (float) sc0;
    w.dmn0 = -(dmin * (float) mn0);
    w.dsc1 = d * (float) sc1;
    w.dmn1 = -(dmin * (float) mn1);
    return w;
}

Q4_DEV float q4d_q5k_dot_decoded(const q4d_q5k_blk & w, float l0, float l1, float l2, float l3, float sl, float h0,
                                 float h1, float h2, float h3, float sh) {
    float slo = w.ql0 * l0;
    slo       = q4_fma(w.ql1, l1, slo);
    slo       = q4_fma(w.ql2, l2, slo);
    slo       = q4_fma(w.ql3, l3, slo);
    float shi = w.qh0 * h0;
    shi       = q4_fma(w.qh1, h1, shi);
    shi       = q4_fma(w.qh2, h2, shi);
    shi       = q4_fma(w.qh3, h3, shi);
    float res = w.dsc0 * slo;
    res       = q4_fma(w.dmn0, sl, res);
    res       = q4_fma(w.dsc1, shi, res);
    res       = q4_fma(w.dmn1, sh, res);
    return res;
}

template <int G32, int TC>
Q4_DEV void q4k_dec_q5k(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_q5k: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q5k: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row      = base + (uint64_t) r * a.w.row_bytes;
        const bool      aligned4 = ((uintptr_t) row & 3u) == 0u;
        const int       nb       = n / 256;
        const int       j64      = lane >> 3;
        const int       o        = (lane & 7) * 4;
        const int       s0_idx   = 2 * j64;
        const int       s1_idx   = s0_idx + 1;
        for (int bi = gi; bi < nb; bi += G32) {
            const q4d_q5k_blk w    = q4d_q5k_decode(row + (uint64_t) bi * 176u, aligned4, lane, o, s0_idx, s1_idx);
            const int         xoff = bi * 256 + 64 * j64 + o;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct  = t < a.T ? t : 0;
                const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
                float         l0, l1, l2, l3, h0, h1, h2, h3;
                q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                acc[t] = acc[t] + q4d_q5k_dot_decoded(w, l0, l1, l2, l3, (l0 + l1) + (l2 + l3), h0, h1, h2, h3,
                                                      (h0 + h1) + (h2 + h3));
            }
        }
    }
    q4d_reduce_store<G32, q4::T_Q5_K, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
}

// Q8_0 T = 1..8 vectorized: 8 threads per 32-value block (4 bytes via two 16-bit loads + float4 of x per token),
// 32 blocks per iteration across a 256-thread work-group (8 iterations total for n_in = 8192).
template <int G32, int TC>
Q4_DEV void q4k_dec_q8_0(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(G32 == 8, "q4k_dec_q8_0: G32 is 8 (1 row per 256-thread block)");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q8_0: TC is 1, 2, 4 or 8");
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       b_id = tid >> 3;  // 0..31: which Q8_0 block in this wave
    const int       b_ln = tid & 7;   // 0..7: 4-value chunk within the 32-value block
    const int       r    = it.bx();
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a2  = ((uintptr_t) row & 1u) == 0u;
        const int       nb  = n / 32;
        for (int bi = b_id; bi < nb; bi += 32) {
            const uint8_t * b   = row + (uint64_t) bi * 34u;
            const float     d   = q4_f16_to_f32((uint16_t) (a2 ? q4q_ld16(b) : q4d_le16(b)));
            const uint32_t  q01 = a2 ? q4q_ld16(b + 2 + 4 * b_ln) : q4d_le16(b + 2 + 4 * b_ln);
            const uint32_t  q23 = a2 ? q4q_ld16(b + 4 + 4 * b_ln) : q4d_le16(b + 4 + 4 * b_ln);
            const float     w0  = (float) (int) (int8_t) (q01 & 0xffu);
            const float     w1  = (float) (int) (int8_t) (q01 >> 8);
            const float     w2  = (float) (int) (int8_t) (q23 & 0xffu);
            const float     w3  = (float) (int) (int8_t) (q23 >> 8);
            const int       xoff = bi * 32 + 4 * b_ln;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * x  = a.x + (int64_t) ct * a.ldx + xoff;
                float         x0, x1, x2, x3;
                q4d_ld4_x(x, xa16, x0, x1, x2, x3);
                float s = w0 * x0;
                s       = q4_fma(w1, x1, s);
                s       = q4_fma(w2, x2, s);
                s       = q4_fma(w3, x3, s);
                acc[t]  = q4_fma(d, s, acc[t]);
            }
        }
    }
    q4d_reduce_store<8, q4::T_Q8_0, TC>(it, (float *) lds, a, r, 0, w32, lane, live, acc);
}

template <int G32, int TC>
Q4_DEV void q4k_shexp_gu_swiglu_q5k(const q4_item & it, unsigned char * lds, const q4a_mm & gate, const q4a_mm & up,
                                    float * y) {
    static_assert(G32 == 2 || G32 == 4, "q4k_shexp_gu_swiglu_q5k: G32 is 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_shexp_gu_swiglu_q5k: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = gate.w.n_in;
    float *         red  = (float *) lds;  // 32 * TC floats: 16 * TC for gate, 16 * TC for up
    const bool      xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    const uint8_t * bg   = q4d_expert(gate.w, 0);
    const uint8_t * bu   = q4d_expert(up.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = it.bx() * R + rho;
    const bool      live = bg != nullptr && bu != nullptr && r < gate.w.n_out;
    float           ag[TC];
    float           au[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
    if (live) {
        const uint8_t * rg  = bg + (uint64_t) r * gate.w.row_bytes;
        const uint8_t * ru  = bu + (uint64_t) r * up.w.row_bytes;
        const bool      ag4 = ((uintptr_t) rg & 3u) == 0u;
        const bool      au4 = ((uintptr_t) ru & 3u) == 0u;
        const int       nb  = n / 256;
        const int       j64 = lane >> 3;
        const int       o   = (lane & 7) * 4;
        const int       s0  = 2 * j64;
        const int       s1  = s0 + 1;
        for (int bi = gi; bi < nb; bi += G32) {
            const q4d_q5k_blk wg   = q4d_q5k_decode(rg + (uint64_t) bi * 176u, ag4, lane, o, s0, s1);
            const q4d_q5k_blk wu   = q4d_q5k_decode(ru + (uint64_t) bi * 176u, au4, lane, o, s0, s1);
            const int         xoff = bi * 256 + 64 * j64 + o;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct  = t < gate.T ? t : 0;
                const float * xlo = gate.x + (int64_t) ct * gate.ldx + xoff;
                float         l0, l1, l2, l3, h0, h1, h2, h3;
                q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                const float sl = (l0 + l1) + (l2 + l3);
                const float sh = (h0 + h1) + (h2 + h3);
                ag[t]          = ag[t] + q4d_q5k_dot_decoded(wg, l0, l1, l2, l3, sl, h0, h1, h2, h3, sh);
                au[t]          = au[t] + q4d_q5k_dot_decoded(wu, l0, l1, l2, l3, sl, h0, h1, h2, h3, sh);
            }
        }
    }
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float sg16 = q4_sum16(it, ag[t]);
        const float su16 = q4_sum16(it, au[t]);
        if (l16 == 0) {
            red[t * 16 + g16]        = sg16;
            red[(TC + t) * 16 + g16] = su16;
        }
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < gate.T) {
                float vg = red[t * 16 + g0];
                float vu = red[(TC + t) * 16 + g0];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    vg = vg + red[t * 16 + g0 + k];
                    vu = vu + red[(TC + t) * 16 + g0 + k];
                }
                y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
            }
        }
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_f32_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_f32<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_f32<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_f32<G32, TC>(it, lds, c, s0 + s1);
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_bf16_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                               const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_bf16<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_bf16<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_bf16<G32, TC>(it, lds, c, s0 + s1);
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_f16_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_f16<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_f16<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_f16<G32, TC>(it, lds, c, s0 + s1);
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_q5k_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q5k<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q5k<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_q5k<G32, TC>(it, lds, c, s0 + s1);
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_q4k(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_q4k: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q4k: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    float *         xs   = (float *) lds;
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * row      = live ? base + (uint64_t) r * a.w.row_bytes : nullptr;
    const bool      aligned4 = live && (((uintptr_t) row & 3u) == 0u);
    const int       nb       = n / 256;
    const int       j64      = lane >> 3;
    const int       o        = (lane & 7) * 4;
    const int       s0_idx   = 2 * j64;
    const int       s1_idx   = s0_idx + 1;
    if (G32 == 1) {
        for (int bi = 0; bi < nb; ++bi) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int ct      = t < a.T ? t : 0;
                xs[t * 256 + tid] = a.x[(int64_t) ct * a.ldx + bi * 256 + tid];
            }
            q4_sync(it);
            if (live) {
                const uint8_t * b    = row + (uint64_t) bi * 144u;
                const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
                const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
                int             sc0, mn0, sc1, mn1;
                q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
                q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
                const float dl0  = d * (float) sc0;
                const float ml0  = -(dmin * (float) mn0);
                const float dl1  = d * (float) sc1;
                const float ml1  = -(dmin * (float) mn1);
                const float q0   = (float) (q4 & 15u);
                const float q1   = (float) ((q4 >> 8) & 15u);
                const float q2   = (float) ((q4 >> 16) & 15u);
                const float q3   = (float) ((q4 >> 24) & 15u);
                const float p0   = (float) ((q4 >> 4) & 15u);
                const float p1   = (float) ((q4 >> 12) & 15u);
                const float p2   = (float) ((q4 >> 20) & 15u);
                const float p3   = (float) ((q4 >> 28) & 15u);
                const int   soff = 64 * j64 + o;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float * xlo = xs + t * 256 + soff;
                    const q4f_w4  vlo = q4f_ld16(xlo);
                    const q4f_w4  vhi = q4f_ld16(xlo + 32);
                    const float   l0 = q4_as_f32(vlo.v[0]), l1 = q4_as_f32(vlo.v[1]);
                    const float   l2 = q4_as_f32(vlo.v[2]), l3 = q4_as_f32(vlo.v[3]);
                    const float   h0 = q4_as_f32(vhi.v[0]), h1 = q4_as_f32(vhi.v[1]);
                    const float   h2 = q4_as_f32(vhi.v[2]), h3 = q4_as_f32(vhi.v[3]);
                    float slo = q0 * l0;
                    slo       = q4_fma(q1, l1, slo);
                    slo       = q4_fma(q2, l2, slo);
                    slo       = q4_fma(q3, l3, slo);
                    float shi = p0 * h0;
                    shi       = q4_fma(p1, h1, shi);
                    shi       = q4_fma(p2, h2, shi);
                    shi       = q4_fma(p3, h3, shi);
                    acc[t]    = q4_fma(dl0, slo, acc[t]);
                    acc[t]    = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc[t]);
                    acc[t]    = q4_fma(dl1, shi, acc[t]);
                    acc[t]    = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc[t]);
                }
            }
            q4_sync(it);
        }
    } else if (live) {
        const bool xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
        for (int bi = gi; bi < nb; bi += G32) {
            const uint8_t * b    = row + (uint64_t) bi * 144u;
            const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
            const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
            int             sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
            q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
            const float dl0  = d * (float) sc0;
            const float ml0  = -(dmin * (float) mn0);
            const float dl1  = d * (float) sc1;
            const float ml1  = -(dmin * (float) mn1);
            const float q0   = (float) (q4 & 15u);
            const float q1   = (float) ((q4 >> 8) & 15u);
            const float q2   = (float) ((q4 >> 16) & 15u);
            const float q3   = (float) ((q4 >> 24) & 15u);
            const float p0   = (float) ((q4 >> 4) & 15u);
            const float p1   = (float) ((q4 >> 12) & 15u);
            const float p2   = (float) ((q4 >> 20) & 15u);
            const float p3   = (float) ((q4 >> 28) & 15u);
            const int   xoff = bi * 256 + 64 * j64 + o;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct  = t < a.T ? t : 0;
                const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
                float         l0, l1, l2, l3, h0, h1, h2, h3;
                q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                float slo = q0 * l0;
                slo       = q4_fma(q1, l1, slo);
                slo       = q4_fma(q2, l2, slo);
                slo       = q4_fma(q3, l3, slo);
                float shi = p0 * h0;
                shi       = q4_fma(p1, h1, shi);
                shi       = q4_fma(p2, h2, shi);
                shi       = q4_fma(p3, h3, shi);
                acc[t]    = q4_fma(dl0, slo, acc[t]);
                acc[t]    = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc[t]);
                acc[t]    = q4_fma(dl1, shi, acc[t]);
                acc[t]    = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc[t]);
            }
        }
    }
    q4d_reduce_store<G32, q4::T_Q4_K, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
}

template <int G32, int TC>
Q4_DEV void q4k_dec_q4k_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                              const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q4k<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q4k<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_q4k<G32, TC>(it, lds, c, s0 + s1);
    }
}

inline bool q4g_dec_mm_supported(const q4a_mm & a) {
    if (a.T < 1 || a.T > 8 || a.cols != nullptr || a.tiles != nullptr || a.w.n_out <= 0 || a.w.n_in <= 0 ||
        a.x == nullptr || a.y == nullptr) {
        return false;
    }
#if defined(Q4_GPU_HIP)
    if (a.w.type == q4::T_F32) {
        return (a.w.n_in % 128) == 0;
    }
    if (a.w.type == q4::T_BF16) {
        return a.T == 1 && (a.w.n_in % 128) == 0;
    }
    if (a.w.type == q4::T_Q5_K) {
        return a.T == 1 && (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_Q8_0) {
        return (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 8;
    }
    return false;
#else
    if (a.w.type == q4::T_F32 || a.w.type == q4::T_BF16 || a.w.type == q4::T_F16) {
        return (a.w.n_in % 128) == 0;
    }
    if (a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K) {
        return (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_Q8_0) {
        return (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 32 && a.w.n_out <= 1024;
    }
    return false;
#endif
}

inline bool q4g_dec_mm_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 3) {
        return false;
    }
    const uint32_t ty = a[0].w.type;
    if (ty != q4::T_F32 && ty != q4::T_BF16 && ty != q4::T_F16 && ty != q4::T_Q4_K && ty != q4::T_Q5_K) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4g_dec_mm_supported(a[i]) || a[i].w.type != ty || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
            a[i].x != a[0].x || a[i].ldx != a[0].ldx || a[i].epi != q4_epi_none || a[i].col_scale != nullptr ||
            a[i].y2 != nullptr) {
            return false;
        }
    }
    return true;
}

inline bool q4g_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return y != nullptr && gate.T >= 1 && gate.T <= 8 && up.T == gate.T && gate.w.type == q4::T_Q5_K &&
           up.w.type == q4::T_Q5_K && gate.w.n_in == up.w.n_in && gate.w.n_out == up.w.n_out &&
           (gate.w.n_in % 256) == 0 && (gate.w.n_in / 256) >= 4 && gate.w.n_out > 0 && gate.x != nullptr &&
           gate.x == up.x && gate.ldx == up.ldx && gate.cols == nullptr && up.cols == nullptr;
}

void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a);
void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n);
void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y);
void q4g_dec_mm_check();
