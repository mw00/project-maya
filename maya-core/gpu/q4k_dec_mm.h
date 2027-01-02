// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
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
#include <type_traits>

constexpr int q4k_dec_nt = 256;

#if defined(Q4_GPU_HIP)
typedef uint32_t q4d_v4u_hip __attribute__((ext_vector_type(4)));
typedef float    q4d_v4f_hip __attribute__((ext_vector_type(4)));
#    if defined(__HIP_DEVICE_COMPILE__)
typedef const q4d_v4u_hip __attribute__((address_space(1))) * q4d_gptr_v4u_hip;
#    endif
#endif

Q4_DEV q4f_w4 q4d_ld16_g(const void * p) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const q4d_v4u_hip uv = *reinterpret_cast<q4d_gptr_v4u_hip>(reinterpret_cast<uintptr_t>(p));
    q4f_w4            out;
    out.v[0] = uv[0];
    out.v[1] = uv[1];
    out.v[2] = uv[2];
    out.v[3] = uv[3];
    return out;
#else
    return q4f_ld16(p);
#endif
}

Q4_DEV q4f_w4 q4d_ld16_stream(const void * p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    q4f_w4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
                 : "l"(p));
    return r;
#else
    return q4d_ld16_g(p);
#endif
}

Q4_DEV void q4d_ld4_xg(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
    if (a16) {
        const q4f_w4 u = q4d_ld16_g(p);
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
    static_assert(G32 == 1 || G32 == 2 || G32 == 4 || G32 == 8, "q4k_dec_f32: G32 is 1, 2, 4 or 8");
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
#if defined(Q4_GPU_HIP)
    if (live) {
        const float * row  = (const float *) (base + (uint64_t) r * a.w.row_bytes);
        const bool    al16 = (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u);
        const int     n4   = n >> 2;
        if constexpr (TC == 1) {
            const int     step = 32 * G32;
            int           i    = gi * 32 + lane;
            const float * x0p  = a.x;
            if (al16 && xa16) {
                const q4d_v4f_hip * rw4 = (const q4d_v4f_hip *) row;
                const q4d_v4f_hip * xw4 = (const q4d_v4f_hip *) x0p;
                for (; i + 3 * step < n4; i += 4 * step) {
                    const q4d_v4f_hip w0 = rw4[i];
                    const q4d_v4f_hip w1 = rw4[i + step];
                    const q4d_v4f_hip w2 = rw4[i + 2 * step];
                    const q4d_v4f_hip w3 = rw4[i + 3 * step];
                    const q4d_v4f_hip x0 = xw4[i];
                    const q4d_v4f_hip x1 = xw4[i + step];
                    const q4d_v4f_hip x2 = xw4[i + 2 * step];
                    const q4d_v4f_hip x3 = xw4[i + 3 * step];
                    acc[0] = q4_fma(w0[0], x0[0], q4_fma(w0[1], x0[1], q4_fma(w0[2], x0[2], q4_fma(w0[3], x0[3], acc[0]))));
                    acc[0] = q4_fma(w1[0], x1[0], q4_fma(w1[1], x1[1], q4_fma(w1[2], x1[2], q4_fma(w1[3], x1[3], acc[0]))));
                    acc[0] = q4_fma(w2[0], x2[0], q4_fma(w2[1], x2[1], q4_fma(w2[2], x2[2], q4_fma(w2[3], x2[3], acc[0]))));
                    acc[0] = q4_fma(w3[0], x3[0], q4_fma(w3[1], x3[1], q4_fma(w3[2], x3[2], q4_fma(w3[3], x3[3], acc[0]))));
                }
                for (; i < n4; i += step) {
                    const q4d_v4f_hip wv = rw4[i];
                    const q4d_v4f_hip xv = xw4[i];
                    acc[0] = q4_fma(wv[0], xv[0], q4_fma(wv[1], xv[1], q4_fma(wv[2], xv[2], q4_fma(wv[3], xv[3], acc[0]))));
                }
            } else {
                for (; i < n4; i += step) {
                    float w0, w1, w2, w3;
                    if (al16) {
                        const q4d_v4f_hip wv = *(const q4d_v4f_hip *) (row + 4 * i);
                        w0 = wv[0]; w1 = wv[1]; w2 = wv[2]; w3 = wv[3];
                    } else {
                        const float * wp = row + 4 * i;
                        w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
                    }
                    const float * xp = x0p + 4 * i;
                    float x0, x1, x2, x3;
                    if (xa16) {
                        const q4d_v4f_hip xv = *(const q4d_v4f_hip *) xp;
                        x0 = xv[0]; x1 = xv[1]; x2 = xv[2]; x3 = xv[3];
                    } else {
                        x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                    }
                    acc[0] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[0]))));
                }
            }
        } else {
            for (int i = gi * 32 + lane; i < n4; i += 32 * G32) {
                float w0, w1, w2, w3;
                if (al16) {
                    const q4d_v4f_hip wv = *(const q4d_v4f_hip *) (row + 4 * i);
                    w0 = wv[0]; w1 = wv[1]; w2 = wv[2]; w3 = wv[3];
                } else {
                    const float * wp = row + 4 * i;
                    w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3];
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + 4 * i;
                        float         x0, x1, x2, x3;
                        if (xa16) {
                            const q4d_v4f_hip xv = *(const q4d_v4f_hip *) xp;
                            x0 = xv[0]; x1 = xv[1]; x2 = xv[2]; x3 = xv[3];
                        } else {
                            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                        }
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                    }
                }
            }
        }
    }
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_F32>(a, r, t, v);
            }
        }
    } else {
        q4d_reduce_store<G32, q4::T_F32, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
    }
#else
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
#endif
}

template <int G32, int TC>
Q4_DEV void q4k_dec_bf16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 4 || G32 == 8, "q4k_dec_bf16: G32 is 1, 4 or 8");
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
#if defined(Q4_GPU_HIP)
    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const bool      al16 = (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u) && ((n & 7) == 0);
        if (al16) {
            const int n8 = n >> 3;
            for (int i = gi * 32 + lane; i < n8; i += 32 * G32) {
                const q4d_v4u_hip uv = *(const q4d_v4u_hip *) (row + 16 * i);
                const float       w0 = q4_as_f32((uv[0] & 0xffffu) << 16);
                const float       w1 = q4_as_f32(uv[0] & 0xffff0000u);
                const float       w2 = q4_as_f32((uv[1] & 0xffffu) << 16);
                const float       w3 = q4_as_f32(uv[1] & 0xffff0000u);
                const float       w4 = q4_as_f32((uv[2] & 0xffffu) << 16);
                const float       w5 = q4_as_f32(uv[2] & 0xffff0000u);
                const float       w6 = q4_as_f32((uv[3] & 0xffffu) << 16);
                const float       w7 = q4_as_f32(uv[3] & 0xffff0000u);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + 8 * i;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        if (xa16) {
                            const q4d_v4f_hip xa = *(const q4d_v4f_hip *) xp;
                            const q4d_v4f_hip xb = *(const q4d_v4f_hip *) (xp + 4);
                            x0 = xa[0]; x1 = xa[1]; x2 = xa[2]; x3 = xa[3];
                            x4 = xb[0]; x5 = xb[1]; x6 = xb[2]; x7 = xb[3];
                        } else {
                            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                            x4 = xp[4]; x5 = xp[5]; x6 = xp[6]; x7 = xp[7];
                        }
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                        acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                    }
                }
            }
        } else {
            const bool a4 = ((uintptr_t) row & 3u) == 0u;
            const int  n4 = n >> 2;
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
                    if (TC == 1 || t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + 4 * i;
                        float         x0, x1, x2, x3;
                        q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                    }
                }
            }
        }
    }
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_BF16>(a, r, t, v);
            }
        }
    } else {
        q4d_reduce_store<G32, q4::T_BF16, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
    }
#else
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
#endif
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
#if defined(Q4_GPU_HIP)
    const bool al16     = live && (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u);
    const int  blk_in_w = lane >> 3;
    const int  l8       = lane & 7;
    const int  j64      = l8 >> 1;
    const int  sub16    = (l8 & 1) * 16;
    const bool hi64     = j64 >= 2;
    const int  sh       = (2 * (j64 & 1)) * 8;
    const int  s0_idx   = 2 * j64;
    const int  s1_idx   = s0_idx + 1;
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       nb  = n / 256;
        for (int bi0 = gi * 4; bi0 < nb; bi0 += G32 * 4) {
            const int bi = bi0 + blk_in_w;
            if (bi < nb) {
                const uint8_t * b = row + (uint64_t) bi * 176u;
                uint32_t        dm, s0, s1, s2;
                uint32_t        qhv[4], qsv[4];
                if (al16) {
                    const q4d_v4u_hip hdr = *(const q4d_v4u_hip *) b;
                    const q4d_v4u_hip qh4 = *(const q4d_v4u_hip *) (b + 16 + sub16);
                    const q4d_v4u_hip qs4 = *(const q4d_v4u_hip *) (b + 48 + 16 * l8);
                    dm = hdr[0]; s0 = hdr[1]; s1 = hdr[2]; s2 = hdr[3];
                    qhv[0] = qh4[0]; qhv[1] = qh4[1]; qhv[2] = qh4[2]; qhv[3] = qh4[3];
                    qsv[0] = qs4[0]; qsv[1] = qs4[1]; qsv[2] = qs4[2]; qsv[3] = qs4[3];
                } else {
                    dm     = q4d_le32(b);
                    s0     = q4d_le32(b + 4);
                    s1     = q4d_le32(b + 8);
                    s2     = q4d_le32(b + 12);
                    qhv[0] = q4d_le32(b + 16 + sub16);
                    qhv[1] = q4d_le32(b + 20 + sub16);
                    qhv[2] = q4d_le32(b + 24 + sub16);
                    qhv[3] = q4d_le32(b + 28 + sub16);
                    qsv[0] = q4d_le32(b + 48 + 16 * l8);
                    qsv[1] = q4d_le32(b + 52 + 16 * l8);
                    qsv[2] = q4d_le32(b + 56 + 16 * l8);
                    qsv[3] = q4d_le32(b + 60 + 16 * l8);
                }
                uint32_t sc0, sc1, mn0, mn1;
                if (!hi64) {
                    sc0 = (s0 >> sh) & 63u;
                    sc1 = (s0 >> (sh + 8)) & 63u;
                    mn0 = (s1 >> sh) & 63u;
                    mn1 = (s1 >> (sh + 8)) & 63u;
                } else {
                    const uint32_t b8 = (s2 >> sh) & 255u;
                    const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
                    sc0 = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
                    sc1 = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
                    mn0 = (b8 >> 4)  | (((s1 >> (sh + 6)) & 3u) << 4);
                    mn1 = (b9 >> 4)  | (((s1 >> (sh + 14)) & 3u) << 4);
                }
                const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                const float dl0  = d * (float) sc0;
                const float ml0  = -(dmin * (float) mn0);
                const float dl1  = d * (float) sc1;
                const float ml1  = -(dmin * (float) mn1);
                const int xoff = bi * 256 + 64 * j64 + sub16;
                float     slo[TC], shi[TC], xls[TC], xhs[TC];
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    slo[t] = 0.0f;
                    shi[t] = 0.0f;
                    xls[t] = 0.0f;
                    xhs[t] = 0.0f;
                }
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint32_t q4 = qsv[k];
                    const uint32_t qh = qhv[k];
                    const float    q0 = (float) ((q4 & 15u) + (((qh >> s0_idx) & 1u) << 4));
                    const float    q1 = (float) (((q4 >> 8) & 15u) + (((qh >> (8 + s0_idx)) & 1u) << 4));
                    const float    q2 = (float) (((q4 >> 16) & 15u) + (((qh >> (16 + s0_idx)) & 1u) << 4));
                    const float    q3 = (float) (((q4 >> 24) & 15u) + (((qh >> (24 + s0_idx)) & 1u) << 4));
                    const float    p0 = (float) (((q4 >> 4) & 15u) + (((qh >> s1_idx) & 1u) << 4));
                    const float    p1 = (float) (((q4 >> 12) & 15u) + (((qh >> (8 + s1_idx)) & 1u) << 4));
                    const float    p2 = (float) (((q4 >> 20) & 15u) + (((qh >> (16 + s1_idx)) & 1u) << 4));
                    const float    p3 = (float) (((q4 >> 28) & 15u) + (((qh >> (24 + s1_idx)) & 1u) << 4));
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            const float * xlo = a.x + (int64_t) t * a.ldx + xoff + 4 * k;
                            float         l0, l1, l2, l3, h0, h1, h2, h3;
                            if (xa16) {
                                const q4d_v4f_hip vlo = *(const q4d_v4f_hip *) xlo;
                                const q4d_v4f_hip vhi = *(const q4d_v4f_hip *) (xlo + 32);
                                l0 = vlo[0]; l1 = vlo[1]; l2 = vlo[2]; l3 = vlo[3];
                                h0 = vhi[0]; h1 = vhi[1]; h2 = vhi[2]; h3 = vhi[3];
                            } else {
                                l0 = xlo[0]; l1 = xlo[1]; l2 = xlo[2]; l3 = xlo[3];
                                h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                            }
                            xls[t] = xls[t] + ((l0 + l1) + (l2 + l3));
                            xhs[t] = xhs[t] + ((h0 + h1) + (h2 + h3));
                            slo[t] = q4_fma(q0, l0, q4_fma(q1, l1, q4_fma(q2, l2, q4_fma(q3, l3, slo[t]))));
                            shi[t] = q4_fma(p0, h0, q4_fma(p1, h1, q4_fma(p2, h2, q4_fma(p3, h3, shi[t]))));
                        }
                    }
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        acc[t] = q4_fma(dl0, slo[t], acc[t]);
                        acc[t] = q4_fma(ml0, xls[t], acc[t]);
                        acc[t] = q4_fma(dl1, shi[t], acc[t]);
                        acc[t] = q4_fma(ml1, xhs[t], acc[t]);
                    }
                }
            }
        }
    }
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_Q5_K>(a, r, t, v);
            }
        }
    } else {
        q4d_reduce_store<G32, q4::T_Q5_K, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
    }
#else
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
#endif
}

// Q8_0 T = 1..8 vectorized: 8 threads per 32-value block (CUDA) or 2 threads per 32-value block via 16-byte loads
// (HIP: 128 blocks per iteration across a 256-thread work-group).
template <int G32, int TC>
Q4_DEV void q4k_dec_q8_0(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 8, "q4k_dec_q8_0: G32 is 8 (1 row per 256-thread block)");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q8_0: TC is 1, 2, 4 or 8");
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx() - bx0;
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
#if defined(Q4_GPU_HIP)
    if (live) {
        const uint8_t * row      = base + (uint64_t) r * a.w.row_bytes;
        const int       nb       = n / 32;
        const int       b_in_blk = tid >> 1;  // 0..127
        const int       half     = tid & 1;   // 0..1 (16 int8 values)
        for (int bi = b_in_blk; bi < nb; bi += 128) {
            const uint8_t * b = row + (uint64_t) bi * 34u;
            uint16_t        dh;
            __builtin_memcpy(&dh, b, 2);
            const float d = q4_f16_to_f32(dh);
            uint32_t    qw[4];
            __builtin_memcpy(qw, b + 2 + half * 16, 16);
            const int xoff = bi * 32 + half * 16;
            float     s[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                s[t] = 0.0f;
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = qw[k];
                const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                const float    w3 = (float) (int) (int8_t) (q >> 24);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + xoff + 4 * k;
                        float         x0, x1, x2, x3;
                        if (xa16) {
                            const q4d_v4f_hip xv = *(const q4d_v4f_hip *) xp;
                            x0 = xv[0]; x1 = xv[1]; x2 = xv[2]; x3 = xv[3];
                        } else {
                            x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                        }
                        s[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, s[t]))));
                    }
                }
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    acc[t] = q4_fma(d, s[t], acc[t]);
                }
            }
        }
    }
#else
    const int b_id = tid >> 3;  // 0..31: which Q8_0 block in this wave
    const int b_ln = tid & 7;   // 0..7: 4-value chunk within the 32-value block
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a2  = ((uintptr_t) row & 1u) == 0u;
        const int       nb  = n / 32;
        for (int bi = b_id; bi < nb; bi += 32) {
            const uint8_t * b    = row + (uint64_t) bi * 34u;
            const float     d    = q4_f16_to_f32((uint16_t) (a2 ? q4q_ld16(b) : q4d_le16(b)));
            const uint8_t * qp   = b + 2 + 4 * b_ln;
            uint32_t        q32;
            if (a2 && (((uintptr_t) qp & 3u) == 0u)) {
                q32 = q4q_ld32(qp);
            } else {
                const uint32_t q01 = a2 ? q4q_ld16(qp) : q4d_le16(qp);
                const uint32_t q23 = a2 ? q4q_ld16(qp + 2) : q4d_le16(qp + 2);
                q32                = q01 | (q23 << 16);
            }
            const float     w0   = (float) (int) (int8_t) (q32 & 0xffu);
            const float     w1   = (float) (int) (int8_t) ((q32 >> 8) & 0xffu);
            const float     w2   = (float) (int) (int8_t) ((q32 >> 16) & 0xffu);
            const float     w3   = (float) (int) (int8_t) (q32 >> 24);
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
#endif
    q4d_reduce_store<8, q4::T_Q8_0, TC>(it, (float *) lds, a, r, 0, w32, lane, live, acc);
}

#if defined(Q4_GPU_CUDA)
// CUDA fused Q8_0 shared-expert gate + up + SwiGLU (1 row per 256-thread CTA, direct load, exact FP32 x).
template <int TC>
Q4_DEV void q4k_shexp_gu_swiglu_q8_0_cu(const q4_item & it, unsigned char * lds, const q4a_mm & gate, const q4a_mm & up,
                                        float * y) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_shexp_gu_swiglu_q8_0_cu: TC is 1, 2, 4 or 8");
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx();
    const uint8_t * bg   = q4d_expert(gate.w, 0);
    const uint8_t * bu   = q4d_expert(up.w, 0);
    const bool      live = bg != nullptr && bu != nullptr && r < gate.w.n_out;
    const bool      xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    const int       nb   = gate.w.n_in / 32;
    const int       b_id = tid >> 3;
    const int       b_ln = tid & 7;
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
        const bool      ag2 = ((uintptr_t) rg & 1u) == 0u;
        const bool      au2 = ((uintptr_t) ru & 1u) == 0u;
        for (int bi = b_id; bi < nb; bi += 32) {
            const uint8_t * bgp  = rg + (uint64_t) bi * 34u;
            const uint8_t * bup  = ru + (uint64_t) bi * 34u;
            const float     dg   = q4_f16_to_f32((uint16_t) (ag2 ? q4q_ld16(bgp) : q4d_le16(bgp)));
            const float     du   = q4_f16_to_f32((uint16_t) (au2 ? q4q_ld16(bup) : q4d_le16(bup)));
            const uint32_t  g01  = ag2 ? q4q_ld16(bgp + 2 + 4 * b_ln) : q4d_le16(bgp + 2 + 4 * b_ln);
            const uint32_t  g23  = ag2 ? q4q_ld16(bgp + 4 + 4 * b_ln) : q4d_le16(bgp + 4 + 4 * b_ln);
            const uint32_t  u01  = au2 ? q4q_ld16(bup + 2 + 4 * b_ln) : q4d_le16(bup + 2 + 4 * b_ln);
            const uint32_t  u23  = au2 ? q4q_ld16(bup + 4 + 4 * b_ln) : q4d_le16(bup + 4 + 4 * b_ln);
            const float     gw0  = (float) (int) (int8_t) (g01 & 0xffu);
            const float     gw1  = (float) (int) (int8_t) (g01 >> 8);
            const float     gw2  = (float) (int) (int8_t) (g23 & 0xffu);
            const float     gw3  = (float) (int) (int8_t) (g23 >> 8);
            const float     uw0  = (float) (int) (int8_t) (u01 & 0xffu);
            const float     uw1  = (float) (int) (int8_t) (u01 >> 8);
            const float     uw2  = (float) (int) (int8_t) (u23 & 0xffu);
            const float     uw3  = (float) (int) (int8_t) (u23 >> 8);
            const int       xoff = bi * 32 + 4 * b_ln;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < gate.T ? t : 0;
                const float * x  = gate.x + (int64_t) ct * gate.ldx + xoff;
                float         x0, x1, x2, x3;
                q4d_ld4_x(x, xa16, x0, x1, x2, x3);
                float sg = gw0 * x0;
                sg       = q4_fma(gw1, x1, sg);
                sg       = q4_fma(gw2, x2, sg);
                sg       = q4_fma(gw3, x3, sg);
                ag[t]    = q4_fma(dg, sg, ag[t]);
                float su = uw0 * x0;
                su       = q4_fma(uw1, x1, su);
                su       = q4_fma(uw2, x2, su);
                su       = q4_fma(uw3, x3, su);
                au[t]    = q4_fma(du, su, au[t]);
            }
        }
    }
    float *   red = (float *) lds;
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
    if (live && w32 == 0 && lane == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < gate.T) {
                float vg = red[t * 16];
                float vu = red[(TC + t) * 16];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) {
                    vg = vg + red[t * 16 + k];
                    vu = vu + red[(TC + t) * 16 + k];
                }
                y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
            }
        }
    }
}
#endif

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
#if defined(Q4_GPU_HIP)
    if (live) {
        const uint8_t * rg      = bg + (uint64_t) r * gate.w.row_bytes;
        const uint8_t * ru      = bu + (uint64_t) r * up.w.row_bytes;
        const bool      al16    = (((uintptr_t) bg & 15u) == 0u) && (((uintptr_t) bu & 15u) == 0u) &&
                                  ((gate.w.row_bytes & 15u) == 0u) && ((up.w.row_bytes & 15u) == 0u);
        const int       nb      = n / 256;
        const int       blk_in_w = lane >> 3;
        const int       l8      = lane & 7;
        const int       j64     = l8 >> 1;
        const int       sub16   = (l8 & 1) * 16;
        const bool      hi64    = j64 >= 2;
        const int       sh      = (2 * (j64 & 1)) * 8;
        const int       s0_idx  = 2 * j64;
        const int       s1_idx  = s0_idx + 1;
        for (int bi0 = gi * 4; bi0 < nb; bi0 += G32 * 4) {
            const int bi = bi0 + blk_in_w;
            if (bi < nb) {
                const uint8_t * bgb = rg + (uint64_t) bi * 176u;
                const uint8_t * bub = ru + (uint64_t) bi * 176u;
                uint32_t        g_dm, g_s0, g_s1, g_s2, g_qh[4], g_qs[4];
                uint32_t        u_dm, u_s0, u_s1, u_s2, u_qh[4], u_qs[4];
                if (al16) {
                    const q4d_v4u_hip gh = *(const q4d_v4u_hip *) bgb;
                    const q4d_v4u_hip gq = *(const q4d_v4u_hip *) (bgb + 16 + sub16);
                    const q4d_v4u_hip gs = *(const q4d_v4u_hip *) (bgb + 48 + 16 * l8);
                    const q4d_v4u_hip uh = *(const q4d_v4u_hip *) bub;
                    const q4d_v4u_hip uq = *(const q4d_v4u_hip *) (bub + 16 + sub16);
                    const q4d_v4u_hip us = *(const q4d_v4u_hip *) (bub + 48 + 16 * l8);
                    g_dm = gh[0]; g_s0 = gh[1]; g_s1 = gh[2]; g_s2 = gh[3];
                    u_dm = uh[0]; u_s0 = uh[1]; u_s1 = uh[2]; u_s2 = uh[3];
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        g_qh[k] = gq[k]; g_qs[k] = gs[k];
                        u_qh[k] = uq[k]; u_qs[k] = us[k];
                    }
                } else {
                    g_dm = q4d_le32(bgb); g_s0 = q4d_le32(bgb + 4); g_s1 = q4d_le32(bgb + 8); g_s2 = q4d_le32(bgb + 12);
                    u_dm = q4d_le32(bub); u_s0 = q4d_le32(bub + 4); u_s1 = q4d_le32(bub + 8); u_s2 = q4d_le32(bub + 12);
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        g_qh[k] = q4d_le32(bgb + 16 + sub16 + 4 * k);
                        g_qs[k] = q4d_le32(bgb + 48 + 16 * l8 + 4 * k);
                        u_qh[k] = q4d_le32(bub + 16 + sub16 + 4 * k);
                        u_qs[k] = q4d_le32(bub + 48 + 16 * l8 + 4 * k);
                    }
                }
                auto unpack_sm = [&](uint32_t dm, uint32_t s0v, uint32_t s1v, uint32_t s2v,
                                     float & dl0, float & ml0, float & dl1, float & ml1) {
                    uint32_t sc0, sc1, mn0, mn1;
                    if (!hi64) {
                        sc0 = (s0v >> sh) & 63u; sc1 = (s0v >> (sh + 8)) & 63u;
                        mn0 = (s1v >> sh) & 63u; mn1 = (s1v >> (sh + 8)) & 63u;
                    } else {
                        const uint32_t b8 = (s2v >> sh) & 255u;
                        const uint32_t b9 = (s2v >> (sh + 8)) & 255u;
                        sc0 = (b8 & 15u) | (((s0v >> (sh + 6)) & 3u) << 4);
                        sc1 = (b9 & 15u) | (((s0v >> (sh + 14)) & 3u) << 4);
                        mn0 = (b8 >> 4)  | (((s1v >> (sh + 6)) & 3u) << 4);
                        mn1 = (b9 >> 4)  | (((s1v >> (sh + 14)) & 3u) << 4);
                    }
                    const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                    const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                    dl0 = d * (float) sc0; ml0 = -(dmin * (float) mn0);
                    dl1 = d * (float) sc1; ml1 = -(dmin * (float) mn1);
                };
                float g_dl0, g_ml0, g_dl1, g_ml1, u_dl0, u_ml0, u_dl1, u_ml1;
                unpack_sm(g_dm, g_s0, g_s1, g_s2, g_dl0, g_ml0, g_dl1, g_ml1);
                unpack_sm(u_dm, u_s0, u_s1, u_s2, u_dl0, u_ml0, u_dl1, u_ml1);
                const int xoff = bi * 256 + 64 * j64 + sub16;
                if constexpr (TC == 1) {
                    const float * xlo  = gate.x + xoff;
                    float         gslo = 0.0f, gshi = 0.0f, uslo = 0.0f, ushi = 0.0f;
                    float         xls = 0.0f, xhs = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        float l0, l1, l2, l3, h0, h1, h2, h3;
                        if (xa16) {
                            const q4d_v4f_hip vlo = *(const q4d_v4f_hip *) (xlo + 4 * k);
                            const q4d_v4f_hip vhi = *(const q4d_v4f_hip *) (xlo + 32 + 4 * k);
                            l0 = vlo[0]; l1 = vlo[1]; l2 = vlo[2]; l3 = vlo[3];
                            h0 = vhi[0]; h1 = vhi[1]; h2 = vhi[2]; h3 = vhi[3];
                        } else {
                            const float * pl = xlo + 4 * k;
                            const float * ph = xlo + 32 + 4 * k;
                            l0 = pl[0]; l1 = pl[1]; l2 = pl[2]; l3 = pl[3];
                            h0 = ph[0]; h1 = ph[1]; h2 = ph[2]; h3 = ph[3];
                        }
                        xls = xls + ((l0 + l1) + (l2 + l3));
                        xhs = xhs + ((h0 + h1) + (h2 + h3));
                        const uint32_t g4 = g_qs[k], gh = g_qh[k];
                        gslo = q4_fma((float) ((g4 & 15u) + (((gh >> s0_idx) & 1u) << 4)), l0, gslo);
                        gslo = q4_fma((float) (((g4 >> 8) & 15u) + (((gh >> (8 + s0_idx)) & 1u) << 4)), l1, gslo);
                        gslo = q4_fma((float) (((g4 >> 16) & 15u) + (((gh >> (16 + s0_idx)) & 1u) << 4)), l2, gslo);
                        gslo = q4_fma((float) (((g4 >> 24) & 15u) + (((gh >> (24 + s0_idx)) & 1u) << 4)), l3, gslo);
                        gshi = q4_fma((float) (((g4 >> 4) & 15u) + (((gh >> s1_idx) & 1u) << 4)), h0, gshi);
                        gshi = q4_fma((float) (((g4 >> 12) & 15u) + (((gh >> (8 + s1_idx)) & 1u) << 4)), h1, gshi);
                        gshi = q4_fma((float) (((g4 >> 20) & 15u) + (((gh >> (16 + s1_idx)) & 1u) << 4)), h2, gshi);
                        gshi = q4_fma((float) (((g4 >> 28) & 15u) + (((gh >> (24 + s1_idx)) & 1u) << 4)), h3, gshi);
                        const uint32_t u4 = u_qs[k], uh = u_qh[k];
                        uslo = q4_fma((float) ((u4 & 15u) + (((uh >> s0_idx) & 1u) << 4)), l0, uslo);
                        uslo = q4_fma((float) (((u4 >> 8) & 15u) + (((uh >> (8 + s0_idx)) & 1u) << 4)), l1, uslo);
                        uslo = q4_fma((float) (((u4 >> 16) & 15u) + (((uh >> (16 + s0_idx)) & 1u) << 4)), l2, uslo);
                        uslo = q4_fma((float) (((u4 >> 24) & 15u) + (((uh >> (24 + s0_idx)) & 1u) << 4)), l3, uslo);
                        ushi = q4_fma((float) (((u4 >> 4) & 15u) + (((uh >> s1_idx) & 1u) << 4)), h0, ushi);
                        ushi = q4_fma((float) (((u4 >> 12) & 15u) + (((uh >> (8 + s1_idx)) & 1u) << 4)), h1, ushi);
                        ushi = q4_fma((float) (((u4 >> 20) & 15u) + (((uh >> (16 + s1_idx)) & 1u) << 4)), h2, ushi);
                        ushi = q4_fma((float) (((u4 >> 28) & 15u) + (((uh >> (24 + s1_idx)) & 1u) << 4)), h3, ushi);
                    }
                    ag[0] = q4_fma(g_dl0, gslo, ag[0]);
                    ag[0] = q4_fma(g_ml0, xls, ag[0]);
                    ag[0] = q4_fma(g_dl1, gshi, ag[0]);
                    ag[0] = q4_fma(g_ml1, xhs, ag[0]);
                    au[0] = q4_fma(u_dl0, uslo, au[0]);
                    au[0] = q4_fma(u_ml0, xls, au[0]);
                    au[0] = q4_fma(u_dl1, ushi, au[0]);
                    au[0] = q4_fma(u_ml1, xhs, au[0]);
                } else {
                    float gslo[TC], gshi[TC], uslo[TC], ushi[TC], xls[TC], xhs[TC];
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        gslo[t] = 0.0f; gshi[t] = 0.0f;
                        uslo[t] = 0.0f; ushi[t] = 0.0f;
                        xls[t]  = 0.0f; xhs[t]  = 0.0f;
                    }
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t g4  = g_qs[k], gh = g_qh[k];
                        const float    gq0 = (float) ((g4 & 15u) + (((gh >> s0_idx) & 1u) << 4));
                        const float    gq1 = (float) (((g4 >> 8) & 15u) + (((gh >> (8 + s0_idx)) & 1u) << 4));
                        const float    gq2 = (float) (((g4 >> 16) & 15u) + (((gh >> (16 + s0_idx)) & 1u) << 4));
                        const float    gq3 = (float) (((g4 >> 24) & 15u) + (((gh >> (24 + s0_idx)) & 1u) << 4));
                        const float    gp0 = (float) (((g4 >> 4) & 15u) + (((gh >> s1_idx) & 1u) << 4));
                        const float    gp1 = (float) (((g4 >> 12) & 15u) + (((gh >> (8 + s1_idx)) & 1u) << 4));
                        const float    gp2 = (float) (((g4 >> 20) & 15u) + (((gh >> (16 + s1_idx)) & 1u) << 4));
                        const float    gp3 = (float) (((g4 >> 28) & 15u) + (((gh >> (24 + s1_idx)) & 1u) << 4));
                        const uint32_t u4  = u_qs[k], uh = u_qh[k];
                        const float    uq0 = (float) ((u4 & 15u) + (((uh >> s0_idx) & 1u) << 4));
                        const float    uq1 = (float) (((u4 >> 8) & 15u) + (((uh >> (8 + s0_idx)) & 1u) << 4));
                        const float    uq2 = (float) (((u4 >> 16) & 15u) + (((uh >> (16 + s0_idx)) & 1u) << 4));
                        const float    uq3 = (float) (((u4 >> 24) & 15u) + (((uh >> (24 + s0_idx)) & 1u) << 4));
                        const float    up0 = (float) (((u4 >> 4) & 15u) + (((uh >> s1_idx) & 1u) << 4));
                        const float    up1 = (float) (((u4 >> 12) & 15u) + (((uh >> (8 + s1_idx)) & 1u) << 4));
                        const float    up2 = (float) (((u4 >> 20) & 15u) + (((uh >> (16 + s1_idx)) & 1u) << 4));
                        const float    up3 = (float) (((u4 >> 28) & 15u) + (((uh >> (24 + s1_idx)) & 1u) << 4));
                        Q4_UNROLL
                        for (int t = 0; t < TC; ++t) {
                            if (t < gate.T) {
                                const float * xlo = gate.x + (int64_t) t * gate.ldx + xoff + 4 * k;
                                float         l0, l1, l2, l3, h0, h1, h2, h3;
                                if (xa16) {
                                    const q4d_v4f_hip vlo = *(const q4d_v4f_hip *) xlo;
                                    const q4d_v4f_hip vhi = *(const q4d_v4f_hip *) (xlo + 32);
                                    l0 = vlo[0]; l1 = vlo[1]; l2 = vlo[2]; l3 = vlo[3];
                                    h0 = vhi[0]; h1 = vhi[1]; h2 = vhi[2]; h3 = vhi[3];
                                } else {
                                    l0 = xlo[0]; l1 = xlo[1]; l2 = xlo[2]; l3 = xlo[3];
                                    h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                                }
                                xls[t]  = xls[t] + ((l0 + l1) + (l2 + l3));
                                xhs[t]  = xhs[t] + ((h0 + h1) + (h2 + h3));
                                gslo[t] = q4_fma(gq0, l0, gslo[t]);
                                gslo[t] = q4_fma(gq1, l1, gslo[t]);
                                gslo[t] = q4_fma(gq2, l2, gslo[t]);
                                gslo[t] = q4_fma(gq3, l3, gslo[t]);
                                gshi[t] = q4_fma(gp0, h0, gshi[t]);
                                gshi[t] = q4_fma(gp1, h1, gshi[t]);
                                gshi[t] = q4_fma(gp2, h2, gshi[t]);
                                gshi[t] = q4_fma(gp3, h3, gshi[t]);
                                uslo[t] = q4_fma(uq0, l0, uslo[t]);
                                uslo[t] = q4_fma(uq1, l1, uslo[t]);
                                uslo[t] = q4_fma(uq2, l2, uslo[t]);
                                uslo[t] = q4_fma(uq3, l3, uslo[t]);
                                ushi[t] = q4_fma(up0, h0, ushi[t]);
                                ushi[t] = q4_fma(up1, h1, ushi[t]);
                                ushi[t] = q4_fma(up2, h2, ushi[t]);
                                ushi[t] = q4_fma(up3, h3, ushi[t]);
                            }
                        }
                    }
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (t < gate.T) {
                            ag[t] = q4_fma(g_dl0, gslo[t], ag[t]);
                            ag[t] = q4_fma(g_ml0, xls[t], ag[t]);
                            ag[t] = q4_fma(g_dl1, gshi[t], ag[t]);
                            ag[t] = q4_fma(g_ml1, xhs[t], ag[t]);
                            au[t] = q4_fma(u_dl0, uslo[t], au[t]);
                            au[t] = q4_fma(u_ml0, xls[t], au[t]);
                            au[t] = q4_fma(u_dl1, ushi[t], au[t]);
                            au[t] = q4_fma(u_ml1, xhs[t], au[t]);
                        }
                    }
                }
            }
        }
    }
#else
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
#endif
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
Q4_DEV void q4k_dec_q8_0_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                               const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q8_0<G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q8_0<G32, TC>(it, lds, b, s0);
    } else {
        q4k_dec_q8_0<G32, TC>(it, lds, c, s0 + s1);
    }
}

template <int G32, int TC>
Q4_DEV void q4k_dec_q4k(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_dec_q4k: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q4k: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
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
#if defined(Q4_GPU_HIP)
    const bool al16     = live && (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u);
    const bool xa16     = (((uintptr_t) a.x & 15u) == 0u) && ((a.ldx & 3) == 0);
    const int  blk_in_w = lane >> 3;
    const int  l8       = lane & 7;
    const int  j64      = l8 >> 1;
    const int  sub16    = (l8 & 1) * 16;
    const bool hi64     = j64 >= 2;
    const int  sh       = (2 * (j64 & 1)) * 8;
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       nb  = n / 256;
        for (int bi0 = gi * 4; bi0 < nb; bi0 += G32 * 4) {
            const int bi = bi0 + blk_in_w;
            if (bi < nb) {
                const uint8_t * b = row + (uint64_t) bi * 144u;
                uint32_t        dm, s0, s1, s2, qv[4];
                if (al16) {
                    const q4d_v4u_hip hdr = *(const q4d_v4u_hip *) b;
                    const q4d_v4u_hip qs4 = *(const q4d_v4u_hip *) (b + 16 + 16 * l8);
                    dm = hdr[0]; s0 = hdr[1]; s1 = hdr[2]; s2 = hdr[3];
                    qv[0] = qs4[0]; qv[1] = qs4[1]; qv[2] = qs4[2]; qv[3] = qs4[3];
                } else {
                    dm    = q4d_le32(b);
                    s0    = q4d_le32(b + 4);
                    s1    = q4d_le32(b + 8);
                    s2    = q4d_le32(b + 12);
                    qv[0] = q4d_le32(b + 16 + 16 * l8);
                    qv[1] = q4d_le32(b + 20 + 16 * l8);
                    qv[2] = q4d_le32(b + 24 + 16 * l8);
                    qv[3] = q4d_le32(b + 28 + 16 * l8);
                }
                uint32_t sc0, sc1, mn0, mn1;
                if (!hi64) {
                    sc0 = (s0 >> sh) & 63u;
                    sc1 = (s0 >> (sh + 8)) & 63u;
                    mn0 = (s1 >> sh) & 63u;
                    mn1 = (s1 >> (sh + 8)) & 63u;
                } else {
                    const uint32_t b8 = (s2 >> sh) & 255u;
                    const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
                    sc0 = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
                    sc1 = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
                    mn0 = (b8 >> 4)  | (((s1 >> (sh + 6)) & 3u) << 4);
                    mn1 = (b9 >> 4)  | (((s1 >> (sh + 14)) & 3u) << 4);
                }
                const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                const float dl0  = d * (float) sc0;
                const float ml0  = -(dmin * (float) mn0);
                const float dl1  = d * (float) sc1;
                const float ml1  = -(dmin * (float) mn1);
                const int   xoff = bi * 256 + 64 * j64 + sub16;
                float       slo[TC], shi[TC], xls[TC], xhs[TC];
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    slo[t] = 0.0f;
                    shi[t] = 0.0f;
                    xls[t] = 0.0f;
                    xhs[t] = 0.0f;
                }
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint32_t q  = qv[k];
                    const float    q0 = (float) (q & 15u);
                    const float    q1 = (float) ((q >> 8) & 15u);
                    const float    q2 = (float) ((q >> 16) & 15u);
                    const float    q3 = (float) ((q >> 24) & 15u);
                    const float    p0 = (float) ((q >> 4) & 15u);
                    const float    p1 = (float) ((q >> 12) & 15u);
                    const float    p2 = (float) ((q >> 20) & 15u);
                    const float    p3 = (float) ((q >> 28) & 15u);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            const float * xlo = a.x + (int64_t) t * a.ldx + xoff + 4 * k;
                            float         l0, l1, l2, l3, h0, h1, h2, h3;
                            if (xa16) {
                                const q4d_v4f_hip vlo = *(const q4d_v4f_hip *) xlo;
                                const q4d_v4f_hip vhi = *(const q4d_v4f_hip *) (xlo + 32);
                                l0 = vlo[0]; l1 = vlo[1]; l2 = vlo[2]; l3 = vlo[3];
                                h0 = vhi[0]; h1 = vhi[1]; h2 = vhi[2]; h3 = vhi[3];
                            } else {
                                l0 = xlo[0]; l1 = xlo[1]; l2 = xlo[2]; l3 = xlo[3];
                                h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                            }
                            xls[t] = xls[t] + ((l0 + l1) + (l2 + l3));
                            xhs[t] = xhs[t] + ((h0 + h1) + (h2 + h3));
                            slo[t] = q4_fma(q0, l0, q4_fma(q1, l1, q4_fma(q2, l2, q4_fma(q3, l3, slo[t]))));
                            shi[t] = q4_fma(p0, h0, q4_fma(p1, h1, q4_fma(p2, h2, q4_fma(p3, h3, shi[t]))));
                        }
                    }
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        acc[t] = q4_fma(dl0, slo[t], acc[t]);
                        acc[t] = q4_fma(ml0, xls[t], acc[t]);
                        acc[t] = q4_fma(dl1, shi[t], acc[t]);
                        acc[t] = q4_fma(ml1, xhs[t], acc[t]);
                    }
                }
            }
        }
    }
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_Q4_K>(a, r, t, v);
            }
        }
    } else {
        q4d_reduce_store<G32, q4::T_Q4_K, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
    }
#else
    float *         xs       = (float *) lds;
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
#endif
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

#if defined(Q4_GPU_CUDA)
// Bit-exact 16-lane half-warp reduction matching 32-lane q4d_reduce_store:
// acc0[t] holds even base-lanes (2*lane) and acc1[t] holds odd base-lanes (2*lane+1).
// Reducing even and odd lanes separately via xor 4,2,1 then adding v0+v1 reproduces q4_sum16's exact
// (xor 8,4,2,1) IEEE-754 tree for base lanes 0..15 (at lane 0) and 16..31 (at lane 8).
template <int NT, int G16, uint32_t TYPE, int TC>
Q4_DEV void q4d_hw16_reduce_store(const q4_item & it, float * red, const q4a_mm & a, int r, int hw, int rho, int gi,
                                  int lane, bool live, const float (&acc0)[TC], const float (&acc1)[TC]) {
    if constexpr (G16 == 1) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v0 = acc0[t];
                float v1 = acc1[t];
                v0       = v0 + q4_shfl_xor(it, v0, 4);
                v1       = v1 + q4_shfl_xor(it, v1, 4);
                v0       = v0 + q4_shfl_xor(it, v0, 2);
                v1       = v1 + q4_shfl_xor(it, v1, 2);
                v0       = v0 + q4_shfl_xor(it, v0, 1);
                v1       = v1 + q4_shfl_xor(it, v1, 1);
                float s16 = v0 + v1;
                float v   = s16 + q4_shfl_xor(it, s16, 8);
                if (live && lane == 0) {
                    q4k_mm_store<TYPE>(a, r, t, v);
                }
            }
        }
    } else {
        constexpr int NHW = NT / 16;
        const int     l8  = lane & 7;
        const int     h8  = lane >> 3;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v0 = acc0[t];
            float v1 = acc1[t];
            v0       = v0 + q4_shfl_xor(it, v0, 4);
            v1       = v1 + q4_shfl_xor(it, v1, 4);
            v0       = v0 + q4_shfl_xor(it, v0, 2);
            v1       = v1 + q4_shfl_xor(it, v1, 2);
            v0       = v0 + q4_shfl_xor(it, v0, 1);
            v1       = v1 + q4_shfl_xor(it, v1, 1);
            if (l8 == 0) {
                red[t * (2 * NHW) + 2 * hw + h8] = v0 + v1;
            }
        }
        q4_sync(it);
        if (live && gi == 0 && lane == 0) {
            const int g0 = 2 * rho * G16;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    float v = red[t * (2 * NHW) + g0];
                    Q4_UNROLL
                    for (int k = 1; k < 2 * G16; ++k) {
                        v = v + red[t * (2 * NHW) + g0 + k];
                    }
                    q4k_mm_store<TYPE>(a, r, t, v);
                }
            }
        }
    }
}

// 16-lane half-warp exact Q4_K decode GEMV for CUDA: 16-byte header load + 8-byte qs load per lane,
// half the header decode instructions of 32-lane q4k_dec_q4k, zero SMEM and zero barriers for G16 == 1.
template <int NT, int G16, int TC>
Q4_DEV void q4k_dec_q4k_hw16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 64 || NT == 128, "q4k_dec_q4k_hw16: NT is 64 or 128");
    static_assert(G16 == 1 || G16 == 2 || G16 == 4, "q4k_dec_q4k_hw16: G16 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q4k_hw16: TC is 1, 2, 4 or 8");
    constexpr int   NHW  = NT / 16;
    constexpr int   R    = NHW / G16;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       hw   = tid >> 4;
    const int       lane = tid & 15;
    const int       rho  = hw / G16;
    const int       gi   = hw - rho * G16;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;

    float acc0[TC], acc1[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const bool      al16 = ((uintptr_t) row & 15u) == 0u;
        const bool      al8  = ((uintptr_t) row & 7u) == 0u;
        const bool      al4  = ((uintptr_t) row & 3u) == 0u;
        const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
        const int       nb   = n / 256;
        const int       j64  = lane >> 2;
        const int       o    = (lane & 3) * 8;
        const int       qoff = 16 + 8 * lane;
        const bool      hi64 = j64 >= 2;
        const int       sh   = (2 * (j64 & 1)) * 8;
        const int       xl   = 64 * j64 + o;
        for (int bi = gi; bi < nb; bi += G16) {
            const uint8_t * b = row + (uint64_t) bi * 144u;
            uint32_t        dm, s0, s1, s2;
            if (al16) {
                const q4f_w4 hdr = q4f_ld16(b);
                dm               = hdr.v[0];
                s0               = hdr.v[1];
                s1               = hdr.v[2];
                s2               = hdr.v[3];
            } else if (al4) {
                dm = q4q_ld32(b);
                s0 = q4q_ld32(b + 4);
                s1 = q4q_ld32(b + 8);
                s2 = q4q_ld32(b + 12);
            } else {
                dm = q4d_le32(b);
                s0 = q4d_le32(b + 4);
                s1 = q4d_le32(b + 8);
                s2 = q4d_le32(b + 12);
            }
            uint32_t qa, qb;
            if (al8) {
                const uint2 q8 = *(const uint2 *) (b + qoff);
                qa             = q8.x;
                qb             = q8.y;
            } else if (al4) {
                qa = q4q_ld32(b + qoff);
                qb = q4q_ld32(b + qoff + 4);
            } else {
                qa = q4d_le32(b + qoff);
                qb = q4d_le32(b + qoff + 4);
            }
            uint32_t sc0, sc1, mn0, mn1;
            if (!hi64) {
                sc0 = (s0 >> sh) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u;
                mn0 = (s1 >> sh) & 63u;
                mn1 = (s1 >> (sh + 8)) & 63u;
            } else {
                const uint32_t b8 = (s2 >> sh) & 255u;
                const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
                sc0               = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
                sc1               = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
                mn0               = (b8 >> 4) | (((s1 >> (sh + 6)) & 3u) << 4);
                mn1               = (b9 >> 4) | (((s1 >> (sh + 14)) & 3u) << 4);
            }
            const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const float dl0  = d * (float) sc0;
            const float ml0  = -(dmin * (float) mn0);
            const float dl1  = d * (float) sc1;
            const float ml1  = -(dmin * (float) mn1);

            const int xoff = bi * 256 + xl;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = a.x + (int64_t) t * a.ldx + xoff;
                    float         l0, l1, l2, l3, h0, h1, h2, h3;
                    q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                    q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);

                    float slo = (float) (qa & 15u) * l0;
                    slo       = q4_fma((float) ((qa >> 8) & 15u), l1, slo);
                    slo       = q4_fma((float) ((qa >> 16) & 15u), l2, slo);
                    slo       = q4_fma((float) ((qa >> 24) & 15u), l3, slo);
                    float shi = (float) ((qa >> 4) & 15u) * h0;
                    shi       = q4_fma((float) ((qa >> 12) & 15u), h1, shi);
                    shi       = q4_fma((float) ((qa >> 20) & 15u), h2, shi);
                    shi       = q4_fma((float) ((qa >> 28) & 15u), h3, shi);
                    acc0[t]   = q4_fma(dl0, slo, acc0[t]);
                    acc0[t]   = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc0[t]);
                    acc0[t]   = q4_fma(dl1, shi, acc0[t]);
                    acc0[t]   = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc0[t]);

                    q4d_ld4_x(xlo + 4, xa16, l0, l1, l2, l3);
                    q4d_ld4_x(xlo + 36, xa16, h0, h1, h2, h3);

                    slo     = (float) (qb & 15u) * l0;
                    slo     = q4_fma((float) ((qb >> 8) & 15u), l1, slo);
                    slo     = q4_fma((float) ((qb >> 16) & 15u), l2, slo);
                    slo     = q4_fma((float) ((qb >> 24) & 15u), l3, slo);
                    shi     = (float) ((qb >> 4) & 15u) * h0;
                    shi     = q4_fma((float) ((qb >> 12) & 15u), h1, shi);
                    shi     = q4_fma((float) ((qb >> 20) & 15u), h2, shi);
                    shi     = q4_fma((float) ((qb >> 28) & 15u), h3, shi);
                    acc1[t] = q4_fma(dl0, slo, acc1[t]);
                    acc1[t] = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc1[t]);
                    acc1[t] = q4_fma(dl1, shi, acc1[t]);
                    acc1[t] = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc1[t]);
                }
            }
        }
    }
    q4d_hw16_reduce_store<NT, G16, q4::T_Q4_K, TC>(it, (float *) lds, a, r, hw, rho, gi, lane, live, acc0, acc1);
}

template <int NT, int G16, int TC>
Q4_DEV void q4k_dec_q4k_multi_hw16(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                   const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q4k_hw16<NT, G16, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q4k_hw16<NT, G16, TC>(it, lds, b, s0);
    } else {
        q4k_dec_q4k_hw16<NT, G16, TC>(it, lds, c, s0 + s1);
    }
}

struct q4d_q5k_pair {
    q4d_q5k_blk a;
    q4d_q5k_blk b;
};

Q4_DEV q4d_q5k_pair q4d_q5k_decode_pair(const uint8_t * blk, bool al16, bool al8, bool al4, int lane, int o,
                                        int s0_idx, int s1_idx) {
    uint32_t dm, s0, s1, s2;
    if (al16) {
        const q4f_w4 hdr = q4f_ld16(blk);
        dm               = hdr.v[0];
        s0               = hdr.v[1];
        s1               = hdr.v[2];
        s2               = hdr.v[3];
    } else if (al4) {
        dm = q4q_ld32(blk);
        s0 = q4q_ld32(blk + 4);
        s1 = q4q_ld32(blk + 8);
        s2 = q4q_ld32(blk + 12);
    } else {
        dm = q4d_le32(blk);
        s0 = q4d_le32(blk + 4);
        s1 = q4d_le32(blk + 8);
        s2 = q4d_le32(blk + 12);
    }
    uint32_t qha, qhb, qa, qb;
    if (al8) {
        const uint2 qh8 = *(const uint2 *) (blk + 16 + o);
        const uint2 q8  = *(const uint2 *) (blk + 48 + 8 * lane);
        qha             = qh8.x;
        qhb             = qh8.y;
        qa              = q8.x;
        qb              = q8.y;
    } else if (al4) {
        qha = q4q_ld32(blk + 16 + o);
        qhb = q4q_ld32(blk + 20 + o);
        qa  = q4q_ld32(blk + 48 + 8 * lane);
        qb  = q4q_ld32(blk + 52 + 8 * lane);
    } else {
        qha = q4d_le32(blk + 16 + o);
        qhb = q4d_le32(blk + 20 + o);
        qa  = q4d_le32(blk + 48 + 8 * lane);
        qb  = q4d_le32(blk + 52 + 8 * lane);
    }
    const int j64 = s0_idx >> 1;
    const int sh  = (2 * (j64 & 1)) * 8;
    uint32_t  sc0, sc1, mn0, mn1;
    if (j64 < 2) {
        sc0 = (s0 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8)) & 63u;
        mn0 = (s1 >> sh) & 63u;
        mn1 = (s1 >> (sh + 8)) & 63u;
    } else {
        const uint32_t b8 = (s2 >> sh) & 255u;
        const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
        sc0               = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
        sc1               = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
        mn0               = (b8 >> 4) | (((s1 >> (sh + 6)) & 3u) << 4);
        mn1               = (b9 >> 4) | (((s1 >> (sh + 14)) & 3u) << 4);
    }
    const float  d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float  dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
    const float  dsc0 = d * (float) sc0;
    const float  dmn0 = -(dmin * (float) mn0);
    const float  dsc1 = d * (float) sc1;
    const float  dmn1 = -(dmin * (float) mn1);
    q4d_q5k_pair p;
    p.a.ql0  = (float) ((qa & 15u) + (((qha >> s0_idx) & 1u) << 4));
    p.a.ql1  = (float) (((qa >> 8) & 15u) + (((qha >> (8 + s0_idx)) & 1u) << 4));
    p.a.ql2  = (float) (((qa >> 16) & 15u) + (((qha >> (16 + s0_idx)) & 1u) << 4));
    p.a.ql3  = (float) (((qa >> 24) & 15u) + (((qha >> (24 + s0_idx)) & 1u) << 4));
    p.a.qh0  = (float) (((qa >> 4) & 15u) + (((qha >> s1_idx) & 1u) << 4));
    p.a.qh1  = (float) (((qa >> 12) & 15u) + (((qha >> (8 + s1_idx)) & 1u) << 4));
    p.a.qh2  = (float) (((qa >> 20) & 15u) + (((qha >> (16 + s1_idx)) & 1u) << 4));
    p.a.qh3  = (float) (((qa >> 28) & 15u) + (((qha >> (24 + s1_idx)) & 1u) << 4));
    p.a.dsc0 = dsc0;
    p.a.dmn0 = dmn0;
    p.a.dsc1 = dsc1;
    p.a.dmn1 = dmn1;

    p.b.ql0  = (float) ((qb & 15u) + (((qhb >> s0_idx) & 1u) << 4));
    p.b.ql1  = (float) (((qb >> 8) & 15u) + (((qhb >> (8 + s0_idx)) & 1u) << 4));
    p.b.ql2  = (float) (((qb >> 16) & 15u) + (((qhb >> (16 + s0_idx)) & 1u) << 4));
    p.b.ql3  = (float) (((qb >> 24) & 15u) + (((qhb >> (24 + s0_idx)) & 1u) << 4));
    p.b.qh0  = (float) (((qb >> 4) & 15u) + (((qhb >> s1_idx) & 1u) << 4));
    p.b.qh1  = (float) (((qb >> 12) & 15u) + (((qhb >> (8 + s1_idx)) & 1u) << 4));
    p.b.qh2  = (float) (((qb >> 20) & 15u) + (((qhb >> (16 + s1_idx)) & 1u) << 4));
    p.b.qh3  = (float) (((qb >> 28) & 15u) + (((qhb >> (24 + s1_idx)) & 1u) << 4));
    p.b.dsc0 = dsc0;
    p.b.dmn0 = dmn0;
    p.b.dsc1 = dsc1;
    p.b.dmn1 = dmn1;
    return p;
}

template <int NT, int G16, int TC>
Q4_DEV void q4k_dec_q5k_hw16(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 64 || NT == 128, "q4k_dec_q5k_hw16: NT is 64 or 128");
    static_assert(G16 == 1 || G16 == 2 || G16 == 4, "q4k_dec_q5k_hw16: G16 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q5k_hw16: TC is 1, 2, 4 or 8");
    constexpr int   NHW  = NT / 16;
    constexpr int   R    = NHW / G16;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       hw   = tid >> 4;
    const int       lane = tid & 15;
    const int       rho  = hw / G16;
    const int       gi   = hw - rho * G16;
    const int       r    = (it.bx() - bx0) * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;

    float acc0[TC], acc1[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const bool      al16 = ((uintptr_t) row & 15u) == 0u;
        const bool      al8  = ((uintptr_t) row & 7u) == 0u;
        const bool      al4  = ((uintptr_t) row & 3u) == 0u;
        const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
        const int       nb   = n / 256;
        const int       j64  = lane >> 2;
        const int       o    = (lane & 3) * 8;
        const int       s0i  = 2 * j64;
        const int       s1i  = s0i + 1;
        const int       xl   = 64 * j64 + o;
        for (int bi = gi; bi < nb; bi += G16) {
            const q4d_q5k_pair w    = q4d_q5k_decode_pair(row + (uint64_t) bi * 176u, al16, al8, al4, lane, o, s0i, s1i);
            const int          xoff = bi * 256 + xl;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = a.x + (int64_t) t * a.ldx + xoff;
                    float         l0, l1, l2, l3, l4, l5, l6, l7;
                    float         h0, h1, h2, h3, h4, h5, h6, h7;
                    q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                    q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
                    q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                    q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
                    acc0[t] = acc0[t] + q4d_q5k_dot_decoded(w.a, l0, l1, l2, l3, (l0 + l1) + (l2 + l3), h0, h1, h2, h3,
                                                            (h0 + h1) + (h2 + h3));
                    acc1[t] = acc1[t] + q4d_q5k_dot_decoded(w.b, l4, l5, l6, l7, (l4 + l5) + (l6 + l7), h4, h5, h6, h7,
                                                            (h4 + h5) + (h6 + h7));
                }
            }
        }
    }
    q4d_hw16_reduce_store<NT, G16, q4::T_Q5_K, TC>(it, (float *) lds, a, r, hw, rho, gi, lane, live, acc0, acc1);
}

template <int NT, int G16, int TC>
Q4_DEV void q4k_dec_q5k_multi_hw16(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                   const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q5k_hw16<NT, G16, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q5k_hw16<NT, G16, TC>(it, lds, b, s0);
    } else {
        q4k_dec_q5k_hw16<NT, G16, TC>(it, lds, c, s0 + s1);
    }
}
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// High-bandwidth SMEM-staged coalesced CUDA dp4a Q8_0 GEMV for T = 2..16 (e.g. MTP fc [2048, 4096] x 16):
// NT = 128 (4 warps = 4 rows/CTA -> 512 CTAs, 2x higher SM occupancy than NT=256 when TC=16), stages 8-block
// (256-elem = 272 B = 17 x 16B) Q8_0 weight tiles via coalesced streaming LDG.E.128 AND stages all T <= 16
// pre-quantized Q8_0 x tiles via vectorized int4 loads into ~5.7 KB SMEM.
template <int TC>
Q4_DEV void q4k_dec_q8_0_q8x_t16(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(TC == 4 || TC == 8 || TC == 16, "q4k_dec_q8_0_q8x_t16: TC is 4, 8, or 16");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int       tid  = it.tid();  // 0..127
    const int       wid  = tid >> 5;  // 0..3 (4 rows/CTA)
    const int       lane = tid & 31;  // 0..31
    const int       r0   = it.bx() * 4;
    const int       r    = r0 + wid;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r0 >= a.w.n_out) {
        return;
    }
    const bool live      = r < a.w.n_out;
    const int  n         = a.w.n_in;
    const int  nb        = n >> 5;    // n / 32
    const int  b_id      = lane >> 2; // 0..7 (8 blocks = 256 elems/tile)
    const int  b_q       = lane & 3;  // 0..3 (2 int32 = 8 int8 weights)
    const bool fast_tile = ((nb & 7) == 0) && (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u);

    float acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (fast_tile) {
        // SMEM layout (all 16B aligned):
        //   sm_xq: TC * 64 int32 (4096 B for TC=16)
        //   sm_xd: TC * 8  float ( 512 B for TC=16)
        //   sm_w : 4  * 272 bytes (1088 B)
        int32_t * const sm_xq = reinterpret_cast<int32_t *>(lds);
        float * const   sm_xd = reinterpret_cast<float *>(sm_xq + TC * 64);
        uint8_t * const sm_w  = reinterpret_cast<uint8_t *>(sm_xd + TC * 8);
        const uint8_t * row   = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
        const int       xd_b0 = n >> 2;
        const bool      xa16  = (((uintptr_t) a.x & 15u) == 0u) && ((a.ldx & 3) == 0);

        for (int bi0 = 0; bi0 < nb; bi0 += 8) {
            // 1. Coalesced 128-bit streaming weight tile load: 17 x 16B = 272 B per row (warp w loads row r0 + w).
            if (live && lane < 17) {
                const q4f_w4 u = q4d_ld16_stream(row + (uint64_t) bi0 * 34u + lane * 16);
                *reinterpret_cast<uint4 *>(sm_w + wid * 272 + lane * 16) =
                    make_uint4(u.v[0], u.v[1], u.v[2], u.v[3]);
            }
            // 2. Cooperative vectorized int4 Q8_0 x tile load into SMEM: TC * 16 int4 + TC * 8 float scales.
            constexpr int xq_v4 = TC * 16;
            for (int v = tid; v < xq_v4; v += 128) {
                const int t = v >> 4;
                const int j = (v & 15) << 2;
                if (t < a.T) {
                    const int32_t * xp = reinterpret_cast<const int32_t *>(a.x + (int64_t) t * a.ldx) + bi0 * 8 + j;
                    if (xa16) {
                        *reinterpret_cast<int4 *>(sm_xq + v * 4) = *reinterpret_cast<const int4 *>(xp);
                    } else {
                        *reinterpret_cast<int4 *>(sm_xq + v * 4) = make_int4(xp[0], xp[1], xp[2], xp[3]);
                    }
                } else {
                    *reinterpret_cast<int4 *>(sm_xq + v * 4) = make_int4(0, 0, 0, 0);
                }
            }
            constexpr int xd_tot = TC * 8;
            if (tid < xd_tot) {
                const int t = tid >> 3;
                const int j = tid & 7;
                sm_xd[tid]  = (t < a.T) ? (a.x + (int64_t) t * a.ldx)[xd_b0 + bi0 + j] : 0.0f;
            }
            q4_sync(it);

            if (live) {
                const uint8_t * b  = sm_w + wid * 272 + b_id * 34;
                const float     d  = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(b));
                const uint8_t * q  = b + 2 + b_q * 8;
                const uint32_t  w0 = (uint32_t) (*reinterpret_cast<const uint16_t *>(q + 0)) |
                                     ((uint32_t) (*reinterpret_cast<const uint16_t *>(q + 2)) << 16);
                const uint32_t  w1 = (uint32_t) (*reinterpret_cast<const uint16_t *>(q + 4)) |
                                     ((uint32_t) (*reinterpret_cast<const uint16_t *>(q + 6)) << 16);
                const int xq_s = b_id * 8 + b_q * 2;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < a.T) {
                        const int2  xv   = *reinterpret_cast<const int2 *>(sm_xq + t * 64 + xq_s);
                        const float dx   = sm_xd[t * 8 + b_id];
                        int32_t     idot = q4_dp4a((int) w0, xv.x, 0);
                        idot             = q4_dp4a((int) w1, xv.y, idot);
                        acc[t]           = q4_fma(d * dx, (float) idot, acc[t]);
                    }
                }
            }
            if (bi0 + 8 < nb) {
                q4_sync(it);
            }
        }
    } else if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const bool      a2  = ((uintptr_t) row & 1u) == 0u;
        for (int bi = b_id; bi < nb; bi += 8) {
            const uint8_t * b = row + (uint64_t) bi * 34u;
            const float     d = q4_f16_to_f32((uint16_t) (a2 ? q4q_ld16(b) : q4d_le16(b)));
            const uint8_t * q = b + 2 + b_q * 8;
            const uint32_t  w0 = (uint32_t) (a2 ? q4q_ld16(q + 0) : q4d_le16(q + 0)) |
                                 ((uint32_t) (a2 ? q4q_ld16(q + 2) : q4d_le16(q + 2)) << 16);
            const uint32_t  w1 = (uint32_t) (a2 ? q4q_ld16(q + 4) : q4d_le16(q + 4)) |
                                 ((uint32_t) (a2 ? q4q_ld16(q + 6) : q4d_le16(q + 6)) << 16);
            const int xq_off = bi * 8 + b_q * 2;
            const int xd_off = (n >> 2) + bi;
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < a.T) {
                    const float * xr   = a.x + (int64_t) t * a.ldx;
                    const int *   xq   = reinterpret_cast<const int *>(xr) + xq_off;
                    const float   dx   = xr[xd_off];
                    int32_t       idot = q4_dp4a((int) w0, xq[0], 0);
                    idot               = q4_dp4a((int) w1, xq[1], idot);
                    acc[t]             = q4_fma(d * dx, (float) idot, acc[t]);
                }
            }
        }
    }

    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}
#endif

inline bool q4g_dec_mm_supported(const q4a_mm & a) {
    if (a.T < 1 || a.T > 8 || a.cols != nullptr || a.tiles != nullptr || a.w.data == nullptr || a.w.n_out <= 0 ||
        a.w.n_in <= 0 || a.x == nullptr || a.y == nullptr) {
        return false;
    }
#if defined(Q4_GPU_HIP)
    if (a.w.type == q4::T_F32 || a.w.type == q4::T_BF16) {
        return (a.w.n_in % 128) == 0;
    }
    if (a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K) {
        return (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_Q8_0) {
        return (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 4;
    }
    if (a.w.type == q4::T_Q4_0) {
        return (a.w.n_in % 32) == 0 && (a.w.n_in / 32) >= 8;
    }
    return false;
#else
    if (a.w.type == q4::T_F32 || a.w.type == q4::T_BF16) {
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
    if (ty != q4::T_F32 && ty != q4::T_BF16 && ty != q4::T_Q4_K && ty != q4::T_Q5_K && ty != q4::T_Q8_0) {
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
    if (y == nullptr || gate.T < 1 || gate.T > 8 || up.T != gate.T || gate.w.type != up.w.type ||
        gate.w.n_in != up.w.n_in || gate.w.n_out != up.w.n_out || gate.w.n_out <= 0 || gate.x == nullptr ||
        gate.x != up.x || gate.ldx != up.ldx || gate.cols != nullptr || up.cols != nullptr) {
        return false;
    }
    if (gate.w.type == q4::T_Q5_K) {
        return (gate.w.n_in % 256) == 0 && (gate.w.n_in / 256) >= 4;
    }
#if defined(Q4_GPU_CUDA)
    if (gate.w.type == q4::T_Q8_0) {
        return (gate.w.n_in % 32) == 0 && (gate.w.n_in / 32) >= 16;
    }
#endif
    return false;
}

// Rebuilt 16-bit BF16 decode GEMV (MAYA_Q4_GPU_KERNELS2): 16-byte global weight loads on both CUDA and HIP,
// pre-issued / software-pipelined loads with row-staggered issue order to break power-of-2 channel camping while
// accumulating in fixed ascending order (invariant to T and n_cu), zero-LDS wave reduction for G32 == 1, and
// NT = 128 or 256 chosen from q4_gpu_caps::n_cu with identical per-row reduction trees.
template <int TC>
Q4_DEV void q4d_bf16_acc8(const q4f_w4 & uv, const q4a_mm & a, int i8, bool xa16, float (&acc)[TC]) {
    const float w0 = q4_as_f32((uv.v[0] & 0xffffu) << 16);
    const float w1 = q4_as_f32(uv.v[0] & 0xffff0000u);
    const float w2 = q4_as_f32((uv.v[1] & 0xffffu) << 16);
    const float w3 = q4_as_f32(uv.v[1] & 0xffff0000u);
    const float w4 = q4_as_f32((uv.v[2] & 0xffffu) << 16);
    const float w5 = q4_as_f32(uv.v[2] & 0xffff0000u);
    const float w6 = q4_as_f32((uv.v[3] & 0xffffu) << 16);
    const float w7 = q4_as_f32(uv.v[3] & 0xffff0000u);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            const float * xp = a.x + (int64_t) t * a.ldx + 8 * i8;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            q4d_ld4_xg(xp, xa16, x0, x1, x2, x3);
            q4d_ld4_xg(xp + 4, xa16, x4, x5, x6, x7);
            acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
            acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
        }
    }
}

template <int NT, int G32, uint32_t TYPE, int TC>
Q4_DEV void q4d_reduce_store_nt(const q4_item & it, float * red, const q4a_mm & a, int r, int rho, int gi, int lane,
                                bool live, const float (&acc)[TC]) {
    constexpr int NG16 = NT / 16;
    const int     g16  = q4_group16(it);
    const int     l16  = q4_lane16(it);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = q4_sum16(it, acc[t]);
        if (l16 == 0) {
            red[t * NG16 + g16] = s16;
        }
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v = red[t * NG16 + g0];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    v = v + red[t * NG16 + g0 + k];
                }
                q4k_mm_store<TYPE>(a, r, t, v);
            }
        }
    }
}

template <int NT, int G32, int TC>
Q4_DEV void q4k_dec_bf16_v2(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_bf16_v2: NT is 128 or 256");
    static_assert(G32 == 1 || G32 == 4 || G32 == 8, "q4k_dec_bf16_v2: G32 is 1, 4 or 8");
    static_assert(G32 <= NT / 32, "q4k_dec_bf16_v2: G32 exceeds warps per CTA");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_bf16_v2: TC is 1, 2, 4 or 8");
    constexpr int   R      = (NT / 32) / G32;
    constexpr int   STRIDE = 32 * G32;
    const int       n      = a.w.n_in;
    const bool      xa16   = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const uint8_t * base   = q4d_expert(a.w, 0);
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane   = tid & 31;
    const int       rho    = w32 / G32;
    const int       gi     = w32 - rho * G32;
    const int       r      = (it.bx() - bx0) * R + rho;
    const bool      live   = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const bool      al16 = (((uintptr_t) base & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u) && ((n & 7) == 0);
        if (al16) {
            const int n8 = n >> 3;
            const int l  = gi * 32 + lane;
            if (n8 == 2 * STRIDE) {
                // Two-pass row (e.g. n_in = 512 at G32 = 1, n_in = 2048 at G32 = 4): issue both 16B loads up front.
                q4f_w4 u0, u1;
                if ((r & 1) == 0) {
                    u0 = q4d_ld16_g(row + 16 * l);
                    u1 = q4d_ld16_g(row + 16 * (l + STRIDE));
                } else {
                    u1 = q4d_ld16_g(row + 16 * (l + STRIDE));
                    u0 = q4d_ld16_g(row + 16 * l);
                }
                q4d_bf16_acc8<TC>(u0, a, l, xa16, acc);
                q4d_bf16_acc8<TC>(u1, a, l + STRIDE, xa16, acc);
            } else if (n8 == 4 * STRIDE) {
                // Four-pass row (e.g. n_in = 8192 at G32 = 8): issue all 4 16B loads up front in staggered order
                // into named register variables (avoids runtime-indexed local array spill).
                q4f_w4 u0, u1, u2, u3;
                switch (r & 3) {
                    case 0:
                        u0 = q4d_ld16_g(row + 16 * (l + 0 * STRIDE));
                        u1 = q4d_ld16_g(row + 16 * (l + 1 * STRIDE));
                        u2 = q4d_ld16_g(row + 16 * (l + 2 * STRIDE));
                        u3 = q4d_ld16_g(row + 16 * (l + 3 * STRIDE));
                        break;
                    case 1:
                        u1 = q4d_ld16_g(row + 16 * (l + 1 * STRIDE));
                        u2 = q4d_ld16_g(row + 16 * (l + 2 * STRIDE));
                        u3 = q4d_ld16_g(row + 16 * (l + 3 * STRIDE));
                        u0 = q4d_ld16_g(row + 16 * (l + 0 * STRIDE));
                        break;
                    case 2:
                        u2 = q4d_ld16_g(row + 16 * (l + 2 * STRIDE));
                        u3 = q4d_ld16_g(row + 16 * (l + 3 * STRIDE));
                        u0 = q4d_ld16_g(row + 16 * (l + 0 * STRIDE));
                        u1 = q4d_ld16_g(row + 16 * (l + 1 * STRIDE));
                        break;
                    default:
                        u3 = q4d_ld16_g(row + 16 * (l + 3 * STRIDE));
                        u0 = q4d_ld16_g(row + 16 * (l + 0 * STRIDE));
                        u1 = q4d_ld16_g(row + 16 * (l + 1 * STRIDE));
                        u2 = q4d_ld16_g(row + 16 * (l + 2 * STRIDE));
                        break;
                }
                q4d_bf16_acc8<TC>(u0, a, l + 0 * STRIDE, xa16, acc);
                q4d_bf16_acc8<TC>(u1, a, l + 1 * STRIDE, xa16, acc);
                q4d_bf16_acc8<TC>(u2, a, l + 2 * STRIDE, xa16, acc);
                q4d_bf16_acc8<TC>(u3, a, l + 3 * STRIDE, xa16, acc);
            } else if (l < n8) {
                // General length: 2-stage software-pipelined 16B loads.
                q4f_w4 u_cur = q4d_ld16_g(row + 16 * l);
                int    i     = l;
                for (; i + STRIDE < n8; i += STRIDE) {
                    const q4f_w4 u_nxt = q4d_ld16_g(row + 16 * (i + STRIDE));
                    q4d_bf16_acc8<TC>(u_cur, a, i, xa16, acc);
                    u_cur = u_nxt;
                }
                q4d_bf16_acc8<TC>(u_cur, a, i, xa16, acc);
            }
        } else {
            const bool a4 = ((uintptr_t) row & 3u) == 0u;
            const int  n4 = n >> 2;
            for (int i = gi * 32 + lane; i < n4; i += STRIDE) {
                const uint8_t * p  = row + 8 * i;
                const uint32_t  u0 = a4 ? q4q_ld32(p) : q4d_le32(p);
                const uint32_t  u1 = a4 ? q4q_ld32(p + 4) : q4d_le32(p + 4);
                const float     w0 = q4_as_f32((u0 & 0xffffu) << 16);
                const float     w1 = q4_as_f32(u0 & 0xffff0000u);
                const float     w2 = q4_as_f32((u1 & 0xffffu) << 16);
                const float     w3 = q4_as_f32(u1 & 0xffff0000u);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + 4 * i;
                        float         x0, x1, x2, x3;
                        q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                    }
                }
            }
        }
    }
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_BF16>(a, r, t, v);
            }
        }
    } else {
        q4d_reduce_store_nt<NT, G32, q4::T_BF16, TC>(it, (float *) lds, a, r, rho, gi, lane, live, acc);
    }
}

template <int NT, int G32, int TC>
Q4_DEV void q4k_dec_bf16_v2_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                  const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_bf16_v2<NT, G32, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_bf16_v2<NT, G32, TC>(it, lds, b, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_dec_bf16_v2<NT, G32, TC>(it, lds, c, s0 + s1);
    } else {
        q4k_dec_bf16_v2<NT, G32, TC>(it, lds, d, s0 + s1 + s2);
    }
}

inline bool q4g_dec_bf16_v2_supported(const q4a_mm & a) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) a;
    return false;
#else
    return a.w.type == q4::T_BF16 && a.w.data != nullptr && a.T >= 1 && a.T <= 8 && a.cols == nullptr &&
           a.tiles == nullptr && a.w.n_out > 0 && a.w.n_in > 0 && (a.w.n_in % 128) == 0 && a.x != nullptr &&
           a.y != nullptr;
#endif
}

inline bool q4g_dec_bf16_v2_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4g_dec_bf16_v2_supported(a[i]) || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
            a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
            return false;
        }
    }
    return true;
}

// Fused SwiGLU + BF16 shared-expert down GEMV (MAYA_Q4_GPU_KERNELS2, G32 = 1): issues all weight loads
// up front before staging silu(gate)*up into shared memory, then multiplies across TC tokens with 0-LDS
// wave shuffle reduction. Eliminates the separate SwiGLU launch and B_SHACT DRAM round-trip.
template <int NT, int TC>
Q4_DEV void q4k_dec_bf16_v2_swiglu(const q4_item & it, unsigned char * lds, const q4a_mm & a, const float * shgu,
                                   int32_t ld_shgu) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_bf16_v2_swiglu: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_bf16_v2_swiglu: TC is 1, 2, 4 or 8");
    constexpr int   R    = NT / 32;
    const int       n    = a.w.n_in;
    const int       n8   = n >> 3;
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx() * R + w32;
    const bool      live = base != nullptr && r < a.w.n_out;
    float *         xs   = (float *) lds;

    // Phase 0: issue weight loads up front for the 2-pass case (n == 512 -> n8 == 64) before SwiGLU + barrier.
    q4f_w4 u0{}, u1{};
    if (live && n8 == 64) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        if ((r & 1) == 0) {
            u0 = q4d_ld16_g(row + 16 * lane);
            u1 = q4d_ld16_g(row + 16 * (lane + 32));
        } else {
            u1 = q4d_ld16_g(row + 16 * (lane + 32));
            u0 = q4d_ld16_g(row + 16 * lane);
        }
    }

    // Phase 1: cooperatively compute silu(gate) * up into shared memory [a.T][n].
    const int tot = a.T * n;
    for (int idx = tid; idx < tot; idx += NT) {
        const int   t  = idx / n;
        const int   k  = idx - t * n;
        const float gv = shgu[(int64_t) t * ld_shgu + k];
        const float uv = shgu[(int64_t) t * ld_shgu + n + k];
        xs[idx]        = q4x_silu(gv) * uv;
    }
    q4_sync(it);

    // Phase 2: multiply loaded BF16 weights against LDS SwiGLU activations across TC tokens.
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    auto acc_lds = [&](const q4f_w4 & uv, int i8) {
        const float w0 = q4_as_f32((uv.v[0] & 0xffffu) << 16);
        const float w1 = q4_as_f32(uv.v[0] & 0xffff0000u);
        const float w2 = q4_as_f32((uv.v[1] & 0xffffu) << 16);
        const float w3 = q4_as_f32(uv.v[1] & 0xffff0000u);
        const float w4 = q4_as_f32((uv.v[2] & 0xffffu) << 16);
        const float w5 = q4_as_f32(uv.v[2] & 0xffff0000u);
        const float w6 = q4_as_f32((uv.v[3] & 0xffffu) << 16);
        const float w7 = q4_as_f32(uv.v[3] & 0xffff0000u);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const float * xp = xs + t * n + 8 * i8;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                q4d_ld4_x(xp, true, x0, x1, x2, x3);
                q4d_ld4_x(xp + 4, true, x4, x5, x6, x7);
                acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
            }
        }
    };
    if (live) {
        if (n8 == 64) {
            acc_lds(u0, lane);
            acc_lds(u1, lane + 32);
        } else {
            const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
            for (int i = lane; i < n8; i += 32) {
                acc_lds(q4d_ld16_g(row + 16 * i), i);
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && (TC == 1 || t < a.T)) {
            q4k_mm_store<q4::T_BF16>(a, r, t, v);
        }
    }
}

inline bool q4g_dec_bf16_v2_swiglu_supported(const q4a_mm & a, const float * shgu, int32_t ld_shgu,
                                             size_t smem_per_block = 0) {
    if (!q4g_dec_bf16_v2_supported(a) || shgu == nullptr || ld_shgu < 2 * a.w.n_in || a.w.n_in > 512) {
        return false;
    }
    if (((uintptr_t) a.w.data & 15u) != 0u || (a.w.row_bytes & 15u) != 0u) {
        return false;
    }
    const size_t lds = (size_t) q4_gemv_tc(a.T) * (size_t) a.w.n_in * sizeof(float);
    return smem_per_block == 0 || lds <= smem_per_block;
}

// ----------------------------------------------------------------------------------------------------------------
// Dense 8-bit group-128 kernels (T_I8G128, behind MAYA_Q4_GPU_DENSE8=auto|off|on; auto = on for FITQ, off for GGUF).
// Arithmetic rule: exact int32 dot I_g per group of 128 bytes, then fma((float) I_g, sw_g * sx_g, acc) in
// strictly ascending group order g = 0 .. ng-1. Invariant to T, n_cu, single/multi, and backend.

Q4_DEV float q4d_finite_f32(float v) {
    const uint32_t u = q4_as_u32(v);
    return ((u & 0x7f800000u) == 0x7f800000u) ? 0.0f : v;
}

Q4_DEV float q4d_abs_f32(float v) {
    return q4_as_f32(q4_as_u32(v) & 0x7fffffffu);
}

Q4_DEV int32_t q4d_quant_rne_i8(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    float q = rintf(v);
#else
    float q = std::nearbyintf(v);
#endif
    if (q > 127.0f) {
        q = 127.0f;
    } else if (q < -127.0f) {
        q = -127.0f;
    }
    return (int32_t) q;
}

Q4_DEV uint32_t q4d_pack4_i8(float v0, float v1, float v2, float v3, float inv) {
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q4d_quant_rne_i8(v0 * inv);
    const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) q4d_quant_rne_i8(v1 * inv);
    const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) q4d_quant_rne_i8(v2 * inv);
    const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) q4d_quant_rne_i8(v3 * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Quantise x[T][n_in] floats into T_I8G128 row layout (n_in int8 codes + ng float scales, 16-byte aligned).
// Grid: (n_in / 128, ceil(T / 8)), NT = 256 (8 x 32-lane sub-groups, zero LDS, zero barriers).
template <int NT>
Q4_DEV void q4k_quant_i8g128(const q4_item & it, const float * x, int32_t ldx, int32_t T, int32_t n_in,
                             uint8_t * y, uint64_t row_bytes) {
    static_assert(NT == 256, "q4k_quant_i8g128: NT is 256");
    const int tid    = it.tid();
    const int g32    = tid >> 5;
    const int lane32 = tid & 31;
    const int  g      = it.bx();
    const int  t      = it.by() * 8 + g32;
    const bool live   = t < T;
    float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (live) {
        const float * xr  = x + (int64_t) t * ldx + g * 128 + 4 * lane32;
        const bool    a16 = ((uintptr_t) xr & 15u) == 0u;
        q4d_ld4_xg(xr, a16, v0, v1, v2, v3);
        v0 = q4d_finite_f32(v0);
        v1 = q4d_finite_f32(v1);
        v2 = q4d_finite_f32(v2);
        v3 = q4d_finite_f32(v3);
    }
    float mx = q4_max(q4_max(q4d_abs_f32(v0), q4d_abs_f32(v1)), q4_max(q4d_abs_f32(v2), q4d_abs_f32(v3)));
    Q4_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        mx = q4_max(mx, q4_shfl_xor(it, mx, off));
    }
    if (live) {
        const float    sc   = mx / 127.0f;
        const float    inv  = mx > 0.0f ? (127.0f / mx) : 0.0f;
        const uint32_t pack = q4d_pack4_i8(v0, v1, v2, v3, inv);
        uint8_t *      yr   = y + (uint64_t) t * row_bytes;
        reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = pack;
        if (lane32 == 0) {
            reinterpret_cast<float *>(yr + n_in)[g] = sc;
        }
    }
}

// One 32-lane sub-group per row (4 groups x 8 lanes/group = 512 weights/pass), software-pipelined 16B weight loads,
// exact int32 group dot products reduced by 3 XOR shuffles, strictly ascending FMA order via 6 portable XOR shuffles.
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128(const q4_item & it, const q4a_mm & a, const uint8_t * xq, uint64_t xq_rb, int bx0 = 0) {
    static_assert(NT == 64 || NT == 128 || NT == 256, "q4k_dec_i8g128: NT is 64, 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128: TC is 1, 2, 4 or 8");
    constexpr int   R      = NT / 32;
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane32 = tid & 31;
    const int       g4     = lane32 >> 3;
    const int       l8     = lane32 & 7;
    const int       r      = (it.bx() - bx0) * R + w32;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      live   = base != nullptr && r < a.w.n_out;
    const int       n_in   = a.w.n_in;
    const int       ng     = n_in >> 7;
    const uint8_t * wrow   = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
    const float *   wsc    = live ? reinterpret_cast<const float *>(wrow + n_in) : nullptr;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    auto process_pass = [&](const q4f_w4 & wv, float sw, int g) {
        const bool ok = live && g < ng;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            int32_t idot = 0;
            float   sc   = 0.0f;
            if (ok && (TC == 1 || t < a.T)) {
                const uint8_t * xr = xq + (uint64_t) t * xq_rb;
                const q4f_w4    xv = q4d_ld16_g(xr + g * 128 + l8 * 16);
                idot               = q4_dp4a((int) wv.v[0], (int) xv.v[0], idot);
                idot               = q4_dp4a((int) wv.v[1], (int) xv.v[1], idot);
                idot               = q4_dp4a((int) wv.v[2], (int) xv.v[2], idot);
                idot               = q4_dp4a((int) wv.v[3], (int) xv.v[3], idot);
                sc                 = sw * reinterpret_cast<const float *>(xr + n_in)[g];
            }
            idot = idot + q4_shfl_xor(it, idot, 4);
            idot = idot + q4_shfl_xor(it, idot, 2);
            idot = idot + q4_shfl_xor(it, idot, 1);
            const float f0 = (float) idot;
            const float s0 = sc;
            const float f1 = q4_shfl_xor(it, f0, 8);
            const float s1 = q4_shfl_xor(it, s0, 8);
            const float f2 = q4_shfl_xor(it, f0, 16);
            const float s2 = q4_shfl_xor(it, s0, 16);
            const float f3 = q4_shfl_xor(it, f1, 16);
            const float s3 = q4_shfl_xor(it, s1, 16);
            if (lane32 == 0) {
                acc[t] = q4_fma(f0, s0, acc[t]);
                acc[t] = q4_fma(f1, s1, acc[t]);
                acc[t] = q4_fma(f2, s2, acc[t]);
                acc[t] = q4_fma(f3, s3, acc[t]);
            }
        }
    };

    if (ng > 0) {
        q4f_w4 w_cur{};
        float  sw_cur = 0.0f;
        if (live && g4 < ng) {
            w_cur  = q4d_ld16_g(wrow + g4 * 128 + l8 * 16);
            sw_cur = wsc[g4];
        }
        int gb = 0;
        for (; gb + 4 < ng; gb += 4) {
            q4f_w4    w_nxt{};
            float     sw_nxt = 0.0f;
            const int gn     = gb + 4 + g4;
            if (live && gn < ng) {
                w_nxt  = q4d_ld16_g(wrow + gn * 128 + l8 * 16);
                sw_nxt = wsc[gn];
            }
            process_pass(w_cur, sw_cur, gb + g4);
            w_cur  = w_nxt;
            sw_cur = sw_nxt;
        }
        process_pass(w_cur, sw_cur, gb + g4);
    }

    if (live && lane32 == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                q4k_mm_store<q4::T_I8G128>(a, r, t, acc[t]);
            }
        }
    }
}

template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_multi(const q4_item & it, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c,
                                 const q4a_mm & d, const uint8_t * xq, uint64_t xq_rb, int s0, int s1, int s2) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_i8g128<NT, TC>(it, a, xq, xq_rb, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_i8g128<NT, TC>(it, b, xq, xq_rb, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_dec_i8g128<NT, TC>(it, c, xq, xq_rb, s0 + s1);
    } else {
        q4k_dec_i8g128<NT, TC>(it, d, xq, xq_rb, s0 + s1 + s2);
    }
}

template <int B> struct q4d_batch_tag {
    static constexpr int value = B;
};

// Cooperative in-LDS T_I8G128 quantisation helper (bit-identical to q4k_quant_i8g128).
// Batches 2 groups per iteration to overlap global_load_b128 and wave XOR-shuffle latencies at low register count.
// Caller must execute q4_sync(it) before reading LDS.
template <int NT, int TC>
Q4_DEV void q4k_quant_i8g128_lds(const q4_item & it, unsigned char * lds, const float * x, int32_t ldx, int32_t T,
                                 int32_t n_in, uint64_t xrb) {
    constexpr int R      = NT / 32;
    const int     tid    = it.tid();
    const int     w32    = tid >> 5;
    const int     lane32 = tid & 31;
    const int     ng     = n_in >> 7;
    const bool    xa16   = (((uintptr_t) x & 15u) == 0u) && (TC == 1 || ((ldx & 3) == 0));
    // Loop count is block-uniform so all 64 lanes of a wave64 participate in the XOR shuffles.
    const int n_tg   = T * ng;
    const int n_iter = (n_tg + R - 1) / R;

    auto do_batch = [&](int it0, auto batch_tag) {
        constexpr int B = decltype(batch_tag)::value;
        int           t[B], g[B];
        bool          act[B];
        float         v0[B], v1[B], v2[B], v3[B], mx[B];
        Q4_UNROLL
        for (int b = 0; b < B; ++b) {
            const int tg = (it0 + b) * R + w32;
            act[b]       = tg < n_tg;
            t[b]         = 0;
            g[b]         = 0;
            v0[b] = 0.0f; v1[b] = 0.0f; v2[b] = 0.0f; v3[b] = 0.0f;
            if (act[b]) {
                if constexpr (TC == 1) {
                    t[b] = 0;
                    g[b] = tg;
                } else {
                    t[b] = tg / ng;
                    g[b] = tg - t[b] * ng;
                }
                const float * xr = x + (int64_t) t[b] * ldx + g[b] * 128 + 4 * lane32;
                q4d_ld4_xg(xr, xa16, v0[b], v1[b], v2[b], v3[b]);
            }
        }
        Q4_UNROLL
        for (int b = 0; b < B; ++b) {
            if (act[b]) {
                v0[b] = q4d_finite_f32(v0[b]);
                v1[b] = q4d_finite_f32(v1[b]);
                v2[b] = q4d_finite_f32(v2[b]);
                v3[b] = q4d_finite_f32(v3[b]);
            }
            mx[b] = q4_max(q4_max(q4d_abs_f32(v0[b]), q4d_abs_f32(v1[b])),
                           q4_max(q4d_abs_f32(v2[b]), q4d_abs_f32(v3[b])));
        }
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            Q4_UNROLL
            for (int b = 0; b < B; ++b) {
                mx[b] = q4_max(mx[b], q4_shfl_xor(it, mx[b], off));
            }
        }
        Q4_UNROLL
        for (int b = 0; b < B; ++b) {
            if (act[b]) {
                const float    sc   = mx[b] / 127.0f;
                const float    inv  = mx[b] > 0.0f ? (127.0f / mx[b]) : 0.0f;
                const uint32_t pack = q4d_pack4_i8(v0[b], v1[b], v2[b], v3[b], inv);
                uint8_t *      yr   = lds + (uint64_t) t[b] * xrb;
                reinterpret_cast<uint32_t *>(yr)[g[b] * 32 + lane32] = pack;
                if (lane32 == 0) {
                    reinterpret_cast<float *>(yr + n_in)[g[b]] = sc;
                }
            }
        }
    };

    int it_g = 0;
    for (; it_g + 2 <= n_iter; it_g += 2) {
        do_batch(it_g, q4d_batch_tag<2>{});
    }
    if (it_g < n_iter) {
        do_batch(it_g, q4d_batch_tag<1>{});
    }
}

// Phase 2 of fused in-LDS T_I8G128 decode GEMV: overlaps initial weight prefetch with q4_sync, then runs
// software-pipelined weight loads + exact ascending group FMA against LDS-quantised activations.
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_from_lds(const q4_item & it, const unsigned char * lds, const q4a_mm & a, int bx0) {
    constexpr int   R      = NT / 32;
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane32 = tid & 31;
    const int       g4     = lane32 >> 3;
    const int       l8     = lane32 & 7;
    const int       r      = (it.bx() - bx0) * R + w32;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      live   = base != nullptr && r < a.w.n_out;
    const int       n_in   = a.w.n_in;
    const int       ng     = n_in >> 7;
    const uint64_t  xrb    = q4_i8g128_row_bytes(n_in);
    const uint8_t * wrow   = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
    const float *   wsc    = live ? reinterpret_cast<const float *>(wrow + n_in) : nullptr;

    // Issue the first 4-group weight load before the LDS barrier so DRAM latency overlaps with q4_sync.
    q4f_w4 w_cur{};
    float  sw_cur = 0.0f;
    if (live && g4 < ng) {
        w_cur  = q4d_ld16_g(wrow + g4 * 128 + l8 * 16);
        sw_cur = wsc[g4];
    }
    q4_sync(it);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    auto process_pass = [&](const q4f_w4 & wv, float sw, int g) {
        const bool ok = live && g < ng;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            int32_t idot = 0;
            float   sc   = 0.0f;
            if (ok && (TC == 1 || t < a.T)) {
                const uint8_t * xr = lds + (uint64_t) t * xrb;
                const q4f_w4    xv = q4f_ld16(xr + g * 128 + l8 * 16);
                idot               = q4_dp4a((int) wv.v[0], (int) xv.v[0], idot);
                idot               = q4_dp4a((int) wv.v[1], (int) xv.v[1], idot);
                idot               = q4_dp4a((int) wv.v[2], (int) xv.v[2], idot);
                idot               = q4_dp4a((int) wv.v[3], (int) xv.v[3], idot);
                sc                 = sw * reinterpret_cast<const float *>(xr + n_in)[g];
            }
            idot = idot + q4_shfl_xor(it, idot, 4);
            idot = idot + q4_shfl_xor(it, idot, 2);
            idot = idot + q4_shfl_xor(it, idot, 1);
            const float f0 = (float) idot;
            const float s0 = sc;
            const float f1 = q4_shfl_xor(it, f0, 8);
            const float s1 = q4_shfl_xor(it, s0, 8);
            const float f2 = q4_shfl_xor(it, f0, 16);
            const float s2 = q4_shfl_xor(it, s0, 16);
            const float f3 = q4_shfl_xor(it, f1, 16);
            const float s3 = q4_shfl_xor(it, s1, 16);
            if (lane32 == 0) {
                acc[t] = q4_fma(f0, s0, acc[t]);
                acc[t] = q4_fma(f1, s1, acc[t]);
                acc[t] = q4_fma(f2, s2, acc[t]);
                acc[t] = q4_fma(f3, s3, acc[t]);
            }
        }
    };

    if (ng > 0) {
        int gb = 0;
        for (; gb + 4 < ng; gb += 4) {
            q4f_w4    w_nxt{};
            float     sw_nxt = 0.0f;
            const int gn     = gb + 4 + g4;
            if (live && gn < ng) {
                w_nxt  = q4d_ld16_g(wrow + gn * 128 + l8 * 16);
                sw_nxt = wsc[gn];
            }
            process_pass(w_cur, sw_cur, gb + g4);
            w_cur  = w_nxt;
            sw_cur = sw_nxt;
        }
        process_pass(w_cur, sw_cur, gb + g4);
    }

    if (live && lane32 == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                q4k_mm_store<q4::T_I8G128>(a, r, t, acc[t]);
            }
        }
    }
}

// Fused in-LDS T_I8G128 quantisation + exact ascending group-128 decode GEMV (zero standalone quant_i8g128 launch,
// zero global xq DRAM round-trip, bit-identical to q4k_quant_i8g128 + q4k_dec_i8g128).
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_fused(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 64 || NT == 128 || NT == 256, "q4k_dec_i8g128_fused: NT is 64, 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_fused: TC is 1, 2, 4 or 8");
    const uint64_t xrb = q4_i8g128_row_bytes(a.w.n_in);
    q4k_quant_i8g128_lds<NT, TC>(it, lds, a.x, a.ldx, a.T, a.w.n_in, xrb);
    q4k_dec_i8g128_from_lds<NT, TC>(it, lds, a, bx0);
}

template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_multi_fused(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                       const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
    static_assert(NT == 64 || NT == 128 || NT == 256, "q4k_dec_i8g128_multi_fused: NT is 64, 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_multi_fused: TC is 1, 2, 4 or 8");
    const uint64_t xrb = q4_i8g128_row_bytes(a.w.n_in);
    q4k_quant_i8g128_lds<NT, TC>(it, lds, a.x, a.ldx, a.T, a.w.n_in, xrb);
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_i8g128_from_lds<NT, TC>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_i8g128_from_lds<NT, TC>(it, lds, b, s0);
    } else if (bx < s0 + s1 + s2) {
        q4k_dec_i8g128_from_lds<NT, TC>(it, lds, c, s0 + s1);
    } else {
        q4k_dec_i8g128_from_lds<NT, TC>(it, lds, d, s0 + s1 + s2);
    }
}

// Fused SwiGLU + in-LDS T_I8G128 quantisation + shared-expert down GEMV (zero global B_SHACT traffic).
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_swiglu(const q4_item & it, unsigned char * lds, const q4a_mm & a, const float * shgu,
                                  int32_t ld_shgu) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_i8g128_swiglu: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_swiglu: TC is 1, 2, 4 or 8");
    constexpr int   R      = NT / 32;
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane32 = tid & 31;
    const int       g4     = lane32 >> 3;
    const int       l8     = lane32 & 7;
    const int       r0     = it.bx() * R + w32;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      live0  = base != nullptr && r0 < a.w.n_out;
    const int       n_in   = a.w.n_in;
    const int       ng     = n_in >> 7;
    const uint64_t  xrb    = q4_i8g128_row_bytes(n_in);
    const uint8_t * wrow0  = live0 ? (base + (uint64_t) r0 * a.w.row_bytes) : nullptr;
    const float *   wsc0   = live0 ? reinterpret_cast<const float *>(wrow0 + n_in) : nullptr;

    // Phase 0: issue the first row's weight load + scale up front for the single-pass n_in <= 512 case before SwiGLU + quant.
    q4f_w4 w0{};
    float  sw0 = 0.0f;
    if (live0 && g4 < ng) {
        w0  = q4d_ld16_g(wrow0 + g4 * 128 + l8 * 16);
        sw0 = wsc0[g4];
    }

    // Phase 1: each 32-lane sub-group computes SwiGLU + T_I8G128 quant for its assigned (token, group) into LDS.
    // Loop count is block-uniform so all 64 lanes of a wave64 participate in the XOR shuffles.
    const int n_tg   = a.T * ng;
    const int n_iter = (n_tg + R - 1) / R;
    for (int it_g = 0; it_g < n_iter; ++it_g) {
        const int  tg     = it_g * R + w32;
        const bool active = tg < n_tg;
        int        t = 0, g = 0;
        float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            t                 = tg / ng;
            g                 = tg - t * ng;
            const int     off = g * 128 + 4 * lane32;
            const float * gp  = shgu + (int64_t) t * ld_shgu + off;
            const float * up  = gp + n_in;
            v0                = q4d_finite_f32(q4x_silu(gp[0]) * up[0]);
            v1                = q4d_finite_f32(q4x_silu(gp[1]) * up[1]);
            v2                = q4d_finite_f32(q4x_silu(gp[2]) * up[2]);
            v3                = q4d_finite_f32(q4x_silu(gp[3]) * up[3]);
        }
        float mx = q4_max(q4_max(q4d_abs_f32(v0), q4d_abs_f32(v1)), q4_max(q4d_abs_f32(v2), q4d_abs_f32(v3)));
        Q4_UNROLL
        for (int sh = 16; sh >= 1; sh >>= 1) {
            mx = q4_max(mx, q4_shfl_xor(it, mx, sh));
        }
        if (active) {
            const float sc  = mx / 127.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            uint8_t *   yr  = lds + (uint64_t) t * xrb;
            reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = q4d_pack4_i8(v0, v1, v2, v3, inv);
            if (lane32 == 0) {
                reinterpret_cast<float *>(yr + n_in)[g] = sc;
            }
        }
    }
    q4_sync(it);

    // Phase 2: grid-strided rows reusing LDS-quantised SwiGLU with exact ascending group FMA.
    const int step_r = it.nbx() * R;
    for (int rb = it.bx() * R; rb < a.w.n_out; rb += step_r) {
        const int       r    = rb + w32;
        const bool      live = base != nullptr && r < a.w.n_out;
        const uint8_t * wrow = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
        const float *   wsc  = live ? reinterpret_cast<const float *>(wrow + n_in) : nullptr;
        q4f_w4          w_nxt{};
        float           sw_nxt = 0.0f;
        const int       r_nxt  = r + step_r;
        const bool      has_nx = (ng <= 4) && (base != nullptr) && (r_nxt < a.w.n_out) && (g4 < ng);
        if (has_nx) {
            const uint8_t * nr = base + (uint64_t) r_nxt * a.w.row_bytes;
            w_nxt              = q4d_ld16_g(nr + g4 * 128 + l8 * 16);
            sw_nxt             = reinterpret_cast<const float *>(nr + n_in)[g4];
        }
        float acc[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        for (int gb = 0; gb < ng; gb += 4) {
            const int    g  = gb + g4;
            const bool   ok = live && g < ng;
            const q4f_w4 wv = (gb == 0) ? w0 : (ok ? q4d_ld16_g(wrow + g * 128 + l8 * 16) : q4f_w4{});
            const float  sw = (gb == 0) ? sw0 : (ok ? wsc[g] : 0.0f);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                int32_t idot = 0;
                float   sc   = 0.0f;
                if (ok && (TC == 1 || t < a.T)) {
                    const uint8_t * xr = lds + (uint64_t) t * xrb;
                    const q4f_w4    xv = q4f_ld16(xr + g * 128 + l8 * 16);
                    idot               = q4_dp4a((int) wv.v[0], (int) xv.v[0], idot);
                    idot               = q4_dp4a((int) wv.v[1], (int) xv.v[1], idot);
                    idot               = q4_dp4a((int) wv.v[2], (int) xv.v[2], idot);
                    idot               = q4_dp4a((int) wv.v[3], (int) xv.v[3], idot);
                    sc                 = sw * reinterpret_cast<const float *>(xr + n_in)[g];
                }
                idot = idot + q4_shfl_xor(it, idot, 4);
                idot = idot + q4_shfl_xor(it, idot, 2);
                idot = idot + q4_shfl_xor(it, idot, 1);
                const float f0 = (float) idot;
                const float s0 = sc;
                const float f1 = q4_shfl_xor(it, f0, 8);
                const float s1 = q4_shfl_xor(it, s0, 8);
                const float f2 = q4_shfl_xor(it, f0, 16);
                const float s2 = q4_shfl_xor(it, s0, 16);
                const float f3 = q4_shfl_xor(it, f1, 16);
                const float s3 = q4_shfl_xor(it, s1, 16);
                if (lane32 == 0) {
                    acc[t] = q4_fma(f0, s0, acc[t]);
                    acc[t] = q4_fma(f1, s1, acc[t]);
                    acc[t] = q4_fma(f2, s2, acc[t]);
                    acc[t] = q4_fma(f3, s3, acc[t]);
                }
            }
        }
        if (live && lane32 == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    q4k_mm_store<q4::T_I8G128>(a, r, t, acc[t]);
                }
            }
        }
        if (has_nx) {
            w0  = w_nxt;
            sw0 = sw_nxt;
        } else if (rb + step_r < a.w.n_out && base != nullptr && r_nxt < a.w.n_out && g4 < ng) {
            const uint8_t * nr = base + (uint64_t) r_nxt * a.w.row_bytes;
            w0                 = q4d_ld16_g(nr + g4 * 128 + l8 * 16);
            sw0                = reinterpret_cast<const float *>(nr + n_in)[g4];
        }
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 2-adjacent-row-per-warp (16 rows/CTA -> 128 CTAs for N=2048) fused SwiGLU + LDS I8G128 quant + down GEMV (n_in <= 512):
// hoists BOTH rows' streaming weights before Phase 1 SwiGLU (zero iter-1 DRAM stall), uses float4 gp/up loads,
// and shares every SMEM xv load across 2 rows; 0-ULP bit-exact to q4k_dec_i8g128_swiglu.
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_swiglu_mr2(const q4_item & it, unsigned char * lds, const q4a_mm & a, const float * shgu,
                                      int32_t ld_shgu) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_i8g128_swiglu_mr2: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_swiglu_mr2: TC is 1, 2, 4 or 8");
    constexpr int   R      = NT / 32;  // 8 warps/CTA -> 16 rows/CTA
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane32 = tid & 31;
    const int       g4     = lane32 >> 3;
    const int       l8     = lane32 & 7;
    const int       r0     = (it.bx() * R + w32) * 2;
    const int       r1     = r0 + 1;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      live0  = base != nullptr && r0 < a.w.n_out;
    const bool      live1  = base != nullptr && r1 < a.w.n_out;
    const int       n_in   = a.w.n_in;
    const int       ng     = n_in >> 7;  // <= 4
    const uint64_t  xrb    = q4_i8g128_row_bytes(n_in);

    // Phase 0: hoist BOTH rows' streaming weights + scales before Phase 1 SwiGLU + quant + barrier.
    q4f_w4 w0{}, w1{};
    float  sw0 = 0.0f, sw1 = 0.0f;
    if (live0 && g4 < ng) {
        const uint8_t * wr0 = base + (uint64_t) r0 * a.w.row_bytes;
        w0                  = q4d_ld16_stream(wr0 + g4 * 128 + l8 * 16);
        sw0                 = reinterpret_cast<const float *>(wr0 + n_in)[g4];
    }
    if (live1 && g4 < ng) {
        const uint8_t * wr1 = base + (uint64_t) r1 * a.w.row_bytes;
        w1                  = q4d_ld16_stream(wr1 + g4 * 128 + l8 * 16);
        sw1                 = reinterpret_cast<const float *>(wr1 + n_in)[g4];
    }

    // Phase 1: cooperatively compute SwiGLU + T_I8G128 quant into LDS using vectorized float4 loads.
    const int  n_tg   = a.T * ng;
    const int  n_iter = (n_tg + R - 1) / R;
    const bool ga16   = (((uintptr_t) shgu & 15u) == 0u) && ((ld_shgu & 3) == 0) && ((n_in & 3) == 0);
    for (int it_g = 0; it_g < n_iter; ++it_g) {
        const int  tg     = it_g * R + w32;
        const bool active = tg < n_tg;
        int        t = 0, g = 0;
        float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            t                 = tg / ng;
            g                 = tg - t * ng;
            const int     off = g * 128 + 4 * lane32;
            const float * gp  = shgu + (int64_t) t * ld_shgu + off;
            const float * up  = gp + n_in;
            float         g0, g1, g2, g3, u0, u1, u2, u3;
            if (ga16) {
                const float4 gv = *reinterpret_cast<const float4 *>(gp);
                const float4 uv = *reinterpret_cast<const float4 *>(up);
                g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
                u0 = uv.x; u1 = uv.y; u2 = uv.z; u3 = uv.w;
            } else {
                g0 = gp[0]; g1 = gp[1]; g2 = gp[2]; g3 = gp[3];
                u0 = up[0]; u1 = up[1]; u2 = up[2]; u3 = up[3];
            }
            v0 = q4d_finite_f32(q4x_silu(g0) * u0);
            v1 = q4d_finite_f32(q4x_silu(g1) * u1);
            v2 = q4d_finite_f32(q4x_silu(g2) * u2);
            v3 = q4d_finite_f32(q4x_silu(g3) * u3);
        }
        float mx = q4_max(q4_max(q4d_abs_f32(v0), q4d_abs_f32(v1)), q4_max(q4d_abs_f32(v2), q4d_abs_f32(v3)));
        Q4_UNROLL
        for (int sh = 16; sh >= 1; sh >>= 1) {
            mx = q4_max(mx, q4_shfl_xor(it, mx, sh));
        }
        if (active) {
            const float sc  = mx / 127.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            uint8_t *   yr  = lds + (uint64_t) t * xrb;
            reinterpret_cast<uint32_t *>(yr)[g * 32 + lane32] = q4d_pack4_i8(v0, v1, v2, v3, inv);
            if (lane32 == 0) {
                reinterpret_cast<float *>(yr + n_in)[g] = sc;
            }
        }
    }
    q4_sync(it);

    // Phase 2: share each SMEM xv load across both adjacent rows r0, r1 with exact ascending group FMA.
    const bool ok0 = live0 && g4 < ng;
    const bool ok1 = live1 && g4 < ng;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        int32_t i0 = 0, i1 = 0;
        float   s0 = 0.0f, s1 = 0.0f;
        if (ok0 && (TC == 1 || t < a.T)) {
            const uint8_t * xr = lds + (uint64_t) t * xrb;
            const q4f_w4    xv = q4f_ld16(xr + g4 * 128 + l8 * 16);
            const float     xs = reinterpret_cast<const float *>(xr + n_in)[g4];
            i0                 = q4_dp4a((int) w0.v[0], (int) xv.v[0], i0);
            i0                 = q4_dp4a((int) w0.v[1], (int) xv.v[1], i0);
            i0                 = q4_dp4a((int) w0.v[2], (int) xv.v[2], i0);
            i0                 = q4_dp4a((int) w0.v[3], (int) xv.v[3], i0);
            s0                 = sw0 * xs;
            if (ok1) {
                i1 = q4_dp4a((int) w1.v[0], (int) xv.v[0], i1);
                i1 = q4_dp4a((int) w1.v[1], (int) xv.v[1], i1);
                i1 = q4_dp4a((int) w1.v[2], (int) xv.v[2], i1);
                i1 = q4_dp4a((int) w1.v[3], (int) xv.v[3], i1);
                s1 = sw1 * xs;
            }
        }
        i0 = i0 + q4_shfl_xor(it, i0, 4);
        i0 = i0 + q4_shfl_xor(it, i0, 2);
        i0 = i0 + q4_shfl_xor(it, i0, 1);
        i1 = i1 + q4_shfl_xor(it, i1, 4);
        i1 = i1 + q4_shfl_xor(it, i1, 2);
        i1 = i1 + q4_shfl_xor(it, i1, 1);

        const float f0a = (float) i0;
        const float f1a = q4_shfl_xor(it, f0a, 8);
        const float s1a = q4_shfl_xor(it, s0, 8);
        const float f2a = q4_shfl_xor(it, f0a, 16);
        const float s2a = q4_shfl_xor(it, s0, 16);
        const float f3a = q4_shfl_xor(it, f1a, 16);
        const float s3a = q4_shfl_xor(it, s1a, 16);

        const float f0b = (float) i1;
        const float f1b = q4_shfl_xor(it, f0b, 8);
        const float s1b = q4_shfl_xor(it, s1, 8);
        const float f2b = q4_shfl_xor(it, f0b, 16);
        const float s2b = q4_shfl_xor(it, s1, 16);
        const float f3b = q4_shfl_xor(it, f1b, 16);
        const float s3b = q4_shfl_xor(it, s1b, 16);

        if (lane32 == 0 && (TC == 1 || t < a.T)) {
            if (live0) {
                float acc = q4_fma(f0a, s0, 0.0f);
                acc       = q4_fma(f1a, s1a, acc);
                acc       = q4_fma(f2a, s2a, acc);
                acc       = q4_fma(f3a, s3a, acc);
                q4k_mm_store<q4::T_I8G128>(a, r0, t, acc);
            }
            if (live1) {
                float acc = q4_fma(f0b, s1, 0.0f);
                acc       = q4_fma(f1b, s1b, acc);
                acc       = q4_fma(f2b, s2b, acc);
                acc       = q4_fma(f3b, s3b, acc);
                q4k_mm_store<q4::T_I8G128>(a, r1, t, acc);
            }
        }
    }
}
#endif

inline bool q4g_dec_i8g128_supported(const q4a_mm & a) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) a;
    return false;
#else
    return a.w.type == q4::T_I8G128 && a.T >= 1 && a.T <= 8 && a.cols == nullptr && a.tiles == nullptr &&
           a.w.n_out > 0 && a.w.n_in > 0 && (a.w.n_in % 128) == 0 && a.x != nullptr && a.y != nullptr;
#endif
}

inline bool q4g_dec_i8g128_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!q4g_dec_i8g128_supported(a[i]) || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
            a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
            return false;
        }
    }
    return true;
}

inline bool q4g_dec_i8g128_fused_supported(const q4a_mm & a, size_t smem_per_block = 0) {
    if (!q4g_dec_i8g128_supported(a)) {
        return false;
    }
    const size_t lds = (size_t) a.T * (size_t) q4_i8g128_row_bytes(a.w.n_in);
    const size_t cap = (smem_per_block > 0 && smem_per_block < 20480u) ? smem_per_block : 20480u;
    return lds <= cap;
}

inline bool q4g_dec_i8g128_swiglu_supported(const q4a_mm & a, const float * shgu, int32_t ld_shgu,
                                            size_t smem_per_block = 0) {
    if (!q4g_dec_i8g128_supported(a) || shgu == nullptr || ld_shgu < 2 * a.w.n_in || a.w.n_in > 1024) {
        return false;
    }
    const size_t lds = (size_t) q4_gemv_tc(a.T) * (size_t) q4_i8g128_row_bytes(a.w.n_in);
    return smem_per_block == 0 || lds <= smem_per_block;
}

// Direct-FP32-activation T_I8G128 decode GEMV with G32 warp parallelism (zero quant_i8g128 launch overhead,
// full FP32 activations in L1/registers, half the weight HBM bytes vs BF16, bit-invariant to n_cu and T).
template <int NT, int G32, int TC>
Q4_DEV void q4k_dec_i8g128_f32x(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_i8g128_f32x: NT is 128 or 256");
    static_assert(G32 == 1 || G32 == 4 || G32 == 8, "q4k_dec_i8g128_f32x: G32 is 1, 4 or 8");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_f32x: TC is 1, 2, 4 or 8");
    constexpr int   W      = G32 * 32;
    constexpr int   R      = NT / W;
    const int       tid    = it.tid();
    const int       rl     = tid / W;
    const int       lane   = tid - rl * W;
    const int       r      = (it.bx() - bx0) * R + rl;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      live   = base != nullptr && r < a.w.n_out;
    const int       n      = a.w.n_in;
    const int       n16    = n >> 4;
    const uint8_t * row    = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
    const float *   wsc    = live ? reinterpret_cast<const float *>(row + n) : nullptr;
    const bool      xa16   = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    auto dot16 = [&](const q4f_w4 & uv, float sw, int i16) {
        const int off = 16 * i16;
        const float w0  = (float) (int) (int8_t) (uv.v[0] & 0xffu);
        const float w1  = (float) (int) (int8_t) ((uv.v[0] >> 8) & 0xffu);
        const float w2  = (float) (int) (int8_t) ((uv.v[0] >> 16) & 0xffu);
        const float w3  = (float) (int) (int8_t) (uv.v[0] >> 24);
        const float w4  = (float) (int) (int8_t) (uv.v[1] & 0xffu);
        const float w5  = (float) (int) (int8_t) ((uv.v[1] >> 8) & 0xffu);
        const float w6  = (float) (int) (int8_t) ((uv.v[1] >> 16) & 0xffu);
        const float w7  = (float) (int) (int8_t) (uv.v[1] >> 24);
        const float w8  = (float) (int) (int8_t) (uv.v[2] & 0xffu);
        const float w9  = (float) (int) (int8_t) ((uv.v[2] >> 8) & 0xffu);
        const float w10 = (float) (int) (int8_t) ((uv.v[2] >> 16) & 0xffu);
        const float w11 = (float) (int) (int8_t) (uv.v[2] >> 24);
        const float w12 = (float) (int) (int8_t) (uv.v[3] & 0xffu);
        const float w13 = (float) (int) (int8_t) ((uv.v[3] >> 8) & 0xffu);
        const float w14 = (float) (int) (int8_t) ((uv.v[3] >> 16) & 0xffu);
        const float w15 = (float) (int) (int8_t) (uv.v[3] >> 24);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const float * xp = a.x + (int64_t) t * a.ldx + off;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                q4d_ld4_xg(xp + 0, xa16, x0, x1, x2, x3);
                q4d_ld4_xg(xp + 4, xa16, x4, x5, x6, x7);
                float s = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, w3 * x3)));
                s       = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, s))));
                q4d_ld4_xg(xp + 8, xa16, x0, x1, x2, x3);
                q4d_ld4_xg(xp + 12, xa16, x4, x5, x6, x7);
                s       = q4_fma(w8, x0, q4_fma(w9, x1, q4_fma(w10, x2, q4_fma(w11, x3, s))));
                s       = q4_fma(w12, x4, q4_fma(w13, x5, q4_fma(w14, x6, q4_fma(w15, x7, s))));
                acc[t]  = q4_fma(s, sw, acc[t]);
            }
        }
    };

    if (live && lane < n16) {
        q4f_w4 w_cur  = q4d_ld16_g(row + 16 * lane);
        float  sw_cur = wsc[lane >> 3];
        for (int i = lane; i < n16; i += W) {
            const int nxt = i + W;
            q4f_w4    w_nxt{};
            float     sw_nxt = 0.0f;
            if (nxt < n16) {
                w_nxt  = q4d_ld16_g(row + 16 * nxt);
                sw_nxt = wsc[nxt >> 3];
            }
            dot16(w_cur, sw_cur, i);
            w_cur  = w_nxt;
            sw_cur = sw_nxt;
        }
    }

    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_I8G128>(a, r, t, v);
            }
        }
    } else {
        float *   red = (float *) lds;
        const int w16 = tid >> 4;
        const int l16 = tid & 15;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = q4_sum16(it, acc[t]);
            if (l16 == 0) {
                red[w16 * TC + t] = s;
            }
        }
        q4_sync(it);
        if (live && lane == 0) {
            const int base_w = rl * (2 * G32);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    float v = red[base_w * TC + t];
                    Q4_UNROLL
                    for (int k = 1; k < 2 * G32; ++k) {
                        v = v + red[(base_w + k) * TC + t];
                    }
                    q4k_mm_store<q4::T_I8G128>(a, r, t, v);
                }
            }
        }
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Compact per-slot descriptor for zero-spill HIP multi-GEMV (shared x, ldx, n_in, T across up to 4 slots).
struct q4a_dec_slot_hip {
    const uint8_t * data;
    uint64_t        row_bytes;
    float *         y;
    float *         y2;
    const float *   col_scale;
    int32_t         n_out;
    int32_t         ldy;
    int32_t         ldy2;
    int32_t         n_lo;
    uint32_t        type;
    int32_t         epi;
    float           alpha;
};

Q4_DEV void q4k_dec_slot_store_hip(const q4a_dec_slot_hip & m, int r, int t, float v) {
    if (m.epi == q4_epi_scale) {
        v = v * m.alpha;
    } else if (m.epi == q4_epi_col) {
        v = v * m.col_scale[t];
    } else if (m.epi == q4_epi_scale_silu_lo) {
        v = v * m.alpha;
        if (r < m.n_lo) {
            v = q4x_silu(v);
        } else if (m.y2 != nullptr) {
            m.y2[(int64_t) t * m.ldy2 + (r - m.n_lo)] = v;
            return;
        }
    }
    m.y[(int64_t) t * m.ldy + r] = v;
}

// Zero-spill HIP multi-GEMV for T_I8G128 (ALL_I8=true) or mixed T_I8G128+T_BF16 (ALL_I8=false): selects one compact
// descriptor into SGPRs once per workgroup (eliminates 80 B/thread stack spill in q4k_dec_mixed_v2_multi).
template <int NT, int G32, int TC, bool ALL_I8>
Q4_DEV void q4k_dec_mixed_v2_multi_hip(const q4_item & it, unsigned char * lds, const float * x, int32_t ldx,
                                       int32_t n_in, int32_t T, const q4a_dec_slot_hip s0m, const q4a_dec_slot_hip s1m,
                                       const q4a_dec_slot_hip s2m, const q4a_dec_slot_hip s3m, int s0, int s1, int s2) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_mixed_v2_multi_hip: NT is 128 or 256");
    static_assert(G32 == 1 || G32 == 4 || G32 == 8, "q4k_dec_mixed_v2_multi_hip: G32 is 1, 4 or 8");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_mixed_v2_multi_hip: TC is 1, 2, 4 or 8");
    const int        bx  = it.bx();
    int              bx0 = 0;
    q4a_dec_slot_hip m   = s0m;
    if (bx < s0) {
        bx0 = 0;
        m   = s0m;
    } else if (bx < s0 + s1) {
        bx0 = s0;
        m   = s1m;
    } else if (bx < s0 + s1 + s2) {
        bx0 = s0 + s1;
        m   = s2m;
    } else {
        bx0 = s0 + s1 + s2;
        m   = s3m;
    }

    constexpr int   W    = G32 * 32;
    constexpr int   R    = NT / W;
    const int       tid  = it.tid();
    const int       rl   = tid / W;
    const int       lane = tid - rl * W;
    const int       r    = (bx - bx0) * R + rl;
    const bool      live = m.data != nullptr && r < m.n_out;
    const bool      xa16 = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (ALL_I8 || m.type == q4::T_I8G128) {
        const int       n16 = n_in >> 4;
        const uint8_t * row = live ? (m.data + (uint64_t) r * m.row_bytes) : nullptr;
        const float *   wsc = live ? reinterpret_cast<const float *>(row + n_in) : nullptr;
        auto dot16 = [&](const q4f_w4 & uv, float sw, int i16) {
            const int   off = 16 * i16;
            const float w0  = (float) (int) (int8_t) (uv.v[0] & 0xffu);
            const float w1  = (float) (int) (int8_t) ((uv.v[0] >> 8) & 0xffu);
            const float w2  = (float) (int) (int8_t) ((uv.v[0] >> 16) & 0xffu);
            const float w3  = (float) (int) (int8_t) (uv.v[0] >> 24);
            const float w4  = (float) (int) (int8_t) (uv.v[1] & 0xffu);
            const float w5  = (float) (int) (int8_t) ((uv.v[1] >> 8) & 0xffu);
            const float w6  = (float) (int) (int8_t) ((uv.v[1] >> 16) & 0xffu);
            const float w7  = (float) (int) (int8_t) (uv.v[1] >> 24);
            const float w8  = (float) (int) (int8_t) (uv.v[2] & 0xffu);
            const float w9  = (float) (int) (int8_t) ((uv.v[2] >> 8) & 0xffu);
            const float w10 = (float) (int) (int8_t) ((uv.v[2] >> 16) & 0xffu);
            const float w11 = (float) (int) (int8_t) (uv.v[2] >> 24);
            const float w12 = (float) (int) (int8_t) (uv.v[3] & 0xffu);
            const float w13 = (float) (int) (int8_t) ((uv.v[3] >> 8) & 0xffu);
            const float w14 = (float) (int) (int8_t) ((uv.v[3] >> 16) & 0xffu);
            const float w15 = (float) (int) (int8_t) (uv.v[3] >> 24);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    const float * xp = x + (int64_t) t * ldx + off;
                    float         x0, x1, x2, x3, x4, x5, x6, x7;
                    q4d_ld4_xg(xp + 0, xa16, x0, x1, x2, x3);
                    q4d_ld4_xg(xp + 4, xa16, x4, x5, x6, x7);
                    float s = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, w3 * x3)));
                    s       = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, s))));
                    q4d_ld4_xg(xp + 8, xa16, x0, x1, x2, x3);
                    q4d_ld4_xg(xp + 12, xa16, x4, x5, x6, x7);
                    s       = q4_fma(w8, x0, q4_fma(w9, x1, q4_fma(w10, x2, q4_fma(w11, x3, s))));
                    s       = q4_fma(w12, x4, q4_fma(w13, x5, q4_fma(w14, x6, q4_fma(w15, x7, s))));
                    acc[t]  = q4_fma(s, sw, acc[t]);
                }
            }
        };
        if (live && lane < n16) {
            q4f_w4 w_cur  = q4d_ld16_g(row + 16 * lane);
            float  sw_cur = wsc[lane >> 3];
            for (int i = lane; i < n16; i += W) {
                const int nxt = i + W;
                q4f_w4    w_nxt{};
                float     sw_nxt = 0.0f;
                if (nxt < n16) {
                    w_nxt  = q4d_ld16_g(row + 16 * nxt);
                    sw_nxt = wsc[nxt >> 3];
                }
                dot16(w_cur, sw_cur, i);
                w_cur  = w_nxt;
                sw_cur = sw_nxt;
            }
        }
    } else if constexpr (!ALL_I8) {
        const int       n8   = n_in >> 3;
        const uint8_t * row  = live ? (m.data + (uint64_t) r * m.row_bytes) : nullptr;
        const bool      wa16 = live && ((uintptr_t) row & 15u) == 0u;
        if (live) {
            for (int i = lane; i < n8; i += W) {
                q4f_w4 u{};
                if (wa16) {
                    u = q4d_ld16_g(row + 16 * i);
                } else {
                    const uint16_t * wp = reinterpret_cast<const uint16_t *>(row + 16 * i);
                    u.v[0]              = (uint32_t) wp[0] | ((uint32_t) wp[1] << 16);
                    u.v[1]              = (uint32_t) wp[2] | ((uint32_t) wp[3] << 16);
                    u.v[2]              = (uint32_t) wp[4] | ((uint32_t) wp[5] << 16);
                    u.v[3]              = (uint32_t) wp[6] | ((uint32_t) wp[7] << 16);
                }
                const float w0 = q4_as_f32((u.v[0] & 0xffffu) << 16);
                const float w1 = q4_as_f32(u.v[0] & 0xffff0000u);
                const float w2 = q4_as_f32((u.v[1] & 0xffffu) << 16);
                const float w3 = q4_as_f32(u.v[1] & 0xffff0000u);
                const float w4 = q4_as_f32((u.v[2] & 0xffffu) << 16);
                const float w5 = q4_as_f32(u.v[2] & 0xffff0000u);
                const float w6 = q4_as_f32((u.v[3] & 0xffffu) << 16);
                const float w7 = q4_as_f32(u.v[3] & 0xffff0000u);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < T) {
                        const float * xp = x + (int64_t) t * ldx + 8 * i;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4d_ld4_xg(xp + 0, xa16, x0, x1, x2, x3);
                        q4d_ld4_xg(xp + 4, xa16, x4, x5, x6, x7);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                        acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                    }
                }
            }
        }
    }

    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < T)) {
                q4k_dec_slot_store_hip(m, r, t, v);
            }
        }
    } else {
        float *   red = (float *) lds;
        const int w16 = tid >> 4;
        const int l16 = tid & 15;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = q4_sum16(it, acc[t]);
            if (l16 == 0) {
                red[w16 * TC + t] = s;
            }
        }
        q4_sync(it);
        if (live && lane == 0) {
            const int base_w = rl * (2 * G32);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    float v = red[base_w * TC + t];
                    Q4_UNROLL
                    for (int k = 1; k < 2 * G32; ++k) {
                        v = v + red[(base_w + k) * TC + t];
                    }
                    q4k_dec_slot_store_hip(m, r, t, v);
                }
            }
        }
    }
}

// HIP wave-per-row (G32=1, 8 rows/WG, zero LDS, zero barriers) Q8_0 decode GEMV for tall vocab / head projections.
template <int TC>
Q4_DEV void q4k_dec_q8_0_w1_hip(const q4_item & it, const q4a_mm & a, int bx0 = 0) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q8_0_w1_hip: TC is 1, 2, 4 or 8");
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = (it.bx() - bx0) * 8 + w32;
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row    = base + (uint64_t) r * a.w.row_bytes;
        const int       nb     = a.w.n_in / 32;
        const int       b_in_w = lane >> 1;  // 0..15
        const int       half   = lane & 1;   // 0..1 (16 int8 values)
        for (int bi = b_in_w; bi < nb; bi += 16) {
            const uint8_t * b = row + (uint64_t) bi * 34u;
            uint16_t        dh;
            __builtin_memcpy(&dh, b, 2);
            const float d = q4_f16_to_f32(dh);
            uint32_t    qw[4];
            __builtin_memcpy(qw, b + 2 + half * 16, 16);
            const int xoff = bi * 32 + half * 16;
            float     s[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                s[t] = 0.0f;
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = qw[k];
                const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                const float    w3 = (float) (int) (int8_t) (q >> 24);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        float x0, x1, x2, x3;
                        q4d_ld4_xg(a.x + (int64_t) t * a.ldx + xoff + 4 * k, xa16, x0, x1, x2, x3);
                        s[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, s[t]))));
                    }
                }
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    acc[t] = q4_fma(d, s[t], acc[t]);
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && (TC == 1 || t < a.T)) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
        }
    }
}

template <int TC>
Q4_DEV void q4k_dec_q8_0_w1_hip_multi(const q4_item & it, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0,
                                      int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q8_0_w1_hip<TC>(it, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q8_0_w1_hip<TC>(it, b, s0);
    } else {
        q4k_dec_q8_0_w1_hip<TC>(it, c, s0 + s1);
    }
}

// LDS-tiled multi-row Q8_0 batched GEMV for TC=1..8 on HIP (RDNA3/3.5/4 wave32 and CDNA2+ wave64):
// cooperatively stages 16-block (512-float) tiles of x[0..T-1] into bank-conflict-free float4 LDS slots
// [(t*4 + k)*32 + ((h + k*8) & 31)] once per workgroup, then loops ri -> k -> t so each int8 weight is
// unpacked and converted to FP32 ONCE across all TC tokens (8x less VALU at TC=8, ~70 VGPRs vs 152, zero
// LDS bank conflicts vs 16-way conflicts), while remaining 100% bit-identical in FP32 FMA order to q4k_dec_q8_0_w1_hip.
template <int TC, int RPW>
Q4_DEV void q4k_dec_q8_0_w1_hip_tiled(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0 = 0) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q8_0_w1_hip_tiled: TC is 1, 2, 4 or 8");
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "q4k_dec_q8_0_w1_hip_tiled: RPW is 1, 2 or 4");
    const int       tid    = it.tid();
    const int       w32    = tid >> 5;
    const int       lane   = tid & 31;
    const int       r0     = ((it.bx() - bx0) * 8 + w32) * RPW;
    const uint8_t * base   = q4d_expert(a.w, 0);
    const bool      xa16   = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int       nb     = a.w.n_in / 32;
    const int       b_in_w = lane >> 1;  // 0..15
    const int       half   = lane & 1;   // 0..1
    float4 * const  sx4    = reinterpret_cast<float4 *>(lds);  // [TC * 4 * 32] = TC * 512 floats

    bool  live[RPW];
    float acc[RPW][TC];
    Q4_UNROLL
    for (int ri = 0; ri < RPW; ++ri) {
        live[ri] = (base != nullptr && (r0 + ri) < a.w.n_out);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[ri][t] = 0.0f;
        }
    }

    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int nb_t = (b0 + 16 <= nb) ? 16 : (nb - b0);
        const int n4   = nb_t * 8;  // float4s per token in this tile
        const int tot  = a.T * n4;
        for (int idx = tid; idx < tot; idx += 256) {
            const int t  = idx / n4;
            const int c4 = idx - t * n4;
            const int h  = c4 >> 2;  // 0..31 (half-block index = 2*b_in_w + half)
            const int k  = c4 & 3;   // 0..3  (float4 index inside half-block)
            float     x0, x1, x2, x3;
            q4d_ld4_xg(a.x + (int64_t) t * a.ldx + (int64_t) (b0 * 32 + (c4 << 2)), xa16, x0, x1, x2, x3);
            sx4[(size_t) (t * 4 + k) * 32u + (size_t) ((h + (k << 3)) & 31)] = float4{x0, x1, x2, x3};
        }
        q4_sync(it);

        const int bi = b0 + b_in_w;
        if (bi < nb) {
            const int sw0 = (lane + 0) & 31;
            const int sw1 = (lane + 8) & 31;
            const int sw2 = (lane + 16) & 31;
            const int sw3 = (lane + 24) & 31;
            if constexpr (TC <= 2) {
                // At TC=1..2 VGPR count is <= 50: prefetch all RPW rows in parallel for maximum MLP.
                float    dr[RPW];
                uint32_t qw[RPW][4];
                Q4_UNROLL
                for (int ri = 0; ri < RPW; ++ri) {
                    if (live[ri]) {
                        const uint8_t * b = base + (uint64_t) (r0 + ri) * a.w.row_bytes + (uint64_t) bi * 34u;
                        uint16_t        dh;
                        __builtin_memcpy(&dh, b, 2);
                        dr[ri] = q4_f16_to_f32(dh);
                        __builtin_memcpy(qw[ri], b + 2 + half * 16, 16);
                    } else {
                        dr[ri]    = 0.0f;
                        qw[ri][0] = qw[ri][1] = qw[ri][2] = qw[ri][3] = 0u;
                    }
                }
                Q4_UNROLL
                for (int ri = 0; ri < RPW; ++ri) {
                    if (!live[ri]) continue;
                    float st[TC];
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) st[t] = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q  = qw[ri][k];
                        const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                        const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                        const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                        const float    w3 = (float) (int) (int8_t) (q >> 24);
                        const int      sw = (k == 0) ? sw0 : ((k == 1) ? sw1 : ((k == 2) ? sw2 : sw3));
                        Q4_UNROLL
                        for (int t = 0; t < TC; ++t) {
                            if (TC == 1 || t < a.T) {
                                const float4 xv = sx4[(size_t) (t * 4 + k) * 32u + (size_t) sw];
                                st[t] = q4_fma(w0, xv.x, q4_fma(w1, xv.y, q4_fma(w2, xv.z, q4_fma(w3, xv.w, st[t]))));
                            }
                        }
                    }
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            acc[ri][t] = q4_fma(dr[ri], st[t], acc[ri][t]);
                        }
                    }
                }
            } else {
                Q4_UNROLL
                for (int ri = 0; ri < RPW; ++ri) {
                    if (!live[ri]) continue;
                    const uint8_t * b = base + (uint64_t) (r0 + ri) * a.w.row_bytes + (uint64_t) bi * 34u;
                    uint16_t        dh;
                    __builtin_memcpy(&dh, b, 2);
                    const float dr = q4_f16_to_f32(dh);
                    uint32_t    qw[4];
                    __builtin_memcpy(qw, b + 2 + half * 16, 16);

                    float st[TC];
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        st[t] = 0.0f;
                    }
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t q  = qw[k];
                        const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                        const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                        const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                        const float    w3 = (float) (int) (int8_t) (q >> 24);
                        const int      sw = (k == 0) ? sw0 : ((k == 1) ? sw1 : ((k == 2) ? sw2 : sw3));
                        Q4_UNROLL
                        for (int t = 0; t < TC; ++t) {
                            if (t < a.T) {
                                const float4 xv = sx4[(size_t) (t * 4 + k) * 32u + (size_t) sw];
                                st[t] = q4_fma(w0, xv.x, q4_fma(w1, xv.y, q4_fma(w2, xv.z, q4_fma(w3, xv.w, st[t]))));
                            }
                        }
                    }
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (t < a.T) {
                            acc[ri][t] = q4_fma(dr, st[t], acc[ri][t]);
                        }
                    }
                }
            }
        }
        if (b0 + 16 < nb) {
            q4_sync(it);
        }
    }

    Q4_UNROLL
    for (int ri = 0; ri < RPW; ++ri) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[ri][t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live[ri] && lane == 0 && (TC == 1 || t < a.T)) {
                q4k_mm_store<q4::T_Q8_0>(a, r0 + ri, t, v);
            }
        }
    }
}

template <int TC, int RPW>
Q4_DEV void q4k_dec_q8_0_w1_hip_tiled_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                            const q4a_mm & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_dec_q8_0_w1_hip_tiled<TC, RPW>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_dec_q8_0_w1_hip_tiled<TC, RPW>(it, lds, b, s0);
    } else {
        q4k_dec_q8_0_w1_hip_tiled<TC, RPW>(it, lds, c, s0 + s1);
    }
}

// HIP 8-lane-per-row (32 rows/WG, zero LDS, zero barriers) Q8_0 decode GEMV for small n_in (128..480).
template <int TC>
Q4_DEV void q4k_dec_q8_0_smallk_hip(const q4_item & it, const q4a_mm & a) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q8_0_smallk_hip: TC is 1, 2, 4 or 8");
    const int       tid  = it.tid();
    const int       g8   = tid >> 3;
    const int       l8   = tid & 7;
    const int       r    = it.bx() * 32 + g8;
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) acc[t] = 0.0f;
    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const int       nb   = a.w.n_in / 32;
        const int       b0   = l8 >> 1;  // 0..3
        const int       half = l8 & 1;   // 0..1 (16 int8 values)
        for (int bi = b0; bi < nb; bi += 4) {
            const uint8_t * b = row + (uint64_t) bi * 34u;
            uint16_t        dh;
            __builtin_memcpy(&dh, b, 2);
            const float d = q4_f16_to_f32(dh);
            uint32_t    qw[4];
            __builtin_memcpy(qw, b + 2 + half * 16, 16);
            const int xoff = bi * 32 + half * 16;
            float     s[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) s[t] = 0.0f;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = qw[k];
                const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                const float    w3 = (float) (int) (int8_t) (q >> 24);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        float x0, x1, x2, x3;
                        q4d_ld4_xg(a.x + (int64_t) t * a.ldx + xoff + 4 * k, xa16, x0, x1, x2, x3);
                        s[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, s[t]))));
                    }
                }
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) acc[t] = q4_fma(d, s[t], acc[t]);
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float v = acc[t];
        v = v + q4_shfl_xor(it, v, 4);
        v = v + q4_shfl_xor(it, v, 2);
        v = v + q4_shfl_xor(it, v, 1);
        if (live && l8 == 0 && (TC == 1 || t < a.T)) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
        }
    }
}


template <int TC>
Q4_DEV void q4k_dec_q4_0_w1_hip(const q4_item & it, const q4a_mm & a) {
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_q4_0_w1_hip: TC is 1, 2, 4 or 8");
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx() * 8 + w32;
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
        const int       nb  = a.w.n_in / 32;
        for (int bi = lane; bi < nb; bi += 32) {
            const uint8_t * b = row + (uint64_t) bi * 18u;
            uint16_t        dh;
            __builtin_memcpy(&dh, b, 2);
            const float d = q4_f16_to_f32(dh);
            uint32_t    qw[4];
            __builtin_memcpy(qw, b + 2, 16);
            const int xoff = bi * 32;
            float     s[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                s[t] = 0.0f;
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = qw[k];
                const float    l0 = (float) ((int) (q & 0xfu) - 8);
                const float    l1 = (float) ((int) ((q >> 8) & 0xfu) - 8);
                const float    l2 = (float) ((int) ((q >> 16) & 0xfu) - 8);
                const float    l3 = (float) ((int) ((q >> 24) & 0xfu) - 8);
                const float    h0 = (float) ((int) ((q >> 4) & 0xfu) - 8);
                const float    h1 = (float) ((int) ((q >> 12) & 0xfu) - 8);
                const float    h2 = (float) ((int) ((q >> 20) & 0xfu) - 8);
                const float    h3 = (float) ((int) ((q >> 28) & 0xfu) - 8);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < a.T) {
                        const float * xp = a.x + (int64_t) t * a.ldx + xoff + 4 * k;
                        float         x0, x1, x2, x3, y0, y1, y2, y3;
                        q4d_ld4_xg(xp, xa16, x0, x1, x2, x3);
                        q4d_ld4_xg(xp + 16, xa16, y0, y1, y2, y3);
                        s[t] = q4_fma(l0, x0, q4_fma(l1, x1, q4_fma(l2, x2, q4_fma(l3, x3, s[t]))));
                        s[t] = q4_fma(h0, y0, q4_fma(h1, y1, q4_fma(h2, y2, q4_fma(h3, y3, s[t]))));
                    }
                }
            }
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    acc[t] = q4_fma(d, s[t], acc[t]);
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && (TC == 1 || t < a.T)) {
            q4k_mm_store<q4::T_Q4_0>(a, r, t, v);
        }
    }
}
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <bool XA16>
Q4_DEV void q4d_ld4_xc(const float * p, float & x0, float & x1, float & x2, float & x3) {
    if constexpr (XA16) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        x0             = v.x;
        x1             = v.y;
        x2             = v.z;
        x3             = v.w;
    } else {
        x0 = p[0];
        x1 = p[1];
        x2 = p[2];
        x3 = p[3];
    }
}

Q4_DEV float q4d_ld_cg_f32(const float * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

// 0-ULP bit-exact SMEM-staged KS=8 split-K FP32-x T_I8G128 multi-projection decode GEMV for K == 8192 (TC in {2, 4}):
// NT = 128 (4 warps x 2 rows = 8 rows/CTA, grid = (rt_g, 8, 1) -> 264 CTAs on hc_down+inj) stages 512-float chunks
// in 8 KB SMEM (half the SMEM, 2x the CTAs, balanced across all SMs, 4x less L2 x traffic), pairing half-0
// [ks_i*512..+512) with half-1 [4096+ks_i*512..+512) for bit-exact q4_sum16 + 16-way reduction order.
template <int TC>
Q4_DEV void q4k_dec_i8g128_f32x_smem_sk_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a,
                                              const q4a_mm & b, const q4a_mm & c, const q4a_mm & d, int s0, int s1,
                                              int s2, float * sk_part, uint32_t * sk_done) {
    static_assert(TC == 2 || TC == 4, "q4k_dec_i8g128_f32x_smem_sk_multi: TC must be 2 or 4");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int       rt    = it.bx();
    const int       ks_i  = it.by();  // 0..7
    const uint8_t * base  = nullptr;
    uint64_t        rb    = 0u;
    int             n_in = 0, n_out = 0, ldx = 0, ldy = 0, ldy2 = 0, n_lo = 0, T = 0, rt0 = 0;
    const float *   x     = nullptr;
    float *         y     = nullptr;
    float *         y2    = nullptr;
    decltype(a.epi) epi   = q4_epi_none;
    float           alpha = 1.0f;
    const float *   c_sc  = nullptr;
    const int32_t * cols  = nullptr;
    auto pick = [&](const q4a_mm & m, int off) {
        base  = q4d_expert(m.w, 0);
        rb    = m.w.row_bytes;
        n_in  = m.w.n_in;
        n_out = m.w.n_out;
        x     = m.x;
        ldx   = m.ldx;
        y     = m.y;
        ldy   = m.ldy;
        y2    = m.y2;
        ldy2  = m.ldy2;
        n_lo  = m.n_lo;
        T     = m.T;
        epi   = m.epi;
        alpha = m.alpha;
        c_sc  = m.col_scale;
        cols  = m.cols;
        rt0   = off;
    };
    if (rt < s0) {
        pick(a, 0);
    } else if (rt < s0 + s1) {
        pick(b, s0);
    } else if (rt < s0 + s1 + s2) {
        pick(c, s0 + s1);
    } else {
        pick(d, s0 + s1 + s2);
    }

    const int  tid   = it.tid();       // 0..127
    const int  sg    = tid >> 5;       // 0..3 (4 warps of 32 lanes)
    const int  l32   = tid & 31;       // 0..31
    const int  w16   = l32 >> 4;       // 0..1
    const int  l16   = l32 & 15;       // 0..15
    const int  r_blk = (rt - rt0) * 8;
    const int  r0    = r_blk + sg * 2;
    const bool live0 = (base != nullptr) && (r0 < n_out);
    const bool live1 = (base != nullptr) && (r0 + 1 < n_out);
    const bool xa16  = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);

    float * const    sm_x    = reinterpret_cast<float *>(lds);                 // TC * 512 floats (8 KB for TC=4)
    uint32_t * const sm_flag = reinterpret_cast<uint32_t *>(sm_x + TC * 512);

    float acc0[TC], acc1[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    const uint8_t * row0 = live0 ? (base + (uint64_t) r0 * rb) : nullptr;
    const float *   wsc0 = live0 ? reinterpret_cast<const float *>(row0 + n_in) : nullptr;
    const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
    const float *   wsc1 = live1 ? reinterpret_cast<const float *>(row1 + n_in) : wsc0;

    // Issue pass-0 weight loads up front so DRAM latency overlaps SMEM x staging!
    const int i16_0 = ks_i * 32 + l32;
    q4f_w4    w0_0{}, w1_0{};
    float     s0_0 = 0.0f, s1_0 = 0.0f;
    if (live0) {
        w0_0 = q4d_ld16_stream(row0 + 16 * i16_0);
        s0_0 = wsc0[i16_0 >> 3];
        if (live1) {
            w1_0 = q4d_ld16_stream(row1 + 16 * i16_0);
            s1_0 = wsc1[i16_0 >> 3];
        }
    }

    auto dot_smem = [&](const q4f_w4 & u0, float sw0, const q4f_w4 & u1, float sw1) {
        if (!live0) {
            return;
        }
        const int so = 16 * l32;
        float     s0v[TC], s1v[TC];
        Q4_UNROLL for (int q = 0; q < 4; ++q) {
            const uint32_t p0 = u0.v[q];
            const float    a0 = (float) (int) (int8_t) (p0 & 0xffu);
            const float    a1 = (float) (int) (int8_t) ((p0 >> 8) & 0xffu);
            const float    a2 = (float) (int) (int8_t) ((p0 >> 16) & 0xffu);
            const float    a3 = (float) (int) (int8_t) (p0 >> 24);
            const uint32_t p1 = u1.v[q];
            const float    b0 = (float) (int) (int8_t) (p1 & 0xffu);
            const float    b1 = (float) (int) (int8_t) ((p1 >> 8) & 0xffu);
            const float    b2 = (float) (int) (int8_t) ((p1 >> 16) & 0xffu);
            const float    b3 = (float) (int) (int8_t) (p1 >> 24);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    const float4 vx = *reinterpret_cast<const float4 *>(sm_x + t * 512 + so + q * 4);
                    if (q == 0) {
                        s0v[t] = q4_fma(a0, vx.x, q4_fma(a1, vx.y, q4_fma(a2, vx.z, a3 * vx.w)));
                        s1v[t] = q4_fma(b0, vx.x, q4_fma(b1, vx.y, q4_fma(b2, vx.z, b3 * vx.w)));
                    } else {
                        s0v[t] = q4_fma(a0, vx.x, q4_fma(a1, vx.y, q4_fma(a2, vx.z, q4_fma(a3, vx.w, s0v[t]))));
                        s1v[t] = q4_fma(b0, vx.x, q4_fma(b1, vx.y, q4_fma(b2, vx.z, q4_fma(b3, vx.w, s1v[t]))));
                    }
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t < T) {
                acc0[t] = q4_fma(s0v[t], sw0, acc0[t]);
                acc1[t] = q4_fma(s1v[t], sw1, acc1[t]);
            }
        }
    };

    auto stage_x = [&](int k_off) {
        if (xa16) {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    *reinterpret_cast<float4 *>(sm_x + t * 512 + tid * 4) =
                        *reinterpret_cast<const float4 *>(x + (int64_t) t * ldx + k_off + tid * 4);
                }
            }
        } else {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    const float * xp = x + (int64_t) t * ldx + k_off + tid * 4;
                    *reinterpret_cast<float4 *>(sm_x + t * 512 + tid * 4) = make_float4(xp[0], xp[1], xp[2], xp[3]);
                }
            }
        }
    };

    // Pass 0: stage x[0..T-1][ks_i*512 .. +512) into 8 KB SMEM (128 threads x 4 floats = 512 floats/token)
    stage_x(ks_i * 512);
    q4_sync(it);

    // Prefetch pass-1 weights while computing pass-0 dots against SMEM!
    const int i16_1 = 256 + ks_i * 32 + l32;
    q4f_w4    w0_1{}, w1_1{};
    float     s0_1 = 0.0f, s1_1 = 0.0f;
    if (live0) {
        w0_1 = q4d_ld16_stream(row0 + 16 * i16_1);
        s0_1 = wsc0[i16_1 >> 3];
        if (live1) {
            w1_1 = q4d_ld16_stream(row1 + 16 * i16_1);
            s1_1 = wsc1[i16_1 >> 3];
        }
    }
    dot_smem(w0_0, s0_0, w1_0, s1_0);
    q4_sync(it);

    // Pass 1: stage x[0..T-1][4096 + ks_i*512 .. +512) into SMEM
    stage_x(4096 + ks_i * 512);
    q4_sync(it);
    dot_smem(w0_1, s0_1, w1_1, s1_1);

    // Exact 16-lane partial sums written to sk_part[(rt*8 + r_loc) * 16 * TC + (ks_i*2 + w16) * TC + t]
    const int64_t p_row0 = (int64_t) (rt * 8 + sg * 2) * (16 * TC);
    const int64_t p_row1 = p_row0 + (16 * TC);
    const int     p_k    = (ks_i * 2 + w16) * TC;
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        const float s0v = q4_sum16(it, acc0[t]);
        const float s1v = q4_sum16(it, acc1[t]);
        if (l16 == 0) {
            sk_part[p_row0 + p_k + t] = s0v;
            sk_part[p_row1 + p_k + t] = s1v;
        }
    }
    __threadfence();
    q4_sync(it);
    if (tid == 0) {
        const uint32_t done = atomicAdd(sk_done + rt, 1u) + 1u;
        const uint32_t last = (done == 8u) ? 1u : 0u;
        if (last != 0u) {
            sk_done[rt] = 0u;
        }
        sm_flag[0] = last;
    }
    q4_sync(it);
    if (sm_flag[0] == 0u || tid >= 8 * TC) {
        return;
    }

    const int r_loc = tid / TC;
    const int t     = tid - r_loc * TC;
    const int r     = r_blk + r_loc;
    if (base == nullptr || r >= n_out || t >= T) {
        return;
    }
    const float * const rp = sk_part + (int64_t) (rt * 8 + r_loc) * (16 * TC) + t;
    float               v  = q4d_ld_cg_f32(rp);
    Q4_UNROLL for (int k = 1; k < 16; ++k) {
        v = v + q4d_ld_cg_f32(rp + k * TC);
    }
    const int ct = cols != nullptr ? cols[t] : t;
    if (epi == q4_epi_scale) {
        v = v * alpha;
    } else if (epi == q4_epi_col) {
        v = v * c_sc[t];
    } else if (epi == q4_epi_scale_silu_lo) {
        v = v * alpha;
        if (r < n_lo) {
            v = q4x_silu(v);
        } else if (y2 != nullptr) {
            y2[(int64_t) ct * ldy2 + (r - n_lo)] = v;
            return;
        }
    }
    y[(int64_t) ct * ldy + r] = v;
#else
    (void) it; (void) lds; (void) a; (void) b; (void) c; (void) d; (void) s0; (void) s1; (void) s2;
    (void) sk_part; (void) sk_done;
#endif
}

// Split-mode mixed BF16 + I8G128 multi-projection decode GEMV (G32 == 1, TC >= 2):
// T_I8G128 projections run 2 rows/warp (halving L2 FP32 x reads), while T_BF16 runs 1 row/warp (fast critical path).
// 0-ULP bit-exact to q4k_dec_mixed_v2_multi.
template <int NT, int TC>
Q4_DEV void q4k_dec_mixed_v2_split_mr2_multi(const q4_item & it, unsigned char * /*lds*/, const q4a_mm & a,
                                             const q4a_mm & b, const q4a_mm & c, const q4a_mm & d, int s0, int s1,
                                             int s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int       bx    = it.bx();
    const uint8_t * base  = nullptr;
    uint64_t        rb    = 0u;
    int             n_in = 0, n_out = 0, ldx = 0, ldy = 0, ldy2 = 0, n_lo = 0, T = 0, bx0 = 0;
    uint32_t        wtype = 0u;
    const float *   x     = nullptr;
    float *         y     = nullptr;
    float *         y2    = nullptr;
    decltype(a.epi) epi   = q4_epi_none;
    float           alpha = 1.0f;
    const float *   c_sc  = nullptr;
    const int32_t * cols  = nullptr;
    auto pick = [&](const q4a_mm & m, int off) {
        base  = q4d_expert(m.w, 0);
        rb    = m.w.row_bytes;
        n_in  = m.w.n_in;
        n_out = m.w.n_out;
        wtype = m.w.type;
        x     = m.x;
        ldx   = m.ldx;
        y     = m.y;
        ldy   = m.ldy;
        y2    = m.y2;
        ldy2  = m.ldy2;
        n_lo  = m.n_lo;
        T     = m.T;
        epi   = m.epi;
        alpha = m.alpha;
        c_sc  = m.col_scale;
        cols  = m.cols;
        bx0   = off;
    };
    if (bx < s0) {
        pick(a, 0);
    } else if (bx < s0 + s1) {
        pick(b, s0);
    } else if (bx < s0 + s1 + s2) {
        pick(c, s0 + s1);
    } else {
        pick(d, s0 + s1 + s2);
    }

    constexpr int R    = NT / 32;
    const int     tid  = it.tid();
    const int     rl   = tid >> 5;
    const int     lane = tid & 31;
    const bool    xa16 = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);

    auto store_v = [&](int r, int t, float v) {
        const int ct = cols != nullptr ? cols[t] : t;
        if (epi == q4_epi_scale) {
            v = v * alpha;
        } else if (epi == q4_epi_col) {
            v = v * c_sc[t];
        } else if (epi == q4_epi_scale_silu_lo) {
            v = v * alpha;
            if (r < n_lo) {
                v = q4x_silu(v);
            } else if (y2 != nullptr) {
                y2[(int64_t) ct * ldy2 + (r - n_lo)] = v;
                return;
            }
        }
        y[(int64_t) ct * ldy + r] = v;
    };

    if (wtype == q4::T_I8G128) {
        const int  r0    = ((bx - bx0) * R + rl) * 2;
        const bool live0 = (base != nullptr) && (r0 < n_out);
        const bool live1 = (base != nullptr) && (r0 + 1 < n_out);
        const int  n16   = n_in >> 4;
        float      acc0[TC], acc1[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }
        if (live0 && lane < n16) {
            const uint8_t * row0 = base + (uint64_t) r0 * rb;
            const float *   wsc0 = reinterpret_cast<const float *>(row0 + n_in);
            const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
            const float *   wsc1 = live1 ? reinterpret_cast<const float *>(row1 + n_in) : wsc0;
            for (int i = lane; i < n16; i += 32) {
                const q4f_w4 w0_cur = q4d_ld16_stream(row0 + 16 * i);
                const float  s0_cur = wsc0[i >> 3];
                const q4f_w4 w1_cur = live1 ? q4d_ld16_stream(row1 + 16 * i) : q4f_w4{};
                const float  s1_cur = live1 ? wsc1[i >> 3] : 0.0f;
                const int    off    = 16 * i;
                auto run_dot = [&](auto xa_tag) {
                    constexpr bool XA16 = decltype(xa_tag)::value;
                    float          s0v[TC], s1v[TC];
                    Q4_UNROLL for (int q = 0; q < 4; ++q) {
                        const uint32_t p0 = w0_cur.v[q];
                        const float    a0 = (float) (int) (int8_t) (p0 & 0xffu);
                        const float    a1 = (float) (int) (int8_t) ((p0 >> 8) & 0xffu);
                        const float    a2 = (float) (int) (int8_t) ((p0 >> 16) & 0xffu);
                        const float    a3 = (float) (int) (int8_t) (p0 >> 24);
                        const uint32_t p1 = w1_cur.v[q];
                        const float    b0 = (float) (int) (int8_t) (p1 & 0xffu);
                        const float    b1 = (float) (int) (int8_t) ((p1 >> 8) & 0xffu);
                        const float    b2 = (float) (int) (int8_t) ((p1 >> 16) & 0xffu);
                        const float    b3 = (float) (int) (int8_t) (p1 >> 24);
                        Q4_UNROLL for (int t = 0; t < TC; ++t) {
                            if (t < T) {
                                float x0, x1, x2, x3;
                                q4d_ld4_xc<XA16>(x + (int64_t) t * ldx + off + q * 4, x0, x1, x2, x3);
                                if (q == 0) {
                                    s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, a3 * x3)));
                                    s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, b3 * x3)));
                                } else {
                                    s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, q4_fma(a3, x3, s0v[t]))));
                                    s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, s1v[t]))));
                                }
                            }
                        }
                    }
                    Q4_UNROLL for (int t = 0; t < TC; ++t) {
                        if (t < T) {
                            acc0[t] = q4_fma(s0v[t], s0_cur, acc0[t]);
                            acc1[t] = q4_fma(s1v[t], s1_cur, acc1[t]);
                        }
                    }
                };
                if (xa16) {
                    run_dot(std::true_type{});
                } else {
                    run_dot(std::false_type{});
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            float v0 = q4_sum16(it, acc0[t]); v0 = v0 + q4_shfl_xor(it, v0, 16);
            float v1 = q4_sum16(it, acc1[t]); v1 = v1 + q4_shfl_xor(it, v1, 16);
            if (lane == 0 && t < T) {
                if (live0) store_v(r0, t, v0);
                if (live1) store_v(r0 + 1, t, v1);
            }
        }
        return;
    }

    const int  r    = (bx - bx0) * R + rl;
    const bool live = (base != nullptr) && (r < n_out);
    float      acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) acc[t] = 0.0f;
    if (live) {
        const uint8_t * row  = base + (uint64_t) r * rb;
        const int       n8   = n_in >> 3;
        if (lane < n8) {
            q4f_w4 u_cur = q4d_ld16_stream(row + 16 * lane);
            for (int i = lane; i < n8; i += 32) {
                const q4f_w4 u_nxt = (i + 32 < n8) ? q4d_ld16_stream(row + 16 * (i + 32)) : q4f_w4{};
                const float  w0    = q4_as_f32((u_cur.v[0] & 0xffffu) << 16);
                const float  w1    = q4_as_f32(u_cur.v[0] & 0xffff0000u);
                const float  w2    = q4_as_f32((u_cur.v[1] & 0xffffu) << 16);
                const float  w3    = q4_as_f32(u_cur.v[1] & 0xffff0000u);
                const float  w4    = q4_as_f32((u_cur.v[2] & 0xffffu) << 16);
                const float  w5    = q4_as_f32(u_cur.v[2] & 0xffff0000u);
                const float  w6    = q4_as_f32((u_cur.v[3] & 0xffffu) << 16);
                const float  w7    = q4_as_f32(u_cur.v[3] & 0xffff0000u);
                const int    off   = 8 * i;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        const float * xp = x + (int64_t) t * ldx + off;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4d_ld4_x(xp + 0, xa16, x0, x1, x2, x3);
                        q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                        acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                    }
                }
                u_cur = u_nxt;
            }
        }
    }
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && t < T) {
            store_v(r, t, v);
        }
    }
#else
    (void) it; (void) a; (void) b; (void) c; (void) d; (void) s0; (void) s1; (void) s2;
#endif
}
#endif

// IEEE-754 0-ULP bit-exact 4x int8 -> float conversion using magic bias 0x4B000000 (2^23):
// maps q in [-128..127] -> u = (q ^ 0x80) in [0..255] -> (2^23 + u) - (2^23 + 128) = q, avoiding slow XU I2F pipe.
Q4_DEV void q4d_i8x4_to_f32(uint32_t packed, float & w0, float & w1, float & w2, float & w3) {
    const uint32_t  u    = packed ^ 0x80808080u;
    constexpr float bias = 8388736.0f;
    w0                   = q4_as_f32(0x4B000000u | (u & 0xffu)) - bias;
    w1                   = q4_as_f32(0x4B000000u | ((u >> 8) & 0xffu)) - bias;
    w2                   = q4_as_f32(0x4B000000u | ((u >> 16) & 0xffu)) - bias;
    w3                   = q4_as_f32(0x4B000000u | (u >> 24)) - bias;
}

template <int NT, int G32, int TC>
Q4_DEV void q4k_dec_mixed_v2_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                   const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // CUDA cc >= 70: select the active descriptor once into flat scalar registers and share a single I8G128 / BF16 body
    // without dynamically indexed local arrays (eliminates local stack spills and 4x code bloat across multi-proj launches).
    const int bx = it.bx();
    const uint8_t * base = nullptr;
    uint64_t        rb   = 0u;
    int             n_in = 0, n_out = 0, ldx = 0, ldy = 0, ldy2 = 0, n_lo = 0, T = 0, bx0 = 0;
    uint32_t        wtype = 0u;
    const float *   x     = nullptr;
    float *         y     = nullptr;
    float *         y2    = nullptr;
    decltype(a.epi) epi   = q4_epi_none;
    float           alpha = 1.0f;
    const float *   c_sc  = nullptr;
    const int32_t * cols  = nullptr;
    auto pick = [&](const q4a_mm & m, int off) {
        base  = q4d_expert(m.w, 0);
        rb    = m.w.row_bytes;
        n_in  = m.w.n_in;
        n_out = m.w.n_out;
        wtype = m.w.type;
        x     = m.x;
        ldx   = m.ldx;
        y     = m.y;
        ldy   = m.ldy;
        y2    = m.y2;
        ldy2  = m.ldy2;
        n_lo  = m.n_lo;
        T     = m.T;
        epi   = m.epi;
        alpha = m.alpha;
        c_sc  = m.col_scale;
        cols  = m.cols;
        bx0   = off;
    };
    if (bx < s0) {
        pick(a, 0);
    } else if (bx < s0 + s1) {
        pick(b, s0);
    } else if (bx < s0 + s1 + s2) {
        pick(c, s0 + s1);
    } else {
        pick(d, s0 + s1 + s2);
    }

    constexpr int W    = G32 * 32;
    constexpr int R    = NT / W;
    const int     tid  = it.tid();
    const int     rl   = tid / W;
    const int     lane = tid - rl * W;
    const int     r    = (bx - bx0) * R + rl;
    const bool    live = base != nullptr && r < n_out;
    const bool    xa16 = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (wtype == q4::T_I8G128) {
        const int       n16 = n_in >> 4;
        const uint8_t * row = live ? (base + (uint64_t) r * rb) : nullptr;
        const float *   wsc = live ? reinterpret_cast<const float *>(row + n_in) : nullptr;
        auto dot16 = [&](const q4f_w4 & uv, float sw, int i16) {
            const int off = 16 * i16;
            float     w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15;
            q4d_i8x4_to_f32(uv.v[0], w0, w1, w2, w3);
            q4d_i8x4_to_f32(uv.v[1], w4, w5, w6, w7);
            q4d_i8x4_to_f32(uv.v[2], w8, w9, w10, w11);
            q4d_i8x4_to_f32(uv.v[3], w12, w13, w14, w15);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    const float * xp = x + (int64_t) t * ldx + off;
                    float         x0, x1, x2, x3, x4, x5, x6, x7;
                    q4d_ld4_xg(xp + 0, xa16, x0, x1, x2, x3);
                    q4d_ld4_xg(xp + 4, xa16, x4, x5, x6, x7);
                    float s = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, w3 * x3)));
                    s       = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, s))));
                    q4d_ld4_xg(xp + 8, xa16, x0, x1, x2, x3);
                    q4d_ld4_xg(xp + 12, xa16, x4, x5, x6, x7);
                    s       = q4_fma(w8, x0, q4_fma(w9, x1, q4_fma(w10, x2, q4_fma(w11, x3, s))));
                    s       = q4_fma(w12, x4, q4_fma(w13, x5, q4_fma(w14, x6, q4_fma(w15, x7, s))));
                    acc[t]  = q4_fma(s, sw, acc[t]);
                }
            }
        };
        if (live && lane < n16) {
            q4f_w4 w_cur  = q4d_ld16_g(row + 16 * lane);
            float  sw_cur = wsc[lane >> 3];
            for (int i = lane; i < n16; i += W) {
                const int nxt = i + W;
                q4f_w4    w_nxt{};
                float     sw_nxt = 0.0f;
                if (nxt < n16) {
                    w_nxt  = q4d_ld16_g(row + 16 * nxt);
                    sw_nxt = wsc[nxt >> 3];
                }
                dot16(w_cur, sw_cur, i);
                w_cur  = w_nxt;
                sw_cur = sw_nxt;
            }
        }
    } else if (live) {
        const uint8_t * row  = base + (uint64_t) r * rb;
        const bool      al16 = (((uintptr_t) base & 15u) == 0u) && ((rb & 15u) == 0u) && ((n_in & 7) == 0);
        auto dot8_bf16 = [&](const q4f_w4 & uv, int i8) {
            const float w0 = q4_as_f32((uv.v[0] & 0xffffu) << 16);
            const float w1 = q4_as_f32(uv.v[0] & 0xffff0000u);
            const float w2 = q4_as_f32((uv.v[1] & 0xffffu) << 16);
            const float w3 = q4_as_f32(uv.v[1] & 0xffff0000u);
            const float w4 = q4_as_f32((uv.v[2] & 0xffffu) << 16);
            const float w5 = q4_as_f32(uv.v[2] & 0xffff0000u);
            const float w6 = q4_as_f32((uv.v[3] & 0xffffu) << 16);
            const float w7 = q4_as_f32(uv.v[3] & 0xffff0000u);
            const int   off = 8 * i8;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    const float * xp = x + (int64_t) t * ldx + off;
                    float         x0, x1, x2, x3, x4, x5, x6, x7;
                    q4d_ld4_x(xp + 0, xa16, x0, x1, x2, x3);
                    q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
                    acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                    acc[t] = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, acc[t]))));
                }
            }
        };
        if (al16) {
            const int n8 = n_in >> 3;
            if (lane < n8) {
                q4f_w4 u_cur = q4d_ld16_g(row + 16 * lane);
                int    i     = lane;
                for (; i + W < n8; i += W) {
                    const q4f_w4 u_nxt = q4d_ld16_g(row + 16 * (i + W));
                    dot8_bf16(u_cur, i);
                    u_cur = u_nxt;
                }
                dot8_bf16(u_cur, i);
            }
        } else {
            const bool a4 = ((uintptr_t) row & 3u) == 0u;
            const int  n4 = n_in >> 2;
            for (int i = lane; i < n4; i += W) {
                const uint8_t * p  = row + 8 * i;
                const uint32_t  u0 = a4 ? q4q_ld32(p) : q4d_le32(p);
                const uint32_t  u1 = a4 ? q4q_ld32(p + 4) : q4d_le32(p + 4);
                const float     w0 = q4_as_f32((u0 & 0xffffu) << 16);
                const float     w1 = q4_as_f32(u0 & 0xffff0000u);
                const float     w2 = q4_as_f32((u1 & 0xffffu) << 16);
                const float     w3 = q4_as_f32(u1 & 0xffff0000u);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < T) {
                        const float * xp = x + (int64_t) t * ldx + 4 * i;
                        float         x0, x1, x2, x3;
                        q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                        acc[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, acc[t]))));
                    }
                }
            }
        }
    }

    auto store_v = [&](int t, float v) {
        const int ct = cols != nullptr ? cols[t] : t;
        if (epi == q4_epi_scale) {
            v = v * alpha;
        } else if (epi == q4_epi_col) {
            v = v * c_sc[t];
        } else if (epi == q4_epi_scale_silu_lo) {
            v = v * alpha;
            if (r < n_lo) {
                v = q4x_silu(v);
            } else if (y2 != nullptr) {
                y2[(int64_t) ct * ldy2 + (r - n_lo)] = v;
                return;
            }
        }
        y[(int64_t) ct * ldy + r] = v;
    };
    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = q4_sum16(it, acc[t]);
            v       = v + q4_shfl_xor(it, v, 16);
            if (live && lane == 0 && (TC == 1 || t < T)) {
                store_v(t, v);
            }
        }
    } else {
        float *   red = (float *) lds;
        const int w16 = tid >> 4;
        const int l16 = tid & 15;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = q4_sum16(it, acc[t]);
            if (l16 == 0) {
                red[w16 * TC + t] = s;
            }
        }
        q4_sync(it);
        if (live && lane == 0) {
            const int base_w = rl * (2 * G32);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < T) {
                    float v = red[base_w * TC + t];
                    Q4_UNROLL
                    for (int k = 1; k < 2 * G32; ++k) {
                        v = v + red[(base_w + k) * TC + t];
                    }
                    store_v(t, v);
                }
            }
        }
    }
#else
    const int bx = it.bx();
    auto run = [&](const q4a_mm & m, int bx0) {
        if (m.w.type == q4::T_I8G128) {
            q4k_dec_i8g128_f32x<NT, G32, TC>(it, lds, m, bx0);
        } else {
            q4k_dec_bf16_v2<NT, G32, TC>(it, lds, m, bx0);
        }
    };
    if (bx < s0) {
        run(a, 0);
    } else if (bx < s0 + s1) {
        run(b, s0);
    } else if (bx < s0 + s1 + s2) {
        run(c, s0 + s1);
    } else {
        run(d, s0 + s1 + s2);
    }
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// CUDA cc >= 70 0-ULP bit-exact 4-row FP32-x multi-projection decode GEMV (TC >= 2, no w_nxt to stay <= 64 regs):
// keeps the EXACT same G32 reduction tree as q4k_dec_mixed_v2_multi while cutting L2 FP32 x reads by 4x (vs MR=1) / 2x (vs MR=2).
template <int NT, int G32, int TC, bool HAS_BF16 = false>
Q4_DEV void q4k_dec_i8g128_f32x_mr4_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                          const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int       bx    = it.bx();
    const uint8_t * base  = nullptr;
    uint64_t        rb    = 0u;
    int             n_in = 0, n_out = 0, ldx = 0, ldy = 0, ldy2 = 0, n_lo = 0, T = 0, bx0 = 0;
    uint32_t        wtype = q4::T_I8G128;
    const float *   x     = nullptr;
    float *         y     = nullptr;
    float *         y2    = nullptr;
    decltype(a.epi) epi   = q4_epi_none;
    float           alpha = 1.0f;
    const float *   c_sc  = nullptr;
    const int32_t * cols  = nullptr;
    auto pick = [&](const q4a_mm & m, int off) {
        base  = q4d_expert(m.w, 0);
        rb    = m.w.row_bytes;
        n_in  = m.w.n_in;
        n_out = m.w.n_out;
        if constexpr (HAS_BF16) {
            wtype = m.w.type;
        }
        x     = m.x;
        ldx   = m.ldx;
        y     = m.y;
        ldy   = m.ldy;
        y2    = m.y2;
        ldy2  = m.ldy2;
        n_lo  = m.n_lo;
        T     = m.T;
        epi   = m.epi;
        alpha = m.alpha;
        c_sc  = m.col_scale;
        cols  = m.cols;
        bx0   = off;
    };
    if (bx < s0) {
        pick(a, 0);
    } else if (bx < s0 + s1) {
        pick(b, s0);
    } else if (bx < s0 + s1 + s2) {
        pick(c, s0 + s1);
    } else {
        pick(d, s0 + s1 + s2);
    }

    constexpr int W     = G32 * 32;
    constexpr int RG    = NT / W;
    const int     tid   = it.tid();
    const int     rl    = tid / W;
    const int     lane  = tid - rl * W;
    const int     r0    = ((bx - bx0) * RG + rl) * 4;
    const bool    live0 = (base != nullptr) && (r0 < n_out);
    const bool    live1 = (base != nullptr) && (r0 + 1 < n_out);
    const bool    live2 = (base != nullptr) && (r0 + 2 < n_out);
    const bool    live3 = (base != nullptr) && (r0 + 3 < n_out);
    const bool    xa16  = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);
    const int     n16   = n_in >> 4;

    float acc0[TC], acc1[TC], acc2[TC], acc3[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
        acc2[t] = 0.0f;
        acc3[t] = 0.0f;
    }

    if (!HAS_BF16 || wtype == q4::T_I8G128) {
        if (live0 && lane < n16) {
            const uint8_t * row0 = base + (uint64_t) r0 * rb;
            const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
            const uint8_t * row2 = live2 ? (base + (uint64_t) (r0 + 2) * rb) : row0;
            const uint8_t * row3 = live3 ? (base + (uint64_t) (r0 + 3) * rb) : row0;
            const float *   wsc0 = reinterpret_cast<const float *>(row0 + n_in);
            const float *   wsc1 = reinterpret_cast<const float *>(row1 + n_in);
            const float *   wsc2 = reinterpret_cast<const float *>(row2 + n_in);
            const float *   wsc3 = reinterpret_cast<const float *>(row3 + n_in);
            for (int i = lane; i < n16; i += W) {
                const q4f_w4 u0  = q4d_ld16_stream(row0 + 16 * i);
                const q4f_w4 u1  = live1 ? q4d_ld16_stream(row1 + 16 * i) : q4f_w4{};
                const q4f_w4 u2  = live2 ? q4d_ld16_stream(row2 + 16 * i) : q4f_w4{};
                const q4f_w4 u3  = live3 ? q4d_ld16_stream(row3 + 16 * i) : q4f_w4{};
                const int    g   = i >> 3;
                const float  sw0 = wsc0[g];
                const float  sw1 = live1 ? wsc1[g] : 0.0f;
                const float  sw2 = live2 ? wsc2[g] : 0.0f;
                const float  sw3 = live3 ? wsc3[g] : 0.0f;
                const int    off = 16 * i;
                auto run_dot4 = [&](auto xa_tag) {
                    constexpr bool XA16 = decltype(xa_tag)::value;
                    float          s0v[TC], s1v[TC], s2v[TC], s3v[TC];
                    Q4_UNROLL for (int q = 0; q < 4; ++q) {
                        const uint32_t p0 = u0.v[q];
                        const float    a0 = (float) (int) (int8_t) (p0 & 0xffu);
                        const float    a1 = (float) (int) (int8_t) ((p0 >> 8) & 0xffu);
                        const float    a2 = (float) (int) (int8_t) ((p0 >> 16) & 0xffu);
                        const float    a3 = (float) (int) (int8_t) (p0 >> 24);
                        const uint32_t p1 = u1.v[q];
                        const float    b0 = (float) (int) (int8_t) (p1 & 0xffu);
                        const float    b1 = (float) (int) (int8_t) ((p1 >> 8) & 0xffu);
                        const float    b2 = (float) (int) (int8_t) ((p1 >> 16) & 0xffu);
                        const float    b3 = (float) (int) (int8_t) (p1 >> 24);
                        const uint32_t p2 = u2.v[q];
                        const float    c0 = (float) (int) (int8_t) (p2 & 0xffu);
                        const float    c1 = (float) (int) (int8_t) ((p2 >> 8) & 0xffu);
                        const float    c2 = (float) (int) (int8_t) ((p2 >> 16) & 0xffu);
                        const float    c3 = (float) (int) (int8_t) (p2 >> 24);
                        const uint32_t p3 = u3.v[q];
                        const float    d0 = (float) (int) (int8_t) (p3 & 0xffu);
                        const float    d1 = (float) (int) (int8_t) ((p3 >> 8) & 0xffu);
                        const float    d2 = (float) (int) (int8_t) ((p3 >> 16) & 0xffu);
                        const float    d3 = (float) (int) (int8_t) (p3 >> 24);
                        Q4_UNROLL for (int t = 0; t < TC; ++t) {
                            if (t < T) {
                                float x0, x1, x2, x3;
                                q4d_ld4_xc<XA16>(x + (int64_t) t * ldx + off + q * 4, x0, x1, x2, x3);
                                if (q == 0) {
                                    s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, a3 * x3)));
                                    s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, b3 * x3)));
                                    s2v[t] = q4_fma(c0, x0, q4_fma(c1, x1, q4_fma(c2, x2, c3 * x3)));
                                    s3v[t] = q4_fma(d0, x0, q4_fma(d1, x1, q4_fma(d2, x2, d3 * x3)));
                                } else {
                                    s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, q4_fma(a3, x3, s0v[t]))));
                                    s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, s1v[t]))));
                                    s2v[t] = q4_fma(c0, x0, q4_fma(c1, x1, q4_fma(c2, x2, q4_fma(c3, x3, s2v[t]))));
                                    s3v[t] = q4_fma(d0, x0, q4_fma(d1, x1, q4_fma(d2, x2, q4_fma(d3, x3, s3v[t]))));
                                }
                            }
                        }
                    }
                    Q4_UNROLL for (int t = 0; t < TC; ++t) {
                        if (t < T) {
                            acc0[t] = q4_fma(s0v[t], sw0, acc0[t]);
                            acc1[t] = q4_fma(s1v[t], sw1, acc1[t]);
                            acc2[t] = q4_fma(s2v[t], sw2, acc2[t]);
                            acc3[t] = q4_fma(s3v[t], sw3, acc3[t]);
                        }
                    }
                };
                if (xa16) {
                    run_dot4(std::true_type{});
                } else {
                    run_dot4(std::false_type{});
                }
            }
        }
    } else if constexpr (HAS_BF16) {
        if (live0) {
            const uint8_t * row0 = base + (uint64_t) r0 * rb;
            const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
            const uint8_t * row2 = live2 ? (base + (uint64_t) (r0 + 2) * rb) : row0;
            const uint8_t * row3 = live3 ? (base + (uint64_t) (r0 + 3) * rb) : row0;
            const int       n8   = n_in >> 3;
            auto bf8_acc = [](const q4f_w4 & u, float x0, float x1, float x2, float x3, float x4, float x5, float x6,
                              float x7, float acc) -> float {
                acc = q4_fma(q4_as_f32((u.v[0] & 0xffffu) << 16), x0,
                             q4_fma(q4_as_f32(u.v[0] & 0xffff0000u), x1,
                                    q4_fma(q4_as_f32((u.v[1] & 0xffffu) << 16), x2,
                                           q4_fma(q4_as_f32(u.v[1] & 0xffff0000u), x3, acc))));
                return q4_fma(q4_as_f32((u.v[2] & 0xffffu) << 16), x4,
                              q4_fma(q4_as_f32(u.v[2] & 0xffff0000u), x5,
                                     q4_fma(q4_as_f32((u.v[3] & 0xffffu) << 16), x6,
                                            q4_fma(q4_as_f32(u.v[3] & 0xffff0000u), x7, acc))));
            };
            for (int i = lane; i < n8; i += W) {
                const q4f_w4 u0  = q4d_ld16_stream(row0 + 16 * i);
                const q4f_w4 u1  = live1 ? q4d_ld16_stream(row1 + 16 * i) : q4f_w4{};
                const q4f_w4 u2  = live2 ? q4d_ld16_stream(row2 + 16 * i) : q4f_w4{};
                const q4f_w4 u3  = live3 ? q4d_ld16_stream(row3 + 16 * i) : q4f_w4{};
                const int    off = 8 * i;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        const float * xp = x + (int64_t) t * ldx + off;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4d_ld4_x(xp + 0, xa16, x0, x1, x2, x3);
                        q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
                        acc0[t] = bf8_acc(u0, x0, x1, x2, x3, x4, x5, x6, x7, acc0[t]);
                        acc1[t] = bf8_acc(u1, x0, x1, x2, x3, x4, x5, x6, x7, acc1[t]);
                        acc2[t] = bf8_acc(u2, x0, x1, x2, x3, x4, x5, x6, x7, acc2[t]);
                        acc3[t] = bf8_acc(u3, x0, x1, x2, x3, x4, x5, x6, x7, acc3[t]);
                    }
                }
            }
        }
    }

    auto store_v = [&](int r, int t, float v) {
        const int ct = cols != nullptr ? cols[t] : t;
        if (epi == q4_epi_scale) {
            v = v * alpha;
        } else if (epi == q4_epi_col) {
            v = v * c_sc[t];
        } else if (epi == q4_epi_scale_silu_lo) {
            v = v * alpha;
            if (r < n_lo) {
                v = q4x_silu(v);
            } else if (y2 != nullptr) {
                y2[(int64_t) ct * ldy2 + (r - n_lo)] = v;
                return;
            }
        }
        y[(int64_t) ct * ldy + r] = v;
    };

    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v0 = q4_sum16(it, acc0[t]);
            v0       = v0 + q4_shfl_xor(it, v0, 16);
            float v1 = q4_sum16(it, acc1[t]);
            v1       = v1 + q4_shfl_xor(it, v1, 16);
            float v2 = q4_sum16(it, acc2[t]);
            v2       = v2 + q4_shfl_xor(it, v2, 16);
            float v3 = q4_sum16(it, acc3[t]);
            v3       = v3 + q4_shfl_xor(it, v3, 16);
            if (lane == 0 && t < T) {
                if (live0) store_v(r0, t, v0);
                if (live1) store_v(r0 + 1, t, v1);
                if (live2) store_v(r0 + 2, t, v2);
                if (live3) store_v(r0 + 3, t, v3);
            }
        }
    } else {
        float *       red = reinterpret_cast<float *>(lds);
        const int     w16 = tid >> 4;
        const int     l16 = tid & 15;
        constexpr int nw  = NT / 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s0v = q4_sum16(it, acc0[t]);
            const float s1v = q4_sum16(it, acc1[t]);
            const float s2v = q4_sum16(it, acc2[t]);
            const float s3v = q4_sum16(it, acc3[t]);
            if (l16 == 0) {
                red[(0 * nw + w16) * TC + t] = s0v;
                red[(1 * nw + w16) * TC + t] = s1v;
                red[(2 * nw + w16) * TC + t] = s2v;
                red[(3 * nw + w16) * TC + t] = s3v;
            }
        }
        q4_sync(it);
        if (lane == 0) {
            const int base_w = rl * (2 * G32);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    if (live0) {
                        float v = red[(0 * nw + base_w) * TC + t];
                        Q4_UNROLL for (int k = 1; k < 2 * G32; ++k) v = v + red[(0 * nw + base_w + k) * TC + t];
                        store_v(r0, t, v);
                    }
                    if (live1) {
                        float v = red[(1 * nw + base_w) * TC + t];
                        Q4_UNROLL for (int k = 1; k < 2 * G32; ++k) v = v + red[(1 * nw + base_w + k) * TC + t];
                        store_v(r0 + 1, t, v);
                    }
                    if (live2) {
                        float v = red[(2 * nw + base_w) * TC + t];
                        Q4_UNROLL for (int k = 1; k < 2 * G32; ++k) v = v + red[(2 * nw + base_w + k) * TC + t];
                        store_v(r0 + 2, t, v);
                    }
                    if (live3) {
                        float v = red[(3 * nw + base_w) * TC + t];
                        Q4_UNROLL for (int k = 1; k < 2 * G32; ++k) v = v + red[(3 * nw + base_w + k) * TC + t];
                        store_v(r0 + 3, t, v);
                    }
                }
            }
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) b; (void) c; (void) d; (void) s0; (void) s1; (void) s2;
#endif
}

// CUDA cc >= 70 0-ULP bit-exact multi-row (MR = 2 or 3) software-pipelined FP32-x T_I8G128 decode GEMV (TC >= 2):
// keeps the EXACT same G32 reduction tree as q4k_dec_mixed_v2_multi, hoists int8->float out of the TC loop across
// 4-element quarters (4x fewer conversions), and halves/thirds L2 FP32 x traffic across MR rows.
template <int NT, int G32, int TC, bool HAS_BF16 = false, int MR = 2>
Q4_DEV void q4k_dec_i8g128_f32x_mr2_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                          const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
    static_assert(MR == 2 || MR == 3, "q4k_dec_i8g128_f32x_mr2_multi: MR must be 2 or 3");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int       bx    = it.bx();
    const uint8_t * base  = nullptr;
    uint64_t        rb    = 0u;
    int             n_in = 0, n_out = 0, ldx = 0, ldy = 0, ldy2 = 0, n_lo = 0, T = 0, bx0 = 0;
    uint32_t        wtype = q4::T_I8G128;
    const float *   x     = nullptr;
    float *         y     = nullptr;
    float *         y2    = nullptr;
    decltype(a.epi) epi   = q4_epi_none;
    float           alpha = 1.0f;
    const float *   c_sc  = nullptr;
    const int32_t * cols  = nullptr;
    auto pick = [&](const q4a_mm & m, int off) {
        base  = q4d_expert(m.w, 0);
        rb    = m.w.row_bytes;
        n_in  = m.w.n_in;
        n_out = m.w.n_out;
        if constexpr (HAS_BF16) {
            wtype = m.w.type;
        }
        x     = m.x;
        ldx   = m.ldx;
        y     = m.y;
        ldy   = m.ldy;
        y2    = m.y2;
        ldy2  = m.ldy2;
        n_lo  = m.n_lo;
        T     = m.T;
        epi   = m.epi;
        alpha = m.alpha;
        c_sc  = m.col_scale;
        cols  = m.cols;
        bx0   = off;
    };
    if (bx < s0) {
        pick(a, 0);
    } else if (bx < s0 + s1) {
        pick(b, s0);
    } else if (bx < s0 + s1 + s2) {
        pick(c, s0 + s1);
    } else {
        pick(d, s0 + s1 + s2);
    }

    constexpr int W     = G32 * 32;
    constexpr int RG    = NT / W;
    const int     tid   = it.tid();
    const int     rl    = tid / W;
    const int     lane  = tid - rl * W;
    const int     r0    = ((bx - bx0) * RG + rl) * MR;
    const bool    live0 = (base != nullptr) && (r0 < n_out);
    const bool    live1 = (base != nullptr) && (r0 + 1 < n_out);
    const bool    live2 = (MR == 3) && (base != nullptr) && (r0 + 2 < n_out);
    const bool    xa16  = ((uintptr_t) x & 15u) == 0u && ((ldx & 3) == 0);
    const int     n16   = n_in >> 4;

    float acc0[TC], acc1[TC], acc2[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
        if constexpr (MR == 3) {
            acc2[t] = 0.0f;
        }
    }

    auto dot16_mr = [&](const q4f_w4 & u0, float sw0, const q4f_w4 & u1, float sw1, const q4f_w4 & u2, float sw2,
                        int i16) {
        (void) u2;
        (void) sw2;
        const int off = 16 * i16;
        auto run_dot2 = [&](auto xa_tag) {
            constexpr bool XA16 = decltype(xa_tag)::value;
            float          s0v[TC], s1v[TC];
            Q4_UNROLL for (int q = 0; q < 4; ++q) {
                const uint32_t p0 = u0.v[q];
                const float    a0 = (float) (int) (int8_t) (p0 & 0xffu);
                const float    a1 = (float) (int) (int8_t) ((p0 >> 8) & 0xffu);
                const float    a2 = (float) (int) (int8_t) ((p0 >> 16) & 0xffu);
                const float    a3 = (float) (int) (int8_t) (p0 >> 24);
                const uint32_t p1 = u1.v[q];
                const float    b0 = (float) (int) (int8_t) (p1 & 0xffu);
                const float    b1 = (float) (int) (int8_t) ((p1 >> 8) & 0xffu);
                const float    b2 = (float) (int) (int8_t) ((p1 >> 16) & 0xffu);
                const float    b3 = (float) (int) (int8_t) (p1 >> 24);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        float x0, x1, x2, x3;
                        q4d_ld4_xc<XA16>(x + (int64_t) t * ldx + off + q * 4, x0, x1, x2, x3);
                        if (q == 0) {
                            s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, a3 * x3)));
                            s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, b3 * x3)));
                        } else {
                            s0v[t] = q4_fma(a0, x0, q4_fma(a1, x1, q4_fma(a2, x2, q4_fma(a3, x3, s0v[t]))));
                            s1v[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, s1v[t]))));
                        }
                    }
                }
            }
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    acc0[t] = q4_fma(s0v[t], sw0, acc0[t]);
                    acc1[t] = q4_fma(s1v[t], sw1, acc1[t]);
                }
            }
        };
        if (xa16) {
            run_dot2(std::true_type{});
        } else {
            run_dot2(std::false_type{});
        }
    };

    if (!HAS_BF16 || wtype == q4::T_I8G128) {
        if (live0 && lane < n16) {
            const uint8_t * row0 = base + (uint64_t) r0 * rb;
            const float *   wsc0 = reinterpret_cast<const float *>(row0 + n_in);
            const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
            const float *   wsc1 = live1 ? reinterpret_cast<const float *>(row1 + n_in) : wsc0;
            const uint8_t * row2 = live2 ? (base + (uint64_t) (r0 + 2) * rb) : row0;
            const float *   wsc2 = live2 ? reinterpret_cast<const float *>(row2 + n_in) : wsc0;
            for (int i = lane; i < n16; i += W) {
                const q4f_w4 w0_cur = q4d_ld16_stream(row0 + 16 * i);
                const float  s0_cur = wsc0[i >> 3];
                const q4f_w4 w1_cur = live1 ? q4d_ld16_stream(row1 + 16 * i) : q4f_w4{};
                const float  s1_cur = live1 ? wsc1[i >> 3] : 0.0f;
                const q4f_w4 w2_cur = live2 ? q4d_ld16_stream(row2 + 16 * i) : q4f_w4{};
                const float  s2_cur = live2 ? wsc2[i >> 3] : 0.0f;
                dot16_mr(w0_cur, s0_cur, w1_cur, s1_cur, w2_cur, s2_cur, i);
            }
        }
    } else if constexpr (HAS_BF16) {
        if (live0) {
            const uint8_t * row0 = base + (uint64_t) r0 * rb;
            const uint8_t * row1 = live1 ? (base + (uint64_t) (r0 + 1) * rb) : row0;
            const int       n8   = n_in >> 3;
            auto dot8_bf16_pair = [&](const q4f_w4 & u0, const q4f_w4 & u1, int i8) {
                const int off = 8 * i8;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        const float * xp = x + (int64_t) t * ldx + off;
                        float         x0, x1, x2, x3, x4, x5, x6, x7;
                        q4d_ld4_x(xp + 0, xa16, x0, x1, x2, x3);
                        q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
                        acc0[t] = q4_fma(q4_as_f32((u0.v[0] & 0xffffu) << 16), x0,
                                         q4_fma(q4_as_f32(u0.v[0] & 0xffff0000u), x1,
                                                q4_fma(q4_as_f32((u0.v[1] & 0xffffu) << 16), x2,
                                                       q4_fma(q4_as_f32(u0.v[1] & 0xffff0000u), x3, acc0[t]))));
                        acc0[t] = q4_fma(q4_as_f32((u0.v[2] & 0xffffu) << 16), x4,
                                         q4_fma(q4_as_f32(u0.v[2] & 0xffff0000u), x5,
                                                q4_fma(q4_as_f32((u0.v[3] & 0xffffu) << 16), x6,
                                                       q4_fma(q4_as_f32(u0.v[3] & 0xffff0000u), x7, acc0[t]))));
                        acc1[t] = q4_fma(q4_as_f32((u1.v[0] & 0xffffu) << 16), x0,
                                         q4_fma(q4_as_f32(u1.v[0] & 0xffff0000u), x1,
                                                q4_fma(q4_as_f32((u1.v[1] & 0xffffu) << 16), x2,
                                                       q4_fma(q4_as_f32(u1.v[1] & 0xffff0000u), x3, acc1[t]))));
                        acc1[t] = q4_fma(q4_as_f32((u1.v[2] & 0xffffu) << 16), x4,
                                         q4_fma(q4_as_f32(u1.v[2] & 0xffff0000u), x5,
                                                q4_fma(q4_as_f32((u1.v[3] & 0xffffu) << 16), x6,
                                                       q4_fma(q4_as_f32(u1.v[3] & 0xffff0000u), x7, acc1[t]))));
                    }
                }
            };
            if (lane < n8) {
                q4f_w4 u0_cur = q4d_ld16_g(row0 + 16 * lane);
                q4f_w4 u1_cur = live1 ? q4d_ld16_g(row1 + 16 * lane) : q4f_w4{};
                for (int i = lane; i < n8; i += W) {
                    const int nxt = i + W;
                    q4f_w4    u0_nxt{}, u1_nxt{};
                    if (nxt < n8) {
                        u0_nxt = q4d_ld16_g(row0 + 16 * nxt);
                        if (live1) {
                            u1_nxt = q4d_ld16_g(row1 + 16 * nxt);
                        }
                    }
                    dot8_bf16_pair(u0_cur, u1_cur, i);
                    u0_cur = u0_nxt;
                    u1_cur = u1_nxt;
                }
            }
        }
    }

    auto store_v = [&](int r, int t, float v) {
        const int ct = cols != nullptr ? cols[t] : t;
        if (epi == q4_epi_scale) {
            v = v * alpha;
        } else if (epi == q4_epi_col) {
            v = v * c_sc[t];
        } else if (epi == q4_epi_scale_silu_lo) {
            v = v * alpha;
            if (r < n_lo) {
                v = q4x_silu(v);
            } else if (y2 != nullptr) {
                y2[(int64_t) ct * ldy2 + (r - n_lo)] = v;
                return;
            }
        }
        y[(int64_t) ct * ldy + r] = v;
    };

    if constexpr (G32 == 1) {
        (void) lds;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v0 = q4_sum16(it, acc0[t]);
            v0       = v0 + q4_shfl_xor(it, v0, 16);
            float v1 = q4_sum16(it, acc1[t]);
            v1       = v1 + q4_shfl_xor(it, v1, 16);
            float v2 = 0.0f;
            if constexpr (MR == 3) {
                v2 = q4_sum16(it, acc2[t]);
                v2 = v2 + q4_shfl_xor(it, v2, 16);
            }
            if (lane == 0 && t < T) {
                if (live0) store_v(r0, t, v0);
                if (live1) store_v(r0 + 1, t, v1);
                if constexpr (MR == 3) {
                    if (live2) store_v(r0 + 2, t, v2);
                }
            }
        }
    } else {
        float *       red = reinterpret_cast<float *>(lds);
        const int     w16 = tid >> 4;
        const int     l16 = tid & 15;
        constexpr int nw  = NT / 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s0v = q4_sum16(it, acc0[t]);
            const float s1v = q4_sum16(it, acc1[t]);
            const float s2v = (MR == 3) ? q4_sum16(it, acc2[t]) : 0.0f;
            if (l16 == 0) {
                red[w16 * TC + t]        = s0v;
                red[(nw + w16) * TC + t] = s1v;
                if constexpr (MR == 3) {
                    red[(2 * nw + w16) * TC + t] = s2v;
                }
            }
        }
        q4_sync(it);
        if (lane == 0) {
            const int base_w = rl * (2 * G32);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (t < T) {
                    if (live0) {
                        float v = red[base_w * TC + t];
                        Q4_UNROLL
                        for (int k = 1; k < 2 * G32; ++k) {
                            v = v + red[(base_w + k) * TC + t];
                        }
                        store_v(r0, t, v);
                    }
                    if (live1) {
                        float v = red[(nw + base_w) * TC + t];
                        Q4_UNROLL
                        for (int k = 1; k < 2 * G32; ++k) {
                            v = v + red[(nw + base_w + k) * TC + t];
                        }
                        store_v(r0 + 1, t, v);
                    }
                    if constexpr (MR == 3) {
                        if (live2) {
                            float v = red[(2 * nw + base_w) * TC + t];
                            Q4_UNROLL
                            for (int k = 1; k < 2 * G32; ++k) {
                                v = v + red[(2 * nw + base_w + k) * TC + t];
                            }
                            store_v(r0 + 2, t, v);
                        }
                    }
                }
            }
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) b; (void) c; (void) d; (void) s0; (void) s1; (void) s2;
#endif
}
#endif  // Q4_GPU_CUDA && !Q4_GPU_EMU

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// HIP-only homogeneous T_I8G128 multi-projection decode GEMV: avoids inlining q4k_dec_bf16_v2 and
// avoids taking references to kernarg structs so LLVM emits 0 B scratch spill (0-bit identical to q4k_dec_i8g128_f32x).
template <int NT, int G32, int TC>
Q4_DEV void q4k_dec_i8g128_f32x_multi(const q4_item & it, unsigned char * lds, const q4a_mm & a, const q4a_mm & b,
                                      const q4a_mm & c, const q4a_mm & d, int s0, int s1, int s2) {
    const int bx  = it.bx();
    const int s01 = s0 + s1;
    const int s02 = s01 + s2;
    if (bx < s0) {
        q4k_dec_i8g128_f32x<NT, G32, TC>(it, lds, a, 0);
    } else if (bx < s01) {
        q4k_dec_i8g128_f32x<NT, G32, TC>(it, lds, b, s0);
    } else if (bx < s02) {
        q4k_dec_i8g128_f32x<NT, G32, TC>(it, lds, c, s01);
    } else {
        q4k_dec_i8g128_f32x<NT, G32, TC>(it, lds, d, s02);
    }
}
#endif

// Fused SwiGLU + direct FP32 T_I8G128 shared-expert down GEMV (1x 16-byte load/lane for n_in=512, zero quant).
template <int NT, int TC>
Q4_DEV void q4k_dec_i8g128_swiglu_f32(const q4_item & it, unsigned char * lds, const q4a_mm & a, const float * shgu,
                                      int32_t ld_shgu) {
    static_assert(NT == 128 || NT == 256, "q4k_dec_i8g128_swiglu_f32: NT is 128 or 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_dec_i8g128_swiglu_f32: TC is 1, 2, 4 or 8");
    constexpr int   R    = NT / 32;
    const int       n    = a.w.n_in;
    const int       n16  = n >> 4;
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       tid  = it.tid();
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       r    = it.bx() * R + w32;
    const bool      live = base != nullptr && r < a.w.n_out;
    const uint8_t * row  = live ? (base + (uint64_t) r * a.w.row_bytes) : nullptr;
    const float *   wsc  = live ? reinterpret_cast<const float *>(row + n) : nullptr;
    float *         xs   = (float *) lds;

    q4f_w4 u0{};
    float  sw0 = 0.0f;
    if (live && lane < n16) {
        u0  = q4d_ld16_g(row + 16 * lane);
        sw0 = wsc[lane >> 3];
    }

    const int tot = a.T * n;
    for (int idx = tid; idx < tot; idx += NT) {
        const int   t  = idx / n;
        const int   k  = idx - t * n;
        const float gv = shgu[(int64_t) t * ld_shgu + k];
        const float uv = shgu[(int64_t) t * ld_shgu + n + k];
        xs[idx]        = q4x_silu(gv) * uv;
    }
    q4_sync(it);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    auto acc_lds = [&](const q4f_w4 & uv, float sw, int i16) {
        const float w0  = (float) (int) (int8_t) (uv.v[0] & 0xffu);
        const float w1  = (float) (int) (int8_t) ((uv.v[0] >> 8) & 0xffu);
        const float w2  = (float) (int) (int8_t) ((uv.v[0] >> 16) & 0xffu);
        const float w3  = (float) (int) (int8_t) (uv.v[0] >> 24);
        const float w4  = (float) (int) (int8_t) (uv.v[1] & 0xffu);
        const float w5  = (float) (int) (int8_t) ((uv.v[1] >> 8) & 0xffu);
        const float w6  = (float) (int) (int8_t) ((uv.v[1] >> 16) & 0xffu);
        const float w7  = (float) (int) (int8_t) (uv.v[1] >> 24);
        const float w8  = (float) (int) (int8_t) (uv.v[2] & 0xffu);
        const float w9  = (float) (int) (int8_t) ((uv.v[2] >> 8) & 0xffu);
        const float w10 = (float) (int) (int8_t) ((uv.v[2] >> 16) & 0xffu);
        const float w11 = (float) (int) (int8_t) (uv.v[2] >> 24);
        const float w12 = (float) (int) (int8_t) (uv.v[3] & 0xffu);
        const float w13 = (float) (int) (int8_t) ((uv.v[3] >> 8) & 0xffu);
        const float w14 = (float) (int) (int8_t) ((uv.v[3] >> 16) & 0xffu);
        const float w15 = (float) (int) (int8_t) (uv.v[3] >> 24);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                const float * xp = xs + t * n + 16 * i16;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                q4d_ld4_x(xp + 0, true, x0, x1, x2, x3);
                q4d_ld4_x(xp + 4, true, x4, x5, x6, x7);
                float s = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, w3 * x3)));
                s       = q4_fma(w4, x4, q4_fma(w5, x5, q4_fma(w6, x6, q4_fma(w7, x7, s))));
                q4d_ld4_x(xp + 8, true, x0, x1, x2, x3);
                q4d_ld4_x(xp + 12, true, x4, x5, x6, x7);
                s       = q4_fma(w8, x0, q4_fma(w9, x1, q4_fma(w10, x2, q4_fma(w11, x3, s))));
                s       = q4_fma(w12, x4, q4_fma(w13, x5, q4_fma(w14, x6, q4_fma(w15, x7, s))));
                acc[t]  = q4_fma(s, sw, acc[t]);
            }
        }
    };
    if (live) {
        if (lane < n16) {
            acc_lds(u0, sw0, lane);
        }
        for (int i = lane + 32; i < n16; i += 32) {
            acc_lds(q4d_ld16_g(row + 16 * i), wsc[i >> 3], i);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        float v = q4_sum16(it, acc[t]);
        v       = v + q4_shfl_xor(it, v, 16);
        if (live && lane == 0 && (TC == 1 || t < a.T)) {
            q4k_mm_store<q4::T_I8G128>(a, r, t, v);
        }
    }
}

inline bool q4g_dec_mixed_v2_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4) {
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const bool ok_i = (a[i].w.type == q4::T_I8G128) ? q4g_dec_i8g128_supported(a[i])
                                                        : q4g_dec_bf16_v2_supported(a[i]);
        if (!ok_i || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in || a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
            return false;
        }
    }
    return true;
}

inline bool q4g_dec_i8g128_swiglu_f32_supported(const q4a_mm & a, const float * shgu, int32_t ld_shgu,
                                                size_t smem_per_block = 0) {
    if (!q4g_dec_i8g128_supported(a) || shgu == nullptr || ld_shgu < 2 * a.w.n_in || a.w.n_in > 1024) {
        return false;
    }
    const size_t lds = (size_t) q4_gemv_tc(a.T) * (size_t) a.w.n_in * sizeof(float);
    return smem_per_block == 0 || lds <= smem_per_block;
}

void q4g_dec_i8g128_f32x(q4g_stream_t s, const q4a_mm & a, int n_cu);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_dec_i8g128_f32x_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu);
#endif
void q4g_dec_mixed_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu, float * sk_part = nullptr,
                            uint32_t * sk_done = nullptr, int32_t sk_cap_rt = 0);
void q4g_dec_i8g128_swiglu_f32(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu);

void q4g_quant_i8g128(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, int32_t n_in, uint8_t * y);
void q4g_dec_i8g128(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, int n_cu);
void q4g_dec_i8g128_multi(q4g_stream_t s, const q4a_mm * a, int n, const uint8_t * xq, int n_cu);
void q4g_dec_i8g128_fused(q4g_stream_t s, const q4a_mm & a, int n_cu);
void q4g_dec_i8g128_multi_fused(q4g_stream_t s, const q4a_mm * a, int n, int n_cu);
void q4g_dec_i8g128_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu);

void q4g_dec_bf16_v2(q4g_stream_t s, const q4a_mm & a, int n_cu);
void q4g_dec_bf16_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu);
void q4g_dec_bf16_v2_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu);
void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a, int scale_cu = 0);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_dec_q8_0_q8x_t16(q4g_stream_t s, const q4a_mm & a);
#endif
void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n, int scale_cu = 0);
void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y, int scale_cu = 0);
void q4g_dec_mm_check();
