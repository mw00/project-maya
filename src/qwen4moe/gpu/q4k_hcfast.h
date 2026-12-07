// Project Maya - qwen4moe
//
// gpu/q4k_hcfast.h - fast decode kernels for RMSNorm, fused HC combine + RMSNorm, and Q4_K HC up-mix.
// All reductions use q4_sum16 + a 16-float scratch so they run at sub-group widths 16, 32 and 64.
//
#pragma once

#include "q4_gpu.h"
#include "q4a_hc.h"
#include "q4a_norm.h"
#include "q4k_gemvf.h"
#include "q4k_hc.h"
#include "q4k_norm.h"

#include <cstdint>

constexpr int q4k_hcfast_nt = 256;

#if defined(Q4_GPU_HIP)
typedef uint32_t q4h_v4u_hip __attribute__((ext_vector_type(4)));
typedef float    q4h_v4f_hip __attribute__((ext_vector_type(4)));
#endif

Q4_DEV void q4h_ld4(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
    if (a16) {
        const q4f_w4 u = q4f_ld16(p);
        v0 = q4_as_f32(u.v[0]);
        v1 = q4_as_f32(u.v[1]);
        v2 = q4_as_f32(u.v[2]);
        v3 = q4_as_f32(u.v[3]);
    } else {
        v0 = p[0];
        v1 = p[1];
        v2 = p[2];
        v3 = p[3];
    }
}

Q4_DEV void q4h_st4(float * p, bool a16, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_EMU)
    (void) a16;
    p[0] = v0;
    p[1] = v1;
    p[2] = v2;
    p[3] = v3;
#else
    if (a16) {
        q4f_w4 u;
        u.v[0] = q4_as_u32(v0);
        u.v[1] = q4_as_u32(v1);
        u.v[2] = q4_as_u32(v2);
        u.v[3] = q4_as_u32(v3);
        *(q4f_w4 *) p = u;
    } else {
        p[0] = v0;
        p[1] = v1;
        p[2] = v2;
        p[3] = v3;
    }
#endif
}

Q4_DEV float q4h_block_sum256(const q4_item & it, float * red, float acc) {
    const float s16 = q4_sum16(it, acc);
    if (q4_lane16(it) == 0) {
        red[q4_group16(it)] = s16;
    }
    q4_sync(it);
    float ss = red[0];
    Q4_UNROLL
    for (int k = 1; k < 16; ++k) {
        ss = ss + red[k];
    }
    return ss;
}

Q4_DEV void q4h_scale_store4(float * yr, bool ya16, const float * wr, bool wa16, int e, float scale, float v0,
                             float v1, float v2, float v3) {
    float o0 = v0 * scale, o1 = v1 * scale, o2 = v2 * scale, o3 = v3 * scale;
    if (wr != nullptr) {
        float w0, w1, w2, w3;
        q4h_ld4(wr + e, wa16, w0, w1, w2, w3);
        o0 = o0 * w0;
        o1 = o1 * w1;
        o2 = o2 * w2;
        o3 = o3 * w3;
    }
    q4h_st4(yr + e, ya16, o0, o1, o2, o3);
}

template <int NT>
Q4_DEV void q4k_norm_fast(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    static_assert(NT == 256, "q4k_norm_fast: NT is 256");
    const int r = it.bx();
    if (r >= a.rows) {
        return;
    }
    const int     tid  = it.tid();
    const int     n    = a.n;
    const int     n4   = n >> 2;
    const float * xr   = a.x + (int64_t) r * a.ldx;
    float *       yr   = a.y + (int64_t) r * a.ldy;
    const float * wr   = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * n : nullptr;
    const bool    xa16 = ((uintptr_t) xr & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;
    float         acc  = 0.0f;

    if (n4 <= 2 * NT) {
        float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        const bool ok0 = tid < n4;
        const bool ok1 = (tid + NT) < n4;
        if (ok0) {
            q4h_ld4(xr + 4 * tid, xa16, v0, v1, v2, v3);
            acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
        }
        if (ok1) {
            q4h_ld4(xr + 4 * (tid + NT), xa16, v4, v5, v6, v7);
            acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
        }
        const float ss    = q4h_block_sum256(it, red, acc);
        const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
        if (ok0) {
            q4h_scale_store4(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
        }
        if (ok1) {
            q4h_scale_store4(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
        }
        return;
    }

    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4(xr + 4 * i, xa16, a0, a1, a2, a3);
        acc = q4_fma(a0, a0, q4_fma(a1, a1, q4_fma(a2, a2, q4_fma(a3, a3, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
    for (int i = tid; i < n4; i += NT) {
        float a0, a1, a2, a3;
        q4h_ld4(xr + 4 * i, xa16, a0, a1, a2, a3);
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * i, scale, a0, a1, a2, a3);
    }
}

template <int NT>
Q4_DEV void q4k_hc_combine_norm(const q4_item & it, unsigned char * lds, const q4a_hc_combine & c,
                                const q4a_norm & n) {
    static_assert(NT == 256, "q4k_hc_combine_norm: NT is 256");
    const int r = it.bx();
    if (r >= n.rows) {
        return;
    }
    const int     tid  = it.tid();
    const int     E    = c.n_embd;
    const int     n4   = E >> 2;
    const int     t    = r / c.hc;
    const int     s    = r - t * c.hc;
    const float   winj = 2.0f * q4x_sigmoid(c.inject[(int64_t) t * c.hc + s]);
    float *       res  = c.res + (int64_t) t * c.ldr + (int64_t) s * E;
    const float * blk  = c.blk + (int64_t) t * c.ldb;
    float *       yr   = n.y + (int64_t) r * n.ldy;
    const float * wr   = n.w != nullptr ? n.w + (int64_t) (r % n.w_groups) * E : nullptr;
    const bool    ra16 = ((uintptr_t) res & 15u) == 0u;
    const bool    ba16 = ((uintptr_t) blk & 15u) == 0u;
    const bool    ya16 = ((uintptr_t) yr & 15u) == 0u;
    const bool    wa16 = wr != nullptr && ((uintptr_t) wr & 15u) == 0u;
    float *       red  = (float *) lds;

    float      v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float      v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    float      acc = 0.0f;
    const bool ok0 = tid < n4;
    const bool ok1 = (tid + NT) < n4;
    if (ok0) {
        const int e = 4 * tid;
        float     r0, r1, r2, r3, b0, b1, b2, b3;
        q4h_ld4(res + e, ra16, r0, r1, r2, r3);
        q4h_ld4(blk + e, ba16, b0, b1, b2, b3);
        v0 = b0 * winj + r0;
        v1 = b1 * winj + r1;
        v2 = b2 * winj + r2;
        v3 = b3 * winj + r3;
        q4h_st4(res + e, ra16, v0, v1, v2, v3);
        acc = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, acc))));
    }
    if (ok1) {
        const int e = 4 * (tid + NT);
        float     r4, r5, r6, r7, b4, b5, b6, b7;
        q4h_ld4(res + e, ra16, r4, r5, r6, r7);
        q4h_ld4(blk + e, ba16, b4, b5, b6, b7);
        v4 = b4 * winj + r4;
        v5 = b5 * winj + r5;
        v6 = b6 * winj + r6;
        v7 = b7 * winj + r7;
        q4h_st4(res + e, ra16, v4, v5, v6, v7);
        acc = q4_fma(v4, v4, q4_fma(v5, v5, q4_fma(v6, v6, q4_fma(v7, v7, acc))));
    }
    const float ss    = q4h_block_sum256(it, red, acc);
    const float scale = 1.0f / q4_sqrtf(ss / (float) E + n.eps);
    if (ok0) {
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * tid, scale, v0, v1, v2, v3);
    }
    if (ok1) {
        q4h_scale_store4(yr, ya16, wr, wa16, 4 * (tid + NT), scale, v4, v5, v6, v7);
    }
}

template <int NT, int TC = 1>
Q4_DEV void q4k_hc_up_mix_q4k(const q4_item & it, unsigned char * lds, const q4a_hc_mix & a) {
    static_assert(NT == 256, "q4k_hc_up_mix_q4k: NT is 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_hc_up_mix_q4k: TC is 1, 2, 4 or 8");
    const int tid = it.tid();
#if defined(Q4_GPU_HIP)
    (void) lds;
    // 8 lanes per output channel (32 channels per 256-thread CTA): zero LDS, zero barriers, 128-bit weight loads.
    const int ch = it.bx() * (NT / 8) + (tid >> 3);
    if (ch >= a.n_embd) {
        return;
    }
    const int  l8    = tid & 7;
    const int  j64   = l8 >> 1;
    const int  sub16 = (l8 & 1) * 16;
    const bool hi64  = j64 >= 2;
    const int  sh    = (2 * (j64 & 1)) * 8;
    const bool al16  = ((uintptr_t) a.w_up.data & 15u) == 0u;
    const bool loa16 = ((uintptr_t) a.lo & 15u) == 0u;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }
    const int xoff = 64 * j64 + sub16;

    auto run_stream = [&](int s, const uint32_t * hdr, const uint32_t * qv) {
        const uint32_t dm = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
        uint32_t       sc0, sc1, mn0, mn1;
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
        float slo[TC], shi[TC], xls[TC], xhs[TC];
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
                    const float * xlo = a.lo + (int64_t) t * 256 + xoff + 4 * k;
                    float         l0, l1, l2, l3, h0, h1, h2, h3;
                    if (loa16) {
                        const q4h_v4f_hip vlo = *(const q4h_v4f_hip *) xlo;
                        const q4h_v4f_hip vhi = *(const q4h_v4f_hip *) (xlo + 32);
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
                float v = q4_fma(dl0, slo[t], ml0 * xls[t]);
                v       = q4_fma(dl1, shi[t], v);
                v       = q4_fma(ml1, xhs[t], v);
                v       = v + q4_shfl_xor(it, v, 4);
                v       = v + q4_shfl_xor(it, v, 2);
                v       = v + q4_shfl_xor(it, v, 1);
                if (l8 == 0) {
                    const float gate = v * a.w_up.scale;
                    sum[t] = sum[t] + a.xn[((int64_t) t * a.hc + s) * a.n_embd + ch] * q4x_sigmoid(gate);
                }
            }
        }
    };

    if (a.hc == 4 && al16) {
        uint32_t hdr[4][4], qv[4][4];
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const uint8_t *   b  = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * 144u;
            const q4h_v4u_hip h4 = *(const q4h_v4u_hip *) b;
            const q4h_v4u_hip q4 = *(const q4h_v4u_hip *) (b + 16 + 16 * l8);
            hdr[s][0] = h4[0]; hdr[s][1] = h4[1]; hdr[s][2] = h4[2]; hdr[s][3] = h4[3];
            qv[s][0]  = q4[0]; qv[s][1]  = q4[1]; qv[s][2]  = q4[2]; qv[s][3]  = q4[3];
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            run_stream(s, hdr[s], qv[s]);
        }
    } else {
        for (int s = 0; s < a.hc; ++s) {
            const uint8_t * b = a.w_up.data + (uint64_t) (s * a.n_embd + ch) * 144u;
            uint32_t        hdr[4], qv[4];
            if (al16) {
                const q4h_v4u_hip h4 = *(const q4h_v4u_hip *) b;
                const q4h_v4u_hip q4 = *(const q4h_v4u_hip *) (b + 16 + 16 * l8);
                hdr[0] = h4[0]; hdr[1] = h4[1]; hdr[2] = h4[2]; hdr[3] = h4[3];
                qv[0]  = q4[0]; qv[1]  = q4[1]; qv[2]  = q4[2]; qv[3]  = q4[3];
            } else {
                hdr[0] = q4d_le32(b);      hdr[1] = q4d_le32(b + 4);
                hdr[2] = q4d_le32(b + 8);  hdr[3] = q4d_le32(b + 12);
                qv[0]  = q4d_le32(b + 16 + 16 * l8); qv[1] = q4d_le32(b + 20 + 16 * l8);
                qv[2]  = q4d_le32(b + 24 + 16 * l8); qv[3] = q4d_le32(b + 28 + 16 * l8);
            }
            run_stream(s, hdr, qv);
        }
    }
    if (l8 == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.n_embd + ch] = sum[t] * inv_hc;
            }
        }
    }
#else
    float *   xs  = (float *) lds;
    float *   red = xs + TC * 256;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < a.T) {
            xs[t * 256 + tid] = a.lo[(int64_t) t * 256 + tid];
        }
    }
    q4_sync(it);

    const int  w32      = tid >> 5;
    const int  lane     = tid & 31;
    const int  i        = it.bx() * 8 + w32;
    const bool live     = i < a.n_embd;
    const bool aligned4 = ((uintptr_t) a.w_up.data & 3u) == 0u;
    const int  j64      = lane >> 3;
    const int  o        = (lane & 7) * 4;
    const int  s0_idx   = 2 * j64;
    const int  s1_idx   = s0_idx + 1;

    for (int s = 0; s < a.hc; ++s) {
        float acc[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        if (live) {
            const uint8_t * b    = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 144u;
            const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
            const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
            int             sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
            q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
            const float dl0 = d * (float) sc0;
            const float ml0 = dmin * (float) mn0;
            const float dl1 = d * (float) sc1;
            const float ml1 = dmin * (float) mn1;
            const float q0  = (float) (q4 & 15u);
            const float q1  = (float) ((q4 >> 8) & 15u);
            const float q2  = (float) ((q4 >> 16) & 15u);
            const float q3  = (float) ((q4 >> 24) & 15u);
            const float p0  = (float) ((q4 >> 4) & 15u);
            const float p1  = (float) ((q4 >> 12) & 15u);
            const float p2  = (float) ((q4 >> 20) & 15u);
            const float p3  = (float) ((q4 >> 28) & 15u);
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = xs + t * 256 + 64 * j64 + o;
                    const q4f_w4  vlo = q4f_ld16(xlo);
                    const q4f_w4  vhi = q4f_ld16(xlo + 32);
                    const float   l0  = q4_as_f32(vlo.v[0]);
                    const float   l1  = q4_as_f32(vlo.v[1]);
                    const float   l2  = q4_as_f32(vlo.v[2]);
                    const float   l3  = q4_as_f32(vlo.v[3]);
                    const float   h0  = q4_as_f32(vhi.v[0]);
                    const float   h1  = q4_as_f32(vhi.v[1]);
                    const float   h2  = q4_as_f32(vhi.v[2]);
                    const float   h3  = q4_as_f32(vhi.v[3]);
                    float         slo = q0 * l0;
                    slo               = q4_fma(q1, l1, slo);
                    slo               = q4_fma(q2, l2, slo);
                    slo               = q4_fma(q3, l3, slo);
                    float shi         = p0 * h0;
                    shi               = q4_fma(p1, h1, shi);
                    shi               = q4_fma(p2, h2, shi);
                    shi               = q4_fma(p3, h3, shi);
                    float v           = q4_fma(dl0, slo, 0.0f);
                    v                 = q4_fma(-ml0, (l0 + l1) + (l2 + l3), v);
                    v                 = q4_fma(dl1, shi, v);
                    v                 = q4_fma(-ml1, (h0 + h1) + (h2 + h3), v);
                    acc[t]            = v;
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s16 = q4_sum16(it, acc[t]);
            if (q4_lane16(it) == 0) {
                red[(q4_group16(it) * TC + t) * a.hc + s] = s16;
            }
        }
    }
    q4_sync(it);
    if (live && lane == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float sum = 0.0f;
                for (int s = 0; s < a.hc; ++s) {
                    const float gate = (red[((2 * w32) * TC + t) * a.hc + s] +
                                        red[((2 * w32 + 1) * TC + t) * a.hc + s]) *
                                       a.w_up.scale;
                    sum = sum + a.xn[((int64_t) t * a.hc + s) * a.n_embd + i] * q4x_sigmoid(gate);
                }
                a.mixed[(int64_t) t * a.n_embd + i] = sum * (1.0f / (float) a.hc);
            }
        }
    }
#endif
}

inline bool q4g_norm_fast_supported(const q4a_norm & a) {
#if defined(Q4_GPU_HIP)
    return a.rows > 0 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr &&
           a.post == 1.0f && a.x != nullptr && a.y != nullptr;
#else
    return a.rows > 0 && a.rows <= 8 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr &&
           a.post == 1.0f && a.x != nullptr && a.y != nullptr;
#endif
}

inline bool q4g_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n) {
#if defined(Q4_GPU_HIP)
    return c.T >= 1 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 &&
           (c.n_embd % 4) == 0 && n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd &&
           n.x == c.res && n.ldx == c.n_embd && n.rope == nullptr && n.z == nullptr && n.post == 1.0f &&
           c.res != nullptr && c.blk != nullptr && c.inject != nullptr && n.y != nullptr;
#else
    return c.T >= 1 && c.T <= 8 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 &&
           (c.n_embd % 4) == 0 && n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd &&
           n.x == c.res && n.ldx == c.n_embd && n.rope == nullptr && n.z == nullptr && n.post == 1.0f &&
           c.res != nullptr && c.blk != nullptr && c.inject != nullptr && n.y != nullptr;
#endif
}

inline bool q4g_hc_up_mix_q4k_supported(const q4a_hc_mix & a) {
    return a.w_up.type == q4::T_Q4_K && a.T >= 1 && a.T <= 8 && a.w_up.n_in == 256 && a.hc >= 1 && a.hc <= 8 &&
           a.n_embd > 0 && a.w_up.data != nullptr && a.xn != nullptr && a.lo != nullptr && a.mixed != nullptr;
}

void q4g_norm_fast(q4g_stream_t s, const q4a_norm & a);
void q4g_hc_combine_norm(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n);
void q4g_hc_up_mix_q4k(q4g_stream_t s, const q4a_hc_mix & a);
#if defined(Q4_GPU_CUDA)
inline bool q4g_hc_rank256_supported(const q4a_hc_mix & a) {
    return a.T >= 1 && a.T <= 8 && a.hc == 4 && a.w_up.n_in == 256 && a.n_embd > 0 && a.n_embd % 4 == 0 &&
           a.w_up.data != nullptr && (reinterpret_cast<uintptr_t>(a.w_up.data) & 7u) == 0 &&
           (a.w_up.type == q4::T_Q6_K || a.w_up.type == q4::T_Q8_0);
}
void q4g_hc_mix_rank256(q4g_stream_t s, const q4a_hc_mix & a);
#endif
void q4g_hcfast_check();
