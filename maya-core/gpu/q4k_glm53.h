// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_glm53.h - portable CUDA / HIP / CPU-emu device kernels for GLM-5.3-Flash
// (glm5-next: 4-stream mHC with Sinkhorn-Knopp, KDA linear attention,
// NoPE absorbed-MLA + DSA kpool indexer, asymmetric SwiGLU-clamp, sigmoid MoE).
#pragma once
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
#    include <mma.h>
#endif

#include "../q4_exact.h"
#include "q4_gpu.h"
#include "q4a_glm53.h"
#include "q4k_gemvf.h"
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#    include "q4k_mma_amd.h"
#endif

#include <cmath>
#include <cstdint>

constexpr int q4k_glm53_nt     = 256;
constexpr int q4k_glm53_head_nt = 128;

Q4_DEV float q4glm_sum8(const q4_item & it, float v) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    v += q4_shfl_xor(it, v, 4);
    v += q4_shfl_xor(it, v, 2);
    v += q4_shfl_xor(it, v, 1);
#else
    (void) it;
#endif
    return v;
}

Q4_DEV uint32_t q4glm_f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = q4_as_u32(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

Q4_DEV void q4glm_ld4f(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        return;
    }
#endif
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
}

Q4_DEV void q4glm_ld4h_f32(const uint16_t * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 7u) == 0u) {
        const uint2 u = *reinterpret_cast<const uint2 *>(p);
        v0            = q4_f16_to_f32((uint16_t) (u.x & 0xffffu));
        v1            = q4_f16_to_f32((uint16_t) (u.x >> 16));
        v2            = q4_f16_to_f32((uint16_t) (u.y & 0xffffu));
        v3            = q4_f16_to_f32((uint16_t) (u.y >> 16));
        return;
    }
#endif
    v0 = q4_f16_to_f32(p[0]);
    v1 = q4_f16_to_f32(p[1]);
    v2 = q4_f16_to_f32(p[2]);
    v3 = q4_f16_to_f32(p[3]);
}

// -----------------------------------------------------------------------------
// 1. 4-stream Manifold Hyper-Connections (mHC)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_glm53_hc_init_body(const q4_item & it, const q4a_glm53 a) {
    if (a.HC <= 0 || a.HC > 8 || a.E <= 0 || a.T <= 0) return;
    const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    const size_t e   = idx % (size_t) a.E;
    const size_t rem = idx / (size_t) a.E;
    const size_t t   = rem / (size_t) a.HC;
    a.state[idx]     = a.x[t * (size_t) a.E + e];
}

template <int NT>
Q4_DEV void q4k_glm53_hc_joint_rms_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (T). Joint RMSNorm across ALL HC * E elements of token t (not per-stream).
    const int32_t t = it.bx();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const size_t width = (size_t) a.HC * (size_t) a.E;
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * src  = a.state + (size_t) t * width;
    float *       dst  = a.out + (size_t) t * width;
    float sq = 0.0f;
    for (size_t i = (size_t) it.tid(); i < width; i += (size_t) NT) {
        const float v = src[i];
        sq = q4_fma(v, v, sq);
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum / (float) width + a.eps);
    for (size_t i = (size_t) it.tid(); i < width; i += (size_t) NT) {
        dst[i] = src[i] * inv;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_hc_pre_mix_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (T). Computes pre[HC], post[HC], and Sinkhorn-Knopp comb[HC, HC] from
    // mixes[T, HC*HC + 2*HC], base, scale[3]; writes out2[t, HC + HC*HC] = [post, comb]
    // and out[t, E] = sum_s pre[s] * state[t, s, e].
    const int32_t t = it.bx();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const int32_t HC     = a.HC;
    const int32_t hc_out = HC * HC + 2 * HC;
    float * const s_pre  = q4_lds_take<float>(lds, (size_t) HC);
    float * const red    = (a.x3 != nullptr) ? q4_lds_take<float>(lds, Q4_RED_FLOATS(NT)) : nullptr;

    // Fast register-only 16-lane warp-shuffle Sinkhorn-Knopp for HC == 4 (eliminates local-memory M[64] spill).
    if (HC == 4) {
        const float * const mx   = a.x + (size_t) t * 24u;
        const float * const base = a.w;
        const float         s0   = a.w2[0];
        const float         s1   = a.w2[1];
        const float         s2   = a.w2[2];
        const float         heps = a.hc_eps;
        float * const       co   = a.out2 + (size_t) t * 20u;

        if (it.tid() < 4) {
            const int32_t s = it.tid();
            s_pre[s] = q4x_sigmoid(mx[s] * s0 + base[s]) + heps;
            co[s]    = 2.0f * q4x_sigmoid(mx[4 + s] * s1 + base[4 + s]);
        }

        // Every 16-lane group runs bit-exact Sinkhorn uniformly in registers (portable across sub-group widths 16/32/64);
        // lanes 0..15 hold M[dst * 4 + src] in a single register each (dst = lane >> 2, src = lane & 3).
        // Exact sequential 0..3 addition order matches scalar reference bit-for-bit!
        const int32_t l16    = q4_lane16(it);
        const int32_t base16 = q4_lane(it) & ~15;
        const int32_t dst    = l16 >> 2;
        const int32_t src    = l16 & 3;
        const int32_t idx    = 8 + dst + 4 * src;
        float         v      = mx[idx] * s2 + base[idx];
        if (!(v == v)) v = 0.0f;

        float col_max = q4_shfl(it, v, base16 + src);
        {
            const float c1 = q4_shfl(it, v, base16 + 4 + src);
            const float c2 = q4_shfl(it, v, base16 + 8 + src);
            const float c3 = q4_shfl(it, v, base16 + 12 + src);
            if (c1 > col_max) col_max = c1;
            if (c2 > col_max) col_max = c2;
            if (c3 > col_max) col_max = c3;
        }
        const float ev      = q4x_expf(v - col_max);
        const float col_sum = ((q4_shfl(it, ev, base16 + src) + q4_shfl(it, ev, base16 + 4 + src)) +
                               q4_shfl(it, ev, base16 + 8 + src)) + q4_shfl(it, ev, base16 + 12 + src);
        const float inv0    = (col_sum > 0.0f) ? (1.0f / col_sum) : 0.25f;
        float       m       = ev * inv0 + heps;

        const int32_t iters = (a.sinkhorn_iters > 0) ? a.sinkhorn_iters : 1;
        {
            const int32_t rbase = base16 + dst * 4;
            float rsum = heps;
            rsum += q4_shfl(it, m, rbase + 0);
            rsum += q4_shfl(it, m, rbase + 1);
            rsum += q4_shfl(it, m, rbase + 2);
            rsum += q4_shfl(it, m, rbase + 3);
            m *= (1.0f / rsum);
        }
        for (int32_t it_s = 1; it_s < iters; ++it_s) {
            float csum = heps;
            csum += q4_shfl(it, m, base16 + 0 + src);
            csum += q4_shfl(it, m, base16 + 4 + src);
            csum += q4_shfl(it, m, base16 + 8 + src);
            csum += q4_shfl(it, m, base16 + 12 + src);
            m *= (1.0f / csum);
            const int32_t rbase = base16 + dst * 4;
            float rsum = heps;
            rsum += q4_shfl(it, m, rbase + 0);
            rsum += q4_shfl(it, m, rbase + 1);
            rsum += q4_shfl(it, m, rbase + 2);
            rsum += q4_shfl(it, m, rbase + 3);
            m *= (1.0f / rsum);
        }
        if (it.tid() < 16) {
            co[4 + dst * 4 + src] = m;
        }
        q4_sync(it);

        const float         p0  = s_pre[0];
        const float         p1  = s_pre[1];
        const float         p2  = s_pre[2];
        const float         p3  = s_pre[3];
        const float * const r_t = a.state + (size_t) t * 4u * (size_t) a.E;
        float * const       o_t = a.out + (size_t) t * (size_t) a.E;
        const size_t        E   = (size_t) a.E;
        const float * const nw  = a.x3;
        const bool          a16 = ((E & 3u) == 0u) && ((((uintptr_t) r_t) | ((uintptr_t) o_t)) & 15u) == 0u;
        if (nw != nullptr) {
            const bool wa16 = (((uintptr_t) nw) & 15u) == 0u;
            if (a16 && E <= (size_t) (4 * 4 * NT)) {
                const size_t E4 = E >> 2;
                float        mv[4][4];
                float        sq = 0.0f;
                Q4_UNROLL
                for (int it4 = 0; it4 < 4; ++it4) {
                    const size_t e4 = (size_t) it.tid() + (size_t) it4 * (size_t) NT;
                    if (e4 < E4) {
                        const size_t e  = e4 << 2;
                        const q4f_w4 u0 = q4f_ld16(r_t + e);
                        const q4f_w4 u1 = q4f_ld16(r_t + E + e);
                        const q4f_w4 u2 = q4f_ld16(r_t + 2u * E + e);
                        const q4f_w4 u3 = q4f_ld16(r_t + 3u * E + e);
                        Q4_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            float acc = q4_fma(p0, q4_as_f32(u0.v[k]), 0.0f);
                            acc       = q4_fma(p1, q4_as_f32(u1.v[k]), acc);
                            acc       = q4_fma(p2, q4_as_f32(u2.v[k]), acc);
                            acc       = q4_fma(p3, q4_as_f32(u3.v[k]), acc);
                            mv[it4][k] = acc;
                            sq         = q4_fma(acc, acc, sq);
                        }
                    }
                }
                const float sum = q4_block_sum16<NT>(it, sq, red);
                const float inv = 1.0f / q4_sqrtf(sum / (float) a.E + a.eps);
                Q4_UNROLL
                for (int it4 = 0; it4 < 4; ++it4) {
                    const size_t e4 = (size_t) it.tid() + (size_t) it4 * (size_t) NT;
                    if (e4 < E4) {
                        const size_t e = e4 << 2;
                        q4f_w4       ov;
                        if (wa16) {
                            const q4f_w4 wu = q4f_ld16(nw + e);
                            Q4_UNROLL
                            for (int k = 0; k < 4; ++k) {
                                ov.v[k] = q4_as_u32((mv[it4][k] * inv) * q4_as_f32(wu.v[k]));
                            }
                        } else {
                            Q4_UNROLL
                            for (int k = 0; k < 4; ++k) {
                                ov.v[k] = q4_as_u32((mv[it4][k] * inv) * nw[e + (size_t) k]);
                            }
                        }
                        q4f_st16(o_t + e, ov);
                    }
                }
            } else {
                float sq = 0.0f;
                for (int32_t e = it.tid(); e < a.E; e += NT) {
                    float acc = q4_fma(p0, r_t[(size_t) e], 0.0f);
                    acc       = q4_fma(p1, r_t[E + (size_t) e], acc);
                    acc       = q4_fma(p2, r_t[2u * E + (size_t) e], acc);
                    acc       = q4_fma(p3, r_t[3u * E + (size_t) e], acc);
                    o_t[e]    = acc;
                    sq        = q4_fma(acc, acc, sq);
                }
                const float sum = q4_block_sum16<NT>(it, sq, red);
                const float inv = 1.0f / q4_sqrtf(sum / (float) a.E + a.eps);
                for (int32_t e = it.tid(); e < a.E; e += NT) {
                    o_t[e] = (o_t[e] * inv) * nw[e];
                }
            }
            return;
        }
        if (a16) {
            const size_t E4 = E >> 2;
            for (size_t e4 = (size_t) it.tid(); e4 < E4; e4 += (size_t) NT) {
                const size_t e  = e4 << 2;
                const q4f_w4 u0 = q4f_ld16(r_t + e);
                const q4f_w4 u1 = q4f_ld16(r_t + E + e);
                const q4f_w4 u2 = q4f_ld16(r_t + 2u * E + e);
                const q4f_w4 u3 = q4f_ld16(r_t + 3u * E + e);
                q4f_w4       ov;
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    float acc = q4_fma(p0, q4_as_f32(u0.v[k]), 0.0f);
                    acc       = q4_fma(p1, q4_as_f32(u1.v[k]), acc);
                    acc       = q4_fma(p2, q4_as_f32(u2.v[k]), acc);
                    acc       = q4_fma(p3, q4_as_f32(u3.v[k]), acc);
                    ov.v[k]   = q4_as_u32(acc);
                }
                q4f_st16(o_t + e, ov);
            }
        } else {
            for (int32_t e = it.tid(); e < a.E; e += NT) {
                float acc = q4_fma(p0, r_t[(size_t) e], 0.0f);
                acc       = q4_fma(p1, r_t[E + (size_t) e], acc);
                acc       = q4_fma(p2, r_t[2u * E + (size_t) e], acc);
                acc       = q4_fma(p3, r_t[3u * E + (size_t) e], acc);
                o_t[e]    = acc;
            }
        }
        return;
    }

    if (it.tid() == 0) {
        const float * const mx   = a.x + (size_t) t * (size_t) hc_out;
        const float * const base = a.w;
        const float         s0   = a.w2[0];
        const float         s1   = a.w2[1];
        const float         s2   = a.w2[2];
        const float         heps = a.hc_eps;
        float * const       co   = a.out2 + (size_t) t * (size_t) (HC + HC * HC);

        for (int32_t s = 0; s < HC; ++s) {
            s_pre[s] = q4x_sigmoid(mx[s] * s0 + base[s]) + heps;
        }
        for (int32_t d = 0; d < HC; ++d) {
            co[d] = 2.0f * q4x_sigmoid(mx[HC + d] * s1 + base[HC + d]);
        }
        // Raw comb is SRC-MAJOR in mixes/base: index = 2*HC + dst + HC*src.
        float M[64];
        for (int32_t src = 0; src < HC; ++src) {
            float col_max = -3.402823466e+38f;
            float raw_col[8];
            for (int32_t dst = 0; dst < HC; ++dst) {
                const int32_t idx = 2 * HC + dst + HC * src;
                float v = mx[idx] * s2 + base[idx];
                if (!(v == v)) v = 0.0f;
                raw_col[dst] = v;
                if (v > col_max) col_max = v;
            }
            float col_sum = 0.0f;
            for (int32_t dst = 0; dst < HC; ++dst) {
                const float ev = q4x_expf(raw_col[dst] - col_max);
                raw_col[dst]   = ev;
                col_sum += ev;
            }
            const float inv = (col_sum > 0.0f) ? (1.0f / col_sum) : (1.0f / (float) HC);
            for (int32_t dst = 0; dst < HC; ++dst) {
                M[dst * HC + src] = raw_col[dst] * inv + heps;
            }
        }
        // Initial dst-row norm, then (sinkhorn_iters - 1) x (src-col norm, dst-row norm).
        auto norm_dst = [&]() {
            for (int32_t dst = 0; dst < HC; ++dst) {
                float rsum = heps;
                for (int32_t src = 0; src < HC; ++src) rsum += M[dst * HC + src];
                const float inv = 1.0f / rsum;
                for (int32_t src = 0; src < HC; ++src) M[dst * HC + src] *= inv;
            }
        };
        auto norm_src = [&]() {
            for (int32_t src = 0; src < HC; ++src) {
                float csum = heps;
                for (int32_t dst = 0; dst < HC; ++dst) csum += M[dst * HC + src];
                const float inv = 1.0f / csum;
                for (int32_t dst = 0; dst < HC; ++dst) M[dst * HC + src] *= inv;
            }
        };
        const int32_t iters = (a.sinkhorn_iters > 0) ? a.sinkhorn_iters : 1;
        norm_dst();
        for (int32_t it_s = 1; it_s < iters; ++it_s) {
            norm_src();
            norm_dst();
        }
        for (int32_t i = 0; i < HC * HC; ++i) {
            co[HC + i] = M[i];
        }
    }
    q4_sync(it);

    const float * const r_t = a.state + (size_t) t * (size_t) HC * (size_t) a.E;
    float * const       o_t = a.out + (size_t) t * (size_t) a.E;
    float               sq  = 0.0f;
    for (int32_t e = it.tid(); e < a.E; e += NT) {
        float acc = 0.0f;
        for (int32_t s = 0; s < HC; ++s) {
            acc = q4_fma(s_pre[s], r_t[(size_t) s * (size_t) a.E + (size_t) e], acc);
        }
        o_t[e] = acc;
        sq     = q4_fma(acc, acc, sq);
    }
    if (a.x3 != nullptr) {
        const float sum = q4_block_sum16<NT>(it, sq, red);
        const float inv = 1.0f / q4_sqrtf(sum / (float) a.E + a.eps);
        for (int32_t e = it.tid(); e < a.E; e += NT) {
            o_t[e] = (o_t[e] * inv) * a.x3[e];
        }
    }
}

template <int NT>
Q4_DEV void q4k_glm53_hc_post_joint_rms_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (T), Block: NT. Fuses hc_post (updating a.out[T, HC, E], safe for a.out == a.state)
    // with the immediately following hc_joint_rms (writing normalized a.out2[T, HC, E]).
    const int32_t t = it.bx();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const int32_t       HC    = a.HC;
    const size_t        E     = (size_t) a.E;
    const size_t        width = (size_t) HC * E;
    float * const       red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const co    = a.x2 + (size_t) t * (size_t) (HC + HC * HC);
    const float * const post  = co;
    const float * const comb  = co + HC;
    const float * const bo_t  = a.x + (size_t) t * E;
    const float * const st_t  = a.state + (size_t) t * width;
    float * const       ro_t  = a.out + (size_t) t * width;
    float * const       fl_t  = a.out2 + (size_t) t * width;

    if (HC == 4 && (E & 3u) == 0u &&
        ((((uintptr_t) bo_t) | ((uintptr_t) st_t) | ((uintptr_t) ro_t) | ((uintptr_t) fl_t)) & 15u) == 0u) {
        const float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
        float       c[16];
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) c[k] = comb[k];
        const size_t E4 = E >> 2;
        float        sq = 0.0f;
        for (size_t e4 = (size_t) it.tid(); e4 < E4; e4 += (size_t) NT) {
            const size_t e   = e4 << 2;
            const q4f_w4 b4  = q4f_ld16(bo_t + e);
            const q4f_w4 r0  = q4f_ld16(st_t + e);
            const q4f_w4 r1  = q4f_ld16(st_t + E + e);
            const q4f_w4 r2  = q4f_ld16(st_t + 2u * E + e);
            const q4f_w4 r3  = q4f_ld16(st_t + 3u * E + e);
            q4f_w4       o0, o1, o2, o3;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float bv = q4_as_f32(b4.v[k]);
                const float s0 = q4_as_f32(r0.v[k]);
                const float s1 = q4_as_f32(r1.v[k]);
                const float s2 = q4_as_f32(r2.v[k]);
                const float s3 = q4_as_f32(r3.v[k]);
                const float d0 = q4_fma(c[3], s3, q4_fma(c[2], s2, q4_fma(c[1], s1, q4_fma(c[0], s0, bv * p0))));
                const float d1 = q4_fma(c[7], s3, q4_fma(c[6], s2, q4_fma(c[5], s1, q4_fma(c[4], s0, bv * p1))));
                const float d2 = q4_fma(c[11], s3, q4_fma(c[10], s2, q4_fma(c[9], s1, q4_fma(c[8], s0, bv * p2))));
                const float d3 = q4_fma(c[15], s3, q4_fma(c[14], s2, q4_fma(c[13], s1, q4_fma(c[12], s0, bv * p3))));
                o0.v[k] = q4_as_u32(d0);
                o1.v[k] = q4_as_u32(d1);
                o2.v[k] = q4_as_u32(d2);
                o3.v[k] = q4_as_u32(d3);
                sq = q4_fma(d0, d0, sq);
                sq = q4_fma(d1, d1, sq);
                sq = q4_fma(d2, d2, sq);
                sq = q4_fma(d3, d3, sq);
            }
            q4f_st16(ro_t + e, o0);
            q4f_st16(ro_t + E + e, o1);
            q4f_st16(ro_t + 2u * E + e, o2);
            q4f_st16(ro_t + 3u * E + e, o3);
        }
        const float sum = q4_block_sum16<NT>(it, sq, red);
        const float inv = 1.0f / q4_sqrtf(sum / (float) width + a.eps);
        for (size_t e4 = (size_t) it.tid(); e4 < E4; e4 += (size_t) NT) {
            const size_t e  = e4 << 2;
            const q4f_w4 u0 = q4f_ld16(ro_t + e);
            const q4f_w4 u1 = q4f_ld16(ro_t + E + e);
            const q4f_w4 u2 = q4f_ld16(ro_t + 2u * E + e);
            const q4f_w4 u3 = q4f_ld16(ro_t + 3u * E + e);
            q4f_w4       f0, f1, f2, f3;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                f0.v[k] = q4_as_u32(q4_as_f32(u0.v[k]) * inv);
                f1.v[k] = q4_as_u32(q4_as_f32(u1.v[k]) * inv);
                f2.v[k] = q4_as_u32(q4_as_f32(u2.v[k]) * inv);
                f3.v[k] = q4_as_u32(q4_as_f32(u3.v[k]) * inv);
            }
            q4f_st16(fl_t + e, f0);
            q4f_st16(fl_t + E + e, f1);
            q4f_st16(fl_t + 2u * E + e, f2);
            q4f_st16(fl_t + 3u * E + e, f3);
        }
        return;
    }

    float sq = 0.0f;
    for (size_t e = (size_t) it.tid(); e < E; e += (size_t) NT) {
        const float bo = bo_t[e];
        float       r_old[8];
        for (int32_t s = 0; s < HC; ++s) {
            r_old[s] = st_t[(size_t) s * E + e];
        }
        for (int32_t d = 0; d < HC; ++d) {
            float acc = bo * post[d];
            for (int32_t s = 0; s < HC; ++s) {
                acc = q4_fma(comb[d * HC + s], r_old[s], acc);
            }
            ro_t[(size_t) d * E + e] = acc;
            sq                       = q4_fma(acc, acc, sq);
        }
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum / (float) width + a.eps);
    for (size_t e = (size_t) it.tid(); e < E; e += (size_t) NT) {
        for (int32_t d = 0; d < HC; ++d) {
            const size_t idx = (size_t) d * E + e;
            fl_t[idx]        = ro_t[idx] * inv;
        }
    }
}

template <int NT>
Q4_DEV void q4k_glm53_hc_post_body(const q4_item & it, const q4a_glm53 a) {
    // Grid: (ceil(E / NT), T). Safe for in-place out == state.
    const int32_t t = it.by();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const size_t e = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (e >= (size_t) a.E) return;
    const int32_t HC = a.HC;
    const float * const co   = a.x2 + (size_t) t * (size_t) (HC + HC * HC);
    const float * const post = co;
    const float * const comb = co + HC;
    const float         bo   = a.x[(size_t) t * (size_t) a.E + e];
    const size_t        base = (size_t) t * (size_t) HC * (size_t) a.E + e;

    float r_old[8];
    for (int32_t s = 0; s < HC; ++s) {
        r_old[s] = a.state[base + (size_t) s * (size_t) a.E];
    }
    for (int32_t d = 0; d < HC; ++d) {
        float acc = bo * post[d];
        for (int32_t s = 0; s < HC; ++s) {
            acc = q4_fma(comb[d * HC + s], r_old[s], acc);
        }
        a.out[base + (size_t) d * (size_t) a.E] = acc;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_hc_mean_body(const q4_item & it, const q4a_glm53 a) {
    const int32_t t = it.by();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const size_t e = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (e >= (size_t) a.E) return;
    const size_t base = (size_t) t * (size_t) a.HC * (size_t) a.E + e;
    float acc = 0.0f;
    for (int32_t s = 0; s < a.HC; ++s) {
        acc += a.state[base + (size_t) s * (size_t) a.E];
    }
    a.out[(size_t) t * (size_t) a.E + e] = acc / (float) a.HC;
}

// -----------------------------------------------------------------------------
// 2. RMSNorm & LayerNorm
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_glm53_rms_norm_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    const int32_t t = it.bx();
    if (t >= a.T || a.E <= 0) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * src = a.x + (size_t) t * (size_t) a.E;
    float *       dst = a.out + (size_t) t * (size_t) a.E;
    float sq = 0.0f;
    for (int32_t i = it.tid(); i < a.E; i += NT) {
        const float v = src[i];
        sq = q4_fma(v, v, sq);
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum / (float) a.E + a.eps);
    for (int32_t i = it.tid(); i < a.E; i += NT) {
        const float w = (a.w != nullptr) ? a.w[i] : 1.0f;
        dst[i] = (src[i] * inv) * w;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_layer_norm_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    const int32_t t = it.bx();
    if (t >= a.T || a.E <= 0) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * src = a.x + (size_t) t * (size_t) a.E;
    float *       dst = a.out + (size_t) t * (size_t) a.E;
    float s1 = 0.0f;
    for (int32_t i = it.tid(); i < a.E; i += NT) s1 += src[i];
    const float mean = q4_block_sum16<NT>(it, s1, red) / (float) a.E;
    float s2 = 0.0f;
    for (int32_t i = it.tid(); i < a.E; i += NT) {
        const float d = src[i] - mean;
        s2 = q4_fma(d, d, s2);
    }
    const float var = q4_block_sum16<NT>(it, s2, red) / (float) a.E;
    const float inv = 1.0f / q4_sqrtf(var + a.eps);
    for (int32_t i = it.tid(); i < a.E; i += NT) {
        const float w = (a.w != nullptr) ? a.w[i] : 1.0f;
        const float b = (a.w2 != nullptr) ? a.w2[i] : 0.0f;
        dst[i] = q4_fma((src[i] - mean) * inv, w, b);
    }
}

// -----------------------------------------------------------------------------
// 3. KDA (Key-Decay Attention)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_glm53_kda_conv_silu_body(const q4_item & it, const q4a_glm53 a) {
    // One thread per channel c in [0, E); processes t = 0..T-1 sequentially and updates
    // persistent state[(CK-1), E] (oldest first). Weight layout: [CK, E] -> w[c * CK + tap].
    const int32_t CK = a.CK;
    if (CK <= 0 || CK > 8 || a.E <= 0 || a.T <= 0) return;
    const size_t c = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (c >= (size_t) a.E) return;
    const int32_t hist_n = CK - 1;
    float hist[8];
    for (int32_t k = 0; k < hist_n; ++k) {
        hist[k] = a.state[(size_t) k * (size_t) a.E + c];
    }
    float cw[8];
    for (int32_t k = 0; k < CK; ++k) {
        cw[k] = a.w[c * (size_t) CK + (size_t) k];
    }
    for (int32_t t = 0; t < a.T; ++t) {
        const float xv = a.x[(size_t) t * (size_t) a.E + c];
        float acc = 0.0f;
        for (int32_t k = 0; k < hist_n; ++k) {
            acc = q4_fma(hist[k], cw[k], acc);
        }
        acc = q4_fma(xv, cw[hist_n], acc);
        for (int32_t k = 0; k + 1 < hist_n; ++k) hist[k] = hist[k + 1];
        if (hist_n > 0) hist[hist_n - 1] = xv;
        a.out[(size_t) t * (size_t) a.E + c] = q4x_silu(acc);
    }
    for (int32_t k = 0; k < hist_n; ++k) {
        a.state[(size_t) k * (size_t) a.E + c] = hist[k];
    }
}

template <int NT>
Q4_DEV void q4k_glm53_kda_l2_heads_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H, T). In-place per-head L2 norm on out[T, H * DK] with eps = a.eps (1e-6f).
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.DK <= 0) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const row = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.DK;
    float sq = 0.0f;
    for (int32_t d = it.tid(); d < a.DK; d += NT) {
        const float v = row[d];
        sq = q4_fma(v, v, sq);
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum + a.eps);
    for (int32_t d = it.tid(); d < a.DK; d += NT) {
        row[d] *= inv;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_kda_conv3_l2_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H), Block: NT (128). Fuses depthwise conv1d+SiLU for Q, K, V plus in-register per-head L2 norm
    // for Q and K (bit-exact with sequential kda_conv_silu x3 + kda_l2_heads x2).
    // Inputs/outputs in-place: Q=a.out, K=a.out2, V=a.scores; weights: w_q=a.w, w_k=a.w2, w_v=a.x3;
    // rings: q_ring=a.state, k_ring=a.state2, v_ring=a.state3.
    const int32_t h  = it.bx();
    const int32_t CK = a.CK;
    const int32_t DK = a.DK;
    if (h >= a.H || CK <= 0 || CK > 8 || DK <= 0 || DK > NT || a.T <= 0) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int32_t d   = it.tid();
    const bool    act = (d < DK);
    const size_t  di  = (size_t) a.H * (size_t) DK;
    const size_t  c   = (size_t) h * (size_t) DK + (size_t) d;
    const int32_t hn  = CK - 1;

    float hq[8], hk[8], hv[8];
    float wq[8], wk[8], wv[8];
    if (act) {
        for (int32_t k = 0; k < hn; ++k) {
            const size_t ro = (size_t) k * di + c;
            hq[k] = a.state[ro];
            hk[k] = a.state2[ro];
            hv[k] = a.state3[ro];
        }
        const size_t wo = c * (size_t) CK;
        for (int32_t k = 0; k < CK; ++k) {
            wq[k] = a.w[wo + (size_t) k];
            wk[k] = a.w2[wo + (size_t) k];
            wv[k] = a.x3[wo + (size_t) k];
        }
    }

    for (int32_t t = 0; t < a.T; ++t) {
        const size_t off = (size_t) t * di + c;
        float qv = 0.0f, kv = 0.0f;
        if (act) {
            const float xq = a.out[off];
            const float xk = a.out2[off];
            const float xv = a.scores[off];
            float aq = 0.0f, ak = 0.0f, av = 0.0f;
            for (int32_t k = 0; k < hn; ++k) {
                aq = q4_fma(hq[k], wq[k], aq);
                ak = q4_fma(hk[k], wk[k], ak);
                av = q4_fma(hv[k], wv[k], av);
            }
            aq = q4_fma(xq, wq[hn], aq);
            ak = q4_fma(xk, wk[hn], ak);
            av = q4_fma(xv, wv[hn], av);
            for (int32_t k = 0; k + 1 < hn; ++k) {
                hq[k] = hq[k + 1];
                hk[k] = hk[k + 1];
                hv[k] = hv[k + 1];
            }
            if (hn > 0) {
                hq[hn - 1] = xq;
                hk[hn - 1] = xk;
                hv[hn - 1] = xv;
            }
            qv = q4x_silu(aq);
            kv = q4x_silu(ak);
            a.scores[off] = q4x_silu(av);
        }
        const float sum_q = q4_block_sum16<NT>(it, act ? (qv * qv) : 0.0f, red);
        const float inv_q = 1.0f / q4_sqrtf(sum_q + a.eps);
        if (act) a.out[off] = qv * inv_q;
        const float sum_k = q4_block_sum16<NT>(it, act ? (kv * kv) : 0.0f, red);
        const float inv_k = 1.0f / q4_sqrtf(sum_k + a.eps);
        if (act) a.out2[off] = kv * inv_k;
    }

    if (act) {
        for (int32_t k = 0; k < hn; ++k) {
            const size_t ro = (size_t) k * di + c;
            a.state[ro]  = hq[k];
            a.state2[ro] = hk[k];
            a.state3[ro] = hv[k];
        }
    }
}

template <int NT, int BT = 16>
Q4_DEV void q4k_glm53_kda_conv3_l2_pf_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H, ceil(T / BT)), Block: NT (128). 2D tiled causal depthwise conv1d+SiLU for Q, K, V plus
    // in-register per-head L2 norm for Q and K with disjoint inputs (x=Q_in, x2=K_in, x4=V_in) and outputs
    // (out=Q_out, out2=K_out, scores=V_out). BT=1 eliminates tap-shift register arrays and extra barriers on
    // AMD RDNA; BT=16 amortizes conv weight loads across 16 tokens on SYCL/CUDA. Bit-exact with kda_conv3_l2.
    const int32_t h  = it.bx();
    const int32_t t0 = it.by() * BT;
    const int32_t CK = a.CK;
    const int32_t DK = a.DK;
    if (h >= a.H || t0 >= a.T || CK <= 0 || CK > 8 || DK <= 0 || DK > NT) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int32_t d   = it.tid();
    const bool    act = (d < DK);
    const size_t  di  = (size_t) a.H * (size_t) DK;
    const size_t  c   = (size_t) h * (size_t) DK + (size_t) d;
    const int32_t hn  = CK - 1;

    if constexpr (BT == 1) {
        const size_t off = (size_t) t0 * di + c;
        float        qv = 0.0f, kv = 0.0f;
        if (act) {
            const size_t wo = c * (size_t) CK;
            float        aq = 0.0f, ak = 0.0f, av = 0.0f;
            for (int32_t k = 0; k < hn; ++k) {
                const int32_t src_t = t0 - hn + k;
                float         hq_k, hk_k, hv_k;
                if (src_t < 0) {
                    const size_t ro = (size_t) (hn + src_t) * di + c;
                    hq_k = a.state[ro];
                    hk_k = a.state2[ro];
                    hv_k = a.state3[ro];
                } else {
                    const size_t so = (size_t) src_t * di + c;
                    hq_k = a.x[so];
                    hk_k = a.x2[so];
                    hv_k = a.x4[so];
                }
                aq = q4_fma(hq_k, a.w[wo + (size_t) k], aq);
                ak = q4_fma(hk_k, a.w2[wo + (size_t) k], ak);
                av = q4_fma(hv_k, a.x3[wo + (size_t) k], av);
            }
            aq            = q4_fma(a.x[off], a.w[wo + (size_t) hn], aq);
            ak            = q4_fma(a.x2[off], a.w2[wo + (size_t) hn], ak);
            av            = q4_fma(a.x4[off], a.x3[wo + (size_t) hn], av);
            qv            = q4x_silu(aq);
            kv            = q4x_silu(ak);
            a.scores[off] = q4x_silu(av);
        }
        const float sum_q = q4_block_sum16<NT>(it, act ? (qv * qv) : 0.0f, red);
        const float inv_q = 1.0f / q4_sqrtf(sum_q + a.eps);
        if (act) a.out[off] = qv * inv_q;
        const float sum_k = q4_block_sum16<NT>(it, act ? (kv * kv) : 0.0f, red);
        const float inv_k = 1.0f / q4_sqrtf(sum_k + a.eps);
        if (act) a.out2[off] = kv * inv_k;
        return;
    }

    const int32_t t1 = (t0 + BT < a.T) ? (t0 + BT) : a.T;
    float         hq[8], hk[8], hv[8];
    float         wq[8], wk[8], wv[8];
    if (act) {
        for (int32_t k = 0; k < hn; ++k) {
            const int32_t src_t = t0 - hn + k;
            if (src_t < 0) {
                const size_t ro = (size_t) (hn + src_t) * di + c;
                hq[k] = a.state[ro];
                hk[k] = a.state2[ro];
                hv[k] = a.state3[ro];
            } else {
                const size_t so = (size_t) src_t * di + c;
                hq[k] = a.x[so];
                hk[k] = a.x2[so];
                hv[k] = a.x4[so];
            }
        }
        const size_t wo = c * (size_t) CK;
        for (int32_t k = 0; k < CK; ++k) {
            wq[k] = a.w[wo + (size_t) k];
            wk[k] = a.w2[wo + (size_t) k];
            wv[k] = a.x3[wo + (size_t) k];
        }
    }

    for (int32_t t = t0; t < t1; ++t) {
        const size_t off = (size_t) t * di + c;
        float        qv = 0.0f, kv = 0.0f;
        if (act) {
            const float xq = a.x[off];
            const float xk = a.x2[off];
            const float xv = a.x4[off];
            float       aq = 0.0f, ak = 0.0f, av = 0.0f;
            for (int32_t k = 0; k < hn; ++k) {
                aq = q4_fma(hq[k], wq[k], aq);
                ak = q4_fma(hk[k], wk[k], ak);
                av = q4_fma(hv[k], wv[k], av);
            }
            aq = q4_fma(xq, wq[hn], aq);
            ak = q4_fma(xk, wk[hn], ak);
            av = q4_fma(xv, wv[hn], av);
            for (int32_t k = 0; k + 1 < hn; ++k) {
                hq[k] = hq[k + 1];
                hk[k] = hk[k + 1];
                hv[k] = hv[k + 1];
            }
            if (hn > 0) {
                hq[hn - 1] = xq;
                hk[hn - 1] = xk;
                hv[hn - 1] = xv;
            }
            qv            = q4x_silu(aq);
            kv            = q4x_silu(ak);
            a.scores[off] = q4x_silu(av);
        }
        const float sum_q = q4_block_sum16<NT>(it, act ? (qv * qv) : 0.0f, red);
        const float inv_q = 1.0f / q4_sqrtf(sum_q + a.eps);
        if (act) a.out[off] = qv * inv_q;
        const float sum_k = q4_block_sum16<NT>(it, act ? (kv * kv) : 0.0f, red);
        const float inv_k = 1.0f / q4_sqrtf(sum_k + a.eps);
        if (act) a.out2[off] = kv * inv_k;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_kda_conv3_ring_tail_body(const q4_item & it, const q4a_glm53 a) {
    // Grid: (ceil(H*DK / NT)), Block: NT. Updates persistent Q/K/V conv rings from the tail of (x, x2, x4).
    const int32_t hn = a.CK - 1;
    if (hn <= 0 || hn > 7 || a.H <= 0 || a.DK <= 0 || a.T <= 0) return;
    const size_t di = (size_t) a.H * (size_t) a.DK;
    const size_t c  = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (c >= di) return;
    float tq[8], tk[8], tv[8];
    for (int32_t k = 0; k < hn; ++k) {
        const int32_t src_t = a.T - hn + k;
        if (src_t < 0) {
            const size_t ro = (size_t) (hn + src_t) * di + c;
            tq[k] = a.state[ro];
            tk[k] = a.state2[ro];
            tv[k] = a.state3[ro];
        } else {
            const size_t so = (size_t) src_t * di + c;
            tq[k] = a.x[so];
            tk[k] = a.x2[so];
            tv[k] = a.x4[so];
        }
    }
    for (int32_t k = 0; k < hn; ++k) {
        const size_t ro = (size_t) k * di + c;
        a.state[ro]  = tq[k];
        a.state2[ro] = tk[k];
        a.state3[ro] = tv[k];
    }
}

template <int NT>
Q4_DEV void q4k_glm53_kda_gate_body(const q4_item & it, const q4a_glm53 a) {
    // g1[t, h, d] = kda_lb * sigmoid(-(x[t, h*DK+d] + dt_bias[h*DK+d]) * ssm_a[h]).
    // Also computes beta[t, h] = sigmoid(x2[t, h]) if x2 & out2 are set.
    if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
    const size_t di    = (size_t) a.H * (size_t) a.DK;
    const size_t total = (size_t) a.T * di;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx < total) {
        const size_t col = idx % di;
        const size_t h   = col / (size_t) a.DK;
        const float  dt  = (a.w != nullptr) ? a.w[col] : 0.0f;
        const float  v   = a.x[idx] + dt;
        a.out[idx]       = a.kda_lb * q4x_sigmoid(-v * a.w2[h]);
    }
    if (a.x2 != nullptr && a.out2 != nullptr) {
        const size_t btot = (size_t) a.T * (size_t) a.H;
        if (idx < btot) {
            a.out2[idx] = q4x_sigmoid(a.x2[idx]);
        }
    }
}

template <int NT>
Q4_DEV void q4k_glm53_kda_recurrence_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H). Each block owns head h and loops sequentially over t = 0..T-1.
    // State layout: state[h, i, j] at state[(h * DK + i) * DK + j], where i=key axis, j=val axis.
    // Threads own value columns j = tid, tid + NT, ... (coalesced access along j).
    const int32_t h = it.bx();
    if (h >= a.H || a.DK <= 0 || a.T <= 0) return;
    const int32_t DK    = a.DK;
    const size_t  di    = (size_t) a.H * (size_t) DK;
    float * const s_q   = q4_lds_take<float>(lds, (size_t) DK);
    float * const s_k   = q4_lds_take<float>(lds, (size_t) DK);
    float * const s_eg  = q4_lds_take<float>(lds, (size_t) DK);
    float * const S_h   = a.state + (size_t) h * (size_t) DK * (size_t) DK;
    const float   scale = 1.0f / q4_sqrtf((float) DK);

    for (int32_t t = 0; t < a.T; ++t) {
        const size_t off = (size_t) t * di + (size_t) h * (size_t) DK;
        for (int32_t i = it.tid(); i < DK; i += NT) {
            s_q[i]  = a.x[off + (size_t) i];
            s_k[i]  = a.x2[off + (size_t) i];
            s_eg[i] = q4x_expf(a.x4[off + (size_t) i]);
        }
        q4_sync(it);

        const float beta_h = a.x5[(size_t) t * (size_t) a.H + (size_t) h];
        for (int32_t j = it.tid(); j < DK; j += NT) {
            // Pass 1: decay KEY axis (row i) in registers and compute u_j = sum_i (S[i, j] * eg[i]) * k[i].
            float u = 0.0f;
            for (int32_t i = 0; i < DK; ++i) {
                const float s = S_h[(size_t) i * (size_t) DK + (size_t) j] * s_eg[i];
                u = q4_fma(s, s_k[i], u);
            }
            const float delta = (a.x3[off + (size_t) j] - u) * beta_h;
            // Pass 2: single write of decayed + rank-1 updated S[i, j] and compute o_j = (sum_i S[i, j] * q[i]) * scale.
            float o = 0.0f;
            for (int32_t i = 0; i < DK; ++i) {
                const float s_dec = S_h[(size_t) i * (size_t) DK + (size_t) j] * s_eg[i];
                const float s = q4_fma(s_k[i], delta, s_dec);
                S_h[(size_t) i * (size_t) DK + (size_t) j] = s;
                o = q4_fma(s, s_q[i], o);
            }
            a.out[off + (size_t) j] = o * scale;
        }
        q4_sync(it);
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_SYCL)) && !defined(Q4_GPU_EMU)
constexpr int q4k_glm53_kda_wy_nt = 256;
constexpr int q4k_glm53_kda_wy_bv = 16;
constexpr int q4k_glm53_kda_wy_bc = 8;

// Chunked register-tiled KDA recurrence for CUDA/HIP (H41k):
// Grid: (H, DK_T / BV, 1), Block: (NT = BV * 16).
// Each 16-lane sub-group owns one value column j and keeps all DK_T state rows in
// DK_T / 16 scalar registers across all T tokens (1 coalesced load + 1 coalesced store
// of S_h per prefill call instead of 2 reads + 1 write per token). Tokens are staged in
// chunks of BC in LDS to amortize global q/k/g1/v/beta reads with 0B register spills.
template <int NT, int DK_T, int BV, int BC>
Q4_DEV void q4k_glm53_kda_recurrence_wy_chunk_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == BV * 16, "q4k_glm53_kda_recurrence_wy_chunk_body: NT must equal BV * 16");
    static_assert((DK_T & 15) == 0 && DK_T > 0, "q4k_glm53_kda_recurrence_wy_chunk_body: DK_T must be multiple of 16");
    static_assert(BC * BV <= NT, "q4k_glm53_kda_recurrence_wy_chunk_body: BC * BV must fit in NT");

    const int32_t h      = it.bx();
    const int32_t j_base = it.by() * BV;
    if (h >= a.H || j_base >= DK_T || a.T <= 0) return;

    const int32_t tid   = it.tid();
    const int32_t sg    = tid >> 4;
    const int32_t l16   = tid & 15;
    constexpr int ROWS  = DK_T / 16;
    constexpr int STRD  = BV + 1;  // +1 pad avoids shared-memory bank conflicts on transpose
    const size_t  di    = (size_t) a.H * (size_t) DK_T;
    float * const S_h   = a.state + (size_t) h * (size_t) DK_T * (size_t) DK_T;
    const float   scale = 1.0f / q4_sqrtf((float) DK_T);

    // Phase A: coalesced load of S_h[0..DK_T-1, j_base..j_base+BV-1] into registers via LDS.
    float * const s_tile = reinterpret_cast<float *>(lds);
    for (int32_t p = tid; p < DK_T * BV; p += NT) {
        const int32_t i  = p / BV;
        const int32_t jl = p % BV;
        s_tile[i * STRD + jl] = S_h[(size_t) i * (size_t) DK_T + (size_t) (j_base + jl)];
    }
    q4_sync(it);

    float s[ROWS];
    Q4_UNROLL
    for (int r = 0; r < ROWS; ++r) {
        s[r] = s_tile[(l16 + r * 16) * STRD + sg];
    }
    q4_sync(it);

    // Phase B: stage chunks of BC tokens in LDS and evolve register-resident S_h across all T tokens.
    unsigned char * lds_b = lds;
    float * const   s_q    = q4_lds_take<float>(lds_b, (size_t) BC * (size_t) DK_T);
    float * const   s_k    = q4_lds_take<float>(lds_b, (size_t) BC * (size_t) DK_T);
    float * const   s_eg   = q4_lds_take<float>(lds_b, (size_t) BC * (size_t) DK_T);
    float * const   s_v    = q4_lds_take<float>(lds_b, (size_t) BC * (size_t) BV);
    float * const   s_beta = q4_lds_take<float>(lds_b, (size_t) BC);

    for (int32_t t0 = 0; t0 < a.T; t0 += BC) {
        const int32_t tc = (a.T - t0 < BC) ? (a.T - t0) : BC;
        for (int32_t p = tid; p < tc * DK_T; p += NT) {
            const int32_t c   = p / DK_T;
            const int32_t i   = p % DK_T;
            const size_t  off = (size_t) (t0 + c) * di + (size_t) h * (size_t) DK_T + (size_t) i;
            s_q[p]  = a.x[off];
            s_k[p]  = a.x2[off];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            s_eg[p] = exp2f(a.x4[off] * 1.44269504088896340736f);
#else
            s_eg[p] = q4x_expf(a.x4[off]);
#endif
        }
        if (tid < tc * BV) {
            const int32_t c   = tid / BV;
            const int32_t jl  = tid % BV;
            const size_t  off = (size_t) (t0 + c) * di + (size_t) h * (size_t) DK_T + (size_t) (j_base + jl);
            s_v[tid] = a.x3[off];
        }
        if (tid < tc) {
            s_beta[tid] = a.x5[(size_t) (t0 + tid) * (size_t) a.H + (size_t) h];
        }
        q4_sync(it);

        for (int32_t c = 0; c < tc; ++c) {
            const float * const qc  = s_q  + c * DK_T;
            const float * const kc  = s_k  + c * DK_T;
            const float * const egc = s_eg + c * DK_T;

            float u = 0.0f;
            Q4_UNROLL
            for (int r = 0; r < ROWS; ++r) {
                const int32_t i  = l16 + r * 16;
                const float   sd = s[r] * egc[i];
                s[r] = sd;
                u    = q4_fma(sd, kc[i], u);
            }
            u += q4_shfl_xor(it, u, 8);
            u += q4_shfl_xor(it, u, 4);
            u += q4_shfl_xor(it, u, 2);
            u += q4_shfl_xor(it, u, 1);

            const float delta = (s_v[c * BV + sg] - u) * s_beta[c];

            float o = 0.0f;
            Q4_UNROLL
            for (int r = 0; r < ROWS; ++r) {
                const int32_t i    = l16 + r * 16;
                const float   snew = q4_fma(kc[i], delta, s[r]);
                s[r] = snew;
                o    = q4_fma(snew, qc[i], o);
            }
            o += q4_shfl_xor(it, o, 8);
            o += q4_shfl_xor(it, o, 4);
            o += q4_shfl_xor(it, o, 2);
            o += q4_shfl_xor(it, o, 1);

            if (l16 == 0) {
                const size_t ooff = (size_t) (t0 + c) * di + (size_t) h * (size_t) DK_T + (size_t) (j_base + sg);
                a.out[ooff] = o * scale;
            }
        }
        q4_sync(it);
    }

    // Phase C: coalesced store of updated S_h[0..DK_T-1, j_base..j_base+BV-1] back to global memory.
    Q4_UNROLL
    for (int r = 0; r < ROWS; ++r) {
        s_tile[(l16 + r * 16) * STRD + sg] = s[r];
    }
    q4_sync(it);
    for (int32_t p = tid; p < DK_T * BV; p += NT) {
        const int32_t i  = p / BV;
        const int32_t jl = p % BV;
        S_h[(size_t) i * (size_t) DK_T + (size_t) (j_base + jl)] = s_tile[i * STRD + jl];
    }
}
#endif

template <int NT>
Q4_DEV void q4k_glm53_kda_out_gate_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H, T). Per-head RMSNorm(x, w[DK], eps) * sigmoid(x2) (sigmoid, NOT silu!).
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.DK <= 0) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const size_t  off = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.DK;
    const float * src = a.x + off;
    const float * g2  = a.x2 + off;
    float *       dst = a.out + off;
    float sq = 0.0f;
    for (int32_t d = it.tid(); d < a.DK; d += NT) {
        const float v = src[d];
        sq = q4_fma(v, v, sq);
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum / (float) a.DK + a.eps);
    for (int32_t d = it.tid(); d < a.DK; d += NT) {
        const float wn = (a.w != nullptr) ? a.w[d] : 1.0f;
        dst[d] = ((src[d] * inv) * wn) * q4x_sigmoid(g2[d]);
    }
}

// -----------------------------------------------------------------------------
// 4. DSA Indexer + NoPE Absorbed-MLA Attention
// -----------------------------------------------------------------------------

Q4_HD size_t q4glm_idx_i8_stride(int32_t dim) {
    return (dim > 0) ? (((size_t) dim + 2u + 3u) & ~(size_t) 3u) : 0u;
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_cache_append_body(const q4_item & it, const q4a_glm53 a) {
    if (a.T <= 0 || a.kv_cap <= 0) return;
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const size_t idx    = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    const size_t lat_n  = (a.KVR > 0 && a.x != nullptr && a.state != nullptr) ? ((size_t) a.T * (size_t) a.KVR) : 0u;
    const size_t idx_n  = (a.ID > 0 && a.x2 != nullptr && (a.state2 != nullptr || a.state3 != nullptr))
                              ? ((size_t) a.T * (size_t) a.ID)
                              : 0u;
    if (idx < lat_n) {
        const int32_t t   = (int32_t) (idx / (size_t) a.KVR);
        const size_t  col = idx % (size_t) a.KVR;
        const int32_t pos = pos0 + t;
        if (pos >= 0 && pos < a.kv_cap) {
            if (a.kv_fmt == 1) {
                uint16_t * const dst16 = reinterpret_cast<uint16_t *>(a.state);
                dst16[(size_t) pos * (size_t) a.KVR + col] = q4_f32_to_f16(a.x[idx]);
            } else {
                a.state[(size_t) pos * (size_t) a.KVR + col] = a.x[idx];
            }
        }
    }
    if (idx < idx_n) {
        const int32_t t   = (int32_t) (idx / (size_t) a.ID);
        const size_t  col = idx % (size_t) a.ID;
        const int32_t pos = pos0 + t;
        if (pos >= 0 && pos < a.kv_cap) {
            if (a.idx_fmt == 0 && a.state2 != nullptr) {
                a.state2[(size_t) pos * (size_t) a.ID + col] = a.x2[idx];
            }
            if (a.x3 != nullptr && a.state3 != nullptr) {
                a.state3[(size_t) pos * (size_t) a.ID + col] = a.x3[idx];
            }
        }
    }
}

// Block-per-row symmetric int8 + FP16-scale encoder for GLM-5.3 indexer keys (grid: T, block: NT=64).
template <int NT>
Q4_DEV void q4k_glm53_dsa_ik_quant_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_glm53_dsa_ik_quant_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.ID <= 0 || a.kv_cap <= 0 || a.x2 == nullptr || a.state2 == nullptr) return;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t pos  = pos0 + t;
    if (pos < 0 || pos >= a.kv_cap) return;

    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const src = a.x2 + (size_t) t * (size_t) a.ID;

    float local_amax = 0.0f;
    for (int32_t e = it.tid(); e < a.ID; e += NT) {
        const float v = src[e];
        if (v == v && q4_fabsf(v) < 3.402823466e+38f) {
            const float av = q4_fabsf(v);
            if (av > local_amax) local_amax = av;
        }
    }
    const float amax = q4_block_max<NT>(it, local_amax, red);
    q4_sync(it);

    const uint16_t sf16    = q4_f32_to_f16(amax * (1.0f / 127.0f));
    const float    s       = q4_f16_to_f32(sf16);
    const float    inv_s   = (s > 0.0f && s == s && s < 3.402823466e+38f) ? (1.0f / s) : 0.0f;
    const size_t   stride  = q4glm_idx_i8_stride(a.ID);
    uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.state2) + (size_t) pos * stride;

    for (int32_t e = it.tid(); e < a.ID; e += NT) {
        const float raw = src[e];
        const float val = (raw == raw && q4_fabsf(raw) < 3.402823466e+38f) ? raw : 0.0f;
        float qf = (inv_s > 0.0f) ? q4x_roundf(val * inv_s) : 0.0f;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        dst_u8[e] = (uint8_t) (int8_t) (int32_t) qf;
    }
    if (it.tid() == 0) {
        dst_u8[a.ID]     = (uint8_t) (sf16 & 0xffu);
        dst_u8[a.ID + 1] = (uint8_t) ((sf16 >> 8) & 0xffu);
        for (size_t p_pad = (size_t) a.ID + 2u; p_pad < stride; ++p_pad) {
            dst_u8[p_pad] = 0u;
        }
    }
}

// Block-per-pool softmax pool + symmetric int8 + FP16-scale quantize (grid: n_pools or 1, block: NT=64).
template <int NT>
Q4_DEV void q4k_glm53_dsa_pool_i8_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_glm53_dsa_pool_i8_body: NT multiple of 64");
    if (a.ID <= 0 || a.KPOOL <= 0 || a.KPOOL > 16) return;
    int32_t p = 0;
    if (a.d_pos != nullptr) {
        const int32_t pos0 = a.d_pos[0];
        const int32_t tc   = (a.T > 1) ? a.T : 1;
        if (pos0 < 0) return;
        const int32_t g0 = pos0 / a.KPOOL;
        const int32_t g1 = (pos0 + tc) / a.KPOOL;
        p = g0 + it.bx();
        if (p >= g1) return;
    } else {
        if (it.bx() >= a.n_pools) return;
        p = a.g0 + it.bx();
    }

    float * const buf = q4_lds_take<float>(lds, (size_t) a.ID);
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const size_t stride = q4glm_idx_i8_stride(a.ID);
    const uint8_t * const ik_u8 = reinterpret_cast<const uint8_t *>(a.state2);

    float scales[16];
    for (int32_t m = 0; m < a.KPOOL; ++m) {
        const int32_t row = p * a.KPOOL + m;
        const uint8_t * const rptr = ik_u8 + (size_t) row * stride;
        const uint16_t sf16 = (uint16_t) rptr[a.ID] | ((uint16_t) rptr[a.ID + 1] << 8);
        scales[m] = q4_f16_to_f32(sf16);
    }

    float local_amax = 0.0f;
    for (int32_t e = it.tid(); e < a.ID; e += NT) {
        float lg[16];
        float mx = -3.402823466e+38f;
        for (int32_t m = 0; m < a.KPOOL; ++m) {
            const int32_t row = p * a.KPOOL + m;
            float v = a.state3[(size_t) row * (size_t) a.ID + (size_t) e];
            if (a.w != nullptr) v += a.w[(size_t) m * (size_t) a.ID + (size_t) e];
            if (!(v == v)) v = 0.0f;
            lg[m] = v;
            if (v > mx) mx = v;
        }
        float denom = 0.0f;
        for (int32_t m = 0; m < a.KPOOL; ++m) {
            const float ev = q4x_expf(lg[m] - mx);
            lg[m] = ev;
            denom += ev;
        }
        const float inv = (denom > 0.0f) ? (1.0f / denom) : (1.0f / (float) a.KPOOL);
        float acc = 0.0f;
        for (int32_t m = 0; m < a.KPOOL; ++m) {
            const int32_t row = p * a.KPOOL + m;
            const uint8_t * const rptr = ik_u8 + (size_t) row * stride;
            const float kv = (float) (int8_t) rptr[e] * scales[m];
            acc = q4_fma(lg[m] * inv, kv, acc);
        }
        const float val = (acc == acc && q4_fabsf(acc) < 3.402823466e+38f) ? acc : 0.0f;
        buf[e] = val;
        const float av = q4_fabsf(val);
        if (av > local_amax) local_amax = av;
    }
    const float amax = q4_block_max<NT>(it, local_amax, red);
    q4_sync(it);

    const uint16_t sf16    = q4_f32_to_f16(amax * (1.0f / 127.0f));
    const float    s       = q4_f16_to_f32(sf16);
    const float    inv_s   = (s > 0.0f && s == s && s < 3.402823466e+38f) ? (1.0f / s) : 0.0f;
    uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) p * stride;

    for (int32_t e = it.tid(); e < a.ID; e += NT) {
        float qf = (inv_s > 0.0f) ? q4x_roundf(buf[e] * inv_s) : 0.0f;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        dst_u8[e] = (uint8_t) (int8_t) (int32_t) qf;
    }
    if (it.tid() == 0) {
        dst_u8[a.ID]     = (uint8_t) (sf16 & 0xffu);
        dst_u8[a.ID + 1] = (uint8_t) ((sf16 >> 8) & 0xffu);
        for (size_t p_pad = (size_t) a.ID + 2u; p_pad < stride; ++p_pad) {
            dst_u8[p_pad] = 0u;
        }
    }
}

// Standalone symmetric int8 + FP16-scale dequantization kernel: x (T rows int8+FP16) -> out (T * ID floats).
template <int NT>
Q4_DEV void q4k_glm53_idx_dequant_body(const q4_item & it, const q4a_glm53 a) {
    if (a.T <= 0 || a.ID <= 0 || a.x == nullptr || a.out == nullptr) return;
    const size_t total = (size_t) a.T * (size_t) a.ID;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    const size_t t      = idx / (size_t) a.ID;
    const size_t e      = idx % (size_t) a.ID;
    const size_t stride = q4glm_idx_i8_stride(a.ID);
    const uint8_t * const row = reinterpret_cast<const uint8_t *>(a.x) + t * stride;
    const uint16_t sf16 = (uint16_t) row[a.ID] | ((uint16_t) row[a.ID + 1] << 8);
    const float    s    = q4_f16_to_f32(sf16);
    a.out[idx] = (float) (int8_t) row[e] * s;
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_pool_body(const q4_item & it, const q4a_glm53 a) {
    // Per-key-dim softmax over KPOOL members: logits[m] = ig[p*KPOOL+m, e] + ape[m*ID + e].
    // Graph-captured T=1 mode (d_pos != nullptr): computes only the newly completed pool when (pos+1) % KPOOL == 0.
    if (a.ID <= 0 || a.KPOOL <= 0 || a.KPOOL > 16) return;
    int32_t p = 0;
    int32_t e = 0;
    if (a.d_pos != nullptr) {
        const int32_t pos0 = a.d_pos[0];
        const int32_t tc   = (a.T > 1) ? a.T : 1;
        if (pos0 < 0) return;
        const int32_t g0 = pos0 / a.KPOOL;
        const int32_t g1 = (pos0 + tc) / a.KPOOL;
        p = g0 + it.by();
        if (p >= g1) return;
        e = it.bx() * NT + it.tid();
        if (e >= a.ID) return;
    } else {
        if (a.n_pools <= 0) return;
        const size_t total = (size_t) a.n_pools * (size_t) a.ID;
        const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
        if (idx >= total) return;
        p = a.g0 + (int32_t) (idx / (size_t) a.ID);
        e = (int32_t) (idx % (size_t) a.ID);
    }

    float lg[16];
    float mx = -3.402823466e+38f;
    for (int32_t m = 0; m < a.KPOOL; ++m) {
        const int32_t row = p * a.KPOOL + m;
        float v = a.state3[(size_t) row * (size_t) a.ID + (size_t) e];
        if (a.w != nullptr) v += a.w[(size_t) m * (size_t) a.ID + (size_t) e];
        if (!(v == v)) v = 0.0f;
        lg[m] = v;
        if (v > mx) mx = v;
    }
    float denom = 0.0f;
    for (int32_t m = 0; m < a.KPOOL; ++m) {
        const float ev = q4x_expf(lg[m] - mx);
        lg[m] = ev;
        denom += ev;
    }
    const float inv = (denom > 0.0f) ? (1.0f / denom) : (1.0f / (float) a.KPOOL);
    float acc = 0.0f;
    for (int32_t m = 0; m < a.KPOOL; ++m) {
        const int32_t row = p * a.KPOOL + m;
        acc = q4_fma(lg[m] * inv, a.state2[(size_t) row * (size_t) a.ID + (size_t) e], acc);
    }
    a.out[(size_t) p * (size_t) a.ID + (size_t) e] = acc;
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_score_body(const q4_item & it, const q4a_glm53 a) {
    // Grid: (ceil(n_pools / NT), T). score[t, p] = sum_ih max(0, dot(iq[t, ih], pool_k[p])) * (iw[t, ih] * scale).
    const int32_t t = it.by();
    if (t >= a.T || a.n_pools <= 0 || a.IH <= 0 || a.ID <= 0) return;
    const int32_t p = it.bx() * NT + it.tid();
    if (p >= a.n_pools) return;
    if (a.d_pos != nullptr && a.KPOOL > 0) {
        const int32_t pos   = a.d_pos[0] + t;
        const int32_t n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
        if (p >= n_vis) {
            a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = -3.402823466e+38f;
            return;
        }
    }
    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) (a.ID * a.IH)));
    const float * const iq_t = a.x + (size_t) t * (size_t) a.IH * (size_t) a.ID;
    const float * const iw_t = a.x2 + (size_t) t * (size_t) a.IH;

    if (a.idx_fmt == 1) {
        const size_t stride = q4glm_idx_i8_stride(a.ID);
        const uint8_t * const row = reinterpret_cast<const uint8_t *>(a.x3) + (size_t) p * stride;
        const uint16_t sf16 = (uint16_t) row[a.ID] | ((uint16_t) row[a.ID + 1] << 8);
        const float    ks   = q4_f16_to_f32(sf16);
        float acc = 0.0f;
        for (int32_t ih = 0; ih < a.IH; ++ih) {
            const float * const iq_h = iq_t + (size_t) ih * (size_t) a.ID;
            float dot = 0.0f;
            for (int32_t e = 0; e < a.ID; ++e) {
                dot = q4_fma(iq_h[e], (float) (int8_t) row[e], dot);
            }
            dot *= ks;
            if (dot > 0.0f) {
                acc = q4_fma(dot, iw_t[ih] * scale, acc);
            }
        }
        a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = acc;
        return;
    }

    const float * const pk_p = a.x3 + (size_t) p * (size_t) a.ID;

    float acc = 0.0f;
    for (int32_t ih = 0; ih < a.IH; ++ih) {
        const float * const iq_h = iq_t + (size_t) ih * (size_t) a.ID;
        float dot = 0.0f;
        for (int32_t e = 0; e < a.ID; ++e) {
            dot = q4_fma(iq_h[e], pk_p[e], dot);
        }
        if (dot > 0.0f) {
            acc = q4_fma(dot, iw_t[ih] * scale, acc);
        }
    }
    a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = acc;
}

// Block-per-pool BIT-EXACT parallel DSA indexer scoring for T >= 1 decode/verify (ID <= 256, IH <= 64).
// Grid: (n_pools, T), block: 64 (1 thread per head ih computes exact sequential e=0..ID-1 dot against LDS pk_lds,
// then tid 0 accumulates heads 0..IH-1 in exact order -> bit-for-bit identical to q4k_glm53_dsa_score_body!).
template <int NT>
Q4_DEV void q4k_glm53_dsa_score_fast_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 64, "q4k_glm53_dsa_score_fast_body: NT is 64");
    const int32_t p = it.bx();
    const int32_t t = it.by();
    if (p >= a.n_pools || t >= a.T || a.IH <= 0 || a.ID <= 0) return;
    if (a.d_pos != nullptr && a.KPOOL > 0) {
        const int32_t pos   = a.d_pos[0] + t;
        const int32_t n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
        if (p >= n_vis) {
            if (it.tid() == 0) a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = -3.402823466e+38f;
            return;
        }
    }
    float * const pk_lds = q4_lds_take<float>(lds, (size_t) a.ID);
    float * const h_lds  = q4_lds_take<float>(lds, 64u);
    float         ks     = 1.0f;
    if (a.idx_fmt == 1) {
        const size_t stride = q4glm_idx_i8_stride(a.ID);
        const uint8_t * const row = reinterpret_cast<const uint8_t *>(a.x3) + (size_t) p * stride;
        const uint16_t sf16 = (uint16_t) row[a.ID] | ((uint16_t) row[a.ID + 1] << 8);
        ks = q4_f16_to_f32(sf16);
        for (int32_t e = it.tid(); e < a.ID; e += NT) {
            pk_lds[e] = (float) (int8_t) row[e];
        }
    } else {
        const float * const pk_p = a.x3 + (size_t) p * (size_t) a.ID;
        for (int32_t e = it.tid(); e < a.ID; e += NT) {
            pk_lds[e] = pk_p[e];
        }
    }
    q4_sync(it);

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) (a.ID * a.IH)));
    const int32_t ih    = it.tid();
    float         dot   = 0.0f;
    if (ih < a.IH) {
        const float * const iq_h = a.x + ((size_t) t * (size_t) a.IH + (size_t) ih) * (size_t) a.ID;
        for (int32_t e = 0; e < a.ID; ++e) {
            dot = q4_fma(iq_h[e], pk_lds[e], dot);
        }
        if (a.idx_fmt == 1) dot *= ks;
        h_lds[ih] = dot;
    }
    q4_sync(it);

    if (it.tid() == 0) {
        const float * const iw_t = a.x2 + (size_t) t * (size_t) a.IH;
        float acc = 0.0f;
        for (int32_t h = 0; h < a.IH; ++h) {
            const float d = h_lds[h];
            if (d > 0.0f) {
                acc = q4_fma(d, iw_t[h] * scale, acc);
            }
        }
        a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = acc;
    }
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_select_body(const q4_item & it, const q4a_glm53 a) {
    // Grid: (T). Stable descending rank over visible pools 0..n_vis-1 (NaN -> -max, lower index wins ties),
    // expands top_pools into KPOOL cells, appends incomplete tail cells if select_tail != 0, pads -1.
    const int32_t t = it.bx();
    if (t >= a.T || a.KPOOL <= 0 || a.n_sel <= 0) return;
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t pos   = pos0 + t;
    const int32_t n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
    const int32_t vis   = (n_vis < a.n_pools) ? n_vis : a.n_pools;
    int32_t * const row = a.sel_idx + (size_t) t * (size_t) a.n_sel;

    for (int32_t s = it.tid(); s < a.n_sel; s += NT) {
        row[s] = -1;
    }
    q4_sync(it);

    const float * const sc_t = a.scores + (size_t) t * (size_t) a.n_pools;
    for (int32_t p = it.tid(); p < vis; p += NT) {
        float v = sc_t[p];
        if (!(v == v)) v = -3.402823466e+38f;
        int32_t rank = 0;
        for (int32_t q = 0; q < vis; ++q) {
            float u = sc_t[q];
            if (!(u == u)) u = -3.402823466e+38f;
            rank += (u > v) ? 1 : 0;
            rank += (q < p && u == v) ? 1 : 0;
        }
        if (rank < a.top_pools) {
            for (int32_t m = 0; m < a.KPOOL; ++m) {
                const int32_t slot = rank * a.KPOOL + m;
                if (slot < a.n_sel) row[slot] = p * a.KPOOL + m;
            }
        }
    }
    if (a.select_tail != 0 && it.tid() == 0) {
        for (int32_t m = 0; m < a.KPOOL - 1; ++m) {
            const int32_t cell = n_vis * a.KPOOL + m;
            const int32_t slot = a.top_pools * a.KPOOL + m;
            if (cell <= pos && slot < a.n_sel) {
                row[slot] = cell;
            }
        }
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_SYCL)) && !defined(Q4_GPU_EMU)
Q4_DEV uint32_t q4glm_lds_atomic_add_u32(uint32_t * p, uint32_t v) {
#if defined(Q4_GPU_SYCL)
    auto lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        ar(*lp);
    return ar.fetch_add(v);
#else
    return atomicAdd(p, v);
#endif
}

Q4_HD constexpr size_t q4a_glm53_dsa_select_fast_lds() {
    // sm_hist[2048] + sm_k[512] + sm_p[512] + sm_grp[16] + sm_meta[8] = 3096 * 4 = 12,384 B (16B aligned).
    return (2048u + 512u + 512u + 16u + 8u) * sizeof(uint32_t);
}

// Exact O(vis) 3-pass radix top-K pool selection + deterministic ascending-pool tie-break + 512-wide SMEM bitonic sort.
// Bit-identical to q4k_glm53_dsa_select_body for all top_pools <= 512 (replaces O(vis^2) quadratic scan).
template <int NT>
Q4_DEV void q4k_glm53_dsa_select_fast_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_dsa_select_fast_body: NT is 256");
    const int32_t t = it.bx();
    if (t >= a.T || a.KPOOL <= 0 || a.n_sel <= 0 || a.top_pools <= 0 || a.top_pools > 512) return;
    const int32_t   tid   = it.tid();
    const int32_t   pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t   pos   = pos0 + t;
    const int32_t   n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
    const int32_t   vis   = (n_vis < a.n_pools) ? n_vis : a.n_pools;
    int32_t * const row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;

    for (int32_t s = tid; s < a.n_sel; s += NT) {
        row[s] = -1;
    }
    q4_sync(it);
    if (a.select_tail != 0 && tid == 0) {
        for (int32_t m = 0; m < a.KPOOL - 1; ++m) {
            const int32_t cell = n_vis * a.KPOOL + m;
            const int32_t slot = a.top_pools * a.KPOOL + m;
            if (cell <= pos && slot < a.n_sel) {
                row[slot] = cell;
            }
        }
    }
    if (vis <= 0) return;

    const float * const sc_t = a.scores + (size_t) t * (size_t) a.n_pools;
    auto read_key            = [&](int32_t p) -> uint32_t {
        float v = sc_t[p];
        if (!(v == v)) v = -3.402823466e+38f;
        return q4glm_f32_to_ord(v);
    };

    const int32_t take = (a.top_pools < vis) ? a.top_pools : vis;

    uint32_t * const sm_hist = q4_lds_take<uint32_t>(lds, 2048u);
    uint32_t * const sm_k    = q4_lds_take<uint32_t>(lds, 512u);
    int32_t * const  sm_p    = q4_lds_take<int32_t>(lds, 512u);
    uint32_t * const sm_grp  = q4_lds_take<uint32_t>(lds, 16u);
    uint32_t * const sm_meta = q4_lds_take<uint32_t>(lds, 8u);  // 0:prefix, 1:rem, 2:n_gt, 3:chunk_tot

    if (vis <= 512) {
        for (int32_t i = tid; i < 512; i += NT) {
            if (i < vis) {
                sm_k[i] = read_key(i);
                sm_p[i] = i;
            } else {
                sm_k[i] = 0u;
                sm_p[i] = 0x7fffffff;
            }
        }
        q4_sync(it);
    } else {
        if (tid == 0) {
            sm_meta[0] = 0u;
            sm_meta[1] = 0u;
            sm_meta[2] = 0u;
            sm_meta[3] = 0u;
        }
        // Pass 1: top 11 bits (2048 bins)
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t p = tid; p < vis; p += NT) {
            q4glm_lds_atomic_add_u32(&sm_hist[read_key(p) >> 21], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t acc = 0u, bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= (uint32_t) take) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = bin << 21;
            sm_meta[1] = (uint32_t) take - acc;
        }
        q4_sync(it);

        // Pass 2: middle 11 bits (2048 bins)
        const uint32_t pref1 = sm_meta[0];
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_key(p);
            if ((k & 0xffe00000u) == pref1) {
                q4glm_lds_atomic_add_u32(&sm_hist[(k >> 10) & 0x7ffu], 1u);
            }
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem1 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = pref1 | (bin << 10);
            sm_meta[1] = rem1 - acc;
        }
        q4_sync(it);

        // Pass 3: low 10 bits (1024 bins)
        const uint32_t pref2 = sm_meta[0];
        for (int32_t b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_key(p);
            if ((k & 0xfffffc00u) == pref2) {
                q4glm_lds_atomic_add_u32(&sm_hist[k & 0x3ffu], 1u);
            }
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem2 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[0];
        for (int32_t i = tid; i < 512; i += NT) {
            sm_k[i] = 0u;
            sm_p[i] = 0x7fffffff;
        }
        q4_sync(it);

        // Pass 4a: strictly greater pools
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_key(p);
            if (k > kth) {
                const uint32_t pos_w = q4glm_lds_atomic_add_u32(&sm_meta[2], 1u);
                if (pos_w < 512u) {
                    sm_k[pos_w] = k;
                    sm_p[pos_w] = p;
                }
            }
        }
        q4_sync(it);

        // Pass 4b: exact ascending-p tie-break for key == kth
        const uint32_t n_gt    = sm_meta[2];
        const uint32_t need_eq = ((uint32_t) take > n_gt) ? ((uint32_t) take - n_gt) : 0u;
        uint32_t       eq_done = 0u;
        for (int32_t base = 0; base < vis && eq_done < need_eq; base += NT) {
            const int32_t p     = base + tid;
            const bool    is_eq = (p < vis) && (read_key(p) == kth);
            sm_hist[tid]        = is_eq ? 1u : 0u;
            q4_sync(it);
            if (tid < 16) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int m = 0; m < 16; ++m) {
                    s += sm_hist[tid * 16 + m];
                    sm_hist[tid * 16 + m] = s;
                }
                sm_grp[tid] = s;
            }
            q4_sync(it);
            if (tid == 0) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int g = 0; g < 16; ++g) {
                    const uint32_t c = sm_grp[g];
                    sm_grp[g]        = s;
                    s += c;
                }
                sm_meta[3] = s;
            }
            q4_sync(it);
            const uint32_t chunk_tot = sm_meta[3];
            if (chunk_tot > 0u && is_eq) {
                const uint32_t pos_w = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                if (pos_w < need_eq && (n_gt + pos_w) < 512u) {
                    sm_k[n_gt + pos_w] = kth;
                    sm_p[n_gt + pos_w] = p;
                }
            }
            eq_done += chunk_tot;
            q4_sync(it);
        }
    }

    // 512-element bitonic sort in SMEM: descending key, ascending pool index on tie.
    for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            const int32_t  pos_a = 2 * tid - (tid & (j - 1));
            const int32_t  ixj   = pos_a ^ j;
            const bool     desc  = ((pos_a & k) == 0);
            const uint32_t ka    = sm_k[pos_a];
            const uint32_t kb    = sm_k[ixj];
            const int32_t  pa    = sm_p[pos_a];
            const int32_t  pb    = sm_p[ixj];
            const bool     ab    = (ka > kb) || (ka == kb && pa < pb);
            if (desc ? !ab : ab) {
                sm_k[pos_a] = kb;
                sm_k[ixj]   = ka;
                sm_p[pos_a] = pb;
                sm_p[ixj]   = pa;
            }
            q4_sync(it);
        }
    }

    for (int32_t rank = tid; rank < take; rank += NT) {
        const int32_t p = sm_p[rank];
        if (p >= 0 && p < vis) {
            for (int32_t m = 0; m < a.KPOOL; ++m) {
                const int32_t slot = rank * a.KPOOL + m;
                if (slot < a.n_sel) row[slot] = p * a.KPOOL + m;
            }
        }
    }
}
#endif

Q4_HD size_t q4a_glm53_mla_tc_lds() {
    auto a32 = [](size_t n) -> size_t { return (n + 31u) & ~(size_t) 31u; };
    constexpr size_t STRIDE_W = 64u + 8u;
    size_t b = 0;
    b += a32(8u * 16u * STRIDE_W * sizeof(uint16_t));  // s_kv (Q cached in registers)
    b += a32(8u * 256u * sizeof(float));               // s_s
    b += a32(16u * 24u * sizeof(uint16_t));            // s_p
    b += a32(20u * sizeof(int32_t));                   // s_kidx[16] + s_any
    b += a32(48u * sizeof(float));                     // s_m, s_l, s_alpha
    return b;
}

template <int NT>
Q4_DEV void q4k_glm53_mla_attn_tc_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_mla_attn_tc_body: NT must be 256");
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int D_FIXED  = 512;
    constexpr int D_W      = 64;
    constexpr int N_DTILES = 4;
    constexpr int STRIDE_W = D_W + 8;

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    auto take32 = [&](unsigned char *& p, size_t nbytes) -> void * {
        void * r = p;
        p += (nbytes + 31u) & ~(size_t) 31u;
        return r;
    };
    unsigned char * p_lds = lds;
    uint16_t * s_kv    = static_cast<uint16_t *>(take32(p_lds, (size_t) 8 * 16 * STRIDE_W * sizeof(uint16_t)));
    float *    s_s     = static_cast<float *>(take32(p_lds, (size_t) 8 * 256 * sizeof(float)));
    uint16_t * s_p     = static_cast<uint16_t *>(take32(p_lds, (size_t) 16 * 24 * sizeof(uint16_t)));
    int32_t *  s_kidx  = static_cast<int32_t *>(take32(p_lds, 20u * sizeof(int32_t)));
    int32_t *  s_any   = s_kidx + 16;
    float *    s_ml    = static_cast<float *>(take32(p_lds, 48u * sizeof(float)));
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 16;
    float *    s_alpha = s_ml + 32;

    const int tid    = it.tid();
    const int w      = tid >> 5;
    const int lane   = tid & 31;
    const int row    = lane & 15;
    const int hi     = lane >> 4;
    const int d_base = w * D_W;

    auto clamp_f16 = [](float v) -> uint16_t {
        if (!(v == v)) return 0u;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        return q4_f32_to_f16(v);
    };
    auto sanitize_f16 = [](uint16_t h) -> uint16_t {
        const uint16_t abs_h = h & 0x7fffu;
        if (abs_h >= 0x7c00u) {
            return (abs_h == 0x7c00u) ? (uint16_t) ((h & 0x8000u) | 0x7bffu) : 0u;
        }
        return h;
    };

    if (tid < 16) {
        s_m[tid]     = q4_neg_inf();
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    // Register-cache each wave 16x64 Q slice (eliminates 18.4 KiB s_q LDS -> 2 WGs/CU).
#if Q4_MMA_AMD_WMMA == 12
    q4_wmma_h8 q_frag[N_DTILES];
#else
    q4_wmma_h16 q_frag[N_DTILES];
#endif
    {
        const int gh = h0 + row;
        const float * const q_row =
            (gh < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base)
                       : nullptr;
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
#if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + hi * 8 + k]) : 0u);
            }
#else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + k]) : 0u);
            }
#endif
        }
    }

    q4_wmma_f8 o_acc[N_DTILES];
    Q4_UNROLL
    for (int q = 0; q < N_DTILES; ++q) o_acc[q] = q4_wmma_f8{};

    const float scale = a.attn_scale;
    const int32_t * const sel_row = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    uint16_t * w_kv = s_kv + (size_t) (w * 16) * (size_t) STRIDE_W;

    constexpr float kLog2E = 1.44269504088896340736f;
    auto mma_row = [](int i, int h_half) -> int {
#if Q4_MMA_AMD_WMMA == 12
        return h_half * 8 + i;
#else
        return 2 * i + h_half;
#endif
    };
    auto ld_frag_row = [](const uint16_t * ptr, int r, int stride, int k0, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0 + h_half * 8;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#endif
    };
    auto ld_frag_col = [](const uint16_t * ptr, int col, int stride, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) (h_half * 8 + k) * (size_t) stride + col]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) k * (size_t) stride + col]);
        return f;
#endif
    };
    auto do_wmma = [](auto af, auto bf, q4_wmma_f8 acc) -> q4_wmma_f8 {
#if Q4_MMA_AMD_WMMA == 12
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
    };

    q4_sync(it);

    for (int32_t j0 = 0; j0 < a.n_sel; j0 += 16) {
        if (tid < 16) {
            const int32_t j = j0 + tid;
            int32_t cell = -1;
            if (j < a.n_sel) {
                const int32_t c = sel_row[j];
                if (c >= 0 && c < a.kv_cap) cell = c;
            }
            s_kidx[tid] = cell;
            const int any = q4_sum16(it, cell >= 0 ? 1 : 0);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        for (int p = lane; p < 16 * (D_W / 4); p += 32) {
            const int     rk   = p >> 4;
            const int     dc   = (p & 15) * 4;
            const int32_t cell = s_kidx[rk];
            uint16_t *    dst  = w_kv + (size_t) rk * (size_t) STRIDE_W + (size_t) dc;
            if (cell >= 0) {
                if (kv16_base != nullptr) {
                    const uint16_t * const ks = kv16_base + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc);
                    dst[0] = sanitize_f16(ks[0]);
                    dst[1] = sanitize_f16(ks[1]);
                    dst[2] = sanitize_f16(ks[2]);
                    dst[3] = sanitize_f16(ks[3]);
                } else {
                    float f4[4];
                    memcpy(f4, a.state + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc), 16);
                    dst[0] = clamp_f16(f4[0]);
                    dst[1] = clamp_f16(f4[1]);
                    dst[2] = clamp_f16(f4[2]);
                    dst[3] = clamp_f16(f4[3]);
                }
            } else {
                const uint64_t z = 0u;
                memcpy(dst, &z, 8);
            }
        }
        q4_sync(it);

        q4_wmma_f8 s_acc{};
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            const auto kf = ld_frag_row(w_kv, row, STRIDE_W, q * 16, hi);
            s_acc = do_wmma(q_frag[q], kf, s_acc);
        }
        float * ws_dst = s_s + (size_t) w * 256u;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            ws_dst[(size_t) mma_row(i, hi) * 16u + (size_t) row] = s_acc[i];
        }
        q4_sync(it);

        {
            const int rh = tid >> 4;
            const int rk = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * scale;
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && ((q4_as_u32(sc_raw) & 0x7f800000u) != 0x7f800000u);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
            float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
            float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
            float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

            // J02 / B09 / B12: Portable q4_shfl + q4_warp_sync with explicit valid-key tracking
            // (removes -1e30f magnitude sentinel suppression so valid extreme scores get exact weight 1).
            int blk_vcnt = valid_k ? 1 : 0;
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 1);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 2);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 4);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 8);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old_leader  = (rk == 0) ? s_m[rh] : 0.0f;
            const int   prev_v_leader = (rk == 0) ? (s_l[rh] > 0.0f ? 1 : 0) : 0;
            const float m_old         = q4_shfl(it, m_old_leader, lane & ~15);
            const bool  prev_valid    = (q4_shfl(it, prev_v_leader, lane & ~15) != 0);
            const float m_new         = blk_has_valid ? (prev_valid ? ((blk_max > m_old) ? blk_max : m_old) : blk_max) : m_old;
            const float p_val         = (valid_k && blk_has_valid) ? exp2f((sc - m_new) * kLog2E) : 0.0f;
            const float blk_l         = q4_sum16(it, p_val);
            s_p[rh * 24 + rk]         = q4_f32_to_f16(p_val);
            q4_warp_sync(it);
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? exp2f((m_old - m_new) * kLog2E) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh]       = alpha;
                s_l[rh]           = s_l[rh] * alpha + blk_l;
                s_m[rh]           = m_new;
            }
        }
        q4_sync(it);

        const auto pf = ld_frag_row(s_p, row, 24, 0, hi);
        float a_loc[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) a_loc[i] = s_alpha[mma_row(i, hi)];
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) o_acc[q][i] *= a_loc[i];
            const auto vf = ld_frag_col(w_kv, q * 16 + row, STRIDE_W, hi);
            o_acc[q] = do_wmma(pf, vf, o_acc[q]);
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int rh = mma_row(i, hi);
        const int gh = h0 + rh;
        if (gh < a.H) {
            const float inv_l = (s_l[rh] > 0.0f) ? (1.0f / s_l[rh]) : 0.0f;
            float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base;
            Q4_UNROLL
            for (int q = 0; q < N_DTILES; ++q) {
                dst[q * 16 + row] = o_acc[q][i] * inv_l;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
static inline constexpr size_t q4a_glm53_mla_volta_tc_lds() {
    // Exact SMEM: s_kv 18,432 B + s_s 8,192 B + s_p 768 B + meta 384 B = 27,776 B (27.125 KiB <= 48 KiB default).
    return 18432u + 8192u + 768u + 384u;
}
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)

template <int NT>
Q4_DEV void q4k_glm53_mla_attn_volta_tc_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_mla_attn_volta_tc_body: NT must be 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    namespace wm = nvcuda::wmma;
    constexpr int D_FIXED  = 512;
    constexpr int D_W      = 64;
    constexpr int N_DTILES = 4;
    constexpr int STRIDE_W = D_W + 8;  // 72 halfs (16B aligned, bank-conflict-free)

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = reinterpret_cast<uint16_t *>(p_lds); p_lds += 18432u;
    float *    s_s     = reinterpret_cast<float *>(p_lds);    p_lds += 8192u;
    uint16_t * s_p     = reinterpret_cast<uint16_t *>(p_lds); p_lds += 768u;
    int32_t *  s_kidx  = reinterpret_cast<int32_t *>(p_lds);  p_lds += 80u;
    int32_t *  s_any   = s_kidx + 16;
    float *    s_m     = reinterpret_cast<float *>(p_lds);    p_lds += 64u;
    float *    s_l     = reinterpret_cast<float *>(p_lds);    p_lds += 64u;
    float *    s_alpha = reinterpret_cast<float *>(p_lds);

    const int tid    = it.tid();
    const int w      = tid >> 5;
    const int lane   = tid & 31;
    const int d_base = w * D_W;

    auto clamp_f16 = [](float v) -> uint16_t {
        if (!(v == v)) return 0u;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        return q4_f32_to_f16(v);
    };
    auto sanitize_f16 = [](uint16_t h) -> uint16_t {
        const uint16_t abs_h = h & 0x7fffu;
        if (abs_h >= 0x7c00u) {
            return (abs_h == 0x7c00u) ? (uint16_t) ((h & 0x8000u) | 0x7bffu) : 0u;
        }
        return h;
    };

    if (tid < 16) {
        s_m[tid]     = q4_neg_inf();
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    // Stage each warp's 16x64 Q slice in w_kv temporarily, load into WMMA fragments, then reuse w_kv for KV tiles.
    uint16_t * const w_kv = s_kv + (size_t) (w * 16) * (size_t) STRIDE_W;
    for (int p = lane; p < 16 * (D_W / 4); p += 32) {
        const int rh = p >> 4;
        const int dc = (p & 15) * 4;
        const int gh = h0 + rh;
        uint16_t * const dst = w_kv + (size_t) rh * (size_t) STRIDE_W + (size_t) dc;
        if (gh < a.H) {
            const float * const qs = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) (d_base + dc);
            float f4[4];
            memcpy(f4, qs, 16);
            dst[0] = clamp_f16(f4[0]);
            dst[1] = clamp_f16(f4[1]);
            dst[2] = clamp_f16(f4[2]);
            dst[3] = clamp_f16(f4[3]);
        } else {
            const uint64_t z = 0u;
            memcpy(dst, &z, 8);
        }
    }
    __syncwarp();

    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> q_frag[N_DTILES];
    Q4_UNROLL
    for (int q = 0; q < N_DTILES; ++q) {
        wm::load_matrix_sync(q_frag[q], reinterpret_cast<const __half *>(w_kv + q * 16), STRIDE_W);
    }

    float o_reg[N_DTILES][8];
    Q4_UNROLL
    for (int q = 0; q < N_DTILES; ++q) {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) o_reg[q][k] = 0.0f;
    }

    const float            scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const int32_t * const  sel_row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    float * const          ws_dst    = s_s + (size_t) w * 256u;
    constexpr float        kLog2E    = 1.44269504088896340736f;

    q4_sync(it);

    for (int32_t j0 = 0; j0 < a.n_sel; j0 += 16) {
        int32_t cell_t = -1;
        if (tid < 16) {
            const int32_t j = j0 + tid;
            if (j < a.n_sel) {
                const int32_t c = sel_row[j];
                if (c >= 0 && c < a.kv_cap) cell_t = c;
            }
            s_kidx[tid] = cell_t;
        }
        const int any = q4_sum16(it, (tid < 16 && cell_t >= 0) ? 1 : 0);
        if (tid == 0) s_any[0] = any;
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        for (int p = lane; p < 16 * (D_W / 4); p += 32) {
            const int     rk   = p >> 4;
            const int     dc   = (p & 15) * 4;
            const int32_t cell = s_kidx[rk];
            uint16_t *    dst  = w_kv + (size_t) rk * (size_t) STRIDE_W + (size_t) dc;
            if (cell >= 0) {
                if (kv16_base != nullptr) {
                    const uint16_t * const ks = kv16_base + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc);
                    dst[0] = sanitize_f16(ks[0]);
                    dst[1] = sanitize_f16(ks[1]);
                    dst[2] = sanitize_f16(ks[2]);
                    dst[3] = sanitize_f16(ks[3]);
                } else {
                    float f4[4];
                    memcpy(f4, a.state + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc), 16);
                    dst[0] = clamp_f16(f4[0]);
                    dst[1] = clamp_f16(f4[1]);
                    dst[2] = clamp_f16(f4[2]);
                    dst[3] = clamp_f16(f4[3]);
                }
            } else {
                const uint64_t z = 0u;
                memcpy(dst, &z, 8);
            }
        }
        __syncwarp();

        wm::fragment<wm::accumulator, 16, 16, 16, float> s_acc;
        wm::fill_fragment(s_acc, 0.0f);
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kf;
            wm::load_matrix_sync(kf, reinterpret_cast<const __half *>(w_kv + q * 16), STRIDE_W);
            wm::mma_sync(s_acc, q_frag[q], kf, s_acc);
        }
        wm::store_matrix_sync(ws_dst, s_acc, 16, wm::mem_row_major);
        q4_sync(it);

        {
            const int rh = tid >> 4;
            const int rk = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * scale;
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && ((q4_as_u32(sc_raw) & 0x7f800000u) != 0x7f800000u);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
            float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
            float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
            float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

            // J02 / B09 / B12: Portable q4_shfl + q4_warp_sync with explicit valid-key tracking
            // (removes -1e30f magnitude sentinel suppression so valid extreme scores get exact weight 1).
            int blk_vcnt = valid_k ? 1 : 0;
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 1);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 2);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 4);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 8);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old_leader  = (rk == 0) ? s_m[rh] : 0.0f;
            const int   prev_v_leader = (rk == 0) ? (s_l[rh] > 0.0f ? 1 : 0) : 0;
            const float m_old         = q4_shfl(it, m_old_leader, lane & ~15);
            const bool  prev_valid    = (q4_shfl(it, prev_v_leader, lane & ~15) != 0);
            const float m_new         = blk_has_valid ? (prev_valid ? ((blk_max > m_old) ? blk_max : m_old) : blk_max) : m_old;
            const float p_val         = (valid_k && blk_has_valid) ? exp2f((sc - m_new) * kLog2E) : 0.0f;
            const float blk_l         = q4_sum16(it, p_val);
            s_p[rh * 24 + rk]         = q4_f32_to_f16(p_val);
            q4_warp_sync(it);
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? exp2f((m_old - m_new) * kLog2E) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh]       = alpha;
                s_l[rh]           = s_l[rh] * alpha + blk_l;
                s_m[rh]           = m_new;
            }
        }
        q4_sync(it);

        wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pf;
        wm::load_matrix_sync(pf, reinterpret_cast<const __half *>(s_p), 24);
        float a_loc[8];
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int o = k * 32 + lane;
            a_loc[k]    = s_alpha[o >> 4];
        }
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vf;
            wm::fragment<wm::accumulator, 16, 16, 16, float> pv_acc;
            wm::fill_fragment(pv_acc, 0.0f);
            wm::load_matrix_sync(vf, reinterpret_cast<const __half *>(w_kv + q * 16), STRIDE_W);
            wm::mma_sync(pv_acc, pf, vf, pv_acc);
            wm::store_matrix_sync(ws_dst, pv_acc, 16, wm::mem_row_major);
            __syncwarp();
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                o_reg[q][k]  = q4_fma(o_reg[q][k], a_loc[k], ws_dst[o]);
            }
            __syncwarp();
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        const int o   = k * 32 + lane;
        const int rh  = o >> 4;
        const int col = o & 15;
        const int gh  = h0 + rh;
        if (gh < a.H) {
            const float inv_l = (s_l[rh] > 0.0f) ? (1.0f / s_l[rh]) : 0.0f;
            float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base;
            Q4_UNROLL
            for (int q = 0; q < N_DTILES; ++q) {
                dst[q * 16 + col] = o_reg[q][k] * inv_l;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
#endif


template <int NT>
Q4_DEV void q4k_glm53_mla_attn_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (H, T). Computes absorbed-MLA latent context ctx[t, h, KVR] over valid cells in sel_idx[t, n_sel].
    // Attention scale is 1 / sqrt(MK = DK), NOT 1 / sqrt(KVR).
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.KVR <= 0 || a.n_sel <= 0) return;

    const int32_t * const row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const float * const   qa    = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.KVR;
    const float           scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;

    // Fast 4-warp zero-barrier coalesced split-KV online-softmax path for KVR == 512, NT == 128 (GLM-5.3-Flash, fast mode).
    // 100% coalesced 128-bit FP32 / 64-bit FP16 loads, zero barriers inside the cell loop, 2 KiB static SMEM merge.
    // Repeatable mode (a.mode == 0) uses the bit-exact 2-pass compact softmax path below.
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    if (a.mode == 1 && a.KVR == 512 && NT == 128) {
        const int tid  = it.tid();
        const int w    = tid >> 5;
        const int lane = tid & 31;

        float qr[16];
        float ar[16];
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            q4glm_ld4f(qa + (size_t) (c * 128 + lane * 4), qr[c * 4 + 0], qr[c * 4 + 1], qr[c * 4 + 2], qr[c * 4 + 3]);
            ar[c * 4 + 0] = 0.0f;
            ar[c * 4 + 1] = 0.0f;
            ar[c * 4 + 2] = 0.0f;
            ar[c * 4 + 3] = 0.0f;
        }

        float mw = q4_neg_inf();
        float lw = 0.0f;

        for (int32_t s = w; s < a.n_sel; s += 4) {
            const int32_t cell = row[s];
            if (cell < 0 || cell >= a.kv_cap) continue;
            float kv[16];
            float part = 0.0f;
            if (a.kv_fmt == 1) {
                const uint16_t * const lat16 = kv16_base + (size_t) cell * 512u;
                Q4_UNROLL
                for (int c = 0; c < 4; ++c) {
                    float k0, k1, k2, k3;
                    q4glm_ld4h_f32(lat16 + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else {
                const float * const lat = a.state + (size_t) cell * 512u;
                Q4_UNROLL
                for (int c = 0; c < 4; ++c) {
                    float k0, k1, k2, k3;
                    q4glm_ld4f(lat + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            }
            float dot = q4_sum16(it, part);
            dot       = dot + q4_shfl_xor(it, dot, 16);
            const float sc = dot * scale;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            constexpr float kLog2E = 1.44269504088896340736f;
            if (sc > mw) {
                const float alpha = (lw > 0.0f) ? exp2f((mw - sc) * kLog2E) : 0.0f;
                lw = lw * alpha + 1.0f;
                mw = sc;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) ar[i] = q4_fma(ar[i], alpha, kv[i]);
            } else {
                const float pj = exp2f((sc - mw) * kLog2E);
                lw += pj;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) ar[i] = q4_fma(pj, kv[i], ar[i]);
            }
#else
            const float m_new = (sc > mw) ? sc : mw;
            const float alpha = (lw > 0.0f) ? q4x_expf(mw - m_new) : 0.0f;
            const float pj    = q4x_expf(sc - m_new);
            lw                = lw * alpha + pj;
            mw                = m_new;
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) ar[i] = q4_fma(pj, kv[i], ar[i] * alpha);
#endif
        }

        __shared__ float sm_m[4];
        __shared__ float sm_l[4];
        __shared__ float sm_o[4 * 128];
        if (lane == 0) {
            sm_m[w] = mw;
            sm_l[w] = lw;
        }
        q4_sync(it);

        float mg = q4_neg_inf();
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            if (sm_l[k] > 0.0f && sm_m[k] > mg) mg = sm_m[k];
        }
        float lg = 0.0f;
        float ws[4];
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            if (sm_l[k] > 0.0f) {
                const float sc = q4x_expf(sm_m[k] - mg);
                ws[k]          = sc;
                lg += sm_l[k] * sc;
            } else {
                ws[k] = 0.0f;
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const float my_sc = ws[w];

        float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
        for (int c = 0; c < 4; ++c) {
            sm_o[w * 128 + lane * 4 + 0] = ar[c * 4 + 0] * my_sc;
            sm_o[w * 128 + lane * 4 + 1] = ar[c * 4 + 1] * my_sc;
            sm_o[w * 128 + lane * 4 + 2] = ar[c * 4 + 2] * my_sc;
            sm_o[w * 128 + lane * 4 + 3] = ar[c * 4 + 3] * my_sc;
            q4_sync(it);
            const float sum = sm_o[0 * 128 + tid] + sm_o[1 * 128 + tid] + sm_o[2 * 128 + tid] + sm_o[3 * 128 + tid];
            dst[c * 128 + tid] = sum * inv_l;
            if (c + 1 < 4) q4_sync(it);
        }
        return;
    }
#endif

    // Fast BIT-EXACT 2-pass compact softmax path for KVR == 512, NT == 128, n_sel <= 2560 (CPU-emu fallback).
    // Compacts valid cells into LDS (skipping invalid chunks in 1 check), computes exact sequential r=0..511 Q.K dot
    // per valid cell (using q_lds[512]), runs exact 2-pass softmax over valid cells only, and accumulates V coalesced
    // float4 in exact cell order. Bit-for-bit identical to baseline while ~20x faster!
    if (a.KVR == 512 && NT == 128 && a.n_sel <= 2560) {
        float * const   red     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
        float * const   q_lds   = q4_lds_take<float>(lds, 512u);
        int32_t * const s_cells = q4_lds_take<int32_t>(lds, (size_t) a.n_sel);
        float * const   s_prob  = q4_lds_take<float>(lds, (size_t) a.n_sel);
        int32_t * const s_nv    = q4_lds_take<int32_t>(lds, 4u);

        const int32_t r0 = it.tid() * 4;
        if ((((uintptr_t) qa) & 15u) == 0u) {
            q4f_st16(q_lds + r0, q4f_ld16(qa + r0));
        } else {
            q_lds[r0] = qa[r0]; q_lds[r0 + 1] = qa[r0 + 1];
            q_lds[r0 + 2] = qa[r0 + 2]; q_lds[r0 + 3] = qa[r0 + 3];
        }
        const bool kv_a16 = (a.kv_fmt == 0) && ((((uintptr_t) a.state) & 15u) == 0u);

        if (it.tid() == 0) s_nv[0] = 0;
        q4_sync(it);

        // Compact all valid cells across row[0..n_sel-1] while skipping all-invalid 128-cell chunks.
        for (int32_t s0 = 0; s0 < a.n_sel; s0 += NT) {
            const int32_t s   = s0 + it.tid();
            const int32_t cid = (s < a.n_sel) ? row[s] : -1;
            const bool    ok  = (cid >= 0 && cid < a.kv_cap);
            const int32_t cnt = (int32_t) q4_block_sum16<NT>(it, ok ? 1.0f : 0.0f, red);
            if (cnt == 0) continue;
            if (it.tid() == 0) {
                int32_t w = s_nv[0];
                const int32_t lim = (s0 + NT < a.n_sel) ? (s0 + NT) : a.n_sel;
                for (int32_t i = s0; i < lim; ++i) {
                    const int32_t c = row[i];
                    if (c >= 0 && c < a.kv_cap) s_cells[w++] = c;
                }
                s_nv[0] = w;
            }
            q4_sync(it);
        }

        const int32_t n_valid = s_nv[0];
        if (n_valid == 0) {
            float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
            dst[r0] = 0.0f; dst[r0 + 1] = 0.0f; dst[r0 + 2] = 0.0f; dst[r0 + 3] = 0.0f;
            return;
        }

        // Pass 1: 1 thread per valid cell, exact sequential r = 0..511 FMA order (matches baseline bit-for-bit!).
        for (int32_t i = it.tid(); i < n_valid; i += NT) {
            const int32_t cell = s_cells[i];
            float dot = 0.0f;
            if (a.kv_fmt == 1) {
                const uint16_t * const lat16 = kv16_base + (size_t) cell * 512u;
                for (int32_t r = 0; r < 512; r += 4) {
                    float v0, v1, v2, v3;
                    q4glm_ld4h_f32(lat16 + r, v0, v1, v2, v3);
                    const q4f_w4 qu = q4f_ld16(q_lds + r);
                    dot = q4_fma(q4_as_f32(qu.v[0]), v0, dot);
                    dot = q4_fma(q4_as_f32(qu.v[1]), v1, dot);
                    dot = q4_fma(q4_as_f32(qu.v[2]), v2, dot);
                    dot = q4_fma(q4_as_f32(qu.v[3]), v3, dot);
                }
            } else if (kv_a16) {
                const float * const lat = a.state + (size_t) cell * 512u;
                for (int32_t r = 0; r < 512; r += 4) {
                    const q4f_w4 lu = q4f_ld16(lat + r);
                    const q4f_w4 qu = q4f_ld16(q_lds + r);
                    dot = q4_fma(q4_as_f32(qu.v[0]), q4_as_f32(lu.v[0]), dot);
                    dot = q4_fma(q4_as_f32(qu.v[1]), q4_as_f32(lu.v[1]), dot);
                    dot = q4_fma(q4_as_f32(qu.v[2]), q4_as_f32(lu.v[2]), dot);
                    dot = q4_fma(q4_as_f32(qu.v[3]), q4_as_f32(lu.v[3]), dot);
                }
            } else {
                const float * const lat = a.state + (size_t) cell * 512u;
                for (int32_t r = 0; r < 512; ++r) {
                    dot = q4_fma(q_lds[r], lat[r], dot);
                }
            }
            s_prob[i] = dot * scale;
        }
        q4_sync(it);

        // Exact 2-pass softmax over valid cells 0..n_valid-1 only.
        if (it.tid() == 0) {
            float mx = -3.402823466e+38f;
            for (int32_t i = 0; i < n_valid; ++i) {
                if (s_prob[i] > mx) mx = s_prob[i];
            }
            float denom = 0.0f;
            for (int32_t i = 0; i < n_valid; ++i) {
                const float ev = q4x_expf(s_prob[i] - mx);
                s_prob[i] = ev;
                denom += ev;
            }
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (int32_t i = 0; i < n_valid; ++i) {
                s_prob[i] *= inv;
            }
        }
        q4_sync(it);

        // Pass 2: coalesced float4 weighted value sum in exact cell order (matches baseline bit-for-bit!).
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int32_t i = 0; i < n_valid; ++i) {
            const float   w    = s_prob[i];
            const int32_t cell = s_cells[i];
            if (a.kv_fmt == 1) {
                const uint16_t * const lp = kv16_base + (size_t) cell * 512u + (size_t) r0;
                float v0, v1, v2, v3;
                q4glm_ld4h_f32(lp, v0, v1, v2, v3);
                o0 = q4_fma(w, v0, o0);
                o1 = q4_fma(w, v1, o1);
                o2 = q4_fma(w, v2, o2);
                o3 = q4_fma(w, v3, o3);
            } else if (kv_a16) {
                const q4f_w4 lu = q4f_ld16(a.state + (size_t) cell * 512u + (size_t) r0);
                o0 = q4_fma(w, q4_as_f32(lu.v[0]), o0);
                o1 = q4_fma(w, q4_as_f32(lu.v[1]), o1);
                o2 = q4_fma(w, q4_as_f32(lu.v[2]), o2);
                o3 = q4_fma(w, q4_as_f32(lu.v[3]), o3);
            } else {
                const float * const lp = a.state + (size_t) cell * 512u + (size_t) r0;
                o0 = q4_fma(w, lp[0], o0);
                o1 = q4_fma(w, lp[1], o1);
                o2 = q4_fma(w, lp[2], o2);
                o3 = q4_fma(w, lp[3], o3);
            }
        }

        float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
        if ((((uintptr_t) dst) & 15u) == 0u) {
            const q4f_w4 ov = {{q4_as_u32(o0), q4_as_u32(o1), q4_as_u32(o2), q4_as_u32(o3)}};
            q4f_st16(dst + r0, ov);
        } else {
            dst[r0] = o0; dst[r0 + 1] = o1; dst[r0 + 2] = o2; dst[r0 + 3] = o3;
        }
        return;
    }

    float * const s_prob = q4_lds_take<float>(lds, (size_t) a.n_sel);
    for (int32_t s = it.tid(); s < a.n_sel; s += NT) {
        const int32_t cell = row[s];
        if (cell < 0 || cell >= a.kv_cap) {
            s_prob[s] = -3.402823466e+38f;
            continue;
        }
        float dot = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * const lat16 = kv16_base + (size_t) cell * (size_t) a.KVR;
            for (int32_t r = 0; r < a.KVR; ++r) {
                dot = q4_fma(qa[r], q4_f16_to_f32(lat16[r]), dot);
            }
        } else {
            const float * const lat = a.state + (size_t) cell * (size_t) a.KVR;
            for (int32_t r = 0; r < a.KVR; ++r) {
                dot = q4_fma(qa[r], lat[r], dot);
            }
        }
        s_prob[s] = dot * scale;
    }
    q4_sync(it);

    // Deterministic single-thread softmax over s_prob[0..n_sel-1] (n_sel <= 2051).
    if (it.tid() == 0) {
        float mx = -3.402823466e+38f;
        int32_t valid_cnt = 0;
        for (int32_t s = 0; s < a.n_sel; ++s) {
            const int32_t cell = row[s];
            if (cell >= 0 && cell < a.kv_cap) {
                if (s_prob[s] > mx) mx = s_prob[s];
                ++valid_cnt;
            }
        }
        float denom = 0.0f;
        for (int32_t s = 0; s < a.n_sel; ++s) {
            const int32_t cell = row[s];
            if (cell >= 0 && cell < a.kv_cap) {
                const float ev = q4x_expf(s_prob[s] - mx);
                s_prob[s] = ev;
                denom += ev;
            } else {
                s_prob[s] = 0.0f;
            }
        }
        const float inv = (valid_cnt > 0 && denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int32_t s = 0; s < a.n_sel; ++s) {
            s_prob[s] *= inv;
        }
    }
    q4_sync(it);

    float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.KVR;
    for (int32_t r = it.tid(); r < a.KVR; r += NT) {
        float acc = 0.0f;
        if (a.kv_fmt == 1) {
            for (int32_t s = 0; s < a.n_sel; ++s) {
                const int32_t cell = row[s];
                if (cell >= 0 && cell < a.kv_cap) {
                    acc = q4_fma(s_prob[s], q4_f16_to_f32(kv16_base[(size_t) cell * (size_t) a.KVR + (size_t) r]), acc);
                }
            }
        } else {
            for (int32_t s = 0; s < a.n_sel; ++s) {
                const int32_t cell = row[s];
                if (cell >= 0 && cell < a.kv_cap) {
                    acc = q4_fma(s_prob[s], a.state[(size_t) cell * (size_t) a.KVR + (size_t) r], acc);
                }
            }
        }
        dst[r] = acc;
    }
}

// -----------------------------------------------------------------------------
// 5. Asymmetric SwiGLU-Clamp & Sigmoid MoE Router
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_glm53_swiglu_clamp_body(const q4_item & it, const q4a_glm53 a) {
    // One-sided upper gate clamp: g = min(gate, limit), u = clamp(up, -limit, +limit), out = silu(g) * u.
    const size_t total = (size_t) a.T * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    const float lim = a.clamp_limit;
    float g = a.x[idx];
    float u = a.x2[idx];
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u > lim) u = lim;
        if (u < -lim) u = -lim;
    }
    a.out[idx] = q4x_silu(g) * u;
}

template <int NT>
Q4_DEV void q4k_glm53_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    // Grid: (T). Matches shipping router_sigmoid.cu with NaN guards:
    //   p[e] = sigmoid(logits[t, e]); sel[e] = p[e] + bias[e]
    //   top-K by descending sel (lower index wins ties)
    //   weights = p[sel] / max(sum(p[sel]), 2^-14) * routed_scale (if norm_w != 0, else p[sel] * routed_scale).
    const int32_t t = it.bx();
    if (t >= a.T) return;
    const int32_t NE = a.n_expert;
    const int32_t K  = (a.top_k < NE) ? a.top_k : NE;
    if (NE <= 0 || K <= 0 || K > 256) return;

    const float * const lg = a.x + (size_t) t * (size_t) NE;
    int32_t * const     oi = a.sel_idx + (size_t) t * (size_t) a.top_k;
    float * const       ow = a.scores + (size_t) t * (size_t) a.top_k;

    float * const   red_s    = q4_lds_take<float>(lds, (size_t) NT);
    float * const   red_p    = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * const red_i    = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * const picked   = q4_lds_take<int32_t>(lds, (size_t) K);
    float * const   picked_p = q4_lds_take<float>(lds, (size_t) K);

    // Fast register-cached path when NE <= 2 * NT (covers GLM-5.3 NE=288, NT=256).
    if (NE <= 2 * NT) {
        const int32_t e0 = it.tid();
        const int32_t e1 = it.tid() + NT;
        bool          a0 = (e0 < NE);
        bool          a1 = (e1 < NE);
        float         p0 = 0.0f, s0 = -3.402823466e+38f;
        float         p1 = 0.0f, s1 = -3.402823466e+38f;
        if (a0) {
            p0 = q4x_sigmoid(lg[e0]);
            if (!(p0 == p0)) p0 = 0.0f;
            s0 = p0 + ((a.x2 != nullptr) ? a.x2[e0] : 0.0f);
            if (!(s0 == s0)) s0 = -3.402823466e+38f;
        }
        if (a1) {
            p1 = q4x_sigmoid(lg[e1]);
            if (!(p1 == p1)) p1 = 0.0f;
            s1 = p1 + ((a.x2 != nullptr) ? a.x2[e1] : 0.0f);
            if (!(s1 == s1)) s1 = -3.402823466e+38f;
        }
        const int32_t g16 = q4_group16(it);
        const int32_t l16 = q4_lane16(it);
        constexpr int NG  = NT / 16;

        for (int32_t k = 0; k < K; ++k) {
            float   bs = -3.402823466e+38f;
            float   bp = 0.0f;
            int32_t bi = -1;
            if (a0) { bs = s0; bp = p0; bi = e0; }
            if (a1 && (bi < 0 || s1 > bs || (s1 == bs && e1 < bi))) {
                bs = s1; bp = p1; bi = e1;
            }
            Q4_UNROLL
            for (int off = 8; off > 0; off >>= 1) {
                const float   os = q4_shfl_xor(it, bs, off);
                const float   op = q4_shfl_xor(it, bp, off);
                const int32_t oi = q4_shfl_xor(it, bi, off);
                if (oi >= 0 && (bi < 0 || os > bs || (os == bs && oi < bi))) {
                    bs = os; bp = op; bi = oi;
                }
            }
            if (l16 == 0) {
                red_s[g16] = bs;
                red_p[g16] = bp;
                red_i[g16] = bi;
            }
            q4_sync(it);
            {
                const int32_t idx = (l16 < NG) ? l16 : -1;
                float         gs  = (idx >= 0) ? red_s[idx] : -3.402823466e+38f;
                float         gp  = (idx >= 0) ? red_p[idx] : 0.0f;
                int32_t       gi  = (idx >= 0) ? red_i[idx] : -1;
                Q4_UNROLL
                for (int off = 8; off > 0; off >>= 1) {
                    const float   os = q4_shfl_xor(it, gs, off);
                    const float   op = q4_shfl_xor(it, gp, off);
                    const int32_t oi = q4_shfl_xor(it, gi, off);
                    if (oi >= 0 && (gi < 0 || os > gs || (os == gs && oi < gi))) {
                        gs = os; gp = op; gi = oi;
                    }
                }
                if (gi < 0 || gi >= NE) {
                    gi = 0;
                    gp = 0.0f;
                }
                if (it.tid() == 0) {
                    picked[k]   = gi;
                    picked_p[k] = gp;
                }
                if (e0 == gi) a0 = false;
                if (e1 == gi) a1 = false;
            }
            q4_sync(it);
        }
        if (it.tid() == 0) {
            double wsum = 0.0;
            for (int32_t k = 0; k < K; ++k) wsum += (double) picked_p[k];
            const double denom = (wsum > 6.103515625e-5) ? wsum : 6.103515625e-5;
            const double inv   = (a.norm_w != 0) ? (1.0 / denom) : 1.0;
            for (int32_t k = 0; k < K; ++k) {
                oi[k] = picked[k];
                ow[k] = (float) ((double) picked_p[k] * inv * (double) a.routed_scale);
            }
            for (int32_t k = K; k < a.top_k; ++k) {
                oi[k] = 0;
                ow[k] = 0.0f;
            }
        }
        return;
    }

    for (int32_t k = 0; k < K; ++k) {
        float   best_s = -3.402823466e+38f;
        float   best_p = 0.0f;
        int32_t best_i = -1;
        for (int32_t e = it.tid(); e < NE; e += NT) {
            bool already = false;
            for (int32_t p = 0; p < k; ++p) {
                if (picked[p] == e) already = true;
            }
            if (already) continue;
            float prob = q4x_sigmoid(lg[e]);
            if (!(prob == prob)) prob = 0.0f;
            float sc = prob + ((a.x2 != nullptr) ? a.x2[e] : 0.0f);
            if (!(sc == sc)) sc = -3.402823466e+38f;
            if (best_i < 0 || sc > best_s || (sc == best_s && e < best_i)) {
                best_s = sc;
                best_p = prob;
                best_i = e;
            }
        }
        red_s[it.tid()] = best_s;
        red_p[it.tid()] = best_p;
        red_i[it.tid()] = best_i;
        q4_sync(it);
        for (int stride = NT / 2; stride > 0; stride >>= 1) {
            if (it.tid() < stride) {
                const float   os = red_s[it.tid() + stride];
                const float   op = red_p[it.tid() + stride];
                const int32_t oe = red_i[it.tid() + stride];
                const float   cs = red_s[it.tid()];
                const int32_t ce = red_i[it.tid()];
                if (oe >= 0 && (ce < 0 || os > cs || (os == cs && oe < ce))) {
                    red_s[it.tid()] = os;
                    red_p[it.tid()] = op;
                    red_i[it.tid()] = oe;
                }
            }
            q4_sync(it);
        }
        if (it.tid() == 0) {
            int32_t pick   = red_i[0];
            float   pick_p = red_p[0];
            if (pick < 0 || pick >= NE) {
                pick   = 0;
                pick_p = 0.0f;
            }
            picked[k]   = pick;
            picked_p[k] = pick_p;
        }
        q4_sync(it);
    }
    if (it.tid() == 0) {
        double wsum = 0.0;
        for (int32_t k = 0; k < K; ++k) wsum += (double) picked_p[k];
        const double denom = (wsum > 6.103515625e-5) ? wsum : 6.103515625e-5;
        const double inv   = (a.norm_w != 0) ? (1.0 / denom) : 1.0;
        for (int32_t k = 0; k < K; ++k) {
            oi[k] = picked[k];
            ow[k] = (float) ((double) picked_p[k] * inv * (double) a.routed_scale);
        }
        for (int32_t k = K; k < a.top_k; ++k) {
            oi[k] = 0;
            ow[k] = 0.0f;
        }
    }
}

template <int NT>
Q4_DEV void q4k_glm53_moe_accum_add_body(const q4_item & it, const q4a_glm53 a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    if (a.mode == 0) {
        a.out[idx] = a.out[idx] + a.routed_scale * a.x[idx];
    } else {
        const size_t t  = idx / (size_t) a.E;
        const float  wt = a.scores[t * (size_t) a.top_k + (size_t) a.slot];
        a.out[idx]      = q4_fma(wt, a.x[idx], a.out[idx]);
    }
}

// -----------------------------------------------------------------------------
// 6. Batched MoE gate/up + clamped SwiGLU, single-proj expert GEMV, and head_mm
// -----------------------------------------------------------------------------

template <uint32_t TYPE>
Q4_DEV float q4k_glm53_row_dot16(int lane, const uint8_t * row, int n_in, const float * x) {
    using D = q4d<TYPE>;
    constexpr int L = (D::RUN < 16) ? D::RUN : 16;
    float acc = 0.0f;
    for (int s = lane; s * L < n_in; s += 16) {
        const int e0 = s * L;
        if (e0 + L <= n_in) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                acc = q4x_fma(v[j], x[e0 + j], acc);
            }
        } else {
            for (int e = e0; e < n_in; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                acc = q4x_fma(v1[0], x[e], acc);
            }
        }
    }
    return acc;
}

template <int NT>
Q4_DEV void q4k_glm53_quant_lds_q8p2(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                     float * s_lds, bool need_sum = true) {
    const int nb  = n_in >> 5;
    const int g16 = q4_group16(it);
    const int l   = q4_lane16(it);
    constexpr int NG = NT / 16;
    for (int b0 = 0; b0 < nb; b0 += NG) {
        const int  blk  = b0 + g16;
        const bool live = (blk < nb);
        const float * const xb = live ? (x + (size_t) blk * 32u + 2 * l) : x;
        const float v0 = live ? xb[0] : 0.0f;
        const float v1 = live ? xb[1] : 0.0f;
        const float m  = q4_max16(it, q4_max(q4_fabsf(v0), q4_fabsf(v1)));
        const float id = (m > 0.0f) ? (127.0f / m) : 0.0f;
        const float e0 = v0 * id;
        const float e1 = v1 * id;
        int         h0 = (int) q4_rintf(e0);
        int         h1 = (int) q4_rintf(e1);
        if (h0 > 127) h0 = 127; else if (h0 < -127) h0 = -127;
        if (h1 > 127) h1 = 127; else if (h1 < -127) h1 = -127;
        int         l0 = (int) q4_rintf((e0 - (float) h0) * 254.0f);
        int         l1 = (int) q4_rintf((e1 - (float) h1) * 254.0f);
        if (l0 > 127) l0 = 127; else if (l0 < -127) l0 = -127;
        if (l1 > 127) l1 = 127; else if (l1 < -127) l1 = -127;
        const int   ph = (h0 & 0xff) | ((h1 & 0xff) << 8);
        const int   oh = q4_shfl_xor(it, ph, 1);
        const int   pl = (l0 & 0xff) | ((l1 & 0xff) << 8);
        const int   ol = q4_shfl_xor(it, pl, 1);
        if (live && (l & 1) == 0) {
            q_lds[16 * blk + (l >> 1)]     = ph | (int) ((uint32_t) oh << 16);
            q_lds[16 * blk + 8 + (l >> 1)] = pl | (int) ((uint32_t) ol << 16);
        }
        if (need_sum && s_lds != nullptr) {
            int s = 254 * (h0 + h1) + l0 + l1;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) s += q4_shfl_xor(it, s, o);
            if (live && l == 0) s_lds[blk] = (float) s;
        }
        if (live && l == 0) {
            d_lds[blk] = m / 32258.0f;
        }
    }
    q4_sync(it);
}

// Read-only 16-bit and 32-bit (2B-aligned) loads via texture cache on CUDA.
Q4_DEV uint16_t q4k_glm53_ldg16(const uint8_t * p) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    return __ldg(reinterpret_cast<const uint16_t *>(p));
#else
    return (uint16_t) q4q_ld16(p);
#endif
}

Q4_DEV uint32_t q4k_glm53_ldg32h(const uint8_t * p) {
    return (uint32_t) q4k_glm53_ldg16(p) | ((uint32_t) q4k_glm53_ldg16(p + 2) << 16);
}

// Fast 0-spill IQ2_XXS dot for one 32-value unit using preloaded (dh, idx, aux), __ldg grid lookup, __popc parity,
// and vectorized 128-bit LDS loads (q4f_ld16). Bit-exact with q4fq<T_IQ2_XXS> + q4f_unit_dot<Q, 2>.
Q4_DEV float q4k_glm53_iq2xxs_dot_u(uint16_t dh, uint32_t idx, uint32_t aux, const int * qu,
                                    const uint64_t * g256 = nullptr) {
    const float sc = q4_f16_to_f32(dh) * (0.5f + (float) (aux >> 28)) * 0.25f;
    int         ih = 0;
    int         il = 0;
    Q4_UNROLL
    for (int k = 0; k < 2; ++k) {
        const q4f_w4 qh = q4f_ld16(qu + 4 * k);
        const q4f_w4 ql = q4f_ld16(qu + 8 + 4 * k);
        Q4_UNROLL
        for (int j = 0; j < 2; ++j) {
            const int l = 2 * k + j;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            const uint64_t grid  = (g256 != nullptr) ? g256[(idx >> (8 * l)) & 0xffu]
                                                     : __ldg(&mq::grids.twoRows256[(idx >> (8 * l)) & 0xffu]);
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
#else
            const uint64_t grid  = (g256 != nullptr) ? g256[(idx >> (8 * l)) & 0xffu]
                                                     : mq::grids.twoRows256[(idx >> (8 * l)) & 0xffu];
            const uint32_t signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
#endif
            const int c0 = (int) q4f_signed4((uint32_t) grid, signs);
            const int c1 = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
            ih = q4_dp4a(c0, (int) qh.v[2 * j], ih);
            ih = q4_dp4a(c1, (int) qh.v[2 * j + 1], ih);
            il = q4_dp4a(c0, (int) ql.v[2 * j], il);
            il = q4_dp4a(c1, (int) ql.v[2 * j + 1], il);
        }
    }
    return sc * (float) (254 * ih + il);
}

// High-occupancy 0-spill zero-weight-LDS 32-row/CTA IQ2_XXS fused gate+up+clamped-SwiGLU (NT=256, 16 lanes/row).
#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
// Quantizes x once per 32 rows (512 CTAs = 6.4 CTAs/SM), runs 2 sequential rows per 16-group (0 spills),
// overlaps gate+up __ldg HBM2 fetches per unit, uses 128-bit LDS Q8P2 loads, and is bit-exact with baseline.
// Grid: (ceil(FF / 32), top_k, T), block: 256.
template <int NT>
Q4_DEV void q4k_glm53_moe_gu_clamp_iq2xxs_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_gu_clamp_iq2xxs_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e     = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool            fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg    = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu    = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;

    const int      n_in  = a.w_g.n_in;
    const int      n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const int      nb    = n_in >> 5;
    const uint64_t rb_g  = a.w_g.row_bytes;
    const uint64_t rb_u  = fused ? a.w_g.row_bytes : a.w_u.row_bytes;

#if ((defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)) || (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700)) && !defined(Q4_GPU_EMU)
    // HIP & Volta sm_70 fast path: P=1 Q8_1 quantization (half LDS + half dp4a) + LDS twoRows256 (2 KiB) + popcount + 32b loads.
    __shared__ uint64_t s_g256[256];
    s_g256[it.tid()] = mq::grids.twoRows256[it.tid()];
    int * const   q_lds = q4_lds_take<int>(lds, (size_t) nb * 8u);
    float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
    const float * const x_src = a.x + (size_t) t * (size_t) n_in;
    {
        const int u0 = it.tid() >> 3;
        const int l8 = it.tid() & 7;
        for (int b0 = 0; b0 < nb; b0 += (NT >> 3)) {
            const int  u      = b0 + u0;
            const bool active = (u < nb);
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (active) {
                const float * xp = x_src + (size_t) (u * 32 + l8 * 4);
                if ((((uintptr_t) xp) & 15u) == 0u) {
                    const q4f_w4 v = q4f_ld16(xp);
                    x0 = q4_as_f32(v.v[0]); x1 = q4_as_f32(v.v[1]);
                    x2 = q4_as_f32(v.v[2]); x3 = q4_as_f32(v.v[3]);
                } else {
                    x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
                }
            }
            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
            const float d   = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = (int) q4_rintf(x0 * inv); q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
            int q1 = (int) q4_rintf(x1 * inv); q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
            int q2 = (int) q4_rintf(x2 * inv); q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
            int q3 = (int) q4_rintf(x3 * inv); q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
            if (active) {
                q_lds[8 * u + l8] = (int) (((uint32_t) (q0 & 0xff)) |
                                           (((uint32_t) (q1 & 0xff)) << 8) |
                                           (((uint32_t) (q2 & 0xff)) << 16) |
                                           (((uint32_t) (q3 & 0xff)) << 24));
                if (l8 == 0) d_lds[u] = d;
            }
        }
    }
    q4_sync(it);

    const int    r        = it.bx() * 32 + (it.tid() >> 3);
    const int    l8       = it.tid() & 7;
    const int    base8    = (int) q4_lane(it) & ~7;
    const bool   on       = (r < n_out);
    const float  sc_g     = a.w_g.scale;
    const float  sc_u     = fused ? a.w_g.scale : a.w_u.scale;
    const size_t base_out = ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out;
    const uint8_t * const rg = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;
    float ag = 0.0f, au = 0.0f;
    for (int u = l8; u < nb; u += 8) {
        const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
        const float    dg_l0  = (on && l8 == 0) ? q4f_h16(rg + sb_off) : 0.0f;
        const float    du_l0  = (on && l8 == 0) ? q4f_h16(ru + sb_off) : 0.0f;
        const float    dg     = q4_shfl(it, dg_l0, base8);
        const float    du_w   = q4_shfl(it, du_l0, base8);
        if (!on) continue;
        const float    du     = d_lds[u];
        if (du == 0.0f) continue;
        const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
        const uint64_t wg64   = q4f_gld64_u16(rg + g_off);
        const uint64_t wu64   = q4f_gld64_u16(ru + g_off);
        const uint32_t idx_g  = (uint32_t) wg64;
        const uint32_t aux_g  = (uint32_t) (wg64 >> 32);
        const uint32_t idx_u  = (uint32_t) wu64;
        const uint32_t aux_u  = (uint32_t) (wu64 >> 32);
        const q4f_w4   q0     = q4f_ld16(q_lds + 8 * u);
        const q4f_w4   q1     = q4f_ld16(q_lds + 8 * u + 4);
        const int      qv[8]  = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                 (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
        const float    sg_u   = dg * (0.5f + (float) (aux_g >> 28)) * 0.25f;
        const float    su_u   = du_w * (0.5f + (float) (aux_u >> 28)) * 0.25f;
        int ig = 0, iu = 0;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t gg  = s_g256[(idx_g >> (8 * l)) & 0xffu];
            const uint32_t s7g = (aux_g >> (7 * l)) & 127u;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            const uint32_t sgg = s7g | (((uint32_t) __popc(s7g) & 1u) << 7);
#else
            const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
#endif
            ig = q4_dp4a((int) q4f_signed4((uint32_t) gg, sgg), qv[2 * l], ig);
            ig = q4_dp4a((int) q4f_signed4((uint32_t) (gg >> 32), sgg >> 4), qv[2 * l + 1], ig);
            const uint64_t gu  = s_g256[(idx_u >> (8 * l)) & 0xffu];
            const uint32_t s7u = (aux_u >> (7 * l)) & 127u;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            const uint32_t sgu = s7u | (((uint32_t) __popc(s7u) & 1u) << 7);
#else
            const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
#endif
            iu = q4_dp4a((int) q4f_signed4((uint32_t) gu, sgu), qv[2 * l], iu);
            iu = q4_dp4a((int) q4f_signed4((uint32_t) (gu >> 32), sgu >> 4), qv[2 * l + 1], iu);
        }
        ag = q4_fma(du * sg_u, (float) ig, ag);
        au = q4_fma(du * su_u, (float) iu, au);
    }
    float gv = q4glm_sum8(it, ag) * sc_g;
    float uv = q4glm_sum8(it, au) * sc_u;
    if (on && l8 == 0) {
        if (a.clamp_limit > 0.0f) {
            if (gv > a.clamp_limit) gv = a.clamp_limit;
            if (uv > a.clamp_limit) uv = a.clamp_limit;
            if (uv < -a.clamp_limit) uv = -a.clamp_limit;
        }
        a.out[base_out + (size_t) r] = q4x_silu(gv) * uv;
    }
#else
    __shared__ uint64_t s_g256[256];
    s_g256[it.tid()] = mq::grids.twoRows256[it.tid()];
    int * const   q_lds = q4_lds_take<int>(lds, (size_t) nb * 16u);
    float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
    const float * const x_src = a.x + (size_t) t * (size_t) n_in;
    q4k_glm53_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, nullptr, false);

    const int    g16      = q4_group16(it);
    const int    l16      = q4_lane16(it);
    const float  sc_g     = a.w_g.scale;
    const float  sc_u     = fused ? a.w_g.scale : a.w_u.scale;
    const size_t base_out = ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out;

    for (int pass = 0; pass < 2; ++pass) {
        const int  r  = it.bx() * 32 + pass * 16 + g16;
        const bool on = (r < n_out);
        float ag = 0.0f, au = 0.0f;
        if (on) {
            const uint8_t * const rg = bg + (uint64_t) r * rb_g;
            const uint8_t * const ru = bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u;
            for (int u = l16; u < nb; u += 16) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                // Issue gate + up __ldg loads together to overlap HBM2 latency (0 spills under Q4_CUDA_LB(256, 2)).
                const uint16_t dh_g  = q4k_glm53_ldg16(rg + sb_off);
                const uint32_t idx_g = q4k_glm53_ldg32h(rg + g_off);
                const uint32_t aux_g = q4k_glm53_ldg32h(rg + g_off + 4u);
                const uint16_t dh_u  = q4k_glm53_ldg16(ru + sb_off);
                const uint32_t idx_u = q4k_glm53_ldg32h(ru + g_off);
                const uint32_t aux_u = q4k_glm53_ldg32h(ru + g_off + 4u);
                const int * const qu = q_lds + 16 * u;
                const float       du = d_lds[u];
                ag = q4_fma(du, q4k_glm53_iq2xxs_dot_u(dh_g, idx_g, aux_g, qu, s_g256), ag);
                au = q4_fma(du, q4k_glm53_iq2xxs_dot_u(dh_u, idx_u, aux_u, qu, s_g256), au);
            }
        }
        float gv = q4_sum16(it, ag) * sc_g;
        float uv = q4_sum16(it, au) * sc_u;
        if (on && l16 == 0) {
            if (a.clamp_limit > 0.0f) {
                if (gv > a.clamp_limit) gv = a.clamp_limit;
                if (uv > a.clamp_limit) uv = a.clamp_limit;
                if (uv < -a.clamp_limit) uv = -a.clamp_limit;
            }
            a.out[base_out + (size_t) r] = q4x_silu(gv) * uv;
        }
    }
#endif
}
#endif

// Batched fused routed-expert gate + up + asymmetric clamped SwiGLU.
// Supports both separate (w_g, w_u) and fused gate_up (w_u.data == nullptr && w_u.experts == nullptr, w_g.n_out == 2*FF).
// Grid: (ceil(FF / 16), top_k, T), block: 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_moe_gu_clamp_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_gu_clamp_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const uint64_t rb_g = a.w_g.row_bytes;
    const uint64_t rb_u = fused ? a.w_g.row_bytes : a.w_u.row_bytes;
    const float sc_g = a.w_g.scale;
    const float sc_u = fused ? a.w_g.scale : a.w_u.scale;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if constexpr (q4fq<TYPE>::ok) {
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_glm53_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    const int * const qu = q_lds + 16 * u;
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    const float du = d_lds[u];
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    ag = q4_fma(du, q4f_unit_dot<Q, 2>(cg, scg, offg, qu, su), ag);
                    int   cu[8];
                    float scu[Q::NS];
                    float offu = 0.0f;
                    Q::run(ru + boff, i0, cu, scu, offu);
                    au = q4_fma(du, q4f_unit_dot<Q, 2>(cu, scu, offu, qu, su), au);
                }
            }
            float gv = q4_sum16(it, ag) * sc_g;
            float uv = q4_sum16(it, au) * sc_u;
            if (on && lane == 0) {
                if (a.clamp_limit > 0.0f) {
                    if (gv > a.clamp_limit) gv = a.clamp_limit;
                    if (uv > a.clamp_limit) uv = a.clamp_limit;
                    if (uv < -a.clamp_limit) uv = -a.clamp_limit;
                }
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
            }
            return;
        }
    }

    if (n_in <= 8192) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    ag = q4k_glm53_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src);
    au = q4k_glm53_row_dot16<TYPE>(lane, ru, on ? n_in : 0, x_src);
    float gv = q4_sum16(it, ag) * sc_g;
    float uv = q4_sum16(it, au) * sc_u;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            if (gv > a.clamp_limit) gv = a.clamp_limit;
            if (uv > a.clamp_limit) uv = a.clamp_limit;
            if (uv < -a.clamp_limit) uv = -a.clamp_limit;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

// Batched single-tensor routed-expert GEMV (used when gate & up have distinct quant types).
// Grid: (ceil(n_out / 16), top_k, T), block: 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_moe_proj_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_proj_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    if (bg == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    if constexpr (q4fq<TYPE>::ok) {
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_glm53_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            float acc = 0.0f;
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    acc = q4_fma(d_lds[u], q4f_unit_dot<Q, 2>(cg, scg, offg, q_lds + 16 * u, Q::OFF ? s_lds[u] : 0.0f),
                                 acc);
                }
            }
            const float v = q4_sum16(it, acc) * a.w_g.scale;
            if (on && lane == 0) {
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
            }
            return;
        }
    }

    if (n_in <= 8192) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    const float acc = q4k_glm53_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src);
    const float v   = q4_sum16(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

// Batched per-head GEMV/GEMM for absorbed MLA k_b / v_b (replaces H launches/layer with 1).
// Grid: (ceil(n_out / 16), H, T), block: 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_head_mm_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_head_mm_body: NT is 256");
    const int h = it.by();
    const int t = it.bz();
    if (h >= a.H || t >= a.T) return;
    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const float * x_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const row = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    if constexpr (q4fq<TYPE>::ok) {
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_glm53_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            float acc = 0.0f;
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    int   c[8];
                    float sc[Q::NS];
                    float off = 0.0f;
                    Q::run(row + boff, i0, c, sc, off);
                    acc = q4_fma(d_lds[u], q4f_unit_dot<Q, 2>(c, sc, off, q_lds + 16 * u, Q::OFF ? s_lds[u] : 0.0f), acc);
                }
            }
            const float v = q4_sum16(it, acc) * a.w_g.scale;
            if (on && lane == 0) {
                a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
            }
            return;
        }
    }

    if (n_in <= 8192) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    const float acc = q4k_glm53_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src);
    const float v   = q4_sum16(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Single-pass P=1 Q8_1 cooperative SMEM quantizer (8 threads / 32-element block, static SMEM up to n_in=8192).
template <int NT>
Q4_DEV void q4k_glm53_quant_lds_q8p1(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                     float * s_lds) {
    const int     nb    = n_in >> 5;
    const int     u0    = it.tid() >> 3;
    const int     l8    = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            q4glm_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 1));
        const float d     = amax / 127.0f;
        const float inv   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t    wh    = 0u;
        int         sum_q = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            int q = (int) q4_rintf(xv[k] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            sum_q += q;
            wh |= ((uint32_t) (q & 0xff)) << (8 * k);
        }
        sum_q += q4_shfl_xor(it, sum_q, 4);
        sum_q += q4_shfl_xor(it, sum_q, 2);
        sum_q += q4_shfl_xor(it, sum_q, 1);
        if (active) {
            q_lds[8 * u + l8] = (int) wh;
            if (l8 == 0) {
                d_lds[u] = d;
                s_lds[u] = (float) sum_q;
            }
        }
    }
    q4_sync(it);
}

Q4_DEV float q4k_glm53_q4_0_dot_p1(const uint8_t * blk, const int * qu, float su) {
    const float d = q4_f16_to_f32((uint16_t) q4q_ld16(blk));
    int         acc = 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        const uint32_t w = q4q_ld32h(blk + 2 + 4 * m);
        acc = q4_dp4a((int) (w & 0x0f0f0f0fu), qu[m], acc);
        acc = q4_dp4a((int) ((w >> 4) & 0x0f0f0f0fu), qu[m + 4], acc);
    }
    return d * ((float) acc - 8.0f * su);
}

template <uint32_t TYPE>
Q4_DEV float q4k_glm53_blk_dot_p1(const uint8_t * row, int u, const int * qu, float su) {
    if constexpr (TYPE == q4::T_Q4_0) {
        return q4k_glm53_q4_0_dot_p1(row + (uint64_t) u * 18u, qu, su);
    } else {
        using D             = q4d<TYPE>;
        using Q             = q4fq<TYPE>;
        const int      e0   = u << 5;
        const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
        const int      i0   = e0 % D::QK;
        int            c[8];
        float          sc[Q::NS];
        float          off = 0.0f;
        Q::run(row + boff, i0, c, sc, off);
        return q4f_unit_dot<Q, 1>(c, sc, off, qu, Q::OFF ? su : 0.0f);
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM GLM-5.3-Flash MoE gate+up+clamped-SwiGLU (zero dynamic LDS).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_moe_gu_clamp_fast_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_gu_clamp_fast_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e     = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool            fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg    = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu    = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;

    const int      n_in  = a.w_g.n_in;
    const int      n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const int      nb    = n_in >> 5;
    const uint64_t rb_g  = a.w_g.row_bytes;
    const uint64_t rb_u  = fused ? a.w_g.row_bytes : a.w_u.row_bytes;
    const float    sc_g  = a.w_g.scale;
    const float    sc_u  = fused ? a.w_g.scale : a.w_u.scale;
    const float *  x_src = a.x + (size_t) t * (size_t) n_in;

    __shared__ int   q_lds[8 * 256];
    __shared__ float d_lds[256];
    __shared__ float s_lds[256];
    q4k_glm53_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru   = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            const int * const qu = q_lds + 8 * u;
            const float       du = d_lds[u];
            const float       su = s_lds[u];
            ag                   = q4_fma(du, q4k_glm53_blk_dot_p1<TYPE>(rg, u, qu, su), ag);
            au                   = q4_fma(du, q4k_glm53_blk_dot_p1<TYPE>(ru, u, qu, su), au);
        }
    }
    float gv = q4glm_sum8(it, ag) * sc_g;
    float uv = q4glm_sum8(it, au) * sc_u;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            if (gv > a.clamp_limit) gv = a.clamp_limit;
            if (uv > a.clamp_limit) uv = a.clamp_limit;
            if (uv < -a.clamp_limit) uv = -a.clamp_limit;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM GLM-5.3-Flash MoE single-proj GEMV (zero dynamic LDS).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_moe_proj_fast_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_proj_fast_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e  = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    if (bg == nullptr) return;

    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    const int     nb    = n_in >> 5;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;

    __shared__ int   q_lds[8 * 256];
    __shared__ float d_lds[256];
    __shared__ float s_lds[256];
    q4k_glm53_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float acc = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            acc = q4_fma(d_lds[u], q4k_glm53_blk_dot_p1<TYPE>(rg, u, q_lds + 8 * u, s_lds[u]), acc);
        }
    }
    const float v = q4glm_sum8(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM absorbed-MLA per-head k_b / v_b GEMV (n_in <= 2048, 2.5 KiB SMEM).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_glm53_head_mm_fast_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_head_mm_fast_body: NT is 256");
    const int h = it.by();
    const int t = it.bz();
    if (h >= a.H || t >= a.T) return;
    const uint8_t * const base  = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const int             nb    = n_in >> 5;
    const float *         x_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;

    __shared__ int   q_lds[8 * 64];
    __shared__ float d_lds[64];
    __shared__ float s_lds[64];
    q4k_glm53_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const row  = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    float acc = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            acc = q4_fma(d_lds[u], q4k_glm53_blk_dot_p1<TYPE>(row, u, q_lds + 8 * u, s_lds[u]), acc);
        }
    }
    const float v = q4glm_sum8(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

// H40c tiled multi-token Q8P1 absorbed-MLA per-head k_b / v_b prefill kernel (BT=8, n_in <= 512, 5 KiB SMEM):
// quantizes BT=8 token activations into static SMEM once and reuses each weight block across all 8 tokens.
template <int NT, uint32_t TYPE, int BT>
Q4_DEV void q4k_glm53_head_mm_prefill_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256 && BT == 8, "q4k_glm53_head_mm_prefill_body: NT=256, BT=8");
    const int h  = it.by();
    const int t0 = it.bz() * BT;
    if (h >= a.H || t0 >= a.T) return;
    const int             t_cnt = ((a.T - t0) < BT) ? (a.T - t0) : BT;
    const uint8_t * const base  = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const int             nb    = n_in >> 5;

    __shared__ int   q_lds[BT][8 * 16];
    __shared__ float d_lds[BT][16];
    __shared__ float s_lds[BT][16];
    for (int tt = 0; tt < BT; ++tt) {
        const int           tsrc  = t0 + ((tt < t_cnt) ? tt : 0);
        const float * const x_src = a.x + ((size_t) tsrc * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
        q4k_glm53_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds[tt], d_lds[tt], s_lds[tt]);
    }

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const row  = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    float acc[BT];
    Q4_UNROLL
    for (int tt = 0; tt < BT; ++tt) {
        acc[tt] = 0.0f;
    }
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            Q4_UNROLL
            for (int tt = 0; tt < BT; ++tt) {
                acc[tt] = q4_fma(d_lds[tt][u], q4k_glm53_blk_dot_p1<TYPE>(row, u, q_lds[tt] + 8 * u, s_lds[tt][u]),
                                 acc[tt]);
            }
        }
    }
    Q4_UNROLL
    for (int tt = 0; tt < BT; ++tt) {
        acc[tt] = q4glm_sum8(it, acc[tt]) * a.w_g.scale;
    }
    if (on && lane == 0) {
        Q4_UNROLL
        for (int tt = 0; tt < BT; ++tt) {
            if (tt < t_cnt) {
                a.out[((size_t) (t0 + tt) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = acc[tt];
            }
        }
    }
}
#endif

void q4g_glm53_ext(q4g_stream_t s, const q4a_glm53 & a);
void q4g_glm53_check();
