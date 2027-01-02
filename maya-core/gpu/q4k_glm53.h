// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_glm53.h - portable CUDA / HIP / CPU-emu device kernels for GLM-5.3-Flash
// (glm5-next: 4-stream mHC with Sinkhorn-Knopp, KDA linear attention,
// NoPE absorbed-MLA + DSA kpool indexer, asymmetric SwiGLU-clamp, sigmoid MoE).
#pragma once
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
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
// Clean-room INT8 Latent KV layout (kv_fmt == 3):
//   Per row of KVR channels: KVR signed int8 codes followed by ceil(KVR / 32)
//   IEEE FP16 scales (1 scale per contiguous 32-channel group), aligned to 16 B.
//   For KVR == 512: 512 + 16 * 2 = 544 bytes/row (16-byte coalesced loads).
// -----------------------------------------------------------------------------

Q4_HD size_t q4glm_lat_q8_row_bytes(int32_t kvr) {
    if (kvr <= 0) return 0u;
    const size_t n_grp = ((size_t) kvr + 31u) >> 5;
    return (((size_t) kvr + n_grp * 2u) + 15u) & ~(size_t) 15u;
}

Q4_DEV float q4glm_lat_q8_scale(const uint8_t * row, int32_t kvr, int32_t grp) {
    const uint8_t * const sp = row + (size_t) kvr + (size_t) grp * 2u;
    const uint16_t        h  = (uint16_t) sp[0] | ((uint16_t) sp[1] << 8);
    return q4_f16_to_f32(h);
}

Q4_DEV float q4glm_lat_q8_elem(const uint8_t * row, int32_t kvr, int32_t col) {
    return (float) (int) (int8_t) row[col] * q4glm_lat_q8_scale(row, kvr, col >> 5);
}

Q4_DEV void q4glm_ld4_q8_f32(const uint8_t * row, int32_t kvr, int32_t col,
                             float & v0, float & v1, float & v2, float & v3) {
    // Caller ensures (col & 31) <= 28 so all 4 channels share one 32-channel scale group.
    const float sc = q4glm_lat_q8_scale(row, kvr, col >> 5);
    uint32_t    w  = 0u;
    memcpy(&w, row + (size_t) col, 4);
    v0 = (float) (int) (int8_t) (w & 0xffu) * sc;
    v1 = (float) (int) (int8_t) ((w >> 8) & 0xffu) * sc;
    v2 = (float) (int) (int8_t) ((w >> 16) & 0xffu) * sc;
    v3 = (float) (int) (int8_t) (w >> 24) * sc;
}

Q4_DEV uint16_t q4glm_clamp_f16(float v) {
    if (!(v == v)) return 0u;
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    return q4_f32_to_f16(v);
}

Q4_DEV uint16_t q4glm_sanitize_f16(uint16_t h) {
    const uint16_t abs_h = h & 0x7fffu;
    if (abs_h >= 0x7c00u) {
        return (abs_h == 0x7c00u) ? (uint16_t) ((h & 0x8000u) | 0x7bffu) : 0u;
    }
    return h;
}

// 16-byte coalesced decode of 16 contiguous int8 codes (sharing one 32-ch group scale) to 16 FP16 values.
Q4_DEV void q4glm_ld16_q8_f16(const uint8_t * row, int32_t kvr, int32_t col16, uint16_t * dst16) {
    const float sc = q4glm_lat_q8_scale(row, kvr, col16 >> 5);
    q4f_w4      w;
    if ((((uintptr_t) (row + (size_t) col16)) & 15u) == 0u) {
        w = q4f_ld16(row + (size_t) col16);
    } else {
        memcpy(&w, row + (size_t) col16, 16);
    }
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = w.v[i];
        dst16[4 * i + 0] = q4glm_clamp_f16((float) (int) (int8_t) (u & 0xffu) * sc);
        dst16[4 * i + 1] = q4glm_clamp_f16((float) (int) (int8_t) ((u >> 8) & 0xffu) * sc);
        dst16[4 * i + 2] = q4glm_clamp_f16((float) (int) (int8_t) ((u >> 16) & 0xffu) * sc);
        dst16[4 * i + 3] = q4glm_clamp_f16((float) (int) (int8_t) (u >> 24) * sc);
    }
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
    if (idx < lat_n && a.kv_fmt != 3) {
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

// Per-group-of-32 symmetric int8 + FP16-scale encoder for GLM-5.3 latent KV (kv_fmt == 3, 544 B/row at KVR=512).
// Grid: (T), Block: NT (256 = 16 subgroups of 16 lanes; 1 subgroup per 32-channel group, zero LDS, zero barriers).
template <int NT>
Q4_DEV void q4k_glm53_dsa_lat_quant_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT % 16 == 0 && NT <= Q4_NT_MAX, "q4k_glm53_dsa_lat_quant_body: NT multiple of 16");
    const int32_t t = it.bx();
    if (t >= a.T || a.KVR <= 0 || a.kv_cap <= 0 || a.x == nullptr || a.state == nullptr) return;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t pos  = pos0 + t;
    if (pos < 0 || pos >= a.kv_cap) return;

    const int32_t       n_grp  = (a.KVR + 31) >> 5;
    const size_t        stride = q4glm_lat_q8_row_bytes(a.KVR);
    const float * const src    = a.x + (size_t) t * (size_t) a.KVR;
    uint8_t * const     dst    = reinterpret_cast<uint8_t *>(a.state) + (size_t) pos * stride;

    const int32_t g16 = q4_group16(it);
    const int32_t l16 = q4_lane16(it);
    constexpr int NG  = NT / 16;

    for (int32_t grp0 = 0; grp0 < n_grp; grp0 += NG) {
        const int32_t grp = grp0 + g16;
        const bool    act = (grp < n_grp);
        const int32_t c0  = grp * 32 + l16 * 2;
        const int32_t c1  = c0 + 1;
        float         v0  = (act && c0 < a.KVR) ? src[c0] : 0.0f;
        float         v1  = (act && c1 < a.KVR) ? src[c1] : 0.0f;
        if (!(v0 == v0 && q4_fabsf(v0) < 3.402823466e+38f)) v0 = 0.0f;
        if (!(v1 == v1 && q4_fabsf(v1) < 3.402823466e+38f)) v1 = 0.0f;

        const float amax  = q4_max16(it, q4_max(q4_fabsf(v0), q4_fabsf(v1)));
        float       s_raw = amax * (1.0f / 127.0f);
        if (s_raw > 65504.0f) s_raw = 65504.0f;
        const uint16_t sf16  = q4_f32_to_f16(s_raw);
        const float    sc    = q4_f16_to_f32(sf16);
        const float    inv_s = (sc > 0.0f && sc == sc && sc < 3.402823466e+38f) ? (1.0f / sc) : 0.0f;

        if (act && c0 < a.KVR) {
            float q0 = (inv_s > 0.0f) ? q4x_roundf(v0 * inv_s) : 0.0f;
            if (q0 > 127.0f) q0 = 127.0f;
            if (q0 < -127.0f) q0 = -127.0f;
            dst[c0] = (uint8_t) (int8_t) (int32_t) q0;
        }
        if (act && c1 < a.KVR) {
            float q1 = (inv_s > 0.0f) ? q4x_roundf(v1 * inv_s) : 0.0f;
            if (q1 > 127.0f) q1 = 127.0f;
            if (q1 < -127.0f) q1 = -127.0f;
            dst[c1] = (uint8_t) (int8_t) (int32_t) q1;
        }
        if (act && l16 == 0) {
            const size_t soff = (size_t) a.KVR + (size_t) grp * 2u;
            dst[soff]         = (uint8_t) (sf16 & 0xffu);
            dst[soff + 1u]    = (uint8_t) ((sf16 >> 8) & 0xffu);
        }
    }
    if (it.tid() == 0) {
        for (size_t p_pad = (size_t) a.KVR + (size_t) n_grp * 2u; p_pad < stride; ++p_pad) {
            dst[p_pad] = 0u;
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

Q4_DEV void q4glm_pow2_scale(float amax, int target_exp, float & fwd, float & inv) {
    if (!(amax > 0.0f) || (q4_as_u32(amax) & 0x7f800000u) == 0x7f800000u) {
        fwd = 1.0f;
        inv = 1.0f;
        return;
    }
    const int raw_e = (int) ((q4_as_u32(amax) >> 23) & 0xffu) - 127;
    int       sh    = target_exp - raw_e;
    if (sh > 60) sh = 60;
    if (sh < -60) sh = -60;
    fwd = q4_as_f32((uint32_t) (sh + 127) << 23);
    inv = q4_as_f32((uint32_t) (-sh + 127) << 23);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
Q4_DEV void q4glm_v70_mma884_rc(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4glm_v70_mma884_rr(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4glm_s80_ldsm_x4_addr(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void) a; r0 = r1 = r2 = r3 = 0u;
#endif
}

Q4_DEV void q4glm_s80_ldsm_x2_addr(uint32_t & r0, uint32_t & r1, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) a; r0 = r1 = 0u;
#endif
}

Q4_DEV void q4glm_s80_ldsm_x2_t_addr(uint32_t & r0, uint32_t & r1, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) a; r0 = r1 = 0u;
#endif
}

Q4_DEV void q4glm_s80_mma_f16_f32(float * d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4glm_s80_mma_f16_f16(uint32_t * d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                  uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}
#endif

// 128x128 FP16 WMMA DSA indexer scorer (4 tokens x 32 heads = 128 M rows x 128 pools N, ID = 128 in two BK=64 steps).
// Clean-room implementation for CUDA sm_70+, sm_80+, and HIP RDNA3/4 (37.5 KiB SMEM <= 48 KiB).
Q4_HD constexpr size_t q4a_glm53_dsa_score_wmma_lds() {
    // s_q[128*72] (18432 B) + s_k[128*72] (18432 B) + s_qsc[128] + s_ksc[128] + s_iw[128] + s_qfwd[128] + s_kfwd[128]
    return 18432u + 18432u + 5u * 512u;
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_score_wmma_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_dsa_score_wmma_body: NT is 256");
#if ((defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700) || defined(Q4_MMA_AMD_WMMA)) && \
    !defined(Q4_GPU_EMU)
    if (a.IH != 32 || a.ID != 128 || a.T <= 0 || a.n_pools <= 0) return;
    constexpr int LD = 72;  // 64 + 8 halfs (16-byte aligned, bank-conflict-free)
    const int32_t p0 = it.bx() * 128;
    const int32_t t0 = it.by() * 4;
    if (p0 >= a.n_pools || t0 >= a.T) return;

    unsigned char * p_lds  = lds;
    uint16_t *      s_q    = reinterpret_cast<uint16_t *>(p_lds); p_lds += 18432u;
    uint16_t *      s_k    = reinterpret_cast<uint16_t *>(p_lds); p_lds += 18432u;
    float *         s_qsc  = reinterpret_cast<float *>(p_lds);    p_lds += 512u;
    float *         s_ksc  = reinterpret_cast<float *>(p_lds);    p_lds += 512u;
    float *         s_iw   = reinterpret_cast<float *>(p_lds);    p_lds += 512u;
    float *         s_qfwd = reinterpret_cast<float *>(p_lds);    p_lds += 512u;
    float *         s_kfwd = reinterpret_cast<float *>(p_lds);

    const int     tid   = it.tid();
    const int     warp  = tid >> 5;
    const int     lane  = tid & 31;
    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) (a.ID * a.IH)));
    const size_t  kstr  = (a.idx_fmt == 1) ? q4glm_idx_i8_stride(128) : 0u;
    const uint8_t * const k_u8 = (a.idx_fmt == 1) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;

    // 1. Precompute full-row power-of-2 scales for Q[128] and K[128] plus iw[128] * scale (2 threads/row).
    {
        const int r   = tid >> 1;
        const int hf  = tid & 1;
        const int tt  = r >> 5;
        const int ih  = r & 31;
        const int t   = t0 + tt;
        float     amq = 0.0f;
        if (t < a.T) {
            const float * const qp = a.x + ((size_t) t * 32u + (size_t) ih) * 128u + (size_t) (hf * 64);
            for (int e = 0; e < 64; ++e) {
                const float av = q4_fabsf(qp[e]);
                if (av > amq) amq = av;
            }
        }
        const float amq_o = q4_shfl_xor(it, amq, 1);
        if (amq_o > amq) amq = amq_o;
        if (hf == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4glm_pow2_scale(amq, 7, fwd, inv);
            s_qfwd[r] = fwd;
            s_qsc[r]  = inv;
            s_iw[r]   = (t < a.T) ? (a.x2[(size_t) t * 32u + (size_t) ih] * scale) : 0.0f;
        }

        const int p = p0 + r;
        if (a.idx_fmt == 1) {
            if (hf == 0) {
                if (p < a.n_pools) {
                    const uint8_t * const kr   = k_u8 + (size_t) p * kstr;
                    const uint16_t        sf16 = (uint16_t) kr[128] | ((uint16_t) kr[129] << 8);
                    s_kfwd[r]                  = 1.0f;
                    s_ksc[r]                   = q4_f16_to_f32(sf16);
                } else {
                    s_kfwd[r] = 1.0f;
                    s_ksc[r]  = 0.0f;
                }
            }
        } else {
            float amk = 0.0f;
            if (p < a.n_pools) {
                const float * const kp = a.x3 + (size_t) p * 128u + (size_t) (hf * 64);
                for (int e = 0; e < 64; ++e) {
                    const float av = q4_fabsf(kp[e]);
                    if (av > amk) amk = av;
                }
            }
            const float amk_o = q4_shfl_xor(it, amk, 1);
            if (amk_o > amk) amk = amk_o;
            if (hf == 0) {
                float fwd = 1.0f, inv = 1.0f;
                q4glm_pow2_scale(amk, 7, fwd, inv);
                s_kfwd[r] = fwd;
                s_ksc[r]  = (p < a.n_pools) ? inv : 0.0f;
            }
        }
    }
    q4_sync(it);

    // 2. Tile M=128 (4 toks x 32 heads) x N=128 pools across 8 warps:
    //    wm = warp >> 2 (0..1 -> 2 tokens/warp = 64 M rows), wn = warp & 3 (0..3 -> 32 pools/warp).
    const int wm = warp >> 2;
    const int wn = warp & 3;

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float acc[4][4][4];  // [m_tile 0..3][n_tile 0..3][4 floats]
    Q4_UNROLL
    for (int mt = 0; mt < 4; ++mt)
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float acc[4][2][8];  // [m_tile 0..3][n_tile16 0..1][8 floats]
    Q4_UNROLL
    for (int mt = 0; mt < 4; ++mt)
        Q4_UNROLL
        for (int np = 0; np < 2; ++np)
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) acc[mt][np][k] = 0.0f;
#else
    q4_wmma_f8 acc[4][2];
    Q4_UNROLL
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = q4_wmma_f8{};
        acc[mt][1] = q4_wmma_f8{};
    }
#endif

    // 3. Two BK=64 passes across ID=128.
    for (int k0 = 0; k0 < 128; k0 += 64) {
        // Cooperatively stage s_q[128 x 64] and s_k[128 x 64] (each thread handles 32 elements = 1 half of 1 row).
        for (int idx = tid; idx < 128 * 16; idx += NT) {
            const int   r   = idx >> 4;
            const int   c4  = (idx & 15) * 4;
            const int   tt  = r >> 5;
            const int   ih  = r & 31;
            const int   t   = t0 + tt;
            uint16_t *  dq  = s_q + (size_t) r * LD + c4;
            if (t < a.T) {
                const float * const qp  = a.x + ((size_t) t * 32u + (size_t) ih) * 128u + (size_t) (k0 + c4);
                const float         fwd = s_qfwd[r];
                dq[0] = q4glm_clamp_f16(qp[0] * fwd);
                dq[1] = q4glm_clamp_f16(qp[1] * fwd);
                dq[2] = q4glm_clamp_f16(qp[2] * fwd);
                dq[3] = q4glm_clamp_f16(qp[3] * fwd);
            } else {
                dq[0] = dq[1] = dq[2] = dq[3] = 0u;
            }
            const int  p  = p0 + r;
            uint16_t * dk = s_k + (size_t) r * LD + c4;
            if (p < a.n_pools) {
                if (a.idx_fmt == 1) {
                    const uint8_t * const kr = k_u8 + (size_t) p * kstr + (size_t) (k0 + c4);
                    dk[0] = q4_f32_to_f16((float) (int) (int8_t) kr[0]);
                    dk[1] = q4_f32_to_f16((float) (int) (int8_t) kr[1]);
                    dk[2] = q4_f32_to_f16((float) (int) (int8_t) kr[2]);
                    dk[3] = q4_f32_to_f16((float) (int) (int8_t) kr[3]);
                } else {
                    const float * const kp  = a.x3 + (size_t) p * 128u + (size_t) (k0 + c4);
                    const float         fwd = s_kfwd[r];
                    dk[0] = q4glm_clamp_f16(kp[0] * fwd);
                    dk[1] = q4glm_clamp_f16(kp[1] * fwd);
                    dk[2] = q4glm_clamp_f16(kp[2] * fwd);
                    dk[3] = q4glm_clamp_f16(kp[3] * fwd);
                }
            } else {
                dk[0] = dk[1] = dk[2] = dk[3] = 0u;
            }
        }
        q4_sync(it);

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        Q4_UNROLL
        for (int ks = 0; ks < 64; ks += 16) {
            uint32_t af[4][4];
            Q4_UNROLL
            for (int mt = 0; mt < 4; ++mt) {
                const uint16_t * qa = s_q + (size_t) (wm * 64 + mt * 16 + (lane & 15)) * LD + ks + (lane >> 4) * 8;
                q4glm_s80_ldsm_x4_addr(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                       (unsigned) __cvta_generic_to_shared(qa));
            }
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                const uint16_t * kb = s_k + (size_t) (wn * 32 + nt * 8 + (lane & 7)) * LD + ks + ((lane >> 3) & 1) * 8;
                q4glm_s80_ldsm_x2_addr(b0, b1, (unsigned) __cvta_generic_to_shared(kb));
                Q4_UNROLL
                for (int mt = 0; mt < 4; ++mt) {
                    q4glm_s80_mma_f16_f32(acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                }
            }
        }
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int a_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
        const int b_off = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
        Q4_UNROLL
        for (int ks = 0; ks < 64; ks += 8) {
            uint4 av[4];
            Q4_UNROLL
            for (int mt = 0; mt < 4; ++mt) {
                av[mt] = *reinterpret_cast<const uint4 *>(s_q + (size_t) (wm * 64 + mt * 16 + a_off) * LD + ks);
            }
            Q4_UNROLL
            for (int np = 0; np < 2; ++np) {
                const uint4 bv = *reinterpret_cast<const uint4 *>(s_k + (size_t) (wn * 32 + np * 16 + b_off) * LD + ks);
                Q4_UNROLL
                for (int mt = 0; mt < 4; ++mt) {
                    q4glm_v70_mma884_rc(acc[mt][np], av[mt].x, av[mt].y, bv.x, bv.y);
                    q4glm_v70_mma884_rc(acc[mt][np], av[mt].z, av[mt].w, bv.z, bv.w);
                }
            }
        }
#else
        const int row = lane & 15;
        const int hi  = lane >> 4;
        auto ld_h = [](const uint16_t * ptr, int r, int k_off, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
            q4_wmma_h8 f;
            const uint16_t * p = ptr + (size_t) r * LD + k_off + h_half * 8;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(p[k]);
            return f;
#else
            (void) h_half;
            q4_wmma_h16 f;
            const uint16_t * p = ptr + (size_t) r * LD + k_off;
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(p[k]);
            return f;
#endif
        };
        auto do_wmma = [](auto af, auto bf, q4_wmma_f8 c) -> q4_wmma_f8 {
#if Q4_MMA_AMD_WMMA == 12
            return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
#else
            return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
#endif
        };
        Q4_UNROLL
        for (int ks = 0; ks < 64; ks += 16) {
            Q4_UNROLL
            for (int np = 0; np < 2; ++np) {
                const auto kf = ld_h(s_k, wn * 32 + np * 16 + row, ks, hi);
                Q4_UNROLL
                for (int mt = 0; mt < 4; ++mt) {
                    const auto qf = ld_h(s_q, wm * 64 + mt * 16 + row, ks, hi);
                    acc[mt][np]   = do_wmma(qf, kf, acc[mt][np]);
                }
            }
        }
#endif
        q4_sync(it);
    }

    // 4. ReLU + weighted head sum + causal mask writeout (warp-internal reduction, zero SMEM).
    auto write_score = [&](int t, int p, float val) {
        if (t >= a.T || p >= a.n_pools) return;
        if (a.d_pos != nullptr && a.KPOOL > 0) {
            const int32_t pos   = a.d_pos[0] + t;
            const int32_t n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
            if (p >= n_vis) {
                a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = -3.402823466e+38f;
                return;
            }
        }
        a.scores[(size_t) t * (size_t) a.n_pools + (size_t) p] = val;
    };

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g  = lane >> 2;
    const int q2 = (lane & 3) * 2;
    Q4_UNROLL
    for (int tt = 0; tt < 2; ++tt) {
        const int   t   = t0 + wm * 2 + tt;
        const int   m0  = (wm * 2 + tt) * 32;
        const float qs0 = s_qsc[m0 + g],      w0  = s_iw[m0 + g];
        const float qs8 = s_qsc[m0 + g + 8],  w8  = s_iw[m0 + g + 8];
        const float q16 = s_qsc[m0 + g + 16], w16 = s_iw[m0 + g + 16];
        const float q24 = s_qsc[m0 + g + 24], w24 = s_iw[m0 + g + 24];
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            const int   pl  = wn * 32 + nt * 8 + q2;
            const float ks0 = s_ksc[pl], ks1 = s_ksc[pl + 1];
            const float * a0 = acc[tt * 2 + 0][nt];
            const float * a1 = acc[tt * 2 + 1][nt];
            float s0 = 0.0f, s1 = 0.0f;
            float d;
            d = a0[0] * qs0 * ks0; if (d > 0.0f) s0 = q4_fma(d, w0, s0);
            d = a0[2] * qs8 * ks0; if (d > 0.0f) s0 = q4_fma(d, w8, s0);
            d = a1[0] * q16 * ks0; if (d > 0.0f) s0 = q4_fma(d, w16, s0);
            d = a1[2] * q24 * ks0; if (d > 0.0f) s0 = q4_fma(d, w24, s0);
            d = a0[1] * qs0 * ks1; if (d > 0.0f) s1 = q4_fma(d, w0, s1);
            d = a0[3] * qs8 * ks1; if (d > 0.0f) s1 = q4_fma(d, w8, s1);
            d = a1[1] * q16 * ks1; if (d > 0.0f) s1 = q4_fma(d, w16, s1);
            d = a1[3] * q24 * ks1; if (d > 0.0f) s1 = q4_fma(d, w24, s1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            if (g == 0) {
                write_score(t, p0 + pl, s0);
                write_score(t, p0 + pl + 1, s1);
            }
        }
    }
#elif defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int d_r = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_c = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    Q4_UNROLL
    for (int tt = 0; tt < 2; ++tt) {
        const int   t   = t0 + wm * 2 + tt;
        const int   m0  = (wm * 2 + tt) * 32;
        const float qr0 = s_qsc[m0 + d_r],      wr0 = s_iw[m0 + d_r];
        const float qr2 = s_qsc[m0 + d_r + 2],  wr2 = s_iw[m0 + d_r + 2];
        const float q16 = s_qsc[m0 + 16 + d_r], w16 = s_iw[m0 + 16 + d_r];
        const float q18 = s_qsc[m0 + 18 + d_r], w18 = s_iw[m0 + 18 + d_r];
        Q4_UNROLL
        for (int np = 0; np < 2; ++np) {
            const float * a0 = acc[tt * 2 + 0][np];
            const float * a1 = acc[tt * 2 + 1][np];
            const int     cb = wn * 32 + np * 16 + d_c;
            const int     co[4] = {0, 1, 4, 5};
            const int     i0[4] = {0, 1, 4, 5};
            const int     i2[4] = {2, 3, 6, 7};
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                const float ks = s_ksc[cb + co[c]];
                float       s  = 0.0f;
                float       d;
                d = a0[i0[c]] * qr0 * ks; if (d > 0.0f) s = q4_fma(d, wr0, s);
                d = a0[i2[c]] * qr2 * ks; if (d > 0.0f) s = q4_fma(d, wr2, s);
                d = a1[i0[c]] * q16 * ks; if (d > 0.0f) s = q4_fma(d, w16, s);
                d = a1[i2[c]] * q18 * ks; if (d > 0.0f) s = q4_fma(d, w18, s);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s += __shfl_xor_sync(0xffffffffu, s, 16);
                if (d_r == 0) {
                    write_score(t, p0 + cb + co[c], s);
                }
            }
        }
    }
#else
    const int row = lane & 15;
    const int hi  = lane >> 4;
    Q4_UNROLL
    for (int tt = 0; tt < 2; ++tt) {
        const int t  = t0 + wm * 2 + tt;
        const int m0 = (wm * 2 + tt) * 32;
        Q4_UNROLL
        for (int np = 0; np < 2; ++np) {
            const int   pl = wn * 32 + np * 16 + row;
            const float ks = s_ksc[pl];
            float       s  = 0.0f;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
#if Q4_MMA_AMD_WMMA == 12
                const int rh = hi * 8 + i;
#else
                const int rh = 2 * i + hi;
#endif
                const float d0 = acc[tt * 2 + 0][np][i] * s_qsc[m0 + rh] * ks;
                if (d0 > 0.0f) s = q4_fma(d0, s_iw[m0 + rh], s);
                const float d1 = acc[tt * 2 + 1][np][i] * s_qsc[m0 + 16 + rh] * ks;
                if (d1 > 0.0f) s = q4_fma(d1, s_iw[m0 + 16 + rh], s);
            }
            s += q4_shfl_xor(it, s, 16);
            if (hi == 0) {
                write_score(t, p0 + pl, s);
            }
        }
    }
#endif
#else
    (void) it; (void) lds; (void) a;
#endif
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

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// -----------------------------------------------------------------------------
// 64-block x 512-thread Multi-Block Top-K for n_kv >= 32,768 (bit-exact with dsa_select).
// Scratch layout per token (48 KiB = 12,288 uint32_t):
//   [0 .. 2047]       : g_hist[2048]   (global 11-bit top-bit histogram)
//   [2048 .. 2055]    : g_meta[8]      (0:bin1, 1:bin1_cnt, 2:rem1, 3:n_gt, 4:n_eq, 5:overflow, 6:vis, 7:take)
//   [2056 .. 6663]    : cand_k[4608]   (up to 512 gt + 4096 eq candidates)
//   [6664 .. 11271]   : cand_p[4608]   (corresponding pool indices)
// -----------------------------------------------------------------------------
Q4_HD constexpr size_t q4a_glm53_dsa_select_mb_tok_u32() { return 12288u; }
Q4_HD constexpr int32_t q4a_glm53_dsa_select_mb_blocks() { return 64; }
Q4_HD constexpr int32_t q4a_glm53_dsa_select_mb_eq_cap() { return 4096; }

template <int NT>
Q4_DEV void q4k_glm53_dsa_select_mb_hist_body(const q4_item & it, const q4a_glm53 a, int32_t t0, uint32_t * scratch) {
    static_assert(NT == 512, "q4k_glm53_dsa_select_mb_hist_body: NT is 512");
    const int32_t b     = it.bx();
    const int32_t t_loc = it.by();
    const int32_t t     = t0 + t_loc;
    if (b >= 64 || t >= a.T || a.KPOOL <= 0 || a.n_sel <= 0 || a.top_pools <= 0 || a.top_pools > 512) return;

    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t pos   = pos0 + t;
    const int32_t n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
    const int32_t vis   = (n_vis < a.n_pools) ? n_vis : a.n_pools;
    if (vis <= 0) return;

    __shared__ uint32_t sm_hist[2048];
    const int32_t       tid = it.tid();
    for (int32_t i = tid; i < 2048; i += NT) sm_hist[i] = 0u;
    q4_sync(it);

    const int32_t       chunk = (vis + 63) / 64;
    const int32_t       p_beg = b * chunk;
    const int32_t       p_end = ((p_beg + chunk) < vis) ? (p_beg + chunk) : vis;
    const float * const sc_t  = a.scores + (size_t) t * (size_t) a.n_pools;
    for (int32_t p = p_beg + tid; p < p_end; p += NT) {
        float v = sc_t[p];
        if (!(v == v)) v = -3.402823466e+38f;
        atomicAdd(&sm_hist[q4glm_f32_to_ord(v) >> 21], 1u);
    }
    q4_sync(it);

    uint32_t * const g_hist = scratch + (size_t) t_loc * q4a_glm53_dsa_select_mb_tok_u32();
    for (int32_t i = tid; i < 2048; i += NT) {
        const uint32_t c = sm_hist[i];
        if (c > 0u) atomicAdd(&g_hist[i], c);
    }
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_select_mb_thresh_body(const q4_item & it, const q4a_glm53 a, int32_t t0, uint32_t * scratch) {
    static_assert(NT == 512, "q4k_glm53_dsa_select_mb_thresh_body: NT is 512");
    const int32_t t_loc = it.bx();
    const int32_t t     = t0 + t_loc;
    if (t >= a.T) return;
    if (it.tid() != 0) return;

    const int32_t    pos0   = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t    pos    = pos0 + t;
    const int32_t    n_vis  = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
    const int32_t    vis    = (n_vis < a.n_pools) ? n_vis : a.n_pools;
    const int32_t    take   = (a.top_pools < vis) ? a.top_pools : vis;
    uint32_t * const g_hist = scratch + (size_t) t_loc * q4a_glm53_dsa_select_mb_tok_u32();
    uint32_t * const g_meta = g_hist + 2048u;

    uint32_t acc = 0u, bin = 0u, bcnt = 0u;
    if (take > 0) {
        for (int32_t b = 2047; b >= 0; --b) {
            const uint32_t c = g_hist[b];
            if (acc + c >= (uint32_t) take) {
                bin  = (uint32_t) b;
                bcnt = c;
                break;
            }
            acc += c;
        }
    }
    g_meta[0] = bin;
    g_meta[1] = bcnt;
    g_meta[2] = (take > 0) ? ((uint32_t) take - acc) : 0u;
    g_meta[3] = 0u;  // n_gt
    g_meta[4] = 0u;  // n_eq
    g_meta[5] = (bcnt > (uint32_t) q4a_glm53_dsa_select_mb_eq_cap()) ? 1u : 0u;
    g_meta[6] = (uint32_t) ((vis > 0) ? vis : 0);
    g_meta[7] = (uint32_t) ((take > 0) ? take : 0);
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_select_mb_filter_body(const q4_item & it, const q4a_glm53 a, int32_t t0, uint32_t * scratch) {
    static_assert(NT == 512, "q4k_glm53_dsa_select_mb_filter_body: NT is 512");
    const int32_t b     = it.bx();
    const int32_t t_loc = it.by();
    const int32_t t     = t0 + t_loc;
    if (b >= 64 || t >= a.T) return;

    uint32_t * const g_base = scratch + (size_t) t_loc * q4a_glm53_dsa_select_mb_tok_u32();
    uint32_t * const g_meta = g_base + 2048u;
    const int32_t    vis    = (int32_t) g_meta[6];
    const uint32_t   ovf    = g_meta[5];
    if (vis <= 0 || ovf != 0u) return;

    const uint32_t   bin1   = g_meta[0];
    uint32_t * const cand_k = g_base + 2056u;
    int32_t * const  cand_p = reinterpret_cast<int32_t *>(g_base + 6664u);

    const int32_t       chunk = (vis + 63) / 64;
    const int32_t       p_beg = b * chunk;
    const int32_t       p_end = ((p_beg + chunk) < vis) ? (p_beg + chunk) : vis;
    const float * const sc_t  = a.scores + (size_t) t * (size_t) a.n_pools;

    for (int32_t p = p_beg + it.tid(); p < p_end; p += NT) {
        float v = sc_t[p];
        if (!(v == v)) v = -3.402823466e+38f;
        const uint32_t k  = q4glm_f32_to_ord(v);
        const uint32_t kb = k >> 21;
        if (kb > bin1) {
            const uint32_t pos = atomicAdd(&g_meta[3], 1u);
            if (pos < 512u) {
                cand_k[pos] = k;
                cand_p[pos] = p;
            }
        } else if (kb == bin1) {
            const uint32_t pos = atomicAdd(&g_meta[4], 1u);
            if (pos < (uint32_t) q4a_glm53_dsa_select_mb_eq_cap()) {
                cand_k[512u + pos] = k;
                cand_p[512u + pos] = p;
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_glm53_dsa_select_mb_finish_body(const q4_item & it, const q4a_glm53 a, int32_t t0, uint32_t * scratch) {
    static_assert(NT == 512, "q4k_glm53_dsa_select_mb_finish_body: NT is 512");
    const int32_t t_loc = it.bx();
    const int32_t t     = t0 + t_loc;
    if (t >= a.T || a.KPOOL <= 0 || a.n_sel <= 0 || a.top_pools <= 0 || a.top_pools > 512) return;

    const int32_t   tid   = it.tid();
    const int32_t   pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t   pos   = pos0 + t;
    const int32_t   n_vis = (pos >= 0) ? ((pos + 1) / a.KPOOL) : 0;
    const int32_t   vis   = (n_vis < a.n_pools) ? n_vis : a.n_pools;
    int32_t * const row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;

    for (int32_t s = tid; s < a.n_sel; s += NT) row[s] = -1;
    q4_sync(it);
    if (a.select_tail != 0 && tid == 0) {
        for (int32_t m = 0; m < a.KPOOL - 1; ++m) {
            const int32_t cell = n_vis * a.KPOOL + m;
            const int32_t slot = a.top_pools * a.KPOOL + m;
            if (cell <= pos && slot < a.n_sel) row[slot] = cell;
        }
    }
    if (vis <= 0) return;

    const int32_t    take   = (a.top_pools < vis) ? a.top_pools : vis;
    uint32_t * const g_base = scratch + (size_t) t_loc * q4a_glm53_dsa_select_mb_tok_u32();
    uint32_t * const g_meta = g_base + 2048u;
    const uint32_t   bin1   = g_meta[0];
    const uint32_t   rem1   = g_meta[2];
    const uint32_t   n_gt1  = g_meta[3];
    const uint32_t   n_eq1  = g_meta[4];
    const uint32_t   ovf    = g_meta[5];
    const uint32_t * cand_k = g_base + 2056u;
    const int32_t *  cand_p = reinterpret_cast<const int32_t *>(g_base + 6664u);

    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_k[512];
    __shared__ int32_t  sm_p[512];
    __shared__ uint32_t sm_grp[32];
    __shared__ uint32_t sm_meta[8];

    sm_k[tid] = 0u;
    sm_p[tid] = 0x7fffffff;
    if (tid == 0) {
        sm_meta[0] = bin1 << 21;
        sm_meta[1] = rem1;
        sm_meta[2] = 0u;
        sm_meta[3] = 0u;
    }
    q4_sync(it);

    const float * const sc_t = a.scores + (size_t) t * (size_t) a.n_pools;
    auto read_full = [&](int32_t p) -> uint32_t {
        float v = sc_t[p];
        if (!(v == v)) v = -3.402823466e+38f;
        return q4glm_f32_to_ord(v);
    };

    if (ovf == 0u && n_gt1 < 512u && n_eq1 <= (uint32_t) q4a_glm53_dsa_select_mb_eq_cap()) {
        // Fast path: refine bin1 on the compact cand_eq[0..n_eq1-1] buffer (2 passes: bits 10..20, bits 0..9).
        if ((uint32_t) tid < n_gt1) {
            sm_k[tid] = cand_k[tid];
            sm_p[tid] = cand_p[tid];
        }
        if (tid == 0) sm_meta[2] = n_gt1;
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (uint32_t i = (uint32_t) tid; i < n_eq1; i += (uint32_t) NT) {
            atomicAdd(&sm_hist[(cand_k[512u + i] >> 10) & 0x7ffu], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t acc = 0u, bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) { bin = (uint32_t) b; break; }
                acc += c;
            }
            sm_meta[0] = (bin1 << 21) | (bin << 10);
            sm_meta[1] = rem1 - acc;
        }
        q4_sync(it);

        const uint32_t pref2 = sm_meta[0];
        for (int32_t b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (uint32_t i = (uint32_t) tid; i < n_eq1; i += (uint32_t) NT) {
            const uint32_t k = cand_k[512u + i];
            if ((k & 0xfffffc00u) == pref2) atomicAdd(&sm_hist[k & 0x3ffu], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem2 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) { bin = (uint32_t) b; break; }
                acc += c;
            }
            sm_meta[0] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[0];
        for (uint32_t i = (uint32_t) tid; i < n_eq1; i += (uint32_t) NT) {
            const uint32_t k = cand_k[512u + i];
            if (k > kth) {
                const uint32_t pw = atomicAdd(&sm_meta[2], 1u);
                if (pw < 512u) {
                    sm_k[pw] = k;
                    sm_p[pw] = cand_p[512u + i];
                }
            }
        }
        q4_sync(it);

        const uint32_t n_gt    = sm_meta[2];
        const uint32_t need_eq = ((uint32_t) take > n_gt) ? ((uint32_t) take - n_gt) : 0u;
        if (need_eq > 0u) {
            // Exact ascending-p tie-break on cand_eq: if count(k == kth) <= need_eq take all immediately,
            // otherwise fall back to ascending-p scan on sc_t to preserve deterministic lowest-id ordering.
            if (tid == 0) sm_meta[3] = 0u;
            q4_sync(it);
            for (uint32_t i = (uint32_t) tid; i < n_eq1; i += (uint32_t) NT) {
                if (cand_k[512u + i] == kth) atomicAdd(&sm_meta[3], 1u);
            }
            q4_sync(it);
            const uint32_t tot_kth = sm_meta[3];
            if (tot_kth <= need_eq) {
                for (uint32_t i = (uint32_t) tid; i < n_eq1; i += (uint32_t) NT) {
                    if (cand_k[512u + i] == kth) {
                        const uint32_t pw = atomicAdd(&sm_meta[2], 1u);
                        if (pw < 512u) {
                            sm_k[pw] = kth;
                            sm_p[pw] = cand_p[512u + i];
                        }
                    }
                }
                q4_sync(it);
            } else {
                // Exact ascending-p selection of need_eq ties from sc_t[0..vis-1] (guarantees bit-identity on ties!).
                uint32_t eq_done = 0u;
                for (int32_t base = 0; base < vis && eq_done < need_eq; base += NT) {
                    const int32_t p     = base + tid;
                    const bool    is_eq = (p < vis) && (read_full(p) == kth);
                    sm_hist[tid]        = is_eq ? 1u : 0u;
                    q4_sync(it);
                    if (tid < 32) {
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
                        for (int g = 0; g < 32; ++g) {
                            const uint32_t c = sm_grp[g];
                            sm_grp[g]        = s;
                            s += c;
                        }
                        sm_meta[3] = s;
                    }
                    q4_sync(it);
                    const uint32_t chunk_tot = sm_meta[3];
                    if (chunk_tot > 0u && is_eq) {
                        const uint32_t pw = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                        if (pw < need_eq && (n_gt + pw) < 512u) {
                            sm_k[n_gt + pw] = kth;
                            sm_p[n_gt + pw] = p;
                        }
                    }
                    eq_done += chunk_tot;
                    q4_sync(it);
                }
            }
        }
    } else {
        // Adversarial overflow fallback (e.g. >4096 ties in top bin): exact 2-pass refinement over sc_t[0..vis-1].
        const uint32_t pref1 = bin1 << 21;
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_full(p);
            if ((k & 0xffe00000u) == pref1) atomicAdd(&sm_hist[(k >> 10) & 0x7ffu], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t acc = 0u, bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) { bin = (uint32_t) b; break; }
                acc += c;
            }
            sm_meta[0] = pref1 | (bin << 10);
            sm_meta[1] = rem1 - acc;
        }
        q4_sync(it);

        const uint32_t pref2 = sm_meta[0];
        for (int32_t b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_full(p);
            if ((k & 0xfffffc00u) == pref2) atomicAdd(&sm_hist[k & 0x3ffu], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem2 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) { bin = (uint32_t) b; break; }
                acc += c;
            }
            sm_meta[0] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[0];
        for (int32_t p = tid; p < vis; p += NT) {
            const uint32_t k = read_full(p);
            if (k > kth) {
                const uint32_t pw = atomicAdd(&sm_meta[2], 1u);
                if (pw < 512u) {
                    sm_k[pw] = k;
                    sm_p[pw] = p;
                }
            }
        }
        q4_sync(it);

        const uint32_t n_gt    = sm_meta[2];
        const uint32_t need_eq = ((uint32_t) take > n_gt) ? ((uint32_t) take - n_gt) : 0u;
        uint32_t       eq_done = 0u;
        for (int32_t base = 0; base < vis && eq_done < need_eq; base += NT) {
            const int32_t p     = base + tid;
            const bool    is_eq = (p < vis) && (read_full(p) == kth);
            sm_hist[tid]        = is_eq ? 1u : 0u;
            q4_sync(it);
            if (tid < 32) {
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
                for (int g = 0; g < 32; ++g) {
                    const uint32_t c = sm_grp[g];
                    sm_grp[g]        = s;
                    s += c;
                }
                sm_meta[3] = s;
            }
            q4_sync(it);
            const uint32_t chunk_tot = sm_meta[3];
            if (chunk_tot > 0u && is_eq) {
                const uint32_t pw = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                if (pw < need_eq && (n_gt + pw) < 512u) {
                    sm_k[n_gt + pw] = kth;
                    sm_p[n_gt + pw] = p;
                }
            }
            eq_done += chunk_tot;
            q4_sync(it);
        }
    }

    // 512-element bitonic sort (256 active threads per step): descending key, ascending pool index on tie.
    for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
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
            }
            q4_sync(it);
        }
    }

    if (tid < take) {
        const int32_t p = sm_p[tid];
        if (p >= 0 && p < vis) {
            for (int32_t m = 0; m < a.KPOOL; ++m) {
                const int32_t slot = tid * a.KPOOL + m;
                if (slot < a.n_sel) row[slot] = p * a.KPOOL + m;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Shared Split-KV MLA Partial Reduction (used by Volta sm_70, Ampere+ sm_80+, and RDNA3/4)
// Grid: (H, T), Block: 256 (each thread reduces dims tid and tid + 256 across n_splits <= 32).
// Partial layout:
//   slot = ((t * H) + h) * n_splits + sp
//   part_o[slot * 512 + d]  (unnormalized weighted sum for split sp)
//   part_m[slot]            (per-split softmax max)
//   part_l[slot]            (per-split softmax denominator; 0.0f if split had no valid keys)
// -----------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_glm53_mla_split_reduce_body(const q4_item & it, const q4a_glm53 a, int32_t n_splits,
                                            const float * part_o, const float * part_m, const float * part_l) {
    static_assert(NT == 256, "q4k_glm53_mla_split_reduce_body: NT is 256");
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || n_splits <= 0 || n_splits > 32) return;

    const size_t base_slot = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) n_splits;
    float        ms[32];
    float        ls[32];
    float        mg = q4_neg_inf();
    for (int32_t s = 0; s < n_splits; ++s) {
        const float lv = part_l[base_slot + (size_t) s];
        const float mv = part_m[base_slot + (size_t) s];
        ls[s]          = lv;
        ms[s]          = mv;
        if (lv > 0.0f && mv > mg) mg = mv;
    }
    float lg = 0.0f;
    float ws[32];
    for (int32_t s = 0; s < n_splits; ++s) {
        if (ls[s] > 0.0f) {
            const float w = q4x_expf(ms[s] - mg);
            ws[s]         = w;
            lg            = q4_fma(ls[s], w, lg);
        } else {
            ws[s] = 0.0f;
        }
    }
    const float   inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const int32_t d0    = it.tid();
    const int32_t d1    = d0 + 256;
    float         acc0  = 0.0f;
    float         acc1  = 0.0f;
    for (int32_t s = 0; s < n_splits; ++s) {
        const float w = ws[s];
        if (w > 0.0f) {
            const float * const po = part_o + (base_slot + (size_t) s) * 512u;
            acc0                   = q4_fma(w, po[d0], acc0);
            acc1                   = q4_fma(w, po[d1], acc1);
        }
    }
    float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
    dst[d0]           = acc0 * inv_l;
    dst[d1]           = acc1 * inv_l;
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
    b += a32(64u * sizeof(float));                     // s_m, s_l, s_alpha, s_qs
    return b;
}

template <int NT, bool SPLIT = false>
Q4_DEV void q4k_glm53_mla_attn_tc_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a,
                                       int32_t n_splits = 1, float * part_o = nullptr,
                                       float * part_m = nullptr, float * part_l = nullptr) {
    static_assert(NT == 256, "q4k_glm53_mla_attn_tc_body: NT must be 256");
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int D_FIXED  = 512;
    constexpr int D_W      = 64;
    constexpr int N_DTILES = 4;
    constexpr int STRIDE_W = D_W + 8;

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    const int32_t sp = SPLIT ? it.bz() : 0;
    if (h0 >= a.H || t >= a.T || (SPLIT && (sp < 0 || sp >= n_splits))) return;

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
    float *    s_ml    = static_cast<float *>(take32(p_lds, 64u * sizeof(float)));
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 16;
    float *    s_alpha = s_ml + 32;
    float *    s_qs    = s_ml + 48;

    const int tid    = it.tid();
    const int w      = tid >> 5;
    const int lane   = tid & 31;
    const int row    = lane & 15;
    const int hi     = lane >> 4;
    const int d_base = w * D_W;

    // Per-head power-of-2 Q scaling (2 heads/warp, 16-lane sweep over 512 channels -> 0 FP16 overflow/underflow).
    {
        const int   hh  = w * 2 + hi;
        const int   gh  = h0 + hh;
        float       am  = 0.0f;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED;
            for (int c = row; c < D_FIXED; c += 16) {
                const float av = q4_fabsf(qr[c]);
                if (av > am) am = av;
            }
        }
        am = q4_max16(it, am);
        if (row == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4glm_pow2_scale(am, 12, fwd, inv);
            s_alpha[hh] = fwd;
            s_qs[hh]    = inv;
            s_m[hh]     = q4_neg_inf();
            s_l[hh]     = 0.0f;
        }
    }
    q4_sync(it);

    // Register-cache each wave 16x64 Q slice (eliminates 18.4 KiB s_q LDS -> 2 WGs/CU).
#if Q4_MMA_AMD_WMMA == 12
    q4_wmma_h8 q_frag[N_DTILES];
#else
    q4_wmma_h16 q_frag[N_DTILES];
#endif
    {
        const int   gh   = h0 + row;
        const float qfwd = s_alpha[row];
        const float * const q_row =
            (gh < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base)
                       : nullptr;
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
#if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? q4glm_clamp_f16(q_row[q * 16 + hi * 8 + k] * qfwd) : 0u);
            }
#else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? q4glm_clamp_f16(q_row[q * 16 + k] * qfwd) : 0u);
            }
#endif
        }
    }
    q4_sync(it);
    if (tid < 16) s_alpha[tid] = 0.0f;

    q4_wmma_f8 o_acc[N_DTILES];
    Q4_UNROLL
    for (int q = 0; q < N_DTILES; ++q) o_acc[q] = q4_wmma_f8{};

    const float            scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const int32_t * const  sel_row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4glm_lat_q8_row_bytes(D_FIXED) : 0u;
    uint16_t * const       w_kv      = s_kv + (size_t) (w * 16) * (size_t) STRIDE_W;

    int32_t j_beg = 0;
    int32_t j_end = a.n_sel;
    if constexpr (SPLIT) {
        const int32_t n_chunks = (a.n_sel + 31) >> 5;
        const int32_t c_beg    = (n_chunks * sp) / n_splits;
        const int32_t c_end    = (n_chunks * (sp + 1)) / n_splits;
        j_beg                  = c_beg << 5;
        j_end                  = ((c_end << 5) < a.n_sel) ? (c_end << 5) : a.n_sel;
    }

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

    for (int32_t j0 = j_beg; j0 < j_end; j0 += 16) {
        if (tid < 16) {
            const int32_t j = j0 + tid;
            int32_t cell = -1;
            if (j < j_end) {
                const int32_t c = sel_row[j];
                if (c >= 0 && c < a.kv_cap) cell = c;
            }
            s_kidx[tid] = cell;
            const int any = (int) q4_sum16(it, cell >= 0 ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        if (kv8_base != nullptr) {
            // 16-byte coalesced INT8 latent KV unpack (16 rows x 4 chunks of 16 channels = 64 chunks, 2/lane).
            for (int p = lane; p < 64; p += 32) {
                const int     rk   = p >> 2;
                const int     dc16 = (p & 3) * 16;
                const int32_t cell = s_kidx[rk];
                uint16_t *    dst  = w_kv + (size_t) rk * (size_t) STRIDE_W + (size_t) dc16;
                if (cell >= 0) {
                    q4glm_ld16_q8_f16(kv8_base + (size_t) cell * q8_stride, D_FIXED, d_base + dc16, dst);
                } else {
                    const uint64_t z = 0u;
                    memcpy(dst, &z, 8);
                    memcpy(dst + 4, &z, 8);
                    memcpy(dst + 8, &z, 8);
                    memcpy(dst + 12, &z, 8);
                }
            }
        } else {
            for (int p = lane; p < 16 * (D_W / 4); p += 32) {
                const int     rk   = p >> 4;
                const int     dc   = (p & 15) * 4;
                const int32_t cell = s_kidx[rk];
                uint16_t *    dst  = w_kv + (size_t) rk * (size_t) STRIDE_W + (size_t) dc;
                if (cell >= 0) {
                    if (kv16_base != nullptr) {
                        const uint16_t * const ks =
                            kv16_base + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc);
                        dst[0] = q4glm_sanitize_f16(ks[0]);
                        dst[1] = q4glm_sanitize_f16(ks[1]);
                        dst[2] = q4glm_sanitize_f16(ks[2]);
                        dst[3] = q4glm_sanitize_f16(ks[3]);
                    } else {
                        float f4[4];
                        memcpy(f4, a.state + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc), 16);
                        dst[0] = q4glm_clamp_f16(f4[0]);
                        dst[1] = q4glm_clamp_f16(f4[1]);
                        dst[2] = q4glm_clamp_f16(f4[2]);
                        dst[3] = q4glm_clamp_f16(f4[3]);
                    }
                } else {
                    const uint64_t z = 0u;
                    memcpy(dst, &z, 8);
                }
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
            const int   rh  = tid >> 4;
            const int   rk  = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * (scale * s_qs[rh]);
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && ((q4_as_u32(sc_raw) & 0x7f800000u) != 0x7f800000u);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
            float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
            float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
            float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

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

    if constexpr (SPLIT) {
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int rh = mma_row(i, hi);
            const int gh = h0 + rh;
            if (gh < a.H) {
                const size_t  slot = ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) n_splits + (size_t) sp;
                float * const dst  = part_o + slot * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    dst[q * 16 + row] = o_acc[q][i];
                }
            }
        }
        if (tid < 16 && h0 + tid < a.H) {
            const size_t slot = ((size_t) t * (size_t) a.H + (size_t) (h0 + tid)) * (size_t) n_splits + (size_t) sp;
            part_m[slot]      = s_m[tid];
            part_l[slot]      = s_l[tid];
        }
    } else {
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int rh = mma_row(i, hi);
            const int gh = h0 + rh;
            if (gh < a.H) {
                const float   inv_l = (s_l[rh] > 0.0f) ? (1.0f / s_l[rh]) : 0.0f;
                float * const dst   = a.out + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    dst[q * 16 + row] = o_acc[q][i] * inv_l;
                }
            }
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) n_splits; (void) part_o; (void) part_m; (void) part_l;
#endif
}

// -----------------------------------------------------------------------------
// Volta sm_70 One-Pass mma.sync.aligned.m8n8k4 Split-KV MLA Attention:
//   256 threads (8 warps), 32 heads/CTA (2 head groups of 16), chunk 32
//   (two 16-key sub-tiles with register prefetch), Q*K^T via 16x16x16 WMMA,
//   online FP32 softmax, P*V via m8n8k4.row.row keeping O in registers (64 f32/lane,
//   zero SMEM o_frag bounce), active for T >= 1 and kv_fmt in {0, 1, 3}.
//   SMEM: s_kv 18,432 B + s_s 16,384 B + s_p 1,536 B + meta 768 B = 37,120 B <= 48 KiB.
// -----------------------------------------------------------------------------
static inline constexpr size_t q4a_glm53_mla_volta_tc_lds() {
    return 18432u + 16384u + 1536u + 768u;
}
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)

template <int NT, bool SPLIT = false>
Q4_DEV void q4k_glm53_mla_attn_volta_tc_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a,
                                             int32_t n_splits = 1, float * part_o = nullptr,
                                             float * part_m = nullptr, float * part_l = nullptr) {
    static_assert(NT == 256, "q4k_glm53_mla_attn_volta_tc_body: NT must be 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    namespace wm = nvcuda::wmma;
    constexpr int D_FIXED  = 512;
    constexpr int D_W      = 64;
    constexpr int N_DTILES = 4;
    constexpr int STRIDE_W = D_W + 8;  // 72 halfs (16B aligned, bank-conflict-free)

    const int32_t h0 = it.bx() * 32;
    const int32_t t  = it.by();
    const int32_t sp = SPLIT ? it.bz() : 0;
    if (h0 >= a.H || t >= a.T || (SPLIT && (sp < 0 || sp >= n_splits))) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = reinterpret_cast<uint16_t *>(p_lds); p_lds += 18432u;
    float *    s_s     = reinterpret_cast<float *>(p_lds);    p_lds += 16384u;
    uint16_t * s_p     = reinterpret_cast<uint16_t *>(p_lds); p_lds += 1536u;
    int32_t *  s_kidx  = reinterpret_cast<int32_t *>(p_lds);  p_lds += 128u;
    int32_t *  s_any   = reinterpret_cast<int32_t *>(p_lds);  p_lds += 16u;
    float *    s_m     = reinterpret_cast<float *>(p_lds);    p_lds += 128u;
    float *    s_l     = reinterpret_cast<float *>(p_lds);    p_lds += 128u;
    float *    s_alpha = reinterpret_cast<float *>(p_lds);    p_lds += 128u;
    float *    s_qs    = reinterpret_cast<float *>(p_lds);

    const int tid    = it.tid();
    const int w      = tid >> 5;
    const int lane   = tid & 31;
    const int d_base = w * D_W;

    // 1. Per-head power-of-2 Q scaling across 32 heads (4 heads/warp -> 0 FP16 overflow/underflow).
    Q4_UNROLL
    for (int hh = 0; hh < 4; ++hh) {
        const int   rh = w * 4 + hh;
        const int   gh = h0 + rh;
        float       am = 0.0f;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED;
            for (int c = lane; c < D_FIXED; c += 32) {
                const float av = q4_fabsf(qr[c]);
                if (av > am) am = av;
            }
        }
        Q4_UNROLL
        for (int o = 16; o > 0; o >>= 1) am = q4_max(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4glm_pow2_scale(am, 12, fwd, inv);
            s_alpha[rh] = fwd;
            s_qs[rh]    = inv;
            s_m[rh]     = q4_neg_inf();
            s_l[rh]     = 0.0f;
        }
    }
    q4_sync(it);

    // 2. Stage each warp's two 16x64 Q slices in w_kv and load into WMMA matrix_a fragments.
    uint16_t * const w_kv = s_kv + (size_t) (w * 16) * (size_t) STRIDE_W;
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> q_frag[2][N_DTILES];
    Q4_UNROLL
    for (int hg = 0; hg < 2; ++hg) {
        for (int p = lane; p < 16 * (D_W / 4); p += 32) {
            const int        rh  = p >> 4;
            const int        dc  = (p & 15) * 4;
            const int        hr  = hg * 16 + rh;
            const int        gh  = h0 + hr;
            uint16_t * const dst = w_kv + (size_t) rh * (size_t) STRIDE_W + (size_t) dc;
            if (gh < a.H) {
                const float         qfwd = s_alpha[hr];
                const float * const qs   = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED +
                                           (size_t) (d_base + dc);
                float f4[4];
                memcpy(f4, qs, 16);
                dst[0] = q4glm_clamp_f16(f4[0] * qfwd);
                dst[1] = q4glm_clamp_f16(f4[1] * qfwd);
                dst[2] = q4glm_clamp_f16(f4[2] * qfwd);
                dst[3] = q4glm_clamp_f16(f4[3] * qfwd);
            } else {
                const uint64_t z = 0u;
                memcpy(dst, &z, 8);
            }
        }
        __syncwarp();
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            wm::load_matrix_sync(q_frag[hg][q], reinterpret_cast<const __half *>(w_kv + q * 16), STRIDE_W);
        }
        __syncwarp();
    }
    q4_sync(it);
    if (tid < 32) s_alpha[tid] = 0.0f;

    // 3. Register-resident O accumulators in m8n8k4 D layout (64 floats/lane, ZERO SMEM o_frag bounce!).
    float o_reg[2][N_DTILES][8];
    Q4_UNROLL
    for (int hg = 0; hg < 2; ++hg) {
        Q4_UNROLL
        for (int q = 0; q < N_DTILES; ++q) {
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) o_reg[hg][q][k] = 0.0f;
        }
    }

    const float            scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const int32_t * const  sel_row   = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4glm_lat_q8_row_bytes(D_FIXED) : 0u;
    constexpr float        kLog2E    = 1.44269504088896340736f;

    // m8n8k4.row.row lane geometry (verified PTX ISA 9.7.14.5.1):
    const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int b_k   = lane & 3;
    const int b_col = ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int d_r   = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_c   = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    // Register-prefetch helper: loads one 16-key sub-tile (2 x 16 FP16s/lane = 4 x uint4/lane) from global into regs.
    const int rk_a = lane >> 2;          // 0..7
    const int rk_b = rk_a + 8;           // 8..15
    const int dc16 = (lane & 3) * 16;    // 0, 16, 32, 48

    auto fetch_subtile = [&](int sub_off, uint4 & dst_a0, uint4 & dst_a1, uint4 & dst_b0, uint4 & dst_b1) {
        auto load_16 = [&](int32_t cell, uint4 & out0, uint4 & out1) {
            if (cell < 0) {
                out0 = make_uint4(0u, 0u, 0u, 0u);
                out1 = make_uint4(0u, 0u, 0u, 0u);
                return;
            }
            if (kv8_base != nullptr) {
                uint16_t tmp[16];
                q4glm_ld16_q8_f16(kv8_base + (size_t) cell * q8_stride, D_FIXED, d_base + dc16, tmp);
                memcpy(&out0, tmp, 16);
                memcpy(&out1, tmp + 8, 16);
            } else if (kv16_base != nullptr) {
                const uint16_t * const ks =
                    kv16_base + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc16);
                uint16_t tmp[16];
                memcpy(tmp, ks, 32);
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) tmp[i] = q4glm_sanitize_f16(tmp[i]);
                memcpy(&out0, tmp, 16);
                memcpy(&out1, tmp + 8, 16);
            } else {
                const float * const fs = a.state + (size_t) cell * (size_t) D_FIXED + (size_t) (d_base + dc16);
                uint16_t tmp[16];
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) tmp[i] = q4glm_clamp_f16(fs[i]);
                memcpy(&out0, tmp, 16);
                memcpy(&out1, tmp + 8, 16);
            }
        };
        load_16(s_kidx[sub_off + rk_a], dst_a0, dst_a1);
        load_16(s_kidx[sub_off + rk_b], dst_b0, dst_b1);
    };

    auto store_subtile = [&](const uint4 & a0, const uint4 & a1, const uint4 & b0, const uint4 & b1) {
        uint4 * const pa = reinterpret_cast<uint4 *>(w_kv + (size_t) rk_a * (size_t) STRIDE_W + (size_t) dc16);
        uint4 * const pb = reinterpret_cast<uint4 *>(w_kv + (size_t) rk_b * (size_t) STRIDE_W + (size_t) dc16);
        pa[0] = a0; pa[1] = a1;
        pb[0] = b0; pb[1] = b1;
    };

    int32_t j_beg = 0;
    int32_t j_end = a.n_sel;
    if constexpr (SPLIT) {
        const int32_t n_chunks = (a.n_sel + 31) >> 5;
        const int32_t c_beg    = (n_chunks * sp) / n_splits;
        const int32_t c_end    = (n_chunks * (sp + 1)) / n_splits;
        j_beg                  = c_beg << 5;
        j_end                  = ((c_end << 5) < a.n_sel) ? (c_end << 5) : a.n_sel;
    }

    q4_sync(it);

    for (int32_t j0 = j_beg; j0 < j_end; j0 += 32) {
        if (tid < 32) {
            const int32_t j    = j0 + tid;
            int32_t       cell = -1;
            if (j < j_end) {
                const int32_t c = sel_row[j];
                if (c >= 0 && c < a.kv_cap) cell = c;
            }
            s_kidx[tid]   = cell;
            const int any = (int) q4_sum16(it, cell >= 0 ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
            if (tid == 16) s_any[1] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0 && s_any[1] == 0) {
            q4_sync(it);
            continue;
        }

        uint4 pf_a0, pf_a1, pf_b0, pf_b1;
        if (s_any[0] != 0) {
            fetch_subtile(0, pf_a0, pf_a1, pf_b0, pf_b1);
        } else {
            fetch_subtile(16, pf_a0, pf_a1, pf_b0, pf_b1);
        }

        Q4_UNROLL
        for (int sub = 0; sub < 2; ++sub) {
            if (s_any[sub] == 0) continue;
            store_subtile(pf_a0, pf_a1, pf_b0, pf_b1);
            __syncwarp();

            // Overlap sub-tile 1 global KV prefetch into registers with sub-tile 0 compute!
            if (sub == 0 && s_any[1] != 0) {
                fetch_subtile(16, pf_a0, pf_a1, pf_b0, pf_b1);
            }

            // 4. Q * K^T via 16x16x16 WMMA for both head groups (hg = 0, 1).
            wm::fragment<wm::accumulator, 16, 16, 16, float> s_acc0, s_acc1;
            wm::fill_fragment(s_acc0, 0.0f);
            wm::fill_fragment(s_acc1, 0.0f);
            Q4_UNROLL
            for (int q = 0; q < N_DTILES; ++q) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kf;
                wm::load_matrix_sync(kf, reinterpret_cast<const __half *>(w_kv + q * 16), STRIDE_W);
                wm::mma_sync(s_acc0, q_frag[0][q], kf, s_acc0);
                wm::mma_sync(s_acc1, q_frag[1][q], kf, s_acc1);
            }
            wm::store_matrix_sync(s_s + (size_t) (w * 2 + 0) * 256u, s_acc0, 16, wm::mem_row_major);
            wm::store_matrix_sync(s_s + (size_t) (w * 2 + 1) * 256u, s_acc1, 16, wm::mem_row_major);
            q4_sync(it);

            // 5. Online FP32 softmax across 32 heads x 16 keys (each thread handles 2 head-groups).
            const int rh_loc = tid >> 4;
            const int rk     = tid & 15;
            const int cell_k = s_kidx[sub * 16 + rk];
            Q4_UNROLL
            for (int hg = 0; hg < 2; ++hg) {
                const int   rh  = hg * 16 + rh_loc;
                const float dot = s_s[(0 * 2 + hg) * 256 + tid] + s_s[(1 * 2 + hg) * 256 + tid] +
                                  s_s[(2 * 2 + hg) * 256 + tid] + s_s[(3 * 2 + hg) * 256 + tid] +
                                  s_s[(4 * 2 + hg) * 256 + tid] + s_s[(5 * 2 + hg) * 256 + tid] +
                                  s_s[(6 * 2 + hg) * 256 + tid] + s_s[(7 * 2 + hg) * 256 + tid];
                const float sc_raw  = dot * (scale * s_qs[rh]);
                const bool  valid_k = (cell_k >= 0) && (h0 + rh < a.H) &&
                                      ((q4_as_u32(sc_raw) & 0x7f800000u) != 0x7f800000u);
                const float sc      = valid_k ? sc_raw : q4_neg_inf();

                float blk_max = sc;
                float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
                float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
                float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
                float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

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
                const float m_new =
                    blk_has_valid ? (prev_valid ? ((blk_max > m_old) ? blk_max : m_old) : blk_max) : m_old;
                const float p_val = (valid_k && blk_has_valid) ? exp2f((sc - m_new) * kLog2E) : 0.0f;
                const float blk_l = q4_sum16(it, p_val);
                s_p[rh * 24 + rk] = q4_f32_to_f16(p_val);
                q4_warp_sync(it);
                if (rk == 0) {
                    const float alpha = blk_has_valid ? (prev_valid ? exp2f((m_old - m_new) * kLog2E) : 0.0f)
                                                      : (prev_valid ? 1.0f : 0.0f);
                    s_alpha[rh] = alpha;
                    s_l[rh]     = s_l[rh] * alpha + blk_l;
                    s_m[rh]     = m_new;
                }
            }
            q4_sync(it);

            // 6. One-pass P * V via mma.sync.aligned.m8n8k4.row.row keeping O in registers (no SMEM o_frag bounce!).
            Q4_UNROLL
            for (int hg = 0; hg < 2; ++hg) {
                const float alpha0 = s_alpha[hg * 16 + d_r];
                const float alpha2 = s_alpha[hg * 16 + d_r + 2];
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    o_reg[hg][q][0] *= alpha0; o_reg[hg][q][1] *= alpha0;
                    o_reg[hg][q][4] *= alpha0; o_reg[hg][q][5] *= alpha0;
                    o_reg[hg][q][2] *= alpha2; o_reg[hg][q][3] *= alpha2;
                    o_reg[hg][q][6] *= alpha2; o_reg[hg][q][7] *= alpha2;
                }
                const uint2 * const pp = reinterpret_cast<const uint2 *>(s_p + (hg * 16 + a_row) * 24);
                const uint2         p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    const uint16_t * const vb = w_kv + q * 16 + b_col;
                    const uint2 v0 = *reinterpret_cast<const uint2 *>(vb + (size_t) (0 + b_k) * (size_t) STRIDE_W);
                    const uint2 v1 = *reinterpret_cast<const uint2 *>(vb + (size_t) (4 + b_k) * (size_t) STRIDE_W);
                    const uint2 v2 = *reinterpret_cast<const uint2 *>(vb + (size_t) (8 + b_k) * (size_t) STRIDE_W);
                    const uint2 v3 = *reinterpret_cast<const uint2 *>(vb + (size_t) (12 + b_k) * (size_t) STRIDE_W);
                    q4glm_v70_mma884_rr(o_reg[hg][q], p0.x, p0.y, v0.x, v0.y);
                    q4glm_v70_mma884_rr(o_reg[hg][q], p1.x, p1.y, v1.x, v1.y);
                    q4glm_v70_mma884_rr(o_reg[hg][q], p2.x, p2.y, v2.x, v2.y);
                    q4glm_v70_mma884_rr(o_reg[hg][q], p3.x, p3.y, v3.x, v3.y);
                }
            }
            q4_sync(it);
        }
    }

    // 7. Output writeout (normalized final output when !SPLIT; partial O/m/l when SPLIT).
    Q4_UNROLL
    for (int hg = 0; hg < 2; ++hg) {
        const int rh0 = hg * 16 + d_r;
        const int rh2 = rh0 + 2;
        const int gh0 = h0 + rh0;
        const int gh2 = h0 + rh2;
        if constexpr (SPLIT) {
            if (gh0 < a.H) {
                const size_t  slot0 = ((size_t) t * (size_t) a.H + (size_t) gh0) * (size_t) n_splits + (size_t) sp;
                float * const dst0  = part_o + slot0 * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    const int c = q * 16 + d_c;
                    dst0[c + 0] = o_reg[hg][q][0]; dst0[c + 1] = o_reg[hg][q][1];
                    dst0[c + 4] = o_reg[hg][q][4]; dst0[c + 5] = o_reg[hg][q][5];
                }
            }
            if (gh2 < a.H) {
                const size_t  slot2 = ((size_t) t * (size_t) a.H + (size_t) gh2) * (size_t) n_splits + (size_t) sp;
                float * const dst2  = part_o + slot2 * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    const int c = q * 16 + d_c;
                    dst2[c + 0] = o_reg[hg][q][2]; dst2[c + 1] = o_reg[hg][q][3];
                    dst2[c + 4] = o_reg[hg][q][6]; dst2[c + 5] = o_reg[hg][q][7];
                }
            }
        } else {
            if (gh0 < a.H) {
                const float   inv0 = (s_l[rh0] > 0.0f) ? (1.0f / s_l[rh0]) : 0.0f;
                float * const dst0 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh0) * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    const int c = q * 16 + d_c;
                    dst0[c + 0] = o_reg[hg][q][0] * inv0; dst0[c + 1] = o_reg[hg][q][1] * inv0;
                    dst0[c + 4] = o_reg[hg][q][4] * inv0; dst0[c + 5] = o_reg[hg][q][5] * inv0;
                }
            }
            if (gh2 < a.H) {
                const float   inv2 = (s_l[rh2] > 0.0f) ? (1.0f / s_l[rh2]) : 0.0f;
                float * const dst2 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh2) * (size_t) D_FIXED + (size_t) d_base;
                Q4_UNROLL
                for (int q = 0; q < N_DTILES; ++q) {
                    const int c = q * 16 + d_c;
                    dst2[c + 0] = o_reg[hg][q][2] * inv2; dst2[c + 1] = o_reg[hg][q][3] * inv2;
                    dst2[c + 4] = o_reg[hg][q][6] * inv2; dst2[c + 5] = o_reg[hg][q][7] * inv2;
                }
            }
        }
    }
    if constexpr (SPLIT) {
        if (tid < 32 && h0 + tid < a.H) {
            const size_t slot = ((size_t) t * (size_t) a.H + (size_t) (h0 + tid)) * (size_t) n_splits + (size_t) sp;
            part_m[slot]      = s_m[tid];
            part_l[slot]      = s_l[tid];
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) n_splits; (void) part_o; (void) part_m; (void) part_l;
#endif
}

// -----------------------------------------------------------------------------
// Ampere+ sm_80+ mma.sync.aligned.m16n8k16 Split-KV MLA Attention (64 heads/CTA):
//   Supports KV_FMT in {0 (FP32), 1 (FP16), 3 (544 B/row INT8)}, arbitrary H,
//   empty-tile NaN-safe online softmax, and split-KV (T >= 1, 32-cell chunks).
// -----------------------------------------------------------------------------
static __device__ __forceinline__ float q4m64_warp_max(float v) {
    Q4_UNROLL
    for (int o = 16; o > 0; o >>= 1) v = q4_max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
static __device__ __forceinline__ uint32_t q4m64_pack2(float a, float b) {
    const uint16_t h0 = q4glm_clamp_f16(a);
    const uint16_t h1 = q4glm_clamp_f16(b);
    return (uint32_t) h0 | ((uint32_t) h1 << 16);
}
static __device__ __forceinline__ void q4m64_acc_add_f16(float * acc, const uint32_t * p16) {
    const __half2 h0 = *reinterpret_cast<const __half2 *>(&p16[0]);
    const __half2 h1 = *reinterpret_cast<const __half2 *>(&p16[1]);
    const float2  f0 = __half22float2(h0);
    const float2  f1 = __half22float2(h1);
    acc[0] += f0.x; acc[1] += f0.y;
    acc[2] += f1.x; acc[3] += f1.y;
}

Q4_HD constexpr size_t q4k_glm53_mla_m64_lds() {
    constexpr int H = 64, C = 16, LD = 520;
    return (size_t) (H + C) * LD * sizeof(uint16_t) + (size_t) H * (C + 8) * sizeof(uint16_t) +
           (size_t) 2 * H * C * sizeof(float) + (size_t) 4 * H * sizeof(float) + (size_t) C * sizeof(int32_t);
}

template <bool F16ACC, int KV_FMT, bool SPLIT = false>
Q4_DEV void q4k_glm53_mla_attn_m64_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a,
                                        int32_t n_splits = 1, float * part_o = nullptr,
                                        float * part_m = nullptr, float * part_l = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 64, C = 16, KV = 512, LD = 520;
    unsigned char * p      = lds;
    __half * const  sQ     = reinterpret_cast<__half *>(p); p += (size_t) H * LD * sizeof(__half);
    __half * const  sL     = reinterpret_cast<__half *>(p); p += (size_t) C * LD * sizeof(__half);
    __half * const  sP     = reinterpret_cast<__half *>(p); p += (size_t) H * (C + 8) * sizeof(__half);
    float * const   sS     = reinterpret_cast<float *>(p);  p += (size_t) 2 * H * C * sizeof(float);
    float * const   s_m    = reinterpret_cast<float *>(p);  p += (size_t) H * sizeof(float);
    float * const   s_l    = reinterpret_cast<float *>(p);  p += (size_t) H * sizeof(float);
    float * const   s_sc   = reinterpret_cast<float *>(p);  p += (size_t) H * sizeof(float);
    float * const   s_qs   = reinterpret_cast<float *>(p);  p += (size_t) H * sizeof(float);
    int32_t * const s_cell = reinterpret_cast<int32_t *>(p);

    const int t = it.bx(), h0 = it.by() * H, tid = it.tid(), lane = tid & 31, warp = tid >> 5;
    const int sp = SPLIT ? it.bz() : 0;
    if (t >= a.T || h0 >= a.H || a.KVR != KV || (SPLIT && (sp < 0 || sp >= n_splits))) return;
    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));

    const int             ns    = a.n_sel;
    const int32_t * const cl    = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const uint16_t * const lat16 = reinterpret_cast<const uint16_t *>(a.state);
    const uint8_t * const  lat8  = reinterpret_cast<const uint8_t *>(a.state);
    const float * const    lat32 = a.state;
    const size_t           q8_rb = q4glm_lat_q8_row_bytes(KV);

    int s_beg = 0;
    int s_end = ns;
    if constexpr (SPLIT) {
        const int n_chunks = (ns + 31) >> 5;
        const int c_beg    = (n_chunks * sp) / n_splits;
        const int c_end    = (n_chunks * (sp + 1)) / n_splits;
        s_beg              = c_beg << 5;
        s_end              = q4_min(ns, c_end << 5);
    }

    for (int rr = 0; rr < H / 16; ++rr) {
        const int r  = warp * (H / 16) + rr;
        const int gh = h0 + r;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * KV;
            float               mx = 0.0f;
            for (int c = lane; c < KV; c += 32) mx = q4_max(mx, q4_fabsf(qr[c]));
            mx = q4m64_warp_max(mx);
            float f = 1.0f, inv = 1.0f;
            q4glm_pow2_scale(mx, F16ACC ? 5 : 13, f, inv);
            for (int c = 2 * lane; c < KV; c += 64) {
                const uint32_t pk = q4m64_pack2(qr[c] * f, qr[c + 1] * f);
                *reinterpret_cast<uint32_t *>(sQ + r * LD + c) = pk;
            }
            if (lane == 0) s_qs[r] = inv;
        } else {
            for (int c = 2 * lane; c < KV; c += 64) {
                *reinterpret_cast<uint32_t *>(sQ + r * LD + c) = 0u;
            }
            if (lane == 0) s_qs[r] = 1.0f;
        }
    }
    if (tid < H) {
        s_m[tid] = q4_neg_inf();
        s_l[tid] = 0.0f;
    }

    float acc[2][8][4];
    Q4_UNROLL
    for (int a0 = 0; a0 < 2; ++a0)
        Q4_UNROLL
        for (int b = 0; b < 8; ++b)
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) acc[a0][b][c] = 0.0f;

    const int r_a = tid >> 6, c8_a = tid & 63;
    const int r_b = (tid + 512) >> 6, c8_b = (tid + 512) & 63;
    uint4     pre0 = make_uint4(0u, 0u, 0u, 0u), pre1 = make_uint4(0u, 0u, 0u, 0u);
    auto      fetch_one = [&](int cell, int c8) -> uint4 {
        if (cell < 0 || cell >= a.kv_cap) return make_uint4(0u, 0u, 0u, 0u);
        if constexpr (KV_FMT == 0) {
            const float4 * f4 = reinterpret_cast<const float4 *>(lat32 + (size_t) cell * KV);
            const float4   f0 = f4[2 * c8], f1 = f4[2 * c8 + 1];
            return make_uint4(q4m64_pack2(f0.x, f0.y), q4m64_pack2(f0.z, f0.w),
                              q4m64_pack2(f1.x, f1.y), q4m64_pack2(f1.z, f1.w));
        } else if constexpr (KV_FMT == 1) {
            uint4    u = reinterpret_cast<const uint4 *>(lat16 + (size_t) cell * KV)[c8];
            uint16_t h[8];
            memcpy(h, &u, 16);
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) h[i] = q4glm_sanitize_f16(h[i]);
            memcpy(&u, h, 16);
            return u;
        } else {
            // KV_FMT == 3: 544 B/row INT8 latent KV; 8 contiguous channels at col = 8 * c8 share 1 scale group (c8 >> 2).
            const uint8_t * const row = lat8 + (size_t) cell * q8_rb;
            const float           sc  = q4glm_lat_q8_scale(row, KV, c8 >> 2);
            const uint2           w   = *reinterpret_cast<const uint2 *>(row + (size_t) (8 * c8));
            const uint32_t        w0  = w.x;
            const uint32_t        w1  = w.y;
            return make_uint4(
                q4m64_pack2((float) (int) (int8_t) (w0 & 0xffu) * sc,
                            (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * sc),
                q4m64_pack2((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * sc,
                            (float) (int) (int8_t) (w0 >> 24) * sc),
                q4m64_pack2((float) (int) (int8_t) (w1 & 0xffu) * sc,
                            (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * sc),
                q4m64_pack2((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * sc,
                            (float) (int) (int8_t) (w1 >> 24) * sc));
        }
    };
    auto fetch = [&](int base) {
        const int cell_a = (base + r_a < s_end) ? cl[base + r_a] : -1;
        const int cell_b = (base + r_b < s_end) ? cl[base + r_b] : -1;
        pre0             = fetch_one(cell_a, c8_a);
        pre1             = fetch_one(cell_b, c8_b);
    };
    if (s_beg < s_end) fetch(s_beg);

    const int      g          = lane >> 2, q2 = (lane & 3) * 2;
    const int      kp         = warp >> 3, w8 = warp & 7;
    const int      s_mt       = w8 >> 1, s_nt = w8 & 1;
    const int      wg         = warp >> 3, cw = warp & 7;
    const unsigned q_sm_base  = (unsigned) __cvta_generic_to_shared(
        sQ + (s_mt * 16 + (lane & 15)) * LD + kp * 16 * 16 + (lane >> 4) * 8);
    const unsigned lk_sm_base = (unsigned) __cvta_generic_to_shared(
        sL + (s_nt * 8 + (lane & 7)) * LD + kp * 16 * 16 + ((lane >> 3) & 1) * 8);
    const unsigned lv_sm_base = (unsigned) __cvta_generic_to_shared(sL + (lane & 15) * LD + cw * 64);

    for (int s0 = s_beg; s0 < s_end; s0 += C) {
        __syncthreads();
        if (tid < C) {
            int32_t c = (s0 + tid < s_end) ? cl[s0 + tid] : -1;
            if (c < 0 || c >= a.kv_cap) c = -1;
            s_cell[tid] = c;
        }
        *reinterpret_cast<uint4 *>(sL + r_a * LD + 8 * c8_a) = pre0;
        *reinterpret_cast<uint4 *>(sL + r_b * LD + 8 * c8_b) = pre1;
        __syncthreads();
        if (s0 + C < s_end) fetch(s0 + C);

        {
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
            if constexpr (F16ACC) {
                uint32_t af[2][4], bf[2][2];
                q4glm_s80_ldsm_x4_addr(af[0][0], af[0][1], af[0][2], af[0][3], q_sm_base);
                q4glm_s80_ldsm_x2_addr(bf[0][0], bf[0][1], lk_sm_base);
                Q4_UNROLL
                for (int blk = 0; blk < 4; ++blk) {
                    uint32_t p16[2] = {0u, 0u};
                    Q4_UNROLL
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ks = blk * 4 + sub;
                        if (ks + 1 < 16) {
                            const unsigned off = (unsigned) ((ks + 1) * 32);
                            q4glm_s80_ldsm_x4_addr(af[(ks + 1) & 1][0], af[(ks + 1) & 1][1],
                                                   af[(ks + 1) & 1][2], af[(ks + 1) & 1][3], q_sm_base + off);
                            q4glm_s80_ldsm_x2_addr(bf[(ks + 1) & 1][0], bf[(ks + 1) & 1][1], lk_sm_base + off);
                        }
                        q4glm_s80_mma_f16_f16(p16, af[ks & 1][0], af[ks & 1][1], af[ks & 1][2], af[ks & 1][3],
                                              bf[ks & 1][0], bf[ks & 1][1]);
                    }
                    q4m64_acc_add_f16(sacc, p16);
                }
            } else {
                uint32_t af[2][4], bf[2][2];
                q4glm_s80_ldsm_x4_addr(af[0][0], af[0][1], af[0][2], af[0][3], q_sm_base);
                q4glm_s80_ldsm_x2_addr(bf[0][0], bf[0][1], lk_sm_base);
                Q4_UNROLL
                for (int ks = 0; ks < 16; ++ks) {
                    if (ks + 1 < 16) {
                        const unsigned off = (unsigned) ((ks + 1) * 32);
                        q4glm_s80_ldsm_x4_addr(af[(ks + 1) & 1][0], af[(ks + 1) & 1][1],
                                               af[(ks + 1) & 1][2], af[(ks + 1) & 1][3], q_sm_base + off);
                        q4glm_s80_ldsm_x2_addr(bf[(ks + 1) & 1][0], bf[(ks + 1) & 1][1], lk_sm_base + off);
                    }
                    q4glm_s80_mma_f16_f32(sacc, af[ks & 1][0], af[ks & 1][1], af[ks & 1][2], af[ks & 1][3],
                                          bf[ks & 1][0], bf[ks & 1][1]);
                }
            }
            const int     r0  = s_mt * 16 + g, c0 = s_nt * 8 + q2;
            float * const sSk = sS + kp * H * C;
            sSk[r0 * C + c0]           = sacc[0];
            sSk[r0 * C + c0 + 1]       = sacc[1];
            sSk[(r0 + 8) * C + c0]     = sacc[2];
            sSk[(r0 + 8) * C + c0 + 1] = sacc[3];
        }
        __syncthreads();

        {
            const int   r   = tid >> 3, j0 = (tid & 7) * 2;
            const float fa  = scale * s_qs[r];
            const bool  ok0 = (s_cell[j0] >= 0) && (h0 + r < a.H);
            const bool  ok1 = (s_cell[j0 + 1] >= 0) && (h0 + r < a.H);
            const float r0v = ok0 ? (sS[r * C + j0] + sS[(H + r) * C + j0]) * fa : q4_neg_inf();
            const float r1v = ok1 ? (sS[r * C + j0 + 1] + sS[(H + r) * C + j0 + 1]) * fa : q4_neg_inf();
            const bool  v0f = ok0 && ((q4_as_u32(r0v) & 0x7f800000u) != 0x7f800000u);
            const bool  v1f = ok1 && ((q4_as_u32(r1v) & 0x7f800000u) != 0x7f800000u);
            const float v0  = v0f ? r0v : q4_neg_inf();
            const float v1  = v1f ? r1v : q4_neg_inf();
            float       mx  = q4_max(v0, v1);
            int         vc  = (v0f ? 1 : 0) + (v1f ? 1 : 0);
            Q4_UNROLL
            for (int o = 4; o > 0; o >>= 1) {
                mx = q4_max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                vc += __shfl_xor_sync(0xffffffffu, vc, o);
            }
            const bool  has_v = (vc > 0);
            const float m_old = s_m[r];
            const bool  prev  = (s_l[r] > 0.0f);
            const float m_new = has_v ? (prev ? q4_max(m_old, mx) : mx) : m_old;
            const float e0    = (v0f && has_v) ? __expf(v0 - m_new) : 0.0f;
            const float e1    = (v1f && has_v) ? __expf(v1 - m_new) : 0.0f;
            float       sum   = e0 + e1;
            *reinterpret_cast<__half2 *>(sP + r * (C + 8) + j0) = __floats2half2_rn(e0, e1);
            Q4_UNROLL
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                const float sc = has_v ? (prev ? __expf(m_old - m_new) : 0.0f) : (prev ? 1.0f : 0.0f);
                s_sc[r] = sc;
                s_l[r]  = s_l[r] * sc + sum;
                s_m[r]  = m_new;
            }
        }
        __syncthreads();

        const int hbase = wg * 32;
        Q4_UNROLL
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[hbase + mt * 16 + g], sb = s_sc[hbase + mt * 16 + g + 8];
            if (__any_sync(0xffffffffu, sa != 1.0f)) {
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    acc[mt][nt][0] *= sa;
                    acc[mt][nt][1] *= sa;
                }
            }
            if (__any_sync(0xffffffffu, sb != 1.0f)) {
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    acc[mt][nt][2] *= sb;
                    acc[mt][nt][3] *= sb;
                }
            }
        }
        uint32_t pa[2][4];
        Q4_UNROLL
        for (int mt = 0; mt < 2; ++mt) {
            const void * p_ptr = sP + (hbase + mt * 16 + (lane & 15)) * (C + 8) + (lane >> 4) * 8;
            q4glm_s80_ldsm_x4_addr(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                                   (unsigned) __cvta_generic_to_shared(p_ptr));
        }
        uint32_t bv[2][2];
        q4glm_s80_ldsm_x2_t_addr(bv[0][0], bv[0][1], lv_sm_base);
        Q4_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
            if (nt + 1 < 8) {
                q4glm_s80_ldsm_x2_t_addr(bv[(nt + 1) & 1][0], bv[(nt + 1) & 1][1],
                                         lv_sm_base + (unsigned) ((nt + 1) * 16));
            }
            Q4_UNROLL
            for (int mt = 0; mt < 2; ++mt) {
                if constexpr (F16ACC) {
                    uint32_t p16[2] = {0u, 0u};
                    q4glm_s80_mma_f16_f16(p16, pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                                          bv[nt & 1][0], bv[nt & 1][1]);
                    q4m64_acc_add_f16(acc[mt][nt], p16);
                } else {
                    q4glm_s80_mma_f16_f32(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                                          bv[nt & 1][0], bv[nt & 1][1]);
                }
            }
        }
    }
    __syncthreads();
    const int hbase = wg * 32;
    Q4_UNROLL
    for (int mt = 0; mt < 2; ++mt) {
        const int ra  = hbase + mt * 16 + g, rb = ra + 8;
        const int gha = h0 + ra, ghb = h0 + rb;
        if constexpr (SPLIT) {
            if (gha < a.H) {
                const size_t  slota = ((size_t) t * (size_t) a.H + (size_t) gha) * (size_t) n_splits + (size_t) sp;
                float * const oa    = part_o + slota * KV;
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = cw * 64 + nt * 8 + q2;
                    *reinterpret_cast<float2 *>(oa + c) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                }
            }
            if (ghb < a.H) {
                const size_t  slotb = ((size_t) t * (size_t) a.H + (size_t) ghb) * (size_t) n_splits + (size_t) sp;
                float * const ob    = part_o + slotb * KV;
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = cw * 64 + nt * 8 + q2;
                    *reinterpret_cast<float2 *>(ob + c) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
                }
            }
        } else {
            if (gha < a.H) {
                const float   ia = (s_l[ra] > 0.f) ? 1.f / s_l[ra] : 0.f;
                float * const oa = a.out + ((size_t) t * (size_t) a.H + (size_t) gha) * KV;
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = cw * 64 + nt * 8 + q2;
                    *reinterpret_cast<float2 *>(oa + c) = make_float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
                }
            }
            if (ghb < a.H) {
                const float   ib = (s_l[rb] > 0.f) ? 1.f / s_l[rb] : 0.f;
                float * const ob = a.out + ((size_t) t * (size_t) a.H + (size_t) ghb) * KV;
                Q4_UNROLL
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = cw * 64 + nt * 8 + q2;
                    *reinterpret_cast<float2 *>(ob + c) = make_float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
                }
            }
        }
    }
    if constexpr (SPLIT) {
        if (tid < H && h0 + tid < a.H) {
            const size_t slot = ((size_t) t * (size_t) a.H + (size_t) (h0 + tid)) * (size_t) n_splits + (size_t) sp;
            part_m[slot]      = s_m[tid];
            part_l[slot]      = s_l[tid];
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) n_splits; (void) part_o; (void) part_m; (void) part_l;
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
    const float           scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4glm_lat_q8_row_bytes(a.KVR) : 0u;

    // Fast 4-warp zero-barrier coalesced split-KV online-softmax path for KVR == 512, NT == 128 (GLM-5.3-Flash, fast mode).
    // 100% coalesced 128-bit FP32 / 64-bit FP16 / INT8-544B loads, zero barriers inside the cell loop, 2 KiB static SMEM merge.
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
            if (a.kv_fmt == 3) {
                const uint8_t * const lat8 = kv8_base + (size_t) cell * q8_stride;
                Q4_UNROLL
                for (int c = 0; c < 4; ++c) {
                    float k0, k1, k2, k3;
                    q4glm_ld4_q8_f32(lat8, 512, c * 128 + lane * 4, k0, k1, k2, k3);
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else if (a.kv_fmt == 1) {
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
            if (a.kv_fmt == 3) {
                const uint8_t * const lat8 = kv8_base + (size_t) cell * q8_stride;
                for (int32_t r = 0; r < 512; r += 4) {
                    float v0, v1, v2, v3;
                    q4glm_ld4_q8_f32(lat8, 512, r, v0, v1, v2, v3);
                    const q4f_w4 qu = q4f_ld16(q_lds + r);
                    dot = q4_fma(q4_as_f32(qu.v[0]), v0, dot);
                    dot = q4_fma(q4_as_f32(qu.v[1]), v1, dot);
                    dot = q4_fma(q4_as_f32(qu.v[2]), v2, dot);
                    dot = q4_fma(q4_as_f32(qu.v[3]), v3, dot);
                }
            } else if (a.kv_fmt == 1) {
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
            if (a.kv_fmt == 3) {
                const uint8_t * const lat8 = kv8_base + (size_t) cell * q8_stride;
                float v0, v1, v2, v3;
                q4glm_ld4_q8_f32(lat8, 512, r0, v0, v1, v2, v3);
                o0 = q4_fma(w, v0, o0);
                o1 = q4_fma(w, v1, o1);
                o2 = q4_fma(w, v2, o2);
                o3 = q4_fma(w, v3, o3);
            } else if (a.kv_fmt == 1) {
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
        if (a.kv_fmt == 3) {
            const uint8_t * const lat8 = kv8_base + (size_t) cell * q8_stride;
            for (int32_t r = 0; r < a.KVR; ++r) {
                dot = q4_fma(qa[r], q4glm_lat_q8_elem(lat8, a.KVR, r), dot);
            }
        } else if (a.kv_fmt == 1) {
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
        if (a.kv_fmt == 3) {
            for (int32_t s = 0; s < a.n_sel; ++s) {
                const int32_t cell = row[s];
                if (cell >= 0 && cell < a.kv_cap) {
                    acc = q4_fma(s_prob[s], q4glm_lat_q8_elem(kv8_base + (size_t) cell * q8_stride, a.KVR, r), acc);
                }
            }
        } else if (a.kv_fmt == 1) {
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
                const float   os      = q4_shfl_xor(it, bs, off);
                const float   op      = q4_shfl_xor(it, bp, off);
                const int32_t other_i = q4_shfl_xor(it, bi, off);
                if (other_i >= 0 && (bi < 0 || os > bs || (os == bs && other_i < bi))) {
                    bs = os; bp = op; bi = other_i;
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
                    const float   os      = q4_shfl_xor(it, gs, off);
                    const float   op      = q4_shfl_xor(it, gp, off);
                    const int32_t other_i = q4_shfl_xor(it, gi, off);
                    if (other_i >= 0 && (gi < 0 || os > gs || (os == gs && other_i < gi))) {
                        gs = os; gp = op; gi = other_i;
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
    if (l8 < nb) {
        uint64_t cur_wg64 = 0ull, cur_wu64 = 0ull;
        float    cur_dg0  = 0.0f, cur_du0  = 0.0f;
        {
            const uint64_t sb0 = (uint64_t) (l8 >> 3) * 66u;
            const uint64_t g0  = sb0 + 2u + (uint64_t) (l8 & 7) * 8u;
            if (on) {
                cur_wg64 = q4f_gld64_u16(rg + g0);
                cur_wu64 = q4f_gld64_u16(ru + g0);
                if (l8 == 0) {
                    cur_dg0 = q4f_h16(rg + sb0);
                    cur_du0 = q4f_h16(ru + sb0);
                }
            }
        }
        for (int u = l8; u < nb; u += 8) {
            const float    dg   = q4_shfl(it, cur_dg0, base8);
            const float    du_w = q4_shfl(it, cur_du0, base8);
            const uint64_t wg64 = cur_wg64;
            const uint64_t wu64 = cur_wu64;
            const int      un   = u + 8;
            if (un < nb && on) {
                const uint64_t sbn = (uint64_t) (un >> 3) * 66u;
                const uint64_t gn  = sbn + 2u + (uint64_t) (un & 7) * 8u;
                cur_wg64 = q4f_gld64_u16(rg + gn);
                cur_wu64 = q4f_gld64_u16(ru + gn);
                if (l8 == 0) {
                    cur_dg0 = q4f_h16(rg + sbn);
                    cur_du0 = q4f_h16(ru + sbn);
                }
            }
            if (!on) continue;
            const float du = d_lds[u];
            if (du == 0.0f) continue;
            const uint32_t idx_g = (uint32_t) wg64;
            const uint32_t aux_g = (uint32_t) (wg64 >> 32);
            const uint32_t idx_u = (uint32_t) wu64;
            const uint32_t aux_u = (uint32_t) (wu64 >> 32);
            const q4f_w4   q0    = q4f_ld16(q_lds + 8 * u);
            const q4f_w4   q1    = q4f_ld16(q_lds + 8 * u + 4);
            const int      qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                    (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
            const float    sg_u  = dg * (0.5f + (float) (aux_g >> 28)) * 0.25f;
            const float    su_u  = du_w * (0.5f + (float) (aux_u >> 28)) * 0.25f;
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
template <int NT, bool NEED_SUM = true>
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
        if constexpr (NEED_SUM) {
            sum_q += q4_shfl_xor(it, sum_q, 4);
            sum_q += q4_shfl_xor(it, sum_q, 2);
            sum_q += q4_shfl_xor(it, sum_q, 1);
        }
        if (active) {
            q_lds[8 * u + l8] = (int) wh;
            if (l8 == 0) {
                d_lds[u] = d;
                if constexpr (NEED_SUM) {
                    s_lds[u] = (float) sum_q;
                }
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

// Phase-summed Q6_K 8-lane/row local accumulator: returns (a0 + a2) + (a1 + a3) without calling shuffle,
// so callers invoke q4glm_sum8 uniformly across all 32 warp lanes (zero warp divergence!).
Q4_DEV float q4k_glm53_q6k_lpr8_acc(const uint8_t * row, int nb, int lane8,
                                    const int * q_lds, const float * d_lds) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int u0 = lane8; u0 < nb; u0 += 32) {
        a0 = q4_fma(d_lds[u0], q4k_glm53_blk_dot_p1<q4::T_Q6_K>(row, u0, q_lds + 8 * u0, 0.0f), a0);
        if (u0 + 8 < nb) {
            a1 = q4_fma(d_lds[u0 + 8], q4k_glm53_blk_dot_p1<q4::T_Q6_K>(row, u0 + 8, q_lds + 8 * (u0 + 8), 0.0f), a1);
        }
        if (u0 + 16 < nb) {
            a2 = q4_fma(d_lds[u0 + 16], q4k_glm53_blk_dot_p1<q4::T_Q6_K>(row, u0 + 16, q_lds + 8 * (u0 + 16), 0.0f), a2);
        }
        if (u0 + 24 < nb) {
            a3 = q4_fma(d_lds[u0 + 24], q4k_glm53_blk_dot_p1<q4::T_Q6_K>(row, u0 + 24, q_lds + 8 * (u0 + 24), 0.0f), a3);
        }
    }
    return (a0 + a2) + (a1 + a3);
}

// Direct Q8_0 32-element block dot (2B fp16 scale + 32 int8 weights) with P=1 Q8_1 SMEM activations.
Q4_DEV float q4k_glm53_q8_0_dot_p1(const uint8_t * blk, const int * qu) {
    const float d = q4_f16_to_f32((uint16_t) q4q_ld16(blk));
    int         acc = 0;
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        acc = q4_dp4a((int) q4q_ld32h(blk + 2 + 4 * m), qu[m], acc);
    }
    return d * (float) acc;
}

template <int LPR>
Q4_DEV float q4glm_sum_lpr(const q4_item & it, float v) {
    if constexpr (LPR >= 16) v += q4_shfl_xor(it, v, 8);
    if constexpr (LPR >= 8)  v += q4_shfl_xor(it, v, 4);
    if constexpr (LPR >= 4)  v += q4_shfl_xor(it, v, 2);
    if constexpr (LPR >= 2)  v += q4_shfl_xor(it, v, 1);
    return v;
}

// Fast 16-lane/row Q8_0 MoE proj (a0/a1 phase sum -> q4_sum16(a0 + a1) bit-exact with 32-lane tree;
// eliminates half-warp idle lanes when (nb & 31) == 16, e.g., K = 512, 1536).
template <int NT>
Q4_DEV void q4k_glm53_moe_proj_q8_lpr16_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_proj_q8_lpr16_body: NT is 256");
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

    const int             r    = it.bx() * 16 + (it.tid() >> 4);
    const int             lane = it.tid() & 15;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float a0 = 0.0f, a1 = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 32) {
            a0 = q4_fma(d_lds[u], q4k_glm53_q8_0_dot_p1(rg + (uint64_t) u * 34u, q_lds + 8 * u), a0);
            if (u + 16 < nb) {
                a1 = q4_fma(d_lds[u + 16], q4k_glm53_q8_0_dot_p1(rg + (uint64_t) (u + 16) * 34u, q_lds + 8 * (u + 16)), a1);
            }
        }
    }
    const float v = q4_sum16(it, a0 + a1) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

// Short-K Q4_0 R-row/warp (LPR = 32 / R) MoE proj & head_mm (e.g., R=8, LPR=4 for K=128 -> 100% warp utilization).
template <int NT, int R, bool HEAD_MM>
Q4_DEV void q4k_glm53_q40_lpr_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256 && (R == 2 || R == 4 || R == 8), "q4k_glm53_q40_lpr_body: invalid R");
    constexpr int LPR      = 32 / R;
    constexpr int CTA_ROWS = (NT / 32) * R;
    const int     j        = it.by();
    const int     t        = it.bz();
    if constexpr (HEAD_MM) {
        if (j >= a.H || t >= a.T) return;
    } else {
        if (j >= a.top_k || t >= a.T) return;
    }
    const uint8_t * bg = nullptr;
    if constexpr (HEAD_MM) {
        bg = a.w_g.data + (uint64_t) j * a.w_g.expert_stride;
    } else {
        const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
        bg          = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    }
    if (bg == nullptr) return;

    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    const int     nb    = n_in >> 5;
    const float * x_src = HEAD_MM ? (a.x + ((size_t) t * (size_t) a.H + (size_t) j) * (size_t) a.ldx_h)
                                  : (a.x + (size_t) t * (size_t) n_in);

    __shared__ int   q_lds[8 * 64];
    __shared__ float d_lds[64];
    __shared__ float s_lds[64];
    q4k_glm53_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             lane32 = it.tid() & 31;
    const int             lane   = lane32 & (LPR - 1);
    const int             r      = it.bx() * CTA_ROWS + (it.tid() >> 5) * R + (lane32 / LPR);
    const bool            on     = (r < n_out);
    const uint8_t * const rg     = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float acc = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += LPR) {
            acc = q4_fma(d_lds[u], q4k_glm53_q4_0_dot_p1(rg + (uint64_t) u * 18u, q_lds + 8 * u, s_lds[u]), acc);
        }
    }
    const float v = q4glm_sum_lpr<LPR>(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        if constexpr (HEAD_MM) {
            a.out[((size_t) t * (size_t) a.H + (size_t) j) * (size_t) a.ldy_h + (size_t) r] = v;
        } else {
            a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
        }
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM GLM-5.3-Flash MoE gate+up+clamped-SwiGLU (zero dynamic LDS).
// MAX_NB = 128 (n_in <= 4096) cuts static LDS from 10.25 KiB down to 4.5 KiB for peak wave occupancy.
template <int NT, uint32_t TYPE, int MAX_NB = 256>
Q4_DEV void q4k_glm53_moe_gu_clamp_fast_body(const q4_item & it, const q4a_glm53 a) {
    static_assert(NT == 256, "q4k_glm53_moe_gu_clamp_fast_body: NT is 256");
    static_assert(MAX_NB == 128 || MAX_NB == 256, "q4k_glm53_moe_gu_clamp_fast_body: MAX_NB is 128 or 256");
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

    constexpr bool kNeedSum =
        (TYPE == q4::T_Q4_0) || (TYPE == q4::T_Q4_K) || (TYPE == q4::T_Q5_K) ||
        (TYPE == q4::T_Q4_1) || (TYPE == q4::T_Q5_1);
    __shared__ int   q_lds[8 * MAX_NB];
    __shared__ float d_lds[MAX_NB];
    __shared__ float s_lds[kNeedSum ? MAX_NB : 1];
    q4k_glm53_quant_lds_q8p1<NT, kNeedSum>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru   = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        if constexpr (TYPE == q4::T_Q6_K) {
            ag = q4k_glm53_q6k_lpr8_acc(rg, nb, lane, q_lds, d_lds);
            au = q4k_glm53_q6k_lpr8_acc(ru, nb, lane, q_lds, d_lds);
        } else {
            for (int u = lane; u < nb; u += 8) {
                const int * const qu = q_lds + 8 * u;
                const float       du = d_lds[u];
                const float       su = kNeedSum ? s_lds[u] : 0.0f;
                ag                   = q4_fma(du, q4k_glm53_blk_dot_p1<TYPE>(rg, u, qu, su), ag);
                au                   = q4_fma(du, q4k_glm53_blk_dot_p1<TYPE>(ru, u, qu, su), au);
            }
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
        if constexpr (TYPE == q4::T_Q6_K) {
            acc = q4k_glm53_q6k_lpr8_acc(rg, nb, lane, q_lds, d_lds);
        } else {
            for (int u = lane; u < nb; u += 8) {
                acc = q4_fma(d_lds[u], q4k_glm53_blk_dot_p1<TYPE>(rg, u, q_lds + 8 * u, s_lds[u]), acc);
            }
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
        if constexpr (TYPE == q4::T_Q6_K) {
            acc = q4k_glm53_q6k_lpr8_acc(row, nb, lane, q_lds, d_lds);
        } else {
            for (int u = lane; u < nb; u += 8) {
                acc = q4_fma(d_lds[u], q4k_glm53_blk_dot_p1<TYPE>(row, u, q_lds + 8 * u, s_lds[u]), acc);
            }
        }
    }
    const float v = q4glm_sum8(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// sm_80+ INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32) multi-column Q4_K head_mm GEMV (4 <= T <= 8).
// Quantizes T <= 8 columns into SMEM once per CTA and computes 16 output rows x 8 token columns via m16n8k32.
Q4_DEV void q4glm_mma_s8_m16n8k32(int & d0, int & d1, int & d2, int & d3, uint32_t a0, uint32_t a1,
                                  uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4glm_q4k_scale_u32(uint32_t s0, uint32_t s1, uint32_t s2, int j, int & sc, int & m) {
    if (j < 4) {
        sc = (int) ((s0 >> (8 * j)) & 63u);
        m  = (int) ((s1 >> (8 * j)) & 63u);
    } else {
        const int      k  = j - 4;
        const uint32_t b8 = (s2 >> (8 * k)) & 0xffu;
        const uint32_t b0 = (s0 >> (8 * k)) & 0xffu;
        const uint32_t b4 = (s1 >> (8 * k)) & 0xffu;
        sc                = (int) ((b8 & 15u) | ((b0 >> 6) << 4));
        m                 = (int) ((b8 >> 4) | ((b4 >> 6) << 4));
    }
}

Q4_DEV void q4glm_quad_transpose_u4(const uint4 & v, int t, uint32_t & r0_lo, uint32_t & r0_hi,
                                    uint32_t & r1_lo, uint32_t & r1_hi) {
    uint32_t       a  = v.x, b = v.y, c = v.z, d = v.w;
    const int      p1 = t & 1;
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, p1 ? a : b, 1);
    const uint32_t s2 = __shfl_xor_sync(0xffffffffu, p1 ? c : d, 1);
    if (p1) { a = s1; c = s2; } else { b = s1; d = s2; }
    const int      p2 = t >> 1;
    const uint32_t s3 = __shfl_xor_sync(0xffffffffu, p2 ? a : c, 2);
    const uint32_t s4 = __shfl_xor_sync(0xffffffffu, p2 ? b : d, 2);
    if (p2) { a = s3; b = s4; } else { c = s3; d = s4; }
    r0_lo = a; r0_hi = b; r1_lo = c; r1_hi = d;
}

Q4_HD size_t q4a_glm53_head_mm_q4k_mma_lds(int32_t n_in, int32_t wk) {
    const size_t nsb32 = (size_t) (n_in >> 5);
    return (size_t) (8 * nsb32 * 32) + (size_t) (16 * nsb32 + (size_t) wk * 128u) * sizeof(float);
}

template <int WK>
Q4_DEV void q4k_glm53_head_mm_q4k_mma_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT  = WK * 32;
    const int     h   = it.by();
    const int     r0b = it.bx() * 16;
    const int     n_in = a.w_g.n_in, n_out = a.w_g.n_out;
    if (h >= a.H || r0b >= n_out || a.T < 1 || a.T > 8 || (n_in & 255) != 0) return;

    const int        nsb256 = n_in >> 8;
    const int        nsb32  = n_in >> 5;
    int8_t * const   sxq    = reinterpret_cast<int8_t *>(lds);
    float * const    sxd    = reinterpret_cast<float *>(lds + (size_t) 8 * (size_t) nsb32 * 32u);
    float * const    sxsm   = sxd + 8 * nsb32;
    float * const    red    = sxsm + 8 * nsb32;
    const int        tid    = it.tid();
    const int        warp   = tid >> 5;
    const int        lane   = tid & 31;

    // Cooperatively quantize all T <= 8 token activation rows into SMEM (8 threads per 32-element block).
    const int total_blks = 8 * nsb32;
    for (int idx = tid >> 3; idx < total_blks; idx += (NT >> 3)) {
        const int  c   = idx / nsb32;
        const int  kb  = idx - c * nsb32;
        const int  l8  = tid & 7;
        float      x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (c < a.T) {
            const float * xp = a.x + ((size_t) c * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h +
                               (size_t) (kb * 32 + l8 * 4);
            q4glm_ld4f(xp, x0, x1, x2, x3);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d   = (c < a.T) ? (amax / 127.0f) : 0.0f;
        const float inv = (c < a.T && amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t    wh    = 0u;
        int         sq    = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            int q = (int) q4_rintf(xv[k] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            sq += q;
            wh |= ((uint32_t) (q & 0xff)) << (8 * k);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        *reinterpret_cast<uint32_t *>(sxq + (size_t) idx * 32u + (size_t) (l8 * 4)) = wh;
        if (l8 == 0) {
            sxd[idx]  = d;
            sxsm[idx] = -d * (float) sq;
        }
    }
    __syncthreads();

    const int             g     = lane >> 2;
    const int             t     = lane & 3;
    const int             qbase = lane & ~3;
    const uint8_t * const base  = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const uint8_t * const w0    = base + (uint64_t) q4_min(r0b + g, n_out - 1) * a.w_g.row_bytes;
    const uint8_t * const w1    = base + (uint64_t) q4_min(r0b + g + 8, n_out - 1) * a.w_g.row_bytes;
    const int             c0    = 2 * t;
    const int             c1    = 2 * t + 1;
    const bool            vx    = (g < a.T);
    const int8_t * const  xcol  = sxq + (size_t) (vx ? g : 0) * (size_t) n_in;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int sb = warp; sb < nsb256; sb += WK) {
        const uint8_t * const b0 = w0 + (size_t) sb * 144u;
        const uint8_t * const b1 = w1 + (size_t) sb * 144u;
        uint4                 hdr;
        memcpy(&hdr, (t & 1) ? b1 : b0, 16);
        const uint32_t dm0   = __shfl_sync(0xffffffffu, hdr.x, qbase);
        const uint32_t sc0_0 = __shfl_sync(0xffffffffu, hdr.y, qbase);
        const uint32_t sc0_1 = __shfl_sync(0xffffffffu, hdr.z, qbase);
        const uint32_t sc0_2 = __shfl_sync(0xffffffffu, hdr.w, qbase);
        const uint32_t dm1   = __shfl_sync(0xffffffffu, hdr.x, qbase + 1);
        const uint32_t sc1_0 = __shfl_sync(0xffffffffu, hdr.y, qbase + 1);
        const uint32_t sc1_1 = __shfl_sync(0xffffffffu, hdr.z, qbase + 1);
        const uint32_t sc1_2 = __shfl_sync(0xffffffffu, hdr.w, qbase + 1);
        const float    d_0   = q4_f16_to_f32((uint16_t) (dm0 & 0xffffu));
        const float    mn_0  = q4_f16_to_f32((uint16_t) (dm0 >> 16));
        const float    d_1   = q4_f16_to_f32((uint16_t) (dm1 & 0xffffu));
        const float    mn_1  = q4_f16_to_f32((uint16_t) (dm1 >> 16));
        Q4_UNROLL
        for (int pair = 0; pair < 4; ++pair) {
            const int             ib0  = pair * 2, ib1 = ib0 + 1;
            const int             kb0  = sb * 8 + ib0, kb1 = kb0 + 1;
            const uint8_t * const qsrc = ((t >> 1) ? b1 : b0) + 16 + 32 * pair + 16 * (t & 1);
            uint4                 qv;
            memcpy(&qv, qsrc, 16);
            uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
            q4glm_quad_transpose_u4(qv, t, r0_lo, r0_hi, r1_lo, r1_hi);

            const uint32_t xb0 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb0 * 32u + 4 * t) : 0u;
            const uint32_t xb1 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb0 * 32u + 16 + 4 * t) : 0u;
            int            id0, id1, id2, id3;
            q4glm_mma_s8_m16n8k32(id0, id1, id2, id3, r0_lo & 0x0f0f0f0fu, r1_lo & 0x0f0f0f0fu,
                                  r0_hi & 0x0f0f0f0fu, r1_hi & 0x0f0f0f0fu, xb0, xb1);
            int s0, m0, s1, m1;
            q4glm_q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib0, s0, m0);
            q4glm_q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib0, s1, m1);
            const float xdc0 = sxd[c0 * nsb32 + kb0], xdc1 = sxd[c1 * nsb32 + kb0];
            const float xsc0 = sxsm[c0 * nsb32 + kb0], xsc1 = sxsm[c1 * nsb32 + kb0];
            f0 = q4_fma(xdc0 * (d_0 * (float) s0), (float) id0, q4_fma(xsc0, mn_0 * (float) m0, f0));
            f1 = q4_fma(xdc1 * (d_0 * (float) s0), (float) id1, q4_fma(xsc1, mn_0 * (float) m0, f1));
            f2 = q4_fma(xdc0 * (d_1 * (float) s1), (float) id2, q4_fma(xsc0, mn_1 * (float) m1, f2));
            f3 = q4_fma(xdc1 * (d_1 * (float) s1), (float) id3, q4_fma(xsc1, mn_1 * (float) m1, f3));

            const uint32_t xhb0 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb1 * 32u + 4 * t) : 0u;
            const uint32_t xhb1 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb1 * 32u + 16 + 4 * t) : 0u;
            q4glm_mma_s8_m16n8k32(id0, id1, id2, id3, (r0_lo >> 4) & 0x0f0f0f0fu, (r1_lo >> 4) & 0x0f0f0f0fu,
                                  (r0_hi >> 4) & 0x0f0f0f0fu, (r1_hi >> 4) & 0x0f0f0f0fu, xhb0, xhb1);
            q4glm_q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib1, s0, m0);
            q4glm_q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib1, s1, m1);
            const float xdc0h = sxd[c0 * nsb32 + kb1], xdc1h = sxd[c1 * nsb32 + kb1];
            const float xsc0h = sxsm[c0 * nsb32 + kb1], xsc1h = sxsm[c1 * nsb32 + kb1];
            f0 = q4_fma(xdc0h * (d_0 * (float) s0), (float) id0, q4_fma(xsc0h, mn_0 * (float) m0, f0));
            f1 = q4_fma(xdc1h * (d_0 * (float) s0), (float) id1, q4_fma(xsc1h, mn_0 * (float) m0, f1));
            f2 = q4_fma(xdc0h * (d_1 * (float) s1), (float) id2, q4_fma(xsc0h, mn_1 * (float) m1, f2));
            f3 = q4_fma(xdc1h * (d_1 * (float) s1), (float) id3, q4_fma(xsc1h, mn_1 * (float) m1, f3));
        }
    }

    float * const my_red       = red + warp * 128;
    my_red[g * 8 + c0]         = f0;
    my_red[g * 8 + c1]         = f1;
    my_red[(g + 8) * 8 + c0]   = f2;
    my_red[(g + 8) * 8 + c1]   = f3;
    __syncthreads();
    if (warp == 0) {
        float s0 = f0, s1 = f1, s2 = f2, s3 = f3;
        Q4_UNROLL
        for (int q = 1; q < WK; ++q) {
            const float * o = red + q * 128;
            s0 += o[g * 8 + c0];
            s1 += o[g * 8 + c1];
            s2 += o[(g + 8) * 8 + c0];
            s3 += o[(g + 8) * 8 + c1];
        }
        const int r0 = r0b + g, r1 = r0b + g + 8;
        if (r0 < n_out) {
            if (c0 < a.T) a.out[((size_t) c0 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r0] = s0 * a.w_g.scale;
            if (c1 < a.T) a.out[((size_t) c1 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r0] = s1 * a.w_g.scale;
        }
        if (r1 < n_out) {
            if (c0 < a.T) a.out[((size_t) c0 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r1] = s2 * a.w_g.scale;
            if (c1 < a.T) a.out[((size_t) c1 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r1] = s3 * a.w_g.scale;
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}
#endif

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

bool q4g_glm53_supports_kv_q8();
void q4g_glm53_ext(q4g_stream_t s, const q4a_glm53 & a);
void q4g_glm53_check();
