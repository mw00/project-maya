// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_w8.h - portable CUDA / HIP / CPU-emu device kernels for NemoChonk
// (Mistral 5 Nano: 3-stream wide residual, squared-ReLU soft clamp, 3-Householder
// GDP linear attention, NoPE 4-head DSA sparse attention, NORMALIZED_SIGMOID MoE).
#pragma once

#include "../q4_exact.h"
#include "q4_gpu.h"
#include "q4a_nc.h"
#include "q4k_gemvf.h"

#include <cmath>
#include <cstdint>
#include <cstring>

constexpr int q4k_nc_nt = 256;
constexpr int q4k_nc_gdp_nt = 128;

Q4_DEV uint32_t q4nc_f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = q4_as_u32(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

Q4_DEV void q4nc_ld4f(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        return;
    }
#endif
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
}

Q4_DEV void q4nc_ld4h_f32(const uint16_t * p, float & v0, float & v1, float & v2, float & v3) {
    uint32_t w0, w1;
    memcpy(&w0, p, 4);
    memcpy(&w1, p + 2, 4);
    v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
    v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
    v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
    v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
}

// -----------------------------------------------------------------------------
// 1. Wide residual init / read / discounted write
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_wide_init_body(const q4_item & it, const q4a_nc a) {
    if (a.WR <= 0 || a.WR > 8 || a.E <= 0 || a.T <= 0) return;
    const size_t total = (size_t) a.T * (size_t) a.WR * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    const size_t e = idx % (size_t) a.E;
    const size_t rem = idx / (size_t) a.E;
    const size_t t = rem / (size_t) a.WR;
    // All WR streams are initialized to tok_embd (matches src/nemochonk/nc_ref.cpp).
    a.state[idx] = a.x[t * (size_t) a.E + e];
}

template <int NT>
Q4_DEV void q4k_nc_wide_read_body(const q4_item & it, const q4a_nc a) {
    const int32_t t = it.by();
    if (t >= a.T) return;
    const size_t e = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (e >= (size_t) a.E) return;
    const int32_t WR = a.WR;
    if (WR <= 0 || WR > 8) return;
    const size_t base = (size_t) t * (size_t) WR * (size_t) a.E + e;
    float acc = 0.0f;
    for (int32_t s = 0; s < WR; ++s) {
        const float ws = q4x_sigmoid(a.w[s]);
        acc = q4_fma(ws, a.state[base + (size_t) s * (size_t) a.E], acc);
    }
    a.out[(size_t) t * (size_t) a.E + e] = acc;
}

template <int NT>
Q4_DEV void q4k_nc_wide_write_body(const q4_item & it, const q4a_nc a) {
    const int32_t t = it.by();
    if (t >= a.T) return;
    const size_t e = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (e >= (size_t) a.E) return;
    const int32_t WR = a.WR;
    if (WR <= 0 || WR > 8) return;
    const float delta = a.x2[(size_t) t * (size_t) a.E + e];
    const size_t base = (size_t) t * (size_t) WR * (size_t) a.E + e;
    for (int32_t s = 0; s < WR; ++s) {
        const float r = 1.0f - a.max_forget * q4x_sigmoid(-a.w[s]);
        const float w = 2.0f * q4x_sigmoid(a.w2[s]);
        const size_t off = base + (size_t) s * (size_t) a.E;
        a.state[off] = q4_fma(w, delta, r * a.state[off]);
    }
}

// -----------------------------------------------------------------------------
// 2. Squared ReLU with optional soft tanh pre-clamp: (max(0, c * tanh(x / c)))^2
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_sq_relu_clamp_body(const q4_item & it, const q4a_nc a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    const float v = a.x[idx];
    float y = 0.0f;
    if (v > 0.0f) {
        if (a.clamp_scale > 0.0f) {
            const float z = v / a.clamp_scale;
            const float e2 = q4x_expf(-2.0f * z);
            const float u = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
            y = u * u;
        } else {
            y = v * v;
        }
    }
    a.out[idx] = y;
}

// -----------------------------------------------------------------------------
// 3. GDP causal depthwise conv1d + SiLU + optional per-head L2 norm
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_gdp_conv_silu_body(const q4_item & it, const q4a_nc a) {
    // One thread per channel c in [0, E); processes t = 0..T-1 sequentially and updates ring state[(CK-1), E].
    const int32_t CK = a.CK;
    if (CK <= 0 || CK > 8) return;
    const size_t c = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (c >= (size_t) a.E) return;
    if (CK == 4) {
        const size_t E  = (size_t) a.E;
        float        h0 = a.state[0u * E + c];
        float        h1 = a.state[1u * E + c];
        float        h2 = a.state[2u * E + c];
        const float * wp = a.w + c * 4u;
        const float  w0 = wp[0];
        const float  w1 = wp[1];
        const float  w2 = wp[2];
        const float  w3 = wp[3];
        for (int32_t t = 0; t < a.T; ++t) {
            const float xv  = a.x[(size_t) t * E + c];
            const float acc = q4_fma(xv, w3, q4_fma(h2, w2, q4_fma(h1, w1, h0 * w0)));
            h0 = h1;
            h1 = h2;
            h2 = xv;
            a.out[(size_t) t * E + c] = q4x_silu(acc);
        }
        a.state[0u * E + c] = h0;
        a.state[1u * E + c] = h1;
        a.state[2u * E + c] = h2;
        return;
    }
    const int32_t hist_n = CK - 1;
    float hist[8];
    for (int32_t k = 0; k < hist_n; ++k) {
        hist[k] = a.state[(size_t) k * (size_t) a.E + c];
    }
    // conv weight layout in GGUF: dims = [CK, E], so element (k, c) is at c * CK + k.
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
        for (int32_t k = 0; k + 1 < hist_n; ++k) {
            hist[k] = hist[k + 1];
        }
        if (hist_n > 0) hist[hist_n - 1] = xv;
        a.out[(size_t) t * (size_t) a.E + c] = q4x_silu(acc);
    }
    for (int32_t k = 0; k < hist_n; ++k) {
        a.state[(size_t) k * (size_t) a.E + c] = hist[k];
    }
}

// 2D parallel causal depthwise conv1d + SiLU for prefill (T > 16, non-aliasing a.out != a.x).
template <int NT>
Q4_DEV void q4k_nc_gdp_conv_silu_pf_body(const q4_item & it, const q4a_nc a) {
    const int32_t CK = a.CK;
    if (CK <= 0 || CK > 8) return;
    const size_t c = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (c >= (size_t) a.E) return;
    const int32_t t0 = it.by() * 32;
    if (t0 >= a.T) return;
    const int32_t t1     = (t0 + 32 < a.T) ? (t0 + 32) : a.T;
    const int32_t hist_n = CK - 1;
    float hist[8];
    for (int32_t k = 0; k < hist_n; ++k) {
        const int32_t src_t = t0 - hist_n + k;
        if (src_t < 0) {
            hist[k] = (a.state != nullptr) ? a.state[(size_t) (hist_n + src_t) * (size_t) a.E + c] : 0.0f;
        } else {
            hist[k] = a.x[(size_t) src_t * (size_t) a.E + c];
        }
    }
    float cw[8];
    for (int32_t k = 0; k < CK; ++k) {
        cw[k] = a.w[c * (size_t) CK + (size_t) k];
    }
    for (int32_t t = t0; t < t1; ++t) {
        const float xv = a.x[(size_t) t * (size_t) a.E + c];
        float acc = 0.0f;
        for (int32_t k = 0; k < hist_n; ++k) {
            acc = q4_fma(hist[k], cw[k], acc);
        }
        acc = q4_fma(xv, cw[hist_n], acc);
        for (int32_t k = 0; k + 1 < hist_n; ++k) {
            hist[k] = hist[k + 1];
        }
        if (hist_n > 0) hist[hist_n - 1] = xv;
        a.out[(size_t) t * (size_t) a.E + c] = q4x_silu(acc);
    }
}

template <int NT>
Q4_DEV void q4k_nc_gdp_conv_ring_tail_body(const q4_item & it, const q4a_nc a) {
    const int32_t hist_n = a.CK - 1;
    if (hist_n <= 0 || a.state == nullptr) return;
    const size_t c = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (c >= (size_t) a.E) return;
    float tmp[8];
    for (int32_t k = 0; k < hist_n; ++k) {
        const int32_t src_t = a.T - hist_n + k;
        if (src_t < 0) {
            tmp[k] = a.state[(size_t) (hist_n + src_t) * (size_t) a.E + c];
        } else {
            tmp[k] = a.x[(size_t) src_t * (size_t) a.E + c];
        }
    }
    for (int32_t k = 0; k < hist_n; ++k) {
        a.state[(size_t) k * (size_t) a.E + c] = tmp[k];
    }
}

template <int NT>
Q4_DEV void q4k_nc_l2_head_norm_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (n_groups = E / D, T). Each block normalizes one D-element head vector in-place,
    // with optional extra multiplicative scaling a.attn_scale (e.g. 1 / sqrt(D) on GDP Q).
    if (a.D <= 0 || a.E <= 0) return;
    const int32_t g = it.bx();
    const int32_t t = it.by();
    const int32_t n_groups = a.E / a.D;
    if (g >= n_groups || t >= a.T) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const row = a.out + ((size_t) t * (size_t) a.E) + (size_t) g * (size_t) a.D;
    float sq = 0.0f;
    for (int32_t d = it.tid(); d < a.D; d += NT) {
        const float v = row[d];
        sq = q4_fma(v, v, sq);
    }
    const float sum = q4_block_sum16<NT>(it, sq, red);
    const float inv = 1.0f / q4_sqrtf(sum + a.eps);
    const float sc  = (a.attn_scale > 0.0f) ? a.attn_scale : 1.0f;
    for (int32_t d = it.tid(); d < a.D; d += NT) {
        row[d] = (row[d] * inv) * sc;
    }
}

// -----------------------------------------------------------------------------
// 4. GDP multi-Householder recurrence step (1 block per head h)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_gdp_step_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (H = n_v_heads).
    // Raw GGUF wk/wv/k_conv1d/v_conv1d/w_beta store rows in [head][hh][sub] order (matching
    // src/nemochonk/nc_model.cpp transpose (h * hh + r) -> (r * heads + h)).
    const int32_t h = it.bx();
    if (h >= a.H) return;
    const int32_t D  = a.D;   // qk_head_dim
    const int32_t VD = a.VD;  // v_head_dim
    const int32_t HH = a.HH;  // num_householder
    const int32_t qk_dim = a.H * D;
    const int32_t v_dim  = a.H * VD;

    float * const S_h    = a.state + (size_t) h * (size_t) VD * (size_t) D;
    const float   a_exp  = q4x_expf(a.x6[h]);
    const float   dt_b   = a.x7[h];

    // Fast single-pass register-tiled path for T == 1 decode: reads S_h once and writes S_h once
    // (eliminates 10x redundant S_h traffic and all per-Householder barriers).
    if (a.T == 1 && D > 0 && D <= 256 && HH > 0 && HH <= 8) {
        static_assert(NT % 16 == 0, "q4k_nc_gdp_step_body: NT must be multiple of 16");
        constexpr int NG = NT / 16;
        float * const k_lds = q4_lds_take<float>(lds, (size_t) HH * (size_t) D);
        float * const q_lds = q4_lds_take<float>(lds, (size_t) D);

        const size_t kh_base = (size_t) h * (size_t) HH * (size_t) D;
        for (int32_t i = it.tid(); i < HH * D; i += NT) {
            k_lds[i] = a.x2[kh_base + (size_t) i];
        }
        const float * const qh = a.x + (size_t) h * (size_t) D;
        for (int32_t c = it.tid(); c < D; c += NT) {
            q_lds[c] = qh[c];
        }
        q4_sync(it);

        const float raw_d = a.x4[h];
        const float sp    = q4x_softplus(raw_d + dt_b);
        const float g_dec = -a_exp * sp;
        const float decay = q4x_expf((g_dec > -80.0f) ? g_dec : -80.0f);

        float betas[8];
        for (int32_t hh = 0; hh < HH; ++hh) {
            betas[hh] = q4x_sigmoid(a.x5[(size_t) h * (size_t) HH + (size_t) hh]);
        }

        const int32_t grp     = q4_group16(it);
        const int32_t lane    = q4_lane16(it);
        const int32_t split_v = (it.nby() > 0) ? it.nby() : 1;
        const int32_t sv      = it.by();
        const int32_t v_per   = (VD + split_v - 1) / split_v;
        const int32_t r0      = sv * v_per;
        const int32_t r1      = (r0 + v_per < VD) ? (r0 + v_per) : VD;
        float * const yh      = a.out + (size_t) h * (size_t) VD;

        if (D == 128 && (((uintptr_t) S_h) & 15u) == 0u) {
            const int32_t c0 = lane * 4;
            const int32_t c1 = 64 + lane * 4;
            const q4f_w4  q0 = q4f_ld16(q_lds + c0);
            const q4f_w4  q1 = q4f_ld16(q_lds + c1);
            for (int32_t rb = r0; rb < r1; rb += NG) {
                const int32_t r    = rb + grp;
                const bool    live = (r < r1);
                float * const sr   = live ? (S_h + (size_t) r * 128u) : S_h;
                float         reg[8];
                if (live) {
                    const q4f_w4 s0 = q4f_ld16(sr + c0);
                    const q4f_w4 s1 = q4f_ld16(sr + c1);
                    reg[0] = q4_as_f32(s0.v[0]) * decay; reg[1] = q4_as_f32(s0.v[1]) * decay;
                    reg[2] = q4_as_f32(s0.v[2]) * decay; reg[3] = q4_as_f32(s0.v[3]) * decay;
                    reg[4] = q4_as_f32(s1.v[0]) * decay; reg[5] = q4_as_f32(s1.v[1]) * decay;
                    reg[6] = q4_as_f32(s1.v[2]) * decay; reg[7] = q4_as_f32(s1.v[3]) * decay;
                } else {
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) reg[k] = 0.0f;
                }
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const float * const kl = k_lds + (size_t) hh * 128u;
                    const q4f_w4        k0 = q4f_ld16(kl + c0);
                    const q4f_w4        k1 = q4f_ld16(kl + c1);
                    float dot_p = q4_fma(reg[0], q4_as_f32(k0.v[0]), 0.0f);
                    dot_p = q4_fma(reg[1], q4_as_f32(k0.v[1]), dot_p);
                    dot_p = q4_fma(reg[2], q4_as_f32(k0.v[2]), dot_p);
                    dot_p = q4_fma(reg[3], q4_as_f32(k0.v[3]), dot_p);
                    dot_p = q4_fma(reg[4], q4_as_f32(k1.v[0]), dot_p);
                    dot_p = q4_fma(reg[5], q4_as_f32(k1.v[1]), dot_p);
                    dot_p = q4_fma(reg[6], q4_as_f32(k1.v[2]), dot_p);
                    dot_p = q4_fma(reg[7], q4_as_f32(k1.v[3]), dot_p);
                    const float dot  = q4_sum16(it, dot_p);
                    if (live) {
                        const float vr   = a.x3[((size_t) h * (size_t) HH + (size_t) hh) * (size_t) VD + (size_t) r];
                        const float diff = betas[hh] * (vr - dot);
                        reg[0] = q4_fma(diff, q4_as_f32(k0.v[0]), reg[0]);
                        reg[1] = q4_fma(diff, q4_as_f32(k0.v[1]), reg[1]);
                        reg[2] = q4_fma(diff, q4_as_f32(k0.v[2]), reg[2]);
                        reg[3] = q4_fma(diff, q4_as_f32(k0.v[3]), reg[3]);
                        reg[4] = q4_fma(diff, q4_as_f32(k1.v[0]), reg[4]);
                        reg[5] = q4_fma(diff, q4_as_f32(k1.v[1]), reg[5]);
                        reg[6] = q4_fma(diff, q4_as_f32(k1.v[2]), reg[6]);
                        reg[7] = q4_fma(diff, q4_as_f32(k1.v[3]), reg[7]);
                    }
                }
                if (live) {
                    const q4f_w4 o0 = {{q4_as_u32(reg[0]), q4_as_u32(reg[1]), q4_as_u32(reg[2]), q4_as_u32(reg[3])}};
                    const q4f_w4 o1 = {{q4_as_u32(reg[4]), q4_as_u32(reg[5]), q4_as_u32(reg[6]), q4_as_u32(reg[7])}};
                    q4f_st16(sr + c0, o0);
                    q4f_st16(sr + c1, o1);
                }
                float qdot_p = q4_fma(reg[0], q4_as_f32(q0.v[0]), 0.0f);
                qdot_p = q4_fma(reg[1], q4_as_f32(q0.v[1]), qdot_p);
                qdot_p = q4_fma(reg[2], q4_as_f32(q0.v[2]), qdot_p);
                qdot_p = q4_fma(reg[3], q4_as_f32(q0.v[3]), qdot_p);
                qdot_p = q4_fma(reg[4], q4_as_f32(q1.v[0]), qdot_p);
                qdot_p = q4_fma(reg[5], q4_as_f32(q1.v[1]), qdot_p);
                qdot_p = q4_fma(reg[6], q4_as_f32(q1.v[2]), qdot_p);
                qdot_p = q4_fma(reg[7], q4_as_f32(q1.v[3]), qdot_p);
                const float qdot = q4_sum16(it, qdot_p);
                if (live && lane == 0) {
                    yh[r] = qdot;
                }
            }
            return;
        }

        const int32_t nseg = (D + 15) / 16;
        for (int32_t rb = r0; rb < r1; rb += NG) {
            const int32_t r    = rb + grp;
            const bool    live = (r < r1);
            float * const sr   = live ? (S_h + (size_t) r * (size_t) D) : S_h;
            float reg[16];
            for (int32_t s = 0; s < nseg; ++s) {
                const int32_t c = lane + s * 16;
                reg[s] = (live && c < D) ? (sr[c] * decay) : 0.0f;
            }
            for (int32_t hh = 0; hh < HH; ++hh) {
                const float * const kl = k_lds + (size_t) hh * (size_t) D;
                float dot_p = 0.0f;
                for (int32_t s = 0; s < nseg; ++s) {
                    const int32_t c = lane + s * 16;
                    if (c < D) dot_p = q4_fma(reg[s], kl[c], dot_p);
                }
                const float dot = q4_sum16(it, dot_p);
                if (live) {
                    const float vr  = a.x3[((size_t) h * (size_t) HH + (size_t) hh) * (size_t) VD + (size_t) r];
                    const float diff = betas[hh] * (vr - dot);
                    for (int32_t s = 0; s < nseg; ++s) {
                        const int32_t c = lane + s * 16;
                        if (c < D) reg[s] = q4_fma(diff, kl[c], reg[s]);
                    }
                }
            }
            float qdot_p = 0.0f;
            for (int32_t s = 0; s < nseg; ++s) {
                const int32_t c = lane + s * 16;
                if (c < D) {
                    if (live) sr[c] = reg[s];
                    qdot_p = q4_fma(reg[s], q_lds[c], qdot_p);
                }
            }
            const float qdot = q4_sum16(it, qdot_p);
            if (live && lane == 0) {
                yh[r] = qdot;
            }
        }
        return;
    }

    float * const kv_lds = q4_lds_take<float>(lds, (size_t) D);
    // Chunk-parallel register-resident GDP prefill (H41j1): keeps S_h[r][0..D-1] resident in registers
    // across all T tokens (1 read + 1 write of S_h instead of 8*T global passes) while splitting VD
    // across `it.nby()` threadblocks (identical D*4 LDS footprint across CUDA, HIP, and SYCL).
    if (a.T > 1 && D == 128 && HH > 0 && HH <= 8 && (((uintptr_t) S_h) & 15u) == 0u) {
        static_assert(NT % 16 == 0, "q4k_nc_gdp_step_body: NT must be multiple of 16");
        constexpr int NG      = NT / 16;
        const int32_t grp     = q4_group16(it);
        const int32_t lane    = q4_lane16(it);
        const int32_t split_v = (it.nby() > 0) ? it.nby() : 1;
        const int32_t sv      = it.by();
        const int32_t v_per   = (VD + split_v - 1) / split_v;
        const int32_t r0      = sv * v_per;
        const int32_t r1      = (r0 + v_per < VD) ? (r0 + v_per) : VD;
        const int32_t c0      = lane * 4;
        const int32_t c1      = 64 + lane * 4;

        for (int32_t rb = r0; rb < r1; rb += NG) {
            const int32_t r    = rb + grp;
            const bool    live = (r < r1);
            float * const sr   = live ? (S_h + (size_t) r * 128u) : S_h;
            float         reg[8];
            if (live) {
                const q4f_w4 s0 = q4f_ld16(sr + c0);
                const q4f_w4 s1 = q4f_ld16(sr + c1);
                reg[0] = q4_as_f32(s0.v[0]); reg[1] = q4_as_f32(s0.v[1]);
                reg[2] = q4_as_f32(s0.v[2]); reg[3] = q4_as_f32(s0.v[3]);
                reg[4] = q4_as_f32(s1.v[0]); reg[5] = q4_as_f32(s1.v[1]);
                reg[6] = q4_as_f32(s1.v[2]); reg[7] = q4_as_f32(s1.v[3]);
            } else {
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) reg[k] = 0.0f;
            }

            for (int32_t t = 0; t < a.T; ++t) {
                const float raw_d = a.x4[(size_t) t * (size_t) a.H + (size_t) h];
                const float sp    = q4x_softplus(raw_d + dt_b);
                const float g_dec = -a_exp * sp;
                const float decay = q4x_expf((g_dec > -80.0f) ? g_dec : -80.0f);
                if (live) {
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) reg[k] *= decay;
                }
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const size_t th_hh = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
                    const float * const kh = a.x2 + th_hh * 128u;
                    for (int32_t c = it.tid(); c < 128; c += NT) {
                        kv_lds[c] = kh[c];
                    }
                    q4_sync(it);

                    const q4f_w4 k0 = q4f_ld16(kv_lds + c0);
                    const q4f_w4 k1 = q4f_ld16(kv_lds + c1);
                    float dot_p = q4_fma(reg[0], q4_as_f32(k0.v[0]), 0.0f);
                    dot_p = q4_fma(reg[1], q4_as_f32(k0.v[1]), dot_p);
                    dot_p = q4_fma(reg[2], q4_as_f32(k0.v[2]), dot_p);
                    dot_p = q4_fma(reg[3], q4_as_f32(k0.v[3]), dot_p);
                    dot_p = q4_fma(reg[4], q4_as_f32(k1.v[0]), dot_p);
                    dot_p = q4_fma(reg[5], q4_as_f32(k1.v[1]), dot_p);
                    dot_p = q4_fma(reg[6], q4_as_f32(k1.v[2]), dot_p);
                    dot_p = q4_fma(reg[7], q4_as_f32(k1.v[3]), dot_p);
                    const float dot = q4_sum16(it, dot_p);
                    if (live) {
                        const float beta = q4x_sigmoid(a.x5[th_hh]);
                        const float vr   = a.x3[th_hh * (size_t) VD + (size_t) r];
                        const float diff = beta * (vr - dot);
                        reg[0] = q4_fma(diff, q4_as_f32(k0.v[0]), reg[0]);
                        reg[1] = q4_fma(diff, q4_as_f32(k0.v[1]), reg[1]);
                        reg[2] = q4_fma(diff, q4_as_f32(k0.v[2]), reg[2]);
                        reg[3] = q4_fma(diff, q4_as_f32(k0.v[3]), reg[3]);
                        reg[4] = q4_fma(diff, q4_as_f32(k1.v[0]), reg[4]);
                        reg[5] = q4_fma(diff, q4_as_f32(k1.v[1]), reg[5]);
                        reg[6] = q4_fma(diff, q4_as_f32(k1.v[2]), reg[6]);
                        reg[7] = q4_fma(diff, q4_as_f32(k1.v[3]), reg[7]);
                    }
                    q4_sync(it);
                }
                const float * const qh = a.x + (size_t) t * (size_t) qk_dim + (size_t) h * 128u;
                for (int32_t c = it.tid(); c < 128; c += NT) {
                    kv_lds[c] = qh[c];
                }
                q4_sync(it);

                const q4f_w4 q0 = q4f_ld16(kv_lds + c0);
                const q4f_w4 q1 = q4f_ld16(kv_lds + c1);
                float qdot_p = q4_fma(reg[0], q4_as_f32(q0.v[0]), 0.0f);
                qdot_p = q4_fma(reg[1], q4_as_f32(q0.v[1]), qdot_p);
                qdot_p = q4_fma(reg[2], q4_as_f32(q0.v[2]), qdot_p);
                qdot_p = q4_fma(reg[3], q4_as_f32(q0.v[3]), qdot_p);
                qdot_p = q4_fma(reg[4], q4_as_f32(q1.v[0]), qdot_p);
                qdot_p = q4_fma(reg[5], q4_as_f32(q1.v[1]), qdot_p);
                qdot_p = q4_fma(reg[6], q4_as_f32(q1.v[2]), qdot_p);
                qdot_p = q4_fma(reg[7], q4_as_f32(q1.v[3]), qdot_p);
                const float qdot = q4_sum16(it, qdot_p);
                if (live && lane == 0) {
                    a.out[(size_t) t * (size_t) v_dim + (size_t) h * (size_t) VD + (size_t) r] = qdot;
                }
                q4_sync(it);
            }

            if (live) {
                const q4f_w4 o0 = {{q4_as_u32(reg[0]), q4_as_u32(reg[1]), q4_as_u32(reg[2]), q4_as_u32(reg[3])}};
                const q4f_w4 o1 = {{q4_as_u32(reg[4]), q4_as_u32(reg[5]), q4_as_u32(reg[6]), q4_as_u32(reg[7])}};
                q4f_st16(sr + c0, o0);
                q4f_st16(sr + c1, o1);
            }
        }
        return;
    }

    for (int32_t t = 0; t < a.T; ++t) {
        const float raw_d = a.x4[(size_t) t * (size_t) a.H + (size_t) h];
        const float sp    = q4x_softplus(raw_d + dt_b);
        const float g_dec = -a_exp * sp;
        const float decay = q4x_expf((g_dec > -80.0f) ? g_dec : -80.0f);

        for (int32_t r = it.tid(); r < VD; r += NT) {
            float * const sr = S_h + (size_t) r * (size_t) D;
            for (int32_t c = 0; c < D; ++c) {
                sr[c] *= decay;
            }
        }
        for (int32_t hh = 0; hh < HH; ++hh) {
            const size_t th_hh = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
            const float * const kh = a.x2 + th_hh * (size_t) D;
            for (int32_t c = it.tid(); c < D; c += NT) {
                kv_lds[c] = kh[c];
            }
            q4_sync(it);

            const float * const vh = a.x3 + th_hh * (size_t) VD;
            const float beta = q4x_sigmoid(a.x5[th_hh]);
            for (int32_t r = it.tid(); r < VD; r += NT) {
                float * const sr = S_h + (size_t) r * (size_t) D;
                float dot = 0.0f;
                for (int32_t c = 0; c < D; ++c) {
                    dot = q4_fma(sr[c], kv_lds[c], dot);
                }
                const float diff = beta * (vh[r] - dot);
                for (int32_t c = 0; c < D; ++c) {
                    sr[c] = q4_fma(diff, kv_lds[c], sr[c]);
                }
            }
            q4_sync(it);
        }
        const float * const qh = a.x + (size_t) t * (size_t) qk_dim + (size_t) h * (size_t) D;
        for (int32_t c = it.tid(); c < D; c += NT) {
            kv_lds[c] = qh[c];
        }
        q4_sync(it);
        float * const yh = a.out + (size_t) t * (size_t) v_dim + (size_t) h * (size_t) VD;
        for (int32_t r = it.tid(); r < VD; r += NT) {
            const float * const sr = S_h + (size_t) r * (size_t) D;
            float dot = 0.0f;
            for (int32_t c = 0; c < D; ++c) {
                dot = q4_fma(sr[c], kv_lds[c], dot);
            }
            yh[r] = dot;
        }
        q4_sync(it);
    }
}

// High-occupancy 8-token LDS-batched GDP prefill (NT=64 -> NG=4 rows/CTA, split_v=VD/4).
template <int NT>
Q4_DEV void q4k_nc_gdp_step_pf64_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 64, "q4k_nc_gdp_step_pf64_body: NT must be 64");
    constexpr int NG = 4;
    constexpr int B  = 8;
    const int32_t h  = it.bx();
    if (h >= a.H) return;
    const int32_t VD = a.VD;
    const int32_t HH = a.HH;
    const int32_t qk_dim = a.H * 128;
    const int32_t v_dim  = a.H * VD;

    const int32_t grp     = q4_group16(it);
    const int32_t lane    = q4_lane16(it);
    const int32_t split_v = (it.nby() > 0) ? it.nby() : 1;
    const int32_t sv      = it.by();
    const int32_t v_per   = (VD + split_v - 1) / split_v;
    const int32_t r0      = sv * v_per;
    const int32_t r1      = (r0 + v_per < VD) ? (r0 + v_per) : VD;
    const int32_t c0      = lane * 4;
    const int32_t c1      = 64 + lane * 4;

    float * const S_h   = a.state + (size_t) h * (size_t) VD * 128u;
    const float   a_exp = q4x_expf(a.x6[h]);
    const float   dt_b  = a.x7[h];

    float * const k_lds = q4_lds_take<float>(lds, (size_t) B * (size_t) HH * 128u);
    float * const q_lds = q4_lds_take<float>(lds, (size_t) B * 128u);
    float * const d_lds = q4_lds_take<float>(lds, (size_t) B);
    float * const b_lds = q4_lds_take<float>(lds, (size_t) B * (size_t) HH);

    for (int32_t rb = r0; rb < r1; rb += NG) {
        const int32_t r    = rb + grp;
        const bool    live = (r < r1);
        float * const sr   = live ? (S_h + (size_t) r * 128u) : S_h;
        float         reg[8];
        if (live) {
            const q4f_w4 s0 = q4f_ld16(sr + c0);
            const q4f_w4 s1 = q4f_ld16(sr + c1);
            reg[0] = q4_as_f32(s0.v[0]); reg[1] = q4_as_f32(s0.v[1]);
            reg[2] = q4_as_f32(s0.v[2]); reg[3] = q4_as_f32(s0.v[3]);
            reg[4] = q4_as_f32(s1.v[0]); reg[5] = q4_as_f32(s1.v[1]);
            reg[6] = q4_as_f32(s1.v[2]); reg[7] = q4_as_f32(s1.v[3]);
        } else {
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) reg[k] = 0.0f;
        }

        for (int32_t tb = 0; tb < a.T; tb += B) {
            const int32_t nb = (tb + B <= a.T) ? B : (a.T - tb);
            const int32_t tid = it.tid();
            for (int32_t bi = 0; bi < nb; ++bi) {
                const int32_t t = tb + bi;
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const size_t th_hh = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
                    const float * const kh = a.x2 + th_hh * 128u;
                    float * const kd = k_lds + ((size_t) bi * (size_t) HH + (size_t) hh) * 128u;
                    kd[tid]      = kh[tid];
                    kd[tid + 64] = kh[tid + 64];
                }
                const float * const qh = a.x + (size_t) t * (size_t) qk_dim + (size_t) h * 128u;
                float * const qd = q_lds + (size_t) bi * 128u;
                qd[tid]      = qh[tid];
                qd[tid + 64] = qh[tid + 64];
            }
            if (tid < nb) {
                const int32_t t = tb + tid;
                const float raw_d = a.x4[(size_t) t * (size_t) a.H + (size_t) h];
                const float sp    = q4x_softplus(raw_d + dt_b);
                const float g_dec = -a_exp * sp;
                d_lds[tid]        = q4x_expf((g_dec > -80.0f) ? g_dec : -80.0f);
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const size_t th_hh = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
                    b_lds[tid * HH + hh] = q4x_sigmoid(a.x5[th_hh]);
                }
            }
            q4_sync(it);

            for (int32_t bi = 0; bi < nb; ++bi) {
                const int32_t t = tb + bi;
                const float decay = d_lds[bi];
                if (live) {
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) reg[k] *= decay;
                }
                for (int32_t hh = 0; hh < HH; ++hh) {
                    const float * const kl = k_lds + ((size_t) bi * (size_t) HH + (size_t) hh) * 128u;
                    const q4f_w4 k0 = q4f_ld16(kl + c0);
                    const q4f_w4 k1 = q4f_ld16(kl + c1);
                    float dot_p = q4_fma(reg[0], q4_as_f32(k0.v[0]), 0.0f);
                    dot_p = q4_fma(reg[1], q4_as_f32(k0.v[1]), dot_p);
                    dot_p = q4_fma(reg[2], q4_as_f32(k0.v[2]), dot_p);
                    dot_p = q4_fma(reg[3], q4_as_f32(k0.v[3]), dot_p);
                    dot_p = q4_fma(reg[4], q4_as_f32(k1.v[0]), dot_p);
                    dot_p = q4_fma(reg[5], q4_as_f32(k1.v[1]), dot_p);
                    dot_p = q4_fma(reg[6], q4_as_f32(k1.v[2]), dot_p);
                    dot_p = q4_fma(reg[7], q4_as_f32(k1.v[3]), dot_p);
                    const float dot = q4_sum16(it, dot_p);
                    if (live) {
                        const size_t th_hh = ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
                        const float beta = b_lds[bi * HH + hh];
                        const float vr   = a.x3[th_hh * (size_t) VD + (size_t) r];
                        const float diff = beta * (vr - dot);
                        reg[0] = q4_fma(diff, q4_as_f32(k0.v[0]), reg[0]);
                        reg[1] = q4_fma(diff, q4_as_f32(k0.v[1]), reg[1]);
                        reg[2] = q4_fma(diff, q4_as_f32(k0.v[2]), reg[2]);
                        reg[3] = q4_fma(diff, q4_as_f32(k0.v[3]), reg[3]);
                        reg[4] = q4_fma(diff, q4_as_f32(k1.v[0]), reg[4]);
                        reg[5] = q4_fma(diff, q4_as_f32(k1.v[1]), reg[5]);
                        reg[6] = q4_fma(diff, q4_as_f32(k1.v[2]), reg[6]);
                        reg[7] = q4_fma(diff, q4_as_f32(k1.v[3]), reg[7]);
                    }
                }
                const float * const ql = q_lds + (size_t) bi * 128u;
                const q4f_w4 q0 = q4f_ld16(ql + c0);
                const q4f_w4 q1 = q4f_ld16(ql + c1);
                float qdot_p = q4_fma(reg[0], q4_as_f32(q0.v[0]), 0.0f);
                qdot_p = q4_fma(reg[1], q4_as_f32(q0.v[1]), qdot_p);
                qdot_p = q4_fma(reg[2], q4_as_f32(q0.v[2]), qdot_p);
                qdot_p = q4_fma(reg[3], q4_as_f32(q0.v[3]), qdot_p);
                qdot_p = q4_fma(reg[4], q4_as_f32(q1.v[0]), qdot_p);
                qdot_p = q4_fma(reg[5], q4_as_f32(q1.v[1]), qdot_p);
                qdot_p = q4_fma(reg[6], q4_as_f32(q1.v[2]), qdot_p);
                qdot_p = q4_fma(reg[7], q4_as_f32(q1.v[3]), qdot_p);
                const float qdot = q4_sum16(it, qdot_p);
                if (live && lane == 0) {
                    a.out[(size_t) t * (size_t) v_dim + (size_t) h * (size_t) VD + (size_t) r] = qdot;
                }
            }
            q4_sync(it);
        }

        if (live) {
            const q4f_w4 o0 = {{q4_as_u32(reg[0]), q4_as_u32(reg[1]), q4_as_u32(reg[2]), q4_as_u32(reg[3])}};
            const q4f_w4 o1 = {{q4_as_u32(reg[4]), q4_as_u32(reg[5]), q4_as_u32(reg[6]), q4_as_u32(reg[7])}};
            q4f_st16(sr + c0, o0);
            q4f_st16(sr + c1, o1);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Per-head gated RMSNorm: RMSNorm(y * SiLU(gate), group_size = VD) * w
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_rms_mul_silu_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (n_groups = E / G, T), where G = (a.VD > 0 ? a.VD : a.E).
    // Matches src/nemochonk/nc_ref.cpp: norm_before_gate = false, group_size = gdp_v_head_dim (64).
    const int32_t G = (a.VD > 0) ? a.VD : a.E;
    if (G <= 0 || a.E <= 0) return;
    const int32_t n_groups = a.E / G;
    const int32_t g = it.bx();
    const int32_t t = it.by();
    if (g >= n_groups || t >= a.T) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const size_t w_off   = (size_t) g * (size_t) G;
    const size_t row_off = (size_t) t * (size_t) a.E + w_off;
    const float * const xr = a.x + row_off;
    const float * const gr = a.x2 + row_off;
    float * const       yr = a.out + row_off;
    float sq = 0.0f;
    for (int32_t i = it.tid(); i < G; i += NT) {
        const float xg = xr[i] * q4x_silu(gr[i]);
        sq = q4_fma(xg, xg, sq);
    }
    const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) G + a.eps);
    for (int32_t i = it.tid(); i < G; i += NT) {
        const float xg = xr[i] * q4x_silu(gr[i]);
        const float wn = (a.w != nullptr) ? a.w[w_off + (size_t) i] : 1.0f;
        yr[i] = (xg * inv) * wn;
    }
}

// -----------------------------------------------------------------------------
// 6. NoPE MQA + 4-head DSA sparse indexer attention
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_nc_dsa_kv_append_body(const q4_item & it, const q4a_nc a) {
    // Appends K_new [T, KVH*D], V_new [T, KVH*D], and optional k_idx_new [T, ID] into caches at pos0..pos0+T-1.
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const size_t kv_w = (size_t) a.KVH * (size_t) a.D;
    const size_t idx  = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    const size_t kv_tot = (size_t) a.T * kv_w;
    if (idx < kv_tot) {
        const size_t t = idx / kv_w;
        const size_t c = idx % kv_w;
        const size_t dst = ((size_t) pos0 + t) * kv_w + c;
        if (a.kv_fmt == 1) {
            reinterpret_cast<uint16_t *>(a.state)[dst]  = q4_f32_to_f16(a.x2[idx]);
            reinterpret_cast<uint16_t *>(a.state2)[dst] = q4_f32_to_f16(a.x3[idx]);
        } else {
            a.state[dst]  = a.x2[idx];
            a.state2[dst] = a.x3[idx];
        }
    }
    if (a.state3 != nullptr && a.x6 != nullptr && a.ID > 0) {
        const size_t id_tot = (size_t) a.T * (size_t) a.ID;
        if (idx < id_tot) {
            const size_t t = idx / (size_t) a.ID;
            const size_t c = idx % (size_t) a.ID;
            const size_t dst = ((size_t) pos0 + t) * (size_t) a.ID + c;
            if (a.kv_fmt == 1) {
                reinterpret_cast<uint16_t *>(a.state3)[dst] = q4_f32_to_f16(a.x6[idx]);
            } else {
                a.state3[dst] = a.x6[idx];
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_nc_dsa_score_body(const q4_item & it, const q4a_nc a) {
    // Grid: (ceil(max_kv / NT), T). One thread per causal key j <= pos0 + t.
    if (a.ID <= 0 || a.IH <= 0) return;
    const int32_t t = it.by();
    if (t >= a.T) return;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t j = it.bx() * NT + it.tid();
    const int32_t n_kv = pos0 + t + 1;
    if (a.top_k > 0 && n_kv <= a.top_k) return;
    if (j >= n_kv) return;
    const float idx_scale =
        (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / (q4_sqrtf((float) a.ID) * q4_sqrtf((float) a.IH)));
    const float * const    kj32 = (a.kv_fmt == 1) ? nullptr : (a.state3 + (size_t) j * (size_t) a.ID);
    const uint16_t * const kj16 =
        (a.kv_fmt == 1) ? (reinterpret_cast<const uint16_t *>(a.state3) + (size_t) j * (size_t) a.ID) : nullptr;
    const float * const qw = a.x4 + (size_t) t * (size_t) a.IH;
    const float * const qt = a.x5 + (size_t) t * (size_t) a.IH * (size_t) a.ID;
    float total = 0.0f;
    for (int32_t ih = 0; ih < a.IH; ++ih) {
        const float * const qh = qt + (size_t) ih * (size_t) a.ID;
        float dot = 0.0f;
        if (a.kv_fmt == 1) {
            for (int32_t d = 0; d < a.ID; ++d) {
                dot = q4_fma(qh[d], q4_f16_to_f32(kj16[d]), dot);
            }
        } else {
            for (int32_t d = 0; d < a.ID; ++d) {
                dot = q4_fma(qh[d], kj32[d], dot);
            }
        }
        if (dot > 0.0f) {
            total = q4_fma(qw[ih] * idx_scale, dot, total);
        }
    }
    a.scores[(size_t) t * (size_t) a.kv_cap + (size_t) j] = total;
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Fast SMEM-staged exact-FP32 DSA indexer scoring (IH * ID <= 4096, ID multiple of 4).
template <int NT>
Q4_DEV void q4k_nc_dsa_score_fast_body(const q4_item & it, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_dsa_score_fast_body: NT is 256");
    const int32_t t = it.by();
    if (t >= a.T || a.ID <= 0 || (a.ID & 3) != 0 || a.IH <= 0 || a.IH > 64 || a.IH * a.ID > 4096) return;
    const int32_t pos0_early = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t n_kv_early = pos0_early + t + 1;
    if (a.top_k > 0 && n_kv_early <= a.top_k) return;
    if (it.bx() * NT >= n_kv_early) return;

    __shared__ float sm_q[4096];
    __shared__ float sm_w[64];

    const float idx_scale =
        (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / (q4_sqrtf((float) a.ID) * q4_sqrtf((float) a.IH)));
    const float * const qw    = a.x4 + (size_t) t * (size_t) a.IH;
    const float * const qt    = a.x5 + (size_t) t * (size_t) a.IH * (size_t) a.ID;
    const int32_t       ih_id = a.IH * a.ID;
    for (int32_t k = it.tid(); k < ih_id; k += NT) {
        sm_q[k] = qt[k];
    }
    if (it.tid() < a.IH) {
        sm_w[it.tid()] = qw[it.tid()] * idx_scale;
    }
    q4_sync(it);

    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t j    = it.bx() * NT + it.tid();
    const int32_t n_kv = pos0 + t + 1;
    if (j >= n_kv) return;

    const int32_t          id4  = a.ID >> 2;
    const float * const    kj32 = (a.kv_fmt == 1) ? nullptr : (a.state3 + (size_t) j * (size_t) a.ID);
    const uint16_t * const kj16 =
        (a.kv_fmt == 1) ? (reinterpret_cast<const uint16_t *>(a.state3) + (size_t) j * (size_t) a.ID) : nullptr;
    float   total = 0.0f;
    int32_t ih    = 0;
    for (; ih + 3 < a.IH; ih += 4) {
        const float * const q0 = sm_q + (size_t) (ih + 0) * (size_t) a.ID;
        const float * const q1 = sm_q + (size_t) (ih + 1) * (size_t) a.ID;
        const float * const q2 = sm_q + (size_t) (ih + 2) * (size_t) a.ID;
        const float * const q3 = sm_q + (size_t) (ih + 3) * (size_t) a.ID;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int32_t k4 = 0; k4 < id4; ++k4) {
            const int32_t d = k4 << 2;
            float         k0, k1, k2, k3;
            if (a.kv_fmt == 1) {
                q4nc_ld4h_f32(kj16 + d, k0, k1, k2, k3);
            } else {
                q4nc_ld4f(kj32 + d, k0, k1, k2, k3);
            }
            d0 = q4_fma(q0[d + 0], k0, q4_fma(q0[d + 1], k1, q4_fma(q0[d + 2], k2, q4_fma(q0[d + 3], k3, d0))));
            d1 = q4_fma(q1[d + 0], k0, q4_fma(q1[d + 1], k1, q4_fma(q1[d + 2], k2, q4_fma(q1[d + 3], k3, d1))));
            d2 = q4_fma(q2[d + 0], k0, q4_fma(q2[d + 1], k1, q4_fma(q2[d + 2], k2, q4_fma(q2[d + 3], k3, d2))));
            d3 = q4_fma(q3[d + 0], k0, q4_fma(q3[d + 1], k1, q4_fma(q3[d + 2], k2, q4_fma(q3[d + 3], k3, d3))));
        }
        if (d0 > 0.0f) total = q4_fma(sm_w[ih + 0], d0, total);
        if (d1 > 0.0f) total = q4_fma(sm_w[ih + 1], d1, total);
        if (d2 > 0.0f) total = q4_fma(sm_w[ih + 2], d2, total);
        if (d3 > 0.0f) total = q4_fma(sm_w[ih + 3], d3, total);
    }
    for (; ih < a.IH; ++ih) {
        const float * const qh  = sm_q + (size_t) ih * (size_t) a.ID;
        float               dot = 0.0f;
        for (int32_t k4 = 0; k4 < id4; ++k4) {
            const int32_t d = k4 << 2;
            float         k0, k1, k2, k3;
            if (a.kv_fmt == 1) {
                q4nc_ld4h_f32(kj16 + d, k0, k1, k2, k3);
            } else {
                q4nc_ld4f(kj32 + d, k0, k1, k2, k3);
            }
            dot = q4_fma(qh[d + 0], k0, q4_fma(qh[d + 1], k1, q4_fma(qh[d + 2], k2, q4_fma(qh[d + 3], k3, dot))));
        }
        if (dot > 0.0f) total = q4_fma(sm_w[ih], dot, total);
    }
    a.scores[(size_t) t * (size_t) a.kv_cap + (size_t) j] = total;
}
#endif

template <int NT>
Q4_DEV void q4k_nc_dsa_topk_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (T). Deterministically selects top_k keys per token t into sel_idx[t, 0..top_k-1] sorted ascending.
    const int32_t t = it.bx();
    if (t >= a.T || a.top_k <= 0) return;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t n_kv = pos0 + t + 1;
    if (n_kv <= 0) return;
    const int32_t K = (n_kv < a.top_k) ? n_kv : a.top_k;
    int32_t * const out_idx = a.sel_idx + (size_t) t * (size_t) a.top_k;
    float * const   sc      = a.scores + (size_t) t * (size_t) a.kv_cap;
    float * const   red_v   = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * const red_i   = q4_lds_take<int32_t>(lds, (size_t) NT);

    if (n_kv <= a.top_k) {
        for (int32_t j = it.tid(); j < K; j += NT) out_idx[j] = j;
        return;
    }
    // Sanitize NaN / -inf / below-sentinel scores so every unpicked key stays selectable (never best_i == -1).
    for (int32_t j = it.tid(); j < n_kv; j += NT) {
        const float v = sc[j];
        if (!(v == v) || v < -1.0e38f) sc[j] = -1.0e38f;
    }
    q4_sync(it);

    for (int32_t k = 0; k < K; ++k) {
        float   best_v = -3.402823466e+38f;
        int32_t best_i = -1;
        for (int32_t j = it.tid(); j < n_kv; j += NT) {
            const float v = sc[j];
            if (v <= -3.0e38f) continue;  // already picked
            if (best_i < 0 || v > best_v || (v == best_v && j < best_i)) {
                best_v = v;
                best_i = j;
            }
        }
        red_v[it.tid()] = best_v;
        red_i[it.tid()] = best_i;
        q4_sync(it);
        for (int stride = NT / 2; stride > 0; stride >>= 1) {
            if (it.tid() < stride) {
                const float   ov = red_v[it.tid() + stride];
                const int32_t oi = red_i[it.tid() + stride];
                const float   cv = red_v[it.tid()];
                const int32_t ci = red_i[it.tid()];
                if (oi >= 0 && (ci < 0 || ov > cv || (ov == cv && oi < ci))) {
                    red_v[it.tid()] = ov;
                    red_i[it.tid()] = oi;
                }
            }
            q4_sync(it);
        }
        if (it.tid() == 0) {
            int32_t pick = red_i[0];
            if (pick < 0 || pick >= n_kv) pick = 0;
            out_idx[k] = pick;
            sc[pick] = -3.402823466e+38f;
        }
        q4_sync(it);
    }
    // Insertion sort selected indices ascending on thread 0 so attention traversal order matches CPU.
    if (it.tid() == 0) {
        for (int32_t i = 1; i < K; ++i) {
            const int32_t key = out_idx[i];
            int32_t j = i - 1;
            while (j >= 0 && out_idx[j] > key) {
                out_idx[j + 1] = out_idx[j];
                --j;
            }
            out_idx[j + 1] = key;
        }
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Exact O(N) 3-pass radix top-K + deterministic ascending-j tie-break + parallel 2048-wide SMEM bitonic sort.
// Bit-identical to q4k_nc_dsa_topk_body for all top_k <= 2048 (including NaNs, -inf, ties, and -0/+0).
template <int NT>
Q4_DEV void q4k_nc_dsa_topk_fast_body(const q4_item & it, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_dsa_topk_fast_body: NT is 256");
    const int32_t t = it.bx();
    if (t >= a.T || a.top_k <= 0 || a.top_k > 2048) return;
    const int32_t   tid     = it.tid();
    const int32_t   pos0    = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t   n_kv    = pos0 + t + 1;
    if (n_kv <= 0) return;
    const int32_t   K       = (n_kv < a.top_k) ? n_kv : a.top_k;
    int32_t * const out_idx = a.sel_idx + (size_t) t * (size_t) a.top_k;
    const float *   sc      = a.scores + (size_t) t * (size_t) a.kv_cap;

    if (n_kv <= a.top_k) {
        for (int32_t j = tid; j < K; j += NT) out_idx[j] = j;
        return;
    }

    auto read_key = [&](int32_t j) -> uint32_t {
        float v = sc[j];
        if (!(v == v) || v < -1.0e38f) v = -1.0e38f;
        return q4nc_f32_to_ord(v);
    };

    __shared__ uint32_t sm_hist[2048];
    __shared__ int32_t  sm_i[2048];
    __shared__ uint32_t sm_grp[16];
    __shared__ uint32_t sm_meta[8];  // 0:prefix, 1:rem, 2:n_gt, 3:chunk_tot

    if (tid == 0) {
        sm_meta[0] = 0u;
        sm_meta[1] = 0u;
        sm_meta[2] = 0u;
        sm_meta[3] = 0u;
    }

    // Pass 1: top 11 bits (2048 bins)
    for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
    q4_sync(it);
    for (int32_t j = tid; j < n_kv; j += NT) {
        atomicAdd(&sm_hist[read_key(j) >> 21], 1u);
    }
    q4_sync(it);

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t bin = 0u;
        for (int32_t b = 2047; b >= 0; --b) {
            const uint32_t c = sm_hist[b];
            if (acc + c >= (uint32_t) K) {
                bin = (uint32_t) b;
                break;
            }
            acc += c;
        }
        sm_meta[0] = bin << 21;
        sm_meta[1] = (uint32_t) K - acc;
    }
    q4_sync(it);

    // Pass 2: middle 11 bits (2048 bins)
    const uint32_t pref1 = sm_meta[0];
    for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
    q4_sync(it);
    for (int32_t j = tid; j < n_kv; j += NT) {
        const uint32_t k = read_key(j);
        if ((k & 0xffe00000u) == pref1) {
            atomicAdd(&sm_hist[(k >> 10) & 0x7ffu], 1u);
        }
    }
    q4_sync(it);

    if (tid == 0) {
        const uint32_t rem1 = sm_meta[1];
        uint32_t       acc  = 0u;
        uint32_t       bin  = 0u;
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
    for (int32_t j = tid; j < n_kv; j += NT) {
        const uint32_t k = read_key(j);
        if ((k & 0xfffffc00u) == pref2) {
            atomicAdd(&sm_hist[k & 0x3ffu], 1u);
        }
    }
    q4_sync(it);

    if (tid == 0) {
        const uint32_t rem2 = sm_meta[1];
        uint32_t       acc  = 0u;
        uint32_t       bin  = 0u;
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

    // Pass 4a: collect all strictly greater indices (count guaranteed < K <= 2048).
    for (int32_t p = tid; p < 2048; p += NT) sm_i[p] = 0x7fffffff;
    q4_sync(it);
    for (int32_t j = tid; j < n_kv; j += NT) {
        if (read_key(j) > kth) {
            const uint32_t pos = atomicAdd(&sm_meta[2], 1u);
            if (pos < 2048u) sm_i[pos] = j;
        }
    }
    q4_sync(it);

    // Pass 4b: collect exact need_eq = K - n_gt smallest indices with key == kth.
    const uint32_t n_gt    = sm_meta[2];
    const uint32_t need_eq = ((uint32_t) K > n_gt) ? ((uint32_t) K - n_gt) : 0u;
    uint32_t       eq_done = 0u;
    for (int32_t base = 0; base < n_kv && eq_done < need_eq; base += NT) {
        const int32_t j     = base + tid;
        const bool    is_eq = (j < n_kv) && (read_key(j) == kth);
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
            const uint32_t pos = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
            if (pos < need_eq && (n_gt + pos) < 2048u) {
                sm_i[n_gt + pos] = j;
            }
        }
        eq_done += chunk_tot;
        q4_sync(it);
    }

    // Pass 5: parallel 2048-element bitonic sort ascending on sm_i (1024 disjoint pairs = 4 per thread).
    for (int32_t k = 2; k <= 2048; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const int32_t pid = tid + m * 256;
                const int32_t pos = 2 * pid - (pid & (j - 1));
                const int32_t ixj = pos ^ j;
                const bool    asc = ((pos & k) == 0);
                const int32_t va  = sm_i[pos];
                const int32_t vb  = sm_i[ixj];
                if (asc ? (va > vb) : (va < vb)) {
                    sm_i[pos] = vb;
                    sm_i[ixj] = va;
                }
            }
            q4_sync(it);
        }
    }

    for (int32_t r = tid; r < K; r += NT) {
        out_idx[r] = sm_i[r];
    }
}
#endif

template <int NT>
Q4_DEV void q4k_nc_dsa_attn_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (H, T). Exact online-softmax causal NoPE MQA attention over either [0..pos0+t] or sel_idx[t, 0..K-1].
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.D <= 0 || a.KVH <= 0) return;
    const int32_t D   = a.D;
    const int32_t KVH = a.KVH;
    const int32_t kvh = (h * KVH) / a.H;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t n_kv = pos0 + t + 1;
    if (n_kv <= 0) return;
    const bool    sparse = (a.sel_idx != nullptr && a.top_k > 0 && n_kv > a.top_k);
    const int32_t K = sparse ? a.top_k : n_kv;
    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D));
    const size_t  kv_stride = (size_t) KVH * (size_t) D;

    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const q_lds = q4_lds_take<float>(lds, (size_t) D);
    float * const o_lds = q4_lds_take<float>(lds, (size_t) D);

    const float * const qh = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    const int32_t * const sidx = sparse ? (a.sel_idx + (size_t) t * (size_t) a.top_k) : nullptr;
    const uint16_t * const k16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint16_t * const v16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state2) : nullptr;

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Fast 4-warp zero-barrier split-KV online-softmax attention (NT=128, D=128 or D=256, FP32 & FP16).
    if (NT == 128 && (D == 128 || D == 256)) {
        const int tid  = it.tid();
        const int w    = tid >> 5;
        const int lane = tid & 31;
        const int nd4  = D >> 7;  // 1 for D=128, 2 for D=256

        float qr[8];
        float ar[8];
        for (int c = 0; c < nd4; ++c) {
            q4nc_ld4f(qh + (size_t) (c * 128 + lane * 4), qr[c * 4 + 0], qr[c * 4 + 1], qr[c * 4 + 2], qr[c * 4 + 3]);
            ar[c * 4 + 0] = 0.0f;
            ar[c * 4 + 1] = 0.0f;
            ar[c * 4 + 2] = 0.0f;
            ar[c * 4 + 3] = 0.0f;
        }

        float mw = q4_neg_inf();
        float lw = 0.0f;

        for (int32_t ki = w; ki < K; ki += 4) {
            int32_t j = sparse ? sidx[ki] : ki;
            if (j < 0 || j >= n_kv) j = 0;
            const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
            float        part = 0.0f;
            if (a.kv_fmt == 1) {
                const uint16_t * const kj = k16_base + off;
                for (int c = 0; c < nd4; ++c) {
                    float k0, k1, k2, k3;
                    q4nc_ld4h_f32(kj + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else {
                const float * const kj = a.state + off;
                for (int c = 0; c < nd4; ++c) {
                    float k0, k1, k2, k3;
                    q4nc_ld4f(kj + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            }
            float dot = q4_sum16(it, part);
            dot       = dot + q4_shfl_xor(it, dot, 16);
            const float sc    = dot * scale;
            const float m_new = (sc > mw) ? sc : mw;
            const float alpha = (lw > 0.0f) ? q4x_expf(mw - m_new) : 0.0f;
            const float pj    = q4x_expf(sc - m_new);
            lw                = lw * alpha + pj;
            mw                = m_new;
            if (a.kv_fmt == 1) {
                const uint16_t * const vj = v16_base + off;
                for (int c = 0; c < nd4; ++c) {
                    float v0, v1, v2, v3;
                    q4nc_ld4h_f32(vj + (size_t) (c * 128 + lane * 4), v0, v1, v2, v3);
                    ar[c * 4 + 0] = q4_fma(pj, v0, ar[c * 4 + 0] * alpha);
                    ar[c * 4 + 1] = q4_fma(pj, v1, ar[c * 4 + 1] * alpha);
                    ar[c * 4 + 2] = q4_fma(pj, v2, ar[c * 4 + 2] * alpha);
                    ar[c * 4 + 3] = q4_fma(pj, v3, ar[c * 4 + 3] * alpha);
                }
            } else {
                const float * const vj = a.state2 + off;
                for (int c = 0; c < nd4; ++c) {
                    float v0, v1, v2, v3;
                    q4nc_ld4f(vj + (size_t) (c * 128 + lane * 4), v0, v1, v2, v3);
                    ar[c * 4 + 0] = q4_fma(pj, v0, ar[c * 4 + 0] * alpha);
                    ar[c * 4 + 1] = q4_fma(pj, v1, ar[c * 4 + 1] * alpha);
                    ar[c * 4 + 2] = q4_fma(pj, v2, ar[c * 4 + 2] * alpha);
                    ar[c * 4 + 3] = q4_fma(pj, v3, ar[c * 4 + 3] * alpha);
                }
            }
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

        float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
        for (int c = 0; c < nd4; ++c) {
            sm_o[w * 128 + lane * 4 + 0] = ar[c * 4 + 0] * my_sc;
            sm_o[w * 128 + lane * 4 + 1] = ar[c * 4 + 1] * my_sc;
            sm_o[w * 128 + lane * 4 + 2] = ar[c * 4 + 2] * my_sc;
            sm_o[w * 128 + lane * 4 + 3] = ar[c * 4 + 3] * my_sc;
            q4_sync(it);
            const float sum = sm_o[0 * 128 + tid] + sm_o[1 * 128 + tid] + sm_o[2 * 128 + tid] + sm_o[3 * 128 + tid];
            dst[c * 128 + tid] = sum * inv_l;
            if (c + 1 < nd4) q4_sync(it);
        }
        return;
    }
#endif

    // Fast bit-exact 2-pass register-cached path when D <= 2 * NT (covers NemoChonk D=256, NT=128).
    // Keeps q0/q1 and o0/o1 in registers (zero o_lds traffic), exact 2-pass softmax matching baseline bit-for-bit.
    if (D <= 2 * NT) {
        const int32_t d0 = it.tid();
        const int32_t d1 = it.tid() + NT;
        const float   q0 = (d0 < D) ? qh[d0] : 0.0f;
        const float   q1 = (d1 < D) ? qh[d1] : 0.0f;

        // Pass 1: exact max score across attended keys.
        float max_s = -3.402823466e+38f;
        for (int32_t ki = 0; ki < K; ++ki) {
            int32_t j = sparse ? sidx[ki] : ki;
            if (j < 0 || j >= n_kv) j = 0;
            const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
            float partial = 0.0f;
            if (a.kv_fmt == 1) {
                const uint16_t * const kj = k16_base + off;
                if (d0 < D) partial = q4_fma(q0, q4_f16_to_f32(kj[d0]), partial);
                if (d1 < D) partial = q4_fma(q1, q4_f16_to_f32(kj[d1]), partial);
            } else {
                const float * const kj = a.state + off;
                if (d0 < D) partial = q4_fma(q0, kj[d0], partial);
                if (d1 < D) partial = q4_fma(q1, kj[d1], partial);
            }
            const float dot = q4_block_sum16<NT>(it, partial, red) * scale;
            if (dot > max_s) max_s = dot;
        }

        // Pass 2: exact exp(score - max_s) * V accumulation in registers.
        float o0 = 0.0f;
        float o1 = 0.0f;
        float denom = 0.0f;
        for (int32_t ki = 0; ki < K; ++ki) {
            int32_t j = sparse ? sidx[ki] : ki;
            if (j < 0 || j >= n_kv) j = 0;
            const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
            float partial = 0.0f;
            float v0 = 0.0f, v1 = 0.0f;
            if (a.kv_fmt == 1) {
                const uint16_t * const kj = k16_base + off;
                const uint16_t * const vj = v16_base + off;
                if (d0 < D) {
                    partial = q4_fma(q0, q4_f16_to_f32(kj[d0]), partial);
                    v0 = q4_f16_to_f32(vj[d0]);
                }
                if (d1 < D) {
                    partial = q4_fma(q1, q4_f16_to_f32(kj[d1]), partial);
                    v1 = q4_f16_to_f32(vj[d1]);
                }
            } else {
                const float * const kj = a.state + off;
                const float * const vj = a.state2 + off;
                if (d0 < D) {
                    partial = q4_fma(q0, kj[d0], partial);
                    v0 = vj[d0];
                }
                if (d1 < D) {
                    partial = q4_fma(q1, kj[d1], partial);
                    v1 = vj[d1];
                }
            }
            const float dot = q4_block_sum16<NT>(it, partial, red) * scale;
            const float w = q4x_expf(dot - max_s);
            denom += w;
            o0 = q4_fma(w, v0, o0);
            o1 = q4_fma(w, v1, o1);
        }
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
        if (d0 < D) dst[d0] = o0 * inv;
        if (d1 < D) dst[d1] = o1 * inv;
        return;
    }

    for (int32_t d = it.tid(); d < D; d += NT) {
        q_lds[d] = qh[d];
        o_lds[d] = 0.0f;
    }
    q4_sync(it);

    // Pass 1: find max score across attended keys.
    float max_s = -3.402823466e+38f;
    for (int32_t ki = 0; ki < K; ++ki) {
        int32_t j = sparse ? sidx[ki] : ki;
        if (j < 0 || j >= n_kv) j = 0;
        const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
        float partial = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * const kj = k16_base + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                partial = q4_fma(q_lds[d], q4_f16_to_f32(kj[d]), partial);
            }
        } else {
            const float * const kj = a.state + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                partial = q4_fma(q_lds[d], kj[d], partial);
            }
        }
        const float dot = q4_block_sum16<NT>(it, partial, red) * scale;
        if (dot > max_s) max_s = dot;
    }

    // Pass 2: accumulate exp(score - max_s) * V and denominator.
    float denom = 0.0f;
    for (int32_t ki = 0; ki < K; ++ki) {
        int32_t j = sparse ? sidx[ki] : ki;
        if (j < 0 || j >= n_kv) j = 0;
        const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
        float partial = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * const kj = k16_base + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                partial = q4_fma(q_lds[d], q4_f16_to_f32(kj[d]), partial);
            }
        } else {
            const float * const kj = a.state + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                partial = q4_fma(q_lds[d], kj[d], partial);
            }
        }
        const float dot = q4_block_sum16<NT>(it, partial, red) * scale;
        const float w = q4x_expf(dot - max_s);
        denom += w;
        if (a.kv_fmt == 1) {
            const uint16_t * const vj = v16_base + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                o_lds[d] = q4_fma(w, q4_f16_to_f32(vj[d]), o_lds[d]);
            }
        } else {
            const float * const vj = a.state2 + off;
            for (int32_t d = it.tid(); d < D; d += NT) {
                o_lds[d] = q4_fma(w, vj[d], o_lds[d]);
            }
        }
        q4_sync(it);
    }

    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    for (int32_t d = it.tid(); d < D; d += NT) {
        dst[d] = o_lds[d] * inv;
    }
}

// -----------------------------------------------------------------------------
// 7. NORMALIZED_SIGMOID top-K MoE router + weighted accumulation
// -----------------------------------------------------------------------------


#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT>
Q4_DEV void q4k_nc_dsa_attn_split_part_body(const q4_item & it, const q4a_nc a) {
    static_assert(NT == 128, "q4k_nc_dsa_attn_split_part_body: NT is 128");
    const int32_t h = it.bx();
    const int32_t sp = it.by();
    const int32_t t = it.bz();
    const int32_t S = a.mode;
    if (h >= a.H || sp >= S || t >= a.T || a.D <= 0 || a.KVH <= 0 || S < 2 || S > 16) return;
    const int32_t D   = a.D;
    if (D != 128 && D != 256) return;
    const int32_t KVH = a.KVH;
    const int32_t kvh = (h * KVH) / a.H;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t n_kv = pos0 + t + 1;
    const size_t  part_stride = (size_t) (D + 2);
    float * const pout = a.scores + (((size_t) t * (size_t) a.H + (size_t) h) * (size_t) S + (size_t) sp) * part_stride;
    const int     tid  = it.tid();
    const int     w    = tid >> 5;
    const int     lane = tid & 31;
    const int     nd4  = D >> 7;

    if (n_kv <= 0) {
        if (tid == 0) { pout[0] = q4_neg_inf(); pout[1] = 0.0f; }
        for (int c = 0; c < nd4; ++c) pout[2 + c * 128 + tid] = 0.0f;
        return;
    }
    const bool    sparse = (a.sel_idx != nullptr && a.top_k > 0 && n_kv > a.top_k);
    const int32_t K = sparse ? a.top_k : n_kv;
    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D));
    const size_t  kv_stride = (size_t) KVH * (size_t) D;

    const float * const    qh       = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    const int32_t * const  sidx     = sparse ? (a.sel_idx + (size_t) t * (size_t) a.top_k) : nullptr;
    const uint16_t * const k16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint16_t * const v16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state2) : nullptr;

    float qr[8];
    float ar[8];
    for (int c = 0; c < nd4; ++c) {
        q4nc_ld4f(qh + (size_t) (c * 128 + lane * 4), qr[c * 4 + 0], qr[c * 4 + 1], qr[c * 4 + 2], qr[c * 4 + 3]);
        ar[c * 4 + 0] = 0.0f;
        ar[c * 4 + 1] = 0.0f;
        ar[c * 4 + 2] = 0.0f;
        ar[c * 4 + 3] = 0.0f;
    }

    float mw = q4_neg_inf();
    float lw = 0.0f;
    const int32_t step = S * 4;
    for (int32_t ki = sp * 4 + w; ki < K; ki += step) {
        int32_t j = sparse ? sidx[ki] : ki;
        if (j < 0 || j >= n_kv) j = 0;
        const size_t off = (size_t) j * kv_stride + (size_t) kvh * (size_t) D;
        float        part = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * const kj = k16_base + off;
            for (int c = 0; c < nd4; ++c) {
                float k0, k1, k2, k3;
                q4nc_ld4h_f32(kj + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                part = q4_fma(qr[c * 4 + 0], k0,
                       q4_fma(qr[c * 4 + 1], k1,
                       q4_fma(qr[c * 4 + 2], k2,
                       q4_fma(qr[c * 4 + 3], k3, part))));
            }
        } else {
            const float * const kj = a.state + off;
            for (int c = 0; c < nd4; ++c) {
                float k0, k1, k2, k3;
                q4nc_ld4f(kj + (size_t) (c * 128 + lane * 4), k0, k1, k2, k3);
                part = q4_fma(qr[c * 4 + 0], k0,
                       q4_fma(qr[c * 4 + 1], k1,
                       q4_fma(qr[c * 4 + 2], k2,
                       q4_fma(qr[c * 4 + 3], k3, part))));
            }
        }
        float dot = q4_sum16(it, part);
        dot       = dot + q4_shfl_xor(it, dot, 16);
        const float sc    = dot * scale;
        const float m_new = (sc > mw) ? sc : mw;
        const float alpha = (lw > 0.0f) ? q4x_expf(mw - m_new) : 0.0f;
        const float pj    = q4x_expf(sc - m_new);
        lw                = lw * alpha + pj;
        mw                = m_new;
        if (a.kv_fmt == 1) {
            const uint16_t * const vj = v16_base + off;
            for (int c = 0; c < nd4; ++c) {
                float v0, v1, v2, v3;
                q4nc_ld4h_f32(vj + (size_t) (c * 128 + lane * 4), v0, v1, v2, v3);
                ar[c * 4 + 0] = q4_fma(pj, v0, ar[c * 4 + 0] * alpha);
                ar[c * 4 + 1] = q4_fma(pj, v1, ar[c * 4 + 1] * alpha);
                ar[c * 4 + 2] = q4_fma(pj, v2, ar[c * 4 + 2] * alpha);
                ar[c * 4 + 3] = q4_fma(pj, v3, ar[c * 4 + 3] * alpha);
            }
        } else {
            const float * const vj = a.state2 + off;
            for (int c = 0; c < nd4; ++c) {
                float v0, v1, v2, v3;
                q4nc_ld4f(vj + (size_t) (c * 128 + lane * 4), v0, v1, v2, v3);
                ar[c * 4 + 0] = q4_fma(pj, v0, ar[c * 4 + 0] * alpha);
                ar[c * 4 + 1] = q4_fma(pj, v1, ar[c * 4 + 1] * alpha);
                ar[c * 4 + 2] = q4_fma(pj, v2, ar[c * 4 + 2] * alpha);
                ar[c * 4 + 3] = q4_fma(pj, v3, ar[c * 4 + 3] * alpha);
            }
        }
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
    if (tid == 0) {
        pout[0] = mg;
        pout[1] = lg;
    }
    const float my_sc = ws[w];
    for (int c = 0; c < nd4; ++c) {
        sm_o[w * 128 + lane * 4 + 0] = ar[c * 4 + 0] * my_sc;
        sm_o[w * 128 + lane * 4 + 1] = ar[c * 4 + 1] * my_sc;
        sm_o[w * 128 + lane * 4 + 2] = ar[c * 4 + 2] * my_sc;
        sm_o[w * 128 + lane * 4 + 3] = ar[c * 4 + 3] * my_sc;
        q4_sync(it);
        pout[2 + c * 128 + tid] = sm_o[0 * 128 + tid] + sm_o[1 * 128 + tid] + sm_o[2 * 128 + tid] + sm_o[3 * 128 + tid];
        if (c + 1 < nd4) q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_nc_dsa_attn_split_reduce_body(const q4_item & it, const q4a_nc a) {
    static_assert(NT == 128, "q4k_nc_dsa_attn_split_reduce_body: NT is 128");
    const int32_t h = it.bx();
    const int32_t t = it.by();
    const int32_t S = a.mode;
    const int32_t D = a.D;
    if (h >= a.H || t >= a.T || S < 2 || S > 16 || D <= 0) return;

    const int tid = it.tid();
    const size_t part_stride = (size_t) (D + 2);
    const float * const pbase = a.scores + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) S * part_stride;

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    if (tid < S) {
        sm_m[tid] = pbase[(size_t) tid * part_stride + 0];
        sm_l[tid] = pbase[(size_t) tid * part_stride + 1];
    }
    q4_sync(it);

    float m_all = q4_neg_inf();
    for (int s = 0; s < S; ++s) {
        if (sm_l[s] > 0.0f && sm_m[s] > m_all) m_all = sm_m[s];
    }
    float l_all = 0.0f;
    float ws[16];
    for (int s = 0; s < S; ++s) {
        if (sm_l[s] > 0.0f) {
            const float sc = q4x_expf(sm_m[s] - m_all);
            ws[s] = sc;
            l_all += sm_l[s] * sc;
        } else {
            ws[s] = 0.0f;
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    for (int32_t d = tid; d < D; d += NT) {
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            if (ws[s] > 0.0f) {
                acc = q4_fma(ws[s], pbase[(size_t) s * part_stride + 2u + (size_t) d], acc);
            }
        }
        dst[d] = acc * inv_l;
    }
}
#endif

template <int NT>
Q4_DEV void q4k_nc_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    // Grid: (T). Selects top_k experts from rlogits[t, 0..n_expert-1] using sigmoid + bias (a.mode==0: score space,
    // a.mode==1: logit space) + L1 renorm of sigmoid probabilities * routed_scale.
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

    // Fast register-cached path when NE <= 2 * NT (covers NemoChonk NE=512, NT=256):
    // computes sigmoid+bias once per expert and reduces via 16-lane shuffles (2 barriers/k instead of 10).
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
            const float base = (a.mode == 1) ? lg[e0] : p0;
            s0 = base + ((a.x2 != nullptr) ? a.x2[e0] : 0.0f);
            if (!(s0 == s0)) s0 = -3.402823466e+38f;
        }
        if (a1) {
            p1 = q4x_sigmoid(lg[e1]);
            if (!(p1 == p1)) p1 = 0.0f;
            const float base = (a.mode == 1) ? lg[e1] : p1;
            s1 = base + ((a.x2 != nullptr) ? a.x2[e1] : 0.0f);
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
            // Sub-group-uniform 16-lane reduction of the NG <= 16 group winners.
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
            float wsum = 0.0f;
            for (int32_t k = 0; k < K; ++k) wsum += picked_p[k];
            const float inv = (wsum > 0.0f) ? (a.routed_scale / wsum) : 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                oi[k] = picked[k];
                ow[k] = picked_p[k] * inv;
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
            const float base = (a.mode == 1) ? lg[e] : prob;
            float sc = base + ((a.x2 != nullptr) ? a.x2[e] : 0.0f);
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
        float wsum = 0.0f;
        for (int32_t k = 0; k < K; ++k) wsum += picked_p[k];
        const float inv = (wsum > 0.0f) ? (a.routed_scale / wsum) : 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            oi[k] = picked[k];
            ow[k] = picked_p[k] * inv;
        }
        for (int32_t k = K; k < a.top_k; ++k) {
            oi[k] = 0;
            ow[k] = 0.0f;
        }
    }
}

template <int NT>
Q4_DEV void q4k_nc_moe_accum_add_body(const q4_item & it, const q4a_nc a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    if (a.mode == 0) {
        a.out[idx] = a.out[idx] + a.routed_scale * a.x[idx];
    } else {
        const size_t t  = idx / (size_t) a.E;
        const float  wt = a.scores[t * (size_t) a.top_k + (size_t) a.slot];
        a.out[idx] = q4_fma(wt, a.x[idx], a.out[idx]);
    }
}

// -----------------------------------------------------------------------------
// 8. Batched active-expert MoE GEMV (eliminates per-expert host loop & syncs)
// -----------------------------------------------------------------------------

struct q4k_nc_mxfp4_q {
    static constexpr bool ok  = true;
    static constexpr bool OFF = false;
    static constexpr int  NS  = 1;
};

template <uint32_t TYPE, bool OK = q4fq<TYPE>::ok>
struct q4k_nc_qoff {
    static constexpr bool value = false;
};
template <uint32_t TYPE>
struct q4k_nc_qoff<TYPE, true> {
    static constexpr bool value = q4fq<TYPE>::OFF;
};

// Decode 4 MXFP4 nibbles (at bit shift sh=0 or sh=4 of each byte of w) into 4 signed int8 doubled-E2M1 bytes.
Q4_DEV uint32_t q4k_nc_mxfp4_4(uint32_t w, int sh) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t t  = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t s  = (t | (t >> 4)) & 0x00ff00ffu;
    const uint32_t sl = (s | (s >> 8)) & 0xffffu;
    const uint32_t lo = q4f_perm(0x03020100u, 0x0c080604u, sl & 0x7777u);
    const uint32_t hi = q4f_perm(0xfdfeff00u, 0xf4f8fafcu, sl & 0x7777u);
    const uint32_t m  = q4q_bytemask(((sl >> 3) & 1u) | ((sl >> 6) & 2u) | ((sl >> 9) & 4u) | ((sl >> 12) & 8u));
    return (lo & ~m) | (hi & m);
#else
    const uint32_t t  = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t b0 = (uint8_t) (int8_t) mq::fp4.twiceE2M1[t & 15u];
    const uint32_t b1 = (uint8_t) (int8_t) mq::fp4.twiceE2M1[(t >> 8) & 15u];
    const uint32_t b2 = (uint8_t) (int8_t) mq::fp4.twiceE2M1[(t >> 16) & 15u];
    const uint32_t b3 = (uint8_t) (int8_t) mq::fp4.twiceE2M1[(t >> 24) & 15u];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// Load 16 unaligned bytes from LDS/memory using 4 or 5 aligned 32-bit loads (caller guarantees +16B padding).
Q4_DEV void q4k_nc_ld16_unaligned(const uint8_t * p, uint32_t (&w)[4]) {
#if defined(Q4_GPU_EMU)
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        w[k] = q4d_le32(p + 4 * k);
    }
#else
    const uintptr_t        addr = (uintptr_t) p;
    const uint32_t         sh   = (uint32_t) (addr & 3u) * 8u;
    const uint32_t * const p4   = (const uint32_t *) (addr & ~(uintptr_t) 3u);
    const uint32_t         a0   = p4[0];
    const uint32_t         a1   = p4[1];
    const uint32_t         a2   = p4[2];
    const uint32_t         a3   = p4[3];
    if (sh == 0u) {
        w[0] = a0;
        w[1] = a1;
        w[2] = a2;
        w[3] = a3;
    } else {
        const uint32_t a4  = p4[4];
        const uint32_t lsh = 32u - sh;
        w[0]               = (a0 >> sh) | (a1 << lsh);
        w[1]               = (a1 >> sh) | (a2 << lsh);
        w[2]               = (a2 >> sh) | (a3 << lsh);
        w[3]               = (a3 >> sh) | (a4 << lsh);
    }
#endif
}

Q4_DEV void q4k_nc_mxfp4_decode_codes(const uint8_t * blk, int (&c)[8], float (&sc)[1]) {
    sc[0] = q4d_e8m0_half(blk[0]);
    uint32_t w[4];
    q4k_nc_ld16_unaligned(blk + 1, w);
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        c[m]     = (int) q4k_nc_mxfp4_4(w[m], 0);
        c[m + 4] = (int) q4k_nc_mxfp4_4(w[m], 4);
    }
}

// Coalesced 128-bit staging of `nbytes` bytes from `src` into 16B-aligned `dst`; byte 0 lands at dst + ((uintptr_t)src & 15).
template <int NT>
Q4_DEV void q4k_nc_stage_bytes(const q4_item & it, unsigned char * dst, const uint8_t * src, uint32_t nbytes) {
    const uintptr_t       s_addr = (uintptr_t) src;
    const uint8_t * const a0     = (const uint8_t *) (s_addr & ~(uintptr_t) 15u);
    const uint8_t * const e      = src + nbytes;
    const uint32_t        off    = (uint32_t) (s_addr & 15u);
    const uint32_t        n16    = (off + nbytes + 15u) >> 4;
    for (uint32_t i = (uint32_t) it.tid(); i < n16; i += (uint32_t) NT) {
        const uint8_t * const a = a0 + (size_t) i * 16u;
        if (a >= src && a + 16 <= e) {
            q4f_st16(dst + (size_t) i * 16u, q4f_ld16(a));
        } else {
            q4f_w4 w = {{0u, 0u, 0u, 0u}};
            for (uint32_t b = 0; b < 16u; ++b) {
                const uint8_t * const p = a + b;
                if (p >= src && p < e) {
                    w.v[b >> 2] |= ((uint32_t) *p) << (8u * (b & 3u));
                }
            }
            q4f_st16(dst + (size_t) i * 16u, w);
        }
    }
}

// Fast __ldg + __popc decoders for Maya-S IQ types (IQ2_S, IQ3_XXS, IQ3_S) with generic q4fq fallback.
// GLOBAL=true also routes weight byte/half loads through __ldg texture cache (for direct global-memory reads in w2).
template <uint32_t TYPE, bool GLOBAL = false>
Q4_DEV void q4k_nc_fast_decode(const uint8_t * b, int i0, int (&c)[8], float (&sc)[q4fq<TYPE>::NS], float & off) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    auto ld8 = [](const uint8_t * p) -> uint32_t {
        return GLOBAL ? (uint32_t) __ldg(p) : (uint32_t) (*p);
    };
    auto ld16 = [](const uint8_t * p) -> uint32_t {
        return GLOBAL ? (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(p)) : q4q_ld16(p);
    };
    auto ld32h = [&](const uint8_t * p) -> uint32_t {
        return ld16(p) | (ld16(p + 2) << 16);
    };
    if constexpr (TYPE == q4::T_IQ2_S) {
        const float    d   = q4_f16_to_f32((uint16_t) ld16(b));
        const int      ib  = i0 >> 5;
        const uint32_t s   = ld8(b + 74 + ib);
        const uint32_t qh  = ld8(b + 66 + ib);
        sc[0]              = d * (0.5f + (float) (s & 15u)) * 0.25f;
        sc[1]              = d * (0.5f + (float) (s >> 4)) * 0.25f;
        const uint32_t idx = ld32h(b + 2 + 4 * ib);
        const uint32_t sg  = ld32h(b + 34 + 4 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = __ldg(&mq::grids.twoRows1024[((idx >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u)]);
            const uint32_t sgn  = (sg >> (8 * l)) & 0xffu;
            c[2 * l]            = (int) q4f_signed4((uint32_t) grid, sgn);
            c[2 * l + 1]        = (int) q4f_signed4((uint32_t) (grid >> 32), sgn >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const float    d   = q4_f16_to_f32((uint16_t) ld16(b));
        const int      ib  = i0 >> 5;
        const uint32_t aux = ld32h(b + 66 + 4 * ib);
        sc[0]              = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint32_t q0  = ld32h(b + 2 + 8 * ib);
        const uint32_t q1  = ld32h(b + 6 + 8 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
            const uint32_t q     = l < 2 ? q0 : q1;
            const int      sh    = 16 * (l & 1);
            c[2 * l]             = (int) q4f_signed4(__ldg(&mq::grids.threeRows256[(q >> sh) & 0xffu]), signs);
            c[2 * l + 1]         = (int) q4f_signed4(__ldg(&mq::grids.threeRows256[(q >> (sh + 8)) & 0xffu]), signs >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const float    d  = q4_f16_to_f32((uint16_t) ld16(b));
        const int      p  = i0 >> 6;
        const int      t  = (i0 >> 5) & 1;
        const uint32_t s4 = (ld8(b + 106 + p) >> (4 * t)) & 15u;
        sc[0]             = d * (float) (int) (1u + 2u * s4);
        const uint32_t hb = ld8(b + 66 + 2 * p + t);
        const uint32_t q0 = ld32h(b + 2 + 16 * p + 8 * t);
        const uint32_t q1 = ld32h(b + 6 + 16 * p + 8 * t);
        const uint32_t sg = ld32h(b + 74 + 8 * p + 4 * t);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t q   = l < 2 ? q0 : q1;
            const int      sh  = 16 * (l & 1);
            const uint32_t sgn = (sg >> (8 * l)) & 0xffu;
            const uint32_t i0g = ((q >> sh) & 0xffu) | ((hb << (8 - 2 * l)) & 256u);
            const uint32_t i1g = ((q >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * l)) & 256u);
            c[2 * l]           = (int) q4f_signed4(__ldg(&mq::grids.threeRows512[i0g]), sgn);
            c[2 * l + 1]       = (int) q4f_signed4(__ldg(&mq::grids.threeRows512[i1g]), sgn >> 4);
        }
        return;
    }
#endif
    q4fq<TYPE>::run(b, i0, c, sc, off);
}

// Coalesced 8-lane-per-block single-pass P=1 Q8_1 activation quantizer into LDS (2x less LDS & dp4a vs P=2).
template <int NT>
Q4_DEV void q4k_nc_quant_lds_q8p1(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                  float * s_lds, bool need_sum, bool sync_after = true) {
    const int     nb    = n_in >> 5;
    const int     u0    = it.tid() >> 3;
    const int     l8    = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            q4nc_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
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
        if (active && amax > 0.0f) {
            q_lds[8 * u + l8] = (int) wh;
        }
        if (need_sum && s_lds != nullptr) {
            sum_q += q4_shfl_xor(it, sum_q, 4);
            sum_q += q4_shfl_xor(it, sum_q, 2);
            sum_q += q4_shfl_xor(it, sum_q, 1);
            if (active && l8 == 0) s_lds[u] = (float) sum_q;
        }
        if (active && l8 == 0) {
            d_lds[u] = d;
        }
    }
    if (sync_after) q4_sync(it);
}

// Coalesced 16-lane-per-block Q8P2 activation quantizer into LDS (with [-127, 127] saturation and zero-block fast skip).
template <int NT>
Q4_DEV void q4k_nc_quant_lds_q8p2(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                  float * s_lds, bool need_sum, bool sync_after = true) {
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
        if (live && m > 0.0f && (l & 1) == 0) {
            q_lds[16 * blk + (l >> 1)]     = ph | (int) ((uint32_t) oh << 16);
            q_lds[16 * blk + 8 + (l >> 1)] = pl | (int) ((uint32_t) ol << 16);
        }
        if (need_sum && s_lds != nullptr) {
            int s = 254 * (h0 + h1) + l0 + l1;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) {
                s += q4_shfl_xor(it, s, o);
            }
            if (live && l == 0) s_lds[blk] = (float) s;
        }
        if (live && l == 0) {
            d_lds[blk] = m / 32258.0f;
        }
    }
    if (sync_after) q4_sync(it);
}

template <uint32_t TYPE, int STRIDE>
Q4_DEV float q4k_nc_row_dot_s(int lane, const uint8_t * row, int n_in, const float * x) {
    if (n_in <= 0 || row == nullptr) return 0.0f;
    if constexpr (TYPE == q4::T_MXFP4) {
        if ((n_in & 31) == 0) {
            const int nb = n_in >> 5;
            float acc = 0.0f;
            for (int u = lane; u < nb; u += STRIDE) {
                const uint8_t * const blk = row + (uint64_t) u * 17u;
                const float d = q4d_e8m0_half(blk[0]);
                const uint8_t * const qs = blk + 1;
                const float * const xb = x + (size_t) u * 32u;
                float s0 = 0.0f, s1 = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    const uint32_t b = qs[j];
                    s0 = q4x_fma((float) mq::fp4.twiceE2M1[b & 15u], xb[j], s0);
                    s1 = q4x_fma((float) mq::fp4.twiceE2M1[b >> 4], xb[j + 16], s1);
                }
                acc = q4x_fma(s0 + s1, d, acc);
            }
            return acc;
        }
    }
    using D = q4d<TYPE>;
    constexpr int L = (D::RUN < 16) ? D::RUN : 16;
    float acc = 0.0f;
    for (int s = lane; s * L < n_in; s += STRIDE) {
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

// Fast batched w1 GEMV + fused squared-ReLU soft clamp (32 rows/CTA, 8 lanes/row, NT=256).
// Single-pass P=1 Q8_1 dp4a (2x fewer dp4a & 2x less Q8_1 LDS vs P=2); stages unaligned 17B MXFP4 rows via 128-bit
// LDS staging and reads aligned/IQ/Q8_0/Q4_K types directly via __ldg (unlocks Q8_0 & T=1..8 verify).
// Grid: (ceil(n_out / 32), top_k, T), block: 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w1_sqrelu_fast_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_moe_w1_sqrelu_fast_body: NT is 256");
    if constexpr (TYPE == q4::T_MXFP4 || q4fq<TYPE>::ok) {
        const int k = it.by();
        const int t = it.bz();
        if (k >= a.top_k || t >= a.T) return;
        const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) k];
        const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
        if (base == nullptr) return;

        const int      n_in  = a.w_d.n_in;
        const int      n_out = a.w_d.n_out;
        const int      nb    = n_in >> 5;
        const int      r0    = it.bx() * 32;
        if (r0 >= n_out) return;
        const int      nrows = (n_out - r0 < 32) ? (n_out - r0) : 32;
        const uint64_t rb    = a.w_d.row_bytes;

        constexpr bool need_s  = q4k_nc_qoff<TYPE>::value;
        constexpr bool stage_w = (TYPE == q4::T_MXFP4);
        int * const           q_lds = q4_lds_take<int>(lds, (size_t) nb * 8u);
        float * const         d_lds = q4_lds_take<float>(lds, (size_t) nb);
        float * const         s_lds = need_s ? q4_lds_take<float>(lds, (size_t) nb) : nullptr;
        unsigned char * const w_lds = stage_w ? lds : nullptr;

        const float * const x_src = a.x + (size_t) t * (size_t) n_in;
        q4k_nc_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds, need_s, !stage_w);

        const uint8_t * const bs0 = base + (uint64_t) r0 * rb;
        if constexpr (stage_w) {
            const uint32_t nbytes = (uint32_t) ((uint64_t) nrows * rb);
            q4k_nc_stage_bytes<NT>(it, w_lds, bs0, nbytes);
            q4_sync(it);
        }

        const int  rho  = it.tid() >> 3;  // 0..31 rows
        const int  l8   = it.tid() & 7;   // 0..7 lanes/row (divides nb=24 evenly)
        const bool live = (rho < nrows);
        float      acc  = 0.0f;
        if (live) {
            const uint8_t * const row_ptr =
                stage_w ? (w_lds + ((uintptr_t) bs0 & 15u) + (uint64_t) rho * rb) : (bs0 + (uint64_t) rho * rb);
            for (int u = l8; u < nb; u += 8) {
                const float du = d_lds[u];
                if (du == 0.0f) continue;
                const int * const qu = q_lds + 8 * u;
                if constexpr (TYPE == q4::T_MXFP4) {
                    int   c[8];
                    float sc[1];
                    q4k_nc_mxfp4_decode_codes(row_ptr + (uint64_t) u * 17u, c, sc);
                    acc = q4_fma(du, q4f_unit_dot<q4k_nc_mxfp4_q, 1>(c, sc, 0.0f, qu, 0.0f), acc);
                } else {
                    using D = q4d<TYPE>;
                    using Q = q4fq<TYPE>;
                    const int e0 = u << 5;
                    int       c[8];
                    float     sc[Q::NS];
                    float     off = 0.0f;
                    q4k_nc_fast_decode<TYPE, true>(row_ptr + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    acc = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), acc);
                }
            }
        }
        acc += q4_shfl_xor(it, acc, 4);
        acc += q4_shfl_xor(it, acc, 2);
        acc += q4_shfl_xor(it, acc, 1);
        const float v = acc * a.w_d.scale;
        if (live && l8 == 0) {
            float y = 0.0f;
            if (v > 0.0f) {
                if (a.clamp_scale > 0.0f) {
                    const float z  = v / a.clamp_scale;
                    const float e2 = q4x_expf(-2.0f * z);
                    const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                    y = u * u;
                } else {
                    y = v * v;
                }
            }
            a.out[((size_t) t * (size_t) a.top_k + (size_t) k) * (size_t) n_out + (size_t) (r0 + rho)] = y;
        }
    }
}

// Fast batched w2 GEMV + weighted slot accumulation (4 rows/CTA, 64 lanes/row, NT=256).
// Single-pass P=1 Q8_1 dp4a (2x fewer dp4a & 2x less Q8_1 LDS vs P=2), overlaps coalesced LDG.E.128 MXFP4 staging,
// skips zero squared-ReLU blocks (du == 0.0f), supports T=1..8 verify, reduces once after all top_k experts.
// Grid: (ceil(n_out / 4), T), block: 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w2_accum_fast_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_moe_w2_accum_fast_body: NT is 256");
    if constexpr (TYPE == q4::T_MXFP4 || q4fq<TYPE>::ok) {
        constexpr bool need_s  = q4k_nc_qoff<TYPE>::value;
        constexpr bool stage_w = (TYPE == q4::T_MXFP4);
        const int      n_in    = a.w_d.n_in;
        const int      n_out   = a.w_d.n_out;
        const int      nb      = n_in >> 5;
        const bool     rows8   = (!stage_w && nb <= 48);
        const int      rpc     = rows8 ? 8 : 4;
        const int      r0      = it.bx() * rpc;
        const int      t       = it.by();
        if (r0 >= n_out || t >= a.T || a.top_k <= 0) return;

        const int      nrows = (n_out - r0 < rpc) ? (n_out - r0) : rpc;
        const uint64_t rb    = a.w_d.row_bytes;

        int * const           q_lds = q4_lds_take<int>(lds, (size_t) nb * 8u);
        float * const         d_lds = q4_lds_take<float>(lds, (size_t) nb);
        float * const         s_lds = need_s ? q4_lds_take<float>(lds, (size_t) nb) : nullptr;
        float * const         red   = q4_lds_take<float>(lds, 16u);  // 4x4 or 8x2 groups of 16
        unsigned char * const w_lds = stage_w ? lds : nullptr;

        const int  g16    = q4_group16(it);  // 0..15
        const int  r_loc  = rows8 ? (g16 >> 1) : (g16 >> 2);
        const int  sub_g  = rows8 ? (g16 & 1) : (g16 & 3);
        const int  l16    = q4_lane16(it);
        const int  l_row  = (sub_g << 4) | l16;
        const int  l_step = rows8 ? 32 : 64;
        const bool live   = (r_loc < nrows);
        const int  r      = r0 + r_loc;

        float total_lane = 0.0f;
        for (int k = 0; k < a.top_k; ++k) {
            const size_t          slot = (size_t) t * (size_t) a.top_k + (size_t) k;
            const int             e    = a.sel_idx[slot];
            const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
            if (base == nullptr) continue;

            const float * const xk = a.x + slot * (size_t) n_in;
            // Overlap activation quantization (q_lds/d_lds) and MXFP4 weight staging (w_lds) before a single sync!
            q4k_nc_quant_lds_q8p1<NT>(it, xk, n_in, q_lds, d_lds, s_lds, need_s, !stage_w);

            const uint8_t * row_ptr = nullptr;
            if constexpr (stage_w) {
                const uint8_t * const bs0    = base + (uint64_t) r0 * rb;
                const uint32_t        nbytes = (uint32_t) ((uint64_t) nrows * rb);
                q4k_nc_stage_bytes<NT>(it, w_lds, bs0, nbytes);
                q4_sync(it);
                row_ptr = live ? (w_lds + ((uintptr_t) bs0 & 15u) + (uint64_t) r_loc * rb) : w_lds;
            } else {
                row_ptr = live ? (base + (uint64_t) r * rb) : base;
            }

            if (live) {
                float acc = 0.0f;
                for (int u = l_row; u < nb; u += l_step) {
                    const float du = d_lds[u];
                    if (du == 0.0f) continue;
                    const int * const qu = q_lds + 8 * u;
                    if constexpr (TYPE == q4::T_MXFP4) {
                        int   c[8];
                        float sc[1];
                        q4k_nc_mxfp4_decode_codes(row_ptr + (uint64_t) u * 17u, c, sc);
                        acc = q4_fma(du, q4f_unit_dot<q4k_nc_mxfp4_q, 1>(c, sc, 0.0f, qu, 0.0f), acc);
                    } else {
                        using D = q4d<TYPE>;
                        using Q = q4fq<TYPE>;
                        const int e0 = u << 5;
                        int       c[8];
                        float     sc[Q::NS];
                        float     off = 0.0f;
                        q4k_nc_fast_decode<TYPE, true>(row_ptr + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                        const float su = Q::OFF ? s_lds[u] : 0.0f;
                        acc = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), acc);
                    }
                }
                total_lane = q4_fma(a.scores[slot], acc, total_lane);
            }
            if (k + 1 < a.top_k) {
                q4_sync(it);
            }
        }
        const float s16 = q4_sum16(it, total_lane);
        if (l16 == 0) {
            red[rows8 ? (r_loc * 2 + sub_g) : (r_loc * 4 + sub_g)] = s16;
        }
        q4_sync(it);
        if (live && sub_g == 0 && l16 == 0) {
            const float sum = (rows8 ? (red[r_loc * 2 + 0] + red[r_loc * 2 + 1])
                                     : ((red[r_loc * 4 + 0] + red[r_loc * 4 + 1]) +
                                        (red[r_loc * 4 + 2] + red[r_loc * 4 + 3]))) *
                              a.w_d.scale;
            a.out[(size_t) t * (size_t) n_out + (size_t) r] = sum;
        }
    }
}

// Batched w1 GEMV + fused squared-ReLU soft clamp across all T * top_k active experts.
// Grid: (ceil(n_out / 16), top_k, T), block: 256. Dynamic LDS: n_in * sizeof(float) if n_in <= 2048.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w1_sqrelu_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_moe_w1_sqrelu_body: NT is 256");
    const int k = it.by();
    const int t = it.bz();
    if (k >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) k];
    const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
    if (base == nullptr) return;

    const int n_in  = a.w_d.n_in;
    const int n_out = a.w_d.n_out;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;
    if (n_in <= 2048) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const row = on ? (base + (uint64_t) r * a.w_d.row_bytes) : base;
    const float acc = q4k_nc_row_dot_s<TYPE, 16>(lane, row, on ? n_in : 0, x_src);
    const float v   = q4_sum16(it, acc) * a.w_d.scale;
    if (on && lane == 0) {
        float y = 0.0f;
        if (v > 0.0f) {
            if (a.clamp_scale > 0.0f) {
                const float z  = v / a.clamp_scale;
                const float e2 = q4x_expf(-2.0f * z);
                const float u  = a.clamp_scale * ((1.0f - e2) / (1.0f + e2));
                y = u * u;
            } else {
                y = v * v;
            }
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) k) * (size_t) n_out + (size_t) r] = y;
    }
}

// Batched w2 GEMV + weighted slot accumulation across all top_k experts per token.
// 4 rows/block (64 lanes/row) for 4x higher GPU occupancy on n_out=768, n_in=4096.
// Grid: (ceil(n_out / 4), T), block: 256. Dynamic LDS: 16 * sizeof(float).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w2_accum_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_moe_w2_accum_body: NT is 256");
    const int t = it.by();
    if (t >= a.T) return;
    float * const red = q4_lds_take<float>(lds, 16u);
    const int n_in    = a.w_d.n_in;
    const int n_out   = a.w_d.n_out;
    const int g16     = q4_group16(it);
    const int r_loc   = g16 >> 2;  // 0..3
    const int sub_g   = g16 & 3;   // 0..3
    const int lane16  = q4_lane16(it);
    const int lane64  = (sub_g << 4) | lane16;
    const int r       = it.bx() * 4 + r_loc;
    const bool on     = (r < n_out);

    float total = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        const size_t slot = (size_t) t * (size_t) a.top_k + (size_t) k;
        const int e = a.sel_idx[slot];
        const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
        const bool ok = on && (base != nullptr);
        const uint8_t * const row = ok ? (base + (uint64_t) r * a.w_d.row_bytes) : nullptr;
        const float * const xk = a.x + slot * (size_t) n_in;
        const float acc = q4k_nc_row_dot_s<TYPE, 64>(lane64, row, ok ? n_in : 0, xk);
        const float s16 = q4_sum16(it, acc);
        if (lane16 == 0) {
            red[r_loc * 4 + sub_g] = s16;
        }
        q4_sync(it);
        if (ok && sub_g == 0 && lane16 == 0) {
            const float d = ((red[r_loc * 4 + 0] + red[r_loc * 4 + 1]) +
                             (red[r_loc * 4 + 2] + red[r_loc * 4 + 3])) * a.w_d.scale;
            total = q4_fma(a.scores[slot], d, total);
        }
        q4_sync(it);
    }
    if (on && sub_g == 0 && lane16 == 0) {
        a.out[(size_t) t * (size_t) n_out + (size_t) r] = total;
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// Per-slot Q8_1 stride (floats) for grid-parallel NC moe_w2_accum: 8*nb int32 q + nb float d + nb float s.
Q4_HD uint64_t q4k_nc_w2_par_qrow_floats(int32_t n_in) {
    const uint64_t nb = (uint64_t) (n_in >> 5);
    return (10ull * nb + 3ull) & ~3ull;
}

// Stage 1: Quantize tc * top_k activation rows ONCE into L2-resident scratch (grid: tc * top_k, block: 256).
template <int NT>
Q4_DEV void q4k_nc_quant_q8p1_rows_body(const q4_item & it, const float * x_base, int32_t n_in, int32_t n_slots,
                                        float * q_buf, uint64_t q_row_f, bool need_sum) {
    static_assert(NT == 256, "q4k_nc_quant_q8p1_rows_body: NT is 256");
    const int sl = it.bx();
    if (sl >= n_slots) return;
    const int     nb    = n_in >> 5;
    float * const row_f = q_buf + (size_t) sl * (size_t) q_row_f;
    int * const   q_dst = reinterpret_cast<int *>(row_f);
    float * const d_dst = row_f + (size_t) (8 * nb);
    float * const s_dst = need_sum ? (row_f + (size_t) (9 * nb)) : nullptr;
    q4k_nc_quant_lds_q8p1<NT>(it, x_base + (size_t) sl * (size_t) n_in, n_in, q_dst, d_dst, s_dst, need_sum, false);
}

// Stage 2: Grid-parallel (row_tile, expert_slot, token) w2 partial GEMV (8 rows/CTA, 32 lanes/row = 1 warp/row).
// Eliminates serial top_k loop, 192x redundant x quantization, and 32 per-expert barriers.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w2_part_body(const q4_item & it, unsigned char * lds, const q4a_nc a, int32_t t0, int32_t tc,
                                    const float * q_buf, uint64_t q_row_f, float * p_buf) {
    static_assert(NT == 256, "q4k_nc_moe_w2_part_body: NT is 256");
    if constexpr (TYPE == q4::T_MXFP4 || q4fq<TYPE>::ok) {
        constexpr bool need_s  = q4k_nc_qoff<TYPE>::value;
        constexpr bool stage_w = (TYPE == q4::T_MXFP4);
        const int      n_in    = a.w_d.n_in;
        const int      n_out   = a.w_d.n_out;
        const int      nb      = n_in >> 5;
        const int      r0      = it.bx() * 8;
        const int      k       = it.by();
        const int      t_loc   = it.bz();
        if (r0 >= n_out || k >= a.top_k || t_loc >= tc) return;
        const int    nrows    = (n_out - r0 < 8) ? (n_out - r0) : 8;
        const int    rho      = it.tid() >> 5;   // 0..7 (1 warp/row)
        const int    lane     = it.tid() & 31;
        const bool   live     = (rho < nrows);
        const int    r        = r0 + rho;
        const int    t        = t0 + t_loc;
        const size_t slot_loc = (size_t) t_loc * (size_t) a.top_k + (size_t) k;
        const size_t slot     = (size_t) t * (size_t) a.top_k + (size_t) k;
        const int    e        = a.sel_idx[slot];
        const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
        if (base == nullptr) {
            if (live && lane == 0) {
                p_buf[slot_loc * (size_t) n_out + (size_t) r] = 0.0f;
            }
            return;
        }
        const uint64_t  rb      = a.w_d.row_bytes;
        const uint8_t * row_ptr = nullptr;
        if constexpr (stage_w) {
            const uint8_t * const bs0    = base + (uint64_t) r0 * rb;
            const uint32_t        nbytes = (uint32_t) ((uint64_t) nrows * rb);
            q4k_nc_stage_bytes<NT>(it, lds, bs0, nbytes);
            q4_sync(it);
            row_ptr = live ? (lds + ((uintptr_t) bs0 & 15u) + (uint64_t) rho * rb) : lds;
        } else {
            (void) lds;
            row_ptr = live ? (base + (uint64_t) r * rb) : base;
        }
        const float * const row_f = q_buf + slot_loc * (size_t) q_row_f;
        const int * const   q_row = reinterpret_cast<const int *>(row_f);
        const float * const d_row = row_f + (size_t) (8 * nb);
        const float * const s_row = need_s ? (row_f + (size_t) (9 * nb)) : nullptr;

        float acc = 0.0f;
        if (live) {
            for (int u = lane; u < nb; u += 32) {
                const float du = d_row[u];
                if (du == 0.0f) continue;
                const int * const qu = q_row + 8 * u;
                if constexpr (TYPE == q4::T_MXFP4) {
                    int   c[8];
                    float sc[1];
                    q4k_nc_mxfp4_decode_codes(row_ptr + (uint64_t) u * 17u, c, sc);
                    acc = q4_fma(du, q4f_unit_dot<q4k_nc_mxfp4_q, 1>(c, sc, 0.0f, qu, 0.0f), acc);
                } else {
                    using D = q4d<TYPE>;
                    using Q = q4fq<TYPE>;
                    const int e0 = u << 5;
                    int       c[8];
                    float     sc[Q::NS];
                    float     off = 0.0f;
                    q4k_nc_fast_decode<TYPE, true>(row_ptr + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK,
                                                   c, sc, off);
                    const float su = Q::OFF ? s_row[u] : 0.0f;
                    acc = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), acc);
                }
            }
        }
        acc = q4_sum16(it, acc);
        acc = acc + q4_shfl_xor(it, acc, 16);
        if (live && lane == 0) {
            p_buf[slot_loc * (size_t) n_out + (size_t) r] = acc;
        }
    }
}

// Stage 3: Deterministic k=0..top_k-1 weighted reduction of partial expert rows (grid: ceil(n_out/256), tc).
template <int NT>
Q4_DEV void q4k_nc_moe_w2_reduce_body(const q4_item & it, const q4a_nc a, int32_t t0, int32_t tc,
                                      const float * p_buf) {
    static_assert(NT == 256, "q4k_nc_moe_w2_reduce_body: NT is 256");
    const int r     = it.bx() * NT + it.tid();
    const int t_loc = it.by();
    const int n_out = a.w_d.n_out;
    if (r >= n_out || t_loc >= tc) return;
    const int t   = t0 + t_loc;
    float     sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        const size_t slot_loc = (size_t) t_loc * (size_t) a.top_k + (size_t) k;
        const size_t slot     = (size_t) t * (size_t) a.top_k + (size_t) k;
        sum = q4_fma(a.scores[slot], p_buf[slot_loc * (size_t) n_out + (size_t) r], sum);
    }
    a.out[(size_t) t * (size_t) n_out + (size_t) r] = sum * a.w_d.scale;
}
#endif

void q4g_nc_ext(q4g_stream_t s, const q4a_nc & a, float * scratch = nullptr, uint64_t scratch_floats = 0);
void q4g_w8_check();
