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

Q4_DEV void q4nc_st4f(float * p, float v0, float v1, float v2, float v3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        *reinterpret_cast<float4 *>(p) = make_float4(v0, v1, v2, v3);
        return;
    }
#endif
    p[0] = v0; p[1] = v1; p[2] = v2; p[3] = v3;
}

Q4_DEV void q4nc_ld4h_f32(const uint16_t * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    uint2 u;
    if ((((uintptr_t) p) & 7u) == 0u) {
        u = __ldg(reinterpret_cast<const uint2 *>(p));
    } else {
        uint64_t w64 = 0ull;
        memcpy(&w64, p, 8);
        u.x = (uint32_t) (w64 & 0xffffffffull);
        u.y = (uint32_t) (w64 >> 32);
    }
    __half2 h0, h1;
    memcpy(&h0, &u.x, 4);
    memcpy(&h1, &u.y, 4);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    v0 = f0.x;
    v1 = f0.y;
    v2 = f1.x;
    v3 = f1.y;
#else
    uint64_t w64 = 0ull;
    memcpy(&w64, p, 8);
    const uint32_t w0 = (uint32_t) (w64 & 0xffffffffull);
    const uint32_t w1 = (uint32_t) (w64 >> 32);
    v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
    v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
    v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
    v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
#endif
}

Q4_DEV uint32_t q4nc_lds_atomic_add(uint32_t * ptr, uint32_t val) {
#if defined(Q4_GPU_SYCL)
    return sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>(*ptr)
        .fetch_add(val);
#elif (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    return atomicAdd(ptr, val);
#else
    const uint32_t old = *ptr;
    *ptr               = old + val;
    return old;
#endif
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

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
// -----------------------------------------------------------------------------
// 4b. Chunk-Parallel WY GDP Prefill (C = 16 tokens/chunk, HH = 3, D = 128, VD = 64)
// -----------------------------------------------------------------------------
// Native Gated Delta Product recurrence on pre-normalized Q[T,H,128], K[T,H,3,128], V[T,H,3,64]:
//   Stage 1 (chunk-parallel, grid=(nch, H), NT=256): builds per-chunk Khat, Qhat, Wq,
//     TI = (I + A)^-1 via 3x16 block triangular inverse, Wk = TI*diag(beta*eG)*Khat, Uv = TI*diag(beta)*V, eG, dC.
//   Stage 2 (chunk-sequential, grid=(H, ceil(VD/32)), NT=256): scans chunks keeping S[32,128] in LDS,
//     computes O = eG*(Qhat*S^T) + Wq*U and updates S = eG[Cc-1]*S + (U^T*diag(dC))*Khat.
static constexpr int32_t  q4k_nc_gdp_wy_ct         = 16;
static constexpr int32_t  q4k_nc_gdp_wy_wave_ch    = 8;      // 128 tokens/wave -> fits L2 (~18.7 MiB at H=32)
static constexpr uint64_t q4k_nc_gdp_wy_blk_floats = 18240u; // Khat(6144)+Qhat(2048)+Wk(6144)+Uv(3072)+Wq(768)+eG(16)+dC(16)+pad

inline size_t q4k_nc_gdp_wy_mat_lds() {
    return 5200u * sizeof(float);  // 20,800 B (<= 48 KiB)
}

inline size_t q4k_nc_gdp_wy_state_lds() {
    return (32u * 129u + 3456u + 16u + 16u) * sizeof(float);  // 30,464 B (<= 48 KiB)
}

inline uint64_t q4k_nc_gdp_wy_scratch_floats(int32_t T, int32_t H) {
    const int32_t nch = (T + q4k_nc_gdp_wy_ct - 1) / q4k_nc_gdp_wy_ct;
    int32_t       wch = (nch < q4k_nc_gdp_wy_wave_ch) ? nch : q4k_nc_gdp_wy_wave_ch;
    if (wch < 1) wch = 1;
    return (uint64_t) wch * (uint64_t) H * q4k_nc_gdp_wy_blk_floats;
}

template <int NT>
Q4_DEV void q4k_nc_gdp_wy_mat_body(const q4_item & it, unsigned char * lds, const q4a_nc a, float * wy_base,
                                   int32_t t_base, int32_t T_wave) {
    static_assert(NT == 256, "q4k_nc_gdp_wy_mat_body: NT must be 256");
    float * const sm    = q4_lds_take<float>(lds, 5200u);
    float * const sm_gv = sm + 4800;   // 16
    float * const sm_bv = sm_gv + 16;  // 48
    float * const sm_eG = sm_bv + 48;  // 16
    float * const sm_dC = sm_eG + 16;  // 16
    float * const sm_D  = sm_dC + 16;  // 256 (16x16)
    float * const sm_bw = sm_D + 256;  // 48

    const int32_t c    = it.bx();
    const int32_t head = it.by();
    if (head >= a.H) return;
    const int32_t t_loc = c * q4k_nc_gdp_wy_ct;
    if (t_loc >= T_wave) return;
    const int32_t t0   = t_base + t_loc;
    const int32_t Cc   = (T_wave - t_loc < q4k_nc_gdp_wy_ct) ? (T_wave - t_loc) : q4k_nc_gdp_wy_ct;
    const int32_t Mc   = 3 * Cc;
    const int32_t H    = a.H;
    const int32_t VD   = a.VD;
    const int32_t tid  = it.tid();
    const int32_t ty   = tid >> 4;  // 0..15
    const int32_t tx   = tid & 15;  // 0..15

    float * const blk    = wy_base + ((size_t) c * (size_t) H + (size_t) head) * (size_t) q4k_nc_gdp_wy_blk_floats;
    float * const Khat_g = blk;
    float * const Qhat_g = Khat_g + 48 * 128;
    float * const Wk_g   = Qhat_g + 16 * 128;
    float * const Uv_g   = Wk_g + 48 * 128;
    float * const Wq_g   = Uv_g + 48 * 64;
    float * const eG_g   = Wq_g + 16 * 48;
    float * const dC_g   = eG_g + 16;

    // Phase 0: Stage pre-normalized K[48, 128] and Q[16, 128] into chunk workspace (zero-padded for tau >= Cc).
    for (int32_t e = tid; e < 48 * 32; e += 256) {
        const int32_t r_idx = e >> 5;
        const int32_t c4    = (e & 31) << 2;
        const int32_t tau   = r_idx / 3;
        const int32_t hh    = r_idx - tau * 3;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        if (tau < Cc) {
            const size_t th_hh = ((size_t) (t0 + tau) * (size_t) H + (size_t) head) * 3u + (size_t) hh;
            q4nc_ld4f(a.x2 + th_hh * 128u + (size_t) c4, k0, k1, k2, k3);
        }
        q4nc_st4f(Khat_g + (size_t) r_idx * 128u + (size_t) c4, k0, k1, k2, k3);
    }
    for (int32_t e = tid; e < 16 * 32; e += 256) {
        const int32_t tau = e >> 5;
        const int32_t c4  = (e & 31) << 2;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (tau < Cc) {
            const size_t q_off = ((size_t) (t0 + tau) * (size_t) H + (size_t) head) * 128u + (size_t) c4;
            q4nc_ld4f(a.x + q_off, q0, q1, q2, q3);
        }
        q4nc_st4f(Qhat_g + (size_t) tau * 128u + (size_t) c4, q0, q1, q2, q3);
    }
    if (tid < 16) {
        if (tid < Cc) {
            const float a_exp = q4x_expf(a.x6[head]);
            const float dt_b  = a.x7[head];
            const float raw_d = a.x4[(size_t) (t0 + tid) * (size_t) H + (size_t) head];
            const float sp    = q4x_softplus(raw_d + dt_b);
            const float g_dec = -a_exp * sp;
            sm_gv[tid]        = (g_dec > -80.0f) ? g_dec : -80.0f;
        } else {
            sm_gv[tid] = 0.0f;
        }
    }
    if (tid < 48) {
        const int32_t tau = tid / 3;
        const int32_t hh  = tid - tau * 3;
        if (tau < Cc) {
            const size_t th_hh = ((size_t) (t0 + tau) * (size_t) H + (size_t) head) * 3u + (size_t) hh;
            sm_bv[tid]         = q4x_sigmoid(a.x5[th_hh]);
        } else {
            sm_bv[tid] = 0.0f;
        }
    }
    q4_sync(it);

    // Backward segment decay table D_tok[16][16], eG[16], dC[16].
    if (tid < 16) {
        const int32_t tau = tid;
        for (int32_t sig = 0; sig < 16; ++sig) {
            sm_D[tau * 16 + sig] = 0.0f;
        }
        if (tau < Cc) {
            sm_D[tau * 16 + tau] = 1.0f;
            float sr             = 0.0f;
            for (int32_t sig = tau - 1; sig >= 0; --sig) {
                sr += sm_gv[sig + 1];
                sm_D[tau * 16 + sig] = q4x_expf(sr);
            }
            const float eg = q4x_expf(sr + sm_gv[0]);
            sm_eG[tau]     = eg;
            eG_g[tau]      = eg;
            if (tau == Cc - 1) {
                for (int32_t sig = 0; sig < 16; ++sig) {
                    dC_g[sig] = (sig < Cc) ? sm_D[tau * 16 + sig] : 0.0f;
                }
            }
        } else {
            sm_eG[tau] = 0.0f;
            eG_g[tau]  = 0.0f;
        }
    }
    q4_sync(it);
    if (tid < 48) {
        sm_bw[tid] = sm_bv[tid] * sm_eG[tid / 3];
    }
    q4_sync(it);

    // Phase 1: [Khat; Qhat] * Khat^T (64 x 48, K = 128 in 4 slabs of 32).
    float * const sm_slab = sm;  // 64 * 33 = 2112 floats
    float         acc[4][3];
    Q4_UNROLL
    for (int rm = 0; rm < 4; ++rm) {
        Q4_UNROLL
        for (int cm = 0; cm < 3; ++cm) {
            acc[rm][cm] = 0.0f;
        }
    }
    for (int32_t k0 = 0; k0 < 128; k0 += 32) {
        for (int32_t e = tid; e < 512; e += 256) {
            const int32_t r   = e >> 3;
            const int32_t c4  = (e & 7) << 2;
            const float * src = (r < 48) ? (Khat_g + (size_t) r * 128u + (size_t) (k0 + c4))
                                         : (Qhat_g + (size_t) (r - 48) * 128u + (size_t) (k0 + c4));
            float v0, v1, v2, v3;
            q4nc_ld4f(src, v0, v1, v2, v3);
            float * dst = sm_slab + r * 33 + c4;
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        }
        q4_sync(it);
        Q4_UNROLL_N(8)
        for (int32_t k = 0; k < 32; ++k) {
            const float a0 = sm_slab[(ty +  0) * 33 + k];
            const float a1 = sm_slab[(ty + 16) * 33 + k];
            const float a2 = sm_slab[(ty + 32) * 33 + k];
            const float a3 = sm_slab[(ty + 48) * 33 + k];
            const float b0 = sm_slab[(tx +  0) * 33 + k];
            const float b1 = sm_slab[(tx + 16) * 33 + k];
            const float b2 = sm_slab[(tx + 32) * 33 + k];
            acc[0][0] = q4_fma(a0, b0, acc[0][0]); acc[0][1] = q4_fma(a0, b1, acc[0][1]); acc[0][2] = q4_fma(a0, b2, acc[0][2]);
            acc[1][0] = q4_fma(a1, b0, acc[1][0]); acc[1][1] = q4_fma(a1, b1, acc[1][1]); acc[1][2] = q4_fma(a1, b2, acc[1][2]);
            acc[2][0] = q4_fma(a2, b0, acc[2][0]); acc[2][1] = q4_fma(a2, b1, acc[2][1]); acc[2][2] = q4_fma(a2, b2, acc[2][2]);
            acc[3][0] = q4_fma(a3, b0, acc[3][0]); acc[3][1] = q4_fma(a3, b1, acc[3][1]); acc[3][2] = q4_fma(a3, b2, acc[3][2]);
        }
        q4_sync(it);
    }

    // Write strictly-lower A into sm_Amat[48][49] and causal Wq into Wq_g[16][48].
    float * const sm_Amat = sm;         // 48 * 49 = 2352
    float * const sm_TI   = sm + 2352;  // 48 * 49 = 2352 (total 4704 <= 4800)
    Q4_UNROLL
    for (int rm = 0; rm < 3; ++rm) {
        const int32_t r  = ty + rm * 16;
        const int32_t tr = r / 3;
        const float   br = sm_bv[r];
        Q4_UNROLL
        for (int cm = 0; cm < 3; ++cm) {
            const int32_t col = tx + cm * 16;
            sm_Amat[r * 49 + col] =
                (col < r && r < Mc) ? (br * sm_D[tr * 16 + (col / 3)] * acc[rm][cm]) : 0.0f;
        }
    }
    Q4_UNROLL
    for (int cm = 0; cm < 3; ++cm) {
        const int32_t col = tx + cm * 16;
        Wq_g[ty * 48 + col] =
            (ty < Cc && col <= 3 * ty + 2) ? (sm_D[ty * 16 + (col / 3)] * acc[3][cm]) : 0.0f;
    }
    q4_sync(it);

    // Phase 2: TI = (I + A)^-1 via 3x16 block lower-triangular inversion.
    if (tid < 48) {
        const int32_t blk_i = tid >> 4;
        const int32_t col   = tid & 15;
        const int32_t b0    = blk_i * 16;
        const int32_t gc    = b0 + col;
        for (int32_t r = 0; r < col; ++r) {
            sm_TI[(b0 + r) * 49 + gc] = 0.0f;
        }
        sm_TI[gc * 49 + gc] = (gc < Mc) ? 1.0f : 0.0f;
        for (int32_t r = col + 1; r < 16; ++r) {
            const int32_t gr = b0 + r;
            if (gr < Mc) {
                float         sum  = 0.0f;
                const float * arow = sm_Amat + gr * 49 + b0;
                for (int32_t s = col; s < r; ++s) {
                    sum = q4_fma(arow[s], sm_TI[(b0 + s) * 49 + gc], sum);
                }
                sm_TI[gr * 49 + gc] = -sum;
            } else {
                sm_TI[gr * 49 + gc] = 0.0f;
            }
        }
    }
    q4_sync(it);
    {
        float         x10 = 0.0f, x21 = 0.0f;
        const float * b10 = sm_Amat + (16 + ty) * 49;
        const float * b21 = sm_Amat + (32 + ty) * 49 + 16;
        for (int32_t s = tx; s < 16; ++s) {
            x10 = q4_fma(b10[s], sm_TI[s * 49 + tx], x10);
            x21 = q4_fma(b21[s], sm_TI[(16 + s) * 49 + (16 + tx)], x21);
        }
        sm_TI[ty * 49 + (16 + tx)] = x10;
        sm_TI[ty * 49 + (32 + tx)] = x21;
    }
    q4_sync(it);
    {
        float         t10 = 0.0f, t21 = 0.0f;
        const float * t11 = sm_TI + (16 + ty) * 49 + 16;
        const float * t22 = sm_TI + (32 + ty) * 49 + 32;
        for (int32_t s = 0; s <= ty; ++s) {
            t10 = q4_fma(t11[s], sm_TI[s * 49 + (16 + tx)], t10);
            t21 = q4_fma(t22[s], sm_TI[s * 49 + (32 + tx)], t21);
        }
        sm_TI[(16 + ty) * 49 + tx]        = -t10;
        sm_TI[(32 + ty) * 49 + (16 + tx)] = -t21;
    }
    q4_sync(it);
    {
        float         x20 = 0.0f;
        const float * b20 = sm_Amat + (32 + ty) * 49;
        const float * b21 = b20 + 16;
        for (int32_t s = tx; s < 16; ++s) {
            x20 = q4_fma(b20[s], sm_TI[s * 49 + tx], x20);
        }
        for (int32_t s = 0; s < 16; ++s) {
            x20 = q4_fma(b21[s], sm_TI[(16 + s) * 49 + tx], x20);
        }
        sm_TI[(16 + ty) * 49 + (32 + tx)] = x20;
    }
    q4_sync(it);
    {
        float         t20 = 0.0f;
        const float * t22 = sm_TI + (32 + ty) * 49 + 32;
        for (int32_t s = 0; s <= ty; ++s) {
            t20 = q4_fma(t22[s], sm_TI[(16 + s) * 49 + (32 + tx)], t20);
        }
        sm_TI[(32 + ty) * 49 + tx] = -t20;
    }
    q4_sync(it);
    sm_TI[ty * 49 + (16 + tx)]        = 0.0f;
    sm_TI[ty * 49 + (32 + tx)]        = 0.0f;
    sm_TI[(16 + ty) * 49 + (32 + tx)] = 0.0f;
    q4_sync(it);

    // Phase 3a: Wk = (TI * diag(bw)) * Khat (48 x 128 in 4 slabs of 32 cols).
    float * const sm_B = sm;  // 48 * 33 = 1584 floats (disjoint from sm_TI at sm + 2352)
    for (int32_t j0 = 0; j0 < 128; j0 += 32) {
        for (int32_t e = tid; e < 384; e += 256) {
            const int32_t s   = e >> 3;
            const int32_t c4  = (e & 7) << 2;
            const float   bws = sm_bw[s];
            float k0, k1, k2, k3;
            q4nc_ld4f(Khat_g + (size_t) s * 128u + (size_t) (j0 + c4), k0, k1, k2, k3);
            float * dst = sm_B + s * 33 + c4;
            dst[0] = k0 * bws; dst[1] = k1 * bws; dst[2] = k2 * bws; dst[3] = k3 * bws;
        }
        q4_sync(it);
        float         w00 = 0.0f, w01 = 0.0f, w10 = 0.0f, w11 = 0.0f, w20 = 0.0f, w21 = 0.0f;
        const int32_t s_lim = (ty + 33 < Mc) ? (ty + 33) : Mc;
        Q4_UNROLL_N(8)
        for (int32_t s = 0; s < s_lim; ++s) {
            const float t0v = sm_TI[(ty +  0) * 49 + s];
            const float t1v = sm_TI[(ty + 16) * 49 + s];
            const float t2v = sm_TI[(ty + 32) * 49 + s];
            const float b0  = sm_B[s * 33 + tx];
            const float b1  = sm_B[s * 33 + tx + 16];
            w00 = q4_fma(t0v, b0, w00); w01 = q4_fma(t0v, b1, w01);
            w10 = q4_fma(t1v, b0, w10); w11 = q4_fma(t1v, b1, w11);
            w20 = q4_fma(t2v, b0, w20); w21 = q4_fma(t2v, b1, w21);
        }
        Wk_g[(size_t) (ty +  0) * 128u + (size_t) (j0 + tx)]      = w00;
        Wk_g[(size_t) (ty +  0) * 128u + (size_t) (j0 + tx + 16)] = w01;
        Wk_g[(size_t) (ty + 16) * 128u + (size_t) (j0 + tx)]      = w10;
        Wk_g[(size_t) (ty + 16) * 128u + (size_t) (j0 + tx + 16)] = w11;
        Wk_g[(size_t) (ty + 32) * 128u + (size_t) (j0 + tx)]      = w20;
        Wk_g[(size_t) (ty + 32) * 128u + (size_t) (j0 + tx + 16)] = w21;
        q4_sync(it);
    }

    // Phase 3b: Uv = (TI * diag(bv)) * V (48 x VD in slabs of 32 cols).
    for (int32_t j0 = 0; j0 < VD; j0 += 32) {
        if ((VD & 3) == 0 && (j0 + 32 <= VD)) {
            for (int32_t e = tid; e < 384; e += 256) {
                const int32_t s   = e >> 3;
                const int32_t c4  = (e & 7) << 2;
                const int32_t tau = s / 3;
                const int32_t hh  = s - tau * 3;
                float *       dst = sm_B + s * 33 + c4;
                if (tau < Cc) {
                    const float  bv    = sm_bv[s];
                    const size_t th_hh = ((size_t) (t0 + tau) * (size_t) H + (size_t) head) * 3u + (size_t) hh;
                    float v0, v1, v2, v3;
                    q4nc_ld4f(a.x3 + th_hh * (size_t) VD + (size_t) (j0 + c4), v0, v1, v2, v3);
                    dst[0] = v0 * bv; dst[1] = v1 * bv; dst[2] = v2 * bv; dst[3] = v3 * bv;
                } else {
                    dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
                }
            }
        } else {
            for (int32_t e = tid; e < 48 * 32; e += 256) {
                const int32_t s   = e >> 5;
                const int32_t j   = e & 31;
                const int32_t tau = s / 3;
                const int32_t hh  = s - tau * 3;
                const int32_t gj  = j0 + j;
                if (tau < Cc && gj < VD) {
                    const size_t th_hh = ((size_t) (t0 + tau) * (size_t) H + (size_t) head) * 3u + (size_t) hh;
                    sm_B[s * 33 + j]   = a.x3[th_hh * (size_t) VD + (size_t) gj] * sm_bv[s];
                } else {
                    sm_B[s * 33 + j] = 0.0f;
                }
            }
        }
        q4_sync(it);
        float         u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f, u20 = 0.0f, u21 = 0.0f;
        const int32_t s_lim = (ty + 33 < Mc) ? (ty + 33) : Mc;
        Q4_UNROLL_N(8)
        for (int32_t s = 0; s < s_lim; ++s) {
            const float t0v = sm_TI[(ty +  0) * 49 + s];
            const float t1v = sm_TI[(ty + 16) * 49 + s];
            const float t2v = sm_TI[(ty + 32) * 49 + s];
            const float b0  = sm_B[s * 33 + tx];
            const float b1  = sm_B[s * 33 + tx + 16];
            u00 = q4_fma(t0v, b0, u00); u01 = q4_fma(t0v, b1, u01);
            u10 = q4_fma(t1v, b0, u10); u11 = q4_fma(t1v, b1, u11);
            u20 = q4_fma(t2v, b0, u20); u21 = q4_fma(t2v, b1, u21);
        }
        const int32_t gj0 = j0 + tx;
        const int32_t gj1 = j0 + tx + 16;
        if (gj0 < VD) {
            Uv_g[(size_t) (ty +  0) * (size_t) VD + (size_t) gj0] = u00;
            Uv_g[(size_t) (ty + 16) * (size_t) VD + (size_t) gj0] = u10;
            Uv_g[(size_t) (ty + 32) * (size_t) VD + (size_t) gj0] = u20;
        }
        if (gj1 < VD) {
            Uv_g[(size_t) (ty +  0) * (size_t) VD + (size_t) gj1] = u01;
            Uv_g[(size_t) (ty + 16) * (size_t) VD + (size_t) gj1] = u11;
            Uv_g[(size_t) (ty + 32) * (size_t) VD + (size_t) gj1] = u21;
        }
        q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_nc_gdp_wy_state_body(const q4_item & it, unsigned char * lds, const q4a_nc a, const float * wy_base,
                                     int32_t t_base, int32_t T_wave) {
    static_assert(NT == 256, "q4k_nc_gdp_wy_state_body: NT must be 256");
    float * const sm_S  = q4_lds_take<float>(lds, 32u * 129u);  // 4128 floats (16512 B)
    float * const sm_W  = q4_lds_take<float>(lds, 3456u);       // 3456 floats (13824 B)
    float * const sm_eG = q4_lds_take<float>(lds, 16u);
    float * const sm_dC = q4_lds_take<float>(lds, 16u);

    float * const sm_B  = sm_W;
    float * const sm_U  = sm_W;
    float * const sm_Wq = sm_W + 1584;
    float * const sm_K  = sm_W + 1584;

    const int32_t head = it.bx();
    if (head >= a.H) return;
    const int32_t v0   = it.by() * 32;
    const int32_t H    = a.H;
    const int32_t VD   = a.VD;
    const int32_t dv   = H * VD;
    const int32_t tid  = it.tid();
    const int32_t ty   = tid >> 4;  // 0..15
    const int32_t tx   = tid & 15;  // 0..15
    const int32_t nch  = (T_wave + q4k_nc_gdp_wy_ct - 1) / q4k_nc_gdp_wy_ct;

    float * const Sh = a.state + (size_t) head * (size_t) VD * 128u;
    for (int32_t e = tid; e < 32 * 32; e += 256) {
        const int32_t lv = e >> 5;
        const int32_t k4 = (e & 31) << 2;
        const int32_t gv = v0 + lv;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (gv < VD) {
            q4nc_ld4f(Sh + (size_t) gv * 128u + (size_t) k4, s0, s1, s2, s3);
        }
        float * dst = sm_S + lv * 129 + k4;
        dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
    }
    q4_sync(it);

    for (int32_t c = 0; c < nch; ++c) {
        const int32_t t_loc = c * q4k_nc_gdp_wy_ct;
        const int32_t t0    = t_base + t_loc;
        const int32_t Cc    = (T_wave - t_loc < q4k_nc_gdp_wy_ct) ? (T_wave - t_loc) : q4k_nc_gdp_wy_ct;
        const int32_t Mc    = 3 * Cc;

        const float * const blk =
            wy_base + ((size_t) c * (size_t) H + (size_t) head) * (size_t) q4k_nc_gdp_wy_blk_floats;
        const float * const Khat_g = blk;
        const float * const Qhat_g = Khat_g + 48 * 128;
        const float * const Wk_g   = Qhat_g + 16 * 128;
        const float * const Uv_g   = Wk_g + 48 * 128;
        const float * const Wq_g   = Uv_g + 48 * 64;
        const float * const eG_g   = Wq_g + 16 * 48;
        const float * const dC_g   = eG_g + 16;

        // Step 2a: [Wk; Qhat] * S^T (64 x 32, K = 128 in 4 slabs of 32).
        float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
        float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
        for (int32_t k0 = 0; k0 < 128; k0 += 32) {
            for (int32_t e = tid; e < 512; e += 256) {
                const int32_t b_r  = e >> 3;
                const int32_t b_c4 = (e & 7) << 2;
                const float * src  = (b_r < 48) ? (Wk_g + (size_t) b_r * 128u + (size_t) (k0 + b_c4))
                                                : (Qhat_g + (size_t) (b_r - 48) * 128u + (size_t) (k0 + b_c4));
                float v0f, v1f, v2f, v3f;
                q4nc_ld4f(src, v0f, v1f, v2f, v3f);
                float * dst = sm_B + b_r * 33 + b_c4;
                dst[0] = v0f; dst[1] = v1f; dst[2] = v2f; dst[3] = v3f;
            }
            q4_sync(it);
            const float * srow0 = sm_S + tx * 129 + k0;
            const float * srow1 = sm_S + (tx + 16) * 129 + k0;
            Q4_UNROLL_N(8)
            for (int32_t k = 0; k < 32; ++k) {
                const float sv0 = srow0[k];
                const float sv1 = srow1[k];
                const float w0  = sm_B[(ty +  0) * 33 + k];
                const float w1  = sm_B[(ty + 16) * 33 + k];
                const float w2  = sm_B[(ty + 32) * 33 + k];
                const float w3  = sm_B[(ty + 48) * 33 + k];
                a00 = q4_fma(w0, sv0, a00); a01 = q4_fma(w0, sv1, a01);
                a10 = q4_fma(w1, sv0, a10); a11 = q4_fma(w1, sv1, a11);
                a20 = q4_fma(w2, sv0, a20); a21 = q4_fma(w2, sv1, a21);
                a30 = q4_fma(w3, sv0, a30); a31 = q4_fma(w3, sv1, a31);
            }
            q4_sync(it);
        }

        const int32_t gv0 = v0 + tx;
        const int32_t gv1 = v0 + tx + 16;
        sm_U[(ty +  0) * 33 + tx] =
            (ty +  0 < Mc && gv0 < VD) ? (Uv_g[(size_t) (ty +  0) * (size_t) VD + (size_t) gv0] - a00) : 0.0f;
        sm_U[(ty + 16) * 33 + tx] =
            (ty + 16 < Mc && gv0 < VD) ? (Uv_g[(size_t) (ty + 16) * (size_t) VD + (size_t) gv0] - a10) : 0.0f;
        sm_U[(ty + 32) * 33 + tx] =
            (ty + 32 < Mc && gv0 < VD) ? (Uv_g[(size_t) (ty + 32) * (size_t) VD + (size_t) gv0] - a20) : 0.0f;
        sm_U[(ty +  0) * 33 + tx + 16] =
            (ty +  0 < Mc && gv1 < VD) ? (Uv_g[(size_t) (ty +  0) * (size_t) VD + (size_t) gv1] - a01) : 0.0f;
        sm_U[(ty + 16) * 33 + tx + 16] =
            (ty + 16 < Mc && gv1 < VD) ? (Uv_g[(size_t) (ty + 16) * (size_t) VD + (size_t) gv1] - a11) : 0.0f;
        sm_U[(ty + 32) * 33 + tx + 16] =
            (ty + 32 < Mc && gv1 < VD) ? (Uv_g[(size_t) (ty + 32) * (size_t) VD + (size_t) gv1] - a21) : 0.0f;

        // Step 2b: Load Wq, eG, dC and compute O = eG * (Qhat * S^T) + Wq * U.
        if (tid < 192) {
            const int32_t r  = tid / 12;
            const int32_t c4 = (tid - r * 12) << 2;
            float w0, w1, w2, w3;
            q4nc_ld4f(Wq_g + (size_t) r * 48u + (size_t) c4, w0, w1, w2, w3);
            float * dst = sm_Wq + r * 49 + c4;
            dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
        }
        if (tid < 16) {
            sm_eG[tid] = eG_g[tid];
            sm_dC[tid] = dC_g[tid];
        }
        q4_sync(it);

        if (ty < Cc) {
            const float * wrow = sm_Wq + ty * 49;
            const int32_t lim  = 3 * ty + 3;
            float         wu0  = 0.0f, wu1 = 0.0f;
            for (int32_t s = 0; s < lim; ++s) {
                const float ws = wrow[s];
                wu0            = q4_fma(ws, sm_U[s * 33 + tx], wu0);
                wu1            = q4_fma(ws, sm_U[s * 33 + tx + 16], wu1);
            }
            const float eg = sm_eG[ty];
            if (gv0 < VD) {
                a.out[(size_t) (t0 + ty) * (size_t) dv + (size_t) head * (size_t) VD + (size_t) gv0] =
                    q4_fma(eg, a30, wu0);
            }
            if (gv1 < VD) {
                a.out[(size_t) (t0 + ty) * (size_t) dv + (size_t) head * (size_t) VD + (size_t) gv1] =
                    q4_fma(eg, a31, wu1);
            }
        }
        q4_sync(it);

        // Step 2c: S = eG[Cc-1] * S + (U^T * diag(dC)) * Khat (4 slabs of 32 cols).
        const float d0 = (ty +  0 < Mc) ? sm_dC[(ty +  0) / 3] : 0.0f;
        const float d1 = (ty + 16 < Mc) ? sm_dC[(ty + 16) / 3] : 0.0f;
        const float d2 = (ty + 32 < Mc) ? sm_dC[(ty + 32) / 3] : 0.0f;
        sm_U[(ty +  0) * 33 + tx]      *= d0;
        sm_U[(ty + 16) * 33 + tx]      *= d1;
        sm_U[(ty + 32) * 33 + tx]      *= d2;
        sm_U[(ty +  0) * 33 + tx + 16] *= d0;
        sm_U[(ty + 16) * 33 + tx + 16] *= d1;
        sm_U[(ty + 32) * 33 + tx + 16] *= d2;
        q4_sync(it);

        const float egl = sm_eG[Cc - 1];
        for (int32_t k0 = 0; k0 < 128; k0 += 32) {
            for (int32_t e = tid; e < 384; e += 256) {
                const int32_t s  = e >> 3;
                const int32_t c4 = (e & 7) << 2;
                float k0f, k1f, k2f, k3f;
                q4nc_ld4f(Khat_g + (size_t) s * 128u + (size_t) (k0 + c4), k0f, k1f, k2f, k3f);
                float * dst = sm_K + s * 33 + c4;
                dst[0] = k0f; dst[1] = k1f; dst[2] = k2f; dst[3] = k3f;
            }
            q4_sync(it);
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            Q4_UNROLL_N(8)
            for (int32_t s = 0; s < Mc; ++s) {
                const float u0v = sm_U[s * 33 + ty];
                const float u1v = sm_U[s * 33 + ty + 16];
                const float bk0 = sm_K[s * 33 + tx];
                const float bk1 = sm_K[s * 33 + tx + 16];
                u00 = q4_fma(u0v, bk0, u00); u01 = q4_fma(u0v, bk1, u01);
                u10 = q4_fma(u1v, bk0, u10); u11 = q4_fma(u1v, bk1, u11);
            }
            sm_S[ty * 129 + k0 + tx]             = q4_fma(sm_S[ty * 129 + k0 + tx],             egl, u00);
            sm_S[ty * 129 + k0 + tx + 16]        = q4_fma(sm_S[ty * 129 + k0 + tx + 16],        egl, u01);
            sm_S[(ty + 16) * 129 + k0 + tx]      = q4_fma(sm_S[(ty + 16) * 129 + k0 + tx],      egl, u10);
            sm_S[(ty + 16) * 129 + k0 + tx + 16] = q4_fma(sm_S[(ty + 16) * 129 + k0 + tx + 16], egl, u11);
            q4_sync(it);
        }
    }

    for (int32_t e = tid; e < 32 * 32; e += 256) {
        const int32_t lv = e >> 5;
        const int32_t k4 = (e & 31) << 2;
        const int32_t gv = v0 + lv;
        if (gv < VD) {
            const float * src = sm_S + lv * 129 + k4;
            q4nc_st4f(Sh + (size_t) gv * 128u + (size_t) k4, src[0], src[1], src[2], src[3]);
        }
    }
}
#endif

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

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_SYCL)) && !defined(Q4_GPU_EMU)
// Fast SMEM/SLM-staged exact-FP32 DSA indexer scoring (IH * ID <= 4096, ID multiple of 4).
template <int NT>
Q4_DEV void q4k_nc_dsa_score_fast_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == 256, "q4k_nc_dsa_score_fast_body: NT is 256");
    const int32_t t = it.by();
    if (t >= a.T || a.ID <= 0 || (a.ID & 3) != 0 || a.IH <= 0 || a.IH > 64 || a.IH * a.ID > 4096) return;
    const int32_t pos0_early = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t n_kv_early = pos0_early + t + 1;
    if (a.top_k > 0 && n_kv_early <= a.top_k) return;
    if (it.bx() * NT >= n_kv_early) return;

    const int32_t ih_id = a.IH * a.ID;
    float * const sm_q  = q4_lds_take<float>(lds, (size_t) ih_id);
    float * const sm_w  = q4_lds_take<float>(lds, (size_t) a.IH);

    const float idx_scale =
        (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / (q4_sqrtf((float) a.ID) * q4_sqrtf((float) a.IH)));
    const float * const qw = a.x4 + (size_t) t * (size_t) a.IH;
    const float * const qt = a.x5 + (size_t) t * (size_t) a.IH * (size_t) a.ID;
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

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_SYCL)) && !defined(Q4_GPU_EMU)
// Exact O(N) 3-pass radix top-K + deterministic ascending-j tie-break + parallel 2048-wide SMEM/SLM bitonic sort.
// Bit-identical to q4k_nc_dsa_topk_body for all top_k <= 2048 (including NaNs, -inf, ties, and -0/+0).
template <int NT>
Q4_DEV void q4k_nc_dsa_topk_fast_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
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

    uint32_t * const sm_hist = q4_lds_take<uint32_t>(lds, 2048u);
    int32_t * const  sm_i    = q4_lds_take<int32_t>(lds, 2048u);
    uint32_t * const sm_grp  = q4_lds_take<uint32_t>(lds, 16u);
    uint32_t * const sm_meta = q4_lds_take<uint32_t>(lds, 8u);  // 0:prefix, 1:rem, 2:n_gt, 3:chunk_tot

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
        q4nc_lds_atomic_add(&sm_hist[read_key(j) >> 21], 1u);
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
            q4nc_lds_atomic_add(&sm_hist[(k >> 10) & 0x7ffu], 1u);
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
            q4nc_lds_atomic_add(&sm_hist[k & 0x3ffu], 1u);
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
            const uint32_t pos = q4nc_lds_atomic_add(&sm_meta[2], 1u);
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

// Q-tiled dense causal prefill attention (D = 128 or 256, kv_fmt 0 F32 / 1 F16).
// Grid: (H, ceil(T / 32)), Block: 256, LDS: q4k_nc_dsa_attn_pf_lds(D) (28.4 KiB D=128, 44.4 KiB D=256).
constexpr int q4k_nc_dsa_pf_bq = 32;
constexpr int q4k_nc_dsa_pf_bk = 32;
constexpr int q4k_nc_dsa_pf_dc = 64;
constexpr int q4k_nc_dsa_pf_nt = 256;

inline size_t q4k_nc_dsa_attn_pf_lds(int32_t D) {
    auto align16 = [](size_t bytes) -> size_t { return (bytes + 15u) & ~(size_t) 15u; };
    const size_t q_bytes  = align16((size_t) D * (size_t) q4k_nc_dsa_pf_bq * sizeof(float));
    const size_t kv_bytes = align16((size_t) q4k_nc_dsa_pf_bk * (size_t) q4k_nc_dsa_pf_dc * sizeof(float));
    const size_t p_bytes  = align16((size_t) q4k_nc_dsa_pf_bk * (size_t) q4k_nc_dsa_pf_bq * sizeof(float));
    const size_t s_bytes  = 3u * align16((size_t) q4k_nc_dsa_pf_bq * sizeof(float));
    return q_bytes + kv_bytes + p_bytes + s_bytes;
}

Q4_DEV float4 q4nc_pf_ld4f(const float * p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4 *>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

Q4_DEV float4 q4nc_pf_ld4h_f32(const uint16_t * p, bool aligned8) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    if (aligned8) {
        const uint2 u = __ldg(reinterpret_cast<const uint2 *>(p));
        __half2 h0, h1;
        memcpy(&h0, &u.x, 4);
        memcpy(&h1, &u.y, 4);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
#else
    (void) aligned8;
#endif
    float v0, v1, v2, v3;
    q4nc_ld4h_f32(p, v0, v1, v2, v3);
    return make_float4(v0, v1, v2, v3);
}

Q4_DEV void q4nc_pf_st4f(float * p, float v0, float v1, float v2, float v3, bool aligned16) {
    if (aligned16) {
        *reinterpret_cast<float4 *>(p) = make_float4(v0, v1, v2, v3);
        return;
    }
    p[0] = v0;
    p[1] = v1;
    p[2] = v2;
    p[3] = v3;
}

template <int KV_FMT>
Q4_DEV float4 q4nc_pf_load_kv4(const float * f32_base, const uint16_t * f16_base, size_t off, bool aligned) {
    if constexpr (KV_FMT == 1) {
        return q4nc_pf_ld4h_f32(f16_base + off, aligned);
    } else {
        return q4nc_pf_ld4f(f32_base + off, aligned);
    }
}

template <int NT, int D_CONST, int KV_FMT>
Q4_DEV void q4k_nc_dsa_attn_pf_impl(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    static_assert(NT == q4k_nc_dsa_pf_nt, "q4k_nc_dsa_attn_pf_impl: NT must be 256");
    static_assert(D_CONST == 128 || D_CONST == 256, "q4k_nc_dsa_attn_pf_impl: D must be 128 or 256");

    constexpr int BQ         = q4k_nc_dsa_pf_bq;
    constexpr int BK         = q4k_nc_dsa_pf_bk;
    constexpr int DC_K       = q4k_nc_dsa_pf_dc;
    constexpr int N_K_CHUNKS = D_CONST / DC_K;  // 2 for D=128, 4 for D=256
    constexpr int DC_V       = 128;
    constexpr int BK_V       = 16;
    constexpr int N_V_CHUNKS = D_CONST / DC_V;  // 1 for D=128, 2 for D=256

    // Reverse q_tile scheduling launches longest causal blocks first for balanced SM utilization.
    const int32_t h      = it.bx();
    const int32_t q_tile = (it.nby() - 1) - it.by();
    const int32_t t0     = q_tile * BQ;
    if (h >= a.H || q_tile < 0 || t0 >= a.T || a.KVH <= 0) return;

    const int32_t KVH      = a.KVH;
    const int32_t kvh      = (h * KVH) / a.H;
    const int32_t pos0     = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t t_last   = (t0 + BQ - 1 < a.T) ? (t0 + BQ - 1) : (a.T - 1);
    const int32_t n_kv_cta = pos0 + t_last + 1;
    if (n_kv_cta <= 0) return;

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D_CONST));

    const size_t kv_stride          = (size_t) KVH * (size_t) D_CONST;
    const size_t kvh_off            = (size_t) kvh * (size_t) D_CONST;
    const uint16_t * const k16_base = reinterpret_cast<const uint16_t *>(a.state);
    const uint16_t * const v16_base = reinterpret_cast<const uint16_t *>(a.state2);

    const bool q_al = ((((uintptr_t) a.x) & 15u) == 0u);
    const bool o_al = ((((uintptr_t) a.out) & 15u) == 0u);
    const bool k_al = (KV_FMT == 1) ? ((((uintptr_t) a.state) & 7u) == 0u) : ((((uintptr_t) a.state) & 15u) == 0u);
    const bool v_al = (KV_FMT == 1) ? ((((uintptr_t) a.state2) & 7u) == 0u) : ((((uintptr_t) a.state2) & 15u) == 0u);

    // Dynamic LDS layout matching q4k_nc_dsa_attn_pf_lds(D_CONST).
    // sm_kv holds 2048 floats, reused as K[DC_K=64][BK=32] (swizzled) and V[BK_V=16][DC_V=128].
    float * const sm_q     = q4_lds_take<float>(lds, (size_t) D_CONST * (size_t) BQ);
    float * const sm_kv    = q4_lds_take<float>(lds, (size_t) BK * (size_t) DC_K);
    float * const sm_p     = q4_lds_take<float>(lds, (size_t) BK * (size_t) BQ);
    float * const sm_m     = q4_lds_take<float>(lds, (size_t) BQ);
    float * const sm_l     = q4_lds_take<float>(lds, (size_t) BQ);
    float * const sm_alpha = q4_lds_take<float>(lds, (size_t) BQ);

    const int tid = it.tid();

    // K load mapping: 32 rows x 8 col4 groups (0-way bank conflicts on write and float4 read).
    const int kr    = tid >> 3;         // 0..31
    const int kcol8 = tid & 7;          // 0..7
    const int kcol0 = kcol8 * 4;        // 0..28
    const int kcol1 = kcol0 + 32;       // 32..60
    const int kr_sw = kr ^ (kcol8 << 2);

    // QK^T 4-way split-D mapping: 4 quarters x (8 M-groups of 4 rows x 8 N-groups of 4 cols).
    const int quarter = tid >> 6;       // 0..3
    const int ltid    = tid & 63;
    const int qm      = ltid >> 3;      // 0..7 -> rows qm*4 .. qm*4+3
    const int kn      = ltid & 7;       // 0..7 -> cols kn*4 .. kn*4+3
    const int d_start = quarter * 16;   // 0, 16, 32, 48

    // Online softmax mapping: 32 rows x 8 threads/row (4 keys/thread; shuffle masks 1, 2, 4).
    const int sm_row = tid >> 3;        // 0..31
    const int sm_cg  = tid & 7;         // 0..7

    // PV and V-load mapping: 8 M-groups (4 rows each) x 32 N-groups (4 cols each = DC_V=128).
    const int tm   = tid >> 5;          // 0..7
    const int tn   = tid & 31;          // 0..31
    const int vcol = tn * 4;            // 0..124

    if (tid < BQ) {
        sm_m[tid]     = q4_neg_inf();
        sm_l[tid]     = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    // Load Q[BQ][D_CONST] once into transposed sm_q[D_CONST][BQ].
    {
        const int32_t t_q = t0 + kr;
        const float * q_row =
            (t_q < a.T) ? (a.x + ((size_t) t_q * (size_t) a.H + (size_t) h) * (size_t) D_CONST) : nullptr;
        for (int c = 0; c < N_K_CHUNKS; ++c) {
            const int    d0  = c * DC_K + kcol0;
            const int    d1  = c * DC_K + kcol1;
            const float4 qv0 = (q_row != nullptr) ? q4nc_pf_ld4f(q_row + (size_t) d0, q_al)
                                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 qv1 = (q_row != nullptr) ? q4nc_pf_ld4f(q_row + (size_t) d1, q_al)
                                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sm_q[(d0 + 0) * BQ + kr] = qv0.x;
            sm_q[(d0 + 1) * BQ + kr] = qv0.y;
            sm_q[(d0 + 2) * BQ + kr] = qv0.z;
            sm_q[(d0 + 3) * BQ + kr] = qv0.w;
            sm_q[(d1 + 0) * BQ + kr] = qv1.x;
            sm_q[(d1 + 1) * BQ + kr] = qv1.y;
            sm_q[(d1 + 2) * BQ + kr] = qv1.z;
            sm_q[(d1 + 3) * BQ + kr] = qv1.w;
        }
    }

    float o_acc[N_V_CHUNKS][4][4];
    Q4_UNROLL
    for (int c = 0; c < N_V_CHUNKS; ++c) {
        Q4_UNROLL
        for (int mi = 0; mi < 4; ++mi) {
            o_acc[c][mi][0] = 0.0f;
            o_acc[c][mi][1] = 0.0f;
            o_acc[c][mi][2] = 0.0f;
            o_acc[c][mi][3] = 0.0f;
        }
    }

    q4_sync(it);

    const bool cta_full_q = (t0 + BQ <= a.T);

    for (int32_t j0 = 0; j0 < n_kv_cta; j0 += BK) {
        const bool    full_tile = cta_full_q && (j0 + BK - 1 <= pos0 + t0);
        const int32_t j_kr      = j0 + kr;
        const bool    ok_kr     = full_tile || (j_kr < n_kv_cta);
        const size_t  k_row_off = (size_t) j_kr * kv_stride + kvh_off;

        // 1. QK^T: 4x4 outer product per thread (4-way split-D, software-pipelined K staging).
        float s[4][4];
        Q4_UNROLL
        for (int mi = 0; mi < 4; ++mi) {
            s[mi][0] = 0.0f;
            s[mi][1] = 0.0f;
            s[mi][2] = 0.0f;
            s[mi][3] = 0.0f;
        }

        {
            const float4 k0 = ok_kr ? q4nc_pf_load_kv4<KV_FMT>(a.state, k16_base, k_row_off + (size_t) kcol0, k_al)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 k1 = ok_kr ? q4nc_pf_load_kv4<KV_FMT>(a.state, k16_base, k_row_off + (size_t) kcol1, k_al)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sm_kv[(kcol0 + 0) * BK + kr_sw] = k0.x;
            sm_kv[(kcol0 + 1) * BK + kr_sw] = k0.y;
            sm_kv[(kcol0 + 2) * BK + kr_sw] = k0.z;
            sm_kv[(kcol0 + 3) * BK + kr_sw] = k0.w;
            sm_kv[(kcol1 + 0) * BK + kr_sw] = k1.x;
            sm_kv[(kcol1 + 1) * BK + kr_sw] = k1.y;
            sm_kv[(kcol1 + 2) * BK + kr_sw] = k1.z;
            sm_kv[(kcol1 + 3) * BK + kr_sw] = k1.w;
        }
        q4_sync(it);

        for (int c = 0; c < N_K_CHUNKS; ++c) {
            float4 kn0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 kn1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (c + 1 < N_K_CHUNKS && ok_kr) {
                const size_t n_off = k_row_off + (size_t) ((c + 1) * DC_K);
                kn0                = q4nc_pf_load_kv4<KV_FMT>(a.state, k16_base, n_off + (size_t) kcol0, k_al);
                kn1                = q4nc_pf_load_kv4<KV_FMT>(a.state, k16_base, n_off + (size_t) kcol1, k_al);
            }

            const int d_q_base = c * DC_K + d_start;
            Q4_UNROLL
            for (int db = 0; db < 4; ++db) {
                const int d0    = d_start + db * 4;
                const int swiz  = ((d0 >> 2) & 7) << 2;
                const int k_col = (kn * 4) ^ swiz;
                Q4_UNROLL
                for (int dk = 0; dk < 4; ++dk) {
                    const float4 qv = *reinterpret_cast<const float4 *>(sm_q + (d_q_base + db * 4 + dk) * BQ + qm * 4);
                    const float4 kv = *reinterpret_cast<const float4 *>(sm_kv + (d0 + dk) * BK + k_col);
                    s[0][0]         = q4_fma(qv.x, kv.x, s[0][0]);
                    s[0][1]         = q4_fma(qv.x, kv.y, s[0][1]);
                    s[0][2]         = q4_fma(qv.x, kv.z, s[0][2]);
                    s[0][3]         = q4_fma(qv.x, kv.w, s[0][3]);
                    s[1][0]         = q4_fma(qv.y, kv.x, s[1][0]);
                    s[1][1]         = q4_fma(qv.y, kv.y, s[1][1]);
                    s[1][2]         = q4_fma(qv.y, kv.z, s[1][2]);
                    s[1][3]         = q4_fma(qv.y, kv.w, s[1][3]);
                    s[2][0]         = q4_fma(qv.z, kv.x, s[2][0]);
                    s[2][1]         = q4_fma(qv.z, kv.y, s[2][1]);
                    s[2][2]         = q4_fma(qv.z, kv.z, s[2][2]);
                    s[2][3]         = q4_fma(qv.z, kv.w, s[2][3]);
                    s[3][0]         = q4_fma(qv.w, kv.x, s[3][0]);
                    s[3][1]         = q4_fma(qv.w, kv.y, s[3][1]);
                    s[3][2]         = q4_fma(qv.w, kv.z, s[3][2]);
                    s[3][3]         = q4_fma(qv.w, kv.w, s[3][3]);
                }
            }

            if (c + 1 < N_K_CHUNKS) {
                q4_sync(it);
                sm_kv[(kcol0 + 0) * BK + kr_sw] = kn0.x;
                sm_kv[(kcol0 + 1) * BK + kr_sw] = kn0.y;
                sm_kv[(kcol0 + 2) * BK + kr_sw] = kn0.z;
                sm_kv[(kcol0 + 3) * BK + kr_sw] = kn0.w;
                sm_kv[(kcol1 + 0) * BK + kr_sw] = kn1.x;
                sm_kv[(kcol1 + 1) * BK + kr_sw] = kn1.y;
                sm_kv[(kcol1 + 2) * BK + kr_sw] = kn1.z;
                sm_kv[(kcol1 + 3) * BK + kr_sw] = kn1.w;
                q4_sync(it);
            }
        }

        // Reduce 4 split-D quarters into row-major scaled S[BQ][BK] in sm_kv[0..1023].
        if (quarter == 1) {
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                *reinterpret_cast<float4 *>(sm_p + (qm * 4 + mi) * BK + kn * 4) =
                    make_float4(s[mi][0], s[mi][1], s[mi][2], s[mi][3]);
            }
        }
        q4_sync(it);

        if (quarter == 2) {
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                *reinterpret_cast<float4 *>(sm_kv + (qm * 4 + mi) * BK + kn * 4) =
                    make_float4(s[mi][0], s[mi][1], s[mi][2], s[mi][3]);
            }
        } else if (quarter == 3) {
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                *reinterpret_cast<float4 *>(sm_kv + 1024 + (qm * 4 + mi) * BK + kn * 4) =
                    make_float4(s[mi][0], s[mi][1], s[mi][2], s[mi][3]);
            }
        }
        q4_sync(it);

        if (quarter == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                const int    idx = (qm * 4 + mi) * BK + kn * 4;
                const float4 r1  = *reinterpret_cast<const float4 *>(sm_p + idx);
                const float4 r2  = *reinterpret_cast<const float4 *>(sm_kv + idx);
                const float4 r3  = *reinterpret_cast<const float4 *>(sm_kv + 1024 + idx);
                *reinterpret_cast<float4 *>(sm_kv + idx) =
                    make_float4(((s[mi][0] + r1.x) + (r2.x + r3.x)) * scale,
                                ((s[mi][1] + r1.y) + (r2.y + r3.y)) * scale,
                                ((s[mi][2] + r1.z) + (r2.z + r3.z)) * scale,
                                ((s[mi][3] + r1.w) + (r2.w + r3.w)) * scale);
            }
        }
        q4_sync(it);

        // 2. Online softmax (8 threads/row; masks 1, 2, 4 safe on wave32 and wave64) + V stage-0 prefetch.
        const int32_t j_v0a   = j0 + tm;
        const int32_t j_v0b   = j0 + tm + 8;
        const bool    ok_v0a  = full_tile || (j_v0a < n_kv_cta);
        const bool    ok_v0b  = full_tile || (j_v0b < n_kv_cta);
        const size_t  off_v0a = (size_t) j_v0a * kv_stride + kvh_off + (size_t) vcol;
        const size_t  off_v0b = (size_t) j_v0b * kv_stride + kvh_off + (size_t) vcol;

        float4 vn0 = ok_v0a ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v0a, v_al)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vn1 = ok_v0b ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v0b, v_al)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        {
            const float4  sv    = *reinterpret_cast<const float4 *>(sm_kv + sm_row * BK + sm_cg * 4);
            const int32_t t_q   = t0 + sm_row;
            const int32_t max_j = pos0 + t_q;
            const int     n0    = sm_cg * 4;
            const bool    v0    = full_tile || (t_q < a.T && (j0 + n0 + 0) <= max_j);
            const bool    v1    = full_tile || (t_q < a.T && (j0 + n0 + 1) <= max_j);
            const bool    v2    = full_tile || (t_q < a.T && (j0 + n0 + 2) <= max_j);
            const bool    v3    = full_tile || (t_q < a.T && (j0 + n0 + 3) <= max_j);

            const float neg_inf = q4_neg_inf();
            const float x0      = v0 ? sv.x : neg_inf;
            const float x1      = v1 ? sv.y : neg_inf;
            const float x2      = v2 ? sv.z : neg_inf;
            const float x3      = v3 ? sv.w : neg_inf;

            float rmax  = (x0 > x1) ? x0 : x1;
            float rmax2 = (x2 > x3) ? x2 : x3;
            if (rmax2 > rmax) rmax = rmax2;
            float t_sh = q4_shfl_xor(it, rmax, 1);
            if (t_sh > rmax) rmax = t_sh;
            t_sh = q4_shfl_xor(it, rmax, 2);
            if (t_sh > rmax) rmax = t_sh;
            t_sh = q4_shfl_xor(it, rmax, 4);
            if (t_sh > rmax) rmax = t_sh;

            const float m_prev = sm_m[sm_row];
            const float l_prev = sm_l[sm_row];
            const float m_new  = (rmax > m_prev) ? rmax : m_prev;
            const float alpha  = (l_prev > 0.0f) ? q4x_expf(m_prev - m_new) : 0.0f;

            const float p0 = v0 ? q4x_expf(x0 - m_new) : 0.0f;
            const float p1 = v1 ? q4x_expf(x1 - m_new) : 0.0f;
            const float p2 = v2 ? q4x_expf(x2 - m_new) : 0.0f;
            const float p3 = v3 ? q4x_expf(x3 - m_new) : 0.0f;

            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += q4_shfl_xor(it, l_tile, 1);
            l_tile += q4_shfl_xor(it, l_tile, 2);
            l_tile += q4_shfl_xor(it, l_tile, 4);

            if (sm_cg == 0) {
                sm_m[sm_row]     = m_new;
                sm_l[sm_row]     = q4_fma(l_prev, alpha, l_tile);
                sm_alpha[sm_row] = alpha;
            }

            // Store P transposed as sm_p[BK][BQ] for broadcast float4 loads in PV.
            sm_p[(n0 + 0) * BQ + sm_row] = p0;
            sm_p[(n0 + 1) * BQ + sm_row] = p1;
            sm_p[(n0 + 2) * BQ + sm_row] = p2;
            sm_p[(n0 + 3) * BQ + sm_row] = p3;
        }
        q4_sync(it);

        // 3. PV: 4x4 outer product per thread (BK_V=16 x DC_V=128 in sm_kv, pipelined V staging).
        const float4 av    = *reinterpret_cast<const float4 *>(sm_alpha + tm * 4);
        const float  al[4] = {av.x, av.y, av.z, av.w};

        const int32_t j_v1a   = j0 + BK_V + tm;
        const int32_t j_v1b   = j0 + BK_V + tm + 8;
        const bool    ok_v1a  = full_tile || (j_v1a < n_kv_cta);
        const bool    ok_v1b  = full_tile || (j_v1b < n_kv_cta);
        const size_t  off_v1a = (size_t) j_v1a * kv_stride + kvh_off + (size_t) vcol;
        const size_t  off_v1b = (size_t) j_v1b * kv_stride + kvh_off + (size_t) vcol;

        *reinterpret_cast<float4 *>(sm_kv + tm * DC_V + vcol)       = vn0;
        *reinterpret_cast<float4 *>(sm_kv + (tm + 8) * DC_V + vcol) = vn1;
        q4_sync(it);

        Q4_UNROLL
        for (int c = 0; c < N_V_CHUNKS; ++c) {
            Q4_UNROLL
            for (int mi = 0; mi < 4; ++mi) {
                o_acc[c][mi][0] *= al[mi];
                o_acc[c][mi][1] *= al[mi];
                o_acc[c][mi][2] *= al[mi];
                o_acc[c][mi][3] *= al[mi];
            }

            const size_t c_voff = (size_t) (c * DC_V);
            vn0 = ok_v1a ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v1a + c_voff, v_al)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            vn1 = ok_v1b ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v1b + c_voff, v_al)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            Q4_UNROLL_N(4)
            for (int k = 0; k < BK_V; ++k) {
                const float4 pv = *reinterpret_cast<const float4 *>(sm_p + k * BQ + tm * 4);
                const float4 vv = *reinterpret_cast<const float4 *>(sm_kv + k * DC_V + vcol);
                o_acc[c][0][0]  = q4_fma(pv.x, vv.x, o_acc[c][0][0]);
                o_acc[c][0][1]  = q4_fma(pv.x, vv.y, o_acc[c][0][1]);
                o_acc[c][0][2]  = q4_fma(pv.x, vv.z, o_acc[c][0][2]);
                o_acc[c][0][3]  = q4_fma(pv.x, vv.w, o_acc[c][0][3]);
                o_acc[c][1][0]  = q4_fma(pv.y, vv.x, o_acc[c][1][0]);
                o_acc[c][1][1]  = q4_fma(pv.y, vv.y, o_acc[c][1][1]);
                o_acc[c][1][2]  = q4_fma(pv.y, vv.z, o_acc[c][1][2]);
                o_acc[c][1][3]  = q4_fma(pv.y, vv.w, o_acc[c][1][3]);
                o_acc[c][2][0]  = q4_fma(pv.z, vv.x, o_acc[c][2][0]);
                o_acc[c][2][1]  = q4_fma(pv.z, vv.y, o_acc[c][2][1]);
                o_acc[c][2][2]  = q4_fma(pv.z, vv.z, o_acc[c][2][2]);
                o_acc[c][2][3]  = q4_fma(pv.z, vv.w, o_acc[c][2][3]);
                o_acc[c][3][0]  = q4_fma(pv.w, vv.x, o_acc[c][3][0]);
                o_acc[c][3][1]  = q4_fma(pv.w, vv.y, o_acc[c][3][1]);
                o_acc[c][3][2]  = q4_fma(pv.w, vv.z, o_acc[c][3][2]);
                o_acc[c][3][3]  = q4_fma(pv.w, vv.w, o_acc[c][3][3]);
            }
            q4_sync(it);

            *reinterpret_cast<float4 *>(sm_kv + tm * DC_V + vcol)       = vn0;
            *reinterpret_cast<float4 *>(sm_kv + (tm + 8) * DC_V + vcol) = vn1;
            q4_sync(it);

            if (c + 1 < N_V_CHUNKS) {
                const size_t n_voff = (size_t) ((c + 1) * DC_V);
                vn0 = ok_v0a ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v0a + n_voff, v_al)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                vn1 = ok_v0b ? q4nc_pf_load_kv4<KV_FMT>(a.state2, v16_base, off_v0b + n_voff, v_al)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }

            Q4_UNROLL_N(4)
            for (int k = 0; k < BK_V; ++k) {
                const float4 pv = *reinterpret_cast<const float4 *>(sm_p + (BK_V + k) * BQ + tm * 4);
                const float4 vv = *reinterpret_cast<const float4 *>(sm_kv + k * DC_V + vcol);
                o_acc[c][0][0]  = q4_fma(pv.x, vv.x, o_acc[c][0][0]);
                o_acc[c][0][1]  = q4_fma(pv.x, vv.y, o_acc[c][0][1]);
                o_acc[c][0][2]  = q4_fma(pv.x, vv.z, o_acc[c][0][2]);
                o_acc[c][0][3]  = q4_fma(pv.x, vv.w, o_acc[c][0][3]);
                o_acc[c][1][0]  = q4_fma(pv.y, vv.x, o_acc[c][1][0]);
                o_acc[c][1][1]  = q4_fma(pv.y, vv.y, o_acc[c][1][1]);
                o_acc[c][1][2]  = q4_fma(pv.y, vv.z, o_acc[c][1][2]);
                o_acc[c][1][3]  = q4_fma(pv.y, vv.w, o_acc[c][1][3]);
                o_acc[c][2][0]  = q4_fma(pv.z, vv.x, o_acc[c][2][0]);
                o_acc[c][2][1]  = q4_fma(pv.z, vv.y, o_acc[c][2][1]);
                o_acc[c][2][2]  = q4_fma(pv.z, vv.z, o_acc[c][2][2]);
                o_acc[c][2][3]  = q4_fma(pv.z, vv.w, o_acc[c][2][3]);
                o_acc[c][3][0]  = q4_fma(pv.w, vv.x, o_acc[c][3][0]);
                o_acc[c][3][1]  = q4_fma(pv.w, vv.y, o_acc[c][3][1]);
                o_acc[c][3][2]  = q4_fma(pv.w, vv.z, o_acc[c][3][2]);
                o_acc[c][3][3]  = q4_fma(pv.w, vv.w, o_acc[c][3][3]);
            }
            q4_sync(it);

            if (c + 1 < N_V_CHUNKS) {
                *reinterpret_cast<float4 *>(sm_kv + tm * DC_V + vcol)       = vn0;
                *reinterpret_cast<float4 *>(sm_kv + (tm + 8) * DC_V + vcol) = vn1;
                q4_sync(it);
            }
        }
    }

    // 4. Final normalization and coalesced output store.
    const float4 lv     = *reinterpret_cast<const float4 *>(sm_l + tm * 4);
    const float  inv[4] = {
        (lv.x > 0.0f) ? (1.0f / lv.x) : 0.0f,
        (lv.y > 0.0f) ? (1.0f / lv.y) : 0.0f,
        (lv.z > 0.0f) ? (1.0f / lv.z) : 0.0f,
        (lv.w > 0.0f) ? (1.0f / lv.w) : 0.0f,
    };

    Q4_UNROLL
    for (int mi = 0; mi < 4; ++mi) {
        const int32_t t_row = t0 + tm * 4 + mi;
        if (t_row < a.T) {
            float * const dst = a.out + ((size_t) t_row * (size_t) a.H + (size_t) h) * (size_t) D_CONST;
            Q4_UNROLL
            for (int c = 0; c < N_V_CHUNKS; ++c) {
                q4nc_pf_st4f(dst + (size_t) (c * DC_V + vcol),
                             o_acc[c][mi][0] * inv[mi],
                             o_acc[c][mi][1] * inv[mi],
                             o_acc[c][mi][2] * inv[mi],
                             o_acc[c][mi][3] * inv[mi],
                             o_al);
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_nc_dsa_attn_pf_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
    if (a.D == 128) {
        if (a.kv_fmt == 1) {
            q4k_nc_dsa_attn_pf_impl<NT, 128, 1>(it, lds, a);
        } else {
            q4k_nc_dsa_attn_pf_impl<NT, 128, 0>(it, lds, a);
        }
    } else if (a.D == 256) {
        if (a.kv_fmt == 1) {
            q4k_nc_dsa_attn_pf_impl<NT, 256, 1>(it, lds, a);
        } else {
            q4k_nc_dsa_attn_pf_impl<NT, 256, 0>(it, lds, a);
        }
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
#elif defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t t   = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t sel = t & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
    const uint32_t hi  = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
    const uint32_t m   = ((t >> 3) & 0x01010101u) * 0xffu;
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

// Load 16 unaligned bytes safely from global/LDS memory using aligned 32-bit loads (__ldg on CUDA)
// whenever `has_tail` guarantees >= 3 bytes past p+16, falling back to exact byte loads on the final block.
template <bool GLOBAL = false>
Q4_DEV void q4k_nc_ld16_unaligned(const uint8_t * p, uint32_t (&w)[4], bool has_tail = true) {
#if defined(Q4_GPU_EMU)
    (void) has_tail;
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        w[k] = q4d_le32(p + 4 * k);
    }
#else
    const uintptr_t addr = (uintptr_t) p;
    const uint32_t  sh   = (uint32_t) (addr & 3u) * 8u;
    if (sh == 0u) {
        const uint32_t * const p4 = reinterpret_cast<const uint32_t *>(p);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
        if constexpr (GLOBAL) {
            w[0] = __ldg(p4 + 0);
            w[1] = __ldg(p4 + 1);
            w[2] = __ldg(p4 + 2);
            w[3] = __ldg(p4 + 3);
            return;
        }
#endif
        w[0] = p4[0];
        w[1] = p4[1];
        w[2] = p4[2];
        w[3] = p4[3];
    } else if (has_tail) {
        const uint32_t * const p4 = reinterpret_cast<const uint32_t *>(addr & ~(uintptr_t) 3u);
        uint32_t a0, a1, a2, a3, a4;
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
        if constexpr (GLOBAL) {
            a0 = __ldg(p4 + 0);
            a1 = __ldg(p4 + 1);
            a2 = __ldg(p4 + 2);
            a3 = __ldg(p4 + 3);
            a4 = __ldg(p4 + 4);
        } else {
            a0 = p4[0]; a1 = p4[1]; a2 = p4[2]; a3 = p4[3]; a4 = p4[4];
        }
#else
        a0 = p4[0]; a1 = p4[1]; a2 = p4[2]; a3 = p4[3]; a4 = p4[4];
#endif
        const uint32_t lsh = 32u - sh;
        w[0]               = (a0 >> sh) | (a1 << lsh);
        w[1]               = (a1 >> sh) | (a2 << lsh);
        w[2]               = (a2 >> sh) | (a3 << lsh);
        w[3]               = (a3 >> sh) | (a4 << lsh);
    } else {
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            w[k] = q4d_le32(p + 4 * k);
        }
    }
#endif
}

template <bool GLOBAL = false>
Q4_DEV void q4k_nc_mxfp4_decode_codes(const uint8_t * blk, int (&c)[8], float (&sc)[1], bool has_tail = true) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    sc[0] = q4d_e8m0_half(GLOBAL ? __ldg(blk) : blk[0]);
#else
    sc[0] = q4d_e8m0_half(blk[0]);
#endif
    uint32_t w[4];
    q4k_nc_ld16_unaligned<GLOBAL>(blk + 1, w, has_tail);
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

// Fast __ldg + __popc decoders for Maya-S/Maya-M IQ types (IQ2_S, IQ3_XXS, IQ3_S) with generic q4fq fallback.
// GLOBAL=true also routes weight byte/half loads through __ldg texture cache on CUDA (direct global reads in w2).
template <uint32_t TYPE, bool GLOBAL = false>
Q4_DEV void q4k_nc_fast_decode(const uint8_t * b, int i0, int (&c)[8], float (&sc)[q4fq<TYPE>::NS], float & off) {
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    auto ld8 = [](const uint8_t * p) -> uint32_t {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
        return GLOBAL ? (uint32_t) __ldg(p) : (uint32_t) (*p);
#else
        return (uint32_t) (*p);
#endif
    };
    auto ld16 = [](const uint8_t * p) -> uint32_t {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
        return GLOBAL ? (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(p)) : q4q_ld16(p);
#else
        return q4q_ld16(p);
#endif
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
            const uint32_t gi = ((idx >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            const uint64_t grid = __ldg(&mq::grids.twoRows1024[gi]);
#else
            const uint64_t grid = mq::grids.twoRows1024[gi];
#endif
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
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            c[2 * l]             = (int) q4f_signed4(__ldg(&mq::grids.threeRows256[(q >> sh) & 0xffu]), signs);
            c[2 * l + 1]         = (int) q4f_signed4(__ldg(&mq::grids.threeRows256[(q >> (sh + 8)) & 0xffu]), signs >> 4);
#else
            c[2 * l]             = (int) q4f_signed4(mq::grids.threeRows256[(q >> sh) & 0xffu], signs);
            c[2 * l + 1]         = (int) q4f_signed4(mq::grids.threeRows256[(q >> (sh + 8)) & 0xffu], signs >> 4);
#endif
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
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
            c[2 * l]           = (int) q4f_signed4(__ldg(&mq::grids.threeRows512[i0g]), sgn);
            c[2 * l + 1]       = (int) q4f_signed4(__ldg(&mq::grids.threeRows512[i1g]), sgn >> 4);
#else
            c[2 * l]           = (int) q4f_signed4(mq::grids.threeRows512[i0g], sgn);
            c[2 * l + 1]       = (int) q4f_signed4(mq::grids.threeRows512[i1g], sgn >> 4);
#endif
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
        int * const           q_lds = q4_lds_take<int>(lds, (size_t) nb * 8u);
        float * const         d_lds = q4_lds_take<float>(lds, (size_t) nb);
        float * const         s_lds = need_s ? q4_lds_take<float>(lds, (size_t) nb) : nullptr;

        const float * const x_src = a.x + (size_t) t * (size_t) n_in;
        q4k_nc_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds, need_s, true);

        const uint8_t * const bs0 = base + (uint64_t) r0 * rb;
        const int  rho  = it.tid() >> 3;  // 0..31 rows
        const int  l8   = it.tid() & 7;   // 0..7 lanes/row (divides nb=24 evenly)
        const bool live = (rho < nrows);
        float      acc  = 0.0f;
        if (live) {
            const int             r       = r0 + rho;
            const uint8_t * const row_ptr = bs0 + (uint64_t) rho * rb;
            const bool            has_r1  = (r + 1 < n_out);
            for (int u = l8; u < nb; u += 8) {
                const float du = d_lds[u];
                if (du == 0.0f) continue;
                const int * const qu = q_lds + 8 * u;
                if constexpr (TYPE == q4::T_MXFP4) {
                    int   c[8];
                    float sc[1];
                    q4k_nc_mxfp4_decode_codes<true>(row_ptr + (uint64_t) u * 17u, c, sc, has_r1 || (u + 1 < nb));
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

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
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
        (void) lds;
        const uint8_t * row_ptr = live ? (base + (uint64_t) r * rb) : base;
        const float * const row_f = q_buf + slot_loc * (size_t) q_row_f;
        const int * const   q_row = reinterpret_cast<const int *>(row_f);
        const float * const d_row = row_f + (size_t) (8 * nb);
        const float * const s_row = need_s ? (row_f + (size_t) (9 * nb)) : nullptr;

        float acc = 0.0f;
        if (live) {
            const bool has_r1 = (r + 1 < n_out);
            for (int u = lane; u < nb; u += 32) {
                const float du = d_row[u];
                if (du == 0.0f) continue;
                const int * const qu = q_row + 8 * u;
                if constexpr (TYPE == q4::T_MXFP4) {
                    int   c[8];
                    float sc[1];
                    q4k_nc_mxfp4_decode_codes<true>(row_ptr + (uint64_t) u * 17u, c, sc, has_r1 || (u + 1 < nb));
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
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
void q4g_nc_gdp_wy(q4g_stream_t s, const q4a_nc & a, float * wy_buf, uint64_t wy_floats);
void q4g_nc_dsa_attn_pf(q4g_stream_t s, const q4a_nc & a);
#endif
void q4g_w8_check();
