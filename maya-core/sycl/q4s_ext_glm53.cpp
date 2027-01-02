// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_glm53.cpp - SYCL launchers for GLM-5.3-Flash (glm53_ext, all 23 ops),
// bridging gpu/q4k_glm53.h with an FP32-only Kahan MoE router (no fp64 aspect).

using q4g_stream_t = void *;
#include "../gpu/q4k_glm53.h"
#include "q4s_ext.h"
#include "q4s_xmx.h"

#include <string>

#include "q4s_dec_helpers.h"
template <int NT> class q4s_k_glm53_hc_init;
template <int NT> class q4s_k_glm53_hc_joint_rms;
template <int NT> class q4s_k_glm53_hc_pre_mix;
template <int NT> class q4s_k_glm53_hc_post;
template <int NT> class q4s_k_glm53_hc_post_joint_rms;
template <int NT> class q4s_k_glm53_hc_mean;
template <int NT> class q4s_k_glm53_rms_norm;
template <int NT> class q4s_k_glm53_layer_norm;
template <int NT> class q4s_k_glm53_kda_conv_silu;
template <int NT> class q4s_k_glm53_kda_conv3_l2;
template <int NT> class q4s_k_glm53_kda_conv3_l2_pf;
template <int NT> class q4s_k_glm53_kda_conv3_ring_tail;
template <int NT> class q4s_k_glm53_kda_l2_heads;
template <int NT> class q4s_k_glm53_kda_gate;
template <int NT> class q4s_k_glm53_kda_recurrence;
template <int NT, int DK_T, int BV, int BC> class q4s_k_glm53_kda_recurrence_wy_chunk;
template <int NT> class q4s_k_glm53_kda_out_gate;
template <int NT> class q4s_k_glm53_dsa_cache_append;
template <int NT> class q4s_k_glm53_dsa_lat_quant;
template <int NT> class q4s_k_glm53_dsa_ik_quant;
template <int NT> class q4s_k_glm53_dsa_pool;
template <int NT> class q4s_k_glm53_dsa_pool_i8;
template <int NT> class q4s_k_glm53_idx_dequant;
template <int NT> class q4s_k_glm53_dsa_score;
template <int NT> class q4s_k_glm53_dsa_score_fast;
template <int NT> class q4s_k_glm53_dsa_select;
template <int NT> class q4s_k_glm53_dsa_select_fast;
template <int NT> class q4s_k_glm53_mla_attn;
template <int NT> class q4s_k_glm53_mla_attn_fast;
template <int NT> class q4s_k_glm53_swiglu_clamp;
template <int NT> class q4s_k_glm53_swiglu_clamp_masked;
template <int NT> class q4s_k_glm53_moe_route;
template <int NT> class q4s_k_glm53_moe_accum_add;
template <int NT, uint32_t TYPE> class q4s_k_glm53_moe_gu_clamp;
template <int NT, uint32_t TYPE> class q4s_k_glm53_moe_gu_clamp_noslm;
template <int NT, uint32_t TYPE> class q4s_k_glm53_moe_proj;
template <int NT, uint32_t TYPE> class q4s_k_glm53_moe_proj_noslm;
template <int NT, uint32_t TYPE> class q4s_k_glm53_head_mm;
template <int NT, uint32_t TYPE> class q4s_k_glm53_head_mm_noslm;
template <int NT> class q4s_k_glm53_swiglu_fused;
#if Q4_SYCL_SG == 16
template <uint32_t TYPE, int TC> class q4s_k_glm53_head_mm_sg16;
#endif

namespace {

inline size_t glm53_ceil(size_t n, size_t d) {
    return (n + d - 1u) / d;
}

template <int NT> void launch_glm53_swiglu_clamp(sycl::queue & q, const q4a_glm53 & a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    if (total == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_glm53_swiglu_clamp<NT>>(
            q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_swiglu_clamp_body<NT>(q4_item(ndi), a); });
    });
}

inline size_t glm53_align16(size_t n) {
    return (n + 15u) & ~(size_t) 15u;
}

// Fast 8-SG coalesced split-KV online-softmax MLA attention for SYCL decode/verify (KVR == 512, NT == 128).
// Keeps Q and output accumulators in registers (zero barriers in cell loop, 1 KiB SLM merge).
template <int NT>
inline void q4s_glm53_mla_attn_fast_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
    static_assert(NT == 128, "q4s_glm53_mla_attn_fast_body: NT is 128");
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.KVR != 512 || a.n_sel <= 0) return;

    const int32_t * const  row       = a.sel_idx + (size_t) t * (size_t) a.n_sel;
    const float * const    qa        = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
    const float            scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.DK));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4glm_lat_q8_row_bytes(512) : 0u;
    const int              tid       = it.tid();
    const int              g         = tid >> 4;  // 0..7 (8 groups of 16 lanes)
    const int              l16       = tid & 15;

    float qr[32];
    float ar[32];
    Q4_UNROLL
    for (int c = 0; c < 8; ++c) {
        const size_t off = (size_t) (c * 64 + l16 * 4);
        qr[c * 4 + 0]    = qa[off + 0];
        qr[c * 4 + 1]    = qa[off + 1];
        qr[c * 4 + 2]    = qa[off + 2];
        qr[c * 4 + 3]    = qa[off + 3];
        ar[c * 4 + 0]    = 0.0f;
        ar[c * 4 + 1]    = 0.0f;
        ar[c * 4 + 2]    = 0.0f;
        ar[c * 4 + 3]    = 0.0f;
    }

    float           mw     = q4_neg_inf();
    float           lw     = 0.0f;
    constexpr float kLog2E = 1.44269504088896340736f;

    for (int32_t s = g; s < a.n_sel; s += 8) {
        const int32_t cell = row[s];
        if (cell < 0 || cell >= a.kv_cap) continue;
        float kv[32];
        float part = 0.0f;
        if (a.kv_fmt == 3) {
            const uint8_t * const lat8 = kv8_base + (size_t) cell * q8_stride;
            Q4_UNROLL
            for (int c = 0; c < 8; ++c) {
                const int32_t off = c * 64 + l16 * 4;
                float         k0, k1, k2, k3;
                q4glm_ld4_q8_f32(lat8, 512, off, k0, k1, k2, k3);
                kv[c * 4 + 0] = k0;
                kv[c * 4 + 1] = k1;
                kv[c * 4 + 2] = k2;
                kv[c * 4 + 3] = k3;
                part          = q4_fma(qr[c * 4 + 0], k0,
                                       q4_fma(qr[c * 4 + 1], k1,
                                              q4_fma(qr[c * 4 + 2], k2, q4_fma(qr[c * 4 + 3], k3, part))));
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const lat16 = kv16_base + (size_t) cell * 512u;
            Q4_UNROLL
            for (int c = 0; c < 8; ++c) {
                const size_t off = (size_t) (c * 64 + l16 * 4);
                const float  k0  = q4_f16_to_f32(lat16[off + 0]);
                const float  k1  = q4_f16_to_f32(lat16[off + 1]);
                const float  k2  = q4_f16_to_f32(lat16[off + 2]);
                const float  k3  = q4_f16_to_f32(lat16[off + 3]);
                kv[c * 4 + 0]    = k0;
                kv[c * 4 + 1]    = k1;
                kv[c * 4 + 2]    = k2;
                kv[c * 4 + 3]    = k3;
                part             = q4_fma(qr[c * 4 + 0], k0,
                                          q4_fma(qr[c * 4 + 1], k1,
                                                 q4_fma(qr[c * 4 + 2], k2, q4_fma(qr[c * 4 + 3], k3, part))));
            }
        } else {
            const float * const lat = a.state + (size_t) cell * 512u;
            Q4_UNROLL
            for (int c = 0; c < 8; ++c) {
                const size_t off = (size_t) (c * 64 + l16 * 4);
                const float  k0  = lat[off + 0];
                const float  k1  = lat[off + 1];
                const float  k2  = lat[off + 2];
                const float  k3  = lat[off + 3];
                kv[c * 4 + 0]    = k0;
                kv[c * 4 + 1]    = k1;
                kv[c * 4 + 2]    = k2;
                kv[c * 4 + 3]    = k3;
                part             = q4_fma(qr[c * 4 + 0], k0,
                                          q4_fma(qr[c * 4 + 1], k1,
                                                 q4_fma(qr[c * 4 + 2], k2, q4_fma(qr[c * 4 + 3], k3, part))));
            }
        }
        const float dot = q4_sum16(it, part);
        const float sc  = dot * scale;
        if (sc > mw) {
            const float alpha = (lw > 0.0f) ? sycl::exp2((mw - sc) * kLog2E) : 0.0f;
            lw                = lw * alpha + 1.0f;
            mw                = sc;
            Q4_UNROLL
            for (int i = 0; i < 32; ++i) ar[i] = q4_fma(ar[i], alpha, kv[i]);
        } else {
            const float pj = sycl::exp2((sc - mw) * kLog2E);
            lw += pj;
            Q4_UNROLL
            for (int i = 0; i < 32; ++i) ar[i] = q4_fma(pj, kv[i], ar[i]);
        }
    }

    float * const sm_m = q4_lds_take<float>(lds, 8u);
    float * const sm_l = q4_lds_take<float>(lds, 8u);
    float * const sm_o = q4_lds_take<float>(lds, 8u * 64u);
    if (l16 == 0) {
        sm_m[g] = mw;
        sm_l[g] = lw;
    }
    q4_sync(it);

    float mg = q4_neg_inf();
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        if (sm_l[k] > 0.0f && sm_m[k] > mg) mg = sm_m[k];
    }
    float lg = 0.0f;
    float ws[8];
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        if (sm_l[k] > 0.0f) {
            const float sc = q4x_expf(sm_m[k] - mg);
            ws[k]          = sc;
            lg += sm_l[k] * sc;
        } else {
            ws[k] = 0.0f;
        }
    }
    const float   inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const float   my_sc = ws[g];
    float * const dst   = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;
    for (int c = 0; c < 8; ++c) {
        sm_o[g * 64 + l16 * 4 + 0] = ar[c * 4 + 0] * my_sc;
        sm_o[g * 64 + l16 * 4 + 1] = ar[c * 4 + 1] * my_sc;
        sm_o[g * 64 + l16 * 4 + 2] = ar[c * 4 + 2] * my_sc;
        sm_o[g * 64 + l16 * 4 + 3] = ar[c * 4 + 3] * my_sc;
        q4_sync(it);
        if (tid < 64) {
            const float sum = sm_o[0 * 64 + tid] + sm_o[1 * 64 + tid] + sm_o[2 * 64 + tid] + sm_o[3 * 64 + tid] +
                              sm_o[4 * 64 + tid] + sm_o[5 * 64 + tid] + sm_o[6 * 64 + tid] + sm_o[7 * 64 + tid];
            dst[c * 64 + tid] = sum * inv_l;
        }
        if (c + 1 < 8) q4_sync(it);
    }
}

// FP32-only (Kahan-compensated) GLM-5.3 MoE router with zero fp64 aspect usage.
template <int NT>
Q4_DEV void q4s_glm53_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_glm53 a) {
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
        float wsum = 0.0f;
        float comp = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            const float y  = picked_p[k] - comp;
            const float tt = wsum + y;
            comp           = (tt - wsum) - y;
            wsum           = tt;
        }
        const float denom = (wsum > 6.103515625e-5f) ? wsum : 6.103515625e-5f;
        const float inv   = (a.norm_w != 0) ? (1.0f / denom) : 1.0f;
        for (int32_t k = 0; k < K; ++k) {
            oi[k] = picked[k];
            ow[k] = (picked_p[k] * inv) * a.routed_scale;
        }
        for (int32_t k = K; k < a.top_k; ++k) {
            oi[k] = 0;
            ow[k] = 0.0f;
        }
    }
}

inline size_t glm53_q8p2_lds(int32_t n_in) {
    if (n_in > 8192) return 0u;
    const size_t fp32_lds = glm53_align16((size_t) n_in * sizeof(float));
    const size_t nb       = (size_t) (n_in >> 5);
    const size_t q8p2_lds = glm53_align16(nb * 16u * sizeof(int)) + 2u * glm53_align16(nb * sizeof(float));
    return (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
}

template <int NT>
Q4_DEV void q4s_glm53_swiglu_fused_body(const q4_item & it, const float * gu_buf, const int32_t * sel_idx,
                                        int32_t n_expert, q4_wdesc w_g, float * out, int32_t slots, int32_t n_out,
                                        float lim) {
    const int64_t idx = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) slots * (int64_t) n_out;
    if (idx >= tot) return;
    const int64_t s = idx / n_out;
    const int32_t e = sel_idx[s];
    if (e < 0 || e >= n_expert || q4d_expert(w_g, e) == nullptr) {
        return;
    }
    const int64_t r  = idx - s * n_out;
    const float * gr = gu_buf + s * (int64_t) (2 * n_out);
    float         gv = gr[r];
    float         uv = gr[n_out + r];
    if (lim > 0.0f) {
        if (gv > lim) gv = lim;
        if (uv > lim) uv = lim;
        if (uv < -lim) uv = -lim;
    }
    out[idx] = q4x_silu(gv) * uv;
}

template <int NT>
void launch_glm53_swiglu_clamp_masked(sycl::queue & q, const float * g_buf, const float * u_buf,
                                      const int32_t * sel_idx, int32_t n_expert, const q4_wdesc & w_g,
                                      const q4_wdesc & w_u, float * out, int32_t slots, int32_t n_out, float lim) {
    const size_t tot = (size_t) slots * (size_t) n_out;
    if (tot == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_glm53_swiglu_clamp_masked<NT>>(
            q4s_range(glm53_ceil(tot, NT), 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int64_t idx = (int64_t) it.bx() * NT + it.tid();
                if (idx >= (int64_t) tot) return;
                const int64_t s = idx / n_out;
                const int32_t e = sel_idx[s];
                if (e < 0 || e >= n_expert || q4d_expert(w_g, e) == nullptr || q4d_expert(w_u, e) == nullptr) {
                    return;
                }
                float gv = g_buf[idx];
                float uv = u_buf[idx];
                if (lim > 0.0f) {
                    if (gv > lim) gv = lim;
                    if (uv > lim) uv = lim;
                    if (uv < -lim) uv = -lim;
                }
                out[idx] = q4x_silu(gv) * uv;
            });
    });
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_glm53_moe_gu_noslm_body(const q4_item & it, const q4a_glm53 a) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e     = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool            fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg    = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu    = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const uint64_t        rb_g  = a.w_g.row_bytes;
    const uint64_t        rb_u  = fused ? a.w_g.row_bytes : a.w_u.row_bytes;
    const float           sc_g  = a.w_g.scale;
    const float           sc_u  = fused ? a.w_g.scale : a.w_u.scale;
    const float *         x_src = a.x + (size_t) t * (size_t) n_in;
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const rg    = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru    = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;
    float                 gv    = q4_sum16(it, q4k_glm53_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src)) * sc_g;
    float                 uv    = q4_sum16(it, q4k_glm53_row_dot16<TYPE>(lane, ru, on ? n_in : 0, x_src)) * sc_u;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            if (gv > a.clamp_limit) gv = a.clamp_limit;
            if (uv > a.clamp_limit) uv = a.clamp_limit;
            if (uv < -a.clamp_limit) uv = -a.clamp_limit;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_glm53_moe_proj_noslm_body(const q4_item & it, const q4a_glm53 a) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e  = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    if (bg == nullptr) return;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const float *         x_src = a.x + (size_t) t * (size_t) n_in;
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const rg    = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const float           v     = q4_sum16(it, q4k_glm53_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src)) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_glm53_head_mm_noslm_body(const q4_item & it, const q4a_glm53 a) {
    const int h = it.by();
    const int t = it.bz();
    if (h >= a.H || t >= a.T) return;
    const uint8_t * const base  = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const float *         x_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const row   = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;
    const float           v     = q4_sum16(it, q4k_glm53_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src)) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

template <int NT, uint32_t TYPE> void launch_glm53_moe_gu(sycl::queue & q, const q4a_glm53 & a, int32_t n_out) {
    const size_t lds = glm53_q8p2_lds(a.w_g.n_in);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_glm53_moe_gu_clamp_noslm<NT, TYPE>>(
                q4s_range(glm53_ceil((size_t) n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_glm53_moe_gu_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_glm53_moe_gu_clamp<NT, TYPE>>(
            q4s_range(glm53_ceil((size_t) n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_glm53_moe_gu_clamp_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_glm53_moe_proj(sycl::queue & q, const q4a_glm53 & a) {
    const size_t lds = glm53_q8p2_lds(a.w_g.n_in);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_glm53_moe_proj_noslm<NT, TYPE>>(
                q4s_range(glm53_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_glm53_moe_proj_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_glm53_moe_proj<NT, TYPE>>(
            q4s_range(glm53_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_glm53_moe_proj_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_glm53_head_mm(sycl::queue & q, const q4a_glm53 & a) {
    const size_t lds = glm53_q8p2_lds(a.w_g.n_in);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_glm53_head_mm_noslm<NT, TYPE>>(
                q4s_range(glm53_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.H, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_glm53_head_mm_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_glm53_head_mm<NT, TYPE>>(
            q4s_range(glm53_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.H, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_glm53_head_mm_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

#if Q4_SYCL_SG == 16
template <uint32_t TYPE, int TC>
inline void q4s_glm53_head_mm_sg16_body(const q4_item & it, const q4a_glm53 a, int32_t t0) {
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int h   = it.by();
    if (h >= a.H) return;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    if constexpr (TYPE == q4::T_Q8_0 && TC == 1) {
        const int r0 = (it.bx() * 8 + sgi) * 2;
        if (r0 >= a.w_g.n_out) return;
        const bool      has1 = (r0 + 1 < a.w_g.n_out);
        const uint8_t * row0 = base + (uint64_t) r0 * a.w_g.row_bytes;
        const uint8_t * row1 = has1 ? (row0 + a.w_g.row_bytes) : row0;
        const float *   x    = a.x + ((size_t) t0 * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
        const bool      xa16 = ((uintptr_t) x & 15u) == 0u;
        float           acc0 = 0.0f, acc1 = 0.0f;
        q4s_dec::q8_0_2row_dot_sg16(sg, l16, row0, row1, a.w_g.n_in, xa16, x, acc0, acc1);
        const float v0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>()) * a.w_g.scale;
        const float v1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) * a.w_g.scale;
        if (l16 == 0) {
            const size_t ob = ((size_t) t0 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h;
            a.out[ob + (size_t) r0] = v0;
            if (has1) a.out[ob + (size_t) (r0 + 1)] = v1;
        }
        return;
    }
    const int r = it.bx() * 8 + sgi;
    if (r >= a.w_g.n_out) return;
    const int       t_rem = a.T - t0;
    const uint8_t * row   = base + (uint64_t) r * a.w_g.row_bytes;
    float                 acc[TC];
    Q4_UNROLL
    for (int tt = 0; tt < TC; ++tt) {
        acc[tt] = 0.0f;
    }
    if constexpr (TYPE == q4::T_Q8_0) {
        const bool xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx_h & 3) == 0);
        q4s_dec::q8_0_row_dot_sg16<TC>(
            sg, l16, row, a.w_g.n_in, xa16,
            [&](int tt) {
                const int ct = (tt < t_rem) ? (t0 + tt) : t0;
                return a.x + ((size_t) ct * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
            },
            acc);
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const int nb     = a.w_g.n_in >> 8;
        const int hh     = l16 >> 3;
        const int qq     = (l16 >> 1) & 3;
        const int l_base = (l16 & 1) * 16;
        const int ql_off = 64 * hh + ((qq & 1) << 5) + l_base;
        const int qh_off = 128 + 32 * hh + l_base;
        const int lo_sh  = (qq >> 1) << 2;
        const int hi_sh  = 2 * qq;
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t * b     = row + (uint64_t) bi * 210u;
            const uint32_t  d_u16 = (l16 == 0) ? q4d_le16(b + 208) : 0u;
            const float     d     = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, d_u16, 0));
            const float     ds    = d * (float) (int) (int8_t) b[192 + l16];
            const uint8_t * qlp   = b + ql_off;
            const uint8_t * qhp   = b + qh_off;
            float           wv[16];
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql4 = q4d_le32(qlp + 4 * k);
                const uint32_t qh4 = q4d_le32(qhp + 4 * k);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const uint32_t lo = (ql4 >> (8 * j + lo_sh)) & 15u;
                    const uint32_t hi = (qh4 >> (8 * j + hi_sh)) & 3u;
                    wv[4 * k + j]     = (float) ((int) (lo | (hi << 4)) - 32);
                }
            }
            const int xo = bi * 256 + l16 * 16;
            Q4_UNROLL
            for (int tt = 0; tt < TC; ++tt) {
                const int     ct = (tt < t_rem) ? (t0 + tt) : t0;
                const float * xp = a.x + ((size_t) ct * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h + xo;
                float         s  = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 16; ++k) {
                    s = q4_fma(wv[k], xp[k], s);
                }
                acc[tt] = q4_fma(ds, s, acc[tt]);
            }
        }
    }
    Q4_UNROLL
    for (int tt = 0; tt < TC; ++tt) {
        const float sum = sycl::reduce_over_group(sg, acc[tt], sycl::plus<float>()) * a.w_g.scale;
        if (l16 == 0 && tt < t_rem) {
            a.out[((size_t) (t0 + tt) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = sum;
        }
    }
}

template <uint32_t TYPE, int TC> void launch_glm53_head_mm_sg16_tc(sycl::queue & q, const q4a_glm53 & a, int32_t t0) {
    const size_t gx = (TYPE == q4::T_Q8_0 && TC == 1) ? (size_t) ((a.w_g.n_out + 15) / 16)
                                                      : (size_t) ((a.w_g.n_out + 7) / 8);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_glm53_head_mm_sg16<TYPE, TC>>(
            q4s_range(gx, (size_t) a.H, 1u, 128u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                q4s_glm53_head_mm_sg16_body<TYPE, TC>(q4_item(ndi), a, t0);
            });
    });
}

template <uint32_t TYPE> void launch_glm53_head_mm_sg16(sycl::queue & q, const q4a_glm53 & a) {
    const int32_t step = (TYPE == q4::T_Q8_0) ? 4 : 8;
    for (int32_t t0 = 0; t0 < a.T; t0 += step) {
        const int32_t rem = a.T - t0;
        if (rem <= 1) {
            launch_glm53_head_mm_sg16_tc<TYPE, 1>(q, a, t0);
        } else if (rem <= 2) {
            launch_glm53_head_mm_sg16_tc<TYPE, 2>(q, a, t0);
        } else if (rem <= 4 || step == 4) {
            launch_glm53_head_mm_sg16_tc<TYPE, 4>(q, a, t0);
        } else {
            launch_glm53_head_mm_sg16_tc<TYPE, 8>(q, a, t0);
        }
    }
}
#endif

}  // namespace

void q4s_glm53_ext(sycl::queue & q, const q4a_glm53 & a, const q4s_ext_ctx * ctx) {
    switch (a.op) {
        case q4_glm53_hc_init: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_init HC out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
            if (total == 0u) return;
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_hc_init<NT>>(q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_glm53_hc_init_body<NT>(q4_item(ndi), a);
                                                        });
            });
            break;
        }
        case q4_glm53_hc_joint_rms: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_joint_rms HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT  = q4k_glm53_nt;
            const size_t  lds = glm53_align16((size_t) Q4_RED_FLOATS(NT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_hc_joint_rms<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_glm53_hc_joint_rms_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_hc_pre_mix: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_pre_mix HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT  = q4k_glm53_nt;
            const size_t  lds = glm53_align16((size_t) a.HC * sizeof(float)) +
                                ((a.x3 != nullptr) ? glm53_align16((size_t) Q4_RED_FLOATS(NT) * sizeof(float)) : 0u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_hc_pre_mix<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_glm53_hc_pre_mix_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_hc_post: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_post HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_glm53_nt;
            if (a.out2 != nullptr) {
                const size_t lds = glm53_align16((size_t) Q4_RED_FLOATS(NT) * sizeof(float));
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(lds), h);
                    h.parallel_for<q4s_k_glm53_hc_post_joint_rms<NT>>(
                        q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4k_glm53_hc_post_joint_rms_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            } else {
                q.submit([&](sycl::handler & h) {
                    h.parallel_for<q4s_k_glm53_hc_post<NT>>(
                        q4s_range(glm53_ceil((size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_hc_post_body<NT>(q4_item(ndi), a); });
                });
            }
            break;
        }
        case q4_glm53_hc_mean: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_mean HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_hc_mean<NT>>(
                    q4s_range(glm53_ceil((size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_hc_mean_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_rms_norm: {
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT  = q4k_glm53_nt;
            const size_t  lds = glm53_align16((size_t) Q4_RED_FLOATS(NT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_rms_norm<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_glm53_rms_norm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_layer_norm: {
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT  = q4k_glm53_nt;
            const size_t  lds = glm53_align16((size_t) Q4_RED_FLOATS(NT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_layer_norm<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_glm53_layer_norm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_kda_conv_silu: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("glm53_ext: kda_conv_silu CK out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_kda_conv_silu<NT>>(
                    q4s_range(glm53_ceil((size_t) a.E, NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_kda_conv_silu_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_kda_conv3_l2: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("glm53_ext: kda_conv3_l2 CK out of range 1..8");
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0 || a.DK > q4k_glm53_head_nt) return;
            constexpr int HNT   = q4k_glm53_head_nt;
            const size_t  lds   = glm53_align16((size_t) Q4_RED_FLOATS(HNT) * sizeof(float));
            const bool    pf_ok = (a.T > 16 && a.x != nullptr && a.x2 != nullptr && a.x4 != nullptr &&
                                   a.x != a.out && a.x2 != a.out2 && a.x4 != a.scores);
            if (pf_ok) {
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(lds), h);
                    h.parallel_for<q4s_k_glm53_kda_conv3_l2_pf<HNT>>(
                        q4s_range((size_t) a.H, glm53_ceil((size_t) a.T, 16u), 1u, (size_t) HNT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                            q4k_glm53_kda_conv3_l2_pf_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                if (a.CK > 1 && a.state != nullptr && a.state2 != nullptr && a.state3 != nullptr) {
                    constexpr int NT = q4k_glm53_nt;
                    const size_t  di = (size_t) a.H * (size_t) a.DK;
                    q.submit([&](sycl::handler & h) {
                        h.parallel_for<q4s_k_glm53_kda_conv3_ring_tail<NT>>(
                            q4s_range(glm53_ceil(di, NT), 1u, 1u, (size_t) NT),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4k_glm53_kda_conv3_ring_tail_body<NT>(q4_item(ndi), a);
                            });
                    });
                }
            } else {
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(lds), h);
                    h.parallel_for<q4s_k_glm53_kda_conv3_l2<HNT>>(
                        q4s_range((size_t) a.H, 1u, 1u, (size_t) HNT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                            q4k_glm53_kda_conv3_l2_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            }
            break;
        }
        case q4_glm53_kda_l2_heads: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            constexpr int HNT = q4k_glm53_head_nt;
            const size_t  lds = glm53_align16((size_t) Q4_RED_FLOATS(HNT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_kda_l2_heads<HNT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) HNT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                        q4k_glm53_kda_l2_heads_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_kda_gate: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            const size_t  total = (size_t) a.T * (size_t) a.H * (size_t) a.DK;
            constexpr int NT    = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_kda_gate<NT>>(q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                             q4k_glm53_kda_gate_body<NT>(q4_item(ndi), a);
                                                         });
            });
            break;
        }
        case q4_glm53_kda_recurrence: {
            if (a.T <= 0 || a.H <= 0) return;
            if (a.DK <= 0 || a.DK > 1024) throw q4::error("glm53_ext: kda_recurrence DK out of range 1..1024");
            if (a.DK == 128 || a.DK == 64) {
                constexpr int NT       = q4k_glm53_kda_wy_nt;
                constexpr int BV       = q4k_glm53_kda_wy_bv;
                constexpr int BC       = q4k_glm53_kda_wy_bc;
                const size_t  split_v  = (size_t) (a.DK / BV);
                const size_t  lds_tile = glm53_align16((size_t) a.DK * (size_t) (BV + 1) * sizeof(float));
                const size_t  lds_chk  = 3u * glm53_align16((size_t) BC * (size_t) a.DK * sizeof(float)) +
                                         glm53_align16((size_t) BC * (size_t) BV * sizeof(float)) +
                                         glm53_align16((size_t) BC * sizeof(float));
                const size_t  lds_wy   = (lds_tile > lds_chk) ? lds_tile : lds_chk;
                if (q4s_slm_fits(q, lds_wy)) {
                    q.submit([&](sycl::handler & h) {
                        q4s_lds_acc sm(q4s_lds_size(lds_wy), h);
                        if (a.DK == 128) {
                            h.parallel_for<q4s_k_glm53_kda_recurrence_wy_chunk<NT, 128, BV, BC>>(
                                q4s_range((size_t) a.H, split_v, 1u, (size_t) NT),
                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                    q4k_glm53_kda_recurrence_wy_chunk_body<NT, 128, BV, BC>(q4_item(ndi),
                                                                                            q4s_lds_ptr(sm), a);
                                });
                        } else {
                            h.parallel_for<q4s_k_glm53_kda_recurrence_wy_chunk<NT, 64, BV, BC>>(
                                q4s_range((size_t) a.H, split_v, 1u, (size_t) NT),
                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                    q4k_glm53_kda_recurrence_wy_chunk_body<NT, 64, BV, BC>(q4_item(ndi),
                                                                                           q4s_lds_ptr(sm), a);
                                });
                        }
                    });
                    break;
                }
            }
            constexpr int HNT = q4k_glm53_head_nt;
            const size_t  lds = 3u * glm53_align16((size_t) a.DK * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_kda_recurrence<HNT>>(
                    q4s_range((size_t) a.H, 1u, 1u, (size_t) HNT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                        q4k_glm53_kda_recurrence_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_kda_out_gate: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            constexpr int HNT = q4k_glm53_head_nt;
            const size_t  lds = glm53_align16((size_t) Q4_RED_FLOATS(HNT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_kda_out_gate<HNT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) HNT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                        q4k_glm53_kda_out_gate_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_dsa_cache_append: {
            const size_t lat_n = (a.KVR > 0) ? ((size_t) a.T * (size_t) a.KVR) : 0u;
            const size_t idx_n = (a.ID > 0) ? ((size_t) a.T * (size_t) a.ID) : 0u;
            const size_t total = (lat_n > idx_n) ? lat_n : idx_n;
            if (total == 0u) return;
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_dsa_cache_append<NT>>(
                    q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_dsa_cache_append_body<NT>(q4_item(ndi), a); });
            });
            if (a.kv_fmt == 3 && a.T > 0 && a.KVR > 0 && a.x != nullptr && a.state != nullptr) {
                q.submit([&](sycl::handler & h) {
                    h.parallel_for<q4s_k_glm53_dsa_lat_quant<NT>>(
                        q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4k_glm53_dsa_lat_quant_body<NT>(q4_item(ndi), a);
                        });
                });
            }
            if (a.idx_fmt == 1 && a.T > 0 && a.ID > 0 && a.x2 != nullptr && a.state2 != nullptr) {
                const size_t qlds = glm53_align16((size_t) Q4_RED_FLOATS(64) * sizeof(float));
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(qlds), h);
                    h.parallel_for<q4s_k_glm53_dsa_ik_quant<64>>(
                        q4s_range((size_t) a.T, 1u, 1u, 64u),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                            q4k_glm53_dsa_ik_quant_body<64>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            }
            break;
        }
        case q4_glm53_dsa_pool: {
            if (a.ID <= 0) return;
            if (a.KPOOL < 1 || a.KPOOL > 16) throw q4::error("glm53_ext: dsa_pool KPOOL out of range 1..16");
            const int32_t tc        = (a.T > 1) ? a.T : 1;
            const size_t  max_pools = (size_t) ((tc + a.KPOOL - 1) / a.KPOOL);
            if (a.idx_fmt == 1) {
                const size_t plds = glm53_align16((size_t) a.ID * sizeof(float)) +
                                    glm53_align16((size_t) Q4_RED_FLOATS(64) * sizeof(float));
                if (plds > (size_t) Q4_LDS_MAX || !q4s_slm_fits(q, plds)) {
                    throw q4::error("glm53_ext: dsa_pool_i8 exceeds dynamic SLM cap");
                }
                const size_t n_blocks = (a.d_pos != nullptr) ? max_pools : (size_t) a.n_pools;
                if (n_blocks == 0u) return;
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(plds), h);
                    h.parallel_for<q4s_k_glm53_dsa_pool_i8<64>>(
                        q4s_range(n_blocks, 1u, 1u, 64u),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                            q4k_glm53_dsa_pool_i8_body<64>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                break;
            }
            if (a.d_pos == nullptr && a.n_pools <= 0) return;
            constexpr int NT = q4k_glm53_nt;
            const size_t  gx = (a.d_pos != nullptr)
                                   ? glm53_ceil((size_t) a.ID, NT)
                                   : glm53_ceil((size_t) a.n_pools * (size_t) a.ID, NT);
            const size_t  gy = (a.d_pos != nullptr) ? max_pools : 1u;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_dsa_pool<NT>>(
                    q4s_range(gx, gy, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_dsa_pool_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_idx_dequant: {
            if (a.T <= 0 || a.ID <= 0 || !a.x || !a.out) return;
            constexpr int NT    = q4k_glm53_nt;
            const size_t  total = (size_t) a.T * (size_t) a.ID;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_idx_dequant<NT>>(
                    q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_idx_dequant_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_dsa_score: {
            if (a.T <= 0 || a.n_pools <= 0) return;
            if (a.IH <= 0 || a.ID <= 0) throw q4::error("glm53_ext: dsa_score invalid IH/ID");
            if (a.T >= 1 && a.T <= 8 && a.ID <= 256 && a.IH <= 64) {
                const size_t lds = glm53_align16((size_t) a.ID * sizeof(float)) + glm53_align16(64u * sizeof(float));
                if (q4s_slm_fits(q, lds)) {
                    q.submit([&](sycl::handler & h) {
                        q4s_lds_acc sm(q4s_lds_size(lds), h);
                        h.parallel_for<q4s_k_glm53_dsa_score_fast<64>>(
                            q4s_range((size_t) a.n_pools, (size_t) a.T, 1u, 64u),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                                q4k_glm53_dsa_score_fast_body<64>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    });
                    break;
                }
            }
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_dsa_score<NT>>(
                    q4s_range(glm53_ceil((size_t) a.n_pools, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_dsa_score_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_dsa_select: {
            if (a.T <= 0) return;
            if (a.KPOOL <= 0 || a.n_sel <= 0) throw q4::error("glm53_ext: dsa_select invalid KPOOL/n_sel");
            constexpr int NT = q4k_glm53_nt;
            if (a.top_pools > 0 && a.top_pools <= 512 && q4s_slm_fits(q, q4a_glm53_dsa_select_fast_lds())) {
                const size_t lds = q4a_glm53_dsa_select_fast_lds();
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(lds), h);
                    h.parallel_for<q4s_k_glm53_dsa_select_fast<NT>>(
                        q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4k_glm53_dsa_select_fast_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                break;
            }
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_dsa_select<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_dsa_select_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_mla_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVR <= 0) return;
            if (a.n_sel <= 0 || a.n_sel > 8192) throw q4::error("glm53_ext: mla_attn n_sel out of range 1..8192");
            if (ctx != nullptr && ctx->prompt_fast && a.mode == 1 && a.T >= 16 &&
                q4s_xmx_glm53_mla_attn_supported(q, a)) {
                q4s_xmx_glm53_mla_attn(q, a);
                break;
            }
            constexpr int HNT = q4k_glm53_head_nt;
            if (a.mode == 1 && a.KVR == 512 && (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3)) {
                const size_t flds = glm53_align16(8u * sizeof(float)) + glm53_align16(8u * sizeof(float)) +
                                    glm53_align16(8u * 64u * sizeof(float));
                if (q4s_slm_fits(q, flds)) {
                    q.submit([&](sycl::handler & h) {
                        q4s_lds_acc sm(q4s_lds_size(flds), h);
                        h.parallel_for<q4s_k_glm53_mla_attn_fast<HNT>>(
                            q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) HNT),
                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                                q4s_glm53_mla_attn_fast_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    });
                    break;
                }
            }
            const size_t lds = (a.KVR == 512 && a.n_sel <= 2560)
                                   ? (glm53_align16((size_t) Q4_RED_FLOATS(HNT) * sizeof(float)) +
                                      glm53_align16(512u * sizeof(float)) +
                                      glm53_align16((size_t) a.n_sel * sizeof(int32_t)) +
                                      glm53_align16((size_t) a.n_sel * sizeof(float)) +
                                      glm53_align16(4u * sizeof(int32_t)))
                                   : glm53_align16((size_t) a.n_sel * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_mla_attn<HNT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) HNT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(HNT) {
                        q4k_glm53_mla_attn_body<HNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_swiglu_clamp: {
            launch_glm53_swiglu_clamp<q4k_glm53_nt>(q, a);
            break;
        }
        case q4_glm53_moe_route: {
            if (a.T <= 0 || a.n_expert <= 0) return;
            const int32_t K = (a.top_k < a.n_expert) ? a.top_k : a.n_expert;
            if (K <= 0 || K > 256) throw q4::error("glm53_ext: moe_route top_k out of range 1..256");
            constexpr int NT  = q4k_glm53_nt;
            const size_t  lds = 2u * glm53_align16((size_t) NT * sizeof(float)) +
                                glm53_align16((size_t) NT * sizeof(int32_t)) +
                                glm53_align16((size_t) K * sizeof(int32_t)) + glm53_align16((size_t) K * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_glm53_moe_route<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_glm53_moe_route_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_glm53_moe_accum_add: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            constexpr int NT = q4k_glm53_nt;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_glm53_moe_accum_add<NT>>(
                    q4s_range(glm53_ceil(total, NT), 1u, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_glm53_moe_accum_add_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_glm53_moe_gu_clamp: {
            const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                (!fused && (a.w_g.type != a.w_u.type || a.w_u.n_in != a.w_g.n_in || a.w_u.n_out != a.w_g.n_out)) ||
                (fused && (a.w_g.n_out & 1) != 0) || !a.x || !a.sel_idx || !a.out) {
                throw q4::error("glm53_ext: moe_gu_clamp invalid args");
            }
            const int32_t n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
            size_t slots_sz = 0u, out_bytes = 0u, gu_bytes = 0u, x_bytes = 0u, sel_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) n_out, (size_t) n_out, sizeof(float), out_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          gu_bytes) ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in, sizeof(float),
                                          x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes)) {
                throw q4::error("glm53_ext: moe_gu_clamp extent overflow");
            }
            const bool x_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) n_out, (size_t) n_out, sizeof(float),
                                                     a.x, (size_t) a.T, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in,
                                                     sizeof(float));
            const bool sel_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_idx, sel_bytes);
            const bool out_ovl = x_ovl || sel_ovl;
            if (ctx != nullptr && ctx->prompt_fast && a.mode != 0 && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                const size_t xmx_g = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_u =
                    fused ? 0u : q4s_xmx_moe_grouped_bytes(a.w_u, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_b = std::max(xmx_g, xmx_u);
                if (xmx_b > 0u) {
                    constexpr int NT = q4k_glm53_nt;
                    if (fused) {
                        size_t gu_b = 0u, sel_b = 0u, hdr_b = 0u, need_b = 0u;
                        if (q4s_checked_align256(gu_bytes, gu_b) &&
                            (!sel_ovl || q4s_checked_align256(sel_bytes, sel_b)) &&
                            q4s_checked_add_size(gu_b, sel_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                            void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                            const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                                    ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                                    : 0u;
                            const uint64_t gen =
                                (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                            if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.sel_idx, sel_bytes)) {
                                uint8_t *        bp     = static_cast<uint8_t *>(buf);
                                float *          gu_buf = reinterpret_cast<float *>(bp);
                                q4s_xmx_moe_prep prep{};
                                if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                             a.w_g.n_in, false, gu_buf, a.w_g.n_out, bp + hdr_b,
                                                             have - hdr_b, ctx->l2_bytes, false, false, &prep, gen,
                                                             ctx->recording)) {
                                    const int32_t   sl32 = (int32_t) slots_sz;
                                    const float     lim  = a.clamp_limit;
                                    const int32_t * si   = a.sel_idx;
                                    if (sel_ovl) {
                                        int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + gu_b);
                                        q.memcpy(sel_stage, a.sel_idx, sel_bytes);
                                        si = sel_stage;
                                    }
                                    const int32_t  ne  = a.n_expert;
                                    const q4_wdesc wg  = a.w_g;
                                    float *        yo  = a.out;
                                    const size_t   tot = slots_sz * (size_t) n_out;
                                    q.submit([&](sycl::handler & h) {
                                        h.parallel_for<q4s_k_glm53_swiglu_fused<NT>>(
                                            q4s_range(glm53_ceil(tot, NT), 1u, 1u, (size_t) NT),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                q4s_glm53_swiglu_fused_body<NT>(q4_item(ndi), gu_buf, si, ne, wg, yo,
                                                                                sl32, n_out, lim);
                                            });
                                    });
                                    break;
                                }
                            }
                        }
                    } else {
                        size_t one_b = 0u, out_b = 0u, sel_b = 0u, hdr_b = 0u, need_b = 0u;
                        const bool inplace = !out_ovl;
                        if (q4s_checked_align256(out_bytes, one_b) &&
                            q4s_checked_mul_size(inplace ? 1u : 2u, one_b, out_b) &&
                            (!sel_ovl || q4s_checked_align256(sel_bytes, sel_b)) &&
                            q4s_checked_add_size(out_b, sel_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                            void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                            const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                                    ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                                    : 0u;
                            const uint64_t gen =
                                (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                            if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.sel_idx, sel_bytes)) {
                                uint8_t *    bp    = static_cast<uint8_t *>(buf);
                                float *      g_buf = inplace ? a.out : reinterpret_cast<float *>(bp);
                                float *      u_buf = inplace ? reinterpret_cast<float *>(bp)
                                                             : reinterpret_cast<float *>(bp + one_b);
                                void *       x_buf = bp + hdr_b;
                                const size_t x_cap = have - hdr_b;
                                if (q4s_xmx_moe_grouped_can_run(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                                a.w_g.n_in, false, g_buf, n_out, x_buf, x_cap) &&
                                    q4s_xmx_moe_grouped_can_run(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                                a.w_u.n_in, false, u_buf, n_out, x_buf, x_cap)) {
                                    q4s_xmx_moe_prep prep{};
                                    if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                                 a.w_g.n_in, false, g_buf, n_out, x_buf, x_cap,
                                                                 ctx->l2_bytes, false, false, &prep, gen,
                                                                 ctx->recording) &&
                                        q4s_xmx_moe_grouped_proj(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                                 a.w_u.n_in, false, u_buf, n_out, x_buf, x_cap,
                                                                 ctx->l2_bytes, true, true, &prep, gen,
                                                                 ctx->recording)) {
                                        const int32_t * sel_use = a.sel_idx;
                                        if (sel_ovl) {
                                            int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + out_b);
                                            q.memcpy(sel_stage, a.sel_idx, sel_bytes);
                                            sel_use = sel_stage;
                                        }
                                        launch_glm53_swiglu_clamp_masked<NT>(q, g_buf, u_buf, sel_use, a.n_expert,
                                                                             a.w_g, a.w_u, a.out, (int32_t) slots_sz,
                                                                             n_out, a.clamp_limit);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            q4a_glm53 fb        = a;
            float *   stage_out = nullptr;
            if (out_ovl) {
                void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                        ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                        : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.sel_idx, sel_bytes)) {
                    throw q4::error("glm53_ext: moe_gu_clamp overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            switch (fb.w_g.type) {
#define Q4S_GLM_GU_CASE(T) case q4::T_##T: launch_glm53_moe_gu<q4k_glm53_nt, q4::T_##T>(q, fb, n_out); break;
                Q4_WTYPES(Q4S_GLM_GU_CASE)
#undef Q4S_GLM_GU_CASE
                default:
                    throw q4::error("glm53_ext: moe_gu_clamp unsupported weight type " + std::to_string(fb.w_g.type));
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_glm53_moe_proj: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || !a.x ||
                !a.sel_idx || !a.out) {
                throw q4::error("glm53_ext: moe_proj invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, x_bytes = 0u, sel_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in, sizeof(float),
                                          x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes)) {
                throw q4::error("glm53_ext: moe_proj extent overflow");
            }
            const bool out_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out,
                                                       sizeof(float), a.x, (size_t) a.T, (size_t) a.w_g.n_in,
                                                       (size_t) a.w_g.n_in, sizeof(float)) ||
                                 q4s_ranges_overlap(a.out, out_bytes, a.sel_idx, sel_bytes);
            if (!out_ovl && ctx != nullptr && ctx->prompt_fast && a.mode != 0 && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                const size_t   xmx_b = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                void *         buf   = xmx_b > 0u ? ctx->get_scratch(ctx->opaque, ctx->dev, xmx_b) : nullptr;
                const size_t   have  = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                           ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                           : 0u;
                const uint64_t gen   = (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                q4s_xmx_moe_prep prep{};
                if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x, a.w_g.n_in, false,
                                             a.out, a.w_g.n_out, buf, have, ctx->l2_bytes, false, false, &prep, gen,
                                             ctx->recording)) {
                    break;
                }
            }
            q4a_glm53 fb        = a;
            float *   stage_out = nullptr;
            if (out_ovl) {
                void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                        ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                        : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.sel_idx, sel_bytes)) {
                    throw q4::error("glm53_ext: moe_proj overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            switch (fb.w_g.type) {
#define Q4S_GLM_PR_CASE(T) case q4::T_##T: launch_glm53_moe_proj<q4k_glm53_nt, q4::T_##T>(q, fb); break;
                Q4_WTYPES(Q4S_GLM_PR_CASE)
#undef Q4S_GLM_PR_CASE
                default:
                    throw q4::error("glm53_ext: moe_proj unsupported weight type " + std::to_string(fb.w_g.type));
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_glm53_head_mm: {
            if (a.T <= 0 || a.H <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || a.ldx_h < a.w_g.n_in ||
                a.ldy_h < a.w_g.n_out || !a.w_g.data || !a.x || !a.out) {
                throw q4::error("glm53_ext: head_mm invalid args");
            }
            if (ctx != nullptr && ctx->prompt_fast && a.mode != 0 && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_head_min_t(q)) {
                const size_t need = q4s_xmx_head_mm_tc_bytes(a.w_g, a.H, a.T);
                void *       buf  = need > 0u ? ctx->get_scratch(ctx->opaque, ctx->dev, need) : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (q4s_xmx_head_mm_tc(q, a.w_g, a.H, a.T, a.x, a.ldx_h, a.out, a.ldy_h, buf, have, ctx->l2_bytes)) {
                    break;
                }
            }
#if Q4_SYCL_SG == 16
            if (a.mode != 0 && a.w_g.type == q4::T_Q8_0 && (a.w_g.n_in % 32) == 0) {
                launch_glm53_head_mm_sg16<q4::T_Q8_0>(q, a);
                break;
            }
            if (a.mode != 0 && a.w_g.type == q4::T_Q6_K && (a.w_g.n_in % 256) == 0) {
                launch_glm53_head_mm_sg16<q4::T_Q6_K>(q, a);
                break;
            }
#endif
            switch (a.w_g.type) {
#define Q4S_GLM_HM_CASE(T) case q4::T_##T: launch_glm53_head_mm<q4k_glm53_nt, q4::T_##T>(q, a); break;
                Q4_WTYPES(Q4S_GLM_HM_CASE)
#undef Q4S_GLM_HM_CASE
                default:
                    throw q4::error("glm53_ext: head_mm unsupported weight type " + std::to_string(a.w_g.type));
            }
            break;
        }
        default:
            throw q4::error("glm53_ext: unknown op " + std::to_string(a.op));
    }
}

void q4s_glm53_ext_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_glm53_hc_init<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_hc_init<256>");
    q4s_check_kernel<q4s_k_glm53_hc_joint_rms<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_hc_joint_rms<256>");
    q4s_check_kernel<q4s_k_glm53_hc_pre_mix<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_hc_pre_mix<256>");
    q4s_check_kernel<q4s_k_glm53_hc_post<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_hc_post<256>");
    q4s_check_kernel<q4s_k_glm53_hc_post_joint_rms<q4k_glm53_nt>>(q, q4k_glm53_nt,
                                                                  "q4k_glm53_hc_post_joint_rms<256>");
    q4s_check_kernel<q4s_k_glm53_hc_mean<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_hc_mean<256>");
    q4s_check_kernel<q4s_k_glm53_rms_norm<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_rms_norm<256>");
    q4s_check_kernel<q4s_k_glm53_layer_norm<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_layer_norm<256>");
    q4s_check_kernel<q4s_k_glm53_kda_conv_silu<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_kda_conv_silu<256>");
    q4s_check_kernel<q4s_k_glm53_kda_conv3_l2<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt,
                                                                  "q4k_glm53_kda_conv3_l2<128>");
    q4s_check_kernel<q4s_k_glm53_kda_conv3_l2_pf<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt,
                                                                     "q4k_glm53_kda_conv3_l2_pf<128>");
    q4s_check_kernel<q4s_k_glm53_kda_conv3_ring_tail<q4k_glm53_nt>>(q, q4k_glm53_nt,
                                                                    "q4k_glm53_kda_conv3_ring_tail<256>");
    q4s_check_kernel<q4s_k_glm53_kda_l2_heads<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt, "q4k_glm53_kda_l2_heads<128>");
    q4s_check_kernel<q4s_k_glm53_kda_gate<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_kda_gate<256>");
    q4s_check_kernel<q4s_k_glm53_kda_recurrence<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt,
                                                                    "q4k_glm53_kda_recurrence<128>");
    q4s_check_kernel<q4s_k_glm53_kda_recurrence_wy_chunk<q4k_glm53_kda_wy_nt, 128, q4k_glm53_kda_wy_bv,
                                                         q4k_glm53_kda_wy_bc>>(
        q, q4k_glm53_kda_wy_nt, "q4k_glm53_kda_recurrence_wy_chunk<256,128,16,8>");
    q4s_check_kernel<q4s_k_glm53_kda_recurrence_wy_chunk<q4k_glm53_kda_wy_nt, 64, q4k_glm53_kda_wy_bv,
                                                         q4k_glm53_kda_wy_bc>>(
        q, q4k_glm53_kda_wy_nt, "q4k_glm53_kda_recurrence_wy_chunk<256,64,16,8>");
    q4s_check_kernel<q4s_k_glm53_kda_out_gate<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt, "q4k_glm53_kda_out_gate<128>");
    q4s_check_kernel<q4s_k_glm53_dsa_cache_append<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_cache_append<256>");
    q4s_check_kernel<q4s_k_glm53_dsa_lat_quant<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_lat_quant<256>");
    q4s_check_kernel<q4s_k_glm53_dsa_pool<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_pool<256>");
    q4s_check_kernel<q4s_k_glm53_dsa_score<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_score<256>");
    q4s_check_kernel<q4s_k_glm53_dsa_score_fast<64>>(q, 64u, "q4k_glm53_dsa_score_fast<64>");
    q4s_check_kernel<q4s_k_glm53_dsa_select<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_select<256>");
    q4s_check_kernel<q4s_k_glm53_dsa_select_fast<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_dsa_select_fast<256>");
    q4s_check_kernel<q4s_k_glm53_mla_attn<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt, "q4k_glm53_mla_attn<128>");
    q4s_check_kernel<q4s_k_glm53_mla_attn_fast<q4k_glm53_head_nt>>(q, q4k_glm53_head_nt,
                                                                   "q4s_glm53_mla_attn_fast<128>");
    q4s_check_kernel<q4s_k_glm53_swiglu_clamp<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_swiglu_clamp<256>");
    q4s_check_kernel<q4s_k_glm53_moe_route<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4s_glm53_moe_route<256>");
    q4s_check_kernel<q4s_k_glm53_moe_accum_add<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4k_glm53_moe_accum_add<256>");
    q4s_check_kernel<q4s_k_glm53_swiglu_fused<q4k_glm53_nt>>(q, q4k_glm53_nt, "q4s_glm53_swiglu_fused<256>");
#if Q4_SYCL_SG == 16
#    define Q4S_GLM_CHK_HEAD_TC(T, NAME)                                                                \
        q4s_check_kernel<q4s_k_glm53_head_mm_sg16<q4::T_##T, 1>>(q, 128u, NAME "<1>");                  \
        q4s_check_kernel<q4s_k_glm53_head_mm_sg16<q4::T_##T, 2>>(q, 128u, NAME "<2>");                  \
        q4s_check_kernel<q4s_k_glm53_head_mm_sg16<q4::T_##T, 4>>(q, 128u, NAME "<4>");                  \
        q4s_check_kernel<q4s_k_glm53_head_mm_sg16<q4::T_##T, 8>>(q, 128u, NAME "<8>");
    Q4S_GLM_CHK_HEAD_TC(Q8_0, "q4s_glm53_head_mm_sg16<Q8_0>")
    Q4S_GLM_CHK_HEAD_TC(Q6_K, "q4s_glm53_head_mm_sg16<Q6_K>")
#    undef Q4S_GLM_CHK_HEAD_TC
#endif
}

bool q4s_glm53_supports_kv_q8() {
    return true;
}
