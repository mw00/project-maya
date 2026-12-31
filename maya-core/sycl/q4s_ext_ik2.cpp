// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_ik2.cpp - SYCL launchers for Inkling-2 (ik2_ext, all 31 ops), bridging gpu/q4k_w34.h
// with FP32-only Kahan router normalization (no fp64 aspect) and SG16/SG32-safe 16-lane kernels
// for attn_projs and Q8_0 grouped MoE.

#include "../gpu/q4k_w34.h"
#include "q4s_ext.h"
#include "q4s_trig.h"
#include "q4s_xmx.h"

#include <string>

#include "q4s_dec_helpers.h"
template <int NT> class q4s_k_ik2_attn_res;
template <int NT> class q4s_k_ik2_loop_ctrl;
template <int NT> class q4s_k_ik2_shortconv;
template <int NT> class q4s_k_ik2_head_prep;
template <int NT> class q4s_k_ik2_attn;
template <int NT> class q4s_k_ik2_sigmoid_router;
template <int NT, uint32_t TYPE> class q4s_k_ik2_moe_up;
template <int NT, uint32_t TYPE> class q4s_k_ik2_moe_down;
template <int NT> class q4s_k_ik2_softcap_tanh;
template <int NT, uint32_t TYPE> class q4s_k_ik2_embed_norm;
template <int NT> class q4s_k_ik2_head_prep_fused;
template <int NT> class q4s_k_ik2_shortconv_kv;
template <int NT> class q4s_k_ik2_shortconv_add;
template <int NT> class q4s_k_ik2_loop_up_blend;
template <int NT> class q4s_k_ik2_multi_norm;
template <int NT> class q4s_k_ik2_loop_down;
template <int NT, bool FAST_Q8> class q4s_k_ik2_attn_projs;
template <int NT> class q4s_k_ik2_conv_rollback;
template <int NT> class q4s_k_ik2_dspark_mix_rms;
template <int NT> class q4s_k_ik2_dspark_norm_rope;
template <int NT> class q4s_k_ik2_dspark_init_block;
template <int NT> class q4s_k_ik2_dspark_attn;
template <int NT> class q4s_k_ik2_dspark_silu_mul;
template <int NT> class q4s_k_ik2_dspark_rnn_in;
template <int NT> class q4s_k_ik2_dspark_rnn_gates;
template <int NT> class q4s_k_ik2_dspark_quant_rows;
template <int NT> class q4s_k_ik2_dspark_markov_pick_p1;
template <int NT> class q4s_k_ik2_dspark_markov_pick_p2;
template <int NT> class q4s_k_ik2_moe_group;
template <int NT, uint32_t TYPE, bool FAST_Q8> class q4s_k_ik2_moe_up_grouped;
template <int NT, uint32_t TYPE, bool FAST_Q8> class q4s_k_ik2_moe_down_grouped;
template <int NT> class q4s_k_ik2_moe_reduce_conv;
template <int NT> class q4s_k_ik2_moe_up_act;
template <int NT> class q4s_k_ik2_moe_down_combine;

namespace {

// SYCL override for q4k_ik2_dspark_norm_rope using exact FP32 q4s_cosf/q4s_sinf (no fp64 aspect).
template <int NT>
Q4_DEV void q4s_ik2_dspark_norm_rope_body(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4s_ik2_dspark_norm_rope_body: NT multiple of 64");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) {
        return;
    }
    const int     D    = a.D;
    const int     half = D >> 1;
    const int     pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int     pos  = pos0 + t;
    const int     row  = (a.window > 0) ? (pos % a.window) : t;
    const float * src  = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    float *       dst  = a.out + ((size_t) row * (size_t) a.H + (size_t) h) * (size_t) D;
    float * const buf  = q4_lds_take<float>(lds, (size_t) D);
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float sq = 0.0f;
    for (int i = tid; i < D; i += NT) {
        const float v = src[i];
        buf[i]        = v;
        sq            = q4_fma(v, v, sq);
    }
    const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) D + a.eps);
    for (int i = tid; i < D; i += NT) {
        const float nw = (a.w != nullptr) ? a.w[i] : 1.0f;
        buf[i]         = (buf[i] * inv_rms) * nw;
    }
    q4_sync(it);

    for (int i = tid; i < half; i += NT) {
        const float ang = (float) pos * a.w2[i];
        const float cs  = q4s_cosf(ang);
        const float sn  = q4s_sinf(ang);
        const float u0  = buf[i];
        const float u1  = buf[i + half];
        dst[i]          = u0 * cs - u1 * sn;
        dst[i + half]   = u1 * cs + u0 * sn;
    }
    if (a.v != nullptr && a.v_out != nullptr) {
        const float * vsrc = a.v + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
        float *       vdst = a.v_out + ((size_t) row * (size_t) a.H + (size_t) h) * (size_t) D;
        for (int i = tid; i < D; i += NT) {
            vdst[i] = vsrc[i];
        }
    }
}

// FP32-only (Kahan-compensated) top-k sigmoid router with zero fp64 aspect usage.
template <int NT>
Q4_DEV void q4s_ik2_sigmoid_router_body(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4s_ik2_sigmoid_router_body: NT multiple of 64");
    const int t   = it.bx();
    const int tid = it.tid();
    if (t >= a.T) {
        return;
    }
    constexpr int   NG     = NT / 16;
    const int       ne     = a.n_expert;
    const int       k_used = a.k_used;
    float * const   scores = q4_lds_take<float>(lds, (size_t) ne);
    float * const   biased = q4_lds_take<float>(lds, (size_t) ne);
    float * const   redv   = q4_lds_take<float>(lds, (size_t) Q4_RED_FLOATS(NT));
    int32_t * const redi   = q4_lds_take<int32_t>(lds, (size_t) Q4_RED_FLOATS(NT));
    const float *   lrow   = a.x + (size_t) t * (size_t) ne;

    for (int e = tid; e < ne; e += NT) {
        const float s = q4x_sigmoid(lrow[e]);
        scores[e]     = s;
        biased[e]     = s + (a.y_in != nullptr ? a.y_in[e] : 0.0f);
    }
    q4_sync(it);

    int32_t * sel  = a.sel_out + (size_t) t * (size_t) k_used;
    float *   wts  = a.wts_out + (size_t) t * (size_t) k_used;
    const int g16  = q4_group16(it);
    const int l16  = q4_lane16(it);
    float     sum  = 0.0f;
    float     comp = 0.0f;

    for (int j = 0; j < k_used; ++j) {
        float   mv = q4_neg_inf();
        int32_t mi = ne;
        for (int e = tid; e < ne; e += NT) {
            const float v = biased[e];
            if (v > mv || (v == mv && e < mi)) {
                mv = v;
                mi = e;
            }
        }
        Q4_UNROLL
        for (int off = 8; off > 0; off >>= 1) {
            const float   ov = q4_shfl_xor(it, mv, off);
            const int32_t oi = q4_shfl_xor(it, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (l16 == 0) {
            redv[g16] = mv;
            redi[g16] = mi;
        }
        q4_sync(it);

        float   gv = q4_neg_inf();
        int32_t gi = ne;
        for (int g = l16; g < NG; g += 16) {
            const float   ov = redv[g];
            const int32_t oi = redi[g];
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        Q4_UNROLL
        for (int off = 8; off > 0; off >>= 1) {
            const float   ov = q4_shfl_xor(it, gv, off);
            const int32_t oi = q4_shfl_xor(it, gi, off);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (tid == 0) {
            const int   best_e = (gi < ne) ? gi : 0;
            const float sc     = scores[best_e];
            biased[best_e]     = q4_neg_inf();
            sel[j]             = best_e;
            wts[j]             = sc;
            const float y      = sc - comp;
            const float tt     = sum + y;
            comp               = (tt - sum) - y;
            sum                = tt;
        }
        q4_sync(it);
    }
    if (tid == 0) {
        const float inv = a.route_scale / (sum + 1e-20f);
        for (int j = 0; j < k_used; ++j) {
            wts[j] = wts[j] * inv;
        }
    }
}

// SG16/SG32-safe 16-lane fused up-to-6-projection GEMV (Q8_0 or BF16 per slot).
// Grid: (sum_i ceil(n_outs[i] / 16), T, 1), NT = 256.
template <int NT, bool FAST_Q8>
Q4_DEV void q4s_ik2_attn_projs_body(const q4_item & it, const q4a_ik2 a) {
    static_assert(NT == 256, "q4s_ik2_attn_projs_body: NT == 256");
    const int t = it.by();
    if (t >= a.T) {
        return;
    }
    const int n_outs[6] = {a.H, a.KVH, a.D, a.d_rel, a.n_ff, a.n_expert};
    const int bx        = it.bx();
    int       p         = 0;
    int       lbx       = bx;
    int       cum       = 0;
    for (int i = 0; i < a.nq; ++i) {
        const int si = (n_outs[i] + 15) >> 4;
        if (bx < cum + si) {
            p   = i;
            lbx = bx - cum;
            break;
        }
        cum += si;
    }
    const int  g16   = q4_group16(it);
    const int  l16   = q4_lane16(it);
    const int  r     = lbx * 16 + g16;
    const int  n_out = n_outs[p];
    const bool live  = (r < n_out);

    const uint8_t * const base  = reinterpret_cast<const uint8_t *>(a.states[p]);
    const int             E     = a.E;
    const float * const   x     = a.states[6 + p] + (size_t) t * (size_t) E;
    float * const         y     = ((p < 4) ? a.outs[p] : a.norm_outs[p - 4]) + (size_t) t * (size_t) n_out;
    const bool            is_bf = (((a.add_mode >> p) & 1) != 0);

    float acc = 0.0f;
    if (live && base != nullptr) {
        if (!is_bf) {
            const int       nb  = E >> 5;
            const uint64_t  rb  = (uint64_t) nb * 34u;
            const uint8_t * row = base + (uint64_t) r * rb;
#if Q4_SYCL_SG == 16
            if constexpr (FAST_Q8) {
                const sycl::sub_group sg    = it.ndi.get_sub_group();
                const bool            xa16  = ((uintptr_t) x & 15u) == 0u;
                float                 a1[1] = {0.0f};
                q4s_dec::q8_0_row_dot_sg16<1>(sg, l16, row, E, xa16, [&](int) { return x; }, a1);
                acc = a1[0];
            } else
#endif
            {
                for (int bi = l16; bi < nb; bi += 16) {
                    const uint8_t * b = row + (uint64_t) bi * 34u;
                    uint16_t        dh;
                    memcpy(&dh, b, 2);
                    const float   d  = q4_f16_to_f32(dh);
                    const float * xp = x + (size_t) (bi * 32);
                    float         s  = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 32; ++k) {
                        s = q4_fma((float) (int) (int8_t) b[2 + k], xp[k], s);
                    }
                    acc = q4_fma(d, s, acc);
                }
            }
        } else {
            const uint8_t * row = base + (uint64_t) r * (uint64_t) E * 2u;
            const int       e4  = E >> 2;
            for (int i = l16; i < e4; i += 16) {
                uint32_t w01, w23;
                q4w34_ld_u32x2_g(row + (size_t) i * 8u, w01, w23);
                float x0, x1, x2, x3;
                q4w34_ld4f(x + (size_t) (i << 2), x0, x1, x2, x3);
                const float b0 = q4_as_f32((w01 & 0xffffu) << 16);
                const float b1 = q4_as_f32(w01 & 0xffff0000u);
                const float b2 = q4_as_f32((w23 & 0xffffu) << 16);
                const float b3 = q4_as_f32(w23 & 0xffff0000u);
                acc = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, acc))));
            }
        }
    }
    const float sum = q4_sum16(it, acc);
    if (live && l16 == 0) {
        if (a.T == 1 && a.nq == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr) {
            const int   C  = n_out;
            const float h0 = a.hist[(size_t) 0 * (size_t) C + (size_t) r];
            const float h1 = a.hist[(size_t) 1 * (size_t) C + (size_t) r];
            const float h2 = a.hist[(size_t) 2 * (size_t) C + (size_t) r];
            float       w0, w1, w2, w3;
            q4w34_ld4f(a.w + (size_t) r * 4u, w0, w1, w2, w3);
            const float conv = q4_fma(w3, sum, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            y[r]             = (a.mode != 0 && a.y_in != nullptr) ? (a.y_in[r] + conv) : conv;
            a.hist[(size_t) 0 * (size_t) C + (size_t) r] = h1;
            a.hist[(size_t) 1 * (size_t) C + (size_t) r] = h2;
            a.hist[(size_t) 2 * (size_t) C + (size_t) r] = sum;
        } else {
            y[r] = sum;
        }
    }
}

// SG16/SG32-safe 16-lane grouped Q8_0 MoE up (grid: ceil(n_ff/16), T*k_used, NT=256).
template <int C, bool FAST_Q8>
Q4_DEV void q4s_ik2_moe_up_grp_q8(const q4_item & it, const q4a_ik2 & a, const int32_t * meta, int u, int ex) {
    if (ex < 0 || a.n_expert <= 0 || ex >= a.n_expert) {
        return;
    }
    const int64_t max_slots = (int64_t) a.T * (int64_t) a.k_used;
    int           slots[C];
    int           ts[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        slots[j] = meta[129 + u * 4 + j];
        if (slots[j] < 0 || (int64_t) slots[j] >= max_slots) {
            return;
        }
        ts[j] = slots[j] / a.k_used;
        if (ts[j] < 0 || ts[j] >= a.T) {
            return;
        }
    }
    const int  g16    = q4_group16(it);
    const int  l16    = q4_lane16(it);
    const int  row    = it.bx() * 16 + g16;
    const bool valid  = (row < a.n_ff);
    const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
    const uint8_t * g_base = merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex);
    const uint8_t * u_base = merged ? g_base : q4d_expert(a.w_u, ex);
    if (g_base == nullptr || u_base == nullptr) {
        return;
    }

    float g_acc[C], u_acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        g_acc[j] = 0.0f;
        u_acc[j] = 0.0f;
    }
    if (valid) {
        const uint64_t  rb_g  = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
        const uint64_t  rb_u  = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
        const uint8_t * g_row = g_base + (uint64_t) row * rb_g;
        const uint8_t * u_row = u_base + (uint64_t) (merged ? (row + a.n_ff) : row) * rb_u;
        const int       nb    = a.E >> 5;
#if Q4_SYCL_SG == 16
        if constexpr (FAST_Q8) {
            const sycl::sub_group sg   = it.ndi.get_sub_group();
            const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.E & 3) == 0);
            q4s_dec::q8_0_row_dot_sg16<C>(sg, l16, g_row, a.E, xa16, [&](int j) { return a.x + (size_t) ts[j] * (size_t) a.E; }, g_acc);
            q4s_dec::q8_0_row_dot_sg16<C>(sg, l16, u_row, a.E, xa16, [&](int j) { return a.x + (size_t) ts[j] * (size_t) a.E; }, u_acc);
        } else
#endif
        {
            for (int bi = l16; bi < nb; bi += 16) {
                const uint8_t * bg = g_row + (uint64_t) bi * 34u;
                const uint8_t * bu = u_row + (uint64_t) bi * 34u;
                uint16_t        dgh, duh;
                memcpy(&dgh, bg, 2);
                memcpy(&duh, bu, 2);
                const float dg = q4_f16_to_f32(dgh);
                const float du = q4_f16_to_f32(duh);
                float       gs[C], us[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    gs[j] = 0.0f;
                    us[j] = 0.0f;
                }
                const size_t x_off = (size_t) (bi * 32);
                Q4_UNROLL
                for (int k = 0; k < 32; ++k) {
                    const float gw = (float) (int) (int8_t) bg[2 + k];
                    const float uw = (float) (int) (int8_t) bu[2 + k];
                    Q4_UNROLL
                    for (int j = 0; j < C; ++j) {
                        const float xv = a.x[(size_t) ts[j] * (size_t) a.E + x_off + (size_t) k];
                        gs[j]          = q4_fma(gw, xv, gs[j]);
                        us[j]          = q4_fma(uw, xv, us[j]);
                    }
                }
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    g_acc[j] = q4_fma(dg, gs[j], g_acc[j]);
                    u_acc[j] = q4_fma(du, us[j], u_acc[j]);
                }
            }
        }
    }
    const float sg = (a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
    const float su = (a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const float g_sum = q4_sum16(it, g_acc[j]);
        const float u_sum = q4_sum16(it, u_acc[j]);
        if (valid && l16 == 0) {
            const float gv = g_sum * sg;
            const float uv = u_sum * su;
            const float gt = a.gate_cap * q4w34_tanhf(gv / a.gate_cap) * q4x_sigmoid(gv);
            const float ut = a.up_cap * q4w34_tanhf(uv / a.up_cap);
            a.out[(size_t) slots[j] * (size_t) a.n_ff + (size_t) row] = gt * ut;
        }
    }
}

// SG16/SG32-safe 16-lane grouped Q8_0 MoE down (grid: ceil(E/16), T*k_used, NT=256).
template <int C, bool FAST_Q8>
Q4_DEV void q4s_ik2_moe_down_grp_q8(const q4_item & it, const q4a_ik2 & a, const int32_t * meta, int u, int ex) {
    if (ex < 0 || a.n_expert <= 0 || ex >= a.n_expert) {
        return;
    }
    const int64_t max_slots = (int64_t) a.T * (int64_t) a.k_used;
    int           slots[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        slots[j] = meta[129 + u * 4 + j];
        if (slots[j] < 0 || (int64_t) slots[j] >= max_slots) {
            return;
        }
    }
    const int  g16   = q4_group16(it);
    const int  l16   = q4_lane16(it);
    const int  row   = it.bx() * 16 + g16;
    const bool valid = (row < a.E);
    const uint8_t * base = q4d_expert(a.w_d, ex);
    if (base == nullptr) {
        return;
    }
    float      acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        acc[j] = 0.0f;
    }
    if (valid) {
        const uint8_t * wrow = base + (uint64_t) row * a.w_d.row_bytes;
        const int       nb   = a.n_ff >> 5;
#if Q4_SYCL_SG == 16
        if constexpr (FAST_Q8) {
            const sycl::sub_group sg   = it.ndi.get_sub_group();
            const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.n_ff & 3) == 0);
            q4s_dec::q8_0_row_dot_sg16<C>(sg, l16, wrow, a.n_ff, xa16, [&](int j) { return a.x + (size_t) slots[j] * (size_t) a.n_ff; }, acc);
        } else
#endif
        {
            for (int bi = l16; bi < nb; bi += 16) {
                const uint8_t * b = wrow + (uint64_t) bi * 34u;
                uint16_t        dh;
                memcpy(&dh, b, 2);
                const float d = q4_f16_to_f32(dh);
                float       s[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    s[j] = 0.0f;
                }
                const size_t x_off = (size_t) (bi * 32);
                Q4_UNROLL
                for (int k = 0; k < 32; ++k) {
                    const float wv = (float) (int) (int8_t) b[2 + k];
                    Q4_UNROLL
                    for (int j = 0; j < C; ++j) {
                        const float xv = a.x[(size_t) slots[j] * (size_t) a.n_ff + x_off + (size_t) k];
                        s[j]           = q4_fma(wv, xv, s[j]);
                    }
                }
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    acc[j] = q4_fma(d, s[j], acc[j]);
                }
            }
        }
    }
    const float sd = (a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const float v = q4_sum16(it, acc[j]);
        if (valid && l16 == 0) {
            a.out[(size_t) slots[j] * (size_t) a.E + (size_t) row] = v * (sd * a.wts[slots[j]]);
        }
    }
}

template <int NT, uint32_t TYPE, bool FAST_Q8>
Q4_DEV void q4s_ik2_moe_up_grouped_body(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    if constexpr (TYPE == q4::T_NVFP4) {
        q4k_ik2_moe_up_grouped<NT, TYPE>(it, lds, a);
    } else {
        (void) lds;
        static_assert(NT == 256, "q4s_ik2_moe_up_grouped_body: NT == 256");
        const int32_t * const meta = reinterpret_cast<const int32_t *>(a.aux_ptr);
        const int             u    = it.by();
        if (u >= meta[0]) return;
        const int ex  = meta[1 + u];
        const int cnt = meta[65 + u];
        if (cnt == 1) q4s_ik2_moe_up_grp_q8<1, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 2) q4s_ik2_moe_up_grp_q8<2, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 3) q4s_ik2_moe_up_grp_q8<3, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 4) q4s_ik2_moe_up_grp_q8<4, FAST_Q8>(it, a, meta, u, ex);
    }
}

template <int NT, uint32_t TYPE, bool FAST_Q8>
Q4_DEV void q4s_ik2_moe_down_grouped_body(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    if constexpr (TYPE == q4::T_NVFP4) {
        q4k_ik2_moe_down_grouped<NT, TYPE>(it, lds, a);
    } else {
        (void) lds;
        static_assert(NT == 256, "q4s_ik2_moe_down_grouped_body: NT == 256");
        const int32_t * const meta = reinterpret_cast<const int32_t *>(a.aux_ptr);
        const int             u    = it.by();
        if (u >= meta[0]) return;
        const int ex  = meta[1 + u];
        const int cnt = meta[65 + u];
        if (cnt == 1) q4s_ik2_moe_down_grp_q8<1, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 2) q4s_ik2_moe_down_grp_q8<2, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 3) q4s_ik2_moe_down_grp_q8<3, FAST_Q8>(it, a, meta, u, ex);
        else if (cnt == 4) q4s_ik2_moe_down_grp_q8<4, FAST_Q8>(it, a, meta, u, ex);
    }
}

template <int NT, uint32_t TYPE> void launch_ik2_moe_up(sycl::queue & q, const q4a_ik2 & a) {
    constexpr int rows_bg = NT / 16;
    const size_t  gx      = (size_t) (((int64_t) a.n_ff + (int64_t) rows_bg - 1) / (int64_t) rows_bg);
    const size_t  gy      = (size_t) ((int64_t) a.T * (int64_t) a.k_used);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_ik2_moe_up<NT, TYPE>>(q4s_range(gx, gy, 1u, (size_t) NT),
                                                   [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                       q4k_ik2_moe_up<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                   });
    });
}

template <int NT, uint32_t TYPE> void launch_ik2_moe_down(sycl::queue & q, const q4a_ik2 & a) {
    constexpr int rows_bg = NT / 16;
    const size_t  gx      = (size_t) (((int64_t) a.E + (int64_t) rows_bg - 1) / (int64_t) rows_bg);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_ik2_moe_down<NT, TYPE>>(q4s_range(gx, (size_t) a.T, 1u, (size_t) NT),
                                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                         q4k_ik2_moe_down<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                     });
    });
}

template <int NT, uint32_t TYPE> void launch_ik2_embed_norm(sycl::queue & q, const q4a_ik2 & a) {
    const size_t lds = q4a_ik2_embed_norm_lds(NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_ik2_embed_norm<NT, TYPE>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_ik2_embed_norm<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                        a);
                                                       });
    });
}

// P1.6: Strict descriptor validation (exact positive stored dimensions, block geometry, row pitch, and
// full 64-bit final-expert address extent).
void ik2_check_weight_desc(const q4_wdesc & w, int32_t n_expert, int32_t expect_in, int32_t expect_rows,
                           const char * op, const char * label) {
    if ((w.data == nullptr && w.experts == nullptr) || n_expert <= 0 || expect_in <= 0 || expect_rows <= 0) {
        throw q4::error(std::string(op) + ": " + label + " missing weight backing or invalid geometry");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || w.n_in != expect_in || w.n_out != expect_rows) {
        throw q4::error(std::string(op) + ": " + label + " shape mismatch");
    }
    int qk = 0, qb = 0;
    if (!q4d_block_of(w.type, qk, qb) || qk <= 0 || qb <= 0 || (expect_in % qk) != 0) {
        throw q4::error(std::string(op) + ": " + label + " invalid block geometry");
    }
    const uint64_t min_rb = (uint64_t) (expect_in / qk) * (uint64_t) qb;
    if (w.row_bytes < min_rb) {
        throw q4::error(std::string(op) + ": " + label + " row_bytes too small");
    }
    if ((uint64_t) expect_rows > UINT64_MAX / w.row_bytes) {
        throw q4::error(std::string(op) + ": " + label + " row extent overflow");
    }
    const uint64_t row_extent = (uint64_t) expect_rows * w.row_bytes;
    if (w.experts == nullptr && n_expert > 1) {
        if (w.expert_stride < row_extent ||
            (uint64_t) (n_expert - 1) > (UINT64_MAX - row_extent) / w.expert_stride) {
            throw q4::error(std::string(op) + ": " + label + " expert_stride invalid or overflows extent");
        }
    }
}

void ik2_validate_grouped_meta(sycl::queue & q, const void * aux_ptr, int32_t slots, int32_t n_expert,
                               const q4_wdesc * w0, const q4_wdesc * w1, const char * op) {
    int32_t h_meta[385]{};
    q.memcpy(h_meta, aux_ptr, sizeof(h_meta)).wait();
    const int32_t n_grp = h_meta[0];
    if (n_grp < 0 || n_grp > slots || n_grp > 64) {
        throw q4::error(std::string(op) + ": invalid group count in metadata");
    }
    const uint8_t * exp0[256]{};
    const uint8_t * exp1[256]{};
    const bool      chk0 = (w0 != nullptr && w0->experts != nullptr);
    const bool      chk1 = (w1 != nullptr && w1->experts != nullptr);
    if (chk0) {
        q.memcpy(exp0, w0->experts, (size_t) n_expert * sizeof(const uint8_t *)).wait();
    }
    if (chk1) {
        q.memcpy(exp1, w1->experts, (size_t) n_expert * sizeof(const uint8_t *)).wait();
    }
    bool slot_seen[64]{};
    for (int32_t u = 0; u < n_grp; ++u) {
        const int32_t ex  = h_meta[1 + u];
        const int32_t cnt = h_meta[65 + u];
        if (ex < -1 || ex >= n_expert || cnt < 1 || cnt > 4) {
            throw q4::error(std::string(op) + ": invalid expert or group slot count in metadata");
        }
        if (ex >= 0 && ((chk0 && exp0[ex] == nullptr) || (chk1 && exp1[ex] == nullptr))) {
            throw q4::error(std::string(op) + ": missing live expert weight backing for grouped expert");
        }
        for (int32_t j = 0; j < cnt; ++j) {
            const int32_t sl = h_meta[129 + u * 4 + j];
            if (sl < 0 || sl >= slots || slot_seen[sl]) {
                throw q4::error(std::string(op) + ": invalid or duplicate slot in metadata");
            }
            slot_seen[sl] = true;
        }
    }
}

template <int NT>
Q4_DEV void q4s_ik2_moe_up_act_body(const q4_item & it, const float * g_buf, const float * u_buf,
                                    const int32_t * sel, const float * scale_g, const float * scale_u, float * out,
                                    int32_t slots, int32_t n_ff, int32_t n_expert, q4_wdesc w0, q4_wdesc w1, bool fused,
                                    float gate_cap, float up_cap) {
    const int64_t idx = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) slots * (int64_t) n_ff;
    if (idx >= tot) return;
    const int64_t s = idx / n_ff;
    const int64_t r = idx - s * n_ff;
    const int32_t e = sel[s];
    if (e < 0 || e >= n_expert || q4d_expert(w0, e) == nullptr || (!fused && q4d_expert(w1, e) == nullptr)) {
        return;
    }
    const float   sg = (scale_g != nullptr) ? scale_g[e] : 1.0f;
    const float   su = (scale_u != nullptr) ? scale_u[e] : 1.0f;
    const float   gv = (fused ? g_buf[s * (int64_t) (2 * n_ff) + r] : g_buf[idx]) * sg;
    const float   uv = (fused ? g_buf[s * (int64_t) (2 * n_ff) + n_ff + r] : u_buf[idx]) * su;
    const float   gt   = (gate_cap > 0.0f) ? (gate_cap * q4w34_tanhf(gv / gate_cap) * q4x_sigmoid(gv))
                                           : (gv * q4x_sigmoid(gv));
    const float   ut   = (up_cap > 0.0f) ? (up_cap * q4w34_tanhf(uv / up_cap)) : uv;
    out[idx]           = gt * ut;
}

template <int NT>
void launch_ik2_moe_up_act(sycl::queue & q, const float * g_buf, const float * u_buf, const int32_t * sel,
                           const float * sg, const float * su, float * yo, int32_t sl32, int32_t nff, int32_t n_expert,
                           const q4_wdesc & w0, const q4_wdesc & w1, bool merged, float gc, float uc) {
    const size_t tot = (size_t) sl32 * (size_t) nff;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_ik2_moe_up_act<NT>>(
            q4s_range((tot + NT - 1u) / NT, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4s_ik2_moe_up_act_body<NT>(q4_item(ndi), g_buf, u_buf, sel, sg, su, yo, sl32, nff, n_expert, w0, w1,
                                            merged, gc, uc);
            });
    });
}

template <int NT>
Q4_DEV void q4s_ik2_moe_down_combine_body(const q4_item & it, const float * lane_buf, const int32_t * sel,
                                          const float * wts, const float * scale_d, const float * y_in, int32_t add_mode,
                                          const q4_wdesc w_d, int32_t n_expert, int32_t T, int32_t k_used, int32_t E,
                                          float * out) {
    const int r = it.bx() * NT + it.tid();
    const int t = it.by();
    if (r >= E || t >= T) return;
    float acc = (add_mode != 0 && y_in != nullptr) ? y_in[(size_t) t * (size_t) E + (size_t) r] : 0.0f;
    for (int j = 0; j < k_used; ++j) {
        const size_t slot = (size_t) t * (size_t) k_used + (size_t) j;
        const int    e    = sel[slot];
        if (e >= 0 && e < n_expert && q4d_expert(w_d, e) != nullptr) {
            const float sd = (scale_d != nullptr) ? scale_d[e] : 1.0f;
            acc            = q4_fma(wts[slot] * sd, lane_buf[slot * (size_t) E + (size_t) r], acc);
        }
    }
    out[(size_t) t * (size_t) E + (size_t) r] = acc;
}

template <int NT> void launch_ik2_shortconv_add(sycl::queue & q, const q4a_ik2 & a) {
    const size_t gx = (size_t) ((a.E + NT - 1) / NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_ik2_shortconv_add<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                        q4k_ik2_shortconv_add<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                    });
    });
}

}  // namespace

void q4s_ik2_ext(sycl::queue & q, const q4a_ik2 & a, const q4s_ext_ctx * ctx) {
    switch (a.op) {
        case q4_ik2_attn_res: {
            if (a.T <= 0 || a.E <= 0 || a.n_states <= 0 || a.n_states > 16 || a.nq <= 0 || a.nq > 4) {
                throw q4::error("ik2_attn_res: invalid shape");
            }
            constexpr int NT  = 512;
            const size_t  lds = q4a_ik2_attn_res_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_attn_res<NT>>(q4s_range((size_t) a.T, (size_t) a.nq, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_ik2_attn_res<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_ik2_loop_ctrl: {
            if (a.T <= 0 || a.E <= 0) return;
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_loop_ctrl<NT>>(q4s_range(gx, (size_t) a.T, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_ik2_loop_ctrl<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
            });
            break;
        }
        case q4_ik2_shortconv: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv: invalid shape");
            }
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_shortconv<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_ik2_shortconv<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
            });
            break;
        }
        case q4_ik2_head_prep: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0) {
                throw q4::error("ik2_head_prep: invalid shape");
            }
            constexpr int NT  = q4k_ik2_attn_nt;
            const size_t  lds = q4a_ik2_head_prep_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_head_prep<NT>>(q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_ik2_head_prep<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
            });
            break;
        }
        case q4_ik2_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.D <= 0 || a.d_rel <= 0) {
                throw q4::error("ik2_attn: invalid shape");
            }
            constexpr int NT  = q4k_ik2_attn_nt;
            const size_t  lds = q4a_ik2_attn_lds(NT, a.D, a.d_rel);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_attn<NT>>(q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT),
                                                   [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                       q4k_ik2_attn<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                   });
            });
            break;
        }
        case q4_ik2_sigmoid_router: {
            if (a.T <= 0 || a.n_expert <= 0 || a.k_used <= 0 || a.k_used > a.n_expert) {
                throw q4::error("ik2_sigmoid_router: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_router_lds(a.n_expert);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_sigmoid_router<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_ik2_sigmoid_router_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_moe_up: {
            if (a.T <= 0 || a.k_used <= 0 || a.n_ff <= 0 || a.E <= 0 || a.n_expert <= 0 || a.x == nullptr ||
                a.sel == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_up: invalid shape");
            }
            const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
            if (merged) {
                if (a.n_ff > INT32_MAX / 2) {
                    throw q4::error("ik2_moe_up: merged n_ff overflow");
                }
                ik2_check_weight_desc(a.w_gu, a.n_expert, a.E, 2 * a.n_ff, "ik2_moe_up", "merged");
            } else {
                if (a.w_g.type != a.w_u.type) {
                    throw q4::error("ik2_moe_up: split gate/up type mismatch");
                }
                ik2_check_weight_desc(a.w_g, a.n_expert, a.E, a.n_ff, "ik2_moe_up", "gate");
                ik2_check_weight_desc(a.w_u, a.n_expert, a.E, a.n_ff, "ik2_moe_up", "up");
            }
            size_t slots_sz = 0u, out_bytes = 0u, gu_bytes = 0u, x_bytes = 0u, sel_bytes = 0u, scale_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.k_used, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.n_ff, (size_t) a.n_ff, sizeof(float), out_bytes) ||
                (merged && !q4s_checked_matrix_bytes(slots_sz, (size_t) (2 * a.n_ff), (size_t) (2 * a.n_ff),
                                                     sizeof(float), gu_bytes)) ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.E, (size_t) a.E, sizeof(float), x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes) ||
                !q4s_checked_mul_size((size_t) a.n_expert, sizeof(float), scale_bytes)) {
                throw q4::error("ik2_moe_up: extent overflow");
            }
            const bool meta_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel, sel_bytes) ||
                                  (a.scale_g != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_g, scale_bytes)) ||
                                  (a.scale_u != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_u, scale_bytes));
            const bool out_ovl  = meta_ovl ||
                                  q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) a.n_ff, (size_t) a.n_ff,
                                                        sizeof(float), a.x, (size_t) a.T, (size_t) a.E, (size_t) a.E,
                                                        sizeof(float));
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr && a.T >= q4s_xmx_moe_min_t(q)) {
                const q4_wdesc w0    = merged ? a.w_gu : a.w_g;
                const size_t   xmx_0 = q4s_xmx_moe_grouped_bytes(w0, a.n_expert, a.T, a.k_used, ctx->l2_bytes, &q);
                const size_t   xmx_1 =
                    merged ? 0u : q4s_xmx_moe_grouped_bytes(a.w_u, a.n_expert, a.T, a.k_used, ctx->l2_bytes, &q);
                const size_t   xmx_b = std::max(xmx_0, xmx_1);
                if (xmx_b > 0u) {
                    constexpr int NT = q4k_ik2_nt;
                    if (merged) {
                        size_t gu_b = 0u, stg_b = 0u, hdr_b = 0u, need_b = 0u;
                        if (q4s_checked_align256(gu_bytes, gu_b) &&
                            (!meta_ovl || q4s_checked_align256(out_bytes, stg_b)) &&
                            q4s_checked_add_size(gu_b, stg_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                            void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                            const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                                    ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                                    : 0u;
                            const uint64_t gen =
                                (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                            if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.sel, sel_bytes) &&
                                (a.scale_g == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.scale_g, scale_bytes)) &&
                                (a.scale_u == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.scale_u, scale_bytes))) {
                                uint8_t *        bp     = static_cast<uint8_t *>(buf);
                                float *          gu_buf = reinterpret_cast<float *>(bp);
                                q4s_xmx_moe_prep prep{};
                                if (q4s_xmx_moe_grouped_proj(q, w0, a.n_expert, a.T, a.k_used, a.sel, a.x, a.E, false,
                                                             gu_buf, w0.n_out, bp + hdr_b, have - hdr_b, ctx->l2_bytes,
                                                             false, false, &prep, gen, ctx->recording)) {
                                    float * yo = a.out;
                                    if (meta_ovl) {
                                        yo = reinterpret_cast<float *>(bp + gu_b);
                                        q.memcpy(yo, a.out, out_bytes);
                                    }
                                    launch_ik2_moe_up_act<NT>(q, gu_buf, nullptr, a.sel, a.scale_g, a.scale_u, yo,
                                                              (int32_t) slots_sz, a.n_ff, a.n_expert, w0, w0, true,
                                                              a.gate_cap, a.up_cap);
                                    if (meta_ovl) {
                                        q.memcpy(a.out, yo, out_bytes);
                                    }
                                    break;
                                }
                            }
                        }
                    } else {
                        size_t one_b = 0u, proj_b = 0u, stg_b = 0u, hdr_b = 0u, need_b = 0u;
                        if (q4s_checked_align256(out_bytes, one_b) && q4s_checked_mul_size(2u, one_b, proj_b) &&
                            (!meta_ovl || q4s_checked_align256(out_bytes, stg_b)) &&
                            q4s_checked_add_size(proj_b, stg_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                            void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                            const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                                    ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                                    : 0u;
                            const uint64_t gen =
                                (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                            if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                                !q4s_ranges_overlap(buf, hdr_b, a.sel, sel_bytes) &&
                                (a.scale_g == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.scale_g, scale_bytes)) &&
                                (a.scale_u == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.scale_u, scale_bytes))) {
                                uint8_t *    bp    = static_cast<uint8_t *>(buf);
                                float *      g_buf = reinterpret_cast<float *>(bp);
                                float *      u_buf = reinterpret_cast<float *>(bp + one_b);
                                void *       x_buf = bp + hdr_b;
                                const size_t x_cap = have - hdr_b;
                                if (q4s_xmx_moe_grouped_can_run(q, a.w_g, a.n_expert, a.T, a.k_used, a.sel, a.x, a.E,
                                                                false, g_buf, a.n_ff, x_buf, x_cap) &&
                                    q4s_xmx_moe_grouped_can_run(q, a.w_u, a.n_expert, a.T, a.k_used, a.sel, a.x, a.E,
                                                                false, u_buf, a.n_ff, x_buf, x_cap)) {
                                    q4s_xmx_moe_prep prep{};
                                    if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.k_used, a.sel, a.x, a.E,
                                                                 false, g_buf, a.n_ff, x_buf, x_cap, ctx->l2_bytes,
                                                                 false, false, &prep, gen, ctx->recording) &&
                                        q4s_xmx_moe_grouped_proj(q, a.w_u, a.n_expert, a.T, a.k_used, a.sel, a.x, a.E,
                                                                 false, u_buf, a.n_ff, x_buf, x_cap, ctx->l2_bytes,
                                                                 true, true, &prep, gen, ctx->recording)) {
                                        float * yo = a.out;
                                        if (meta_ovl) {
                                            yo = reinterpret_cast<float *>(bp + proj_b);
                                            q.memcpy(yo, a.out, out_bytes);
                                        }
                                        launch_ik2_moe_up_act<NT>(q, g_buf, u_buf, a.sel, a.scale_g, a.scale_u, yo,
                                                                  (int32_t) slots_sz, a.n_ff, a.n_expert, a.w_g, a.w_u,
                                                                  false, a.gate_cap, a.up_cap);
                                        if (meta_ovl) {
                                            q.memcpy(a.out, yo, out_bytes);
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            q4a_ik2 fb        = a;
            float * stage_out = nullptr;
            if (out_ovl) {
                void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                        ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                        : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.sel, sel_bytes) ||
                    (a.scale_g != nullptr && q4s_ranges_overlap(buf, out_bytes, a.scale_g, scale_bytes)) ||
                    (a.scale_u != nullptr && q4s_ranges_overlap(buf, out_bytes, a.scale_u, scale_bytes))) {
                    throw q4::error("ik2_moe_up: overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            const uint32_t wtype = merged ? a.w_gu.type : a.w_g.type;
            switch (wtype) {
#define Q4S_IK2_UP_CASE(T) case q4::T_##T: launch_ik2_moe_up<q4k_ik2_moe_nt, q4::T_##T>(q, fb); break;
                Q4_WTYPES(Q4S_IK2_UP_CASE)
#undef Q4S_IK2_UP_CASE
                default:
                    throw q4::error("ik2_moe_up: unsupported weight type " + std::to_string(wtype));
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_ik2_moe_down: {
            if (a.T <= 0 || a.k_used <= 0 || a.n_ff <= 0 || a.E <= 0 || a.n_expert <= 0 || a.x == nullptr ||
                a.sel == nullptr || a.wts == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_down: invalid shape");
            }
            ik2_check_weight_desc(a.w_d, a.n_expert, a.n_ff, a.E, "ik2_moe_down", "down");
            size_t slots_sz = 0u, out_bytes = 0u, lane_bytes = 0u, x_bytes = 0u, sel_bytes = 0u, wts_bytes = 0u,
                   scale_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.k_used, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.E, (size_t) a.E, sizeof(float), out_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.E, (size_t) a.E, sizeof(float), lane_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.n_ff, (size_t) a.n_ff, sizeof(float), x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(float), wts_bytes) ||
                !q4s_checked_mul_size((size_t) a.n_expert, sizeof(float), scale_bytes)) {
                throw q4::error("ik2_moe_down: extent overflow");
            }
            const bool yin_ovl = (a.add_mode != 0 && a.y_in != nullptr && a.y_in != a.out &&
                                  q4s_ranges_overlap(a.out, out_bytes, a.y_in, out_bytes));
            const bool meta_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel, sel_bytes) ||
                                  q4s_ranges_overlap(a.out, out_bytes, a.wts, wts_bytes) ||
                                  (a.scale_d != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_d, scale_bytes)) ||
                                  yin_ovl;
            const bool out_ovl = meta_ovl || q4s_ranges_overlap(a.out, out_bytes, a.x, x_bytes);
            bool did_xmx = false;
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr && a.T >= q4s_xmx_moe_min_t(q) &&
                !(a.T == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr)) {
                size_t lane_b = 0u, stg_b = 0u, hdr_b = 0u, need_b = 0u;
                const size_t xmx_b = q4s_xmx_moe_grouped_bytes(a.w_d, a.n_expert, a.T, a.k_used, ctx->l2_bytes, &q);
                if (xmx_b > 0u && q4s_checked_align256(lane_bytes, lane_b) &&
                    (!meta_ovl || q4s_checked_align256(out_bytes, stg_b)) &&
                    q4s_checked_add_size(lane_b, stg_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                    void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                    const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                            ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                            : 0u;
                    const uint64_t gen =
                        (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                    if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.sel, sel_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.wts, wts_bytes) &&
                        (a.scale_d == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.scale_d, scale_bytes)) &&
                        (a.y_in == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.y_in, out_bytes))) {
                        uint8_t *        bp   = static_cast<uint8_t *>(buf);
                        float *          lbuf = reinterpret_cast<float *>(bp);
                        q4s_xmx_moe_prep prep{};
                        if (q4s_xmx_moe_grouped_proj(q, a.w_d, a.n_expert, a.T, a.k_used, a.sel, a.x, a.n_ff, true,
                                                     lbuf, a.E, bp + hdr_b, have - hdr_b, ctx->l2_bytes, false, false,
                                                     &prep, gen, ctx->recording)) {
                            constexpr int   NT  = q4k_ik2_nt;
                            const int32_t * sel = a.sel;
                            const float *   wts = a.wts;
                            const float *   sd  = a.scale_d;
                            const float *   yin = a.y_in;
                            const int32_t   am  = a.add_mode;
                            const q4_wdesc  wd  = a.w_d;
                            float *         yo  = meta_ovl ? reinterpret_cast<float *>(bp + lane_b) : a.out;
                            const int32_t   ne = a.n_expert, T = a.T, ku = a.k_used, E = a.E;
                            q.submit([&](sycl::handler & h) {
                                h.parallel_for<q4s_k_ik2_moe_down_combine<NT>>(
                                    q4s_range((size_t) (((int64_t) E + NT - 1) / NT), (size_t) T, 1u, (size_t) NT),
                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                        q4s_ik2_moe_down_combine_body<NT>(q4_item(ndi), lbuf, sel, wts, sd, yin, am, wd,
                                                                          ne, T, ku, E, yo);
                                    });
                            });
                            if (meta_ovl) {
                                q.memcpy(a.out, yo, out_bytes);
                            }
                            did_xmx = true;
                        }
                    }
                }
            }
            if (!did_xmx) {
                q4a_ik2 fb        = a;
                float * stage_out = nullptr;
                if (out_ovl) {
                    void *       buf  = (ctx != nullptr && ctx->get_scratch != nullptr)
                                            ? ctx->get_scratch(ctx->opaque, ctx->dev, out_bytes)
                                            : nullptr;
                    const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                            ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                            : 0u;
                    if (buf == nullptr || have < out_bytes || q4s_ranges_overlap(buf, out_bytes, a.out, out_bytes) ||
                        q4s_ranges_overlap(buf, out_bytes, a.x, x_bytes) ||
                        q4s_ranges_overlap(buf, out_bytes, a.sel, sel_bytes) ||
                        q4s_ranges_overlap(buf, out_bytes, a.wts, wts_bytes) ||
                        (a.scale_d != nullptr && q4s_ranges_overlap(buf, out_bytes, a.scale_d, scale_bytes)) ||
                        (a.y_in != nullptr && q4s_ranges_overlap(buf, out_bytes, a.y_in, out_bytes))) {
                        throw q4::error("ik2_moe_down: overlapping input/output requires disjoint scratch");
                    }
                    stage_out = static_cast<float *>(buf);
                    fb.out    = stage_out;
                }
                switch (fb.w_d.type) {
#define Q4S_IK2_DN_CASE(T) case q4::T_##T: launch_ik2_moe_down<q4k_ik2_moe_nt, q4::T_##T>(q, fb); break;
                    Q4_WTYPES(Q4S_IK2_DN_CASE)
#undef Q4S_IK2_DN_CASE
                    default:
                        throw q4::error("ik2_moe_down: unsupported weight type " + std::to_string(fb.w_d.type));
                }
                if (stage_out != nullptr) {
                    q.memcpy(a.out, stage_out, out_bytes);
                }
            }
            if (a.T == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr) {
                q4a_ik2 sc{};
                sc.op       = q4_ik2_shortconv_add;
                sc.T        = 1;
                sc.E        = a.E;
                sc.taps     = 4;
                sc.add_mode = a.add_mode;
                sc.x        = a.out;
                sc.y_in     = a.y_in;
                sc.w        = a.w;
                sc.hist     = a.hist;
                sc.out      = a.out;
                launch_ik2_shortconv_add<64>(q, sc);
            }
            break;
        }
        case q4_ik2_softcap_tanh: {
            if (a.E <= 0) return;
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_softcap_tanh<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                               q4k_ik2_softcap_tanh<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                        a);
                                                           });
            });
            break;
        }
        case q4_ik2_embed_norm: {
            if (a.T <= 0 || a.E <= 0 || (a.w_d.data == nullptr && a.w_d.experts == nullptr) || a.out == nullptr) {
                throw q4::error("ik2_embed_norm: invalid shape");
            }
            switch (a.w_d.type) {
#define Q4S_IK2_EMB_CASE(T) case q4::T_##T: launch_ik2_embed_norm<q4k_ik2_nt, q4::T_##T>(q, a); break;
                Q4_WTYPES(Q4S_IK2_EMB_CASE)
#undef Q4S_IK2_EMB_CASE
                default:
                    throw q4::error("ik2_embed_norm: unsupported weight type " + std::to_string(a.w_d.type));
            }
            break;
        }
        case q4_ik2_head_prep_fused: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.D <= 0 || a.d_rel <= 0) {
                throw q4::error("ik2_head_prep_fused: invalid shape");
            }
            constexpr int NT  = q4k_ik2_attn_nt;
            const size_t  lds = q4a_ik2_head_prep_lds(NT, (a.kv_fmt == 2) ? a.D : 0);
            const size_t  gx  = (size_t) (2 * a.H + 2 * a.KVH);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_head_prep_fused<NT>>(
                    q4s_range(gx, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_head_prep_fused<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_shortconv_kv: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv_kv: invalid shape");
            }
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_shortconv_kv<NT>>(q4s_range(gx, 2u, 1u, (size_t) NT),
                                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                               q4k_ik2_shortconv_kv<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                        a);
                                                           });
            });
            break;
        }
        case q4_ik2_shortconv_add: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv_add: invalid shape");
            }
            launch_ik2_shortconv_add<64>(q, a);
            break;
        }
        case q4_ik2_loop_up_blend: {
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0 || a.n_ff > 1024) {
                throw q4::error("ik2_loop_up_blend: invalid shape");
            }
            constexpr int NT      = 64;
            constexpr int rows_bg = NT / 16;
            const size_t  gx      = (size_t) ((a.E + rows_bg - 1) / rows_bg);
            const size_t  gz      = (a.nq > 1) ? (size_t) a.nq : 1u;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_loop_up_blend<NT>>(q4s_range(gx, (size_t) a.T, gz, (size_t) NT),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                                q4k_ik2_loop_up_blend<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                          a);
                                                            });
            });
            break;
        }
        case q4_ik2_multi_norm: {
            if (a.T <= 0 || a.E <= 0 || a.nq <= 0 || a.nq > 3) {
                throw q4::error("ik2_multi_norm: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_embed_norm_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_multi_norm<NT>>(q4s_range((size_t) a.nq, (size_t) a.T, 1u, (size_t) NT),
                                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                             q4k_ik2_multi_norm<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                         });
            });
            break;
        }
        case q4_ik2_loop_down: {
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0) {
                throw q4::error("ik2_loop_down: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_loop_down_lds(NT);
            const size_t  gz  = (a.nq > 1) ? (size_t) a.nq : 1u;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_loop_down<NT>>(q4s_range((size_t) a.n_ff, (size_t) a.T, gz, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_ik2_loop_down<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
            });
            break;
        }
        case q4_ik2_attn_projs: {
            if (a.T <= 0 || a.E <= 0 || (a.E % 32) != 0 || a.nq <= 0 || a.nq > 6) {
                throw q4::error("ik2_attn_projs: invalid shape");
            }
            const int n_outs[6] = {a.H, a.KVH, a.D, a.d_rel, a.n_ff, a.n_expert};
            for (int i = 0; i < a.nq; ++i) {
                if (n_outs[i] <= 0) continue;
                float * yi = (i < 4) ? a.outs[i] : a.norm_outs[i - 4];
                if (a.states[i] == nullptr || a.states[6 + i] == nullptr || yi == nullptr) {
                    throw q4::error("ik2_attn_projs: null projection buffer");
                }
            }
            const bool fused_conv = (a.T == 1 && a.nq == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr);
            if (!fused_conv && ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_head_min_t(q) && q4s_xmx_ready(q)) {
                size_t max_need = 0u;
                for (int i = 0; i < a.nq; ++i) {
                    if (n_outs[i] <= 0) continue;
                    const bool is_bf = (((a.add_mode >> i) & 1) != 0);
                    q4a_mm     gm{};
                    gm.w.data      = reinterpret_cast<const uint8_t *>(a.states[i]);
                    gm.w.type      = is_bf ? q4::T_BF16 : q4::T_Q8_0;
                    gm.w.n_in      = a.E;
                    gm.w.n_out     = n_outs[i];
                    gm.w.row_bytes = is_bf ? ((uint64_t) a.E * 2u) : ((uint64_t) (a.E >> 5) * 34u);
                    gm.T           = a.T;
                    const size_t nd = q4s_xmx_gemm_tc_bytes(gm, false, ctx->l2_bytes);
                    if (nd > max_need) max_need = nd;
                }
                void *       buf  = max_need > 0u ? ctx->get_scratch(ctx->opaque, ctx->dev, max_need) : nullptr;
                const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                        ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                        : 0u;
                if (buf != nullptr && have >= max_need) {
                    const float * prev_x = nullptr;
                    for (int i = 0; i < a.nq; ++i) {
                        if (n_outs[i] <= 0) continue;
                        const bool    is_bf = (((a.add_mode >> i) & 1) != 0);
                        const float * xi    = a.states[6 + i];
                        q4a_mm        gm{};
                        gm.w.data      = reinterpret_cast<const uint8_t *>(a.states[i]);
                        gm.w.type      = is_bf ? q4::T_BF16 : q4::T_Q8_0;
                        gm.w.n_in      = a.E;
                        gm.w.n_out     = n_outs[i];
                        gm.w.row_bytes = is_bf ? ((uint64_t) a.E * 2u) : ((uint64_t) (a.E >> 5) * 34u);
                        gm.x           = xi;
                        gm.ldx         = a.E;
                        gm.y           = (i < 4) ? a.outs[i] : a.norm_outs[i - 4];
                        gm.ldy         = n_outs[i];
                        gm.T           = a.T;
                        gm.epi         = q4_epi_none;
                        const bool reuse_x = (prev_x == xi);
                        q4s_xmx_gemm_tc(q, gm, buf, have, false, reuse_x, ctx->l2_bytes);
                        prev_x = xi;
                    }
                    break;
                }
            }
            size_t gx = 0u;
            for (int i = 0; i < a.nq; ++i) {
                gx += (size_t) ((n_outs[i] + 15) / 16);
            }
            if (gx > 0u) {
                constexpr int NT      = 256;
                const bool    fast_q8 = (ctx != nullptr && ctx->fast && !ctx->repeatable);
                q.submit([&](sycl::handler & h) {
                    if (fast_q8) {
                        h.parallel_for<q4s_k_ik2_attn_projs<NT, true>>(
                            q4s_range(gx, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_attn_projs_body<NT, true>(q4_item(ndi), a);
                            });
                    } else {
                        h.parallel_for<q4s_k_ik2_attn_projs<NT, false>>(
                            q4s_range(gx, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_attn_projs_body<NT, false>(q4_item(ndi), a);
                            });
                    }
                });
            }
            break;
        }
        case q4_ik2_conv_rollback: {
            if (a.n_states <= 0 || a.taps <= 1 || a.aux_ptr == nullptr) return;
            constexpr int NT = q4k_ik2_nt;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_conv_rollback<NT>>(q4s_range((size_t) a.n_states, 1u, 1u, (size_t) NT),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                                q4k_ik2_conv_rollback<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                          a);
                                                            });
            });
            break;
        }
        case q4_ik2_dspark_mix_rms: {
            if (a.T <= 0 || a.E <= 0 || a.n_states <= 0 || a.n_ff <= 0 || a.x == nullptr || a.w == nullptr ||
                a.out == nullptr) {
                throw q4::error("ik2_dspark_mix_rms: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_embed_norm_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_dspark_mix_rms<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_mix_rms<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_norm_rope: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0 || (a.D & 1) != 0 || a.x == nullptr || a.w2 == nullptr ||
                a.out == nullptr) {
                throw q4::error("ik2_dspark_norm_rope: invalid shape");
            }
            constexpr int NT  = q4k_ik2_attn_nt;
            size_t        lds = q4a_lds_step(0u, (size_t) a.D * sizeof(float));
            lds               = q4a_lds_step(lds, (size_t) Q4_RED_FLOATS(NT) * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_dspark_norm_rope<NT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_ik2_dspark_norm_rope_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_init_block: {
            if (a.T <= 0 || a.E <= 0 || a.x == nullptr || a.w == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_init_block: invalid shape");
            }
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_dspark_init_block<NT>>(
                    q4s_range(gx, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_init_block<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.D <= 0 || a.extent <= 0 || a.q == nullptr || a.r == nullptr ||
                a.rel_proj == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_attn: invalid shape");
            }
            constexpr int NT  = q4k_ik2_attn_nt;
            const size_t  lds = q4a_ik2_dspark_attn_lds(NT, a.D);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_dspark_attn<NT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_attn<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_silu_mul: {
            if (a.E <= 0 || a.x == nullptr || a.y_in == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_silu_mul: invalid shape");
            }
            constexpr int NT = q4k_ik2_nt;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_dspark_silu_mul<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_silu_mul<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_rnn_in: {
            if (a.E <= 0 || a.n_ff <= 0 || a.x == nullptr || a.y_in == nullptr || a.w == nullptr ||
                a.aux_ptr == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_rnn_in: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const int     tot = 2 * a.n_ff + 2 * a.E;
            const size_t  gx  = (size_t) ((tot + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_dspark_rnn_in<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                                q4k_ik2_dspark_rnn_in<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                          a);
                                                            });
            });
            break;
        }
        case q4_ik2_dspark_rnn_gates: {
            if (a.n_ff <= 0 || a.x == nullptr || a.w == nullptr || a.k_out == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_rnn_gates: invalid shape");
            }
            constexpr int NT = 64;
            const size_t  gx = (size_t) ((a.n_ff + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_dspark_rnn_gates<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_rnn_gates<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_quant_rows: {
            if (a.T <= 0 || a.E <= 0 || a.extent < a.E || a.x == nullptr || a.aux_out == nullptr ||
                a.wts_out == nullptr) {
                throw q4::error("ik2_dspark_quant_rows: invalid shape");
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_embed_norm_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_dspark_quant_rows<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_quant_rows<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_dspark_markov_pick: {
            if (a.E <= 0 || a.n_ff <= 0 || a.n_ff > 1024 || a.extent < a.E || a.x == nullptr || a.y_in == nullptr ||
                a.w2 == nullptr || a.wts_out == nullptr || a.sel_out == nullptr || a.aux_out == nullptr ||
                (a.mode == 1 && (a.aux_ptr == nullptr || (a.extent & 3) != 0)) || (a.mode == 0 && a.w == nullptr)) {
                throw q4::error("ik2_dspark_markov_pick: invalid shape");
            }
            constexpr int NT = q4k_ik2_nt;
            int           nb = a.n_states;
            if (nb <= 0) {
                const int per = (a.mode == 1) ? (NT * 4) : NT;
                nb            = (a.E + per - 1) / per;
                if (nb < 1) nb = 1;
                if (nb > 256) nb = 256;
            }
            q4a_ik2 p  = a;
            p.n_states = nb;
            const size_t lds1 = q4a_ik2_dspark_pick_lds(NT, a.n_ff);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds1), h);
                h.parallel_for<q4s_k_ik2_dspark_markov_pick_p1<NT>>(
                    q4s_range((size_t) nb, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_markov_pick_p1<NT>(q4_item(ndi), q4s_lds_ptr(sm), p);
                    });
            });
            const size_t lds2 = q4a_dspark_pick_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds2), h);
                h.parallel_for<q4s_k_ik2_dspark_markov_pick_p2<NT>>(
                    q4s_range(1u, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_dspark_markov_pick_p2<NT>(q4_item(ndi), q4s_lds_ptr(sm), p);
                    });
            });
            break;
        }
        case q4_ik2_moe_group: {
            const int64_t slots = (int64_t) a.T * (int64_t) a.k_used;
            if (a.T <= 0 || a.T > 8 || a.k_used <= 0 || slots <= 0 || slots > 64 || a.n_expert <= 0 ||
                a.n_expert > 256 || a.sel == nullptr || a.aux_out == nullptr) {
                throw q4::error("ik2_moe_group: invalid shape (requires 1 <= T <= 8, slots <= 64)");
            }
            if (ctx == nullptr || !ctx->recording) {
                int32_t h_sel[64]{};
                q.memcpy(h_sel, a.sel, (size_t) slots * sizeof(int32_t)).wait();
                int32_t counts[256]{};
                for (int64_t s = 0; s < slots; ++s) {
                    const int32_t ex = h_sel[s];
                    if (ex >= 0 && ex < a.n_expert) {
                        if (++counts[ex] > 8) {
                            throw q4::error("ik2_moe_group: expert appears in more than 8 slots");
                        }
                    }
                }
            }
            constexpr int NT  = q4k_ik2_nt;
            const size_t  lds = q4a_ik2_moe_group_lds();
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ik2_moe_group<NT>>(q4s_range(1u, 1u, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_ik2_moe_group<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
            });
            break;
        }
        case q4_ik2_moe_up_grouped: {
            const int64_t slots = (int64_t) a.T * (int64_t) a.k_used;
            if (a.T <= 0 || a.T > 8 || a.E <= 0 || a.n_ff <= 0 || a.k_used <= 0 || a.n_expert <= 0 ||
                a.n_expert > 256 || slots <= 0 || slots > 64 || a.x == nullptr || a.aux_ptr == nullptr ||
                a.out == nullptr) {
                throw q4::error("ik2_moe_up_grouped: invalid shape");
            }
            size_t x_bytes = 0u, out_bytes = 0u, scale_bytes = 0u;
            if (!q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.E, (size_t) a.E, sizeof(float), x_bytes) ||
                !q4s_checked_matrix_bytes((size_t) slots, (size_t) a.n_ff, (size_t) a.n_ff, sizeof(float), out_bytes) ||
                !q4s_checked_mul_size((size_t) a.n_expert, sizeof(float), scale_bytes)) {
                throw q4::error("ik2_moe_up_grouped: activation extent overflow");
            }
            if (q4s_ranges_overlap(a.out, out_bytes, a.x, x_bytes) ||
                q4s_ranges_overlap(a.out, out_bytes, a.aux_ptr, 385u * sizeof(int32_t)) ||
                (a.scale_g != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_g, scale_bytes)) ||
                (a.scale_u != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_u, scale_bytes))) {
                throw q4::error("ik2_moe_up_grouped: output buffer overlaps inputs or metadata");
            }
            constexpr int  NT      = q4k_ik2_nt;
            const bool     merged  = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
            const bool     fast_q8 = (ctx != nullptr && ctx->fast && !ctx->repeatable);
            if (merged) {
                if (a.n_ff > INT32_MAX / 2) {
                    throw q4::error("ik2_moe_up_grouped: merged n_ff overflow");
                }
                ik2_check_weight_desc(a.w_gu, a.n_expert, a.E, 2 * a.n_ff, "ik2_moe_up_grouped", "merged");
            } else {
                if (a.w_g.type != a.w_u.type) {
                    throw q4::error("ik2_moe_up_grouped: split gate/up type mismatch");
                }
                ik2_check_weight_desc(a.w_g, a.n_expert, a.E, a.n_ff, "ik2_moe_up_grouped", "gate");
                ik2_check_weight_desc(a.w_u, a.n_expert, a.E, a.n_ff, "ik2_moe_up_grouped", "up");
            }
            const uint32_t ty = merged ? a.w_gu.type : a.w_g.type;
            if (!((ty == q4::T_NVFP4 && (a.E % 64) == 0) || (ty == q4::T_Q8_0 && (a.E % 32) == 0))) {
                throw q4::error("ik2_moe_up_grouped: unsupported type " + std::to_string(ty));
            }
            if (ctx == nullptr || !ctx->recording) {
                ik2_validate_grouped_meta(q, a.aux_ptr, (int32_t) slots, a.n_expert, merged ? &a.w_gu : &a.w_g,
                                          merged ? nullptr : &a.w_u, "ik2_moe_up_grouped");
            }
            // P1.6: Deterministically zero all slots before grouped scatter so masked slots are defined.
            q.memset(a.out, 0, out_bytes);
            const size_t gy = (size_t) slots;
            if (ty == q4::T_NVFP4 && (a.E % 64) == 0) {
                const size_t gx = (size_t) (((int64_t) a.n_ff + 31) / 32);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(0u), h);
                    h.parallel_for<q4s_k_ik2_moe_up_grouped<NT, q4::T_NVFP4, false>>(
                        q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4s_ik2_moe_up_grouped_body<NT, q4::T_NVFP4, false>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            } else {
                const size_t gx = (size_t) (((int64_t) a.n_ff + 15) / 16);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(0u), h);
                    if (fast_q8) {
                        h.parallel_for<q4s_k_ik2_moe_up_grouped<NT, q4::T_Q8_0, true>>(
                            q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_moe_up_grouped_body<NT, q4::T_Q8_0, true>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    } else {
                        h.parallel_for<q4s_k_ik2_moe_up_grouped<NT, q4::T_Q8_0, false>>(
                            q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_moe_up_grouped_body<NT, q4::T_Q8_0, false>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    }
                });
            }
            break;
        }
        case q4_ik2_moe_down_grouped: {
            const int64_t slots = (int64_t) a.T * (int64_t) a.k_used;
            if (a.T <= 0 || a.T > 8 || a.E <= 0 || a.n_ff <= 0 || a.k_used <= 0 || a.n_expert <= 0 ||
                a.n_expert > 256 || slots <= 0 || slots > 64 || a.x == nullptr || a.aux_ptr == nullptr ||
                a.wts == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_down_grouped: invalid shape");
            }
            size_t x_bytes = 0u, out_bytes = 0u, wts_bytes = 0u, scale_bytes = 0u;
            if (!q4s_checked_matrix_bytes((size_t) slots, (size_t) a.n_ff, (size_t) a.n_ff, sizeof(float), x_bytes) ||
                !q4s_checked_matrix_bytes((size_t) slots, (size_t) a.E, (size_t) a.E, sizeof(float), out_bytes) ||
                !q4s_checked_mul_size((size_t) slots, sizeof(float), wts_bytes) ||
                !q4s_checked_mul_size((size_t) a.n_expert, sizeof(float), scale_bytes)) {
                throw q4::error("ik2_moe_down_grouped: activation extent overflow");
            }
            if (q4s_ranges_overlap(a.out, out_bytes, a.x, x_bytes) ||
                q4s_ranges_overlap(a.out, out_bytes, a.aux_ptr, 385u * sizeof(int32_t)) ||
                q4s_ranges_overlap(a.out, out_bytes, a.wts, wts_bytes) ||
                (a.scale_d != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.scale_d, scale_bytes))) {
                throw q4::error("ik2_moe_down_grouped: output buffer overlaps inputs or metadata");
            }
            constexpr int  NT      = q4k_ik2_nt;
            const uint32_t ty      = a.w_d.type;
            const bool     fast_q8 = (ctx != nullptr && ctx->fast && !ctx->repeatable);
            ik2_check_weight_desc(a.w_d, a.n_expert, a.n_ff, a.E, "ik2_moe_down_grouped", "down");
            if (!((ty == q4::T_NVFP4 && (a.n_ff % 64) == 0) || (ty == q4::T_Q8_0 && (a.n_ff % 32) == 0))) {
                throw q4::error("ik2_moe_down_grouped: unsupported type " + std::to_string(ty));
            }
            if (ctx == nullptr || !ctx->recording) {
                ik2_validate_grouped_meta(q, a.aux_ptr, (int32_t) slots, a.n_expert, &a.w_d, nullptr,
                                          "ik2_moe_down_grouped");
            }
            // P1.6: Deterministically zero all slots before grouped scatter so masked slots contribute 0.0f to reduce.
            q.memset(a.out, 0, out_bytes);
            const size_t gy = (size_t) slots;
            if (ty == q4::T_NVFP4 && (a.n_ff % 64) == 0) {
                const size_t gx = (size_t) (((int64_t) a.E + 63) / 64);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(0u), h);
                    h.parallel_for<q4s_k_ik2_moe_down_grouped<NT, q4::T_NVFP4, false>>(
                        q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4s_ik2_moe_down_grouped_body<NT, q4::T_NVFP4, false>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
            } else {
                const size_t gx = (size_t) (((int64_t) a.E + 15) / 16);
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(0u), h);
                    if (fast_q8) {
                        h.parallel_for<q4s_k_ik2_moe_down_grouped<NT, q4::T_Q8_0, true>>(
                            q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_moe_down_grouped_body<NT, q4::T_Q8_0, true>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    } else {
                        h.parallel_for<q4s_k_ik2_moe_down_grouped<NT, q4::T_Q8_0, false>>(
                            q4s_range(gx, gy, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                q4s_ik2_moe_down_grouped_body<NT, q4::T_Q8_0, false>(q4_item(ndi), q4s_lds_ptr(sm), a);
                            });
                    }
                });
            }
            break;
        }
        case q4_ik2_moe_reduce_conv: {
            if (a.T <= 0 || a.E <= 0 || a.k_used <= 0 || a.x == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_reduce_conv: invalid shape");
            }
            constexpr int NT = 64;
            const size_t  gx = (size_t) ((a.E + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_ik2_moe_reduce_conv<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ik2_moe_reduce_conv<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ik2_cape_pool:
        case q4_ik2_case_skip:
        case q4_ik2_profimoe:
            throw q4::error("ik2_ext: v1243 op " + std::to_string(a.op) + " uses CUDA/HIP fast path; use portable fallback on SYCL");
        default:
            throw q4::error("ik2_ext: unknown op " + std::to_string(a.op));
    }
}

void q4s_ik2_ext_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_ik2_attn_res<512>>(q, 512, "q4k_ik2_attn_res<512>");
    q4s_check_kernel<q4s_k_ik2_loop_ctrl<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_loop_ctrl<256>");
    q4s_check_kernel<q4s_k_ik2_shortconv<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_shortconv<256>");
    q4s_check_kernel<q4s_k_ik2_head_prep<q4k_ik2_attn_nt>>(q, q4k_ik2_attn_nt, "q4k_ik2_head_prep<128>");
    q4s_check_kernel<q4s_k_ik2_attn<q4k_ik2_attn_nt>>(q, q4k_ik2_attn_nt, "q4k_ik2_attn<128>");
    q4s_check_kernel<q4s_k_ik2_sigmoid_router<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4s_ik2_sigmoid_router<256>");
    q4s_check_kernel<q4s_k_ik2_softcap_tanh<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_softcap_tanh<256>");
    q4s_check_kernel<q4s_k_ik2_head_prep_fused<q4k_ik2_attn_nt>>(q, q4k_ik2_attn_nt, "q4k_ik2_head_prep_fused<128>");
    q4s_check_kernel<q4s_k_ik2_shortconv_kv<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_shortconv_kv<256>");
    q4s_check_kernel<q4s_k_ik2_shortconv_add<64>>(q, 64, "q4k_ik2_shortconv_add<64>");
    q4s_check_kernel<q4s_k_ik2_loop_up_blend<64>>(q, 64, "q4k_ik2_loop_up_blend<64>");
    q4s_check_kernel<q4s_k_ik2_multi_norm<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_multi_norm<256>");
    q4s_check_kernel<q4s_k_ik2_loop_down<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_loop_down<256>");
    q4s_check_kernel<q4s_k_ik2_attn_projs<256, false>>(q, 256, "q4s_ik2_attn_projs<256,canon>");
    q4s_check_kernel<q4s_k_ik2_attn_projs<256, true>>(q, 256, "q4s_ik2_attn_projs<256,fast>");
    q4s_check_kernel<q4s_k_ik2_conv_rollback<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_conv_rollback<256>");
    q4s_check_kernel<q4s_k_ik2_moe_group<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4k_ik2_moe_group<256>");
    q4s_check_kernel<q4s_k_ik2_moe_up_grouped<q4k_ik2_nt, q4::T_Q8_0, false>>(q, q4k_ik2_nt,
                                                                               "q4s_ik2_moe_up_grouped<Q8_0,canon>");
    q4s_check_kernel<q4s_k_ik2_moe_up_grouped<q4k_ik2_nt, q4::T_Q8_0, true>>(q, q4k_ik2_nt,
                                                                              "q4s_ik2_moe_up_grouped<Q8_0,fast>");
    q4s_check_kernel<q4s_k_ik2_moe_down_grouped<q4k_ik2_nt, q4::T_Q8_0, false>>(q, q4k_ik2_nt,
                                                                                 "q4s_ik2_moe_down_grouped<Q8_0,canon>");
    q4s_check_kernel<q4s_k_ik2_moe_down_grouped<q4k_ik2_nt, q4::T_Q8_0, true>>(q, q4k_ik2_nt,
                                                                                "q4s_ik2_moe_down_grouped<Q8_0,fast>");
    q4s_check_kernel<q4s_k_ik2_moe_reduce_conv<64>>(q, 64, "q4k_ik2_moe_reduce_conv<64>");
    q4s_check_kernel<q4s_k_ik2_moe_up_act<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4s_ik2_moe_up_act<256>");
    q4s_check_kernel<q4s_k_ik2_moe_down_combine<q4k_ik2_nt>>(q, q4k_ik2_nt, "q4s_ik2_moe_down_combine<256>");
}
