// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_ds4.cpp - SYCL launchers for DeepSeek-V4.1-Flash (ds4_ext, all 19 ops),
// bridging the portable Q4_DEV kernel bodies of gpu/q4k_ds4.h.

#include "../gpu/q4k_ds4.h"
#include "q4s_ext.h"
#include "q4s_trig.h"
#include "q4s_xmx.h"

#include <string>

#include "q4s_dec_helpers.h"
template <int NT> class q4s_k_ds4_hc_init;
template <int NT> class q4s_k_ds4_engram_gate;
template <int NT> class q4s_k_ds4_hc_mix_split;
template <int NT> class q4s_k_ds4_hc_pre_norm;
template <int NT> class q4s_k_ds4_hc_post;
template <int NT> class q4s_k_ds4_finish_vec;
template <int NT> class q4s_k_ds4_win_ring_sync;
template <int NT> class q4s_k_ds4_compress;
template <int NT> class q4s_k_ds4_index_score;
template <int NT> class q4s_k_ds4_cand_blocks;
template <int NT> class q4s_k_ds4_index_topk;
template <int NT> class q4s_k_ds4_sparse_attn;
template <int NT> class q4s_k_ds4_moe_route;
template <int NT> class q4s_k_ds4_swiglu_clamp;
template <int NT> class q4s_k_ds4_swiglu_clamp_masked;
template <int NT> class q4s_k_ds4_accum_add;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_gu_clamp;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_gu_clamp_noslm;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_proj;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_proj_noslm;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_down;
template <int NT, uint32_t TYPE> class q4s_k_ds4_moe_down_noslm;
template <int NT> class q4s_k_ds4_swiglu_fused;
template <int NT> class q4s_k_ds4_moe_down_combine;
template <int NT> class q4s_k_ds4_engram_decode;
#if Q4_SYCL_SG == 16
template <uint32_t TYPE> class q4s_k_ds4_moe_down_sg16;
#endif

namespace {

inline size_t ds4_ceil(size_t n, size_t d) {
    return (n + d - 1u) / d;
}

template <int NT> void launch_ds4_swiglu_clamp(sycl::queue & q, const q4a_ds4 & a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    if (total == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_ds4_swiglu_clamp<NT>>(
            q4s_range(ds4_ceil(total, NT), 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ds4_swiglu_clamp_body<NT>(q4_item(ndi), a); });
    });
}

inline size_t ds4_align16(size_t n) {
    return (n + 15u) & ~(size_t) 15u;
}

inline size_t ds4_q8p2_lds(int32_t n_in) {
    if (n_in > 8192) return 0u;
    const size_t fp32_lds = ds4_align16((size_t) n_in * sizeof(float));
    const size_t nb       = (size_t) (n_in >> 5);
    const size_t q8p2_lds = ds4_align16(nb * 16u * sizeof(int)) + 2u * ds4_align16(nb * sizeof(float));
    return (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
}

// SYCL override for q4k_ds4_finish_vec_body using bit-exact FP32 q4s_cosf/q4s_sinf
// (avoids 1-ULP sycl::cos/sycl::sin drift on Intel Arc without requiring fp64 aspect).
template <int NT>
Q4_DEV void q4s_ds4_finish_vec_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4s_ds4_finish_vec_body: NT multiple of 64");
    const int32_t v = it.bx();
    if (v >= a.n_vec || a.D <= 0) return;

    int32_t dst_row      = v;
    int32_t pos_override = -1;
    if (a.comp_write != 0 && a.d_pos != nullptr) {
        const int32_t p_cur = a.d_pos[0];
        if (a.ratio <= 0 || p_cur < 0 || ((p_cur + 1) % a.ratio) != 0) return;
        const int32_t g = p_cur / a.ratio;
        if (g < 0 || g >= a.kv_cap) return;
        dst_row      = g;
        pos_override = g * a.ratio;
    }

    float * const       buf = q4_lds_take<float>(lds, (size_t) a.D);
    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const src = a.x + (size_t) v * (size_t) a.D;
    float * const       dst = a.out + (size_t) dst_row * (size_t) a.D;

    float ss = 0.0f;
    for (int32_t e = it.tid(); e < a.D; e += NT) {
        const float val = src[e];
        buf[e]          = val;
        ss              = q4_fma(val, val, ss);
    }
    q4_sync(it);

    if (a.w != nullptr) {
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.D + a.eps);
        q4_sync(it);
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            buf[e] = buf[e] * inv * a.w[e];
        }
        q4_sync(it);
    }

    if (a.rd > 0 && a.w2 != nullptr) {
        const int32_t r0    = a.D - a.rd;
        const int32_t pairs = a.rd >> 1;
        const int32_t vpp   = (a.vpp > 0) ? a.vpp : 1;
        const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
        const int32_t pos   = (pos_override >= 0) ? pos_override : (pos0 + (v / vpp) * a.pos_step);
        for (int32_t i = it.tid(); i < pairs; i += NT) {
            const float ang = (float) pos * a.w2[i];
            const float c   = q4s_cosf(ang);
            const float sn  = (a.inverse != 0) ? -q4s_sinf(ang) : q4s_sinf(ang);
            const float va  = buf[r0 + 2 * i];
            const float vb  = buf[r0 + 2 * i + 1];
            buf[r0 + 2 * i]     = q4_fma(-vb, sn, va * c);
            buf[r0 + 2 * i + 1] = q4_fma(va, sn, vb * c);
        }
        q4_sync(it);
    }

    if (a.mode != 0) {
        const int32_t g      = (a.mode == 2) ? 16 : 32;
        const int32_t ng_blk = a.D / g;
        for (int32_t bi = it.tid(); bi < ng_blk; bi += NT) {
            float * const blk = buf + (size_t) bi * (size_t) g;
            float         am  = 0.0f;
            for (int32_t j = 0; j < g; ++j) {
                const float fv = q4_fabsf(blk[j]);
                if (fv > am) am = fv;
            }
            if (a.mode == 1) {
                const float amc = (am > 1e-4f) ? am : 1e-4f;
                const float sc  = q4ds4_pow2_ceil(amc * (1.0f / 448.0f));
                for (int32_t j = 0; j < g; ++j) {
                    float qv = blk[j] / sc;
                    if (qv > 448.0f) qv = 448.0f;
                    if (qv < -448.0f) qv = -448.0f;
                    blk[j] = q4ds4_e4m3_round(qv) * sc;
                }
            } else if (a.mode == 2) {
                const float floor_a = 6.0f * 0.001953125f;
                const float amc     = (am > floor_a) ? am : floor_a;
                const float sc      = q4ds4_e4m3_round(amc / 6.0f);
                for (int32_t j = 0; j < g; ++j) {
                    float qv = (sc > 0.0f) ? (blk[j] / sc) : 0.0f;
                    if (qv > 6.0f) qv = 6.0f;
                    if (qv < -6.0f) qv = -6.0f;
                    blk[j] = q4ds4_e2m1_round(qv) * sc;
                }
            } else {
                const float floor_a = 6.0f * 1.1754943508222875e-38f;
                const float amc     = (am > floor_a) ? am : floor_a;
                const float sc      = q4ds4_pow2_ceil(amc * (1.0f / 6.0f));
                for (int32_t j = 0; j < g; ++j) {
                    float qv = blk[j] / sc;
                    if (qv > 6.0f) qv = 6.0f;
                    if (qv < -6.0f) qv = -6.0f;
                    blk[j] = q4ds4_e2m1_round(qv) * sc;
                }
            }
        }
        q4_sync(it);
    }

    if (a.kv_fmt == 3) {
        float local_amax = 0.0f;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            const float raw = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
            const float val = q4ds4_is_finite(raw) ? raw : 0.0f;
            buf[e]          = val;
            const float av  = q4_fabsf(val);
            if (av > local_amax) local_amax = av;
        }
        const float amax = q4_block_max<NT>(it, local_amax, red);
        q4_sync(it);
        const uint16_t sf16    = q4_f32_to_f16(amax * (1.0f / 127.0f));
        const float    s       = q4_f16_to_f32(sf16);
        const float    inv_s   = (s > 0.0f && q4ds4_is_finite(s)) ? (1.0f / s) : 0.0f;
        const size_t   stride  = q4ds4_idx_i8_stride(a.D);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * stride;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            float qf = (inv_s > 0.0f) ? q4x_roundf(buf[e] * inv_s) : 0.0f;
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            dst_u8[e] = (uint8_t) (int8_t) (int32_t) qf;
        }
        if (it.tid() == 0) {
            dst_u8[a.D]     = (uint8_t) (sf16 & 0xffu);
            dst_u8[a.D + 1] = (uint8_t) ((sf16 >> 8) & 0xffu);
            for (size_t p_pad = (size_t) a.D + 2u; p_pad < stride; ++p_pad) {
                dst_u8[p_pad] = 0u;
            }
        }
    } else if (a.kv_fmt == 4) {
        // MAYA_KV_MLA_FP4: NVFP4 compressed latent [0 .. D - rd) + FP16 k_pe [D - rd .. D).
        const int32_t   lat    = (a.rd > 0 && a.rd < a.D) ? (a.D - a.rd) : a.D;
        const int32_t   rpd    = (a.rd > 0 && a.rd < a.D) ? a.rd : 0;
        const size_t    rbytes = q4ds4_mla_fp4_row_bytes(a.D, a.rd);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * rbytes;
        if (a.to_bf16 != 0) {
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                buf[e] = q4ds4_bf16_round(buf[e]);
            }
            q4_sync(it);
        }
        const int32_t nb = lat >> 4;
        for (int32_t bi = it.tid(); bi < nb; bi += NT) {
            q4ds4_encode_nvfp4_block(buf + (size_t) bi * 16u, dst_u8 + (size_t) bi * 9u);
        }
        uint8_t * const kpe_u8 = dst_u8 + (size_t) nb * 9u;
        for (int32_t i = it.tid(); i < rpd; i += NT) {
            const uint16_t h  = q4_f32_to_f16(buf[lat + i]);
            kpe_u8[2 * i]     = (uint8_t) (h & 0xffu);
            kpe_u8[2 * i + 1] = (uint8_t) ((h >> 8) & 0xffu);
        }
    } else if (a.kv_fmt == 2) {
        // MAYA_KV_FP8 (MXFP8: 33B per 32 vals).
        const int32_t   nb     = a.D >> 5;
        const size_t    rbytes = (size_t) nb * 33u;
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * rbytes;
        if (a.to_bf16 != 0) {
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                buf[e] = q4ds4_bf16_round(buf[e]);
            }
            q4_sync(it);
        }
        for (int32_t bi = it.tid(); bi < nb; bi += NT) {
            q4ds4_encode_mxfp8_block(buf + (size_t) bi * 32u, dst_u8 + (size_t) bi * 33u);
        }
    } else if (a.kv_fmt == 1) {
        uint16_t * const dst16 = reinterpret_cast<uint16_t *>(a.out) + (size_t) dst_row * (size_t) a.D;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            const float val = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
            dst16[e]        = q4_f32_to_f16(val);
        }
    } else {
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            dst[e] = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
        }
    }
}

template <int NT>
Q4_DEV void q4s_ds4_swiglu_fused_body(const q4_item & it, const float * gu_buf, const int32_t * sel_in,
                                      int32_t n_expert, q4_wdesc w_g, float * out, int32_t slots, int32_t n_out,
                                      float lim) {
    const int64_t idx = (int64_t) it.bx() * NT + it.tid();
    const int64_t tot = (int64_t) slots * (int64_t) n_out;
    if (idx >= tot) return;
    const int64_t s = idx / n_out;
    const int32_t e = sel_in[s];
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
    out[idx] = gv * q4x_sigmoid(gv) * uv;
}

template <int NT>
void launch_ds4_swiglu_clamp_masked(sycl::queue & q, const float * g_buf, const float * u_buf, const int32_t * sel_in,
                                    int32_t n_expert, const q4_wdesc & w_g, const q4_wdesc & w_u, float * out,
                                    int32_t slots, int32_t n_out, float lim) {
    const size_t tot = (size_t) slots * (size_t) n_out;
    if (tot == 0u) return;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_ds4_swiglu_clamp_masked<NT>>(
            q4s_range(ds4_ceil(tot, NT), 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int64_t idx = (int64_t) it.bx() * NT + it.tid();
                if (idx >= (int64_t) tot) return;
                const int64_t s = idx / n_out;
                const int32_t e = sel_in[s];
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
                out[idx] = gv * q4x_sigmoid(gv) * uv;
            });
    });
}

template <int NT>
Q4_DEV void q4s_ds4_moe_down_combine_body(const q4_item & it, const float * lane_buf, const float * scores,
                                          const int32_t * sel_in, const float * residual, const q4_wdesc w_g,
                                          int32_t n_expert, int32_t T, int32_t top_k, int32_t n_out, float * out) {
    const int r = it.bx() * NT + it.tid();
    const int t = it.by();
    if (r >= n_out || t >= T) return;
    float acc = (residual != nullptr) ? residual[(size_t) t * (size_t) n_out + (size_t) r] : 0.0f;
    for (int j = 0; j < top_k; ++j) {
        const size_t slot = (size_t) t * (size_t) top_k + (size_t) j;
        const int    e    = sel_in[slot];
        if (e >= 0 && e < n_expert && q4d_expert(w_g, e) != nullptr) {
            acc = q4_fma(scores[slot], lane_buf[slot * (size_t) n_out + (size_t) r], acc);
        }
    }
    out[(size_t) t * (size_t) n_out + (size_t) r] = acc;
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_ds4_moe_gu_noslm_body(const q4_item & it, const q4a_ds4 a) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e     = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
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
    float                 gv    = q4_sum16(it, q4k_ds4_row_dot16<TYPE>(lane, rg, n_in, on ? n_in : 0, x_src)) * sc_g;
    float                 uv    = q4_sum16(it, q4k_ds4_row_dot16<TYPE>(lane, ru, n_in, on ? n_in : 0, x_src)) * sc_u;
    if (on && lane == 0) {
        if (a.swiglu_lim > 0.0f) {
            if (gv > a.swiglu_lim) gv = a.swiglu_lim;
            if (uv > a.swiglu_lim) uv = a.swiglu_lim;
            if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = gv * q4x_sigmoid(gv) * uv;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_ds4_moe_proj_noslm_body(const q4_item & it, const q4a_ds4 a) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const bool            grouped_in = (a.mode == 2);
    const int             e          = grouped_in ? j : a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg         = (e >= 0 && e < a.n_expert)
                                           ? (grouped_in ? (a.w_g.data + (uint64_t) e * a.w_g.expert_stride)
                                                         : q4d_expert(a.w_g, e))
                                           : nullptr;
    if (bg == nullptr) return;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const float *         x_src = grouped_in ? (a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in)
                                             : (a.x + (size_t) t * (size_t) n_in);
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const rg    = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const float           v     = q4_sum16(it, q4k_ds4_row_dot16<TYPE>(lane, rg, n_in, on ? n_in : 0, x_src)) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_ds4_moe_down_noslm_body(const q4_item & it, const q4a_ds4 a) {
    const int t = it.by();
    if (t >= a.T) return;
    const int  n_in  = a.w_g.n_in;
    const int  n_out = a.w_g.n_out;
    const int  r     = it.bx() * 16 + q4_group16(it);
    const int  lane  = q4_lane16(it);
    const bool on    = (r < n_out);
    float      acc   = (on && lane == 0 && a.x2 != nullptr) ? a.x2[(size_t) t * (size_t) n_out + (size_t) r] : 0.0f;
    for (int j = 0; j < a.top_k; ++j) {
        const int             e    = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
        const uint8_t * const bg   = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
        const float *         xsrc = a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in;
        const uint8_t * const row  = (on && bg != nullptr) ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
        const int             neff = (on && bg != nullptr) ? n_in : 0;
        const float           d    = q4_sum16(it, q4k_ds4_row_dot16<TYPE>(lane, row, n_in, neff, xsrc)) * a.w_g.scale;
        if (on && lane == 0 && bg != nullptr) {
            acc = q4_fma(a.scores[(size_t) t * (size_t) a.top_k + (size_t) j], d, acc);
        }
    }
    if (on && lane == 0) {
        a.out[(size_t) t * (size_t) n_out + (size_t) r] = acc;
    }
}

template <int NT, uint32_t TYPE> void launch_ds4_moe_gu(sycl::queue & q, const q4a_ds4 & a, int32_t n_out) {
    const size_t lds = ds4_q8p2_lds(a.w_g.n_in);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_ds4_moe_gu_clamp_noslm<NT, TYPE>>(
                q4s_range(ds4_ceil((size_t) n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_ds4_moe_gu_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_ds4_moe_gu_clamp<NT, TYPE>>(
            q4s_range(ds4_ceil((size_t) n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_ds4_moe_gu_clamp_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_ds4_moe_proj(sycl::queue & q, const q4a_ds4 & a) {
    const size_t lds = ds4_q8p2_lds(a.w_g.n_in);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_ds4_moe_proj_noslm<NT, TYPE>>(
                q4s_range(ds4_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_ds4_moe_proj_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_ds4_moe_proj<NT, TYPE>>(
            q4s_range(ds4_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.top_k, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_ds4_moe_proj_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_ds4_moe_down(sycl::queue & q, const q4a_ds4 & a) {
    const size_t lds = (a.w_g.n_in <= 8192) ? ds4_align16((size_t) a.w_g.n_in * sizeof(float)) : 0u;
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_ds4_moe_down_noslm<NT, TYPE>>(
                q4s_range(ds4_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.T, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_ds4_moe_down_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_ds4_moe_down<NT, TYPE>>(
            q4s_range(ds4_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.T, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_ds4_moe_down_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

#if Q4_SYCL_SG == 16
template <uint32_t TYPE>
inline void q4s_ds4_moe_down_sg16_body(const q4_item & it, const q4a_ds4 a) {
    const int t = it.by();
    if (t >= a.T) return;
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r0  = (it.bx() * 8 + sgi) * 2;
    if (r0 >= a.w_g.n_out) return;
    const bool has1 = (r0 + 1 < a.w_g.n_out);

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    float                 tot0 = (l16 == 0 && a.x2 != nullptr) ? a.x2[(size_t) t * (size_t) a.w_g.n_out + (size_t) r0] : 0.0f;
    float                 tot1 = (l16 == 0 && a.x2 != nullptr && has1) ? a.x2[(size_t) t * (size_t) a.w_g.n_out + (size_t) (r0 + 1)] : 0.0f;
    for (int j = 0; j < a.top_k; ++j) {
        const size_t          slot = (size_t) t * (size_t) a.top_k + (size_t) j;
        const int             e    = a.sel_in[slot];
        const uint8_t * const bg   = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
        if (bg == nullptr) continue;
        const uint8_t * row0 = bg + (uint64_t) r0 * a.w_g.row_bytes;
        const uint8_t * row1 = has1 ? (row0 + a.w_g.row_bytes) : row0;
        const float *   x    = a.x + slot * (size_t) a.w_g.n_in;
        const bool      xa16 = ((uintptr_t) x & 15u) == 0u;
        float           acc0 = 0.0f, acc1 = 0.0f;
        if constexpr (TYPE == q4::T_MXFP4) {
            q4s_dec::mxfp4_2row_dot_sg16(sg, l16, row0, row1, a.w_g.n_in, xa16, x, acc0, acc1);
        } else if constexpr (TYPE == q4::T_Q8_0) {
            q4s_dec::q8_0_2row_dot_sg16(sg, l16, row0, row1, a.w_g.n_in, xa16, x, acc0, acc1);
        }
        const float v0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>()) * a.w_g.scale;
        const float v1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) * a.w_g.scale;
        if (l16 == 0) {
            tot0 = q4_fma(a.scores[slot], v0, tot0);
            tot1 = q4_fma(a.scores[slot], v1, tot1);
        }
    }
    if (l16 == 0) {
        a.out[(size_t) t * (size_t) a.w_g.n_out + (size_t) r0] = tot0;
        if (has1) a.out[(size_t) t * (size_t) a.w_g.n_out + (size_t) (r0 + 1)] = tot1;
    }
}

template <uint32_t TYPE> void launch_ds4_moe_down_sg16(sycl::queue & q, const q4a_ds4 & a) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_ds4_moe_down_sg16<TYPE>>(
            q4s_range(ds4_ceil((size_t) a.w_g.n_out, 16u), (size_t) a.T, 1u, 128u),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) { q4s_ds4_moe_down_sg16_body<TYPE>(q4_item(ndi), a); });
    });
}
#endif

}  // namespace

void q4s_ds4_ext(sycl::queue & q, const q4a_ds4 & a, const q4s_ext_ctx * ctx) {
    constexpr int NT = q4k_ds4_nt;
    switch (a.op) {
        case q4_ds4_hc_init: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_init HC out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
            if (total == 0u) return;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_hc_init<NT>>(q4s_range(ds4_ceil(total, NT), 1u, 1u, (size_t) NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4k_ds4_hc_init_body<NT>(q4_item(ndi), a);
                                                      });
            });
            break;
        }
        case q4_ds4_engram_gate: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: engram_gate HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_red_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_engram_gate<NT>>(
                    q4s_range((size_t) a.HC, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_engram_gate_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_hc_mix_split: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_mix_split HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_hc_mix_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_hc_mix_split<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_hc_mix_split_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_hc_pre_norm: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_pre_norm HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_red_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_hc_pre_norm<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_hc_pre_norm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_hc_post: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_post HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_hc_post<NT>>(
                    q4s_range(ds4_ceil((size_t) a.HC * (size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ds4_hc_post_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_ds4_finish_vec: {
            if (a.n_vec <= 0 || a.D <= 0) return;
            if (a.rd < 0 || (a.rd & 1) != 0 || a.rd > a.D) throw q4::error("ds4_ext: finish_vec invalid rd");
            const size_t lds = q4a_ds4_finish_lds(NT, a.D);
            if (lds > (size_t) Q4_LDS_MAX || !q4s_slm_fits(q, lds)) {
                throw q4::error("ds4_ext: finish_vec exceeds dynamic SLM cap");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_finish_vec<NT>>(
                    q4s_range((size_t) a.n_vec, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_ds4_finish_vec_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_win_ring_sync: {
            if (a.win <= 0 || a.D <= 0) return;
            const int32_t rows = (a.mode == 0) ? a.win : ((a.T < a.win) ? a.T : a.win);
            if (rows <= 0) return;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_win_ring_sync<NT>>(
                    q4s_range(ds4_ceil((size_t) a.D, NT), (size_t) rows, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ds4_win_ring_sync_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_ds4_compress: {
            if (a.ratio < 1 || a.ratio > 8) throw q4::error("ds4_ext: compress ratio out of range 1..8");
            if (a.T <= 0 || a.D <= 0) return;
            const size_t lds = q4a_ds4_red_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_compress<NT>>(q4s_range(1u, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_ds4_compress_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_ds4_index_score: {
            if (a.T <= 0 || a.n_keys <= 0) return;
            if (a.IH <= 0 || a.ID <= 0 || a.ratio <= 0) throw q4::error("ds4_ext: index_score invalid geometry");
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_index_score<NT>>(
                    q4s_range(ds4_ceil((size_t) a.n_keys, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ds4_index_score_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_ds4_cand_blocks: {
            if (a.T <= 0 || a.cand_topk <= 0 || a.cand_blk <= 0) return;
            const size_t lds = q4a_ds4_topk_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_cand_blocks<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_cand_blocks_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_index_topk: {
            if (a.T <= 0 || a.top_k <= 0) return;
            const size_t lds = q4a_ds4_topk_lds(NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_index_topk<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_index_topk_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_sparse_attn: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0) return;
            const size_t lds = q4a_ds4_attn_lds(NT, a.D);
            if (lds > (size_t) Q4_LDS_MAX || !q4s_slm_fits(q, lds)) {
                throw q4::error("ds4_ext: sparse_attn exceeds dynamic SLM cap");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_sparse_attn<NT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_sparse_attn_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_moe_route: {
            if (a.T <= 0 || a.n_expert <= 0) return;
            if (a.top_k <= 0 || a.top_k > 64) throw q4::error("ds4_ext: moe_route top_k out of range 1..64");
            const size_t lds = q4a_ds4_route_lds(NT, a.n_expert);
            if (lds > (size_t) Q4_LDS_MAX || !q4s_slm_fits(q, lds)) {
                throw q4::error("ds4_ext: moe_route exceeds dynamic SLM cap");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_ds4_moe_route<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_moe_route_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_ds4_swiglu_clamp: {
            launch_ds4_swiglu_clamp<NT>(q, a);
            break;
        }
        case q4_ds4_accum_add: {
            if (a.T <= 0 || a.E <= 0) return;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_accum_add<NT>>(
                    q4s_range(ds4_ceil((size_t) a.E, NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { q4k_ds4_accum_add_body<NT>(q4_item(ndi), a); });
            });
            break;
        }
        case q4_ds4_moe_gu_clamp: {
            const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                (!fused && (a.w_g.type != a.w_u.type || a.w_u.n_in != a.w_g.n_in || a.w_u.n_out != a.w_g.n_out)) ||
                (fused && (a.w_g.n_out & 1) != 0) || !a.x || !a.sel_in || !a.out) {
                throw q4::error("ds4_ext: moe_gu_clamp invalid args");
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
                throw q4::error("ds4_ext: moe_gu_clamp extent overflow");
            }
            const bool x_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) n_out, (size_t) n_out, sizeof(float),
                                                     a.x, (size_t) a.T, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in,
                                                     sizeof(float));
            const bool sel_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_in, sel_bytes);
            const bool out_ovl = x_ovl || sel_ovl;
            if (ctx != nullptr && ctx->prompt_fast && a.mode != 0 && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                const size_t xmx_g = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_u =
                    fused ? 0u : q4s_xmx_moe_grouped_bytes(a.w_u, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_b = std::max(xmx_g, xmx_u);
                if (xmx_b > 0u) {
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
                                !q4s_ranges_overlap(buf, hdr_b, a.sel_in, sel_bytes)) {
                                uint8_t *        bp     = static_cast<uint8_t *>(buf);
                                float *          gu_buf = reinterpret_cast<float *>(bp);
                                q4s_xmx_moe_prep prep{};
                                if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_in, a.x,
                                                             a.w_g.n_in, false, gu_buf, a.w_g.n_out, bp + hdr_b,
                                                             have - hdr_b, ctx->l2_bytes, false, false, &prep, gen,
                                                             ctx->recording)) {
                                    const int32_t   sl32 = (int32_t) slots_sz;
                                    const float     lim  = a.swiglu_lim;
                                    const int32_t * si   = a.sel_in;
                                    if (sel_ovl) {
                                        int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + gu_b);
                                        q.memcpy(sel_stage, a.sel_in, sel_bytes);
                                        si = sel_stage;
                                    }
                                    const int32_t  ne  = a.n_expert;
                                    const q4_wdesc wg  = a.w_g;
                                    float *        yo  = a.out;
                                    const size_t   tot = slots_sz * (size_t) n_out;
                                    q.submit([&](sycl::handler & h) {
                                        h.parallel_for<q4s_k_ds4_swiglu_fused<NT>>(
                                            q4s_range(ds4_ceil(tot, NT), 1u, 1u, (size_t) NT),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                q4s_ds4_swiglu_fused_body<NT>(q4_item(ndi), gu_buf, si, ne, wg, yo,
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
                                !q4s_ranges_overlap(buf, hdr_b, a.sel_in, sel_bytes)) {
                                uint8_t *    bp    = static_cast<uint8_t *>(buf);
                                float *      g_buf = inplace ? a.out : reinterpret_cast<float *>(bp);
                                float *      u_buf = inplace ? reinterpret_cast<float *>(bp)
                                                             : reinterpret_cast<float *>(bp + one_b);
                                void *       x_buf = bp + hdr_b;
                                const size_t x_cap = have - hdr_b;
                                if (q4s_xmx_moe_grouped_can_run(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_in, a.x,
                                                                a.w_g.n_in, false, g_buf, n_out, x_buf, x_cap) &&
                                    q4s_xmx_moe_grouped_can_run(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_in, a.x,
                                                                a.w_u.n_in, false, u_buf, n_out, x_buf, x_cap)) {
                                    q4s_xmx_moe_prep prep{};
                                    if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_in, a.x,
                                                                 a.w_g.n_in, false, g_buf, n_out, x_buf, x_cap,
                                                                 ctx->l2_bytes, false, false, &prep, gen,
                                                                 ctx->recording) &&
                                        q4s_xmx_moe_grouped_proj(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_in, a.x,
                                                                 a.w_u.n_in, false, u_buf, n_out, x_buf, x_cap,
                                                                 ctx->l2_bytes, true, true, &prep, gen,
                                                                 ctx->recording)) {
                                        const int32_t * sel_use = a.sel_in;
                                        if (sel_ovl) {
                                            int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + out_b);
                                            q.memcpy(sel_stage, a.sel_in, sel_bytes);
                                            sel_use = sel_stage;
                                        }
                                        launch_ds4_swiglu_clamp_masked<NT>(q, g_buf, u_buf, sel_use, a.n_expert, a.w_g,
                                                                           a.w_u, a.out, (int32_t) slots_sz, n_out,
                                                                           a.swiglu_lim);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            q4a_ds4 fb        = a;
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
                    (a.sel_in != nullptr && q4s_ranges_overlap(buf, out_bytes, a.sel_in, sel_bytes))) {
                    throw q4::error("ds4_ext: moe_gu_clamp overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            switch (fb.w_g.type) {
#define Q4S_DS4_GU_CASE(T) case q4::T_##T: launch_ds4_moe_gu<NT, q4::T_##T>(q, fb, n_out); break;
                Q4_WTYPES(Q4S_DS4_GU_CASE)
#undef Q4S_DS4_GU_CASE
                default:
                    throw q4::error("ds4_ext: moe_gu_clamp unsupported weight type " + std::to_string(fb.w_g.type));
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_ds4_moe_proj: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || !a.x ||
                (a.mode != 2 && !a.sel_in) || !a.out) {
                throw q4::error("ds4_ext: moe_proj invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, x_bytes = 0u, sel_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX) {
                throw q4::error("ds4_ext: moe_proj slot count overflow");
            }
            const size_t x_rows = (a.mode == 2) ? slots_sz : (size_t) a.T;
            if (!q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes(x_rows, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in, sizeof(float), x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes)) {
                throw q4::error("ds4_ext: moe_proj extent overflow");
            }
            const bool out_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out,
                                                       sizeof(float), a.x, x_rows, (size_t) a.w_g.n_in,
                                                       (size_t) a.w_g.n_in, sizeof(float)) ||
                                 (a.sel_in != nullptr && q4s_ranges_overlap(a.out, out_bytes, a.sel_in, sel_bytes));
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr) {
                if (a.mode == 2 && !out_ovl && a.w_g.data != nullptr && a.T >= q4s_xmx_head_min_t(q)) {
                    const size_t need = q4s_xmx_head_mm_tc_bytes(a.w_g, a.top_k, a.T);
                    void *       buf  = need > 0u ? ctx->get_scratch(ctx->opaque, ctx->dev, need) : nullptr;
                    const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                            ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                            : 0u;
                    if (q4s_xmx_head_mm_tc(q, a.w_g, a.top_k, a.T, a.x, a.w_g.n_in, a.out, a.w_g.n_out, buf, have,
                                           ctx->l2_bytes)) {
                        break;
                    }
                } else if (a.mode == 1 && !out_ovl && a.T >= q4s_xmx_moe_min_t(q)) {
                    const size_t xmx_b = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                    void *       buf   = xmx_b > 0u ? ctx->get_scratch(ctx->opaque, ctx->dev, xmx_b) : nullptr;
                    const size_t have  = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                             ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                             : 0u;
                    const uint64_t gen  = (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                    q4s_xmx_moe_prep prep{};
                    if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_in, a.x, a.w_g.n_in, false,
                                                 a.out, a.w_g.n_out, buf, have, ctx->l2_bytes, false, false, &prep, gen,
                                                 ctx->recording)) {
                        break;
                    }
                }
            }
            q4a_ds4 fb        = a;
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
                    (a.sel_in != nullptr && q4s_ranges_overlap(buf, out_bytes, a.sel_in, sel_bytes))) {
                    throw q4::error("ds4_ext: moe_proj overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            switch (fb.w_g.type) {
#define Q4S_DS4_PR_CASE(T) case q4::T_##T: launch_ds4_moe_proj<NT, q4::T_##T>(q, fb); break;
                Q4_WTYPES(Q4S_DS4_PR_CASE)
#undef Q4S_DS4_PR_CASE
                default:
                    throw q4::error("ds4_ext: moe_proj unsupported weight type " + std::to_string(fb.w_g.type));
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_ds4_moe_down: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || !a.x ||
                !a.sel_in || !a.scores || !a.out) {
                throw q4::error("ds4_ext: moe_down invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, lane_bytes = 0u, x_bytes = 0u, sel_bytes = 0u, scores_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          lane_bytes) ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in, sizeof(float), x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(float), scores_bytes)) {
                throw q4::error("ds4_ext: moe_down extent overflow");
            }
            const bool res_ovl = (a.x2 != nullptr && a.x2 != a.out &&
                                  q4s_ranges_overlap(a.out, out_bytes, a.x2, out_bytes));
            const bool meta_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_in, sel_bytes) ||
                                  q4s_ranges_overlap(a.out, out_bytes, a.scores, scores_bytes) || res_ovl;
            const bool out_ovl  = meta_ovl || q4s_ranges_overlap(a.out, out_bytes, a.x, x_bytes);
            if (ctx != nullptr && ctx->prompt_fast && ctx->get_scratch != nullptr && a.T >= q4s_xmx_moe_min_t(q)) {
                size_t lane_b = 0u, out_b = 0u, hdr_b = 0u, need_b = 0u;
                const size_t xmx_b = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                if (xmx_b > 0u && q4s_checked_align256(lane_bytes, lane_b) &&
                    (!meta_ovl || q4s_checked_align256(out_bytes, out_b)) &&
                    q4s_checked_add_size(lane_b, out_b, hdr_b) && q4s_checked_add_size(hdr_b, xmx_b, need_b)) {
                    void *       buf  = ctx->get_scratch(ctx->opaque, ctx->dev, need_b);
                    const size_t have = (buf != nullptr && ctx->scratch_bytes != nullptr)
                                            ? ctx->scratch_bytes(ctx->opaque, ctx->dev)
                                            : 0u;
                    const uint64_t gen =
                        (ctx->scratch_gen != nullptr) ? ctx->scratch_gen(ctx->opaque, ctx->dev) : 0u;
                    if (buf != nullptr && have > hdr_b && !q4s_ranges_overlap(buf, hdr_b, a.out, out_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.x, x_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.sel_in, sel_bytes) &&
                        !q4s_ranges_overlap(buf, hdr_b, a.scores, scores_bytes) &&
                        (a.x2 == nullptr || !q4s_ranges_overlap(buf, hdr_b, a.x2, out_bytes))) {
                        uint8_t *        bp   = static_cast<uint8_t *>(buf);
                        float *          lbuf = reinterpret_cast<float *>(bp);
                        q4s_xmx_moe_prep prep{};
                        if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_in, a.x, a.w_g.n_in,
                                                     true, lbuf, a.w_g.n_out, bp + hdr_b, have - hdr_b, ctx->l2_bytes,
                                                     false, false, &prep, gen, ctx->recording)) {
                            const float *   sc  = a.scores;
                            const int32_t * si  = a.sel_in;
                            const float *   res = a.x2;
                            const q4_wdesc  wg  = a.w_g;
                            float *         yo  = meta_ovl ? reinterpret_cast<float *>(bp + lane_b) : a.out;
                            const int32_t   ne = a.n_expert, T = a.T, tk = a.top_k, no = a.w_g.n_out;
                            q.submit([&](sycl::handler & h) {
                                h.parallel_for<q4s_k_ds4_moe_down_combine<NT>>(
                                    q4s_range(ds4_ceil((size_t) no, (size_t) NT), (size_t) T, 1u, (size_t) NT),
                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                        q4s_ds4_moe_down_combine_body<NT>(q4_item(ndi), lbuf, sc, si, res, wg, ne, T,
                                                                          tk, no, yo);
                                    });
                            });
                            if (meta_ovl) {
                                q.memcpy(a.out, yo, out_bytes);
                            }
                            break;
                        }
                    }
                }
            }
            q4a_ds4 fb        = a;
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
                    q4s_ranges_overlap(buf, out_bytes, a.sel_in, sel_bytes) ||
                    q4s_ranges_overlap(buf, out_bytes, a.scores, scores_bytes) ||
                    (a.x2 != nullptr && q4s_ranges_overlap(buf, out_bytes, a.x2, out_bytes))) {
                    throw q4::error("ds4_ext: moe_down overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                fb.out    = stage_out;
            }
            bool did_sg16 = false;
#if Q4_SYCL_SG == 16
            if (ctx != nullptr && ctx->fast && (fb.w_g.n_in % 32) == 0) {
                if (fb.w_g.type == q4::T_MXFP4) {
                    launch_ds4_moe_down_sg16<q4::T_MXFP4>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_Q8_0) {
                    launch_ds4_moe_down_sg16<q4::T_Q8_0>(q, fb);
                    did_sg16 = true;
                }
            }
#endif
            if (!did_sg16) {
                switch (fb.w_g.type) {
#define Q4S_DS4_DN_CASE(T) case q4::T_##T: launch_ds4_moe_down<NT, q4::T_##T>(q, fb); break;
                    Q4_WTYPES(Q4S_DS4_DN_CASE)
#undef Q4S_DS4_DN_CASE
                    default:
                        throw q4::error("ds4_ext: moe_down unsupported weight type " + std::to_string(fb.w_g.type));
                }
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_ds4_engram_decode: {
            if (a.T <= 0 || a.E <= 0 || !a.out) return;
            if (a.mode != 0 && !a.raw_u8) throw q4::error("ds4_ext: engram_decode missing raw_u8");
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_ds4_engram_decode<NT>>(
                    q4s_range(ds4_ceil((size_t) a.E, (size_t) NT), (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_ds4_engram_decode_body<NT>(q4_item(ndi), nullptr, a);
                    });
            });
            break;
        }
        case q4_ds4_mxfp4_down_r2:
        case q4_ds4_sdot4_indexer:
        case q4_ds4_exl3_gemm:
        case q4_ds4_exl3_dequant:
        case q4_ds4_exl3_trellis_had128:
        case q4_ds4_exl3_trellis_mm:
        case q4_ds4_exl3_trellis_moe_t1:
        case q4_ds4_gather_rows:
        case q4_ds4_scatter_add_rows:
            throw q4::error("ds4_ext: v1243/exl3 op " + std::to_string(a.op) + " uses CUDA/HIP fast path; use portable fallback on SYCL");
        default:
            throw q4::error("ds4_ext: unknown op " + std::to_string(a.op));
    }
}

void q4s_ds4_ext_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_ds4_hc_init<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_hc_init<256>");
    q4s_check_kernel<q4s_k_ds4_engram_gate<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_engram_gate<256>");
    q4s_check_kernel<q4s_k_ds4_hc_mix_split<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_hc_mix_split<256>");
    q4s_check_kernel<q4s_k_ds4_hc_pre_norm<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_hc_pre_norm<256>");
    q4s_check_kernel<q4s_k_ds4_hc_post<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_hc_post<256>");
    q4s_check_kernel<q4s_k_ds4_finish_vec<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_finish_vec<256>");
    q4s_check_kernel<q4s_k_ds4_win_ring_sync<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_win_ring_sync<256>");
    q4s_check_kernel<q4s_k_ds4_compress<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_compress<256>");
    q4s_check_kernel<q4s_k_ds4_index_score<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_index_score<256>");
    q4s_check_kernel<q4s_k_ds4_cand_blocks<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_cand_blocks<256>");
    q4s_check_kernel<q4s_k_ds4_index_topk<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_index_topk<256>");
    q4s_check_kernel<q4s_k_ds4_sparse_attn<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_sparse_attn<256>");
    q4s_check_kernel<q4s_k_ds4_moe_route<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_moe_route<256>");
    q4s_check_kernel<q4s_k_ds4_swiglu_clamp<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_swiglu_clamp<256>");
    q4s_check_kernel<q4s_k_ds4_accum_add<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_accum_add<256>");
    q4s_check_kernel<q4s_k_ds4_engram_decode<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4k_ds4_engram_decode<256>");
    q4s_check_kernel<q4s_k_ds4_swiglu_fused<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4s_ds4_swiglu_fused<256>");
    q4s_check_kernel<q4s_k_ds4_moe_down_combine<q4k_ds4_nt>>(q, q4k_ds4_nt, "q4s_ds4_moe_down_combine<256>");
#if Q4_SYCL_SG == 16
    q4s_check_kernel<q4s_k_ds4_moe_down_sg16<q4::T_MXFP4>>(q, 128u, "q4s_ds4_moe_down_sg16<MXFP4>");
    q4s_check_kernel<q4s_k_ds4_moe_down_sg16<q4::T_Q8_0>>(q, 128u, "q4s_ds4_moe_down_sg16<Q8_0>");
#endif
}
