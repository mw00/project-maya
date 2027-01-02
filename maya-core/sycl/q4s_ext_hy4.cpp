// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_hy4.cpp - SYCL launchers for Hy4-Flash / hy_v4_flash (hy4_ext, all 21 ops),
// bridging gpu/q4k_hy4.h with an FP32-only Kahan MoE router (no fp64 aspect).

using q4g_stream_t = void *;
#include "../gpu/q4k_hy4.h"
#include "q4s_ext.h"
#include "q4s_trig.h"
#include "q4s_xmx.h"

#include <string>

#include "q4s_dec_helpers.h"
template <int NT> class q4s_k_hy4_hc_init;
template <int NT> class q4s_k_hy4_hc_pre;
template <int NT> class q4s_k_hy4_hc_post_norm;
template <int NT> class q4s_k_hy4_hc_head;
template <int NT> class q4s_k_hy4_rms_norm;
template <int NT> class q4s_k_hy4_engram_rows;
template <int NT> class q4s_k_hy4_engram_mix;
template <int NT> class q4s_k_hy4_rope_split_q;
template <int NT> class q4s_k_hy4_kv_store;
template <int NT> class q4s_k_hy4_rope_heads;
template <int NT> class q4s_k_hy4_ix_cache_append;
template <int NT> class q4s_k_hy4_ix_pool;
template <int NT> class q4s_k_hy4_ix_score;
template <int NT> class q4s_k_hy4_ix_select;
template <int NT> class q4s_k_hy4_mla_attn;
template <int NT> class q4s_k_hy4_mla_attn_fast;
template <int NT> class q4s_k_hy4_mla_attn_noslm;
template <int NT> class q4s_k_hy4_sigmoid_mul;
template <int NT> class q4s_k_hy4_swiglu_clamp;
template <int NT> class q4s_k_hy4_swiglu_clamp_masked;
template <int NT> class q4s_k_hy4_moe_route;
template <int NT> class q4s_k_hy4_accum_add;
template <int NT> class q4s_k_hy4_argmax_val;
template <int NT, uint32_t TYPE> class q4s_k_hy4_moe_gu_clamp;
template <int NT, uint32_t TYPE> class q4s_k_hy4_moe_gu_clamp_noslm;
template <int NT, uint32_t TYPE> class q4s_k_hy4_head_mm;
template <int NT, uint32_t TYPE> class q4s_k_hy4_head_mm_noslm;
#if Q4_SYCL_SG == 16
template <uint32_t TYPE, int TC> class q4s_k_hy4_head_mm_sg16;
template <uint32_t TYPE> class q4s_k_hy4_moe_gu_clamp_sg16;
class q4s_k_hy4_mla_attn_sg16;
#endif

namespace {

// Exact FP32 RoPE pair rotation (0 ULP vs libm cosf/sinf, zero fp64 aspect).
Q4_DEV void q4s_hy4_rope_pair(float & a, float & b, float pos, int pair_idx, int n_rot, float log_base) {
    const float freq  = q4x_expf((-2.0f * (float) pair_idx / (float) n_rot) * log_base);
    const float theta = pos * freq;
    const float c     = q4s_cosf(theta);
    const float s     = q4s_sinf(theta);
    const float x0    = a;
    const float x1    = b;
    a                 = x0 * c - x1 * s;
    b                 = x0 * s + x1 * c;
}

template <int NT>
Q4_DEV void q4s_hy4_rope_split_q_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int     half  = a.ROT / 2;
    const int64_t total = (int64_t) a.T * a.H * half;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || half <= 0) return;
    const int p    = (int) (idx % half);
    const int th   = (int) (idx / half);
    const int t    = th / a.H;
    const int h    = th % a.H;
    const int nope = a.KM - a.ROT;
    const int kr   = a.KL + a.ROT;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;

    const float * const qsrc = a.x + ((size_t) t * a.H + h) * a.KM + nope + 2 * p;
    float               v0   = qsrc[0];
    float               v1   = qsrc[1];
    q4s_hy4_rope_pair(v0, v1, (float) (pos0 + t), p, a.ROT, a.rope_log_base);
    float * const qdst = a.out + ((size_t) t * a.H + h) * kr + a.KL + 2 * p;
    qdst[0]            = v0;
    qdst[1]            = v1;
}

template <int NT>
Q4_DEV void q4s_hy4_kv_store_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.KL <= 0 || a.ROT < 2) return;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int pos  = pos0 + t;
    if (pos < 0 || pos >= a.kv_cap) return;
    const int tid = it.tid();
    const int kr  = a.KL + a.ROT;

    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const src = a.x + (size_t) t * kr;

    float ss = 0.0f;
    for (int d = tid; d < a.KL; d += NT) {
        const float v = src[d];
        ss += v * v;
    }
    ss             = q4_block_sum16<NT>(it, ss, red);
    const float r  = 1.0f / q4_sqrtf(ss / (float) a.KL + a.eps);
    const int half = a.ROT / 2;
    if (a.kv_fmt == 3) {
        q4_sync(it);
        const bool split_scales = ((kr & 3) == 0);
        float      local_amax_l = 0.0f;
        float      local_amax_r = 0.0f;
        for (int d = tid; d < a.KL; d += NT) {
            const float val = src[d] * r * a.w[d];
            const float av  = q4_fabsf(val);
            if (av > local_amax_l) local_amax_l = av;
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4s_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            const float a0 = q4_fabsf(v0);
            const float a1 = q4_fabsf(v1);
            if (split_scales) {
                if (a0 > local_amax_r) local_amax_r = a0;
                if (a1 > local_amax_r) local_amax_r = a1;
            } else {
                if (a0 > local_amax_l) local_amax_l = a0;
                if (a1 > local_amax_l) local_amax_l = a1;
            }
        }
        const float amax_l = q4_block_max<NT>(it, local_amax_l, red);
        q4_sync(it);
        const float amax_r = split_scales ? q4_block_max<NT>(it, local_amax_r, red) : amax_l;
        if (split_scales) q4_sync(it);
        const uint16_t  sf16_l = q4_f32_to_f16(amax_l * (1.0f / 127.0f));
        const uint16_t  sf16_r = split_scales ? q4_f32_to_f16(amax_r * (1.0f / 127.0f)) : sf16_l;
        const float     sl     = q4_f16_to_f32(sf16_l);
        const float     sr     = q4_f16_to_f32(sf16_r);
        const float     inv_sl = (sl > 0.0f && sl == sl) ? (1.0f / sl) : 0.0f;
        const float     inv_sr = (sr > 0.0f && sr == sr) ? (1.0f / sr) : 0.0f;
        const size_t    stride = q4hy4_q8_stride(kr);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.state) + (size_t) pos * stride;
        for (int d = tid; d < a.KL; d += NT) {
            const float val = src[d] * r * a.w[d];
            float       qf  = (inv_sl > 0.0f) ? q4x_roundf(val * inv_sl) : 0.0f;
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            dst_u8[d] = (uint8_t) (int8_t) (int32_t) qf;
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4s_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            float q0 = (inv_sr > 0.0f) ? q4x_roundf(v0 * inv_sr) : 0.0f;
            float q1 = (inv_sr > 0.0f) ? q4x_roundf(v1 * inv_sr) : 0.0f;
            if (q0 > 127.0f) q0 = 127.0f;
            if (q0 < -127.0f) q0 = -127.0f;
            if (q1 > 127.0f) q1 = 127.0f;
            if (q1 < -127.0f) q1 = -127.0f;
            dst_u8[a.KL + 2 * p]     = (uint8_t) (int8_t) (int32_t) q0;
            dst_u8[a.KL + 2 * p + 1] = (uint8_t) (int8_t) (int32_t) q1;
        }
        if (tid == 0) {
            dst_u8[kr]     = (uint8_t) (sf16_l & 0xffu);
            dst_u8[kr + 1] = (uint8_t) ((sf16_l >> 8) & 0xffu);
            if (split_scales) {
                dst_u8[kr + 2] = (uint8_t) (sf16_r & 0xffu);
                dst_u8[kr + 3] = (uint8_t) ((sf16_r >> 8) & 0xffu);
            } else {
                for (size_t pp = (size_t) kr + 2u; pp < stride; ++pp) {
                    dst_u8[pp] = 0u;
                }
            }
        }
    } else if (a.kv_fmt == 1) {
        uint16_t * const dst16 = reinterpret_cast<uint16_t *>(a.state) + (size_t) pos * kr;
        for (int d = tid; d < a.KL; d += NT) {
            dst16[d] = q4_f32_to_f16(src[d] * r * a.w[d]);
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4s_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            dst16[a.KL + 2 * p]     = q4_f32_to_f16(v0);
            dst16[a.KL + 2 * p + 1] = q4_f32_to_f16(v1);
        }
    } else {
        float * const dst = a.state + (size_t) pos * kr;
        for (int d = tid; d < a.KL; d += NT) {
            dst[d] = src[d] * r * a.w[d];
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4s_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            dst[a.KL + 2 * p]     = v0;
            dst[a.KL + 2 * p + 1] = v1;
        }
    }
}

template <int NT>
Q4_DEV void q4s_hy4_rope_heads_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int     half  = a.ROT / 2;
    const int64_t total = (int64_t) a.T * a.IH * half;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || half <= 0 || a.ID < a.ROT) return;
    const int p    = (int) (idx % half);
    const int th   = (int) (idx / half);
    const int t    = th / a.IH;
    const int h    = th % a.IH;
    const int off  = a.ID - a.ROT;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;

    float * const ptr = a.out + ((size_t) t * a.IH + h) * a.ID + off + 2 * p;
    float         v0  = ptr[0];
    float         v1  = ptr[1];
    q4s_hy4_rope_pair(v0, v1, (float) (pos0 + t), p, a.ROT, a.rope_log_base);
    ptr[0]            = v0;
    ptr[1]            = v1;
}

template <int NT>
Q4_DEV void q4s_hy4_ix_pool_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int gi = it.bx();
    if (a.ID <= 0 || a.KPOOL < 2 || a.KPOOL > 16 || a.ID < a.ROT) return;
    int g = 0;
    if (a.d_pos != nullptr) {
        const int64_t pos0 = (int64_t) a.d_pos[0];
        if (pos0 < 0) return;
        const int64_t t_cnt = a.T > 0 ? (int64_t) a.T : 1;
        const int64_t g0    = pos0 / (int64_t) a.KPOOL;
        const int64_t g1    = (pos0 + t_cnt) / (int64_t) a.KPOOL;
        if ((int64_t) gi >= (g1 - g0)) return;
        const int64_t g64 = g0 + (int64_t) gi;
        if (g64 < 0 || (g64 + 1) * (int64_t) a.KPOOL > (int64_t) a.kv_cap) return;
        g = (int) g64;
    } else {
        if (gi >= a.n_pools) return;
        const int64_t g64 = (int64_t) a.g0 + (int64_t) gi;
        if (g64 < 0 || (g64 + 1) * (int64_t) a.KPOOL > (int64_t) a.kv_cap) return;
        g = (int) g64;
    }
    const int tid = it.tid();
    const int D   = a.ID;
    const int KP  = a.KPOOL;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const sv  = q4_lds_take<float>(lds, (size_t) D);

    float ss = 0.0f;
    for (int c = tid; c < D; c += NT) {
        float lg[16];
        float mx = -FLT_MAX;
        for (int k = 0; k < KP; ++k) {
            const int   p = g * KP + k;
            const float v = (p >= 0 && p < a.kv_cap)
                                ? (a.state[(size_t) p * (2 * D) + D + c] + a.x[(size_t) k * D + c])
                                : -1e38f;
            lg[k]         = v;
            if (v > mx) mx = v;
        }
        float den = 0.0f, num = 0.0f;
        for (int k = 0; k < KP; ++k) {
            const int   p  = g * KP + k;
            const float e  = q4x_expf(lg[k] - mx);
            den           += e;
            const float iv = (p >= 0 && p < a.kv_cap) ? a.state[(size_t) p * (2 * D) + c] : 0.0f;
            num            = q4_fma(e, iv, num);
        }
        const float val = (den > 0.0f) ? (num / den) : 0.0f;
        sv[c]           = val;
        ss += val * val;
    }
    ss            = q4_block_sum16<NT>(it, ss, red);
    const float r = 1.0f / q4_sqrtf(ss / (float) D + a.eps);
    for (int c = tid; c < D; c += NT) {
        sv[c] = sv[c] * r * a.w[c];
    }
    q4_sync(it);

    const int nope = D - a.ROT;
    const int half = a.ROT / 2;
    for (int p = tid; p < half; p += NT) {
        float v0 = sv[nope + 2 * p];
        float v1 = sv[nope + 2 * p + 1];
        q4s_hy4_rope_pair(v0, v1, (float) (g * KP), p, a.ROT, a.rope_log_base);
        sv[nope + 2 * p]     = v0;
        sv[nope + 2 * p + 1] = v1;
    }
    q4_sync(it);

    float * const dst = a.state2 + (size_t) g * D;
    for (int c = tid; c < D; c += NT) {
        dst[c] = sv[c];
    }
}

// FP32-only (Kahan-compensated) Hy4 MoE router with zero fp64 aspect usage.
template <int NT>
Q4_DEV void q4s_hy4_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 256) return;
    const int NE   = a.n_expert;
    const int K    = a.top_k;
    const int take = K < NE ? K : NE;
    const int tid  = it.tid();

    float * const   red_s    = q4_lds_take<float>(lds, (size_t) NT);
    float * const   red_p    = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * const red_i    = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * const picked   = q4_lds_take<int32_t>(lds, (size_t) K);
    float * const   picked_p = q4_lds_take<float>(lds, (size_t) K);

    const float * const lr = a.x + (size_t) t * NE;
    for (int r = 0; r < take; ++r) {
        float best_s = -FLT_MAX;
        float best_p = 0.0f;
        int   best_e = -1;
        for (int e = tid; e < NE; e += NT) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (picked[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float lv = lr[e];
            const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
            const float bv = (a.w != nullptr && a.w[e] == a.w[e]) ? a.w[e] : 0.0f;
            float       sv = pv + bv;
            if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
            if (best_e < 0 || sv > best_s || (sv == best_s && e < best_e)) {
                best_s = sv;
                best_p = pv;
                best_e = e;
            }
        }
        red_s[tid] = best_s;
        red_p[tid] = best_p;
        red_i[tid] = best_e;
        q4_sync(it);
        for (int stride = NT / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float   os = red_s[tid + stride];
                const float   op = red_p[tid + stride];
                const int32_t oe = red_i[tid + stride];
                const float   cs = red_s[tid];
                const int32_t ce = red_i[tid];
                if (oe >= 0 && (ce < 0 || os > cs || (os == cs && oe < ce))) {
                    red_s[tid] = os;
                    red_p[tid] = op;
                    red_i[tid] = oe;
                }
            }
            q4_sync(it);
        }
        if (tid == 0) {
            const int32_t pick = (red_i[0] >= 0 && red_i[0] < NE) ? red_i[0] : 0;
            picked[r]          = pick;
            picked_p[r]        = (red_i[0] >= 0 && red_i[0] < NE) ? red_p[0] : 0.0f;
        }
        q4_sync(it);
    }

    if (tid == 0) {
        float sum  = 0.0f;
        float comp = 0.0f;
        for (int r = 0; r < take; ++r) {
            const float y  = picked_p[r] - comp;
            const float tt = sum + y;
            comp           = (tt - sum) - y;
            sum            = tt;
        }
        const float den = a.norm_w ? (sum > 6.103515625e-5f ? sum : 6.103515625e-5f) : 1.0f;

        int32_t * const ids_out = a.sel_idx + (size_t) t * K;
        float * const   w_out   = a.out + (size_t) t * K;
        for (int r = 0; r < K; ++r) {
            if (r < take) {
                ids_out[r] = picked[r];
                w_out[r]   = (picked_p[r] / den) * a.routed_scale;
            } else {
                ids_out[r] = 0;
                w_out[r]   = 0.0f;
            }
        }
    }
}

#if Q4_SYCL_SG == 16
// Zero-inner-barrier 8-subgroup (NT=128, SG=16) split-KV MLA attention for Arc B580 (KL=512, ROT<=64,
// kv_fmt in {0:F32, 1:F16, 3:Q8}): stages Q[576] in SLM (2.3 KiB), splits KV across 8 sub-groups using
// hardware sub-group reductions (0 workgroup barriers in KV loop) with coalesced 32-bit Q8/F16 loads,
// and merges in fixed ascending sub-group order 0..7 (bit-identical across T=1 and T=2..16).
constexpr size_t q4s_hy4_mla_sg16_lds_bytes = (576u + 16u + 8u * 128u) * sizeof(float);

inline void q4s_hy4_mla_attn_sg16_splitkv_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.KL != 512 || a.KM <= 0 || a.ROT < 0 || a.ROT > 64) return;
    const int tid = it.tid();
    const int sgi = tid >> 4;   // 0..7
    const int l16 = tid & 15;   // 0..15
    const int KR  = 512 + a.ROT;
    const sycl::sub_group sg = it.ndi.get_sub_group();

    float * const sm_q = q4_lds_take<float>(lds, 576u);
    float * const sm_m = q4_lds_take<float>(lds, 8u);
    float * const sm_l = q4_lds_take<float>(lds, 8u);
    float * const sm_o = q4_lds_take<float>(lds, 8u * 128u);

    const float * const qh = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) KR;
    for (int d = tid; d < 576; d += 128) {
        sm_q[d] = (d < KR) ? qh[d] : 0.0f;
    }
    q4_sync(it);

    float acc[32];
    Q4_UNROLL
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    int64_t lo = 0;
    int64_t nk = 0;
    q4hy4_mla_active_span(a, t, lo, nk);

    float mw    = -FLT_MAX;
    float lw    = 0.0f;
    bool  has_m = false;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    const bool             q8_split  = ((KR & 3) == 0);

    for (int64_t idx = (int64_t) sgi; idx < nk; idx += 8) {
        const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) idx]
                                        : (lo + idx);
        if (j < 0 || j >= (int64_t) a.kv_cap) {
            continue;
        }
        float dot_p = 0.0f;
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
            const uint32_t sf_pack =
                (l16 == 0)
                    ? ((uint32_t) krow8[KR] | ((uint32_t) krow8[KR + 1] << 8) |
                       (q8_split ? (((uint32_t) krow8[KR + 2] << 16) | ((uint32_t) krow8[KR + 3] << 24)) : 0u))
                    : 0u;
            const uint32_t sfb   = sycl::select_from_group(sg, sf_pack, 0);
            const uint16_t sf16l = (uint16_t) (sfb & 0xffffu);
            const uint16_t sf16r = q8_split ? (uint16_t) (sfb >> 16) : sf16l;
            const float    rsc_l = q4_f16_to_f32(sf16l);
            const float    rsc_r = q4_f16_to_f32(sf16r);
            uint32_t       kq[8];
            Q4_UNROLL
            for (int seg = 0; seg < 8; ++seg) {
                const int d = seg * 64 + l16 * 4;
                kq[seg]     = q4d_le32(krow8 + d);
                const float k0 = (float) (int) (int8_t) (kq[seg] & 0xffu) * rsc_l;
                const float k1 = (float) (int) (int8_t) ((kq[seg] >> 8) & 0xffu) * rsc_l;
                const float k2 = (float) (int) (int8_t) ((kq[seg] >> 16) & 0xffu) * rsc_l;
                const float k3 = (float) (int) (int8_t) (kq[seg] >> 24) * rsc_l;
                dot_p = q4_fma(sm_q[d + 0], k0,
                        q4_fma(sm_q[d + 1], k1,
                        q4_fma(sm_q[d + 2], k2,
                        q4_fma(sm_q[d + 3], k3, dot_p))));
            }
            for (int r = l16; r < a.ROT; r += 16) {
                dot_p = q4_fma(sm_q[512 + r], (float) (int) (int8_t) krow8[512 + r] * rsc_r, dot_p);
            }
            const float score = sycl::reduce_over_group(sg, dot_p, sycl::plus<float>()) * scale;
            if (!q4k_hy4_isfinite(score)) continue;
            float alpha = 1.0f;
            float w_j   = 0.0f;
            if (!has_m) {
                mw = score; lw = 1.0f; has_m = true; alpha = 0.0f; w_j = 1.0f;
            } else if (score > mw) {
                alpha = q4x_expf(mw - score); mw = score; lw = lw * alpha + 1.0f; w_j = 1.0f;
            } else {
                w_j = q4x_expf(score - mw); lw += w_j;
            }
            const float w_sc = w_j * rsc_l;
            Q4_UNROLL
            for (int seg = 0; seg < 8; ++seg) {
                const uint32_t w4 = kq[seg];
                acc[seg * 4 + 0] = q4_fma(w_sc, (float) (int) (int8_t) (w4 & 0xffu), acc[seg * 4 + 0] * alpha);
                acc[seg * 4 + 1] = q4_fma(w_sc, (float) (int) (int8_t) ((w4 >> 8) & 0xffu), acc[seg * 4 + 1] * alpha);
                acc[seg * 4 + 2] = q4_fma(w_sc, (float) (int) (int8_t) ((w4 >> 16) & 0xffu), acc[seg * 4 + 2] * alpha);
                acc[seg * 4 + 3] = q4_fma(w_sc, (float) (int) (int8_t) (w4 >> 24), acc[seg * 4 + 3] * alpha);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * (size_t) KR;
            uint32_t               kh[16];
            Q4_UNROLL
            for (int seg = 0; seg < 8; ++seg) {
                const int d     = seg * 64 + l16 * 4;
                const uint32_t p0 = (uint32_t) krow16[d + 0] | ((uint32_t) krow16[d + 1] << 16);
                const uint32_t p1 = (uint32_t) krow16[d + 2] | ((uint32_t) krow16[d + 3] << 16);
                kh[seg * 2 + 0] = p0;
                kh[seg * 2 + 1] = p1;
                dot_p = q4_fma(sm_q[d + 0], q4_f16_to_f32((uint16_t) (p0 & 0xffffu)),
                        q4_fma(sm_q[d + 1], q4_f16_to_f32((uint16_t) (p0 >> 16)),
                        q4_fma(sm_q[d + 2], q4_f16_to_f32((uint16_t) (p1 & 0xffffu)),
                        q4_fma(sm_q[d + 3], q4_f16_to_f32((uint16_t) (p1 >> 16)), dot_p))));
            }
            for (int r = l16; r < a.ROT; r += 16) {
                dot_p = q4_fma(sm_q[512 + r], q4_f16_to_f32(krow16[512 + r]), dot_p);
            }
            const float score = sycl::reduce_over_group(sg, dot_p, sycl::plus<float>()) * scale;
            if (!q4k_hy4_isfinite(score)) continue;
            float alpha = 1.0f;
            float w_j   = 0.0f;
            if (!has_m) {
                mw = score; lw = 1.0f; has_m = true; alpha = 0.0f; w_j = 1.0f;
            } else if (score > mw) {
                alpha = q4x_expf(mw - score); mw = score; lw = lw * alpha + 1.0f; w_j = 1.0f;
            } else {
                w_j = q4x_expf(score - mw); lw += w_j;
            }
            Q4_UNROLL
            for (int seg = 0; seg < 8; ++seg) {
                const uint32_t p0 = kh[seg * 2 + 0];
                const uint32_t p1 = kh[seg * 2 + 1];
                acc[seg * 4 + 0] = q4_fma(w_j, q4_f16_to_f32((uint16_t) (p0 & 0xffffu)), acc[seg * 4 + 0] * alpha);
                acc[seg * 4 + 1] = q4_fma(w_j, q4_f16_to_f32((uint16_t) (p0 >> 16)), acc[seg * 4 + 1] * alpha);
                acc[seg * 4 + 2] = q4_fma(w_j, q4_f16_to_f32((uint16_t) (p1 & 0xffffu)), acc[seg * 4 + 2] * alpha);
                acc[seg * 4 + 3] = q4_fma(w_j, q4_f16_to_f32((uint16_t) (p1 >> 16)), acc[seg * 4 + 3] * alpha);
            }
        } else {
            const float * const krow = a.state + (size_t) j * (size_t) KR;
            float               kv[32];
            Q4_UNROLL
            for (int seg = 0; seg < 8; ++seg) {
                const int d = seg * 64 + l16 * 4;
                kv[seg * 4 + 0] = krow[d + 0];
                kv[seg * 4 + 1] = krow[d + 1];
                kv[seg * 4 + 2] = krow[d + 2];
                kv[seg * 4 + 3] = krow[d + 3];
                dot_p = q4_fma(sm_q[d + 0], kv[seg * 4 + 0],
                        q4_fma(sm_q[d + 1], kv[seg * 4 + 1],
                        q4_fma(sm_q[d + 2], kv[seg * 4 + 2],
                        q4_fma(sm_q[d + 3], kv[seg * 4 + 3], dot_p))));
            }
            for (int r = l16; r < a.ROT; r += 16) {
                dot_p = q4_fma(sm_q[512 + r], krow[512 + r], dot_p);
            }
            const float score = sycl::reduce_over_group(sg, dot_p, sycl::plus<float>()) * scale;
            if (!q4k_hy4_isfinite(score)) continue;
            float alpha = 1.0f;
            float w_j   = 0.0f;
            if (!has_m) {
                mw = score; lw = 1.0f; has_m = true; alpha = 0.0f; w_j = 1.0f;
            } else if (score > mw) {
                alpha = q4x_expf(mw - score); mw = score; lw = lw * alpha + 1.0f; w_j = 1.0f;
            } else {
                w_j = q4x_expf(score - mw); lw += w_j;
            }
            Q4_UNROLL
            for (int i = 0; i < 32; ++i) {
                acc[i] = q4_fma(w_j, kv[i], acc[i] * alpha);
            }
        }
    }

    if (l16 == 0) {
        sm_m[sgi] = has_m ? mw : -FLT_MAX;
        sm_l[sgi] = has_m ? lw : 0.0f;
    }
    q4_sync(it);

    const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
    bool  g_has_m = has_sink;
    float g_m     = has_sink ? a.w[h] : -FLT_MAX;
    Q4_UNROLL
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f && (!g_has_m || sm_m[w] > g_m)) {
            g_m     = sm_m[w];
            g_has_m = true;
        }
    }
    float g_l = (has_sink && g_has_m) ? q4x_expf(a.w[h] - g_m) : 0.0f;
    float wsc[8];
    Q4_UNROLL
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f && g_has_m) {
            wsc[w] = q4x_expf(sm_m[w] - g_m);
            g_l += sm_l[w] * wsc[w];
        } else {
            wsc[w] = 0.0f;
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float * const oh  = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;

    // 4-pass chunked merge (128 dims/pass = 2 segments of 64 dims).
    Q4_UNROLL
    for (int pass = 0; pass < 4; ++pass) {
        const int s0 = pass * 2;
        const int lo0 = l16 * 4;
        sm_o[sgi * 128 + lo0 + 0]      = acc[s0 * 4 + 0];
        sm_o[sgi * 128 + lo0 + 1]      = acc[s0 * 4 + 1];
        sm_o[sgi * 128 + lo0 + 2]      = acc[s0 * 4 + 2];
        sm_o[sgi * 128 + lo0 + 3]      = acc[s0 * 4 + 3];
        sm_o[sgi * 128 + 64 + lo0 + 0] = acc[(s0 + 1) * 4 + 0];
        sm_o[sgi * 128 + 64 + lo0 + 1] = acc[(s0 + 1) * 4 + 1];
        sm_o[sgi * 128 + 64 + lo0 + 2] = acc[(s0 + 1) * 4 + 2];
        sm_o[sgi * 128 + 64 + lo0 + 3] = acc[(s0 + 1) * 4 + 3];
        q4_sync(it);
        float sum = 0.0f;
        Q4_UNROLL
        for (int w = 0; w < 8; ++w) {
            sum = q4_fma(wsc[w], sm_o[w * 128 + tid], sum);
        }
        oh[pass * 128 + tid] = sum * inv_l;
        if (pass < 3) q4_sync(it);
    }
}
#endif

// Clean-room SYCL register-resident single-barrier MLA attention for Arc B580 (KL=512, ROT<=64, F32 or F16 KV):
// keeps q and output accumulators in registers (zero q global re-reads, zero KV double-reads, zero SLM acc traffic),
// uses 2x16-float ping-pong reduction SLM (128 B total, works under tight #1927 SLM caps), exact sequential softmax.
template <int NT>
Q4_DEV void q4s_hy4_mla_attn_fast_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4s_hy4_mla_attn_fast_body: NT is 256");
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.KL != 512 || a.KM <= 0 || a.ROT > 64) return;
    const int tid = it.tid();
    const int KR  = 512 + a.ROT;

    const float * const qh = a.x + ((size_t) t * a.H + h) * KR;
    const float         q0 = qh[tid];
    const float         q1 = qh[tid + 256];
    const float         qr = (tid < a.ROT) ? qh[512 + tid] : 0.0f;
    float               a0 = 0.0f;
    float               a1 = 0.0f;

    float * const red_base = q4_lds_take<float>(lds, 64u);
    const float   scale    = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    bool          has_m    = (a.w != nullptr);
    float         m        = has_m ? a.w[h] : -FLT_MAX;
    float         denom    = has_m ? 1.0f : 0.0f;

    int64_t lo = 0;
    int64_t nk = 0;
    q4hy4_mla_active_span(a, t, lo, nk);

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    int                    step      = 0;
    for (int64_t idx = 0; idx < nk; ++idx) {
        const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * a.ldk + (size_t) idx] : (lo + idx);
        if (j < 0 || j >= (int64_t) a.kv_cap) {
            continue;
        }
        float k0 = 0.0f;
        float k1 = 0.0f;
        float kr = 0.0f;
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const float           rsc_l  = q4_f16_to_f32(sf16_l);
            k0                           = (float) (int) (int8_t) krow8[tid] * rsc_l;
            k1                           = (float) (int) (int8_t) krow8[tid + 256] * rsc_l;
            if (tid < a.ROT) {
                const uint16_t sf16_r =
                    ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
                kr = (float) (int) (int8_t) krow8[512 + tid] * q4_f16_to_f32(sf16_r);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
            k0                            = q4_f16_to_f32(krow16[tid]);
            k1                            = q4_f16_to_f32(krow16[tid + 256]);
            if (tid < a.ROT) {
                kr = q4_f16_to_f32(krow16[512 + tid]);
            }
        } else {
            const float * const krow = a.state + (size_t) j * KR;
            k0                       = krow[tid];
            k1                       = krow[tid + 256];
            if (tid < a.ROT) {
                kr = krow[512 + tid];
            }
        }
        float dot_p = q4_fma(q0, k0, 0.0f);
        dot_p       = q4_fma(q1, k1, dot_p);
        if (tid < a.ROT) {
            dot_p = q4_fma(qr, kr, dot_p);
        }
        float * const red_i = red_base + (size_t) (step & 1) * 32u;
        ++step;
        const float   score = q4_block_sum16<NT>(it, dot_p, red_i) * scale;
        float         alpha = 1.0f;
        float         w_j   = 0.0f;
        if (!has_m) {
            m     = score;
            denom = 1.0f;
            has_m = true;
            alpha = 0.0f;
            w_j   = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            w_j   = 1.0f;
        } else {
            w_j = q4x_expf(score - m);
            denom += w_j;
        }
        a0 = q4_fma(w_j, k0, a0 * alpha);
        a1 = q4_fma(w_j, k1, a1 * alpha);
    }

    float * const oh    = a.out + ((size_t) t * a.H + h) * 512;
    const float   inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    oh[tid]             = a0 * inv_d;
    oh[tid + 256]       = a1 * inv_d;
}

// Tight-SLM fallback (#1927) for arbitrary KL when KL floats do not fit in device SLM cap.
template <int NT>
Q4_DEV void q4s_hy4_mla_attn_noslm_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.KL <= 0 || a.KM <= 0) return;
    const int tid = it.tid();
    const int KL  = a.KL;
    const int KR  = KL + a.ROT;

    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const qh  = a.x + ((size_t) t * a.H + h) * KR;
    float * const       oh  = a.out + ((size_t) t * a.H + h) * KL;
    for (int d = tid; d < KL; d += NT) {
        oh[d] = 0.0f;
    }
    q4_sync(it);

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    bool        has_m = (a.w != nullptr);
    float       m     = has_m ? a.w[h] : -FLT_MAX;
    float       denom = has_m ? 1.0f : 0.0f;

    int64_t lo = 0;
    int64_t nk = 0;
    q4hy4_mla_active_span(a, t, lo, nk);

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    for (int64_t idx = 0; idx < nk; ++idx) {
        const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * a.ldk + (size_t) idx] : (lo + idx);
        if (j < 0 || j >= (int64_t) a.kv_cap) {
            continue;
        }
        float dot_p = 0.0f;
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const uint16_t        sf16_r =
                ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
            const float rsc_l = q4_f16_to_f32(sf16_l);
            const float rsc_r = q4_f16_to_f32(sf16_r);
            for (int d = tid; d < KR; d += NT) {
                const float rsc = (d < KL) ? rsc_l : rsc_r;
                dot_p           = q4_fma(qh[d], (float) (int) (int8_t) krow8[d] * rsc, dot_p);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
            for (int d = tid; d < KR; d += NT) {
                dot_p = q4_fma(qh[d], q4_f16_to_f32(krow16[d]), dot_p);
            }
        } else {
            const float * const krow = a.state + (size_t) j * KR;
            for (int d = tid; d < KR; d += NT) {
                dot_p = q4_fma(qh[d], krow[d], dot_p);
            }
        }
        const float score = q4_block_sum16<NT>(it, dot_p, red) * scale;
        float       alpha = 1.0f;
        float       w_j   = 0.0f;
        if (!has_m) {
            m     = score;
            denom = 1.0f;
            has_m = true;
            alpha = 0.0f;
            w_j   = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            w_j   = 1.0f;
        } else {
            w_j = q4x_expf(score - m);
            denom += w_j;
        }
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const float           rsc_l  = q4_f16_to_f32(sf16_l);
            for (int d = tid; d < KL; d += NT) {
                oh[d] = q4_fma(w_j, (float) (int) (int8_t) krow8[d] * rsc_l, oh[d] * alpha);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
            for (int d = tid; d < KL; d += NT) {
                oh[d] = q4_fma(w_j, q4_f16_to_f32(krow16[d]), oh[d] * alpha);
            }
        } else {
            const float * const krow = a.state + (size_t) j * KR;
            for (int d = tid; d < KL; d += NT) {
                oh[d] = q4_fma(w_j, krow[d], oh[d] * alpha);
            }
        }
        q4_sync(it);
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = tid; d < KL; d += NT) {
        oh[d] = oh[d] * inv_d;
    }
}

// Per-row (max_val, local_argmax + pos0) with finite-aware lower-index tie-breaking (matches q4k_hy4_argmax_val_body).
template <int NT>
Q4_DEV void q4s_hy4_argmax_val_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4s_hy4_argmax_val_body: NT must be 256");
    const int t = it.bx();
    if (t >= a.T || a.E <= 0) return;
    const int           tid = it.tid();
    const int           n   = a.E;
    const float * const row = a.x + (size_t) t * (size_t) n;

    float   best_v  = -FLT_MAX;
    int32_t best_i  = 0x7fffffff;
    bool    has_v   = false;
    int32_t non_fin = 0;
    for (int i = tid; i < n; i += NT) {
        const float v = row[i];
        if (!(v == v) || v > FLT_MAX || v < -FLT_MAX) {
            non_fin = 1;
        } else if (!has_v || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_v  = true;
        }
    }
    if (!has_v) {
        best_v = -FLT_MAX;
        best_i = 0x7fffffff;
    }

    float * const   red_v  = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * const red_i  = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * const red_nf = q4_lds_take<int32_t>(lds, (size_t) NT);
    red_v[tid]             = best_v;
    red_i[tid]             = best_i;
    red_nf[tid]            = non_fin;
    q4_sync(it);

    for (int stride = NT / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float   ov  = red_v[tid + stride];
            const int32_t oi  = red_i[tid + stride];
            const int32_t onf = red_nf[tid + stride];
            red_nf[tid] |= onf;
            if (ov > red_v[tid] || (ov == red_v[tid] && oi < red_i[tid])) {
                red_v[tid] = ov;
                red_i[tid] = oi;
            }
        }
        q4_sync(it);
    }

    if (tid == 0) {
        if (red_nf[0] != 0 || red_i[0] == 0x7fffffff) {
            a.out[t]     = NAN;
            a.sel_idx[t] = -1;
        } else {
            a.out[t]     = red_v[0];
            a.sel_idx[t] = red_i[0] + a.pos0;
        }
    }
}

// Zero-SLM streaming fallbacks (#1927) for tight-SLM devices on moe_gu_clamp and head_mm.
template <int NT, uint32_t TYPE>
Q4_DEV void q4s_hy4_moe_gu_noslm_body(const q4_item & it, const q4a_hy4 a) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e  = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const float *         x_src = a.x + (size_t) t * (size_t) n_in;
    const int             r     = it.bx() * 16 + q4_group16(it);
    const int             lane  = q4_lane16(it);
    const bool            on    = (r < n_out);
    const uint8_t * const rg    = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru    = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;
    float                 gv    = q4_sum16(it, q4k_hy4_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src)) * a.w_g.scale;
    float                 uv    = q4_sum16(it, q4k_hy4_row_dot16<TYPE>(lane, ru, on ? n_in : 0, x_src)) * a.w_u.scale;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            gv = fminf(gv, a.clamp_limit);
            uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4s_hy4_head_mm_noslm_body(const q4_item & it, const q4a_hy4 a) {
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
    const float           v     = q4_sum16(it, q4k_hy4_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src)) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

#if Q4_SYCL_SG == 16
// Coalesced zero-SLM SG=16 multi-token (TC=1,2,4,8) per-head decode/verify projection for Hy4.1 / DFly2.1
// k_b (Q8_0) and v_b (Q6_K): reads each weight block ONCE across up to TC tokens (4-5x bandwidth reduction on
// DFly2.1 verify windows). 8 rows/WG (128 threads, 1 SG per row, zero barriers, zero SLM).
template <uint32_t TYPE, int TC>
inline void q4s_hy4_head_mm_sg16_body(const q4_item & it, const q4a_hy4 a, int32_t t0) {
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
        const int nb     = a.w_g.n_in / 256;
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

template <uint32_t TYPE, int TC> void launch_hy4_head_mm_sg16_tc(sycl::queue & q, const q4a_hy4 & a, int32_t t0) {
    const size_t gx = (TYPE == q4::T_Q8_0 && TC == 1) ? (size_t) ((a.w_g.n_out + 15) / 16)
                                                      : (size_t) ((a.w_g.n_out + 7) / 8);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hy4_head_mm_sg16<TYPE, TC>>(
            q4s_range(gx, (size_t) a.H, 1u, 128u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                q4s_hy4_head_mm_sg16_body<TYPE, TC>(q4_item(ndi), a, t0);
            });
    });
}

template <uint32_t TYPE> void launch_hy4_head_mm_sg16(sycl::queue & q, const q4a_hy4 & a) {
    const int32_t step = (TYPE == q4::T_Q8_0) ? 4 : 8;
    for (int32_t t0 = 0; t0 < a.T; t0 += step) {
        const int32_t rem = a.T - t0;
        if (rem <= 1) {
            launch_hy4_head_mm_sg16_tc<TYPE, 1>(q, a, t0);
        } else if (rem <= 2) {
            launch_hy4_head_mm_sg16_tc<TYPE, 2>(q, a, t0);
        } else if (rem <= 4 || step == 4) {
            launch_hy4_head_mm_sg16_tc<TYPE, 4>(q, a, t0);
        } else {
            launch_hy4_head_mm_sg16_tc<TYPE, 8>(q, a, t0);
        }
    }
}

// Fast SG=16 SLM-LUT + SLM-X fused gate+up+clamped-SwiGLU for Hy4.1 routed experts (T = 1..15 decode & DFly2.1
// verify): 32 rows/WG (4 rows/SG x 8 SGs, 128 threads), stages X once in SLM when n_in <= 4096 (32x fewer global X
// reads), and uses coalesced SG=16 2-row simultaneous gate+up dots across all 12 production quant types.
inline size_t hy4_gu_sg16_lut_lds(uint32_t type) {
    if (type == q4::T_IQ2_XXS) return 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    if (type == q4::T_IQ2_XS) return 512u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    if (type == q4::T_IQ2_S) return 1024u * sizeof(uint64_t);
    if (type == q4::T_IQ3_XXS) return 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    if (type == q4::T_IQ3_S) return 512u * sizeof(uint32_t);
    if (type == q4::T_IQ1_S || type == q4::T_IQ1_M) return 2048u * sizeof(uint32_t);
    return 0u;
}

inline float hy4_iq2_dot8(uint64_t grid, uint32_t signs, const float * xp) {
    float s = (q4d_byte(grid, 0) * q4d_sign(signs, 0)) * xp[0];
    s       = q4_fma(q4d_byte(grid, 1) * q4d_sign(signs, 1), xp[1], s);
    s       = q4_fma(q4d_byte(grid, 2) * q4d_sign(signs, 2), xp[2], s);
    s       = q4_fma(q4d_byte(grid, 3) * q4d_sign(signs, 3), xp[3], s);
    s       = q4_fma(q4d_byte(grid, 4) * q4d_sign(signs, 4), xp[4], s);
    s       = q4_fma(q4d_byte(grid, 5) * q4d_sign(signs, 5), xp[5], s);
    s       = q4_fma(q4d_byte(grid, 6) * q4d_sign(signs, 6), xp[6], s);
    s       = q4_fma(q4d_byte(grid, 7) * q4d_sign(signs, 7), xp[7], s);
    return s;
}

template <uint32_t TYPE>
inline void q4s_hy4_moe_gu_clamp_sg16_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a,
                                           bool use_slm_x) {
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e  = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int  tid     = it.tid();
    uint64_t * sm_iq2  = nullptr;
    uint32_t * sm_iq3  = nullptr;
    uint32_t * sm_sgn  = nullptr;
    size_t     lut_off = 0u;
    bool       need_sync = false;
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2  = reinterpret_cast<uint64_t *>(lds);
        sm_sgn  = reinterpret_cast<uint32_t *>(sm_iq2 + 256);
        lut_off = 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
        for (int i = tid; i < 256; i += 128) sm_iq2[i] = mq::grids.twoRows256[i];
        sm_sgn[tid] = mq::signs.evenMask[tid];
        need_sync   = true;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2  = reinterpret_cast<uint64_t *>(lds);
        sm_sgn  = reinterpret_cast<uint32_t *>(sm_iq2 + 512);
        lut_off = 512u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
        for (int i = tid; i < 512; i += 128) sm_iq2[i] = mq::grids.twoRows512[i];
        sm_sgn[tid] = mq::signs.evenMask[tid];
        need_sync   = true;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        sm_iq2  = reinterpret_cast<uint64_t *>(lds);
        lut_off = 1024u * sizeof(uint64_t);
        for (int i = tid; i < 1024; i += 128) sm_iq2[i] = mq::grids.twoRows1024[i];
        need_sync = true;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        sm_iq3  = reinterpret_cast<uint32_t *>(lds);
        sm_sgn  = sm_iq3 + 256;
        lut_off = 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
        for (int i = tid; i < 256; i += 128) sm_iq3[i] = mq::grids.threeRows256[i];
        sm_sgn[tid] = mq::signs.evenMask[tid];
        need_sync   = true;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        sm_iq3  = reinterpret_cast<uint32_t *>(lds);
        lut_off = 512u * sizeof(uint32_t);
        for (int i = tid; i < 512; i += 128) sm_iq3[i] = mq::grids.threeRows512[i];
        need_sync = true;
    }
    (void) sm_iq2;
    (void) sm_iq3;
    (void) sm_sgn;

    const float * const x_glob = a.x + (size_t) t * (size_t) a.w_g.n_in;
    const float *       x      = x_glob;
    if (use_slm_x) {
        const size_t  x_off = (lut_off + 15u) & ~size_t(15u);
        float * const sm_x  = reinterpret_cast<float *>(lds + x_off);
        for (int d = tid; d < a.w_g.n_in; d += 128) {
            sm_x[d] = x_glob[d];
        }
        x         = sm_x;
        need_sync = true;
    }
    if (need_sync) {
        q4_sync(it);
    }

    const int             sgi  = tid >> 4;
    const int             l16  = tid & 15;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = use_slm_x || (((uintptr_t) x & 15u) == 0u);
    const int             r0   = (it.bx() * 8 + sgi) * 4;

    for (int dr = 0; dr < 4; ++dr) {
        const int r = r0 + dr;
        if (r >= a.w_g.n_out) break;
        const uint8_t * rg = bg + (uint64_t) r * a.w_g.row_bytes;
        const uint8_t * ru = bu + (uint64_t) r * a.w_u.row_bytes;
        float           ag = 0.0f;
        float           au = 0.0f;

        if constexpr (TYPE == q4::T_IQ2_XXS) {
            q4s_dec::iq2_xxs_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, sm_iq2, sm_sgn, x, ag, au);
        } else if constexpr (TYPE == q4::T_Q8_0) {
            q4s_dec::q8_0_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_MXFP4) {
            q4s_dec::mxfp4_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_NVFP4) {
            q4s_dec::nvfp4_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_Q4_K) {
            q4s_dec::q4_k_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_Q5_K) {
            q4s_dec::q5_k_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_Q6_K) {
            q4s_dec::q6_k_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_IQ4_XS) {
            q4s_dec::iq4_xs_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, x, ag, au);
        } else if constexpr (TYPE == q4::T_IQ2_S) {
            q4s_dec::iq2_s_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, sm_iq2, x, ag, au);
        } else if constexpr (TYPE == q4::T_IQ3_XXS) {
            q4s_dec::iq3_xxs_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, sm_iq3, sm_sgn, x, ag, au);
        } else if constexpr (TYPE == q4::T_IQ3_S) {
            q4s_dec::iq3_s_2row_dot_sg16(sg, l16, rg, ru, a.w_g.n_in, xa16, sm_iq3, x, ag, au);
        } else if constexpr (TYPE == q4::T_IQ2_XS) {
            const int nb = a.w_g.n_in >> 8;
            const int ib = l16 >> 1;
            const int l0 = (l16 & 1) * 2;
            const int rr = l0 >> 1;
            for (int sb = 0; sb < nb; ++sb) {
                const float *   xp   = x + sb * 256 + l16 * 16;
                const uint8_t * bg_b = rg + (uint64_t) sb * 74u;
                const uint32_t  dg_h = (l16 == 0) ? q4d_le16(bg_b) : 0u;
                const float     dg   = q4d_f16((uint16_t) sycl::select_from_group(sg, dg_h, 0));
                const uint32_t  scg  = ((uint32_t) bg_b[66 + ib] >> (4 * rr)) & 15u;
                const float     dbg  = dg * (0.5f + (float) scg) * 0.25f;
                const uint32_t  qg0  = q4d_le16(bg_b + 2 + 2 * (4 * ib + l0));
                const uint32_t  qg1  = q4d_le16(bg_b + 2 + 2 * (4 * ib + l0 + 1));
                ag                   = q4_fma(
                    dbg,
                    hy4_iq2_dot8(sm_iq2[qg0 & 511u], sm_sgn[qg0 >> 9], xp) +
                        hy4_iq2_dot8(sm_iq2[qg1 & 511u], sm_sgn[qg1 >> 9], xp + 8),
                    ag);

                const uint8_t * bu_b = ru + (uint64_t) sb * 74u;
                const uint32_t  du_h = (l16 == 0) ? q4d_le16(bu_b) : 0u;
                const float     du   = q4d_f16((uint16_t) sycl::select_from_group(sg, du_h, 0));
                const uint32_t  scu  = ((uint32_t) bu_b[66 + ib] >> (4 * rr)) & 15u;
                const float     dbu  = du * (0.5f + (float) scu) * 0.25f;
                const uint32_t  qu0  = q4d_le16(bu_b + 2 + 2 * (4 * ib + l0));
                const uint32_t  qu1  = q4d_le16(bu_b + 2 + 2 * (4 * ib + l0 + 1));
                au                   = q4_fma(
                    dbu,
                    hy4_iq2_dot8(sm_iq2[qu0 & 511u], sm_sgn[qu0 >> 9], xp) +
                        hy4_iq2_dot8(sm_iq2[qu1 & 511u], sm_sgn[qu1 >> 9], xp + 8),
                    au);
            }
        }

        float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>()) * a.w_g.scale;
        float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>()) * a.w_u.scale;
        if (l16 == 0) {
            if (a.clamp_limit > 0.0f) {
                gv = fminf(gv, a.clamp_limit);
                uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
            }
            a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) a.w_g.n_out + (size_t) r] =
                q4x_silu(gv) * uv;
        }
    }
}

template <uint32_t TYPE> void launch_hy4_moe_gu_sg16(sycl::queue & q, const q4a_hy4 & a) {
    const size_t gx      = (size_t) ((a.w_g.n_out + 31) / 32);
    const size_t lut_lds = hy4_gu_sg16_lut_lds(TYPE);
    const size_t x_off   = (lut_lds + 15u) & ~size_t(15u);
    const size_t x_bytes = (a.w_g.n_in <= 4096) ? ((size_t) a.w_g.n_in * sizeof(float)) : 0u;
    const bool   use_slm = (x_bytes > 0u) && q4s_slm_fits(q, x_off + x_bytes);
    const size_t lds     = use_slm ? (x_off + x_bytes) : lut_lds;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_hy4_moe_gu_clamp_sg16<TYPE>>(
            q4s_range(gx, (size_t) a.top_k, (size_t) a.T, 128u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                q4s_hy4_moe_gu_clamp_sg16_body<TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a, use_slm);
            });
    });
}
#endif

template <int NT> void launch_hy4_swiglu_clamp(sycl::queue & q, const q4a_hy4 & a) {
    const int64_t total = (int64_t) a.T * a.E;
    const size_t  gx    = (size_t) ((total + NT - 1) / NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_hy4_swiglu_clamp<NT>>(
            q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_hy4_swiglu_clamp_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT>
void launch_hy4_swiglu_clamp_masked(sycl::queue & q, const float * g_buf, const float * u_buf, const int32_t * sel_idx,
                                    int32_t n_expert, const q4_wdesc & w_g, const q4_wdesc & w_u, float * out,
                                    int32_t slots, int32_t n_out, float lim) {
    const int64_t total = (int64_t) slots * (int64_t) n_out;
    const size_t  gx    = (size_t) ((total + NT - 1) / NT);
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hy4_swiglu_clamp_masked<NT>>(
            q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                const q4_item it(ndi);
                const int64_t idx = (int64_t) it.bx() * NT + it.tid();
                if (idx >= total) return;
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

template <int NT, uint32_t TYPE> void launch_hy4_moe_gu(sycl::queue & q, const q4a_hy4 & a) {
    const size_t lds = (a.w_g.n_in <= 2048) ? q4a_lds_step(0u, (size_t) a.w_g.n_in * sizeof(float)) : 0u;
    const size_t gx  = (size_t) ((a.w_g.n_out + 15) / 16);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_hy4_moe_gu_clamp_noslm<NT, TYPE>>(
                q4s_range(gx, (size_t) a.top_k, (size_t) a.T, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_hy4_moe_gu_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_hy4_moe_gu_clamp<NT, TYPE>>(
            q4s_range(gx, (size_t) a.top_k, (size_t) a.T, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_hy4_moe_gu_clamp_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

template <int NT, uint32_t TYPE> void launch_hy4_head_mm(sycl::queue & q, const q4a_hy4 & a) {
    const size_t lds = (a.w_g.n_in <= 2048) ? q4a_lds_step(0u, (size_t) a.w_g.n_in * sizeof(float)) : 0u;
    const size_t gx  = (size_t) ((a.w_g.n_out + 15) / 16);
    if (lds > 0u && !q4s_slm_fits(q, lds)) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_hy4_head_mm_noslm<NT, TYPE>>(
                q4s_range(gx, (size_t) a.H, (size_t) a.T, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                    q4s_hy4_head_mm_noslm_body<NT, TYPE>(q4_item(ndi), a);
                });
        });
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_hy4_head_mm<NT, TYPE>>(
            q4s_range(gx, (size_t) a.H, (size_t) a.T, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_hy4_head_mm_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(sm), a);
            });
    });
}

}  // namespace

void q4s_hy4_ext(sycl::queue & q, const q4a_hy4 & a, const q4s_ext_ctx * ctx) {
    constexpr int NT = q4k_hy4_nt;
    if (a.T <= 0 && a.op != q4_hy4_ix_pool) {
        throw q4::error("hy4_ext: T must be positive");
    }
    const size_t red_lds = q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(NT) * sizeof(float));
    switch (a.op) {
        case q4_hy4_hc_init: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: hc_init invalid args (HC in 1..8, E > 0)");
            }
            const int64_t total = (int64_t) a.T * a.HC * a.E;
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_hc_init<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4k_hy4_hc_init_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
            });
            break;
        }
        case q4_hy4_hc_pre: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.x3 || !a.x4 || !a.out || !a.out2) {
                throw q4::error("hy4_ext: hc_pre invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_hc_pre<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                         q4k_hy4_hc_pre_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                     });
            });
            break;
        }
        case q4_hy4_hc_post_norm: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.out) {
                throw q4::error("hy4_ext: hc_post_norm invalid args");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(red_lds), h);
                h.parallel_for<q4s_k_hy4_hc_post_norm<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_hc_post_norm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_hc_head: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.x3 || !a.x4 || !a.out) {
                throw q4::error("hy4_ext: hc_head invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_hc_head<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4k_hy4_hc_head_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
            });
            break;
        }
        case q4_hy4_rms_norm: {
            if (a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: rms_norm invalid args");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(red_lds), h);
                h.parallel_for<q4s_k_hy4_rms_norm<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_hy4_rms_norm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_hy4_engram_rows: {
            if (a.cols <= 0 || a.eg_dim <= 0 || !a.raw_u8 || !a.x || !a.w || !a.out) {
                throw q4::error("hy4_ext: engram_rows invalid args");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(red_lds), h);
                h.parallel_for<q4s_k_hy4_engram_rows<NT>>(
                    q4s_range((size_t) a.cols, (size_t) a.T, 1u, (size_t) NT),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_engram_rows_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_engram_mix: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.x3 || !a.x4 || !a.x5 || !a.w || !a.out) {
                throw q4::error("hy4_ext: engram_mix invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_engram_mix<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_engram_mix_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_rope_split_q: {
            if (a.H <= 0 || a.KM <= a.ROT || a.KL <= 0 || a.ROT < 2 || (a.ROT & 1) != 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: rope_split_q invalid args");
            }
            const int64_t total = (int64_t) a.T * a.H * (a.ROT / 2);
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_rope_split_q<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_hy4_rope_split_q_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_kv_store: {
            if (a.KL <= 0 || a.ROT < 2 || (a.ROT & 1) != 0 || a.kv_cap <= 0 ||
                (a.d_pos == nullptr && (a.pos0 < 0 || a.pos0 + a.T > a.kv_cap)) || !a.x || !a.w || !a.state) {
                throw q4::error("hy4_ext: kv_store invalid args or cache overflow");
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(red_lds), h);
                h.parallel_for<q4s_k_hy4_kv_store<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4s_hy4_kv_store_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_hy4_rope_heads: {
            if (a.IH <= 0 || a.ID < a.ROT || a.ROT < 2 || (a.ROT & 1) != 0 || !a.out) {
                throw q4::error("hy4_ext: rope_heads invalid args");
            }
            const int64_t total = (int64_t) a.T * a.IH * (a.ROT / 2);
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_rope_heads<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_hy4_rope_heads_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_ix_cache_append: {
            if (a.ID <= 0 || a.kv_cap <= 0 || (a.d_pos == nullptr && (a.pos0 < 0 || a.pos0 + a.T > a.kv_cap)) ||
                !a.x || !a.x2 || !a.state) {
                throw q4::error("hy4_ext: ix_cache_append invalid args or cache overflow");
            }
            const int64_t total = (int64_t) a.T * a.ID;
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_ix_cache_append<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_ix_cache_append_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_ix_pool: {
            if (a.ID <= 0 || a.ID < a.ROT || a.ROT < 2 || (a.ROT & 1) != 0 || a.KPOOL < 2 || a.KPOOL > 16 ||
                (a.d_pos == nullptr && a.g0 < 0) || !a.state || !a.state2 || !a.x || !a.w) {
                throw q4::error("hy4_ext: ix_pool invalid args");
            }
            const int tc = (a.T > 1) ? a.T : 1;
            const int np = (a.d_pos != nullptr) ? ((tc + a.KPOOL - 1) / a.KPOOL) : a.n_pools;
            if (np <= 0) break;
            const size_t lds = q4a_lds_step(red_lds, (size_t) a.ID * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_ix_pool<NT>>(q4s_range((size_t) np, 1u, 1u, (size_t) NT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                          q4s_hy4_ix_pool_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
            });
            break;
        }
        case q4_hy4_ix_score: {
            if (a.n_pools <= 0) break;
            if (a.IH <= 0 || a.ID <= 0 || a.KPOOL < 2 || !a.x || !a.x2 || !a.state2 || !a.scores) {
                throw q4::error("hy4_ext: ix_score invalid args");
            }
            const size_t gx = (size_t) ((a.n_pools + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_ix_score<NT>>(q4s_range(gx, (size_t) a.T, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_hy4_ix_score_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                       });
            });
            break;
        }
        case q4_hy4_ix_select: {
            if (a.KPOOL < 2 || a.top_pools < 0 || a.ldk <= 0 || !a.sel_idx || !a.sel_nk) {
                throw q4::error("hy4_ext: ix_select invalid args");
            }
            constexpr int SNT = 64;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_ix_select<SNT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) SNT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(SNT) {
                        q4k_hy4_ix_select_body<SNT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_mla_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KL <= 0 || a.KM <= 0 || a.ROT < 0 || a.kv_cap <= 0 || !a.x || !a.state ||
                !a.out) {
                throw q4::error("hy4_ext: mla_attn invalid args");
            }
            if (a.kv_fmt != 0 && a.kv_fmt != 1 && a.kv_fmt != 3) {
                throw q4::error("hy4_ext: mla_attn unsupported kv_fmt " + std::to_string(a.kv_fmt));
            }
            const int64_t kr64 = (int64_t) a.KL + (int64_t) a.ROT;
            if (kr64 <= 0 || kr64 > (int64_t) INT32_MAX - 4) {
                throw q4::error("hy4_ext: mla_attn KL + ROT out of range");
            }
            if (a.kv_fmt == 3) {
                const bool split_scales = ((kr64 & 3) == 0);
                if (q4hy4_q8_stride((int32_t) kr64) < (size_t) kr64 + (split_scales ? 4u : 2u)) {
                    throw q4::error("hy4_ext: mla_attn invalid Q8 KV stride");
                }
                if ((split_scales || a.ROT > 0) && (a.ROT < 2 || (a.ROT & 1) != 0)) {
                    throw q4::error("hy4_ext: mla_attn Q8 split layout requires even ROT >= 2");
                }
            }
            if (a.mode == 1) {
                if (!a.sel_idx || !a.sel_nk || a.ldk <= 0) {
                    throw q4::error("hy4_ext: mla_attn indexed mode requires sel_idx/sel_nk");
                }
            } else if (a.mode == 2) {
                const int64_t end_pos = (int64_t) a.pos0 + (int64_t) a.T;
                if (a.g0 < 0 || (a.d_pos == nullptr && (a.pos0 < 0 || end_pos > (int64_t) a.kv_cap))) {
                    throw q4::error("hy4_ext: mla_attn invalid active range for mode 2");
                }
            } else if (a.mode == 0) {
                const int64_t end_pos = (int64_t) a.pos0 + (int64_t) a.T;
                if (a.d_pos == nullptr && (a.pos0 < 0 || end_pos > (int64_t) a.kv_cap)) {
                    throw q4::error("hy4_ext: mla_attn invalid active range");
                }
            } else {
                throw q4::error("hy4_ext: mla_attn unsupported mode " + std::to_string(a.mode));
            }
#if Q4_SYCL_SG == 16
            if (a.KL == 512 && a.ROT <= 64 && q4s_slm_fits(q, q4s_hy4_mla_sg16_lds_bytes)) {
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(q4s_hy4_mla_sg16_lds_bytes), h);
                    h.parallel_for<q4s_k_hy4_mla_attn_sg16>(
                        q4s_range((size_t) a.H, (size_t) a.T, 1u, 128u),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(128) {
                            q4s_hy4_mla_attn_sg16_splitkv_body(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                break;
            }
#endif
            const size_t fl = q4a_lds_step(0u, 64u * sizeof(float));
            if (a.KL == 512 && a.ROT <= 64 && q4s_slm_fits(q, fl)) {
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(fl), h);
                    h.parallel_for<q4s_k_hy4_mla_attn_fast<NT>>(
                        q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4s_hy4_mla_attn_fast_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                break;
            }
            const size_t lds = q4a_lds_step(red_lds, (size_t) a.KL * sizeof(float));
            if (!q4s_slm_fits(q, lds)) {
                if (!q4s_slm_fits(q, red_lds)) {
                    throw q4::error("hy4_ext: mla_attn reduction SLM exceeds device cap");
                }
                q.submit([&](sycl::handler & h) {
                    q4s_lds_acc sm(q4s_lds_size(red_lds), h);
                    h.parallel_for<q4s_k_hy4_mla_attn_noslm<NT>>(
                        q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT),
                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                            q4s_hy4_mla_attn_noslm_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                        });
                });
                break;
            }
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_mla_attn<NT>>(
                    q4s_range((size_t) a.H, (size_t) a.T, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_mla_attn_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_sigmoid_mul: {
            if (a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: sigmoid_mul invalid args");
            }
            const int64_t total = (int64_t) a.T * a.E;
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_sigmoid_mul<NT>>(
                    q4s_range(gx, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4k_hy4_sigmoid_mul_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_swiglu_clamp: {
            if (a.E <= 0 || !a.x || !a.x2 || !a.out) {
                throw q4::error("hy4_ext: swiglu_clamp invalid args");
            }
            launch_hy4_swiglu_clamp<NT>(q, a);
            break;
        }
        case q4_hy4_moe_route: {
            if (a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 256 || !a.x || !a.sel_idx || !a.out) {
                throw q4::error("hy4_ext: moe_route invalid args (top_k in 1..256)");
            }
            size_t lds = q4a_lds_step(0u, (size_t) NT * sizeof(float));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(float));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(int32_t));
            lds        = q4a_lds_step(lds, (size_t) a.top_k * sizeof(int32_t));
            lds        = q4a_lds_step(lds, (size_t) a.top_k * sizeof(float));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_moe_route<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4s_hy4_moe_route_body<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                       a);
                                                        });
            });
            break;
        }
        case q4_hy4_accum_add: {
            if (a.E <= 0 || !a.x || !a.out || (a.mode == 1 && (!a.x2 || a.slot < 0 || a.slot >= a.top_k))) {
                throw q4::error("hy4_ext: accum_add invalid args");
            }
            const int64_t total = (int64_t) a.T * a.E;
            const size_t  gx    = (size_t) ((total + NT - 1) / NT);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(0u), h);
                h.parallel_for<q4s_k_hy4_accum_add<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_hy4_accum_add_body<NT>(q4_item(ndi), q4s_lds_ptr(sm),
                                                                                       a);
                                                        });
            });
            break;
        }
        case q4_hy4_moe_gu_clamp: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                a.w_g.type != a.w_u.type || a.w_u.n_in != a.w_g.n_in || a.w_u.n_out != a.w_g.n_out || !a.x ||
                !a.sel_idx || !a.out) {
                throw q4::error("hy4_ext: moe_gu_clamp invalid args");
            }
            size_t slots_sz = 0u, out_bytes = 0u, x_bytes = 0u, sel_bytes = 0u;
            if (!q4s_checked_mul_size((size_t) a.T, (size_t) a.top_k, slots_sz) || slots_sz == 0u ||
                slots_sz > (size_t) INT32_MAX ||
                !q4s_checked_matrix_bytes(slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out, sizeof(float),
                                          out_bytes) ||
                !q4s_checked_matrix_bytes((size_t) a.T, (size_t) a.w_g.n_in, (size_t) a.w_g.n_in, sizeof(float),
                                          x_bytes) ||
                !q4s_checked_mul_size(slots_sz, sizeof(int32_t), sel_bytes)) {
                throw q4::error("hy4_ext: moe_gu_clamp extent overflow");
            }
            const bool x_ovl = q4s_matrix_2d_overlap(a.out, slots_sz, (size_t) a.w_g.n_out, (size_t) a.w_g.n_out,
                                                     sizeof(float), a.x, (size_t) a.T, (size_t) a.w_g.n_in,
                                                     (size_t) a.w_g.n_in, sizeof(float));
            const bool sel_ovl = q4s_ranges_overlap(a.out, out_bytes, a.sel_idx, sel_bytes);
            const bool out_ovl = x_ovl || sel_ovl;
            if (ctx != nullptr && ctx->prompt_fast && a.mode != 0 && ctx->get_scratch != nullptr &&
                a.T >= q4s_xmx_moe_min_t(q)) {
                size_t one_b = 0u, out_b = 0u, sel_b = 0u, hdr_b = 0u, need_b = 0u;
                const size_t xmx_g   = q4s_xmx_moe_grouped_bytes(a.w_g, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_u   = q4s_xmx_moe_grouped_bytes(a.w_u, a.n_expert, a.T, a.top_k, ctx->l2_bytes, &q);
                const size_t xmx_b   = std::max(xmx_g, xmx_u);
                const bool   inplace = !out_ovl;
                if (xmx_b > 0u && q4s_checked_align256(out_bytes, one_b) &&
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
                        if (q4s_xmx_moe_grouped_can_run(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x, a.w_g.n_in,
                                                        false, g_buf, a.w_g.n_out, x_buf, x_cap) &&
                            q4s_xmx_moe_grouped_can_run(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_idx, a.x, a.w_u.n_in,
                                                        false, u_buf, a.w_u.n_out, x_buf, x_cap)) {
                            q4s_xmx_moe_prep prep{};
                            if (q4s_xmx_moe_grouped_proj(q, a.w_g, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                         a.w_g.n_in, false, g_buf, a.w_g.n_out, x_buf, x_cap,
                                                         ctx->l2_bytes, false, false, &prep, gen, ctx->recording) &&
                                q4s_xmx_moe_grouped_proj(q, a.w_u, a.n_expert, a.T, a.top_k, a.sel_idx, a.x,
                                                         a.w_u.n_in, false, u_buf, a.w_u.n_out, x_buf, x_cap,
                                                         ctx->l2_bytes, true, true, &prep, gen, ctx->recording)) {
                                // N0.1: Copy selectors to disjoint scratch before masked activation writes to a.out.
                                const int32_t * sel_use = a.sel_idx;
                                if (sel_ovl) {
                                    int32_t * sel_stage = reinterpret_cast<int32_t *>(bp + out_b);
                                    q.memcpy(sel_stage, a.sel_idx, sel_bytes);
                                    sel_use = sel_stage;
                                }
                                launch_hy4_swiglu_clamp_masked<NT>(q, g_buf, u_buf, sel_use, a.n_expert, a.w_g, a.w_u,
                                                                   a.out, (int32_t) slots_sz, a.w_g.n_out,
                                                                   a.clamp_limit);
                                break;
                            }
                        }
                    }
                }
            }
            // Protect SG16 and canonical fallbacks against overlapping X/sel/out before dispatching.
            q4a_hy4 fb        = a;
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
                    q4s_ranges_overlap(buf, out_bytes, a.sel_idx, sel_bytes)) {
                    throw q4::error("hy4_ext: moe_gu_clamp overlapping input/output requires disjoint scratch");
                }
                stage_out = static_cast<float *>(buf);
                q.memcpy(stage_out, a.out, out_bytes);
                fb.out = stage_out;
            }
            bool did_sg16 = false;
#if Q4_SYCL_SG == 16
            if (fb.mode != 0) {
                if (fb.w_g.type == q4::T_IQ2_XXS && (fb.w_g.n_in % 256) == 0 &&
                    q4s_slm_fits(q, hy4_gu_sg16_lut_lds(q4::T_IQ2_XXS))) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ2_XXS>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_IQ2_XS && (fb.w_g.n_in % 256) == 0 &&
                           q4s_slm_fits(q, hy4_gu_sg16_lut_lds(q4::T_IQ2_XS))) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ2_XS>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_IQ2_S && (fb.w_g.n_in % 256) == 0 &&
                           q4s_slm_fits(q, hy4_gu_sg16_lut_lds(q4::T_IQ2_S))) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ2_S>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_IQ3_XXS && (fb.w_g.n_in % 256) == 0 &&
                           q4s_slm_fits(q, hy4_gu_sg16_lut_lds(q4::T_IQ3_XXS))) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ3_XXS>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_IQ3_S && (fb.w_g.n_in % 256) == 0 &&
                           q4s_slm_fits(q, hy4_gu_sg16_lut_lds(q4::T_IQ3_S))) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ3_S>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_IQ4_XS && (fb.w_g.n_in % 256) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_IQ4_XS>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_Q4_K && (fb.w_g.n_in % 256) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_Q4_K>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_Q5_K && (fb.w_g.n_in % 256) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_Q5_K>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_Q6_K && (fb.w_g.n_in % 256) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_Q6_K>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_Q8_0 && (fb.w_g.n_in % 32) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_Q8_0>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_MXFP4 && (fb.w_g.n_in % 32) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_MXFP4>(q, fb);
                    did_sg16 = true;
                } else if (fb.w_g.type == q4::T_NVFP4 && (fb.w_g.n_in % 64) == 0) {
                    launch_hy4_moe_gu_sg16<q4::T_NVFP4>(q, fb);
                    did_sg16 = true;
                }
            }
#endif
            if (!did_sg16) {
                switch (fb.w_g.type) {
#define Q4S_HY4_GU_CASE(T) case q4::T_##T: launch_hy4_moe_gu<NT, q4::T_##T>(q, fb); break;
                    Q4_WTYPES(Q4S_HY4_GU_CASE)
#undef Q4S_HY4_GU_CASE
                    default:
                        throw q4::error("hy4_ext: moe_gu_clamp unsupported weight type " + std::to_string(fb.w_g.type));
                }
            }
            if (stage_out != nullptr) {
                q.memcpy(a.out, stage_out, out_bytes);
            }
            break;
        }
        case q4_hy4_head_mm: {
            if (a.H <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || a.ldx_h < a.w_g.n_in || a.ldy_h < a.w_g.n_out ||
                !a.w_g.data || !a.x || !a.out) {
                throw q4::error("hy4_ext: head_mm invalid args");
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
                launch_hy4_head_mm_sg16<q4::T_Q8_0>(q, a);
                break;
            }
            if (a.mode != 0 && a.w_g.type == q4::T_Q6_K && (a.w_g.n_in % 256) == 0) {
                launch_hy4_head_mm_sg16<q4::T_Q6_K>(q, a);
                break;
            }
#endif
            switch (a.w_g.type) {
#define Q4S_HY4_HM_CASE(T) case q4::T_##T: launch_hy4_head_mm<NT, q4::T_##T>(q, a); break;
                Q4_WTYPES(Q4S_HY4_HM_CASE)
#undef Q4S_HY4_HM_CASE
                default:
                    throw q4::error("hy4_ext: head_mm unsupported weight type " + std::to_string(a.w_g.type));
            }
            break;
        }
        case q4_hy4_argmax_val: {
            if (a.T <= 0 || a.E <= 0 || !a.x || !a.out || !a.sel_idx) {
                throw q4::error("hy4_ext: argmax_val invalid args");
            }
            size_t lds = q4a_lds_step(0u, (size_t) NT * sizeof(float));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(int32_t));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(int32_t));
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc sm(q4s_lds_size(lds), h);
                h.parallel_for<q4s_k_hy4_argmax_val<NT>>(
                    q4s_range((size_t) a.T, 1u, 1u, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                        q4s_hy4_argmax_val_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                    });
            });
            break;
        }
        case q4_hy4_row_top_2stage:
        case q4_hy4_light_lpr16:
        case q4_hy4_mla_prompt_f16:
        case q4_hy4_mxfp4_prefill:
            throw q4::error("hy4_ext: v1243/h7 op " + std::to_string(a.op) + " uses CUDA/HIP fast path; use portable fallback on SYCL");
        default:
            throw q4::error("hy4_ext: unknown op " + std::to_string(a.op));
    }
}

void q4s_hy4_ext_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_hy4_hc_init<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_hc_init<256>");
    q4s_check_kernel<q4s_k_hy4_argmax_val<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4s_hy4_argmax_val<256>");
    q4s_check_kernel<q4s_k_hy4_hc_pre<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_hc_pre<256>");
    q4s_check_kernel<q4s_k_hy4_hc_post_norm<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_hc_post_norm<256>");
    q4s_check_kernel<q4s_k_hy4_hc_head<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_hc_head<256>");
    q4s_check_kernel<q4s_k_hy4_rms_norm<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_rms_norm<256>");
    q4s_check_kernel<q4s_k_hy4_engram_rows<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_engram_rows<256>");
    q4s_check_kernel<q4s_k_hy4_engram_mix<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_engram_mix<256>");
    q4s_check_kernel<q4s_k_hy4_rope_split_q<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_rope_split_q<256>");
    q4s_check_kernel<q4s_k_hy4_kv_store<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_kv_store<256>");
    q4s_check_kernel<q4s_k_hy4_rope_heads<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_rope_heads<256>");
    q4s_check_kernel<q4s_k_hy4_ix_cache_append<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_ix_cache_append<256>");
    q4s_check_kernel<q4s_k_hy4_ix_pool<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_ix_pool<256>");
    q4s_check_kernel<q4s_k_hy4_ix_score<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_ix_score<256>");
    q4s_check_kernel<q4s_k_hy4_ix_select<64>>(q, 64, "q4k_hy4_ix_select<64>");
    q4s_check_kernel<q4s_k_hy4_mla_attn<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_mla_attn<256>");
    q4s_check_kernel<q4s_k_hy4_mla_attn_fast<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4s_hy4_mla_attn_fast<256>");
    q4s_check_kernel<q4s_k_hy4_mla_attn_noslm<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4s_hy4_mla_attn_noslm<256>");
    q4s_check_kernel<q4s_k_hy4_sigmoid_mul<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_sigmoid_mul<256>");
    q4s_check_kernel<q4s_k_hy4_swiglu_clamp<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_swiglu_clamp<256>");
    q4s_check_kernel<q4s_k_hy4_moe_route<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4s_hy4_moe_route<256>");
    q4s_check_kernel<q4s_k_hy4_accum_add<q4k_hy4_nt>>(q, q4k_hy4_nt, "q4k_hy4_accum_add<256>");
#if Q4_SYCL_SG == 16
#    define Q4S_HY4_CHK_HEAD_TC(T, NAME)                                                                \
        q4s_check_kernel<q4s_k_hy4_head_mm_sg16<q4::T_##T, 1>>(q, 128u, NAME "<1>");                    \
        q4s_check_kernel<q4s_k_hy4_head_mm_sg16<q4::T_##T, 2>>(q, 128u, NAME "<2>");                    \
        q4s_check_kernel<q4s_k_hy4_head_mm_sg16<q4::T_##T, 4>>(q, 128u, NAME "<4>");                    \
        q4s_check_kernel<q4s_k_hy4_head_mm_sg16<q4::T_##T, 8>>(q, 128u, NAME "<8>");
    Q4S_HY4_CHK_HEAD_TC(Q8_0, "q4s_hy4_head_mm_sg16<Q8_0>")
    Q4S_HY4_CHK_HEAD_TC(Q6_K, "q4s_hy4_head_mm_sg16<Q6_K>")
#    undef Q4S_HY4_CHK_HEAD_TC
    q4s_check_kernel<q4s_k_hy4_mla_attn_sg16>(q, 128u, "q4s_hy4_mla_attn_sg16<128>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ2_XXS>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ2_XXS>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ2_XS>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ2_XS>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ2_S>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ2_S>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ3_XXS>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ3_XXS>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ3_S>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ3_S>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_IQ4_XS>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<IQ4_XS>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_Q4_K>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<Q4_K>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_Q5_K>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<Q5_K>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_Q6_K>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<Q6_K>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_Q8_0>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<Q8_0>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_MXFP4>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<MXFP4>");
    q4s_check_kernel<q4s_k_hy4_moe_gu_clamp_sg16<q4::T_NVFP4>>(q, 128u, "q4s_hy4_moe_gu_clamp_sg16<NVFP4>");
#endif
}
