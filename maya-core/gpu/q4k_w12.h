// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_w12.h - single-source CUDA / HIP / emulation GPU kernels for Wave 1 & Wave 2 core blocks:
//   - 512-expert top-k routing (register-resident, 0-ULP identical to canonical q4k_router<256>)
//   - Side-table raw row GPU decode (all 7 maya::side::row_type formats, exact match to CPU decode_row)
//   - Core epilogue block (all 8 maya_epi_kind variants, incl. post-SiLU clamp & SwiGLU clamp)
//   - Mixed gate/up quant MoE dispatch (all 25x25 Q4_WTYPES pairs, decode + prefill slots, optional clamp)
//   - KDA recurrent & chunked linear-attention kernel (causal depthwise conv, L2 clip, state persistence)
//   - MLA compressed-latent decode & tiled prefill kernels (absorbed QK, online FlashMLA softmax, UV proj)
//
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32 & wave64), and CPU emulation (warp 16/32/64).

#pragma once

#include "q4_gpu.h"
#include "q4a_moe.h"
#include "q4k_decode.h"
#include "q4k_moe.h"
#include "../include/maya/core_blocks.h"
#include "../q4_gguf.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// Shared device helpers (NaN-preserving clamp, portable tanh, side-table codecs)

Q4_DEV float q4w_clamp(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

// Overflow-free portable tanh(z) built from q4x_expf (identical across CUDA, HIP, SYCL, EMU).
Q4_DEV float q4w_tanhf(float z) {
    if (z != z) {
        return z;
    }
    if (z >= 0.0f) {
        const float e = q4x_expf(-2.0f * z);
        return (1.0f - e) / (1.0f + e);
    }
    const float e = q4x_expf(2.0f * z);
    return (e - 1.0f) / (e + 1.0f);
}

Q4_DEV float q4w_gelu_tanh(float x) {
    const float c     = 0.7978845608f;  // sqrt(2 / pi)
    const float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + q4w_tanhf(inner));
}

Q4_DEV uint16_t q4w_ld16(const uint8_t * p) {
    return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
}

Q4_DEV uint32_t q4w_ld32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

Q4_DEV float q4w_half_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (uint32_t) ((h >> 10) & 0x1fu);
    const uint32_t man  = (uint32_t) (h & 0x3ffu);
    if (exp == 0u) {
        if (man == 0u) {
            return q4x_f32(sign);
        }
        const float v = (float) man * 0x1p-24f;
        return (h & 0x8000u) ? -v : v;
    }
    if (exp == 31u) {
        return q4x_f32(sign | 0x7f800000u | (man << 13));
    }
    return q4x_f32(sign | ((exp + 112u) << 23) | (man << 13));
}

Q4_DEV float q4w_bf16_to_f32(uint16_t h) {
    return q4x_f32(((uint32_t) h) << 16);
}

Q4_DEV float q4w_e4m3_to_f32(uint8_t code) {
    const float    sign = (code & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp  = (uint32_t) ((code >> 3) & 0x0fu);
    const uint32_t man  = (uint32_t) (code & 0x07u);
    if (exp == 15u && man == 7u) {
        return q4x_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        return sign * ((float) man * 0x1p-9f);
    }
    return sign * ((float) (8u + man) * q4x_f32((exp + 117u) << 23));
}

Q4_DEV float q4w_ue8m0_to_f32(uint8_t e8) {
    if (e8 == 0u) {
        return q4x_f32(0x00400000u);  // 2^-127
    }
    if (e8 == 255u) {
        return q4x_f32(0x7f800000u);  // +inf
    }
    return q4x_f32(((uint32_t) e8) << 23);
}

Q4_DEV float q4w_fp4_to_f32(uint8_t code) {
    const uint32_t mag = (uint32_t) (code & 7u);
    float          v   = 0.0f;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return (code & 8u) ? -v : v;
}

// ----------------------------------------------------------------------------------------------------------------
// 1. 512-Expert Top-k Router (register-resident, 0-ULP identical to canonical q4k_router<256>)

constexpr int q4k_router_512_nt = 256;

Q4_HD size_t q4a_router_512_lds(int32_t nt, int32_t k0) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) k0 * sizeof(int32_t));         // psel
    b        = q4a_lds_step(b, (size_t) k0 * sizeof(float));           // pw
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * 4u);       // redf
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * 4u);       // redi
    return b;
}

inline bool q4g_router_512_supported(const q4a_router & a) {
    return a.T >= 1 && a.ne > 256 && a.ne <= 512 && a.k0 >= 1 && a.k0 <= 32 && a.n_groups <= 1;
}

template <int NT>
Q4_DEV void q4k_router_512(const q4_item & it, unsigned char * lds, const q4a_router & a) {
    static_assert(NT == 256, "q4k_router_512: NT must be 256");
    int32_t * const psel = q4_lds_take<int32_t>(lds, (size_t) a.k0);
    float * const   pw   = q4_lds_take<float>(lds, (size_t) a.k0);
    float * const   redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const int     t    = it.bx();
    const int     tid  = it.tid();
    const int     k_il = a.k_il > 0 ? a.k_il : a.k0;
    const float * lg   = a.logits + (int64_t) t * a.ld;
    const int     i1   = tid + NT;
    const bool    has1 = i1 < a.ne;

    const float v0 = lg[tid];
    const float v1 = has1 ? lg[i1] : q4_neg_inf();

    const float mx  = q4_block_max<NT>(it, fmaxf(v0, v1), redf);
    const float e0  = q4x_expf(v0 - mx);
    const float e1  = has1 ? q4x_expf(v1 - mx) : 0.0f;
    const float sum = q4_block_sum16<NT>(it, e0 + e1, redf);
    const float inv = 1.0f / sum;

    float pm0 = e0 * inv;
    float pm1 = has1 ? (e1 * inv) : q4_neg_inf();

    for (int j = 0; j < a.k0; ++j) {
        q4m_pick c0;
        c0.v = pm0;
        c0.i = tid;
        q4m_pick c1;
        c1.v = pm1;
        c1.i = i1;
        q4m_pick best = q4m_pick_better(c0, c1);
        best          = q4m_pick_block<NT>(it, best, redf, redi);
        if (best.i == tid) {
            pm0 = q4_neg_inf();
        } else if (best.i == i1) {
            pm1 = q4_neg_inf();
        }
        if (tid == 0) {
            psel[j]                       = best.i;
            pw[j]                         = best.v;
            a.sel[(int64_t) t * a.k0 + j] = best.i;
        }
    }
    q4_sync(it);

    float sp = pw[0];
    float c2 = 0.0f;
    for (int j = 1; j < a.k0; ++j) {
        const float wv  = pw[j];
        const float tt  = sp + wv;
        const float z   = tt - sp;
        const float err = (sp - (tt - z)) + (wv - z);
        c2              = c2 + err;
        sp              = tt;
    }
    const float wclamp = fmaxf(sp + c2, q4m_weight_sum_floor);
    if (tid < a.k0) {
        a.wts[(int64_t) t * a.k0 + tid] = pw[tid] / wclamp;
    }
    if (a.counts != nullptr && tid < k_il && tid < a.k0) {
        q4_atomic_add(&a.counts[psel[tid]], 1);
    }
    if (tid == 0) {
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Side-table Raw Row GPU Decoder (exact match to maya::side::decode_row)

// Side-table row type codes (matching maya::side::row_type in include/maya/side_table.h).
enum : uint32_t {
    q4_side_f32   = 0x01u,
    q4_side_f16   = 0x02u,
    q4_side_bf16  = 0x03u,
    q4_side_int8  = 0x04u,
    q4_side_q8_0  = 0x05u,
    q4_side_mxfp8 = 0x06u,
    q4_side_nvfp4 = 0x07u,
};

Q4_HD uint64_t q4_side_row_bytes(uint32_t type, uint32_t values) {
    if (values == 0u) {
        return 0u;
    }
    switch (type) {
        case q4_side_f32: return (uint64_t) values * 4u;
        case q4_side_f16:
        case q4_side_bf16: return (uint64_t) values * 2u;
        case q4_side_int8: return (uint64_t) values;
        case q4_side_q8_0: return (values % 32u == 0u) ? ((uint64_t) (values / 32u) * 34u) : 0u;
        case q4_side_mxfp8: return (values % 32u == 0u) ? ((uint64_t) (values / 32u) * 33u) : 0u;
        case q4_side_nvfp4: return (values % 16u == 0u) ? ((uint64_t) (values / 16u) * 9u) : 0u;
        default: return 0u;
    }
}

struct q4a_side_decode {
    const uint8_t * raw       = nullptr;
    float *         out       = nullptr;
    uint64_t        row_bytes = 0;
    uint32_t        n_rows    = 0;
    uint32_t        values    = 0;
    uint32_t        type      = 0;  // q4_side_* / maya::side::row_type
    float           scale     = 1.0f;
};

constexpr int q4k_side_decode_nt = 256;

template <int NT>
Q4_DEV void q4k_side_decode(const q4_item & it, unsigned char * lds, const q4a_side_decode & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_side_decode: invalid NT");
    (void) lds;
    const uint32_t i = (uint32_t) (it.bx() * NT + it.tid());
    const uint32_t r = (uint32_t) it.by();
    if (i >= a.values || r >= a.n_rows) {
        return;
    }
    const uint8_t * const src = a.raw + (uint64_t) r * a.row_bytes;
    float * const         dst = a.out + (uint64_t) r * a.values;
    float                 val = 0.0f;
    switch (a.type) {
        case q4_side_f32: {
            val = q4x_f32(q4w_ld32(src + (uint64_t) i * 4u)) * a.scale;
            break;
        }
        case q4_side_f16: {
            val = q4w_half_to_f32(q4w_ld16(src + (uint64_t) i * 2u)) * a.scale;
            break;
        }
        case q4_side_bf16: {
            val = q4w_bf16_to_f32(q4w_ld16(src + (uint64_t) i * 2u)) * a.scale;
            break;
        }
        case q4_side_int8: {
            val = (float) ((int8_t) src[i]) * a.scale;
            break;
        }
        case q4_side_q8_0: {
            const uint8_t * b = src + (uint64_t) (i >> 5) * 34u;
            const float     d = q4w_half_to_f32(q4w_ld16(b)) * a.scale;
            val               = (float) ((int8_t) b[2u + (i & 31u)]) * d;
            break;
        }
        case q4_side_mxfp8: {
            const uint8_t * b = src + (uint64_t) (i >> 5) * 33u;
            const float     d = q4w_ue8m0_to_f32(b[0]) * a.scale;
            val               = q4w_e4m3_to_f32(b[1u + (i & 31u)]) * d;
            break;
        }
        case q4_side_nvfp4: {
            const uint8_t * b   = src + (uint64_t) (i >> 4) * 9u;
            const float     d   = q4w_e4m3_to_f32(b[0]) * a.scale;
            const uint32_t  loc = i & 15u;
            const uint8_t   nib = (loc & 1u) ? (uint8_t) (b[1u + (loc >> 1)] >> 4)
                                             : (uint8_t) (b[1u + (loc >> 1)] & 0x0fu);
            val                 = q4w_fp4_to_f32(nib) * d;
            break;
        }
        default:
            break;
    }
    dst[i] = val;
}

// ----------------------------------------------------------------------------------------------------------------
// 3. Core Epilogue Kernel (all 8 maya_epi_kind variants, incl. post-SiLU clamp & SwiGLU clamp)

constexpr int q4k_epilogue_nt = 256;

template <int NT>
Q4_DEV void q4k_epilogue_ext(const q4_item & it, unsigned char * lds, const maya_epilogue_desc & d) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_epilogue_ext: invalid NT");
    (void) lds;
    const uint32_t c = (uint32_t) (it.bx() * NT + it.tid());
    if (c >= d.cols) {
        return;
    }
    for (uint32_t r = (uint32_t) it.by(); r < d.rows; r += (uint32_t) it.nby()) {
        const size_t idx = (size_t) r * d.cols + c;
        const float  av  = d.a[idx];
        float        res = av;
        switch (d.variant) {
            case MAYA_EPI_NONE:
                res = av;
                break;
            case MAYA_EPI_SILU:
                res = q4x_silu(av);
                break;
            case MAYA_EPI_SILU_CLAMP:
                res = q4w_clamp(q4x_silu(av), d.clamp_lo, d.clamp_hi);
                break;
            case MAYA_EPI_SWIGLU:
                res = q4x_silu(av) * d.b[idx];
                break;
            case MAYA_EPI_SWIGLU_CLAMP:
                res = q4w_clamp(q4x_silu(av), d.clamp_lo, d.clamp_hi) * d.b[idx];
                break;
            case MAYA_EPI_SWIGLU_OAI: {
                const float g = q4w_clamp(av, -d.clamp_hi, d.clamp_hi);
                res           = g * q4x_sigmoid(d.alpha * g) * (d.b[idx] + d.beta);
                break;
            }
            case MAYA_EPI_GELU:
                res = q4w_gelu_tanh(av);
                break;
            case MAYA_EPI_SCALE:
                res = av * d.scale;
                break;
            default:
                res = av;
                break;
        }
        d.out[idx] = res;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. Mixed Gate/Up Quant MoE Dispatch (decode & prefill slots, zero extra scratch, optional clamp)

// clamp_mode:
//   0 = unclamped silu(gate) * up
//   1 = MAYA_EPI_SWIGLU_CLAMP: clamp(silu(gate), clamp_lo, clamp_hi) * up
//   2 = post-product clamp:    clamp(silu(gate) * up, clamp_lo, clamp_hi)
struct q4a_moe_mixed_proj {
    q4a_moe a{};
    int32_t phase      = 0;  // 0 = gate pass (-> act), 1 = up pass (act *= up)
    int32_t use_slots  = 0;  // 0 = decode grid (ceil(n_ff/16), k_il, T), 1 = prefill slots (ceil(n_ff/16), T*k_il)
    int32_t clamp_mode = 0;
    float   clamp_lo   = 0.0f;
    float   clamp_hi   = 0.0f;
};

template <int NT, uint32_t TYPE, int L>
Q4_DEV void q4m_mixed_proj_rows(const q4_item & it, const q4a_moe_mixed_proj & p, int e, const float * x,
                                float * act_row) {
    const q4a_moe &  a  = p.a;
    const q4_wdesc & w  = (p.phase == 0) ? a.gate : a.up;
    const int        i  = it.bx() * 16 + q4_group16(it);
    const bool       on = i < a.n_ff && q4m_expert_live(a.down, e);
    const uint8_t *  bw = q4d_expert(w, e);
    const int        n  = on ? a.n_embd : 0;
    const uint8_t *  rw = on ? bw + (uint64_t) i * w.row_bytes : bw;
    const int        l  = q4_lane16(it);
    const float      ac = q4m_row_chain<TYPE, L>(l, rw, n, x);
    const float      v  = q4_sum16(it, ac);
    if (on && l == 0) {
        if (p.phase == 0) {
            float g = q4x_silu(v);
            if (p.clamp_mode == 1) {
                g = q4w_clamp(g, p.clamp_lo, p.clamp_hi);
            }
            act_row[i] = g;
        } else {
            float prod = act_row[i] * v;
            if (p.clamp_mode == 2) {
                prod = q4w_clamp(prod, p.clamp_lo, p.clamp_hi);
            }
            act_row[i] = prod;
        }
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_moe_up_mixed_proj(const q4_item & it, unsigned char * lds, const q4a_moe_mixed_proj & p) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_moe_up_mixed_proj: invalid NT");
    (void) lds;
    const q4a_moe & a = p.a;
    int             t = 0;
    int             slot = 0;
    int             e = 0;
    if (p.use_slots != 0) {
        const int col = it.by();
        if (col >= a.T * a.k_il) {
            return;
        }
        slot = a.bucket[col];
        t    = slot / a.k0;
        e    = a.sel[(int64_t) t * a.lsel + (slot - t * a.k0)];
    } else {
        const int j = it.by();
        if (j >= a.k_il) {
            return;
        }
        t    = it.bz();
        slot = t * a.k0 + j;
        e    = a.sel[(int64_t) t * a.lsel + j];
    }
    if (!q4m_expert_live(a.down, e)) {
        return;
    }
    const float * x       = a.cur + (int64_t) t * a.ldx;
    float *       act_row = a.act + (int64_t) slot * a.lda;
    switch (q4_seg_len(a.n_embd)) {
        case 1: q4m_mixed_proj_rows<NT, TYPE, 1>(it, p, e, x, act_row); break;
        case 2: q4m_mixed_proj_rows<NT, TYPE, 2>(it, p, e, x, act_row); break;
        case 4: q4m_mixed_proj_rows<NT, TYPE, 4>(it, p, e, x, act_row); break;
        case 8: q4m_mixed_proj_rows<NT, TYPE, 8>(it, p, e, x, act_row); break;
        case 16: q4m_mixed_proj_rows<NT, TYPE, 16>(it, p, e, x, act_row); break;
        default: q4m_mixed_proj_rows<NT, TYPE, 32>(it, p, e, x, act_row); break;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 5. KDA Recurrent / Chunked Linear Attention Kernel (matches maya_core_ref_kda)

constexpr int q4k_kda_reg_nt = 64;
constexpr int q4k_kda_gen_nt = 128;

Q4_HD size_t q4a_kda_lds(int32_t nt, uint32_t head_dim) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));        // s_q
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));        // s_k
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));        // s_v
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));  // red
    return b;
}

template <int NT>
Q4_DEV void q4k_kda_load_token(const q4_item & it, const maya_kda_desc & d, uint32_t h, uint32_t t, float * s_q,
                               float * s_k, float * s_v, float * red) {
    const uint32_t E          = d.n_embd;
    const uint32_t H          = d.n_head;
    const uint32_t D          = d.head_dim;
    const uint32_t K          = d.conv_kernel;
    const size_t   state_mat  = (size_t) H * D * D;
    const size_t   hist_str   = (size_t) 3 * E;
    const uint32_t ch0        = h * D;
    const float *  init_hist  = d.state + state_mat;
    const uint32_t tid        = (uint32_t) it.tid();

    if (K == 1u) {
        const size_t off = (size_t) t * E + ch0;
        for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
            s_q[c] = d.q[off + c];
            s_k[c] = d.k[off + c];
            s_v[c] = d.v[off + c];
        }
    } else {
        for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
            const uint32_t gc = ch0 + c;
            const size_t   t0 = (size_t) t * E + gc;
            float          aq = d.conv_weight[gc] * d.q[t0];
            float          ak = d.conv_weight[E + gc] * d.k[t0];
            float          av = d.conv_weight[2u * E + gc] * d.v[t0];
            for (uint32_t tap = 1u; tap < K; ++tap) {
                const float * hw = d.conv_weight + (size_t) tap * hist_str;
                float         pq = 0.0f;
                float         pk = 0.0f;
                float         pv = 0.0f;
                if (t >= tap) {
                    const size_t prev = (size_t) (t - tap) * E + gc;
                    pq                = d.q[prev];
                    pk                = d.k[prev];
                    pv                = d.v[prev];
                } else if (d.state_reset == 0u) {
                    const float * hp = init_hist + (size_t) (tap - 1u - t) * hist_str;
                    pq               = hp[gc];
                    pk               = hp[E + gc];
                    pv               = hp[2u * E + gc];
                }
                aq = aq + hw[gc] * pq;
                ak = ak + hw[E + gc] * pk;
                av = av + hw[2u * E + gc] * pv;
            }
            s_q[c] = aq;
            s_k[c] = ak;
            s_v[c] = av;
        }
    }
    q4_sync(it);

    if (d.l2_clip > 0.0f) {
        float qsq = 0.0f;
        float ksq = 0.0f;
        for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
            qsq = qsq + s_q[c] * s_q[c];
            ksq = ksq + s_k[c] * s_k[c];
        }
        const float qsum  = q4_block_sum16<NT>(it, qsq, red);
        const float ksum  = q4_block_sum16<NT>(it, ksq, red);
        const float qnorm = q4_sqrtf(qsum);
        const float knorm = q4_sqrtf(ksum);
        if (qnorm > d.l2_clip && qnorm > 0.0f) {
            const float s = d.l2_clip / qnorm;
            for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
                s_q[c] = s_q[c] * s;
            }
        }
        if (knorm > d.l2_clip && knorm > 0.0f) {
            const float s = d.l2_clip / knorm;
            for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
                s_k[c] = s_k[c] * s;
            }
        }
        q4_sync(it);
    }
}

template <int NT>
Q4_DEV void q4k_kda_store_hist(const q4_item & it, const maya_kda_desc & d, uint32_t h) {
    const uint32_t K = d.conv_kernel;
    if (K <= 1u) {
        return;
    }
    const uint32_t E         = d.n_embd;
    const uint32_t H         = d.n_head;
    const uint32_t D         = d.head_dim;
    const uint32_t T         = d.tokens;
    const size_t   state_mat = (size_t) H * D * D;
    const size_t   hist_str  = (size_t) 3 * E;
    const uint32_t ch0       = h * D;
    float * const  hist      = d.state + state_mat;
    const uint32_t tid       = (uint32_t) it.tid();
    const uint32_t n_hist    = K - 1u;

    for (uint32_t c = tid; c < D; c += (uint32_t) NT) {
        const uint32_t gc = ch0 + c;
        if (T < n_hist) {
            for (uint32_t tap = n_hist; tap-- > T; ) {
                float * dst = hist + (size_t) tap * hist_str;
                if (d.state_reset != 0u) {
                    dst[gc]          = 0.0f;
                    dst[E + gc]      = 0.0f;
                    dst[2u * E + gc] = 0.0f;
                } else {
                    const float * src = hist + (size_t) (tap - T) * hist_str;
                    dst[gc]           = src[gc];
                    dst[E + gc]       = src[E + gc];
                    dst[2u * E + gc]  = src[2u * E + gc];
                }
            }
        }
        const uint32_t fill_n = T < n_hist ? T : n_hist;
        for (uint32_t tap = 0u; tap < fill_n; ++tap) {
            const size_t tok = (size_t) (T - 1u - tap) * E + gc;
            float *      dst = hist + (size_t) tap * hist_str;
            dst[gc]          = d.q[tok];
            dst[E + gc]      = d.k[tok];
            dst[2u * E + gc] = d.v[tok];
        }
    }
}

// Fast register-resident KDA kernel for head_dim <= 64 (NT = 64, one column of S per thread across all T tokens).
template <int NT>
Q4_DEV void q4k_kda_reg64(const q4_item & it, unsigned char * lds, const maya_kda_desc & d) {
    static_assert(NT == 64, "q4k_kda_reg64: NT must be 64");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t D   = d.head_dim;
    const uint32_t H   = d.n_head;
    const uint32_t E   = d.n_embd;
    const uint32_t T   = d.tokens;
    const uint32_t j   = (uint32_t) it.tid();
    float * const  s_q = q4_lds_take<float>(lds, D);
    float * const  s_k = q4_lds_take<float>(lds, D);
    float * const  s_v = q4_lds_take<float>(lds, D);
    float * const  red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float * const S = d.state + (size_t) h * D * D;
    float         s_col[64];
    if (j < D) {
        if (d.state_reset != 0u) {
            for (uint32_t i = 0u; i < D; ++i) {
                s_col[i] = 0.0f;
            }
        } else {
            for (uint32_t i = 0u; i < D; ++i) {
                s_col[i] = S[(size_t) i * D + j];
            }
        }
    }

    for (uint32_t t = 0u; t < T; ++t) {
        q4k_kda_load_token<NT>(it, d, h, t, s_q, s_k, s_v, red);
        const float dec = q4x_expf(d.decay[(size_t) t * H + h]);
        const float bet = q4w_clamp(d.beta[(size_t) t * H + h], 0.0f, 1.0f);
        if (j < D) {
            float kv_j = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                kv_j = kv_j + s_k[i] * s_col[i];
            }
            const float delta_j = bet * (s_v[j] - dec * kv_j);
            float       out_j   = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                const float sn = dec * s_col[i] + s_k[i] * delta_j;
                s_col[i]       = sn;
                out_j          = out_j + s_q[i] * sn;
            }
            d.out[(size_t) t * E + (size_t) h * D + j] = out_j;
        }
        q4_sync(it);
    }

    if (j < D) {
        for (uint32_t i = 0u; i < D; ++i) {
            S[(size_t) i * D + j] = s_col[i];
        }
    }
    q4k_kda_store_hist<NT>(it, d, h);
}

// General coalesced KDA kernel for arbitrary head_dim (e.g. D = 128, 256).
template <int NT>
Q4_DEV void q4k_kda_gen(const q4_item & it, unsigned char * lds, const maya_kda_desc & d) {
    static_assert(NT == 128, "q4k_kda_gen: NT must be 128");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t D   = d.head_dim;
    const uint32_t H   = d.n_head;
    const uint32_t E   = d.n_embd;
    const uint32_t T   = d.tokens;
    const uint32_t tid = (uint32_t) it.tid();
    float * const  s_q = q4_lds_take<float>(lds, D);
    float * const  s_k = q4_lds_take<float>(lds, D);
    float * const  s_v = q4_lds_take<float>(lds, D);
    float * const  red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float * const S = d.state + (size_t) h * D * D;
    if (d.state_reset != 0u) {
        const size_t dd = (size_t) D * D;
        for (size_t idx = tid; idx < dd; idx += (size_t) NT) {
            S[idx] = 0.0f;
        }
        q4_sync(it);
    }

    for (uint32_t t = 0u; t < T; ++t) {
        q4k_kda_load_token<NT>(it, d, h, t, s_q, s_k, s_v, red);
        const float dec = q4x_expf(d.decay[(size_t) t * H + h]);
        const float bet = q4w_clamp(d.beta[(size_t) t * H + h], 0.0f, 1.0f);
        for (uint32_t j = tid; j < D; j += (uint32_t) NT) {
            float kv_j = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                kv_j = kv_j + s_k[i] * S[(size_t) i * D + j];
            }
            const float delta_j = bet * (s_v[j] - dec * kv_j);
            float       out_j   = 0.0f;
            for (uint32_t i = 0u; i < D; ++i) {
                const size_t pos = (size_t) i * D + j;
                const float  sn  = dec * S[pos] + s_k[i] * delta_j;
                S[pos]           = sn;
                out_j            = out_j + s_q[i] * sn;
            }
            d.out[(size_t) t * E + (size_t) h * D + j] = out_j;
        }
        q4_sync(it);
    }
    q4k_kda_store_hist<NT>(it, d, h);
}

// ----------------------------------------------------------------------------------------------------------------
// 6. MLA Compressed-Latent Decode & Tiled Prefill Kernels (matches maya_core_ref_mla)

constexpr int      q4k_mla_nt         = 256;
constexpr uint32_t q4k_mla_pf_bq      = 4u;
constexpr uint32_t q4k_mla_pf_bk      = 8u;

Q4_HD size_t q4a_mla_decode_lds(int32_t nt, const maya_mla_desc & d) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) d.qk_nope_dim * sizeof(float));        // s_qn
    b        = q4a_lds_step(b, (size_t) d.qk_rope_dim * sizeof(float));        // s_qr
    b        = q4a_lds_step(b, (size_t) d.kv_lora_rank * sizeof(float));       // s_qabs
    b        = q4a_lds_step(b, (size_t) d.kv_lora_rank * sizeof(float));       // s_olat
    b        = q4a_lds_step(b, 16u * sizeof(float));                           // s_scores
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));    // red
    return b;
}

Q4_HD size_t q4a_mla_prefill_lds(int32_t nt, const maya_mla_desc & d) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bq * d.kv_lora_rank * sizeof(float));  // s_qabs
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bq * d.qk_rope_dim * sizeof(float));   // s_qr
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bq * d.kv_lora_rank * sizeof(float));  // s_olat
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bk * d.kv_lora_rank * sizeof(float));  // s_kv
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bk * d.qk_rope_dim * sizeof(float));   // s_kr
    b        = q4a_lds_step(b, (size_t) q4k_mla_pf_bq * q4k_mla_pf_bk * sizeof(float));   // s_scores
    b        = q4a_lds_step(b, (size_t) d.qk_nope_dim * sizeof(float));                   // s_qn_tmp
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));               // red
    return b;
}

template <int NT>
Q4_DEV void q4k_mla_prepare_query(const q4_item & it, const maya_mla_desc & d, uint32_t h, uint32_t t, float * s_qn,
                                  float * s_qr, float * s_qabs, float * red) {
    const uint32_t H   = d.n_head;
    const uint32_t DN  = d.qk_nope_dim;
    const uint32_t DR  = d.qk_rope_dim;
    const uint32_t R   = d.kv_lora_rank;
    const uint32_t tid = (uint32_t) it.tid();

    const float * qn_src = d.q_nope + ((size_t) t * H + h) * DN;
    const float * qr_src = d.q_rope + ((size_t) t * H + h) * DR;
    for (uint32_t i = tid; i < DN; i += (uint32_t) NT) {
        s_qn[i] = qn_src[i];
    }
    for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
        s_qr[i] = qr_src[i];
    }
    q4_sync(it);

    if (d.l2_clip != 0u && d.l2_clip_value > 0.0f) {
        float sq = 0.0f;
        for (uint32_t i = tid; i < DN; i += (uint32_t) NT) {
            sq = sq + s_qn[i] * s_qn[i];
        }
        for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
            sq = sq + s_qr[i] * s_qr[i];
        }
        const float sum  = q4_block_sum16<NT>(it, sq, red);
        const float norm = q4_sqrtf(sum);
        if (norm > d.l2_clip_value && norm > 0.0f) {
            const float sc = d.l2_clip_value / norm;
            for (uint32_t i = tid; i < DN; i += (uint32_t) NT) {
                s_qn[i] = s_qn[i] * sc;
            }
            for (uint32_t i = tid; i < DR; i += (uint32_t) NT) {
                s_qr[i] = s_qr[i] * sc;
            }
        }
        q4_sync(it);
    }

    if (d.w_uk != nullptr) {
        const float * wuk = d.w_uk + (size_t) h * DN * R;
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            float acc = 0.0f;
            for (uint32_t i = 0u; i < DN; ++i) {
                acc = acc + s_qn[i] * wuk[(size_t) i * R + r];
            }
            s_qabs[r] = acc;
        }
    } else {
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            s_qabs[r] = s_qn[r];
        }
    }
    q4_sync(it);
}

template <int NT>
Q4_DEV void q4k_mla_project_out(const q4_item & it, const maya_mla_desc & d, uint32_t h, uint32_t t,
                                const float * s_olat) {
    const uint32_t H   = d.n_head;
    const uint32_t DV  = d.v_head_dim;
    const uint32_t R   = d.kv_lora_rank;
    float * const  dst = d.out + ((size_t) t * H + h) * DV;

    if (d.w_uv == nullptr) {
        for (uint32_t i = (uint32_t) it.tid(); i < DV; i += (uint32_t) NT) {
            dst[i] = s_olat[i];
        }
        return;
    }
    const uint32_t g16  = (uint32_t) q4_group16(it);
    const uint32_t l16  = (uint32_t) q4_lane16(it);
    const uint32_t step = (uint32_t) (NT / 16);
    const float *  wuv  = d.w_uv + (size_t) h * DV * R;
    for (uint32_t i0 = 0u; i0 < DV; i0 += step) {
        const uint32_t i   = i0 + g16;
        float          acc = 0.0f;
        if (i < DV) {
            const float * wr = wuv + (size_t) i * R;
            for (uint32_t r = l16; r < R; r += 16u) {
                acc = acc + wr[r] * s_olat[r];
            }
        }
        const float val = q4_sum16(it, acc);
        if (i < DV && l16 == 0u) {
            dst[i] = val;
        }
    }
}

// Latent-space MLA decode kernel: grid (H, T), NT = 256.
template <int NT>
Q4_DEV void q4k_mla_decode(const q4_item & it, unsigned char * lds, const maya_mla_desc & d) {
    static_assert(NT == 256, "q4k_mla_decode: NT must be 256");
    const uint32_t h     = (uint32_t) it.bx();
    const uint32_t t     = (uint32_t) it.by();
    const uint32_t T     = d.tokens;
    const uint32_t DN    = d.qk_nope_dim;
    const uint32_t DR    = d.qk_rope_dim;
    const uint32_t R     = d.kv_lora_rank;
    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t g16   = (uint32_t) q4_group16(it);
    const uint32_t l16   = (uint32_t) q4_lane16(it);
    const float    scale = d.scale > 0.0f ? d.scale : (1.0f / q4_sqrtf((float) (DN + DR)));

    float * const s_qn     = q4_lds_take<float>(lds, DN);
    float * const s_qr     = q4_lds_take<float>(lds, DR);
    float * const s_qabs   = q4_lds_take<float>(lds, R);
    float * const s_olat   = q4_lds_take<float>(lds, R);
    float * const s_scores = q4_lds_take<float>(lds, 16u);
    float * const red      = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    q4k_mla_prepare_query<NT>(it, d, h, t, s_qn, s_qr, s_qabs, red);
    for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
        s_olat[r] = 0.0f;
    }
    q4_sync(it);

    const uint32_t limit = d.causal != 0u ? (t + 1u) : T;
    float          m_cur = q4_neg_inf();
    float          l_cur = 0.0f;

    for (uint32_t j0 = 0u; j0 < limit; j0 += 16u) {
        const uint32_t tile_n = (limit - j0) < 16u ? (limit - j0) : 16u;
        float          acc    = 0.0f;
        if (g16 < tile_n) {
            const uint32_t j   = j0 + g16;
            const float *  lat = d.kv_latent + (size_t) j * R;
            const float *  kr  = d.k_rope + (size_t) j * DR;
            for (uint32_t r = l16; r < R; r += 16u) {
                acc = acc + s_qabs[r] * lat[r];
            }
            for (uint32_t i = l16; i < DR; i += 16u) {
                acc = acc + s_qr[i] * kr[i];
            }
        }
        const float dot = q4_sum16(it, acc);
        if (g16 < tile_n && l16 == 0u) {
            s_scores[g16] = dot * scale;
        }
        q4_sync(it);

        float m_tile = s_scores[0];
        for (uint32_t k = 1u; k < tile_n; ++k) {
            m_tile = q4_max(m_tile, s_scores[k]);
        }
        const float m_new = q4_max(m_cur, m_tile);
        const float alpha = (j0 == 0u) ? 0.0f : q4x_expf(m_cur - m_new);
        float       p_tile[16];
        float       l_tile = 0.0f;
        for (uint32_t k = 0u; k < tile_n; ++k) {
            p_tile[k] = q4x_expf(s_scores[k] - m_new);
            l_tile    = l_tile + p_tile[k];
        }
        l_cur = l_cur * alpha + l_tile;
        m_cur = m_new;

        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            float o = s_olat[r] * alpha;
            for (uint32_t k = 0u; k < tile_n; ++k) {
                o = o + p_tile[k] * d.kv_latent[(size_t) (j0 + k) * R + r];
            }
            s_olat[r] = o;
        }
        q4_sync(it);
    }

    if (l_cur > 0.0f) {
        const float inv_l = 1.0f / l_cur;
        for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
            s_olat[r] = s_olat[r] * inv_l;
        }
    }
    q4_sync(it);
    q4k_mla_project_out<NT>(it, d, h, t, s_olat);
}

// Latent-space tiled MLA prefill kernel: grid (H, ceil(T / 4)), NT = 256.
// Loads each BK = 8 key tile once into LDS and reuses it across BQ = 4 query tokens.
template <int NT>
Q4_DEV void q4k_mla_prefill(const q4_item & it, unsigned char * lds, const maya_mla_desc & d) {
    static_assert(NT == 256, "q4k_mla_prefill: NT must be 256");
    constexpr uint32_t BQ = q4k_mla_pf_bq;
    constexpr uint32_t BK = q4k_mla_pf_bk;

    const uint32_t h     = (uint32_t) it.bx();
    const uint32_t t0    = (uint32_t) it.by() * BQ;
    const uint32_t T     = d.tokens;
    const uint32_t q_cnt = (T - t0) < BQ ? (T - t0) : BQ;
    const uint32_t DN    = d.qk_nope_dim;
    const uint32_t DR    = d.qk_rope_dim;
    const uint32_t R     = d.kv_lora_rank;
    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t g16   = (uint32_t) q4_group16(it);
    const uint32_t l16   = (uint32_t) q4_lane16(it);
    const float    scale = d.scale > 0.0f ? d.scale : (1.0f / q4_sqrtf((float) (DN + DR)));

    float * const s_qabs   = q4_lds_take<float>(lds, (size_t) BQ * R);
    float * const s_qr     = q4_lds_take<float>(lds, (size_t) BQ * DR);
    float * const s_olat   = q4_lds_take<float>(lds, (size_t) BQ * R);
    float * const s_kv     = q4_lds_take<float>(lds, (size_t) BK * R);
    float * const s_kr     = q4_lds_take<float>(lds, (size_t) BK * DR);
    float * const s_scores = q4_lds_take<float>(lds, (size_t) BQ * BK);
    float * const s_qn_tmp = q4_lds_take<float>(lds, DN);
    float * const red      = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    for (uint32_t q = 0u; q < q_cnt; ++q) {
        q4k_mla_prepare_query<NT>(it, d, h, t0 + q, s_qn_tmp, s_qr + (size_t) q * DR, s_qabs + (size_t) q * R, red);
    }
    const size_t olat_n = (size_t) q_cnt * R;
    for (size_t idx = tid; idx < olat_n; idx += (size_t) NT) {
        s_olat[idx] = 0.0f;
    }
    q4_sync(it);

    float m_cur[BQ];
    float l_cur[BQ];
    Q4_UNROLL
    for (uint32_t q = 0u; q < BQ; ++q) {
        m_cur[q] = q4_neg_inf();
        l_cur[q] = 0.0f;
    }

    const uint32_t limit_max = d.causal != 0u ? (t0 + q_cnt) : T;
    for (uint32_t j0 = 0u; j0 < limit_max; j0 += BK) {
        const uint32_t tile_n = (limit_max - j0) < BK ? (limit_max - j0) : BK;
        const size_t   kv_n   = (size_t) tile_n * R;
        const size_t   kr_n   = (size_t) tile_n * DR;
        for (size_t idx = tid; idx < kv_n; idx += (size_t) NT) {
            s_kv[idx] = d.kv_latent[(size_t) j0 * R + idx];
        }
        for (size_t idx = tid; idx < kr_n; idx += (size_t) NT) {
            s_kr[idx] = d.k_rope[(size_t) j0 * DR + idx];
        }
        q4_sync(it);

        // Compute up to BQ * BK = 32 scores across 16 groups in 2 passes.
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx    = pass * 16u + g16;
            const uint32_t q      = idx / BK;
            const uint32_t k      = idx % BK;
            const bool     active = (q < q_cnt) && (k < tile_n) && (d.causal == 0u || (j0 + k) <= (t0 + q));
            float          acc    = 0.0f;
            if (active) {
                const float * qa = s_qabs + (size_t) q * R;
                const float * kv = s_kv + (size_t) k * R;
                const float * qr = s_qr + (size_t) q * DR;
                const float * kr = s_kr + (size_t) k * DR;
                for (uint32_t r = l16; r < R; r += 16u) {
                    acc = acc + qa[r] * kv[r];
                }
                for (uint32_t i = l16; i < DR; i += 16u) {
                    acc = acc + qr[i] * kr[i];
                }
            }
            const float dot = q4_sum16(it, acc);
            if (q < q_cnt && k < tile_n && l16 == 0u) {
                s_scores[q * BK + k] = active ? (dot * scale) : q4_neg_inf();
            }
        }
        q4_sync(it);

        for (uint32_t q = 0u; q < q_cnt; ++q) {
            uint32_t k_lim = tile_n;
            if (d.causal != 0u) {
                const uint32_t tq = t0 + q;
                if (tq < j0) {
                    k_lim = 0u;
                } else {
                    const uint32_t avail = tq - j0 + 1u;
                    if (avail < k_lim) {
                        k_lim = avail;
                    }
                }
            }
            if (k_lim == 0u) {
                continue;
            }
            float m_tile = s_scores[q * BK];
            for (uint32_t k = 1u; k < k_lim; ++k) {
                m_tile = q4_max(m_tile, s_scores[q * BK + k]);
            }
            const float m_new = q4_max(m_cur[q], m_tile);
            const float alpha = (j0 == 0u || l_cur[q] == 0.0f) ? 0.0f : q4x_expf(m_cur[q] - m_new);
            float       p_tile[BK];
            float       l_tile = 0.0f;
            for (uint32_t k = 0u; k < k_lim; ++k) {
                p_tile[k] = q4x_expf(s_scores[q * BK + k] - m_new);
                l_tile    = l_tile + p_tile[k];
            }
            l_cur[q] = l_cur[q] * alpha + l_tile;
            m_cur[q] = m_new;

            float * const oq = s_olat + (size_t) q * R;
            for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
                float o = oq[r] * alpha;
                for (uint32_t k = 0u; k < k_lim; ++k) {
                    o = o + p_tile[k] * s_kv[(size_t) k * R + r];
                }
                oq[r] = o;
            }
        }
        q4_sync(it);
    }

    for (uint32_t q = 0u; q < q_cnt; ++q) {
        float * const oq = s_olat + (size_t) q * R;
        if (l_cur[q] > 0.0f) {
            const float inv_l = 1.0f / l_cur[q];
            for (uint32_t r = tid; r < R; r += (uint32_t) NT) {
                oq[r] = oq[r] * inv_l;
            }
        }
        q4_sync(it);
        q4k_mla_project_out<NT>(it, d, h, t0 + q, oq);
        q4_sync(it);
    }
}

#if !defined(__METAL_VERSION__)
// ----------------------------------------------------------------------------------------------------------------
// Host validation & launcher declarations

inline bool q4a_w12_size_ok(uint32_t value, size_t required) {
    return value == 0u || (size_t) value >= required;
}

inline void q4a_check_side_decode(const q4a_side_decode & a) {
    if (a.n_rows == 0u || a.values == 0u) {
        return;
    }
    const uint64_t expected = q4_side_row_bytes(a.type, a.values);
    if (expected == 0u) {
        throw q4::error("side_decode: invalid row type or value count");
    }
    if (a.raw == nullptr || a.out == nullptr) {
        throw q4::error("side_decode: missing raw or out buffer");
    }
    if (a.row_bytes < expected) {
        throw q4::error("side_decode: row_bytes smaller than encoded row size");
    }
    if (!std::isfinite(a.scale)) {
        throw q4::error("side_decode: non-finite scale");
    }
}

inline void q4a_check_epilogue_ext(const maya_epilogue_desc & d) {
    if (!q4a_w12_size_ok(d.struct_size, sizeof(d))) {
        throw q4::error("epilogue_ext: invalid struct_size");
    }
    if (d.variant > MAYA_EPI_SCALE || d.rows == 0u || d.cols == 0u || d.a == nullptr || d.out == nullptr) {
        throw q4::error("epilogue_ext: invalid variant, shape, or buffer");
    }
    if (d.variant == MAYA_EPI_SILU_CLAMP && !(d.clamp_lo <= d.clamp_hi)) {
        throw q4::error("epilogue_ext: clamp_lo must be <= clamp_hi");
    }
    if (d.variant == MAYA_EPI_SWIGLU && d.b == nullptr) {
        throw q4::error("epilogue_ext: swiglu requires b");
    }
    if (d.variant == MAYA_EPI_SWIGLU_CLAMP && (d.b == nullptr || !(d.clamp_lo <= d.clamp_hi))) {
        throw q4::error("epilogue_ext: swiglu_clamp requires b and clamp_lo <= clamp_hi");
    }
    if (d.variant == MAYA_EPI_SWIGLU_OAI &&
        (d.b == nullptr || !std::isfinite(d.alpha) || !std::isfinite(d.beta) || !(d.clamp_hi >= 0.0f))) {
        throw q4::error("epilogue_ext: invalid swiglu_oai descriptor");
    }
    if (d.variant == MAYA_EPI_SCALE && !std::isfinite(d.scale)) {
        throw q4::error("epilogue_ext: non-finite scale");
    }
}

inline void q4a_check_moe_mixed(const q4a_moe & a, bool need_dispatch = false) {
    std::string why;
    if (a.T <= 0 || a.n_ff <= 0 || a.n_embd <= 0 || a.n_expert <= 0) {
        why = "T, n_ff, n_embd and n_expert must be positive";
    } else if (a.k0 <= 0 || a.k0 > a.n_expert || a.k_il < 1 || a.k_il > a.k0) {
        why = "k0 must be in 1 .. n_expert and k_il in 1 .. k0";
    } else if (q4a_moe_merged(a)) {
        why = "mixed gate/up dispatch requires separate gate and up tensors";
    } else if (!q4a_moe_weight_ok(a.down) || !q4a_moe_weight_ok(a.gate) || !q4a_moe_weight_ok(a.up)) {
        why = "gate, up, and down weights must be decodable matrices";
    } else if (a.down.n_in != a.n_ff || a.down.n_out != a.n_embd || a.gate.n_in != a.n_embd ||
               a.gate.n_out != a.n_ff || a.up.n_in != a.n_embd || a.up.n_out != a.n_ff) {
        why = "weight dimensions mismatch n_embd / n_ff";
    } else if (a.T > 65535) {
        why = "T is above 65535";
    } else if (a.cur == nullptr || a.sel == nullptr || a.wts == nullptr || a.act == nullptr || a.lane == nullptr ||
               a.sh == nullptr || a.out == nullptr) {
        why = "missing an activation buffer";
    } else if (a.ldx < a.n_embd || a.lda < a.n_ff || a.ldlane < a.n_embd || a.ldh < a.n_embd || a.ldo < a.n_embd) {
        why = "a stride is smaller than its row";
    } else if (a.lsel < a.k0 || a.lwt < a.k0) {
        why = "lsel or lwt is smaller than k0";
    } else if (need_dispatch && (a.bucket == nullptr || (int64_t) a.T * a.k_il > 65535)) {
        why = "dispatch requires bucket and T * k_il <= 65535";
    }
    if (!why.empty()) {
        throw q4::error("moe_mixed: " + why);
    }
}

inline void q4a_check_kda_ext(const maya_kda_desc & d) {
    if (!q4a_w12_size_ok(d.struct_size, sizeof(d))) {
        throw q4::error("kda_ext: invalid struct_size");
    }
    if (d.tokens == 0u || d.n_embd == 0u || d.n_head == 0u || d.head_dim == 0u) {
        throw q4::error("kda_ext: zero dimension");
    }
    if ((uint64_t) d.n_embd != (uint64_t) d.n_head * d.head_dim) {
        throw q4::error("kda_ext: n_embd != n_head * head_dim");
    }
    if (d.q == nullptr || d.k == nullptr || d.v == nullptr || d.decay == nullptr || d.beta == nullptr ||
        d.out == nullptr || d.state == nullptr) {
        throw q4::error("kda_ext: missing buffer");
    }
    if (d.conv_kernel == 0u || (d.conv_kernel > 1u && d.conv_weight == nullptr)) {
        throw q4::error("kda_ext: invalid conv_kernel or missing conv_weight");
    }
    if (!(d.eps > 0.0f) || !std::isfinite(d.eps) || !(d.l2_clip >= 0.0f) || !std::isfinite(d.l2_clip)) {
        throw q4::error("kda_ext: invalid eps or l2_clip");
    }
    const int32_t nt = d.head_dim <= 64u ? q4k_kda_reg_nt : q4k_kda_gen_nt;
    if (q4a_kda_lds(nt, d.head_dim) > (size_t) Q4_LDS_MAX) {
        throw q4::error("kda_ext: head_dim exceeds LDS limit");
    }
}

inline void q4a_check_mla_ext(const maya_mla_desc & d) {
    if (!q4a_w12_size_ok(d.struct_size, sizeof(d))) {
        throw q4::error("mla_ext: invalid struct_size");
    }
    if (d.tokens == 0u || d.n_head == 0u || d.qk_nope_dim == 0u || d.qk_rope_dim == 0u || d.v_head_dim == 0u ||
        d.kv_lora_rank == 0u) {
        throw q4::error("mla_ext: zero dimension");
    }
    if (d.q_nope == nullptr || d.q_rope == nullptr || d.kv_latent == nullptr || d.k_rope == nullptr ||
        d.out == nullptr) {
        throw q4::error("mla_ext: missing buffer");
    }
    if (d.w_uk == nullptr && d.qk_nope_dim != d.kv_lora_rank) {
        throw q4::error("mla_ext: missing w_uk requires qk_nope_dim == kv_lora_rank");
    }
    if (d.w_uv == nullptr && d.v_head_dim != d.kv_lora_rank) {
        throw q4::error("mla_ext: missing w_uv requires v_head_dim == kv_lora_rank");
    }
    if (!std::isfinite(d.l2_clip_value) || !(d.l2_clip_value >= 0.0f)) {
        throw q4::error("mla_ext: invalid l2_clip_value");
    }
    if (d.scale > 0.0f && !std::isfinite(d.scale)) {
        throw q4::error("mla_ext: non-finite scale");
    }
    if (q4a_mla_decode_lds(q4k_mla_nt, d) > (size_t) Q4_LDS_MAX) {
        throw q4::error("mla_ext: latent/head dimensions exceed LDS limit");
    }
}

inline bool q4g_mla_prefill_supported(const maya_mla_desc & d) {
    return d.tokens > 8u && q4a_mla_prefill_lds(q4k_mla_nt, d) <= (size_t) Q4_LDS_MAX;
}

#if !defined(Q4_GPU_SYCL)
void q4g_router_512(q4g_stream_t s, const q4a_router & a);
void q4g_side_decode(q4g_stream_t s, const q4a_side_decode & a);
void q4g_epilogue_ext(q4g_stream_t s, const maya_epilogue_desc & d);
void q4g_moe_up_mixed(q4g_stream_t s, const q4a_moe & a, int32_t clamp_mode = 0, float clamp_lo = 0.0f,
                      float clamp_hi = 0.0f);
void q4g_moe_up_slots_mixed(q4g_stream_t s, const q4a_moe & a, int32_t clamp_mode = 0, float clamp_lo = 0.0f,
                            float clamp_hi = 0.0f);
void q4g_kda_ext(q4g_stream_t s, const maya_kda_desc & d);
void q4g_mla_decode(q4g_stream_t s, const maya_mla_desc & d);
void q4g_mla_prefill(q4g_stream_t s, const maya_mla_desc & d);
void q4g_mla_ext(q4g_stream_t s, const maya_mla_desc & d);
void q4g_w12_check();
#endif
#endif  // !__METAL_VERSION__
