// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_v1243_nc_ik2.h - Backend-neutral CUDA / HIP / SYCL / Metal / EMU GPU kernels
// for Track 3B (v1.2.43 NemoChonk & Inkling 2 Mini standalone catch-up):
//   1. NemoChonk seal4 4-bit streaming KV codec (pack, unpack, streaming Q.K dot)
//   2. NemoChonk Q8_0 float-activation dense/draft GEMV (MAYA_NC_Q8_FLOAT=1, 1..8 rows)
//   3. NemoChonk Q8_0 -> BF16 short MTP draft vocab head builder (MAYA_NC_MTP_DRAFT_VOCAB)
//   4. ik2 IK2_CAPE_POOL prefill expert pooling (Neumaier FP32 sum + NaN-safe top-pool mask + pooled top-K)
//   5. ik2 IK2_CASE_SKIP contribution-aware decode expert skipping (sig * |sd_t[e]| without gate renorm)
#pragma once

#include "q4_gpu.h"
#include "q4k_w34.h"

#include <cstdint>

// ================================================================================================
// 1. NemoChonk seal4 4-bit Streaming KV Codec (18 bytes per 32 elements: FP16 scale + 16 packed bytes)
// ================================================================================================

constexpr int q4k_seal4_blk_elems = 32;
constexpr int q4k_seal4_blk_bytes = 18;  // 2B FP16 scale + 16B packed signed [-7..+7] nibbles (+8 bias)
constexpr int q4k_seal4_nt        = 256;

struct q4a_seal4_codec {
    const float * src_f32 = nullptr;  // [n_rows, dim] FP32
    uint8_t *     dst_q4  = nullptr;  // [n_rows, (dim/32)*18]
    const uint8_t * src_q4 = nullptr; // [n_rows, (dim/32)*18]
    float *       dst_f32 = nullptr;  // [n_rows, dim] FP32
    int32_t       n_rows  = 0;
    int32_t       dim     = 0;        // multiple of 32
};

struct q4a_seal4_dot {
    const float *   q       = nullptr;  // [dim] FP32 query
    const uint8_t * k_q4    = nullptr;  // [n_keys, (dim/32)*18] packed seal4 keys
    float *         scores  = nullptr;  // [n_keys] output Q.K * scale
    float           scale   = 1.0f;
    int32_t         n_keys  = 0;
    int32_t         dim     = 0;        // multiple of 32
};

template <int NT>
Q4_DEV void q4k_nc_seal4_pack(const q4_item & it, unsigned char * /*lds*/, const q4a_seal4_codec a) {
    static_assert(NT == 256, "q4k_nc_seal4_pack: NT must be 256");
    const int nb     = a.dim / q4k_seal4_blk_elems;
    const int blk_id = it.bx() * NT + it.tid();
    const int total  = a.n_rows * nb;
    if (blk_id >= total) return;

    const int row = blk_id / nb;
    const int bi  = blk_id - row * nb;
    const float * x = a.src_f32 + (size_t) row * (size_t) a.dim + (size_t) bi * 32u;
    uint8_t *     o = a.dst_q4  + ((size_t) row * (size_t) nb + (size_t) bi) * (size_t) q4k_seal4_blk_bytes;

    float amax = 0.0f;
    Q4_UNROLL
    for (int k = 0; k < 32; ++k) {
        const float av = q4_fabsf(x[k]);
        if (av > amax) amax = av;
    }
    const float    sc   = amax / 7.0f;
    const uint16_t sch  = q4w34_f32_to_f16(sc);
    const float    sc_r = q4_f16_to_f32(sch);
    const float    inv  = sc_r > 0.0f ? (1.0f / sc_r) : 0.0f;
    o[0] = (uint8_t) (sch & 0xffu);
    o[1] = (uint8_t) ((sch >> 8) & 0xffu);

    Q4_UNROLL
    for (int k = 0; k < 16; ++k) {
        int q0 = (int) q4x_roundf(x[2 * k]     * inv);
        int q1 = (int) q4x_roundf(x[2 * k + 1] * inv);
        if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
        if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
        o[2 + k] = (uint8_t) (((q0 + 8) & 0x0fu) | (((q1 + 8) & 0x0fu) << 4));
    }
}

template <int NT>
Q4_DEV void q4k_nc_seal4_unpack(const q4_item & it, unsigned char * /*lds*/, const q4a_seal4_codec a) {
    static_assert(NT == 256, "q4k_nc_seal4_unpack: NT must be 256");
    const int nb     = a.dim / q4k_seal4_blk_elems;
    const int blk_id = it.bx() * NT + it.tid();
    const int total  = a.n_rows * nb;
    if (blk_id >= total) return;

    const int row = blk_id / nb;
    const int bi  = blk_id - row * nb;
    const uint8_t * in  = a.src_q4  + ((size_t) row * (size_t) nb + (size_t) bi) * (size_t) q4k_seal4_blk_bytes;
    float *         out = a.dst_f32 + (size_t) row * (size_t) a.dim + (size_t) bi * 32u;

    const uint16_t sch = (uint16_t) in[0] | ((uint16_t) in[1] << 8);
    const float    sc  = q4_f16_to_f32(sch);
    Q4_UNROLL
    for (int k = 0; k < 16; ++k) {
        const uint8_t b  = in[2 + k];
        const int     q0 = (int) (b & 0x0fu) - 8;
        const int     q1 = (int) ((b >> 4) & 0x0fu) - 8;
        out[2 * k]     = (float) q0 * sc;
        out[2 * k + 1] = (float) q1 * sc;
    }
}

template <int NT>
Q4_DEV void q4k_nc_seal4_dot(const q4_item & it, unsigned char * /*lds*/, const q4a_seal4_dot a) {
    static_assert(NT == 256, "q4k_nc_seal4_dot: NT must be 256");
    const int key = it.bx() * NT + it.tid();
    if (key >= a.n_keys) return;

    const int nb = a.dim / q4k_seal4_blk_elems;
    const uint8_t * row = a.k_q4 + (size_t) key * (size_t) nb * (size_t) q4k_seal4_blk_bytes;
    float acc = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b = row + (size_t) bi * (size_t) q4k_seal4_blk_bytes;
        const uint16_t  sch = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
        const float     sc  = q4_f16_to_f32(sch);
        const float *   qb  = a.q + (size_t) bi * 32u;
        float s = 0.0f;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) {
            const uint8_t byte = b[2 + k];
            const int     q0   = (int) (byte & 0x0fu) - 8;
            const int     q1   = (int) ((byte >> 4) & 0x0fu) - 8;
            s = s + (float) q0 * qb[2 * k] + (float) q1 * qb[2 * k + 1];
        }
        acc = acc + sc * s;
    }
    a.scores[key] = acc * a.scale;
}

// ================================================================================================
// 2. NemoChonk Q8_0 Float-Activation Dense/Draft GEMV (MAYA_NC_Q8_FLOAT=1, 1..8 rows)
// ================================================================================================

constexpr int q4k_q8f_nt = 256;  // 16 groups of 16 lanes => 16 output columns per block

struct q4a_q8_float_gemv {
    const uint8_t * w      = nullptr;  // [n_out, (n_in/32)*34] Q8_0 weights
    const float *   x      = nullptr;  // [n_rows, n_in] FP32 activations (never quantized to int8)
    float *         y      = nullptr;  // [n_rows, n_out] FP32 outputs
    int32_t         n_rows = 0;        // 1..8
    int32_t         n_out  = 0;
    int32_t         n_in   = 0;        // multiple of 32
};

template <int NT>
Q4_DEV void q4k_nc_q8_float_gemv(const q4_item & it, unsigned char * /*lds*/, const q4a_q8_float_gemv a) {
    static_assert(NT == 256, "q4k_nc_q8_float_gemv: NT must be 256");
    const int lane16 = q4_lane16(it);
    const int grp16  = q4_group16(it);
    const int out_r  = it.bx() * (NT / 16) + grp16;
    const int nb     = a.n_in / 32;
    const size_t rb  = (size_t) nb * 34u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int nr = a.n_rows <= 8 ? a.n_rows : 8;

    if (out_r < a.n_out) {
        const uint8_t * const wrow = a.w + (size_t) out_r * rb;
        for (int bi = lane16; bi < nb; bi += 16) {
            const uint8_t * const b  = wrow + (size_t) bi * 34u;
            const uint16_t        dh = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
            const float           d  = q4_f16_to_f32(dh);
            const int8_t * const  qs = reinterpret_cast<const int8_t *>(b + 2);
            for (int r = 0; r < nr; ++r) {
                const float * const xb = a.x + (size_t) r * (size_t) a.n_in + (size_t) bi * 32u;
                float s = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 32; ++k) {
                    s = s + (float) qs[k] * xb[k];
                }
                acc[r] = acc[r] + d * s;
            }
        }
    }

    for (int r = 0; r < nr; ++r) {
        const float tot = q4_sum16(it, acc[r]);
        if (out_r < a.n_out && lane16 == 0) {
            a.y[(size_t) r * (size_t) a.n_out + (size_t) out_r] = tot;
        }
    }
}

// ================================================================================================
// 3. NemoChonk Q8_0 -> BF16 Short MTP Draft Vocab Head Builder (9615e74d)
// ================================================================================================

constexpr int q4k_dhead_q8_nt = 256;

struct q4a_dhead_put_q8 {
    const uint8_t * src_q8   = nullptr;  // [vocab, (dim/32)*34] full Q8_0 output head
    const int32_t * pick_ids = nullptr;  // [k_vocab] selected vocabulary row indices
    uint16_t *      dst_bf16 = nullptr;  // [k_vocab, dim] compact BF16 draft head
    int32_t         k_vocab  = 0;
    int32_t         dim      = 0;        // multiple of 32
};

template <int NT>
Q4_DEV void q4k_nc_dhead_put_q8(const q4_item & it, unsigned char * /*lds*/, const q4a_dhead_put_q8 a) {
    static_assert(NT == 256, "q4k_nc_dhead_put_q8: NT must be 256");
    const int slot = it.by();
    if (slot >= a.k_vocab) return;
    const int nb  = a.dim / 32;
    const int bi  = it.bx() * NT + it.tid();
    if (bi >= nb) return;

    const int32_t vid = a.pick_ids[slot];
    const size_t  rb  = (size_t) nb * 34u;
    const uint8_t * b = a.src_q8 + (size_t) vid * rb + (size_t) bi * 34u;
    const uint16_t dh = (uint16_t) b[0] | ((uint16_t) b[1] << 8);
    const float    d  = q4_f16_to_f32(dh);
    const int8_t * qs = reinterpret_cast<const int8_t *>(b + 2);
    uint16_t *    dst = a.dst_bf16 + (size_t) slot * (size_t) a.dim + (size_t) bi * 32u;
    Q4_UNROLL
    for (int k = 0; k < 32; ++k) {
        dst[k] = q4_f32_to_bf16((float) qs[k] * d);
    }
}

// ================================================================================================
// 4. ik2 IK2_CAPE_POOL Prefill Expert Pooling (fa27b5d7)
// ================================================================================================

constexpr int q4k_cape_nt = 128;

struct q4a_ik2_cape_mask {
    const float * logits    = nullptr;  // [T, E] router logits
    const float * bias      = nullptr;  // optional [E] routing bias (nullptr => 0)
    uint32_t *    pool_mask = nullptr;  // [(E+31)/32] output expert pool bitmask
    int32_t       T         = 0;
    int32_t       E         = 0;        // <= 128
    int32_t       pool_size = 0;
};

struct q4a_ik2_route_cape {
    const float *    logits    = nullptr;  // [T, E]
    const float *    bias      = nullptr;  // optional [E]
    const uint32_t * pool_mask = nullptr;  // [(E+31)/32]
    int32_t *        top_ids   = nullptr;  // [T, K]
    float *          top_wts   = nullptr;  // [T, K]
    float            scale     = 1.0f;
    int32_t          T         = 0;
    int32_t          E         = 0;        // <= 128
    int32_t          K         = 0;        // <= 16
};

Q4_HD size_t q4a_ik2_cape_lds(int E) {
    const int n = E > q4k_cape_nt ? E : q4k_cape_nt;
    return (((size_t) n * 2u * sizeof(float) + 32u) + 15u) & ~(size_t) 15u;
}

template <int NT>
Q4_DEV void q4k_ik2_cape_pool_mask(const q4_item & it, unsigned char * lds, const q4a_ik2_cape_mask a) {
    static_assert(NT == 128, "q4k_ik2_cape_pool_mask: NT must be 128");
    float * scores = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * used = q4_lds_take<int32_t>(lds, (size_t) NT);
    const int e = it.tid();

    // Neumaier compensated FP32 sum of finite sigmoid(logit) across T tokens (NaNs contribute 0).
    float sum = 0.0f;
    float comp = 0.0f;
    int finite_any = 0;
    if (e < a.E) {
        const float b = (a.bias != nullptr) ? a.bias[e] : 0.0f;
        for (int t = 0; t < a.T; ++t) {
            const float lg = a.logits[(size_t) t * (size_t) a.E + (size_t) e];
            if (lg == lg) {
                const float sl = 1.0f / (1.0f + q4_expf(-lg));
                const float v  = sl + b;
                if (v == v) {
                    const float tmp = sum + v;
                    if (q4_fabsf(sum) >= q4_fabsf(v)) comp = comp + ((sum - tmp) + v);
                    else                              comp = comp + ((v - tmp) + sum);
                    sum = tmp;
                    finite_any = 1;
                }
            }
        }
    }
    scores[e] = (e < a.E && finite_any) ? (sum + comp) : -3.402823466e+38f;
    used[e]   = (e < a.E) ? 0 : 1;
    q4_sync(it);

    if (e == 0) {
        const int nwords = (a.E + 31) / 32;
        for (int w = 0; w < nwords; ++w) a.pool_mask[w] = 0u;
        const int target = a.pool_size < a.E ? a.pool_size : a.E;
        for (int pick = 0; pick < target; ++pick) {
            int   best_e = -1;
            float best_s = -3.402823466e+38f;
            for (int j = 0; j < a.E; ++j) {
                if (used[j]) continue;
                const float s = scores[j];
                if (best_e < 0 || s > best_s) {
                    best_s = s;
                    best_e = j;
                }
            }
            if (best_e >= 0) {
                used[best_e] = 1;
                a.pool_mask[best_e >> 5] |= (1u << (best_e & 31));
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_ik2_route_cape(const q4_item & it, unsigned char * lds, const q4a_ik2_route_cape a) {
    static_assert(NT == 128, "q4k_ik2_route_cape: NT must be 128");
    float * sv = q4_lds_take<float>(lds, (size_t) NT);
    float * ss = q4_lds_take<float>(lds, (size_t) NT);
    const int t = it.bx();
    const int e = it.tid();
    if (t >= a.T) return;

    const bool in_pool = (e < a.E) && (a.pool_mask == nullptr || ((a.pool_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
    float sl = 0.0f;
    float v  = -3.402823466e+38f;
    if (in_pool) {
        const float lg = a.logits[(size_t) t * (size_t) a.E + (size_t) e];
        if (lg == lg) {
            sl = 1.0f / (1.0f + q4_expf(-lg));
            const float b = (a.bias != nullptr) ? a.bias[e] : 0.0f;
            const float vv = sl + b;
            if (vv == vv) v = vv;
        }
    }
    sv[e] = v;
    ss[e] = sl;
    q4_sync(it);

    if (e == 0) {
        int32_t picks[16];
        float   sigs[16];
        float   sig_sum = 0.0f;
        uint32_t chosen[4] = {0u, 0u, 0u, 0u};
        for (int k = 0; k < a.K; ++k) {
            int   best_e = -1;
            float best_v = -3.402823466e+38f;
            for (int j = 0; j < a.E; ++j) {
                if ((chosen[j >> 5] >> (j & 31)) & 1u) continue;
                const bool ok = (a.pool_mask == nullptr) || (((a.pool_mask[j >> 5] >> (j & 31)) & 1u) != 0u);
                if (!ok) continue;
                if (best_e < 0 || sv[j] > best_v) {
                    best_v = sv[j];
                    best_e = j;
                }
            }
            if (best_e < 0) best_e = 0;
            chosen[best_e >> 5] |= (1u << (best_e & 31));
            picks[k] = best_e;
            sigs[k]  = ss[best_e];
            sig_sum  = sig_sum + ss[best_e];
        }
        const float inv = a.scale / (sig_sum + 1e-20f);
        for (int k = 0; k < a.K; ++k) {
            a.top_ids[(size_t) t * (size_t) a.K + (size_t) k] = picks[k];
            a.top_wts[(size_t) t * (size_t) a.K + (size_t) k] = sigs[k] * inv;
        }
    }
}

// ================================================================================================
// 5. ik2 IK2_CASE_SKIP Contribution-Aware Decode Expert Skipping (c5cbaff2 / 9519ea81)
// ================================================================================================

constexpr int q4k_case_nt = 128;

struct q4a_ik2_case_skip {
    const float * logits       = nullptr;  // [E] single-token decode logits
    const float * bias         = nullptr;  // optional [E]
    const float * sd_t         = nullptr;  // optional [E] down-projection expert scale
    int32_t *     top_ids      = nullptr;  // [K]
    float *       top_wts      = nullptr;  // [K] (0.0f for skipped slots; surviving gates NOT renormalized)
    uint32_t *    skipped_mask = nullptr;  // [1] bitmask of skipped slot indices [0..K-1]
    float         scale        = 1.0f;
    int32_t       E            = 0;        // <= 128
    int32_t       K            = 0;        // <= 16
    int32_t       case_skip     = 0;       // 0 => bit-identical plain routing
    int32_t       profimoe_drop = 0;       // ProFiMoE (arXiv:2612.38535): PAA + OMR when case_skip == 0 && K == 8
};

template <int NT>
Q4_DEV void q4k_ik2_route_case_skip(const q4_item & it, unsigned char * lds, const q4a_ik2_case_skip a) {
    static_assert(NT == 128, "q4k_ik2_route_case_skip: NT must be 128");
    float * sv = q4_lds_take<float>(lds, (size_t) NT);
    float * ss = q4_lds_take<float>(lds, (size_t) NT);
    const int e = it.tid();

    float sl = 0.0f;
    float v  = -3.402823466e+38f;
    if (e < a.E) {
        const float lg = a.logits[e];
        sl = 1.0f / (1.0f + q4_expf(-lg));
        v  = sl + ((a.bias != nullptr) ? a.bias[e] : 0.0f);
    }
    sv[e] = v;
    ss[e] = sl;
    q4_sync(it);

    if (e == 0) {
        int32_t  picks[16];
        float    sigs[16];
        float    sal[16];
        float    sig_sum   = 0.0f;
        uint32_t chosen[4] = {0u, 0u, 0u, 0u};

        for (int k = 0; k < a.K; ++k) {
            int   best_e = -1;
            float best_v = -3.402823466e+38f;
            for (int j = 0; j < a.E; ++j) {
                if ((chosen[j >> 5] >> (j & 31)) & 1u) continue;
                if (best_e < 0 || sv[j] > best_v) {
                    best_v = sv[j];
                    best_e = j;
                }
            }
            if (best_e < 0) best_e = 0;
            chosen[best_e >> 5] |= (1u << (best_e & 31));
            picks[k] = best_e;
            sigs[k]  = ss[best_e];
            sig_sum  = sig_sum + ss[best_e];
            const float sd = (a.sd_t != nullptr) ? q4_fabsf(a.sd_t[best_e]) : 1.0f;
            sal[k]   = ss[best_e] * sd;
        }

        uint32_t drop_mask = 0u;
        float    omr       = 1.0f;
        // Opt-in CASE (arXiv:2612.18209): skip case_skip lowest-contribution decode experts without renormalizing.
        // Opt-in ProFiMoE (arXiv:2612.38535): PAA + first-order Observed-Mass Rescaling (OMR) when case_skip == 0.
        const bool use_profimoe = (a.case_skip <= 0 && a.profimoe_drop > 0 && a.K == 8 && a.profimoe_drop < a.K);
        const int  n_drop       = (a.case_skip > 0 && a.K > 1)
                                      ? (a.case_skip < a.K ? a.case_skip : (a.K - 1))
                                      : (use_profimoe ? a.profimoe_drop : 0);
        if (n_drop > 0 && a.K > 1) {
            for (int r = 0; r < n_drop; ++r) {
                int   lo = -1;
                float lv = 3.402823466e+38f;
                for (int k = 0; k < a.K; ++k) {
                    if ((drop_mask & (1u << k)) != 0u) continue;
                    if (lo < 0 || sal[k] < lv) {
                        lv = sal[k];
                        lo = k;
                    }
                }
                if (lo >= 0) drop_mask |= (1u << lo);
            }
            if (use_profimoe) {
                float kept_sig = 0.0f;
                for (int k = 0; k < a.K; ++k) {
                    if ((drop_mask & (1u << k)) == 0u) kept_sig = kept_sig + sigs[k];
                }
                const float cov = kept_sig / (sig_sum + 1e-20f);
                omr = 1.0f / (0.5f + 0.5f * cov);
            }
        }
        if (a.skipped_mask != nullptr) *a.skipped_mask = drop_mask;

        const float inv = a.scale / (sig_sum + 1e-20f);
        for (int k = 0; k < a.K; ++k) {
            const bool  skip = ((drop_mask & (1u << k)) != 0u);
            const float wk   = sigs[k] * inv;
            a.top_ids[k]     = picks[k];
            a.top_wts[k]     = skip ? 0.0f : (use_profimoe ? (wk * omr) : wk);
        }
    }
}
