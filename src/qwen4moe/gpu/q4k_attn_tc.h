// Project Maya - qwen4moe
//
// gpu/q4k_attn_fast.h - fast-path attention and QSA indexer kernels (used when --repeatable is off):
//   q4k_qsa_score_fast<256>     coalesced F16/F32/Q8_0 indexer scoring with 4-head key reuse (16 pools/CTA);
//   q4k_qsa_topk_fast<512>      on-device 3-pass radix top-k over visible pools, ascending output padded with -1;
//   q4k_attn_split_fast<256,D>  GQA-grouped split-KV FlashDecoding (up to 8 query heads per KV load);
//   q4k_attn_tc<128>            Ampere+ (sm_80+) F16 Tensor Core FlashAttention / split-KV for hd=256, F16 KV;
//   q4k_attn_merge_fast<256>    merges split-KV partials and applies the attention output sigmoid gate.
#pragma once

#include "../q4_dev_forward.h"
#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"

#include <cstdint>

struct q4a_attn_fast {
    q4a_fb  fb{};
    float * part_o  = nullptr;  // [(T * nh) * ns * hd]
    float * part_ml = nullptr;  // [(T * nh) * ns * 2]  ({m, l} per split)
    int32_t ns      = 1;        // KV splits (1 .. 64)
    int32_t n_hg    = 1;        // 8-head chunks per KV head (for split_fast)
    int32_t bq      = 1;        // tokens per CTA in TC kernel (1 or 2)
};

constexpr int q4kf_topk_lds = q4a_topk_bins * 4 + (512 + 32) * 4 + 16;

// Group-local bytes for q4k_attn_tc<128>: qs[16][264] + kv[32][264] + ps[16][40] + reds + key metadata (aligned)
constexpr size_t q4kf_tc_lds          = 29696u;
constexpr size_t q4kf_qsa_score_tc_lds = 35840u;  // qs[64][136]*2 + ks[64][136]*2 + kp_ptrs[64]*8 = 35328 -> 35840 B
constexpr size_t q4kf_tc_bq4_dense_lds  = 38400u;  // qs[32][264]*2 + kv[32][264]*2 + ps[32][40]*2 + reds + meta
constexpr size_t q4kf_tc_bq4_qsa_lds    = 46848u;  // + u_entry[2064]*4 = 46416 -> 46848 B (<= 48 KiB)
constexpr size_t q4kf_tc_bq16_dense_lds = 95232u;  // XOR qs[128][256]*2 + kv[32][256]*2 + ps[128][40]*2 + reds + meta (94992 B)
constexpr size_t q4kf_tc_bq16_qsa_lds   = 99328u;  // + u_entry[1040]*4 = 99152 -> 99328 B (<= 101376 B sm_86 opt-in)
constexpr size_t q4kf_tc_fa2_dense_lds  = 49920u;  // XOR qs[64][256]*2 + kv[32][256]*2 + key_ids/k/v = 49792 -> 49920 B (2 CTAs/SM!)
constexpr size_t q4kf_tc_fa2_qsa_lds    = 49920u;  // XOR qs[64][256]*2 + kv[32][256]*2 + tile_ent/k/v + meta = 49376 -> 49920 B (2 CTAs/SM!)

Q4_DEV uint64_t q4kf_row_bytes(uint32_t ty, int32_t n) {
    return ty == q4a_kv_f32 ? (uint64_t) n * 4u
         : ty == q4a_kv_q8_0 ? (uint64_t) (n / 32) * 34u
                             : (uint64_t) n * 2u;
}

Q4_DEV uint8_t * q4kf_page_base(const q4a_kv & kv, int32_t slot, int32_t cell) {
    const int32_t pg = kv.page_tab[(int64_t) slot * kv.max_pages + cell / kv.page_cells];
    return q4a_page_base(kv, pg);
}

Q4_DEV uint32_t q4kf_score_key(float s) {
    const uint32_t u = q4_as_u32(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

Q4_DEV int32_t q4kf_count_picks(const int32_t * pk, int32_t n_top) {
    int32_t lo = 0, hi = n_top;
    while (lo < hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (pk[mid] >= 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

Q4_DEV int32_t q4kf_kept_cell(const int32_t * pk, int32_t cnt, int32_t kp, int32_t rank, int32_t j) {
    if (pk == nullptr) {
        return j;
    }
    if (j < cnt * kp) {
        return pk[j / kp] * kp + j % kp;
    }
    return rank - ((rank + 1) % kp) + 1 + (j - cnt * kp);
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_score_fast<256>: 16 groups of 16 lanes = 16 pools per CTA; caches Q_idx in LDS and reuses each K pool
// load across up to 4 indexer query heads at once.

template <int NT> Q4_DEV void q4k_qsa_score_fast(const q4_item & it, unsigned char * lds, const q4a_fb & a) {
    static_assert(NT == 256, "q4k_qsa_score_fast: NT = 256");
    const int t    = it.by();
    const int g    = q4_group16(it);
    const int l    = q4_lane16(it);
    const int p    = it.bx() * (NT / 16) + g;
    const int ih   = a.n;
    const int idim = a.kv.hd;
    const int ni   = ih * idim;

    float * qs = reinterpret_cast<float *>(lds);
    for (int i = it.tid(); i < ni; i += NT) {
        qs[i] = a.a[(int64_t) t * ni + i];
    }
    q4_sync(it);

    const int      n0      = a.step != nullptr ? a.step->n0 : a.n0;
    const int      slot    = a.step != nullptr ? a.step->slot : a.slot;
    const int      n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
    const int      rank    = n0 + t;
    const int      vis_raw = (rank + 1) / a.kp;
    const int      vis     = vis_raw < n_pools ? vis_raw : n_pools;
    const bool     vis_p   = p < vis;
    const uint32_t ty      = a.kv.kv_type;
    const uint64_t rb      = q4kf_row_bytes(ty, idim);
    const int      ppp     = a.kv.page_cells / a.kp;
    const uint8_t * kp     = vis_p ? (q4kf_page_base(a.kv, slot, p * a.kp) + a.kv.kp_off + (uint64_t) (p % ppp) * rb)
                                   : nullptr;

    float s = 0.0f;
    if (ty == q4a_kv_f16 && (idim & 7) == 0) {
        for (int h0 = 0; h0 < ih; h0 += 4) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (vis_p) {
                for (int c = l * 8; c < idim; c += 128) {
                    const q4_u4 kv = q4_ld_u4(kp + (uint64_t) c * 2u);
                    const float k0 = q4_f16_lo(kv.x), k1 = q4_f16_hi(kv.x);
                    const float k2 = q4_f16_lo(kv.y), k3 = q4_f16_hi(kv.y);
                    const float k4 = q4_f16_lo(kv.z), k5 = q4_f16_hi(kv.z);
                    const float k6 = q4_f16_lo(kv.w), k7 = q4_f16_hi(kv.w);
                    if (h0 + 0 < ih) {
                        const float * qh = qs + (h0 + 0) * idim + c;
                        const q4_f4   q0 = q4_ld_f4(qh);
                        const q4_f4   q1 = q4_ld_f4(qh + 4);
                        acc0 = q4_fma(q0.x, k0, acc0);
                        acc0 = q4_fma(q0.y, k1, acc0);
                        acc0 = q4_fma(q0.z, k2, acc0);
                        acc0 = q4_fma(q0.w, k3, acc0);
                        acc0 = q4_fma(q1.x, k4, acc0);
                        acc0 = q4_fma(q1.y, k5, acc0);
                        acc0 = q4_fma(q1.z, k6, acc0);
                        acc0 = q4_fma(q1.w, k7, acc0);
                    }
                    if (h0 + 1 < ih) {
                        const float * qh = qs + (h0 + 1) * idim + c;
                        const q4_f4   q0 = q4_ld_f4(qh);
                        const q4_f4   q1 = q4_ld_f4(qh + 4);
                        acc1 = q4_fma(q0.x, k0, acc1);
                        acc1 = q4_fma(q0.y, k1, acc1);
                        acc1 = q4_fma(q0.z, k2, acc1);
                        acc1 = q4_fma(q0.w, k3, acc1);
                        acc1 = q4_fma(q1.x, k4, acc1);
                        acc1 = q4_fma(q1.y, k5, acc1);
                        acc1 = q4_fma(q1.z, k6, acc1);
                        acc1 = q4_fma(q1.w, k7, acc1);
                    }
                    if (h0 + 2 < ih) {
                        const float * qh = qs + (h0 + 2) * idim + c;
                        const q4_f4   q0 = q4_ld_f4(qh);
                        const q4_f4   q1 = q4_ld_f4(qh + 4);
                        acc2 = q4_fma(q0.x, k0, acc2);
                        acc2 = q4_fma(q0.y, k1, acc2);
                        acc2 = q4_fma(q0.z, k2, acc2);
                        acc2 = q4_fma(q0.w, k3, acc2);
                        acc2 = q4_fma(q1.x, k4, acc2);
                        acc2 = q4_fma(q1.y, k5, acc2);
                        acc2 = q4_fma(q1.z, k6, acc2);
                        acc2 = q4_fma(q1.w, k7, acc2);
                    }
                    if (h0 + 3 < ih) {
                        const float * qh = qs + (h0 + 3) * idim + c;
                        const q4_f4   q0 = q4_ld_f4(qh);
                        const q4_f4   q1 = q4_ld_f4(qh + 4);
                        acc3 = q4_fma(q0.x, k0, acc3);
                        acc3 = q4_fma(q0.y, k1, acc3);
                        acc3 = q4_fma(q0.z, k2, acc3);
                        acc3 = q4_fma(q0.w, k3, acc3);
                        acc3 = q4_fma(q1.x, k4, acc3);
                        acc3 = q4_fma(q1.y, k5, acc3);
                        acc3 = q4_fma(q1.z, k6, acc3);
                        acc3 = q4_fma(q1.w, k7, acc3);
                    }
                }
            }
            const float d0 = q4_sum16(it, acc0);
            const float d1 = q4_sum16(it, acc1);
            const float d2 = q4_sum16(it, acc2);
            const float d3 = q4_sum16(it, acc3);
            if (vis_p) {
                if (h0 + 0 < ih) {
                    s = q4_fma(d0 > 0.0f ? d0 : 0.0f, a.alpha, s);
                }
                if (h0 + 1 < ih) {
                    s = q4_fma(d1 > 0.0f ? d1 : 0.0f, a.alpha, s);
                }
                if (h0 + 2 < ih) {
                    s = q4_fma(d2 > 0.0f ? d2 : 0.0f, a.alpha, s);
                }
                if (h0 + 3 < ih) {
                    s = q4_fma(d3 > 0.0f ? d3 : 0.0f, a.alpha, s);
                }
            }
        }
    } else {
        for (int h = 0; h < ih; ++h) {
            float acc = 0.0f;
            if (vis_p) {
                const float * qh = qs + h * idim;
                for (int c = l; c < idim; c += 16) {
                    acc = q4_fma(qh[c], q4k_kv_get(ty, kp, c), acc);
                }
            }
            const float d = q4_sum16(it, acc);
            if (vis_p) {
                s = q4_fma(d > 0.0f ? d : 0.0f, a.alpha, s);
            }
        }
    }
    if (l == 0 && p < a.ldy) {
        a.y[(int64_t) t * a.ldy + p] = vis_p ? (s + 0.0f) : q4_neg_inf();
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_score_tc<128>: Ampere+ (sm_80+) F16 Tensor Core indexer scoring (16 tokens x 64 pools per CTA,
// hd == 128, ih == 4, F16 KV). Reduces across all 4 indexer heads in registers via 2 warp shuffles.

template <int NT> Q4_DEV void q4k_qsa_score_tc(const q4_item & it, unsigned char * lds, const q4a_fb & a) {
    static_assert(NT == 128, "q4k_qsa_score_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BT = 16, BP = 64, HD = 128, STR = 136, IH = 4;
    const int     p0      = it.bx() * BP;
    const int     t0      = it.by() * BT;
    const int     tid     = it.tid();
    const int     warp    = tid >> 5;
    const int     lane    = tid & 31;
    const int     wm      = warp >> 1;  // 0..1 (32 rows = 8 tokens x 4 heads)
    const int     wn      = warp & 1;   // 0..1 (32 pools = 4 n8 tiles)
    const int     g       = lane >> 2;
    const int     tr      = lane & 3;
    const int     n0      = a.step != nullptr ? a.step->n0 : a.n0;
    const int     slot    = a.step != nullptr ? a.step->slot : a.slot;
    const int     n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
    const int     ppp     = a.kv.page_cells / a.kp;
    const uint64_t rb     = (uint64_t) HD * 2u;

    unsigned char * lp      = lds;
    uint16_t *      qs      = q4_lds_take<uint16_t>(lp, BT * IH * STR);  // [64][136] = 17408 B
    uint16_t *      ks      = q4_lds_take<uint16_t>(lp, BP * STR);       // [64][136] = 17408 B
    uint64_t *      kp_ptrs = q4_lds_take<uint64_t>(lp, BP);             // [64]      =   512 B

    const uint8_t * pg0       = q4kf_page_base(a.kv, slot, 0);
    const uint64_t  fallback  = (uint64_t) (uintptr_t) (pg0 + a.kv.kp_off);
    if (tid < BP) {
        const int p = p0 + tid;
        if (p < n_pools) {
            const uint8_t * pg = q4kf_page_base(a.kv, slot, p * a.kp);
            kp_ptrs[tid]       = (uint64_t) (uintptr_t) (pg + a.kv.kp_off + (uint64_t) (p % ppp) * rb);
        } else {
            kp_ptrs[tid] = 0u;
        }
    }

    // Stage Q[16*4][128] FP32 -> F16
    for (int e = tid; e < (BT * IH) * (HD / 4); e += NT) {
        const int row = e >> 5;  // 0..63
        const int dd  = (e & 31) << 2;
        const int gt  = t0 + (row >> 2);
        const int h   = row & 3;
        if (gt < a.T) {
            const q4_f4 fv            = q4_ld_f4(a.a + ((int64_t) gt * IH + h) * HD + dd);
            qs[row * STR + dd + 0]    = q4_f32_to_f16_fast(fv.x);
            qs[row * STR + dd + 1]    = q4_f32_to_f16_fast(fv.y);
            qs[row * STR + dd + 2]    = q4_f32_to_f16_fast(fv.z);
            qs[row * STR + dd + 3]    = q4_f32_to_f16_fast(fv.w);
        } else {
            qs[row * STR + dd + 0] = 0u;
            qs[row * STR + dd + 1] = 0u;
            qs[row * STR + dd + 2] = 0u;
            qs[row * STR + dd + 3] = 0u;
        }
    }
    q4_sync(it);

    // Stage K_pool[64][128] F16 via cp.async16
    Q4_UNROLL
    for (int e = tid; e < BP * (HD / 8); e += NT) {
        const int      lp_i = e >> 4;
        const int      vv   = e & 15;
        const uint64_t ptr  = kp_ptrs[lp_i];
        const bool     ok   = ptr != 0u;
        q4_cp_async16(&ks[lp_i * STR + vv * 8],
                      reinterpret_cast<const uint8_t *>((uintptr_t) (ok ? ptr : fallback)) + (uint64_t) vv * 16u,
                      ok ? 16 : 0);
    }
    q4_cp_async_commit();
    q4_cp_async_wait0();
    q4_sync(it);

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }
    const int m_base = wm * 32;
    const int n_base = wn * 32;
    Q4_UNROLL
    for (int k0 = 0; k0 < HD; k0 += 16) {
        uint32_t qa0[4], qa1[4], kb0[4], kb1[4];
        q4_ldmatrix4(qa0, &qs[(m_base + 0 + (lane & 15)) * STR + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(qa1, &qs[(m_base + 16 + (lane & 15)) * STR + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(kb0, &ks[(n_base + 0 + (lane & 15)) * STR + k0 + (lane >> 4) * 8]);
        q4_ldmatrix4(kb1, &ks[(n_base + 16 + (lane & 15)) * STR + k0 + (lane >> 4) * 8]);
        q4_mma_f16_m16n8k16(c[0][0], qa0, kb0[0], kb0[2]);
        q4_mma_f16_m16n8k16(c[0][1], qa0, kb0[1], kb0[3]);
        q4_mma_f16_m16n8k16(c[0][2], qa0, kb1[0], kb1[2]);
        q4_mma_f16_m16n8k16(c[0][3], qa0, kb1[1], kb1[3]);
        q4_mma_f16_m16n8k16(c[1][0], qa1, kb0[0], kb0[2]);
        q4_mma_f16_m16n8k16(c[1][1], qa1, kb0[1], kb0[3]);
        q4_mma_f16_m16n8k16(c[1][2], qa1, kb1[0], kb1[2]);
        q4_mma_f16_m16n8k16(c[1][3], qa1, kb1[1], kb1[3]);
    }

    // ReLU * alpha + 4-head warp reduction (g & 3 == head 0..3 -> xor 4, xor 8)
    const bool lead = (g & 3) == 0;
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int t_lo = t0 + ((m_base + mi * 16 + g) >> 2);
        const int t_hi = t0 + ((m_base + mi * 16 + g + 8) >> 2);
        const int v_lo = ((n0 + t_lo + 1) / a.kp) < n_pools ? ((n0 + t_lo + 1) / a.kp) : n_pools;
        const int v_hi = ((n0 + t_hi + 1) / a.kp) < n_pools ? ((n0 + t_hi + 1) / a.kp) : n_pools;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int p_lo = p0 + n_base + nj * 8 + 2 * tr;
            const int p_hi = p_lo + 1;
            float     s0   = (c[mi][nj][0] > 0.0f ? c[mi][nj][0] : 0.0f) * a.alpha;
            float     s1   = (c[mi][nj][1] > 0.0f ? c[mi][nj][1] : 0.0f) * a.alpha;
            float     s2   = (c[mi][nj][2] > 0.0f ? c[mi][nj][2] : 0.0f) * a.alpha;
            float     s3   = (c[mi][nj][3] > 0.0f ? c[mi][nj][3] : 0.0f) * a.alpha;
            s0 += q4_shfl_xor(it, s0, 4); s0 += q4_shfl_xor(it, s0, 8);
            s1 += q4_shfl_xor(it, s1, 4); s1 += q4_shfl_xor(it, s1, 8);
            s2 += q4_shfl_xor(it, s2, 4); s2 += q4_shfl_xor(it, s2, 8);
            s3 += q4_shfl_xor(it, s3, 4); s3 += q4_shfl_xor(it, s3, 8);
            if (lead) {
                if (t_lo < a.T) {
                    if (p_lo < a.ldy) a.y[(int64_t) t_lo * a.ldy + p_lo] = p_lo < v_lo ? (s0 + 0.0f) : q4_neg_inf();
                    if (p_hi < a.ldy) a.y[(int64_t) t_lo * a.ldy + p_hi] = p_hi < v_lo ? (s1 + 0.0f) : q4_neg_inf();
                }
                if (t_hi < a.T) {
                    if (p_lo < a.ldy) a.y[(int64_t) t_hi * a.ldy + p_lo] = p_lo < v_hi ? (s2 + 0.0f) : q4_neg_inf();
                    if (p_hi < a.ldy) a.y[(int64_t) t_hi * a.ldy + p_hi] = p_hi < v_hi ? (s3 + 0.0f) : q4_neg_inf();
                }
            }
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_qsa_topk_fast<512>: exact 3-pass radix select (11, 11, 10 bits) on the device, ascending output padded with -1.

template <int NT> Q4_DEV void q4k_qsa_topk_fast(const q4_item & it, unsigned char * lds, const q4a_fb & a) {
    static_assert(NT == 512, "q4k_qsa_topk_fast: NT = 512");
    const int t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int     tid     = it.tid();
    const int     n0      = a.step != nullptr ? a.step->n0 : a.n0;
    const int     n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
    const int     rank    = n0 + t;
    const int     nv_raw  = (rank + 1) / a.kp;
    const int     nv      = nv_raw < n_pools ? nv_raw : n_pools;
    const int     n_top   = a.n_top;
    const float * row     = a.a + (int64_t) t * a.lda;
    int32_t *     out     = a.out_i32 + (int64_t) t * n_top;

    if (nv <= n_top) {
        for (int p = tid; p < n_top; p += NT) {
            out[p] = p < nv ? p : -1;
        }
        return;
    }

    unsigned char * lp   = lds;
    unsigned *      hist = q4_lds_take<unsigned>(lp, q4a_topk_bins);
    int *           scan = q4_lds_take<int>(lp, NT + NT / 16);
    int *           sh   = q4_lds_take<int>(lp, 4);
    constexpr int   per  = q4a_topk_bins / NT;

    uint32_t prefix = 0u, pmask = 0u;
    int      need = n_top;
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const uint32_t bmask = pass == 2 ? 0x3ffu : 0x7ffu;
        for (int i = tid; i < q4a_topk_bins; i += NT) {
            hist[i] = 0u;
        }
        q4_sync(it);
        for (int p = tid; p < nv; p += NT) {
            const uint32_t key = q4kf_score_key(row[p]);
            if ((key & pmask) == prefix) {
                q4_atomic_add(&hist[(key >> shift) & bmask], 1u);
            }
        }
        q4_sync(it);
        int loc = 0;
        for (int b = 0; b < per; ++b) {
            loc += (int) hist[tid * per + b];
        }
        int run = q4k_scan_incl<NT>(it, scan, loc, NT - 1 - tid) - loc;
        for (int b = per - 1; b >= 0; --b) {
            const int cnt = (int) hist[tid * per + b];
            if (run < need && need <= run + cnt) {
                sh[0] = tid * per + b;
                sh[1] = run;
            }
            run += cnt;
        }
        q4_sync(it);
        need -= sh[1];
        prefix |= (uint32_t) sh[0] << shift;
        pmask |= bmask << shift;
        q4_sync(it);
    }

    const uint32_t kth = prefix;
    const int      rng = (nv + NT - 1) / NT;
    const int      pa  = tid * rng < nv ? tid * rng : nv;
    const int      pb  = pa + rng < nv ? pa + rng : nv;
    int            n_eq = 0;
    for (int p = pa; p < pb; ++p) {
        n_eq += q4kf_score_key(row[p]) == kth ? 1 : 0;
    }
    const int eq0    = q4k_scan_incl<NT>(it, scan, n_eq) - n_eq;
    int       n_take = 0, eqr = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4kf_score_key(row[p]);
        n_take += (key > kth || (key == kth && eqr < need)) ? 1 : 0;
        eqr += key == kth ? 1 : 0;
    }
    int w = q4k_scan_incl<NT>(it, scan, n_take) - n_take;
    eqr   = eq0;
    for (int p = pa; p < pb; ++p) {
        const uint32_t key = q4kf_score_key(row[p]);
        if (key > kth || (key == kth && eqr < need)) {
            out[w++] = p;
        }
        eqr += key == kth ? 1 : 0;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_split_fast<256, DPT>: GQA-grouped FlashDecoding (processes up to 8 query heads per KV row load).
// Works for all KV types (F16, F32, Q8_0), hd <= 256 * DPT, and all targets (CUDA, HIP, SYCL, EMU).

template <int NT, int DPT>
Q4_DEV void q4k_attn_split_fast(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 256 && (DPT == 1 || DPT == 2), "q4k_attn_split_fast: NT = 256, DPT = 1 or 2");
    const q4a_fb & a    = fa.fb;
    const int      sp   = it.bx();
    const int      bidx = it.by();
    const int      hg   = bidx % fa.n_hg;
    const int      tkv  = bidx / fa.n_hg;
    const int      kvh  = tkv % a.nkv;
    const int      t    = tkv / a.nkv;
    const int      grp  = a.nh / a.nkv;
    const int      hl0  = hg * 8;
    const int      gh   = (grp - hl0) < 8 ? (grp - hl0) : 8;
    const int      h0   = kvh * grp + hl0;
    const int      tid  = it.tid();
    const int      g    = q4_group16(it);
    const int      l    = q4_lane16(it);
    const int      hd   = a.kv.hd;
    const int      n0   = a.step != nullptr ? a.step->n0 : a.n0;
    const int      slot = a.step != nullptr ? a.step->slot : a.slot;
    const int      rank = n0 + t;
    const uint32_t ty   = a.kv.kv_type;
    const uint64_t rb   = q4kf_row_bytes(ty, hd);

    unsigned char * lp     = lds;
    float *         qs     = q4_lds_take<float>(lp, 8 * hd);
    float *         scores = q4_lds_take<float>(lp, 8 * 16);
    float *         probs  = q4_lds_take<float>(lp, 8 * 16);
    int32_t *       cs     = q4_lds_take<int32_t>(lp, 16);
    float *         m_s    = q4_lds_take<float>(lp, 8);
    float *         l_s    = q4_lds_take<float>(lp, 8);
    float *         corr_s = q4_lds_take<float>(lp, 8);
    int32_t *       meta   = q4_lds_take<int32_t>(lp, 4);

    for (int e = tid; e < gh * hd; e += NT) {
        const int hh = e / hd;
        const int dd = e % hd;
        qs[e]        = a.a[((int64_t) t * a.nh + h0 + hh) * a.lda + dd];
    }
    const int32_t * pk = a.idx != nullptr ? (a.idx + (int64_t) t * a.n_top) : nullptr;
    if (tid == 0) {
        int32_t cnt = 0, nk = rank + 1;
        if (pk != nullptr) {
            cnt = q4kf_count_picks(pk, a.n_top);
            nk  = cnt * a.kp + (rank + 1) % a.kp;
        }
        meta[0] = cnt;
        meta[1] = nk;
    }
    if (tid < 8) {
        m_s[tid]    = q4_neg_inf();
        l_s[tid]    = 0.0f;
        corr_s[tid] = 1.0f;
    }
    q4_sync(it);

    const int cnt    = meta[0];
    const int n_keep = meta[1];
    const int chunk  = (n_keep + fa.ns - 1) / fa.ns;
    const int j_beg  = sp * chunk;
    const int j_end  = (j_beg + chunk) < n_keep ? (j_beg + chunk) : n_keep;

    float acc[DPT][8];
    Q4_UNROLL
    for (int k = 0; k < DPT; ++k) {
        Q4_UNROLL
        for (int hh = 0; hh < 8; ++hh) {
            acc[k][hh] = 0.0f;
        }
    }

    const bool f16_vec = (ty == q4a_kv_f16) && ((hd & 7) == 0);
    for (int j0 = j_beg; j0 < j_end; j0 += 16) {
        const int  j       = j0 + g;
        const bool valid_k = j < j_end;
        const int  c       = valid_k ? q4kf_kept_cell(pk, cnt, a.kp, rank, j) : 0;
        if (l == 0) {
            cs[g] = valid_k ? c : -1;
        }
        const uint8_t * kr = valid_k ? (q4kf_page_base(a.kv, slot, c) + a.kv.k_off +
                                        (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb)
                                     : nullptr;

        float dot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (f16_vec) {
            if (valid_k) {
                for (int d0 = l * 8; d0 < hd; d0 += 128) {
                    const q4_u4 kv = q4_ld_u4(kr + (uint64_t) d0 * 2u);
                    const float k0 = q4_f16_lo(kv.x), k1 = q4_f16_hi(kv.x);
                    const float k2 = q4_f16_lo(kv.y), k3 = q4_f16_hi(kv.y);
                    const float k4 = q4_f16_lo(kv.z), k5 = q4_f16_hi(kv.z);
                    const float k6 = q4_f16_lo(kv.w), k7 = q4_f16_hi(kv.w);
                    for (int hh = 0; hh < gh; ++hh) {
                        const float * qh = qs + hh * hd + d0;
                        const q4_f4   q0 = q4_ld_f4(qh);
                        const q4_f4   q1 = q4_ld_f4(qh + 4);
                        float         s0 = dot[hh];
                        s0 = q4_fma(q0.x, k0, s0);
                        s0 = q4_fma(q0.y, k1, s0);
                        s0 = q4_fma(q0.z, k2, s0);
                        s0 = q4_fma(q0.w, k3, s0);
                        s0 = q4_fma(q1.x, k4, s0);
                        s0 = q4_fma(q1.y, k5, s0);
                        s0 = q4_fma(q1.z, k6, s0);
                        s0 = q4_fma(q1.w, k7, s0);
                        dot[hh] = s0;
                    }
                }
            }
        } else {
            if (valid_k) {
                for (int d0 = l; d0 < hd; d0 += 16) {
                    const float kv = q4k_kv_get(ty, kr, d0);
                    for (int hh = 0; hh < gh; ++hh) {
                        dot[hh] = q4_fma(qs[hh * hd + d0], kv, dot[hh]);
                    }
                }
            }
        }
        for (int hh = 0; hh < gh; ++hh) {
            const float d = q4_sum16(it, dot[hh]);
            if (l == 0) {
                scores[hh * 16 + g] = valid_k ? (d * a.alpha) : q4_neg_inf();
            }
        }
        q4_sync(it);

        // Online softmax over the 16 keys of this tile: 16-group g handles head g (g < gh)
        const bool  act_h = g < gh;
        const bool  act_k = (j0 + l) < j_end;
        const float sv    = (act_h && act_k) ? scores[g * 16 + l] : q4_neg_inf();
        const float tmax  = q4_max16(it, sv);
        const float m_old = act_h ? m_s[g] : q4_neg_inf();
        const float mn    = m_old > tmax ? m_old : tmax;
        const float corr  = (m_old == q4_neg_inf() || mn == q4_neg_inf()) ? 0.0f : q4_expf_fast(m_old - mn);
        const float p     = (act_h && act_k && mn > q4_neg_inf()) ? q4_expf_fast(sv - mn) : 0.0f;
        const float tsum  = q4_sum16(it, p);
        if (act_h) {
            probs[g * 16 + l] = p;
            if (l == 0) {
                m_s[g]    = mn;
                l_s[g]    = q4_fma(l_s[g], corr, tsum);
                corr_s[g] = corr;
            }
        }
        q4_sync(it);

        Q4_UNROLL
        for (int k = 0; k < DPT; ++k) {
            for (int hh = 0; hh < gh; ++hh) {
                acc[k][hh] = acc[k][hh] * corr_s[hh];
            }
        }
        const int nj = (j_end - j0) < 16 ? (j_end - j0) : 16;
        for (int jj = 0; jj < nj; ++jj) {
            const int       cc = cs[jj];
            const uint8_t * vr = q4kf_page_base(a.kv, slot, cc) + a.kv.v_off +
                                 (uint64_t) ((cc % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
            Q4_UNROLL
            for (int k = 0; k < DPT; ++k) {
                const int dd = tid + k * NT;
                if (dd < hd) {
                    const float vv = (ty == q4a_kv_f16)
                                         ? q4_f16_to_f32(reinterpret_cast<const uint16_t *>(vr)[dd])
                                         : q4k_kv_get(ty, vr, dd);
                    for (int hh = 0; hh < gh; ++hh) {
                        acc[k][hh] = q4_fma(probs[hh * 16 + jj], vv, acc[k][hh]);
                    }
                }
            }
        }
        q4_sync(it);
    }

    if (fa.ns == 1) {
        Q4_UNROLL
        for (int k = 0; k < DPT; ++k) {
            const int dd = tid + k * NT;
            if (dd < hd) {
                for (int hh = 0; hh < gh; ++hh) {
                    const int64_t r     = (int64_t) t * a.nh + h0 + hh;
                    const float   inv_l = l_s[hh] > 0.0f ? (1.0f / l_s[hh]) : 0.0f;
                    a.y[r * a.ldy + dd] = (acc[k][hh] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd]);
                }
            }
        }
    } else {
        if (tid < gh) {
            const int64_t r       = (int64_t) t * a.nh + h0 + tid;
            const int64_t slot_ml = (r * fa.ns + sp) * 2;
            fa.part_ml[slot_ml + 0] = m_s[tid];
            fa.part_ml[slot_ml + 1] = l_s[tid];
        }
        Q4_UNROLL
        for (int k = 0; k < DPT; ++k) {
            const int dd = tid + k * NT;
            if (dd < hd) {
                for (int hh = 0; hh < gh; ++hh) {
                    const int64_t r      = (int64_t) t * a.nh + h0 + hh;
                    const int64_t slot_o = (r * fa.ns + sp) * hd + dd;
                    fa.part_o[slot_o]    = acc[k][hh];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_tc<128>: Ampere+ (sm_80+) F16 Tensor Core FlashAttention / split-KV for hd == 256, F16 KV, grp <= 16.
// Uses ONE 16 KiB KV buffer (total LDS < 29 KiB), cp.async V overlap with softmax, ldmatrix.x4 / x4.trans.
// When bq == 2 (dense attention, grp <= 8), packs 2 consecutive tokens x grp heads into the 16-row MMA tile.

template <int NT> Q4_DEV void q4k_attn_tc(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 128, "q4k_attn_tc: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    const q4a_fb & a = fa.fb;
    constexpr int  HD = 256, HD_STR = 264, TK = 32, TK_STR = 40, QR = 16;

    const int sp     = it.bx();
    const int tkv    = it.by();
    const int kvh    = tkv % a.nkv;
    const int tb     = tkv / a.nkv;
    const int t0     = tb * fa.bq;
    const int bq_eff = (fa.bq == 2 && t0 + 1 < a.T) ? 2 : 1;
    const int grp    = a.nh / a.nkv;
    const int tid    = it.tid();
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int tr     = lane & 3;

    unsigned char * lp      = lds;
    uint16_t *      qs      = q4_lds_take<uint16_t>(lp, QR * HD_STR);
    uint16_t *      kv_tile = q4_lds_take<uint16_t>(lp, TK * HD_STR);
    uint16_t *      ps      = q4_lds_take<uint16_t>(lp, QR * TK_STR);
    float *         red_m   = q4_lds_take<float>(lp, 4 * QR);
    float *         red_l   = q4_lds_take<float>(lp, 4 * QR);
    int32_t *       key_ids = q4_lds_take<int32_t>(lp, TK);
    uint64_t *      key_k   = q4_lds_take<uint64_t>(lp, TK);
    uint64_t *      key_v   = q4_lds_take<uint64_t>(lp, TK);
    int32_t *       meta    = q4_lds_take<int32_t>(lp, 4);

    for (int e = tid; e < QR * HD; e += NT) {
        const int row  = e >> 8;
        const int dd   = e & 255;
        uint16_t  hval = 0u;
        if (bq_eff == 2) {
            const int ti = row >> 3;
            const int hi = row & 7;
            if (hi < grp) {
                hval = q4_f32_to_f16_fast(a.a[((int64_t) (t0 + ti) * a.nh + kvh * grp + hi) * a.lda + dd]);
            }
        } else {
            if (row < grp) {
                hval = q4_f32_to_f16_fast(a.a[((int64_t) t0 * a.nh + kvh * grp + row) * a.lda + dd]);
            }
        }
        qs[row * HD_STR + dd] = hval;
    }

    const int       n0    = a.step != nullptr ? a.step->n0 : a.n0;
    const int       slot  = a.step != nullptr ? a.step->slot : a.slot;
    const int       rank0 = n0 + t0;
    const int       rank1 = n0 + t0 + (bq_eff - 1);
    const int32_t * pk    = a.idx != nullptr ? (a.idx + (int64_t) t0 * a.n_top) : nullptr;
    if (tid == 0) {
        int32_t cnt = 0, nk = rank1 + 1;
        if (pk != nullptr) {
            cnt = q4kf_count_picks(pk, a.n_top);
            nk  = cnt * a.kp + (rank0 + 1) % a.kp;
        }
        meta[0] = cnt;
        meta[1] = nk;
    }
    q4_sync(it);

    const int      cnt        = meta[0];
    const int      n_keep     = meta[1];
    const int      chunk      = (n_keep + fa.ns - 1) / fa.ns;
    const int      j_beg      = sp * chunk;
    const int      j_end      = (j_beg + chunk) < n_keep ? (j_beg + chunk) : n_keep;
    const uint64_t rb         = (uint64_t) HD * 2u;
    const uint8_t * pg0       = q4kf_page_base(a.kv, slot, 0);
    const uint64_t fallback_k = (uint64_t) (uintptr_t) (pg0 + a.kv.k_off);
    const uint64_t fallback_v = (uint64_t) (uintptr_t) (pg0 + a.kv.v_off);

    float m[2] = { q4_neg_inf(), q4_neg_inf() };
    float l[2] = { 0.0f, 0.0f };
    float o[8][4];
    Q4_UNROLL
    for (int q = 0; q < 8; ++q) {
        o[q][0] = 0.0f;
        o[q][1] = 0.0f;
        o[q][2] = 0.0f;
        o[q][3] = 0.0f;
    }

    for (int j0 = j_beg; j0 < j_end; j0 += TK) {
        if (tid < TK) {
            const int jj = j0 + tid;
            if (jj < j_end) {
                const int       c  = q4kf_kept_cell(pk, cnt, a.kp, rank0, jj);
                const uint8_t * pg = q4kf_page_base(a.kv, slot, c);
                const uint64_t  at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
                key_ids[tid]       = c;
                key_k[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.k_off + at);
                key_v[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.v_off + at);
            } else {
                key_ids[tid] = -1;
                key_k[tid]   = fallback_k;
                key_v[tid]   = fallback_v;
            }
        }
        q4_sync(it);

        // Stage K tile [32][256] F16 via cp.async
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk = e >> 5;
            const int vv = e & 31;
            const int nb = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD_STR + vv * 8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_k[kk]) + (uint64_t) vv * 16u, nb);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);

        // Q @ K^T: 16x256 x 32x256^T -> 4 warps compute 16x8 each
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        Q4_UNROLL
        for (int ks = 0; ks < HD / 16; ks += 2) {
            uint32_t a0[4], a1[4], b[4];
            q4_ldmatrix4(a0, &qs[(lane & 15) * HD_STR + ks * 16 + (lane >> 4) * 8]);
            q4_ldmatrix4(a1, &qs[(lane & 15) * HD_STR + (ks + 1) * 16 + (lane >> 4) * 8]);
            q4_ldmatrix4(b, &kv_tile[(warp * 8 + (lane & 7)) * HD_STR + ks * 16 + (lane >> 3) * 8]);
            q4_mma_f16_m16n8k16(s, a0, b[0], b[1]);
            q4_mma_f16_m16n8k16(s, a1, b[2], b[3]);
        }
        q4_sync(it);

        // Start staging V tile into kv_tile while computing online softmax in registers
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk = e >> 5;
            const int vv = e & 31;
            const int nb = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD_STR + vv * 8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_v[kk]) + (uint64_t) vv * 16u, nb);
        }
        q4_cp_async_commit();

        float tile_m[2] = { q4_neg_inf(), q4_neg_inf() };
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int  h   = e >> 1;
            const int  col = warp * 8 + 2 * tr + (e & 1);
            const int  key = key_ids[col];
            const bool ok  = key >= 0 && (bq_eff == 1 || h == 1 || key <= rank0);
            s[e]           = ok ? (s[e] * a.alpha) : q4_neg_inf();
            tile_m[h]      = tile_m[h] > s[e] ? tile_m[h] : s[e];
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float t1 = q4_shfl_xor(it, tile_m[h], 1);
            tile_m[h]      = tile_m[h] > t1 ? tile_m[h] : t1;
            const float t2 = q4_shfl_xor(it, tile_m[h], 2);
            tile_m[h]      = tile_m[h] > t2 ? tile_m[h] : t2;
            if (tr == 0) {
                red_m[warp * QR + g + 8 * h] = tile_m[h];
            }
        }
        q4_sync(it);

        float next_m[2], alpha_r[2], rows[2];
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = g + 8 * h;
            const float m01 = red_m[0 * QR + row] > red_m[1 * QR + row] ? red_m[0 * QR + row] : red_m[1 * QR + row];
            const float m23 = red_m[2 * QR + row] > red_m[3 * QR + row] ? red_m[2 * QR + row] : red_m[3 * QR + row];
            const float tm  = m01 > m23 ? m01 : m23;
            const bool  act = tm > q4_neg_inf();
            next_m[h]       = act ? (m[h] > tm ? m[h] : tm) : m[h];
            alpha_r[h]      = act ? (m[h] == q4_neg_inf() ? 0.0f : q4_expf_fast(m[h] - next_m[h])) : 1.0f;
            rows[h]         = 0.0f;
        }
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int   h   = e >> 1;
            const int   col = warp * 8 + 2 * tr + (e & 1);
            const float p   = s[e] > q4_neg_inf() ? q4_expf_fast(s[e] - next_m[h]) : 0.0f;
            rows[h]         = rows[h] + p;
            ps[(g + 8 * h) * TK_STR + col] = q4_f32_to_f16_fast(p);
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 1);
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 2);
            if (tr == 0) {
                red_l[warp * QR + g + 8 * h] = rows[h];
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = g + 8 * h;
            const float sum = (red_l[0 * QR + row] + red_l[1 * QR + row]) +
                              (red_l[2 * QR + row] + red_l[3 * QR + row]);
            l[h] = q4_fma(l[h], alpha_r[h], sum);
            m[h] = next_m[h];
        }
        Q4_UNROLL
        for (int q = 0; q < 8; ++q) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                o[q][e] = o[q][e] * alpha_r[e >> 1];
            }
        }

        // P @ V: 16x32 x 32x256 -> 4 warps compute 16x64 each
        Q4_UNROLL
        for (int ks = 0; ks < TK / 16; ++ks) {
            uint32_t pa[4];
            q4_ldmatrix4(pa, &ps[(lane & 15) * TK_STR + ks * 16 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int q = 0; q < 8; q += 2) {
                uint32_t vb[4];
                q4_ldmatrix4_trans(vb, &kv_tile[(ks * 16 + (lane & 15)) * HD_STR + warp * 64 + q * 8 + (lane >> 4) * 8]);
                q4_mma_f16_m16n8k16(o[q], pa, vb[0], vb[1]);
                q4_mma_f16_m16n8k16(o[q + 1], pa, vb[2], vb[3]);
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int h = 0; h < 2; ++h) {
        const int row = g + 8 * h;
        const int ti  = (bq_eff == 2) ? (row >> 3) : 0;
        const int hi  = (bq_eff == 2) ? (row & 7) : row;
        if (hi >= grp) {
            continue;
        }
        const int64_t r = (int64_t) (t0 + ti) * a.nh + kvh * grp + hi;
        if (fa.ns == 1) {
            const float inv_l = l[h] > 0.0f ? (1.0f / l[h]) : 0.0f;
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                const int dd = warp * 64 + q * 8 + 2 * tr;
                a.y[r * a.ldy + dd + 0] = (o[q][2 * h + 0] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 0]);
                a.y[r * a.ldy + dd + 1] = (o[q][2 * h + 1] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 1]);
            }
        } else {
            if (warp == 0 && tr == 0) {
                const int64_t slot_ml   = (r * fa.ns + sp) * 2;
                fa.part_ml[slot_ml + 0] = m[h];
                fa.part_ml[slot_ml + 1] = l[h];
            }
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                const int     dd     = warp * 64 + q * 8 + 2 * tr;
                const int64_t slot_o = (r * fa.ns + sp) * HD + dd;
                fa.part_o[slot_o + 0] = o[q][2 * h + 0];
                fa.part_o[slot_o + 1] = o[q][2 * h + 1];
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) fa;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_tc_bq4<256>: 8-warp (256-thread) 4-token batched F16 Tensor Core FlashAttention for hd == 256, F16 KV,
// grp <= 8, ns == 1. Supports BOTH dense causal (a.idx == nullptr) AND QSA sparse (a.idx != nullptr, n_top <= 512)
// via exact 4-way sorted union of picked pools + virtual trailing pools (zero duplicate cells, ~3.5x fewer KV loads).

template <int NT> Q4_DEV void q4k_attn_tc_bq4(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 256, "q4k_attn_tc_bq4: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    const q4a_fb & a = fa.fb;
    constexpr int  HD = 256, HD_STR = 264, TK = 32, TK_STR = 40, QR = 32;

    const int tkv    = it.by();
    const int kvh    = tkv % a.nkv;
    const int tb     = tkv / a.nkv;
    const int t0     = tb * 4;
    const int bq_eff = (a.T - t0) < 4 ? (a.T - t0) : 4;
    if (bq_eff <= 0) {
        return;
    }
    const int grp  = a.nh / a.nkv;
    const int tid  = it.tid();
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm   = warp >> 2;  // 0..1 (16 rows = 2 tokens x 8 heads)
    const int wn   = warp & 3;   // 0..3 (8 keys in QK, 64 dims in PV)
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    unsigned char * lp       = lds;
    uint16_t *      qs       = q4_lds_take<uint16_t>(lp, QR * HD_STR);  // 16896 B
    uint16_t *      kv_tile  = q4_lds_take<uint16_t>(lp, TK * HD_STR);  // 16896 B
    uint16_t *      ps       = q4_lds_take<uint16_t>(lp, QR * TK_STR);  //  2560 B
    float *         red_m    = q4_lds_take<float>(lp, 4 * QR);          //   512 B
    float *         red_l    = q4_lds_take<float>(lp, 4 * QR);          //   512 B
    int32_t *       key_ids  = q4_lds_take<int32_t>(lp, TK);            //   128 B
    uint32_t *      key_mask = q4_lds_take<uint32_t>(lp, TK);           //   128 B
    uint64_t *      key_k    = q4_lds_take<uint64_t>(lp, TK);           //   256 B
    uint64_t *      key_v    = q4_lds_take<uint64_t>(lp, TK);           //   256 B
    int32_t *       meta     = q4_lds_take<int32_t>(lp, 4);             //    16 B
    int32_t *       u_entry  = a.idx != nullptr ? q4_lds_take<int32_t>(lp, 2064) : nullptr;  // 8256 B when QSA

    for (int e = tid; e < QR * HD; e += NT) {
        const int row  = e >> 8;
        const int dd   = e & 255;
        const int ti   = row >> 3;
        const int hi   = row & 7;
        uint16_t  hval = 0u;
        if (ti < bq_eff && hi < grp) {
            hval = q4_f32_to_f16_fast(a.a[((int64_t) (t0 + ti) * a.nh + kvh * grp + hi) * a.lda + dd]);
        }
        qs[row * HD_STR + dd] = hval;
    }

    const int n0   = a.step != nullptr ? a.step->n0 : a.n0;
    const int slot = a.step != nullptr ? a.step->slot : a.slot;
    const int r_lo_tok = n0 + t0;
    const int r_hi_tok = n0 + t0 + bq_eff - 1;

    const int max_p = (a.idx != nullptr) ? ((r_hi_tok / a.kp) + 1) : 0;
    if (a.idx == nullptr) {
        if (tid == 0) {
            meta[0] = 0;
            meta[1] = r_hi_tok + 1;
        }
        q4_sync(it);
    } else if (max_p <= 16384) {
        // 256-thread parallel pool-mask union reusing kv_tile (16896 B, free before main loop)
        uint8_t * pmask = reinterpret_cast<uint8_t *>(kv_tile);
        for (int p = tid; p < max_p; p += NT) {
            pmask[p] = 0u;
        }
        q4_sync(it);
        for (int ti = 0; ti < bq_eff; ++ti) {
            const int32_t * pk  = a.idx + (int64_t) (t0 + ti) * a.n_top;
            const uint8_t   bit = (uint8_t) (1u << ti);
            for (int j = tid; j < a.n_top; j += NT) {
                const int32_t p = pk[j];
                if (p >= 0 && p < max_p) {
                    pmask[p] = (uint8_t) (pmask[p] | bit);
                }
            }
            if (tid == 0) {
                const int rk = n0 + t0 + ti;
                if ((rk + 1) % a.kp != 0) {
                    const int tp = rk / a.kp;
                    if (tp >= 0 && tp < max_p) {
                        pmask[tp] = (uint8_t) (pmask[tp] | bit);
                    }
                }
            }
            q4_sync(it);
        }
        // Parallel compaction into u_entry[]: contiguous slices per thread -> warp scan -> CTA scan
        const int chunk = (max_p + NT - 1) / NT;
        const int p0    = tid * chunk;
        const int p1    = (p0 + chunk < max_p) ? (p0 + chunk) : max_p;
        int32_t   lc    = 0;
        for (int p = p0; p < p1; ++p) {
            if (pmask[p] != 0u) {
                ++lc;
            }
        }
        int32_t inc = lc;
        Q4_UNROLL
        for (int d = 1; d < 32; d <<= 1) {
            const int32_t up = q4_shfl(it, inc, lane >= d ? (lane - d) : lane);
            if (lane >= d) {
                inc += up;
            }
        }
        int32_t * w_tot = reinterpret_cast<int32_t *>(red_m);
        int32_t * w_off = reinterpret_cast<int32_t *>(red_l);
        if (lane == 31) {
            w_tot[warp] = inc;
        }
        q4_sync(it);
        if (tid == 0) {
            int32_t acc = 0;
            for (int w = 0; w < 8; ++w) {
                w_off[w] = acc;
                acc += w_tot[w];
            }
            meta[0] = acc;
            meta[1] = acc * a.kp;
        }
        q4_sync(it);
        int32_t out_i = w_off[warp] + (inc - lc);
        for (int p = p0; p < p1; ++p) {
            const uint8_t mk = pmask[p];
            if (mk != 0u) {
                u_entry[out_i++] = (p << 4) | (int32_t) mk;
            }
        }
        q4_sync(it);
    } else {
        if (tid == 0) {
            const int32_t * pks[4];
            int32_t         cnt[4];
            int32_t         idx[4] = { 0, 0, 0, 0 };
            int32_t         tp[4];  // virtual trailing pool id (-1 if exact multiple of kp)
            for (int ti = 0; ti < 4; ++ti) {
                if (ti < bq_eff) {
                    pks[ti]      = a.idx + (int64_t) (t0 + ti) * a.n_top;
                    cnt[ti]      = q4kf_count_picks(pks[ti], a.n_top);
                    const int rk = n0 + t0 + ti;
                    tp[ti]       = ((rk + 1) % a.kp != 0) ? (rk / a.kp) : -1;
                } else {
                    pks[ti] = nullptr;
                    cnt[ti] = 0;
                    tp[ti]  = -1;
                }
            }
            auto cur_val = [&](int ti) -> int32_t {
                if (idx[ti] < cnt[ti]) {
                    return pks[ti][idx[ti]];
                }
                if (idx[ti] == cnt[ti] && tp[ti] >= 0) {
                    return tp[ti];
                }
                return 0x7fffffff;
            };
            int32_t u_cnt = 0;
            for (;;) {
                const int32_t v0 = cur_val(0);
                const int32_t v1 = cur_val(1);
                const int32_t v2 = cur_val(2);
                const int32_t v3 = cur_val(3);
                int32_t       mn = v0 < v1 ? v0 : v1;
                if (v2 < mn) mn = v2;
                if (v3 < mn) mn = v3;
                if (mn == 0x7fffffff) {
                    break;
                }
                int32_t mk = 0;
                if (v0 == mn) { mk |= 1; ++idx[0]; }
                if (v1 == mn) { mk |= 2; ++idx[1]; }
                if (v2 == mn) { mk |= 4; ++idx[2]; }
                if (v3 == mn) { mk |= 8; ++idx[3]; }
                u_entry[u_cnt++] = (mn << 4) | mk;
            }
            meta[0] = u_cnt;
            meta[1] = u_cnt * a.kp;
        }
        q4_sync(it);
    }

    const int       n_keep     = meta[1];
    const uint64_t  rb         = (uint64_t) HD * 2u;
    const uint8_t * pg0        = q4kf_page_base(a.kv, slot, 0);
    const uint64_t  fallback_k = (uint64_t) (uintptr_t) (pg0 + a.kv.k_off);
    const uint64_t  fallback_v = (uint64_t) (uintptr_t) (pg0 + a.kv.v_off);

    float m[2] = { q4_neg_inf(), q4_neg_inf() };
    float l[2] = { 0.0f, 0.0f };
    float o[8][4];
    Q4_UNROLL
    for (int q = 0; q < 8; ++q) {
        o[q][0] = 0.0f; o[q][1] = 0.0f; o[q][2] = 0.0f; o[q][3] = 0.0f;
    }

    const int q_row0 = wm * 16;  // 0 or 16
    const int ti_h0  = wm * 2 + 0;
    const int ti_h1  = wm * 2 + 1;
    const int rk_h0  = r_lo_tok + ti_h0;
    const int rk_h1  = r_lo_tok + ti_h1;

    for (int j0 = 0; j0 < n_keep; j0 += TK) {
        if (tid < TK) {
            const int jj = j0 + tid;
            if (jj < n_keep) {
                int      c  = jj;
                uint32_t mk = 0xFu;
                if (a.idx != nullptr) {
                    const int32_t ent = u_entry[jj / a.kp];
                    c                 = (ent >> 4) * a.kp + (jj % a.kp);
                    mk                = (uint32_t) (ent & 15);
                }
                if (c <= r_hi_tok) {
                    const uint8_t * pg = q4kf_page_base(a.kv, slot, c);
                    const uint64_t  at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
                    key_ids[tid]       = c;
                    key_mask[tid]      = mk;
                    key_k[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.k_off + at);
                    key_v[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.v_off + at);
                } else {
                    key_ids[tid]  = -1;
                    key_mask[tid] = 0u;
                    key_k[tid]    = fallback_k;
                    key_v[tid]    = fallback_v;
                }
            } else {
                key_ids[tid]  = -1;
                key_mask[tid] = 0u;
                key_k[tid]    = fallback_k;
                key_v[tid]    = fallback_v;
            }
        }
        q4_sync(it);

        // Stage K tile [32][256] F16 via cp.async16 (256 threads -> 4 copies/thread!)
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk = e >> 5;
            const int vv = e & 31;
            const int nb = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD_STR + vv * 8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_k[kk]) + (uint64_t) vv * 16u, nb);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);

        // Q @ K^T: wm=0..1 computes rows [16*wm..+15], wn=0..3 computes keys [8*wn..+7]
        float s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        Q4_UNROLL
        for (int ks = 0; ks < HD / 16; ks += 2) {
            uint32_t a0[4], a1[4], b[4];
            q4_ldmatrix4(a0, &qs[(q_row0 + (lane & 15)) * HD_STR + ks * 16 + (lane >> 4) * 8]);
            q4_ldmatrix4(a1, &qs[(q_row0 + (lane & 15)) * HD_STR + (ks + 1) * 16 + (lane >> 4) * 8]);
            q4_ldmatrix4(b, &kv_tile[(wn * 8 + (lane & 7)) * HD_STR + ks * 16 + (lane >> 3) * 8]);
            q4_mma_f16_m16n8k16(s, a0, b[0], b[1]);
            q4_mma_f16_m16n8k16(s, a1, b[2], b[3]);
        }
        q4_sync(it);

        // Start staging V tile while computing online softmax in registers
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk = e >> 5;
            const int vv = e & 31;
            const int nb = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD_STR + vv * 8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_v[kk]) + (uint64_t) vv * 16u, nb);
        }
        q4_cp_async_commit();

        float tile_m[2] = { q4_neg_inf(), q4_neg_inf() };
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int      h   = e >> 1;
            const int      ti  = h == 0 ? ti_h0 : ti_h1;
            const int      rk  = h == 0 ? rk_h0 : rk_h1;
            const int      col = wn * 8 + 2 * tr + (e & 1);
            const int      key = key_ids[col];
            const uint32_t mk  = key_mask[col];
            const bool     ok  = key >= 0 && key <= rk && ((mk >> ti) & 1u) != 0u;
            s[e]               = ok ? (s[e] * a.alpha) : q4_neg_inf();
            tile_m[h]          = tile_m[h] > s[e] ? tile_m[h] : s[e];
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float t1 = q4_shfl_xor(it, tile_m[h], 1);
            tile_m[h]      = tile_m[h] > t1 ? tile_m[h] : t1;
            const float t2 = q4_shfl_xor(it, tile_m[h], 2);
            tile_m[h]      = tile_m[h] > t2 ? tile_m[h] : t2;
            if (tr == 0) {
                red_m[wn * QR + q_row0 + g + 8 * h] = tile_m[h];
            }
        }
        q4_sync(it);

        float next_m[2], alpha_r[2], rows[2];
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = q_row0 + g + 8 * h;
            const float m01 = red_m[0 * QR + row] > red_m[1 * QR + row] ? red_m[0 * QR + row] : red_m[1 * QR + row];
            const float m23 = red_m[2 * QR + row] > red_m[3 * QR + row] ? red_m[2 * QR + row] : red_m[3 * QR + row];
            const float tm  = m01 > m23 ? m01 : m23;
            const bool  act = tm > q4_neg_inf();
            next_m[h]       = act ? (m[h] > tm ? m[h] : tm) : m[h];
            alpha_r[h]      = act ? (m[h] == q4_neg_inf() ? 0.0f : q4_expf_fast(m[h] - next_m[h])) : 1.0f;
            rows[h]         = 0.0f;
        }
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int   h   = e >> 1;
            const int   col = wn * 8 + 2 * tr + (e & 1);
            const float p   = s[e] > q4_neg_inf() ? q4_expf_fast(s[e] - next_m[h]) : 0.0f;
            rows[h]         = rows[h] + p;
            ps[(q_row0 + g + 8 * h) * TK_STR + col] = q4_f32_to_f16_fast(p);
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 1);
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 2);
            if (tr == 0) {
                red_l[wn * QR + q_row0 + g + 8 * h] = rows[h];
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = q_row0 + g + 8 * h;
            const float sum = (red_l[0 * QR + row] + red_l[1 * QR + row]) +
                              (red_l[2 * QR + row] + red_l[3 * QR + row]);
            l[h] = q4_fma(l[h], alpha_r[h], sum);
            m[h] = next_m[h];
        }
        Q4_UNROLL
        for (int q = 0; q < 8; ++q) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                o[q][e] = o[q][e] * alpha_r[e >> 1];
            }
        }

        // P @ V: wm=0..1 computes rows [16*wm..+15], wn=0..3 computes dims [64*wn..+63]
        Q4_UNROLL
        for (int ks = 0; ks < TK / 16; ++ks) {
            uint32_t pa[4];
            q4_ldmatrix4(pa, &ps[(q_row0 + (lane & 15)) * TK_STR + ks * 16 + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int q = 0; q < 8; q += 2) {
                uint32_t vb[4];
                q4_ldmatrix4_trans(vb, &kv_tile[(ks * 16 + (lane & 15)) * HD_STR + wn * 64 + q * 8 + (lane >> 4) * 8]);
                q4_mma_f16_m16n8k16(o[q], pa, vb[0], vb[1]);
                q4_mma_f16_m16n8k16(o[q + 1], pa, vb[2], vb[3]);
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int h = 0; h < 2; ++h) {
        const int ti = h == 0 ? ti_h0 : ti_h1;
        const int hi = g;
        if (ti >= bq_eff || hi >= grp) {
            continue;
        }
        const int64_t r     = (int64_t) (t0 + ti) * a.nh + kvh * grp + hi;
        const float   inv_l = l[h] > 0.0f ? (1.0f / l[h]) : 0.0f;
        Q4_UNROLL
        for (int q = 0; q < 8; ++q) {
            const int dd            = wn * 64 + q * 8 + 2 * tr;
            a.y[r * a.ldy + dd + 0] = (o[q][2 * h + 0] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 0]);
            a.y[r * a.ldy + dd + 1] = (o[q][2 * h + 1] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 1]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) fa;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_tc_bq16<512>: 16-warp (512-thread) 16-token batched F16 Tensor Core FlashAttention for hd == 256, F16 KV,
// grp <= 8, ns == 1 (opt-in ~95-99 KiB smem, 1 CTA/SM on sm_86+, 4x less KV DRAM traffic vs bq4).
// Uses XOR-swizzled qs[128][256] and kv_tile[32][256] (0 bank conflicts), longest-first causal CTA scheduling,
// 1 Q ldmatrix4 feeding 2 K n8 tiles, and supports dense + QSA (n_top <= 64, max_p <= 8192).

template <int NT> Q4_DEV void q4k_attn_tc_bq16(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 512, "q4k_attn_tc_bq16: NT = 512");
#if defined(Q4_CUDA_MMA_SM80)
    const q4a_fb & a = fa.fb;
    constexpr int  HD = 256, TK = 32, TK_STR = 40, BQ = 16, QR = 128;

    const int n_tb   = (a.T + BQ - 1) / BQ;
    const int tkv    = it.by();
    const int kvh    = tkv % a.nkv;
    const int tb     = (n_tb - 1) - (tkv / a.nkv);  // longest-first causal scheduling eliminates tail wave stall
    const int t0     = tb * BQ;
    const int bq_eff = (a.T - t0) < BQ ? (a.T - t0) : BQ;
    if (tb < 0 || bq_eff <= 0) {
        return;
    }
    const int grp  = a.nh / a.nkv;
    const int tid  = it.tid();
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..7 (16 rows = 2 tokens x 8 heads)
    const int wn   = warp & 1;   // 0..1 (16 keys in QK, 128 dims in PV)
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    unsigned char * lp       = lds;
    uint16_t *      qs       = q4_lds_take<uint16_t>(lp, QR * HD);      // 65536 B (XOR-swizzled)
    uint16_t *      kv_tile  = q4_lds_take<uint16_t>(lp, TK * HD);      // 16384 B (XOR-swizzled)
    uint16_t *      ps       = q4_lds_take<uint16_t>(lp, QR * TK_STR);  // 10240 B
    float *         red_m    = q4_lds_take<float>(lp, 2 * QR);          //  1024 B
    float *         red_l    = q4_lds_take<float>(lp, 2 * QR);          //  1024 B
    int32_t *       key_ids  = q4_lds_take<int32_t>(lp, TK);            //   128 B
    uint32_t *      key_mask = q4_lds_take<uint32_t>(lp, TK);           //   128 B
    uint64_t *      key_k    = q4_lds_take<uint64_t>(lp, TK);           //   256 B
    uint64_t *      key_v    = q4_lds_take<uint64_t>(lp, TK);           //   256 B
    int32_t *       meta     = q4_lds_take<int32_t>(lp, 4);             //    16 B
    uint32_t *      u_entry  = a.idx != nullptr ? q4_lds_take<uint32_t>(lp, 1040) : nullptr;  // 4160 B when QSA

    const bool q_vec = ((a.lda & 3) == 0) && (((uintptr_t) a.a & 15u) == 0u);
    Q4_UNROLL
    for (int e = tid; e < QR * (HD / 8); e += NT) {
        const int row = e >> 5;   // 0..127
        const int c8  = e & 31;   // 0..31
        const int dd  = c8 << 3;
        const int sw8 = (c8 ^ (row & 7)) << 3;
        const int ti  = row >> 3;  // 0..15
        const int hi  = row & 7;   // 0..7
        if (ti < bq_eff && hi < grp) {
            const float * qp = a.a + ((int64_t) (t0 + ti) * a.nh + kvh * grp + hi) * a.lda + dd;
            if (q_vec) {
                const q4_f4 q0 = q4_ld_f4(qp);
                const q4_f4 q1 = q4_ld_f4(qp + 4);
                q4_u4       pk;
                pk.x = (uint32_t) q4_f32_to_f16_fast(q0.x) | ((uint32_t) q4_f32_to_f16_fast(q0.y) << 16);
                pk.y = (uint32_t) q4_f32_to_f16_fast(q0.z) | ((uint32_t) q4_f32_to_f16_fast(q0.w) << 16);
                pk.z = (uint32_t) q4_f32_to_f16_fast(q1.x) | ((uint32_t) q4_f32_to_f16_fast(q1.y) << 16);
                pk.w = (uint32_t) q4_f32_to_f16_fast(q1.z) | ((uint32_t) q4_f32_to_f16_fast(q1.w) << 16);
                q4_st_u4(&qs[row * HD + sw8], pk);
            } else {
                q4_u4 pk;
                pk.x = (uint32_t) q4_f32_to_f16_fast(qp[0]) | ((uint32_t) q4_f32_to_f16_fast(qp[1]) << 16);
                pk.y = (uint32_t) q4_f32_to_f16_fast(qp[2]) | ((uint32_t) q4_f32_to_f16_fast(qp[3]) << 16);
                pk.z = (uint32_t) q4_f32_to_f16_fast(qp[4]) | ((uint32_t) q4_f32_to_f16_fast(qp[5]) << 16);
                pk.w = (uint32_t) q4_f32_to_f16_fast(qp[6]) | ((uint32_t) q4_f32_to_f16_fast(qp[7]) << 16);
                q4_st_u4(&qs[row * HD + sw8], pk);
            }
        } else {
            q4_st_u4(&qs[row * HD + sw8], q4_u4{ 0u, 0u, 0u, 0u });
        }
    }

    const int n0       = a.step != nullptr ? a.step->n0 : a.n0;
    const int slot     = a.step != nullptr ? a.step->slot : a.slot;
    const int r_lo_tok = n0 + t0;
    const int r_hi_tok = n0 + t0 + bq_eff - 1;

    if (a.idx == nullptr) {
        if (tid == 0) {
            meta[0] = 0;
            meta[1] = r_hi_tok + 1;
        }
        q4_sync(it);
    } else {
        const int  max_p = (r_hi_tok / a.kp) + 1;
        uint16_t * pmask = reinterpret_cast<uint16_t *>(kv_tile);  // 8192 u16 == 16384 B
        for (int p = tid; p < max_p; p += NT) {
            pmask[p] = 0u;
        }
        q4_sync(it);
        for (int ti = 0; ti < bq_eff; ++ti) {
            const int32_t * pk  = a.idx + (int64_t) (t0 + ti) * a.n_top;
            const uint16_t  bit = (uint16_t) (1u << ti);
            for (int j = tid; j < a.n_top; j += NT) {
                const int32_t p = pk[j];
                if (p >= 0 && p < max_p) {
                    pmask[p] = (uint16_t) (pmask[p] | bit);
                }
            }
            if (tid == 0) {
                const int rk = n0 + t0 + ti;
                if ((rk + 1) % a.kp != 0) {
                    const int tp = rk / a.kp;
                    if (tp >= 0 && tp < max_p) {
                        pmask[tp] = (uint16_t) (pmask[tp] | bit);
                    }
                }
            }
            q4_sync(it);
        }
        const int chunk = (max_p + NT - 1) / NT;
        const int p0    = tid * chunk;
        const int p1    = (p0 + chunk < max_p) ? (p0 + chunk) : max_p;
        int32_t   lc    = 0;
        for (int p = p0; p < p1; ++p) {
            if (pmask[p] != 0u) {
                ++lc;
            }
        }
        int32_t inc = lc;
        Q4_UNROLL
        for (int d = 1; d < 32; d <<= 1) {
            const int32_t up = q4_shfl(it, inc, lane >= d ? (lane - d) : lane);
            if (lane >= d) {
                inc += up;
            }
        }
        int32_t * w_tot = reinterpret_cast<int32_t *>(red_m);
        int32_t * w_off = reinterpret_cast<int32_t *>(red_l);
        if (lane == 31) {
            w_tot[warp] = inc;
        }
        q4_sync(it);
        if (tid == 0) {
            int32_t acc = 0;
            for (int w = 0; w < 16; ++w) {
                w_off[w] = acc;
                acc += w_tot[w];
            }
            meta[0] = acc;
            meta[1] = acc * a.kp;
        }
        q4_sync(it);
        int32_t out_i = w_off[warp] + (inc - lc);
        for (int p = p0; p < p1; ++p) {
            const uint16_t mk = pmask[p];
            if (mk != 0u) {
                u_entry[out_i++] = ((uint32_t) p << 16) | (uint32_t) mk;
            }
        }
        q4_sync(it);
    }

    const int       n_keep     = meta[1];
    const uint64_t  rb         = (uint64_t) HD * 2u;
    const uint8_t * pg0        = q4kf_page_base(a.kv, slot, 0);
    const uint64_t  fallback_k = (uint64_t) (uintptr_t) (pg0 + a.kv.k_off);
    const uint64_t  fallback_v = (uint64_t) (uintptr_t) (pg0 + a.kv.v_off);

    float m[2] = { q4_neg_inf(), q4_neg_inf() };
    float l[2] = { 0.0f, 0.0f };
    float o[16][4];
    Q4_UNROLL
    for (int q = 0; q < 16; ++q) {
        o[q][0] = 0.0f; o[q][1] = 0.0f; o[q][2] = 0.0f; o[q][3] = 0.0f;
    }

    const int q_row0 = wm * 16;
    const int ti_h0  = wm * 2 + 0;
    const int ti_h1  = wm * 2 + 1;
    const int rk_h0  = r_lo_tok + ti_h0;
    const int rk_h1  = r_lo_tok + ti_h1;

    for (int j0 = 0; j0 < n_keep; j0 += TK) {
        if (tid < TK) {
            const int jj = j0 + tid;
            if (jj < n_keep) {
                int      c  = jj;
                uint32_t mk = 0xFFFFu;
                if (a.idx != nullptr) {
                    const uint32_t ent = u_entry[jj / a.kp];
                    c                  = (int) (ent >> 16) * a.kp + (jj % a.kp);
                    mk                 = ent & 0xFFFFu;
                }
                if (c <= r_hi_tok) {
                    const uint8_t * pg = q4kf_page_base(a.kv, slot, c);
                    const uint64_t  at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
                    key_ids[tid]       = c;
                    key_mask[tid]      = mk;
                    key_k[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.k_off + at);
                    key_v[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.v_off + at);
                } else {
                    key_ids[tid]  = -1;
                    key_mask[tid] = 0u;
                    key_k[tid]    = fallback_k;
                    key_v[tid]    = fallback_v;
                }
            } else {
                key_ids[tid]  = -1;
                key_mask[tid] = 0u;
                key_k[tid]    = fallback_k;
                key_v[tid]    = fallback_v;
            }
        }
        q4_sync(it);

        // Stage K tile [32][256] F16 into XOR-swizzled kv_tile via cp.async16 (2 copies/thread)
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk  = e >> 5;
            const int c8  = e & 31;
            const int sw8 = (c8 ^ (kk & 7)) << 3;
            const int nb  = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD + sw8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_k[kk]) + (uint64_t) c8 * 16u, nb);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);

        // Q @ K^T: wm=0..7 handles rows [16*wm..+15], wn=0..1 handles keys [16*wn..+15] (2 n8 tiles per Q ldmatrix4)
        float s[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
        {
            const int rq = q_row0 + (lane & 15);
            const int rk = wn * 16 + (lane & 15);
            Q4_UNROLL
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t  qa[4], kb[4];
                const int c8 = (k0 >> 3) + (lane >> 4);
                q4_ldmatrix4(qa, &qs[rq * HD + ((c8 ^ (rq & 7)) << 3)]);
                q4_ldmatrix4(kb, &kv_tile[rk * HD + ((c8 ^ (rk & 7)) << 3)]);
                q4_mma_f16_m16n8k16(s[0], qa, kb[0], kb[2]);
                q4_mma_f16_m16n8k16(s[1], qa, kb[1], kb[3]);
            }
        }
        q4_sync(it);

        // Start staging V tile into XOR-swizzled kv_tile while computing online softmax
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk  = e >> 5;
            const int c8  = e & 31;
            const int sw8 = (c8 ^ (kk & 7)) << 3;
            const int nb  = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD + sw8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_v[kk]) + (uint64_t) c8 * 16u, nb);
        }
        q4_cp_async_commit();

        float tile_m[2] = { q4_neg_inf(), q4_neg_inf() };
        Q4_UNROLL
        for (int t = 0; t < 2; ++t) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int      h   = e >> 1;
                const int      ti  = h == 0 ? ti_h0 : ti_h1;
                const int      rk  = h == 0 ? rk_h0 : rk_h1;
                const int      col = wn * 16 + t * 8 + 2 * tr + (e & 1);
                const int      key = key_ids[col];
                const uint32_t mk  = key_mask[col];
                const bool     ok  = key >= 0 && key <= rk && ((mk >> ti) & 1u) != 0u;
                s[t][e]            = ok ? (s[t][e] * a.alpha) : q4_neg_inf();
                tile_m[h]          = tile_m[h] > s[t][e] ? tile_m[h] : s[t][e];
            }
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float t1 = q4_shfl_xor(it, tile_m[h], 1);
            tile_m[h]      = tile_m[h] > t1 ? tile_m[h] : t1;
            const float t2 = q4_shfl_xor(it, tile_m[h], 2);
            tile_m[h]      = tile_m[h] > t2 ? tile_m[h] : t2;
            if (tr == 0) {
                red_m[wn * QR + q_row0 + g + 8 * h] = tile_m[h];
            }
        }
        q4_sync(it);

        float next_m[2], alpha_r[2], rows[2];
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = q_row0 + g + 8 * h;
            const float m0  = red_m[0 * QR + row];
            const float m1  = red_m[1 * QR + row];
            const float tm  = m0 > m1 ? m0 : m1;
            const bool  act = tm > q4_neg_inf();
            next_m[h]       = act ? (m[h] > tm ? m[h] : tm) : m[h];
            alpha_r[h]      = act ? (m[h] == q4_neg_inf() ? 0.0f : q4_expf_fast(m[h] - next_m[h])) : 1.0f;
            rows[h]         = 0.0f;
        }
        Q4_UNROLL
        for (int t = 0; t < 2; ++t) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int   h   = e >> 1;
                const int   col = wn * 16 + t * 8 + 2 * tr + (e & 1);
                const float p   = s[t][e] > q4_neg_inf() ? q4_expf_fast(s[t][e] - next_m[h]) : 0.0f;
                rows[h]         = rows[h] + p;
                ps[(q_row0 + g + 8 * h) * TK_STR + col] = q4_f32_to_f16_fast(p);
            }
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 1);
            rows[h] = rows[h] + q4_shfl_xor(it, rows[h], 2);
            if (tr == 0) {
                red_l[wn * QR + q_row0 + g + 8 * h] = rows[h];
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);

        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int   row = q_row0 + g + 8 * h;
            const float sum = red_l[0 * QR + row] + red_l[1 * QR + row];
            l[h]            = q4_fma(l[h], alpha_r[h], sum);
            m[h]            = next_m[h];
        }
        Q4_UNROLL
        for (int q = 0; q < 16; ++q) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                o[q][e] = o[q][e] * alpha_r[e >> 1];
            }
        }

        // P @ V: wm=0..7 handles rows [16*wm..+15], wn=0..1 handles dims [128*wn..+127] (16 n8 tiles)
        Q4_UNROLL
        for (int ks = 0; ks < TK / 16; ++ks) {
            uint32_t pa[4];
            q4_ldmatrix4(pa, &ps[(q_row0 + (lane & 15)) * TK_STR + ks * 16 + (lane >> 4) * 8]);
            const int rv = ks * 16 + (lane & 15);
            Q4_UNROLL
            for (int q = 0; q < 16; q += 2) {
                uint32_t  vb[4];
                const int c8 = ((wn * 128 + q * 8) >> 3) + (lane >> 4);
                q4_ldmatrix4_trans(vb, &kv_tile[rv * HD + ((c8 ^ (rv & 7)) << 3)]);
                q4_mma_f16_m16n8k16(o[q], pa, vb[0], vb[1]);
                q4_mma_f16_m16n8k16(o[q + 1], pa, vb[2], vb[3]);
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int h = 0; h < 2; ++h) {
        const int ti = h == 0 ? ti_h0 : ti_h1;
        const int hi = g;
        if (ti >= bq_eff || hi >= grp) {
            continue;
        }
        const int64_t r     = (int64_t) (t0 + ti) * a.nh + kvh * grp + hi;
        const float   inv_l = l[h] > 0.0f ? (1.0f / l[h]) : 0.0f;
        Q4_UNROLL
        for (int q = 0; q < 16; ++q) {
            const int dd            = wn * 128 + q * 8 + 2 * tr;
            a.y[r * a.ldy + dd + 0] = (o[q][2 * h + 0] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 0]);
            a.y[r * a.ldy + dd + 1] = (o[q][2 * h + 1] * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 1]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) fa;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_tc_fa2<128>: 4-warp (128-thread) FlashAttention-2 dense causal kernel for hd == 256, F16 KV, grp <= 8,
// ns == 1 (49.9 KiB smem -> 2 CTAs/SM on sm_86 100 KiB!).
// Each warp owns 16 Q rows (2 tokens x 8 heads), ALL 32 keys, and ALL 256 output dims using normalized FP16x2
// accumulators o[32][2] (64 regs/thread) + 142 TFLOPS FP16-acc mma.f16.f16.f16.f16 (2x GA102 peak vs FP32-acc):
// zero ps in smem, zero red_m/red_l, zero softmax barriers, register-direct s -> pa, longest-first causal scheduling!

#if defined(Q4_CUDA_MMA_SM80)
Q4_DEV void q4kf_mma_f16_f16_m16n8k16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

Q4_DEV uint32_t q4kf_pack_f16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

Q4_DEV uint32_t q4kf_h2_bcast(float v) {
    const uint16_t h = q4_f32_to_f16_fast(v);
    return (uint32_t) h | ((uint32_t) h << 16);
}

Q4_DEV uint32_t q4kf_hmul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

Q4_DEV uint32_t q4kf_hfma2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
#endif

template <int NT> Q4_DEV void q4k_attn_tc_fa2(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 128, "q4k_attn_tc_fa2: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    const q4a_fb & a = fa.fb;
    constexpr int  HD = 256, TK = 32, BQ = 8, QR = 64;

    const int n_tb   = (a.T + BQ - 1) / BQ;
    const int tkv    = it.by();
    const int kvh    = tkv % a.nkv;
    const int tb     = (n_tb - 1) - (tkv / a.nkv);  // longest-first causal scheduling eliminates tail wave stall
    const int t0     = tb * BQ;
    const int bq_eff = (a.T - t0) < BQ ? (a.T - t0) : BQ;
    if (tb < 0 || bq_eff <= 0) {
        return;
    }
    const int grp  = a.nh / a.nkv;
    const int tid  = it.tid();
    const int warp = tid >> 5;  // 0..3 (16 rows = 2 tokens x 8 heads per warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    unsigned char * lp      = lds;
    uint16_t *      qs      = q4_lds_take<uint16_t>(lp, QR * HD);  // 32768 B (XOR-swizzled)
    uint16_t *      kv_tile = q4_lds_take<uint16_t>(lp, TK * HD);  // 16384 B (XOR-swizzled)
    int32_t *       key_ids = q4_lds_take<int32_t>(lp, TK);        //   128 B
    uint64_t *      key_k   = q4_lds_take<uint64_t>(lp, TK);       //   256 B
    uint64_t *      key_v   = q4_lds_take<uint64_t>(lp, TK);       //   256 B (total 49792 <= 49920 B)

    // Pre-scale Q by alpha while staging into XOR-swizzled qs[64][256]: keeps Q@K^T well within FP16 range!
    const float alpha = a.alpha;
    const bool  q_vec = ((a.lda & 3) == 0) && (((uintptr_t) a.a & 15u) == 0u);
    Q4_UNROLL
    for (int e = tid; e < QR * (HD / 8); e += NT) {
        const int row = e >> 5;   // 0..63
        const int c8  = e & 31;   // 0..31
        const int dd  = c8 << 3;
        const int sw8 = (c8 ^ (row & 7)) << 3;
        const int ti  = row >> 3;  // 0..7
        const int hi  = row & 7;   // 0..7
        if (ti < bq_eff && hi < grp) {
            const float * qp = a.a + ((int64_t) (t0 + ti) * a.nh + kvh * grp + hi) * a.lda + dd;
            if (q_vec) {
                const q4_f4 q0 = q4_ld_f4(qp);
                const q4_f4 q1 = q4_ld_f4(qp + 4);
                q4_u4       pk;
                pk.x = q4kf_pack_f16x2(q0.x * alpha, q0.y * alpha);
                pk.y = q4kf_pack_f16x2(q0.z * alpha, q0.w * alpha);
                pk.z = q4kf_pack_f16x2(q1.x * alpha, q1.y * alpha);
                pk.w = q4kf_pack_f16x2(q1.z * alpha, q1.w * alpha);
                q4_st_u4(&qs[row * HD + sw8], pk);
            } else {
                q4_u4 pk;
                pk.x = q4kf_pack_f16x2(qp[0] * alpha, qp[1] * alpha);
                pk.y = q4kf_pack_f16x2(qp[2] * alpha, qp[3] * alpha);
                pk.z = q4kf_pack_f16x2(qp[4] * alpha, qp[5] * alpha);
                pk.w = q4kf_pack_f16x2(qp[6] * alpha, qp[7] * alpha);
                q4_st_u4(&qs[row * HD + sw8], pk);
            }
        } else {
            q4_st_u4(&qs[row * HD + sw8], q4_u4{ 0u, 0u, 0u, 0u });
        }
    }

    const int       n0         = a.step != nullptr ? a.step->n0 : a.n0;
    const int       slot       = a.step != nullptr ? a.step->slot : a.slot;
    const int       r_lo_tok   = n0 + t0;
    const int       r_hi_tok   = n0 + t0 + bq_eff - 1;
    const int       n_keep     = r_hi_tok + 1;
    const uint64_t  rb         = (uint64_t) HD * 2u;
    const uint8_t * pg0        = q4kf_page_base(a.kv, slot, 0);
    const uint64_t  fallback_k = (uint64_t) (uintptr_t) (pg0 + a.kv.k_off);
    const uint64_t  fallback_v = (uint64_t) (uintptr_t) (pg0 + a.kv.v_off);

    auto fill_keys = [&](int j0) {
        if (tid < TK) {
            const int c = j0 + tid;
            if (c < n_keep) {
                const uint8_t * pg = q4kf_page_base(a.kv, slot, c);
                const uint64_t  at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
                key_ids[tid]       = c;
                key_k[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.k_off + at);
                key_v[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.v_off + at);
            } else {
                key_ids[tid] = -1;
                key_k[tid]   = fallback_k;
                key_v[tid]   = fallback_v;
            }
        }
    };

    fill_keys(0);
    q4_sync(it);

    float    m[2] = { q4_neg_inf(), q4_neg_inf() };
    float    l[2] = { 0.0f, 0.0f };
    uint32_t o[32][2];
    Q4_UNROLL
    for (int q = 0; q < 32; ++q) {
        o[q][0] = 0u;
        o[q][1] = 0u;
    }

    const int q_row0 = warp * 16;
    const int ti_h0  = warp * 2 + 0;
    const int ti_h1  = warp * 2 + 1;
    const int rk_h0  = r_lo_tok + ti_h0;
    const int rk_h1  = r_lo_tok + ti_h1;
    const int rq     = q_row0 + (lane & 15);
    const int rk0    = 0 + (lane & 15);
    const int rk1    = 16 + (lane & 15);

    for (int j0 = 0; j0 < n_keep; j0 += TK) {
        // Stage K tile [32][256] F16 into XOR-swizzled kv_tile via cp.async16 (8 copies/thread)
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk  = e >> 5;
            const int c8  = e & 31;
            const int sw8 = (c8 ^ (kk & 7)) << 3;
            const int nb  = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD + sw8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_k[kk]) + (uint64_t) c8 * 16u, nb);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);

        // Q @ K^T: 1 Q ldmatrix4 feeds ALL 4 K n8 tiles at 142 TFLOPS FP16-acc!
        uint32_t sh[4][2] = { { 0u, 0u }, { 0u, 0u }, { 0u, 0u }, { 0u, 0u } };
        Q4_UNROLL
        for (int k0 = 0; k0 < HD; k0 += 16) {
            uint32_t  qa[4], kb0[4], kb1[4];
            const int c8 = (k0 >> 3) + (lane >> 4);
            q4_ldmatrix4(qa, &qs[rq * HD + ((c8 ^ (rq & 7)) << 3)]);
            q4_ldmatrix4(kb0, &kv_tile[rk0 * HD + ((c8 ^ (rk0 & 7)) << 3)]);
            q4_ldmatrix4(kb1, &kv_tile[rk1 * HD + ((c8 ^ (rk1 & 7)) << 3)]);
            q4kf_mma_f16_f16_m16n8k16(sh[0], qa, kb0[0], kb0[2]);
            q4kf_mma_f16_f16_m16n8k16(sh[1], qa, kb0[1], kb0[3]);
            q4kf_mma_f16_f16_m16n8k16(sh[2], qa, kb1[0], kb1[2]);
            q4kf_mma_f16_f16_m16n8k16(sh[3], qa, kb1[1], kb1[3]);
        }
        q4_sync(it);

        // Start staging V tile while computing warp-local online softmax in registers (0 softmax barriers!)
        Q4_UNROLL
        for (int e = tid; e < TK * (HD / 8); e += NT) {
            const int kk  = e >> 5;
            const int c8  = e & 31;
            const int sw8 = (c8 ^ (kk & 7)) << 3;
            const int nb  = key_ids[kk] >= 0 ? 16 : 0;
            q4_cp_async16(&kv_tile[kk * HD + sw8],
                          reinterpret_cast<const uint8_t *>((uintptr_t) key_v[kk]) + (uint64_t) c8 * 16u, nb);
        }
        q4_cp_async_commit();

        float s[4][4];
        float tile_m[2] = { q4_neg_inf(), q4_neg_inf() };
        Q4_UNROLL
        for (int t = 0; t < 4; ++t) {
            const float raw[4] = { q4_f16_lo(sh[t][0]), q4_f16_hi(sh[t][0]),
                                   q4_f16_lo(sh[t][1]), q4_f16_hi(sh[t][1]) };
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int  h   = e >> 1;
                const int  rk  = h == 0 ? rk_h0 : rk_h1;
                const int  col = t * 8 + 2 * tr + (e & 1);
                const int  key = key_ids[col];
                const bool ok  = key >= 0 && key <= rk;
                s[t][e]        = ok ? raw[e] : q4_neg_inf();
                tile_m[h]      = tile_m[h] > s[t][e] ? tile_m[h] : s[t][e];
            }
        }
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const float t1 = q4_shfl_xor(it, tile_m[h], 1);
            tile_m[h]      = tile_m[h] > t1 ? tile_m[h] : t1;
            const float t2 = q4_shfl_xor(it, tile_m[h], 2);
            tile_m[h]      = tile_m[h] > t2 ? tile_m[h] : t2;
        }

        float p[4][4];
        float tile_l[2] = { 0.0f, 0.0f };
        Q4_UNROLL
        for (int t = 0; t < 4; ++t) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                const int   h  = e >> 1;
                const float pv = (s[t][e] > q4_neg_inf()) ? q4_expf_fast(s[t][e] - tile_m[h]) : 0.0f;
                p[t][e]        = pv;
                tile_l[h]      = tile_l[h] + pv;
            }
        }
        float w_old_f[2], w_new_f[2];
        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            tile_l[h] = tile_l[h] + q4_shfl_xor(it, tile_l[h], 1);
            tile_l[h] = tile_l[h] + q4_shfl_xor(it, tile_l[h], 2);
            const bool  act     = tile_m[h] > q4_neg_inf();
            const float next_m  = act ? (m[h] > tile_m[h] ? m[h] : tile_m[h]) : m[h];
            const float alpha_r = act ? (m[h] == q4_neg_inf() ? 0.0f : q4_expf_fast(m[h] - next_m)) : 1.0f;
            const float beta_r  = act ? q4_expf_fast(tile_m[h] - next_m) : 0.0f;
            const float l_old_s = l[h] * alpha_r;
            const float l_new   = act ? q4_fma(tile_l[h], beta_r, l_old_s) : l[h];
            const float inv_l   = (act && l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
            w_old_f[h]          = (act && l_new > 0.0f) ? (l_old_s * inv_l) : 1.0f;
            w_new_f[h]          = (act && l_new > 0.0f) ? (beta_r * inv_l) : 0.0f;
            m[h]                = next_m;
            l[h]                = l_new;
        }
        const uint32_t w_old_h0 = q4kf_h2_bcast(w_old_f[0]);
        const uint32_t w_old_h1 = q4kf_h2_bcast(w_old_f[1]);
        const uint32_t w_new_h0 = q4kf_h2_bcast(w_new_f[0]);
        const uint32_t w_new_h1 = q4kf_h2_bcast(w_new_f[1]);
        const uint32_t pa0[4]   = {
            q4kf_pack_f16x2(p[0][0], p[0][1]), q4kf_pack_f16x2(p[0][2], p[0][3]),
            q4kf_pack_f16x2(p[1][0], p[1][1]), q4kf_pack_f16x2(p[1][2], p[1][3]),
        };
        const uint32_t pa1[4]   = {
            q4kf_pack_f16x2(p[2][0], p[2][1]), q4kf_pack_f16x2(p[2][2], p[2][3]),
            q4kf_pack_f16x2(p[3][0], p[3][1]), q4kf_pack_f16x2(p[3][2], p[3][3]),
        };

        q4_cp_async_wait0();
        q4_sync(it);

        // Pre-populate next tile's key pointers while P@V runs (P@V never reads key_*)
        if (j0 + TK < n_keep) {
            fill_keys(j0 + TK);
        }

        // P @ V: 32 n8 tiles = full HD=256 in registers at 142 TFLOPS FP16-acc, fused normalized accumulation!
        Q4_UNROLL
        for (int q = 0; q < 32; q += 2) {
            uint32_t  vb[4];
            uint32_t  dv0[2] = { 0u, 0u }, dv1[2] = { 0u, 0u };
            const int c8     = q + (lane >> 4);
            q4_ldmatrix4_trans(vb, &kv_tile[rk0 * HD + ((c8 ^ (rk0 & 7)) << 3)]);
            q4kf_mma_f16_f16_m16n8k16(dv0, pa0, vb[0], vb[1]);
            q4kf_mma_f16_f16_m16n8k16(dv1, pa0, vb[2], vb[3]);
            q4_ldmatrix4_trans(vb, &kv_tile[rk1 * HD + ((c8 ^ (rk1 & 7)) << 3)]);
            q4kf_mma_f16_f16_m16n8k16(dv0, pa1, vb[0], vb[1]);
            q4kf_mma_f16_f16_m16n8k16(dv1, pa1, vb[2], vb[3]);
            o[q][0]     = q4kf_hfma2(w_new_h0, dv0[0], q4kf_hmul2(w_old_h0, o[q][0]));
            o[q][1]     = q4kf_hfma2(w_new_h1, dv0[1], q4kf_hmul2(w_old_h1, o[q][1]));
            o[q + 1][0] = q4kf_hfma2(w_new_h0, dv1[0], q4kf_hmul2(w_old_h0, o[q + 1][0]));
            o[q + 1][1] = q4kf_hfma2(w_new_h1, dv1[1], q4kf_hmul2(w_old_h1, o[q + 1][1]));
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int h = 0; h < 2; ++h) {
        const int ti = h == 0 ? ti_h0 : ti_h1;
        const int hi = g;
        if (ti >= bq_eff || hi >= grp) {
            continue;
        }
        const int64_t r = (int64_t) (t0 + ti) * a.nh + kvh * grp + hi;
        Q4_UNROLL
        for (int q = 0; q < 32; ++q) {
            const int dd            = q * 8 + 2 * tr;
            a.y[r * a.ldy + dd + 0] = q4_f16_lo(o[q][h]) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 0]);
            a.y[r * a.ldy + dd + 1] = q4_f16_hi(o[q][h]) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 1]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) fa;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_tc_fa2_qsa<128>: 4-warp (128-thread) FlashAttention-2 QSA sparse causal kernel (hd == 256, F16 KV,
// grp <= 8, kp == 4, page_cells % 4 == 0, n_top <= 512, max_p <= 32768 [up to 128K ctx!], 49.9 KiB smem -> 2 CTAs/SM!).
// Packs 8 selected kp == 4 pools into each TK == 32 tile (matching dense fa2's Q reuse, 1 O rescale per 32 keys,
// overlapped fill_tile with zero IDIV for power-of-2 page_cells, warp-level skip, and 142 TFLOPS FP16-acc MMA).

template <int NT> Q4_DEV void q4k_attn_tc_fa2_qsa(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 128, "q4k_attn_tc_fa2_qsa: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    const q4a_fb & a = fa.fb;
    constexpr int  HD = 256, TK = 32, KP = 4, BQ = 8, QR = 64;

    const int n_tb   = (a.T + BQ - 1) / BQ;
    const int tkv    = it.by();
    const int kvh    = tkv % a.nkv;
    const int tb     = (n_tb - 1) - (tkv / a.nkv);
    const int t0     = tb * BQ;
    const int bq_eff = (a.T - t0) < BQ ? (a.T - t0) : BQ;
    if (tb < 0 || bq_eff <= 0) {
        return;
    }
    const int grp  = a.nh / a.nkv;
    const int tid  = it.tid();
    const int warp = tid >> 5;  // 0..3 (16 rows = 2 tokens x 8 heads per warp)
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tr   = lane & 3;

    unsigned char * lp       = lds;
    uint16_t *      qs       = q4_lds_take<uint16_t>(lp, QR * HD);  // 32768 B (XOR-swizzled)
    uint16_t *      kv_tile  = q4_lds_take<uint16_t>(lp, TK * HD);  // 16384 B (XOR-swizzled, TK = 32!)
    uint32_t *      tile_ent = q4_lds_take<uint32_t>(lp, 8);        //    32 B
    uint64_t *      tile_k   = q4_lds_take<uint64_t>(lp, 8);        //    64 B
    uint64_t *      tile_v   = q4_lds_take<uint64_t>(lp, 8);        //    64 B
    int32_t *       meta     = q4_lds_take<int32_t>(lp, 16);        //    64 B (total 49376 <= 49920 B)

    const int  n0       = a.step != nullptr ? a.step->n0 : a.n0;
    const int  slot     = a.step != nullptr ? a.step->slot : a.slot;
    const int  r_lo_tok = n0 + t0;
    const int  r_hi_tok = n0 + t0 + bq_eff - 1;
    const int  max_p    = (r_hi_tok / KP) + 1;
    const int  max_u    = fa.ns;  // per-CTA union capacity in fa.part_o
    uint32_t * u_out    = reinterpret_cast<uint32_t *>(fa.part_o) + (int64_t) tkv * (int64_t) max_u;

    // Phase 0: Union QSA pools for all bq_eff <= 8 tokens into u_out[0..n_union-1] using temporary pmask in qs[0..max_p).
    uint8_t * pmask = reinterpret_cast<uint8_t *>(lds);
    for (int p = tid; p < max_p; p += NT) {
        pmask[p] = 0u;
    }
    q4_sync(it);
    for (int ti = 0; ti < bq_eff; ++ti) {
        const int32_t * pk  = a.idx + (int64_t) (t0 + ti) * a.n_top;
        const uint8_t   bit = (uint8_t) (1u << ti);
        for (int j = tid; j < a.n_top; j += NT) {
            const int32_t p = pk[j];
            if (p >= 0 && p < max_p) {
                pmask[p] = (uint8_t) (pmask[p] | bit);
            }
        }
        if (tid == 0) {
            const int rk = n0 + t0 + ti;
            if ((rk + 1) % KP != 0) {
                const int tp = rk / KP;
                if (tp >= 0 && tp < max_p) {
                    pmask[tp] = (uint8_t) (pmask[tp] | bit);
                }
            }
        }
        q4_sync(it);
    }
    const int chunk = (max_p + NT - 1) / NT;
    const int p0    = tid * chunk;
    const int p1    = (p0 + chunk < max_p) ? (p0 + chunk) : max_p;
    int32_t   lc    = 0;
    for (int p = p0; p < p1; ++p) {
        if (pmask[p] != 0u) {
            ++lc;
        }
    }
    int32_t inc = lc;
    Q4_UNROLL
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = q4_shfl(it, inc, lane >= d ? (lane - d) : lane);
        if (lane >= d) {
            inc += up;
        }
    }
    int32_t * w_tot = meta + 4;
    int32_t * w_off = meta + 8;
    if (lane == 31) {
        w_tot[warp] = inc;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t acc = 0;
        for (int w = 0; w < 4; ++w) {
            w_off[w] = acc;
            acc += w_tot[w];
        }
        meta[0] = acc < max_u ? acc : max_u;
    }
    q4_sync(it);
    int32_t out_i = w_off[warp] + (inc - lc);
    for (int p = p0; p < p1; ++p) {
        const uint8_t mk = pmask[p];
        if (mk != 0u && out_i < max_u) {
            u_out[out_i++] = ((uint32_t) p << 8) | (uint32_t) mk;
        }
    }
    q4_sync(it);
    const int n_union = meta[0];

    // Phase 1: Pre-scale Q by alpha into XOR-swizzled qs[64][256]
    const float alpha = a.alpha;
    const bool  q_vec = ((a.lda & 3) == 0) && (((uintptr_t) a.a & 15u) == 0u);
    Q4_UNROLL
    for (int e = tid; e < QR * (HD / 8); e += NT) {
        const int row = e >> 5;
        const int c8  = e & 31;
        const int dd  = c8 << 3;
        const int sw8 = (c8 ^ (row & 7)) << 3;
        const int ti  = row >> 3;
        const int hi  = row & 7;
        if (ti < bq_eff && hi < grp) {
            const float * qp = a.a + ((int64_t) (t0 + ti) * a.nh + kvh * grp + hi) * a.lda + dd;
            if (q_vec) {
                const q4_f4 q0 = q4_ld_f4(qp);
                const q4_f4 q1 = q4_ld_f4(qp + 4);
                q4_u4       pk;
                pk.x = q4kf_pack_f16x2(q0.x * alpha, q0.y * alpha);
                pk.y = q4kf_pack_f16x2(q0.z * alpha, q0.w * alpha);
                pk.z = q4kf_pack_f16x2(q1.x * alpha, q1.y * alpha);
                pk.w = q4kf_pack_f16x2(q1.z * alpha, q1.w * alpha);
                q4_st_u4(&qs[row * HD + sw8], pk);
            } else {
                q4_u4 pk;
                pk.x = q4kf_pack_f16x2(qp[0] * alpha, qp[1] * alpha);
                pk.y = q4kf_pack_f16x2(qp[2] * alpha, qp[3] * alpha);
                pk.z = q4kf_pack_f16x2(qp[4] * alpha, qp[5] * alpha);
                pk.w = q4kf_pack_f16x2(qp[6] * alpha, qp[7] * alpha);
                q4_st_u4(&qs[row * HD + sw8], pk);
            }
        } else {
            q4_st_u4(&qs[row * HD + sw8], q4_u4{ 0u, 0u, 0u, 0u });
        }
    }

    const uint64_t  rb       = (uint64_t) HD * 2u;
    const uint64_t  stride_c = (uint64_t) a.kv.nkv * rb;
    const int       pg_cells = a.kv.page_cells;
    const bool      pg_pow2  = (pg_cells & (pg_cells - 1)) == 0;
    int             pg_shift = 0;
    if (pg_pow2) {
        for (int v = pg_cells; v > 1; v >>= 1) {
            ++pg_shift;
        }
    }
    const int       pg_mask    = pg_cells - 1;
    const uint8_t * pg0        = q4kf_page_base(a.kv, slot, 0);
    const uint64_t  fallback_k = (uint64_t) (uintptr_t) (pg0 + a.kv.k_off);
    const uint64_t  fallback_v = (uint64_t) (uintptr_t) (pg0 + a.kv.v_off);

    auto fill_tile = [&](int u0) {
        if (tid < 8) {
            const uint32_t ent = (u0 + tid < n_union) ? u_out[u0 + tid] : 0u;
            tile_ent[tid]      = ent;
            if ((ent & 0xFFu) != 0u) {
                const int       c0  = (int) (ent >> 8) * KP;
                const int       pgi = pg_pow2 ? (c0 >> pg_shift) : (c0 / pg_cells);
                const int       loc = pg_pow2 ? (c0 & pg_mask) : (c0 % pg_cells);
                const uint8_t * pg  = q4a_page_base(a.kv, a.kv.page_tab[(int64_t) slot * a.kv.max_pages + pgi]);
                const uint64_t  at  = (uint64_t) (loc * a.kv.nkv + kvh) * rb;
                tile_k[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.k_off + at);
                tile_v[tid]         = (uint64_t) (uintptr_t) (pg + a.kv.v_off + at);
            } else {
                tile_k[tid] = fallback_k;
                tile_v[tid] = fallback_v;
            }
        }
    };

    fill_tile(0);
    q4_sync(it);

    float    m[2] = { q4_neg_inf(), q4_neg_inf() };
    float    l[2] = { 0.0f, 0.0f };
    uint32_t o[32][2];
    Q4_UNROLL
    for (int q = 0; q < 32; ++q) {
        o[q][0] = 0u;
        o[q][1] = 0u;
    }

    const int      q_row0 = warp * 16;
    const int      ti_h0  = warp * 2 + 0;
    const int      ti_h1  = warp * 2 + 1;
    const int      rk_h0  = r_lo_tok + ti_h0;
    const int      rk_h1  = r_lo_tok + ti_h1;
    const uint32_t w_bits = 3u << (warp * 2);
    const int      rq     = q_row0 + (lane & 15);
    const int      rk0    = 0 + (lane & 15);
    const int      rk1    = 16 + (lane & 15);
    const int      pq_hi  = tr >> 1;

    for (int u0 = 0; u0 < n_union; u0 += 8) {
        // Stage 8 K pools [32][256] F16 into XOR-swizzled kv_tile (8 cp.async16/thread, 1 warp per KV cell!)
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int       kk  = k * 4 + warp;
            const int       sw8 = (lane ^ (kk & 7)) << 3;
            const uint32_t  ent = tile_ent[k];
            const int       c0  = (int) (ent >> 8) * KP;
            const bool      ok  = ((ent & 0xFFu) != 0u) && (c0 + warp <= r_hi_tok);
            const uint8_t * src = reinterpret_cast<const uint8_t *>((uintptr_t) tile_k[k]) +
                                  (uint64_t) (ok ? warp : 0) * stride_c + (uint64_t) lane * 16u;
            q4_cp_async16(&kv_tile[kk * HD + sw8], src, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        q4_cp_async_wait0();
        q4_sync(it);

        const uint32_t mk_all = (tile_ent[0] | tile_ent[1] | tile_ent[2] | tile_ent[3] |
                                 tile_ent[4] | tile_ent[5] | tile_ent[6] | tile_ent[7]) & 0xFFu;
        const bool     w_act  = (mk_all & w_bits) != 0u;

        // Q @ K^T: 1 Q ldmatrix4 feeds ALL 4 K n8 tiles (TK = 32) at 142 TFLOPS FP16-acc!
        uint32_t sh[4][2] = { { 0u, 0u }, { 0u, 0u }, { 0u, 0u }, { 0u, 0u } };
        if (w_act) {
            Q4_UNROLL
            for (int k0 = 0; k0 < HD; k0 += 16) {
                uint32_t  qa[4], kb0[4], kb1[4];
                const int c8 = (k0 >> 3) + (lane >> 4);
                q4_ldmatrix4(qa, &qs[rq * HD + ((c8 ^ (rq & 7)) << 3)]);
                q4_ldmatrix4(kb0, &kv_tile[rk0 * HD + ((c8 ^ (rk0 & 7)) << 3)]);
                q4_ldmatrix4(kb1, &kv_tile[rk1 * HD + ((c8 ^ (rk1 & 7)) << 3)]);
                q4kf_mma_f16_f16_m16n8k16(sh[0], qa, kb0[0], kb0[2]);
                q4kf_mma_f16_f16_m16n8k16(sh[1], qa, kb0[1], kb0[3]);
                q4kf_mma_f16_f16_m16n8k16(sh[2], qa, kb1[0], kb1[2]);
                q4kf_mma_f16_f16_m16n8k16(sh[3], qa, kb1[1], kb1[3]);
            }
        }
        q4_sync(it);

        // Stage 8 V pools [32][256] F16 overlapped with warp-local online softmax
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int       kk  = k * 4 + warp;
            const int       sw8 = (lane ^ (kk & 7)) << 3;
            const uint32_t  ent = tile_ent[k];
            const int       c0  = (int) (ent >> 8) * KP;
            const bool      ok  = ((ent & 0xFFu) != 0u) && (c0 + warp <= r_hi_tok);
            const uint8_t * src = reinterpret_cast<const uint8_t *>((uintptr_t) tile_v[k]) +
                                  (uint64_t) (ok ? warp : 0) * stride_c + (uint64_t) lane * 16u;
            q4_cp_async16(&kv_tile[kk * HD + sw8], src, ok ? 16 : 0);
        }
        q4_cp_async_commit();

        uint32_t w_old_h0 = 0u, w_old_h1 = 0u, w_new_h0 = 0u, w_new_h1 = 0u;
        uint32_t pa0[4]   = { 0u, 0u, 0u, 0u };
        uint32_t pa1[4]   = { 0u, 0u, 0u, 0u };
        if (w_act) {
            float s[4][4];
            float tile_m[2] = { q4_neg_inf(), q4_neg_inf() };
            Q4_UNROLL
            for (int t = 0; t < 4; ++t) {
                const uint32_t et     = tile_ent[t * 2 + pq_hi];
                const int      c_base = (int) (et >> 8) * KP + 2 * (tr & 1);
                const uint32_t mkt    = et & 0xFFu;
                const float    raw[4] = { q4_f16_lo(sh[t][0]), q4_f16_hi(sh[t][0]),
                                          q4_f16_lo(sh[t][1]), q4_f16_hi(sh[t][1]) };
                Q4_UNROLL
                for (int e = 0; e < 4; ++e) {
                    const int  h      = e >> 1;
                    const int  ti_h   = h == 0 ? ti_h0 : ti_h1;
                    const int  rk_h   = h == 0 ? rk_h0 : rk_h1;
                    const int  c_cell = c_base + (e & 1);
                    const bool ok     = (((mkt >> ti_h) & 1u) != 0u) && (c_cell <= rk_h);
                    s[t][e]           = ok ? raw[e] : q4_neg_inf();
                    tile_m[h]         = tile_m[h] > s[t][e] ? tile_m[h] : s[t][e];
                }
            }
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                const float t1 = q4_shfl_xor(it, tile_m[h], 1);
                tile_m[h]      = tile_m[h] > t1 ? tile_m[h] : t1;
                const float t2 = q4_shfl_xor(it, tile_m[h], 2);
                tile_m[h]      = tile_m[h] > t2 ? tile_m[h] : t2;
            }
            float p[4][4];
            float tile_l[2] = { 0.0f, 0.0f };
            Q4_UNROLL
            for (int t = 0; t < 4; ++t) {
                Q4_UNROLL
                for (int e = 0; e < 4; ++e) {
                    const int   h  = e >> 1;
                    const float pv = (s[t][e] > q4_neg_inf()) ? q4_expf_fast(s[t][e] - tile_m[h]) : 0.0f;
                    p[t][e]        = pv;
                    tile_l[h]      = tile_l[h] + pv;
                }
            }
            float w_old_f[2], w_new_f[2];
            Q4_UNROLL
            for (int h = 0; h < 2; ++h) {
                tile_l[h] = tile_l[h] + q4_shfl_xor(it, tile_l[h], 1);
                tile_l[h] = tile_l[h] + q4_shfl_xor(it, tile_l[h], 2);
                const bool  act     = tile_m[h] > q4_neg_inf();
                const float next_m  = act ? (m[h] > tile_m[h] ? m[h] : tile_m[h]) : m[h];
                const float alpha_r = act ? (m[h] == q4_neg_inf() ? 0.0f : q4_expf_fast(m[h] - next_m)) : 1.0f;
                const float beta_r  = act ? q4_expf_fast(tile_m[h] - next_m) : 0.0f;
                const float l_old_s = l[h] * alpha_r;
                const float l_new   = act ? q4_fma(tile_l[h], beta_r, l_old_s) : l[h];
                const float inv_l   = (act && l_new > 0.0f) ? (1.0f / l_new) : 0.0f;
                w_old_f[h]          = (act && l_new > 0.0f) ? (l_old_s * inv_l) : 1.0f;
                w_new_f[h]          = (act && l_new > 0.0f) ? (beta_r * inv_l) : 0.0f;
                m[h]                = next_m;
                l[h]                = l_new;
            }
            w_old_h0 = q4kf_h2_bcast(w_old_f[0]);
            w_old_h1 = q4kf_h2_bcast(w_old_f[1]);
            w_new_h0 = q4kf_h2_bcast(w_new_f[0]);
            w_new_h1 = q4kf_h2_bcast(w_new_f[1]);
            pa0[0]   = q4kf_pack_f16x2(p[0][0], p[0][1]);
            pa0[1]   = q4kf_pack_f16x2(p[0][2], p[0][3]);
            pa0[2]   = q4kf_pack_f16x2(p[1][0], p[1][1]);
            pa0[3]   = q4kf_pack_f16x2(p[1][2], p[1][3]);
            pa1[0]   = q4kf_pack_f16x2(p[2][0], p[2][1]);
            pa1[1]   = q4kf_pack_f16x2(p[2][2], p[2][3]);
            pa1[2]   = q4kf_pack_f16x2(p[3][0], p[3][1]);
            pa1[3]   = q4kf_pack_f16x2(p[3][2], p[3][3]);
        }

        q4_cp_async_wait0();
        q4_sync(it);

        // Pre-populate next tile's 8 pool entries/pointers overlapped with P @ V (P @ V never reads tile_*)
        if (u0 + 8 < n_union) {
            fill_tile(u0 + 8);
        }

        if (w_act) {
            Q4_UNROLL
            for (int q = 0; q < 32; q += 2) {
                uint32_t  vb[4];
                uint32_t  dv0[2] = { 0u, 0u }, dv1[2] = { 0u, 0u };
                const int c8     = q + (lane >> 4);
                q4_ldmatrix4_trans(vb, &kv_tile[rk0 * HD + ((c8 ^ (rk0 & 7)) << 3)]);
                q4kf_mma_f16_f16_m16n8k16(dv0, pa0, vb[0], vb[1]);
                q4kf_mma_f16_f16_m16n8k16(dv1, pa0, vb[2], vb[3]);
                q4_ldmatrix4_trans(vb, &kv_tile[rk1 * HD + ((c8 ^ (rk1 & 7)) << 3)]);
                q4kf_mma_f16_f16_m16n8k16(dv0, pa1, vb[0], vb[1]);
                q4kf_mma_f16_f16_m16n8k16(dv1, pa1, vb[2], vb[3]);
                o[q][0]     = q4kf_hfma2(w_new_h0, dv0[0], q4kf_hmul2(w_old_h0, o[q][0]));
                o[q][1]     = q4kf_hfma2(w_new_h1, dv0[1], q4kf_hmul2(w_old_h1, o[q][1]));
                o[q + 1][0] = q4kf_hfma2(w_new_h0, dv1[0], q4kf_hmul2(w_old_h0, o[q + 1][0]));
                o[q + 1][1] = q4kf_hfma2(w_new_h1, dv1[1], q4kf_hmul2(w_old_h1, o[q + 1][1]));
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int h = 0; h < 2; ++h) {
        const int ti = h == 0 ? ti_h0 : ti_h1;
        const int hi = g;
        if (ti >= bq_eff || hi >= grp) {
            continue;
        }
        const int64_t r = (int64_t) (t0 + ti) * a.nh + kvh * grp + hi;
        Q4_UNROLL
        for (int q = 0; q < 32; ++q) {
            const int dd            = q * 8 + 2 * tr;
            a.y[r * a.ldy + dd + 0] = q4_f16_lo(o[q][h]) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 0]);
            a.y[r * a.ldy + dd + 1] = q4_f16_hi(o[q][h]) * q4_sigmoid_fast(a.b[r * a.ldb + dd + 1]);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) fa;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_merge_fast<256>: merges ns <= 64 splits of one (token, head) and applies sigmoid(gate).

template <int NT> Q4_DEV void q4k_attn_merge_fast(const q4_item & it, unsigned char * lds, const q4a_attn_fast & fa) {
    static_assert(NT == 256, "q4k_attn_merge_fast: NT = 256");
    const q4a_fb & a   = fa.fb;
    const int64_t  r   = it.bx();
    const int      tid = it.tid();
    const int      hd  = a.kv.hd;
    const int      ns  = fa.ns;

    unsigned char * lp = lds;
    float *         ws = q4_lds_take<float>(lp, 64);
    float *         st = q4_lds_take<float>(lp, 4);

    if (tid == 0) {
        const float * ml = fa.part_ml + r * ns * 2;
        float         mx = q4_neg_inf();
        for (int sp = 0; sp < ns; ++sp) {
            const float mv = ml[sp * 2 + 0];
            mx             = mx > mv ? mx : mv;
        }
        float l_tot = 0.0f;
        for (int sp = 0; sp < ns; ++sp) {
            const float mv = ml[sp * 2 + 0];
            const float lv = ml[sp * 2 + 1];
            const float w  = (mx > q4_neg_inf() && mv > q4_neg_inf()) ? q4_expf_fast(mv - mx) : 0.0f;
            ws[sp]         = w;
            l_tot          = q4_fma(lv, w, l_tot);
        }
        st[0] = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
    }
    q4_sync(it);

    const float   inv_l = st[0];
    const float * po    = fa.part_o + r * ns * hd;
    for (int dd = tid; dd < hd; dd += NT) {
        float acc = 0.0f;
        for (int sp = 0; sp < ns; ++sp) {
            const float w = ws[sp];
            if (w != 0.0f) {
                acc = q4_fma(w, po[(int64_t) sp * hd + dd], acc);
            }
        }
        a.y[r * a.ldy + dd] = (acc * inv_l) * q4_sigmoid_fast(a.b[r * a.ldb + dd]);
    }
}
