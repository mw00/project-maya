// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_attn_p4_dec.h - Pascal (sm_61..69) coalesced uint4 decode & MTP-verify kernels for QSA pool scoring
// and QSA attention (Q8_0 KV, hd = 256, grp = 8, kp = 4, idim = 128, ih = 4).
//
// Motivation:
//   On Pascal with hybrid VRAM+RAM KV (MAYA_Q4_GPU_KV_VRAM_CTX), zero-copy pinned RAM KV pages over PCIe
//   collapse to ~0.5 GB/s under unaligned 1-byte/2-byte loads and 4x redundant reads across T=2..4 MTP verify
//   tokens. Each Q8_0 row (272 B = 17 x uint4) and each 32-pool QSA key strip (32 x 136 B = 272 x uint4) is
//   16-byte aligned and contiguous inside a 256-cell KV page.
//
//   1) q4k_qsa_score_p4_dec: loads 32 contiguous Q8_0 pool keys ONCE via coalesced uint4 into SMEM and scores
//      all T <= 8 tokens in the same pass with bit-identical reduction order to q4k_qsa_score_fast_entry.
//   2) q4k_attn_p4_dec: merges T <= 4 tokens' sorted QSA pool lists on the fly per deterministic split-K slot
//      (pool_id & (NS - 1)) == s, loads each unique pool's 4 K/V rows ONCE via coalesced uint4 into SMEM, and
//      updates each token's online softmax strictly one pool at a time so T = 1 (drafting off) and T = 2..4
//      (MTP verify) are bit-for-bit identical.
//
// Compiled ONLY inside gpu/q4g_p4.cu for sm_6x architectures (zero code emitted for sm_70..120).

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"
#include "q4k_qsa.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_p4_qsa_dec_nt  = 256;
constexpr int q4k_p4_qsa_dec_bp  = 32;  // 32 contiguous pools = 32 * 136 B = 4352 B = 272 * uint4
constexpr int q4k_p4_attn_dec_nt = 256;
constexpr int q4k_p4_attn_dec_ns = 8;   // 8 split-K slots x 2 KV heads = 16 CTAs (Pascal PCIe peak sweet spot)

Q4_HD size_t q4k_qsa_score_p4_dec_lds(int32_t t_cap) {
    // s_raw[32 * 136] (4352 B) + s_q[t_cap * 4 * 128] floats
    return 4352u + (size_t) t_cap * 4u * 128u * sizeof(float);
}

Q4_HD size_t q4k_attn_p4_dec_lds() {
    // s_kv_raw[16 * 272] (4352 B) + s_kr[16] (128 B) + s_vr[16] (128 B) + s_p[8 * 4 * 16] (2048 B) + ctrl (128 B)
    return 4352u + 256u + 2048u + 128u;
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700

static __device__ __forceinline__ float q4k_p4_f16_u16(uint16_t h) {
    return q4_f16_to_f32(h);
}

// Fast exact division by 17 for 0 <= idx < 272: (idx * 3856) >> 16 == idx / 17.
static __device__ __forceinline__ int q4k_p4_div17(int idx) {
    return (idx * 3856) >> 16;
}

// Coalesced uint4 load of n_rows (<= 16) Q8_0 rows (each 272 B = 17 uint4, 16-byte aligned) into s_kv_raw.
static __device__ __forceinline__ void q4k_p4_load_q8_rows_u4(
    uint8_t * s_kv_raw, const uint8_t * const * rows, int n_rows, int tid) {
    const int total_u4 = n_rows * 17;
    uint4 * const dst  = reinterpret_cast<uint4 *>(s_kv_raw);
    for (int idx = tid; idx < total_u4; idx += q4k_p4_attn_dec_nt) {
        const int             r   = q4k_p4_div17(idx);
        const int             c16 = idx - r * 17;
        const uint8_t * const src = rows[r];
        if (src != nullptr) {
            dst[idx] = reinterpret_cast<const uint4 *>(src)[c16];
        } else {
            dst[idx] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Decode 8 head-dim values d = b*32 + lane (b = 0..7) from a 272-byte Q8_0 row already staged in SMEM.
static __device__ __forceinline__ void q4k_p4_decode_q8_smem(
    const uint8_t * row_smem, int lane, float out[8]) {
    Q4_UNROLL for (int b = 0; b < 8; ++b) {
        const uint8_t * const bp = row_smem + b * 34;
        const uint16_t        sc = *reinterpret_cast<const uint16_t *>(bp);
        const float           d  = q4k_p4_f16_u16(sc);
        out[b]                   = (float) (int) (int8_t) bp[2 + lane] * d;
    }
}

#endif  // CUDA sm_61..69

// ----------------------------------------------------------------------------------------------------------------
// 1. Multi-token coalesced QSA pool scorer (T <= 8, idim = 128, ih = 4, Q8_0 KV, 64 pools/page)
// ----------------------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_qsa_score_p4_dec(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == q4k_p4_qsa_dec_nt, "q4k_qsa_score_p4_dec: NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st = *a.seq.step;
    const int       T  = st.T;
    if (T <= 0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * q4k_p4_qsa_dec_bp;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + T - 1, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top) {
        return;
    }

    const int tid = it.tid();
    if (pbase >= nv_max) {
        if (tid < q4k_p4_qsa_dec_bp) {
            const int p = pbase + tid;
            if (p < pad) {
                for (int t = 0; t < T; ++t) {
                    a.score[(int64_t) t * a.ld_score + p] = q4k_ninf();
                }
            }
        }
        return;
    }

    uint8_t * const s_raw = lds;
    float * const   s_q   = reinterpret_cast<float *>(lds + 4352u);

    // Stage all T tokens' indexer queries (T * 4 * 128 floats) into SMEM.
    const int n_qf = T * 512;
    for (int i = tid; i < n_qf; i += NT) {
        s_q[i] = a.iq[i];
    }

    // All 32 pools [pbase .. pbase+31] lie inside the same 256-cell (64-pool) KV page and are 100% contiguous.
    const int             n_live = (nv_max - pbase) < q4k_p4_qsa_dec_bp ? (nv_max - pbase) : q4k_p4_qsa_dec_bp;
    const uint8_t * const base   = q4a_pool_key(a.kv, st.slot, pbase, a.kp, 128);
    if (n_live == q4k_p4_qsa_dec_bp) {
        // 32 * 136 B = 4352 B = 272 x uint4, 16-byte aligned.
        const uint4 * const src4 = reinterpret_cast<const uint4 *>(base);
        uint4 * const       dst4 = reinterpret_cast<uint4 *>(s_raw);
        dst4[tid]                = src4[tid];
        if (tid < 16) {
            dst4[256 + tid] = src4[256 + tid];
        }
    } else {
        // Boundary partial block (< 32 pools): 136 B = 17 x uint2 (8-byte aligned).
        const int           n_u2 = n_live * 17;
        const uint2 * const src2 = reinterpret_cast<const uint2 *>(base);
        uint2 * const       dst2 = reinterpret_cast<uint2 *>(s_raw);
        for (int i = tid; i < n_u2; i += NT) {
            dst2[i] = src2[i];
        }
    }
    q4_sync(it);

    // 16 half-warps (g16 = 0..15, lane = 0..15) score 2 pools each (p_loc = g16 and g16 + 16).
    const int g16  = tid >> 4;
    const int lane = tid & 15;
    const int blk  = lane >> 2;
    const int sub  = lane & 3;

    for (int r = 0; r < 2; ++r) {
        const int p_loc = g16 + r * 16;
        const int p     = pbase + p_loc;
        if (p >= pad) {
            continue;
        }
        if (p_loc >= n_live) {
            if (lane == 0) {
                for (int t = 0; t < T; ++t) {
                    a.score[(int64_t) t * a.ld_score + p] = q4k_ninf();
                }
            }
            continue;
        }

        // Decode pool key ONCE from SMEM into 8 registers; exact match to q4k_qsa_score_fast_entry.
        const uint8_t * const  bp = s_raw + p_loc * 136 + blk * 34;
        const float            d  = q4k_p4_f16_u16(*reinterpret_cast<const uint16_t *>(bp));
        const uint16_t * const qp = reinterpret_cast<const uint16_t *>(bp + 2 + sub * 8);
        float                  kv[8];
        Q4_UNROLL for (int m = 0; m < 4; ++m) {
            const uint16_t qw = qp[m];
            kv[2 * m]         = (float) (int8_t) (qw & 0xffu) * d;
            kv[2 * m + 1]     = (float) (int8_t) (qw >> 8) * d;
        }

        for (int t = 0; t < T; ++t) {
            const int nv_t = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
            if (p >= nv_t) {
                if (lane == 0) {
                    a.score[(int64_t) t * a.ld_score + p] = q4k_ninf();
                }
                continue;
            }
            float s = 0.0f;
            Q4_UNROLL for (int h = 0; h < 4; ++h) {
                const float * const qh  = s_q + (t * 4 + h) * 128 + lane * 8;
                const float4        q0  = *reinterpret_cast<const float4 *>(qh);
                const float4        q1  = *reinterpret_cast<const float4 *>(qh + 4);
                float               acc = 0.0f;
                acc = q4x_fma(q0.x, kv[0], acc);
                acc = q4x_fma(q0.y, kv[1], acc);
                acc = q4x_fma(q0.z, kv[2], acc);
                acc = q4x_fma(q0.w, kv[3], acc);
                acc = q4x_fma(q1.x, kv[4], acc);
                acc = q4x_fma(q1.y, kv[5], acc);
                acc = q4x_fma(q1.z, kv[6], acc);
                acc = q4x_fma(q1.w, kv[7], acc);
                const float dh = q4_sum16(it, acc);
                s              = s + q4_max(dh, 0.0f) * a.wgt;
            }
            if (lane == 0) {
                a.score[(int64_t) t * a.ld_score + p] = s + 0.0f;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Multi-token coalesced QSA decode attention (TC in {1, 4}, hd = 256, grp = 8, kp = 4, Q8_0 KV)
//    Deterministic slot assignment (pool_id & (NS - 1)) == s + per-pool online softmax update guarantees
//    bit-identical results between T = 1 (drafting off) and T = 2..4 (MTP verify).
// ----------------------------------------------------------------------------------------------------------------
template <int TC, int NS>
Q4_DEV void q4k_attn_p4_dec(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(TC == 1 || TC == 4, "q4k_attn_p4_dec: TC must be 1 or 4");
    static_assert((NS & (NS - 1)) == 0 && NS > 0 && NS <= q4a_attn_slots, "q4k_attn_p4_dec: NS power of 2");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st = *a.seq.step;
    const int       T  = st.T;
    if (T <= 0) {
        return;
    }
    const int s         = it.bx();
    const int g         = it.by();
    const int tid       = it.tid();
    const int wid       = tid >> 5;   // 0..7 -> Q head h within KV head g
    const int lane      = tid & 31;   // 0..31 -> 8 head dims d = b*32 + lane
    const int slots_max = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    const float ninf    = q4k_ninf();

    unsigned char *   p_lds    = lds;
    uint8_t * const   s_kv_raw = q4_lds_take<uint8_t>(p_lds, 16u * 272u);
    const uint8_t **  s_kr     = q4_lds_take<const uint8_t *>(p_lds, 16u);
    const uint8_t **  s_vr     = q4_lds_take<const uint8_t *>(p_lds, 16u);
    float * const     s_sc     = q4_lds_take<float>(p_lds, 8u * 4u * 16u);  // [8 warps][4 tokens][16 cells]
    int32_t * const   s_ctrl   = q4_lds_take<int32_t>(p_lds, 32u);
    int32_t * const   s_idx    = s_ctrl + 0;   // [4]
    int32_t * const   s_nsel   = s_ctrl + 4;   // [4]
    int32_t * const   s_pool   = s_ctrl + 8;   // [4]
    int32_t * const   s_mask   = s_ctrl + 12;  // [4]
    int32_t * const   s_nb     = s_ctrl + 16;  // [1]

    // Load Q[t][wid][b*32+lane] into registers and zero O accumulators.
    float q[TC][8];
    float o[TC][8];
    float mv[TC];
    float lv[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        const bool live = (t < T);
        const float * const qsrc = live ? (a.q + ((int64_t) t * a.nh + (int64_t) (g * 8 + wid)) * 256) : nullptr;
        Q4_UNROLL for (int b = 0; b < 8; ++b) {
            q[t][b] = live ? qsrc[b * 32 + lane] * a.scale : 0.0f;
            o[t][b] = 0.0f;
        }
        mv[t] = ninf;
        lv[t] = 0.0f;
    }

    if (tid < TC) {
        s_idx[tid]  = 0;
        s_nsel[tid] = (tid < T) ? a.n_sel[tid] : 0;
    }
    q4_sync(it);

    float * const w_sc = s_sc + wid * 64;  // [4][16] for this warp

    // Streaming sorted-union merge over pools with (pool_id & (NS - 1)) == s, 4 pools (16 cells) per batch.
    for (;;) {
        if (tid == 0) {
            int nb = 0;
            while (nb < 4) {
                int min_p = 0x7fffffff;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        int                 ix = s_idx[t];
                        const int           ns = s_nsel[t];
                        const int32_t * const pl = a.pools + (int64_t) t * a.ld_pools;
                        while (ix < ns && (pl[ix] & (NS - 1)) != s) {
                            ++ix;
                        }
                        s_idx[t] = ix;
                        if (ix < ns) {
                            const int pv = pl[ix];
                            if (pv < min_p) {
                                min_p = pv;
                            }
                        }
                    }
                }
                if (min_p == 0x7fffffff) {
                    break;
                }
                int mask = 0;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < T) {
                        const int ix = s_idx[t];
                        if (ix < s_nsel[t]) {
                            const int32_t * const pl = a.pools + (int64_t) t * a.ld_pools;
                            if (pl[ix] == min_p) {
                                mask |= (1 << t);
                                s_idx[t] = ix + 1;
                            }
                        }
                    }
                }
                s_pool[nb] = min_p;
                s_mask[nb] = mask;
                ++nb;
            }
            s_nb[0] = nb;
        }
        q4_sync(it);

        const int nb = s_nb[0];
        if (nb == 0) {
            break;
        }
        const int n_rows = nb * 4;
        if (tid < 16) {
            if (tid < n_rows) {
                const int cell = s_pool[tid >> 2] * 4 + (tid & 3);
                s_kr[tid]      = q4a_k_row(a.kv, st.slot, cell, g);
                s_vr[tid]      = q4a_v_row(a.kv, st.slot, cell, g);
            } else {
                s_kr[tid] = nullptr;
                s_vr[tid] = nullptr;
            }
        }
        q4_sync(it);

        // Coalesced uint4 burst load of all n_rows K rows into SMEM.
        q4k_p4_load_q8_rows_u4(s_kv_raw, s_kr, n_rows, tid);
        q4_sync(it);

        // Q . K for each pool k = 0..nb-1 and active tokens in s_mask[k].
        for (int k = 0; k < nb; ++k) {
            const int mask = s_mask[k];
            Q4_UNROLL for (int m = 0; m < 4; ++m) {
                const int r = k * 4 + m;
                float     kv[8];
                q4k_p4_decode_q8_smem(s_kv_raw + r * 272, lane, kv);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if ((mask >> t) & 1) {
                        float dot = 0.0f;
                        Q4_UNROLL for (int b = 0; b < 8; ++b) {
                            dot = q4x_fma(q[t][b], kv[b], dot);
                        }
                        Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                            dot += q4_shfl_xor(it, dot, off);
                        }
                        if (lane == 0) {
                            w_sc[t * 16 + r] = dot;
                        }
                    }
                }
            }
        }
        q4_sync(it);

        // Coalesced uint4 burst load of all n_rows V rows into SMEM.
        q4k_p4_load_q8_rows_u4(s_kv_raw, s_vr, n_rows, tid);
        q4_sync(it);

        // Per-pool online softmax + P . V update (strictly one pool at a time -> bit-exact T=1 vs T=2..4).
        for (int k = 0; k < nb; ++k) {
            const int mask = s_mask[k];
            float     ev[TC][4];
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if ((mask >> t) & 1) {
                    const float s0  = w_sc[t * 16 + k * 4 + 0];
                    const float s1  = w_sc[t * 16 + k * 4 + 1];
                    const float s2  = w_sc[t * 16 + k * 4 + 2];
                    const float s3  = w_sc[t * 16 + k * 4 + 3];
                    const float mx  = q4_max(q4_max(s0, s1), q4_max(s2, s3));
                    const float mn  = q4_max(mv[t], mx);
                    const float fa  = (mv[t] > ninf) ? __expf(mv[t] - mn) : 0.0f;
                    const float e0  = __expf(s0 - mn);
                    const float e1  = __expf(s1 - mn);
                    const float e2  = __expf(s2 - mn);
                    const float e3  = __expf(s3 - mn);
                    const float sum = (e0 + e1) + (e2 + e3);
                    ev[t][0]        = e0;
                    ev[t][1]        = e1;
                    ev[t][2]        = e2;
                    ev[t][3]        = e3;
                    Q4_UNROLL for (int b = 0; b < 8; ++b) {
                        o[t][b] *= fa;
                    }
                    lv[t] = q4x_fma(lv[t], fa, sum);
                    mv[t] = mn;
                }
            }
            Q4_UNROLL for (int m = 0; m < 4; ++m) {
                const int r = k * 4 + m;
                float     vv[8];
                q4k_p4_decode_q8_smem(s_kv_raw + r * 272, lane, vv);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if ((mask >> t) & 1) {
                        const float w = ev[t][m];
                        Q4_UNROLL for (int b = 0; b < 8; ++b) {
                            o[t][b] = q4x_fma(w, vv[b], o[t][b]);
                        }
                    }
                }
            }
        }
        q4_sync(it);
    }

    // Tail cells (at most 3 cells per token) processed on slot s == 0 only, identically for T = 1 and T = 2..4.
    if (s == 0) {
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t >= T) {
                continue;
            }
            const int rank   = st.n0 + t;
            const int n_tail = (rank + 1) & 3;
            if (n_tail == 0) {
                continue;
            }
            const int c_start = rank + 1 - n_tail;
            if (tid < 4) {
                if (tid < n_tail) {
                    const int cell = c_start + tid;
                    s_kr[tid]      = q4a_k_row(a.kv, st.slot, cell, g);
                    s_vr[tid]      = q4a_v_row(a.kv, st.slot, cell, g);
                } else {
                    s_kr[tid] = nullptr;
                    s_vr[tid] = nullptr;
                }
            }
            q4_sync(it);

            q4k_p4_load_q8_rows_u4(s_kv_raw, s_kr, n_tail, tid);
            q4_sync(it);

            float ts[4];
            float mx = ninf;
            for (int m = 0; m < n_tail; ++m) {
                float kv[8];
                q4k_p4_decode_q8_smem(s_kv_raw + m * 272, lane, kv);
                float dot = 0.0f;
                Q4_UNROLL for (int b = 0; b < 8; ++b) {
                    dot = q4x_fma(q[t][b], kv[b], dot);
                }
                Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                    dot += q4_shfl_xor(it, dot, off);
                }
                ts[m] = dot;
                mx    = q4_max(mx, dot);
            }
            q4_sync(it);

            q4k_p4_load_q8_rows_u4(s_kv_raw, s_vr, n_tail, tid);
            q4_sync(it);

            const float mn  = q4_max(mv[t], mx);
            const float fa  = (mv[t] > ninf) ? __expf(mv[t] - mn) : 0.0f;
            float       sum = 0.0f;
            float       ev[4];
            for (int m = 0; m < n_tail; ++m) {
                ev[m] = __expf(ts[m] - mn);
                sum += ev[m];
            }
            Q4_UNROLL for (int b = 0; b < 8; ++b) {
                o[t][b] *= fa;
            }
            lv[t] = q4x_fma(lv[t], fa, sum);
            mv[t] = mn;
            for (int m = 0; m < n_tail; ++m) {
                float vv[8];
                q4k_p4_decode_q8_smem(s_kv_raw + m * 272, lane, vv);
                const float w = ev[m];
                Q4_UNROLL for (int b = 0; b < 8; ++b) {
                    o[t][b] = q4x_fma(w, vv[b], o[t][b]);
                }
            }
            q4_sync(it);
        }
    }

    // Write partial (o, mv, lv) to a.part for each live token t.
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        if (t < T) {
            float * const pp = a.part + (((int64_t) t * a.nh + (int64_t) (g * 8 + wid)) * slots_max + s) * (256 + 2);
            Q4_UNROLL for (int b = 0; b < 8; ++b) {
                pp[b * 32 + lane] = o[t][b];
            }
            if (lane == 0) {
                pp[256] = mv[t];
                pp[257] = lv[t];
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT, int NS>
Q4_DEV void q4k_attn_p4_dec_merge(const q4_item & it, const q4a_attn & a) {
    static_assert(NT == 256, "q4k_attn_p4_dec_merge: NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st = *a.seq.step;
    const int       t  = it.by();
    if (t >= st.T) {
        return;
    }
    const int           h         = it.bx();
    const int           tid       = it.tid();
    const int           slots_max = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    const float * const base      = a.part + ((int64_t) t * a.nh + (int64_t) h) * slots_max * (256 + 2);
    const float         ninf      = q4k_ninf();

    float ms[NS];
    float m = ninf;
    Q4_UNROLL for (int s = 0; s < NS; ++s) {
        const float v = base[(int64_t) s * (256 + 2) + 256];
        ms[s]         = v;
        m             = q4_max(m, v);
    }

    float l = 0.0f;
    float o = 0.0f;
    Q4_UNROLL for (int s = 0; s < NS; ++s) {
        if (ms[s] > ninf) {
            const float w = __expf(ms[s] - m);
            l             = q4x_fma(base[(int64_t) s * (256 + 2) + 257], w, l);
            o             = q4x_fma(base[(int64_t) s * (256 + 2) + tid], w, o);
        }
    }

    const int64_t row = ((int64_t) t * a.nh + (int64_t) h) * 256;
    const float   att = o / l;
    if (a.pregate != nullptr) {
        a.pregate[row + tid] = att;
    }
    a.out[row + tid] = att * (1.0f / (1.0f + __expf(-a.gate[row + tid])));
#else
    (void) it;
    (void) a;
#endif
}
