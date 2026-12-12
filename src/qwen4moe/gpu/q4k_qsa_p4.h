// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_qsa_p4.h - Pascal (sm_61..69) tiled FP32 QSA pool scorer for batched prompt reading
// (idim = 128, ih = 4, kv_type in {Q8_0, F16}).
//
// Geometry: NT = 256 (8 warps), BM = 16 tokens, BN = 32 pools.
//   - Early exits immediately when nv_max <= n_top (contexts <= 8K, where every visible pool is kept).
//   - For sparse contexts (> 8K), stages 32 pool keys into 16 KiB SMEM once across all 16 tokens x 4 heads
//     (64x fewer pool key reads than q4k_qsa_score_cu) and writes coalesced 32-float score strips.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"
#include "q4k_attn.h"
#include "q4k_qsa.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_qsa_p4_nt = 256;
constexpr int q4k_qsa_p4_bm = 16;
constexpr int q4k_qsa_p4_bn = 32;

Q4_HD size_t q4k_qsa_p4_lds() {
    // s_K[32][128] float (16384 B) + s_raw[32 * 136] (4352 B for coalesced uint4 Q8_0 staging)
    return (size_t) q4k_qsa_p4_bn * 128u * sizeof(float) + (size_t) q4k_qsa_p4_bn * 136u;
}

template <int NT>
Q4_DEV void q4k_qsa_score_p4(const q4_item & it, unsigned char * lds, const q4a_qsa_sel & a) {
    static_assert(NT == 256, "q4k_qsa_score_p4: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const q4_step & st     = *a.seq.step;
    const int       y0     = it.by() * q4k_qsa_p4_bm;
    const int       t0     = a.t0 + y0;
    const int       t_last = q4_min(st.T, t0 + q4k_qsa_p4_bm) - 1;
    if (t0 >= st.T || t_last < t0) {
        return;
    }
    const int pad   = q4a_kpool_pad(st.n_pools);
    const int pbase = it.bx() * q4k_qsa_p4_bn;
    if (pbase >= pad) {
        return;
    }
    const int nv_max = q4a_pools_visible(st.n_pools, st.n0 + t_last, a.kp);
    const int n_top  = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    if (nv_max <= n_top || pbase >= nv_max) {
        return;
    }

    const int      tid  = it.tid();
    const int      wid  = tid >> 5;  // 0..7 -> 2 tokens each
    const int      lane = tid & 31;  // 0..31 -> 4 dims (lane + 32*k) & output pool lane
    const uint32_t kt   = a.kv.kv_type;

    float * const   s_K   = reinterpret_cast<float *>(lds);
    uint8_t * const s_raw = lds + (size_t) q4k_qsa_p4_bn * 128u * sizeof(float);

    // Stage 32 pool keys x 128 floats into SMEM (256 threads = 32 pools x 8 segs of 16 elements).
    // For Q8_0 with contiguous 32-pool strips inside a KV page, load via coalesced uint4/uint2 first.
    const int pools_per_page = a.kv.page_cells / a.kp;
    if (kt == q4a_kv_q8_0 && pools_per_page >= q4k_qsa_p4_bn && (pools_per_page & (q4k_qsa_p4_bn - 1)) == 0) {
        const int             n_live = (nv_max - pbase) < q4k_qsa_p4_bn ? (nv_max - pbase) : q4k_qsa_p4_bn;
        const uint8_t * const base   = q4a_pool_key(a.kv, st.slot, pbase, a.kp, 128);
        if (n_live == q4k_qsa_p4_bn) {
            const uint4 * const src4 = reinterpret_cast<const uint4 *>(base);
            uint4 * const       dst4 = reinterpret_cast<uint4 *>(s_raw);
            dst4[tid]                = src4[tid];
            if (tid < 16) {
                dst4[256 + tid] = src4[256 + tid];
            }
        } else {
            const int           n_u2 = n_live * 17;
            const uint2 * const src2 = reinterpret_cast<const uint2 *>(base);
            uint2 * const       dst2 = reinterpret_cast<uint2 *>(s_raw);
            for (int i = tid; i < n_u2; i += NT) {
                dst2[i] = src2[i];
            }
        }
        q4_sync(it);
        const int     p_loc = tid >> 3;
        const int     seg   = tid & 7;
        const int     d0    = seg << 4;
        float * const dst   = s_K + p_loc * 128 + d0;
        if (p_loc >= n_live) {
            Q4_UNROLL for (int i = 0; i < 16; ++i) {
                dst[i] = 0.0f;
            }
        } else {
            const int        blk = seg >> 1;
            const int        hlf = (seg & 1) << 4;
            const uint8_t *  bp  = s_raw + p_loc * 136 + blk * 34;
            const float      sc  = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(bp));
            const uint16_t * qp2 = reinterpret_cast<const uint16_t *>(bp + 2 + hlf);
            Q4_UNROLL for (int i = 0; i < 8; ++i) {
                const uint16_t v2 = qp2[i];
                dst[2 * i + 0]    = (float) (int8_t) (v2 & 0xffu) * sc;
                dst[2 * i + 1]    = (float) (int8_t) (v2 >> 8) * sc;
            }
        }
    } else {
        const int             p_loc   = tid >> 3;
        const int             seg     = tid & 7;
        const int             p       = pbase + p_loc;
        const int             d0      = seg << 4;
        float * const         dst     = s_K + p_loc * 128 + d0;
        const uint8_t * const src_row = (p < nv_max) ? q4a_pool_key(a.kv, st.slot, p, a.kp, 128) : nullptr;
        if (src_row == nullptr) {
            Q4_UNROLL for (int i = 0; i < 16; ++i) {
                dst[i] = 0.0f;
            }
        } else if (kt == q4a_kv_q8_0) {
            const int       blk = seg >> 1;
            const int       hlf = (seg & 1) << 4;
            const uint8_t * bp  = src_row + blk * 34;
            const float     sc  = q4_f16_to_f32((uint16_t) (bp[0] | (bp[1] << 8)));
            const uint8_t * qp  = bp + 2 + hlf;
            Q4_UNROLL for (int i = 0; i < 16; ++i) {
                dst[i] = (float) (int8_t) qp[i] * sc;
            }
        } else {
            const uint16_t * hp = reinterpret_cast<const uint16_t *>(src_row) + d0;
            Q4_UNROLL for (int i = 0; i < 16; ++i) {
                dst[i] = q4_f16_to_f32(hp[i]);
            }
        }
    }
    q4_sync(it);

    const int  lt0   = wid << 1;
    const int  ta    = t0 + lt0;
    const int  tb    = ta + 1;
    const bool live0 = (ta < st.T);
    const bool live1 = (tb < st.T);

    float my_s0 = 0.0f;
    float my_s1 = 0.0f;

    for (int h = 0; h < a.ih; ++h) {
        float q0[4], q1[4];
        const float * qs0 = live0 ? (a.iq + ((int64_t) ta * a.ih + h) * 128) : nullptr;
        const float * qs1 = live1 ? (a.iq + ((int64_t) tb * a.ih + h) * 128) : nullptr;
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            const int d = k * 32 + lane;
            q0[k]       = live0 ? qs0[d] : 0.0f;
            q1[k]       = live1 ? qs1[d] : 0.0f;
        }
        for (int p = 0; p < q4k_qsa_p4_bn; ++p) {
            const float * kr = s_K + p * 128;
            float         d0 = 0.0f, d1 = 0.0f;
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const float kv = kr[k * 32 + lane];
                d0             = q4x_fma(q0[k], kv, d0);
                d1             = q4x_fma(q1[k], kv, d1);
            }
            Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                d0 += q4_shfl_xor(it, d0, off);
                d1 += q4_shfl_xor(it, d1, off);
            }
            if (lane == p) {
                my_s0 = my_s0 + q4_max(d0, 0.0f) * a.wgt;
                my_s1 = my_s1 + q4_max(d1, 0.0f) * a.wgt;
            }
        }
    }

    const int p_out = pbase + lane;
    if (p_out < pad) {
        if (live0) {
            const int nv0                              = q4a_pools_visible(st.n_pools, st.n0 + ta, a.kp);
            a.score[(int64_t) (y0 + lt0) * a.ld_score + p_out] = (p_out < nv0) ? (my_s0 + 0.0f) : q4k_ninf();
        }
        if (live1) {
            const int nv1                                  = q4a_pools_visible(st.n_pools, st.n0 + tb, a.kp);
            a.score[(int64_t) (y0 + lt0 + 1) * a.ld_score + p_out] = (p_out < nv1) ? (my_s1 + 0.0f) : q4k_ninf();
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
