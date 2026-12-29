// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_moe_grp.h - 1-WG parallel deterministic device mini-grouper for FITQ MoE verify windows (T = 2..8).
// Deduplicates resident GPU experts across slots <= q4k_fitq_moe_grp_max in device scratch (zero host sync,
// zero atomics, 100% CUDA/HIP graph capturable, skips experts[e] == nullptr computed on the CPU lane).

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_fitq_moe_grp_nt  = 64;
constexpr int q4k_fitq_moe_grp_max = 64;

struct q4k_fitq_moe_grp {
    int32_t expert;
    int32_t count;
    int32_t slots[8];
};

struct q4a_fitq_moe_grp {
    const int32_t *         sel        = nullptr;
    const uint8_t * const * experts    = nullptr;
    q4k_fitq_moe_grp *      groups     = nullptr;
    int32_t *               groups_cnt = nullptr;
    int32_t                 t_off      = 0;
    int32_t                 tn         = 0;
    int32_t                 k_il       = 0;
    int32_t                 lsel       = 0;
    int32_t                 max_grp    = 8;
};

Q4_HD size_t q4k_fitq_moe_grp_lds() {
    // s_exp[64] + s_scan0[64] + s_scan1[64] + s_grp[64] (~3.25 KiB)
    return 3u * q4k_fitq_align16((size_t) q4k_fitq_moe_grp_max * sizeof(int32_t)) +
           q4k_fitq_align16((size_t) q4k_fitq_moe_grp_max * sizeof(q4k_fitq_moe_grp));
}

template <int NT>
Q4_DEV void q4k_fitq_moe_group_slots(const q4_item & it, unsigned char * lds, const q4a_fitq_moe_grp & a) {
    static_assert(NT == q4k_fitq_moe_grp_nt, "q4k_fitq_moe_group_slots: requires NT == 64");
    const int32_t            tid     = it.tid();
    const int32_t            slots   = a.tn * a.k_il;
    const int32_t            lim     = slots < q4k_fitq_moe_grp_max ? (slots > 0 ? slots : 0) : q4k_fitq_moe_grp_max;
    const int32_t            max_grp = (a.max_grp > 0 && a.max_grp <= 8) ? a.max_grp : 8;
    int32_t * const          s_exp   = q4_lds_take<int32_t>(lds, (size_t) q4k_fitq_moe_grp_max);
    int32_t * const          s_scan0 = q4_lds_take<int32_t>(lds, (size_t) q4k_fitq_moe_grp_max);
    int32_t * const          s_scan1 = q4_lds_take<int32_t>(lds, (size_t) q4k_fitq_moe_grp_max);
    q4k_fitq_moe_grp * const s_grp   = q4_lds_take<q4k_fitq_moe_grp>(lds, (size_t) q4k_fitq_moe_grp_max);

    int32_t e = -1;
    if (tid < lim && a.k_il > 0 && a.sel != nullptr && a.experts != nullptr) {
        const int32_t lt  = tid / a.k_il;
        const int32_t j   = tid - lt * a.k_il;
        const int32_t raw = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + (int64_t) j];
        if (raw >= 0 && a.experts[raw] != nullptr) {
            e = raw;
        }
    }
    s_exp[tid]        = e;
    s_grp[tid].expert = -1;
    s_grp[tid].count  = 0;
    Q4_UNROLL for (int k = 0; k < 8; ++k) {
        s_grp[tid].slots[k] = 0;
    }
    q4_sync(it);

    // Parallel duplicate match: every thread reads the same s_exp[i] (LDS broadcast, 0 bank conflicts).
    // Produces the exact deterministic first-appearance order and chunking (<= max_grp per group).
    int32_t after = 0;
    int32_t head  = tid;
    int32_t pos   = 0;
    if (e >= 0) {
        for (int32_t i = 0; i < lim; ++i) {
            if (s_exp[i] == e) {
                if (i < tid) {
                    if (pos == 0) {
                        head = i;
                    }
                    ++pos;
                    if (pos == max_grp) {
                        pos  = 0;
                        head = tid;
                    }
                } else if (i > tid) {
                    ++after;
                }
            }
        }
    }

    const int32_t is_head = (e >= 0 && pos == 0) ? 1 : 0;
    s_scan0[tid]          = is_head;
    q4_sync(it);

    // 6-step Hillis-Steele inclusive prefix sum over 64 threads (wave32/wave64/emu agnostic).
    s_scan1[tid] = s_scan0[tid] + (tid >= 1 ? s_scan0[tid - 1] : 0);
    q4_sync(it);
    s_scan0[tid] = s_scan1[tid] + (tid >= 2 ? s_scan1[tid - 2] : 0);
    q4_sync(it);
    s_scan1[tid] = s_scan0[tid] + (tid >= 4 ? s_scan0[tid - 4] : 0);
    q4_sync(it);
    s_scan0[tid] = s_scan1[tid] + (tid >= 8 ? s_scan1[tid - 8] : 0);
    q4_sync(it);
    s_scan1[tid] = s_scan0[tid] + (tid >= 16 ? s_scan0[tid - 16] : 0);
    q4_sync(it);
    s_scan0[tid] = s_scan1[tid] + (tid >= 32 ? s_scan1[tid - 32] : 0);
    q4_sync(it);

    const int32_t ng     = s_scan0[63];
    const int32_t my_gid = s_scan0[tid] - is_head;
    if (is_head != 0) {
        s_scan1[tid] = my_gid;
    }
    q4_sync(it);

    if (e >= 0) {
        const int32_t gid    = s_scan1[head];
        s_grp[gid].slots[pos] = tid;
        if (is_head != 0) {
            s_grp[gid].expert = e;
            s_grp[gid].count  = (1 + after) < max_grp ? (1 + after) : max_grp;
        }
    }
    q4_sync(it);

    // Coalesced global write of packed group descriptors (10 int32 words per group).
    int32_t * const       dst     = reinterpret_cast<int32_t *>(a.groups);
    const int32_t * const src     = reinterpret_cast<const int32_t *>(s_grp);
    const int32_t         n_words = ng * (int32_t) (sizeof(q4k_fitq_moe_grp) / sizeof(int32_t));
    for (int32_t w = tid; w < n_words; w += NT) {
        dst[w] = src[w];
    }
    if (tid == 0) {
        a.groups_cnt[0] = ng;
    }
}
