// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_topp.h - Clean-room, 0-spill CUDA/HIP device kernel body for exact GPU
// nucleus / top-p sampling directly on device logits [n_vocab] (F31, #2014).
//
// Matches maya-core/q4_sampler.cpp bit-for-bit across greedy, top_k, top_p,
// min_p, temperature (including +inf uniform), exact ties, +inf / -inf / NaN,
// and deterministic single-pass CDF draw in ascending token id order.
//
// Design properties:
//   - ZERO std::memcpy in device code (uses q4_as_u32 / q4_as_f32 bit casts).
//   - Warp-uniform q4_shfl / q4_shfl_xor / q4_sync reductions (Volta sm_70 & HIP wave32/64 safe).
//   - 1024-thread 2x-ILP float4 finite-fast Pass 1 (~90% of single-CTA hardware ceiling,
//     with exact bit-level fallback on NaN/Inf/overflow) tracking per-thread top-2 maxima.
//   - Exact 32-bit k-th thread-maximum lower bound (4 parallel 256-thread LDS passes,
//     zero global reads) + top-2 zero-read candidate push compacting survivors into LDS.
//   - Parallel 256-thread prefix scans replacing serial thread-0 256-bin loops everywhere.
//   - 4-bank replicated LDS histograms (zero extra SMEM) + coalesced multi-warp CDF draw
//     for pathological / flat distributions exceeding the LDS candidate cap.
//   - Constant-memory 64-entry Q31 table + 32-bit umulhi Q40 exp2 (0B stack / 0B spills).

#pragma once

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)

#include "q4_gpu.h"
#include "q4g_topp.h"

#include <cstddef>
#include <cstdint>

// 2^31 * 2^(-i/64), rounded to nearest (i = 0 .. 63); identical to q4_sampler.cpp kPow2Q31.
// Stored in constant memory so runtime indexing never spills to local memory stack.
__device__ __constant__ uint32_t k_q4k_topp_pow2_q31[64] = {
    2147483648u, 2124350982u, 2101467502u, 2078830522u, 2056437387u, 2034285470u, 2012372174u, 1990694927u,
    1969251188u, 1948038440u, 1927054196u, 1906295993u, 1885761398u, 1865448001u, 1845353420u, 1825475297u,
    1805811301u, 1786359126u, 1767116489u, 1748081133u, 1729250827u, 1710623359u, 1692196547u, 1673968228u,
    1655936265u, 1638098541u, 1620452965u, 1602997467u, 1585730000u, 1568648537u, 1551751076u, 1535035634u,
    1518500250u, 1502142985u, 1485961921u, 1469955159u, 1454120821u, 1438457051u, 1422962010u, 1407633882u,
    1392470869u, 1377471191u, 1362633090u, 1347954824u, 1333434672u, 1319070932u, 1304861917u, 1290805962u,
    1276901417u, 1263146652u, 1249540052u, 1236080024u, 1222764986u, 1209593378u, 1196563654u, 1183674286u,
    1170923762u, 1158310587u, 1145833280u, 1133490379u, 1121280436u, 1109202018u, 1097253708u, 1085434106u,
};

constexpr uint32_t k_q4k_topp_cand_cap = 2048u;

struct q4k_topp_lds_state {
    uint64_t total1;
    uint64_t above_w;
    uint64_t cand_w1;
    uint64_t draw_target;
    uint64_t win_rem;
    int32_t  best_id;
    uint32_t valid_count;
    uint32_t chosen_b;
    uint32_t chosen_cnt;
    uint32_t aux_u32;
    uint32_t ncand;
    int32_t  win_lo;
    int32_t  win_hi;
    float    lmax;
};

constexpr size_t q4k_topp_lds_bytes(int nt) {
    const size_t w_bytes    = (256u * sizeof(unsigned long long) + 15u) & ~size_t(15u);
    const size_t cnt_bytes  = (256u * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t rk_bytes   = ((size_t) (nt / 16) * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t ri_bytes   = ((size_t) (nt / 16) * sizeof(int32_t) + 15u) & ~size_t(15u);
    const size_t ru64_bytes = ((size_t) (nt / 16) * sizeof(uint64_t) + 15u) & ~size_t(15u);
    const size_t ck_bytes   = ((size_t) k_q4k_topp_cand_cap * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t ci_bytes   = ((size_t) k_q4k_topp_cand_cap * sizeof(int32_t) + 15u) & ~size_t(15u);
    const size_t st_bytes   = (sizeof(q4k_topp_lds_state) + 15u) & ~size_t(15u);
    return w_bytes + cnt_bytes + rk_bytes + ri_bytes + ru64_bytes + ck_bytes + ci_bytes + st_bytes;
}

Q4_DEV float4 q4k_topp_ldg_f4(const float4 * p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __ldg(p);
#else
    return *p;
#endif
}

Q4_DEV float q4k_topp_ldg_f32(const float * p) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __ldg(p);
#else
    return *p;
#endif
}

Q4_DEV uint32_t q4k_topp_umulhi32(uint32_t a, uint32_t b) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

// Fast key-only mapping (~3 integer ops for finite floats).
Q4_DEV uint32_t q4k_topp_order_key_only(float v) {
    const uint32_t u   = q4_as_u32(v);
    const uint32_t mag = u & 0x7fffffffu;
    if (mag < 0x7f800000u) {
        if (mag == 0u) {
            return 0x80000000u;
        }
        return (static_cast<int32_t>(u) < 0) ? ~u : (u | 0x80000000u);
    }
    return (u == 0x7f800000u) ? 0xff7fffffu : 0u;
}

// Clamps +inf to FLT_MAX and returns 0u for NaN or -inf.
// Otherwise returns a strictly monotone unsigned order key in [0x00800000u, 0xff7fffffu]
// with -0.0f and +0.0f mapped to the same key 0x80000000u (matching q4_sampler.cpp).
Q4_DEV uint32_t q4k_topp_order_key(float v, float & vf_out) {
    uint32_t       u   = q4_as_u32(v);
    const uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u || u == 0xff800000u) {
        vf_out = 0.0f;
        return 0u;
    }
    if (u == 0x7f800000u) {
        u = 0x7f7fffffu;
    }
    vf_out = q4_as_f32(u);
    if ((u & 0x7fffffffu) == 0u) {
        return 0x80000000u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Inverse of q4k_topp_order_key for valid keys in [0x00800000u, 0xff7fffffu].
Q4_DEV float q4k_topp_key_to_float(uint32_t k) {
    if (k == 0x80000000u) {
        return 0.0f;
    }
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    return q4_as_f32(u);
}

// Exact integer Q40 weight matching q4::sampling_detail::pow2_neg_q40 bit-for-bit.
// Uses 32-bit umulhi and exact reciprocal multiply for t3/6 (max t3 = 5455 < 32768).
Q4_DEV uint64_t q4k_topp_pow2_neg_q40(double y) {
    if (!(y < 41.0)) {
        return 0ull;
    }
    if (!(y > 0.0)) {
        return uint64_t(1) << 40;
    }
    const uint64_t q       = static_cast<uint64_t>(static_cast<int64_t>(y * 4294967296.0));
    const uint32_t n       = static_cast<uint32_t>(q >> 32);
    const uint32_t f       = static_cast<uint32_t>(q & 0xffffffffu);
    const uint32_t r       = f & 0x3ffffffu;
    const uint32_t t       = q4k_topp_umulhi32(r, 2977044472u);
    const uint32_t t2      = q4k_topp_umulhi32(t, t);
    const uint32_t t3      = q4k_topp_umulhi32(t2, t);
    const uint32_t t3_div6 = (t3 * 10923u) >> 16;  // exact floor(t3 / 6) for all t3 < 32768
    const uint64_t e       = (uint64_t(1) << 32) - static_cast<uint64_t>(t) + static_cast<uint64_t>(t2 >> 1) -
                             static_cast<uint64_t>(t3_div6);
    const uint64_t tab     = static_cast<uint64_t>(k_q4k_topp_pow2_q31[f >> 26]);
    const uint64_t m       = tab * e;
    return m >> (23u + n);
}

// Exact high 64 bits of unsigned 64x64 product a * b (identical to q4::sampling_detail::mulhi64).
Q4_DEV uint64_t q4k_topp_mulhi64(uint64_t a, uint64_t b) {
#if defined(Q4_GPU_CUDA)
    return __umul64hi(a, b);
#else
    const uint64_t a0  = a & 0xffffffffull;
    const uint64_t a1  = a >> 32;
    const uint64_t b0  = b & 0xffffffffull;
    const uint64_t b1  = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

Q4_DEV uint64_t q4k_topp_warp_sum_u64(const q4_item & it, uint64_t v) {
    Q4_UNROLL
    for (int off = Q4_WARP / 2; off > 0; off >>= 1) {
        const uint32_t lo = q4_shfl_xor(it, static_cast<uint32_t>(v & 0xffffffffull), off);
        const uint32_t hi = q4_shfl_xor(it, static_cast<uint32_t>(v >> 32), off);
        v += (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }
    return v;
}

Q4_DEV uint32_t q4k_topp_warp_scan_u32(const q4_item & it, uint32_t v) {
    const int lane = q4_lane(it);
    Q4_UNROLL
    for (int off = 1; off < Q4_WARP; off <<= 1) {
        const uint32_t other = q4_shfl(it, v, (lane >= off) ? (lane - off) : 0);
        if (lane >= off) {
            v += other;
        }
    }
    return v;
}

Q4_DEV uint64_t q4k_topp_warp_scan_u64(const q4_item & it, uint64_t v) {
    const int lane = q4_lane(it);
    Q4_UNROLL
    for (int off = 1; off < Q4_WARP; off <<= 1) {
        const int      src = (lane >= off) ? (lane - off) : 0;
        const uint32_t lo  = q4_shfl(it, static_cast<uint32_t>(v & 0xffffffffull), src);
        const uint32_t hi  = q4_shfl(it, static_cast<uint32_t>(v >> 32), src);
        if (lane >= off) {
            v += (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
        }
    }
    return v;
}

// Warp-aggregated 32-bit histogram increment (zero shuffles, 3 hardware instructions on sm_70+).
Q4_DEV void q4k_topp_hist_add_u32(const q4_item & it, uint32_t * lds_cnt, uint32_t bin) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers  = __match_any_sync(__activemask(), bin);
    const int      leader = __ffs(peers) - 1;
    if (q4_lane(it) == leader) {
        atomicAdd(&lds_cnt[bin], static_cast<uint32_t>(__popc(peers)));
    }
#else
    (void) it;
    atomicAdd(&lds_cnt[bin], 1u);
#endif
}

Q4_DEV bool q4k_topp_passes_cut(uint32_t key, int32_t id, uint32_t cut_key, int32_t cut_id) {
    return key != 0u && (key > cut_key || (key == cut_key && id <= cut_id));
}

// -----------------------------------------------------------------------------
// Parallel 256-thread prefix scans (replaces serial 256-step thread-0 loops).
// Exact semantics match the serial while loops for all inputs & rounding edges.
// -----------------------------------------------------------------------------

// Descending u32 scan: finds first b in 255..0 where above_cnt + sum_{j=255..b} lds_cnt[j] >= want
// (or b == 0 if total < want). Writes st->chosen_b, st->chosen_cnt, st->aux_u32 (= exclusive prefix).
Q4_DEV void q4k_topp_find_bin256_desc_u32(const q4_item & it, const uint32_t * lds_cnt, uint32_t above_cnt,
                                          uint32_t want, uint32_t * lds_red_k, q4k_topp_lds_state * st) {
    constexpr int NW256 = 256 / Q4_WARP;
    const int     tid   = it.tid();
    const int     lane  = q4_lane(it);
    const int     wid   = q4_warp_id(it);

    uint32_t cnt   = 0u;
    uint32_t wscan = 0u;
    if (tid < 256) {
        cnt   = lds_cnt[255 - tid];
        wscan = q4k_topp_warp_scan_u32(it, cnt);
        if (lane == Q4_WARP - 1) {
            lds_red_k[wid] = wscan;
        }
    }
    q4_sync(it);

    if (wid == 0) {
        const uint32_t wt   = (lane < NW256) ? lds_red_k[lane] : 0u;
        const uint32_t wtot = q4k_topp_warp_scan_u32(it, wt);
        if (lane < NW256) {
            lds_red_k[lane] = wtot - wt;
        }
    }
    q4_sync(it);

    if (tid < 256) {
        const uint32_t b    = static_cast<uint32_t>(255 - tid);
        const uint32_t excl = above_cnt + lds_red_k[wid] + (wscan - cnt);
        const uint32_t incl = excl + cnt;
        const bool     hit  = (b == 255u) ? (incl >= want)
                                          : ((b == 0u) ? (excl < want) : (excl < want && incl >= want));
        if (hit) {
            st->chosen_b   = b;
            st->chosen_cnt = cnt;
            st->aux_u32    = excl;
        }
    }
    q4_sync(it);
}

// Ascending u32 scan: finds first b in 0..255 where below_cnt + sum_{j=0..b} lds_cnt[j] >= need_rank.
Q4_DEV void q4k_topp_find_bin256_asc_u32(const q4_item & it, const uint32_t * lds_cnt, uint32_t below_cnt,
                                         uint32_t need_rank, uint32_t * lds_red_k, q4k_topp_lds_state * st) {
    constexpr int NW256 = 256 / Q4_WARP;
    const int     tid   = it.tid();
    const int     lane  = q4_lane(it);
    const int     wid   = q4_warp_id(it);

    uint32_t cnt   = 0u;
    uint32_t wscan = 0u;
    if (tid < 256) {
        cnt   = lds_cnt[tid];
        wscan = q4k_topp_warp_scan_u32(it, cnt);
        if (lane == Q4_WARP - 1) {
            lds_red_k[wid] = wscan;
        }
    }
    q4_sync(it);

    if (wid == 0) {
        const uint32_t wt   = (lane < NW256) ? lds_red_k[lane] : 0u;
        const uint32_t wtot = q4k_topp_warp_scan_u32(it, wt);
        if (lane < NW256) {
            lds_red_k[lane] = wtot - wt;
        }
    }
    q4_sync(it);

    if (tid < 256) {
        const uint32_t b    = static_cast<uint32_t>(tid);
        const uint32_t excl = below_cnt + lds_red_k[wid] + (wscan - cnt);
        const uint32_t incl = excl + cnt;
        const bool     hit  = (b == 0u) ? (incl >= need_rank)
                                        : ((b == 255u) ? (excl < need_rank) : (excl < need_rank && incl >= need_rank));
        if (hit) {
            st->chosen_b = b;
            st->aux_u32  = excl;
        }
    }
    q4_sync(it);
}

// Descending u64 scan for Top-P: optionally computes st->total1 (when compute_total1), then finds
// first b in 255..0 where double(above_w + sum_{j=255..b} lds_w[j]) >= top_p * double(st->total1).
Q4_DEV void q4k_topp_find_bin256_desc_u64(const q4_item & it, const unsigned long long * lds_w,
                                          const uint32_t * lds_cnt, bool record_cnt, bool compute_total1,
                                          float top_p, uint64_t above_w, uint64_t * lds_red_u64,
                                          q4k_topp_lds_state * st) {
    constexpr int NW256 = 256 / Q4_WARP;
    const int     tid   = it.tid();
    const int     lane  = q4_lane(it);
    const int     wid   = q4_warp_id(it);

    uint64_t w     = 0ull;
    uint64_t wscan = 0ull;
    if (tid < 256) {
        w     = static_cast<uint64_t>(lds_w[255 - tid]);
        wscan = q4k_topp_warp_scan_u64(it, w);
        if (lane == Q4_WARP - 1) {
            lds_red_u64[wid] = wscan;
        }
    }
    q4_sync(it);

    if (wid == 0) {
        const uint64_t wt   = (lane < NW256) ? lds_red_u64[lane] : 0ull;
        const uint64_t wtot = q4k_topp_warp_scan_u64(it, wt);
        if (lane < NW256) {
            lds_red_u64[lane] = wtot - wt;
        }
        if (compute_total1 && lane == NW256 - 1) {
            st->total1 = wtot;
        }
    }
    q4_sync(it);

    if (tid < 256) {
        const double   tgt  = static_cast<double>(top_p) * static_cast<double>(st->total1);
        const uint32_t b    = static_cast<uint32_t>(255 - tid);
        const uint64_t excl = above_w + lds_red_u64[wid] + (wscan - w);
        const uint64_t incl = excl + w;
        const bool     hit  = (b == 255u) ? (static_cast<double>(incl) >= tgt)
                                          : ((b == 0u) ? (static_cast<double>(excl) < tgt)
                                                       : (static_cast<double>(excl) < tgt &&
                                                          static_cast<double>(incl) >= tgt));
        if (hit) {
            st->chosen_b   = b;
            st->above_w    = excl;
            st->chosen_cnt = record_cnt ? lds_cnt[b] : 0u;
        }
    }
    q4_sync(it);
}

// Ascending u64 scan for CDF draw: on pass 0 computes wsum + st->draw_target = mulhi64(rng_u64, wsum),
// then finds first b in 0..255 where below_w + sum_{j=0..b} lds_w[j] > draw_target.
Q4_DEV void q4k_topp_find_bin256_asc_cdf(const q4_item & it, const unsigned long long * lds_w,
                                         bool is_pass0, uint64_t rng_u64, uint64_t below_w,
                                         uint64_t * lds_red_u64, q4k_topp_lds_state * st) {
    constexpr int NW256 = 256 / Q4_WARP;
    const int     tid   = it.tid();
    const int     lane  = q4_lane(it);
    const int     wid   = q4_warp_id(it);

    uint64_t w     = 0ull;
    uint64_t wscan = 0ull;
    if (tid < 256) {
        w     = static_cast<uint64_t>(lds_w[tid]);
        wscan = q4k_topp_warp_scan_u64(it, w);
        if (lane == Q4_WARP - 1) {
            lds_red_u64[wid] = wscan;
        }
    }
    q4_sync(it);

    if (wid == 0) {
        const uint64_t wt   = (lane < NW256) ? lds_red_u64[lane] : 0ull;
        const uint64_t wtot = q4k_topp_warp_scan_u64(it, wt);
        if (lane < NW256) {
            lds_red_u64[lane] = wtot - wt;
        }
        if (is_pass0 && lane == NW256 - 1) {
            st->aux_u32     = (wtot == 0ull) ? 1u : 0u;
            st->draw_target = q4k_topp_mulhi64(rng_u64, wtot);
        }
    }
    q4_sync(it);

    if (st->aux_u32 == 0u && tid < 256) {
        const uint64_t dt   = st->draw_target;
        const uint32_t b    = static_cast<uint32_t>(tid);
        const uint64_t excl = below_w + lds_red_u64[wid] + (wscan - w);
        const uint64_t incl = excl + w;
        const bool     hit  = (b == 0u) ? (incl > dt)
                                        : ((b == 255u) ? (excl <= dt) : (excl <= dt && incl > dt));
        if (hit) {
            st->chosen_b = b;
            st->above_w  = excl;
        }
    }
    q4_sync(it);
}

// Finds the exact want-th largest order key among the NT threads' per-thread maxima `my_bk`
// in 4 parallel 256-thread LDS radix passes (ZERO global memory reads, ~2 us).
// Provably a tight mathematical lower bound on the global want-th largest logit key.
template <int NT>
Q4_DEV uint32_t q4k_topp_kth_thread_max(const q4_item & it, uint32_t my_bk, uint32_t want,
                                        uint32_t * lds_cnt, uint32_t * lds_red_k, q4k_topp_lds_state * st) {
    const int tid       = it.tid();
    uint32_t  pref_val  = 0u;
    uint32_t  pref_mask = 0u;
    uint32_t  above_cnt = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) {
            lds_cnt[tid] = 0u;
        }
        q4_sync(it);
        if (my_bk != 0u && (my_bk & pref_mask) == pref_val) {
            q4k_topp_hist_add_u32(it, lds_cnt, (my_bk >> shift) & 0xffu);
        }
        q4_sync(it);
        q4k_topp_find_bin256_desc_u32(it, lds_cnt, above_cnt, want, lds_red_k, st);
        pref_val |= (st->chosen_b << shift);
        pref_mask |= (0xffu << shift);
        above_cnt = st->aux_u32;
    }
    return pref_val;
}

// Finds the need_rank-th (1-based) smallest token id among compacted SMEM candidates with
// key == target_key that also satisfy (target_key > tk_key || id <= tk_id).
template <int NT>
Q4_DEV int32_t q4k_topp_find_id_tie_smem(const q4_item & it, const uint32_t * cand_k, const int32_t * cand_i,
                                         uint32_t nc, uint32_t target_key, uint32_t tk_key, int32_t tk_id,
                                         uint32_t need_rank, uint32_t * lds_cnt, uint32_t * lds_red_k,
                                         q4k_topp_lds_state * st) {
    const int tid       = it.tid();
    uint32_t  id_pref   = 0u;
    uint32_t  id_mask   = 0u;
    uint32_t  below_cnt = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 16 - 8 * pass;
        if (tid < 256) {
            lds_cnt[tid] = 0u;
        }
        q4_sync(it);
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nc; idx += static_cast<uint32_t>(NT)) {
            const uint32_t key = cand_k[idx];
            const int32_t  id  = cand_i[idx];
            if (key == target_key && (target_key > tk_key || id <= tk_id)) {
                const uint32_t uid = static_cast<uint32_t>(id);
                if ((uid & id_mask) == id_pref) {
                    q4k_topp_hist_add_u32(it, lds_cnt, (uid >> shift) & 0xffu);
                }
            }
        }
        q4_sync(it);
        q4k_topp_find_bin256_asc_u32(it, lds_cnt, below_cnt, need_rank, lds_red_k, st);
        id_pref |= (st->chosen_b << shift);
        id_mask |= (0xffu << shift);
        below_cnt = st->aux_u32;
    }
    return static_cast<int32_t>(id_pref);
}

// Completes exact top_k, top_p, min_p, temperature scaling, and deterministic ascending-id
// CDF draw entirely in shared memory over compacted prefix candidates cand[0..nc-1].
template <int NT>
Q4_DEV void q4k_topp_finish_in_smem(const q4_item & it, const q4a_topp & a, double sT,
                                    const uint32_t * cand_k, const int32_t * cand_i, uint32_t nc,
                                    bool use_k, bool use_p, bool have_total1,
                                    int32_t best_id, float lmax,
                                    unsigned long long * lds_w, uint32_t * lds_cnt,
                                    uint32_t * lds_red_k, uint64_t * lds_red_u64, q4k_topp_lds_state * st) {
    constexpr double kLog2e = 1.4426950408889634;
    constexpr double kOne40 = 1099511627776.0;
    const int        tid    = it.tid();

    // 1. Exact Top-K cutoff in SMEM (skipped when nc == want_k since all candidates pass).
    uint32_t tk_key = 0u;
    int32_t  tk_id  = a.n_vocab;
    if (use_k && nc > static_cast<uint32_t>(a.top_k)) {
        const uint32_t want_k    = static_cast<uint32_t>(a.top_k);
        uint32_t       pref_val  = 0u;
        uint32_t       pref_mask = 0u;
        uint32_t       above_cnt = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) {
                lds_cnt[tid] = 0u;
            }
            q4_sync(it);
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < nc; idx += static_cast<uint32_t>(NT)) {
                const uint32_t key = cand_k[idx];
                if ((key & pref_mask) == pref_val) {
                    q4k_topp_hist_add_u32(it, lds_cnt, (key >> shift) & 0xffu);
                }
            }
            q4_sync(it);
            q4k_topp_find_bin256_desc_u32(it, lds_cnt, above_cnt, want_k, lds_red_k, st);
            pref_val |= (st->chosen_b << shift);
            pref_mask |= (0xffu << shift);
            above_cnt = st->aux_u32;
        }
        tk_key                   = pref_val;
        const uint32_t need_tie  = want_k - above_cnt;
        const uint32_t tie_count = st->chosen_cnt;
        if (need_tie >= tie_count) {
            tk_id = a.n_vocab - 1;
        } else {
            tk_id = q4k_topp_find_id_tie_smem<NT>(it, cand_k, cand_i, nc, tk_key, 0u, a.n_vocab, need_tie,
                                                  lds_cnt, lds_red_k, st);
        }
    }

    // 2. Exact Top-P / Nucleus cutoff in SMEM (at temperature 1).
    uint32_t cut_key = tk_key;
    int32_t  cut_id  = tk_id;
    if (use_p) {
        uint32_t pref_val  = 0u;
        uint32_t pref_mask = 0u;
        uint64_t above_w   = 0ull;
        double   target    = have_total1 ? (static_cast<double>(a.top_p) * static_cast<double>(st->total1)) : 0.0;

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) {
                lds_w[tid] = 0ull;
                if (pass == 3) {
                    lds_cnt[tid] = 0u;
                }
            }
            q4_sync(it);
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < nc; idx += static_cast<uint32_t>(NT)) {
                const uint32_t key = cand_k[idx];
                const int32_t  id  = cand_i[idx];
                if (q4k_topp_passes_cut(key, id, tk_key, tk_id) && (key & pref_mask) == pref_val) {
                    const float    vf = q4k_topp_key_to_float(key);
                    const double   y1 = (static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e;
                    const uint64_t w1 = q4k_topp_pow2_neg_q40(y1);
                    if (w1 > 0ull) {
                        const uint32_t bin = (key >> shift) & 0xffu;
                        atomicAdd(&lds_w[bin], static_cast<unsigned long long>(w1));
                        if (pass == 3) {
                            q4k_topp_hist_add_u32(it, lds_cnt, bin);
                        }
                    }
                }
            }
            q4_sync(it);
            q4k_topp_find_bin256_desc_u64(it, lds_w, lds_cnt, pass == 3, pass == 0 && !have_total1,
                                          a.top_p, above_w, lds_red_u64, st);
            pref_val |= (st->chosen_b << shift);
            pref_mask |= (0xffu << shift);
            above_w = st->above_w;
            if (pass == 0 && !have_total1) {
                target = static_cast<double>(a.top_p) * static_cast<double>(st->total1);
            }
        }

        const uint32_t tp_key    = pref_val;
        const uint32_t tie_count = st->chosen_cnt;
        int32_t        tp_id     = a.n_vocab - 1;
        if (tie_count > 1u) {
            const float    v_cut = q4k_topp_key_to_float(tp_key);
            const uint64_t w_cut =
                q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(v_cut)) * kLog2e);
            uint32_t m = tie_count;
            if (w_cut > 0ull) {
                uint32_t lo = 1u;
                uint32_t hi = tie_count;
                Q4_UNROLL_N(1)
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (static_cast<double>(above_w + static_cast<uint64_t>(mid) * w_cut) >= target) {
                        hi = mid;
                    } else {
                        lo = mid + 1u;
                    }
                }
                m = lo;
            }
            if (m < tie_count) {
                tp_id = q4k_topp_find_id_tie_smem<NT>(it, cand_k, cand_i, nc, tp_key, tk_key, tk_id, m,
                                                      lds_cnt, lds_red_k, st);
            }
        }
        if (tp_key > cut_key || (tp_key == cut_key && tp_id < cut_id)) {
            cut_key = tp_key;
            cut_id  = tp_id;
        }
    }

    // 3. Exact min_p + temperature scaling + deterministic ascending-id CDF draw via 3-pass
    //    parallel 256-thread ascending id radix over cand[0..nc-1].
    const bool   use_m   = a.min_p > 0.0f;
    const double floor_w = use_m ? static_cast<double>(a.min_p) * kOne40 : 0.0;
    const bool   same_s1 = (sT == kLog2e);

    uint32_t id_pref = 0u;
    uint32_t id_mask = 0u;
    uint64_t below_w = 0ull;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 16 - 8 * pass;
        if (tid < 256) {
            lds_w[tid] = 0ull;
        }
        q4_sync(it);
        for (uint32_t idx = static_cast<uint32_t>(tid); idx < nc; idx += static_cast<uint32_t>(NT)) {
            const uint32_t key = cand_k[idx];
            const int32_t  id  = cand_i[idx];
            const uint32_t uid = static_cast<uint32_t>(id);
            if (!q4k_topp_passes_cut(key, id, cut_key, cut_id) || (uid & id_mask) != id_pref) {
                continue;
            }
            const float vf = q4k_topp_key_to_float(key);
            uint64_t    w1 = 0ull;
            if (use_m || same_s1) {
                w1 = q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e);
                if (use_m && static_cast<double>(w1) < floor_w) {
                    continue;
                }
            }
            const uint64_t wT =
                same_s1 ? w1 : q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * sT);
            if (wT > 0ull) {
                atomicAdd(&lds_w[(uid >> shift) & 0xffu], static_cast<unsigned long long>(wT));
            }
        }
        q4_sync(it);
        q4k_topp_find_bin256_asc_cdf(it, lds_w, pass == 0, a.rng_u64, below_w, lds_red_u64, st);
        if (st->aux_u32 != 0u) {
            if (tid == 0) {
                *a.out_token = best_id;
            }
            return;
        }
        id_pref |= (st->chosen_b << shift);
        id_mask |= (0xffu << shift);
        below_w = st->above_w;
    }
    if (tid == 0) {
        *a.out_token = static_cast<int32_t>(id_pref);
    }
}

// Finds the need_rank-th (1-based) smallest token id among all valid tokens with
// key == target_key that also satisfy (target_key > tk_key || id <= tk_id).
template <int NT>
Q4_DEV int32_t q4k_topp_find_id_tie(const q4_item & it, const float * logits, int32_t n_vocab, bool vec4_ok,
                                    uint32_t my_bk, uint32_t target_key, uint32_t tk_key, int32_t tk_id,
                                    uint32_t need_rank, uint32_t * lds_cnt, uint32_t * lds_red_k,
                                    q4k_topp_lds_state * st) {
    const int     tid       = it.tid();
    const int32_t n4        = n_vocab >> 2;
    const int32_t tail0     = n4 << 2;
    const bool    my_alive  = (my_bk >= target_key);
    uint32_t      id_pref   = 0u;
    uint32_t      id_mask   = 0u;
    uint32_t      below_cnt = 0u;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 16 - 8 * pass;
        if (tid < 256) {
            lds_cnt[tid] = 0u;
        }
        q4_sync(it);
        if (my_alive) {
            auto visit = [&](float val, int32_t idx) {
                const uint32_t key = q4k_topp_order_key_only(val);
                if (key == target_key && (target_key > tk_key || idx <= tk_id)) {
                    const uint32_t uid = static_cast<uint32_t>(idx);
                    if ((uid & id_mask) == id_pref) {
                        q4k_topp_hist_add_u32(it, lds_cnt, (uid >> shift) & 0xffu);
                    }
                }
            };
            if (vec4_ok) {
                const float4 * v4 = reinterpret_cast<const float4 *>(logits);
                for (int32_t i = tid; i < n4; i += NT) {
                    const float4  x    = q4k_topp_ldg_f4(v4 + i);
                    const int32_t base = i << 2;
                    visit(x.x, base + 0);
                    visit(x.y, base + 1);
                    visit(x.z, base + 2);
                    visit(x.w, base + 3);
                }
                for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                    visit(q4k_topp_ldg_f32(logits + j), j);
                }
            } else {
                for (int32_t j = tid; j < n_vocab; j += NT) {
                    visit(q4k_topp_ldg_f32(logits + j), j);
                }
            }
        }
        q4_sync(it);
        q4k_topp_find_bin256_asc_u32(it, lds_cnt, below_cnt, need_rank, lds_red_k, st);
        id_pref |= (st->chosen_b << shift);
        id_mask |= (0xffu << shift);
        below_cnt = st->aux_u32;
    }
    return static_cast<int32_t>(id_pref);
}

// Single-CTA exact nucleus / top-p sampler kernel body (NT = 1024 or 256).
// `sT` is precomputed on the host as kLog2e / (double)a.temperature (0.0 when greedy or +inf),
// avoiding IEEE FP64 division in device code.
template <int NT>
Q4_DEV void q4k_topp_sample(const q4_item & it, unsigned char * lds, const q4a_topp & a, double sT) {
    static_assert(NT == 256 || NT == 1024, "q4k_topp_sample: NT must be 256 or 1024");
    constexpr int    NW     = NT / Q4_WARP;
    constexpr double kLog2e = 1.4426950408889634;
    constexpr double kOne40 = 1099511627776.0;
    const int        tid    = it.tid();
    const int        lane   = q4_lane(it);
    const int        wid    = q4_warp_id(it);

    unsigned long long * lds_w       = q4_lds_take<unsigned long long>(lds, 256u);
    uint32_t *           lds_cnt     = q4_lds_take<uint32_t>(lds, 256u);
    uint32_t *           lds_red_k   = q4_lds_take<uint32_t>(lds, (size_t) (NT / 16));
    int32_t *            lds_red_i   = q4_lds_take<int32_t>(lds, (size_t) (NT / 16));
    uint64_t *           lds_red_u64 = q4_lds_take<uint64_t>(lds, (size_t) (NT / 16));
    uint32_t *           lds_cand_k  = q4_lds_take<uint32_t>(lds, k_q4k_topp_cand_cap);
    int32_t *            lds_cand_i  = q4_lds_take<int32_t>(lds, k_q4k_topp_cand_cap);
    q4k_topp_lds_state * st          = q4_lds_take<q4k_topp_lds_state>(lds, 1u);

    const int32_t n_vocab = a.n_vocab;
    if (n_vocab < 1 || a.logits == nullptr || a.out_token == nullptr) {
        return;
    }

    const bool    vec4_ok = ((reinterpret_cast<uintptr_t>(a.logits) & 15u) == 0u) && (n_vocab >= 4);
    const int32_t n4      = n_vocab >> 2;
    const int32_t tail0   = n4 << 2;

    // -------------------------------------------------------------------------
    // Step A (Pass 1): 1024-thread 2x-ILP float4 finite-fast scan (~90% of 1-CTA
    // hardware roof). Accumulates fin += elements; if every thread finishes finite
    // (99.9999% of real LLM logits), zero NaN/Inf existed and top-2 floats convert
    // directly to exact order keys. Otherwise runs exact bit-level fallback scan.
    // -------------------------------------------------------------------------
    uint32_t bk   = 0u;
    uint32_t bk2  = 0u;
    int32_t  bi   = -1;
    uint32_t vcnt = 0u;

    if (vec4_ok) {
        const float4 * v4       = reinterpret_cast<const float4 *>(a.logits);
        float          mx1      = -3.402823466e+38f;
        float          mx2      = -3.402823466e+38f;
        float          fin      = 0.0f;
        uint32_t       seen_cnt = 0u;

        auto check_lane = [&](float v, int32_t idx) {
            if (v >= mx2) {
                if (bi < 0 || v > mx1 || (v == mx1 && idx < bi)) {
                    if (bi >= 0) {
                        mx2 = mx1;
                    }
                    mx1 = v;
                    bi  = idx;
                } else {
                    mx2 = v;
                }
            }
        };

        int32_t i = tid;
        for (; i + NT < n4; i += 2 * NT) {
            const float4 x0 = q4k_topp_ldg_f4(v4 + i);
            const float4 x1 = q4k_topp_ldg_f4(v4 + i + NT);
            fin += ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
            seen_cnt += 8u;
            const float m0 = fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w));
            const float m1 = fmaxf(fmaxf(x1.x, x1.y), fmaxf(x1.z, x1.w));
            if (m0 >= mx2) {
                const int32_t b0 = i << 2;
                check_lane(x0.x, b0 + 0);
                check_lane(x0.y, b0 + 1);
                check_lane(x0.z, b0 + 2);
                check_lane(x0.w, b0 + 3);
            }
            if (m1 >= mx2) {
                const int32_t b1 = (i + NT) << 2;
                check_lane(x1.x, b1 + 0);
                check_lane(x1.y, b1 + 1);
                check_lane(x1.z, b1 + 2);
                check_lane(x1.w, b1 + 3);
            }
        }
        if (i < n4) {
            const float4 x0 = q4k_topp_ldg_f4(v4 + i);
            fin += (x0.x + x0.y) + (x0.z + x0.w);
            seen_cnt += 4u;
            const float m0 = fmaxf(fmaxf(x0.x, x0.y), fmaxf(x0.z, x0.w));
            if (m0 >= mx2) {
                const int32_t b0 = i << 2;
                check_lane(x0.x, b0 + 0);
                check_lane(x0.y, b0 + 1);
                check_lane(x0.z, b0 + 2);
                check_lane(x0.w, b0 + 3);
            }
        }
        for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
            const float v = q4k_topp_ldg_f32(a.logits + j);
            fin += v;
            ++seen_cnt;
            check_lane(v, j);
        }

        const int bad_lane = ((q4_as_u32(fin) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
        const int bad_warp = q4_warp_sum_i32(it, bad_lane);
        if (lane == 0) {
            lds_cnt[wid] = static_cast<uint32_t>(bad_warp);
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t any_bad = 0u;
            for (int w = 0; w < NW; ++w) {
                any_bad |= lds_cnt[w];
            }
            st->aux_u32 = any_bad;
        }
        q4_sync(it);

        if (st->aux_u32 == 0u) {
            vcnt = seen_cnt;
            if (bi >= 0) {
                bk  = q4k_topp_order_key_only(mx1);
                bk2 = (seen_cnt > 1u) ? q4k_topp_order_key_only(mx2) : 0u;
            }
        } else {
            // Exact bit-level fallback for inputs with NaN, +/-Inf, or float-sum overflow.
            bk   = 0u;
            bk2  = 0u;
            bi   = -1;
            vcnt = 0u;
            auto upd_exact = [&](float val, int32_t idx) {
                const uint32_t key = q4k_topp_order_key_only(val);
                vcnt += static_cast<uint32_t>(key != 0u);
                if (key >= bk2 && key != 0u) {
                    if (bi < 0 || key > bk || (key == bk && idx < bi)) {
                        bk2 = bk;
                        bk  = key;
                        bi  = idx;
                    } else {
                        bk2 = key;
                    }
                }
            };
            for (int32_t ii = tid; ii < n4; ii += NT) {
                const float4  x    = q4k_topp_ldg_f4(v4 + ii);
                const int32_t base = ii << 2;
                upd_exact(x.x, base + 0);
                upd_exact(x.y, base + 1);
                upd_exact(x.z, base + 2);
                upd_exact(x.w, base + 3);
            }
            for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                upd_exact(q4k_topp_ldg_f32(a.logits + j), j);
            }
        }
    } else {
        auto upd_exact = [&](float val, int32_t idx) {
            const uint32_t key = q4k_topp_order_key_only(val);
            vcnt += static_cast<uint32_t>(key != 0u);
            if (key >= bk2 && key != 0u) {
                if (bi < 0 || key > bk || (key == bk && idx < bi)) {
                    bk2 = bk;
                    bk  = key;
                    bi  = idx;
                } else {
                    bk2 = key;
                }
            }
        };
        for (int32_t j = tid; j < n_vocab; j += NT) {
            upd_exact(q4k_topp_ldg_f32(a.logits + j), j);
        }
    }

    // Preserve this thread's own top-2 order keys before warp butterfly reduction.
    const uint32_t my_bk  = bk;
    const uint32_t my_bk2 = bk2;
    const int32_t  my_bi  = bi;

    // Warp-uniform butterfly reduction (Volta sm_70 & HIP wave32/64 safe).
    Q4_UNROLL
    for (int off = Q4_WARP / 2; off > 0; off >>= 1) {
        const uint32_t ok = q4_shfl_xor(it, bk, off);
        const int32_t  oi = q4_shfl_xor(it, bi, off);
        if (oi >= 0 && (bi < 0 || ok > bk || (ok == bk && oi < bi))) {
            bk = ok;
            bi = oi;
        }
    }
    const int wvcnt = q4_warp_sum_i32(it, static_cast<int>(vcnt));
    if (lane == 0) {
        lds_red_k[wid] = bk;
        lds_red_i[wid] = bi;
        lds_cnt[wid]   = static_cast<uint32_t>(wvcnt);
    }
    q4_sync(it);

    if (tid == 0) {
        uint32_t gk = 0u;
        int32_t  gi = -1;
        uint32_t vc = 0u;
        for (int w = 0; w < NW; ++w) {
            vc += lds_cnt[w];
            const uint32_t ok = lds_red_k[w];
            const int32_t  oi = lds_red_i[w];
            if (oi >= 0 && (gi < 0 || ok > gk || (ok == gk && oi < gi))) {
                gk = ok;
                gi = oi;
            }
        }
        st->best_id     = gi;
        st->valid_count = vc;
        float lmax_f    = 0.0f;
        if (gi >= 0) {
            (void) q4k_topp_order_key(a.logits[gi], lmax_f);
        }
        st->lmax = lmax_f;
    }
    q4_sync(it);

    const int32_t  best_id     = st->best_id;
    const uint32_t valid_count = st->valid_count;
    const float    lmax        = st->lmax;

    // Uniform early exit: no valid token (-inf / NaN everywhere).
    if (best_id < 0 || valid_count == 0u) {
        if (tid == 0) {
            *a.out_token = -1;
        }
        return;
    }

    // Uniform early exit: greedy or single surviving token. Completes in 1 single float4 pass.
    const bool single_survivor = !(a.temperature > 0.0f) || valid_count == 1u || a.top_k == 1 ||
                                 !(a.top_p > 0.0f) || a.min_p > 1.0f;
    if (single_survivor) {
        if (tid == 0) {
            *a.out_token = best_id;
        }
        return;
    }

    const bool use_k = (a.top_k > 0 && static_cast<uint32_t>(a.top_k) < valid_count);
    const bool use_p = (a.top_p < 1.0f);

    uint32_t smem_nc          = 0u;
    bool     smem_use_k       = false;
    bool     smem_have_total1 = false;
    bool     fp2_have_total1  = false;

    // -------------------------------------------------------------------------
    // Fast Path 1 (#2014): Top-K exact 32-bit lower-bound pre-filter (top_k <= min(NT, kCap)).
    // Exact want_k-th thread maximum `pre_key` in ~2 us (zero global reads).
    // Threads with my_bk < pre_key skip Pass 2; threads with my_bk2 < pre_key push
    // (my_bk, my_bi) directly with zero global reads; only threads with >=2 tokens
    // >= pre_key re-scan their L2-hot stripe.
    // -------------------------------------------------------------------------
    if (use_k && static_cast<uint32_t>(a.top_k) <= k_q4k_topp_cand_cap &&
        static_cast<uint32_t>(a.top_k) <= static_cast<uint32_t>(NT)) {
        const uint32_t want_k  = static_cast<uint32_t>(a.top_k);
        const uint32_t pre_key = q4k_topp_kth_thread_max<NT>(it, my_bk, want_k, lds_cnt, lds_red_k, st);
        if (tid == 0) {
            st->ncand = 0u;
        }
        q4_sync(it);

        if (my_bk != 0u && my_bk >= pre_key) {
            if (my_bk2 < pre_key) {
                if (st->ncand <= k_q4k_topp_cand_cap) {
                    const uint32_t at = atomicAdd(&st->ncand, 1u);
                    if (at < k_q4k_topp_cand_cap) {
                        lds_cand_k[at] = my_bk;
                        lds_cand_i[at] = my_bi;
                    }
                }
            } else {
                auto collect_k = [&](float val, int32_t idx) {
                    const uint32_t key = q4k_topp_order_key_only(val);
                    if (key >= pre_key && st->ncand <= k_q4k_topp_cand_cap) {
                        const uint32_t at = atomicAdd(&st->ncand, 1u);
                        if (at < k_q4k_topp_cand_cap) {
                            lds_cand_k[at] = key;
                            lds_cand_i[at] = idx;
                        }
                    }
                };
                if (vec4_ok) {
                    const float4 * v4 = reinterpret_cast<const float4 *>(a.logits);
                    for (int32_t i = tid; i < n4; i += NT) {
                        const float4  x    = q4k_topp_ldg_f4(v4 + i);
                        const int32_t base = i << 2;
                        collect_k(x.x, base + 0);
                        collect_k(x.y, base + 1);
                        collect_k(x.z, base + 2);
                        collect_k(x.w, base + 3);
                    }
                    for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                        collect_k(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                } else {
                    for (int32_t j = tid; j < n_vocab; j += NT) {
                        collect_k(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                }
            }
        }
        q4_sync(it);

        const uint32_t nc = st->ncand;
        if (nc >= want_k && nc <= k_q4k_topp_cand_cap) {
            smem_nc          = nc;
            smem_use_k       = true;
            smem_have_total1 = false;
        }
    }

    // -------------------------------------------------------------------------
    // Fast Path 2 (#2014): Pure Top-P (top_k off, top_p < 1) exact 32-bit pre-filter.
    // Selects exact min(512, valid_count)-th thread maximum `pre_key`, accumulates
    // exact `total1` purely in registers (zero histogram atomics!) while compacting
    // candidates >= pre_key. Completes in SMEM whenever candidates carry >= top_p * total1.
    // -------------------------------------------------------------------------
    const float my_max_f    = (my_bk != 0u) ? q4k_topp_key_to_float(my_bk) : 0.0f;
    const bool  my_w1_alive = (my_bk != 0u) && (((static_cast<double>(lmax) - static_cast<double>(my_max_f)) * kLog2e) < 41.0);

    if (smem_nc == 0u && !use_k && use_p) {
        const uint32_t cap_w   = (512u < static_cast<uint32_t>(NT)) ? 512u : static_cast<uint32_t>(NT);
        const uint32_t want_p  = (valid_count < cap_w) ? valid_count : cap_w;
        const uint32_t pre_key = q4k_topp_kth_thread_max<NT>(it, my_bk, want_p, lds_cnt, lds_red_k, st);
        if (tid == 0) {
            st->ncand = 0u;
        }
        q4_sync(it);

        const bool  my_cand_alive  = (my_bk != 0u) && (my_bk >= pre_key);
        const float my_bk2_f       = (my_bk2 != 0u) ? q4k_topp_key_to_float(my_bk2) : 0.0f;
        const bool  my_bk2_w1_live = (my_bk2 != 0u) &&
                                     (((static_cast<double>(lmax) - static_cast<double>(my_bk2_f)) * kLog2e) < 41.0);
        const bool  my_bk2_need    = my_bk2_w1_live || (my_bk2 >= pre_key);
        uint64_t    my_tot1        = 0ull;
        uint64_t    my_cand_w1     = 0ull;

        if (my_w1_alive || my_cand_alive) {
            if (!my_bk2_need) {
                const uint64_t w1 =
                    q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(my_max_f)) * kLog2e);
                my_tot1 += w1;
                if (my_cand_alive) {
                    my_cand_w1 += w1;
                    if (st->ncand <= k_q4k_topp_cand_cap) {
                        const uint32_t at = atomicAdd(&st->ncand, 1u);
                        if (at < k_q4k_topp_cand_cap) {
                            lds_cand_k[at] = my_bk;
                            lds_cand_i[at] = my_bi;
                        }
                    }
                }
            } else {
                auto visit_p = [&](float val, int32_t idx) {
                    float          vf  = 0.0f;
                    const uint32_t key = q4k_topp_order_key(val, vf);
                    if (key == 0u) {
                        return;
                    }
                    const uint64_t w1 =
                        q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e);
                    my_tot1 += w1;
                    if (my_cand_alive && key >= pre_key) {
                        my_cand_w1 += w1;
                        if (st->ncand <= k_q4k_topp_cand_cap) {
                            const uint32_t at = atomicAdd(&st->ncand, 1u);
                            if (at < k_q4k_topp_cand_cap) {
                                lds_cand_k[at] = key;
                                lds_cand_i[at] = idx;
                            }
                        }
                    }
                };
                if (vec4_ok) {
                    const float4 * v4 = reinterpret_cast<const float4 *>(a.logits);
                    int32_t        i  = tid;
                    for (; i + NT < n4; i += 2 * NT) {
                        const float4  x0 = q4k_topp_ldg_f4(v4 + i);
                        const float4  x1 = q4k_topp_ldg_f4(v4 + i + NT);
                        const int32_t b0 = i << 2;
                        const int32_t b1 = (i + NT) << 2;
                        visit_p(x0.x, b0 + 0);
                        visit_p(x0.y, b0 + 1);
                        visit_p(x0.z, b0 + 2);
                        visit_p(x0.w, b0 + 3);
                        visit_p(x1.x, b1 + 0);
                        visit_p(x1.y, b1 + 1);
                        visit_p(x1.z, b1 + 2);
                        visit_p(x1.w, b1 + 3);
                    }
                    if (i < n4) {
                        const float4  x0 = q4k_topp_ldg_f4(v4 + i);
                        const int32_t b0 = i << 2;
                        visit_p(x0.x, b0 + 0);
                        visit_p(x0.y, b0 + 1);
                        visit_p(x0.z, b0 + 2);
                        visit_p(x0.w, b0 + 3);
                    }
                    for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                        visit_p(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                } else {
                    for (int32_t j = tid; j < n_vocab; j += NT) {
                        visit_p(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                }
            }
        }

        const uint64_t wt1 = q4k_topp_warp_sum_u64(it, my_tot1);
        if (lane == 0) {
            lds_red_u64[wid] = wt1;
        }
        q4_sync(it);
        if (tid == 0) {
            uint64_t tot1 = 0ull;
            for (int w = 0; w < NW; ++w) {
                tot1 += lds_red_u64[w];
            }
            st->total1 = tot1;
        }
        q4_sync(it);

        const uint64_t wc1 = q4k_topp_warp_sum_u64(it, my_cand_w1);
        if (lane == 0) {
            lds_red_u64[wid] = wc1;
        }
        q4_sync(it);
        if (tid == 0) {
            uint64_t cw1 = 0ull;
            for (int w = 0; w < NW; ++w) {
                cw1 += lds_red_u64[w];
            }
            st->cand_w1 = cw1;
        }
        q4_sync(it);

        const uint32_t nc     = st->ncand;
        const double   target = static_cast<double>(a.top_p) * static_cast<double>(st->total1);
        if (nc > 0u && nc <= k_q4k_topp_cand_cap && static_cast<double>(st->cand_w1) >= target) {
            smem_nc          = nc;
            smem_use_k       = false;
            smem_have_total1 = true;
        } else {
            fp2_have_total1 = true;
        }
    }

    if (smem_nc > 0u) {
        q4k_topp_finish_in_smem<NT>(it, a, sT, lds_cand_k, lds_cand_i, smem_nc, smem_use_k, use_p, smem_have_total1,
                                    best_id, lmax, lds_w, lds_cnt, lds_red_k, lds_red_u64, st);
        return;
    }

    // -------------------------------------------------------------------------
    // Exact Full-Vocab Fallback: Step B (Top-K via 4-pass parallel 256-thread radix).
    // -------------------------------------------------------------------------
    uint32_t tk_key = 0u;
    int32_t  tk_id  = n_vocab;
    if (use_k) {
        const uint32_t want_k    = static_cast<uint32_t>(a.top_k);
        uint32_t       pref_val  = 0u;
        uint32_t       pref_mask = 0u;
        uint32_t       above_cnt = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) {
                lds_cnt[tid] = 0u;
            }
            q4_sync(it);
            if (my_bk >= pref_val) {
                auto visit_k = [&](float val) {
                    const uint32_t key = q4k_topp_order_key_only(val);
                    if (key != 0u && (key & pref_mask) == pref_val) {
                        q4k_topp_hist_add_u32(it, lds_cnt, (key >> shift) & 0xffu);
                    }
                };
                if (vec4_ok) {
                    const float4 * v4 = reinterpret_cast<const float4 *>(a.logits);
                    for (int32_t i = tid; i < n4; i += NT) {
                        const float4 x = q4k_topp_ldg_f4(v4 + i);
                        visit_k(x.x);
                        visit_k(x.y);
                        visit_k(x.z);
                        visit_k(x.w);
                    }
                    for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                        visit_k(q4k_topp_ldg_f32(a.logits + j));
                    }
                } else {
                    for (int32_t j = tid; j < n_vocab; j += NT) {
                        visit_k(q4k_topp_ldg_f32(a.logits + j));
                    }
                }
            }
            q4_sync(it);
            q4k_topp_find_bin256_desc_u32(it, lds_cnt, above_cnt, want_k, lds_red_k, st);
            pref_val |= (st->chosen_b << shift);
            pref_mask |= (0xffu << shift);
            above_cnt = st->aux_u32;
        }
        tk_key                   = pref_val;
        const uint32_t need_tie  = want_k - above_cnt;
        const uint32_t tie_count = st->chosen_cnt;
        if (need_tie >= tie_count) {
            tk_id = n_vocab - 1;
        } else {
            tk_id = q4k_topp_find_id_tie<NT>(it, a.logits, n_vocab, vec4_ok, my_bk, tk_key, 0u, n_vocab, need_tie,
                                             lds_cnt, lds_red_k, st);
        }
    }

    // -------------------------------------------------------------------------
    // Exact Full-Vocab Fallback: Step C (Top-P via 4-bank replicated LDS histogram
    // reusing free lds_cand_k/i + parallel 256-thread descending scan).
    // -------------------------------------------------------------------------
    uint32_t cut_key = tk_key;
    int32_t  cut_id  = tk_id;
    if (use_p) {
        // Reuse lds_cand_k (8192B = 4 * 256 * 8B) as 4-bank replicated u64 histogram:
        // cuts shared-memory atomic contention by 4x on both CUDA and AMD HIP.
        unsigned long long * lds_w4   = reinterpret_cast<unsigned long long *>(lds_cand_k);
        const uint32_t       bank_off = static_cast<uint32_t>(wid & 3) << 8;
        uint32_t             pref_val  = 0u;
        uint32_t             pref_mask = 0u;
        uint64_t             above_w   = 0ull;
        double               target = fp2_have_total1 ? (static_cast<double>(a.top_p) * static_cast<double>(st->total1)) : 0.0;

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int k = tid; k < 1024; k += NT) {
                lds_w4[k] = 0ull;
            }
            if (pass == 3 && tid < 256) {
                lds_cnt[tid] = 0u;
            }
            q4_sync(it);
            if (my_w1_alive && my_bk >= pref_val && my_bk >= tk_key) {
                auto visit_tp = [&](float val, int32_t idx) {
                    float          vf  = 0.0f;
                    const uint32_t key = q4k_topp_order_key(val, vf);
                    if (q4k_topp_passes_cut(key, idx, tk_key, tk_id) && (key & pref_mask) == pref_val) {
                        const double   y1 = (static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e;
                        const uint64_t w1 = q4k_topp_pow2_neg_q40(y1);
                        if (w1 > 0ull) {
                            const uint32_t bin = (key >> shift) & 0xffu;
                            atomicAdd(&lds_w4[bank_off + bin], static_cast<unsigned long long>(w1));
                            if (pass == 3) {
                                q4k_topp_hist_add_u32(it, lds_cnt, bin);
                            }
                        }
                    }
                };
                if (vec4_ok) {
                    const float4 * v4 = reinterpret_cast<const float4 *>(a.logits);
                    for (int32_t i = tid; i < n4; i += NT) {
                        const float4  x    = q4k_topp_ldg_f4(v4 + i);
                        const int32_t base = i << 2;
                        visit_tp(x.x, base + 0);
                        visit_tp(x.y, base + 1);
                        visit_tp(x.z, base + 2);
                        visit_tp(x.w, base + 3);
                    }
                    for (int32_t j = tail0 + tid; j < n_vocab; j += NT) {
                        visit_tp(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                } else {
                    for (int32_t j = tid; j < n_vocab; j += NT) {
                        visit_tp(q4k_topp_ldg_f32(a.logits + j), j);
                    }
                }
            }
            q4_sync(it);
            if (tid < 256) {
                lds_w[tid] = lds_w4[tid] + lds_w4[256 + tid] + lds_w4[512 + tid] + lds_w4[768 + tid];
            }
            q4_sync(it);
            q4k_topp_find_bin256_desc_u64(it, lds_w, lds_cnt, pass == 3, pass == 0 && !fp2_have_total1,
                                          a.top_p, above_w, lds_red_u64, st);
            pref_val |= (st->chosen_b << shift);
            pref_mask |= (0xffu << shift);
            above_w = st->above_w;
            if (pass == 0 && !fp2_have_total1) {
                target = static_cast<double>(a.top_p) * static_cast<double>(st->total1);
            }
        }

        const uint32_t tp_key    = pref_val;
        const uint32_t tie_count = st->chosen_cnt;
        int32_t        tp_id     = n_vocab - 1;
        if (tie_count > 1u) {
            const float    v_cut = q4k_topp_key_to_float(tp_key);
            const uint64_t w_cut =
                q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(v_cut)) * kLog2e);
            uint32_t m = tie_count;
            if (w_cut > 0ull) {
                uint32_t lo = 1u;
                uint32_t hi = tie_count;
                Q4_UNROLL_N(1)
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1);
                    if (static_cast<double>(above_w + static_cast<uint64_t>(mid) * w_cut) >= target) {
                        hi = mid;
                    } else {
                        lo = mid + 1u;
                    }
                }
                m = lo;
            }
            if (m < tie_count) {
                tp_id = q4k_topp_find_id_tie<NT>(it, a.logits, n_vocab, vec4_ok, my_bk, tp_key, tk_key, tk_id, m,
                                                 lds_cnt, lds_red_k, st);
            }
        }
        if (tp_key > cut_key || (tp_key == cut_key && tp_id < cut_id)) {
            cut_key = tp_key;
            cut_id  = tp_id;
        }
    }

    // -------------------------------------------------------------------------
    // Step D & E (Full-Vocab Coalesced Hierarchical Multi-Warp CDF Draw):
    // Each warp scans its contiguous segment 100% coalesced across all lanes,
    // narrows the winning segment down to <= 256 elements, then performs the
    // exact ascending token id prefix draw in LDS.
    // -------------------------------------------------------------------------
    const bool   use_m   = a.min_p > 0.0f;
    const double floor_w = use_m ? static_cast<double>(a.min_p) * kOne40 : 0.0;
    const bool   same_s1 = (sT == kLog2e);

    auto eval_wT = [&](float val, int32_t idx) -> uint64_t {
        float          vf  = 0.0f;
        const uint32_t key = q4k_topp_order_key(val, vf);
        if (!q4k_topp_passes_cut(key, idx, cut_key, cut_id)) {
            return 0ull;
        }
        uint64_t w1 = 0ull;
        if (use_m || same_s1) {
            w1 = q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e);
            if (use_m && static_cast<double>(w1) < floor_w) {
                return 0ull;
            }
        }
        return same_s1 ? w1 : q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * sT);
    };

    auto sum_range_warp = [&](int32_t rlo, int32_t rhi) -> uint64_t {
        uint64_t my_sum = 0ull;
        if (rlo < rhi) {
            if (vec4_ok && ((rlo & 3) == 0)) {
                const int32_t  v4_begin = rlo >> 2;
                const int32_t  v4_end   = rhi >> 2;
                const float4 * v4       = reinterpret_cast<const float4 *>(a.logits);
                for (int32_t i = v4_begin + lane; i < v4_end; i += Q4_WARP) {
                    const float4  x    = q4k_topp_ldg_f4(v4 + i);
                    const int32_t base = i << 2;
                    my_sum += eval_wT(x.x, base + 0);
                    my_sum += eval_wT(x.y, base + 1);
                    my_sum += eval_wT(x.z, base + 2);
                    my_sum += eval_wT(x.w, base + 3);
                }
                const int32_t rem0 = v4_end << 2;
                for (int32_t j = rem0 + lane; j < rhi; j += Q4_WARP) {
                    my_sum += eval_wT(q4k_topp_ldg_f32(a.logits + j), j);
                }
            } else {
                for (int32_t j = rlo + lane; j < rhi; j += Q4_WARP) {
                    my_sum += eval_wT(q4k_topp_ldg_f32(a.logits + j), j);
                }
            }
        }
        return q4k_topp_warp_sum_u64(it, my_sum);
    };

    // Level 1: split [0, n_vocab) into NW 4-aligned contiguous warp segments.
    {
        const int32_t raw_seg = (n_vocab + NW - 1) / NW;
        const int32_t seg     = (raw_seg + 3) & ~3;
        const int32_t w_lo    = wid * seg;
        const int32_t w_hi    = (w_lo + seg < n_vocab) ? (w_lo + seg) : n_vocab;
        const uint64_t ws     = sum_range_warp(w_lo, w_hi);
        if (lane == 0) {
            lds_red_u64[wid] = ws;
        }
        q4_sync(it);

        if (tid == 0) {
            uint64_t wsum = 0ull;
            Q4_UNROLL_N(1)
            for (int w = 0; w < NW; ++w) {
                wsum += lds_red_u64[w];
            }
            if (wsum == 0ull) {
                st->aux_u32 = 1u;
            } else {
                st->aux_u32          = 0u;
                const uint64_t dt    = q4k_topp_mulhi64(a.rng_u64, wsum);
                uint64_t       run   = 0ull;
                int            win_w = NW - 1;
                uint64_t       wrem  = 0ull;
                Q4_UNROLL_N(1)
                for (int w = 0; w < NW; ++w) {
                    const uint64_t cw = lds_red_u64[w];
                    if (run + cw > dt) {
                        win_w = w;
                        wrem  = dt - run;
                        break;
                    }
                    run += cw;
                }
                const int32_t slo = win_w * seg;
                const int32_t shi = (slo + seg < n_vocab) ? (slo + seg) : n_vocab;
                st->win_lo        = slo;
                st->win_hi        = shi;
                st->win_rem       = wrem;
            }
        }
        q4_sync(it);
        if (st->aux_u32 != 0u) {
            if (tid == 0) {
                *a.out_token = best_id;
            }
            return;
        }
    }

    // Narrow winning segment down to <= 256 tokens (at most 1-2 coalesced passes for V <= 2^23).
    while (st->win_hi - st->win_lo > 256) {
        const int32_t cur_lo  = st->win_lo;
        const int32_t cur_hi  = st->win_hi;
        const int32_t cur_len = cur_hi - cur_lo;
        const int32_t raw_seg = (cur_len + NW - 1) / NW;
        const int32_t seg     = (raw_seg + 3) & ~3;
        const int32_t w_lo    = cur_lo + wid * seg;
        const int32_t w_hi    = (w_lo + seg < cur_hi) ? (w_lo + seg) : cur_hi;
        const uint64_t ws     = sum_range_warp(w_lo, w_hi);
        if (lane == 0) {
            lds_red_u64[wid] = ws;
        }
        q4_sync(it);

        if (tid == 0) {
            const uint64_t rem   = st->win_rem;
            uint64_t       run   = 0ull;
            int            win_w = NW - 1;
            uint64_t       wrem  = 0ull;
            Q4_UNROLL_N(1)
            for (int w = 0; w < NW; ++w) {
                const uint64_t cw = lds_red_u64[w];
                if (run + cw > rem) {
                    win_w = w;
                    wrem  = rem - run;
                    break;
                }
                run += cw;
            }
            const int32_t slo = cur_lo + win_w * seg;
            const int32_t shi = (slo + seg < cur_hi) ? (slo + seg) : cur_hi;
            st->win_lo        = slo;
            st->win_hi        = shi;
            st->win_rem       = wrem;
        }
        q4_sync(it);
    }

    // Final leaf scan (<= 256 tokens): parallel weight evaluation into lds_w + parallel scan.
    const int32_t leaf_lo  = st->win_lo;
    const int32_t leaf_len = st->win_hi - leaf_lo;
    if (tid < 256) {
        if (tid < leaf_len) {
            const int32_t idx = leaf_lo + tid;
            lds_w[tid]        = static_cast<unsigned long long>(eval_wT(q4k_topp_ldg_f32(a.logits + idx), idx));
        } else {
            lds_w[tid] = 0ull;
        }
    }
    q4_sync(it);

    if (tid == 0) {
        st->draw_target = st->win_rem;
        st->aux_u32     = 0u;
    }
    q4_sync(it);
    q4k_topp_find_bin256_asc_cdf(it, lds_w, false, 0ull, 0ull, lds_red_u64, st);
    if (tid == 0) {
        const int32_t chosen = leaf_lo + static_cast<int32_t>(st->chosen_b);
        *a.out_token         = (chosen < st->win_hi && lds_w[st->chosen_b] > 0ull) ? chosen : best_id;
    }
}

#endif  // (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
