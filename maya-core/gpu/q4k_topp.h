// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_topp.h - Clean-room, 0-spill CUDA/HIP device kernel body for exact GPU
// nucleus / top-p sampling directly on device logits [n_vocab] (F31).
//
// Matches maya-core/q4_sampler.cpp bit-for-bit across greedy, top_k, top_p,
// min_p, temperature (including +inf uniform), exact ties, +inf / -inf / NaN,
// and deterministic single-pass CDF draw in ascending token id order.
//
// Design properties:
//   - ZERO std::memcpy in device code (uses q4_as_u32 / q4_as_f32 bit casts).
//   - Warp-uniform q4_shfl_xor / q4_sync reductions (Volta sm_70 safe, synccheck clean).
//   - 4-pass 8-bit LDS radix selection (256 buckets = 3 KiB LDS) for exact top_k
//     and exact top_p nucleus thresholding + 3-pass ascending id radix tie-breaker.
//   - Constant-memory 64-entry Q31 table (no indexed local arrays -> 0B stack / 0B spills
//     on sm_75, sm_86, and sm_120).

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

struct q4k_topp_lds_state {
    uint64_t total1;
    uint64_t above_w;
    uint64_t win_rem;
    uint32_t best_key;
    int32_t  best_id;
    uint32_t valid_count;
    uint32_t chosen_b;
    uint32_t chosen_cnt;
    uint32_t aux_u32;
    int32_t  win_tid;
    float    lmax;
};

constexpr size_t q4k_topp_lds_bytes(int nt) {
    const size_t w_bytes   = (256u * sizeof(unsigned long long) + 15u) & ~size_t(15u);
    const size_t cnt_bytes = (256u * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t rk_bytes  = ((size_t) (nt / 16) * sizeof(uint32_t) + 15u) & ~size_t(15u);
    const size_t ri_bytes  = ((size_t) (nt / 16) * sizeof(int32_t) + 15u) & ~size_t(15u);
    const size_t st_bytes  = (sizeof(q4k_topp_lds_state) + 15u) & ~size_t(15u);
    return w_bytes + cnt_bytes + rk_bytes + ri_bytes + st_bytes;
}

// Clamps +inf to FLT_MAX and returns 0u for NaN or -inf.
// Otherwise returns a strictly monotone unsigned order key in [0x00800000u, 0xff7fffffu]
// with -0.0f and +0.0f mapped to the same key 0x80000000u (matching q4_sampler.cpp).
Q4_DEV uint32_t q4k_topp_order_key(float v, float & vf_out) {
    uint32_t       u   = q4_as_u32(v);
    const uint32_t mag = u & 0x7fffffffu;
    // NaN (mag > 0x7f800000u) or -inf (u == 0xff800000u): excluded
    if (mag > 0x7f800000u || u == 0xff800000u) {
        vf_out = 0.0f;
        return 0u;
    }
    // +inf -> FLT_MAX (0x7f7fffffu)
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
Q4_DEV uint64_t q4k_topp_pow2_neg_q40(double y) {
    if (!(y < 41.0)) {
        return 0ull;
    }
    if (!(y > 0.0)) {
        return uint64_t(1) << 40;
    }
    const uint64_t q   = static_cast<uint64_t>(static_cast<int64_t>(y * 4294967296.0));
    const uint32_t n   = static_cast<uint32_t>(q >> 32);
    const uint32_t f   = static_cast<uint32_t>(q & 0xffffffffu);
    const uint64_t r   = static_cast<uint64_t>(f & 0x3ffffffu);
    const uint64_t t   = (r * 2977044472ull) >> 32;
    const uint64_t t2  = (t * t) >> 32;
    const uint32_t t3  = static_cast<uint32_t>((t2 * t) >> 32);
    const uint64_t e   = (uint64_t(1) << 32) - t + (t2 >> 1) - static_cast<uint64_t>(t3 / 6u);
    const uint64_t tab = static_cast<uint64_t>(k_q4k_topp_pow2_q31[f >> 26]);
    const uint64_t m   = tab * e;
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

Q4_DEV bool q4k_topp_passes_cut(uint32_t key, int32_t id, uint32_t cut_key, int32_t cut_id) {
    return key != 0u && (key > cut_key || (key == cut_key && id <= cut_id));
}

// Finds the need_rank-th (1-based) smallest token id among all valid tokens with
// key == target_key that also satisfy (target_key > tk_key || id <= tk_id).
// Uses 3 ascending 8-bit radix passes over 24-bit token ids (covers n_vocab <= 2^23).
template <int NT>
Q4_DEV int32_t q4k_topp_find_id_tie(const q4_item & it, const float * logits, int32_t n_vocab,
                                    uint32_t target_key, uint32_t tk_key, int32_t tk_id,
                                    uint32_t need_rank, uint32_t * lds_cnt, q4k_topp_lds_state * st) {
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
        for (int32_t i = tid; i < n_vocab; i += NT) {
            float          vf  = 0.0f;
            const uint32_t key = q4k_topp_order_key(logits[i], vf);
            if (key == target_key && (target_key > tk_key || i <= tk_id)) {
                const uint32_t uid = static_cast<uint32_t>(i);
                if ((uid & id_mask) == id_pref) {
                    atomicAdd(&lds_cnt[(uid >> shift) & 0xffu], 1u);
                }
            }
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t acc = below_cnt;
            uint32_t b   = 0u;
            while (b < 255u && acc + lds_cnt[b] < need_rank) {
                acc += lds_cnt[b];
                ++b;
            }
            st->chosen_b = b;
            st->aux_u32  = acc;
        }
        q4_sync(it);
        id_pref |= (st->chosen_b << shift);
        id_mask |= (0xffu << shift);
        below_cnt = st->aux_u32;
    }
    return static_cast<int32_t>(id_pref);
}

// Single-CTA exact nucleus / top-p sampler kernel body (NT = 256).
// `sT` is precomputed on the host as kLog2e / (double)a.temperature (0.0 when greedy or +inf),
// avoiding IEEE FP64 division in device code.
template <int NT>
Q4_DEV void q4k_topp_sample(const q4_item & it, unsigned char * lds, const q4a_topp & a, double sT) {
    static_assert(NT == 256, "q4k_topp_sample: NT must be 256 (one thread per radix bucket)");
    constexpr int      NW     = NT / Q4_WARP;
    constexpr double   kLog2e = 1.4426950408889634;
    constexpr double   kOne40 = 1099511627776.0;
    const int          tid    = it.tid();
    const int          lane   = q4_lane(it);
    const int          wid    = q4_warp_id(it);

    unsigned long long * lds_w     = q4_lds_take<unsigned long long>(lds, 256u);
    uint32_t *           lds_cnt   = q4_lds_take<uint32_t>(lds, 256u);
    uint32_t *           lds_red_k = q4_lds_take<uint32_t>(lds, (size_t) (NT / 16));
    int32_t *            lds_red_i = q4_lds_take<int32_t>(lds, (size_t) (NT / 16));
    q4k_topp_lds_state * st        = q4_lds_take<q4k_topp_lds_state>(lds, 1u);

    const int32_t n_vocab = a.n_vocab;
    if (n_vocab < 1 || a.logits == nullptr || a.out_token == nullptr) {
        return;
    }

    // -------------------------------------------------------------------------
    // Step A: Find global maximum (best_key, best_id) and count of valid tokens.
    // -------------------------------------------------------------------------
    uint32_t bk    = 0u;
    int32_t  bi    = -1;
    uint32_t vcnt  = 0u;
    for (int32_t i = tid; i < n_vocab; i += NT) {
        float          vf  = 0.0f;
        const uint32_t key = q4k_topp_order_key(a.logits[i], vf);
        if (key != 0u) {
            ++vcnt;
            if (bi < 0 || key > bk || (key == bk && i < bi)) {
                bk = key;
                bi = i;
            }
        }
    }

    // Warp-uniform butterfly reduction (Volta sm_70 safe).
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
        st->best_key    = gk;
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

    // Uniform early exit: greedy or single surviving token (valid_count == 1, top_k == 1,
    // top_p <= 0, or min_p > 1). Preserves at least 1 token (best_id).
    const bool single_survivor = !(a.temperature > 0.0f) || valid_count == 1u || a.top_k == 1 ||
                                 !(a.top_p > 0.0f) || a.min_p > 1.0f;
    if (single_survivor) {
        if (tid == 0) {
            *a.out_token = best_id;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Step B: Exact Top-K cutoff (tk_key, tk_id) via 4-pass 8-bit LDS radix.
    // -------------------------------------------------------------------------
    uint32_t tk_key = 0u;
    int32_t  tk_id  = n_vocab;
    if (a.top_k > 0 && static_cast<uint32_t>(a.top_k) < valid_count) {
        const uint32_t want_k    = static_cast<uint32_t>(a.top_k);
        uint32_t       pref_val  = 0u;
        uint32_t       pref_mask = 0u;
        uint32_t       above_cnt = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            lds_cnt[tid]    = 0u;
            q4_sync(it);
            for (int32_t i = tid; i < n_vocab; i += NT) {
                float          vf  = 0.0f;
                const uint32_t key = q4k_topp_order_key(a.logits[i], vf);
                if (key != 0u && (key & pref_mask) == pref_val) {
                    atomicAdd(&lds_cnt[(key >> shift) & 0xffu], 1u);
                }
            }
            q4_sync(it);
            if (tid == 0) {
                uint32_t acc = above_cnt;
                uint32_t b   = 255u;
                Q4_UNROLL_N(1)
                while (b > 0u && acc + lds_cnt[b] < want_k) {
                    acc += lds_cnt[b];
                    --b;
                }
                st->chosen_b   = b;
                st->chosen_cnt = lds_cnt[b];
                st->aux_u32    = acc;
            }
            q4_sync(it);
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
            tk_id = q4k_topp_find_id_tie<NT>(it, a.logits, n_vocab, tk_key, 0u, n_vocab, need_tie, lds_cnt, st);
        }
    }

    // -------------------------------------------------------------------------
    // Step C: Exact Top-P / Nucleus cutoff (tp_key, tp_id) at temperature 1.
    // -------------------------------------------------------------------------
    uint32_t cut_key = tk_key;
    int32_t  cut_id  = tk_id;
    const bool use_p = a.top_p < 1.0f;
    if (use_p) {
        uint32_t pref_val  = 0u;
        uint32_t pref_mask = 0u;
        uint64_t above_w   = 0ull;
        double   target    = 0.0;

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            lds_w[tid]      = 0ull;
            if (pass == 3) {
                lds_cnt[tid] = 0u;
            }
            q4_sync(it);
            for (int32_t i = tid; i < n_vocab; i += NT) {
                float          vf  = 0.0f;
                const uint32_t key = q4k_topp_order_key(a.logits[i], vf);
                if (q4k_topp_passes_cut(key, i, tk_key, tk_id) && (key & pref_mask) == pref_val) {
                    const double   y1 = (static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e;
                    const uint64_t w1 = q4k_topp_pow2_neg_q40(y1);
                    if (w1 > 0ull) {
                        const uint32_t bin = (key >> shift) & 0xffu;
                        atomicAdd(&lds_w[bin], static_cast<unsigned long long>(w1));
                        if (pass == 3) {
                            atomicAdd(&lds_cnt[bin], 1u);
                        }
                    }
                }
            }
            q4_sync(it);
            if (tid == 0) {
                if (pass == 0) {
                    uint64_t tot = 0ull;
                    Q4_UNROLL_N(1)
                    for (int b = 0; b < 256; ++b) {
                        tot += static_cast<uint64_t>(lds_w[b]);
                    }
                    st->total1 = tot;
                }
                const double tgt = static_cast<double>(a.top_p) * static_cast<double>(st->total1);
                uint64_t     acc = above_w;
                uint32_t     b   = 255u;
                Q4_UNROLL_N(1)
                while (b > 0u && static_cast<double>(acc + static_cast<uint64_t>(lds_w[b])) < tgt) {
                    acc += static_cast<uint64_t>(lds_w[b]);
                    --b;
                }
                st->chosen_b   = b;
                st->above_w    = acc;
                st->chosen_cnt = (pass == 3) ? lds_cnt[b] : 0u;
            }
            q4_sync(it);
            pref_val |= (st->chosen_b << shift);
            pref_mask |= (0xffu << shift);
            above_w = st->above_w;
            if (pass == 0) {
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
                tp_id = q4k_topp_find_id_tie<NT>(it, a.logits, n_vocab, tp_key, tk_key, tk_id, m, lds_cnt, st);
            }
        }
        // Merge top_k and top_p cutoffs (keep the stricter boundary).
        if (tp_key > cut_key || (tp_key == cut_key && tp_id < cut_id)) {
            cut_key = tp_key;
            cut_id  = tp_id;
        }
    }

    // -------------------------------------------------------------------------
    // Step D & E: Apply min_p, temperature scaling, exact wsum, and deterministic
    // single-pass CDF draw in ascending token id order.
    // -------------------------------------------------------------------------
    const bool   use_m    = a.min_p > 0.0f;
    const double floor_w  = use_m ? static_cast<double>(a.min_p) * kOne40 : 0.0;
    const bool   same_s1  = (sT == kLog2e);

    const int32_t chunk = (n_vocab + NT - 1) / NT;
    const int32_t i0    = tid * chunk;
    const int32_t i1    = (i0 + chunk < n_vocab) ? (i0 + chunk) : n_vocab;

    uint64_t my_sum = 0ull;
    for (int32_t i = i0; i < i1; ++i) {
        float          vf  = 0.0f;
        const uint32_t key = q4k_topp_order_key(a.logits[i], vf);
        if (!q4k_topp_passes_cut(key, i, cut_key, cut_id)) {
            continue;
        }
        uint64_t w1 = 0ull;
        if (use_m || same_s1) {
            w1 = q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e);
            if (use_m && static_cast<double>(w1) < floor_w) {
                continue;
            }
        }
        const uint64_t wT = same_s1 ? w1 : q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * sT);
        my_sum += wT;
    }

    lds_w[tid] = static_cast<unsigned long long>(my_sum);
    q4_sync(it);

    if (tid == 0) {
        uint64_t wsum = 0ull;
        Q4_UNROLL_N(1)
        for (int t = 0; t < NT; ++t) {
            wsum += static_cast<uint64_t>(lds_w[t]);
        }
        const uint64_t draw_target = q4k_topp_mulhi64(a.rng_u64, wsum);
        uint64_t       run         = 0ull;
        int32_t        wt          = NT - 1;
        uint64_t       wrem        = 0ull;
        Q4_UNROLL_N(1)
        for (int t = 0; t < NT; ++t) {
            const uint64_t cw = static_cast<uint64_t>(lds_w[t]);
            if (run + cw > draw_target) {
                wt   = t;
                wrem = draw_target - run;
                break;
            }
            run += cw;
        }
        st->win_tid = wt;
        st->win_rem = wrem;
    }
    q4_sync(it);

    // Only the winning thread scans its contiguous chunk in ascending id order.
    // No shuffles or barriers occur inside this branch (100% Volta sm_70 safe).
    if (tid == st->win_tid) {
        const uint64_t rem = st->win_rem;
        uint64_t       run = 0ull;
        int32_t        ans = best_id;
        for (int32_t i = i0; i < i1; ++i) {
            float          vf  = 0.0f;
            const uint32_t key = q4k_topp_order_key(a.logits[i], vf);
            if (!q4k_topp_passes_cut(key, i, cut_key, cut_id)) {
                continue;
            }
            uint64_t w1 = 0ull;
            if (use_m || same_s1) {
                w1 = q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * kLog2e);
                if (use_m && static_cast<double>(w1) < floor_w) {
                    continue;
                }
            }
            const uint64_t wT = same_s1 ? w1 : q4k_topp_pow2_neg_q40((static_cast<double>(lmax) - static_cast<double>(vf)) * sT);
            if (wT > 0ull) {
                ans = i;
                run += wT;
                if (run > rem) {
                    break;
                }
            }
        }
        *a.out_token = ans;
    }
}

#endif  // (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
