// SPDX-License-Identifier: Apache-2.0
#pragma once

// q4_fitq_scratch.h - Single authoritative FITQ device scratch & split-K accumulator sizing.
// Shared by q4_dev_backend.cpp (placement budget & creation-time reserve), q4g_backend.cu, q4g_fitq.cu,
// q4s_backend.cpp, q4s_fitq.cpp, and GPU unit tests.
//
// Contract (matching v1.2.8 q8_buf / q4_dev_forward.h):
//   - All FITQ device scratch (including self-zeroing atomic split-K accumulators and done counters) is reserved
//     ONCE per backend instance at creation time via reserve_fitq(), counted in dev_base_fixed / dev_need, and
//     zero-initialized for its fixed-address split-K prefix.
//   - Launches carve the fixed split-K prefix at offset 0 of scratch and bump-allocate ephemeral workspace after it.
//   - No raw cudaMalloc/hipMalloc globals, no mid-step reallocations, and no cross-instance accumulator sharing.

#include "q4_gpu_caps.h"

#include <algorithm>
#include <climits>
#include <cstdint>

inline uint64_t q4_fitq_align4(uint64_t n) {
    return (n + 3ull) & ~3ull;
}

// F6.1.6: Overflow-free 64-bit ceiling division for positive signed dimensions (returns 0 on non-positive inputs).
inline int64_t q4_fitq_cdiv_i64(int64_t n, int64_t blk) noexcept {
    if (n <= 0 || blk <= 0) {
        return 0;
    }
    const uint64_t nu = static_cast<uint64_t>(n);
    const uint64_t bu = static_cast<uint64_t>(blk);
    return static_cast<int64_t>((nu - 1ull) / bu + 1ull);
}

// F6.1.6: Overflow-free checked int32 ceiling division; returns false if non-positive or result > max_val.
inline bool q4_fitq_checked_cdiv_i32(int64_t n, int64_t blk, int32_t & out,
                                     int32_t max_val = INT32_MAX) noexcept {
    if (n <= 0 || blk <= 0 || max_val <= 0) {
        return false;
    }
    const uint64_t nu = static_cast<uint64_t>(n);
    const uint64_t bu = static_cast<uint64_t>(blk);
    const uint64_t q  = (nu - 1ull) / bu + 1ull;
    if (q == 0ull || q > static_cast<uint64_t>(max_val)) {
        return false;
    }
    out = static_cast<int32_t>(q);
    return true;
}

// F6.1.6: Overflow-free checked int32 product; returns false if non-positive or product > max_val.
inline bool q4_fitq_checked_prod_i32(int64_t a, int64_t b, int32_t & out,
                                     int32_t max_val = INT32_MAX) noexcept {
    if (a <= 0 || b <= 0 || max_val <= 0) {
        return false;
    }
    const uint64_t au = static_cast<uint64_t>(a);
    const uint64_t bu = static_cast<uint64_t>(b);
    if (au > static_cast<uint64_t>(max_val) / bu) {
        return false;
    }
    out = static_cast<int32_t>(au * bu);
    return true;
}

// G1.1: Volta SM70 K > 1024 direct_out folds full N-width int32 accumulators into the first output buffer.
// Force full-width partial storage whenever ldy < N, output is BF16, or split-SiLU writes to a second buffer.
inline bool q4_fitq_v70_fold_needs_part(int32_t K, int32_t N, int32_t ldy, bool is_bf16,
                                        bool is_split_silu) noexcept {
    return (K > 1024) && (ldy < N || is_bf16 || is_split_silu);
}

inline int32_t q4_fitq_eff_cu(const q4_gpu_caps * caps) {
    return (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
}

// Maximum slab-slots that can ever activate atomic split-K for this device's capabilities.
// Sized directly from caps->n_cu so split-K only triggers when active CTAs < target_ctas <= cap_slabs.
inline int32_t q4_fitq_splitk_cap_slabs(const q4_gpu_caps * caps) {
    const int32_t eff_cu = q4_fitq_eff_cu(caps);
    const int32_t cap    = eff_cu * 2;
    return cap > 0 ? cap : 1;
}

// Maximum tokens per atomic split-K slab-slot (8 for CUDA slab128, 16 for HIP slab128).
inline int32_t q4_fitq_splitk_max_tc(const q4_gpu_caps * caps) {
    return (caps != nullptr && caps->cc > 0) ? 8 : 16;
}

constexpr uint64_t q4_fitq_moe_grp_floats = 1024ull;  // 4 KB persistent slot for MoE up->down group tile reuse

// Fixed prefix of the per-instance FITQ scratch buffer reserved for self-zeroing atomic split-K accumulators
// (cap_slabs * max_tc * 128 int32_t), done counters (cap_slabs uint32_t), and MoE group cache, in 32-bit float units.
inline uint64_t q4_fitq_splitk_floats(const q4_gpu_caps * caps) {
    const uint64_t cap_slabs  = (uint64_t) q4_fitq_splitk_cap_slabs(caps);
    const uint64_t max_tc     = (uint64_t) q4_fitq_splitk_max_tc(caps);
    const uint64_t acc_floats = q4_fitq_align4(cap_slabs * max_tc * 128ull);
    const uint64_t cnt_floats = q4_fitq_align4(cap_slabs);
    return acc_floats + cnt_floats + q4_fitq_moe_grp_floats;
}

struct q4_fitq_splitk_view {
    int32_t *  acc_i32         = nullptr;
    uint32_t * done_cnt        = nullptr;
    int32_t *  moe_grp         = nullptr;
    uint64_t   moe_grp_floats  = 0;
    int32_t    cap_slabs       = 0;
    int32_t    max_tc          = 0;
    uint64_t   reserved_floats = 0;
};

// Carves the fixed-address split-K accumulator region from the start of the creation-time reserved scratch buffer.
// Callers start bump allocation at view.reserved_floats so workspace never aliases the self-zeroing prefix.
inline q4_fitq_splitk_view q4_fitq_carve_splitk(float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps) {
    q4_fitq_splitk_view v{};
    const int32_t       cap_slabs  = q4_fitq_splitk_cap_slabs(caps);
    const int32_t       max_tc     = q4_fitq_splitk_max_tc(caps);
    const uint64_t      acc_floats = q4_fitq_align4((uint64_t) cap_slabs * (uint64_t) max_tc * 128ull);
    const uint64_t      cnt_floats = q4_fitq_align4((uint64_t) cap_slabs);
    const uint64_t      total      = acc_floats + cnt_floats + q4_fitq_moe_grp_floats;
    if (scratch == nullptr || scratch_floats < total) {
        return v;
    }
    v.acc_i32         = reinterpret_cast<int32_t *>(scratch);
    v.done_cnt        = reinterpret_cast<uint32_t *>(scratch + acc_floats);
    v.moe_grp         = reinterpret_cast<int32_t *>(scratch + acc_floats + cnt_floats);
    v.moe_grp_floats  = q4_fitq_moe_grp_floats;
    v.cap_slabs       = cap_slabs;
    v.max_tc          = max_tc;
    v.reserved_floats = total;
    return v;
}

// Per-row activation scratch for fast A8 quantized FITQ launches (matches q4g_fitq_mm_fast / q4s_fitq_mm_fast).
inline uint64_t q4_fitq_fast_act_per_row(int32_t K, int32_t max_fused_k = 4096) {
    const uint64_t ku = (uint64_t) (K > 0 ? K : 0);
    return q4_fitq_align4(ku / 4ull) + (K > max_fused_k ? q4_fitq_align4(ku) : 0ull) + 8ull;
}

// Minimum scratch floats required for a single FITQ mm launch (dense or grouped prefill).
// Used by q4g_backend.cu and q4s_backend.cpp to validate the pre-reserved buffer before launch (never reallocating).
inline uint64_t q4_fitq_mm_min_floats(int32_t T, int32_t K, int32_t N, int32_t rot_out, bool is_grouped, bool use_fast,
                                      const q4_gpu_caps * caps, bool force_part = false) {
    if (T <= 0 || K <= 0 || N <= 0) {
        return 0;
    }
    const uint64_t sk       = q4_fitq_splitk_floats(caps);
    const uint64_t min_rows = is_grouped ? 64ull : 1ull;
    if (!use_fast) {
        const uint64_t per_row = q4_fitq_align4((uint64_t) K) + (rot_out > 1 ? q4_fitq_align4((uint64_t) N) : 0ull);
        return sk + min_rows * per_row + 64ull;
    }
    const uint64_t act_row    = q4_fitq_fast_act_per_row(K);
    const bool     fused_out  = (rot_out <= 1) || (rot_out == 128 && (N & 127) == 0);
    const bool     has_cu_fus = (caps != nullptr) && (caps->fitq_cu_dec || caps->fitq_tc_f16);
    // G1.1: Account for Volta SM70 K > 1024 partial storage whenever fitq_tc_f16 can force need_part.
    const bool     v70_part   = (caps != nullptr) && caps->fitq_tc_f16 && (K > 1024);
    const bool     need_part  = force_part || v70_part || !(fused_out && has_cu_fus);
    const uint64_t per_row    = act_row + (need_part ? q4_fitq_align4((uint64_t) N) : 0ull);
    return sk + min_rows * per_row + 64ull;
}

// Minimum scratch floats required for a single FITQ MoE up or down launch (at least 1 token of k_il slots).
inline uint64_t q4_fitq_moe_min_floats(int32_t T, int32_t k_il, int32_t K, int32_t N, bool use_fast,
                                       const q4_gpu_caps * caps) {
    if (T <= 0 || K <= 0 || N <= 0) {
        return 0;
    }
    const uint64_t sk    = q4_fitq_splitk_floats(caps);
    const uint64_t slots = (uint64_t) (k_il > 0 ? k_il : 1);
    if (!use_fast) {
        return sk + slots * (q4_fitq_align4((uint64_t) K) + q4_fitq_align4((uint64_t) N)) + 64ull;
    }
    const uint64_t per_slot = q4_fitq_fast_act_per_row(K) + q4_fitq_align4((uint64_t) N);
    return sk + slots * per_slot + 64ull;
}

// Creation-time FITQ scratch reserve in 32-bit float units for one device, counted in dev_base_fixed / dev_need
// and allocated once via reserve_fitq(). Covers every dense, head, grouped prefill, MoE, canonical, and split-K launch.
inline uint64_t q4_fitq_reserve_floats(int64_t max_k, int64_t max_n, int64_t n_embd, int64_t max_nff, int64_t n_vocab,
                                       int64_t tc, int64_t k0, const q4_gpu_caps * caps) {
    const uint64_t sk      = q4_fitq_splitk_floats(caps);
    const int64_t  t_eff   = std::max<int64_t>(tc, 8);
    const int64_t  k_eff   = std::max<int64_t>(k0, 1);
    const uint64_t mk      = q4_fitq_align4((uint64_t) std::max<int64_t>(max_k, 0));
    const uint64_t mn      = q4_fitq_align4((uint64_t) std::max<int64_t>(max_n, 0));
    const uint64_t embd    = q4_fitq_align4((uint64_t) std::max<int64_t>(n_embd, 0));
    const uint64_t nff     = q4_fitq_align4((uint64_t) std::max<int64_t>(max_nff, 0));
    const uint64_t vocab   = q4_fitq_align4((uint64_t) std::max<int64_t>(n_vocab, 0));

    // Dense canonical + fast single-launch prompt (full t_eff fused activations, plus chunked partials if unfused).
    const uint64_t dense_canon = (uint64_t) t_eff * mk;
    const uint64_t dense_fast  = (uint64_t) t_eff * q4_fitq_fast_act_per_row((int32_t) max_k) +
                                 (uint64_t) std::min<int64_t>(t_eff, 256) * mn;
    // Portable dp4a split-K partials for decode/verify windows (T <= 32, ks bounded by K / 256 up to 16).
    const uint64_t max_ks      = std::min<uint64_t>(16ull, std::max<uint64_t>(1ull, (uint64_t) (max_k / 256)));
    const uint64_t dense_dp4a  = 32ull * max_ks * mn;
    // HIP dense INT8 weight materialization (N*K/4 packed int8 + prompt activations); 0 on CUDA (caps->cc > 0).
    const uint64_t dense_w8 =
        (caps != nullptr && caps->cc > 0)
            ? 0ull
            : (std::max(mn * (embd / 4ull), embd * (mk / 4ull)) +
               (uint64_t) t_eff * q4_fitq_fast_act_per_row((int32_t) max_k));
    // Output head (lm_head): fused fast path needs only activations; unfused/canonical fallback chunks by >= 1 row.
    const uint64_t head_fused  = (uint64_t) t_eff * q4_fitq_fast_act_per_row((int32_t) n_embd);
    const uint64_t head_unfus  = q4_fitq_fast_act_per_row((int32_t) n_embd) + vocab;
    const uint64_t head_need   = std::max(head_fused, head_unfus);
    // MoE up / down and grouped prefill (64-row grouped tile).
    const uint64_t slots       = (uint64_t) std::min<int64_t>(t_eff, 64) * (uint64_t) k_eff;
    const uint64_t moe_up      = slots * (mk + 2ull * nff);
    const uint64_t moe_dn      = slots * (nff + embd);
    const uint64_t grp         = 64ull * (mk + mn);

    // FITQ hyper-connection up-mix strip: gate[ts][D] carved at the tail of fitq_buf + mm workspace for ts tokens.
    const uint64_t hc_strip    = (uint64_t) std::min<int64_t>(t_eff, 128);
    const uint64_t hc_up_need  = hc_strip * (mn + q4_fitq_fast_act_per_row((int32_t) max_k) + mn);

    uint64_t work = std::max(std::max(dense_canon, dense_fast), std::max(dense_dp4a, dense_w8));
    work          = std::max(work, std::max(hc_up_need, std::max(head_need, std::max(std::max(moe_up, moe_dn), grp))));
    return sk + work + 4096ull;
}
