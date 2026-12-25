// Project Maya - nemochonk
//
// KV streaming auto-planner (--kv-streaming auto|on|off, --kv-resident N).
// Pure C++ (no CUDA/HIP/SYCL dependency) so every GPU/VRAM/context layout can be unit-tested directly.

#pragma once

#include "../nc_mixed_plan.h"
#include "../nc_kv_config.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace nc {

// Minimum additional expert VRAM saved by KV streaming before auto mode activates when full KV
// already fits in VRAM. Below this floor, streaming pays a large long-prompt prefill penalty past
// the resident ring while buying too few extra expert slots to measurably speed up decode.
constexpr uint64_t kKvStreamAutoMinGainBytes = uint64_t{2} << 30;  // 2 GiB

// In auto-offload mode (full KV fits, CPU expert offload active), also require that the newly freed
// expert VRAM covers at least 8% (2/25) of total routed experts AND grows the existing VRAM expert
// pool by at least 25% (1/4).
constexpr uint64_t kKvStreamAutoMinTotalExpNum = 2;
constexpr uint64_t kKvStreamAutoMinTotalExpDen = 25;  // 8% of total routed experts
constexpr uint64_t kKvStreamAutoMinPoolGrowNum = 1;
constexpr uint64_t kKvStreamAutoMinPoolGrowDen = 4;   // +25% relative growth of VRAM expert pool

inline uint64_t kv_stream_add_sat(uint64_t a, uint64_t b) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline uint64_t kv_stream_mul_sat(uint64_t a, uint64_t b) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (a == 0 || b == 0) {
        return 0;
    }
    return (a > kMax / b) ? kMax : (a * b);
}

inline uint64_t kv_stream_mul_div(uint64_t a, uint64_t b, uint64_t den) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (den == 0 || a == 0 || b == 0) {
        return 0;
    }
    if (a <= kMax / b) {
        return (a * b) / den;
    }
    const uint64_t q  = a / den;
    const uint64_t r  = a % den;
    const uint64_t hi = kv_stream_mul_sat(q, b);
    uint64_t       lo = 0;
    if (r > 0) {
        if (r <= kMax / b) {
            lo = (r * b) / den;
        } else {
            const long double exact =
                (static_cast<long double>(r) * static_cast<long double>(b)) / static_cast<long double>(den);
            lo = exact >= static_cast<long double>(kMax) ? kMax : static_cast<uint64_t>(exact);
        }
    }
    return kv_stream_add_sat(hi, lo);
}

inline uint64_t kv_stream_row_bytes(int mode, int64_t dim) {
    if (dim <= 0) {
        return 0;
    }
    const uint64_t udim = static_cast<uint64_t>(dim);
    if (mode == 0) {
        return kv_stream_mul_sat(udim, sizeof(float));
    }
    if (mode == 1) {
        return kv_stream_mul_sat(udim, sizeof(uint16_t));
    }
    if ((dim % 32) == 0) {
        return kv_stream_mul_sat(udim / 32ull, 34ull);
    }
    return kv_stream_mul_sat(udim, sizeof(uint16_t));
}

inline uint64_t kv_stream_buf_bytes(int64_t cap_rows, int64_t dim, int kv_mode, bool kv_auto, int64_t kv_switch) {
    if (cap_rows <= 0 || dim <= 0) {
        return 0;
    }
    if (kv_auto) {
        // Clamp against cap_rows before adding 16 so values near INT64_MAX never signed-overflow.
        const int64_t safe_switch = std::max<int64_t>(0, kv_switch);
        const int64_t f16_rows    = (safe_switch >= cap_rows - 16) ? cap_rows : (safe_switch + 16);
        return std::max<uint64_t>(kv_stream_mul_sat(static_cast<uint64_t>(f16_rows), kv_stream_row_bytes(1, dim)),
                                  kv_stream_mul_sat(static_cast<uint64_t>(cap_rows), kv_stream_row_bytes(2, dim)));
    }
    return kv_stream_mul_sat(static_cast<uint64_t>(cap_rows), kv_stream_row_bytes(kv_mode, dim));
}

inline uint64_t kv_stream_idx_buf_bytes(int64_t cap_rows, int64_t id_dim, int kv_mode, bool kv_auto) {
    if (cap_rows <= 0 || id_dim <= 0) {
        return 0;
    }
    const int idx_mode = kv_auto ? 1 : kv_mode;
    return kv_stream_mul_sat(static_cast<uint64_t>(cap_rows), kv_stream_row_bytes(idx_mode, id_dim));
}

// Overflow-safe check: lhs >= ceil(rhs * num / den).
inline bool kv_stream_ge_fraction(uint64_t lhs, uint64_t rhs, uint64_t num, uint64_t den) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (den == 0 || num == 0) {
        return true;
    }
    const uint64_t q = rhs / den;
    const uint64_t r = rhs % den;
    if (q > kMax / num) {
        return false;
    }
    const uint64_t hi       = q * num;
    uint64_t       rem_ceil = 0;
    if (r > 0) {
        if (r <= (kMax - (den - 1ull)) / num) {
            rem_ceil = (r * num + den - 1ull) / den;
        } else {
            const uint64_t nq = num / den;
            const uint64_t nr = num % den;
            const uint64_t p1 = kv_stream_mul_sat(r, nq);
            uint64_t       p2 = 0;
            if (nr > 0) {
                p2 = (r <= (kMax - (den - 1ull)) / nr) ? ((r * nr + den - 1ull) / den)
                                                       : kv_stream_add_sat(kv_stream_mul_div(r, nr, den), 1ull);
            }
            rem_ceil = kv_stream_add_sat(p1, p2);
        }
    }
    if (hi > kMax - rem_ceil) {
        return false;
    }
    return lhs >= (hi + rem_ceil);
}

struct mixed_batch_margin_config {
    bool     enabled                = false;  // true when dynamic mixed-GPU batch pre-reserve is active (HIP)
    int      base_batch_max         = 64;
    int      max_batch_max          = 2048;
    bool     has_explicit_batch_max = false;  // true when MAYA_NC_BATCH_MAX is set in environment
    int      explicit_batch_max     = 0;      // parsed MAYA_NC_BATCH_MAX value when has_explicit_batch_max == true
    int      target_batch_cap       = 64;     // min(max_batch_max, max(base_batch_max, n_ubatch))
    uint64_t per_tok_bytes          = 0;      // per-token mixed-GPU workspace cost
    uint64_t idx_pre_res_bytes      = 0;      // batched indexer pre-reserve (>= 32 MiB on HIP)
};

struct mixed_plan_with_batch_result {
    mixed_plan_result plan;
    mixed_model_costs effective_costs;
    int               batch_max              = 64;
    uint64_t          extra_ws_bytes         = 0;  // candidate extra batch workspace evaluated
    uint64_t          applied_extra_ws_bytes = 0;  // applied extra workspace (0 when !plan.active)
};

inline uint64_t mixed_batch_extra_ws_bytes(const mixed_batch_margin_config & bcfg, int batch_max) {
    const int base_bm = std::max(1, bcfg.base_batch_max);
    if (!bcfg.enabled || batch_max <= base_bm) {
        return 0ull;
    }
    const uint64_t delta = static_cast<uint64_t>(batch_max - base_bm);
    return kv_stream_add_sat(kv_stream_mul_sat(delta, bcfg.per_tok_bytes), bcfg.idx_pre_res_bytes);
}

inline mixed_model_costs apply_mixed_batch_extra_ws(const mixed_model_costs & base_mc, uint64_t extra_ws) {
    mixed_model_costs mc = base_mc;
    if (extra_ws > 0) {
        mc.ws_margin_0      = kv_stream_add_sat(mc.ws_margin_0, extra_ws);
        mc.ws_margin_n      = kv_stream_add_sat(mc.ws_margin_n, extra_ws);
        mc.helper_ws_margin = kv_stream_add_sat(mc.helper_ws_margin, extra_ws);
    }
    return mc;
}

// Shared mixed-GPU planner entry point used by BOTH KV-streaming preflight (full KV and every
// candidate ring) and final backend placement. Resolves the HIP batch_max choice (explicit
// MAYA_NC_BATCH_MAX override or automatic power-of-two growth) and applies its extra workspace
// margin identically before calling plan_mixed_devices().
inline mixed_plan_with_batch_result plan_mixed_devices_with_batch(
    const std::vector<mixed_device_desc> & devs,
    const mixed_model_costs &              base_mc,
    const mixed_plan_options &             mopt,
    const mixed_batch_margin_config &      bcfg) {
    mixed_plan_with_batch_result out;
    const int base_bm   = std::max(1, bcfg.base_batch_max);
    out.effective_costs = base_mc;
    out.batch_max       = base_bm;
    out.extra_ws_bytes  = 0ull;

    if (devs.size() < 2 || base_mc.n_layer == 0) {
        return out;
    }

    int mixed_bm = base_bm;
    if (bcfg.enabled) {
        const int max_bm = std::max(base_bm, bcfg.max_batch_max);
        if (bcfg.has_explicit_batch_max) {
            if (bcfg.explicit_batch_max >= base_bm && bcfg.explicit_batch_max <= max_bm) {
                mixed_bm = bcfg.explicit_batch_max;
            }
        } else {
            const int target_cap = std::min(max_bm, std::max(base_bm, bcfg.target_batch_cap));
            auto try_plan_bm = [&](int cand_bm) -> bool {
                const uint64_t          extra_ws = mixed_batch_extra_ws_bytes(bcfg, cand_bm);
                const mixed_model_costs mc_try   = apply_mixed_batch_extra_ws(base_mc, extra_ws);
                const mixed_plan_result p        = plan_mixed_devices(devs, mc_try, mopt);
                if (!p.active || p.hybrid_tail_on_helper || p.lead_indices.empty()) {
                    return false;
                }
                uint64_t mand_sum = kv_stream_add_sat(mc_try.global_bytes, mc_try.ws_margin_0);
                if (mc_try.mtp) {
                    mand_sum = kv_stream_add_sat(
                        mand_sum, kv_stream_add_sat(mc_try.mtp_mand_bytes, mc_try.mtp_kv_bytes));
                }
                for (uint32_t il = 0; il < mc_try.n_layer; ++il) {
                    if (il < p.layer_lead_slot.size() && p.layer_lead_slot[il] == 0) {
                        mand_sum = kv_stream_add_sat(mand_sum, mc_try.layer_mand_cost[il]);
                    }
                }
                const uint64_t lead0_bud = devs[static_cast<size_t>(p.lead_indices[0])].effective_budget;
                return lead0_bud >= kv_stream_add_sat(mand_sum, uint64_t{1} << 30);
            };
            while (mixed_bm <= target_cap / 2) {
                if (try_plan_bm(mixed_bm * 2)) {
                    mixed_bm *= 2;
                } else {
                    break;
                }
            }
        }
    }

    out.batch_max              = mixed_bm;
    out.extra_ws_bytes         = mixed_batch_extra_ws_bytes(bcfg, mixed_bm);
    out.effective_costs        = apply_mixed_batch_extra_ws(base_mc, out.extra_ws_bytes);
    out.plan                   = plan_mixed_devices(devs, out.effective_costs, mopt);
    out.applied_extra_ws_bytes = out.plan.active ? out.extra_ws_bytes : 0ull;
    if (!out.plan.active) {
        out.effective_costs = base_mc;
    }
    return out;
}

// Compute per-device fixed charges in runtime device order after mixed-GPU planning.
// When mixed_active == true, deducts applied_extra_ws once per active device (lead 0, other leads,
// and helper) so downstream avail[d] and expert upload quotas match plan_mixed_devices_with_batch()
// to the byte. When mixed_active == false, keeps unadjusted ordinary fixed charges.
inline std::vector<uint64_t> mixed_plan_device_fixed_charges(size_t   n_devs,
                                                             bool     mixed_active,
                                                             int      helper_di,
                                                             uint64_t gpu0_fixed,
                                                             uint64_t ws_margin_n,
                                                             uint64_t helper_ws_margin,
                                                             uint64_t applied_extra_ws) {
    std::vector<uint64_t> fixed(n_devs, 0ull);
    const uint64_t        extra = mixed_active ? applied_extra_ws : 0ull;
    for (size_t d = 0; d < n_devs; ++d) {
        const uint64_t base = (d == 0)
                                  ? gpu0_fixed
                                  : ((mixed_active && static_cast<int>(d) == helper_di) ? helper_ws_margin : ws_margin_n);
        fixed[d]            = kv_stream_add_sat(base, extra);
    }
    return fixed;
}

inline mixed_plan_options effective_local_mixed_plan_options(const mixed_plan_options & base,
                                                             bool                       remote_helper_requested) {
    mixed_plan_options out = base;
    if (remote_helper_requested) {
        out.policy                  = helper_policy::off;
        out.explicit_helper_runtime = -1;
    }
    return out;
}

struct kv_stream_plan_input {
    int      kv_stream_req    = -1;      // -1: auto, 0: off, 1: on
    int64_t  kv_resident_req  = 0;       // 0: auto, >0: explicit resident ring rows
    int64_t  n_ctx            = 0;
    uint32_t n_seq_max        = 1;
    uint64_t n_sparse_trunk   = 0;
    bool     mtp              = false;
    bool     all_integrated   = false;
    bool     has_mixed_pair   = false;
    bool     force_offload    = false;   // explicit --expert-cache-mib / MAYA_NC_GPU_EXPERTS_VRAM
    bool     force_idx_host   = false;   // MAYA_NC_KV_IDX_HOST=1: explicit --kv-streaming on keeps the indexer cache in host RAM
    int      kv_mode          = 1;       // 0: f32, 1: f16, 2: q8
    bool     kv_auto          = false;
    int64_t  kv_switch        = 524288;
    int64_t  d_k              = 256;
    int64_t  d_v              = 256;
    int64_t  d_idx            = 128;
    uint64_t gpu0_budget      = 0;
    uint64_t sum_budgets      = 0;
    uint64_t gpu0_fixed       = 0;       // includes MTP mandatory + full MTP KV when mtp == true
    uint64_t sum_other_ws     = 0;
    uint64_t total_mand_est   = 0;       // trunk mandatory weights + full KV + GDP state
    uint64_t total_full_est   = 0;       // trunk full weights + MTP experts + states
    uint64_t total_exp_bytes  = 0;       // total routed expert bytes across all MoE layers (incl. MTP)
    uint64_t host_kv_cap      = 0;

    // Optional explicit expert cache caps (-1 = unset, >= 0 = active limit).
    int64_t  expert_cache_mib = -1;      // --expert-cache-mib (total across devices)
    int      exp_vram_pct     = -1;      // MAYA_NC_GPU_EXPERTS_VRAM (per-device % of assigned experts)

    // Optional per-device and per-layer layout for exact per-card placement preflight.
    // When dev_budgets and layer_mand_base are populated, placement preflights the actual
    // fixed/auto whole-layer split and per-card expert caps before deciding full_kv_fits or gains.
    std::vector<uint64_t> dev_budgets;       // per-device VRAM budget
    std::vector<uint64_t> dev_fixed;         // per-device fixed charge (dev_fixed[0] == gpu0_fixed)
    std::vector<uint64_t> dev_bw;            // per-device bandwidth weight (for full-fit waterfilling)
    std::vector<int>      layer_counts;      // fixed layer counts per device (empty = auto whole-layer split)
    std::vector<uint64_t> layer_mand_base;   // per-layer mandatory weights (+ GDP state on non-sparse layers), excl. KV
    std::vector<uint64_t> layer_exp_bytes;   // per-layer routed expert bytes
    std::vector<uint8_t>  layer_is_sparse;   // 1 if trunk layer uses sparse KV cache, 0 otherwise
    uint64_t              mtp_exp_bytes = 0; // MTP routed expert bytes (resides on GPU 0 when mtp == true)

    // Optional raw device descriptors and mixed-GPU planner inputs so preflight consults the actual
    // plan_mixed_devices() planner for full KV and every candidate ring.
    std::vector<mixed_device_desc> mixed_devs;
    mixed_plan_options             mixed_opt;
    bool                           remote_helper_requested = false;
    uint32_t                       n_exp            = 0;
    uint64_t                       global_bytes     = 0;
    uint64_t                       ws_margin_0      = 0;
    uint64_t                       ws_margin_n      = 0;
    uint64_t                       helper_ws_margin = 0;
    uint64_t                       mtp_mand_bytes   = 0;
    uint64_t                       mtp_pair_bytes   = 0;
    std::vector<uint64_t>          layer_pair_bytes;
    mixed_batch_margin_config      mixed_batch_cfg;
    kv_config kv_cfg;
    int64_t ring_rows = 0;  // FP16 history retained on device, independent of append size
};

inline uint64_t kv_stream_full_layer_bytes(const kv_stream_plan_input & in, bool mtp = false) {
    if (!mtp && in.kv_cfg.extended()) {
        return kv_stream_mul_sat(in.kv_cfg.bytes(in.n_ctx, in.ring_rows).total(), in.n_seq_max);
    }
    const uint64_t kv_full_k_b = kv_stream_buf_bytes(in.n_ctx, in.d_k, in.kv_mode, in.kv_auto, in.kv_switch);
    const uint64_t kv_full_v_b = kv_stream_buf_bytes(in.n_ctx, in.d_v, in.kv_mode, in.kv_auto, in.kv_switch);
    const uint64_t kv_full_i_b = kv_stream_idx_buf_bytes(in.n_ctx, in.d_idx, in.kv_mode, in.kv_auto);
    return kv_stream_mul_sat(kv_stream_add_sat(kv_stream_add_sat(kv_full_k_b, kv_full_v_b), kv_full_i_b),
                             static_cast<uint64_t>(in.n_seq_max));
}

namespace detail {

inline uint64_t candidate_gpu0_fixed(const kv_stream_plan_input & in,
                                     uint64_t                     kv_layer_b,
                                     uint64_t                     saved_per_layer) {
    if (in.global_bytes > 0 || in.ws_margin_0 > 0 || in.mtp_mand_bytes > 0) {
        const uint64_t base = kv_stream_add_sat(in.global_bytes, in.ws_margin_0);
        if (!in.mtp) {
            return base;
        }
        return kv_stream_add_sat(base, kv_stream_add_sat(in.mtp_mand_bytes, kv_layer_b));
    }
    if (!in.mtp) {
        return in.gpu0_fixed;
    }
    return in.gpu0_fixed > saved_per_layer ? (in.gpu0_fixed - saved_per_layer) : 0ull;
}

inline mixed_model_costs build_mixed_model_costs(const kv_stream_plan_input &  in,
                                                 uint64_t                      kv_layer_b,
                                                 uint64_t                      saved_per_layer,
                                                 const std::vector<uint64_t> & mand_cost) {
    const size_t      n_layer = mand_cost.size();
    mixed_model_costs mc;
    mc.n_layer          = static_cast<uint32_t>(n_layer);
    mc.n_exp            = in.n_exp;
    mc.ws_margin_n      = in.ws_margin_n;
    mc.helper_ws_margin = in.helper_ws_margin;
    mc.mtp              = in.mtp;
    mc.mtp_exp_bytes    = in.mtp ? in.mtp_exp_bytes : 0ull;
    if (in.global_bytes > 0 || in.ws_margin_0 > 0 || in.mtp_mand_bytes > 0) {
        mc.global_bytes   = in.global_bytes;
        mc.ws_margin_0    = in.ws_margin_0;
        mc.mtp_mand_bytes = in.mtp ? in.mtp_mand_bytes : 0ull;
        mc.mtp_kv_bytes   = in.mtp ? kv_layer_b : 0ull;
    } else {
        mc.global_bytes   = 0ull;
        mc.ws_margin_0    = candidate_gpu0_fixed(in, kv_layer_b, saved_per_layer);
        mc.mtp_mand_bytes = 0ull;
        mc.mtp_kv_bytes   = 0ull;
    }
    if (in.mtp) {
        if (in.mtp_pair_bytes > 0) {
            mc.mtp_pair_bytes = in.mtp_pair_bytes;
        } else if (in.n_exp > 0 && in.mtp_exp_bytes > 0) {
            mc.mtp_pair_bytes = in.mtp_exp_bytes / static_cast<uint64_t>(in.n_exp);
        }
    }
    mc.layer_mand_cost = mand_cost;
    mc.layer_exp_bytes.assign(n_layer, 0ull);
    mc.layer_pair_bytes.assign(n_layer, 0ull);
    for (size_t il = 0; il < n_layer; ++il) {
        const uint64_t exp_b = (il < in.layer_exp_bytes.size()) ? in.layer_exp_bytes[il] : 0ull;
        mc.layer_exp_bytes[il] = exp_b;
        if (il < in.layer_pair_bytes.size()) {
            mc.layer_pair_bytes[il] = in.layer_pair_bytes[il];
        } else if (in.n_exp > 0 && exp_b > 0) {
            mc.layer_pair_bytes[il] = exp_b / static_cast<uint64_t>(in.n_exp);
        }
    }
    return mc;
}

inline mixed_plan_with_batch_result plan_mixed_for_kv(const kv_stream_plan_input &  in,
                                                      uint64_t                      kv_layer_b,
                                                      uint64_t                      saved_per_layer,
                                                      const std::vector<uint64_t> & mand_cost) {
    mixed_plan_with_batch_result empty;
    empty.batch_max = std::max(1, in.mixed_batch_cfg.base_batch_max);
    if (in.mixed_devs.size() < 2 || mand_cost.empty()) {
        return empty;
    }
    const mixed_model_costs mc   = build_mixed_model_costs(in, kv_layer_b, saved_per_layer, mand_cost);
    mixed_plan_options      mopt = effective_local_mixed_plan_options(in.mixed_opt, in.remote_helper_requested);
    mopt.explicit_layer_split    = mopt.explicit_layer_split || !in.layer_counts.empty();
    return plan_mixed_devices_with_batch(in.mixed_devs, mc, mopt, in.mixed_batch_cfg);
}

}  // namespace detail

// Populate per-device budgets, fixed charges, bandwidth weights, and mixed-helper state for
// plan_kv_streaming() by consulting the shared mixed planner (plan_mixed_devices_with_batch) for
// full KV. Selected lead ordering and mixed margins are applied ONLY when plan.active == true;
// otherwise ordinary runtime device order and unadjusted ordinary margins (ws_margin_n) are kept.
inline void populate_kv_stream_device_layout(kv_stream_plan_input &                 kpi,
                                             const std::vector<mixed_device_desc> & devs,
                                             const mixed_plan_options &             mopt,
                                             uint64_t                               gpu0_fixed,
                                             uint64_t                               ws_margin_n,
                                             uint64_t                               helper_ws_margin,
                                             const mixed_batch_margin_config *      bcfg = nullptr) {
    bool all_integrated = !devs.empty();
    for (const auto & d : devs) {
        if (!d.integrated) {
            all_integrated = false;
            break;
        }
    }
    kpi.all_integrated   = all_integrated;
    kpi.mixed_devs       = devs;
    kpi.mixed_opt        = effective_local_mixed_plan_options(mopt, kpi.remote_helper_requested);
    kpi.gpu0_fixed       = gpu0_fixed;
    kpi.ws_margin_n      = ws_margin_n;
    kpi.helper_ws_margin = helper_ws_margin;
    if (bcfg != nullptr) {
        kpi.mixed_batch_cfg = *bcfg;
    }

    mixed_plan_with_batch_result mp;
    if (devs.size() >= 2 && !kpi.layer_mand_base.empty()) {
        const uint64_t        kv_full_layer_b = kv_stream_full_layer_bytes(kpi);
        const size_t          n_layer         = kpi.layer_mand_base.size();
        std::vector<uint64_t> mand_cost(n_layer, 0ull);
        for (size_t il = 0; il < n_layer; ++il) {
            const bool is_sp = (il < kpi.layer_is_sparse.size()) ? (kpi.layer_is_sparse[il] != 0) : false;
            mand_cost[il]    = kv_stream_add_sat(kpi.layer_mand_base[il], is_sp ? kv_full_layer_b : 0ull);
        }
        mp = detail::plan_mixed_for_kv(kpi, kv_stream_full_layer_bytes(kpi, true), 0ull, mand_cost);
    }

    const mixed_plan_result & mplan = mp.plan;
    kpi.has_mixed_pair              = mplan.active;
    kpi.dev_budgets.clear();
    kpi.dev_fixed.clear();
    kpi.dev_bw.clear();

    if (mplan.active) {
        const size_t n_leads = mplan.lead_indices.size();
        kpi.dev_budgets.reserve(n_leads + 1);
        kpi.dev_fixed = mixed_plan_device_fixed_charges(
            n_leads + 1, true, static_cast<int>(n_leads), gpu0_fixed, ws_margin_n, helper_ws_margin,
            mp.applied_extra_ws_bytes);
        kpi.dev_bw.reserve(n_leads + 1);
        for (size_t i = 0; i < n_leads; ++i) {
            const auto & d = devs[static_cast<size_t>(mplan.lead_indices[i])];
            kpi.dev_budgets.push_back(d.effective_budget);
            kpi.dev_bw.push_back(std::max<uint64_t>(1ull, d.bw_score));
        }
        const auto & dh = devs[static_cast<size_t>(mplan.helper_index)];
        kpi.dev_budgets.push_back(dh.effective_budget);
        kpi.dev_bw.push_back(std::max<uint64_t>(1ull, dh.bw_score));
    } else {
        kpi.dev_budgets.reserve(devs.size());
        kpi.dev_fixed = mixed_plan_device_fixed_charges(
            devs.size(), false, -1, gpu0_fixed, ws_margin_n, helper_ws_margin, mp.applied_extra_ws_bytes);
        kpi.dev_bw.reserve(devs.size());
        for (size_t i = 0; i < devs.size(); ++i) {
            const auto & d = devs[i];
            kpi.dev_budgets.push_back(d.effective_budget);
            kpi.dev_bw.push_back(std::max<uint64_t>(1ull, d.bw_score));
        }
    }

    uint64_t sum_budgets  = 0;
    uint64_t sum_other_ws = 0;
    for (size_t i = 0; i < kpi.dev_budgets.size(); ++i) {
        sum_budgets = kv_stream_add_sat(sum_budgets, kpi.dev_budgets[i]);
        if (i > 0) {
            sum_other_ws = kv_stream_add_sat(sum_other_ws, kpi.dev_fixed[i]);
        }
    }
    kpi.gpu0_budget  = kpi.dev_budgets.empty() ? 0ull : kpi.dev_budgets[0];
    // Keep kpi.gpu0_fixed as the unadjusted base charge so candidate_gpu0_fixed() never double-adds
    // mixed batch extra workspace margin across candidate rings or ordinary fallback.
    kpi.gpu0_fixed   = gpu0_fixed;
    kpi.sum_budgets  = sum_budgets;
    kpi.sum_other_ws = sum_other_ws;
}

struct kv_stream_plan_result {
    bool         enable           = false;
    int64_t      resident_rows    = 0;
    bool         idx_host         = false;
    bool         full_kv_fits     = true;
    bool         suggest_off_hint = false;
    const char * reason           = "off";
    uint64_t     saved_vram_bytes = 0;
    uint64_t     ram_bytes        = 0;
};

struct kv_stream_preflight_state {
    bool     fits                = false;
    bool     any_offload         = false;
    bool     mixed_active        = false;
    uint64_t uncapped_free_exp   = 0;
    uint64_t usable_exp_pool     = 0;
};

inline const char * kv_stream_startup_hint(const kv_stream_plan_result & r) {
    if (!r.enable || !r.suggest_off_hint) {
        return nullptr;
    }
    return "nemochonk: hint: full KV fits in VRAM; pass --kv-streaming off to prioritize faster "
           "long-prompt prefill over extra VRAM expert slots";
}

namespace detail {

inline kv_stream_preflight_state preflight_kv_placement(const kv_stream_plan_input & in,
                                                        uint64_t                     kv_layer_b,
                                                        uint64_t                     saved_per_layer,
                                                        uint64_t                     mtp_layer_b = 0) {
    if (!mtp_layer_b) { mtp_layer_b = kv_layer_b; }
    const uint64_t mtp_full = kv_stream_full_layer_bytes(in, true);
    const uint64_t mtp_saved = in.kv_cfg.extended() ? (mtp_full > mtp_layer_b ? mtp_full - mtp_layer_b : 0)
                                                     : saved_per_layer;
    kv_stream_preflight_state st;
    const bool has_caps       = (in.expert_cache_mib >= 0 || in.exp_vram_pct >= 0);
    const bool force_offload  = in.force_offload || has_caps;

    if ((!in.dev_budgets.empty() || !in.mixed_devs.empty()) && !in.layer_mand_base.empty()) {
        const size_t n_layer = in.layer_mand_base.size();

        std::vector<uint64_t> mand_cost(n_layer, 0);
        std::vector<uint64_t> full_cost(n_layer, 0);
        uint64_t total_mand_cost = 0;
        uint64_t total_full_cost = in.mtp ? in.mtp_exp_bytes : 0ull;
        for (size_t il = 0; il < n_layer; ++il) {
            const bool     is_sp = (il < in.layer_is_sparse.size()) ? (in.layer_is_sparse[il] != 0) : false;
            const uint64_t exp_b = (il < in.layer_exp_bytes.size()) ? in.layer_exp_bytes[il] : 0ull;
            mand_cost[il]        = kv_stream_add_sat(in.layer_mand_base[il], is_sp ? kv_layer_b : 0ull);
            full_cost[il]        = kv_stream_add_sat(mand_cost[il], exp_b);
            total_mand_cost      = kv_stream_add_sat(total_mand_cost, mand_cost[il]);
            total_full_cost      = kv_stream_add_sat(total_full_cost, full_cost[il]);
        }

        std::vector<uint64_t> eff_budgets;
        std::vector<uint64_t> eff_fixed;
        std::vector<uint64_t> eff_bw;

        if (!in.mixed_devs.empty()) {
            const uint64_t                     g0_fixed_cand = candidate_gpu0_fixed(in, mtp_layer_b, mtp_saved);
            const mixed_plan_with_batch_result mp            = plan_mixed_for_kv(in, mtp_layer_b, mtp_saved, mand_cost);
            const mixed_plan_result &          mplan         = mp.plan;
            const mixed_model_costs &          mc            = mp.effective_costs;
            if (mplan.active) {
                st.mixed_active = true;
                const size_t   n_leads     = mplan.lead_indices.size();
                const size_t   n_dev       = n_leads + 1;
                const uint64_t lead0_fixed = kv_stream_add_sat(
                    kv_stream_add_sat(mc.global_bytes, mc.ws_margin_0),
                    mc.mtp ? kv_stream_add_sat(mc.mtp_mand_bytes, mc.mtp_kv_bytes) : 0ull);
                eff_budgets.reserve(n_dev);
                eff_fixed.reserve(n_dev);
                eff_bw.reserve(n_dev);
                for (size_t i = 0; i < n_leads; ++i) {
                    const auto & d = in.mixed_devs[static_cast<size_t>(mplan.lead_indices[i])];
                    eff_budgets.push_back(d.effective_budget);
                    eff_fixed.push_back(i == 0 ? lead0_fixed : mc.ws_margin_n);
                    eff_bw.push_back(std::max<uint64_t>(1ull, d.bw_score));
                }
                const auto & dh = in.mixed_devs[static_cast<size_t>(mplan.helper_index)];
                eff_budgets.push_back(dh.effective_budget);
                eff_fixed.push_back(mc.helper_ws_margin);
                eff_bw.push_back(std::max<uint64_t>(1ull, dh.bw_score));

                std::vector<uint64_t> vram_exp_rem(n_dev, 0);
                for (size_t d = 0; d < n_dev; ++d) {
                    if (d == 0 && eff_fixed[d] > eff_budgets[d]) {
                        return st;  // fits = false
                    }
                    vram_exp_rem[d] = eff_budgets[d] > eff_fixed[d] ? (eff_budgets[d] - eff_fixed[d]) : 0ull;
                }
                for (size_t il = 0; il < n_layer; ++il) {
                    const size_t d = (mplan.layer_lead_slot[il] >= 0)
                                         ? static_cast<size_t>(mplan.layer_lead_slot[il])
                                         : n_leads;
                    if (d >= n_dev || vram_exp_rem[d] < mand_cost[il]) {
                        return st;  // fits = false
                    }
                    vram_exp_rem[d] -= mand_cost[il];
                }
                uint64_t sum_rem = 0;
                for (uint64_t v : vram_exp_rem) {
                    sum_rem = kv_stream_add_sat(sum_rem, v);
                }
                uint64_t gpu_exp_bytes = 0;
                for (size_t il = 0; il < n_layer; ++il) {
                    const uint64_t covered =
                        static_cast<uint64_t>(mplan.layer_lead_exp[il]) +
                        static_cast<uint64_t>(mplan.layer_helper_exp[il]);
                    gpu_exp_bytes = kv_stream_add_sat(gpu_exp_bytes, kv_stream_mul_sat(covered, mc.layer_pair_bytes[il]));
                }
                if (mc.mtp && mc.mtp_pair_bytes > 0) {
                    const uint64_t covered =
                        static_cast<uint64_t>(mplan.mtp_lead_exp) +
                        static_cast<uint64_t>(mplan.mtp_helper_exp);
                    gpu_exp_bytes = kv_stream_add_sat(gpu_exp_bytes, kv_stream_mul_sat(covered, mc.mtp_pair_bytes));
                }
                const bool mtp_overflow =
                    mc.mtp && mc.mtp_pair_bytes > 0 &&
                    (static_cast<uint64_t>(mplan.mtp_lead_exp) + static_cast<uint64_t>(mplan.mtp_helper_exp) <
                     static_cast<uint64_t>(mc.n_exp));
                st.fits              = true;
                st.uncapped_free_exp = sum_rem;
                st.usable_exp_pool   = std::min(gpu_exp_bytes, in.total_exp_bytes > 0 ? in.total_exp_bytes : gpu_exp_bytes);
                st.any_offload       = (mplan.total_overflow_exp > 0) || mtp_overflow;
                return st;
            }

            // Mixed planner returned active == false: keep ordinary device order and ordinary margins.
            st.mixed_active = false;
            eff_budgets.reserve(in.mixed_devs.size());
            eff_fixed.reserve(in.mixed_devs.size());
            eff_bw.reserve(in.mixed_devs.size());
            for (size_t d = 0; d < in.mixed_devs.size(); ++d) {
                eff_budgets.push_back(in.mixed_devs[d].effective_budget);
                eff_fixed.push_back(d == 0 ? g0_fixed_cand : in.ws_margin_n);
                eff_bw.push_back(std::max<uint64_t>(1ull, in.mixed_devs[d].bw_score));
            }
        } else {
            st.mixed_active = in.has_mixed_pair;
            eff_budgets     = in.dev_budgets;
            eff_fixed.resize(eff_budgets.size(), 0ull);
            eff_bw.resize(eff_budgets.size(), 1ull);
            for (size_t d = 0; d < eff_budgets.size(); ++d) {
                uint64_t fixed_d = (d < in.dev_fixed.size()) ? in.dev_fixed[d] : (d == 0 ? in.gpu0_fixed : 0ull);
                if (d == 0 && in.mtp) {
                    fixed_d = fixed_d > mtp_saved ? (fixed_d - mtp_saved) : 0ull;
                }
                eff_fixed[d] = fixed_d;
                if (d < in.dev_bw.size() && in.dev_bw[d] > 0) {
                    eff_bw[d] = in.dev_bw[d];
                }
            }
        }

        const size_t n_dev = eff_budgets.size();
        std::vector<uint64_t> avail(n_dev, 0);
        uint64_t total_avail = 0;
        for (size_t d = 0; d < n_dev; ++d) {
            if (eff_fixed[d] > eff_budgets[d]) {
                return st;  // fits = false
            }
            avail[d]    = eff_budgets[d] - eff_fixed[d];
            total_avail = kv_stream_add_sat(total_avail, avail[d]);
        }

        std::vector<size_t> layer_dev(n_layer, 0);
        if (!in.layer_counts.empty()) {
            size_t il = 0;
            for (size_t d = 0; d < n_dev && il < n_layer; ++d) {
                int cnt = d < in.layer_counts.size() ? in.layer_counts[d] : 0;
                if (d + 1 == n_dev) {
                    cnt = static_cast<int>(n_layer - il);
                }
                for (int k = 0; k < cnt && il < n_layer; ++k) {
                    layer_dev[il++] = d;
                }
            }
            while (il < n_layer) {
                layer_dev[il++] = n_dev - 1;
            }
        } else {
            if (total_avail < total_mand_cost) {
                return st;
            }
            const bool                  fit_all    = !force_offload && (total_avail >= total_full_cost);
            const std::vector<uint64_t> & cost_vec = fit_all ? full_cost : mand_cost;
            const uint64_t              total_cost = fit_all ? total_full_cost : total_mand_cost;

            std::vector<uint64_t> cap = avail;
            if (fit_all && in.mtp) {
                cap[0] = cap[0] > in.mtp_exp_bytes ? (cap[0] - in.mtp_exp_bytes) : 0ull;
            }

            std::vector<uint64_t> target(n_dev, 0);
            if (fit_all) {
                uint64_t rem_cost = 0;
                for (size_t il = 0; il < n_layer; ++il) {
                    rem_cost = kv_stream_add_sat(rem_cost, cost_vec[il]);
                }
                std::vector<bool> done(n_dev, false);
                while (rem_cost > 0) {
                    uint64_t sum_bw = 0;
                    for (size_t d = 0; d < n_dev; ++d) {
                        if (!done[d]) {
                            sum_bw = kv_stream_add_sat(sum_bw, eff_bw[d]);
                        }
                    }
                    if (sum_bw == 0) {
                        break;
                    }
                    bool any_capped = false;
                    for (size_t d = 0; d < n_dev; ++d) {
                        if (done[d]) {
                            continue;
                        }
                        const uint64_t share = kv_stream_mul_div(rem_cost, eff_bw[d], sum_bw);
                        if (kv_stream_add_sat(target[d], share) >= cap[d]) {
                            const uint64_t room = cap[d] > target[d] ? (cap[d] - target[d]) : 0ull;
                            rem_cost = rem_cost > room ? (rem_cost - room) : 0ull;
                            target[d] = cap[d];
                            done[d] = true;
                            any_capped = true;
                        }
                    }
                    if (!any_capped) {
                        for (size_t d = 0; d < n_dev; ++d) {
                            if (!done[d]) {
                                target[d] = kv_stream_add_sat(target[d], kv_stream_mul_div(rem_cost, eff_bw[d], sum_bw));
                            }
                        }
                        rem_cost = 0;
                    }
                }
            } else {
                for (size_t d = 0; d < n_dev; ++d) {
                    target[d] = kv_stream_mul_div(total_cost, avail[d], total_avail);
                }
            }

            std::vector<uint64_t> rem_layer_cost(n_layer + 1, 0);
            for (size_t il = n_layer; il-- > 0;) {
                rem_layer_cost[il] = kv_stream_add_sat(rem_layer_cost[il + 1], cost_vec[il]);
            }
            std::vector<uint64_t> rem_cap_after(n_dev, 0);
            if (n_dev >= 2) {
                for (size_t k = n_dev - 1; k-- > 0;) {
                    rem_cap_after[k] = kv_stream_add_sat(rem_cap_after[k + 1], cap[k + 1]);
                }
            }

            size_t   d        = 0;
            uint64_t cur_load = 0;
            for (size_t il = 0; il < n_layer; ++il) {
                while (d + 1 < n_dev &&
                       (kv_stream_add_sat(cur_load, cost_vec[il]) > cap[d] ||
                        (cur_load > 0 && kv_stream_add_sat(cur_load, cost_vec[il] / 2ull) > target[d] &&
                         rem_layer_cost[il] <= rem_cap_after[d]))) {
                    ++d;
                    cur_load = 0;
                }
                if (kv_stream_add_sat(cur_load, cost_vec[il]) > avail[d]) {
                    return st;  // fits = false
                }
                layer_dev[il] = d;
                cur_load      = kv_stream_add_sat(cur_load, cost_vec[il]);
            }
        }

        // Per-device mandatory verification & remaining expert budget (mirrors nc_gpu_backend.cu).
        std::vector<uint64_t> vram_exp_rem = avail;
        std::vector<uint64_t> dev_exp_total(n_dev, 0);
        for (size_t il = 0; il < n_layer; ++il) {
            const size_t d = layer_dev[il];
            if (vram_exp_rem[d] < mand_cost[il]) {
                return st;  // fits = false
            }
            vram_exp_rem[d] -= mand_cost[il];
            const uint64_t exp_b = (il < in.layer_exp_bytes.size()) ? in.layer_exp_bytes[il] : 0ull;
            dev_exp_total[d]     = kv_stream_add_sat(dev_exp_total[d], exp_b);
        }
        if (in.mtp) {
            dev_exp_total[0] = kv_stream_add_sat(dev_exp_total[0], in.mtp_exp_bytes);
        }

        uint64_t sum_rem = 0;
        for (uint64_t v : vram_exp_rem) {
            sum_rem = kv_stream_add_sat(sum_rem, v);
        }
        st.uncapped_free_exp = sum_rem;

        std::vector<uint64_t> capped = vram_exp_rem;
        if (in.expert_cache_mib >= 0) {
            const uint64_t cap = kv_stream_mul_sat(static_cast<uint64_t>(in.expert_cache_mib), 1ull << 20);
            if (cap < sum_rem) {
                for (size_t d = 0; d < n_dev; ++d) {
                    capped[d] = sum_rem > 0 ? kv_stream_mul_div(cap, capped[d], sum_rem) : 0ull;
                }
            }
        }
        if (in.exp_vram_pct >= 0) {
            const uint64_t pct = static_cast<uint64_t>(std::min(in.exp_vram_pct, 100));
            for (size_t d = 0; d < n_dev; ++d) {
                const uint64_t pct_cap = kv_stream_mul_div(dev_exp_total[d], pct, 100ull);
                capped[d]              = std::min(capped[d], pct_cap);
            }
        }

        uint64_t usable_sum = 0;
        bool     offload    = false;
        for (size_t d = 0; d < n_dev; ++d) {
            const uint64_t usable_d = std::min(capped[d], dev_exp_total[d]);
            usable_sum              = kv_stream_add_sat(usable_sum, usable_d);
            if (usable_d < dev_exp_total[d]) {
                offload = true;
            }
        }
        st.fits            = true;
        st.usable_exp_pool = usable_sum;
        st.any_offload     = offload;
        return st;
    }

    // Aggregate fallback when per-device/per-layer vectors are not supplied.
    st.mixed_active = in.has_mixed_pair;
    const uint64_t new_g0 =
        in.gpu0_fixed > (in.mtp ? mtp_saved : 0ull) ? (in.gpu0_fixed - (in.mtp ? mtp_saved : 0ull)) : 0ull;
    const uint64_t trunk_saved = kv_stream_mul_sat(saved_per_layer, in.n_sparse_trunk);
    const uint64_t new_mand    = in.total_mand_est > trunk_saved ? (in.total_mand_est - trunk_saved) : 0ull;
    const uint64_t fixed_sum   = kv_stream_add_sat(new_g0, in.sum_other_ws);
    if (new_g0 > in.gpu0_budget || fixed_sum > in.sum_budgets) {
        return st;
    }
    const uint64_t sum_avail_layers = in.sum_budgets - fixed_sum;
    if (new_mand > sum_avail_layers) {
        return st;
    }
    const uint64_t free_exp = sum_avail_layers - new_mand;
    uint64_t       capped   = free_exp;
    if (in.expert_cache_mib >= 0) {
        const uint64_t cap = kv_stream_mul_sat(static_cast<uint64_t>(in.expert_cache_mib), 1ull << 20);
        capped             = std::min(capped, cap);
    }
    if (in.exp_vram_pct >= 0) {
        const uint64_t pct     = static_cast<uint64_t>(std::min(in.exp_vram_pct, 100));
        const uint64_t pct_cap = kv_stream_mul_div(in.total_exp_bytes, pct, 100ull);
        capped                 = std::min(capped, pct_cap);
    }
    const uint64_t usable = std::min(capped, in.total_exp_bytes);
    st.fits               = true;
    st.uncapped_free_exp  = free_exp;
    st.usable_exp_pool    = usable;
    st.any_offload        = (usable < in.total_exp_bytes) || (force_offload && in.total_exp_bytes > 0);
    return st;
}

}  // namespace detail

inline kv_stream_plan_result plan_kv_streaming(const kv_stream_plan_input & in) {
    kv_stream_plan_result out;
    const uint64_t n_kv_layers = kv_stream_add_sat(in.n_sparse_trunk, in.mtp ? 1ull : 0ull);
    if (n_kv_layers == 0 || in.kv_stream_req == 0) {
        return out;
    }

    const uint64_t kv_full_k_b     = kv_stream_buf_bytes(in.n_ctx, in.d_k, in.kv_mode, in.kv_auto, in.kv_switch);
    const uint64_t kv_full_v_b     = kv_stream_buf_bytes(in.n_ctx, in.d_v, in.kv_mode, in.kv_auto, in.kv_switch);
    const uint64_t kv_full_i_b     = kv_stream_idx_buf_bytes(in.n_ctx, in.d_idx, in.kv_mode, in.kv_auto);
    const uint64_t kv_full_layer_b = kv_stream_full_layer_bytes(in);

    auto kv_vram_per_layer = [&](int64_t R, bool idx_host, bool mtp = false) -> uint64_t {
        if (!mtp && in.kv_cfg.extended()) {
            const auto b = in.kv_cfg.bytes(R, in.ring_rows);
            return kv_stream_mul_sat(b.total() - b.index + (idx_host ? 0 : kv_full_i_b), in.n_seq_max);
        }
        const uint64_t k_b = kv_stream_buf_bytes(R, in.d_k, in.kv_mode, in.kv_auto, in.kv_switch);
        const uint64_t v_b = kv_stream_buf_bytes(R, in.d_v, in.kv_mode, in.kv_auto, in.kv_switch);
        const uint64_t i_b = idx_host ? 0ull : kv_full_i_b;
        return kv_stream_mul_sat(kv_stream_add_sat(kv_stream_add_sat(k_b, v_b), i_b),
                                 static_cast<uint64_t>(in.n_seq_max));
    };
    auto kv_ram_total = [&](bool idx_host) -> uint64_t {
        const uint64_t i_b = idx_host ? kv_full_i_b : 0ull;
        const uint64_t plain = kv_stream_add_sat(kv_stream_add_sat(kv_full_k_b, kv_full_v_b), i_b);
        uint64_t trunk = plain;
        if (in.kv_cfg.packed()) {
            const auto b = in.kv_cfg.bytes(in.n_ctx, 0);
            trunk = b.k + b.v + i_b;
        }
        return kv_stream_mul_sat(kv_stream_add_sat(kv_stream_mul_sat(trunk, in.n_sparse_trunk),
                                                  in.mtp ? plain : 0), in.n_seq_max);
    };
    const auto mtp_full = kv_stream_full_layer_bytes(in, true);
    int64_t requested = in.kv_resident_req;
    if (in.kv_cfg.packed() && requested > 0 && requested < in.n_ctx) {
        requested = (requested + 127) / 128 * 128;
    }

    // Preflight full-KV resident placement with actual mixed planner / per-device budgets & split.
    const kv_stream_preflight_state resident_pf   = detail::preflight_kv_placement(in, kv_full_layer_b, 0ull, mtp_full);
    const bool                      mand_overflow = !resident_pf.fits;
    out.full_kv_fits                              = resident_pf.fits;

    const bool need_cpu_offload = !in.all_integrated && !resident_pf.mixed_active && resident_pf.any_offload;

    auto fill_enable = [&](int64_t R, bool idx_host, const char * reason, bool hint) {
        const uint64_t new_l   = kv_vram_per_layer(R, idx_host);
        const uint64_t saved_l = kv_full_layer_b > new_l ? (kv_full_layer_b - new_l) : 0ull;
        out.enable             = true;
        out.resident_rows      = R;
        out.idx_host           = idx_host;
        out.suggest_off_hint   = hint && out.full_kv_fits;
        out.reason             = reason;
        const uint64_t mtp_new = kv_vram_per_layer(R, idx_host, true);
        out.saved_vram_bytes = kv_stream_add_sat(kv_stream_mul_sat(saved_l, in.n_sparse_trunk),
                                                 in.mtp && mtp_full > mtp_new ? mtp_full - mtp_new : 0);
        out.ram_bytes          = kv_ram_total(idx_host);
    };

    if (in.kv_stream_req == 1) {
        const int64_t R = requested > 0 ? requested : 32768;
        if (in.n_ctx > R) {
            bool idx_host = in.force_idx_host;
            if (mand_overflow && !idx_host) {
                const uint64_t new_l_vram = kv_vram_per_layer(R, false);
                const uint64_t saved_l    = kv_full_layer_b > new_l_vram ? (kv_full_layer_b - new_l_vram) : 0ull;
                const auto     cand_pf    = detail::preflight_kv_placement(in, new_l_vram, saved_l, kv_vram_per_layer(R, false, true));
                if (!cand_pf.fits) {
                    idx_host = true;
                }
            }
            fill_enable(R, idx_host, "explicit", false);
        }
        return out;
    }

    // Auto mode (never auto-enable on unified-memory APUs where VRAM and RAM are the same pool).
    if (in.kv_stream_req < 0 && !in.all_integrated) {
        std::vector<int64_t> cands;
        if (requested > 0) {
            if (in.n_ctx > requested) {
                cands.push_back(requested);
            }
        } else {
            for (int64_t r : {32768LL, 16384LL, 8192LL, 4096LL}) {
                if (in.n_ctx > r) {
                    cands.push_back(r);
                }
            }
        }
        if (cands.empty()) {
            return out;
        }

        if (mand_overflow) {
            // Trigger A: resident per-card placement failed -> evaluate host-budgeted auto-fit candidates
            // using the exact same per-card placement preflight before any expert-gain threshold.
            for (int ih = 0; ih < 2; ++ih) {
                const bool     idx_h    = (ih == 1);
                const uint64_t ram_need = kv_ram_total(idx_h);
                if (ram_need > in.host_kv_cap) {
                    continue;
                }
                for (int64_t R : cands) {
                    const uint64_t new_l   = kv_vram_per_layer(R, idx_h);
                    const uint64_t saved_l = kv_full_layer_b > new_l ? (kv_full_layer_b - new_l) : 0ull;
                    const auto     cand_pf = detail::preflight_kv_placement(in, new_l, saved_l, kv_vram_per_layer(R, idx_h, true));
                    if (cand_pf.fits) {
                        fill_enable(R, idx_h, "auto-fit", false);
                        return out;
                    }
                }
            }
        } else if (need_cpu_offload && in.total_exp_bytes > 0) {
            // Trigger B: resident per-card placement succeeded and CPU expert offload is active.
            // Compare actual usable (capped) expert pools before vs after streaming.
            const int64_t  R           = cands[0];
            const uint64_t before_pool = resident_pf.usable_exp_pool;
            if (before_pool >= in.total_exp_bytes) {
                return out;
            }
            const uint64_t idx_tot =
                kv_stream_mul_sat(kv_stream_mul_sat(kv_full_i_b, static_cast<uint64_t>(in.n_seq_max)), n_kv_layers);
            bool idx_h =
                (idx_tot >= (512ull << 20)) && (resident_pf.uncapped_free_exp < kv_stream_mul_sat(idx_tot, 3ull));
            if (idx_h && kv_ram_total(true) > in.host_kv_cap) {
                idx_h = false;
            }
            const uint64_t ram_need = kv_ram_total(idx_h);
            if (ram_need > in.host_kv_cap) {
                return out;
            }
            const uint64_t new_l   = kv_vram_per_layer(R, idx_h);
            const uint64_t saved_l = kv_full_layer_b > new_l ? (kv_full_layer_b - new_l) : 0ull;
            const auto     cand_pf = detail::preflight_kv_placement(in, new_l, saved_l, kv_vram_per_layer(R, idx_h, true));
            if (!cand_pf.fits) {
                return out;
            }
            const uint64_t after_pool = cand_pf.usable_exp_pool;
            const uint64_t effective_exp_gain =
                after_pool > before_pool ? (after_pool - before_pool) : 0ull;
            const bool enough_abs_gain   = effective_exp_gain >= kKvStreamAutoMinGainBytes;
            const bool enough_total_frac = kv_stream_ge_fraction(
                effective_exp_gain, in.total_exp_bytes, kKvStreamAutoMinTotalExpNum, kKvStreamAutoMinTotalExpDen);
            const bool enough_pool_grow  = kv_stream_ge_fraction(
                effective_exp_gain, before_pool, kKvStreamAutoMinPoolGrowNum, kKvStreamAutoMinPoolGrowDen);
            if (enough_abs_gain && enough_total_frac && enough_pool_grow) {
                fill_enable(R, idx_h, "auto-offload", true);
            }
        }
    }

    return out;
}

}  // namespace nc
