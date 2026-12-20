// Project Maya - nemochonk
//
// Hardware-adaptive mixed-GPU planner for unified-memory APU + discrete GPU(s) topologies.
// Pure C++ (no CUDA/HIP runtime dependency) so unit tests can verify every hardware layout
// (APU alone, discrete alone, 1 discrete + APU, N discrete + APU, small discrete hybrid,
// Linux shared-RAM APU, Windows carve-out commit-clamped APU) deterministically.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace nc {

enum class helper_policy : uint8_t {
    auto_mode,     // activate automatically when >= 1 discrete GPU and >= 1 integrated GPU are present
    off,           // disabled (keep stock single-GPU / TP / pipeline behaviour)
    explicit_dev,  // user explicitly named a visible runtime device ordinal as helper
};

struct mixed_device_desc {
    int         runtime_id       = 0;
    bool        integrated       = false;
    uint64_t    bw_score         = 1;     // mem_clk_khz * bus_width_bits (or CU fallback)
    uint64_t    free_bytes       = 0;     // raw device-reported free memory
    uint64_t    total_bytes      = 0;     // raw device-reported total memory
    uint64_t    effective_budget = 0;     // safe usable bytes after reserve & host RAM/commit clamp
    std::string name;
};

struct mixed_model_costs {
    uint32_t              n_layer          = 0;
    uint32_t              n_exp            = 0;
    uint64_t              global_bytes     = 0;  // token_embd + output + norms
    uint64_t              ws_margin_0      = 0;  // workspace + verify-window + allocator margin on lead 0
    uint64_t              ws_margin_n      = 0;  // workspace + verify-window + allocator margin on lead >0
    uint64_t              helper_ws_margin = 0;  // workspace + exchange margin on helper
    bool                  mtp              = false;
    uint64_t              mtp_mand_bytes   = 0;
    uint64_t              mtp_exp_bytes    = 0;
    uint64_t              mtp_kv_bytes     = 0;
    uint64_t              mtp_pair_bytes   = 0;  // 0 if MTP is not MoE
    std::vector<uint64_t> layer_mand_cost;       // [n_layer] non-expert weights + GDP/KV state
    std::vector<uint64_t> layer_exp_bytes;       // [n_layer] total routed expert bytes (0 if non-MoE)
    std::vector<uint64_t> layer_pair_bytes;      // [n_layer] up+down bytes per single expert (0 if non-MoE)
};

struct mixed_plan_options {
    helper_policy policy                  = helper_policy::auto_mode;
    int           explicit_helper_runtime = -1;
    bool          explicit_layer_split    = false;
    int           lead_exp_pct            = -1;  // -1: auto (fill spare lead VRAM), 0..100: cap %
    int           mtp_lead_exp_pct        = -1;  // the same cap for the MTP block alone (-1: lead_exp_pct decides)
    int           mtp_pool_exp_pct        = -1;  // plan_tp_mixed: cap % of the MTP block's experts in the helper's pool
    int64_t       expert_cache_mib        = -1;  // -1: auto, >=0: MiB cap across leads
};

struct mixed_plan_result {
    bool                  active                = false;
    bool                  hybrid_tail_on_helper = false;
    std::vector<int>      lead_indices;          // indices into input devs vector (ordered best lead first)
    int                   helper_index          = -1;  // index into input devs vector
    std::vector<int>      layer_lead_slot;       // [n_layer]: 0..lead_indices.size()-1, or -1 if on helper (hybrid)
    std::vector<uint32_t> layer_lead_exp;        // [n_layer]: routed experts resident on that layer's lead GPU
    std::vector<uint32_t> layer_helper_exp;      // [n_layer]: routed experts resident on helper GPU
    uint32_t              mtp_lead_exp          = 0;
    uint32_t              mtp_helper_exp        = 0;
    uint64_t              total_lead_exp        = 0;
    uint64_t              total_helper_exp      = 0;
    uint64_t              total_overflow_exp    = 0;
    std::string           reason;
};

// Overflow-safe (a * b) / c for uint64_t without relying on GNU __uint128_t (MSVC-safe).
inline uint64_t mul_div_u64(uint64_t a, uint64_t b, uint64_t c) {
    if (c == 0 || a == 0 || b == 0) { return 0; }
    if (a <= UINT64_MAX / b) { return (a * b) / c; }
    const double ratio = static_cast<double>(b) / static_cast<double>(c);
    return static_cast<uint64_t>(static_cast<double>(a) * ratio);
}

// Safe usable memory budget for a device:
// - Discrete GPU: dev_free - reserve
// - Integrated / unified-memory APU: min(dev_free - reserve, host_avail - os_headroom)
//   where os_headroom = max(8 GiB, 10% of host_total) for PCs with >= 16 GiB RAM (or 25% on tiny test hosts).
//   On Linux pass host_avail = MemAvailable, host_total = MemTotal.
//   On Windows pass host_avail = min(AvailPhys, AvailPageFile) (commit room), host_total = TotalPhys.
inline uint64_t compute_device_budget(bool integrated, uint64_t dev_free, uint64_t reserve,
                                      uint64_t host_avail, uint64_t host_total) {
    const uint64_t dev_budget = dev_free > reserve ? (dev_free - reserve) : 0ull;
    if (!integrated || host_total == 0) {
        return dev_budget;
    }
    const uint64_t os_headroom = (host_total >= (16ull << 30))
                                     ? std::max<uint64_t>(8ull << 30, host_total / 10ull)
                                     : (host_total / 4ull);
    const uint64_t host_safe = host_avail > os_headroom ? (host_avail - os_headroom) : 0ull;
    return std::min(dev_budget, host_safe);
}

// Rank expert indices [0..n_exp-1] by descending hit count (stable tie-break by index).
// If hits is empty or size != n_exp, returns identity order 0..n_exp-1.
inline std::vector<uint32_t> rank_experts_by_hits(uint32_t n_exp, const std::vector<uint64_t> & hits) {
    std::vector<uint32_t> order(n_exp);
    for (uint32_t e = 0; e < n_exp; ++e) {
        order[e] = e;
    }
    if (hits.size() == n_exp) {
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return hits[a] > hits[b];
        });
    }
    return order;
}

// Who leads and who helps: the explicitly named helper, or the largest-budget unified-memory GPU beside the discrete
// ones.  The leads come back best first (bandwidth score, then budget).  False (and why) when the devices are no
// lead + helper set.  plan_mixed_devices starts with this; a layout that places the layers itself (tensor-parallel
// leads, plan_tp_mixed) takes only this from it.
inline bool pick_mixed_roles(const std::vector<mixed_device_desc> & devs, const mixed_plan_options & opt,
                             std::vector<int> & leads, int & helper_idx, std::string & reason) {
    helper_idx = -1;
    leads.clear();
    if (opt.policy == helper_policy::explicit_dev) {
        for (size_t i = 0; i < devs.size(); ++i) {
            if (devs[i].runtime_id == opt.explicit_helper_runtime) {
                helper_idx = (int) i;
            } else {
                leads.push_back((int) i);
            }
        }
        if (helper_idx < 0 || leads.empty()) {
            reason = "explicit helper device not found among selected GPUs or no lead left";
            return false;
        }
    } else {
        std::vector<int> disc, apus;
        for (size_t i = 0; i < devs.size(); ++i) {
            if (devs[i].integrated) {
                apus.push_back((int) i);
            } else {
                disc.push_back((int) i);
            }
        }
        if (disc.empty() || apus.empty()) {
            reason = "homogeneous devices (no discrete + unified-memory pair)";
            return false;
        }
        // Largest-budget APU becomes the unified-memory expert helper; discrete GPUs become leads.
        std::stable_sort(apus.begin(), apus.end(), [&](int a, int b) {
            return devs[(size_t) a].effective_budget > devs[(size_t) b].effective_budget;
        });
        helper_idx = apus[0];
        leads      = disc;
    }

    // Order lead GPUs by descending bandwidth score, then descending budget.
    std::stable_sort(leads.begin(), leads.end(), [&](int a, int b) {
        const auto & da = devs[(size_t) a];
        const auto & db = devs[(size_t) b];
        if (da.bw_score != db.bw_score) {
            return da.bw_score > db.bw_score;
        }
        return da.effective_budget > db.effective_budget;
    });
    return true;
}

inline mixed_plan_result plan_mixed_devices(const std::vector<mixed_device_desc> & devs,
                                            const mixed_model_costs &              mc,
                                            const mixed_plan_options &             opt) {
    mixed_plan_result res;
    if (devs.size() < 2 || mc.n_layer == 0 || opt.policy == helper_policy::off || opt.explicit_layer_split) {
        res.reason = "not applicable (single device, disabled, or explicit layer split)";
        return res;
    }

    int helper_idx = -1;
    std::vector<int> leads;
    if (!pick_mixed_roles(devs, opt, leads, helper_idx, res.reason)) {
        return res;
    }

    const uint64_t lead0_fixed = mc.global_bytes + mc.ws_margin_0 + (mc.mtp ? (mc.mtp_mand_bytes + mc.mtp_kv_bytes) : 0ull);
    const auto &   d0          = devs[(size_t) leads[0]];
    if (d0.effective_budget <= lead0_fixed) {
        res.reason = "primary discrete GPU lacks free VRAM for globals/MTP/workspace";
        return res;
    }

    const size_t n_leads = leads.size();
    std::vector<uint64_t> lead_avail(n_leads, 0);
    uint64_t total_lead_avail = 0;
    for (size_t i = 0; i < n_leads; ++i) {
        const uint64_t fixed = (i == 0) ? lead0_fixed : mc.ws_margin_n;
        const uint64_t bud   = devs[(size_t) leads[i]].effective_budget;
        lead_avail[i]        = bud > fixed ? (bud - fixed) : 0ull;
        total_lead_avail    += lead_avail[i];
    }

    uint64_t total_mand_cost = 0;
    for (uint32_t il = 0; il < mc.n_layer; ++il) {
        total_mand_cost += mc.layer_mand_cost[il];
    }

    const uint64_t helper_bud = devs[(size_t) helper_idx].effective_budget;
    if (helper_bud <= mc.helper_ws_margin) {
        res.reason = "helper GPU has no free memory after workspace margin";
        return res;
    }
    uint64_t helper_avail = helper_bud - mc.helper_ws_margin;

    res.lead_indices = leads;
    res.helper_index = helper_idx;
    res.layer_lead_slot.assign(mc.n_layer, 0);
    res.layer_lead_exp.assign(mc.n_layer, 0);
    res.layer_helper_exp.assign(mc.n_layer, 0);

    std::vector<uint64_t> lead_rem = lead_avail;

    if (total_lead_avail >= total_mand_cost) {
        // Case 2a: All trunk mandatory weights + KV fit across the discrete lead GPU(s).
        if (n_leads == 1) {
            for (uint32_t il = 0; il < mc.n_layer; ++il) {
                res.layer_lead_slot[il] = 0;
                lead_rem[0] -= mc.layer_mand_cost[il];
            }
        } else {
            // Bandwidth-weighted split of mandatory layer costs across discrete leads, capped by each lead's avail.
            std::vector<uint64_t> target(n_leads, 0);
            uint64_t rem_cost = total_mand_cost;
            std::vector<bool> done(n_leads, false);
            while (rem_cost > 0) {
                uint64_t sum_bw = 0;
                for (size_t i = 0; i < n_leads; ++i) {
                    if (!done[i]) {
                        sum_bw += std::max<uint64_t>(1, devs[(size_t) leads[i]].bw_score);
                    }
                }
                if (sum_bw == 0) { break; }
                bool any_capped = false;
                for (size_t i = 0; i < n_leads; ++i) {
                    if (done[i]) { continue; }
                    const uint64_t bw = std::max<uint64_t>(1, devs[(size_t) leads[i]].bw_score);
                    const uint64_t share = mul_div_u64(rem_cost, bw, sum_bw);
                    if (target[i] + share >= lead_avail[i]) {
                        rem_cost -= (lead_avail[i] - target[i]);
                        target[i] = lead_avail[i];
                        done[i]   = true;
                        any_capped = true;
                    }
                }
                if (!any_capped) {
                    for (size_t i = 0; i < n_leads; ++i) {
                        if (!done[i]) {
                            const uint64_t bw = std::max<uint64_t>(1, devs[(size_t) leads[i]].bw_score);
                            target[i] += mul_div_u64(rem_cost, bw, sum_bw);
                        }
                    }
                    rem_cost = 0;
                }
            }
            size_t cur = 0;
            uint64_t cur_load = 0;
            for (uint32_t il = 0; il < mc.n_layer; ++il) {
                while (cur + 1 < n_leads &&
                       (cur_load + mc.layer_mand_cost[il] > lead_avail[cur] ||
                        (cur_load > 0 && cur_load + mc.layer_mand_cost[il] / 2 > target[cur]))) {
                    ++cur;
                    cur_load = 0;
                }
                if (cur_load + mc.layer_mand_cost[il] > lead_avail[cur]) {
                    res.reason = "mandatory layers did not pack cleanly across discrete leads";
                    return res;
                }
                res.layer_lead_slot[il] = (int) cur;
                cur_load += mc.layer_mand_cost[il];
                lead_rem[cur] -= mc.layer_mand_cost[il];
            }
        }
    } else {
        // Case 2b: Hybrid Pipeline + Helper (small discrete GPU(s) hold front layers; helper holds tail layers
        // AND serves as expert helper for the discrete leads' layers).
        if (mc.layer_mand_cost[0] > lead_avail[0]) {
            res.reason = "primary discrete GPU cannot hold even layer 0 mandatory weights/KV";
            return res;
        }
        size_t cur = 0;
        uint32_t split_il = 0;
        for (uint32_t il = 0; il < mc.n_layer; ++il) {
            while (cur < n_leads && mc.layer_mand_cost[il] > lead_rem[cur]) {
                ++cur;
            }
            if (cur >= n_leads) {
                break;
            }
            res.layer_lead_slot[il] = (int) cur;
            lead_rem[cur] -= mc.layer_mand_cost[il];
            split_il = il + 1;
        }
        if (split_il == 0) {
            res.reason = "no layers fit on discrete leads";
            return res;
        }
        uint64_t tail_mand = 0;
        for (uint32_t il = split_il; il < mc.n_layer; ++il) {
            res.layer_lead_slot[il] = -1;
            tail_mand += mc.layer_mand_cost[il];
        }
        if (tail_mand > helper_avail) {
            res.reason = "helper GPU cannot hold hybrid tail mandatory layers";
            return res;
        }
        helper_avail -= tail_mand;
        res.hybrid_tail_on_helper = true;
    }

    // Optional --expert-cache MiB cap across leads
    if (opt.expert_cache_mib >= 0) {
        const uint64_t cap = (uint64_t) opt.expert_cache_mib << 20;
        uint64_t sum_rem = 0;
        for (uint64_t v : lead_rem) { sum_rem += v; }
        if (cap < sum_rem) {
            for (size_t i = 0; i < n_leads; ++i) {
                lead_rem[i] = sum_rem > 0 ? mul_div_u64(cap, lead_rem[i], sum_rem) : 0ull;
            }
        }
    }

    // 1. Prioritize MTP routed experts on Lead 0 (keeps MTP drafting 100% local on fast discrete GPU).
    if (mc.mtp && mc.mtp_pair_bytes > 0 && mc.n_exp > 0) {
        // (the MTP block runs once a drafted token, a trunk block every row: its own cap keeps lead 0's VRAM for the
        //  trunk without holding every block of every lead card to the same share)
        uint32_t cap_n = mc.n_exp;
        const int mtp_pct = opt.mtp_lead_exp_pct >= 0 ? opt.mtp_lead_exp_pct : opt.lead_exp_pct;
        if (mtp_pct >= 0) {
            cap_n = (uint32_t) ((uint64_t) mc.n_exp * (uint64_t) std::min(mtp_pct, 100) / 100ull);
        }
        const uint32_t fit = (uint32_t) std::min<uint64_t>(cap_n, lead_rem[0] / mc.mtp_pair_bytes);
        res.mtp_lead_exp   = fit;
        lead_rem[0]       -= (uint64_t) fit * mc.mtp_pair_bytes;
    }

    // 2. Distribute each lead's remaining VRAM EVENLY across all MoE layers assigned to that lead.
    for (size_t i = 0; i < n_leads; ++i) {
        std::vector<uint32_t> moe_ils;
        for (uint32_t il = 0; il < mc.n_layer; ++il) {
            if (res.layer_lead_slot[il] == (int) i && mc.layer_pair_bytes[il] > 0) {
                moe_ils.push_back(il);
            }
        }
        if (moe_ils.empty() || mc.n_exp == 0) { continue; }
        const uint64_t pb = mc.layer_pair_bytes[moe_ils[0]];
        uint32_t pct_cap = mc.n_exp;
        if (opt.lead_exp_pct >= 0) {
            pct_cap = (uint32_t) ((uint64_t) mc.n_exp * (uint64_t) opt.lead_exp_pct / 100ull);
        }
        const uint64_t total_slots = std::min<uint64_t>((uint64_t) moe_ils.size() * (uint64_t) pct_cap,
                                                        lead_rem[i] / pb);
        const uint32_t base_slots  = (uint32_t) (total_slots / (uint64_t) moe_ils.size());
        uint64_t       extra_slots = total_slots % (uint64_t) moe_ils.size();
        for (uint32_t il : moe_ils) {
            uint32_t take = base_slots + (extra_slots > 0 ? 1u : 0u);
            if (extra_slots > 0) { --extra_slots; }
            take = std::min(take, pct_cap);
            res.layer_lead_exp[il] = take;
            lead_rem[i] -= (uint64_t) take * mc.layer_pair_bytes[il];
        }
    }

    // 3. Place remaining routed experts into Helper's memory pool:
    //    - First any MTP routed experts that spilled from Lead 0
    if (mc.mtp && mc.mtp_pair_bytes > 0 && res.mtp_lead_exp < mc.n_exp) {
        const uint32_t need = mc.n_exp - res.mtp_lead_exp;
        const uint32_t take = (uint32_t) std::min<uint64_t>(need, helper_avail / mc.mtp_pair_bytes);
        res.mtp_helper_exp  = take;
        helper_avail       -= (uint64_t) take * mc.mtp_pair_bytes;
    }

    //    - Next all trunk MoE layers' remaining experts (evenly across layers needing helper slots)
    std::vector<uint32_t> helper_moe_ils;
    uint64_t total_helper_need_bytes = 0;
    for (uint32_t il = 0; il < mc.n_layer; ++il) {
        if (mc.layer_pair_bytes[il] == 0) { continue; }
        const uint32_t rem_e = mc.n_exp - res.layer_lead_exp[il];
        if (rem_e > 0) {
            helper_moe_ils.push_back(il);
            total_helper_need_bytes += (uint64_t) rem_e * mc.layer_pair_bytes[il];
        }
    }

    if (total_helper_need_bytes <= helper_avail) {
        // 100% of remaining routed experts fit in Helper (zero RAM/SSD fallback!)
        for (uint32_t il : helper_moe_ils) {
            const uint32_t rem_e = mc.n_exp - res.layer_lead_exp[il];
            res.layer_helper_exp[il] = rem_e;
            helper_avail -= (uint64_t) rem_e * mc.layer_pair_bytes[il];
        }
    } else if (!helper_moe_ils.empty()) {
        // Partial helper fit (e.g. small APU): distribute helper_avail evenly across layers needing overflow
        uint64_t rem_layers = helper_moe_ils.size();
        for (uint32_t il : helper_moe_ils) {
            const uint64_t pb    = mc.layer_pair_bytes[il];
            const uint32_t rem_e = mc.n_exp - res.layer_lead_exp[il];
            const uint64_t share = helper_avail / rem_layers;
            const uint32_t take  = (uint32_t) std::min<uint64_t>(rem_e, share / pb);
            res.layer_helper_exp[il] = take;
            helper_avail -= (uint64_t) take * pb;
            --rem_layers;
        }
    }

    // Tally trunk totals
    for (uint32_t il = 0; il < mc.n_layer; ++il) {
        if (mc.layer_pair_bytes[il] == 0) { continue; }
        res.total_lead_exp     += res.layer_lead_exp[il];
        res.total_helper_exp   += res.layer_helper_exp[il];
        const uint32_t covered  = res.layer_lead_exp[il] + res.layer_helper_exp[il];
        if (covered < mc.n_exp) {
            res.total_overflow_exp += (mc.n_exp - covered);
        }
    }

    // Only activate if helper actually holds something useful (or hybrid tail runs on helper)
    if (res.total_helper_exp == 0 && res.mtp_helper_exp == 0 && !res.hybrid_tail_on_helper) {
        res.reason = "all experts fit on discrete lead(s); helper not needed";
        return res;
    }

    res.active = true;
    res.reason = res.hybrid_tail_on_helper
                     ? "hybrid discrete lead + unified-memory helper (tail layers + offloaded experts)"
                     : "discrete lead(s) + unified-memory expert helper (all dense/KV/MTP on lead)";
    return res;
}

// ---- Tensor-parallel leads + helper (MAYA_NC_TP_MIXED) ----------------------------------------------------------
// Every lead card runs every block (the dense tensors sliced, nc_gpu_backend.cu's tensor-parallel layout), so a
// routed expert can sit on any lead card whatever the block.  What plan_mixed_devices decides a layer at a time for
// the one lead that owns the layer, this decides a layer at a time for every lead: how many whole experts each lead
// card holds, how many the helper's pool, and what is left to the RAM / NVMe tiers.

struct tp_mixed_plan_result {
    std::vector<std::vector<uint32_t>> lead_exp;      // [lead][n_layer]: routed experts on that lead card
    std::vector<uint32_t>              helper_exp;    // [n_layer]: routed experts in the helper's pool
    std::vector<uint32_t>              mtp_lead_exp;  // [lead]
    uint32_t                           mtp_helper_exp     = 0;
    uint64_t                           total_lead_exp     = 0;  // trunk blocks, all leads
    uint64_t                           total_helper_exp   = 0;  // trunk blocks
    uint64_t                           total_overflow_exp = 0;  // trunk blocks: neither a lead nor the helper's pool
};

// lead_free_bytes[i]: what lead i has left for experts once its slices, replicated tensors, state and workspace are
// taken.  helper_free_bytes: the helper's pool.  From mc: n_layer, n_exp, layer_pair_bytes, mtp, mtp_pair_bytes.
// From opt: lead_exp_pct / mtp_lead_exp_pct (the share of a block's experts on ALL leads together) and
// expert_cache_mib (a cap across the leads).  A block's lead share is dealt to the leads in equal parts, so that a
// token's experts split about evenly whichever card has more room; a card short of room holds fewer.
inline tp_mixed_plan_result plan_tp_mixed(const std::vector<uint64_t> & lead_free_bytes, uint64_t helper_free_bytes,
                                          const mixed_model_costs & mc, const mixed_plan_options & opt) {
    tp_mixed_plan_result res;
    const size_t n_leads = lead_free_bytes.size();
    res.lead_exp.assign(n_leads, std::vector<uint32_t>(mc.n_layer, 0));
    res.helper_exp.assign(mc.n_layer, 0);
    res.mtp_lead_exp.assign(n_leads, 0);
    if (n_leads == 0 || mc.n_layer == 0 || mc.n_exp == 0 || mc.layer_pair_bytes.size() != mc.n_layer) {
        return res;
    }

    std::vector<uint64_t> lead_rem = lead_free_bytes;
    if (opt.expert_cache_mib >= 0) {
        const uint64_t cap = (uint64_t) opt.expert_cache_mib << 20;
        uint64_t sum_rem = 0;
        for (uint64_t v : lead_rem) { sum_rem += v; }
        if (cap < sum_rem) {
            for (size_t i = 0; i < n_leads; ++i) {
                lead_rem[i] = mul_div_u64(cap, lead_rem[i], sum_rem);
            }
        }
    }
    // a block's share on the leads, in equal parts (the first leads take the odd ones)
    auto quota = [&](uint32_t share, size_t i) -> uint32_t {
        return share / (uint32_t) n_leads + (i < (size_t) (share % (uint32_t) n_leads) ? 1u : 0u);
    };
    auto pct_share = [&](int pct) -> uint32_t {
        if (pct < 0) { return mc.n_exp; }
        return (uint32_t) ((uint64_t) mc.n_exp * (uint64_t) std::min(pct, 100) / 100ull);
    };

    // 1. The MTP block first, as plan_mixed_devices does: a draft's experts stay on the discrete cards.
    const bool mtp_moe = mc.mtp && mc.mtp_pair_bytes > 0;
    uint32_t mtp_on_leads = 0;
    if (mtp_moe) {
        const uint32_t share = pct_share(opt.mtp_lead_exp_pct >= 0 ? opt.mtp_lead_exp_pct : opt.lead_exp_pct);
        for (size_t i = 0; i < n_leads; ++i) {
            const uint32_t fit = (uint32_t) std::min<uint64_t>(quota(share, i), lead_rem[i] / mc.mtp_pair_bytes);
            res.mtp_lead_exp[i] = fit;
            lead_rem[i]        -= (uint64_t) fit * mc.mtp_pair_bytes;
            mtp_on_leads       += fit;
        }
    }

    // 2. Each lead's remaining bytes evenly over every MoE block (a block's pair size may differ: bytes, not slots).
    std::vector<uint32_t> moe_ils;
    for (uint32_t il = 0; il < mc.n_layer; ++il) {
        if (mc.layer_pair_bytes[il] > 0) { moe_ils.push_back(il); }
    }
    const uint32_t trunk_share = pct_share(opt.lead_exp_pct);
    for (size_t i = 0; i < n_leads && !moe_ils.empty(); ++i) {
        const uint32_t q = quota(trunk_share, i);
        size_t left = moe_ils.size();
        for (uint32_t il : moe_ils) {
            const uint64_t pb   = mc.layer_pair_bytes[il];
            const uint32_t take = (uint32_t) std::min<uint64_t>(q, (lead_rem[i] / left) / pb);
            res.lead_exp[i][il] = take;
            lead_rem[i]        -= (uint64_t) take * pb;
            --left;
        }
        // (what the even shares left over: one more expert a block while it fits)
        for (uint32_t il : moe_ils) {
            const uint64_t pb = mc.layer_pair_bytes[il];
            if (res.lead_exp[i][il] < q && lead_rem[i] >= pb) {
                ++res.lead_exp[i][il];
                lead_rem[i] -= pb;
            }
        }
    }

    // 3. The helper's pool: the MTP block's spill, then the trunk blocks' rest evenly.  (mtp_pool_exp_pct: at most
    //    that share of the MTP block in the pool - its colder experts go to the tiers, the pool's bytes to the trunk)
    uint64_t helper_avail = helper_free_bytes;
    if (mtp_moe && mtp_on_leads < mc.n_exp) {
        uint32_t want = mc.n_exp - mtp_on_leads;
        if (opt.mtp_pool_exp_pct >= 0) { want = std::min(want, pct_share(opt.mtp_pool_exp_pct)); }
        const uint32_t take = (uint32_t) std::min<uint64_t>(want, helper_avail / mc.mtp_pair_bytes);
        res.mtp_helper_exp  = take;
        helper_avail       -= (uint64_t) take * mc.mtp_pair_bytes;
    }
    auto on_leads = [&](uint32_t il) -> uint32_t {
        uint32_t n = 0;
        for (size_t i = 0; i < n_leads; ++i) { n += res.lead_exp[i][il]; }
        return n;
    };
    size_t need_layers = 0;
    for (uint32_t il : moe_ils) {
        if (on_leads(il) < mc.n_exp) { ++need_layers; }
    }
    for (uint32_t il : moe_ils) {
        const uint32_t rem_e = mc.n_exp - on_leads(il);
        if (rem_e == 0) { continue; }
        const uint64_t pb   = mc.layer_pair_bytes[il];
        const uint32_t take = (uint32_t) std::min<uint64_t>(rem_e, (helper_avail / need_layers) / pb);
        res.helper_exp[il]  = take;
        helper_avail       -= (uint64_t) take * pb;
        --need_layers;
    }
    for (uint32_t il : moe_ils) {   // (the even shares' leftover, as on the leads)
        const uint64_t pb = mc.layer_pair_bytes[il];
        while (on_leads(il) + res.helper_exp[il] < mc.n_exp && helper_avail >= pb) {
            const uint32_t more = (uint32_t) std::min<uint64_t>(mc.n_exp - on_leads(il) - res.helper_exp[il],
                                                                helper_avail / pb);
            res.helper_exp[il] += more;
            helper_avail       -= (uint64_t) more * pb;
        }
    }

    for (uint32_t il : moe_ils) {
        const uint32_t nl = on_leads(il);
        res.total_lead_exp     += nl;
        res.total_helper_exp   += res.helper_exp[il];
        res.total_overflow_exp += mc.n_exp - nl - res.helper_exp[il];
    }
    return res;
}

// The hot experts of a block dealt to the lead cards by rank: rank 0 to lead 0, rank 1 to lead 1, ... a lead that
// has its count is passed over.  A contiguous split would put the hottest experts on one card and a token's work
// with them; dealt, each card computes about half of what a token picks.  order: expert ids hottest first
// (rank_experts_by_hits); lead_cnt[i]: how many lead i holds.  Returns for each expert its lead, -1 for none - the
// first sum(lead_cnt) ranks are the leads'.
inline std::vector<int8_t> deal_ranked_to_leads(const std::vector<uint32_t> & order,
                                                const std::vector<uint32_t> & lead_cnt) {
    std::vector<int8_t> owner(order.size(), (int8_t) -1);
    std::vector<uint32_t> left = lead_cnt;
    const size_t n_leads = left.size();
    size_t next = 0;
    for (uint32_t e : order) {
        size_t tried = 0;
        while (tried < n_leads && left[next] == 0) {
            next = (next + 1) % n_leads;
            ++tried;
        }
        if (tried == n_leads || (size_t) e >= owner.size()) { break; }
        owner[e] = (int8_t) next;
        --left[next];
        next = (next + 1) % n_leads;
    }
    return owner;
}

}  // namespace nc
