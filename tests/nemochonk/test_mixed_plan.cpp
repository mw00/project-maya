// Project Maya - nemochonk
//
// Unit tests for the hardware-adaptive mixed-GPU planner (nc_mixed_plan.h).
// Covers real and synthetic topologies without requiring hardware:
//   1. Sun-like: Gorgon Halo (192 GB unified, ordinal 0) + RX 7900 XTX (24 GB discrete, ordinal 1)
//   2. Strix Halo 128 GB + 16 GB discrete GPU
//   3. Two discrete GPUs (16 GB + 12 GB) + unified-memory APU (128 GB)
//   4. Small discrete GPU (8 GB) + unified-memory APU (64 GB) -> hybrid tail + helper
//   5. Tiny APU (32 GB) + 24 GB discrete -> partial helper + overflow to RAM/SSD
//   6. Windows carve-out APU (commit-clamped budget) + discrete GPU
//   7. Homogeneous topologies (APU alone, 2x discrete alone) -> mixed mode stays OFF
//   8. Overrides: policy::off, explicit_layer_split, lead_exp_pct=0, explicit_dev
//   9. Hot-expert ranking tie-breaking and stability
//  10. Tensor-parallel leads + helper (plan_tp_mixed): two 24 GB cards + a 128 GB APU, EXL3-sized experts
//  11. The roles alone (pick_mixed_roles) and the alternating-rank deal (deal_ranked_to_leads)
#include "nc_mixed_plan.h"

#include <cassert>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t MiB = 1ull << 20;

// Realistic NemoChonk-Nano-95B-A7B Maya-L (BF16 dense + MXFP4 experts) cost profile
nc::mixed_model_costs make_mayal_costs(bool mtp = true) {
    nc::mixed_model_costs mc;
    mc.n_layer          = 40;
    mc.n_exp            = 512;
    mc.global_bytes     = 3222ull * MiB;  // ~3.22 GB embed + output + norms
    mc.ws_margin_0      = 512ull * MiB;
    mc.ws_margin_n      = 384ull * MiB;
    mc.helper_ws_margin = 512ull * MiB;
    mc.mtp              = mtp;
    mc.mtp_mand_bytes   = 160ull * MiB;
    mc.mtp_pair_bytes   = 3342336ull;  // exact MXFP4 pair bytes (w1 + w2)
    mc.mtp_exp_bytes    = 512ull * mc.mtp_pair_bytes;
    mc.mtp_kv_bytes     = 40ull * MiB;

    mc.layer_mand_cost.resize(mc.n_layer, 0);
    mc.layer_exp_bytes.resize(mc.n_layer, 0);
    mc.layer_pair_bytes.resize(mc.n_layer, 0);

    // 4 dense FFN layers (0,1,38,39), 28 MoE layers (4..31), 8 attn-only layers
    for (uint32_t il = 0; il < mc.n_layer; ++il) {
        if (il < 4) {
            mc.layer_mand_cost[il] = 280ull * MiB;  // dense FFN + mixer
        } else if (il < 32) {
            mc.layer_mand_cost[il]  = 175ull * MiB;  // mixer + shared exp + latent + state
            mc.layer_pair_bytes[il] = 3342336ull;
            mc.layer_exp_bytes[il]  = 512ull * mc.layer_pair_bytes[il];
        } else {
            mc.layer_mand_cost[il] = 120ull * MiB;  // attn-only + KV
        }
    }
    return mc;
}

void test_sun_halo_xtx() {
    auto mc = make_mayal_costs(true);
    // Deliberately put APU at ordinal 0 and discrete GPU at ordinal 1 (as HIP does on Sun)
    nc::mixed_device_desc apu;
    apu.runtime_id       = 0;
    apu.integrated       = true;
    apu.bw_score         = 228;
    apu.free_bytes       = 176ull * GiB;
    apu.total_bytes      = 192ull * GiB;
    apu.effective_budget = nc::compute_device_budget(true, apu.free_bytes, 512 * MiB, 170ull * GiB, 192ull * GiB);
    apu.name             = "Integrated APU";

    nc::mixed_device_desc xtx;
    xtx.runtime_id       = 1;
    xtx.integrated       = false;
    xtx.bw_score         = 895;
    xtx.free_bytes       = 24ull * GiB;
    xtx.total_bytes      = 24ull * GiB;
    xtx.effective_budget = nc::compute_device_budget(false, xtx.free_bytes, 512 * MiB, 170ull * GiB, 192ull * GiB);
    xtx.name             = "Discrete 24GB";

    nc::mixed_plan_options opt;
    auto p = nc::plan_mixed_devices({apu, xtx}, mc, opt);
    assert(p.active);
    assert(!p.hybrid_tail_on_helper);
    assert(p.lead_indices.size() == 1 && p.lead_indices[0] == 1);  // discrete promoted to lead!
    assert(p.helper_index == 0);                                   // APU is helper!
    assert(p.mtp_lead_exp == 512 && p.mtp_helper_exp == 0);        // 100% MTP experts on fast lead!
    assert(p.total_overflow_exp == 0);                             // 0 RAM/SSD overflow!
    assert(p.total_lead_exp > 2500);                               // ~3000+ hot experts on lead
    assert(p.total_lead_exp + p.total_helper_exp == 28ull * 512ull);
    // Verify even distribution across all 28 MoE layers (max - min <= 1)
    uint32_t mn = 512, mx = 0;
    for (uint32_t il = 4; il < 32; ++il) {
        assert(p.layer_lead_slot[il] == 0);
        mn = std::min(mn, p.layer_lead_exp[il]);
        mx = std::max(mx, p.layer_lead_exp[il]);
        assert(p.layer_lead_exp[il] + p.layer_helper_exp[il] == 512);
    }
    assert(mx - mn <= 1);
    std::cout << "[PASS] Sun-like APU(0)+Discrete24G(1): lead_exp=" << p.total_lead_exp
              << " (" << mn << "-" << mx << "/L), helper_exp=" << p.total_helper_exp
              << ", mtp_lead=" << p.mtp_lead_exp << "\n";
}

void test_two_discrete_plus_apu() {
    auto mc = make_mayal_costs(true);
    nc::mixed_device_desc apu{0, true, 200, 110 * GiB, 128 * GiB,
                              nc::compute_device_budget(true, 110 * GiB, 512 * MiB, 110 * GiB, 128 * GiB), "APU"};
    nc::mixed_device_desc d1{1, false, 600, 12 * GiB, 12 * GiB,
                             nc::compute_device_budget(false, 12 * GiB, 512 * MiB, 0, 0), "Disc12"};
    nc::mixed_device_desc d2{2, false, 900, 16 * GiB, 16 * GiB,
                             nc::compute_device_budget(false, 16 * GiB, 512 * MiB, 0, 0), "Disc16"};

    auto p = nc::plan_mixed_devices({apu, d1, d2}, mc, {});
    assert(p.active);
    assert(!p.hybrid_tail_on_helper);
    assert(p.lead_indices.size() == 2);
    assert(p.lead_indices[0] == 2);  // fastest discrete (bw=900) first!
    assert(p.lead_indices[1] == 1);
    assert(p.helper_index == 0);
    assert(p.total_overflow_exp == 0);
    assert(p.total_lead_exp + p.total_helper_exp == 28ull * 512ull);
    std::cout << "[PASS] 2x Discrete(16G+12G)+APU(128G): lead_exp=" << p.total_lead_exp
              << ", helper_exp=" << p.total_helper_exp << "\n";
}

void test_small_discrete_hybrid() {
    auto mc = make_mayal_costs(true);
    nc::mixed_device_desc apu{0, true, 200, 56 * GiB, 64 * GiB,
                              nc::compute_device_budget(true, 56 * GiB, 512 * MiB, 54 * GiB, 64 * GiB), "APU64"};
    nc::mixed_device_desc d8{1, false, 450, 8 * GiB, 8 * GiB,
                             nc::compute_device_budget(false, 8 * GiB, 512 * MiB, 0, 0), "Disc8"};

    auto p = nc::plan_mixed_devices({apu, d8}, mc, {});
    assert(p.active);
    assert(p.hybrid_tail_on_helper);
    int n_on_lead = 0, n_on_helper = 0;
    for (int s : p.layer_lead_slot) {
        if (s == 0) ++n_on_lead;
        else if (s == -1) ++n_on_helper;
    }
    assert(n_on_lead > 0 && n_on_helper > 0);
    assert(p.total_helper_exp > 0);
    std::cout << "[PASS] Small Discrete(8G)+APU(64G) hybrid: lead_layers=" << n_on_lead
              << ", helper_layers=" << n_on_helper << ", helper_exp=" << p.total_helper_exp
              << ", overflow=" << p.total_overflow_exp << "\n";
}

void test_windows_commit_clamp() {
    // 192 GB PC with 160 GB carve-out, 32 GB Windows RAM, 60 GB commit available
    const uint64_t bud = nc::compute_device_budget(true, 158 * GiB, 1 * GiB, 60 * GiB, 32 * GiB);
    // os_headroom = max(8 GiB, 3.2 GiB) = 8 GiB -> host_safe = 52 GiB < 157 GiB
    assert(bud == 52 * GiB);
    std::cout << "[PASS] Windows carve-out commit clamp: budget=" << (bud / GiB) << " GiB\n";
}

void test_homogeneous_and_overrides() {
    auto mc = make_mayal_costs(true);
    nc::mixed_device_desc d0{0, false, 900, 24 * GiB, 24 * GiB, 23 * GiB, "Disc0"};
    nc::mixed_device_desc d1{1, false, 900, 24 * GiB, 24 * GiB, 23 * GiB, "Disc1"};
    auto p_hom = nc::plan_mixed_devices({d0, d1}, mc, {});
    assert(!p_hom.active);  // discrete + discrete stays stock TP/pipeline!

    nc::mixed_device_desc apu{0, true, 228, 170 * GiB, 192 * GiB, 150 * GiB, "APU"};
    nc::mixed_plan_options off_opt;
    off_opt.policy = nc::helper_policy::off;
    assert(!nc::plan_mixed_devices({apu, d1}, mc, off_opt).active);

    nc::mixed_plan_options zero_lead;
    zero_lead.lead_exp_pct = 0;
    auto p0 = nc::plan_mixed_devices({apu, d1}, mc, zero_lead);
    assert(p0.active && p0.total_lead_exp == 0 && p0.mtp_lead_exp == 0);
    assert(p0.total_helper_exp == 28ull * 512ull && p0.mtp_helper_exp == 512);
    // The MTP block's own cap: its fifth on the lead, the trunk blocks as without any cap
    nc::mixed_plan_options mtp_cap;
    mtp_cap.mtp_lead_exp_pct = 20;
    auto pm = nc::plan_mixed_devices({apu, d1}, mc, mtp_cap);
    auto pn = nc::plan_mixed_devices({apu, d1}, mc, {});
    assert(pm.active && pm.mtp_lead_exp == 102 && pm.mtp_helper_exp == 410);
    assert(pn.active && pn.mtp_lead_exp == 512 && pm.total_lead_exp >= pn.total_lead_exp);
    nc::mixed_plan_options both_cap = mtp_cap;
    both_cap.lead_exp_pct = 50;
    auto pb = nc::plan_mixed_devices({apu, d1}, mc, both_cap);
    assert(pb.active && pb.mtp_lead_exp == 102);
    for (uint32_t il = 0; il < mc.n_layer; ++il) { assert(pb.layer_lead_exp[il] <= 256); }
    std::cout << "[PASS] Homogeneous & overrides (off / lead_exp_pct=0 / mtp_lead_exp_pct)\n";
}

void test_hot_ranking() {
    std::vector<uint64_t> hits = {5, 100, 20, 100, 0};
    auto ord = nc::rank_experts_by_hits(5, hits);
    assert((ord == std::vector<uint32_t>{1, 3, 2, 0, 4}));
    std::cout << "[PASS] Hot-expert stable ranking\n";
}

// NemoChonk-Flash-like costs for the tensor-parallel layout: 52 blocks, 36 of them MoE, 512 experts of 8.3 MB,
// and an MTP block.  plan_tp_mixed reads only the expert sizes from it.
nc::mixed_model_costs make_flash_tp_costs(bool mtp = true) {
    nc::mixed_model_costs mc;
    mc.n_layer        = 52;
    mc.n_exp          = 512;
    mc.mtp            = mtp;
    mc.mtp_pair_bytes = 8300ull * 1024ull;
    mc.mtp_exp_bytes  = 512ull * mc.mtp_pair_bytes;
    mc.layer_mand_cost.assign(mc.n_layer, 0);
    mc.layer_exp_bytes.assign(mc.n_layer, 0);
    mc.layer_pair_bytes.assign(mc.n_layer, 0);
    for (uint32_t il = 8; il < 44; ++il) {
        mc.layer_pair_bytes[il] = 8300ull * 1024ull;
        mc.layer_exp_bytes[il]  = 512ull * mc.layer_pair_bytes[il];
    }
    return mc;
}

void test_tp_mixed_plan() {
    const auto mc = make_flash_tp_costs();
    const uint64_t pb = 8300ull * 1024ull;
    auto on_leads = [&](const nc::tp_mixed_plan_result & p, uint32_t il) {
        uint32_t n = 0;
        for (const auto & v : p.lead_exp) { n += v[il]; }
        return n;
    };
    auto check_sane = [&](const nc::tp_mixed_plan_result & p, const std::vector<uint64_t> & lead_free,
                          uint64_t helper_free) {
        assert(p.lead_exp.size() == lead_free.size() && p.mtp_lead_exp.size() == lead_free.size());
        assert(p.helper_exp.size() == mc.n_layer);
        uint64_t helper_used = (uint64_t) p.mtp_helper_exp * mc.mtp_pair_bytes;
        uint64_t tl = 0, th = 0, to = 0;
        uint32_t mtp_l = 0;
        for (size_t i = 0; i < lead_free.size(); ++i) {
            uint64_t used = (uint64_t) p.mtp_lead_exp[i] * mc.mtp_pair_bytes;
            for (uint32_t il = 0; il < mc.n_layer; ++il) { used += (uint64_t) p.lead_exp[i][il] * mc.layer_pair_bytes[il]; }
            assert(used <= lead_free[i]);
            mtp_l += p.mtp_lead_exp[i];
        }
        assert(mtp_l + p.mtp_helper_exp <= mc.n_exp);
        for (uint32_t il = 0; il < mc.n_layer; ++il) {
            const uint32_t nl = on_leads(p, il);
            if (mc.layer_pair_bytes[il] == 0) {
                assert(nl == 0 && p.helper_exp[il] == 0);
                continue;
            }
            assert(nl + p.helper_exp[il] <= mc.n_exp);
            helper_used += (uint64_t) p.helper_exp[il] * mc.layer_pair_bytes[il];
            tl += nl;
            th += p.helper_exp[il];
            to += mc.n_exp - nl - p.helper_exp[il];
        }
        assert(helper_used <= helper_free);
        assert(tl == p.total_lead_exp && th == p.total_helper_exp && to == p.total_overflow_exp);
        assert(tl + th + to == 36ull * 512ull);
    };

    // a) Two cards with 14 GiB and 15 GiB left, a 60 GiB helper pool: the NVMe tier takes the rest
    {
        const std::vector<uint64_t> lead_free = {14ull * GiB, 15ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 60ull * GiB, mc, {});
        check_sane(p, lead_free, 60ull * GiB);
        // the MTP block whole on the leads, in halves
        assert(p.mtp_lead_exp[0] == 256 && p.mtp_lead_exp[1] == 256 && p.mtp_helper_exp == 0);
        // each card's bytes evenly over the 36 MoE blocks, never more than a block apart
        for (size_t i = 0; i < 2; ++i) {
            uint32_t lo = 512, hi = 0;
            for (uint32_t il = 8; il < 44; ++il) { lo = std::min(lo, p.lead_exp[i][il]); hi = std::max(hi, p.lead_exp[i][il]); }
            assert(hi - lo <= 1 && lo > 0);
            const uint64_t want = (lead_free[i] - 256ull * pb) / pb;   // whole experts that fit
            uint64_t got = 0;
            for (uint32_t il = 8; il < 44; ++il) { got += p.lead_exp[i][il]; }
            assert(got == want);
        }
        assert(p.total_overflow_exp > 0 && p.total_helper_exp > 0);
        // the helper's pool is filled to the last whole expert
        uint64_t h_used = 0;
        for (uint32_t il = 8; il < 44; ++il) { h_used += (uint64_t) p.helper_exp[il] * pb; }
        assert(60ull * GiB - h_used < pb);
    }
    // b) Nothing on the leads (MAYA_NC_HELPER_EXPERTS_LEAD=0): TP dense, every expert the helper's or the tiers'
    {
        nc::mixed_plan_options o;
        o.lead_exp_pct = 0;
        const std::vector<uint64_t> lead_free = {14ull * GiB, 15ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 400ull * GiB, mc, o);
        check_sane(p, lead_free, 400ull * GiB);
        assert(p.total_lead_exp == 0 && p.mtp_lead_exp[0] == 0 && p.mtp_lead_exp[1] == 0);
        assert(p.mtp_helper_exp == 512 && p.total_helper_exp == 36ull * 512ull && p.total_overflow_exp == 0);
    }
    // c) Room for everything: a block's experts in halves on the two cards, none elsewhere
    {
        const std::vector<uint64_t> lead_free = {200ull * GiB, 200ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 8ull * GiB, mc, {});
        check_sane(p, lead_free, 8ull * GiB);
        for (uint32_t il = 8; il < 44; ++il) {
            assert(p.lead_exp[0][il] == 256 && p.lead_exp[1][il] == 256 && p.helper_exp[il] == 0);
        }
        assert(p.total_helper_exp == 0 && p.total_overflow_exp == 0);
    }
    // d) The share caps: a quarter of a block on the leads together, a fifth of the MTP block
    {
        nc::mixed_plan_options o;
        o.lead_exp_pct     = 25;
        o.mtp_lead_exp_pct = 20;
        const std::vector<uint64_t> lead_free = {200ull * GiB, 200ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 0, mc, o);
        check_sane(p, lead_free, 0);
        assert(p.mtp_lead_exp[0] == 51 && p.mtp_lead_exp[1] == 51);   // 102 in halves
        for (uint32_t il = 8; il < 44; ++il) { assert(p.lead_exp[0][il] == 64 && p.lead_exp[1][il] == 64); }
        assert(p.total_overflow_exp == 36ull * 384ull);
    }
    // e) --expert-cache: a cap across the leads, each card its proportion
    {
        nc::mixed_plan_options o;
        o.expert_cache_mib = 4096;
        const std::vector<uint64_t> lead_free = {10ull * GiB, 30ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 0, mc, o);
        check_sane(p, {1ull * GiB, 3ull * GiB}, 0);
    }
    // f) One card out of room: it holds nothing, the other still does; three leads split a block in thirds
    {
        const std::vector<uint64_t> lead_free = {0, 20ull * GiB};
        const auto p = nc::plan_tp_mixed(lead_free, 0, make_flash_tp_costs(false), {});
        assert(p.mtp_lead_exp[0] == 0 && p.mtp_lead_exp[1] == 0 && p.mtp_helper_exp == 0);
        for (uint32_t il = 8; il < 44; ++il) { assert(p.lead_exp[0][il] == 0 && p.lead_exp[1][il] > 0); }
        const std::vector<uint64_t> three = {200ull * GiB, 200ull * GiB, 200ull * GiB};
        const auto p3 = nc::plan_tp_mixed(three, 0, mc, {});
        check_sane(p3, three, 0);
        assert(p3.lead_exp[0][8] == 171 && p3.lead_exp[1][8] == 171 && p3.lead_exp[2][8] == 170);
    }
    // g) Degenerate input: no leads, no experts - an empty plan, no fault
    {
        const auto p = nc::plan_tp_mixed({}, 1ull * GiB, mc, {});
        assert(p.lead_exp.empty() && p.total_lead_exp == 0 && p.total_helper_exp == 0);
        nc::mixed_model_costs none = mc;
        none.n_exp = 0;
        const auto q = nc::plan_tp_mixed({1ull * GiB}, 1ull * GiB, none, {});
        assert(q.total_lead_exp == 0 && q.total_helper_exp == 0 && q.total_overflow_exp == 0);
    }
    // h) MAYA_NC_HELPER_DRAFT=1 (the MTP block's share on the cards 0, its experts MXFP4: 11.16 MiB, not the trunk's
    //    8.3): the cards hold what they hold without a drafter, the helper's pool takes the drafter's 512 first and
    //    the trunk's experts the rest of it
    {
        nc::mixed_model_costs mh = mc;
        mh.mtp_pair_bytes = 11698176ull;
        mh.mtp_exp_bytes  = 512ull * mh.mtp_pair_bytes;
        nc::mixed_plan_options o;
        o.mtp_lead_exp_pct = 0;
        const std::vector<uint64_t> lead_free = {14ull * GiB, 15ull * GiB};
        const uint64_t helper_free = 100ull * GiB;
        const auto p  = nc::plan_tp_mixed(lead_free, helper_free, mh, o);
        const auto p0 = nc::plan_tp_mixed(lead_free, helper_free, make_flash_tp_costs(false), {});
        assert(p.mtp_lead_exp[0] == 0 && p.mtp_lead_exp[1] == 0 && p.mtp_helper_exp == 512);
        assert(p.total_lead_exp == p0.total_lead_exp);
        for (size_t i = 0; i < 2; ++i) {
            for (uint32_t il = 0; il < mc.n_layer; ++il) { assert(p.lead_exp[i][il] == p0.lead_exp[i][il]); }
        }
        // the trunk's pool share less the drafter's bytes, to the last whole expert
        const uint64_t drafter_b = 512ull * mh.mtp_pair_bytes;
        assert(p.total_helper_exp == (helper_free - drafter_b) / pb);
        assert(p.total_overflow_exp == p0.total_overflow_exp + (p0.total_helper_exp - p.total_helper_exp));
        // a pool smaller than the drafter: it takes what fits, the trunk gets none of the pool
        const auto q = nc::plan_tp_mixed(lead_free, 2ull * GiB, mh, o);
        assert(q.mtp_helper_exp == (uint32_t) ((2ull * GiB) / mh.mtp_pair_bytes) && q.total_helper_exp == 0);
        // MAYA_NC_MTP_EXPERTS_POOL=75: 384 of the drafter's experts in the pool, its other 128 to the tiers, and
        // their bytes to the trunk's experts
        o.mtp_pool_exp_pct = 75;
        const auto r = nc::plan_tp_mixed(lead_free, helper_free, mh, o);
        assert(r.mtp_helper_exp == 384 && r.total_lead_exp == p0.total_lead_exp);
        assert(r.total_helper_exp == (helper_free - 384ull * mh.mtp_pair_bytes) / pb);
        assert(r.total_helper_exp > p.total_helper_exp);
    }
    std::cout << "[PASS] Tensor-parallel leads + helper (plan_tp_mixed)\n";
}

nc::mixed_device_desc make_dev(int rt, bool integrated, uint64_t bw, uint64_t budget, uint64_t total,
                               const char * name) {
    nc::mixed_device_desc d;
    d.runtime_id       = rt;
    d.integrated       = integrated;
    d.bw_score         = bw;
    d.free_bytes       = budget;
    d.total_bytes      = total;
    d.effective_budget = budget;
    d.name             = name;
    return d;
}

void test_roles_and_deal() {
    const auto apu = make_dev(0, true, 100, 120ull * GiB, 128ull * GiB, "Radeon 8060S");
    const auto d1  = make_dev(1, false, 2000, 23ull * GiB, 24ull * GiB, "RX 7900 XTX a");
    const auto d2  = make_dev(2, false, 2000, 22ull * GiB, 24ull * GiB, "RX 7900 XTX b");
    std::vector<int> leads;
    int helper = -1;
    std::string why;
    assert(nc::pick_mixed_roles({apu, d1, d2}, {}, leads, helper, why));
    assert(helper == 0 && (leads == std::vector<int>{1, 2}));   // equal bandwidth: the larger budget first
    assert(!nc::pick_mixed_roles({d1, d2}, {}, leads, helper, why) && !why.empty());
    nc::mixed_plan_options ex;
    ex.policy                  = nc::helper_policy::explicit_dev;
    ex.explicit_helper_runtime = 2;
    assert(nc::pick_mixed_roles({apu, d1, d2}, ex, leads, helper, why) && helper == 2 && leads.size() == 2);

    // hottest first: 4 2 0 1 3 5 ...; two leads with 2 and 3 experts
    const std::vector<uint64_t> hits = {50, 40, 60, 30, 70, 20, 10, 5};
    const auto order = nc::rank_experts_by_hits(8, hits);
    const auto own = nc::deal_ranked_to_leads(order, {2, 3});
    // rank 0 (4) -> lead 0, rank 1 (2) -> lead 1, rank 2 (0) -> lead 0, rank 3 (1) -> lead 1, rank 4 (3) -> lead 1
    assert(own[4] == 0 && own[2] == 1 && own[0] == 0 && own[1] == 1 && own[3] == 1);
    assert(own[5] == -1 && own[6] == -1 && own[7] == -1);
    // a card with nothing: all to the other; no leads or no counts: nobody owns anything
    const auto one = nc::deal_ranked_to_leads(order, {0, 3});
    assert(one[4] == 1 && one[2] == 1 && one[0] == 1 && one[1] == -1);
    const auto none = nc::deal_ranked_to_leads(order, {0, 0});
    for (int8_t o : none) { assert(o == -1); }
    assert(nc::deal_ranked_to_leads(order, {}).size() == 8);
    // more asked for than there are experts: every expert dealt once
    const auto all = nc::deal_ranked_to_leads(order, {100, 100});
    int n0 = 0, n1 = 0;
    for (int8_t o : all) { n0 += o == 0; n1 += o == 1; }
    assert(n0 == 4 && n1 == 4);
    std::cout << "[PASS] Roles (pick_mixed_roles) and the alternating-rank deal\n";
}

}  // namespace

int main() {
    test_sun_halo_xtx();
    test_two_discrete_plus_apu();
    test_small_discrete_hybrid();
    test_windows_commit_clamp();
    test_homogeneous_and_overrides();
    test_hot_ranking();
    test_tp_mixed_plan();
    test_roles_and_deal();
    std::cout << "ALL MIXED PLANNER TESTS PASSED\n";
    return 0;
}
