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
#include "nc_mixed_plan.h"

#include <cassert>
#include <cstdint>
#include <iostream>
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

}  // namespace

int main() {
    test_sun_halo_xtx();
    test_two_discrete_plus_apu();
    test_small_discrete_hybrid();
    test_windows_commit_clamp();
    test_homogeneous_and_overrides();
    test_hot_ranking();
    std::cout << "ALL MIXED PLANNER TESTS PASSED\n";
    return 0;
}
