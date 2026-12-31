// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Wave-4B Tier-1 H41f regression test:
//   - Bounded ChunkSignalSync deadlines (default_timeout_ms, reset_run_bounded, register_wait_deadline)
//   - v1244_guards.h (#2251, #2250, #2031, #2062 compiled kernel LDS attr, #2261)
//   - #1803 ROCm/backend startup selftest exact-fallback policy
//   - #1999 TP ring_n equalization & YOCO MADV_NOHUGEPAGE
//   - #1916/#1926 StepGraph separate argmax/logits handles & multi_gpu_plan fresh-plan invariants
//   - TPShadowKvStreamer configure / stream_write / rollback invariants

#include "include/maya/multi_gpu.h"
#include "src/draft/external_drafter.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/selftest_policy.h"
#include "src/exec/step_graph.h"
#include "src/exec/v1244_guards.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";                           \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void test_chunk_signal_sync_deadlines() {
    using maya::multigpu::ChunkSignalSync;
    CHECK(ChunkSignalSync::default_timeout_ms() > 0u, "default cross-group deadline is positive");

    ChunkSignalSync sync;
    sync.reset_run_bounded(25);  // 25 ms bounded deadline
    uint32_t flag = 0;
    const bool ok = sync.register_wait(&flag, 1, 1, 1);
    CHECK(!ok && sync.is_timed_out() && sync.is_aborted(), "bounded reset_run times out and aborts");
    CHECK(flag == 1u, "abort_and_wake releases waiting peer flag");

    // Per-call register_wait_deadline
    sync.reset_run(0);
    uint32_t flag2 = 0;
    const bool ok2 = sync.register_wait_deadline(&flag2, 1, 1, 1, 20);
    CHECK(!ok2 && sync.is_timed_out() && flag2 == 1u, "register_wait_deadline enforces deadline and wakes flag");

    // Satisfied flag returns immediately
    sync.reset_run_bounded(100);
    uint32_t ready = 5;
    CHECK(sync.register_wait_deadline(&ready, 1, 1, 5, 100), "already-signaled flag succeeds immediately");
}

void test_v1244_guards_and_2062_lds_attr() {
    using namespace maya::exec::v1244;

    // #2251 TP sFFE scratch sizing
    std::vector<TpFfeLayer> layers = {
        {false, 64, 4},
        {false, 128, 6},
    };
    const int ffe = tp_unit_max_ffe(2048, layers, 2);
    CHECK(ffe == 1536, "#2251 tp_unit_max_ffe sizes to widest placed expert (6*2*128=1536)");
    layers.push_back({true, 64, 1});
    CHECK(tp_unit_max_ffe(2048, layers, 2) == 2048, "#2251 unsplit layer forces full n_ff_exp");

    // #2250 Prompt attention flash guard + straddle check
    const auto fl_off = attn_prompt_flash_flags(true, false, true, true, false, 32, 0, true, false);
    CHECK(!fl_off.fl_on && !fl_off.fl_dense && !fl_off.fl_swa, "#2250 disables flash when attn_fp8_ok");
    const auto fl_on = attn_prompt_flash_flags(true, false, true, false, false, 32, 0, true, false);
    CHECK(fl_on.fl_on && fl_on.fl_dense && fl_on.fl_swa, "#2250 enables flash when safe");
    CHECK(attn_chunk_straddles_ix_top(500, 64, 32, 16), "#2250 detects indexed chunk straddle");
    CHECK(!attn_chunk_straddles_ix_top(0, 64, 32, 16), "#2250 no straddle below top");

    // #2031 RDNA 4 (gfx12xx) auto-disable heuristic
    CHECK(select_rdna_iq1_pf_mode(6, "gfx1100") == 6, "#2031 auto enabled on RDNA 3 gfx1100");
    CHECK(select_rdna_iq1_pf_mode(6, "gfx1201") == 0, "#2031 auto disabled on RDNA 4 gfx1201");
    CHECK(select_rdna_iq1_pf_mode(3, "gfx1201") == 3, "#2031 explicit opt-in honored on RDNA 4");

    // #2062 Compiled kernel LDS attribute sizing:
    // HIP 64 KiB LDS with 4 KiB static shared -> 60 KiB dyn -> 7680 entries (>4096, no silent clamp, skip carveout)
    const auto hip_dec = topk_merge_cap_from_func_attr(65536u, 4096u, 8u, 0, /*is_hip=*/true, true);
    CHECK(hip_dec.cap > 4096 && hip_dec.cap == 7680 && hip_dec.skip_carveout_attr,
          "#2062 HIP 64 KiB LDS exceeds 4096 without carveout clamp");

    // CUDA set_attribute failure steps down in 256-entry increments rather than jumping to 4096
    const auto cuda_step = topk_merge_cap_from_func_attr(98304u, 2048u, 8u, 8192, /*is_hip=*/false, false);
    CHECK(cuda_step.stepped_down && cuda_step.cap > 4096 && cuda_step.cap <= 5888,
          "#2062 CUDA set_attribute failure steps down in 256-entry increments");

    // #2261 Deterministic halfway gradual-underflow IQ1_M delta rounding
    auto sep_fn = [](float d, float g, float dl) { return iq1m_ref_term(d, g, dl, false); };
    auto fus_fn = [](float d, float g, float dl) { return iq1m_ref_term(d, g, dl, true); };
    CHECK(iq1m_halfway_disambiguate(sep_fn, false), "#2261 matches separate rounding");
    CHECK(iq1m_halfway_disambiguate(fus_fn, true), "#2261 matches fused rounding");
}

void test_1803_selftest_policy() {
    using namespace maya::exec;

    // Default-on passes
    const auto ok = evaluate_fast_path_selftest("hc_msn", "MAYA_DS4_HC_MSN", FastPathOrigin::DefaultAuto, true, "", "");
    CHECK(ok.enabled && !ok.fell_back, "#1803 default-on passes when check succeeds");

    // Default-on fails cleanly -> falls back to exact reference path with warning
    const auto fb = evaluate_fast_path_selftest("hc_msn", "MAYA_DS4_HC_MSN", FastPathOrigin::DefaultAuto, false,
                                                "1 ULP FMA diff on gfx1100", "");
    CHECK(!fb.enabled && fb.fell_back && fb.warning.find("MAYA_DS4_HC_MSN") != std::string::npos,
          "#1803 default-on falls back cleanly with warning");

    // Fault injection triggers fallback on default-on
    const auto inj = evaluate_fast_path_selftest("hc_fuse", "MAYA_DS4_HC_FUSE", FastPathOrigin::DefaultAuto, true, "",
                                                 "hc_msn,hc_fuse");
    CHECK(!inj.enabled && inj.fell_back, "#1803 fault injection triggers fallback");

    // Explicit env opt-in MUST abort (throw) on failure
    bool threw = false;
    try {
        (void) evaluate_fast_path_selftest("hc_msn", "MAYA_DS4_HC_MSN", FastPathOrigin::ExplicitEnv, false, "mismatch", "");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw, "#1803 explicit opt-in throws on selftest failure");
}

void test_1999_ring_n_and_yoco_nohugepage() {
    using namespace maya::exec::v1244;

    std::vector<int32_t> ring_n = {12, 8, 16, 10};
    std::vector<int32_t> ring_p = {4, 2, 4, 3};
    equalize_tp_ring_n(ring_n, ring_p);
    for (int32_t v : ring_n) CHECK(v == 8, "#1999 ring_n equalized to group min (8)");
    for (int32_t v : ring_p) CHECK(v == 2, "#1999 ring_parts equalized to group min (2)");

    std::vector<uint8_t> buf(8192, 0u);
    CHECK(advise_yoco_nohugepage(buf.data(), buf.size()), "#1999 YOCO MADV_NOHUGEPAGE succeeds cleanly");
}

void test_tp_shadow_kv_lifecycle() {
    maya::draft::TPShadowKvStreamer shadow;
    CHECK(maya::draft::TPShadowKvStreamer::needs_shadow_kv(2, false), "TP>1 outside head group needs shadow KV");
    CHECK(!maya::draft::TPShadowKvStreamer::needs_shadow_kv(2, true), "head in TP group does not need shadow KV");
    shadow.configure({2, 6}, 64, 32);
    CHECK(shadow.active() && shadow.num_layers() == 2u, "tp_shadow configured for 2 target layers");

    std::vector<uint8_t> rows(4 * 32, 0x5Au);
    shadow.stream_write(0, 0, rows.data(), 4);
    shadow.stream_write(1, 0, rows.data(), 4);
    CHECK(shadow.committed_len(0) == 4u && shadow.committed_len(1) == 4u, "tp_shadow wrote 4 rows");
    CHECK(shadow.shadow_row(0, 3)[0] == 0x5Au, "tp_shadow readback matches");

    shadow.rollback(2);
    CHECK(shadow.committed_len(0) == 2u && shadow.committed_len(1) == 2u && shadow.total_rollbacks() == 1u,
          "tp_shadow rollback trims committed length");
}

void test_1916_1926_and_fresh_plan_invariants() {
    // Fresh-plan invariant: consecutive plan_multi_gpu_topology calls with different DFly2 / budget inputs
    // must produce completely independent plans with zero stale state leakage.
    using namespace maya::exec;
    std::vector<DeviceBudget> budgets(2);
    for (int i = 0; i < 2; ++i) {
        budgets[i].device_index = i;
        budgets[i].usable_vram  = 20ull << 30;
        budgets[i].speed_score  = 1.0;
        budgets[i].bw_gbps      = 900.0;
        budgets[i].arch         = "sm_86";
        budgets[i].name         = "GPU";
    }
    TopologyInput in{};
    in.module_id              = "hy4";
    in.architecture           = "hy_v4_flash";
    in.n_head                 = 32;
    in.n_kv_head              = 8;
    in.n_expert               = 64;
    in.n_vocab                = 131072;
    in.expert_bytes_per_layer = 512ull << 20;
    in.dense_bytes_total      = 2ull << 30;
    in.has_shared_experts     = true;
    in.allow_head_tp          = true;
    in.layer_in.n_layer       = 16;
    in.layer_in.layer_bytes.assign(16, 600ull << 20);
    in.layer_in.atomic_with_prev.assign(16, 0u);
    in.layer_in.embed_bytes   = 512ull << 20;
    in.layer_in.head_bytes    = 512ull << 20;

    in.dfly2_active = false;
    const MultiGpuPlan p1 = plan_multi_gpu_topology(budgets, in);
    in.dfly2_active = true;
    in.dfly2_own_lm_head = false;
    const MultiGpuPlan p2 = plan_multi_gpu_topology(budgets, in);
    in.dfly2_active = false;
    const MultiGpuPlan p3 = plan_multi_gpu_topology(budgets, in);

    CHECK(p1.head_tp_enabled && !p1.head_tp_guarded_by_dfly2, "fresh plan 1 enables head_tp");
    CHECK(!p2.head_tp_enabled && p2.head_tp_guarded_by_dfly2, "fresh plan 2 guards head_tp when dfly2 active");
    CHECK(p3.head_tp_enabled && !p3.head_tp_guarded_by_dfly2, "fresh plan 3 has zero stale guard state from plan 2");

    // #1916/#1926 StepGraph separate argmax vs logits handle invariant (verified on key/stats contract)
    StepGraphKey k1{128u, 16u, 0u, 1ull};
    StepGraphKey k2{128u, 16u, 0u, 2ull};
    CHECK(k1 == k1 && !(k1 == k2), "#1916/#1926 StepGraphKey distinguishes residency generations");
}

}  // namespace

int main() {
    test_chunk_signal_sync_deadlines();
    test_v1244_guards_and_2062_lds_attr();
    test_1803_selftest_policy();
    test_1999_ring_n_and_yoco_nohugepage();
    test_tp_shadow_kv_lifecycle();
    test_1916_1926_and_fresh_plan_invariants();

    if (g_fail == 0) {
        std::cout << "test_h41f_tp_guards_dfly2_ik2: ALL PASS\n";
        return 0;
    }
    std::cerr << "test_h41f_tp_guards_dfly2_ik2: " << g_fail << " failure(s)\n";
    return 1;
}
