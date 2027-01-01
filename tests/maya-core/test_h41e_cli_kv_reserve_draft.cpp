// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Wave-4B Tier-1 H41e regression test:
//   - Per-GPU comma-separated --reserve-gb & #2119 MAYA_NC_RESERVE_COVERS_EXTERNAL mask
//   - #1865 unpinned HIP RAM budget & #918/#1774 Windows multi-GPU pin default + commit floor
//   - MAYA_NC_LOOKUP_JSON=1/0 boolean vs static-dict file path
//   - KV precision preservation (q8, q4_0, k8v4, kvarn2..8, nvfp4, rq4, seal4)
//   - MAYA_DS4_DSPARK_AUTO_YIELD trunk-fit policy
//   - HIP < 512 MiB late-alloc safety floor
//   - #1328 shared-core route persistence guards

#include "q4_dev_tiers.h"
#include "q4_kv_config.h"
#include "src/draft/external_drafter.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/parallel_batch.h"
#include "src/exec/runtime_policy.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

void set_env_var(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

void test_per_gpu_reserve_gb() {
    std::vector<uint64_t> out;
    std::string err;
    CHECK(maya::policy::parse_reserve_gb_list("2.5,4,1.25", out, err), "parse comma-separated --reserve-gb");
    CHECK(out.size() == 3u, "3 GPU reserves parsed");
    CHECK(out[0] == static_cast<uint64_t>(2.5 * static_cast<double>(maya::policy::kGiB)), "gpu0 reserve = 2.5 GiB");
    CHECK(out[1] == 4ull * maya::policy::kGiB, "gpu1 reserve = 4 GiB");
    CHECK(out[2] == static_cast<uint64_t>(1.25 * static_cast<double>(maya::policy::kGiB)), "gpu2 reserve = 1.25 GiB");
    CHECK(maya::policy::reserve_for_device(out, 512ull << 20, 0) == out[0], "dev 0 lookup");
    CHECK(maya::policy::reserve_for_device(out, 512ull << 20, 1) == out[1], "dev 1 lookup");
    CHECK(maya::policy::reserve_for_device(out, 512ull << 20, 5) == out[2], "clamped tail lookup");
    CHECK(!maya::policy::parse_reserve_gb_list("-1,2", out, err), "reject negative reserve");
    CHECK(!maya::policy::parse_reserve_gb_list("1,,2", out, err), "reject empty list item");
}

void test_2119_per_gpu_external_mask() {
    auto mask = maya::policy::parse_reserve_covers_external_mask("1,0,1", 4);
    CHECK(mask.size() == 4u && mask[0] && !mask[1] && mask[2] && !mask[3], "per-GPU mask 1,0,1");

    auto scalar_on = maya::policy::parse_reserve_covers_external_mask("1", 3);
    CHECK(scalar_on[0] && scalar_on[1] && scalar_on[2], "scalar 1 broadcasts to all GPUs");

    const uint64_t ext_used = maya::policy::compute_external_process_vram(24ull << 30, 21ull << 30, 0);
    CHECK(ext_used == (3ull << 30), "external process VRAM = 3 GiB");
    CHECK(maya::policy::effective_reserve_with_external(4ull << 30, ext_used, true) == (1ull << 30),
          "covers_external=true subtracts 3 GiB external from 4 GiB reserve -> 1 GiB");
    CHECK(maya::policy::effective_reserve_with_external(2ull << 30, ext_used, true) == 0ull,
          "covers_external=true saturates at 0 when external >= reserve");
    CHECK(maya::policy::effective_reserve_with_external(4ull << 30, ext_used, false) == (4ull << 30),
          "covers_external=false keeps full reserve");

    // Verify q4_dev_usable honors per-GPU mask from MAYA_NC_RESERVE_COVERS_EXTERNAL
    q4_dev_info di{};
    di.index     = 0;
    di.mem_total = 24ull << 30;
    di.mem_free  = 21ull << 30;  // 3 GiB occupied externally
    q4::os::memory_info mi{};
    mi.ram_total = 64ull << 30;
    mi.ram_available = 48ull << 30;
    mi.ram_available_known = true;

    set_env_var("MAYA_NC_RESERVE_COVERS_EXTERNAL", "1,0");
    const uint64_t u0 = q4_dev_usable(di, 4ull << 30, mi, 0, 0, 2);
    const uint64_t u1 = q4_dev_usable(di, 4ull << 30, mi, 0, 1, 2);
    set_env_var("MAYA_NC_RESERVE_COVERS_EXTERNAL", nullptr);
    CHECK(u0 == (20ull << 30), "GPU 0 covers external -> 21 - 1 = 20 GiB usable");
    CHECK(u1 == (17ull << 30), "GPU 1 does not cover external -> 21 - 4 = 17 GiB usable");
}

void test_1865_hip_unpinned_and_918_1774_pin_default() {
    q4::os::memory_info mi{};
    mi.ram_total = 128ull << 30;
    mi.ram_available = 100ull << 30;
    mi.ram_available_known = true;
    mi.commit.known = true;
    mi.commit.enforced = true;
    mi.commit.available = 40ull << 30;

    const uint64_t unpinned = maya::policy::compute_unpinned_host_ram_budget(mi);
    CHECK(unpinned == (36ull << 30), "unpinned RAM clamped by Windows commit floor (40 - 4 = 36 GiB)");
    CHECK(maya::policy::hip_use_unpinned_ram_budget("hip", false, false, true, true), "HIP unpinned CPU-MoE enabled");
    CHECK(!maya::policy::hip_use_unpinned_ram_budget("hip", true, false, true, true), "HIP TP disables unpinned");
    CHECK(!maya::policy::hip_use_unpinned_ram_budget("cuda", false, false, true, true), "CUDA not HIP unpinned");

    const auto win_multi = maya::policy::decide_copied_expert_pin(true, maya::policy::PinBackendKind::Nvidia, 2, "");
    CHECK(!win_multi.pin && win_multi.reason == maya::policy::CopyPinReason::DefaultOffWinMulti,
          "#918/#1774 Windows multi-GPU NVIDIA defaults pin OFF");
    const auto win_single = maya::policy::decide_copied_expert_pin(true, maya::policy::PinBackendKind::Nvidia, 1, "");
    CHECK(win_single.pin, "Windows single-GPU NVIDIA defaults pin ON");
    const auto lin_multi = maya::policy::decide_copied_expert_pin(false, maya::policy::PinBackendKind::Nvidia, 4, "");
    CHECK(lin_multi.pin, "Linux multi-GPU NVIDIA defaults pin ON");
    const auto win_amd = maya::policy::decide_copied_expert_pin(true, maya::policy::PinBackendKind::Amd, 2, "");
    CHECK(win_amd.pin, "Windows multi-GPU AMD defaults pin ON");
    const auto env_force_on = maya::policy::decide_copied_expert_pin(true, maya::policy::PinBackendKind::Nvidia, 2, "1");
    CHECK(env_force_on.pin && env_force_on.reason == maya::policy::CopyPinReason::EnvOn, "env=1 forces pin ON");
}

void test_lookup_json_boolean_vs_file() {
    CHECK(maya::exec::classify_nc_lookup_json_spec("0") == maya::exec::NcLookupJsonMode::Disabled, "0 -> Disabled");
    CHECK(maya::exec::classify_nc_lookup_json_spec("off") == maya::exec::NcLookupJsonMode::Disabled, "off -> Disabled");
    CHECK(maya::exec::classify_nc_lookup_json_spec("1") == maya::exec::NcLookupJsonMode::DynamicJsonStringOnly,
          "1 -> DynamicJsonStringOnly");
    CHECK(maya::exec::classify_nc_lookup_json_spec("true") == maya::exec::NcLookupJsonMode::DynamicJsonStringOnly,
          "true -> DynamicJsonStringOnly");
    CHECK(maya::exec::classify_nc_lookup_json_spec("/tmp/dict.json") == maya::exec::NcLookupJsonMode::StaticDictSpec,
          "path -> StaticDictSpec");

    // Must NOT throw on boolean "1" or "0"
    CHECK(q4::nc_json_lookup_table::load_from_spec("1") == nullptr, "load_from_spec('1') returns nullptr without throwing");
    CHECK(q4::nc_json_lookup_table::load_from_spec("0") == nullptr, "load_from_spec('0') returns nullptr without throwing");

    // Inline JSON spec still loads static table
    auto tbl = q4::nc_json_lookup_table::load_from_spec(R"({"entries":[{"tokens":[1,2,3,4,5]}]})", 2);
    CHECK(tbl != nullptr && tbl->entry_count() > 0u, "inline JSON static dict loads");

    // ServeParallelLookupState::init handles boolean 1 without throwing and enables nc_json_string_lookup
    maya::exec::ServeParallelLookupState st;
    st.init("nemochonk", "nemochonk", false, {}, "1");
    CHECK(st.nc_json_string_lookup && st.nc_lookup_table == nullptr, "ServeParallelLookupState boolean 1");
    st.init("nemochonk", "nemochonk", false, {}, "0");
    CHECK(!st.nc_json_string_lookup && st.nc_lookup_table == nullptr, "ServeParallelLookupState boolean 0");
}

void test_kv_precision_preservation() {
    for (const char *fmt : {"f16", "f32", "q8", "q4_0", "k8v4", "nvfp4", "rq4", "seal4", "kvarn4", "kvarn8"}) {
        q4::kv_options opt;
        CHECK(opt.set("--kv", fmt).empty(), std::string("kv_options accepts ") + fmt);
        q4::kv_config cfg{};
        CHECK(opt.resolve(32768, cfg).empty(), std::string("kv_options resolves ") + fmt);
    }
    CHECK(maya::kv::GpuStore::parse_format("q8", false) == MAYA_KV_Q8, "GpuStore q8 -> Q8");
    CHECK(maya::kv::GpuStore::parse_format("nvfp4", false) == MAYA_KV_MLA_FP4, "GpuStore nvfp4 -> MLA_FP4");
    CHECK(maya::kv::GpuStore::parse_format("rq4", false) == MAYA_KV_MLA_FP4, "GpuStore rq4 -> MLA_FP4");
    CHECK(maya::kv::GpuStore::parse_format("seal4", false) == MAYA_KV_MLA_FP4, "GpuStore seal4 -> MLA_FP4");
    CHECK(maya::kv::GpuStore::parse_format("q4_0", false) == MAYA_KV_MLA_FP4, "GpuStore q4_0 -> MLA_FP4");
    CHECK(maya::kv::GpuStore::parse_format("kvarn4", false) == MAYA_KV_MLA_FP4, "GpuStore kvarn4 -> MLA_FP4");
    CHECK(maya::kv::GpuStore::parse_format("kvarn6", false) == MAYA_KV_FP8, "GpuStore kvarn6 -> FP8");
}

void test_dspark_auto_yield_and_hip_floor_and_1328_guards() {
    // Default off
    auto d0 = maya::draft::evaluate_dspark_trunk_auto_yield(100ull << 30, 20ull << 30, "0", nullptr, nullptr, "");
    CHECK(!d0.policy_enabled && !d0.yield_to_cpu, "auto-yield default off");

    // Enabled, trunk fit 40% < 60% -> yields to CPU
    auto d1 = maya::draft::evaluate_dspark_trunk_auto_yield(100ull << 30, 40ull << 30, "1", "0.60", "2", "");
    CHECK(d1.policy_enabled && d1.yield_to_cpu && d1.max_hot_per_block == 2u, "auto-yield triggers below threshold");

    // Enabled, trunk fit 80% >= 60% -> keeps DSpark
    auto d2 = maya::draft::evaluate_dspark_trunk_auto_yield(100ull << 30, 80ull << 30, "1", "0.60", "0", "");
    CHECK(d2.policy_enabled && !d2.yield_to_cpu, "auto-yield passes above threshold");

    // Explicit MAYA_DS4_DRAFT_VRAM wins over auto rule
    auto d3 = maya::draft::evaluate_dspark_trunk_auto_yield(100ull << 30, 20ull << 30, "1", "0.60", "0", "2G");
    CHECK(d3.explicit_cap_wins && !d3.yield_to_cpu, "explicit MAYA_DS4_DRAFT_VRAM overrides auto-yield");

    // HIP < 512 MiB late-alloc safety floor even when user reserve == 0
    CHECK(maya::policy::effective_late_alloc_floor("hip", 0) == (512ull << 20), "HIP floor >= 512 MiB");
    CHECK(!maya::policy::hip_late_alloc_allowed("hip", 600ull << 20, 200ull << 20, 0),
          "HIP denies late alloc dropping below 512 MiB");
    CHECK(maya::policy::hip_late_alloc_allowed("hip", 800ull << 20, 200ull << 20, 0),
          "HIP allows late alloc leaving >= 512 MiB");

    // #1328 route persistence guards
    CHECK(!maya::policy::prompt_route_chunk_eligible(64, 512), "reject tiny chunk T=64 < 256");
    CHECK(maya::policy::prompt_route_chunk_eligible(256, 512), "accept T=256");
    CHECK(!maya::policy::route_persist_ctx_safe(131072, false), "refuse >=128K route persistence");
    CHECK(!maya::policy::route_persist_ctx_safe(32768, true), "refuse KV-streaming route persistence");
    CHECK(maya::policy::route_persist_ctx_safe(32768, false), "allow normal 32K route persistence");
    // Drafting calibration persistence works at full native context (128K-1M), gated only by KV streaming.
    CHECK(maya::policy::draft_cal_persist_ctx_safe(131072, false), "allow 128K drafting cal persistence");
    CHECK(maya::policy::draft_cal_persist_ctx_safe(262144, false), "allow 256K drafting cal persistence");
    CHECK(maya::policy::draft_cal_persist_ctx_safe(1048576, false), "allow 1M drafting cal persistence");
    CHECK(!maya::policy::draft_cal_persist_ctx_safe(1048576, true), "refuse drafting cal persistence with KV streaming");
    CHECK(!maya::policy::draft_cal_persist_ctx_safe(0, false), "refuse drafting cal persistence at 0 ctx");
    CHECK(!maya::policy::prompt_route_rates_sane(std::nan(""), {10.0}, {4}, {20.0}), "reject NaN lane_us");
    CHECK(maya::policy::prompt_route_rates_sane(25.0, {60.0}, {4}, {20.0}, 20.0), "accept sane route rates");
    CHECK(!maya::policy::fetch_memo_sane(2, 4, 10.0, 20.0, 15.0), "reject partial-RAM fetch memo");
    CHECK(maya::policy::fetch_memo_sane(4, 4, 10.0, 20.0, 15.0), "accept full-RAM fetch memo");

    // Atomic route file write
    const auto tmp_dst = std::filesystem::temp_directory_path() / "maya_h41e_route_guard_test.txt";
    CHECK(maya::policy::atomic_write_route_file(tmp_dst.string(), "route=ok\n"), "atomic route write succeeds");
    std::ifstream rf(tmp_dst);
    std::string line;
    std::getline(rf, line);
    CHECK(line == "route=ok", "atomic route file content matches");
    std::error_code ec;
    std::filesystem::remove(tmp_dst, ec);
}

}  // namespace

int main() {
    test_per_gpu_reserve_gb();
    test_2119_per_gpu_external_mask();
    test_1865_hip_unpinned_and_918_1774_pin_default();
    test_lookup_json_boolean_vs_file();
    test_kv_precision_preservation();
    test_dspark_auto_yield_and_hip_floor_and_1328_guards();

    if (g_fail == 0) {
        std::cout << "test_h41e_cli_kv_reserve_draft: ALL PASS\n";
        return 0;
    }
    std::cerr << "test_h41e_cli_kv_reserve_draft: " << g_fail << " failure(s)\n";
    return 1;
}
