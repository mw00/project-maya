// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// CPU unit tests for v1.2.48-parity per-model/per-quant runtime defaults,
// NemoChonk >=512K & Hy4 >=128K auto-KV switches, drafter VRAM reservation,
// and unified probe_plan default alignment.

#include "src/exec/probe_plan.h"
#include "src/exec/runtime_policy.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("test_v205_v1_defaults_policy FAIL: " + msg);
    }
}

void test_nemochonk_auto_kv_threshold() {
    // Below 524288: auto -> f16 (1280 B/row)
    const auto nc_32k = maya::policy::resolve_nemochonk_kv_format("auto", "", "", false, 256u, 256u, 128u, 32768);
    require(nc_32k.ok && nc_32k.format == "f16" && nc_32k.total_row_bytes == 1280u,
            "nemochonk auto at 32K -> f16 (1280 B)");

    const auto nc_256k = maya::policy::resolve_nemochonk_kv_format("auto", "", "", false, 256u, 256u, 128u, 262144);
    require(nc_256k.ok && nc_256k.format == "f16", "nemochonk auto at 256K -> f16");

    // At/above 524288 (V1 NEMOCHONK_KV_AUTO_SWITCH): auto -> q8 (680 B/row)
    const auto nc_512k = maya::policy::resolve_nemochonk_kv_format("auto", "", "", false, 256u, 256u, 128u, 524288);
    require(nc_512k.ok && nc_512k.format == "q8" && nc_512k.total_row_bytes == 680u,
            "nemochonk auto at 512K -> q8 (680 B)");

    const auto nc_1m = maya::policy::resolve_nemochonk_kv_format("", "", "", false, 256u, 256u, 128u, 1048576);
    require(nc_1m.ok && nc_1m.format == "q8" && nc_1m.total_row_bytes == 680u,
            "nemochonk omitted at 1M -> q8 (680 B)");

    // Repeatable always stays f32 even at 1M
    const auto nc_rep = maya::policy::resolve_nemochonk_kv_format("auto", "", "", true, 256u, 256u, 128u, 1048576);
    require(nc_rep.ok && nc_rep.format == "f32" && nc_rep.total_row_bytes == 2560u,
            "nemochonk repeatable at 1M -> f32");

    // Explicit f16 overrides auto switch
    const auto nc_f16 = maya::policy::resolve_nemochonk_kv_format("f16", "", "", false, 256u, 256u, 128u, 1048576);
    require(nc_f16.ok && nc_f16.format == "f16", "nemochonk explicit f16 at 1M -> f16");
}

void test_model_runtime_defaults() {
    // 1. Qwen4-35B-A3B
    const auto q4_cuda = maya::policy::resolve_model_runtime_defaults("qwen4moe", "cuda", false, 0, 1048576);
    require(q4_cuda.kv_format == "q8" && q4_cuda.default_context == 32768 && q4_cuda.default_drafter == "mtp" &&
                q4_cuda.default_drafting == "auto" && q4_cuda.top_k == 20 && std::fabs(q4_cuda.top_p - 0.95f) < 1e-5f &&
                q4_cuda.thinking_budget == 32768 && !q4_cuda.ablate_default,
            "qwen4moe cuda defaults");
    const auto q4_sycl = maya::policy::resolve_model_runtime_defaults("qwen4moe", "sycl", false, 0, 1048576);
    require(q4_sycl.default_drafting == "off", "qwen4moe sycl drafting defaults off");

    // 2. GLM-5.3-Flash (base vs Maya-XS + indexer_quant env)
    const auto g_base = maya::policy::resolve_model_runtime_defaults("glm53", "cuda", false, 0, 1048576, "Maya-S", "");
    require(g_base.kv_preferred_v1 == "q8" && g_base.kv_format == "f16" && g_base.indexer_quant &&
                g_base.default_context == 32768 && g_base.reasoning_effort == "max" &&
                g_base.thinking_budget == 32768 && std::fabs(g_base.temperature - 1.0f) < 1e-5f &&
                g_base.default_drafter == "mtp",
            "glm53 base cuda defaults");
    const auto g_iq_off = maya::policy::resolve_model_runtime_defaults("glm53", "cuda", false, 0, 1048576, "Maya-S", "0");
    require(!g_iq_off.indexer_quant, "glm53 MAYA_INDEXER_QUANT=0 disables indexer_quant");
    const auto g_xs = maya::policy::resolve_model_runtime_defaults("glm53", "cuda", false, 0, 1048576, "Maya-XS", "");
    require(g_xs.default_context == 131072 && g_xs.thinking_budget == 8192 &&
                std::fabs(g_xs.temperature - 0.7f) < 1e-5f && std::fabs(g_xs.min_p - 0.05f) < 1e-5f,
            "glm53 Maya-XS overrides");
    const auto g_rep = maya::policy::resolve_model_runtime_defaults("glm53", "cuda", true, 0, 1048576, "Maya-S", "");
    require(g_rep.kv_format == "f32" && !g_rep.indexer_quant, "glm53 repeatable uses f32 and disables indexer_quant");

    // 3. DeepSeek-V4.1-Flash (base vs Maya-XS)
    const auto d_base = maya::policy::resolve_model_runtime_defaults("ds4", "cuda", false, 0, 1048576, "Maya-S", "");
    require(d_base.kv_preferred_v1 == "mla_fp4" && d_base.kv_format == "f16" && d_base.default_context == 65536 &&
                d_base.default_drafter == "dspark" && std::fabs(d_base.top_p - 1.0f) < 1e-5f,
            "ds4 base cuda defaults");
    const auto d_xs = maya::policy::resolve_model_runtime_defaults("ds4", "cuda", false, 0, 1048576, "1214-maya-xs", "");
    require(std::fabs(d_xs.temperature - 0.6f) < 1e-5f && d_xs.top_k == 20, "ds4 1214-maya-xs Balanced sampling");

    // 4. Hy4.1-Flash
    const auto h_64k = maya::policy::resolve_model_runtime_defaults("hy4", "cuda", false, 65536, 1048576);
    require(h_64k.kv_format == "f16" && h_64k.default_context == 65536 && h_64k.default_drafter == "dfly2" &&
                h_64k.draft_window == 5 && std::fabs(h_64k.draft_floor - 0.80f) < 1e-5f &&
                std::fabs(h_64k.temperature - 0.9f) < 1e-5f && std::fabs(h_64k.top_p - 1.0f) < 1e-5f,
            "hy4 64K defaults");
    const auto h_128k = maya::policy::resolve_model_runtime_defaults("hy4", "cuda", false, 131072, 1048576);
    require(h_128k.kv_format == "q8", "hy4 >= 128K auto switches to q8");

    // 5. Inkling 2 Mini
    const auto ik_gpu = maya::policy::resolve_model_runtime_defaults("ik2", "cuda", false, 0, 1048576);
    require(ik_gpu.kv_format == "fp8" && ik_gpu.thinking_budget == 0 && ik_gpu.draft_resident_only &&
                std::fabs(ik_gpu.top_p - 1.0f) < 1e-5f,
            "ik2 gpu defaults");

    // 6. NemoChonk Nano
    const auto nc_gpu = maya::policy::resolve_model_runtime_defaults("nemochonk", "cuda", false, 32768, 1048576);
    require(nc_gpu.kv_format == "f16" && nc_gpu.default_context == 32768 &&
                std::fabs(nc_gpu.min_p - 0.005f) < 1e-6f,
            "nemochonk 32K gpu defaults");
    const auto nc_512k = maya::policy::resolve_model_runtime_defaults("nemochonk", "cuda", false, 524288, 1048576);
    require(nc_512k.kv_format == "q8", "nemochonk 512K gpu defaults to q8");
}

void test_drafter_vram_reservation() {
    const uint64_t one_gib = 1ull << 30;
    // Hy4 BF16 MTP -> 0.56x, quantized MTP -> 1.0x, DFly2 -> +32 MiB
    const uint64_t hy4_bf16 = maya::policy::estimate_drafter_vram_reserve_bytes("hy4", "mtp", one_gib, 65536, 1, "f16", true);
    const uint64_t hy4_q    = maya::policy::estimate_drafter_vram_reserve_bytes("hy4", "mtp", one_gib, 65536, 1, "f16", false);
    const uint64_t hy4_dfly = maya::policy::estimate_drafter_vram_reserve_bytes("hy4", "dfly2", one_gib, 65536, 1, "f16", false);
    require(hy4_bf16 < hy4_q && hy4_q == one_gib, "hy4 bf16 mtp 0.56x scaling");
    require(hy4_dfly == one_gib + (32ull << 20), "hy4 dfly2 +32 MiB reserve");

    // DS4 32 MiB step rounding
    const uint64_t ds4_r = maya::policy::estimate_drafter_vram_reserve_bytes("ds4", "dspark", (33ull << 20));
    require(ds4_r == (64ull << 20), "ds4 rounds drafter VRAM to 32 MiB step");

    // NemoChonk MTP includes 1 extra sparse KV layer
    const uint64_t nc_q8 = maya::policy::estimate_drafter_vram_reserve_bytes("nemochonk", "mtp", 0u, 32768, 1, "q8");
    const uint64_t nc_f16 = maya::policy::estimate_drafter_vram_reserve_bytes("nemochonk", "mtp", 0u, 32768, 1, "f16");
    require(nc_q8 == 32768ull * 680ull && nc_f16 == 32768ull * 1280ull, "nemochonk MTP sparse KV bytes");
}

void test_probe_plan_v1_alignment() {
    require(maya::exec::default_context_for_model("qwen4moe") == 32768, "plan default ctx qwen4moe");
    require(maya::exec::default_context_for_model("ik2") == 32768, "plan default ctx ik2");
    require(maya::exec::default_context_for_model("nemochonk") == 32768, "plan default ctx nemochonk");
    require(maya::exec::default_context_for_model("glm53") == 32768, "plan default ctx glm53");
    require(maya::exec::default_context_for_model("ds4") == 65536, "plan default ctx ds4");
    require(maya::exec::default_context_for_model("hy4") == 65536, "plan default ctx hy4");

    maya::exec::HardwareProbe hw{};
    hw.schema            = 1;
    hw.os                = "linux";
    hw.cpu_arch          = "x86_64";
    hw.cpu_physical_cores = 16;
    hw.cpu_logical_cores = 32;
    hw.ram_total_mib     = 131072;
    hw.ram_available_mib = 110000;
    maya::exec::GpuProbeEntry g{};
    g.index          = 0;
    g.vendor         = "nvidia";
    g.backend        = "cuda";
    g.name           = "NVIDIA A100 80GB";
    g.arch           = "sm_80";
    g.vram_total_mib = 81920;
    g.vram_free_mib  = 79000;
    g.vram_usable_mib = 78000;
    g.vram_free_known = true;
    g.vram_usable_known = true;
    g.bw_gbps        = 1555.0;
    hw.gpus.push_back(g);

    // ik2 auto -> fp8
    maya::exec::FitPlanRequest r_ik2{};
    r_ik2.model_id  = "ik2";
    r_ik2.context   = 32768;
    r_ik2.kv_format = "auto";
    const auto p_ik2 = maya::exec::plan_model_fit(r_ik2, hw);
    require(p_ik2.fits && p_ik2.kv_format == "fp8", "plan ik2 auto -> fp8");

    // nemochonk 32K -> f16, 512K -> q8
    maya::exec::FitPlanRequest r_nc1{};
    r_nc1.model_id  = "nemochonk";
    r_nc1.context   = 32768;
    r_nc1.kv_format = "auto";
    const auto p_nc1 = maya::exec::plan_model_fit(r_nc1, hw);
    require(p_nc1.kv_format == "f16" && p_nc1.kv_row_bytes == 1280, "plan nemochonk 32K auto -> f16");

    maya::exec::FitPlanRequest r_nc2 = r_nc1;
    r_nc2.context                    = 524288;
    const auto p_nc2 = maya::exec::plan_model_fit(r_nc2, hw);
    require(p_nc2.kv_format == "q8" && p_nc2.kv_row_bytes == 680, "plan nemochonk 512K auto -> q8");

    // hy4 64K -> f16, 128K -> q8
    maya::exec::FitPlanRequest r_hy1{};
    r_hy1.model_id  = "hy4";
    r_hy1.context   = 65536;
    r_hy1.kv_format = "auto";
    const auto p_hy1 = maya::exec::plan_model_fit(r_hy1, hw);
    require(p_hy1.kv_format == "f16", "plan hy4 64K auto -> f16");

    maya::exec::FitPlanRequest r_hy2 = r_hy1;
    r_hy2.context                    = 131072;
    const auto p_hy2 = maya::exec::plan_model_fit(r_hy2, hw);
    require(p_hy2.kv_format == "q8", "plan hy4 128K auto -> q8");
}

}  // namespace

int main() {
    try {
        test_nemochonk_auto_kv_threshold();
        test_model_runtime_defaults();
        test_drafter_vram_reservation();
        test_probe_plan_v1_alignment();
        std::cout << "[PASS] ALL v205 v1-defaults & calibration policy C++ tests passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
