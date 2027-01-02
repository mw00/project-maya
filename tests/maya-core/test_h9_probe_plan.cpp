// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Project Maya - Maya-Core
//
// Task H9 unit & CLI tests: hardware probe JSON validity, unified 6-model fit
// planner (single-GPU, 4x homogeneous TP, asymmetric Lead+Helper, --parallel 4,
// f16/q8/fp4/seal4 KV formats, KV streaming), fail-closed rejection of
// out-of-scope models & corrupt inputs, and CLI --probe/--plan exit codes.

#include "gpu/q4a_glm53.h"
#include "gpu/q4a_nc.h"
#include "include/maya/vision_lend.h"
#include "q4_backend.h"
#include "q4_fitq.h"
#include "q4_mmproj.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/backend/pack_loader_h11.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/ik2_gpustore_box.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/probe_plan.h"
#include "src/exec/runtime_policy.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/vision/vision_live.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#    include <sys/wait.h>
#endif

extern "C" {
const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
}

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("test_h9_probe_plan FAILED: " + msg);
}

maya::exec::HardwareProbe make_host(int64_t ram_mib, const std::vector<maya::exec::GpuProbeEntry> &gpus,
                                    bool wsl2 = false, bool rotational = false) {
    maya::exec::HardwareProbe hw{};
    hw.schema              = 1;
    hw.os                  = "linux";
    hw.cpu_arch            = "x86_64";
    hw.cpu_logical_cores   = 16;
    hw.cpu_physical_cores  = 8;
    hw.isa.avx2            = true;
    hw.ram_total_mib       = ram_mib;
    hw.ram_available_mib   = ram_mib;
    hw.wsl2                = wsl2;
    hw.wsl_version         = wsl2 ? 2 : 0;
    hw.storage.path        = ".";
    hw.storage.kind        = rotational ? "rotational" : "non_rotational";
    hw.storage.rotational  = rotational;
    hw.storage.device_name = rotational ? "sda" : "nvme0n1";
    hw.available_backends  = {"cpu"};
    if (!gpus.empty()) {
        hw.available_backends.push_back(gpus[0].backend.empty() ? "cuda" : gpus[0].backend);
    }
    hw.gpus = gpus;
    return hw;
}

maya::exec::GpuProbeEntry make_gpu(int idx, const std::string &vendor, const std::string &name,
                                   const std::string &arch, int64_t total_mib, int64_t usable_mib,
                                   double bw_gbps, bool integrated = false) {
    maya::exec::GpuProbeEntry g{};
    g.index           = idx;
    g.vendor          = vendor;
    g.backend         = (vendor == "nvidia") ? "cuda" : (vendor == "amd" ? "hip" : (vendor == "intel" ? "sycl" : "metal"));
    g.name            = name;
    g.arch            = arch;
    g.vram_total_mib  = total_mib;
    g.vram_free_mib   = total_mib;
    g.vram_usable_mib = usable_mib;
    g.bw_gbps         = bw_gbps;
    g.integrated      = integrated;
    return g;
}

void verify_fit_plan_json_schema(const maya::exec::FitPlanResult &plan, bool expect_error) {
    const std::string text = maya::exec::fit_plan_to_json(plan);
    const auto        j    = q4::fitq_parse_json(text.data(), text.size(), "fit_plan");
    require(j.is_obj(), "fit plan JSON must be object");
    require(j.get("schema") && j.get("schema")->is_int() && j.get("schema")->i == 1, "schema == 1");
    require(j.get("model_id") && j.get("model_id")->is_str(), "model_id string");
    require(j.get("in_scope") && j.get("in_scope")->is_bool(), "in_scope bool");
    require(j.get("fits") && j.get("fits")->is_bool(), "fits bool");
    require(j.get("topology") && j.get("topology")->is_str(), "topology string");
    require(j.get("vram_need_mib") && j.get("vram_need_mib")->is_int(), "vram_need_mib int");
    require(j.get("vram_usable_mib") && j.get("vram_usable_mib")->is_int(), "vram_usable_mib int");
    require(j.get("ram_need_mib") && j.get("ram_need_mib")->is_int(), "ram_need_mib int");
    require(j.get("kv_streaming") && j.get("kv_streaming")->is_bool(), "kv_streaming bool");
    require(j.get("recommended_context") && j.get("recommended_context")->is_int(), "recommended_context int");
    require(j.get("recommended_parallel") && j.get("recommended_parallel")->is_int(), "recommended_parallel int");
    require(j.get("device_ledger") && j.get("device_ledger")->is_arr(), "device_ledger array");
    require(j.get("warnings") && j.get("warnings")->is_arr(), "warnings array");
    const auto *err = j.get("error");
    require(err != nullptr, "error field present");
    if (expect_error) {
        require(err->is_str() && !err->s.empty(), "expected non-empty error string");
        require(!j.get("fits")->b, "fits must be false on error");
    } else {
        require(err->is_null(), "expected error == null on valid plan");
    }
}

void test_hardware_probe_json() {
    maya::exec::HardwareProbeOptions opt{};
    opt.allow_env_override = false;
    opt.storage_probe = [](const std::string &) {
        maya::kv::StorageProbeResult r{};
        r.kind        = maya::kv::StorageKind::non_rotational;
        r.device_name = "nvme0n1";
        r.detail      = "unit-test mock ssd";
        return r;
    };
    q4_dev_info fake_dev{};
    fake_dev.index            = 0;
    fake_dev.backend          = "cuda";
    fake_dev.name             = "NVIDIA GeForce RTX 5060 Ti";
    fake_dev.arch             = "sm_120";
    fake_dev.mem_total        = 16ull << 30;
    fake_dev.mem_free         = 15ull << 30;
    fake_dev.measured_bw_gbps = 448.0;
    opt.runtime_devices.push_back(fake_dev);
    opt.available_backends = {"cpu", "cuda"};

    const auto probe = maya::exec::run_hardware_probe(opt);
    const std::string json_text = maya::exec::hardware_probe_to_json(probe);
    const auto j = q4::fitq_parse_json(json_text.data(), json_text.size(), "hardware_probe");

    require(j.is_obj(), "probe JSON root object");
    require(j.get("schema") && j.get("schema")->i == 1, "probe schema == 1");
    require(j.get("os") && j.get("os")->is_str() && !j.get("os")->s.empty(), "probe os");
    const auto *cpu = j.get("cpu");
    require(cpu && cpu->is_obj(), "probe cpu object");
    require(cpu->get("logical_cores") && cpu->get("logical_cores")->i >= 1, "logical_cores >= 1");
    const auto *isa = cpu->get("isa");
    require(isa && isa->is_obj(), "cpu.isa object");
    require(isa->get("avx2") && isa->get("avx2")->is_bool(), "isa.avx2 bool");
    require(isa->get("avx512") && isa->get("avx512")->is_bool(), "isa.avx512 bool");
    require(isa->get("avx_vnni") && isa->get("avx_vnni")->is_bool(), "isa.avx_vnni bool");
    require(isa->get("neon") && isa->get("neon")->is_bool(), "isa.neon bool");

    const auto *ram = j.get("ram");
    require(ram && ram->is_obj(), "ram object");
    require(ram->get("total_mib") && ram->get("total_mib")->i > 0, "ram.total_mib > 0");
    require(ram->get("available_mib") && ram->get("available_mib")->i >= 0, "ram.available_mib >= 0");
    require(j.get("wsl2") && j.get("wsl2")->is_bool(), "wsl2 bool");

    const auto *st = j.get("storage");
    require(st && st->is_obj(), "storage object");
    require(st->get("kind") && st->get("kind")->s == "non_rotational", "storage.kind");
    require(st->get("rotational") && !st->get("rotational")->b, "storage.rotational false");
    require(st->get("device") && st->get("device")->s == "nvme0n1", "storage.device");

    const auto *rt = j.get("runtimes");
    require(rt && rt->is_obj() && rt->get("cuda") && rt->get("cuda")->b, "runtimes.cuda true");

    const auto *gpus = j.get("gpus");
    require(gpus && gpus->is_arr() && gpus->arr.size() == 1u, "gpus len == 1");
    const auto &g0 = gpus->arr[0];
    require(g0.get("vendor") && g0.get("vendor")->s == "nvidia", "gpu0 vendor nvidia");
    require(g0.get("arch") && g0.get("arch")->s == "sm_120", "gpu0 arch sm_120");
    require(g0.get("vram_mib") && g0.get("vram_mib")->i == 16384, "gpu0 vram_mib == 16384");
    require(g0.get("vram_usable_mib") && g0.get("vram_usable_mib")->i > 0, "gpu0 usable > 0");

    require(!maya::exec::hardware_probe_to_text(probe).empty(), "probe text non-empty");
    std::cout << "  PASS  h9/hardware_probe_json\n";
}

void test_six_in_scope_models_topologies() {
    const std::vector<std::string> models = {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"};

    // 1. Single large GPU (80 GiB): every one of the 6 in-scope models fits cleanly as "single".
    const auto single_80g = make_host(
        131072, {make_gpu(0, "nvidia", "NVIDIA A100 80GB", "sm_80", 81920, 79000, 1555.0)});
    for (const auto &mid : models) {
        maya::exec::FitPlanRequest req{};
        req.model_id  = mid;
        req.context   = 32768;
        req.parallel  = 1;
        req.kv_format = "q8";
        const auto plan = maya::exec::plan_model_fit(req, single_80g);
        verify_fit_plan_json_schema(plan, false);
        require(plan.in_scope, mid + " single: in_scope");
        require(plan.fits, mid + " single 80G: fits");
        require(plan.topology == "single", mid + " single: topology == single");
        require(!plan.kv_streaming, mid + " single 80G: no kv_streaming needed");
        require(plan.vram_need_mib > 0 && plan.vram_need_mib <= plan.vram_usable_mib, mid + " single VRAM bounds");
    }
    std::cout << "  PASS  h9/six_models_single_gpu\n";

    // 2. 4x homogeneous RTX 5060 Ti 16 GiB (14.5 GiB usable each = 58 GiB total): TP across all 6 models.
    const auto quad_5060ti = make_host(
        131072, {
                    make_gpu(0, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                    make_gpu(1, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                    make_gpu(2, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                    make_gpu(3, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                });
    for (const auto &mid : models) {
        maya::exec::FitPlanRequest req{};
        req.model_id  = mid;
        req.context   = 65536;
        req.parallel  = 2;
        req.kv_format = "q8";
        const auto plan = maya::exec::plan_model_fit(req, quad_5060ti);
        verify_fit_plan_json_schema(plan, false);
        require(plan.in_scope, mid + " 4xTP: in_scope");
        require(plan.fits, mid + " 4xTP: fits");
        // W5_N3 P1-01/P1-02: ik2 has no live intra-layer TP executor and falls back cleanly to pipeline.
        const std::string expected_topo = (mid == "ik2") ? "pipeline" : "tp";
        require(plan.topology == expected_topo,
                mid + " 4xTP: expected " + expected_topo + ", got " + plan.topology);
        require(plan.vram_usable_mib == 4 * 14800, mid + " 4xTP: aggregate usable VRAM");
    }
    std::cout << "  PASS  h9/six_models_4x_homogeneous_tp\n";

    // 3. Asymmetric Lead+Helper: RTX 3090 (24 GiB, 936 GB/s) + RTX 5060 Ti (16 GiB, 448 GB/s).
    const auto asym_rig = make_host(
        131072, {
                    make_gpu(0, "nvidia", "RTX 3090", "sm_86", 24576, 22528, 936.0),
                    make_gpu(1, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14848, 448.0),
                });
    for (const auto &mid : models) {
        maya::exec::FitPlanRequest req{};
        req.model_id  = mid;
        req.context   = 65536;
        req.parallel  = 2;
        req.kv_format = "q8";
        const auto plan = maya::exec::plan_model_fit(req, asym_rig);
        verify_fit_plan_json_schema(plan, false);
        require(plan.in_scope, mid + " asym: in_scope");
        require(plan.fits, mid + " asym: fits");
        require(plan.topology == "lead-helper", mid + " asym: expected lead-helper, got " + plan.topology);
    }
    std::cout << "  PASS  h9/six_models_asymmetric_lead_helper\n";
}

void test_parallel_kv_formats_and_streaming() {
    // 1. KV cache format footprint ordering: f16 > q8 > fp4 == seal4.
    const auto big_gpu = make_host(
        65536, {make_gpu(0, "nvidia", "RTX 5090", "sm_120", 32768, 30720, 1792.0)});
    auto plan_kv = [&](const std::string &kv, int par) {
        maya::exec::FitPlanRequest req{};
        req.model_id  = "hy4";
        req.context   = 131072;
        req.parallel  = par;
        req.kv_format = kv;
        return maya::exec::plan_model_fit(req, big_gpu);
    };
    const auto p_f16   = plan_kv("f16", 1);
    const auto p_q8    = plan_kv("q8", 1);
    const auto p_fp4   = plan_kv("fp4", 1);
    const auto p_seal4 = plan_kv("seal4", 1);
    verify_fit_plan_json_schema(p_f16, false);
    verify_fit_plan_json_schema(p_q8, false);
    verify_fit_plan_json_schema(p_fp4, false);
    verify_fit_plan_json_schema(p_seal4, false);
    require(p_f16.kv_mib > p_q8.kv_mib, "f16 KV > q8 KV");
    require(p_q8.kv_mib > p_fp4.kv_mib, "q8 KV > fp4 KV");
    require(p_fp4.kv_mib == p_seal4.kv_mib, "fp4 KV == seal4 KV");
    require(p_seal4.kv_format == "seal4", "seal4 preserved");

    // 2. --parallel 4 scales KV monotonically vs --parallel 1.
    const auto p_par4 = plan_kv("q8", 4);
    verify_fit_plan_json_schema(p_par4, false);
    require(p_par4.kv_mib >= p_q8.kv_mib * 3, "parallel=4 KV scales up");
    require(p_par4.fits, "hy4 q8 parallel=4 fits on 32GB GPU");
    require(p_par4.recommended_parallel == 4, "recommended_parallel == 4");

    // 3. Single 24 GiB GPU + 64 GiB RAM with hy4 @ 131072 context, parallel 4, f16 KV -> triggers KV streaming!
    const auto gpu_24g_64g_ram = make_host(
        65536, {make_gpu(0, "nvidia", "RTX 3090", "sm_86", 24576, 23000, 936.0)});
    maya::exec::FitPlanRequest stream_req{};
    stream_req.model_id  = "hy4";
    stream_req.context   = 131072;
    stream_req.parallel  = 4;
    stream_req.kv_format = "f16";
    const auto p_stream = maya::exec::plan_model_fit(stream_req, gpu_24g_64g_ram);
    verify_fit_plan_json_schema(p_stream, false);
    require(p_stream.fits, "KV streaming fits with 64 GiB RAM");
    require(p_stream.kv_streaming, "kv_streaming must activate when full KV exceeds 24 GiB VRAM");
    require(p_stream.kv_streaming_ram_mib > 8000, "streamed KV RAM > 8 GiB");
    require(p_stream.ram_need_mib >= p_stream.kv_streaming_ram_mib, "ram_need_mib includes streamed KV");

    // 4. Same GPU & request, but host only has 4096 MiB RAM -> KV streaming does NOT fit!
    const auto gpu_24g_4g_ram = make_host(
        4096, {make_gpu(0, "nvidia", "RTX 3090", "sm_86", 24576, 23000, 936.0)});
    const auto p_no_ram = maya::exec::plan_model_fit(stream_req, gpu_24g_4g_ram);
    verify_fit_plan_json_schema(p_no_ram, false);
    require(!p_no_ram.fits, "insufficient host RAM must report fits=false");
    require(p_no_ram.recommended_context < stream_req.context || p_no_ram.recommended_parallel < stream_req.parallel,
            "recommended context/parallel must scale down when !fits");

    // 5. Rotational HDD & WSL2 warnings.
    const auto wsl_hdd = make_host(
        65536, {make_gpu(0, "nvidia", "RTX 3090", "sm_86", 24576, 23000, 936.0)}, /*wsl2=*/true, /*rotational=*/true);
    const auto p_warn = maya::exec::plan_model_fit(stream_req, wsl_hdd);
    bool saw_rot = false, saw_wsl = false;
    for (const auto &w : p_warn.warnings) {
        if (w.find("rotational") != std::string::npos) saw_rot = true;
        if (w.find("WSL2") != std::string::npos) saw_wsl = true;
    }
    require(saw_rot, "expected rotational HDD warning");
    require(saw_wsl, "expected WSL2 896 MiB pinned warning");
    std::cout << "  PASS  h9/parallel_kv_formats_and_streaming\n";
}

void test_fail_closed_out_of_scope_and_corrupt_inputs() {
    const auto good_hw = make_host(
        65536, {make_gpu(0, "nvidia", "RTX 4090", "sm_89", 24576, 22528, 1008.0)});

    // Out-of-scope models must fail closed.
    const std::vector<std::string> out_of_scope = {
        "mm3", "ling", "qwen38", "glm53-744b", "ik2-small", "", "future-model-999",
    };
    for (const auto &bad_id : out_of_scope) {
        maya::exec::FitPlanRequest req{};
        req.model_id = bad_id;
        req.context  = 32768;
        req.parallel = 1;
        const auto plan = maya::exec::plan_model_fit(req, good_hw);
        verify_fit_plan_json_schema(plan, true);
        require(!plan.in_scope, "out-of-scope '" + bad_id + "' must have in_scope=false");
        require(!plan.fits, "out-of-scope '" + bad_id + "' must have fits=false");
        require(!plan.error.empty(), "out-of-scope '" + bad_id + "' must set error");
    }

    // Corrupt request inputs.
    {
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        r.context  = 0;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        r.context  = -4096;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        r.parallel = 0;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        r.parallel = -1;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        r.parallel = 9;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id    = "hy4";
        r.model_bytes = -100;
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        maya::exec::FitPlanRequest r{};
        r.model_id  = "hy4";
        r.kv_format = "bogus_kv";
        const auto p = maya::exec::plan_model_fit(r, good_hw);
        verify_fit_plan_json_schema(p, true);
    }

    // Corrupt hardware probe inputs (negative VRAM, negative RAM, zero cores).
    {
        auto bad_hw = good_hw;
        bad_hw.gpus[0].vram_total_mib = -8192;
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        const auto p = maya::exec::plan_model_fit(r, bad_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        auto bad_hw = good_hw;
        bad_hw.gpus[0].vram_usable_mib = -1;
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        const auto p = maya::exec::plan_model_fit(r, bad_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        auto bad_hw = good_hw;
        bad_hw.ram_total_mib = -1;
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        const auto p = maya::exec::plan_model_fit(r, bad_hw);
        verify_fit_plan_json_schema(p, true);
    }
    {
        auto bad_hw = good_hw;
        bad_hw.cpu_logical_cores = 0;
        maya::exec::FitPlanRequest r{};
        r.model_id = "hy4";
        const auto p = maya::exec::plan_model_fit(r, bad_hw);
        verify_fit_plan_json_schema(p, true);
    }
    std::cout << "  PASS  h9/fail_closed_out_of_scope_and_corrupt\n";
}

struct CmdOutput {
    int         exit_code = -1;
    std::string stdout_text;
};

CmdOutput run_cli_cmd(const std::string &cmd) {
    CmdOutput out{};
#if defined(_WIN32)
    std::FILE *fp = _popen((cmd + " 2>NUL").c_str(), "r");
#else
    std::FILE *fp = popen((cmd + " 2>/dev/null").c_str(), "r");
#endif
    require(fp != nullptr, "popen failed for: " + cmd);
    char buf[1024];
    while (std::fgets(buf, sizeof buf, fp) != nullptr) {
        out.stdout_text += buf;
    }
#if defined(_WIN32)
    out.exit_code = _pclose(fp);
#else
    const int st = pclose(fp);
    out.exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
    return out;
}

void test_cli_probe_and_plan(const std::string &exe) {
    if (exe.empty() || !std::filesystem::is_regular_file(exe)) {
        std::cout << "  SKIP  h9/cli_probe_and_plan (maya-core binary not found)\n";
        return;
    }
    const std::string qexe = "\"" + exe + "\"";

    // 1. --probe --json -> exit 0, valid JSON
    {
        const auto r = run_cli_cmd(qexe + " --probe --json");
        require(r.exit_code == 0, "--probe --json exit 0, got " + std::to_string(r.exit_code));
        const auto j = q4::fitq_parse_json(r.stdout_text.data(), r.stdout_text.size(), "cli_probe");
        require(j.is_obj() && j.get("schema") && j.get("schema")->i == 1, "cli --probe schema == 1");
        require(j.get("os") && j.get("os")->is_str(), "cli --probe os");
        require(j.get("cpu") && j.get("cpu")->is_obj(), "cli --probe cpu");
        require(j.get("ram") && j.get("ram")->is_obj(), "cli --probe ram");
        require(j.get("gpus") && j.get("gpus")->is_arr(), "cli --probe gpus");
    }

    // 2. --plan hy4 --context 131072 --parallel 4 --json -> exit 0, valid JSON
    {
        const auto r = run_cli_cmd(qexe + " --plan hy4 --context 131072 --parallel 4 --json");
        require(r.exit_code == 0, "--plan hy4 exit 0, got " + std::to_string(r.exit_code));
        const auto j = q4::fitq_parse_json(r.stdout_text.data(), r.stdout_text.size(), "cli_plan_hy4");
        require(j.is_obj() && j.get("model_id") && j.get("model_id")->s == "hy4", "cli plan model_id hy4");
        require(j.get("in_scope") && j.get("in_scope")->b, "cli plan hy4 in_scope");
        require(j.get("error") && j.get("error")->is_null(), "cli plan hy4 error null");
    }

    // 3. --plan ds4 --kv fp4 --model-bytes 34359738368 --json and --kv seal4 -> exit 0
    {
        const auto r1 = run_cli_cmd(qexe + " --plan ds4 --context 65536 --parallel 2 --kv fp4 --model-bytes 34359738368 --json");
        require(r1.exit_code == 0, "--plan ds4 fp4 exit 0");
        const auto j1 = q4::fitq_parse_json(r1.stdout_text.data(), r1.stdout_text.size(), "cli_plan_ds4");
        require(j1.get("kv_format") && j1.get("kv_format")->s == "fp4", "cli plan ds4 kv_format fp4");

        const auto r2 = run_cli_cmd(qexe + " --plan hy4 --context 65536 --kv seal4 --json");
        require(r2.exit_code == 0, "--plan hy4 seal4 exit 0");
        const auto j2 = q4::fitq_parse_json(r2.stdout_text.data(), r2.stdout_text.size(), "cli_plan_seal4");
        require(j2.get("kv_format") && j2.get("kv_format")->s == "seal4", "cli plan hy4 kv_format seal4");
    }

    // 4. Out-of-scope models -> exit 2 + structured JSON error
    for (const std::string &bad_id : std::vector<std::string>{"mm3", "ling", "qwen38", "glm53-744b", "ik2-small"}) {
        const auto r = run_cli_cmd(qexe + " --plan " + bad_id + " --json");
        require(r.exit_code == 2, "--plan " + bad_id + " exit 2, got " + std::to_string(r.exit_code));
        const auto j = q4::fitq_parse_json(r.stdout_text.data(), r.stdout_text.size(), "cli_plan_oos");
        require(j.get("in_scope") && !j.get("in_scope")->b, bad_id + " in_scope false");
        require(j.get("fits") && !j.get("fits")->b, bad_id + " fits false");
        require(j.get("error") && j.get("error")->is_str() && !j.get("error")->s.empty(), bad_id + " error string");
    }

    // 5. Corrupt CLI arguments -> exit 2 + structured JSON error
    {
        const auto r1 = run_cli_cmd(qexe + " --plan hy4 --context 0 --json");
        require(r1.exit_code == 2, "--plan --context 0 exit 2");
        const auto j1 = q4::fitq_parse_json(r1.stdout_text.data(), r1.stdout_text.size(), "cli_plan_bad_ctx");
        require(j1.get("error") && j1.get("error")->is_str(), "--context 0 structured error");

        const auto r2 = run_cli_cmd(qexe + " --plan hy4 --parallel 0 --json");
        require(r2.exit_code == 2, "--plan --parallel 0 exit 2");
        const auto j2 = q4::fitq_parse_json(r2.stdout_text.data(), r2.stdout_text.size(), "cli_plan_bad_par");
        require(j2.get("error") && j2.get("error")->is_str(), "--parallel 0 structured error");
    }

    // 6. NemoChonk KV planning & execution agreement (auto F16, repeatable F32, active/inactive draft row, Q8 refusal).
    {
        // Default --drafting auto with parallel=1 enables MTP on NemoChonk -> active F16 draft row (1,280 B/row, 40 MiB at 32K).
        const auto r_auto = run_cli_cmd(qexe + " --plan nemochonk --context 32768 --parallel 1 --json");
        require(r_auto.exit_code == 0 || r_auto.exit_code == 1, "--plan nemochonk auto exit 0/1");
        const auto ja = q4::fitq_parse_json(r_auto.stdout_text.data(), r_auto.stdout_text.size(), "cli_plan_nc_auto");
        require(ja.get("kv_format") && ja.get("kv_format")->s == "f16", "cli plan nc auto -> f16");
        require(ja.get("trunk_kv_format") && ja.get("trunk_kv_format")->s == "f16", "cli plan nc trunk -> f16");
        require(ja.get("draft_kv_active") && ja.get("draft_kv_active")->b, "cli plan nc auto draft active (parallel=1)");
        require(ja.get("draft_kv_format") && ja.get("draft_kv_format")->s == "f16", "cli plan nc auto draft format f16");
        require(ja.get("kv_row_bytes") && ja.get("kv_row_bytes")->i == 1280, "cli plan nc f16 row == 1280 B");
        require(ja.get("draft_kv_row_bytes") && ja.get("draft_kv_row_bytes")->i == 1280, "cli plan nc auto draft row == 1280 B");
        require(ja.get("draft_kv_mib") && ja.get("draft_kv_mib")->i == 40, "cli plan nc auto 32k draft == 40 MiB");

        // Explicit --drafting off -> inactive draft row (format="none", 0 B/row, 0 MiB).
        const auto r_off = run_cli_cmd(qexe + " --plan nemochonk --drafting off --context 32768 --parallel 1 --json");
        require(r_off.exit_code == 0 || r_off.exit_code == 1, "--plan nemochonk off exit 0/1");
        const auto jo = q4::fitq_parse_json(r_off.stdout_text.data(), r_off.stdout_text.size(), "cli_plan_nc_off");
        require(jo.get("kv_format") && jo.get("kv_format")->s == "f16", "cli plan nc off -> f16");
        require(jo.get("draft_kv_active") && !jo.get("draft_kv_active")->b, "cli plan nc off draft inactive");
        require(jo.get("draft_kv_format") && jo.get("draft_kv_format")->s == "none", "cli plan nc off draft format none");
        require(jo.get("draft_kv_row_bytes") && jo.get("draft_kv_row_bytes")->i == 0, "cli plan nc off draft row == 0");
        require(jo.get("draft_kv_mib") && jo.get("draft_kv_mib")->i == 0, "cli plan nc off draft MiB == 0");

        const auto r_rep = run_cli_cmd(qexe + " --plan nemochonk --repeatable --drafting off --context 32768 --parallel 1 --json");
        require(r_rep.exit_code == 0 || r_rep.exit_code == 1, "--plan nemochonk repeatable exit 0/1");
        const auto jr = q4::fitq_parse_json(r_rep.stdout_text.data(), r_rep.stdout_text.size(), "cli_plan_nc_rep");
        require(jr.get("kv_format") && jr.get("kv_format")->s == "f32", "cli plan nc repeatable -> f32");
        require(jr.get("kv_row_bytes") && jr.get("kv_row_bytes")->i == 2560, "cli plan nc f32 row == 2560 B");

        const auto r_mtp = run_cli_cmd(qexe + " --plan nemochonk --drafting mtp --context 32768 --parallel 1 --json");
        require(r_mtp.exit_code == 0 || r_mtp.exit_code == 1, "--plan nemochonk mtp exit 0/1");
        const auto jm = q4::fitq_parse_json(r_mtp.stdout_text.data(), r_mtp.stdout_text.size(), "cli_plan_nc_mtp");
        require(jm.get("draft_kv_active") && jm.get("draft_kv_active")->b, "cli plan nc mtp draft active");
        require(jm.get("draft_kv_format") && jm.get("draft_kv_format")->s == "f16", "cli plan nc mtp draft format f16");
        require(jm.get("draft_kv_row_bytes") && jm.get("draft_kv_row_bytes")->i == 1280, "cli plan nc mtp draft row == 1280 B");
        require(jm.get("draft_kv_mib") && jm.get("draft_kv_mib")->i == 40, "cli plan nc mtp 32k draft == 40 MiB");

        const auto r_q8 = run_cli_cmd(qexe + " --plan nemochonk --kv q8 --drafting mtp --context 32768 --parallel 1 --json");
        require(r_q8.exit_code == 0 || r_q8.exit_code == 1, "--plan nemochonk q8 exit 0/1");
        const auto jq8 = q4::fitq_parse_json(r_q8.stdout_text.data(), r_q8.stdout_text.size(), "cli_plan_nc_q8");
        require(jq8.get("kv_format") && jq8.get("kv_format")->s == "q8", "cli plan nc q8 -> q8");
        require(jq8.get("kv_row_bytes") && jq8.get("kv_row_bytes")->i == 680, "cli plan nc q8 row == 680 B");
        require(jq8.get("draft_kv_format") && jq8.get("draft_kv_format")->s == "q8", "cli plan nc mtp draft format q8");
        require(jq8.get("draft_kv_row_bytes") && jq8.get("draft_kv_row_bytes")->i == 680, "cli plan nc mtp q8 draft row == 680 B");

        for (const std::string &bad_kv : std::vector<std::string>{"--kv q4_0", "--kv fp8", "--k q8 --v f16", "--k f16 --v f32"}) {
            const auto rq = run_cli_cmd(qexe + " --plan nemochonk " + bad_kv + " --json");
            require(rq.exit_code == 2, "--plan nemochonk " + bad_kv + " must exit 2");
            const auto jq = q4::fitq_parse_json(rq.stdout_text.data(), rq.stdout_text.size(), "cli_plan_nc_bad_kv");
            require(jq.get("error") && jq.get("error")->is_str() && !jq.get("error")->s.empty(),
                    "--plan nemochonk " + bad_kv + " structured error");
        }
    }

    std::cout << "  PASS  h9/cli_probe_and_plan\n";
}

void test_nemochonk_kv_planning_agreement() {
    const auto big_gpu = make_host(
        131072, {make_gpu(0, "nvidia", "NVIDIA A100 80GB", "sm_80", 81920, 79000, 1555.0)});

    // Default (non-repeatable): f16, 1,280 B/active sparse layer/row, 8 trunk sparse layers -> 320 MiB at 32K, draft inactive.
    {
        maya::exec::FitPlanRequest req{};
        req.model_id  = "nemochonk";
        req.context   = 32768;
        req.parallel  = 1;
        req.kv_format = "auto";
        const auto p = maya::exec::plan_model_fit(req, big_gpu);
        verify_fit_plan_json_schema(p, false);
        require(p.fits, "nc auto fits 80G");
        require(p.kv_format == "f16" && p.trunk_kv_format == "f16", "nc auto defaults to f16");
        require(!p.draft_kv_active && p.draft_kv_format == "none", "nc auto draft inactive");
        require(p.kv_row_bytes == 1280u && p.draft_kv_row_bytes == 0u, "nc f16 row 1280 B, inactive draft 0 B");
        require(p.kv_mib == 320u && p.draft_kv_mib == 0u, "nc 8 layers * 32768 * 1280 B == 320 MiB");
    }

    // Repeatable default: f32, 2,560 B/active sparse layer/row -> 640 MiB at 32K.
    {
        maya::exec::FitPlanRequest req{};
        req.model_id   = "nemochonk";
        req.context    = 32768;
        req.parallel   = 1;
        req.kv_format  = "auto";
        req.repeatable = true;
        const auto p = maya::exec::plan_model_fit(req, big_gpu);
        require(p.fits && p.kv_format == "f32" && p.trunk_kv_format == "f32", "nc repeatable defaults to f32");
        require(p.kv_row_bytes == 2560u && p.kv_mib == 640u, "nc repeatable f32 640 MiB");
    }

    // Active MTP adds 1 sparse draft layer (1,280 B/row F16 -> +40 MiB at 32K; 2,560 B/row F32 -> +80 MiB).
    {
        maya::exec::FitPlanRequest req{};
        req.model_id   = "nemochonk";
        req.context    = 32768;
        req.parallel   = 1;
        req.kv_format  = "f16";
        req.mtp_active = true;
        const auto p = maya::exec::plan_model_fit(req, big_gpu);
        require(p.fits && p.draft_kv_active && p.draft_kv_format == "f16", "nc mtp active f16");
        require(p.kv_row_bytes == 1280u && p.draft_kv_row_bytes == 1280u, "nc mtp row sizes 1280/1280");
        require(p.draft_kv_mib == 40u && p.kv_mib == 360u, "nc mtp draft 40 MiB, total KV 360 MiB");
    }

    // Explicit Q8 is supported on NemoChonk (680 B/row: 272 K + 272 V + 136 KI).
    {
        maya::exec::FitPlanRequest req{};
        req.model_id   = "nemochonk";
        req.context    = 32768;
        req.parallel   = 1;
        req.kv_format  = "q8";
        req.mtp_active = true;
        const auto p = maya::exec::plan_model_fit(req, big_gpu);
        require(p.fits && p.kv_format == "q8" && p.draft_kv_active && p.draft_kv_format == "q8",
                "nc mtp active q8");
        require(p.kv_row_bytes == 680u && p.draft_kv_row_bytes == 680u, "nc mtp q8 row sizes 680/680");
        require(p.draft_kv_mib == 22u && p.kv_mib == 192u, "nc mtp q8 draft 22 MiB, total KV 192 MiB");
    }

    // Unsupported formats and asymmetric K/V must fail cleanly with error.
    for (const auto &bad : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"q4_0", "", ""},
             {"fp8", "", ""},
             {"auto", "q8", "f16"},
             {"auto", "f16", "f32"},
         }) {
        maya::exec::FitPlanRequest req{};
        req.model_id    = "nemochonk";
        req.context     = 32768;
        req.parallel    = 1;
        req.kv_format   = std::get<0>(bad);
        req.kv_k_format = std::get<1>(bad);
        req.kv_v_format = std::get<2>(bad);
        const auto p = maya::exec::plan_model_fit(req, big_gpu);
        require(!p.fits && !p.error.empty(), "nc unsupported KV must fail closed");
    }
    std::cout << "  PASS  h9/nemochonk_kv_planning_agreement\n";
}

// ---- Track N5 regression tests: R3 device memory ledger + small-VRAM + GLM TP=2 ----

void set_test_env(const char *k, const char *v) {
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

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        dir = std::filesystem::temp_directory_path() /
              ("maya_h9_n5_" + tag + "_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

struct MiniGgufWriter {
    struct TensorEntry {
        std::string          name;
        std::vector<int64_t> dims;
        uint32_t             type = q4::T_F32;
        std::vector<uint8_t> bytes;
    };
    std::vector<uint8_t>     kv_buf;
    uint64_t                 kv_count = 0;
    std::vector<TensorEntry> tensors;

    static void put_u32(std::vector<uint8_t> &b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    static void put_u64(std::vector<uint8_t> &b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    static void put_f32(std::vector<uint8_t> &b, float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(b, u);
    }
    static void put_str(std::vector<uint8_t> &b, const std::string &s) {
        put_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string &k, const std::string &v) {
        put_str(kv_buf, k); put_u32(kv_buf, 8u); put_str(kv_buf, v); ++kv_count;
    }
    void add_u32(const std::string &k, uint32_t v) {
        put_str(kv_buf, k); put_u32(kv_buf, 4u); put_u32(kv_buf, v); ++kv_count;
    }
    void add_f32(const std::string &k, float v) {
        put_str(kv_buf, k); put_u32(kv_buf, 6u); put_f32(kv_buf, v); ++kv_count;
    }
    void add_bool(const std::string &k, bool v) {
        put_str(kv_buf, k); put_u32(kv_buf, 7u); kv_buf.push_back(v ? 1u : 0u); ++kv_count;
    }
    void add_bool_arr(const std::string &k, const std::vector<uint8_t> &arr) {
        put_str(kv_buf, k); put_u32(kv_buf, 9u); put_u32(kv_buf, 7u); put_u64(kv_buf, arr.size());
        for (uint8_t v : arr) kv_buf.push_back(v ? 1u : 0u);
        ++kv_count;
    }
    void add_f32_arr(const std::string &k, const std::vector<float> &arr) {
        put_str(kv_buf, k); put_u32(kv_buf, 9u); put_u32(kv_buf, 6u); put_u64(kv_buf, arr.size());
        for (float v : arr) put_f32(kv_buf, v);
        ++kv_count;
    }
    void add_u32_arr(const std::string &k, const std::vector<uint32_t> &arr) {
        put_str(kv_buf, k); put_u32(kv_buf, 9u); put_u32(kv_buf, 4u); put_u64(kv_buf, arr.size());
        for (uint32_t v : arr) put_u32(kv_buf, v);
        ++kv_count;
    }
    void add_tensor(const std::string &name, std::vector<int64_t> dims, const std::vector<float> &vals,
                    uint32_t type = q4::T_F32) {
        TensorEntry t{};
        t.name = name;
        t.dims = std::move(dims);
        t.type = type;
        if (type == q4::T_F32) {
            t.bytes.resize(vals.size() * sizeof(float));
            std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        } else if (type == q4::T_F16) {
            t.bytes.resize(vals.size() * sizeof(uint16_t));
            for (size_t i = 0; i < vals.size(); ++i) {
                const uint16_t h = q4::fp32_to_fp16(vals[i]);
                t.bytes[2 * i + 0] = static_cast<uint8_t>(h & 0xffu);
                t.bytes[2 * i + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
            }
        } else {
            throw std::runtime_error("MiniGgufWriter: unsupported type");
        }
        tensors.push_back(std::move(t));
    }
    void write(const std::string &path) const {
        std::vector<uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        put_u32(out, 3u);
        put_u64(out, tensors.size());
        put_u64(out, kv_count);
        out.insert(out.end(), kv_buf.begin(), kv_buf.end());

        uint64_t off = 0;
        std::vector<uint64_t> offs;
        offs.reserve(tensors.size());
        for (const auto &t : tensors) {
            off = (off + 31ull) & ~31ull;
            offs.push_back(off);
            off += t.bytes.size();
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto &t = tensors[i];
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (int64_t d : t.dims) put_u64(out, static_cast<uint64_t>(d));
            put_u32(out, t.type);
            put_u64(out, offs[i]);
        }
        while ((out.size() & 31u) != 0u) out.push_back(0u);
        const size_t base = out.size();
        for (size_t i = 0; i < tensors.size(); ++i) {
            while (out.size() < base + offs[i]) out.push_back(0u);
            out.insert(out.end(), tensors[i].bytes.begin(), tensors[i].bytes.end());
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(f), "cannot write synthetic GGUF: " + path);
        f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    }
};

std::vector<float> det_vals(size_t n, uint32_t seed, float scale = 0.05f) {
    std::vector<float> out(n);
    uint64_t s = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ull);
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const float u = static_cast<float>((s * 0x2545f4914f6cdd1dull) >> 40) * (1.0f / 16777216.0f);
        out[i]        = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

std::vector<float> const_vals(size_t n, float v) { return std::vector<float>(n, v); }

double cosine_sim_vec(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void write_tiny_pixtral_mmproj(const std::string &path, uint32_t text_embd) {
    constexpr uint32_t kVe = 16, kVh = 2, kVff = 32, kPatch = 2, kMerge = 2, kImg = 8;
    MiniGgufWriter w;
    w.add_str("general.architecture", "clip");
    w.add_bool("clip.has_vision_encoder", true);
    w.add_str("clip.projector_type", "pixtral");
    w.add_u32("clip.vision.embedding_length", kVe);
    w.add_u32("clip.vision.block_count", 1u);
    w.add_u32("clip.vision.attention.head_count", kVh);
    w.add_u32("clip.vision.feed_forward_length", kVff);
    w.add_u32("clip.vision.projection_dim", text_embd);
    w.add_u32("clip.vision.patch_size", kPatch);
    w.add_u32("clip.vision.spatial_merge_size", kMerge);
    w.add_u32("clip.vision.image_size", kImg);
    w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    w.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    w.add_tensor("v.patch_embd.weight", {kPatch, kPatch, 3, kVe}, det_vals(kPatch * kPatch * 3 * kVe, 10));
    w.add_tensor("v.pre_ln.weight", {kVe}, const_vals(kVe, 1.0f));
    w.add_tensor("v.blk.0.ln1.weight", {kVe}, const_vals(kVe, 1.0f));
    w.add_tensor("v.blk.0.attn_q.weight", {kVe, kVe}, det_vals(kVe * kVe, 11));
    w.add_tensor("v.blk.0.attn_k.weight", {kVe, kVe}, det_vals(kVe * kVe, 12));
    w.add_tensor("v.blk.0.attn_v.weight", {kVe, kVe}, det_vals(kVe * kVe, 13));
    w.add_tensor("v.blk.0.attn_out.weight", {kVe, kVe}, det_vals(kVe * kVe, 14));
    w.add_tensor("v.blk.0.ln2.weight", {kVe}, const_vals(kVe, 1.0f));
    w.add_tensor("v.blk.0.ffn_gate.weight", {kVe, kVff}, det_vals(kVe * kVff, 15));
    w.add_tensor("v.blk.0.ffn_up.weight", {kVe, kVff}, det_vals(kVe * kVff, 16));
    w.add_tensor("v.blk.0.ffn_down.weight", {kVff, kVe}, det_vals(kVff * kVe, 17));
    w.add_tensor("mm.patch_merger.weight", {kVe * kMerge * kMerge, kVe}, det_vals(kVe * kMerge * kMerge * kVe, 18));
    w.add_tensor("mm.0.weight", {kVe * kMerge * kMerge, text_embd},
                 det_vals(kVe * kMerge * kMerge * text_embd, 19));
    w.add_tensor("mm.0.bias", {text_embd}, const_vals(text_embd, 0.0f));
    w.add_tensor("mm.2.weight", {text_embd, text_embd}, det_vals(text_embd * text_embd, 20));
    w.add_tensor("mm.2.bias", {text_embd}, const_vals(text_embd, 0.0f));
    w.write(path);
}

// Synthetic real-layout NemoChonk GGUF:
// - feed_forward_length = 12288 (to verify shared scratch sizes to actual 4096, not 12288!)
// - shared_experts.w1 width = 4096 (exact 4096 vs 12288 ratio!)
// - DSA indexer with topk = 8 (so T=48 exercises 3 score tiles of 16 rows!)
// - Built-in MTP weights (to exercise guarded MTP KV growth!)
void write_synth_nemochonk_n5_gguf(const std::string &path, uint32_t &out_tok_embd_bytes) {
    const std::string pattern = "M*E";  // layer 0: GDP('M'), layer 1: DSA('*') + paired MoE, layer 2: paired slot('E')
    const uint32_t n_layer = 3u;
    const int64_t E = 64, FF_META = 12288, SH_W = 4096;
    const int64_t H = 4, KVH = 1, HD = 16, Q_DIM = H * HD, KV_DIM = KVH * HD;
    const int64_t IH = 4, ID = 16, GDP_H = 4, GDP_QKD = 16, GDP_VD = 8, HH = 2, CK = 4;
    const int64_t QK_DIM = GDP_H * GDP_QKD, V_DIM = GDP_H * GDP_VD;
    const int64_t NE = 4, NEU = 2, EFF = 4096, EL = 32, WR = 2, V = 256;

    MiniGgufWriter w;
    w.add_str("general.architecture", "nemochonk");
    w.add_u32("nemochonk.block_count", n_layer);
    w.add_u32("nemochonk.context_length", 4096u);
    w.add_u32("nemochonk.embedding_length", static_cast<uint32_t>(E));
    w.add_u32("nemochonk.feed_forward_length", static_cast<uint32_t>(FF_META));
    w.add_u32("nemochonk.attention.head_count", static_cast<uint32_t>(H));
    w.add_u32("nemochonk.attention.head_count_kv", static_cast<uint32_t>(KVH));
    w.add_u32("nemochonk.attention.key_length", static_cast<uint32_t>(HD));
    w.add_u32("nemochonk.attention.value_length", static_cast<uint32_t>(HD));
    w.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32("nemochonk.rope.freq_base", 10000.0f);
    w.add_u32("nemochonk.expert_count", static_cast<uint32_t>(NE));
    w.add_u32("nemochonk.expert_used_count", static_cast<uint32_t>(NEU));
    w.add_u32("nemochonk.expert_feed_forward_length", static_cast<uint32_t>(EFF));
    w.add_u32("nemochonk.expert_shared_count", 1u);
    w.add_f32("nemochonk.expert_weights_scale", 2.0f);
    w.add_u32("nemochonk.vocab_size", static_cast<uint32_t>(V));
    w.add_str("nemochonk.hybrid_layer_pattern", pattern);
    w.add_str("nemochonk.ffn_type", "squared_relu");
    w.add_f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    w.add_bool("nemochonk.unemb_logits_in_fp32", true);
    w.add_bool("nemochonk.tied_embeddings", false);
    w.add_str("nemochonk.nope", "nope");
    w.add_str("nemochonk.params_json",
              "{\"gdp\":{\"conv_kernel_size\":4,\"n_qk_heads\":4,\"n_v_heads\":4,\"num_householder\":2,"
              "\"qk_head_dim\":16,\"v_head_dim\":8},"
              "\"dsa\":{\"fp8_kv_cache\":false,\"head_dim\":16,\"n_heads\":4,\"topk\":8},"
              "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
              "\"residual\":{\"wide_residual\":{\"num_residuals\":2}},"
              "\"mtp\":{\"depth\":3,\"n_layers\":1}}");

    uint32_t seed = 100u;
    auto add_w = [&](const std::string &name, std::vector<int64_t> dims, float sc = 0.04f,
                     uint32_t dtype = q4::T_F32) {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        w.add_tensor(name, std::move(dims), det_vals(n, ++seed, sc), dtype);
    };
    auto add_1 = [&](const std::string &name, std::vector<int64_t> dims, float val = 1.0f) {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        w.add_tensor(name, std::move(dims), const_vals(n, val));
    };
    auto add_conn = [&](const std::string &cp) {
        add_1(cp + ".reader.read_logit", {WR}, 0.0f);
        add_1(cp + ".writer.discount.retention_logit", {WR}, 0.0f);
        add_1(cp + ".writer.write_logit", {WR}, 0.0f);
    };
    auto add_moe = [&](const std::string &p, bool with_conn, int64_t sh_width) {
        add_1(p + "ffn_norm.weight", {E});
        if (with_conn) {
            add_conn(p + "ffn_connection");
            add_1(p + "shortcut_moe_reader.read_logit", {WR}, 0.0f);
        }
        add_1(p + "shortcut_moe_pre_norm.weight", {E});
        add_w(p + "gate.weight", {E, NE});
        add_1(p + "router_biases", {NE}, 0.0f);
        add_w(p + "routed_expert_down_proj.weight", {E, EL});
        add_1(p + "routed_expert_norm.weight", {EL});
        add_w(p + "routed_expert_up_proj.weight", {EL, E});
        add_w(p + "experts.w1.weight", {EL, EFF, NE}, 0.02f, q4::T_F16);
        add_w(p + "experts.w2.weight", {EFF, EL, NE}, 0.02f, q4::T_F16);
        add_w(p + "shared_experts.w1.weight", {E, sh_width}, 0.02f, q4::T_F16);
        add_w(p + "shared_experts.w2.weight", {sh_width, E}, 0.02f, q4::T_F16);
    };
    auto add_dsa = [&](const std::string &p, bool with_conn) {
        add_1(p + "attention_norm.weight", {E});
        if (with_conn) add_conn(p + "attention_connection");
        add_w(p + "attention.wq.weight", {E, Q_DIM});
        add_w(p + "attention.wk.weight", {E, KV_DIM});
        add_w(p + "attention.wv.weight", {E, KV_DIM});
        add_w(p + "attention.wo.weight", {Q_DIM, E});
        add_1(p + "attention.indexer.q_input_norm.weight", {E});
        add_1(p + "attention.indexer.q_input_norm.bias", {E}, 0.0f);
        add_1(p + "attention.indexer.k_norm.weight", {ID});
        add_1(p + "attention.indexer.k_norm.bias", {ID}, 0.0f);
        add_w(p + "attention.indexer.wq_b.weight", {E, IH * ID});
        add_w(p + "attention.indexer.wk.weight", {E, ID});
        add_w(p + "attention.indexer.weights_proj.weight", {E, IH});
    };

    out_tok_embd_bytes = static_cast<uint32_t>(E * V * sizeof(float));
    add_w("tok_embeddings.weight", {E, V}, 0.08f);
    add_1("norm.weight", {E});
    add_w("output.weight", {E, V}, 0.08f);
    add_1("wide_residual_readout.read_logit", {WR}, 0.0f);

    // Built-in MTP layer.
    add_w("mtp_linear.weight", {2 * E, E});
    add_1("mtp_norm.weight", {E});
    add_1("mtp_norm_e.weight", {E});
    add_1("mtp_norm_h.weight", {E});
    add_dsa("mtp_layers.0.", false);
    add_moe("mtp_layers.0.", false, EFF);

    // Layer 0: GDP ('M')
    {
        const std::string p = "layers.0.";
        add_1(p + "attention_norm.weight", {E});
        add_conn(p + "attention_connection");
        add_w(p + "attention.wq.weight", {E, QK_DIM});
        add_w(p + "attention.wk.weight", {E, HH * QK_DIM});
        add_w(p + "attention.wv.weight", {E, HH * V_DIM});
        add_w(p + "attention.q_conv1d.weight", {CK, QK_DIM});
        add_w(p + "attention.k_conv1d.weight", {CK, HH * QK_DIM});
        add_w(p + "attention.v_conv1d.weight", {CK, HH * V_DIM});
        add_w(p + "attention.w_decay.weight", {E, GDP_H});
        add_w(p + "attention.w_beta.weight", {E, HH * GDP_H});
        add_1(p + "attention.decay.A_log", {GDP_H}, -0.5f);
        add_1(p + "attention.decay.dt_bias", {GDP_H}, 0.05f);
        add_w(p + "attention.wo_gate.weight", {E, V_DIM});
        add_1(p + "attention.o_norm.weight", {V_DIM});
        add_w(p + "attention.wo.weight", {V_DIM, E});
    }
    // Layer 1: DSA ('*') + paired MoE with shared expert width = 4096 (vs feed_forward_length = 12288!)
    add_dsa("layers.1.", true);
    add_moe("layers.1.", true, SH_W);

    w.write(path);
}

// Synthetic GLM-5.3 (glm5-next) GGUF with n_ff = 2048 so TP=2 local expert width is 1024 (> 768!).
// When mixed_gate_up_types is true, gate_exps is T_F16 and up_exps is T_F32 to exercise split gate/up TP scratch.
// When with_mtp is true, adds a NextN MTP layer (blk.2.*) for guarded GLM MTP KV growth tests.
void write_synth_glm53_tp2_2048_gguf(const std::string &path, bool mixed_gate_up_types = false, bool with_mtp = false) {
    const uint32_t kTrunkLayers = 2u;
    const uint32_t kLayers      = with_mtp ? 3u : 2u;
    constexpr uint32_t kLeadDense = 1;
    constexpr uint32_t kEmbd = 256, kHeads = 16, kKdaHeadDim = 32;  // 16 * 32 = 512 -> per-rank 8 * 32 = 256 (% 256 == 0)
    constexpr uint32_t kQLora = 64, kKvLora = 64, kMlaKey = 32, kMlaVal = 32;  // per-rank 8 * 32 = 256 (% 256 == 0)
    constexpr uint32_t kIdxHeads = 4, kIdxDim = 16, kConvK = 4, kHc = 4;
    constexpr uint32_t kExperts = 4, kUsed = 2, kFf = 2048, kFfDense = 2048, kVocab = 128;
    constexpr uint32_t kKdaInner = kHeads * kKdaHeadDim;  // 512

    MiniGgufWriter w;
    w.add_str("general.architecture", "glm5-next");
    w.add_str("general.name", mixed_gate_up_types ? "glm53-tp2-2048-mixed-synth" : "glm53-tp2-2048-synth");
    w.add_u32("glm5-next.block_count", kLayers);
    if (with_mtp) {
        w.add_u32("glm5-next.nextn_predict_layers", 1u);
    }
    w.add_u32("glm5-next.leading_dense_block_count", kLeadDense);
    w.add_u32("glm5-next.embedding_length", kEmbd);
    w.add_u32("glm5-next.feed_forward_length", kFfDense);
    w.add_u32("glm5-next.attention.head_count", kHeads);
    w.add_u32_arr("glm5-next.attention.head_count_kv", with_mtp ? std::vector<uint32_t>{0u, 1u, 1u}
                                                                : std::vector<uint32_t>{0u, 1u});
    w.add_u32("glm5-next.attention.q_lora_rank", kQLora);
    w.add_u32("glm5-next.attention.kv_lora_rank", kKvLora);
    w.add_u32("glm5-next.attention.key_length_mla", kMlaKey);
    w.add_u32("glm5-next.attention.value_length_mla", kMlaVal);
    w.add_u32("glm5-next.attention.key_length", kMlaKey);
    w.add_f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_f32("glm5-next.attention.layer_norm_epsilon", 1e-5f);
    w.add_u32("glm5-next.attention.indexer.head_count", kIdxHeads);
    w.add_u32("glm5-next.attention.indexer.key_length", kIdxDim);
    w.add_u32("glm5-next.attention.indexer.kpool", 2u);
    w.add_u32("glm5-next.attention.indexer.top_k", 4u);
    w.add_bool("glm5-next.attention.indexer.kpool_select_tail", true);
    w.add_u32("glm5-next.kda.head_dim", kKdaHeadDim);
    w.add_f32("glm5-next.kda.gate_lower_bound", -5.0f);
    w.add_u32("glm5-next.ssm.conv_kernel", kConvK);
    w.add_u32("glm5-next.hyper_connection.count", kHc);
    w.add_f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    w.add_u32("glm5-next.hyper_connection.sinkhorn_iterations", 10u);
    w.add_u32("glm5-next.expert_count", kExperts);
    w.add_u32("glm5-next.expert_used_count", kUsed);
    w.add_u32("glm5-next.expert_feed_forward_length", kFf);
    w.add_u32("glm5-next.expert_shared_feed_forward_length", kFf);
    w.add_u32("glm5-next.expert_shared_count", 1u);
    w.add_f32("glm5-next.expert_weights_scale", 2.5f);
    w.add_bool("glm5-next.expert_weights_norm", true);
    w.add_f32("glm5-next.swiglu_clamp_exp", 7.0f);
    w.add_f32("glm5-next.swiglu_clamp_shexp", 7.0f);
    w.add_u32("glm5-next.rope.dimension_count", 0u);
    w.add_u32("glm5-next.vocab_size", kVocab);
    w.add_bool_arr("maya.layer_is_recurrent", with_mtp ? std::vector<uint8_t>{1, 0, 0}
                                                       : std::vector<uint8_t>{1, 0});
    w.add_bool_arr("maya.layer_is_side", with_mtp ? std::vector<uint8_t>{0, 0, 0}
                                                  : std::vector<uint8_t>{0, 0});

    uint32_t seed = 500u;
    auto add_f16 = [&](const std::string &name, std::vector<int64_t> dims, float sc = 0.03f) {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        w.add_tensor(name, std::move(dims), det_vals(n, ++seed, sc), q4::T_F16);
    };
    auto add_f32 = [&](const std::string &name, std::vector<int64_t> dims, float sc = 0.03f) {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        w.add_tensor(name, std::move(dims), det_vals(n, ++seed, sc), q4::T_F32);
    };
    auto add_1 = [&](const std::string &name, std::vector<int64_t> dims, float v = 1.0f) {
        size_t n = 1;
        for (int64_t d : dims) n *= static_cast<size_t>(d);
        w.add_tensor(name, std::move(dims), const_vals(n, v), q4::T_F32);
    };

    add_f32("token_embd.weight", {kEmbd, kVocab}, 0.06f);
    add_1("output_norm.weight", {kEmbd});
    add_f16("output.weight", {kEmbd, kVocab}, 0.06f);

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_1(p + "attn_norm.weight", {kEmbd});
        add_1(p + "ffn_norm.weight", {kEmbd});
        if (il < kTrunkLayers) {
            add_f16(p + "hc_attn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc}, 0.01f);
            add_f32(p + "hc_attn_base.weight", {kHc * kHc + 2 * kHc}, 0.05f);
            add_1(p + "hc_attn_scale.weight", {3}, 0.25f);
            add_f16(p + "hc_ffn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc}, 0.01f);
            add_f32(p + "hc_ffn_base.weight", {kHc * kHc + 2 * kHc}, 0.05f);
            add_1(p + "hc_ffn_scale.weight", {3}, 0.25f);
        } else {
            // NextN MTP layer tensors.
            add_f16(p + "nextn.eh_proj.weight", {2 * kEmbd, kEmbd}, 0.02f);
            add_1(p + "nextn.enorm.weight", {kEmbd});
            add_1(p + "nextn.hnorm.weight", {kEmbd});
            add_1(p + "nextn.shared_head_norm.weight", {kEmbd});
        }

        if (il == 0) {
            // KDA layer (dense FFN).
            add_f16(p + "attn_q.weight", {kEmbd, kKdaInner});
            add_f16(p + "attn_k.weight", {kEmbd, kKdaInner});
            add_f16(p + "attn_v.weight", {kEmbd, kKdaInner});
            add_f16(p + "attn_output.weight", {kKdaInner, kEmbd});
            add_f32(p + "ssm_conv1d_q.weight", {kConvK, kKdaInner});
            add_f32(p + "ssm_conv1d_k.weight", {kConvK, kKdaInner});
            add_f32(p + "ssm_conv1d_v.weight", {kConvK, kKdaInner});
            add_f16(p + "ssm_f_a.weight", {kEmbd, kKdaHeadDim});
            add_f16(p + "ssm_f_b.weight", {kKdaHeadDim, kKdaInner});
            add_f16(p + "ssm_beta.weight", {kEmbd, kHeads});
            add_1(p + "ssm_a", {kHeads}, -0.5f);
            add_f32(p + "ssm_dt.bias", {kKdaInner}, 0.02f);
            add_f16(p + "ssm_g_a.weight", {kEmbd, kKdaHeadDim});
            add_f16(p + "ssm_g_b.weight", {kKdaHeadDim, kKdaInner});
            add_1(p + "ssm_norm.weight", {kKdaHeadDim});
            add_f16(p + "ffn_gate.weight", {kEmbd, kFfDense}, 0.02f);
            add_f16(p + "ffn_up.weight", {kEmbd, kFfDense}, 0.02f);
            add_f16(p + "ffn_down.weight", {kFfDense, kEmbd}, 0.02f);
        } else {
            // MLA + DSA + MoE layer (n_ff = 2048 -> TP=2 local expert width = 1024!).
            add_f16(p + "attn_q_a.weight", {kEmbd, kQLora});
            add_1(p + "attn_q_a_norm.weight", {kQLora});
            add_f16(p + "attn_q_b.weight", {kQLora, kHeads * kMlaKey});
            add_f16(p + "attn_kv_a_mqa.weight", {kEmbd, kKvLora});
            add_1(p + "attn_kv_a_norm.weight", {kKvLora});
            add_f16(p + "attn_k_b.weight", {kMlaKey, kKvLora, kHeads});
            add_f16(p + "attn_v_b.weight", {kKvLora, kMlaVal, kHeads});
            add_f16(p + "attn_output.weight", {kHeads * kMlaVal, kEmbd});
            add_1(p + "indexer.k_norm.weight", {kIdxDim});
            add_1(p + "indexer.k_norm.bias", {kIdxDim}, 0.0f);
            add_f16(p + "indexer.proj.weight", {kEmbd, kIdxHeads});
            add_f16(p + "indexer.attn_k.weight", {kEmbd, kIdxDim});
            add_f16(p + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxDim});
            add_f16(p + "indexer_compressor_gate.weight", {kEmbd, kIdxDim});
            add_f32(p + "indexer_compressor_ape.weight", {kIdxDim, 2});
            add_f16(p + "ffn_gate_inp.weight", {kEmbd, kExperts});
            add_f32(p + "exp_probs_b.bias", {kExperts}, 0.02f);
            add_f16(p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts}, 0.02f);
            if (mixed_gate_up_types && il == 1u) {
                add_f32(p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}, 0.02f);
            } else {
                add_f16(p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}, 0.02f);
            }
            add_f16(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, 0.02f);
            add_f16(p + "ffn_gate_shexp.weight", {kEmbd, kFf}, 0.02f);
            add_f16(p + "ffn_up_shexp.weight", {kEmbd, kFf}, 0.02f);
            add_f16(p + "ffn_down_shexp.weight", {kFf, kEmbd}, 0.02f);
        }
    }
    w.write(path);
}

void test_r3_device_memory_ledger_and_oversubscription() {
    // 1. Standalone DeviceMemoryLedger exact tracking & strict oversubscription refusal.
    maya::exec::DeviceMemoryLedger ledger{};
    const uint64_t mib = 1ull << 20;
    ledger.set_device_budget(0, 8192ull * mib, "single");
    ledger.set_device_plan(0, 6000ull * mib, 1024ull * mib, 64ull * mib, 512ull * mib, 0u);
    require(!ledger.any_oversubscribed(), "R3 ledger: planned 7600 <= 8192 MiB must not oversubscribe");
    require(ledger.total_planned_bytes() == 7600ull * mib, "R3 ledger: exact total_planned_bytes");
    require(ledger.can_allocate(0, 8000ull * mib), "R3 ledger: 8000 MiB fits within 8192 MiB");
    require(ledger.record_alloc(0, 7000ull * mib, false), "R3 ledger: alloc 7000 MiB succeeds");
    require(!ledger.can_allocate(0, 2000ull * mib), "R3 ledger: +2000 MiB exceeds 8192 MiB");
    require(!ledger.record_alloc(0, 2000ull * mib, false), "R3 ledger: strict alloc refuses silent oversubscription");
    require(ledger.total_allocated_bytes() == 7000ull * mib, "R3 ledger: refused alloc must not mutate allocated_bytes");
    require(!ledger.any_oversubscribed(), "R3 ledger: refused alloc leaves oversubscribed=false");
    require(ledger.record_alloc(0, 1000ull * mib, false), "R3 ledger: +1000 MiB fits");
    require(ledger.total_peak_allocated_bytes() == 8000ull * mib, "R3 ledger: peak tracks 8000 MiB");
    ledger.record_free(0, 3000ull * mib);
    require(ledger.total_allocated_bytes() == 5000ull * mib, "R3 ledger: free decrements accurately");
    require(ledger.total_peak_allocated_bytes() == 8000ull * mib, "R3 ledger: peak retained after free");
    const std::string ljson = maya::exec::device_memory_ledger_to_json(ledger);
    const auto lj = q4::fitq_parse_json(ljson.data(), ljson.size(), "device_memory_ledger");
    require(lj.is_obj() && lj.get("any_oversubscribed") && !lj.get("any_oversubscribed")->b, "ledger JSON valid");

    // 2. Small-VRAM 8 GB GPU fit plan emits exact per-device ledger with 0 idle vision charge.
    const auto gpu_8gb = make_host(65536, {make_gpu(0, "nvidia", "RTX 4060 8GB", "sm_89", 8192, 7680, 272.0)});
    {
        maya::exec::FitPlanRequest req{};
        req.model_id  = "nemochonk";
        req.context   = 32768;
        req.parallel  = 1;
        req.kv_format = "f16";
        const auto plan = maya::exec::plan_model_fit(req, gpu_8gb);
        verify_fit_plan_json_schema(plan, false);
        require(plan.fits, "8GB GPU + 64GB RAM fits nemochonk with MoE RAM tier");
        require(plan.device_ledger.size() == 1u, "single GPU has 1 ledger entry");
        const auto &d0 = plan.device_ledger[0];
        require(!d0.oversubscribed, "8GB GPU plan must not oversubscribe");
        require(d0.planned_vision_mib == 0, "idle vision charge must be 0 MiB");
        require(d0.planned_total_mib <= d0.usable_mib, "planned_total <= usable");
        require(d0.planned_total_mib == d0.planned_weights_mib + d0.planned_kv_mib + d0.planned_state_mib +
                                            d0.planned_scratch_mib + d0.planned_vision_mib,
                "exact per-device sum");
    }

    // 3. Heterogeneous Pipeline with tiny GPU0 (700 MiB) + big GPU1 (24576 MiB): exact failing-device assertion!
    const auto hetero_pipe = make_host(
        65536, {
                   make_gpu(0, "nvidia", "Small GPU", "sm_86", 1024, 700, 200.0),
                   make_gpu(1, "nvidia", "Big GPU", "sm_86", 24576, 22528, 936.0),
               });
    {
        maya::exec::FitPlanRequest req{};
        req.model_id       = "nemochonk";
        req.context        = 32768;
        req.parallel       = 1;
        req.kv_format      = "f16";
        req.preferred_mode = "pipeline";
        const auto plan = maya::exec::plan_model_fit(req, hetero_pipe);
        verify_fit_plan_json_schema(plan, false);
        require(!plan.fits, "hetero pipeline with 700 MiB GPU0 must fail to fit");
        require(plan.device_ledger.size() == 2u, "pipeline ledger has 2 devices");
        require(plan.device_ledger[0].device_index == 0 && plan.device_ledger[0].oversubscribed,
                "GPU0 (index 0) must be the exact failing oversubscribed device");
        require(plan.device_ledger[1].device_index == 1 && !plan.device_ledger[1].oversubscribed,
                "GPU1 (index 1) must NOT be oversubscribed");
    }

    // 3b. Exact +/-1 MiB boundary tests for Nemochonk (Track #12 8x640 F16 KV + #1908 headroom + P1-3 rounded spill):
    // Under F16 KV (8 sparse trunk layers * 640 elems * 2 B = 10,240 B/tok):
    //   dense=6390, state=96, scratch=576, res_kv(4096)=40 -> device floor = 7102 MiB (7101 fails, 7102 fits).
    // At usable=7300 MiB (below dense+full_kv_32k+state+scratch=7382, so KV streaming engages with stream_kv=320 MiB):
    //   exp_vram_room=198, exp_in_ram=46660, host_overhead=512 -> host floor = 47492 MiB (47491 fails, 47492 fits).
    {
        maya::exec::FitPlanRequest req{};
        req.model_id  = "nemochonk";
        req.context   = 32768;
        req.parallel  = 1;
        req.kv_format = "f16";

        const auto dev_lo = make_host(65536, {make_gpu(0, "nvidia", "RTX 8G", "sm_89", 8192, 7101, 272.0)});
        const auto dev_hi = make_host(65536, {make_gpu(0, "nvidia", "RTX 8G", "sm_89", 8192, 7102, 272.0)});
        const auto p_dlo  = maya::exec::plan_model_fit(req, dev_lo);
        const auto p_dhi  = maya::exec::plan_model_fit(req, dev_hi);
        require(!p_dlo.fits && p_dlo.device_ledger.size() == 1u && p_dlo.device_ledger[0].oversubscribed,
                "nemochonk device boundary 7101 MiB must fail and flag GPU0 oversubscribed");
        require(p_dhi.fits && p_dhi.device_ledger.size() == 1u && !p_dhi.device_ledger[0].oversubscribed,
                "nemochonk device boundary 7102 MiB must fit cleanly");

        const auto ram_lo = make_host(47491, {make_gpu(0, "nvidia", "RTX 8G", "sm_89", 8192, 7300, 272.0)});
        const auto ram_hi = make_host(47492, {make_gpu(0, "nvidia", "RTX 8G", "sm_89", 8192, 7300, 272.0)});
        const auto p_rlo  = maya::exec::plan_model_fit(req, ram_lo);
        const auto p_rhi  = maya::exec::plan_model_fit(req, ram_hi);
        require(!p_rlo.fits, "nemochonk host RAM boundary 47491 MiB must fail");
        require(p_rhi.fits && p_rhi.kv_streaming, "nemochonk host RAM boundary 47492 MiB must fit");

        // Full-device fit 512 MiB host requirement (P1-3): 511 MiB fails, 512 MiB fits!
        maya::exec::FitPlanRequest hy4_req{};
        hy4_req.model_id  = "hy4";
        hy4_req.context   = 32768;
        hy4_req.parallel  = 1;
        hy4_req.kv_format = "q8";
        const auto host_511 = make_host(511, {make_gpu(0, "nvidia", "A100 80GB", "sm_80", 81920, 79000, 1555.0)});
        const auto host_512 = make_host(512, {make_gpu(0, "nvidia", "A100 80GB", "sm_80", 81920, 79000, 1555.0)});
        require(!maya::exec::plan_model_fit(hy4_req, host_511).fits,
                "full-device fit must enforce 512 MiB host RAM requirement (511 MiB fails)");
        require(maya::exec::plan_model_fit(hy4_req, host_512).fits,
                "full-device fit with 512 MiB host RAM must fit");
    }

    // 3c. Explicit zero-free / zero-usable distinction (P1-1) & probe MiB overflow bounds (P1-5).
    {
        auto g_zero_free = make_gpu(0, "nvidia", "Exhausted GPU", "sm_120", 16384, 0, 448.0);
        g_zero_free.vram_free_mib     = 0;
        g_zero_free.vram_free_known   = true;
        g_zero_free.vram_usable_mib   = 0;
        g_zero_free.vram_usable_known = true;
        const auto hw_zero = make_host(4096, {g_zero_free});
        maya::exec::FitPlanRequest req{};
        req.model_id  = "hy4";
        req.context   = 32768;
        req.parallel  = 1;
        req.kv_format = "q8";
        const auto p_z = maya::exec::plan_model_fit(req, hw_zero);
        require(!p_z.fits && p_z.vram_usable_mib == 0 && p_z.topology == "cpu",
                "explicit zero-usable GPU must preserve 0 usable MiB instead of substituting total VRAM");

        // Probe MiB > kMaxProbeMiB rejected fail-closed (P1-5).
        auto huge_hw = make_host(65536, {make_gpu(0, "nvidia", "Overflow GPU", "sm_120", 16384, 14800, 448.0)});
        huge_hw.gpus[0].vram_total_mib = std::numeric_limits<int64_t>::max();
        const auto p_ov = maya::exec::plan_model_fit(req, huge_hw);
        verify_fit_plan_json_schema(p_ov, true);
    }

    // 3d. Reversed Lead+Helper (GPU0=16G helper, GPU1=24G lead): verify actual lead_rank=1 assignment (P1-3).
    {
        const auto rev_asym = make_host(
            131072, {
                        make_gpu(0, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14848, 448.0),
                        make_gpu(1, "nvidia", "RTX 3090", "sm_86", 24576, 22528, 936.0),
                    });
        maya::exec::FitPlanRequest req{};
        req.model_id  = "glm53";
        req.context   = 65536;
        req.parallel  = 2;
        req.kv_format = "q8";
        const auto p_rev = maya::exec::plan_model_fit(req, rev_asym);
        require(p_rev.fits && p_rev.topology == "lead-helper" && p_rev.device_ledger.size() == 2u,
                "reversed Lead+Helper fits");
        require(p_rev.device_ledger[0].role == "helper" && p_rev.device_ledger[1].role == "lead",
                "reversed Lead+Helper must assign lead role to faster/larger GPU1 and helper to GPU0");
    }

    // 4. Boundary tests: unknown vs exhausted capacity, UINT64_MAX overflow, excess frees, negative/duplicate IDs (P1-1, P1-4, P1-5).
    {
        maya::exec::DeviceMemoryLedger led{};
        // Unknown capacity allows allocation without oversubscription.
        led.set_device_budget(0, 0u, "single", /*budget_known=*/false);
        require(led.can_allocate(0, 4096u), "unknown capacity allows alloc");
        require(led.record_alloc(0, 4096u, false), "unknown capacity record_alloc succeeds");
        require(!led.any_oversubscribed(), "unknown capacity does not falsely oversubscribe");

        // Exhausted capacity (budget_known=true, usable_bytes=0) rejects any positive alloc!
        led.set_device_budget(1, 0u, "single", /*budget_known=*/true);
        require(led.can_allocate(1, 0u), "exhausted capacity allows 0B");
        require(!led.can_allocate(1, 1u), "exhausted capacity must reject 1B");
        require(!led.record_alloc(1, 1u, false), "exhausted capacity strict alloc must refuse");
        require(!led.record_alloc(1, 64u, true), "exhausted capacity forced alloc reports over_cap");
        require(led.find(1)->oversubscribed, "exhausted capacity forced alloc marks oversubscribed");

        // Constrained ledger rejects unregistered positive device IDs while preserving registered unknown budgets (P1-4).
        require(led.has_constrained_budget(), "ledger with budget_known=true device is constrained");
        require(!led.can_allocate(7, 1u), "constrained ledger must reject unregistered positive device ID 7");
        require(!led.record_alloc(7, 1u, false), "constrained ledger strict record_alloc must reject unregistered ID 7");
        require(led.can_allocate(0, 4096u), "explicitly registered unknown-budget device 0 must still be allowed");

        // Excess free saturates cleanly to 0 and tracks excess_free_bytes without underflow.
        led.record_free(1, 1000u);
        require(led.find(1)->allocated_bytes == 0u, "excess free must not underflow");
        require(led.find(1)->excess_free_bytes == 936u, "excess_free_bytes tracks exact excess");

        // UINT64_MAX overflow protection, plan_overflow flag, and JSON fields (P1-5, P1-6).
        maya::exec::DeviceMemoryLedger big{};
        big.set_device_budget(0, UINT64_MAX, "single", true);
        require(big.record_alloc(0, UINT64_MAX - 16u, false), "near-UINT64_MAX alloc fits");
        require(!big.can_allocate(0, 32u), "UINT64_MAX overflow must be rejected by can_allocate");
        require(!big.record_alloc(0, 32u, false), "UINT64_MAX overflow must be rejected by record_alloc");
        big.set_device_plan(0, UINT64_MAX - 10u, 1024u, 0u, 0u, 0u);
        require(big.find(0)->planned_total_bytes == UINT64_MAX, "planned_total_bytes saturates at UINT64_MAX");
        require(big.find(0)->plan_overflow, "saturated plan sum must set plan_overflow=true");
        require(big.find(0)->planned_total_mib > 0, "bytes_to_mib_ceil(UINT64_MAX) must not wrap to 0");
        const std::string bj_str = maya::exec::device_memory_ledger_to_json(big);
        const auto bj = q4::fitq_parse_json(bj_str.data(), bj_str.size(), "big_ledger");
        const auto *bdevs = bj.get("devices");
        require(bdevs && bdevs->is_arr() && bdevs->arr.size() == 1u, "big ledger JSON devices");
        require(bdevs->arr[0].get("budget_known") && bdevs->arr[0].get("budget_known")->b, "JSON exposes budget_known");
        require(bdevs->arr[0].get("plan_overflow") && bdevs->arr[0].get("plan_overflow")->b, "JSON exposes plan_overflow");
        require(bdevs->arr[0].get("excess_free_bytes") != nullptr, "JSON exposes excess_free_bytes");
        require(bdevs->arr[0].get("live_total_bytes") != nullptr, "JSON exposes live_total_bytes");
        big.set_device_budget(1, UINT64_MAX, "single", true);
        require(big.total_usable_bytes() == UINT64_MAX, "total_usable_bytes saturates without wraparound");

        // Negative device ID rejected.
        bool neg_threw = false;
        try {
            big.set_device_budget(-1, 1024u, "single", true);
        } catch (const std::invalid_argument &) {
            neg_threw = true;
        }
        require(neg_threw, "negative device_index must throw in set_device_budget");
        require(!big.can_allocate(-1, 1u), "can_allocate(-1) must return false");
        require(big.find(-1) == nullptr, "find(-1) must return nullptr");
    }

    // 5. Reject negative and duplicate GPU indices in plan_model_fit (P1-4).
    {
        const auto neg_hw = make_host(65536, {make_gpu(-1, "nvidia", "Bad GPU", "sm_120", 16384, 14800, 448.0)});
        maya::exec::FitPlanRequest r{};
        r.model_id = "glm53";
        const auto p_neg = maya::exec::plan_model_fit(r, neg_hw);
        verify_fit_plan_json_schema(p_neg, true);

        const auto dup_hw = make_host(
            65536, {
                       make_gpu(0, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                       make_gpu(0, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                   });
        const auto p_dup = maya::exec::plan_model_fit(r, dup_hw);
        verify_fit_plan_json_schema(p_dup, true);
    }

    // 6. Runtime-accurate replicated MLA KV on 4x TP & helper layer shares on Lead+Helper (P1-3).
    {
        const auto quad_5060ti = make_host(
            131072, {
                        make_gpu(0, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                        make_gpu(1, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                        make_gpu(2, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                        make_gpu(3, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14800, 448.0),
                    });
        maya::exec::FitPlanRequest req{};
        req.model_id  = "glm53";
        req.context   = 65536;
        req.parallel  = 2;
        req.kv_format = "q8";
        const auto p_tp = maya::exec::plan_model_fit(req, quad_5060ti);
        require(p_tp.fits && p_tp.topology == "tp" && p_tp.device_ledger.size() == 4u, "glm53 4xTP fits");
        for (const auto &d : p_tp.device_ledger) {
            require(d.planned_kv_mib == p_tp.kv_mib,
                    "MLA TP rank must charge full replicated KV, not kv_mib / n_dev");
        }
        // P1-3: Every is_first=true TP worker rank charges dedicated_embed (non-head ranks equal up to 1 MiB split rounding).
        require(std::llabs(p_tp.device_ledger[1].planned_weights_mib - p_tp.device_ledger[2].planned_weights_mib) <= 1 &&
                    std::llabs(p_tp.device_ledger[2].planned_weights_mib - p_tp.device_ledger[3].planned_weights_mib) <= 1,
                "P1-3: non-head TP ranks must symmetrically charge dedicated_embed");
        const int64_t sum_tp_weights = p_tp.device_ledger[0].planned_weights_mib +
                                       p_tp.device_ledger[1].planned_weights_mib +
                                       p_tp.device_ledger[2].planned_weights_mib +
                                       p_tp.device_ledger[3].planned_weights_mib;
        require(sum_tp_weights > p_tp.weights_mib,
                "P1-3: replicated dedicated_embed across all is_first=true TP ranks must exceed single-copy weights");

        const auto asym_rig = make_host(
            131072, {
                        make_gpu(0, "nvidia", "RTX 3090", "sm_86", 24576, 22528, 936.0),
                        make_gpu(1, "nvidia", "RTX 5060 Ti", "sm_120", 16384, 14848, 448.0),
                    });
        const auto p_lh = maya::exec::plan_model_fit(req, asym_rig);
        require(p_lh.fits && p_lh.topology == "lead-helper" && p_lh.device_ledger.size() == 2u, "glm53 LH fits");
        require(p_lh.device_ledger[1].role == "helper", "gpu1 is helper");
        require(p_lh.device_ledger[1].planned_kv_mib > 0 && p_lh.device_ledger[1].planned_state_mib > 0 &&
                    p_lh.device_ledger[1].planned_weights_mib > 0,
                "Lead+Helper helper GPU must hold its layer shard of weights, KV, and state");
    }

    // 7. Round 4 planner & ledger checks (P1-1, P1-3, P1-4, P1-5).
    {
        // P1-1: ram_available_mib == 0 must NEVER substitute ram_total_mib!
        auto hw_zero_ram = make_host(65536, {make_gpu(0, "nvidia", "RTX 4060 8GB", "sm_89", 8192, 7680, 272.0)});
        hw_zero_ram.ram_available_mib   = 0;
        hw_zero_ram.ram_available_known = true;
        maya::exec::FitPlanRequest req_zr{};
        req_zr.model_id  = "nemochonk";
        req_zr.context   = 32768;
        req_zr.parallel  = 1;
        req_zr.kv_format = "q8";
        const auto p_zr = maya::exec::plan_model_fit(req_zr, hw_zero_ram);
        require(!p_zr.fits, "P1-1: zero available host RAM must fail fit instead of substituting total RAM");

        // P1-1: 8 GiB discrete Linux GPU reserve margin aligned with runtime 1024 MiB driver margin.
        maya::exec::HardwareProbeOptions popt{};
        popt.allow_env_override = false;
        popt.storage_probe = [](const std::string &) {
            maya::kv::StorageProbeResult r{};
            r.kind = maya::kv::StorageKind::non_rotational;
            return r;
        };
        q4_dev_info g8{};
        g8.index = 0;
        g8.backend = "cuda";
        g8.name = "Discrete 8GB";
        g8.arch = "sm_89";
        g8.mem_total = 8ull << 30;
        g8.mem_free = 8ull << 30;
        popt.runtime_devices.push_back(g8);
        popt.available_backends = {"cpu", "cuda"};
        const auto probed8 = maya::exec::run_hardware_probe(popt);
        require(probed8.gpus.size() == 1u && probed8.gpus[0].vram_usable_mib == (8192 - 1024),
                "P1-1: 8 GiB discrete GPU reserve margin must align with runtime 1024 MiB driver margin");

        // P1-3: Canonical fp8 label round-trip on glm53 (must stay fp8, not collapse into f16;
        // nemochonk enforces f16/q8/f32 KV via Track #12 resolve_nemochonk_kv_format).
        const auto hw_big = make_host(131072, {make_gpu(0, "nvidia", "Big GPU", "sm_120", 98304, 96000, 1000.0)});
        {
            maya::exec::FitPlanRequest req_nc_q8{};
            req_nc_q8.model_id  = "nemochonk";
            req_nc_q8.context   = 262144;
            req_nc_q8.parallel  = 1;
            req_nc_q8.kv_format = "q8";
            const auto p_nc_q8  = maya::exec::plan_model_fit(req_nc_q8, hw_big);
            require(p_nc_q8.fits && p_nc_q8.kv_format == "q8" && p_nc_q8.kv_row_bytes == 680,
                    "nemochonk q8 KV must plan cleanly with kv_format=q8 and kv_row_bytes=680 (got " +
                        p_nc_q8.kv_format + ", row_bytes=" + std::to_string(p_nc_q8.kv_row_bytes) + ")");
        }
        maya::exec::FitPlanRequest req_fp8{};
        req_fp8.model_id  = "glm53";
        req_fp8.context   = 32768;
        req_fp8.parallel  = 1;
        req_fp8.kv_format = "fp8";
        const auto p_fp8 = maya::exec::plan_model_fit(req_fp8, hw_big);
        require(p_fp8.fits && p_fp8.kv_format == "fp8",
                "P1-3: canonical fp8 label must round-trip cleanly on glm53 (got " + p_fp8.kv_format + ")");

        // P1-3: Resident KV uses power-of-two doubled store sizing (context=5000 == context=8192 KV MiB).
        maya::exec::FitPlanRequest req_c5k{};
        req_c5k.model_id  = "glm53";
        req_c5k.context   = 5000;
        req_c5k.parallel  = 1;
        req_c5k.kv_format = "q8";
        maya::exec::FitPlanRequest req_c8k = req_c5k;
        req_c8k.context                    = 8192;
        const auto p_c5k = maya::exec::plan_model_fit(req_c5k, hw_big);
        const auto p_c8k = maya::exec::plan_model_fit(req_c8k, hw_big);
        require(p_c5k.fits && p_c8k.fits && p_c5k.kv_mib == p_c8k.kv_mib,
                "P1-3: non-power-of-two resident KV context must size to next power-of-two store capacity");

        // P1-3: 4x TP replicated KV streaming charges per-rank host KV copies (4x single-rank).
        const auto quad_tight = make_host(
            262144, {
                        make_gpu(0, "nvidia", "GPU 16G", "sm_120", 16384, 14800, 448.0),
                        make_gpu(1, "nvidia", "GPU 16G", "sm_120", 16384, 14800, 448.0),
                        make_gpu(2, "nvidia", "GPU 16G", "sm_120", 16384, 14800, 448.0),
                        make_gpu(3, "nvidia", "GPU 16G", "sm_120", 16384, 14800, 448.0),
                    });
        maya::exec::FitPlanRequest req_tp_kv{};
        req_tp_kv.model_id       = "glm53";
        req_tp_kv.context        = 262144;
        req_tp_kv.parallel       = 4;
        req_tp_kv.kv_format      = "f16";
        req_tp_kv.preferred_mode = "tp";
        const auto p_tp_kv = maya::exec::plan_model_fit(req_tp_kv, quad_tight);
        require(p_tp_kv.kv_streaming && p_tp_kv.ram_need_mib >= 4 * p_tp_kv.kv_mib,
                "P1-3: 4x TP replicated KV streaming must charge per-rank host KV copies");

        // P1-4: Missing frees are surfaced explicitly via missing_free_count & missing_free_bytes + JSON.
        maya::exec::DeviceMemoryLedger mled{};
        mled.set_device_budget(0, 4096u, "single", true);
        mled.record_free(99, 1024u);
        mled.record_free(-1, 512u);
        require(mled.missing_free_count == 2u && mled.missing_free_bytes == 1536u,
                "P1-4: missing frees for unregistered/negative devices must be tracked non-silently");
        const std::string mjson = maya::exec::device_memory_ledger_to_json(mled);
        const auto mj = q4::fitq_parse_json(mjson.data(), mjson.size(), "missing_free_ledger");
        require(mj.get("missing_free_count") && mj.get("missing_free_count")->i == 2 &&
                    mj.get("missing_free_bytes") && mj.get("missing_free_bytes")->i == 1536,
                "P1-4: ledger JSON must expose missing_free_count and missing_free_bytes");

        // P1-5: Context > 2^31 rejected fail-closed aligned with 32-bit GpuStore guard.
        maya::exec::FitPlanRequest req_ovctx{};
        req_ovctx.model_id  = "glm53";
        req_ovctx.context   = (int64_t(1) << 31) + 1;
        req_ovctx.parallel  = 1;
        req_ovctx.kv_format = "q8";
        const auto p_ovctx = maya::exec::plan_model_fit(req_ovctx, hw_big);
        verify_fit_plan_json_schema(p_ovctx, true);
    }
    std::cout << "  PASS  h9/r3_device_memory_ledger_and_oversubscription\n";
}

// Forwarding wrapper over a real q4_dev_ops that records allocations and injects controlled
// failures (failed device_ptr alias, distinct alias != host handle, copy/sync/release/reserve_fast failures).
class TestFaultOps final : public q4_dev_ops {
public:
    explicit TestFaultOps(q4_dev_ops &base) : base_(base) {}
    ~TestFaultOps() override {
        for (const auto &kv : real_distinct_aliases) {
            try { base_.release(kv.second.dev, kv.second.dev_ptr, q4_mem::device); } catch (...) {}
        }
        real_distinct_aliases.clear();
    }

    struct RealDistinctAlias {
        int    dev     = 0;
        size_t bytes   = 0;
        void  *host_ptr = nullptr;
        void  *dev_ptr  = nullptr;
    };

    bool     fail_device_ptr           = false;
    int      fail_device_ptr_countdown = -1;  // >= 0: fail on N-th device_ptr call (0 = next)
    bool     distinct_fake_alias       = false;
    bool     distinct_real_alias       = false;  // real device alias != host handle, translated in copy/fill
    int      fail_copy_countdown       = -1;     // >= 0: fail on the N-th copy call (0 = next copy)
    bool     fail_all_copies           = false;
    uint64_t fail_all_copies_from_call = UINT64_MAX;
    int      fail_host_mapped_alloc_countdown = -1;
    bool     fail_next_release         = false;
    bool     fail_post_free_release    = false;  // calls base_.release() then throws (P0-7 Uncertain, 0B leak)
    bool     report_post_free_as_freed_with_error = false;  // Finding 39: report proven post-free error via release_checked
    bool     fail_next_sync            = false;
    bool     fail_next_copy_sync       = false;
    bool     fail_next_reserve_fast    = false;
    bool     strip_reserve_fast_table  = false;
    bool     capture_kernel_ptrs       = false;
    uint64_t override_max_alloc        = 0;
    uint64_t override_mem_free         = 0;
    std::string override_backend_name;
    std::function<void(int, void *, q4_mem)> on_post_free_release_cb;
    uint64_t device_alloc_calls        = 0;
    uint64_t host_mapped_allocs        = 0;
    uint64_t host_mapped_releases      = 0;
    uint64_t released_host_handles     = 0;
    uint64_t release_calls             = 0;
    uint64_t copy_calls                = 0;
    uint64_t sync_calls                = 0;
    uint64_t copy_queue_sync_calls     = 0;
    uint64_t copy_queue_syncs_at_last_copy = 0;
    int      last_copy_queue           = -1;
    uint64_t syncs_before_last_hm_release = 0;
    uint64_t reserve_fast_calls        = 0;
    uint64_t captured_raw_host_kernel_ptrs = 0;
    uint64_t captured_verified_alias_ptrs  = 0;
    std::unordered_map<void *, void *>              fake_host_to_dev;
    std::unordered_map<void *, void *>              real_host_to_dev;
    std::unordered_map<void *, RealDistinctAlias>   real_distinct_aliases;
    std::unordered_map<int, int>                    override_phys_index;  // local ordinal -> synthetic physical ID

    void *translate_alias_ptr(void *p) const {
        if (p == nullptr || real_distinct_aliases.empty()) return p;
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        for (const auto &kv : real_distinct_aliases) {
            const uintptr_t hb = reinterpret_cast<uintptr_t>(kv.second.host_ptr);
            if (u >= hb && u < hb + kv.second.bytes) {
                return static_cast<uint8_t *>(kv.second.dev_ptr) + (u - hb);
            }
        }
        return p;
    }

    const void *translate_alias_cptr(const void *p) const {
        return translate_alias_ptr(const_cast<void *>(p));
    }

    void note_kernel_ptr(const void *p) const {
        if (!capture_kernel_ptrs || p == nullptr) return;
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        for (const auto &kv : real_distinct_aliases) {
            const uintptr_t hb = reinterpret_cast<uintptr_t>(kv.second.host_ptr);
            const uintptr_t db = reinterpret_cast<uintptr_t>(kv.second.dev_ptr);
            if (u >= hb && u < hb + kv.second.bytes) {
                ++const_cast<TestFaultOps *>(this)->captured_raw_host_kernel_ptrs;
                return;
            }
            if (u >= db && u < db + kv.second.bytes) {
                ++const_cast<TestFaultOps *>(this)->captured_verified_alias_ptrs;
                return;
            }
        }
        void *vp = const_cast<void *>(p);
        if (real_host_to_dev.count(vp) != 0u || fake_host_to_dev.count(vp) != 0u) {
            auto itf = fake_host_to_dev.find(vp);
            if (itf != fake_host_to_dev.end() && itf->second != vp) {
                ++const_cast<TestFaultOps *>(this)->captured_raw_host_kernel_ptrs;
                return;
            }
            auto itr = real_host_to_dev.find(vp);
            if (itr != real_host_to_dev.end()) {
                if (itr->second == vp) {
                    ++const_cast<TestFaultOps *>(this)->captured_verified_alias_ptrs;
                } else {
                    ++const_cast<TestFaultOps *>(this)->captured_raw_host_kernel_ptrs;
                }
                return;
            }
        }
        for (const auto &kv : real_host_to_dev) {
            if (kv.second == vp) {
                ++const_cast<TestFaultOps *>(this)->captured_verified_alias_ptrs;
                return;
            }
        }
        for (const auto &kv : fake_host_to_dev) {
            if (kv.second == vp) {
                ++const_cast<TestFaultOps *>(this)->captured_verified_alias_ptrs;
                return;
            }
        }
    }

    mutable maya_backend_ops_v1 stripped_tbl_{};
    const maya_backend_ops_v1 *table() const override {
        if (strip_reserve_fast_table) {
            const maya_backend_ops_v1 *bt = base_.table();
            if (bt != nullptr) {
                stripped_tbl_              = *bt;
                stripped_tbl_.reserve_fast = nullptr;
                return &stripped_tbl_;
            }
            return nullptr;
        }
        return base_.table();
    }
    std::string fast_entries(int d) const override { return base_.fast_entries(d); }
    void fb(const q4_launch &l, const q4a_fb &a) override { base_.fb(l, a); }
    uint32_t load_kernel_blob(int d, const void *b, size_t n) override { return base_.load_kernel_blob(d, b, n); }
    uint32_t get_kernel_fn(uint32_t m, const char *s, size_t n) override { return base_.get_kernel_fn(m, s, n); }
    void launch_custom(const q4_launch &l, uint32_t f, uint32_t gx, uint32_t bx, const void *p, size_t ps,
                       uint32_t sm) override { base_.launch_custom(l, f, gx, bx, p, ps, sm); }
    void reserve_fast(int d, uint64_t b) override {
        ++reserve_fast_calls;
        if (fail_next_reserve_fast) {
            fail_next_reserve_fast = false;
            throw q4::error("injected reserve_fast failure");
        }
        base_.reserve_fast(d, b);
    }
    void reserve_fitq(int d, uint64_t b) override { base_.reserve_fitq(d, b); }
    void reserve_tc(int d, const q4_tc_budget &b) override { base_.reserve_tc(d, b); }
    void set_bp4_head(int d, const uint8_t *w, int32_t n, float s, void *p) override { base_.set_bp4_head(d, w, n, s, p); }
    uint64_t kernels2_launches() const override { return base_.kernels2_launches(); }
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override { base_.mm_multi(l, a, n); }
    void hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) override { base_.hc_combine_norm(l, c, n); }
    bool shexp_gu_swiglu(const q4_launch &l, const q4a_mm &g, const q4a_mm &u, float *y) override { return base_.shexp_gu_swiglu(l, g, u, y); }
    bool shexp_down_swiglu(const q4_launch &l, const q4a_mm &d, const float *s, int32_t m) override { return base_.shexp_down_swiglu(l, d, s, m); }
    bool shexp_pf_fused(const q4_launch &l, const q4a_mm &g, const q4a_mm &u, const q4a_mm &d) override { return base_.shexp_pf_fused(l, g, u, d); }
    bool gdn_step_t1(const q4_launch &l, const q4a_gdn &a) override { return base_.gdn_step_t1(l, a); }
    bool gdn_conv_prep(const q4_launch &l, const q4a_gdn &a) override { return base_.gdn_conv_prep(l, a); }
    bool gdn_pf_compact_ok(const q4_launch &l, const q4a_gdn &a) override { return base_.gdn_pf_compact_ok(l, a); }
    bool gdn_out_rot_mm(const q4_launch &l, const q4a_gdn &g, const q4a_mm &m) override { return base_.gdn_out_rot_mm(l, g, m); }
    bool embed_raw_supported(uint32_t t) const override { return base_.embed_raw_supported(t); }
    bool embed_raw(const q4_launch &l, const uint8_t *w, uint32_t t, uint64_t rb, int32_t e, int32_t v, int32_t tok, float *y) override { return base_.embed_raw(l, w, t, rb, e, v, tok, y); }
    bool moe_pf_up(const q4_launch &l, const q4a_moe &a) override { return base_.moe_pf_up(l, a); }
    bool moe_pf_up_bf16(const q4_launch &l, const q4a_moe &a) override { return base_.moe_pf_up_bf16(l, a); }
    bool moe_pf_down_bf16(const q4_launch &l, const q4a_moe &a, bool g, const q4a_fb &c) override { return base_.moe_pf_down_bf16(l, a, g, c); }
    bool hc_dec_fused_ok(const q4_launch &l) override { return base_.hc_dec_fused_ok(l); }
    bool hc_norm_down_inj(const q4_launch &l, const q4a_norm &n, const q4a_mm &d, const q4a_mm &i, float *r) override { return base_.hc_norm_down_inj(l, n, d, i, r); }
    bool hc_up_mix_recomp(const q4_launch &l, const q4a_hc_mix &m, const float *x, const float *w, int32_t wg, const float *r) override { return base_.hc_up_mix_recomp(l, m, x, w, wg, r); }
    bool fitq_moe_down_hc(const q4_launch &l, const q4a_moe &a, const float *h) override { return base_.fitq_moe_down_hc(l, a, h); }
    bool fitq_moe_down_hc_norm(const q4_launch &l, const q4a_moe &a, const q4a_hc_combine &c, const q4a_norm &n) override { return base_.fitq_moe_down_hc_norm(l, a, c, n); }
    bool fitq_moe_down_split(const q4_launch &l, const q4a_moe &a, int p) override { return base_.fitq_moe_down_split(l, a, p); }
    bool window_commit(const q4_launch &l, const q4a_win_commit &a) override { return base_.window_commit(l, a); }
    void norm_rope_ext(const q4_launch &l, const maya_norm_rope_desc &a) override { base_.norm_rope_ext(l, a); }
    void epilogue_ext(const q4_launch &l, const maya_epilogue_desc &a) override { base_.epilogue_ext(l, a); }
    void kda_ext(const q4_launch &l, const maya_kda_desc &a) override { base_.kda_ext(l, a); }
    void mla_ext(const q4_launch &l, const maya_mla_desc &a) override { base_.mla_ext(l, a); }
    void msa_ext(const q4_launch &l, const maya_msa_desc &a) override { base_.msa_ext(l, a); }
    void swa_ext(const q4_launch &l, const maya_swa_desc &a) override { base_.swa_ext(l, a); }
    void hc_stream_ext(const q4_launch &l, const maya_hc_stream_desc &a) override { base_.hc_stream_ext(l, a); }
    void kv_step_ext(const q4_launch &l, const maya_kv_step_desc &a) override { base_.kv_step_ext(l, a); }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override { base_.ik2_ext(l, a); }
    void nc_ext(const q4_launch &l, const q4a_nc &a) override {
        note_kernel_ptr(a.state);
        note_kernel_ptr(a.state2);
        note_kernel_ptr(a.state3);
        base_.nc_ext(l, a);
    }
    void glm53_ext(const q4_launch &l, const q4a_glm53 &a) override {
        note_kernel_ptr(a.state);
        note_kernel_ptr(a.state2);
        note_kernel_ptr(a.state3);
        note_kernel_ptr(a.x3);
        note_kernel_ptr(a.out);
        base_.glm53_ext(l, a);
    }
    void ds4_ext(const q4_launch &l, const q4a_ds4 &a) override { base_.ds4_ext(l, a); }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override { base_.hy4_ext(l, a); }
    int n_devices() const override { return base_.n_devices(); }
    q4_dev_info info(int dev) const override {
        q4_dev_info di = base_.info(dev);
        auto it = override_phys_index.find(dev);
        if (it != override_phys_index.end()) di.index = it->second;
        if (!override_backend_name.empty()) di.backend = override_backend_name;
        if (override_max_alloc > 0u) di.max_alloc = override_max_alloc;
        if (override_mem_free > 0u) di.mem_free = override_mem_free;
        return di;
    }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        if (kind == q4_mem::host_mapped && fail_host_mapped_alloc_countdown >= 0) {
            if (fail_host_mapped_alloc_countdown == 0) {
                fail_host_mapped_alloc_countdown = -1;
                throw q4::error("injected host_mapped pin failure");
            }
            --fail_host_mapped_alloc_countdown;
        }
        void *p = base_.alloc(dev, bytes, kind);
        if (kind == q4_mem::device) ++device_alloc_calls;
        if (kind == q4_mem::host_mapped) {
            ++host_mapped_allocs;
            if (distinct_real_alias) {
                void *dp = base_.alloc(dev, bytes, q4_mem::device);
                real_distinct_aliases[p] = RealDistinctAlias{dev, bytes, p, dp};
            } else if (distinct_fake_alias) {
                fake_host_to_dev[p] = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(p) ^ 0x100000000000ull);
            } else if (capture_kernel_ptrs) {
                real_host_to_dev[p] = base_.device_ptr(p);
            }
        }
        return p;
    }
    void release(int dev, void *p, q4_mem kind) override {
        ++release_calls;
        if (fail_next_release && p != nullptr) {
            fail_next_release = false;
            throw q4::error("injected release failure");
        }
        if (fail_post_free_release && p != nullptr) {
            fail_post_free_release = false;
            if (kind == q4_mem::host_mapped) {
                ++host_mapped_releases;
                syncs_before_last_hm_release = sync_calls;
                auto ita = real_distinct_aliases.find(p);
                if (ita != real_distinct_aliases.end()) {
                    base_.release(ita->second.dev, ita->second.dev_ptr, q4_mem::device);
                    real_distinct_aliases.erase(ita);
                    ++released_host_handles;
                }
                real_host_to_dev.erase(p);
                fake_host_to_dev.erase(p);
            }
            base_.release(dev, p, kind);
            if (on_post_free_release_cb) {
                auto cb = std::move(on_post_free_release_cb);
                on_post_free_release_cb = nullptr;
                cb(dev, p, kind);
            }
            throw q4::error("injected post-free release failure");
        }
        if (kind == q4_mem::host_mapped && p != nullptr) {
            ++host_mapped_releases;
            syncs_before_last_hm_release = sync_calls;
            auto ita = real_distinct_aliases.find(p);
            if (ita != real_distinct_aliases.end()) {
                base_.release(ita->second.dev, ita->second.dev_ptr, q4_mem::device);
                real_distinct_aliases.erase(ita);
                ++released_host_handles;
            }
            auto it = fake_host_to_dev.find(p);
            if (it != fake_host_to_dev.end()) {
                ++released_host_handles;
                fake_host_to_dev.erase(it);
            }
            real_host_to_dev.erase(p);
        }
        base_.release(dev, p, kind);
    }
    q4_release_outcome release_checked(int dev, void *p, q4_mem kind,
                                       std::string *err_out = nullptr) noexcept override {
        if (err_out) err_out->clear();
        if (p == nullptr) return {true, false, false, false};
        if (report_post_free_as_freed_with_error && fail_post_free_release) {
            try {
                release(dev, p, kind);
                return {true, false, false, false};
            } catch (const std::exception &ex) {
                if (err_out) {
                    try { *err_out = ex.what(); } catch (...) {}
                }
                return {true, true, false, false};
            } catch (...) {
                if (err_out) {
                    try { *err_out = "injected post-free release failure"; } catch (...) {}
                }
                return {true, true, false, false};
            }
        }
        return q4_dev_ops::release_checked(dev, p, kind, err_out);
    }
    uint64_t fitq_scratch_generation(int d) const override { return base_.fitq_scratch_generation(d); }
    uint64_t graph_scratch_generation(int d) const override { return base_.graph_scratch_generation(d); }
    bool adopt_deferred_release(int dev, void *p, q4_mem kind,
                                maya_reclaim_cb_v1 on_reclaimed, void *user) noexcept override {
        return base_.adopt_deferred_release(dev, p, kind, on_reclaimed, user);
    }
    void reserve_retained_release_slots(size_t extra_slots) override {
        base_.reserve_retained_release_slots(extra_slots);
    }
    void release_retained_release_slots(size_t count = 1u) noexcept override {
        base_.release_retained_release_slots(count);
    }
    void *mapped_host_base(void *m) const override { return base_.mapped_host_base(m); }
    void *device_ptr(void *host_mapped) const override {
        if (fail_device_ptr) return nullptr;
        if (fail_device_ptr_countdown >= 0) {
            auto *self = const_cast<TestFaultOps *>(this);
            if (self->fail_device_ptr_countdown == 0) {
                self->fail_device_ptr_countdown = -1;
                return nullptr;
            }
            --self->fail_device_ptr_countdown;
        }
        if (host_mapped != nullptr && !real_distinct_aliases.empty()) {
            const uintptr_t u = reinterpret_cast<uintptr_t>(host_mapped);
            for (const auto &kv : real_distinct_aliases) {
                const uintptr_t hb = reinterpret_cast<uintptr_t>(kv.second.host_ptr);
                if (u >= hb && u < hb + kv.second.bytes) {
                    return static_cast<uint8_t *>(kv.second.dev_ptr) + (u - hb);
                }
            }
        }
        auto it = fake_host_to_dev.find(host_mapped);
        if (it != fake_host_to_dev.end()) return it->second;
        void *dp = base_.device_ptr(host_mapped);
        if (capture_kernel_ptrs && host_mapped != nullptr && dp != nullptr) {
            const_cast<TestFaultOps *>(this)->real_host_to_dev[host_mapped] = dp;
        }
        return dp;
    }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        if (copy_calls >= fail_all_copies_from_call) {
            fail_all_copies = true;
        }
        ++copy_calls;
        if (fail_all_copies) {
            throw q4::error("injected persistent copy failure");
        }
        if (fail_copy_countdown >= 0) {
            if (fail_copy_countdown == 0) {
                fail_copy_countdown = -1;
                throw q4::error("injected copy failure");
            }
            --fail_copy_countdown;
        }
        copy_queue_syncs_at_last_copy = copy_queue_sync_calls;
        last_copy_queue               = l.queue;
        base_.copy(l, translate_alias_ptr(dst), translate_alias_cptr(src), n);
    }
    void copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override { base_.copy_peer(dst_dev, dst, src_dev, src, n); }
    void fill(const q4_launch &l, void *dst, int byte, size_t n) override {
        base_.fill(l, translate_alias_ptr(dst), byte, n);
    }
    int event_record(const q4_launch &l) override { return base_.event_record(l); }
    void event_wait(const q4_launch &l, int ev) override { base_.event_wait(l, ev); }
    bool event_done(int ev) override { return base_.event_done(ev); }
    void event_free(int ev) override { base_.event_free(ev); }
    void sync(const q4_launch &l) override {
        ++sync_calls;
        if (l.queue == q4_queue_copy) {
            ++copy_queue_sync_calls;
            if (fail_next_copy_sync) {
                fail_next_copy_sync = false;
                throw q4::error("injected copy-queue sync failure");
            }
        }
        if (fail_next_sync) {
            fail_next_sync = false;
            throw q4::error("injected sync failure");
        }
        base_.sync(l);
    }
    bool tp_comm_create(const int32_t *devs, size_t nd, size_t mf, uint8_t mode, bool hp, int32_t *cid,
                        uint8_t *eff_mode, bool *full_p2p) override {
        return base_.tp_comm_create(devs, nd, mf, mode, hp, cid, eff_mode, full_p2p);
    }
    void tp_comm_destroy(int32_t cid) override { base_.tp_comm_destroy(cid); }
    void tp_comm_all_reduce(int32_t cid, const float *const *ri, float *const *ro, size_t n,
                            const float *const *res, bool sync_after) override {
        base_.tp_comm_all_reduce(cid, ri, ro, n, res, sync_after);
    }
    int32_t tp_comm_capture(int32_t cid, const float *const *ri, float *const *ro, size_t n,
                            const float *const *res) override {
        return base_.tp_comm_capture(cid, ri, ro, n, res);
    }
    void tp_comm_replay(int32_t cid, int32_t gid) override { base_.tp_comm_replay(cid, gid); }
    void tp_comm_free_graph(int32_t cid, int32_t gid) override { base_.tp_comm_free_graph(cid, gid); }
    void tp_comm_sync(int32_t cid) override { base_.tp_comm_sync(cid); }
    bool tp_comm_supports_rank_sync(int32_t cid, size_t n) const override {
        return base_.tp_comm_supports_rank_sync(cid, n);
    }
    bool tp_comm_all_reduce_rank(int32_t cid, const q4_launch &l, int32_t r, const float *in, float *out, size_t n,
                                 const float *res) override {
        return base_.tp_comm_all_reduce_rank(cid, l, r, in, out, n, res);
    }
    bool tp_comm_all_reduce_rank_hc(int32_t cid, const q4_launch &l, int32_t r, const float *in, float *out, size_t n,
                                    float *hc_streams, const float *hc_post, const float *hc_norm_w, uint32_t hc_E,
                                    int32_t hc_count, float hc_eps) override {
        return base_.tp_comm_all_reduce_rank_hc(cid, l, r, in, out, n, hc_streams, hc_post, hc_norm_w, hc_E, hc_count,
                                                hc_eps);
    }
    bool tp_comm_graph_barrier_info(int32_t cid, size_t *mf) override {
        return base_.tp_comm_graph_barrier_info(cid, mf);
    }
    void tp_comm_graph_barrier_begin_step(int32_t cid, uint32_t s) override {
        base_.tp_comm_graph_barrier_begin_step(cid, s);
    }
    void tp_comm_graph_barrier_rank(int32_t cid, int32_t r, const float *in, float *out, size_t n, uint32_t so,
                                    const float *res) override {
        base_.tp_comm_graph_barrier_rank(cid, r, in, out, n, so, res);
    }
    bool tp_comm_check_barrier_fault(int32_t cid, uint32_t *seq_out, uint32_t *rank_out, uint32_t *peer_out,
                                     uint32_t *block_out) override {
        return base_.tp_comm_check_barrier_fault(cid, seq_out, rank_out, peer_out, block_out);
    }
    bool tp_comm_get_meta(int32_t cid, q4_tp_comm_meta *out) const override {
        return base_.tp_comm_get_meta(cid, out);
    }
    bool tp_comm_get_last_call(int32_t cid, q4_tp_comm_last_call *out) const override {
        return base_.tp_comm_get_last_call(cid, out);
    }
    void tp_comm_flush_rank_accounting(int32_t cid, bool from_graph_replay, uint32_t replayed_collectives,
                                       uint64_t replayed_wire_bytes) override {
        base_.tp_comm_flush_rank_accounting(cid, from_graph_replay, replayed_collectives, replayed_wire_bytes);
    }
    void graph_begin(const q4_launch &l) override { base_.graph_begin(l); }
    int graph_end(const q4_launch &l) override { return base_.graph_end(l); }
    void graph_launch(const q4_launch &l, int g) override { base_.graph_launch(l, g); }
    void graph_free(int g) override { base_.graph_free(g); }
    void mm(const q4_launch &l, const q4a_mm &a) override { base_.mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { base_.quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { base_.norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { base_.rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override { base_.elem(l, a); }
    void steer(const q4_launch &l, const q4a_steer &a) override { base_.steer(l, a); }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { base_.hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { base_.hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { base_.router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { base_.moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { base_.moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { base_.moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { base_.moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { base_.moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { base_.attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { base_.qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { base_.qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { base_.qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { base_.attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { base_.attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { base_.gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { base_.gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { base_.gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { base_.gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { base_.gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { base_.ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { base_.ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { base_.embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { base_.mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override { base_.draft_pick(l, a); }
    bool argmax_rows(const q4_launch &l, const float *logits, int32_t nr, int32_t nv, void *sc, int32_t *out) override { return base_.argmax_rows(l, logits, nr, nv, sc, out); }
    bool top_rows(const q4_launch &l, const float *logits, int32_t nr, int32_t nv, int32_t k, void *sc, void *out) override { return base_.top_rows(l, logits, nr, nv, k, sc, out); }
    bool topp_sample(const q4_launch &l, const q4a_topp &a) override { return base_.topp_sample(l, a); }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { base_.decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { base_.selftest(l, a); }

private:
    q4_dev_ops &base_;
};

void test_n5_live_gpu_small_vram_and_glm_tp2(const std::string &self_dir_str) {
    // Locate CUDA/HIP backend pack dynamically so this test stays portable on CPU-only CI builds.
    // Fail hard when MAYA_BACKEND_PACK or MAYA_REQUIRE_GPU_PACK=1 explicitly requires a GPU pack (P1-8).
    const char *env_pack = std::getenv("MAYA_BACKEND_PACK");
    const char *req_env  = std::getenv("MAYA_REQUIRE_GPU_PACK");
    const bool  explicit_pack_req = (env_pack != nullptr && env_pack[0] != '\0') ||
                                    (req_env != nullptr && std::atoi(req_env) != 0);
    std::filesystem::path pack_path;
    if (env_pack && env_pack[0]) {
        require(std::filesystem::is_regular_file(env_pack),
                std::string("explicit MAYA_BACKEND_PACK not found: ") + env_pack);
        pack_path = env_pack;
    }
    if (pack_path.empty() && !self_dir_str.empty()) {
        const std::filesystem::path sd(self_dir_str);
        const std::vector<std::filesystem::path> cands = {
            sd / "packs" / "cuda13" / "maya-backend-cuda13.so",
            sd / "packs" / "cuda12" / "maya-backend-cuda12.so",
            sd / "packs" / "cuda13" / "maya-backend-cuda13.dll",
            sd / "packs" / "hip" / "maya-backend-hip.so",
            sd / "packs" / "sycl" / "maya-backend-sycl.so",
            sd / "packs" / "sycl" / "maya-backend-sycl.dll",
        };
        for (const auto &c : cands) {
            if (std::filesystem::is_regular_file(c)) {
                pack_path = c;
                break;
            }
        }
    }
    if (pack_path.empty()) {
        require(!explicit_pack_req, "MAYA_REQUIRE_GPU_PACK set but no GPU backend pack found");
        std::cout << "  SKIP  h9/n5_live_gpu_small_vram_and_glm_tp2 (no GPU backend pack beside binary)\n";
        return;
    }

    pack_path = std::filesystem::absolute(pack_path);
    auto lib_res = maya::backend::DynamicLibrary::open(pack_path, true);
    require(lib_res.ok(), "GPU backend pack failed to open (" + pack_path.string() + "): " + lib_res.detail);
    maya_pack_v2_entry_fn entry = nullptr;
    require(lib_res.library->resolve_fn("maya_backend_entry_v2", entry) && entry != nullptr,
            "GPU backend pack missing maya_backend_entry_v2: " + pack_path.string());
    const maya_pack_v2 *pack = entry();
    require(pack != nullptr && pack->struct_size == sizeof(maya_pack_v2) && pack->ops != nullptr,
            "GPU backend pack returned invalid maya_pack_v2 descriptor: " + pack_path.string());

    q4::gpu_backend_options probe_opt{};
    probe_opt.repeatable = true;
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::open_backend(pack->ops, probe_opt);
    } catch (const std::exception &e) {
        require(!explicit_pack_req, std::string("required GPU pack open_backend failed: ") + e.what());
        std::cout << "  SKIP  h9/n5_live_gpu_small_vram_and_glm_tp2 (no live GPU: " << e.what() << ")\n";
        return;
    }
    const int n_devs = ops->n_devices();
    if (n_devs < 1) {
        require(!explicit_pack_req, "required GPU pack reported 0 GPU devices");
        std::cout << "  SKIP  h9/n5_live_gpu_small_vram_and_glm_tp2 (0 GPU devices)\n";
        return;
    }

    ScopedTempDir tmp("live_gpu");
    const auto reg = maya::loader::builtin_registry({});
    maya::loader::Registry glm_fixture_reg;
    glm_fixture_reg.builtin(
        R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next","glm-dsa","glm_dsa"]})",
        q4_test_fixture_glm53_entry);
    const uint64_t glob_live_base = maya::e2e::gpu_model::global_live_allocs();
    uint64_t expected_unknown_allocs = 0u;

    // ---- Items 1..6 on live GPU with real-layout synthetic NemoChonk + Pixtral mmproj ----
    {
        const std::string nc_path  = tmp.file("synth_nc_n5.gguf");
        const std::string mp_path  = tmp.file("synth_pixtral_n5.gguf");
        uint32_t tok_embd_bytes    = 0;
        write_synth_nemochonk_n5_gguf(nc_path, tok_embd_bytes);
        write_tiny_pixtral_mmproj(mp_path, 64u);

        auto src = maya::loader::gguf_source::open(nc_path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod   = reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "nc binder failed: " + binder.error());

        // Reference run with MAYA_NC_MAPPED_EMBED=0 (device VRAM tok_embeddings) & T=1 step-by-step.
        std::vector<uint32_t> prompt48(48u);
        for (uint32_t i = 0; i < 48u; ++i) prompt48[i] = (i * 7u + 3u) % 256u;

        std::vector<float> ref_logits_step;
        uint64_t dev_weight_bytes = 0;
        {
            set_test_env("MAYA_NC_MAPPED_EMBED", "0");
            maya::e2e::gpu_model gm_dev(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
            for (uint32_t tok : prompt48) {
                ref_logits_step = gm_dev.forward(&tok, 1u);
            }
            dev_weight_bytes = gm_dev.stats().weight_bytes_gpu;
            require(gm_dev.stats().mapped_embed_bytes_saved == 0u, "MAYA_NC_MAPPED_EMBED=0 must not map tok_embd");
            set_test_env("MAYA_NC_MAPPED_EMBED", nullptr);
        }

        // Main N5 run: mapped tok_embeddings + tiled d_nc_scores_ + 4096 shared scratch + lazy vision + MTP KV guard.
        {
            maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);

            // Item 2: Idle 2 GiB GPU vision lender charge removed + lazy on-demand alloc.
            const auto vb_before = gm.vram_budget_breakdown();
            require(vb_before.vision_mmproj_bytes == 0u, "baseline vision_mmproj_bytes == 0");
            const uint64_t vcap = gm.init_vision_lender(0, 2u, 2u);
            require(vcap > 0u, "vision_lend_cap > 0 after init_vision_lender");
            std::shared_ptr<const q4::mmproj> mp(q4::mmproj::load(mp_path));
            gm.attach_mmproj(mp);
            require(gm.has_mmproj(), "has_mmproj() true after attach_mmproj");
            const auto vb_idle = gm.vram_budget_breakdown();
            require(vb_idle.vision_mmproj_bytes == 0u,
                    "idle 2 GiB GPU vision lender charge must be 0 before first image");
            require(vb_idle.usable_vram_bytes == vb_before.usable_vram_bytes,
                    "attaching idle mmproj must not shrink usable_vram_bytes by 2 GiB");
            require(gm.stats().vram_external_vision_bytes == 0u && gm.stats().vision_idle_vram_bytes == 0u,
                    "idle vision stats must be 0");

            // P1-10: Invalid RGB buffer / dimensions rejected BEFORE slab estimate (0 guard denials, 0 allocs).
            {
                const uint64_t denials_before = gm.stats().late_alloc_guard_denials;
                q4::rgb_image bad_empty{};
                bad_empty.width  = 0;
                bad_empty.height = 8;
                bool threw_zero = false;
                try {
                    (void) gm.encode_image(bad_empty, 0);
                } catch (const std::exception &) {
                    threw_zero = true;
                }
                require(threw_zero, "encode_image must reject zero-dimension image before slab estimate");

                q4::rgb_image bad_short{};
                bad_short.width  = 8;
                bad_short.height = 8;
                bad_short.rgb.resize(12u, 1u);  // too small for 8x8x3
                bool threw_short = false;
                try {
                    (void) gm.encode_image(bad_short, 0);
                } catch (const std::exception &) {
                    threw_short = true;
                }
                require(threw_short, "encode_image must reject short RGB buffer before slab estimate");
                require(gm.stats().late_alloc_guard_denials == denials_before,
                        "invalid image rejection must happen before slab estimate / guard");

                // Checked N*N overflow in GpuVisionEncoder::estimate_borrow_bytes (P1-10).
                maya::vision::VisionLender dummy_lender(maya::vision::lend_config{1ull << 20, 1u, 1u});
                maya::vision::GpuVisionEncoder dummy_enc(*mp, *ops, 0, dummy_lender);
                bool threw_ov = false;
                try {
                    (void) dummy_enc.estimate_borrow_bytes(std::numeric_limits<int32_t>::max(),
                                                           std::numeric_limits<int32_t>::max());
                } catch (const std::exception &) {
                    threw_ov = true;
                }
                require(threw_ov, "estimate_borrow_bytes must throw on huge N*N overflow");
            }

            // First image triggers lazy on-demand vision encoder creation, encodes cleanly,
            // records live vision borrow in device ledger peak (P0-2), and reclaims back to 0!
            const uint64_t alloc_before_vis = gm.stats().ledger_allocated_bytes;
            const uint64_t peak_before_vis  = gm.stats().ledger_peak_allocated_bytes;
            q4::rgb_image img{};
            img.width  = 8;
            img.height = 8;
            img.rgb.resize(8u * 8u * 3u, 128u);
            const auto vo = gm.encode_image(img, 0);
            require(vo.n_rows() == 4 && vo.n_embd == 64, "lazy vision encode_image output shape");
            require(gm.stats().vision_encode_calls == 1u && gm.stats().vision_vram_borrows == 1u,
                    "lazy vision encode recorded 1 call & 1 borrow");
            require(gm.stats().vision_idle_vram_bytes == 0u && gm.vram_budget_breakdown().vision_mmproj_bytes == 0u,
                    "post-encode idle vision VRAM must return to 0");
            require(gm.stats().ledger_allocated_bytes == alloc_before_vis,
                    "post-encode ledger allocated_bytes must return to pre-vision baseline");
            require(gm.stats().ledger_peak_allocated_bytes > peak_before_vis,
                    "live vision borrow must be included in device ledger peak_allocated_bytes");

            // P1-6: Changing headroom/budget must NOT reset historical vision counters!
            const uint64_t saved_usable = gm.device_memory_ledger().find(0)->usable_bytes;
            gm.set_device_memory_budget(saved_usable > (512ull << 20) ? (saved_usable - (256ull << 20)) : saved_usable);
            const auto vo2 = gm.encode_image(img, 0);
            require(vo2.n_rows() == 4 && vo2.n_embd == 64, "second vision encode succeeds after headroom change");
            require(gm.stats().vision_encode_calls == 2u && gm.stats().vision_vram_borrows == 2u,
                    "vision history counters must accumulate across headroom changes (never reset)");
            gm.set_device_memory_budget(saved_usable);

            // Baseline budget must remain whole-model (not shrink to post-load pool remainder, P1-1).
            const uint64_t usable_before_load = gm.device_memory_ledger().find(0)->usable_bytes;

            // Items 3, 4, 5: T=48 prefill exercises mapped tok_embeddings, 3x16 tiled d_nc_scores_, and 4096 shared scratch!
            const auto logits48 = gm.forward(prompt48.data(), static_cast<uint32_t>(prompt48.size()));
            const auto st       = gm.stats();
            const uint64_t usable_after_load = gm.device_memory_ledger().find(0)->usable_bytes;
            require(usable_after_load == usable_before_load,
                    "whole-model baseline ledger budget must not shrink to pool remainder after load");

            // P1-6: Parked slots and mapped weights classified accurately in live_*_bytes (separate from planned_*).
            gm.select_slot(1u);
            const uint32_t s1_tok = 9u;
            (void) gm.forward(&s1_tok, 1u);
            const auto led_multi = gm.device_memory_ledger();
            const auto *lm0      = led_multi.find(0);
            require(lm0 != nullptr && lm0->live_total_bytes == lm0->allocated_bytes,
                    "classified live weight+kv+state+vision+scratch must reconcile with live allocated bytes");
            require(lm0->live_kv_bytes > 0u && lm0->live_state_bytes > 0u,
                    "parked slot + active slot KV & state must be classified in live snapshot");
            require(lm0->planned_total_bytes == 0u,
                    "live snapshot must remain separate from planned_* fields");
            gm.select_slot(0u);

            // Item 3 verification: mapped tok_embeddings freed exact tok_embd_bytes from VRAM!
            require(st.mapped_embed_bytes_saved == tok_embd_bytes,
                    "mapped_embed_bytes_saved must equal tok_embeddings size");
            require(dev_weight_bytes >= st.weight_bytes_gpu + tok_embd_bytes,
                    "mapped tok_embeddings must free exact tok_embd_bytes from GPU weights");

            // Item 4 verification: tiled d_nc_scores_ <= 16 * kv_cap * 4 (strictly < 48 * kv_cap * 4)!
            // On 1x discrete GPU, preload_nc_weights_and_buffers pre-allocates kv_cap = 2048.
            const uint64_t kv_cap_actual    = 2048ull;
            const uint64_t untiled_48_bytes = 48ull * kv_cap_actual * sizeof(float);
            const uint64_t tiled_16_bytes   = 16ull * kv_cap_actual * sizeof(float) + 256ull;
            require(st.nc_scores_vram_bytes > 0u && st.nc_scores_vram_bytes <= tiled_16_bytes &&
                        st.nc_scores_vram_bytes < untiled_48_bytes,
                    "d_nc_scores_ must be row-tiled (<=16 rows, not untiled 48 rows), got " +
                        std::to_string(st.nc_scores_vram_bytes));

            // Item 5 verification: shared scratch sized to actual 4096 (not 12288)!
            const uint64_t actual_4096_bytes = 48ull * 4096ull * sizeof(float);
            const uint64_t worst_12288_bytes = 48ull * 12288ull * sizeof(float);
            require(st.nc_shared_scratch_bytes >= actual_4096_bytes &&
                        st.nc_shared_scratch_bytes <= actual_4096_bytes + 256ull &&
                        st.nc_shared_scratch_bytes < worst_12288_bytes,
                    "d_nc_sh_ must be sized to actual 4096 width, not 12288");

            // Bit-exact / tight parity between tiled T=48 mapped-embed prefill and untiled T=1 device-embed reference!
            const double cos = cosine_sim_vec(logits48, ref_logits_step);
            require(cos >= 0.99999, "tiled T=48 + mapped tok_embd parity cos=" + std::to_string(cos));

            // Item 1 verification: R3 device_memory_ledger live tracking.
            const auto led = gm.device_memory_ledger();
            const auto *le = led.find(0);
            require(le != nullptr && le->allocated_bytes > 0u && le->peak_allocated_bytes >= le->allocated_bytes,
                    "gpu_model R3 device_memory_ledger tracks live & peak allocated bytes");
            require(!led.any_oversubscribed(), "gpu_model R3 ledger not oversubscribed on 16GB GPU");
            // Isolated score-tiling test (MAYA_NC_MAPPED_EMBED=0, T=48) & isolated mapped-embed test (T=1) (P1-8):
            {
                set_test_env("MAYA_NC_MAPPED_EMBED", "0");
                maya::e2e::gpu_model gm_tile(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                const auto l_tile = gm_tile.forward(prompt48.data(), static_cast<uint32_t>(prompt48.size()));
                require(gm_tile.stats().mapped_embed_bytes_saved == 0u, "isolated score-tiling: mapped_embed disabled");
                require(gm_tile.stats().nc_scores_vram_bytes > 0u &&
                            gm_tile.stats().nc_scores_vram_bytes <= tiled_16_bytes &&
                            gm_tile.stats().nc_scores_vram_bytes < untiled_48_bytes,
                        "isolated score-tiling: d_nc_scores_ <= 16 rows");
                require(cosine_sim_vec(l_tile, ref_logits_step) >= 0.99999,
                        "isolated score-tiling parity vs T=1 ref");
                set_test_env("MAYA_NC_MAPPED_EMBED", nullptr);
            }
            {
                maya::e2e::gpu_model gm_emb(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                std::vector<float> mapped_step;
                for (uint32_t tok : prompt48) {
                    mapped_step = gm_emb.forward(&tok, 1u);
                }
                require(gm_emb.stats().mapped_embed_bytes_saved == tok_embd_bytes,
                        "isolated mapped-embed T=1: freed exact tok_embd_bytes");
                require(cosine_sim_vec(mapped_step, ref_logits_step) >= 0.999999,
                        "isolated mapped-embed T=1 parity vs device-embed T=1 ref");
            }
        }

        auto evict_all_vram_experts = [&](maya::e2e::gpu_model &gm_t) {
            for (int pass = 0; pass < 4 && gm_t.stats().expert_vram_bytes > 0u; ++pass) {
                const uint64_t ev_b     = gm_t.stats().expert_vram_bytes;
                const uint64_t cur_free = ops->info(0).mem_free;
                const uint64_t alloc_c  = gm_t.stats().ledger_allocated_bytes;
                gm_t.set_device_memory_budget(alloc_c + (512ull << 10));
                gm_t.set_vram_reserve(cur_free);
                (void) gm_t.check_late_vram_alloc(ev_b + (1ull << 20), maya::exec::LateAllocKind::KvGrow, false);
                gm_t.set_vram_reserve(0u);
                gm_t.set_device_memory_budget(512ull << 20);
            }
            require(gm_t.stats().expert_vram_bytes == 0u, "evict_all_vram_experts must clear all VRAM experts");
        };

        // Item 6 verification: MTP KV growth guard prevents silent VRAM bloat past tight device budget!
        {
            maya::e2e::gpu_model gm_mtp(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
            gm_mtp.set_mtp_enabled(true);
            std::vector<uint32_t> warm248(248u, 5u);
            (void) gm_mtp.forward(warm248.data(), static_cast<uint32_t>(warm248.size()));
            evict_all_vram_experts(gm_mtp);
            const uint64_t alloc_now = gm_mtp.stats().ledger_allocated_bytes;
            // Now pos=248 (MTP kv_cap=256, scratch already sized for T=248, expert_vram=0).
            // Tight device budget (+4 KiB): next 8 tokens require 256 -> 512 MTP KV growth -> must spill!
            gm_mtp.set_device_memory_budget(alloc_now + 4096ull);
            std::vector<uint32_t> plus8(8u, 7u);
            (void) gm_mtp.forward(plus8.data(), static_cast<uint32_t>(plus8.size()));
            std::vector<int32_t> drafts;
            std::vector<float> draft_probs;
            const int32_t nd = gm_mtp.draft_mtp(7u, 2, 0.0f, drafts, draft_probs);
            require(nd >= 0, "guarded MTP draft must succeed without crashing");
            const auto st_mtp = gm_mtp.stats();
            require(st_mtp.late_alloc_guard_denials > 0u, "MTP KV guard must record denial under tight budget");
            require(st_mtp.kv_spill_bytes > 0u, "MTP KV guard must spill KV to host_mapped instead of bloating VRAM");
            require(!gm_mtp.device_memory_ledger().any_oversubscribed(),
                    "guarded MTP KV growth must keep R3 ledger non-oversubscribed");
            std::cout << "    [N5 MTP] guard_denials=" << st_mtp.late_alloc_guard_denials
                      << " kv_spill=" << st_mtp.kv_spill_bytes << "B oversubscribed=0\n";
        }

        // P0-1, P0-2, P0-3, P0-4, P1-2, P1-4, P1-7 targeted live-GPU + fault-injection verification:
        {
            // (a) Negative device index & invalid/duplicate TP device IDs rejected (P1-4).
            bool neg_dev_threw = false;
            try {
                maya::e2e::gpu_model gm_bad(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, -1, true);
            } catch (const std::invalid_argument &) {
                neg_dev_threw = true;
            }
            require(neg_dev_threw, "gpu_model must reject negative device_index");

            {
                maya::e2e::gpu_model gm_tpchk(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                bool dup_tp_threw = false;
                try {
                    maya::e2e::gpu_model::tp_rank_config bad_tc{};
                    bad_tc.tp_degree  = 2u;
                    bad_tc.tp_rank    = 0u;
                    bad_tc.tp_devices = {0, 0};
                    gm_tpchk.configure_tp(bad_tc);
                } catch (const std::invalid_argument &) {
                    dup_tp_threw = true;
                }
                require(dup_tp_threw, "configure_tp must reject duplicate tp_devices");

                bool neg_tp_threw = false;
                try {
                    maya::e2e::gpu_model::tp_rank_config bad_tc{};
                    bad_tc.tp_degree  = 2u;
                    bad_tc.tp_rank    = 0u;
                    bad_tc.tp_devices = {0, -1};
                    gm_tpchk.configure_tp(bad_tc);
                } catch (const std::invalid_argument &) {
                    neg_tp_threw = true;
                }
                require(neg_tp_threw, "configure_tp must reject negative tp_devices");
            }

            // (b) P0-2: Lazy vision lender respects tight explicit R3 budget (0 GPU allocs bypassed, CPU fallback).
            {
                TestFaultOps fops(*ops);
                maya::e2e::gpu_model gm_v(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, 0, true);
                std::shared_ptr<const q4::mmproj> mp(q4::mmproj::load(mp_path));
                gm_v.attach_mmproj(mp);
                const uint64_t alloc_before  = gm_v.stats().ledger_allocated_bytes;
                const uint64_t calls_before  = fops.device_alloc_calls;
                gm_v.set_device_memory_budget(alloc_before + 64u);
                q4::rgb_image img{};
                img.width  = 8;
                img.height = 8;
                img.rgb.resize(8u * 8u * 3u, 96u);
                const auto vo = gm_v.encode_image(img, 0);
                require(vo.n_rows() == 4 && vo.n_embd == 64, "budget-constrained vision encode still succeeds via CPU fallback");
                require(fops.device_alloc_calls == calls_before,
                        "lazy vision under tight explicit R3 budget must NOT allocate GPU slab");
                require(gm_v.stats().late_alloc_guard_denials > 0u,
                        "lazy vision budget denial must be recorded");
                require(!gm_v.device_memory_ledger().any_oversubscribed(),
                        "tight vision budget must keep ledger non-oversubscribed");
            }

            // (c) P0-2: ExpertPool & StepGraph respect explicit R3 device budget + MAYA_Q4_EXPERTS_VRAM_PCT + public admission!
            {
                TestFaultOps fops(*ops);
                maya::e2e::gpu_model gm_ep(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, 0, true);
                // Set explicit budget smaller than dense+KV+all-experts (~3.5 MiB) so ExpertPool spills experts to RAM
                // without oversubscribing or bypassing the explicit device budget!
                const uint64_t small_budget = 1536ull << 10;
                gm_ep.set_device_memory_budget(small_budget);
                const uint32_t tok0 = 3u;
                (void) gm_ep.forward(&tok0, 1u);
                const auto st_ep = gm_ep.stats();
                require(st_ep.ledger_allocated_bytes <= small_budget,
                        "ExpertPool + StepGraph + model must not exceed explicit device budget");
                require(st_ep.expert_ram_slots > 0u,
                        "ExpertPool under tight explicit budget must spill experts to RAM");
                require(!gm_ep.device_memory_ledger().any_oversubscribed(),
                        "tight explicit budget preload must not oversubscribe");
            }
            {
                // Exhausted explicit budget (0B) blocks StepGraph / device alloc BEFORE raw->alloc!
                TestFaultOps fops(*ops);
                maya::e2e::gpu_model gm_zero(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, 0, true);
                gm_zero.set_device_memory_budget(0u);
                const uint64_t calls_before = fops.device_alloc_calls;
                bool blocked = false;
                try {
                    const uint32_t tok0 = 3u;
                    (void) gm_zero.forward(&tok0, 1u);
                } catch (const std::exception &) {
                    blocked = true;
                }
                require(blocked || gm_zero.stats().ledger_allocated_bytes == 0u,
                        "exhausted 0B explicit budget must block or spill all device allocations");
                require(fops.device_alloc_calls == calls_before,
                        "exhausted 0B budget must NEVER invoke raw device alloc");
            }
            {
                // P0-2: MAYA_Q4_GPU_EXPERTS_VRAM=0 must NEVER be bypassed by a generous explicit ledger override,
                // and public check_late_vram_alloc must enforce explicit ledger cap uniformly!
                set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", "0");
                maya::e2e::gpu_model gm_pct(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_pct.set_device_memory_budget(512ull << 20);
                const uint32_t tok0 = 3u;
                (void) gm_pct.forward(&tok0, 1u);
                require(gm_pct.stats().expert_vram_bytes == 0u && gm_pct.stats().expert_ram_slots > 0u,
                        "P0-2: MAYA_Q4_GPU_EXPERTS_VRAM=0 must force 0 VRAM experts even with generous explicit budget");
                const uint64_t live_now = gm_pct.stats().ledger_allocated_bytes;
                gm_pct.set_device_memory_budget(live_now + 4096u);
                const auto pub_dec = gm_pct.check_late_vram_alloc(65536u, maya::exec::LateAllocKind::KvGrow, false);
                require(!pub_dec.allowed,
                        "P0-2: public check_late_vram_alloc must enforce explicit ledger cap uniformly");
                set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
            }

            // (c2) P0-1, P1-1, P1-6, P1-9: Shared ownership, borrowed vs owned fast_scratch lifetime,
            // Metal backend skip, overlapping reserve_fast serialization, reserve_fast throw/skip reconciliation,
            // concurrent wrappers, install_fit_plan!
            {
                // Keep outer observer alive on *ops to verify borrowed vs owned fast_scratch retirement!
                maya::e2e::gpu_model gm_obs(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                const uint64_t obs_base = gm_obs.stats().ledger_allocated_bytes;
                {
                    q4::gpu_backend_options fast_opt{};
                    fast_opt.repeatable = false;
                    auto fast_ops = q4::open_backend(pack->ops, fast_opt);
                    const uint64_t exp_fast_b =
                        (fast_ops->info(0).mem_total >= (8ull << 30)) ? (64ull << 20) : (16ull << 20);
                    {
                        auto gm_f1 = std::make_unique<maya::e2e::gpu_model>(
                            mod, inst.get(), *src, binder, files->files.n_layer, geom, *fast_ops, 0, false);
                        const uint32_t tok0 = 2u;
                        (void) gm_f1->forward(&tok0, 1u);
                        const uint64_t alloc_f1 = gm_f1->stats().ledger_allocated_bytes;
                        require(alloc_f1 >= exp_fast_b,
                                "non-repeatable gpu_model must account for backend reserve_fast bytes (" +
                                    std::to_string(exp_fast_b) + "), got " + std::to_string(alloc_f1));

                        auto gm_f2 = std::make_unique<maya::e2e::gpu_model>(
                            mod, inst.get(), *src, binder, files->files.n_layer, geom, *fast_ops, 0, false);
                        const auto led_f2 = gm_f2->device_memory_ledger();
                        const auto *le2   = led_f2.find(gm_f2->device_info().index);
                        require(le2 != nullptr && le2->live_scratch_bytes < gm_f1->stats().weight_bytes_gpu,
                                "P1-6: second wrapper live_scratch_bytes must not attribute sibling weights");

                        // P1-6: install_fit_plan populates planned_total_bytes on the ledger!
                        maya::exec::FitPlanResult fake_plan{};
                        maya::exec::DeviceMemoryLedgerEntry de{};
                        de.device_index          = gm_f2->device_info().index;
                        de.planned_weights_mib   = 128;
                        de.planned_kv_mib        = 32;
                        de.planned_state_mib     = 4;
                        de.planned_scratch_mib   = 16;
                        de.planned_vision_mib    = 0;
                        de.planned_weights_bytes = 128ull << 20;
                        de.planned_kv_bytes      = 32ull << 20;
                        de.planned_state_bytes   = 4ull << 20;
                        de.planned_scratch_bytes = 16ull << 20;
                        de.planned_vision_bytes  = 0u;
                        fake_plan.device_ledger.push_back(de);
                        gm_f2->install_fit_plan(fake_plan);
                        const auto led_p2 = gm_f2->device_memory_ledger();
                        require(led_p2.total_planned_bytes() == (180ull << 20),
                                "P1-6: install_fit_plan must install planned_total_bytes on device ledger");

                        // Destroy gm_f1 while gm_f2 still lives: fast_scratch stays charged!
                        gm_f1.reset();
                        require(gm_f2->stats().ledger_allocated_bytes >= exp_fast_b,
                                "P0-1: borrowed backend fast_scratch must stay charged while sibling wrapper lives");
                    }
                    // P0-1: Even after BOTH wrappers die, borrowed fast_ops is STILL ALIVE, so its
                    // fast_scratch_by_raw MUST NOT be retired prematurely while fast_ops stays alive!
                    require(gm_obs.stats().ledger_allocated_bytes >= obs_base + exp_fast_b,
                            "P0-1: borrowed backend fast_scratch must NOT be retired while borrowed backend stays alive");

                    // P0-1: reserve_fast throw reconciles stale charge to 0; stripped/absent hook & Metal skip charge!
                    {
                        TestFaultOps fops_rf(*fast_ops);
                        maya::e2e::gpu_model gm_rf(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_rf, 0, false);
                        const uint64_t pre_throw = gm_rf.stats().ledger_allocated_bytes;
                        require(pre_throw >= obs_base + exp_fast_b * 2u,
                                "P0-1: fops_rf reserve_fast charged separately");
                        fops_rf.fail_next_reserve_fast = true;
                        bool rf_threw = false;
                        try {
                            gm_rf.ledger_dev_ops().reserve_fast(0, exp_fast_b * 2u);
                        } catch (const std::exception &) {
                            rf_threw = true;
                        }
                        require(rf_threw, "P0-1: injected reserve_fast failure must propagate");
                        require(gm_rf.stats().ledger_allocated_bytes + exp_fast_b == pre_throw,
                                "P0-1: failed reserve_fast must reconcile stale prior fast_scratch charge to 0");
                    }
                    {
                        TestFaultOps fops_skip(*fast_ops);
                        fops_skip.strip_reserve_fast_table = true;
                        const uint64_t before_skip = gm_obs.stats().ledger_allocated_bytes;
                        maya::e2e::gpu_model gm_skip(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_skip, 0, false);
                        require(gm_skip.stats().ledger_allocated_bytes == before_skip,
                                "P0-1: skipped reserve_fast (absent backend table/hook) must charge 0 fast_scratch bytes");
                    }
                    {
                        // P0-1: Metal backend must skip fast-scratch charge even with non-null table->reserve_fast!
                        TestFaultOps fops_metal(*fast_ops);
                        fops_metal.override_backend_name = "metal";
                        const uint64_t before_metal = gm_obs.stats().ledger_allocated_bytes;
                        maya::e2e::gpu_model gm_metal(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_metal, 0, false);
                        require(gm_metal.stats().ledger_allocated_bytes == before_metal,
                                "P0-1: di.backend == \"metal\" must skip fast-scratch charge");
                    }
                    {
                        // P1-9: Overlapping reserve_fast calls on the same &raw_ serialize without double-charging!
                        TestFaultOps fops_ser(*fast_ops);
                        maya::e2e::gpu_model gm_ser(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ser, 0, false);
                        const uint64_t before_ser = gm_ser.stats().ledger_allocated_bytes;
                        const uint64_t grow_floats = (exp_fast_b / sizeof(float)) + 1024u;
                        std::thread t1([&]() { gm_ser.ledger_dev_ops().reserve_fast(0, grow_floats); });
                        std::thread t2([&]() { gm_ser.ledger_dev_ops().reserve_fast(0, grow_floats); });
                        t1.join();
                        t2.join();
                        const uint64_t after_ser = gm_ser.stats().ledger_allocated_bytes;
                        require(after_ser == before_ser + 1024u * sizeof(float),
                                "P1-9: overlapping reserve_fast calls per &raw_ must charge exact single delta");
                    }
                    // P0-1: Destroying borrowed fops_ser MUST automatically retire its fast_scratch_by_raw
                    // via q4_dev_ops teardown hook (NO synthetic throw!) while fast_ops stays charged!
                    require(gm_obs.stats().ledger_allocated_bytes == obs_base + exp_fast_b,
                            "P0-1: borrowed fops_ser destruction must retire its fast_scratch while fast_ops lives (got " +
                                std::to_string(gm_obs.stats().ledger_allocated_bytes) + ", expected " +
                                std::to_string(obs_base + exp_fast_b) + ")");
                }
                // P0-1: Destroying borrowed fast_ops MUST automatically retire its fast_scratch_by_raw
                // while gm_obs stays alive on the same GPU (0B leaked in SharedDeviceLedgerOwner)!
                require(gm_obs.stats().ledger_allocated_bytes == obs_base,
                        "P0-1: borrowed fast_ops destruction must retire exact fast_scratch while gm_obs stays alive (got " +
                            std::to_string(gm_obs.stats().ledger_allocated_bytes) + ", expected " +
                            std::to_string(obs_base) + ")");
                // Verify a subsequent borrowed backend on the same GPU charges cleanly and retires cleanly!
                {
                    q4::gpu_backend_options fast_opt2{};
                    fast_opt2.repeatable = false;
                    auto fast_ops2 = q4::open_backend(pack->ops, fast_opt2);
                    const uint64_t exp_fast_b2 =
                        (fast_ops2->info(0).mem_total >= (8ull << 30)) ? (64ull << 20) : (16ull << 20);
                    {
                        maya::e2e::gpu_model gm_reuse(mod, inst.get(), *src, binder, files->files.n_layer, geom,
                                                      *fast_ops2, 0, false);
                        require(gm_obs.stats().ledger_allocated_bytes == obs_base + exp_fast_b2,
                                "P0-1: subsequent borrowed backend charges clean fast_scratch");
                    }
                    require(gm_obs.stats().ledger_allocated_bytes == obs_base + exp_fast_b2,
                            "P0-1: subsequent borrowed backend retains fast_scratch until backend dies");
                }
                require(gm_obs.stats().ledger_allocated_bytes == obs_base,
                        "P0-1: subsequent borrowed backend retires exact fast_scratch on teardown");
            }
            // After gm_obs and fast_ops are both destroyed, shared owner expires cleanly; verify owned-backend
            // fast_scratch IS retired on teardown while an observer stays alive!
            {
                maya::e2e::gpu_model gm_obs2(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                const uint64_t obs2_base = gm_obs2.stats().ledger_allocated_bytes;
                require(obs2_base == 0u, "fresh shared owner starts at 0B after fast_ops teardown");
                {
                    maya::e2e::gpu_model gm_owned(mod, inst.get(), *src, binder, files->files.n_layer, geom, pack->ops, 0, false);
                    require(gm_owned.stats().ledger_allocated_bytes > obs2_base,
                            "P0-1: owned-backend non-repeatable gpu_model charges fast_scratch");
                }
                require(gm_obs2.stats().ledger_allocated_bytes == obs2_base,
                        "P0-1: owned-backend gpu_model MUST retire fast_scratch cleanly on teardown");
            }
            {
                // Failed preload (tight budget rejects StepGraph/ptr-tables) must roll back cleanly so retry works!
                maya::e2e::gpu_model gm_retry(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_retry.set_device_memory_budget(256ull << 10);  // too small to complete preload
                bool first_failed = false;
                try {
                    const uint32_t tok0 = 3u;
                    (void) gm_retry.forward(&tok0, 1u);
                } catch (const std::exception &) {
                    first_failed = true;
                }
                require(first_failed, "first preload under tiny budget must fail");
                // Raise budget and retry on the SAME gpu_model instance: must NOT hit ExpertPool registration prohibition!
                gm_retry.set_device_memory_budget(512ull << 20);
                const uint32_t tok0 = 3u;
                const auto l_ok = gm_retry.forward(&tok0, 1u);
                require(l_ok.size() == 256u, "retry after failed preload must succeed cleanly");
            }
            {
                // P1-4: Reordered borrowed device context (local ordinal 0 -> physical ID 3) keeps physical ID separate!
                TestFaultOps fops_phys(*ops);
                fops_phys.override_phys_index[0] = 3;
                maya::e2e::gpu_model gm_phys(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_phys, 0, true);
                require(gm_phys.device_info().index == 3, "public device_info().index must report physical ID 3");
                const auto led_p = gm_phys.device_memory_ledger();
                require(led_p.find(3) != nullptr && led_p.find(0) == nullptr,
                        "ledger must be keyed by physical ID 3, not local ordinal 0");
            }

            // (d) P0-6 & P0-1 & P1-7: Mid-demotion cap refusal + later pointer-table upload failure rollback + exact handle/byte reconciliation + bit-exact retry!
            {
                const uint32_t tok0 = 5u;
                const uint32_t tok1 = 6u;
                std::vector<float> ref_tok1_logits;
                {
                    maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                    (void) gm_ref.forward(&tok0, 1u);
                    ref_tok1_logits = gm_ref.forward(&tok1, 1u);
                }

                TestFaultOps fops_ev(*ops);
                maya::e2e::gpu_model gm_ev(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ev, 0, true);
                const auto l_before = gm_ev.forward(&tok0, 1u);
                const uint64_t before_alloc   = gm_ev.stats().ledger_allocated_bytes;
                const uint64_t before_handles = gm_ev.stats().live_device_allocs;
                const uint64_t vram_exp_b     = gm_ev.stats().expert_vram_bytes;
                if (vram_exp_b > 0u) {
                    // P0-6 & P1-7 part 1: Cap refusal proves demotion was actually attempted (denials advanced,
                    // !allowed, 0 reclaimed), exact handles & bytes unchanged!
                    const uint64_t denials_pre = gm_ev.stats().late_alloc_guard_denials;
                    const uint64_t cur_free0   = ops->info(0).mem_free;
                    gm_ev.set_device_memory_budget(before_alloc);
                    gm_ev.set_vram_reserve(cur_free0);
                    const auto dec_refused =
                        gm_ev.check_late_vram_alloc(vram_exp_b, maya::exec::LateAllocKind::KvGrow, false);
                    gm_ev.set_vram_reserve(0u);
                    require(!dec_refused.allowed && dec_refused.bytes_reclaimed == 0u,
                            "P0-6/P1-7: mid-demotion cap refusal must deny and roll back atomically with 0 reclaimed");
                    require(gm_ev.stats().late_alloc_guard_denials > denials_pre,
                            "P1-7: mid-demotion cap refusal must prove demotion/table alloc was actually attempted");
                    require(gm_ev.stats().ledger_allocated_bytes == before_alloc &&
                                gm_ev.stats().live_device_allocs == before_handles &&
                                gm_ev.stats().expert_vram_bytes == vram_exp_b,
                            "P0-6/P1-7: refused demotion must preserve exact bytes, live handles, and expert_vram_bytes");

                    // P0-6 & P1-7 part 2: Fail a specific LATER pointer-table H2D upload (after all 8 D2H copies
                    // for 2 tensors * 4 experts + first table upload!) -> must roll back cleanly, reconcile exact
                    // handles & bytes, and leave retry forward bit-exact with clean reference!
                    gm_ev.set_vram_reserve(0u);
                    gm_ev.set_device_memory_budget(before_alloc + (256ull << 10));
                    const uint64_t copies_before_fail = fops_ev.copy_calls;
                    // 4 experts * 2 tensors = 8 D2H copies, then 4 table H2D uploads (ptr+vram * 2 tensors):
                    // fail copy index 9 (second table upload, after D2H + first table upload already ran!).
                    fops_ev.fail_copy_countdown = 9;
                    const auto dec_tbl_fail =
                        gm_ev.check_late_vram_alloc(vram_exp_b, maya::exec::LateAllocKind::KvGrow, false);
                    fops_ev.fail_copy_countdown = -1;
                    require(fops_ev.copy_calls >= copies_before_fail + 10u,
                            "P1-7: mid-demotion table-upload fault must actually reach later table H2D copy");
                    require(!dec_tbl_fail.allowed && dec_tbl_fail.bytes_reclaimed == 0u,
                            "P0-6/P1-7: failed later table upload must roll back with 0 reclaimed");
                    require(gm_ev.stats().ledger_allocated_bytes == before_alloc &&
                                gm_ev.stats().live_device_allocs == before_handles &&
                                gm_ev.stats().expert_vram_bytes == vram_exp_b,
                            "P0-6/P1-7: failed later table upload must reconcile exact handles and bytes");

                    gm_ev.set_device_memory_budget(512ull << 20);
                    const auto l_after_refusal = gm_ev.forward(&tok1, 1u);
                    require(l_after_refusal == ref_tok1_logits,
                            "P0-6/P1-7: retry forward after mid-demotion table-upload rollback must match bit-exact");

                    // P0-6 & P0-7: Failed sync_ptr_tables restore during demotion propagates & quarantines pool;
                    // uncertain chunk release detaches handle with 0 double-free & 0 false reclamation!
                    {
                        TestFaultOps fops_unc_ch(*ops);
                        maya::e2e::gpu_model gm_uc(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_unc_ch, 0, true);
                        (void) gm_uc.forward(&tok0, 1u);
                        const uint64_t ev_b = gm_uc.stats().expert_vram_bytes;
                        if (ev_b > 0u) {
                            const uint64_t cf = ops->info(0).mem_free;
                            const uint64_t ac = gm_uc.stats().ledger_allocated_bytes;
                            gm_uc.set_device_memory_budget(ac + (256ull << 10));
                            gm_uc.set_vram_reserve(cf);
                            fops_unc_ch.fail_post_free_release = true;
                            const uint64_t rel_pre = fops_unc_ch.release_calls;
                            const auto dec_uc =
                                gm_uc.check_late_vram_alloc(ev_b, maya::exec::LateAllocKind::KvGrow, false);
                            // Group has 2 contiguous chunks (w1, w2): chunk 0 fails (uncertain, 0 reclaimed),
                            // chunk 1 succeeds -> bytes_reclaimed MUST be strictly < ev_b!
                            require(dec_uc.bytes_reclaimed < ev_b,
                                    "P0-7: failed/uncertain chunk release must NOT count failed chunk in bytes_reclaimed");
                            const uint64_t rel_mid = fops_unc_ch.release_calls;
                            require(rel_mid > rel_pre, "P0-7: chunk release was invoked");
                            // Retry late check: detached uncertain chunk MUST NOT be double-freed or falsely reclaimed!
                            const auto dec_uc2 =
                                gm_uc.check_late_vram_alloc(ev_b, maya::exec::LateAllocKind::KvGrow, false);
                            require(dec_uc2.bytes_reclaimed == 0u && fops_unc_ch.release_calls == rel_mid,
                                    "P0-7: detached uncertain chunk must NEVER double-free or falsely reclaim on retry");
                            ++expected_unknown_allocs;
                        }
                    }
                    {
                        // P0-4: True 3-tier pool (51% VRAM so 1 ring slot + 1 VRAM expert fit on NE=4 without int-div truncation,
                        // + 30% mapped RAM + Disk) with CPU RAM lane disabled MUST NOT reject valid mapped RAM experts!
                        set_test_env("MAYA_NC_MAPPED_EMBED", "0");
                        set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", "51");
                        set_test_env("MAYA_Q4_GPU_EXPERTS_RAM", "30");
                        {
                            TestFaultOps fops_pf(*ops);
                            maya::e2e::gpu_model gm_pf(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_pf, 0, true);
                            gm_pf.set_cpu_ram_lane(false);
                            const auto l_3t = gm_pf.forward(&tok0, 1u);
                            require(l_3t.size() == 256u && gm_pf.stats().expert_vram_bytes > 0u &&
                                        gm_pf.stats().expert_ram_slots > 0u,
                                    "P0-4: 3-tier pool (VRAM + valid mapped RAM + Disk) with CPU RAM lane disabled must run cleanly");
                            const auto l_3t2 = gm_pf.forward(&tok1, 1u);
                            require(l_3t2.size() == 256u && cosine_sim_vec(l_3t2, ref_tok1_logits) >= 0.99999,
                                    "P0-4: 3-tier pool GPU-only dispatch preserves forward parity");
                        }
                        set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
                        set_test_env("MAYA_Q4_GPU_EXPERTS_RAM", nullptr);
                        set_test_env("MAYA_NC_MAPPED_EMBED", nullptr);
                    }
                    {
                        // P0-6: Failed sync_ptr_tables restore AND failed ops.sync(l_copy) during slotted demotion
                        // must propagate (NOT return 0u), poison via member flag, and reject wdesc/all_gpu_accessible/reset_cold!
                        // Plus stream-ordering check: ops.sync(l_copy) runs BEFORE restore copies on q4_queue_copy!
                        maya::exec::ExpertPool ep_q;
                        const q4::gguf_tensor *ew1 = nullptr;
                        for (const auto &t : src->file().tensors()) {
                            if ((t.name.find("experts.w1") != std::string::npos || t.name.find("exps") != std::string::npos) &&
                                t.ne[2] >= 2) {
                                ew1 = &t;
                                break;
                            }
                        }
                        require(ew1 != nullptr, "P0-6: must locate 3D routed expert tensor in synthetic model");
                        const uint32_t ne = static_cast<uint32_t>(ew1->ne[2]);
                        q4_launch lq{0, q4_queue_compute, {}};

                        // Subtest 1: Clean rollback verifies ops.sync(l_copy) runs BEFORE restore copies on q4_queue_copy!
                        {
                            TestFaultOps fops_ord(*ops);
                            maya::exec::ExpertPool ep_ord;
                            const uint32_t gid_ord = ep_ord.register_group(0u, ne, {ew1});
                            const uint64_t one_exp_b = ep_ord.tensor_spec(gid_ord, 0u).aligned_bytes;
                            ep_ord.finalize(fops_ord, 0, lq, 0u, {}, one_exp_b * 2u, one_exp_b * 4u);
                            const uint64_t sync_pre = fops_ord.copy_queue_sync_calls;
                            // Copy 0 = D2H victim, copy 1 = d_ptr_table upload (touched_tables=true),
                            // copy 2 = d_vram_ptr_table upload -> fail copy 2 so rollback syncs l_copy & restores!
                            fops_ord.fail_copy_countdown = 2;
                            uint64_t dummy_rec = 0u;
                            const uint32_t nd = ep_ord.demote_cold_vram_experts(fops_ord, lq, one_exp_b, &dummy_rec);
                            fops_ord.fail_copy_countdown = -1;
                            require(nd == 0u && dummy_rec == 0u, "P0-6: clean slotted rollback returns 0u");
                            require(fops_ord.copy_queue_sync_calls >= sync_pre + 2u &&
                                        fops_ord.copy_queue_syncs_at_last_copy >= sync_pre + 1u &&
                                        fops_ord.last_copy_queue == q4_queue_copy,
                                    "P0-6: demote rollback must sync q4_queue_copy BEFORE restore copies on q4_queue_copy");
                            ep_ord.release();
                        }

                        // Subtest 2: Failed ops.sync(l_copy) when touched_tables=true propagates & poisons (incl. reset_cold)!
                        {
                            TestFaultOps fops_qs(*ops);
                            maya::exec::ExpertPool ep_qs;
                            const uint32_t gid_qs = ep_qs.register_group(0u, ne, {ew1});
                            const uint64_t one_exp_b = ep_qs.tensor_spec(gid_qs, 0u).aligned_bytes;
                            ep_qs.finalize(fops_qs, 0, lq, 0u, {}, one_exp_b * 2u, one_exp_b * 4u);
                            fops_qs.fail_copy_countdown = 2;
                            fops_qs.fail_next_copy_sync = true;
                            bool sync_err_propagated = false;
                            try {
                                uint64_t dummy_rec = 0u;
                                (void) ep_qs.demote_cold_vram_experts(fops_qs, lq, one_exp_b, &dummy_rec);
                            } catch (const std::exception &) {
                                sync_err_propagated = true;
                            }
                            fops_qs.fail_copy_countdown = -1;
                            fops_qs.fail_next_copy_sync = false;
                            require(sync_err_propagated,
                                    "P0-6: failed ops.sync(l_copy) in demote rollback with touched_tables must propagate");
                            bool reset_rejected = false;
                            try {
                                ep_qs.reset_cold(fops_qs, lq);
                            } catch (const std::exception &) {
                                reset_rejected = true;
                            }
                            require(reset_rejected && !ep_qs.all_gpu_accessible(gid_qs),
                                    "P0-6: poisoned ExpertPool after l_copy sync failure must reject reset_cold/access");
                            ep_qs.release();
                        }

                        // Subtest 3: Failed sync_ptr_tables restore propagates & poisons wdesc/all_gpu_accessible/reset_cold!
                        {
                            TestFaultOps fops_q(*ops);
                            const uint32_t gid_q = ep_q.register_group(0u, ne, {ew1});
                            const uint64_t one_exp_b = ep_q.tensor_spec(gid_q, 0u).aligned_bytes;
                            ep_q.finalize(fops_q, 0, lq, 0u, {}, one_exp_b * 2u, one_exp_b * 4u);
                            // P1-6: vram_budget().expert_vram_allocated aligns with live physical chunks!
                            require(ep_q.vram_budget().expert_vram_allocated == ep_q.stats_snapshot().vram_bytes,
                                    "P1-6: ExpertPool::vram_budget() must align with live physical VRAM chunks");
                            // Slotted demote: 1 D2H copy for 1 victim, then pointer-table H2D upload (touched_tables=true).
                            // Trigger persistent copy failure at table upload so BOTH upload AND sync_ptr_tables restore fail!
                            fops_q.fail_all_copies_from_call = fops_q.copy_calls + 2u;
                            bool dem_restore_propagated = false;
                            try {
                                uint64_t dummy_rec = 0u;
                                (void) ep_q.demote_cold_vram_experts(fops_q, lq, one_exp_b, &dummy_rec);
                            } catch (const std::exception &) {
                                dem_restore_propagated = true;
                            }
                            fops_q.fail_all_copies = false;
                            fops_q.fail_all_copies_from_call = UINT64_MAX;
                            require(dem_restore_propagated,
                                    "P0-6: failed sync_ptr_tables restore in demote_cold_vram_experts must propagate (not return 0u)");
                            bool dem_poisoned = false;
                            try {
                                (void) ep_q.wdesc(gid_q, 0u);
                            } catch (const std::exception &) {
                                dem_poisoned = true;
                            }
                            bool dem_reset_rejected = false;
                            try {
                                ep_q.reset_cold(fops_q, lq);
                            } catch (const std::exception &) {
                                dem_reset_rejected = true;
                            }
                            require(dem_poisoned && dem_reset_rejected && !ep_q.all_gpu_accessible(gid_q),
                                    "P0-6: quarantined ExpertPool after demote restore failure must reject wdesc/reset_cold/access");
                            ep_q.release();
                        }
                    }
                    {
                        // Direct P0-4 & P0-6 tests:
                        // (1) Partial host-pin failure demotes pin-failed experts to Disk in policy_, keeps
                        //     all_gpu_accessible* false, and blocks run_gpu_dma_staged (Fast Path 3, T>=16) safely!
                        // (2) prepare_disk_experts rollback stream ordering, ops.sync(l_copy) throw, and restore
                        //     failure propagation + poisoning (incl. reset_cold rejection)!
                        const q4::gguf_tensor *ew1 = nullptr;
                        for (const auto &t : src->file().tensors()) {
                            if ((t.name.find("experts.w1") != std::string::npos || t.name.find("exps") != std::string::npos) &&
                                t.ne[2] >= 2) {
                                ew1 = &t;
                                break;
                            }
                        }
                        require(ew1 != nullptr, "P0-4/P0-6: must locate 3D routed expert tensor in synthetic model");
                        const uint32_t ne = static_cast<uint32_t>(ew1->ne[2]);
                        q4_launch lp{0, q4_queue_compute, {}};

                        // P0-4 Direct Test: Partial host-pin failure (1 VRAM, 1 pinned RAM, 2 pin-failed -> Disk)
                        // with T=24 (>= 16) Fast Path 3 selection touching all 4 experts!
                        {
                            TestFaultOps fops_pin(*ops);
                            maya::exec::ExpertPool ep_pin;
                            const uint32_t gid_pin   = ep_pin.register_group(0u, ne, {ew1});
                            const uint64_t one_exp_b = ep_pin.tensor_spec(gid_pin, 0u).aligned_bytes;
                            fops_pin.override_max_alloc = one_exp_b;
                            fops_pin.fail_host_mapped_alloc_countdown = 1;  // pin slot 0 succeeds, slot 1 fails!
                            ep_pin.finalize(fops_pin, 0, lp, 0u, {}, one_exp_b, one_exp_b * 3u);
                            fops_pin.fail_host_mapped_alloc_countdown = -1;
                            fops_pin.override_max_alloc = 0;

                            const auto st_pin = ep_pin.stats_snapshot();
                            require(st_pin.vram_experts == 1u && st_pin.ram_experts == 1u && st_pin.disk_experts == 2u,
                                    "P0-4: partial host-pin failure must demote unpinned RAM experts to Disk in policy_ (vram=" +
                                        std::to_string(st_pin.vram_experts) + ", ram=" + std::to_string(st_pin.ram_experts) +
                                        ", disk=" + std::to_string(st_pin.disk_experts) + ")");
                            require(!ep_pin.all_gpu_accessible(gid_pin) && !ep_pin.all_gpu_accessible_all(),
                                    "P0-4: group with pin-failed/disk experts must report all_gpu_accessible* == false");
                            uint32_t disk_seen = 0u;
                            for (uint32_t e = 0; e < ne; ++e) {
                                if (ep_pin.policy().tier(gid_pin, e) == maya::exec::ExpertTier::Disk) {
                                    ++disk_seen;
                                    require(ep_pin.policy().slot(gid_pin, e) == -1 && !ep_pin.is_ram_resident(gid_pin, e) &&
                                                ep_pin.ram_host_ptr(gid_pin, 0u, e) == nullptr,
                                            "P0-4: demoted pin-failed expert must have slot=-1 and null ram_host_ptr");
                                }
                            }
                            require(disk_seen == 2u, "P0-4: exactly 2 pin-failed experts demoted to Disk");

                            // T=24, K=2 (48 routing entries touching all 4 experts including pin-failed Disk ones)
                            // with tight mem_free so bank_cap would force Fast Path 3 if unguarded!
                            std::vector<int32_t> h_sel24(48u);
                            for (size_t i = 0; i < h_sel24.size(); ++i) h_sel24[i] = static_cast<int32_t>(i % ne);
                            void *d_sel24 = fops_pin.alloc(0, h_sel24.size() * sizeof(int32_t), q4_mem::device);
                            fops_pin.copy(lp, d_sel24, h_sel24.data(), h_sel24.size() * sizeof(int32_t));
                            fops_pin.sync(lp);
                            fops_pin.override_mem_free = (384ull << 20) + one_exp_b * 4u;
                            bool batch_invoked = false;
                            const bool staged_before = ep_pin.run_gpu_dma_staged(
                                fops_pin, lp, gid_pin, static_cast<const int32_t *>(d_sel24), h_sel24.size(), 24u,
                                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) { batch_invoked = true; });
                            require(!staged_before && !batch_invoked,
                                    "P0-4: run_gpu_dma_staged (T=24 / Fast Path 3) must reject partial pin-failed group cleanly");

                            // Even AFTER prepare_disk_experts fills disk ring pointers, all_gpu_accessible & run_gpu_dma_staged stay false!
                            ep_pin.prepare_disk_experts(fops_pin, lp, gid_pin, h_sel24.data(), h_sel24.size());
                            require(!ep_pin.all_gpu_accessible(gid_pin) && !ep_pin.all_gpu_accessible_all(),
                                    "P0-4: disk_ring_ptr group must stay all_gpu_accessible == false even after staging");
                            const bool staged_after = ep_pin.run_gpu_dma_staged(
                                fops_pin, lp, gid_pin, static_cast<const int32_t *>(d_sel24), h_sel24.size(), 24u,
                                [&](const int32_t *, const std::vector<q4_wdesc> &, bool) { batch_invoked = true; });
                            require(!staged_after && !batch_invoked,
                                    "P0-4: run_gpu_dma_staged must remain guarded against disk_ring_ptr groups after staging");
                            fops_pin.override_mem_free = 0;
                            fops_pin.release(0, d_sel24, q4_mem::device);
                            ep_pin.release();
                        }

                        // P0-4 Live gpu_model E2E prefill T=24 (>= 16) under partial host-pin failure!
                        {
                            std::vector<uint32_t> prompt24(24u);
                            for (uint32_t i = 0; i < 24u; ++i) prompt24[i] = (i * 7u + 3u) % 256u;
                            std::vector<float> ref_pf24;
                            {
                                maya::e2e::gpu_model gm_ref24(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                                ref_pf24 = gm_ref24.forward(prompt24.data(), static_cast<uint32_t>(prompt24.size()));
                            }
                            set_test_env("MAYA_NC_MAPPED_EMBED", "0");
                            set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", "30");
                            {
                                q4::gpu_backend_options pf24_opt{};
                                pf24_opt.repeatable = false;
                                auto pf24_ops = q4::open_backend(pack->ops, pf24_opt);
                                TestFaultOps fops_pf24(*pf24_ops);
                                // 1 expert in synth_nc = w1 (32*4096*2 = 256 KiB) + w2 (4096*32*2 = 256 KiB) = 512 KiB.
                                // Cap max_alloc to 512 KiB so ram_slab takes 1 host_mapped alloc per RAM slot, and fail #1!
                                fops_pf24.override_max_alloc = 512ull << 10;
                                fops_pf24.fail_host_mapped_alloc_countdown = 1;
                                maya::e2e::gpu_model gm_pf24(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_pf24, 0, false);
                                const auto l_pf24 = gm_pf24.forward(prompt24.data(), static_cast<uint32_t>(prompt24.size()));
                                fops_pf24.override_max_alloc = 0;
                                fops_pf24.fail_host_mapped_alloc_countdown = -1;
                                const auto st24 = gm_pf24.stats();
                                require(st24.expert_vram_slots == 1u && st24.expert_ram_slots == 1u && st24.expert_disk_slots == 2u,
                                        "P0-4: live gpu_model T=24 (repeatable=false) partial host-pin failure must demote 2 unpinned experts to Disk");
                                require(l_pf24.size() == 256u && cosine_sim_vec(l_pf24, ref_pf24) >= 0.9999,
                                        "P0-4: live gpu_model T=24 (repeatable=false) prefill under partial host-pin failure must preserve parity");
                            }
                            set_test_env("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
                            set_test_env("MAYA_NC_MAPPED_EMBED", nullptr);
                        }

                        // P0-6 prepare_disk_experts: rollback stream ordering, ops.sync(l_copy) failure, and restore failure!
                        {
                            TestFaultOps fops_p(*ops);
                            maya::exec::ExpertPool ep_p;
                            const uint32_t gid_p = ep_p.register_group(0u, ne, {ew1});
                            // Force 100% Disk-tier (1B VRAM override, fail host_mapped pin immediately)!
                            fops_p.fail_host_mapped_alloc_countdown = 0;
                            ep_p.finalize(fops_p, 0, lp, 0u, {}, 1u, 1u);
                            fops_p.fail_host_mapped_alloc_countdown = -1;
                            const int32_t sel0 = 0;
                            ep_p.prepare_disk_experts(fops_p, lp, gid_p, &sel0, 1u);
                            require(!ep_p.is_ram_resident(gid_p, 0u) && ep_p.ram_host_ptr(gid_p, 0u, 0u) == nullptr,
                                    "P0-4: disk-staged/pin-failed expert must keep ram_host_ptr == nullptr and is_ram_resident == false");

                            // Subtest A: Clean rollback in prepare_disk_experts syncs q4_queue_copy BEFORE restore copies!
                            const int32_t sel1 = 1;
                            const uint64_t p_sync_pre = fops_p.copy_queue_sync_calls;
                            fops_p.fail_copy_countdown = 2;  // copy 0 = expert H2D, copy 1 = d_ptr_table, copy 2 = d_vram_ptr_table fails
                            bool p_clean_threw = false;
                            try {
                                ep_p.prepare_disk_experts(fops_p, lp, gid_p, &sel1, 1u);
                            } catch (const std::exception &) {
                                p_clean_threw = true;
                            }
                            fops_p.fail_copy_countdown = -1;
                            require(p_clean_threw &&
                                        fops_p.copy_queue_sync_calls >= p_sync_pre + 2u &&
                                        fops_p.copy_queue_syncs_at_last_copy >= p_sync_pre + 1u &&
                                        fops_p.last_copy_queue == q4_queue_copy,
                                    "P0-6: prepare_disk_experts rollback must sync q4_queue_copy BEFORE restore copies on q4_queue_copy");

                            // Subtest B: ops.sync(l_copy) throw during rollback when touched_tables=true propagates & poisons!
                            {
                                TestFaultOps fops_ps(*ops);
                                maya::exec::ExpertPool ep_ps;
                                const uint32_t gid_ps = ep_ps.register_group(0u, ne, {ew1});
                                fops_ps.fail_host_mapped_alloc_countdown = 0;
                                ep_ps.finalize(fops_ps, 0, lp, 0u, {}, 1u, 1u);
                                fops_ps.fail_host_mapped_alloc_countdown = -1;
                                fops_ps.fail_copy_countdown = 2;
                                fops_ps.fail_next_copy_sync = true;
                                bool ps_threw = false;
                                try {
                                    ep_ps.prepare_disk_experts(fops_ps, lp, gid_ps, &sel0, 1u);
                                } catch (const std::exception &) {
                                    ps_threw = true;
                                }
                                fops_ps.fail_copy_countdown = -1;
                                fops_ps.fail_next_copy_sync = false;
                                bool ps_reset_blocked = false;
                                try {
                                    ep_ps.reset_cold(fops_ps, lp);
                                } catch (const std::exception &) {
                                    ps_reset_blocked = true;
                                }
                                require(ps_threw && ps_reset_blocked && !ep_ps.all_gpu_accessible(gid_ps),
                                        "P0-6: prepare_disk_experts l_copy sync throw must propagate and poison (rejecting reset_cold)");
                                ep_ps.release();
                            }

                            // Subtest C: Failed table upload AND failed restore propagates & poisons (incl. reset_cold)!
                            TestFaultOps fops_p2(*ops);
                            maya::exec::ExpertPool ep_p2;
                            const uint32_t gid_p2 = ep_p2.register_group(0u, ne, {ew1});
                            fops_p2.fail_host_mapped_alloc_countdown = 0;
                            ep_p2.finalize(fops_p2, 0, lp, 0u, {}, 1u, 1u);
                            fops_p2.fail_host_mapped_alloc_countdown = -1;
                            fops_p2.fail_all_copies_from_call = fops_p2.copy_calls + 2u;
                            bool restore_propagated = false;
                            try {
                                ep_p2.prepare_disk_experts(fops_p2, lp, gid_p2, &sel0, 1u);
                            } catch (const std::exception &) {
                                restore_propagated = true;
                            }
                            fops_p2.fail_all_copies = false;
                            fops_p2.fail_all_copies_from_call = UINT64_MAX;
                            require(restore_propagated,
                                    "P0-6: failed sync_ptr_tables restore in prepare_disk_experts must propagate");
                            bool poisoned_blocked = false;
                            try {
                                (void) ep_p2.wdesc(gid_p2, 0u);
                            } catch (const std::exception &) {
                                poisoned_blocked = true;
                            }
                            bool p2_reset_blocked = false;
                            try {
                                ep_p2.reset_cold(fops_p2, lp);
                            } catch (const std::exception &) {
                                p2_reset_blocked = true;
                            }
                            require(poisoned_blocked && p2_reset_blocked && !ep_p2.all_gpu_accessible(gid_p2),
                                    "P0-6: quarantined ExpertPool must reject wdesc/reset_cold/access fail-closed");
                            ep_p2.release();
                            ep_p.release();
                        }
                    }

                    // Now leave 256 KiB explicit ledger headroom for replacement pointer tables while forcing reserve floor eviction!
                    const uint64_t cur_free = ops->info(0).mem_free;
                    const uint64_t alloc_pre_ev = gm_ev.stats().ledger_allocated_bytes;
                    gm_ev.set_device_memory_budget(alloc_pre_ev + (256ull << 10));
                    gm_ev.set_vram_reserve(cur_free);
                    const auto dec = gm_ev.check_late_vram_alloc(vram_exp_b, maya::exec::LateAllocKind::KvGrow, false);
                    require(dec.bytes_reclaimed > 0u,
                            "forced eviction with table headroom must reclaim cold VRAM expert chunks");
                    const uint64_t after_alloc = gm_ev.stats().ledger_allocated_bytes;
                    require(after_alloc < alloc_pre_ev,
                            "expert eviction must reduce ledger_allocated_bytes");
                    const uint64_t net_drop = alloc_pre_ev - after_alloc;
                    // P1-7 + Finding 15: Exact replacement pointer-table accounting (1 contiguous group * 2 tensors * 2 tables * 256B = 1024B)
                    // with exact net VRAM reclamation reporting (net_drop == dec.bytes_reclaimed == vram_exp_b - 1024B).
                    const uint64_t exact_tbl_bytes = 2u * 2u * 256u;
                    require(net_drop == dec.bytes_reclaimed && net_drop + exact_tbl_bytes == vram_exp_b,
                            "P1-7: expert eviction must deduct exact 1024B pointer tables and report exact net reclaimed bytes (reclaimed=" +
                                std::to_string(dec.bytes_reclaimed) + ", net_drop=" + std::to_string(net_drop) +
                                ", vram_exp_b=" + std::to_string(vram_exp_b) + ")");
                }
            }

            // (e) P0-3 & P1-7: True fresh 249+8 (257->512) and 1024+8 (1032->2048) KV growth + pure move preserves capacity + per-sibling fault injection!
            {
                maya::e2e::gpu_model gm_p2(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_p2.set_mtp_enabled(true);
                // Feed to pos=248 (248+8=256, so MTP kv_cap is still 256).
                std::vector<uint32_t> warm248(248u, 4u);
                (void) gm_p2.forward(warm248.data(), static_cast<uint32_t>(warm248.size()));
                evict_all_vram_experts(gm_p2);
                const uint64_t alloc_248 = gm_p2.stats().ledger_allocated_bytes;
                require(gm_p2.stats().kv_spill_bytes == 0u, "MTP KV starts resident in VRAM at cap=256");
                // Next +1 -> pos=249 -> need_seq=249+8=257 -> exact power-of-two 512 rows (3*512*64 = 96 KiB)!
                // Headroom 56 KiB > 257*192 (49 KiB) but < 96 KiB coexistence -> fixed guard denies and spills!
                gm_p2.set_device_memory_budget(alloc_248 + 56ull * 1024ull);
                const uint32_t tok249 = 7u;
                (void) gm_p2.forward(&tok249, 1u);
                std::vector<int32_t> dr;
                std::vector<float> pr;
                require(gm_p2.draft_mtp(7u, 1, 0.0f, dr, pr) >= 0, "fresh 249+8 (257->512) guarded MTP draft succeeds");
                require(gm_p2.stats().kv_spill_bytes > 0u,
                        "fresh 249+8 (257->512) KV growth must spill when headroom only covers 257 rows");
                require(!gm_p2.device_memory_ledger().any_oversubscribed(),
                        "fresh 249+8 KV growth must not oversubscribe");
            }
            {
                // True fresh 1024+8 (1032->2048) growth on a fresh model!
                maya::e2e::gpu_model gm_1k(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_1k.set_mtp_enabled(true);
                // Feed to pos=1016 (1016+8=1024, so MTP kv_cap is 1024).
                std::vector<uint32_t> chunk254(254u, 3u);
                for (int c = 0; c < 4; ++c) {
                    (void) gm_1k.forward(chunk254.data(), static_cast<uint32_t>(chunk254.size()));
                }
                evict_all_vram_experts(gm_1k);
                const uint64_t alloc_1k = gm_1k.stats().ledger_allocated_bytes;
                require(gm_1k.stats().kv_spill_bytes == 0u, "MTP KV stays resident in VRAM at cap=1024");
                // Next +8 -> pos=1024 -> need_seq=1024+8=1032 -> exact power-of-two 2048 rows (3*2048*64 = 384 KiB)!
                // Headroom 220 KiB > 1032*192 (194 KiB) but < 384 KiB coexistence -> must spill cleanly!
                gm_1k.set_device_memory_budget(alloc_1k + 220ull * 1024ull);
                std::vector<uint32_t> plus8(8u, 7u);
                (void) gm_1k.forward(plus8.data(), static_cast<uint32_t>(plus8.size()));
                std::vector<int32_t> dr;
                std::vector<float> pr;
                require(gm_1k.draft_mtp(7u, 1, 0.0f, dr, pr) >= 0, "fresh 1024+8 (1032->2048) guarded MTP draft succeeds");
                require(gm_1k.stats().kv_spill_bytes > 0u, "fresh 1024+8 must spill under tight budget");
                require(!gm_1k.device_memory_ledger().any_oversubscribed(),
                        "fresh 1024+8 KV growth must not oversubscribe");
            }
            {
                // P0-3 per-sibling fault injection (sibling 0=K, 1=V, 2=KI) verifying accepted prefix SURVIVES bit-exact!
                std::vector<uint32_t> prefix32(32u);
                for (uint32_t i = 0; i < 32u; ++i) prefix32[i] = (i * 5u + 1u) % 256u;
                const uint32_t probe_tok = 19u;
                std::vector<float> clean_ref_logits;
                {
                    maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                    (void) gm_ref.forward(prefix32.data(), static_cast<uint32_t>(prefix32.size()));
                    evict_all_vram_experts(gm_ref);
                    clean_ref_logits = gm_ref.forward(&probe_tok, 1u);
                }
                for (int sib = 0; sib < 3; ++sib) {
                    TestFaultOps fops_sib(*ops);
                    maya::e2e::gpu_model gm_sib(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_sib, 0, true);
                    (void) gm_sib.forward(prefix32.data(), static_cast<uint32_t>(prefix32.size()));
                    evict_all_vram_experts(gm_sib);
                    const uint64_t alloc_pre = gm_sib.stats().ledger_allocated_bytes;
                    const uint64_t sync_pre_sib = fops_sib.sync_calls;
                    const uint64_t hmr_pre_sib  = fops_sib.host_mapped_releases;
                    // Force spill on grow past 2048 and inject device_ptr failure specifically on sibling `sib`!
                    gm_sib.set_device_memory_budget(alloc_pre + 1024u);
                    fops_sib.fail_device_ptr_countdown = sib;
                    bool sib_failed = false;
                    try {
                        std::vector<uint32_t> big_grow(2030u, 2u);
                        (void) gm_sib.forward(big_grow.data(), static_cast<uint32_t>(big_grow.size()));
                    } catch (const std::exception &) {
                        sib_failed = true;
                    }
                    fops_sib.fail_device_ptr_countdown = -1;
                    require(sib_failed, "per-sibling device_ptr fault injection must throw for sib=" + std::to_string(sib));
                    if (sib > 0) {
                        // P0-3: Sibling 0 issued a preserve DMA copy into host_mapped before sibling `sib` threw;
                        // RAII sync guard MUST call sync() BEFORE StagedKvAlloc destructor unmaps host_mapped!
                        require(fops_sib.host_mapped_releases > hmr_pre_sib &&
                                    fops_sib.syncs_before_last_hm_release > sync_pre_sib,
                                "P0-3: RAII sync guard must sync in-flight DMA BEFORE unwinding host_mapped buffers");
                    }
                    // Clear tight cap and verify the accepted 32-token prefix SURVIVED bit-exact!
                    gm_sib.set_device_memory_budget(512ull << 20);
                    const auto survived_logits = gm_sib.forward(&probe_tok, 1u);
                    require(survived_logits == clean_ref_logits,
                            "P0-3: accepted 32-token prefix must survive bit-exact after sibling " +
                                std::to_string(sib) + " fault!");
                }
            }

            // (f) P0-4, P0-3, P1-5, P1-8: Pure-move capacity preservation, distinct host/device alias dispatch (GpuStore,
            // QuantIndexStore, unpacked BoxColdAttentionPager), ExpertPool CPU-disabled fail-closed, & overflow guard!
            {
                TestFaultOps fops(*ops);
                maya::kv::GpuStore ks;
                ks.configure(MAYA_KV_F32, 16u, 64u);
                ks.set_resident_limit(16u);
                // P1-5: 32-bit doubling overflow must throw instead of wrapping / looping forever!
                q4_launch l{0, q4_queue_compute, {}};
                bool kv_ov_threw = false;
                try {
                    (void) ks.ensure_capacity(fops, 0, l, 0x90000000u, 0u);
                } catch (const std::overflow_error &) {
                    kv_ov_threw = true;
                }
                require(kv_ov_threw, "P1-5: GpuStore 32-bit doubling overflow must throw std::overflow_error");

                maya::kv::QuantIndexStore qis;
                qis.configure(16u, false, 64u);
                bool qi_ov_threw = false;
                try {
                    (void) qis.ensure_capacity(fops, 0, l, 0x90000000u, 0u);
                } catch (const std::overflow_error &) {
                    qi_ov_threw = true;
                }
                require(qi_ov_threw, "P1-5: QuantIndexStore 32-bit doubling overflow must throw std::overflow_error");

                // P0-3: Pure device -> host_mapped move preserves existing capacity (NO gratuitous doubling) + prefix rows!
                {
                    maya::kv::GpuStore mv_ks;
                    mv_ks.configure(MAYA_KV_F32, 16u, 256u);
                    require(mv_ks.ensure_capacity(fops, 0, l, 100u, 0u), "mv_ks initial device alloc cap=256");
                    require(mv_ks.capacity() == 256u && !mv_ks.is_spilled(), "mv_ks starts resident cap=256");
                    std::vector<float> seed_rows(8u * 16u);
                    for (size_t i = 0; i < seed_rows.size(); ++i) seed_rows[i] = static_cast<float>(i + 1u) * 0.25f;
                    fops.copy(l, mv_ks.raw_ptr(), seed_rows.data(), seed_rows.size() * sizeof(float));
                    fops.sync(l);
                    const auto gp_move = mv_ks.plan_capacity(100u, /*force_spill=*/true);
                    require(gp_move.will_realloc && gp_move.next_cap == 256u && gp_move.dst_kind == q4_mem::host_mapped,
                            "P0-3: pure move must preserve cap=256 without doubling to 512");
                    auto st_mv = mv_ks.stage_capacity(fops, 0, l, 100u, 8u, /*force_spill=*/true, true);
                    fops.sync(l);
                    auto old_h = mv_ks.publish_staged_noexcept(st_mv);
                    if (old_h.ptr) fops.release(0, old_h.ptr, old_h.kind);
                    require(mv_ks.capacity() == 256u && mv_ks.is_spilled(), "P0-3: committed pure move kept cap=256");
                    std::vector<uint8_t> got_bytes(seed_rows.size() * sizeof(float), 0u);
                    mv_ks.download_row_range(fops, l, 0u, 8u, got_bytes.data());
                    require(std::memcmp(got_bytes.data(), seed_rows.data(), got_bytes.size()) == 0,
                            "P0-3: pure move must preserve exact prefix row contents");
                    mv_ks.release(fops, 0);
                }

                // P0-4: Unpacked BoxColdAttentionPager::prepare_attention returns checked distinct kernel_ptr() aliases!
                {
                    TestFaultOps fops_box(*ops);
                    fops_box.distinct_real_alias = true;
                    maya::kv::GpuStore bk, bv;
                    bk.configure(MAYA_KV_F32, 16u, 32u);
                    bv.configure(MAYA_KV_F32, 16u, 32u);
                    bk.set_resident_limit(16u);
                    bv.set_resident_limit(16u);
                    require(bk.ensure_capacity(fops_box, 0, l, 32u, 0u) && bk.is_spilled(), "box k_store spilled");
                    require(bv.ensure_capacity(fops_box, 0, l, 32u, 0u) && bv.is_spilled(), "box v_store spilled");
                    std::vector<float> kv_init(32u * 16u, 0.5f);
                    fops_box.copy(l, bk.raw_ptr(), kv_init.data(), kv_init.size() * sizeof(float));
                    fops_box.copy(l, bv.raw_ptr(), kv_init.data(), kv_init.size() * sizeof(float));
                    fops_box.sync(l);

                    maya::kv::BoxColdAttentionPager pager;
                    maya::kv::BoxQueryParams bqp{};
                    bqp.top_k_blocks = 1u;
                    bqp.local_blocks = 1u;
                    bqp.sink_blocks  = 0u;
                    pager.configure(/*n_kv_heads=*/1u, /*head_dim=*/16u, /*block_size=*/16u, bqp,
                                    /*cold_trigger_tokens=*/1u);
                    pager.on_kv_appended(fops_box, l, bk, bv, 0u, 32u);

                    void *d_q = fops_box.alloc(0, 16u * sizeof(float), q4_mem::device);
                    std::vector<float> q_host(16u, 0.25f);
                    fops_box.copy(l, d_q, q_host.data(), 16u * sizeof(float));
                    fops_box.sync(l);
                    maya::kv::ColdKvDmaPrefetcher kp, vp;
                    std::vector<int32_t> sel_pos;
                    const auto disp = pager.prepare_attention(
                        fops_box, 0, l, bk, bv, static_cast<const float *>(d_q), 1u, 32u, kp, vp, sel_pos);
                    require(disp.active && !disp.packed,
                            "P0-4: BoxColdAttentionPager must exercise unpacked sparse dispatch path");
                    require(disp.k_dev == bk.kernel_ptr(fops_box) && disp.k_dev != bk.raw_ptr(),
                            "P0-4: unpacked BoxColdAttentionPager k_dev must be distinct kernel_ptr alias, not raw host ptr");
                    require(disp.v_dev == bv.kernel_ptr(fops_box) && disp.v_dev != bv.raw_ptr(),
                            "P0-4: unpacked BoxColdAttentionPager v_dev must be distinct kernel_ptr alias, not raw host ptr");

                    fops_box.fail_device_ptr = true;
                    bool box_alias_threw = false;
                    try {
                        (void) pager.prepare_attention(
                            fops_box, 0, l, bk, bv, static_cast<const float *>(d_q), 1u, 32u, kp, vp, sel_pos);
                    } catch (const q4::error &) {
                        box_alias_threw = true;
                    }
                    fops_box.fail_device_ptr = false;
                    require(box_alias_threw,
                            "P0-4: unpacked BoxColdAttentionPager must fail cleanly when device_ptr returns null");
                    fops_box.release(0, d_q, q4_mem::device);
                    kp.release(&fops_box, 0);
                    vp.release(&fops_box, 0);
                    bk.release(fops_box, 0);
                    bv.release(fops_box, 0);
                }

                fops.distinct_fake_alias = true;
                require(ks.ensure_capacity(fops, 0, l, 32u, 0u), "GpuStore spills to host_mapped");
                require(ks.is_spilled(), "GpuStore is_spilled true");
                void *kptr = ks.kernel_ptr(fops);
                require(kptr != nullptr && kptr != ks.raw_ptr(),
                        "GpuStore::kernel_ptr must return verified distinct device_ptr alias");
                fops.fail_device_ptr = true;
                bool alias_threw = false;
                try {
                    (void) ks.kernel_ptr(fops);
                } catch (const q4::error &) {
                    alias_threw = true;
                }
                require(alias_threw, "GpuStore::kernel_ptr must fail cleanly when device_ptr returns null");
                fops.fail_device_ptr = false;
                ks.release(fops, 0);
                require(fops.released_host_handles == 1u,
                        "GpuStore::release must pass original host handle, not device alias");

                // P0-4 & P1-8: Distinct real host/device alias (dev_alias != host_handle) at actual GPU dispatch on spilled NemoChonk KV!
                {
                    TestFaultOps fops_cap(*ops);
                    fops_cap.capture_kernel_ptrs = true;
                    maya::e2e::gpu_model gm_cap(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_cap, 0, true);
                    gm_cap.set_mtp_enabled(true);
                    std::vector<uint32_t> warm248(248u, 5u);
                    (void) gm_cap.forward(warm248.data(), static_cast<uint32_t>(warm248.size()));
                    evict_all_vram_experts(gm_cap);
                    fops_cap.distinct_real_alias = true;
                    gm_cap.set_device_memory_budget(gm_cap.stats().ledger_allocated_bytes + 4096u);
                    std::vector<uint32_t> plus8(8u, 7u);
                    (void) gm_cap.forward(plus8.data(), static_cast<uint32_t>(plus8.size()));
                    std::vector<int32_t> dr;
                    std::vector<float> pr;
                    require(gm_cap.draft_mtp(7u, 1, 0.0f, dr, pr) >= 0, "spilled distinct-alias draft succeeds");
                    require(fops_cap.captured_raw_host_kernel_ptrs == 0u,
                            "P0-4/P1-8: kernel dispatch must NEVER receive raw host handle when distinct alias exists");
                    require(fops_cap.captured_verified_alias_ptrs > 0u,
                            "P0-4/P1-8: spilled kernel dispatches must pass distinct device_ptr alias (!= host handle)");
                }

                // P0-4: ExpertPool fallback NEVER dispatches raw host pointer when device_ptr() fails!
                // (1) With CPU RAM lane enabled, runs cleanly on CPU without allocating a VRAM ring;
                // (2) With CPU RAM lane disabled, fails closed BEFORE dispatching any GPU kernel with null ptr!
                {
                    set_test_env("MAYA_NC_MAPPED_EMBED", "0");
                    {
                        TestFaultOps fops_ep(*ops);
                        fops_ep.fail_device_ptr = true;
                        maya::e2e::gpu_model gm_epf(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ep, 0, true);
                        gm_epf.set_device_memory_budget(2560ull << 10);
                        const uint32_t tok0 = 3u;
                        const auto l_epf = gm_epf.forward(&tok0, 1u);
                        require(l_epf.size() == 256u && gm_epf.stats().expert_ram_slots > 0u,
                                "P0-4: ExpertPool with failing device_ptr safely falls back to CPU RAM lane");
                        fops_ep.fail_device_ptr = false;
                    }
                    {
                        TestFaultOps fops_nocpu(*ops);
                        fops_nocpu.fail_device_ptr = true;
                        maya::e2e::gpu_model gm_nocpu(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_nocpu, 0, true);
                        gm_nocpu.set_cpu_ram_lane(false);
                        // Force 0 VRAM experts so ALL experts are RAM-resident with null device_ptr!
                        gm_nocpu.set_device_memory_budget(1536ull << 10);
                        bool nocpu_threw = false;
                        try {
                            const uint32_t tok0 = 3u;
                            (void) gm_nocpu.forward(&tok0, 1u);
                        } catch (const std::exception &e) {
                            if (std::string(e.what()).find("device_ptr") != std::string::npos) {
                                nocpu_threw = true;
                            }
                        }
                        fops_nocpu.fail_device_ptr = false;
                        require(nocpu_threw,
                                "P0-4: ExpertPool with failing device_ptr and CPU RAM lane disabled must fail closed before GPU dispatch");
                    }
                    set_test_env("MAYA_NC_MAPPED_EMBED", nullptr);
                }

                // End-to-end spill path with failing device_ptr() inside gpu_model must throw cleanly & leak 0!
                TestFaultOps fops_fail(*ops);
                {
                    maya::e2e::gpu_model gm_fa(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_fail, 0, true);
                    gm_fa.set_mtp_enabled(true);
                    std::vector<uint32_t> warm248(248u, 5u);
                    (void) gm_fa.forward(warm248.data(), static_cast<uint32_t>(warm248.size()));
                    evict_all_vram_experts(gm_fa);
                    const uint64_t alloc_now = gm_fa.stats().ledger_allocated_bytes;
                    gm_fa.set_device_memory_budget(alloc_now + 1024u);
                    fops_fail.fail_device_ptr = true;
                    bool spill_alias_failed = false;
                    try {
                        std::vector<uint32_t> plus8(8u, 7u);
                        (void) gm_fa.forward(plus8.data(), static_cast<uint32_t>(plus8.size()));
                    } catch (const std::exception &e) {
                        if (std::string(e.what()).find("device_ptr") != std::string::npos) {
                            spill_alias_failed = true;
                        }
                    }
                    fops_fail.fail_device_ptr = false;
                    require(spill_alias_failed,
                            "spill path with failed device_ptr must fail cleanly without passing raw host ptr to kernels");
                }
            }

            // (g) P0-7 & P1-2: Release classification (Retained vs Uncertain) + vision loan slab growth keeps old slab on failure!
            {
                // (g1) Pre-release sync error -> Retained: handle & charge retained, second reclaim frees cleanly!
                {
                    TestFaultOps fops_ret(*ops);
                    maya::e2e::gpu_model gm_ret(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ret, 0, true);
                    const uint32_t tok0 = 1u;
                    (void) gm_ret.forward(&tok0, 1u);
                    const uint64_t alloc_before = gm_ret.stats().ledger_allocated_bytes;
                    require(gm_ret.init_vision_lender(1ull << 20, 2u, 2u) > 0u, "init_vision_lender (retained)");
                    require(gm_ret.vision_lend(4096u) == 4096u, "vision_lend allocates 4096B");
                    const uint64_t alloc_lent = gm_ret.stats().ledger_allocated_bytes;
                    require(alloc_lent == alloc_before + 4096u, "vision_lend charged 4096B to ledger");

                    // P1-2: Growing vision loan slab allocates new slab BEFORE freeing old slab!
                    gm_ret.set_device_memory_budget(alloc_lent + 4096u);  // cannot coexist 4096 + 16384
                    bool grow_denied = false;
                    try {
                        const uint64_t got = gm_ret.vision_lend(16384u);
                        if (got == 0u) grow_denied = true;
                    } catch (const std::exception &) {
                        grow_denied = true;
                    }
                    require(grow_denied, "P1-2: growing vision loan slab beyond coexistence budget must refuse/throw");
                    require(gm_ret.stats().ledger_allocated_bytes == alloc_lent,
                            "P1-2: failed vision loan growth must keep old 4096B slab alive and charged");
                    gm_ret.set_device_memory_budget(512ull << 20);

                    // Pre-release sync failure -> Retained!
                    fops_ret.fail_next_sync = true;
                    bool sync_threw = false;
                    try {
                        (void) gm_ret.vision_reclaim(0u);
                    } catch (const std::exception &) {
                        sync_threw = true;
                    }
                    require(sync_threw, "P0-7/P1-2: pre-release sync failure must throw");
                    require(gm_ret.stats().ledger_allocated_bytes == alloc_lent,
                            "P0-7/P1-2: retained handle must keep ledger charge");
                    (void) gm_ret.vision_reclaim(0u);
                    require(gm_ret.stats().ledger_allocated_bytes == alloc_before,
                            "P0-7/P1-2: second vision_reclaim frees retained handle and restores exact ledger balance");
                }

                // (g2) Post-free release error -> Uncertain: handle detached, NO double-free on retry, conservative charge retained, 0B CUDA leak!
                {
                    TestFaultOps fops_unc(*ops);
                    maya::e2e::gpu_model gm_unc(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_unc, 0, true);
                    const uint32_t tok0 = 1u;
                    (void) gm_unc.forward(&tok0, 1u);
                    require(gm_unc.init_vision_lender(1ull << 20, 2u, 2u) > 0u, "init_vision_lender (uncertain)");
                    require(gm_unc.vision_lend(4096u) == 4096u, "vision_lend 4096B (uncertain)");
                    const uint64_t alloc_lent = gm_unc.stats().ledger_allocated_bytes;
                    fops_unc.fail_post_free_release = true;
                    const uint64_t rel_before = fops_unc.release_calls;
                    bool rel_threw = false;
                    try {
                        (void) gm_unc.vision_reclaim(0u);
                    } catch (const std::exception &) {
                        rel_threw = true;
                    }
                    require(rel_threw, "P0-7: post-free release failure must propagate");
                    require(fops_unc.release_calls == rel_before + 1u, "release invoked once");
                    require(gm_unc.stats().ledger_allocated_bytes == alloc_lent,
                            "P0-7: uncertain release must retain conservative byte charge");
                    const uint64_t rel_after_first = fops_unc.release_calls;
                    (void) gm_unc.vision_reclaim(0u);
                    require(fops_unc.release_calls == rel_after_first,
                            "P0-7: uncertain handle must NEVER be double-freed on retry");
                    ++expected_unknown_allocs;
                }

                // (g3) P1-2: vision_lend MUST NOT revert granted if old_slab release throws AFTER publishing larger slab!
                {
                    TestFaultOps fops_vl(*ops);
                    maya::e2e::gpu_model gm_vl(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_vl, 0, true);
                    const uint32_t tok0 = 1u;
                    (void) gm_vl.forward(&tok0, 1u);
                    require(gm_vl.init_vision_lender(1ull << 20, 2u, 2u) > 0u, "init_vision_lender (g3)");
                    require(gm_vl.vision_lend(4096u) == 4096u, "vision_lend initial 4096B");
                    fops_vl.fail_post_free_release = true;
                    bool old_rel_threw = false;
                    try {
                        (void) gm_vl.vision_lend(8192u);
                    } catch (const std::exception &) {
                        old_rel_threw = true;
                    }
                    require(old_rel_threw, "P1-2: old_slab release throw propagates from vision_lend");
                    require(gm_vl.vision_lent_bytes() == 4096u + 8192u,
                            "P1-2: vision_lend must NOT revert granted after publishing the larger slab");
                    (void) gm_vl.vision_reclaim(0u);
                    ++expected_unknown_allocs;
                }

                // (g4) P0-7: Concurrent address recycling in LedgerDevOpsProxy::release must retire old record
                // via record_free instead of poisoning the newly live handle into uncertain_allocs!
                {
                    TestFaultOps fops_rec(*ops);
                    maya::e2e::gpu_model gm_rec(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_rec, 0, true);
                    auto &proxy = gm_rec.ledger_dev_ops();
                    const uint64_t base_b = gm_rec.stats().ledger_allocated_bytes;
                    void *p1 = proxy.alloc(0, 4096u, q4_mem::device);
                    require(gm_rec.stats().ledger_allocated_bytes == base_b + 4096u, "alloc p1 charged 4096B");
                    void *p2 = nullptr;
                    bool recycled_same_addr = false;
                    fops_rec.fail_post_free_release = true;
                    fops_rec.on_post_free_release_cb = [&](int d, void *freed_p, q4_mem k) {
                        // Simulate concurrent alloc on another thread while release is unwinding!
                        p2 = proxy.alloc(d, 4096u, k);
                        recycled_same_addr = (p2 == freed_p);
                    };
                    bool rec_threw = false;
                    try {
                        proxy.release(0, p1, q4_mem::device);
                    } catch (const std::exception &) {
                        rec_threw = true;
                    }
                    require(rec_threw && p2 != nullptr, "P0-7 concurrent recycle test ran");
                    if (recycled_same_addr) {
                        // Old p1 retired cleanly, p2 is live and NOT poisoned in uncertain_allocs!
                        require(gm_rec.stats().ledger_allocated_bytes == base_b + 4096u,
                                "P0-7: recycled live handle must retire old record without double-charging or poisoning");
                    }
                    proxy.release(0, p2, q4_mem::device);
                    if (recycled_same_addr) {
                        require(gm_rec.stats().ledger_allocated_bytes == base_b,
                                "P0-7: releasing unpoisoned recycled live handle restores exact baseline");
                    }
                }
            }

            std::cout << "  PASS  h9/n5_review_remediation_eviction_budget_pow2_alias_rollback\n";
        }
        require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                "nc live GPU teardown must leak 0 allocs beyond intentional unknown-release records");
        std::cout << "  PASS  h9/n5_live_gpu_nc_small_vram_ledger_vision_mtp\n";
    }

    // ---- P0-3 independent pooled index & P1-2 copy-failure rollback on GLM-5.3 with MTP ----
    {
        const std::string glm_mtp_path = tmp.file("synth_glm53_mtp_n5.gguf");
        write_synth_glm53_tp2_2048_gguf(glm_mtp_path, /*mixed_gate_up_types=*/false, /*with_mtp=*/true);
        auto src = maya::loader::gguf_source::open(glm_mtp_path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod   = glm_fixture_reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "glm53 mtp binder failed: " + binder.error());

        // Independent pooled index growth (kpool=2 -> need_p = need_seq/2 + 8; at seq=128 need_p=72 > pool_cap=64
        // while main glm53_kv_store cap=256 does NOT grow!) + P0-3 (main KV stays resident!) + P0-4/P1-8 distinct alias!
        {
            std::vector<uint32_t> warm110(110u, 3u);
            std::vector<uint32_t> plus18(18u, 5u);
            std::vector<float> ref_glm_logits;
            {
                maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                gm_ref.set_mtp_enabled(true);
                (void) gm_ref.forward(warm110.data(), static_cast<uint32_t>(warm110.size()));
                ref_glm_logits = gm_ref.forward(plus18.data(), static_cast<uint32_t>(plus18.size()));
            }
            TestFaultOps fops_g(*ops);
            fops_g.capture_kernel_ptrs = true;
            maya::e2e::gpu_model gm_g(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_g, 0, true);
            gm_g.set_mtp_enabled(true);
            (void) gm_g.forward(warm110.data(), 90u);
            for (int pass = 0; pass < 4 && gm_g.stats().expert_vram_bytes > 0u; ++pass) {
                const uint64_t ev_b     = gm_g.stats().expert_vram_bytes;
                const uint64_t cur_free = ops->info(0).mem_free;
                const uint64_t alloc_c  = gm_g.stats().ledger_allocated_bytes;
                gm_g.set_device_memory_budget(alloc_c + (512ull << 10));
                gm_g.set_vram_reserve(cur_free);
                (void) gm_g.check_late_vram_alloc(ev_b + (1ull << 20), maya::exec::LateAllocKind::KvGrow, false);
                gm_g.set_vram_reserve(0u);
                gm_g.set_device_memory_budget(512ull << 20);
            }
            // Warm up CpuRamExpertLane one-time scratch (T=20 >= 18) while pool_cap is still 64!
            (void) gm_g.forward(warm110.data() + 90u, 20u);
            const uint64_t kv_vram_before = gm_g.stats().kv_vram_bytes;
            const uint64_t alloc_now = gm_g.stats().ledger_allocated_bytes;
            // Enable distinct real device alias (dev_ptr != host_ptr) for the spilled KV/QuantIndexStore!
            fops_g.distinct_real_alias = true;
            // Tight budget: pool_k growth 64 -> 128 must spill ONLY pool_k while main KV (cap=256) stays in VRAM!
            gm_g.set_device_memory_budget(alloc_now + 256u);
            const auto spill_glm_logits = gm_g.forward(plus18.data(), static_cast<uint32_t>(plus18.size()));
            require(gm_g.stats().late_alloc_guard_denials > 0u,
                    "independent pooled index growth must be guarded when main KV does not grow");
            require(gm_g.stats().kv_spill_bytes > 0u,
                    "guarded pooled index must spill to host_mapped under tight budget");
            require(gm_g.stats().kv_vram_bytes > 0u && gm_g.stats().kv_vram_bytes < kv_vram_before,
                    "P0-3: adequate main KV store must stay resident in VRAM when only pooled index spills");
            require(!gm_g.device_memory_ledger().any_oversubscribed(),
                    "independent pooled index spill must keep ledger non-oversubscribed");
            require(fops_g.captured_raw_host_kernel_ptrs == 0u && fops_g.captured_verified_alias_ptrs > 0u,
                    "P0-4/P1-8: spilled GLM-5.3 QuantIndexStore dispatch must pass distinct device_ptr alias");
            require(cosine_sim_vec(spill_glm_logits, ref_glm_logits) >= 0.99999,
                    "P0-3/P0-4: spilled GLM-5.3 independent pool must preserve forward logits parity");
        }

        // P0-8 & P1-8: Successful KV growth of a smaller slot (256 -> 512) while another slot is already 512
        // MUST invalidate captured batch graph BEFORE retiring old 256-row handle (0 UAF, re-capture & replay)!
        {
            q4::gpu_backend_options fast_opt{};
            fast_opt.repeatable = false;
            auto fast_ops = q4::open_backend(pack->ops, fast_opt);

            std::vector<uint32_t> p0(260u);
            std::vector<uint32_t> p1(254u);
            for (size_t i = 0; i < p0.size(); ++i) p0[i] = static_cast<uint32_t>((i * 3u + 1u) % 128u);
            for (size_t i = 0; i < p1.size(); ++i) p1[i] = static_cast<uint32_t>((i * 5u + 7u) % 128u);

            // Single-slot references for both slots across 4 decode steps.
            std::vector<uint32_t> ref0_toks, ref1_toks;
            {
                maya::e2e::gpu_model g0(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                (void) g0.forward(p0.data(), static_cast<uint32_t>(p0.size()));
                uint32_t cur = 11u;
                for (int s = 0; s < 4; ++s) {
                    const auto lg = g0.forward(&cur, 1u);
                    cur = static_cast<uint32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    ref0_toks.push_back(cur);
                }
            }
            {
                maya::e2e::gpu_model g1(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
                (void) g1.forward(p1.data(), static_cast<uint32_t>(p1.size()));
                uint32_t cur = 17u;
                for (int s = 0; s < 4; ++s) {
                    const auto lg = g1.forward(&cur, 1u);
                    cur = static_cast<uint32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    ref1_toks.push_back(cur);
                }
            }

            maya::e2e::gpu_model gm_bg(mod, inst.get(), *src, binder, files->files.n_layer, geom, *fast_ops, 0, false);
            gm_bg.select_slot(0u);
            (void) gm_bg.forward(p0.data(), static_cast<uint32_t>(p0.size()));  // slot 0: pos=260, cap=512, pool=256
            gm_bg.select_slot(1u);
            (void) gm_bg.forward(p1.data(), static_cast<uint32_t>(p1.size()));  // slot 1: pos=254, cap=256, pool=128

            uint32_t c0 = 11u, c1 = 17u;
            // Step 0 (slot 1 need_seq=255, need_p=128): capture batch graph at max_kv_cap=512, max_pool_cap=256!
            const auto r0 = gm_bg.decode_batch({{0u, c0, true, false, true}, {1u, c1, true, false, true}});
            require(r0.graph_captured, "P0-8: batch decode step 0 must capture batch graph");
            const uint64_t gen0 = r0.graph_generation;
            require(r0.argmax[0] == ref0_toks[0] && r0.argmax[1] == ref1_toks[0], "P0-8: step 0 parity");
            c0 = r0.argmax[0];
            c1 = r0.argmax[1];

            // Step 1 (slot 1 need_seq=256, need_p=129 -> pool grows 128->256 while max_pool_cap stays 256!):
            // MUST invalidate captured graph & bump batch_graph_generation_ BEFORE retiring old pool handle!
            const auto r1 = gm_bg.decode_batch({{0u, c0, true, false, true}, {1u, c1, true, false, true}});
            require(r1.graph_generation > gen0 && !r1.graph_replayed && r1.graph_captured,
                    "P0-8/P1-8: smaller-slot pool growth (128->256) must invalidate batch graph & re-capture");
            require(r1.argmax[0] == ref0_toks[1] && r1.argmax[1] == ref1_toks[1], "P0-8: step 1 parity");
            c0 = r1.argmax[0];
            c1 = r1.argmax[1];

            // Step 2 (slot 1 need_seq=257 -> kv grows 256->512 while max_kv_cap stays 512!):
            // MUST invalidate captured graph & bump batch_graph_generation_ BEFORE retiring old 256-row handle!
            const auto r2 = gm_bg.decode_batch({{0u, c0, true, false, true}, {1u, c1, true, false, true}});
            require(r2.graph_generation > r1.graph_generation && !r2.graph_replayed && r2.graph_captured,
                    "P0-8/P1-8: smaller-slot KV growth (256->512) must invalidate batch graph & re-capture (gen1=" +
                        std::to_string(r1.graph_generation) + ", gen2=" + std::to_string(r2.graph_generation) + ")");
            require(r2.argmax[0] == ref0_toks[2] && r2.argmax[1] == ref1_toks[2], "P0-8: step 2 parity");
            c0 = r2.argmax[0];
            c1 = r2.argmax[1];

            // Step 3 (slot 1 need_seq=258, need_p=130): replay the freshly re-captured batch graph cleanly!
            const auto r3 = gm_bg.decode_batch({{0u, c0, true, false, true}, {1u, c1, true, false, true}});
            require(r3.graph_replayed && r3.graph_generation == r2.graph_generation,
                    "P0-8/P1-8: post-growth batch decode step 3 must replay new batch graph cleanly");
            require(r3.argmax[0] == ref0_toks[3] && r3.argmax[1] == ref1_toks[3], "P0-8: step 3 parity");
            std::cout << "    [N5 P0-8 BATCH] gen0=" << gen0 << " -> pool_grow_gen=" << r1.graph_generation
                      << " -> kv_grow_gen=" << r2.graph_generation << " replayed=1 parity=4/4\n";
        }

        // Copy-failure rollback during grow_preserve_f32 (d_glm53_ig_cache growth 256 -> 512): 0 leaks!
        {
            TestFaultOps fops_cp(*ops);
            {
                maya::e2e::gpu_model gm_cp(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_cp, 0, true);
                const uint32_t tok0 = 3u;
                (void) gm_cp.forward(&tok0, 1u);
                // Copy 0 = glm53_kv_store preserve, copy 1 = glm53_ik_store preserve, copy 2 = grow_preserve_f32(d_glm53_ig_cache)!
                fops_cp.fail_copy_countdown = 2;
                bool copy_threw = false;
                try {
                    std::vector<uint32_t> seq260(260u, 5u);
                    (void) gm_cp.forward(seq260.data(), static_cast<uint32_t>(seq260.size()));
                } catch (const std::exception &e) {
                    if (std::string(e.what()).find("injected copy failure") != std::string::npos) {
                        copy_threw = true;
                    }
                }
                fops_cp.fail_copy_countdown = -1;
                require(copy_threw, "injected copy failure in grow_preserve_f32 must propagate cleanly");
            }
            require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                    "RAII rollback on copy failure must leak 0 allocations");
        }
        // P0-3 + Finding 39: Old-handle retirement throw during grow_kv_group must ALREADY have published
        // new layer capacity metadata (glm53_kv_cap / cache_cap / glm53_pool_cap) in the noexcept commit step!
        // (a) Under unknown release status: publishes new capacity, quarantines slot, keeps +1 unresolved record.
        {
            TestFaultOps fops_md(*ops);
            {
                maya::e2e::gpu_model gm_md(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_md, 0, true);
                const uint32_t tok0 = 3u;
                (void) gm_md.forward(&tok0, 1u);
                const uint64_t kv_before = gm_md.stats().kv_vram_bytes;
                fops_md.fail_post_free_release = true;
                bool ret_threw = false;
                try {
                    std::vector<uint32_t> seq260(260u, 5u);
                    (void) gm_md.forward(seq260.data(), static_cast<uint32_t>(seq260.size()));
                } catch (const std::exception &) {
                    ret_threw = true;
                }
                fops_md.fail_post_free_release = false;
                require(ret_threw, "P0-3: injected old-handle release throw in grow_kv_group propagates");
                require(gm_md.stats().kv_vram_bytes > kv_before,
                        "P0-3: new 512-row KV capacity already published before old-handle retirement threw");
                require(gm_md.stats().unresolved_release_allocs == 1u,
                        "Finding 39: unknown old-handle release is tracked as 1 unresolved record");
                ++expected_unknown_allocs;
            }
            require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                    "P0-3 unknown teardown must leak 0 allocations beyond tracked unknown record");
        }
        // (b) Under proven freed_with_error: publishes new capacity, settles exact alloc count,
        //     reset() clears quarantine, and subsequent forward succeeds cleanly!
        {
            TestFaultOps fops_md2(*ops);
            fops_md2.report_post_free_as_freed_with_error = true;
            {
                maya::e2e::gpu_model gm_md2(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_md2, 0, true);
                const uint32_t tok0 = 3u;
                (void) gm_md2.forward(&tok0, 1u);
                const uint64_t kv_before = gm_md2.stats().kv_vram_bytes;
                fops_md2.fail_post_free_release = true;
                bool ret_threw = false;
                try {
                    std::vector<uint32_t> seq260(260u, 5u);
                    (void) gm_md2.forward(seq260.data(), static_cast<uint32_t>(seq260.size()));
                } catch (const std::exception &) {
                    ret_threw = true;
                }
                fops_md2.fail_post_free_release = false;
                require(ret_threw, "P0-3: freed_with_error old-handle throw in grow_kv_group propagates");
                require(gm_md2.stats().kv_vram_bytes > kv_before,
                        "P0-3: new 512-row KV capacity already published on freed_with_error");
                require(gm_md2.stats().unresolved_release_allocs == 0u,
                        "Finding 39: freed_with_error settles immediately with 0 unresolved records");
                gm_md2.reset();
                const uint32_t tok1 = 7u;
                const auto l_post = gm_md2.forward(&tok1, 1u);
                require(!l_post.empty(),
                        "P0-3: forward after freed_with_error + reset succeeds with atomically published capacities");
            }
            require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                    "P0-3 freed_with_error teardown must leak 0 allocations");
        }
        std::cout << "  PASS  h9/n5_glm53_mtp_independent_pool_and_copy_rollback\n";
    }

    // ---- Item 7 on live 2x GPU: GLM-5.3 TP=2 with n_ff=2048 (local width = 1024 vs old buggy 768) ----
    if (n_devs >= 2) {
        const std::string glm_path = tmp.file("synth_glm53_tp2_2048.gguf");
        write_synth_glm53_tp2_2048_gguf(glm_path);

        auto src = maya::loader::gguf_source::open(glm_path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod   = glm_fixture_reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "glm53 binder failed: " + binder.error());

        const std::vector<uint32_t> prompt4 = {1u, 5u, 11u, 23u};
        // Single-GPU repeatable reference.
        std::vector<float> ref_pf_logits;
        std::vector<uint32_t> ref_decode_toks;
        {
            maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
            require(gm_ref.glm53_tp_can_shard(2u), "glm53 n_ff=2048 must support TP=2 sharding");
            ref_pf_logits = gm_ref.forward(prompt4.data(), static_cast<uint32_t>(prompt4.size()));
            uint32_t cur = static_cast<uint32_t>(
                std::max_element(ref_pf_logits.begin(), ref_pf_logits.end()) - ref_pf_logits.begin());
            ref_decode_toks.push_back(cur);
            for (int s = 0; s < 3; ++s) {
                cur = gm_ref.forward_argmax(cur);
                ref_decode_toks.push_back(cur);
            }
        }

        // Live TP=2 across GPU 0 and GPU 1 (n_ff=2048 -> real local expert scratch width = 1024, NOT 768!).
        {
            std::vector<std::unique_ptr<maya::e2e::gpu_model>> ranks;
            std::vector<maya::e2e::gpu_model *> ptrs;
            for (int r = 0; r < 2; ++r) {
                auto gm = std::make_unique<maya::e2e::gpu_model>(
                    mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, r, true);
                maya::e2e::gpu_model::tp_rank_config tc{};
                tc.tp_degree   = 2u;
                tc.tp_rank     = static_cast<uint32_t>(r);
                tc.tp_devices  = {0, 1};
                tc.head_tp     = false;
                gm->configure_tp(tc);
                gm->set_stage_roles(0u, files->files.n_layer, true, true, r == 0);
                ptrs.push_back(gm.get());
                ranks.push_back(std::move(gm));
            }
            const std::vector<int> tp_devs = {0, 1};
            // P0-1: Route native TP communicator through rank 0's ledger proxy with repeatable=false
            // so MultiGpuAllReduce ACTUALLY calls tp_comm_create / tp_comm_destroy and charges BOTH ranks!
            const uint64_t comm_pre0 = ranks[0]->stats().ledger_allocated_bytes;
            const uint64_t comm_pre1 = ranks[1]->stats().ledger_allocated_bytes;
            {
                maya::exec::MultiGpuAllReduce comm(ranks[0]->ledger_dev_ops(), tp_devs, 0, /*repeatable=*/false, 4096u);
                const uint64_t comm_mid0 = ranks[0]->stats().ledger_allocated_bytes;
                const uint64_t comm_mid1 = ranks[1]->stats().ledger_allocated_bytes;
                require(comm_mid0 > comm_pre0 && comm_mid1 > comm_pre1,
                        "P0-1: repeatable=false TP communicator via ledger proxy must charge real bytes on BOTH ranks");
                std::vector<float> tp_pf_logits;
                maya::e2e::run_glm53_tp_step(*ops, ptrs, tp_devs, comm, prompt4.data(),
                                             static_cast<uint32_t>(prompt4.size()), false, false, true, nullptr,
                                             &tp_pf_logits, nullptr, false);
                const uint32_t tp_best = static_cast<uint32_t>(
                    std::max_element(tp_pf_logits.begin(), tp_pf_logits.end()) - tp_pf_logits.begin());

                // Verify real local width = 1024 (> buggy 768 AND strictly < unsharded 2048, P1-8) for T=4, K=2!
                const uint64_t need_1024_bytes = 4ull * 2ull * 1024ull * sizeof(float);
                const uint64_t buggy_768_bytes = 4ull * 2ull * 768ull * sizeof(float);
                const uint64_t full_2048_bytes = 4ull * 2ull * 2048ull * sizeof(float);
                for (int r = 0; r < 2; ++r) {
                    const auto st = ranks[static_cast<size_t>(r)]->stats();
                    require(st.glm53_tp_expert_scratch_bytes >= need_1024_bytes &&
                                st.glm53_tp_expert_scratch_bytes <= need_1024_bytes + 256ull &&
                                st.glm53_tp_expert_scratch_bytes > buggy_768_bytes &&
                                st.glm53_tp_expert_scratch_bytes < full_2048_bytes,
                            "GLM TP=2 d_glm53_he_ must be tightly sized for local width 1024 (not 768 or 2048)");
                }
                const double cos = cosine_sim_vec(tp_pf_logits, ref_pf_logits);
                require(cos >= 0.9999, "GLM TP=2 n_ff=2048 prefill parity cos=" + std::to_string(cos));
                require(tp_best == ref_decode_toks[0], "GLM TP=2 n_ff=2048 prefill argmax mismatch");

                uint32_t cur = tp_best;
                for (int s = 0; s < 3; ++s) {
                    uint32_t next_tok = 0;
                    maya::e2e::run_glm53_tp_step(*ops, ptrs, tp_devs, comm, &cur, 1u, false, true, false, &next_tok,
                                                 nullptr, nullptr, false);
                    require(next_tok == ref_decode_toks[static_cast<size_t>(s + 1)],
                            "GLM TP=2 n_ff=2048 decode step parity mismatch");
                    cur = next_tok;
                }
                std::cout << "    [N5 GLM TP=2] n_ff=2048 local_w=1024 d_glm53_he="
                          << ranks[0]->stats().glm53_tp_expert_scratch_bytes << "B(vs_buggy_768=" << buggy_768_bytes
                          << "B,vs_full_2048=" << full_2048_bytes << "B) tp_comm_charge="
                          << (comm_mid0 - comm_pre0) << "B cos=" << cos << " decode_parity=4/4\n";
            }
            // Verify communicator destruction retired its charge cleanly on BOTH ranks!
            const uint64_t comm_post0 = ranks[0]->stats().ledger_allocated_bytes;
            const uint64_t comm_post1 = ranks[1]->stats().ledger_allocated_bytes;
            {
                const uint64_t before_only0 = comm_post0;
                const uint64_t before_only1 = comm_post1;
                {
                    maya::exec::MultiGpuAllReduce comm2(ranks[0]->ledger_dev_ops(), tp_devs, 0, /*repeatable=*/false, 4096u);
                    require(ranks[0]->stats().ledger_allocated_bytes > before_only0 &&
                                ranks[1]->stats().ledger_allocated_bytes > before_only1,
                            "P0-1: standalone repeatable=false TP comm create must charge both ranks");
                }
                require(ranks[0]->stats().ledger_allocated_bytes == before_only0 &&
                            ranks[1]->stats().ledger_allocated_bytes == before_only1,
                        "P0-1: standalone repeatable=false TP comm create+destroy must retire exact bytes once on both ranks");
            }
            // P0-7: Verify LedgerDevOpsProxy::device_ptr checks extra_owners_ for uncertain handles on dev 1!
            {
                TestFaultOps fops_ex(*ops);
                maya::e2e::gpu_model gm_ex0(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ex, 0, true);
                auto &px = gm_ex0.ledger_dev_ops();
                void *hm1 = px.alloc(1, 4096u, q4_mem::host_mapped);
                fops_ex.fail_post_free_release = true;
                bool rel1_threw = false;
                try {
                    px.release(1, hm1, q4_mem::host_mapped);
                } catch (const std::exception &) {
                    rel1_threw = true;
                }
                require(rel1_threw, "P0-7: dev 1 post-free release throws");
                bool dp1_blocked = false;
                try {
                    (void) px.device_ptr(hm1);
                } catch (const q4::error &) {
                    dp1_blocked = true;
                }
                require(dp1_blocked, "P0-7: LedgerDevOpsProxy::device_ptr must check extra_owners_ for uncertain handles");
            }
        }
        require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                "glm53 TP=2 teardown must leak 0 allocs");

        // P0-1: Production ModuleBackend TP=2 comm wiring through shared_ledger_ops_ (charging, budget enforcement,
        // live TP append parity, and exact 0B retirement of BOTH tp_comm_ and shared_ops_ fast_scratch on teardown)!
        {
            maya::e2e::gpu_model gm_obs0(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
            maya::e2e::gpu_model gm_obs1(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 1, true);
            const uint64_t obs0_base = gm_obs0.stats().ledger_allocated_bytes;
            const uint64_t obs1_base = gm_obs1.stats().ledger_allocated_bytes;
            const uint64_t exp_fast0 = (ops->info(0).mem_total >= (8ull << 30)) ? (64ull << 20) : (16ull << 20);
            const uint64_t exp_fast1 = (ops->info(1).mem_total >= (8ull << 30)) ? (64ull << 20) : (16ull << 20);

            maya::exec::module_backend_options mb_opt{};
            mb_opt.model_path     = glm_path;
            mb_opt.backend_name   = "cuda";
            mb_opt.gpu_ops        = pack->ops;
            mb_opt.devices        = {0, 1};
            mb_opt.multi_gpu_mode = "tp";
            mb_opt.repeatable     = false;
            mb_opt.test_registry  = &glm_fixture_reg;
            maya::exec::loaded_module_info mb_info{};

            // (1) Normal production ModuleBackend TP=2: charges fast_scratch + tp_comm_ on BOTH ranks,
            //     executes live TP append cleanly, and retires EXACT bytes on BOTH ranks upon destruction!
            {
                auto mb = maya::exec::make_module_backend(mb_opt, &mb_info);
                require(mb != nullptr && mb_info.tp_live_allreduce && mb_info.execution_mode == "glm53-tp" &&
                            mb_info.tp_degree == 2u,
                        "P0-1: production ModuleBackend must activate live glm53-tp on 2 GPUs");
                const uint64_t d0_init = gm_obs0.stats().ledger_allocated_bytes - obs0_base;
                const uint64_t d1_init = gm_obs1.stats().ledger_allocated_bytes - obs1_base;
                require(d0_init > exp_fast0 && d1_init > exp_fast1,
                        "P0-1: production ModuleBackend TP=2 must charge tp_comm_ ON TOP of fast_scratch on BOTH ranks (d0=" +
                            std::to_string(d0_init) + ", d1=" + std::to_string(d1_init) + ")");
                const int32_t seq = mb->seq_new();
                const int32_t p4[4] = {1, 5, 11, 23};
                q4::seq_input sin{};
                sin.n      = 4;
                sin.tokens = p4;
                std::vector<float> mb_logits;
                q4::append_options aopt{};
                aopt.logits     = q4::logits_mode::last;
                aopt.logits_out = &mb_logits;
                (void) mb->append(seq, sin, aopt);
                require(mb_logits.size() == ref_pf_logits.size() &&
                            cosine_sim_vec(mb_logits, ref_pf_logits) >= 0.9999,
                        "P0-1: production ModuleBackend TP=2 live prefill parity");
                std::cout << "    [N5 P0-1 MODULE_BACKEND TP=2] init_delta0=" << d0_init
                          << "B init_delta1=" << d1_init << "B comm_est0=" << (d0_init - exp_fast0) << "B\n";
            }
            require(gm_obs0.stats().ledger_allocated_bytes == obs0_base &&
                        gm_obs1.stats().ledger_allocated_bytes == obs1_base,
                    "P0-1: production ModuleBackend TP=2 teardown must retire exact tp_comm_ and fast_scratch on BOTH ranks (r0=" +
                        std::to_string(gm_obs0.stats().ledger_allocated_bytes) + "/" + std::to_string(obs0_base) +
                        ", r1=" + std::to_string(gm_obs1.stats().ledger_allocated_bytes) + "/" + std::to_string(obs1_base) + ")");

            // (2) Tight explicit R3 budget on GPU 1 refuses tp_comm_create in production ModuleBackend & unwinds cleanly!
            gm_obs1.set_device_memory_budget(obs1_base + 1024u);
            bool mb_budget_rejected = false;
            try {
                auto mb_deny = maya::exec::make_module_backend(mb_opt, &mb_info);
                (void) mb_deny;
            } catch (const std::exception &) {
                mb_budget_rejected = true;
            }
            gm_obs1.clear_device_memory_budget();
            require(mb_budget_rejected,
                    "P0-1: tight explicit R3 budget on rank 1 must reject production ModuleBackend tp_comm_create");
            require(gm_obs0.stats().ledger_allocated_bytes == obs0_base &&
                        gm_obs1.stats().ledger_allocated_bytes == obs1_base,
                    "P0-1: failed production ModuleBackend TP=2 construction must unwind cleanly to exact baseline on BOTH ranks");
        }
        require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                "ModuleBackend TP=2 teardown must leak 0 allocs");
        std::cout << "  PASS  h9/n5_live_gpu_glm53_tp2_nff2048_local_scratch\n";

        // ---- P0-5 & P1-8: GLM-5.3 TP=2 with mixed gate/up native types (T_F16 gate + T_F32 up) ----
        {
            const std::string glm_mix_path = tmp.file("synth_glm53_tp2_2048_mixed.gguf");
            write_synth_glm53_tp2_2048_gguf(glm_mix_path, /*mixed_gate_up_types=*/true, /*with_mtp=*/false);
            auto msrc = maya::loader::gguf_source::open(glm_mix_path);
            maya_file_view mview{};
            mview.struct_size  = sizeof mview;
            mview.format       = "gguf";
            mview.architecture = msrc->architecture().c_str();
            auto mmod   = glm_fixture_reg.select(mview);
            auto mfiles = maya::loader::make_model_files(*msrc);
            auto minst  = maya::loader::create(mmod, nullptr, &mfiles->files);
            auto mgeom  = maya::loader::read_geometry(*msrc);
            maya::loader::role_binder mbinder(*msrc, mfiles->files.n_layer);
            require(mbinder.bind(mmod, minst.get(), mgeom) == 0, "glm53 mixed binder failed: " + mbinder.error());

            std::vector<float> mref_logits;
            std::vector<uint32_t> mref_toks;
            {
                maya::e2e::gpu_model gm_ref(mmod, minst.get(), *msrc, mbinder, mfiles->files.n_layer, mgeom, *ops, 0, true);
                mref_logits = gm_ref.forward(prompt4.data(), static_cast<uint32_t>(prompt4.size()));
                uint32_t cur = static_cast<uint32_t>(
                    std::max_element(mref_logits.begin(), mref_logits.end()) - mref_logits.begin());
                mref_toks.push_back(cur);
                for (int s = 0; s < 3; ++s) {
                    cur = gm_ref.forward_argmax(cur);
                    mref_toks.push_back(cur);
                }
            }
            {
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> mranks;
                std::vector<maya::e2e::gpu_model *> mptrs;
                for (int r = 0; r < 2; ++r) {
                    auto gm = std::make_unique<maya::e2e::gpu_model>(
                        mmod, minst.get(), *msrc, mbinder, mfiles->files.n_layer, mgeom, *ops, r, true);
                    maya::e2e::gpu_model::tp_rank_config tc{};
                    tc.tp_degree  = 2u;
                    tc.tp_rank    = static_cast<uint32_t>(r);
                    tc.tp_devices = {0, 1};
                    tc.head_tp    = false;
                    gm->configure_tp(tc);
                    gm->set_stage_roles(0u, mfiles->files.n_layer, true, true, r == 0);
                    mptrs.push_back(gm.get());
                    mranks.push_back(std::move(gm));
                }
                const std::vector<int> tp_devs = {0, 1};
                maya::exec::MultiGpuAllReduce comm(*ops, tp_devs, 0, true, 4096u);
                std::vector<float> tp_logits;
                maya::e2e::run_glm53_tp_step(*ops, mptrs, tp_devs, comm, prompt4.data(),
                                             static_cast<uint32_t>(prompt4.size()), false, false, true, nullptr,
                                             &tp_logits, nullptr, false);
                const uint32_t tp_best = static_cast<uint32_t>(
                    std::max_element(tp_logits.begin(), tp_logits.end()) - tp_logits.begin());
                // P1-8: Measure BOTH glm53_tp_eg_scratch_bytes and glm53_tp_eu_scratch_bytes + head roles!
                const uint64_t need_1024_bytes = 4ull * 2ull * 1024ull * sizeof(float);
                const uint64_t full_2048_bytes = 4ull * 2ull * 2048ull * sizeof(float);
                for (int r = 0; r < 2; ++r) {
                    const auto st = mranks[static_cast<size_t>(r)]->stats();
                    require(st.glm53_tp_eg_scratch_bytes >= need_1024_bytes &&
                                st.glm53_tp_eg_scratch_bytes <= need_1024_bytes + 256ull &&
                                st.glm53_tp_eg_scratch_bytes < full_2048_bytes,
                            "GLM TP=2 mixed: d_glm53_eg_ must be sized to local width 1024");
                    require(st.glm53_tp_eu_scratch_bytes >= need_1024_bytes &&
                                st.glm53_tp_eu_scratch_bytes <= need_1024_bytes + 256ull &&
                                st.glm53_tp_eu_scratch_bytes < full_2048_bytes,
                            "GLM TP=2 mixed: d_glm53_eu_ must be sized to local width 1024");
                }
                const double cos = cosine_sim_vec(tp_logits, mref_logits);
                require(cos >= 0.99999, "GLM TP=2 mixed gate/up types prefill parity cos=" + std::to_string(cos));
                require(tp_best == mref_toks[0], "GLM TP=2 mixed gate/up types prefill argmax mismatch");
                uint32_t cur = tp_best;
                for (int s = 0; s < 3; ++s) {
                    uint32_t next_tok = 0;
                    maya::e2e::run_glm53_tp_step(*ops, mptrs, tp_devs, comm, &cur, 1u, false, true, false, &next_tok,
                                                 nullptr, nullptr, false);
                    require(next_tok == mref_toks[static_cast<size_t>(s + 1)],
                            "GLM TP=2 mixed gate/up types decode parity mismatch");
                    cur = next_tok;
                }
                std::cout << "    [N5 GLM TP=2 MIXED] gate=F16 up=F32 eg="
                          << mranks[0]->stats().glm53_tp_eg_scratch_bytes << "B eu="
                          << mranks[0]->stats().glm53_tp_eu_scratch_bytes << "B cos=" << cos
                          << " decode_parity=4/4\n";
            }
            // P1-8: Non-repeatable GLM-5.3 TP=2 graph capture & replay verification!
            {
                q4::gpu_backend_options fast_opt{};
                fast_opt.repeatable = false;
                auto fast_ops = q4::open_backend(pack->ops, fast_opt);
                std::vector<std::unique_ptr<maya::e2e::gpu_model>> granks;
                std::vector<maya::e2e::gpu_model *> gptrs;
                for (int r = 0; r < 2; ++r) {
                    auto gm = std::make_unique<maya::e2e::gpu_model>(
                        mmod, minst.get(), *msrc, mbinder, mfiles->files.n_layer, mgeom, *fast_ops, r, false);
                    maya::e2e::gpu_model::tp_rank_config tc{};
                    tc.tp_degree  = 2u;
                    tc.tp_rank    = static_cast<uint32_t>(r);
                    tc.tp_devices = {0, 1};
                    tc.head_tp    = false;
                    gm->configure_tp(tc);
                    gm->set_stage_roles(0u, mfiles->files.n_layer, true, true, r == 0);
                    gptrs.push_back(gm.get());
                    granks.push_back(std::move(gm));
                }
                const std::vector<int> tp_devs = {0, 1};
                maya::exec::MultiGpuAllReduce comm(granks[0]->ledger_dev_ops(), tp_devs, 0, false, 4096u);
                std::vector<float> tp_logits;
                maya::e2e::run_glm53_tp_step(*fast_ops, gptrs, tp_devs, comm, prompt4.data(),
                                             static_cast<uint32_t>(prompt4.size()), false, false, true, nullptr,
                                             &tp_logits, nullptr, false);
                uint32_t cur = static_cast<uint32_t>(
                    std::max_element(tp_logits.begin(), tp_logits.end()) - tp_logits.begin());
                require(cur == mref_toks[0], "GLM TP=2 graph mode prefill argmax mismatch");
                for (int s = 0; s < 4; ++s) {
                    uint32_t next_tok = 0;
                    maya::e2e::run_glm53_tp_step(*fast_ops, gptrs, tp_devs, comm, &cur, 1u, false, true, false, &next_tok,
                                                 nullptr, nullptr, false);
                    if (s < 3) {
                        require(next_tok == mref_toks[static_cast<size_t>(s + 1)],
                                "GLM TP=2 graph mode decode parity mismatch at step " + std::to_string(s));
                    }
                    cur = next_tok;
                }
                const auto gst0 = granks[0]->stats();
                require(gst0.graph_captures > 0u && gst0.graph_replays > 0u,
                        "GLM TP=2 non-repeatable decode must exercise graph capture and replay");
                std::cout << "    [N5 GLM TP=2 GRAPH] captures=" << gst0.graph_captures
                          << " replays=" << gst0.graph_replays << " decode_parity=4/4\n";
            }
            require(maya::e2e::gpu_model::global_live_allocs() == glob_live_base + expected_unknown_allocs,
                    "glm53 TP=2 mixed teardown must leak 0 allocs");
            std::cout << "  PASS  h9/n5_live_gpu_glm53_tp2_mixed_gate_up_types\n";
        }
    } else {
        std::cout << "  SKIP  h9/n5_live_gpu_glm53_tp2_nff2048_local_scratch (<2 GPUs visible)\n";
    }
}

void test_glm53_dflash2_tp3_no_double_count() {
    using namespace maya::exec;
    std::vector<DeviceBudget> devs(3);
    for (int i = 0; i < 3; ++i) {
        devs[static_cast<size_t>(i)].device_index = i;
        devs[static_cast<size_t>(i)].usable_vram  = (UINT64_C(29) << 30) + (UINT64_C(800) << 20);  // ~29.8 GiB (32 GiB card)
        devs[static_cast<size_t>(i)].speed_score  = 1.0;
        devs[static_cast<size_t>(i)].bw_gbps      = 900.0;
        devs[static_cast<size_t>(i)].integrated   = false;
        devs[static_cast<size_t>(i)].vram_known   = true;
    }

    const uint64_t emb_b         = UINT64_C(496) << 20;
    const uint64_t head_b        = UINT64_C(496) << 20;
    const uint64_t repl_b        = UINT64_C(197) << 20;  // strictly smaller than dflash2_extra
    const uint64_t dflash2_extra = UINT64_C(720) << 20;  // ~656 MiB weights + 64 MiB pad
    const uint32_t n_layer       = 45u;
    // Matches live GLM-5.3-Flash trunk: 45 * 1,972 MiB ~= 86.7 GiB sharded total across TP=3 (17/13/12).
    const uint64_t exp_per_layer = UINT64_C(1972) << 20;

    TopologyInput in{};
    in.module_id              = "glm53";
    in.architecture           = "glm5-next";
    in.n_head                 = 32u;
    in.n_kv_head              = 32u;
    in.n_expert               = 288u;
    in.n_vocab                = 151552u;
    in.n_ff                   = 2048u;
    in.has_shared_experts     = true;
    in.allow_head_tp          = false;
    in.expert_bytes_per_layer = exp_per_layer;
    in.layer_in.n_layer       = n_layer;
    in.layer_in.layer_bytes.assign(n_layer, exp_per_layer);
    in.layer_in.embed_bytes   = emb_b;
    in.layer_in.head_bytes    = head_b + dflash2_extra;

    // Consistent accounting: dense_bytes_total includes dflash2_extra alongside head_bytes so
    // trunk_dense = dense_bytes_total - (embed + head) == repl_b (zero double-count).
    in.dense_bytes_total = emb_b + head_b + repl_b + dflash2_extra;
    const MultiGpuPlan ok_plan = plan_multi_gpu_topology(devs, in);
    require(ok_plan.topology == MultiGpuTopology::TensorParallel && ok_plan.tp_worker_ranks.size() == 3u,
            "glm53 + DFlash2 on 3x32 GiB must stay on TensorParallel (TP=3) without double-counting embed+head");

    // Inconsistent legacy accounting (dense_bytes_total omits dflash2_extra while repl_b < dflash2_extra)
    // triggers the double-count fallback and would fail to fit TP=3 at the same tight 32 GiB budget.
    TopologyInput legacy_in = in;
    legacy_in.dense_bytes_total = emb_b + head_b + repl_b;
    const MultiGpuPlan bad_plan = plan_multi_gpu_topology(devs, legacy_in);
    require(bad_plan.topology != MultiGpuTopology::TensorParallel,
            "sanity: omitting dflash2_extra from dense_bytes_total reproduces the double-count TP=3 overflow");

    std::cout << "  PASS  h9/glm53_dflash2_tp3_no_double_count\n";
}

void test_nemochonk_tp2_tp4_and_gdp_head_split() {
    using namespace maya::exec;

    // 1. Block-aligned GDP head split for Q6_K (block=256), VD=64, NH=24 -> h_align=4 heads:
    //    TP=2 -> [12, 12], TP=3 -> [8, 8, 8], TP=4 -> [8, 8, 4, 4] (every rank 256-col aligned!).
    {
        constexpr uint32_t NH  = 24u;
        constexpr uint32_t VD  = 64u;
        constexpr uint32_t BLK = 256u;

        require(maya::policy::nc_gdp_head_align(NH, VD, BLK, 4u) == 4u,
                "GDP Q6_K head align at TP=4 must be 4 heads (256 cols)");
        const uint32_t exp_tp4[4] = {8u, 8u, 4u, 4u};
        uint32_t acc = 0u;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const auto [h0, hl] = maya::policy::nc_gdp_head_range(NH, VD, BLK, r, 4u);
            require(h0 == acc && hl == exp_tp4[r],
                    "GDP Q6_K TP=4 rank " + std::to_string(r) + " expected [8,8,4,4] head split");
            require(((h0 * VD) % BLK) == 0u && ((hl * VD) % BLK) == 0u,
                    "GDP Q6_K TP=4 rank " + std::to_string(r) + " columns must be 256-aligned");
            acc += hl;
        }
        require(acc == NH, "GDP Q6_K TP=4 head split must cover all 24 heads");

        uint32_t acc2 = 0u;
        for (uint32_t r = 0u; r < 2u; ++r) {
            const auto [h0, hl] = maya::policy::nc_gdp_head_range(NH, VD, BLK, r, 2u);
            require(h0 == acc2 && hl == 12u, "GDP Q6_K TP=2 must split 24 heads as [12, 12]");
            require(((h0 * VD) % BLK) == 0u && ((hl * VD) % BLK) == 0u,
                    "GDP Q6_K TP=2 columns must be 256-aligned");
            acc2 += hl;
        }
        require(acc2 == NH, "GDP Q6_K TP=2 must cover all 24 heads");

        // Fallback when groups (24 / 4 = 6) < tp_deg (8): falls back to 1-head alignment so
        // nc_tp_can_shard cleanly vetoes unaligned 192-column slices.
        require(maya::policy::nc_gdp_head_align(NH, VD, BLK, 8u) == 1u,
                "GDP Q6_K TP=8 cannot feed 8 ranks with 6 groups -> align fallback 1");
        const auto [h0_8, hl_8] = maya::policy::nc_gdp_head_range(NH, VD, BLK, 0u, 8u);
        require(h0_8 == 0u && hl_8 == 3u && ((hl_8 * VD) % BLK) != 0u,
                "GDP Q6_K TP=8 fallback yields unaligned 3-head (192-col) slice for veto");
    }

    // 2. NemoChonk-Nano Maya-XS topology planning on 2x 16 GiB (TP=2) and 4x 16 GiB (TP=4).
    auto make_16g_rig = [](size_t n_gpus) {
        std::vector<DeviceBudget> devs(n_gpus);
        for (size_t i = 0; i < n_gpus; ++i) {
            devs[i].device_index = static_cast<int>(i);
            devs[i].usable_vram  = (UINT64_C(13) << 30) + (UINT64_C(800) << 20);  // 13.8 GiB usable on 16 GiB card
            devs[i].speed_score  = 1.0;
            devs[i].bw_gbps      = 448.0;
            devs[i].integrated   = false;
            devs[i].vram_known   = true;
        }
        return devs;
    };

    // Exact NemoChonk Maya-XS sharded vs replicated geometry (mirroring gpu_model::nc_tp_byte_split):
    //   sharded total ~22.8 GiB (20.9 GiB routed experts + 1.9 GiB sharded GDP/DSA/dense-FFN/shexp)
    //   replicated trunk ~0.47 GiB (norms, routers, latent proj, DSA wk/wv, indexer + uneven GDP surplus)
    //   embed ~0.64 GiB (host-mapped shared across TP ranks -> 0 GiB VRAM/rank), head ~0.64 GiB (sharded 1/W)
    const uint32_t n_layer       = 26u;
    const uint64_t emb_b         = UINT64_C(655) << 20;
    const uint64_t head_b        = UINT64_C(655) << 20;
    const uint64_t repl_b        = UINT64_C(480) << 20;
    const uint64_t sharded_tot   = (UINT64_C(22) << 30) + (UINT64_C(850) << 20);
    const uint64_t exp_per_layer = (sharded_tot + n_layer - 1u) / n_layer;

    TopologyInput in{};
    in.module_id              = "nemochonk";
    in.architecture           = "nemochonk";
    in.n_head                 = 4u;
    in.n_kv_head              = 1u;
    in.n_expert               = 512u;
    in.n_vocab                = 131072u;
    in.n_ff                   = 4096u;
    in.has_shared_experts     = true;
    in.allow_head_tp          = true;
    in.expert_bytes_per_layer = exp_per_layer;
    in.layer_in.n_layer       = n_layer;
    in.layer_in.layer_bytes.assign(n_layer, exp_per_layer + repl_b / n_layer);
    in.layer_in.embed_bytes   = emb_b;
    in.layer_in.head_bytes    = head_b;
    in.dense_bytes_total      = emb_b + head_b + repl_b;

    const MultiGpuPlan p2 = plan_multi_gpu_topology(make_16g_rig(2u), in);
    require(p2.topology == MultiGpuTopology::TensorParallel && p2.tp_worker_ranks.size() == 2u,
            "nemochonk Maya-XS on 2x16 GiB (13.8 GiB usable) must select TensorParallel TP=2");
    require(p2.head_tp_enabled, "nemochonk 2x16 GiB homogeneous TP=2 must enable head_tp");

    const MultiGpuPlan p4 = plan_multi_gpu_topology(make_16g_rig(4u), in);
    require(p4.topology == MultiGpuTopology::TensorParallel && p4.tp_worker_ranks.size() == 4u,
            "nemochonk Maya-XS on 4x16 GiB (13.8 GiB usable) must select TensorParallel TP=4");
    require(p4.head_tp_enabled, "nemochonk 4x16 GiB homogeneous TP=4 must enable head_tp");

    std::cout << "  PASS  h9/nemochonk_tp2_tp4_and_gdp_head_split\n";
}

void test_noncontiguous_gpu_split_reconciliation() {
    using namespace maya::exec;

    auto make_planned = [](const std::vector<int> &dev_indices, const std::vector<int> &layers) {
        EffectiveExecutionPlan p{};
        p.backend       = "hip";
        p.gpu_count     = static_cast<int32_t>(dev_indices.size());
        p.n_ctx         = 8192;
        p.batch_seq_max = 1;
        p.kv_k_type     = "f16";
        p.kv_v_type     = "f16";
        p.layer_counts  = layers;
        for (int idx : dev_indices) {
            CalibrationDeviceIdentity d{};
            d.index   = idx;
            d.backend = "hip";
            p.devices.push_back(d);
        }
        return p;
    };

    auto check_case = [&](const std::string &tag,
                          const std::vector<int> &plan_devs,
                          const std::vector<int> &plan_layers,
                          const std::string &desc,
                          bool expect_match,
                          const std::string &expect_err_substr = {}) {
        q4::backend_info bi{};
        bi.name        = "hip";
        bi.gpus        = static_cast<int32_t>(plan_devs.size());
        bi.n_ctx       = 8192;
        bi.n_seq_max   = 1;
        bi.kv_type     = "f16";
        bi.description = desc;

        const EffectiveExecutionPlan obs =
            extract_observed_execution_plan(bi, "hip", -1, 0, /*allow_unpopulated_module_vram=*/true);
        const EffectiveExecutionPlan planned = make_planned(plan_devs, plan_layers);
        std::string why;
        const PlanReconcileOutcome out = reconcile_execution_plans_ex(planned, obs, why);
        if (expect_match) {
            require(out == PlanReconcileOutcome::exact_match,
                    tag + ": expected exact_match, got mismatch: " + why);
            require(obs.module_observed_ordinals == plan_devs,
                    tag + ": observed ordinals must preserve physical devs=[...]");
        } else {
            require(out == PlanReconcileOutcome::mismatch,
                    tag + ": expected mismatch, but reconciled cleanly");
            if (!expect_err_substr.empty()) {
                require(why.find(expect_err_substr) != std::string::npos,
                        tag + ": expected error containing '" + expect_err_substr + "', got '" + why + "'");
            }
        }
    };

    // 1. Non-contiguous --gpus 0,3 lead-helper with 0-based logical [0, 1] -> reconciles cleanly.
    check_case("lh_noncontig_03_logical_01", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[lead-helper[head=tail](lead=gpu0:20L[embed+kv], helper=gpu1:20L[8GiB])] exec=gpu]",
               true);

    // 2. Non-contiguous --gpus 0,3 lead-helper with reversed logical [1, 0] -> reconciles cleanly.
    check_case("lh_noncontig_03_logical_10", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[lead-helper[head=lead](lead=gpu1:20L[embed+head+kv], helper=gpu0:20L[8GiB])] exec=gpu]",
               true);

    // 3. Non-contiguous --gpus 0,2,3 lead-helper with helper_tp=2 using logical [0, 1, 2] -> reconciles cleanly.
    check_case("lh_noncontig_023_helper_tp_logical", {0, 2, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 3 hip GPUs "
               "[devs=[0,2,3] split=[lead-helper[head=lead,ds4_rhelper_tp=2(auto)]"
               "(lead=gpu0:20L[embed+head+kv], helper_tp=2(gpu1+gpu2):20L[16GiB])] exec=gpu]",
               true);

    // 4. Non-contiguous --gpus 0,3 hy4-expert-helper with logical [0, 1] -> reconciles cleanly.
    check_case("hy4_eh_noncontig_03_logical_01", {0, 3}, {},
               "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[hy4-expert-helper(lead=gpu0[42L dense+kv+hot-exp],helper=gpu1[cold-exp])] exec=gpu]",
               true);

    // 5. Non-contiguous --gpus 0,3 ordered split=[gpu0:20L,gpu1:20L] (logical) and [gpu0:20L,gpu3:20L] (physical).
    check_case("split_noncontig_03_logical_01", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs [devs=[0,3] split=[gpu0:20L,gpu1:20L] exec=gpu]",
               true);
    check_case("split_noncontig_03_physical_03", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs [devs=[0,3] split=[gpu0:20L,gpu3:20L] exec=gpu]",
               true);

    // 6. Reject genuine physical-ordinal mismatches on non-contiguous devs=[0,3].
    check_case("lh_noncontig_03_bad_phys_02", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[lead-helper[head=tail](lead=gpu0:20L[embed+kv], helper=gpu2:20L[8GiB])] exec=gpu]",
               false, "disagrees with lead-helper device list");
    check_case("hy4_eh_noncontig_03_bad_phys_02", {0, 3}, {},
               "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[hy4-expert-helper(lead=gpu0[42L dense+kv+hot-exp],helper=gpu2[cold-exp])] exec=gpu]",
               false, "disagrees with hy4-expert-helper device list");
    check_case("split_noncontig_03_bad_phys_02", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs [devs=[0,3] split=[gpu0:20L,gpu2:20L] exec=gpu]",
               false, "order disagrees with split");

    // 7. Reject count mismatch (devs=[0,3] vs 3 devices in lead-helper).
    check_case("lh_noncontig_03_count_mismatch", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs "
               "[devs=[0,3] split=[lead-helper[head=lead,ds4_rhelper_tp=2(auto)]"
               "(lead=gpu0:20L[embed+head+kv], helper_tp=2(gpu1+gpu2):20L[16GiB])] exec=gpu]",
               false, "disagrees with lead-helper device list");

    // 8. Reject reversed ordered split on both non-contiguous devs=[0,3] and contiguous devs=[1,0].
    check_case("split_noncontig_03_reversed_10", {0, 3}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs [devs=[0,3] split=[gpu1:20L,gpu0:20L] exec=gpu]",
               false, "order disagrees with split");
    check_case("split_contig_10_reversed_01", {1, 0}, {20, 20},
               "module ds4 (deepseek4, 40 layers) on 2 hip GPUs [devs=[1,0] split=[gpu0:20L,gpu1:20L] exec=gpu]",
               false, "order disagrees with split");

    std::cout << "  PASS  h9/noncontiguous_gpu_split_reconciliation\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        test_hardware_probe_json();
        test_six_in_scope_models_topologies();
        test_parallel_kv_formats_and_streaming();
        test_fail_closed_out_of_scope_and_corrupt_inputs();
        test_nemochonk_kv_planning_agreement();
        test_r3_device_memory_ledger_and_oversubscription();
        test_glm53_dflash2_tp3_no_double_count();
        {
            // Track E: all 6 active models expose verified 1M max context, honor dynamic trained_context,
            // and include 786432 / 524288 fallback tiers rather than jumping straight from 1M to 256K.
            const auto hw_1m = make_host(524288, {make_gpu(0, "nvidia", "Huge GPU", "sm_120", 131072, 128000, 1500.0)});
            for (const char *mid : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                maya::exec::FitPlanRequest r;
                r.model_id = mid;
                r.context  = 1048576;
                r.parallel = 1;
                const auto p = maya::exec::plan_model_fit(r, hw_1m);
                require(p.in_scope && p.fits && p.recommended_context == 1048576,
                        std::string("1M max context must fit and stay unclamped for ") + mid);
                for (const auto &w : p.warnings) {
                    require(w.find("exceeds trained context") == std::string::npos,
                            std::string("1M context must not trigger exceeds-trained-context warning for ") + mid);
                }
            }
            // Dynamic trained_context > 1M is honored without artificial clamp.
            {
                maya::exec::FitPlanRequest r;
                r.model_id        = "glm53";
                r.context         = 1572864;
                r.trained_context = 2097152;
                const auto p = maya::exec::plan_model_fit(r, hw_1m);
                require(p.fits && p.recommended_context == 1572864,
                        "dynamic trained_context must prevent artificial clamping below GGUF n_ctx_train");
            }
            // Intermediate fallback tiers (786432 / 524288) are chosen when 1M does not fit on CPU-only constrained RAM.
            {
                maya::exec::HardwareProbe hw_mid = make_host(40960, {});
                maya::exec::FitPlanRequest r;
                r.model_id    = "qwen4moe";
                r.context     = 1048576;
                r.kv_format   = "f16";
                r.model_bytes = 20ll * 1024ll * 1024ll * 1024ll;
                const auto p = maya::exec::plan_model_fit(r, hw_mid);
                require(!p.fits && (p.recommended_context == 786432 || p.recommended_context == 524288),
                        "VRAM/RAM-constrained fallback from 1M should land on 786432 or 524288 tier, got " +
                            std::to_string(p.recommended_context));
            }
        }
        test_nemochonk_tp2_tp4_and_gdp_head_split();
        test_noncontiguous_gpu_split_reconciliation();

        std::string exe;
        std::string self_dir_str;
        if (argc > 0 && argv[0]) {
            self_dir_str = std::filesystem::path(argv[0]).parent_path().string();
        }
        if (argc > 1 && argv[1] && argv[1][0]) {
            exe = argv[1];
            if (self_dir_str.empty()) self_dir_str = std::filesystem::path(exe).parent_path().string();
        } else if (!self_dir_str.empty()) {
            const std::filesystem::path self_dir(self_dir_str);
#if defined(_WIN32)
            const auto cand = self_dir / "maya-core.exe";
#else
            const auto cand = self_dir / "maya-core";
#endif
            if (std::filesystem::is_regular_file(cand)) exe = cand.string();
        }
        test_cli_probe_and_plan(exe);
        test_n5_live_gpu_small_vram_and_glm_tp2(self_dir_str);

        std::cout << "q4_h9_probe_plan_test: ALL PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
