// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Project Maya - Maya-Core
//
// probe_plan.h - Native hardware prober (--probe) and unified 6-model VRAM/RAM
// fit planner (--plan) with strict core_registry.py-compatible JSON output.
#pragma once

#include "q4_dev.h"
#include "src/mem/kv_cold_store.h"

#include <cstdint>
#include <string>
#include <vector>

namespace maya::exec {

struct CpuIsaFlags {
    bool avx2     = false;
    bool avx512   = false;
    bool avx_vnni = false;
    bool neon     = false;
};

struct StorageInfo {
    std::string path;
    std::string kind       = "unknown";  // "non_rotational", "rotational", "unknown"
    bool        rotational = false;
    std::string device_name;
    std::string detail;
};

struct GpuProbeEntry {
    int         index             = 0;
    std::string vendor            = "unknown";  // "nvidia", "amd", "intel", "apple", "unknown"
    std::string backend;                        // "cuda", "hip", "sycl", "metal", ""
    std::string name;
    std::string arch;                           // "sm_120", "gfx1151", "bmg_g21", "apple9", ...
    int64_t     vram_total_mib    = 0;
    int64_t     vram_free_mib     = 0;
    int64_t     vram_usable_mib   = 0;
    double      bw_gbps           = 0.0;
    bool        integrated        = false;
    bool        vram_free_known   = false;
    bool        vram_usable_known = false;
};

struct RuntimePresence {
    bool cuda   = false;
    bool rocm   = false;
    bool oneapi = false;
    bool metal  = false;
};

struct HardwareProbe {
    int                        schema             = 1;
    std::string                os                 = "unknown";  // "linux", "windows", "macos", "unknown"
    std::string                cpu_arch           = "unknown";  // "x86_64", "arm64", "x86", "unknown"
    int                        cpu_logical_cores  = 1;
    int                        cpu_physical_cores = 1;
    CpuIsaFlags                isa;
    int64_t                    ram_total_mib       = 0;
    int64_t                    ram_available_mib   = 0;
    bool                       ram_available_known = false;
    bool                       wsl2               = false;
    int                        wsl_version        = 0;
    StorageInfo                storage;
    RuntimePresence            runtimes;
    std::vector<std::string>   available_backends;
    std::vector<GpuProbeEntry> gpus;
};

struct HardwareProbeOptions {
    std::string              storage_path = ".";
    std::vector<q4_dev_info> runtime_devices;
    std::vector<std::string> available_backends;
    maya::kv::StorageProbeFn storage_probe;
    bool                     allow_env_override = true;
    int64_t                  vram_reserve_mib   = 0;  // 0 = platform default
};

struct DeviceMemoryLedgerEntry {
    int         device_index         = 0;
    std::string role;                           // "single", "tp_rank", "lead", "helper", "pipeline_stage"
    int64_t     usable_mib           = 0;
    int64_t     planned_weights_mib  = 0;
    int64_t     planned_kv_mib       = 0;
    int64_t     planned_state_mib    = 0;
    int64_t     planned_scratch_mib  = 0;
    int64_t     planned_vision_mib   = 0;
    int64_t     planned_total_mib    = 0;
    uint64_t    usable_bytes         = 0;
    uint64_t    planned_weights_bytes = 0;
    uint64_t    planned_kv_bytes      = 0;
    uint64_t    planned_state_bytes   = 0;
    uint64_t    planned_scratch_bytes = 0;
    uint64_t    planned_vision_bytes  = 0;
    uint64_t    planned_total_bytes   = 0;
    uint64_t    live_weights_bytes    = 0;
    uint64_t    live_kv_bytes         = 0;
    uint64_t    live_state_bytes      = 0;
    uint64_t    live_scratch_bytes    = 0;
    uint64_t    live_vision_bytes     = 0;
    uint64_t    live_total_bytes      = 0;
    uint64_t    allocated_bytes       = 0;
    uint64_t    peak_allocated_bytes  = 0;
    uint64_t    excess_free_bytes     = 0;
    bool        budget_known          = false;
    bool        plan_overflow         = false;
    bool        oversubscribed        = false;
};

// Exact per-device memory ledger (R3): tracks planned vs live allocated VRAM
// per device so silent over-subscription is impossible.
struct DeviceMemoryLedger {
    std::vector<DeviceMemoryLedgerEntry> devices;
    uint64_t                             missing_free_count = 0;
    uint64_t                             missing_free_bytes = 0;

    void set_device_budget(int device_index, uint64_t usable_bytes, const std::string &role = "single",
                           bool budget_known = true);
    void set_device_plan(int device_index, uint64_t weights_bytes, uint64_t kv_bytes,
                         uint64_t state_bytes, uint64_t scratch_bytes, uint64_t vision_bytes = 0);
    void set_device_live(int device_index, uint64_t weights_bytes, uint64_t kv_bytes,
                         uint64_t state_bytes, uint64_t scratch_bytes, uint64_t vision_bytes = 0);
    bool has_constrained_budget() const noexcept;
    bool can_allocate(int device_index, uint64_t bytes) const noexcept;
    uint64_t remaining_bytes(int device_index) const noexcept;
    bool record_alloc(int device_index, uint64_t bytes, bool allow_oversubscribe = false);
    void record_free(int device_index, uint64_t bytes) noexcept;
    bool any_oversubscribed() const noexcept;
    uint64_t total_usable_bytes() const noexcept;
    uint64_t total_planned_bytes() const noexcept;
    uint64_t total_allocated_bytes() const noexcept;
    uint64_t total_peak_allocated_bytes() const noexcept;
    const DeviceMemoryLedgerEntry *find(int device_index) const noexcept;
    DeviceMemoryLedgerEntry *find(int device_index) noexcept;
};

struct FitPlanRequest {
    std::string model_id;
    int64_t     context        = 32768;  // must be > 0
    int         parallel       = 1;      // must be in 1..8
    std::string kv_format      = "auto"; // "auto", "f16", "q8", "fp4", "seal4", ...
    std::string kv_k_format;             // optional --k override
    std::string kv_v_format;             // optional --v override
    int64_t     model_bytes    = 0;      // 0 = model default; negative fails closed
    std::string preferred_mode;          // "", "auto", "tp", "lead-helper", "pipeline"
    int         prefill_chunk  = 0;      // 0 = auto; >0 = explicit --prefill-chunk VRAM headroom check (#2279)
    bool        repeatable     = false;  // true -> repeatable defaults (e.g. f32 on nemochonk)
    bool        mtp_active     = false;  // true -> include separate draft KV row/layer when model has MTP KV
    int64_t     trained_context = 0;     // 0 = profile default max_context; >0 = dynamic GGUF n_ctx_train
};

struct FitPlanResult {
    int                                  schema               = 1;
    std::string                          model_id;
    std::string                          display_name;
    bool                                 in_scope             = false;
    bool                                 fits                 = false;
    std::string                          topology             = "none";  // "cpu", "single", "tp", "lead-helper", "pipeline", "none"
    std::string                          topology_summary;
    int64_t                              context              = 0;
    int                                  parallel             = 0;
    std::string                          kv_format;
    std::string                          trunk_kv_format;
    std::string                          draft_kv_format      = "none";
    bool                                 draft_kv_active      = false;
    int64_t                              kv_row_bytes         = 0;  // per active sparse/attn layer per row
    int64_t                              draft_kv_row_bytes   = 0;  // per active draft layer per row (0 when inactive)
    int64_t                              weights_mib          = 0;
    int64_t                              kv_mib               = 0;
    int64_t                              draft_kv_mib         = 0;
    int64_t                              vram_need_mib        = 0;
    int64_t                              vram_usable_mib      = 0;
    int64_t                              ram_need_mib         = 0;
    int64_t                              ram_available_mib    = 0;
    bool                                 kv_streaming         = false;
    int64_t                              kv_streaming_ram_mib = 0;
    int64_t                              recommended_context  = 0;
    int                                  recommended_parallel = 1;
    int                                  gpu_count            = 0;
    std::vector<DeviceMemoryLedgerEntry> device_ledger;
    std::vector<std::string>             warnings;
    std::string                          error;
};

// Probes host OS, CPU logical/physical cores & ISA flags, host RAM, WSL2 status,
// storage rotational status, driver/runtime presence, and GPU devices.
HardwareProbe run_hardware_probe(const HardwareProbeOptions &opt = {});

// Renders HardwareProbe as strict JSON (no duplicate keys, no NaN/Inf).
std::string hardware_probe_to_json(const HardwareProbe &probe);

// Renders HardwareProbe as a concise human-readable report.
std::string hardware_probe_to_text(const HardwareProbe &probe);

// Computes VRAM/RAM fit verdict across single-GPU, multi-GPU (TP, Lead+Helper,
// Pipeline), --parallel 1..8, KV formats (f16/q8/fp4/seal4), and KV streaming.
// Strictly enforces the 6 in-scope models and fails closed on out-of-scope
// models or corrupt/invalid inputs by setting result.error and result.fits=false.
FitPlanResult plan_model_fit(const FitPlanRequest &req, const HardwareProbe &hw);

// Renders FitPlanResult as strict JSON matching core_registry.py conventions.
std::string fit_plan_to_json(const FitPlanResult &plan);

// Renders FitPlanResult as a concise human-readable report.
std::string fit_plan_to_text(const FitPlanResult &plan);

// Renders a standalone DeviceMemoryLedger as strict JSON.
std::string device_memory_ledger_to_json(const DeviceMemoryLedger &ledger);

// Returns the default context length for an in-scope model ID (0 if out-of-scope).
int64_t default_context_for_model(const std::string &model_id);

// P0-05: Shared planner domain validator reusing plan_model_fit's exact bounds and KV format table
// so CLI parsing rejects invalid --plan ranges/formats BEFORE --help or discover_packs().
bool validate_fit_plan_cli_domains(bool context_given,
                                   int64_t context,
                                   bool parallel_given,
                                   int64_t parallel,
                                   bool model_bytes_given,
                                   int64_t model_bytes,
                                   const std::string &kv_format,
                                   std::string &err_out);

// Returns true only when full KV exceeds available VRAM headroom and --kv-streaming auto should
// engage a 32768-token resident window (#1908).
bool should_engage_auto_kv_streaming(const std::string &model_id,
                                     const HardwareProbe &hw,
                                     int64_t context,
                                     int parallel,
                                     const std::string &kv_format = "auto",
                                     int64_t model_bytes = 0);
}  // namespace maya::exec
