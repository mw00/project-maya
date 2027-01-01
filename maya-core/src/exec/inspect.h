// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Header-only model inspection (--inspect), Phase 5B H1 production catalogue and
// variant identity verification, H2 explicit directory --module-check and functional
// backend probe, and H4 per-user calibration path and versioned key helpers.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace q4 {
class gguf_model_file;
struct backend_info;
namespace h3 {
struct verified_shard_set;
}
}

// Forward declaration for production plan reconciliation adapter (P1-04).
namespace q4 { class backend; }

namespace maya::exec {

struct module_backend_options;
struct loaded_module_info;

// The 6 architectures actively supported in maya-core production builds (driven from production-catalogue.json).
const std::vector<std::string> &in_scope_module_ids();
bool is_in_scope_module(const std::string &module_id);

struct inspect_file_entry {
    std::string path;
    std::string role = "model";
    uint64_t size = 0;
    bool has_size = false;
    bool first_shard = false;
};

struct inspect_module_info {
    bool matched = false;
    std::string id;
    std::string display_name;
    std::string variant;
    std::string module_version;
    std::string build_info;
    std::string loaded_path;
    uint32_t abi_major = 0;
    uint32_t abi_minor = 0;
    bool in_scope = false;
    std::vector<std::string> backends;
    std::string error;
};

struct inspect_tensor_map_info {
    bool ok = false;
    uint64_t total_tensors = 0;
    uint64_t bound_slots = 0;
    uint64_t bound_unique_tensors = 0;
    uint64_t unmapped_tensors = 0;
    std::string error;
};

struct inspect_result {
    std::string format;
    std::string architecture;
    std::string verification_mode = "local-unapproved";
    std::string backing_immutability = "unverified";
    bool lifetime_immutable = false;
    std::string name;
    std::string size_label;
    bool has_n_layer = false;
    uint64_t n_layer = 0;
    bool has_n_expert = false;
    uint64_t n_expert = 0;
    bool has_n_expert_used = false;
    uint64_t n_expert_used = 0;
    bool has_n_embd = false;
    uint64_t n_embd = 0;
    bool has_context_length = false;
    uint64_t context_length = 0;
    bool has_n_vocab = false;
    uint64_t n_vocab = 0;
    bool template_present = false;
    std::map<std::string, uint64_t> tensor_types;
    std::vector<inspect_file_entry> files;
    std::map<std::string, std::string> metadata;
    inspect_module_info module;
    inspect_tensor_map_info tensor_map;
    std::vector<std::string> available_backends;
};

// Phase 5B H1: Positive production variant identity verification (never by filename alone).
struct ProductionIdentityResult {
    bool ok = false;
    bool retired = false;
    std::string module_id;
    std::string variant;
    std::string format;
    std::string architecture;
    std::string canonical_prefix;
    uint64_t physical_layers = 0;
    uint64_t logical_layers = 0;
    uint64_t num_loops = 1;
    std::string error;
};

// Returns actionable v1.2.45 guidance (preserving user files) if architecture/geometry
// matches a retired or out-of-scope variant, or empty string otherwise.
std::string retired_variant_error(const std::string &arch,
                                  uint64_t n_layer,
                                  uint64_t n_embd,
                                  uint64_t n_expert,
                                  uint64_t num_loops,
                                  bool has_num_loops,
                                  const std::string &qwen_signal_err = "");

// Verifies agreement across format, architecture, metadata, corroborating tensors,
// FITQ scope (qwen4moe only), and positive production variant identity before allocation.
// Production builds compile ZERO recipe exception.
ProductionIdentityResult verify_production_model_identity(const q4::gguf_model_file &f,
                                                          const std::string &expected_module_id = "");

// Inspects a GGUF/FITQ file or model directory and resolves its production registry module
// (using staged modular libraries when available or explicitly supplied via modules_dir)
// and tensor map coverage. Throws std::runtime_error on unreadable/invalid files.
inspect_result inspect_model(const std::string &path,
                             const std::string &ple_path = "",
                             const std::vector<std::string> &available_backends = {"cpu"},
                             const std::string &modules_dir = "");

// Inspects directly from an H3-verified rooted shard set using its pinned open OS handles
// without pathname re-open or sibling discovery.
inspect_result inspect_verified_model(const std::shared_ptr<const q4::h3::verified_shard_set> &verified,
                                      const std::vector<std::string> &available_backends = {"cpu"},
                                      const std::string &modules_dir = "");

// Validates a non-Qwen4 plug-in model (registry selection + create + full role_binder bind)
// from an already-opened gguf_model_file BEFORE backend pack discovery (P0-02).
// Consumes `f` and reports the verified module/tensor_map outcome.
inspect_result validate_plugin_opened_model(std::unique_ptr<q4::gguf_model_file> f,
                                            const std::string &resolved_display_path,
                                            const std::string &verification_mode,
                                            const std::vector<std::string> &available_backends = {"cpu"},
                                            const std::string &modules_dir = "",
                                            const std::string &expected_module_id = "");

// Selects and validates the production module (using staged <exe_dir>/modules in modular builds
// or compiled-in modules in monolith builds, failing closed with zero fallback on missing/invalid
// stage) for an already-opened gguf_model_file and verified ProductionIdentityResult (P0-01/P0-02).
inspect_module_info select_production_module_for_opened(const q4::gguf_model_file &f,
                                                        const ProductionIdentityResult &id_res,
                                                        const std::string &modules_dir = "");

// Platform binary header validator (ELF, PE/DLL, Mach-O thin 64-bit, Mach-O Fat 32/64)
// exposed for unit testing across host platforms (P0-05).
bool validate_binary_header_bytes(const unsigned char *buf,
                                  size_t len,
                                  uint64_t file_size,
                                  const std::string &target_os,
                                  const std::string &target_arch,
                                  std::string &err_out);

// File-stream variant using the exact 4096-byte initial read buffer + seek path used by
// check_native_shared_library_binary(), enabling tests for host headers beyond the initial buffer (P0-05).
bool validate_binary_header_file(const std::string &path,
                                 const std::string &target_os,
                                 const std::string &target_arch,
                                 std::string &err_out);

// Renders an inspect_result as strict JSON compatible with core_registry.py.
std::string inspect_to_json(const inspect_result &r);

// Resolves a directory to its primary model file (FITQ or first GGUF shard) with strict
// symlink/reparse rejection and root containment for `.gguf_file` pointers, or returns
// path unchanged if it is already an ordinary regular file.
std::string resolve_model_input_path(const std::string &path);

// =============================================================================
// Phase 5B H2: Explicit directory --module-check <dir> & functional backend probe
// =============================================================================

struct ModuleCheckOptions {
    std::string dir;                      // Explicit verified directory for installed module check
    std::string expected_id;              // Optional expected module id (enforced when non-empty)
    std::string expected_module_build_id; // Optional expected module build info substring/value
    std::string backend_probe;            // "", "cpu", or explicit path to staged backend pack or pack dir
    std::string expected_pack_id;         // Optional expected backend pack id
    std::string expected_vendor;          // Optional expected backend vendor ("cuda", "hip", "sycl", "metal", "cpu")
    std::string expected_build_id;        // Optional expected backend build id
    int32_t expected_device_index = -1;   // Optional pinned physical device index (>= 0)
    std::string expected_device_id;       // Optional pinned persistent PCI bus ID / UUID
    bool allow_pack_v1 = false;           // Permit maya_backend_entry v1 only when explicitly approved
    bool allow_fixture_pack_id = false;   // Confine test fixture pack IDs (e.g. cuda-cu12) to unit tests
    bool allow_diagnostic_override = false; // Non-certifying diagnostic pack probe (bypasses installed build/location pin)
    bool require_backend_probe = false;
    bool exact_stage_root = true;         // R4-P0-01: unpinned check verifies exact root startup opens (no silent descent)
    std::string installed_packs_root_override; // Non-certifying C++ test hook only (empty in CLI; NEVER grants installed_certified)
};

struct ModuleProbeEntry {
    bool ok = false;
    std::string id;
    std::string expected_path;
    std::string loaded_path;
    std::string manifest_path;
    std::string module_version;
    std::string build_info;
    uint32_t manifest_abi_major = 0;
    uint32_t manifest_abi_minor = 0;
    uint32_t runtime_abi_major = 0;
    uint32_t runtime_abi_minor = 0;
    uint32_t struct_size = 0;
    bool in_scope = false;
    bool positive_probe_ok = false;
    bool negative_probe_ok = false;
    std::string error;
};

struct BackendProbeResult {
    bool ok = false;
    std::string mode;              // "cpu" or "pack"
    std::string certification_mode = "installed"; // "installed" or "diagnostic"
    bool installed_certified = false;
    std::string expected_path;
    std::string loaded_path;
    std::string pack_id;
    std::string vendor_id;
    std::string build_id;
    uint32_t pack_abi_major = 0;
    uint32_t pack_abi_minor = 0;
    uint32_t ops_abi_major = 0;
    std::string effective_device;
    std::string device_backend;
    std::string device_name;
    std::string device_arch;
    std::string device_physical_id;
    bool physical_id_verified = false;
    int32_t context_device_count = 0;
    std::string operation;
    uint32_t elements = 0;
    double max_abs_err = 0.0;
    bool init_ok = false;
    bool alloc_ok = false;
    bool transfer_ok = false;
    bool compute_ok = false;
    bool sync_ok = false;
    bool compare_ok = false;
    bool teardown_ok = false;
    std::string result;            // "pass" or "fail"
    std::string error;
};

struct ModuleCheckResult {
    bool ok = false;
    std::string mode;              // "installed_dir" or "builtin_inventory"
    std::string expected_dir;
    std::string verified_dir;
    std::vector<ModuleProbeEntry> modules;
    bool has_backend_probe = false;
    BackendProbeResult backend_probe;
    std::string error;
};

// No-argument built-in inventory verification (explicitly separate from installed dir check).
ModuleCheckResult run_builtin_module_inventory(const std::string &expected_module_build_id = "");

// Verifies staged/installed module(s) strictly inside opt.dir with zero fallback to
// built-in registry or global search paths, plus optional functional backend probe.
ModuleCheckResult run_installed_module_check(const ModuleCheckOptions &opt);

// Runs an explicit functional compute probe against CPU or a staged backend pack
// (init, post-create ops->info verification, exact topology, NaN output poisoning,
// deterministic exact vector op, sync, exact equality vs FP64 reference, teardown).
BackendProbeResult run_functional_backend_probe(const ModuleCheckOptions &opt);

std::string module_check_to_json(const ModuleCheckResult &r);
std::string backend_probe_to_json(const BackendProbeResult &r);

// =============================================================================
// Phase 5B H4: Per-user Maya data root & versioned calibration key helpers
// =============================================================================

// P1-07: Distinct calibration path resolution states (never conflate resolution error with disabled!).
enum class cal_path_status : uint8_t {
    disabled = 0,
    resolved,
    resolution_error,
};

struct CalibrationPathResolution {
    cal_path_status status = cal_path_status::disabled;
    std::string path;
    std::string error;
};

// Resolves per-user Maya data root matching maya_app/paths.py precedence,
// including leading '~' expansion, NUL rejection, and canonicalization:
// MAYA_DATA_DIR > platform default (LOCALAPPDATA/MayaEngine, macOS Application Support,
// XDG_DATA_HOME/maya-engine or ~/.local/share/maya-engine).
CalibrationPathResolution resolve_maya_data_dir_status(const std::string &env_maya_data_dir,
                                                       const std::string &env_localappdata,
                                                       const std::string &env_userprofile,
                                                       const std::string &env_xdg_data_home,
                                                       const std::string &env_home,
                                                       const std::string &platform);

std::string resolve_maya_data_dir(const std::string &env_maya_data_dir,
                                  const std::string &env_localappdata,
                                  const std::string &env_userprofile,
                                  const std::string &env_xdg_data_home,
                                  const std::string &env_home,
                                  const std::string &platform);

std::string default_maya_data_dir();

// P1-07: Typed resolution helpers distinguishing disabled, resolved, and resolution_error!
CalibrationPathResolution resolve_calibration_file_status(const std::string &explicit_cal_file = "",
                                                          const std::string &data_dir_override = "",
                                                          bool disabled = false);

CalibrationPathResolution resolve_run_calibration_file_status(const std::string &explicit_cal_file = "",
                                                              const std::string &data_dir_override = "",
                                                              bool disabled = false);

// Returns explicit_cal_file when non-empty; otherwise <maya_data_dir>/calibration/drafting-v2.cal.
std::string default_calibration_file(const std::string &explicit_cal_file = "",
                                     const std::string &data_dir_override = "");

// Isolated generic "run" calibration store (<maya_data_dir>/calibration/run-v1.cal)
// kept separate from drafting-v2.cal when no explicit override is supplied.
std::string default_run_calibration_file(const std::string &explicit_cal_file = "",
                                         const std::string &data_dir_override = "");

enum class cal_store_state : uint8_t {
    absent = 0,
    ready,
    unreadable,
};

// Distinguishes an absent calibration store (clean miss) from an unreadable/symlinked/corrupt path.
cal_store_state inspect_calibration_store_path(const std::string &path, std::string *err_out = nullptr);

struct CalibrationDeviceIdentity {
    int index = 0;
    std::string backend;      // "cuda", "hip", "sycl", "metal", "cpu"
    std::string physical_id;  // persistent PCI bus ID / UUID (required for non-CPU cacheability)
    std::string name;
    std::string arch;
    uint64_t mem_total = 0;
    bool integrated = false;
    std::string memory_class; // optional override; auto-classified from measured capacity when empty
};

struct CalibrationKeyInputs {
    uint32_t schema_version = 2;
    std::string engine_version;
    std::string build_id;
    std::string pack_build_id;
    std::string model_revision;
    std::string model_path;
    std::string model_digest;
    std::vector<std::string> sidecar_paths;
    std::vector<std::string> sidecar_digests;
    std::vector<std::pair<std::string, std::string>> role_sidecar_digests; // (role, full_sha256)
    std::string tokenizer_digest;
    std::string workload_digest;
    std::string backend;
    std::string driver_version;
    std::string runtime_version;
    std::vector<CalibrationDeviceIdentity> devices; // ordered SELECTED persistent physical IDs
    std::string split_spec;
    std::string transport;
    std::string kv_format;
    int32_t kv_resident = 0;
    bool kv_prefetch = true;
    bool kv_host_dma = false;
    bool kv_host_register = false;
    int64_t context_length = 0;
    int threads = 0;
    int parallel = 1;
    std::string policy;
    bool force_uncertain = false;
};

// Classifies device memory class from measured capacity and device kind
// (keeps Gorgon Halo 192 GB unified accurate without forcing from arch alone).
std::string classify_device_memory_class(const CalibrationDeviceIdentity &dev);

// Queries host driver / runtime versions from OS kernel/driver interfaces (never empty on known systems).
std::string detect_host_driver_version(const std::string &backend);
std::string detect_host_runtime_version(const std::string &backend);

// Computes full-file streaming SHA-256 over a no-follow OS handle with before/after
// identity checks (returns empty string on missing/unreadable/symlink/changed file).
// For multi-part split models or containers, hashes ALL verified members deterministically.
bool compute_file_sha256_strict(const std::string &path, std::string &sha_out, std::string *err_out = nullptr);
std::string compute_file_content_digest(const std::string &path);

// Computes deterministic length-delimited model + companion digest directly from an
// already-verified H3 shard set without re-reading model files from disk.
std::string compute_verified_set_model_digest(const q4::h3::verified_shard_set &verified);

// P1-01: Computes persisted-slot saved-state fingerprint directly from ordered verified members,
// roles, sizes, and SHA-256 digests (zero pathname re-reads on disk!).
std::string compute_verified_saved_state_identity(const q4::h3::verified_shard_set &verified,
                                                  bool include_mtp,
                                                  uint64_t *total_bytes_out = nullptr,
                                                  bool portable_fallback = false);
std::string compute_verified_projector_identity(const q4::h3::verified_shard_set &verified,
                                                bool portable_fallback = false);

// Populates host_gpu and host_driver strings for q4::drafting_request.
// Sets *uncertain_out = true and injects a per-call unique nonce whenever GPU/driver/runtime
// identity cannot be reliably established so unknown identities never alias.
void build_calibration_host_identity(const std::vector<CalibrationDeviceIdentity> &devices,
                                     const std::string &backend,
                                     const std::string &driver_version,
                                     const std::string &runtime_version,
                                     std::string &out_gpu,
                                     std::string &out_driver,
                                     bool *uncertain_out = nullptr);

// Produces a length-delimited versioned calibration key ("v2:<sha256_prefix>") covering
// engine/pack builds, full model & role-tagged sidecar digests + revision, full tokenizer/workload,
// ordered selected physical IDs, measured memory class, queried driver/runtime versions,
// resolved split, transport, KV/residency, context, threads, parallel count, and precise policy.
// Never aliases missing, partial, or uncertain identities.
std::string build_versioned_calibration_key(const CalibrationKeyInputs &in,
                                            bool *uncertain_out = nullptr);

// P1-04: Structured effective execution plan reconciled against baseline, candidates,
// cache hits, and final opened backend objects (ordered device identities, split, context,
// KV residency, actual K and V types, batch/microbatch sizes, and loaded runtime).
struct EffectiveExecutionPlan {
    std::string backend;                            // "cpu", "cuda", "hip", "sycl", "cuda+sycl"
    std::vector<CalibrationDeviceIdentity> devices; // ordered device identities (index + persistent physical_id)
    int32_t gpu_count = 0;                          // observed/planned GPU count (0 for CPU)
    std::vector<int> layer_counts;                  // ordered per-device layer counts (when split is known)
    int64_t n_ctx = 0;                              // effective context length
    int32_t kv_resident = -1;                       // -1 = unobserved/missing, 0 = full residency, >0 = streaming cells
    bool kv_ram_spill_observed = false;             // true when backend_vram reports non-zero kv_ram spill
    std::string kv_k_type;                          // effective K format (e.g. "f32", "f16", "q8", "q4_0", "kvarn4")
    std::string kv_v_type;                          // effective V format
    int32_t kv_tail_tokens = 0;                     // effective FP16 tail window (>= 0 checked when KV checked)
    bool kv_explicit = false;                       // true when KV format was explicitly requested/overridden
    int32_t batch_seq_max = 1;                      // effective parallel sequence slot count (n_seq_max)
    int32_t prefill_ubatch = 0;                     // effective prefill microbatch size (n_ubatch; 0 = unspecified)
    std::string loaded_runtime;                     // loaded GPU/CPU runtime version
    // P1-04: Distinguishes real module_backend.cpp responses where info_.gpus > 0 and info_.vram is
    // unpopulated (carrying backend/device/split identity via info_.description) from mismatched/missing lists.
    bool unpopulated_vram_module_backend = false;
    std::vector<int> module_observed_ordinals;
    std::string module_observed_device_name;
    std::string module_split_summary;
    std::string module_split_parse_error;
};

// R8-P1-02: Distinguishes exact calibration-safe reconciliation from missing backend
// telemetry (zero observed contradictions) and actual observed plan mismatches.
enum class PlanReconcileOutcome : uint8_t {
    exact_match      = 0,
    missing_evidence = 1,
    mismatch         = 2,
};

// Extracts an observed EffectiveExecutionPlan from an opened q4::backend's backend_info
// plus its live loaded runtime version, actual KV residency, and actual prefill microbatch.
EffectiveExecutionPlan extract_observed_execution_plan(
    const q4::backend_info &bi,
    const std::string &live_runtime,
    int32_t observed_kv_resident = -1,
    int32_t observed_prefill_ubatch = 0,
    bool allow_unpopulated_module_vram = false,
    const std::string &observed_module_split_summary = std::string());

// Reconciles a planned EffectiveExecutionPlan against an observed EffectiveExecutionPlan,
// returning the exact outcome classification (exact_match, missing_evidence, or mismatch).
PlanReconcileOutcome reconcile_execution_plans_ex(
    const EffectiveExecutionPlan &planned,
    const EffectiveExecutionPlan &observed,
    std::string &why_out);

// Reconciles a planned EffectiveExecutionPlan against an observed EffectiveExecutionPlan.
// Fails closed (returns false with diagnostic why_out) unless outcome == exact_match.
bool reconcile_execution_plans(const EffectiveExecutionPlan &planned,
                               const EffectiveExecutionPlan &observed,
                               std::string &why_out);

// P1-04 / R8-P1-02: Production reconciliation adapter taking the opened q4::backend directly so
// observed_kv_resident and observed_ubatch come ONLY from the opened execution path/description
// (preserving explicit unknown -1 / 0 when unavailable instead of echoing requested CLI options).
PlanReconcileOutcome reconcile_opened_backend_against_plan_ex(
    const q4::backend &be,
    const EffectiveExecutionPlan &planned,
    std::string &why_out,
    bool is_module_backend = false,
    const std::string &observed_module_split_summary = std::string(),
    const std::string &live_runtime_override = std::string());

bool reconcile_opened_backend_against_plan(
    const q4::backend &be,
    const EffectiveExecutionPlan &planned,
    std::string &why_out,
    bool is_module_backend = false,
    const std::string &observed_module_split_summary = std::string(),
    const std::string &live_runtime_override = std::string());

// R8-P1-02: Serve-side final backend reconciliation helper. When `require_exact_reuse` is true
// (cache hit or measured candidate), requires `exact_match`. When false (explicit uncached
// choice), tolerates `missing_evidence` while still failing closed on every `mismatch`.
bool reconcile_opened_backend_for_serve(
    const q4::backend &be,
    const EffectiveExecutionPlan &planned,
    bool require_exact_reuse,
    std::string &why_out,
    PlanReconcileOutcome *outcome_out = nullptr,
    bool is_module_backend = false,
    const std::string &observed_module_split_summary = std::string(),
    const std::string &live_runtime_override = std::string());

// P1-01 / P2-02: Shared caller revalidation guard around make_module_backend() verifying
// the bound shard set both BEFORE and AFTER backend creation against same-ID disk swaps.
std::unique_ptr<q4::backend> open_revalidated_module_backend(
    const q4::h3::verified_shard_set &verified,
    const module_backend_options &opt,
    loaded_module_info *info_out = nullptr,
    const std::function<void()> &after_open_hook = {});

}  // namespace maya::exec
