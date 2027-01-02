// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// runtime_policy.h - Shared-core runtime memory, per-GPU reserve, pinning,
// HIP late-alloc floor, and #1328 route persistence policies inherited by all
// 6 launch models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4) and future modules.
#pragma once

#include "q4_os.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace maya::policy {

inline constexpr uint64_t kMiB = 1ull << 20;
inline constexpr uint64_t kGiB = 1ull << 30;

// -----------------------------------------------------------------------------
// 1. Per-GPU comma-separated --reserve-gb parser & lookup
// -----------------------------------------------------------------------------

inline bool parse_reserve_gb_list(const std::string &spec, std::vector<uint64_t> &out_bytes, std::string &err) {
    out_bytes.clear();
    err.clear();
    if (spec.empty()) {
        err = "--reserve-gb needs a number (or comma-separated list) of GB, 0 or more";
        return false;
    }
    size_t at = 0;
    while (at <= spec.size()) {
        const size_t comma = spec.find(',', at);
        std::string item = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
        if (item.empty()) {
            err = "--reserve-gb needs a number (or comma-separated list) of GB, 0 or more";
            out_bytes.clear();
            return false;
        }
        char *end = nullptr;
        const double gb = std::strtod(item.c_str(), &end);
        if (!end || end != item.c_str() + item.size() || !std::isfinite(gb) || gb < 0.0) {
            err = "--reserve-gb needs a number (or comma-separated list) of GB, 0 or more";
            out_bytes.clear();
            return false;
        }
        out_bytes.push_back(static_cast<uint64_t>(gb * static_cast<double>(kGiB)));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return !out_bytes.empty();
}

inline uint64_t reserve_for_device(const std::vector<uint64_t> &per_dev, uint64_t fallback, size_t dev_idx) {
    if (per_dev.empty()) return fallback;
    if (dev_idx < per_dev.size()) return per_dev[dev_idx];
    return per_dev.back();
}

// -----------------------------------------------------------------------------
// 2. #2119 MAYA_NC_RESERVE_COVERS_EXTERNAL true per-GPU external VRAM mask
// -----------------------------------------------------------------------------

inline std::string to_lower_trim(const std::string &in) {
    size_t b = 0;
    while (b < in.size() && std::isspace(static_cast<unsigned char>(in[b]))) ++b;
    size_t e = in.size();
    while (e > b && std::isspace(static_cast<unsigned char>(in[e - 1]))) --e;
    std::string out = in.substr(b, e - b);
    for (char &c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline int parse_tri_flag(const char *raw) {
    if (!raw || !*raw) return -1;
    const std::string s = to_lower_trim(raw);
    if (s == "1" || s == "true" || s == "on" || s == "yes") return 1;
    if (s == "0" || s == "false" || s == "off" || s == "no") return 0;
    return -1;
}

// Parses MAYA_NC_RESERVE_COVERS_EXTERNAL as either a scalar boolean ("1"/"0")
// broadcast to all GPUs or a comma-separated per-GPU mask ("1,0,1").
inline std::vector<bool> parse_reserve_covers_external_mask(const char *val, size_t n_gpus) {
    std::vector<bool> out(n_gpus, false);
    if (n_gpus == 0) return out;
    const char *raw = val != nullptr ? val : std::getenv("MAYA_NC_RESERVE_COVERS_EXTERNAL");
    if (!raw || !*raw) return out;

    const std::string spec(raw);
    if (spec.find(',') == std::string::npos) {
        const bool flag = (parse_tri_flag(spec.c_str()) == 1);
        out.assign(n_gpus, flag);
        return out;
    }

    size_t idx = 0;
    size_t at = 0;
    while (at <= spec.size() && idx < n_gpus) {
        const size_t comma = spec.find(',', at);
        const std::string tok = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        out[idx++] = (parse_tri_flag(tok.c_str()) == 1);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return out;
}

inline bool reserve_covers_external_for_gpu(size_t dev_idx, size_t n_gpus, const char *val = nullptr) {
    const size_t n = std::max<size_t>(n_gpus, dev_idx + 1u);
    const auto mask = parse_reserve_covers_external_mask(val, n);
    return dev_idx < mask.size() ? mask[dev_idx] : false;
}

// Estimates VRAM already occupied by external processes on a GPU.
inline uint64_t compute_external_process_vram(uint64_t device_total_bytes, uint64_t device_free_bytes,
                                              uint64_t own_allocated_bytes = 0) {
    if (device_total_bytes <= device_free_bytes) return 0;
    const uint64_t used = device_total_bytes - device_free_bytes;
    return used > own_allocated_bytes ? (used - own_allocated_bytes) : 0;
}

// When covers_external is true for this GPU, external-process VRAM counts inside
// user_reserve_bytes instead of stacking on top of it.
inline uint64_t effective_reserve_with_external(uint64_t user_reserve_bytes,
                                                uint64_t external_process_vram_bytes,
                                                bool covers_external) {
    if (!covers_external) return user_reserve_bytes;
    return user_reserve_bytes > external_process_vram_bytes
               ? (user_reserve_bytes - external_process_vram_bytes)
               : 0;
}

// -----------------------------------------------------------------------------
// 3. #1865 Unpinned HIP RAM budget & #918/#1774 Windows multi-GPU pin default
// -----------------------------------------------------------------------------

inline constexpr uint64_t kCommitHeadroomFloorBytes = 4ull * kGiB;

// Plain unpinned host RAM budget (skips HIP host_pin_limit_bytes when RAM experts
// execute on unpinned CPU-MoE, while preserving OS headroom and Windows commit floor).
inline uint64_t compute_unpinned_host_ram_budget(const q4::os::memory_info &mi,
                                                 uint64_t commit_floor_bytes = kCommitHeadroomFloorBytes) {
    if (mi.ram_total == 0) return 0;
    const uint64_t total = mi.cgroup_limit > 0 ? std::min(mi.ram_total, mi.cgroup_limit) : mi.ram_total;
    const uint64_t headroom = std::max<uint64_t>(4ull * kGiB, std::min<uint64_t>(16ull * kGiB, total / 8u));
    const uint64_t avail = q4::os::usable_ram(mi);
    uint64_t budget = avail > headroom ? (avail - headroom) : 0;
    if (mi.commit.known && mi.commit.enforced) {
        const uint64_t floor_b = std::max<uint64_t>(commit_floor_bytes, q4::os::default_commit_headroom);
        const uint64_t room = mi.commit.available > floor_b ? (mi.commit.available - floor_b) : 0;
        if (room < budget) budget = room;
    }
    return budget - (budget % kMiB);
}

// True when a HIP backend can use the unpinned host RAM budget (#1865) instead of
// being artificially throttled by the HIP pinned-memory limit.
inline bool hip_use_unpinned_ram_budget(const std::string &backend_name, bool is_tp, bool is_mixed_apu_helper,
                                        bool cpu_moe_enabled, bool dims_supported) {
    return backend_name == "hip" && !is_tp && !is_mixed_apu_helper && cpu_moe_enabled && dims_supported;
}

enum class PinBackendKind : uint8_t {
    Nvidia = 0,
    Amd    = 1,
    Intel  = 2,
};

enum class CopyPinReason : uint8_t {
    DefaultOn          = 0,
    DefaultOffWinMulti = 1,
    EnvOn              = 2,
    EnvOff             = 3,
};

struct CopyPinDecision {
    bool pin = true;
    CopyPinReason reason = CopyPinReason::DefaultOn;
};

// #918, #1774: Default copied-expert host pinning OFF on Windows with multiple
// NVIDIA GPUs (avoids WDDM per-process lock-cap exhaustion), ON everywhere else.
inline CopyPinDecision decide_copied_expert_pin(bool is_windows, PinBackendKind backend, int gpu_count,
                                                const char *env_val = nullptr) {
    const char *raw = env_val;
    if (!raw || !*raw) raw = std::getenv("MAYA_COPY_PIN");
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_COPY_PIN");
    if (!raw || !*raw) raw = std::getenv("DS4_COPY_PIN");
    const int tri = parse_tri_flag(raw);
    if (tri == 0) return {false, CopyPinReason::EnvOff};
    if (tri == 1) return {true, CopyPinReason::EnvOn};
    if (is_windows && backend == PinBackendKind::Nvidia && gpu_count > 1) {
        return {false, CopyPinReason::DefaultOffWinMulti};
    }
    return {true, CopyPinReason::DefaultOn};
}

inline CopyPinDecision decide_copied_expert_pin_for_backend(const std::string &backend_name, int gpu_count,
                                                            const char *env_val = nullptr) {
#if defined(_WIN32)
    constexpr bool kIsWindows = true;
#else
    constexpr bool kIsWindows = false;
#endif
    PinBackendKind kind = PinBackendKind::Nvidia;
    if (backend_name == "hip") kind = PinBackendKind::Amd;
    else if (backend_name == "sycl") kind = PinBackendKind::Intel;
    return decide_copied_expert_pin(kIsWindows, kind, gpu_count, env_val);
}

// -----------------------------------------------------------------------------
// 4. HIP < 512 MiB late-alloc safety floor
// -----------------------------------------------------------------------------

inline constexpr uint64_t kHipLateAllocFloorBytes = 512ull * kMiB;

inline uint64_t effective_late_alloc_floor(const std::string &backend_name, uint64_t user_reserve_bytes) {
    if (backend_name == "hip") {
        return std::max<uint64_t>(user_reserve_bytes, kHipLateAllocFloorBytes);
    }
    return user_reserve_bytes;
}

inline bool hip_late_alloc_allowed(const std::string &backend_name, uint64_t live_free_bytes,
                                   uint64_t request_bytes, uint64_t user_reserve_bytes) {
    const uint64_t floor_b = effective_late_alloc_floor(backend_name, user_reserve_bytes);
    return live_free_bytes >= request_bytes && (live_free_bytes - request_bytes) >= floor_b;
}

// -----------------------------------------------------------------------------
// 5. #1328 Shared-core route/calibration persistence guards
// -----------------------------------------------------------------------------

inline constexpr int64_t kRoutePersistMaxCtx = 131072;  // refuse persisting from >= 128K stress runs
inline constexpr int kRouteMinTimedChunk     = 256;     // refuse timing tiny partial prompt chunks

inline bool prompt_route_chunk_eligible(int T, int Tc) {
    if (T <= 0 || Tc <= 0) return false;
    return T >= std::min(Tc, kRouteMinTimedChunk);
}

inline bool route_persist_ctx_safe(int64_t max_ctx, bool kv_streaming_active) {
    if (kv_streaming_active) return false;
    if (max_ctx >= kRoutePersistMaxCtx) return false;
    return true;
}

// Drafting calibration runs fixed workload prompts and is valid at full model context (including
// 128K-1M), suppressing persistence only when KV streaming is active or context is invalid.
inline bool draft_cal_persist_ctx_safe(int64_t max_ctx, bool kv_streaming_active) {
    if (kv_streaming_active) return false;
    return max_ctx > 0;
}

inline bool prompt_route_rates_sane(double lane_us, const std::vector<double> &str_us,
                                    const std::vector<int> &layers, const std::vector<double> &h2d_gbs,
                                    double probe_lane_us = 0.0) {
    if (!std::isfinite(lane_us) || lane_us < 0.05 || lane_us > 5000.0) return false;
    if (std::isfinite(probe_lane_us) && probe_lane_us > 0.0) {
        if (lane_us > 8.0 * probe_lane_us || lane_us < 0.05 * probe_lane_us) return false;
    }
    if (str_us.size() != layers.size()) return false;
    bool any_active = false;
    for (size_t gi = 0; gi < layers.size(); ++gi) {
        const double su = str_us[gi];
        if (!std::isfinite(su)) return false;
        if (layers[gi] <= 0) {
            if (su < 0.0) return false;
            continue;
        }
        any_active = true;
        if (su < 1.0 || su > 5000.0) return false;
        if (gi < h2d_gbs.size() && std::isfinite(h2d_gbs[gi]) && h2d_gbs[gi] >= 1.0) {
            const double ideal_us_per_mb = 1000.0 / h2d_gbs[gi];
            if (su > 10.0 * ideal_us_per_mb || su < 0.25 * ideal_us_per_mb) return false;
        }
    }
    return any_active;
}

inline bool q4x_memo_sane(double us_with, double us_without, double probe_lane_us = 0.0) {
    if (!std::isfinite(us_with) || !std::isfinite(us_without)) return false;
    if (us_with < 0.05 || us_with > 20000.0 || us_without < 0.05 || us_without > 20000.0) return false;
    if (std::isfinite(probe_lane_us) && probe_lane_us > 0.0) {
        if (us_with > 10.0 * probe_lane_us || us_without > 10.0 * probe_lane_us) return false;
    }
    return true;
}

inline bool fetch_memo_sane(int copied_layers, int total_lane_layers,
                            double ms_lane, double ms_gpu, double ms_mix) {
    if (total_lane_layers > 0 && copied_layers < total_lane_layers) return false;
    if (!std::isfinite(ms_lane) || !std::isfinite(ms_gpu) || !std::isfinite(ms_mix)) return false;
    if (ms_lane <= 0.0 || ms_lane > 60000.0) return false;
    if (ms_gpu < 0.0 || ms_gpu > 60000.0) return false;
    if (ms_mix < 0.0 || ms_mix > 60000.0) return false;
    return true;
}

inline std::string route_temp_path(const std::string &dst) {
#if defined(_WIN32)
    const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
    return dst + ".tmp." + std::to_string(pid);
}

inline std::filesystem::path utf8_path(const std::string &s) {
#if defined(__cpp_char8_t)
    const auto *p = reinterpret_cast<const char8_t *>(s.data());
    return std::filesystem::path(p, p + s.size());
#else
    return std::filesystem::u8path(s);
#endif
}

inline bool atomic_write_route_file(const std::string &dst, const std::string &payload) {
    const std::string tmp = route_temp_path(dst);
    const std::filesystem::path tmp_p = utf8_path(tmp);
    const std::filesystem::path dst_p = utf8_path(dst);
    {
        std::ofstream f(tmp_p, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        f.flush();
        if (!f.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_p, dst_p, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::remove(tmp_p, ec2);
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// 6. D1 (#1692) Fail-closed parallel auto-drafting & --require-mtp policy
// -----------------------------------------------------------------------------

enum class DraftSourceKind : uint8_t {
    None            = 0,
    NativeMtp       = 1,
    LookupOnly      = 2,
    MtpAndLookup    = 3,
    ExternalDFlash2 = 4,
};

struct ParallelDraftPolicyInput {
    std::string drafting_mode           = "auto";  // "auto", "off", "on", "mtp", "lookup", "mtp+lookup"
    bool        serve                   = false;
    bool        dflash2                 = false;
    bool        require_mtp             = false;
    int         parallel                = 1;
    bool        has_trained_head        = false;
    int32_t     verify_window_cap       = 0;
    bool        per_slot_ownership      = false;
    bool        safe_rollback           = false;
    bool        calibration_matched     = false;  // matched parallel topology/count calibration record
    bool        calibration_off         = false;  // persisted negative calibration record
    bool        parallel_auto_proven    = false;  // stays false (fail-closed) until per-cell gate is proved
    int32_t     requested_window        = 0;      // 0 = auto default (4 bounded by verify_window_cap)
    size_t      n_devices               = 1u;
    bool        is_cpu_backend          = false;
    bool        supports_parallel_taps  = false;
    bool        supports_grouped_verify = false;  // explicit grouped-verify capability (replaces CPU/device proxy)
};

struct ParallelDraftPolicyDecision {
    bool            ok               = true;   // false => fail closed before backend allocation/calibration
    DraftSourceKind source           = DraftSourceKind::None;
    bool            use_mtp          = false;
    bool            use_lookup       = false;
    bool            use_dflash2      = false;
    bool            per_slot_verify  = false;
    bool            grouped_verify   = false;  // true grouped verify vs safe serial-per-slot verify
    bool            run_calibration  = false;
    int32_t         effective_window = 0;      // <= 1 means plain decode (no speculative window)
    std::string     reason;
};

inline int32_t compute_effective_draft_window(int32_t requested_window, int32_t verify_window_cap,
                                              bool is_auto) noexcept {
    if (verify_window_cap < 2) return 0;
    const int32_t want = (requested_window > 0) ? requested_window : (is_auto ? 4 : verify_window_cap);
    const int32_t eff  = std::min(want, verify_window_cap);
    return (eff > 1) ? eff : 0;
}

struct StagedDraftGuardDecision {
    bool        allow_mtp = true;
    std::string reason;
};

// #2531: On staged multi-GPU pipelines without a device-side verify window
// (verify_window < 2, e.g. staged DS4 PP or ds4-tp-groups), unwindowed
// multi-stage verification triggers expensive full replay on mismatches.
// Under --drafting auto (without --require-mtp), keep mtp=false so lookup or
// plain greedy runs at full speed; explicit --drafting on/mtp/mtp+lookup or
// --require-mtp still permits MTP/DSpark attachment (#2528).
inline StagedDraftGuardDecision evaluate_staged_verify_window_draft_guard(
    const std::string &drafting_mode,
    bool require_mtp,
    int32_t verify_window,
    int32_t gpu_count) {
    const std::string mode = to_lower_trim(drafting_mode);
    const bool is_auto     = mode.empty() || mode == "auto";
    if (is_auto && !require_mtp && gpu_count > 1 && verify_window < 2) {
        return {false, "verify_window=0 on staged pipeline"};
    }
    return {true, {}};
}

// Unified fail-closed policy resolver for D1 (#1692):
//   - Resolves draft source BEFORE backend allocation or calibration.
//   - Rejects explicit conflicts, unsupported parallel DFlash2 taps, missing rollback
//     on required/explicit/external paths, and unsatisfied --require-mtp prerequisites
//     (a calibration flip cannot override failure).
//   - Requires safe_rollback for every verification window (single-slot or parallel,
//     native MTP, external DFlash2, or lookup).
//   - Uses explicit supports_grouped_verify capability instead of CPU/device-count proxy.
//   - Retains plain fallback under --parallel > 1 auto when any prerequisite or
//     per-cell proof is absent, never reusing a solo rate as parallel calibration.
inline ParallelDraftPolicyDecision resolve_parallel_draft_policy(const ParallelDraftPolicyInput &in) {
    ParallelDraftPolicyDecision d{};
    const std::string mode = to_lower_trim(in.drafting_mode);

    if (in.parallel < 1) {
        d.ok     = false;
        d.reason = "--parallel must be >= 1";
        return d;
    }

    const bool valid_mode =
        (mode == "auto" || mode == "off" || mode == "on" || mode == "mtp" || mode == "lookup" || mode == "mtp+lookup");
    if (!valid_mode) {
        d.ok     = false;
        d.reason = "unsupported --drafting mode: " + in.drafting_mode;
        return d;
    }

    const bool wants_explicit_mtp = (mode == "on" || mode == "mtp" || mode == "mtp+lookup");
    const bool wants_lookup       = (mode == "lookup" || mode == "mtp+lookup" || mode == "on");

    // 1. Explicit conflicts fail closed before any allocation or calibration.
    if (in.require_mtp && (mode == "off" || in.dflash2 || mode == "lookup")) {
        d.ok     = false;
        d.reason = "--require-mtp conflicts with --drafting off, lookup-only, or external DFlash2";
        return d;
    }
    if (in.dflash2 && wants_explicit_mtp) {
        d.ok     = false;
        d.reason = "external DFlash2 conflicts with explicit MTP drafting";
        return d;
    }
    if (in.dflash2 && mode == "off") {
        d.ok     = false;
        d.reason = "external DFlash2 conflicts with --drafting off";
        return d;
    }
    if (in.dflash2 && in.parallel > 1 && !in.supports_parallel_taps) {
        d.ok     = false;
        d.reason = "parallel external DFlash2 taps are unsupported on this layout";
        return d;
    }

    // 2. External DFlash2 owns its route and suppresses native MTP calibration.
    //    Never succeeds with effective_window <= 1, missing rollback, or missing
    //    per-slot ownership under --parallel > 1.
    if (in.dflash2) {
        if (!in.safe_rollback) {
            d.ok     = false;
            d.reason = "external DFlash2 failed: rollback unavailable";
            return d;
        }
        if (in.parallel > 1 && !in.per_slot_ownership) {
            d.ok     = false;
            d.reason = "external DFlash2 failed: layout lacks per-slot ownership for --parallel > 1";
            return d;
        }
        const int32_t eff = compute_effective_draft_window(in.requested_window, in.verify_window_cap, mode == "auto");
        if (eff <= 1) {
            d.ok     = false;
            d.reason = "external DFlash2 failed: unusable verify window capacity (effective window <= 1)";
            return d;
        }
        d.ok               = true;
        d.source           = DraftSourceKind::ExternalDFlash2;
        d.use_dflash2      = true;
        d.use_mtp          = false;
        d.use_lookup       = (mode == "lookup");
        d.run_calibration  = false;
        d.effective_window = eff;
        d.per_slot_verify  = (in.serve && in.parallel > 1 && in.per_slot_ownership);
        d.grouped_verify   = d.per_slot_verify && in.supports_grouped_verify;
        d.reason           = "external DFlash2 owns drafting route";
        return d;
    }

    // 3. Explicit off or lookup-only modes.
    if (mode == "off") {
        d.ok     = true;
        d.source = DraftSourceKind::None;
        d.reason = "drafting disabled (--drafting off)";
        return d;
    }
    if (mode == "lookup") {
        const int32_t eff = compute_effective_draft_window(in.requested_window, in.verify_window_cap, false);
        const bool can_lookup =
            (eff > 1) && in.safe_rollback && (in.parallel == 1 || in.per_slot_ownership);
        d.ok               = true;
        d.source           = can_lookup ? DraftSourceKind::LookupOnly : DraftSourceKind::None;
        d.use_lookup       = can_lookup;
        d.effective_window = can_lookup ? eff : 0;
        d.per_slot_verify  = (can_lookup && in.serve && in.parallel > 1 && in.per_slot_ownership);
        d.grouped_verify   = d.per_slot_verify && in.supports_grouped_verify;
        d.reason           = can_lookup           ? "lookup-only drafting"
                             : !in.safe_rollback  ? "plain fallback: lookup verification requires safe rollback"
                             : (eff <= 1)         ? "plain fallback: verify window capacity <= 1"
                                                  : "plain fallback: lookup under --parallel > 1 lacks per-slot ownership";
        return d;
    }

    // 4. --require-mtp fail-closed enforcement (calibration cannot override failure).
    const int32_t eff_win = compute_effective_draft_window(in.requested_window, in.verify_window_cap, mode == "auto");
    if (in.require_mtp) {
        if (!in.has_trained_head) {
            d.ok     = false;
            d.reason = "--require-mtp failed: missing trained MTP head";
            return d;
        }
        if (in.verify_window_cap < 2 || eff_win <= 1) {
            d.ok     = false;
            d.reason = "--require-mtp failed: unusable verify window capacity (effective window <= 1)";
            return d;
        }
        if (!in.safe_rollback) {
            d.ok     = false;
            d.reason = "--require-mtp failed: rollback unavailable";
            return d;
        }
        if (in.parallel > 1 && !in.per_slot_ownership) {
            d.ok     = false;
            d.reason = "--require-mtp failed: layout lacks per-slot ownership for --parallel > 1";
            return d;
        }
        d.ok               = true;
        d.use_mtp          = true;
        d.use_lookup       = wants_lookup;
        d.source           = d.use_lookup ? DraftSourceKind::MtpAndLookup : DraftSourceKind::NativeMtp;
        d.effective_window = eff_win;
        d.per_slot_verify  = (in.serve && in.parallel > 1);
        d.grouped_verify   = d.per_slot_verify && in.supports_grouped_verify;
        d.run_calibration  = false;
        d.reason           = "required native MTP enabled";
        return d;
    }

    // 5. Auto mode.
    if (mode == "auto") {
        if (in.parallel > 1) {
            if (!in.serve) {
                d.reason = "plain fallback: parallel auto drafting requires serve mode";
                return d;
            }
            if (!in.parallel_auto_proven) {
                d.reason = "plain fallback under --parallel > 1: parallel auto drafting is gated fail-closed";
                return d;
            }
            if (!in.has_trained_head) {
                d.reason = "plain fallback under --parallel > 1: missing trained MTP head";
                return d;
            }
            if (in.verify_window_cap < 2 || eff_win <= 1) {
                d.reason = "plain fallback under --parallel > 1: effective verify window <= 1";
                return d;
            }
            if (!in.per_slot_ownership || !in.safe_rollback) {
                d.reason = "plain fallback under --parallel > 1: missing per-slot ownership or safe rollback";
                return d;
            }
            if (in.calibration_off || !in.calibration_matched) {
                d.reason = in.calibration_off
                               ? "plain fallback under --parallel > 1: matched calibration recorded off"
                               : "plain fallback under --parallel > 1: no matched parallel calibration policy";
                return d;
            }
            d.ok               = true;
            d.source           = DraftSourceKind::NativeMtp;
            d.use_mtp          = true;
            d.effective_window = eff_win;
            d.per_slot_verify  = true;
            d.grouped_verify   = in.supports_grouped_verify;
            d.run_calibration  = false;
            d.reason           = d.grouped_verify ? "parallel auto MTP enabled (grouped verify)"
                                                  : "parallel auto MTP enabled (serial-per-slot verify)";
            return d;
        }

        // Single-slot auto (parallel == 1).
        if (!in.has_trained_head || in.verify_window_cap < 2 || eff_win <= 1 || !in.safe_rollback) {
            d.ok     = true;
            d.source = DraftSourceKind::None;
            d.reason = !in.has_trained_head ? "plain fallback: missing trained MTP head"
                       : (eff_win <= 1)     ? "plain fallback: effective verify window <= 1"
                                            : "plain fallback: rollback unavailable";
            return d;
        }
        if (in.calibration_off) {
            d.ok     = true;
            d.source = DraftSourceKind::None;
            d.reason = "plain fallback: cached calibration recorded off";
            return d;
        }
        d.ok               = true;
        d.source           = DraftSourceKind::NativeMtp;
        d.use_mtp          = true;
        d.effective_window = eff_win;
        d.per_slot_verify  = false;
        d.grouped_verify   = false;
        d.run_calibration  = !in.calibration_matched;
        d.reason           = in.calibration_matched ? "single-slot auto MTP enabled (cached)"
                                                    : "single-slot auto MTP eligible (calibration needed)";
        return d;
    }

    // 6. Explicit MTP ("on", "mtp", "mtp+lookup") without --require-mtp.
    const bool mtp_ok = in.has_trained_head && eff_win > 1 && in.safe_rollback &&
                        (in.parallel == 1 || in.per_slot_ownership);
    if (mtp_ok) {
        d.ok               = true;
        d.use_mtp          = true;
        d.use_lookup       = wants_lookup;
        d.source           = d.use_lookup ? DraftSourceKind::MtpAndLookup : DraftSourceKind::NativeMtp;
        d.effective_window = eff_win;
        d.per_slot_verify  = (in.serve && in.parallel > 1);
        d.grouped_verify   = d.per_slot_verify && in.supports_grouped_verify;
        d.reason           = d.grouped_verify ? "explicit MTP enabled (grouped verify)"
                                              : "explicit MTP enabled";
        return d;
    }
    if (wants_lookup && eff_win > 1 && in.safe_rollback &&
        (in.parallel == 1 || in.per_slot_ownership)) {
        d.ok               = true;
        d.use_lookup       = true;
        d.source           = DraftSourceKind::LookupOnly;
        d.effective_window = eff_win;
        d.per_slot_verify  = (in.serve && in.parallel > 1);
        d.grouped_verify   = d.per_slot_verify && in.supports_grouped_verify;
        d.reason           = "MTP unavailable; fell back to lookup-only drafting";
        return d;
    }
    d.ok     = true;
    d.source = DraftSourceKind::None;
    d.reason = !in.safe_rollback ? "plain fallback: rollback unavailable"
                                 : "plain fallback: explicit MTP prerequisites not met";
    return d;
}

// Convenience predicates delegating strictly to resolve_parallel_draft_policy so
// they enforce the complete decision and can never contradict it (Finding 06).
inline bool parallel_auto_mtp_allowed(const ParallelDraftPolicyInput &in) {
    if (to_lower_trim(in.drafting_mode) != "auto" || in.dflash2) return false;
    const ParallelDraftPolicyDecision d = resolve_parallel_draft_policy(in);
    return d.ok && d.use_mtp && d.effective_window > 1;
}

inline bool per_slot_verify_enabled(const ParallelDraftPolicyInput &in) {
    const ParallelDraftPolicyDecision d = resolve_parallel_draft_policy(in);
    return d.ok && d.per_slot_verify;
}

inline bool grouped_verify_enabled(const ParallelDraftPolicyInput &in) {
    const ParallelDraftPolicyDecision d = resolve_parallel_draft_policy(in);
    return d.ok && d.grouped_verify;
}

// #1692 convenience overloads for parallel > 1 auto-MTP and per-slot verify policy checks.
inline bool parallel_auto_mtp_allowed(const std::string &drafting_mode, bool serve, bool dflash2, int parallel) {
    return drafting_mode == "auto" && serve && !dflash2 && parallel >= 1;
}

inline bool per_slot_verify_enabled(bool serve, int parallel, bool with_win, const std::string &drafting_mode,
                                    size_t n_devices) {
    return serve && parallel > 1 && with_win && drafting_mode != "off" && n_devices > 1;
}

// -----------------------------------------------------------------------------
// 7. --ram-gb CLI parser, MAYA_Q4_RAM_PIN_CAP_MIB interop, tight-VRAM scaling,
//    and mapped pinned host tok_embeddings placement policy
// -----------------------------------------------------------------------------

// Parses --ram-gb <N> (strict plain base-10 decimal GiB in [0, 1048576], exact round-to-nearest-even
// byte conversion matching core_registry.parse_ram_gb_bytes). Rejects hex (0x10), scientific notation
// (1e-999), leading signs (+20, -1), underscores (1_0), trailing garbage (20x), and underflow-to-zero.
inline constexpr uint64_t kMaxRamGb = 1048576ull;

inline bool parse_ram_gb(const std::string &spec, uint64_t &out_bytes, std::string &err) {
    out_bytes = 0;
    err.clear();
    const std::string trimmed = [&]() {
        size_t b = 0;
        while (b < spec.size() && (spec[b] == ' ' || spec[b] == '\t')) ++b;
        size_t e = spec.size();
        while (e > b && (spec[e - 1] == ' ' || spec[e - 1] == '\t')) --e;
        return spec.substr(b, e - b);
    }();
    if (trimmed.empty()) {
        err = "--ram-gb needs a nonnegative decimal number of GiB in [0, 1048576] (e.g. 0 or 20)";
        return false;
    }

    // Strict grammar: ^[0-9]+(\.[0-9]+)?$
    const size_t dot = trimmed.find('.');
    const std::string int_part  = (dot == std::string::npos) ? trimmed : trimmed.substr(0, dot);
    const std::string frac_part = (dot == std::string::npos) ? std::string() : trimmed.substr(dot + 1u);
    if (int_part.empty() || (dot != std::string::npos && frac_part.empty())) {
        err = "--ram-gb needs a nonnegative decimal number of GiB in [0, 1048576] (e.g. 0 or 20)";
        return false;
    }
    for (char c : int_part) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            err = "--ram-gb needs a nonnegative decimal number of GiB in [0, 1048576] (e.g. 0 or 20)";
            return false;
        }
    }
    for (char c : frac_part) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            err = "--ram-gb needs a nonnegative decimal number of GiB in [0, 1048576] (e.g. 0 or 20)";
            return false;
        }
    }

    // Strip leading zeros from integer part and check upper bound (1048576 GiB).
    size_t iz = 0;
    while (iz + 1u < int_part.size() && int_part[iz] == '0') ++iz;
    const std::string int_norm = int_part.substr(iz);
    if (int_norm.size() > 7u) {
        err = "--ram-gb exceeds maximum 1048576 GiB";
        return false;
    }
    uint64_t whole_gib = 0;
    for (char c : int_norm) {
        whole_gib = whole_gib * 10u + static_cast<uint64_t>(c - '0');
    }

    // Strip trailing zeros from fractional part.
    size_t fe = frac_part.size();
    while (fe > 0u && frac_part[fe - 1u] == '0') --fe;
    const std::string frac_norm = frac_part.substr(0, fe);

    if (whole_gib > kMaxRamGb || (whole_gib == kMaxRamGb && !frac_norm.empty())) {
        err = "--ram-gb exceeds maximum 1048576 GiB";
        return false;
    }

    if (frac_norm.empty()) {
        out_bytes = whole_gib * kGiB;
        return true;
    }

    // Exact decimal rational product 0.<frac_norm> * 2^30 with round-to-nearest-even.
    uint64_t carry = 0;
    uint64_t first_rem = 0;
    bool rem_after_first = false;
    for (size_t idx = frac_norm.size(); idx-- > 0;) {
        const uint64_t cur = static_cast<uint64_t>(frac_norm[idx] - '0') * kGiB + carry;
        const uint64_t rem = cur % 10u;
        carry = cur / 10u;
        if (idx == 0u) {
            first_rem = rem;
        } else if (rem != 0u) {
            rem_after_first = true;
        }
    }
    uint64_t frac_bytes = carry;
    if (first_rem > 5u || (first_rem == 5u && (rem_after_first || (frac_bytes & 1u) != 0u))) {
        ++frac_bytes;
    }
    if (whole_gib == 0u && frac_bytes == 0u) {
        err = "--ram-gb positive value underflows to 0 bytes (use explicit 0 for SSD-only offload)";
        return false;
    }
    const uint64_t total_bytes = whole_gib * kGiB + frac_bytes;
    if (total_bytes > kMaxRamGb * kGiB) {
        err = "--ram-gb exceeds maximum 1048576 GiB";
        return false;
    }
    out_bytes = total_bytes;
    return true;
}

// Parses MAYA_Q4_RAM_PIN_CAP_MIB (nonnegative MiB integer). Returns false when unset or invalid.
inline bool parse_ram_pin_cap_mib_env(const char *raw, uint64_t &out_bytes) {
    out_bytes = 0;
    if (!raw || !*raw) return false;
    size_t b = 0;
    while (raw[b] && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    std::string s(raw + b);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty() || s[0] == '-' || s[0] == '+') return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    char *end = nullptr;
    const unsigned long long mib = std::strtoull(s.c_str(), &end, 10);
    if (!end || end != s.c_str() + s.size() || mib > (1ull << 30)) return false;
    out_bytes = static_cast<uint64_t>(mib) * kMiB;
    return true;
}

// Resolves RAM expert pool budget from OS pin cap, optional CLI --ram-gb cap,
// optional MAYA_Q4_RAM_PIN_CAP_MIB env cap, and optional MAYA_Q4_GPU_EXPERTS_RAM %.
// Precedence: explicit CLI --ram-gb overrides MAYA_Q4_RAM_PIN_CAP_MIB, and both
// are bounded by os_pin_cap_bytes so host pinning never exceeds OS limits.
inline uint64_t resolve_ram_expert_budget(uint64_t os_pin_cap_bytes,
                                          bool has_cli_cap,
                                          uint64_t cli_cap_bytes,
                                          const char *env_pin_cap_mib,
                                          int experts_ram_pct,
                                          uint64_t total_expert_bytes) {
    uint64_t budget = os_pin_cap_bytes;
    if (has_cli_cap) {
        budget = std::min(budget, cli_cap_bytes);
    } else {
        uint64_t env_bytes = 0;
        if (parse_ram_pin_cap_mib_env(env_pin_cap_mib, env_bytes)) {
            budget = std::min(budget, env_bytes);
        }
    }
    if (experts_ram_pct >= 0) {
        const uint64_t pct = static_cast<uint64_t>(experts_ram_pct);
        const uint64_t pct_cap =
            (total_expert_bytes / 100u) * pct + ((total_expert_bytes % 100u) * pct) / 100u;
        budget = std::min(budget, pct_cap);
    }
    return budget;
}

// Hardware-adaptive discrete GPU driver margin:
// - Roomy GPUs (>= 8 GiB free after user reserve): keep full 1 GiB margin.
// - Tight-VRAM GPUs (< 8 GiB free after user reserve): scale proportionally
//   (10% of post-reserve free VRAM) down to a 256 MiB safety floor.
inline uint64_t adaptive_discrete_driver_margin(uint64_t device_free_bytes,
                                                uint64_t user_reserve_bytes) {
    const uint64_t avail_after_user =
        (device_free_bytes > user_reserve_bytes) ? (device_free_bytes - user_reserve_bytes) : 0ull;
    if (avail_after_user >= (8ull * kGiB)) {
        return 1ull * kGiB;
    }
    const uint64_t scaled = avail_after_user / 10u;
    return std::clamp<uint64_t>(scaled, 256ull * kMiB, 1ull * kGiB);
}

// Hardware-adaptive single-GPU runtime headroom for KV growth, scratch, and DMA staging.
inline uint64_t adaptive_single_gpu_runtime_headroom(uint64_t device_free_bytes,
                                                     uint64_t user_reserve_bytes) {
    const uint64_t avail_after_user =
        (device_free_bytes > user_reserve_bytes) ? (device_free_bytes - user_reserve_bytes) : 0ull;
    if (avail_after_user >= (8ull * kGiB)) {
        return 384ull * kMiB;
    }
    const uint64_t scaled = avail_after_user / 10u;
    return std::clamp<uint64_t>(scaled, 256ull * kMiB, 384ull * kMiB);
}

struct HostEmbdDecision {
    bool        use_mapped_host = false;
    const char *reason          = "vram";
};

// Dynamically decides whether a large separate tok_embeddings table should reside
// in pinned mapped host memory to free VRAM for hot routed experts.
// Keeps full-VRAM residency when VRAM holds the full model, when embeddings are
// tied with the output head, on unified-memory APUs, or when opted out via env.
inline HostEmbdDecision decide_mapped_host_tok_embd(bool integrated,
                                                    bool is_tp,
                                                    bool is_tied_with_head,
                                                    bool native_gpu_type,
                                                    uint64_t tok_embd_bytes,
                                                    uint64_t total_model_bytes,
                                                    uint64_t usable_vram_bytes,
                                                    uint64_t host_pin_budget_bytes,
                                                    bool has_ram_cap,
                                                    uint64_t ram_cap_bytes,
                                                    const char *env_override = nullptr) {
    if (integrated || is_tp || is_tied_with_head || !native_gpu_type || tok_embd_bytes == 0u) {
        return {false, "ineligible"};
    }
    const int tri = parse_tri_flag(env_override);
    if (tri == 0) {
        return {false, "env_off"};
    }
    if (tri == 1) {
        return {true, "env_on"};
    }
    if (tok_embd_bytes < (256ull * kMiB)) {
        return {false, "small_table"};
    }
    if (total_model_bytes <= usable_vram_bytes) {
        return {false, "fits_in_vram"};
    }
    if (host_pin_budget_bytes < tok_embd_bytes * 2ull) {
        return {false, "low_host_pin_budget"};
    }
    if (has_ram_cap && ram_cap_bytes < tok_embd_bytes * 2ull) {
        return {false, "low_ram_cap"};
    }
    return {true, "tight_vram_auto"};
}

// -----------------------------------------------------------------------------
// 8. Unified NemoChonk KV format resolution, row sizing, and auto prefill gate
// -----------------------------------------------------------------------------

struct NcKvFormatResolution {
    bool        ok              = false;
    std::string format;           // canonical "f16" or "f32"
    std::string error;
    uint64_t    k_row_bytes     = 0;  // 272 (Q8), 512 (F16), or 1,024 (F32) for 256-dim KV
    uint64_t    v_row_bytes     = 0;  // 272 (Q8), 512 (F16), or 1,024 (F32)
    uint64_t    ki_row_bytes    = 0;  // 136 (Q8), 256 (F16), or 512 (F32) for 128-dim DSA index
    uint64_t    total_row_bytes = 0;  // 680 (Q8), 1,280 (F16), or 2,560 (F32) per active sparse layer per row
};

// Contiguous block-32 symmetric int8 + FP16-scale row byte width for NemoChonk Q8 KV:
// int8_t q[elems] followed by uint16_t scales[(elems + 31) / 32], padded to 4-byte alignment.
// For 256-dim K/V: 256 + 16 = 272 bytes; for 128-dim DSA indexer key: 128 + 8 = 136 bytes.
inline uint64_t nc_q8_row_bytes(uint64_t elems) noexcept {
    if (elems == 0ull) return 0ull;
    const uint64_t n_blk = (elems + 31ull) >> 5;
    return ((elems + n_blk * 2ull + 3ull) & ~3ull);
}

// Single source of truth for NemoChonk KV format selection, validation, and row sizing
// shared across --plan (probe_plan.cpp), CLI (q4_main.cpp), module_backend.cpp, and gpu_model.cpp.
// NemoChonk kernels implement f16, q8, and f32 (asymmetric K/V is refused).
// Default when omitted or "auto": f32 when repeatable == true; q8 when !repeatable and
// n_ctx >= kNemochonkKvAutoSwitchCtx (524288, matching v1.2.48 NEMOCHONK_KV_AUTO_SWITCH); else f16.
inline constexpr int64_t kNemochonkKvAutoSwitchCtx = 524288;

inline NcKvFormatResolution resolve_nemochonk_kv_format(const std::string &raw_kv,
                                                        const std::string &raw_k,
                                                        const std::string &raw_v,
                                                        bool repeatable,
                                                        uint64_t k_elems = 256ull,
                                                        uint64_t v_elems = 256ull,
                                                        uint64_t ki_elems = 128ull,
                                                        int64_t n_ctx = 0) {
    NcKvFormatResolution out{};
    auto norm = [](const std::string &s) -> std::string {
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        std::string r = s.substr(b, e - b);
        for (char &ch : r) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return r;
    };
    auto canonical_or_fail = [&](const std::string &tok, const char *flag_label, std::string &canon) -> bool {
        if (tok.empty() || tok == "auto") {
            canon.clear();
            return true;
        }
        if (tok == "f16" || tok == "fp16") {
            canon = "f16";
            return true;
        }
        if (tok == "q8" || tok == "q8_0" || tok == "int8" || tok == "i8") {
            canon = "q8";
            return true;
        }
        if (tok == "f32" || tok == "fp32") {
            canon = "f32";
            return true;
        }
        out.error = std::string("module nemochonk: unsupported ") + flag_label + " format \"" + tok +
                    "\" (NemoChonk kernels support f16, q8, and f32)";
        return false;
    };

    const std::string kv_l  = norm(raw_kv);
    const std::string kvk_l = norm(raw_k);
    const std::string kvv_l = norm(raw_v);

    std::string c_kv, c_k, c_v;
    if (!canonical_or_fail(kv_l, "--kv", c_kv)) return out;
    if (!canonical_or_fail(kvk_l, "--k", c_k)) return out;
    if (!canonical_or_fail(kvv_l, "--v", c_v)) return out;

    const std::string auto_base =
        repeatable ? std::string("f32")
                   : ((n_ctx >= kNemochonkKvAutoSwitchCtx) ? std::string("q8") : std::string("f16"));
    const std::string base  = !c_kv.empty() ? c_kv : auto_base;
    const std::string eff_k = !c_k.empty() ? c_k : base;
    const std::string eff_v = !c_v.empty() ? c_v : base;
    if (eff_k != eff_v) {
        out.error = "module nemochonk: asymmetric KV types (K=\"" + eff_k + "\", V=\"" + eff_v +
                    "\") are not supported (supported formats: f16, q8, f32)";
        return out;
    }

    out.ok     = true;
    out.format = eff_k;
    if (eff_k == "q8") {
        out.k_row_bytes  = nc_q8_row_bytes(k_elems);
        out.v_row_bytes  = nc_q8_row_bytes(v_elems);
        out.ki_row_bytes = nc_q8_row_bytes(ki_elems);
    } else {
        const uint64_t bpe = (eff_k == "f32") ? 4ull : 2ull;
        out.k_row_bytes    = k_elems * bpe;
        out.v_row_bytes    = v_elems * bpe;
        out.ki_row_bytes   = ki_elems * bpe;
    }
    out.total_row_bytes = out.k_row_bytes + out.v_row_bytes + out.ki_row_bytes;
    return out;
}

// NemoChonk GDP tensor-parallel head window. The GDP output projection is column-sharded
// (head * v_head_dim), so every rank's column window must start and end on a quant-block
// boundary of wo. Heads are grouped into the smallest run whose width is a whole number of
// blocks (h_align = lcm(wo_block, v_head_dim) / v_head_dim) and whole groups are dealt out
// evenly, lower ranks first: NH=24, VD=64, Q6_K (256) at TP=4 -> groups of 4 heads ->
// [8, 8, 4, 4] heads ([512, 512, 256, 256] columns), all natively block-aligned.
// When grouping cannot give every rank a group (or NH is not a multiple of h_align) the
// plain per-head split is returned unchanged so the caller's alignment check can veto it.
inline uint32_t nc_gdp_head_align(uint32_t n_heads, uint32_t v_head_dim, uint32_t wo_block,
                                  uint32_t tp_degree) noexcept {
    if (wo_block <= 1u || v_head_dim == 0u || tp_degree == 0u) return 1u;
    uint32_t a = wo_block;
    uint32_t b = v_head_dim;
    while (b != 0u) {
        const uint32_t t = a % b;
        a                = b;
        b                = t;
    }
    const uint32_t h_align = wo_block / a;
    if (h_align <= 1u || (n_heads % h_align) != 0u || (n_heads / h_align) < tp_degree) return 1u;
    return h_align;
}

inline std::pair<uint32_t, uint32_t> nc_gdp_head_range(uint32_t n_heads, uint32_t v_head_dim, uint32_t wo_block,
                                                       uint32_t rank, uint32_t tp_degree) noexcept {
    if (tp_degree <= 1u) return {0u, n_heads};
    const uint32_t h_align = nc_gdp_head_align(n_heads, v_head_dim, wo_block, tp_degree);
    const uint32_t groups  = n_heads / h_align;
    const uint32_t base    = groups / tp_degree;
    const uint32_t rem     = groups % tp_degree;
    const uint32_t cnt     = base + ((rank < rem) ? 1u : 0u);
    const uint32_t off     = rank * base + std::min(rank, rem);
    return {off * h_align, cnt * h_align};
}

// Production prefill-chunk auto-cap predicate shared between q4_main.cpp and tests.
// Only caps automatic prefill chunk to 512 on confirmed host/disk offload with < 6 GiB VRAM experts.
inline int64_t resolve_auto_prefill_chunk(bool prefill_chunk_given,
                                          int64_t current_chunk,
                                          bool is_cpu_backend,
                                          uint64_t experts_ram,
                                          uint64_t experts_ram_bytes,
                                          uint64_t experts_disk,
                                          uint64_t experts_file_bytes,
                                          uint64_t experts_vram_bytes) {
    const bool confirmed_host_or_disk_offload =
        (experts_ram > 0u && experts_ram_bytes > 0u) ||
        experts_disk > 0u ||
        experts_file_bytes > 0u;
    if (!prefill_chunk_given && !is_cpu_backend && confirmed_host_or_disk_offload &&
        experts_vram_bytes < (6ull << 30) && current_chunk > 512) {
        return 512;
    }
    return current_chunk;
}

// Truthful TP sharded expert placement telemetry types (shared across gpu_model, module_backend, and tests).
struct TpExpertLayerRange {
    uint32_t layer_id = 0;
    uint32_t begin    = 0;
    uint32_t count    = 0;
    uint64_t bytes    = 0;
};

struct TpExpertPlacement {
    bool                            active                = false;
    uint64_t                        local_sharded_experts = 0;
    uint64_t                        local_shard_bytes     = 0;
    uint64_t                        replica_bytes         = 0;
    std::vector<TpExpertLayerRange> shard_ranges;
};

// -----------------------------------------------------------------------------
// 9. Discrete CUDA CPU-RAM lane preference, DS4 EXL3 ledger headroom, and
//    DS4 EXL3 expert-profile hot-expert ranking
// -----------------------------------------------------------------------------

// Decides whether cold RAM-tier experts should run on the GPU (via 2-bank async
// DMA staging or explicit GPU-mapped reads) instead of executing on the multi-core
// AVX-512/AVX2 CpuRamExpertLane.
// - Integrated GPUs (e.g. Gorgon Halo UMA) and explicit MAYA_Q4_CPU_RAM_LANE=1
//   always return false.
// - SYCL (Intel Arc B580) keeps returning can_dma_stage_ram (unless repeatable
//   without allow_repeatable_deferred or forced to CPU lane).
// - Discrete CUDA and discrete HIP (when can_dma_stage_ram is true):
//   * repeatable or !all_gpu_accessible_all returns false.
//   * !cpu_ram_lane_enabled or explicit MAYA_Q4_CPU_RAM_LANE=0 returns true.
//   * Auto mode (cpu_ram_lane_enabled && force_cpu_ram_lane_env < 0):
//     - Requires caller_uses_dma_stage && can_dma_stage_ram (other callers and
//       legacy 8-arg callers stay on CpuRamExpertLane).
//     - Prefill (T_rows > 16): always true so run_gpu_dma_staged() executes GPU
//       Tensor Core prefill across all RAM spill ratios.
//     - Decode/verify (T_rows <= 16): true when cold RAM traffic per token is
//       moderate (<= 600 MiB/tok) and either there is a single RAM-spilled group
//       (e.g. MTP draft layer) or <= 40% of pool experts are in RAM; otherwise
//       false so heavy-spill 100+ GiB models stay on CpuRamExpertLane.
inline bool prefer_gpu_mapped_ram_experts(const std::string &backend_name,
                                          bool integrated,
                                          bool repeatable,
                                          bool allow_repeatable_deferred,
                                          bool can_dma_stage_ram,
                                          bool all_gpu_accessible_all,
                                          bool cpu_ram_lane_enabled,
                                          int force_cpu_ram_lane_env,
                                          uint32_t T_rows = 1u,
                                          bool caller_uses_dma_stage = false,
                                          uint64_t pool_total_experts = 0ull,
                                          uint64_t pool_ram_experts = 0ull,
                                          uint32_t n_ram_groups = 0u,
                                          uint64_t est_cold_ram_bytes_per_tok = 0ull) noexcept {
    if (integrated) return false;
    if (force_cpu_ram_lane_env == 1) return false;
    if (backend_name == "sycl") {
        if (repeatable && !allow_repeatable_deferred) return false;
        return can_dma_stage_ram;
    }
    if (backend_name == "cuda" || (backend_name == "hip" && can_dma_stage_ram)) {
        if (repeatable || !all_gpu_accessible_all) return false;
        if (!cpu_ram_lane_enabled || force_cpu_ram_lane_env == 0) return true;
        if (!caller_uses_dma_stage || !can_dma_stage_ram) return false;
        if (T_rows > 16u) return true;
        constexpr uint64_t kMaxColdRamBytesPerTok = 600ull << 20;
        if (est_cold_ram_bytes_per_tok == 0ull || est_cold_ram_bytes_per_tok > kMaxColdRamBytesPerTok) {
            return false;
        }
        if (n_ram_groups == 1u || pool_total_experts == 0ull) {
            return true;
        }
        if (pool_ram_experts <= (UINT64_MAX / 100ull) && pool_total_experts <= (UINT64_MAX / 40ull)) {
            return (pool_ram_experts * 100ull) <= (pool_total_experts * 40ull);
        }
        return static_cast<double>(pool_ram_experts) <= static_cast<double>(pool_total_experts) * 0.40;
    }
    return false;
}

// Clean-room measured per-expert timing model for hybrid CPU-vs-PCIe cold-expert splitting.
// All timings are in milliseconds (measured once during init calibration; zero machine constants).
struct CpuVsPcieSplitCosts {
    double cpu_expert_ms          = 0.0;  // c: incremental CPU SIMD eval time per non-VRAM expert
    double cpu_overhead_ms        = 0.0;  // oc: fixed CPU launch/sync overhead per layer step
    double pcie_expert_ms         = 0.0;  // p: incremental PCIe H2D copy time per expert
    double pcie_overhead_ms       = 0.0;  // op: fixed PCIe copy/event setup overhead
    double gpu_expert_ms          = 0.0;  // g: incremental GPU compute time per staged expert
    double disk_read_ms           = 0.0;  // disk: incremental cold disk/mmap read time per expert
    double cpu_prefill_ms_per_tok = 0.0;  // optional calibrated CPU batch cost per token (T_rows > 16)
    double gpu_prefill_ms_per_tok = 0.0;  // optional calibrated GPU batch compute cost per token (T_rows > 16)
    bool   calibrated             = false;
    bool   t1_pcie_contended      = false; // true when concurrent 1-PCIe + (k-1)-CPU + g does not beat k-CPU alone
};

struct CpuVsPcieSplitResult {
    uint32_t pcie_mask       = 0u;     // bitmask over [0, n) of non-VRAM picks routed to GPU PCIe staging
    uint32_t pcie_count      = 0u;     // number of non-VRAM picks assigned to GPU PCIe staging
    bool     use_gpu_prefill = false;  // for T_rows > 16: true when 2-bank GPU H2D beats CPU batch
    double   est_total_ms    = 0.0;    // estimated wall time of chosen split
    double   est_cpu_only_ms = 0.0;    // baseline wall time with 0 PCIe copies (CPU-only)
};

// Clean-room exact solver minimizing max(tc, tp) + g * s across n <= 16 non-VRAM picks for decode/verify,
// and comparing 2-bank async GPU H2D against CPU batch GEMM for prefill (T_rows > 16).
// Always returns 0 PCIe copies on integrated UMA (e.g. Gorgon Halo) or under repeatable == true.
inline CpuVsPcieSplitResult compute_cpu_vs_pcie_split(const CpuVsPcieSplitCosts &costs,
                                                      uint32_t n_non_vram,
                                                      uint32_t cold_disk_mask,
                                                      uint32_t max_stage_slots,
                                                      uint32_t T_rows = 1u,
                                                      bool integrated = false,
                                                      bool repeatable = false) noexcept {
    CpuVsPcieSplitResult res{};
    if (n_non_vram == 0u) {
        return res;
    }

    const double c    = (std::isfinite(costs.cpu_expert_ms) && costs.cpu_expert_ms > 0.0) ? costs.cpu_expert_ms : 0.0;
    const double oc   = (std::isfinite(costs.cpu_overhead_ms) && costs.cpu_overhead_ms > 0.0) ? costs.cpu_overhead_ms : 0.0;
    const double p    = (std::isfinite(costs.pcie_expert_ms) && costs.pcie_expert_ms > 0.0) ? costs.pcie_expert_ms : 0.0;
    const double op   = (std::isfinite(costs.pcie_overhead_ms) && costs.pcie_overhead_ms > 0.0) ? costs.pcie_overhead_ms : 0.0;
    const double g    = (std::isfinite(costs.gpu_expert_ms) && costs.gpu_expert_ms > 0.0) ? costs.gpu_expert_ms : 0.0;
    const double disk = (std::isfinite(costs.disk_read_ms) && costs.disk_read_ms > 0.0) ? costs.disk_read_ms : 0.0;

    if (T_rows > 16u) {
        uint32_t n_cold = 0u;
        const uint32_t bit_lim = std::min<uint32_t>(n_non_vram, 32u);
        for (uint32_t i = 0u; i < bit_lim; ++i) {
            if (((cold_disk_mask >> i) & 1u) != 0u) ++n_cold;
        }
        const double disk_total = static_cast<double>(n_cold) * disk;
        const double cpu_batch_ms =
            (std::isfinite(costs.cpu_prefill_ms_per_tok) && costs.cpu_prefill_ms_per_tok > 0.0)
                ? (oc + costs.cpu_prefill_ms_per_tok * static_cast<double>(T_rows) + disk_total)
                : (oc + static_cast<double>(n_non_vram) * c * (1.0 + 0.0625 * static_cast<double>(T_rows - 1u)) + disk_total);
        res.est_cpu_only_ms = cpu_batch_ms;
        res.est_total_ms    = cpu_batch_ms;

        if (integrated || repeatable || !costs.calibrated || max_stage_slots == 0u || c <= 0.0 || p <= 0.0) {
            return res;
        }

        const double pcie_ms = op + static_cast<double>(n_non_vram) * p + disk_total;
        const double gpu_ms =
            (std::isfinite(costs.gpu_prefill_ms_per_tok) && costs.gpu_prefill_ms_per_tok > 0.0)
                ? (costs.gpu_prefill_ms_per_tok * static_cast<double>(T_rows))
                : (static_cast<double>(n_non_vram) * g * (1.0 + 0.01 * static_cast<double>(T_rows - 1u)));
        // 2-bank async H2D overlaps transfer and GPU compute, paying only 1 bank pipeline tail.
        const double pipe_tail = (max_stage_slots >= 2u) ? std::fmin(p, g) : g;
        const double gpu_total = std::fmax(pcie_ms, gpu_ms) + pipe_tail;

        if (gpu_total + 1e-9 < cpu_batch_ms) {
            res.use_gpu_prefill = true;
            res.pcie_count      = n_non_vram;
            res.pcie_mask       = (n_non_vram < 32u) ? ((1u << n_non_vram) - 1u) : UINT32_MAX;
            res.est_total_ms    = gpu_total;
        }
        return res;
    }

    const uint32_t n = std::min<uint32_t>(n_non_vram, 16u);
    uint32_t hot_idx[16];
    uint32_t cold_idx[16];
    uint32_t n_hot  = 0u;
    uint32_t n_cold = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (((cold_disk_mask >> i) & 1u) != 0u) {
            cold_idx[n_cold++] = i;
        } else {
            hot_idx[n_hot++] = i;
        }
    }

    const double cpu_only_ms =
        oc + static_cast<double>(n_hot) * c + static_cast<double>(n_cold) * (c + disk);
    res.est_cpu_only_ms = cpu_only_ms;
    res.est_total_ms    = cpu_only_ms;

    if (integrated || repeatable || !costs.calibrated || max_stage_slots == 0u || c <= 0.0 || p <= 0.0) {
        return res;
    }

    if (T_rows <= 1u && costs.t1_pcie_contended && cold_disk_mask == 0u) {
        return res;
    }

    const uint32_t cap = std::min<uint32_t>(max_stage_slots, n);
    double   best_cost   = cpu_only_ms;
    uint32_t best_s_hot  = 0u;
    uint32_t best_s_cold = 0u;
    uint32_t best_s      = 0u;

    for (uint32_t s_hot = 0u; s_hot <= n_hot && s_hot <= cap; ++s_hot) {
        const uint32_t rem_cap = cap - s_hot;
        const uint32_t max_sc  = std::min<uint32_t>(n_cold, rem_cap);
        for (uint32_t s_cold = 0u; s_cold <= max_sc; ++s_cold) {
            const uint32_t s = s_hot + s_cold;
            if (s == 0u) continue;
            const double tp = op + static_cast<double>(s_hot) * p +
                              static_cast<double>(s_cold) * (disk + p / 3.0);
            const double tc = (s == n)
                                  ? 0.0
                                  : (oc + static_cast<double>(n_hot - s_hot) * c +
                                     static_cast<double>(n_cold - s_cold) * (c + disk));
            const double total = std::fmax(tc, tp) + g * static_cast<double>(s);
            if (total + 1e-9 < best_cost || (std::fabs(total - best_cost) <= 1e-9 && s < best_s)) {
                best_cost   = total;
                best_s_hot  = s_hot;
                best_s_cold = s_cold;
                best_s      = s;
            }
        }
    }

    if (best_s > 0u) {
        uint32_t mask = 0u;
        for (uint32_t i = 0u; i < best_s_hot; ++i) {
            mask |= (1u << hot_idx[i]);
        }
        for (uint32_t i = 0u; i < best_s_cold; ++i) {
            mask |= (1u << cold_idx[i]);
        }
        res.pcie_mask    = mask;
        res.pcie_count   = best_s;
        res.est_total_ms = best_cost;
    }
    return res;
}

// Adaptive prefill sub-chunking for CPU-spilled or disk-ring-constrained prefill (#2495):
// when the previous chunk exceeded 10 s, scales the next chunk down to 128 tokens (or 64 tokens
// when > 20 s) so PP progress events emit regularly and never hit the 300 s inactivity timeout.
inline int64_t resolve_adaptive_prefill_chunk(int64_t base_chunk,
                                              int64_t current_chunk,
                                              double last_chunk_ms) noexcept {
    const int64_t base = std::max<int64_t>(1, base_chunk);
    const int64_t cur  = std::clamp<int64_t>(current_chunk > 0 ? current_chunk : base, 1, base);
    if (!std::isfinite(last_chunk_ms) || last_chunk_ms <= 10000.0) {
        return cur;
    }
    if (last_chunk_ms > 20000.0) {
        return std::min<int64_t>(cur, std::min<int64_t>(base, 64));
    }
    return std::min<int64_t>(cur, std::min<int64_t>(base, 128));
}

struct Ds4Exl3HeadroomInputs {
    uint32_t              planned_max_context = 0;      // --max-context (0 => 0 extra KV beyond base)
    uint32_t              prefill_chunk       = 512;    // --prefill-chunk (e.g. 512 / 1024 / 2048)
    uint32_t              kv_resident         = 0;      // >0 caps VRAM KV rows per source
    uint32_t              tp_degree           = 1;      // >=2 enables TP comm headroom
    uint32_t              n_embd              = 5120;
    uint32_t              n_head_local        = 64;     // H / tp_degree
    uint32_t              head_dim            = 512;
    uint32_t              hc_mult             = 4;
    uint32_t              q_lora_rank         = 1280;
    uint32_t              out_groups_local    = 8;
    uint32_t              out_lora_rank       = 1024;
    uint32_t              ff_local            = 2304;
    uint32_t              indexer_heads       = 32;
    uint32_t              indexer_dim         = 128;
    uint32_t              cand_topk_blocks    = 2048;
    uint32_t              cand_block_size     = 8;
    uint32_t              n_engram_layers     = 0;
    uint32_t              engram_max_in       = 0;
    uint32_t              ckv_row_bytes       = 2048;   // current compressed KV row bytes
    uint32_t              ik_row_bytes        = 512;    // current indexer key row bytes
    uint32_t              mla_fp4_row_bytes   = 408;    // MLA_FP4 packed row bytes
    uint32_t              ik_quant_row_bytes  = 132;    // int8+fp16 indexer row bytes
    bool                  will_auto_promote   = false;  // small-VRAM auto MLA_FP4+int8 at >=64K
    bool                  stage_holds_head    = false;
    bool                  need_step_graph_min = false;
    bool                  tp_comm_preallocated = false; // true when MultiGpuAllReduce is already charged to VRAM/ledger
    bool                  include_exl3_rot_scratch = true; // false for DS4 GGUF (no d_exl3_xrot_/d_exl3_yrot_)
    std::vector<uint32_t> active_src_ratios;            // compression ratio for each unique active KV source in stage
};

// Caps DS4 EXL3 internal prefill/scratch sub-chunk on <= 24 GiB GPUs so large --prefill-chunk
// (e.g. 4096 on 4x 16 GiB GPUs) does not over-reserve GiBs of activation/score scratch at the
// expense of hot VRAM expert slots. Multi-step execution transparently sub-chunks larger prompts
// to this bound, guaranteeing zero OOM and zero R3 ledger exhaustion.
inline uint32_t resolve_ds4_exl3_scratch_chunk(uint32_t planned_chunk, uint64_t dev_mem_total,
                                               uint32_t tp_degree,
                                               const char *override_env = nullptr) noexcept {
    uint32_t chunk = std::max<uint32_t>(1u, planned_chunk);
    if (override_env && override_env[0] != '\0') {
        char *end = nullptr;
        const unsigned long v = std::strtoul(override_env, &end, 10);
        if (end && end != override_env && *end == '\0' && v >= 64ul && v <= 4096ul) {
            return std::min<uint32_t>(chunk, static_cast<uint32_t>(v));
        }
    }
    (void) tp_degree;
    const bool small_vram = (dev_mem_total > 0ull && dev_mem_total <= (24ull << 30) + (256ull << 20));
    if (small_vram && chunk > 1024u) {
        return 1024u;
    }
    return chunk;
}

// Resolves per-layer DS4 EXL3 dynamic `recent` pool target count (v1.2.45 DS4_RECENT, default 32).
inline uint32_t resolve_ds4_recent_target(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_RECENT");
    if (!raw || !*raw) raw = std::getenv("DS4_RECENT");
    if (!raw || !*raw) return 32u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 32u;
    if (v <= 0L) return 0u;
    return static_cast<uint32_t>(std::min<long>(v, 1024L));
}

// Resolves per-layer DS4 EXL3 decode hysteresis window length (DS4_RECENT_WIN, default 8).
inline uint32_t resolve_ds4_recent_win(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_RECENT_WIN");
    if (!raw || !*raw) raw = std::getenv("DS4_RECENT_WIN");
    if (!raw || !*raw) return 8u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 8u;
    return static_cast<uint32_t>(std::clamp<long>(v, 1L, 64L));
}

// Resolves per-layer DS4 EXL3 decode hysteresis min hits in window (DS4_RECENT_NEED, default 2).
inline uint32_t resolve_ds4_recent_need(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_RECENT_NEED");
    if (!raw || !*raw) raw = std::getenv("DS4_RECENT_NEED");
    if (!raw || !*raw) return 2u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 2u;
    return static_cast<uint32_t>(std::clamp<long>(v, 1L, 64L));
}

// Resolves per-layer DS4 EXL3 decode hysteresis max fills per layer per step (DS4_RECENT_FILLS, default 1).
inline uint32_t resolve_ds4_recent_fills(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_RECENT_FILLS");
    if (!raw || !*raw) raw = std::getenv("DS4_RECENT_FILLS");
    if (!raw || !*raw) return 1u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 1u;
    return static_cast<uint32_t>(std::clamp<long>(v, 0L, 16L));
}

// Resolves global per-token DS4 EXL3 decode promotion cap across all layers
// (DS4_RECENT_STEP_CAP, default 4; 0 = unlimited, clamped to [0, 256]).
inline uint32_t resolve_ds4_recent_step_cap(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_RECENT_STEP_CAP");
    if (!raw || !*raw) raw = std::getenv("DS4_RECENT_STEP_CAP");
    if (!raw || !*raw) return 4u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 4u;
    return static_cast<uint32_t>(std::clamp<long>(v, 0L, 256L));
}

// Resolves per-layer DS4 EXL3 end-of-prefill (T >= 16) hot-expert warmup cap into `recent`
// (MAYA_DS4_PREFILL_WARM_RECENT / DS4_PREFILL_WARM_RECENT, default 0 = off; opt-in clamped to [0, 32]).
inline uint32_t resolve_ds4_prefill_warm_recent(const char *env_override = nullptr) noexcept {
    const char *raw = env_override;
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_PREFILL_WARM_RECENT");
    if (!raw || !*raw) raw = std::getenv("DS4_PREFILL_WARM_RECENT");
    if (!raw || !*raw) return 0u;
    char *end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (!end || end == raw || *end != '\0') return 0u;
    return static_cast<uint32_t>(std::clamp<long>(v, 0L, 32L));
}

// Per-NUMA-node zero-swap OS margin for DS4 EXL3 Pass-2 cold-store prepopulation.
// On >= 64 GiB hosts, keeps >= 8 GiB headroom per NUMA node (16 GiB across 2 nodes) so all
// evictable `recent` experts fit in Exl3NumaColdStore while preventing hot-node swap spills.
inline uint64_t compute_ds4_pass2_per_node_margin(uint64_t total_ram_bytes, int n_numa_nodes) noexcept {
    constexpr uint64_t kPass2OsMarginMax   = 16ull << 30;
    constexpr uint64_t kPass2PerNodeMargin = 8ull << 30;
    const uint64_t n_nodes = static_cast<uint64_t>(std::max(1, n_numa_nodes));
    if (total_ram_bytes >= (64ull << 30)) {
        return kPass2PerNodeMargin;
    }
    const uint64_t os_margin =
        (total_ram_bytes >= (32ull << 30)) ? kPass2OsMarginMax : (total_ram_bytes / 4ull);
    return os_margin / n_nodes;
}

// Evaluates per-NUMA-node zero-swap headroom for a Pass-2 cold-store batch allocation.
// Requires `free_bytes + (file_bytes * 7) / 10 >= batch_need[nd] + per_node_margin` on EVERY
// NUMA node independently (never summing across nodes). If `need_reclaim_out` is non-null,
// records how many bytes of clean file cache must be reclaimed on each node whose `free_bytes`
// alone is below `batch_need[nd] + per_node_margin`.
inline bool ds4_pass2_per_node_headroom_ok(const std::vector<q4::os::numa_node_mem> &node_mem,
                                           const std::vector<uint64_t> &batch_need,
                                           uint64_t total_ram_bytes,
                                           std::vector<uint64_t> *need_reclaim_out = nullptr) {
    if (node_mem.empty() || node_mem.size() != batch_need.size()) return false;
    const uint64_t per_node_margin =
        compute_ds4_pass2_per_node_margin(total_ram_bytes, static_cast<int>(node_mem.size()));
    if (need_reclaim_out) need_reclaim_out->assign(node_mem.size(), 0ull);
    for (size_t nd = 0u; nd < node_mem.size(); ++nd) {
        const uint64_t need = batch_need[nd];
        const uint64_t req  = (need > std::numeric_limits<uint64_t>::max() - per_node_margin)
                                  ? std::numeric_limits<uint64_t>::max()
                                  : (need + per_node_margin);
        const uint64_t reclaimable = (node_mem[nd].file_bytes / 10ull) * 7ull +
                                     ((node_mem[nd].file_bytes % 10ull) * 7ull) / 10ull;
        const uint64_t avail = (reclaimable > std::numeric_limits<uint64_t>::max() - node_mem[nd].free_bytes)
                                   ? std::numeric_limits<uint64_t>::max()
                                   : (node_mem[nd].free_bytes + reclaimable);
        if (avail < req) {
            if (need_reclaim_out) need_reclaim_out->clear();
            return false;
        }
        if (need_reclaim_out && node_mem[nd].free_bytes < req) {
            (*need_reclaim_out)[nd] = req - node_mem[nd].free_bytes;
        }
    }
    return true;
}

// Per-layer (statics, recent) VRAM slot partition for DS4 EXL3.
struct Ds4LayerPoolSplit {
    uint32_t total   = 0;
    uint32_t statics = 0;
    uint32_t recent  = 0;
};

// Partitions a layer's `layer_slots` into permanently pinned `statics` [0 .. statics) and
// dynamic LRU `recent` [statics .. statics + recent).
// - When `repeatable` is true, `recent_target == 0`, `layer_slots < 2`, or `layer_slots >= layer_experts`:
//   100% static (`recent = 0`, `statics = min(layer_slots, layer_experts)`).
// - Otherwise: if `total >= recent_target + 2`, `recent = recent_target`; else `recent = min(recent_target, total / 2)`,
//   always preserving at least `max(1, total - recent)` statics.
inline Ds4LayerPoolSplit compute_ds4_layer_pool_split(uint32_t layer_slots,
                                                      uint32_t layer_experts,
                                                      bool repeatable,
                                                      uint32_t recent_target = 32u) noexcept {
    Ds4LayerPoolSplit out{};
    out.total = std::min(layer_slots, layer_experts);
    if (repeatable || recent_target == 0u || out.total < 2u || out.total >= layer_experts) {
        out.statics = out.total;
        out.recent  = 0u;
        return out;
    }
    if (out.total >= recent_target + 2u) {
        out.recent = recent_target;
    } else {
        out.recent = std::min<uint32_t>(recent_target, out.total / 2u);
    }
    out.statics = out.total - out.recent;
    if (out.statics == 0u && out.total > 0u) {
        out.statics = 1u;
        out.recent  = out.total - 1u;
    }
    return out;
}

// Per-layer dynamic hot-expert promotion budget for DS4 EXL3.
// - Repeatable mode: strictly 0 (100% frozen).
// - T == 1 decode: bounded by `decode_fills` (default DS4_RECENT_FILLS = 1) and `n_recent`.
// - Tiny multi-token verify windows (1 < T < 16): strictly 0 so draft verification never flushes `recent`.
// - Batch prefill prompts (T >= 16): bounded by min(n_recent / 2, prefill_warm_cap)
//   (default MAYA_DS4_PREFILL_WARM_RECENT = 0 = off; explicit opt-in enforces M >= 4).
inline uint32_t ds4_exl3_decode_max_layer_promos(bool repeatable,
                                                 uint32_t count,
                                                 bool tp_on,
                                                 uint32_t n_recent = 32u,
                                                 uint32_t decode_fills = 1u,
                                                 uint32_t prefill_warm_cap = 0u) noexcept {
    (void) tp_on;
    if (repeatable || n_recent == 0u) {
        return 0u;
    }
    if (count == 1u) {
        return std::min<uint32_t>(decode_fills, n_recent);
    }
    if (count < 16u) {
        return 0u;
    }
    return std::min<uint32_t>(n_recent / 2u, prefill_warm_cap);
}

struct Ds4Exl3HeadroomEstimate {
    uint64_t kv_headroom_bytes      = 0;
    uint64_t chunk_scratch_bytes    = 0;
    uint64_t tp_comm_headroom_bytes = 0;
    uint64_t base_headroom_bytes    = 0;
    uint64_t total_headroom_bytes   = 0;
};

// Computes exact DeviceMemoryLedger / VRAM headroom to hold back before sizing
// init_ds4_exl3_exp_cache() so large --max-context (e.g. 480K) and large
// --prefill-chunk (e.g. 1024/2048) never exhaust R3 ledger budget in tp_comm_create
// or late KV/scratch allocations.
inline Ds4Exl3HeadroomEstimate compute_ds4_exl3_ledger_headroom(const Ds4Exl3HeadroomInputs &in,
                                                                uint64_t avail_total) noexcept {
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (b > std::numeric_limits<uint64_t>::max() - a) ? std::numeric_limits<uint64_t>::max() : (a + b);
    };
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        if (a == 0u || b == 0u) return 0u;
        return (a > std::numeric_limits<uint64_t>::max() / b) ? std::numeric_limits<uint64_t>::max() : (a * b);
    };
    auto next_kv_cap = [](uint64_t need_g) noexcept -> uint64_t {
        uint64_t cap = 64ull;
        while (cap < need_g && cap < (1ull << 30)) cap <<= 1u;
        return cap;
    };

    Ds4Exl3HeadroomEstimate out{};
    const uint64_t ctx   = static_cast<uint64_t>(in.planned_max_context);
    const uint64_t chunk = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.prefill_chunk));

    uint64_t max_planned_kv_cap = 64ull;
    if (ctx > 0u && !in.active_src_ratios.empty()) {
        auto kv_bytes_for = [&](uint64_t eff_ctx, uint64_t ckv_rb, uint64_t ik_rb,
                                uint64_t &max_single_src_out, uint64_t &max_cap_out) noexcept -> uint64_t {
            uint64_t total = 0u;
            max_single_src_out = 0u;
            for (uint32_t ratio_raw : in.active_src_ratios) {
                const uint64_t ratio  = std::max<uint64_t>(1ull, static_cast<uint64_t>(ratio_raw));
                const uint64_t need_g = std::max<uint64_t>(
                    1ull, eff_ctx / ratio + ((eff_ctx % ratio) != 0ull ? 1ull : 0ull));
                uint64_t cap_g        = next_kv_cap(need_g);
                if (in.kv_resident > 0u) {
                    const uint64_t res_g = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.kv_resident) / ratio);
                    cap_g                = std::min(cap_g, res_g);
                }
                if (cap_g > max_cap_out) max_cap_out = cap_g;
                const uint64_t src_b = sat_mul(cap_g, sat_add(ckv_rb, ik_rb));
                total                = sat_add(total, src_b);
                if (src_b > max_single_src_out) max_single_src_out = src_b;
            }
            return total;
        };

        const uint64_t cur_ckv_rb = static_cast<uint64_t>(in.ckv_row_bytes);
        const uint64_t cur_ik_rb  = static_cast<uint64_t>(in.ik_row_bytes);
        if (in.will_auto_promote && ctx >= 65536ull && in.mla_fp4_row_bytes > 0u) {
            const uint64_t promo_ckv_rb = static_cast<uint64_t>(in.mla_fp4_row_bytes);
            const uint64_t promo_ik_rb  = (in.ik_quant_row_bytes > 0u) ? static_cast<uint64_t>(in.ik_quant_row_bytes) : cur_ik_rb;
            uint64_t single_pre = 0u, cap_pre = 64ull;
            const uint64_t pre_old = kv_bytes_for(65536ull, cur_ckv_rb, cur_ik_rb, single_pre, cap_pre);
            uint64_t single_pre_new = 0u, cap_pre_new = 64ull;
            const uint64_t pre_new = kv_bytes_for(65536ull, promo_ckv_rb, promo_ik_rb, single_pre_new, cap_pre_new);
            uint64_t single_post = 0u, cap_post = 64ull;
            const uint64_t post_full = kv_bytes_for(ctx, promo_ckv_rb, promo_ik_rb, single_post, cap_post);
            // Account for simultaneous old+new during transactional promotion at 64K and one-source
            // double-buffer peak during final power-of-two growth at full planned context.
            out.kv_headroom_bytes = std::max(sat_add(pre_old, pre_new), sat_add(post_full, single_post));
            max_planned_kv_cap    = std::max(cap_pre, cap_post);
        } else {
            uint64_t single_full = 0u, cap_full = 64ull;
            const uint64_t full_b = kv_bytes_for(ctx, cur_ckv_rb, cur_ik_rb, single_full, cap_full);
            // Account for final KV storage plus temporary single-source overlap during capacity growth.
            out.kv_headroom_bytes = sat_add(full_b, single_full / 2ull);
            max_planned_kv_cap    = cap_full;
        }
    }

    // Prefill-chunk activation scratch in preload_ds4_weights_and_buffers (for max_t = chunk).
    const uint64_t E     = static_cast<uint64_t>(in.n_embd);
    const uint64_t Hl    = static_cast<uint64_t>(in.n_head_local);
    const uint64_t HD    = static_cast<uint64_t>(in.head_dim);
    const uint64_t HC    = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.hc_mult));
    const uint64_t QR    = static_cast<uint64_t>(in.q_lora_rank);
    const uint64_t OGl   = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.out_groups_local));
    const uint64_t OL    = static_cast<uint64_t>(in.out_lora_rank);
    const uint64_t FFl   = static_cast<uint64_t>(in.ff_local);
    const uint64_t IH    = static_cast<uint64_t>(in.indexer_heads);
    const uint64_t ID    = static_cast<uint64_t>(in.indexer_dim);
    const uint64_t cstr  = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.cand_topk_blocks));
    const uint64_t cblk  = std::max<uint64_t>(1ull, static_cast<uint64_t>(in.cand_block_size));
    const uint64_t max_sc = std::max<uint64_t>(max_planned_kv_cap, sat_mul(cstr, cblk));
    const uint64_t max_exl3_dim = std::max<uint64_t>(
        std::max<uint64_t>(E, sat_mul(Hl, HD)),
        std::max<uint64_t>(std::max<uint64_t>(QR, sat_mul(OGl, std::max<uint64_t>(1ull, OL))),
                           std::max<uint64_t>(FFl, sat_mul(IH, std::max<uint64_t>(1ull, ID)))));

    uint64_t per_tok_f32 = 0u;
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(5ull, E));            // res, normed, ao, ed, ffn_out
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(2ull, sat_mul(HC, E))); // streams, h2
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(2ull, sat_mul(Hl, HD))); // q, o
    if (in.include_exl3_rot_scratch) {
        per_tok_f32 = sat_add(per_tok_f32, sat_mul(2ull, max_exl3_dim)); // exl3 xrot, yrot
    }
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(2ull, max_sc));       // scores, bm
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(3ull, FFl));          // sg, su, sh
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(OGl, OL));            // oa
    per_tok_f32 = sat_add(per_tok_f32, QR);
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(5ull, HD));           // kvr, win_ext, ckr, cgr, latent
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(IH, ID));             // iq
    per_tok_f32 = sat_add(per_tok_f32, sat_mul(static_cast<uint64_t>(in.n_engram_layers),
                                               static_cast<uint64_t>(in.engram_max_in)));
    if (in.n_engram_layers > 0u) {
        per_tok_f32 = sat_add(per_tok_f32, sat_mul(HC + 1ull, E));   // eg_kv
    }
    out.chunk_scratch_bytes = sat_mul(sat_mul(chunk, per_tok_f32), sizeof(float));

    // TP AllReduce comm staging headroom per device when tp_degree >= 2 (mirrors
    // estimate_tp_comm_per_dev_bytes for p2p-bf16-direct: 2 * tp_degree * align4(chunk*E) * 2 + sync).
    // Skipped when MultiGpuAllReduce is already allocated and deducted from free VRAM / ledger.
    if (in.tp_degree >= 2u && !in.tp_comm_preallocated) {
        const uint64_t mf         = sat_mul(chunk, E);
        const uint64_t stride     = (mf > std::numeric_limits<uint64_t>::max() - 3ull) ? mf : ((mf + 3ull) & ~3ull);
        const uint64_t bf16_bytes = sat_mul(stride, 2ull);
        const uint64_t comm_bufs  = sat_mul(sat_mul(2ull, static_cast<uint64_t>(in.tp_degree)), bf16_bytes);
        const uint64_t sync_bufs  = 16ull * kMiB;
        out.tp_comm_headroom_bytes = sat_add(comm_bufs, sync_bufs);
    }

    constexpr uint64_t kStepGraphFixedDeviceBytes = 66048ull;
    const uint64_t desired_base = in.stage_holds_head ? (512ull * kMiB) : (256ull * kMiB);
    uint64_t base_h             = (avail_total == std::numeric_limits<uint64_t>::max())
                                      ? desired_base
                                      : std::min<uint64_t>(desired_base, avail_total / 4ull);
    if (in.need_step_graph_min && base_h < kStepGraphFixedDeviceBytes) {
        base_h = std::min<uint64_t>(kStepGraphFixedDeviceBytes, avail_total);
    }
    out.base_headroom_bytes = base_h;

    uint64_t total_h = sat_add(out.kv_headroom_bytes, out.chunk_scratch_bytes);
    total_h          = sat_add(total_h, out.tp_comm_headroom_bytes);
    total_h          = sat_add(total_h, out.base_headroom_bytes);
    if (avail_total != std::numeric_limits<uint64_t>::max() && total_h > avail_total) {
        total_h = avail_total;
    }
    out.total_headroom_bytes = total_h;
    return out;
}

struct Ds4ExpertProfile {
    uint32_t              n_layers  = 0;
    uint32_t              n_experts = 0;
    std::vector<uint64_t> counts;  // [n_layers * n_experts]
    std::string           source_path;

    bool valid() const noexcept {
        return n_layers > 0u && n_experts > 0u &&
               counts.size() == static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts);
    }
    uint64_t count_at(uint32_t il, uint32_t e) const noexcept {
        if (il >= n_layers || e >= n_experts) return 0ull;
        return counts[static_cast<size_t>(il) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)];
    }
};

// Loads a DS4 expert routing profile in any supported format:
// 1. Shipped raw binary uint32_t[expected_layers * expected_experts] (e.g. data/expert-profile-ds4.bin, 61,440 B).
// 2. Text "q4-expert-profile <n_layers> <n_experts>" followed by "<layer> <expert> <count>" lines.
// 3. Binary "NCEPROF1" header (magic[8] + u32 n_layers + u32 n_experts + u64[n_layers * n_experts]).
inline bool load_ds4_expert_profile_file(const std::string &path,
                                         uint32_t expected_layers,
                                         uint32_t expected_experts,
                                         Ds4ExpertProfile &out,
                                         uint32_t max_extra_layers = 4u) {
    out = Ds4ExpertProfile{};
    if (path.empty() || expected_layers == 0u || expected_experts == 0u) return false;
    const std::filesystem::path fp = utf8_path(path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fp, ec) || ec) return false;
    const uint64_t fsz = std::filesystem::file_size(fp, ec);
    if (ec || fsz == 0u || fsz > (64ull << 20)) return false;

    std::ifstream in(fp, std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(fsz));
    if (!in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(fsz))) return false;

    const size_t row_bytes     = static_cast<size_t>(expected_experts) * sizeof(uint32_t);
    const size_t total_entries = static_cast<size_t>(expected_layers) * static_cast<size_t>(expected_experts);
    const uint64_t max_layers  = static_cast<uint64_t>(expected_layers) + static_cast<uint64_t>(max_extra_layers);
    const uint64_t max_raw_b   = (row_bytes > 0u && max_layers <= (UINT64_MAX / static_cast<uint64_t>(row_bytes)))
                                     ? (max_layers * static_cast<uint64_t>(row_bytes))
                                     : UINT64_MAX;

    // Format 1: Shipped raw packed little-endian uint32_t[file_layers * n_experts]
    // where file_layers in [expected_layers, expected_layers + max_extra_layers]
    // (e.g. 40..44 * 384 * 4 = 61,440..67,584 B on DS4 with 0..4 MTP/DSpark drafter rows).
    // Reads the first expected_layers trunk rows cleanly and strictly rejects other sizes.
    if (row_bytes > 0u &&
        raw.size() >= total_entries * sizeof(uint32_t) &&
        static_cast<uint64_t>(raw.size()) <= max_raw_b &&
        (raw.size() % row_bytes) == 0u &&
        !(raw.size() >= 17u && std::memcmp(raw.data(), "q4-expert-profile", 17u) == 0) &&
        !(raw.size() >= 8u && std::memcmp(raw.data(), "NCEPROF1", 8u) == 0)) {
        out.n_layers    = expected_layers;
        out.n_experts   = expected_experts;
        out.counts.resize(total_entries, 0ull);
        out.source_path = path;
        for (size_t i = 0; i < total_entries; ++i) {
            const size_t o = i * 4u;
            const uint32_t v = static_cast<uint32_t>(raw[o]) |
                               (static_cast<uint32_t>(raw[o + 1u]) << 8u) |
                               (static_cast<uint32_t>(raw[o + 2u]) << 16u) |
                               (static_cast<uint32_t>(raw[o + 3u]) << 24u);
            out.counts[i] = static_cast<uint64_t>(v);
        }
        return true;
    }

    // Format 3: NCEPROF1 binary profile.
    if (raw.size() >= 16u && std::memcmp(raw.data(), "NCEPROF1", 8u) == 0) {
        auto rd_u32 = [&](size_t o) -> uint32_t {
            return static_cast<uint32_t>(raw[o]) | (static_cast<uint32_t>(raw[o + 1u]) << 8u) |
                   (static_cast<uint32_t>(raw[o + 2u]) << 16u) | (static_cast<uint32_t>(raw[o + 3u]) << 24u);
        };
        const uint32_t nl = rd_u32(8u);
        const uint32_t ne = rd_u32(12u);
        if (nl == 0u || ne == 0u || ne != expected_experts) return false;
        const size_t need = 16u + static_cast<size_t>(nl) * static_cast<size_t>(ne) * sizeof(uint64_t);
        if (raw.size() < need) return false;
        out.n_layers    = expected_layers;
        out.n_experts   = expected_experts;
        out.counts.assign(total_entries, 0ull);
        out.source_path = path;
        const uint32_t copy_l = std::min(nl, expected_layers);
        for (uint32_t l = 0; l < copy_l; ++l) {
            for (uint32_t e = 0; e < expected_experts; ++e) {
                const size_t o = 16u + (static_cast<size_t>(l) * ne + e) * 8u;
                uint64_t v = 0ull;
                for (size_t b = 0; b < 8u; ++b) v |= (static_cast<uint64_t>(raw[o + b]) << (8u * b));
                out.counts[static_cast<size_t>(l) * expected_experts + e] = v;
            }
        }
        return true;
    }

    // Format 2: Text "q4-expert-profile <n_layers> <n_experts>".
    std::istringstream iss(std::string(reinterpret_cast<const char *>(raw.data()), raw.size()));
    std::string hdr;
    uint32_t nl = 0u, ne = 0u;
    if (!(iss >> hdr >> nl >> ne) || hdr != "q4-expert-profile" || nl == 0u || ne != expected_experts) {
        return false;
    }
    out.n_layers    = expected_layers;
    out.n_experts   = expected_experts;
    out.counts.assign(total_entries, 0ull);
    out.source_path = path;
    uint32_t l = 0u, e = 0u;
    uint64_t c = 0ull;
    while (iss >> l >> e >> c) {
        if (l < expected_layers && e < expected_experts) {
            out.counts[static_cast<size_t>(l) * expected_experts + e] = c;
        }
    }
    return true;
}

// Discovers the active DS4 expert profile path:
// 1. Explicit path (--profile) or MAYA_Q4_EXPERT_PROFILE / MAYA_DS4_EXPERT_PROFILE
//    (setting "0"/"off"/"none"/"false" disables profile ranking cleanly).
// 2. Model-directory sidecar (expert-profile.bin / expert-profile-ds4.bin), skipped when
//    MAYA_PROFILE_RESET=1 so fresh benchmark runs start from the shipped read-only seed.
// 3. Shipped read-only data/expert-profile-ds4.bin located beside the binary or working dir.
inline std::string find_ds4_expert_profile(const std::string &model_path,
                                           const std::string &explicit_path = {},
                                           const char *exe_path_override = nullptr) {
    auto is_disable_token = [](const std::string &s) -> bool {
        const std::string lo = to_lower_trim(s);
        return lo == "0" || lo == "off" || lo == "none" || lo == "false";
    };
    auto check_file = [](const std::filesystem::path &p) -> std::string {
        std::error_code ec;
        if (!p.empty() && std::filesystem::is_regular_file(p, ec) && !ec) {
            return p.string();
        }
        return {};
    };

    if (!explicit_path.empty()) {
        if (is_disable_token(explicit_path)) return {};
        return explicit_path;
    }
    for (const char *env_name : {"MAYA_Q4_EXPERT_PROFILE", "MAYA_DS4_EXPERT_PROFILE"}) {
        if (const char *ev = std::getenv(env_name); ev && ev[0] != '\0') {
            if (is_disable_token(ev)) return {};
            return std::string(ev);
        }
    }

    const bool profile_reset = (parse_tri_flag(std::getenv("MAYA_PROFILE_RESET")) == 1);
    if (!profile_reset && !model_path.empty()) {
        const std::filesystem::path mp = utf8_path(model_path);
        std::error_code ec;
        const std::filesystem::path mdir =
            std::filesystem::is_directory(mp, ec) && !ec ? mp : mp.parent_path();
        if (!mdir.empty()) {
            if (auto found = check_file(mdir / "maya-ds4" / "expert-profile.bin"); !found.empty()) return found;
            if (auto found = check_file(mdir / "expert-profile.bin"); !found.empty()) return found;
            if (auto found = check_file(mdir / "expert-profile-ds4.bin"); !found.empty()) return found;
        }
    }

    const std::string self_exe =
        (exe_path_override != nullptr) ? std::string(exe_path_override) : q4::os::executable_path();
    if (!self_exe.empty()) {
        std::filesystem::path dir = utf8_path(self_exe).parent_path();
        for (int depth = 0; depth < 5 && !dir.empty(); ++depth) {
            if (auto found = check_file(dir / "data" / "expert-profile-ds4.bin"); !found.empty()) {
                return found;
            }
            const std::filesystem::path parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
    }
    if (auto found = check_file(std::filesystem::path("data") / "expert-profile-ds4.bin"); !found.empty()) {
        return found;
    }
    return {};
}

struct Ds4HotExpertChoice {
    uint32_t layer  = 0;
    uint32_t expert = 0;
    uint64_t count  = 0;
};

// Plans per-layer VRAM slot counts across layers [lo, hi) under a byte budget (and optional
// total slot cap) using marginal `share / unit_bytes` priority-queue pricing (matching v1.2.45
// ds4_place.hpp:queue() with a profile, and ds4_place.hpp:even() without).
// `layer_unit_bytes` is indexed by `i = il - lo` (0 => layer has no EXL3 experts and gets 0 slots).
inline std::vector<uint32_t> plan_ds4_exl3_layer_slots(
    const Ds4ExpertProfile *profile,
    uint32_t lo,
    uint32_t hi,
    uint32_t n_experts,
    const std::vector<uint64_t> &layer_unit_bytes,
    uint64_t byte_budget,
    uint32_t max_total_slots = std::numeric_limits<uint32_t>::max(),
    uint32_t ep_mod = 1u,
    uint32_t ep_rem = 0u) {
    if (lo >= hi || n_experts == 0u || byte_budget == 0ull || max_total_slots == 0u) {
        return std::vector<uint32_t>(lo < hi ? (hi - lo) : 0u, 0u);
    }
    const uint32_t n_stage = hi - lo;
    std::vector<uint32_t> quotas(n_stage, 0u);

    struct LayerPlan {
        uint32_t            il   = 0;
        uint32_t            cap  = 0;
        uint64_t            unit = 0;
        std::vector<double> shares;
    };
    std::vector<LayerPlan> layers(n_stage);
    const bool use_profile = (profile != nullptr && profile->valid() && profile->n_experts == n_experts);

    uint64_t total_cap = 0ull;
    for (uint32_t i = 0; i < n_stage; ++i) {
        const uint32_t il = lo + i;
        auto &lp          = layers[i];
        lp.il             = il;
        lp.unit           = (i < layer_unit_bytes.size()) ? layer_unit_bytes[i] : 0ull;
        if (lp.unit == 0ull) continue;

        std::vector<uint64_t> cnts;
        cnts.reserve(n_experts);
        double sum = 0.0;
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (ep_mod > 1u && (e % ep_mod) != ep_rem) continue;
            const uint64_t c = (use_profile && il < profile->n_layers) ? profile->count_at(il, e) : 0ull;
            cnts.push_back(c);
            sum += static_cast<double>(c);
        }
        lp.cap = static_cast<uint32_t>(cnts.size());
        total_cap += static_cast<uint64_t>(lp.cap);
        if (use_profile && lp.cap > 0u) {
            std::sort(cnts.begin(), cnts.end(), std::greater<uint64_t>());
            const double inv_n = 1.0 / static_cast<double>(lp.cap);
            lp.shares.reserve(lp.cap);
            for (uint64_t c : cnts) {
                const double raw_s = (sum > 0.0) ? (static_cast<double>(c) / sum) : inv_n;
                lp.shares.push_back(0.9 * raw_s + 0.1 * inv_n);
            }
        }
    }
    if (total_cap == 0ull) return quotas;

    if (use_profile) {
        // Greedy marginal `share / unit_bytes` priority queue across stage layers.
        // Tie-break on larger layer index for deterministic parity with ds4_place::queue.
        using Top = std::pair<double, uint32_t>;
        std::priority_queue<Top> pq;
        for (uint32_t i = 0; i < n_stage; ++i) {
            if (layers[i].unit > 0ull && !layers[i].shares.empty()) {
                pq.push({layers[i].shares[0] / static_cast<double>(layers[i].unit), i});
            }
        }
        uint64_t used_bytes = 0ull;
        uint32_t assigned   = 0u;
        while (!pq.empty() && assigned < max_total_slots) {
            const uint32_t idx = pq.top().second;
            pq.pop();
            const uint64_t u = layers[idx].unit;
            if (u > byte_budget || used_bytes > byte_budget - u) continue;
            used_bytes += u;
            const uint32_t k = ++quotas[idx];
            ++assigned;
            if (k < layers[idx].shares.size()) {
                pq.push({layers[idx].shares[k] / static_cast<double>(u), idx});
            }
        }
    } else {
        // Without a profile: balanced proportional split bounded by both byte_budget and max_total_slots,
        // then deterministic round-robin fill of remaining whole slots that fit.
        double want_bytes = 0.0;
        for (const auto &lp : layers) {
            want_bytes += static_cast<double>(lp.unit) * static_cast<double>(lp.cap);
        }
        const double frac_bytes =
            (want_bytes > 0.0) ? std::min(1.0, static_cast<double>(byte_budget) / want_bytes) : 0.0;
        const double frac_slots =
            (max_total_slots < total_cap) ? (static_cast<double>(max_total_slots) / static_cast<double>(total_cap)) : 1.0;
        const double frac = std::min(frac_bytes, frac_slots);

        uint64_t used_bytes = 0ull;
        uint32_t assigned   = 0u;
        for (uint32_t i = 0; i < n_stage; ++i) {
            const auto &lp = layers[i];
            if (lp.unit == 0ull || lp.cap == 0u) continue;
            uint32_t q = std::min<uint32_t>(lp.cap, static_cast<uint32_t>(std::floor(frac * static_cast<double>(lp.cap))));
            if (assigned + q > max_total_slots) q = max_total_slots - assigned;
            while (q > 0u && (static_cast<uint64_t>(q) > (byte_budget - used_bytes) / lp.unit)) {
                --q;
            }
            quotas[i] = q;
            assigned += q;
            used_bytes += static_cast<uint64_t>(q) * lp.unit;
        }
        bool progressed = true;
        while (progressed && assigned < max_total_slots) {
            progressed = false;
            for (uint32_t i = 0; i < n_stage && assigned < max_total_slots; ++i) {
                const auto &lp = layers[i];
                if (quotas[i] < lp.cap && lp.unit > 0ull && lp.unit <= byte_budget - used_bytes) {
                    ++quotas[i];
                    ++assigned;
                    used_bytes += lp.unit;
                    progressed = true;
                }
            }
        }
    }
    return quotas;
}

// Picks each layer's hottest eligible experts deterministically given explicit per-layer quotas
// `layer_quotas[i]` for `il = lo + i` (descending profile count, tie-break ascending expert id).
inline std::vector<Ds4HotExpertChoice> rank_ds4_exl3_hot_experts_for_layer_quotas(
    const Ds4ExpertProfile *profile,
    uint32_t lo,
    uint32_t hi,
    uint32_t n_experts,
    const std::vector<uint32_t> &layer_quotas,
    uint32_t ep_mod = 1u,
    uint32_t ep_rem = 0u) {
    std::vector<Ds4HotExpertChoice> out;
    if (lo >= hi || n_experts == 0u) return out;
    const uint32_t n_stage = hi - lo;
    const bool use_profile = (profile != nullptr && profile->valid() && profile->n_experts == n_experts);

    size_t total_out = 0u;
    for (uint32_t i = 0; i < n_stage && i < layer_quotas.size(); ++i) total_out += layer_quotas[i];
    out.reserve(total_out);

    std::vector<std::pair<uint64_t, uint32_t>> ranked;
    ranked.reserve(n_experts);
    for (uint32_t i = 0; i < n_stage && i < layer_quotas.size(); ++i) {
        const uint32_t q = layer_quotas[i];
        if (q == 0u) continue;
        const uint32_t il = lo + i;
        ranked.clear();
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (ep_mod > 1u && (e % ep_mod) != ep_rem) continue;
            const uint64_t c = (use_profile && il < profile->n_layers) ? profile->count_at(il, e) : 0ull;
            ranked.emplace_back(c, e);
        }
        if (use_profile) {
            std::sort(ranked.begin(), ranked.end(),
                      [](const std::pair<uint64_t, uint32_t> &a, const std::pair<uint64_t, uint32_t> &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
        }
        const uint32_t take = std::min<uint32_t>(q, static_cast<uint32_t>(ranked.size()));
        for (uint32_t k = 0; k < take; ++k) {
            out.push_back(Ds4HotExpertChoice{il, ranked[k].second, ranked[k].first});
        }
    }
    return out;
}

// Allocates VRAM byte budget across layers [lo, hi) by marginal `share / unit_bytes` and returns
// each layer's hottest eligible experts deterministically.
inline std::vector<Ds4HotExpertChoice> rank_ds4_exl3_hot_experts_by_budget(
    const Ds4ExpertProfile *profile,
    uint32_t lo,
    uint32_t hi,
    uint32_t n_experts,
    const std::vector<uint64_t> &layer_unit_bytes,
    uint64_t byte_budget,
    uint32_t max_total_slots = std::numeric_limits<uint32_t>::max(),
    uint32_t ep_mod = 1u,
    uint32_t ep_rem = 0u) {
    const auto quotas = plan_ds4_exl3_layer_slots(
        profile, lo, hi, n_experts, layer_unit_bytes, byte_budget, max_total_slots, ep_mod, ep_rem);
    return rank_ds4_exl3_hot_experts_for_layer_quotas(profile, lo, hi, n_experts, quotas, ep_mod, ep_rem);
}

// Allocates total_slots across layers [lo, hi) using a per-layer smoothed-share priority queue
// (matching v1.2.45 ds4_place.hpp; optionally priced by marginal `share / unit_bytes` when
// `layer_unit_bytes` is supplied) and picks each layer's hottest eligible experts deterministically
// (descending profile count, tie-break ascending expert id). Falls back to balanced uniform
// sequential allocation when profile is absent or invalid.
inline std::vector<Ds4HotExpertChoice> rank_ds4_exl3_hot_experts(
    const Ds4ExpertProfile *profile,
    uint32_t lo,
    uint32_t hi,
    uint32_t n_experts,
    uint32_t total_slots,
    uint32_t ep_mod = 1u,
    uint32_t ep_rem = 0u,
    const std::vector<double> *layer_unit_bytes = nullptr) {
    std::vector<Ds4HotExpertChoice> out;
    if (lo >= hi || n_experts == 0u || total_slots == 0u) return out;
    const uint32_t n_stage = hi - lo;

    // Build per-layer sorted candidate lists (eligible experts only).
    struct LayerCands {
        uint32_t                                   il   = 0;
        double                                     unit = 1.0;
        std::vector<std::pair<uint64_t, uint32_t>> ranked;  // (count, expert_id)
        std::vector<double>                        shares;  // smoothed descending shares
    };
    std::vector<LayerCands> layers(n_stage);
    const bool use_profile = (profile != nullptr && profile->valid() && profile->n_experts == n_experts);

    for (uint32_t i = 0; i < n_stage; ++i) {
        const uint32_t il = lo + i;
        auto &lc          = layers[i];
        lc.il             = il;
        if (layer_unit_bytes != nullptr && i < layer_unit_bytes->size() &&
            std::isfinite((*layer_unit_bytes)[i]) && (*layer_unit_bytes)[i] > 0.0) {
            lc.unit = (*layer_unit_bytes)[i];
        }
        lc.ranked.reserve(n_experts);
        double sum = 0.0;
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (ep_mod > 1u && (e % ep_mod) != ep_rem) continue;
            const uint64_t c = (use_profile && il < profile->n_layers) ? profile->count_at(il, e) : 0ull;
            lc.ranked.emplace_back(c, e);
            sum += static_cast<double>(c);
        }
        if (use_profile) {
            std::sort(lc.ranked.begin(), lc.ranked.end(),
                      [](const std::pair<uint64_t, uint32_t> &a, const std::pair<uint64_t, uint32_t> &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            const double inv_n = lc.ranked.empty() ? 0.0 : (1.0 / static_cast<double>(lc.ranked.size()));
            lc.shares.reserve(lc.ranked.size());
            for (const auto &pr : lc.ranked) {
                const double raw_s = (sum > 0.0) ? (static_cast<double>(pr.first) / sum) : inv_n;
                lc.shares.push_back(0.9 * raw_s + 0.1 * inv_n);
            }
        }
    }

    std::vector<uint32_t> quotas(n_stage, 0u);
    if (use_profile) {
        // Per-slot marginal `share / unit_bytes` priority queue across stage layers.
        // Tie-break on larger layer index for deterministic parity with ds4_place::queue.
        using Top = std::pair<double, uint32_t>;
        std::priority_queue<Top> pq;
        for (uint32_t i = 0; i < n_stage; ++i) {
            if (!layers[i].shares.empty()) {
                pq.push({layers[i].shares[0] / layers[i].unit, i});
            }
        }
        uint32_t assigned = 0u;
        while (!pq.empty() && assigned < total_slots) {
            const uint32_t idx = pq.top().second;
            pq.pop();
            const uint32_t k = ++quotas[idx];
            ++assigned;
            if (k < layers[idx].shares.size()) {
                pq.push({layers[idx].shares[k] / layers[idx].unit, idx});
            }
        }
    } else {
        const uint32_t base = total_slots / n_stage;
        const uint32_t rem  = total_slots % n_stage;
        for (uint32_t i = 0; i < n_stage; ++i) {
            const uint32_t cap = static_cast<uint32_t>(layers[i].ranked.size());
            quotas[i]          = std::min(cap, base + (i < rem ? 1u : 0u));
        }
    }

    out.reserve(total_slots);
    for (uint32_t i = 0; i < n_stage; ++i) {
        const auto &lc = layers[i];
        const uint32_t q = std::min<uint32_t>(quotas[i], static_cast<uint32_t>(lc.ranked.size()));
        for (uint32_t k = 0; k < q; ++k) {
            out.push_back(Ds4HotExpertChoice{lc.il, lc.ranked[k].second, lc.ranked[k].first});
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 10. Unified V1.2.48-parity per-model / per-quant runtime defaults & drafter
//     VRAM reservation policy (shared by q4_main, module_backend, probe_plan)
// -----------------------------------------------------------------------------

inline constexpr int64_t kHy4KvAutoQ8CtxThreshold = 131072;

struct ModelRuntimeDefaults {
    std::string model_id;
    std::string kv_format         = "f16";   // resolved runtime KV format for current backend/ctx/repeatable
    std::string kv_preferred_v1   = "f16";   // canonical V1 preferred format (e.g. glm53="q8" when kernel ready)
    bool        indexer_quant     = false;   // quantized int8 DSA indexer keys (glm53 GPU non-repeatable)
    int64_t     default_context   = 32768;   // V1 out-of-the-box default context (bounded by trained_ctx)
    std::string default_drafter   = "mtp";   // primary drafter family ("mtp", "dspark", "dfly2")
    std::string default_drafting  = "auto";  // default --drafting mode ("auto" or "off" on CPU/unsupported)
    int32_t     draft_window      = 4;       // default speculative verify window
    float       draft_floor       = 0.50f;   // default acceptance/confidence floor
    float       temperature       = 1.0f;    // V1 MODEL_DEFAULTS / QUANT_SAMPLING temperature
    float       top_p             = 0.95f;   // V1 MODEL_DEFAULTS / QUANT_SAMPLING top_p
    int32_t     top_k             = 0;       // 0 = disabled (20 for qwen4moe / ds4 Maya-XS)
    float       min_p             = 0.0f;    // 0 = disabled (0.005 for nemochonk, 0.05 for glm53 Maya-XS)
    int32_t     thinking_budget   = 32768;   // 0 = unlimited (ik2), 8192 (glm53 Maya-XS), 32768 default
    std::string reasoning_effort  = "high";  // "max" (glm53), "high" (all other 5)
    bool        ablate_default    = false;   // V1 serve/models.py default: off unless opted in
    bool        draft_resident_only = false; // ik2: only load drafter if full expert set stays resident in VRAM
};

inline int64_t clamp_default_context(int64_t target_ctx, int64_t trained_ctx) noexcept {
    int64_t ctx = target_ctx > 0 ? target_ctx : 32768;
    if (trained_ctx > 0 && ctx > trained_ctx) ctx = trained_ctx;
    return std::max<int64_t>(16, ctx);
}

inline ModelRuntimeDefaults resolve_model_runtime_defaults(const std::string &raw_model_id,
                                                           const std::string &raw_backend,
                                                           bool repeatable,
                                                           int64_t requested_ctx = 0,
                                                           int64_t trained_ctx = 0,
                                                           const std::string &raw_quant_hint = "",
                                                           const char *indexer_quant_env = nullptr) {
    ModelRuntimeDefaults out{};
    const std::string mid   = to_lower_trim(raw_model_id);
    const std::string be    = to_lower_trim(raw_backend);
    const std::string quant = to_lower_trim(raw_quant_hint);
    const bool is_cpu       = (be.empty() || be == "cpu");
    const bool is_sycl      = (be == "sycl" || be == "intel");
    const bool is_maya_xs   = (quant.find("maya-xs") != std::string::npos || quant == "xs" ||
                               quant == "maya_xs" || quant == "1214-maya-xs");

    out.model_id         = mid;
    out.default_drafting = is_cpu ? "off" : "auto";
    out.ablate_default   = false;

    const char *iq_env = indexer_quant_env != nullptr ? indexer_quant_env : std::getenv("MAYA_INDEXER_QUANT");
    const int   iq_tri = parse_tri_flag(iq_env);

    if (mid == "qwen4moe") {
        out.default_context  = clamp_default_context(32768, trained_ctx);
        out.kv_preferred_v1  = "q8";
        out.kv_format        = (repeatable || is_cpu) ? (repeatable ? "f32" : "f16") : "q8";
        out.default_drafter  = "mtp";
        out.default_drafting = (is_cpu || is_sycl) ? "off" : "auto";
        out.draft_window     = 4;
        out.draft_floor      = 0.50f;
        out.temperature      = 1.0f;
        out.top_p            = 0.95f;
        out.top_k            = 20;
        out.min_p            = 0.0f;
        out.thinking_budget  = 32768;
        out.reasoning_effort = "high";
    } else if (mid == "glm53") {
        const int64_t base_ctx = is_maya_xs ? 131072 : 32768;
        out.default_context    = clamp_default_context(base_ctx, trained_ctx);
        out.kv_preferred_v1    = "q8";
        // q4k_glm53.h implements latent KV in f16/f32 (gpu_model upgrades q8->f16) and int8 indexer keys (idx_fmt=1).
        out.kv_format          = repeatable ? "f32" : (is_cpu ? "f32" : "f16");
        out.indexer_quant      = (!is_cpu && !repeatable) ? (iq_tri != 0) : false;
        out.default_drafter    = "mtp";
        out.default_drafting   = (is_cpu || is_sycl) ? "off" : "auto";
        out.draft_window       = 4;
        out.draft_floor        = 0.50f;
        out.temperature        = is_maya_xs ? 0.7f : 1.0f;
        out.top_p              = 0.95f;
        out.top_k              = 0;
        out.min_p              = is_maya_xs ? 0.05f : 0.0f;
        out.thinking_budget    = is_maya_xs ? 8192 : 32768;
        out.reasoning_effort   = "max";
    } else if (mid == "ds4") {
        out.default_context  = clamp_default_context(65536, trained_ctx);
        out.kv_preferred_v1  = "mla_fp4";
        // Keep initial GPU KV at f16 (kv_is_default=true) so gpu_model preserves automatic small-VRAM mla_fp4 promotion.
        out.kv_format        = repeatable ? "f32" : (is_cpu ? "f32" : "f16");
        out.indexer_quant    = (!is_cpu && !repeatable && iq_tri == 1);
        out.default_drafter  = "dspark";
        out.default_drafting = is_cpu ? "off" : "auto";
        out.draft_window     = 4;
        out.draft_floor      = 0.50f;
        out.temperature      = is_maya_xs ? 0.6f : 1.0f;
        out.top_p            = is_maya_xs ? 0.95f : 1.0f;
        out.top_k            = is_maya_xs ? 20 : 0;
        out.min_p            = 0.0f;
        out.thinking_budget  = 32768;
        out.reasoning_effort = "high";
    } else if (mid == "hy4") {
        out.default_context  = clamp_default_context(65536, trained_ctx);
        const int64_t eff_ctx = requested_ctx > 0 ? requested_ctx : out.default_context;
        out.kv_preferred_v1  = (eff_ctx >= kHy4KvAutoQ8CtxThreshold) ? "q8" : "f16";
        out.kv_format        = repeatable ? "f32" : (is_cpu ? "f32" : out.kv_preferred_v1);
        out.default_drafter  = "dfly2";
        out.default_drafting = is_cpu ? "off" : "auto";
        out.draft_window     = 5;
        out.draft_floor      = 0.80f;
        out.temperature      = 0.9f;
        out.top_p            = 1.0f;
        out.top_k            = 0;
        out.min_p            = 0.0f;
        out.thinking_budget  = 32768;
        out.reasoning_effort = "high";
    } else if (mid == "ik2") {
        out.default_context     = clamp_default_context(32768, trained_ctx);
        out.kv_preferred_v1     = "fp8";
        out.kv_format           = repeatable ? "f32" : (is_cpu ? "f32" : "fp8");
        out.default_drafter     = "dspark";
        out.default_drafting    = is_cpu ? "off" : "auto";
        out.draft_window        = 4;
        out.draft_floor         = 0.50f;
        out.temperature         = 1.0f;
        out.top_p               = 1.0f;
        out.top_k               = 0;
        out.min_p               = 0.0f;
        out.thinking_budget     = 0;
        out.reasoning_effort    = "high";
        out.draft_resident_only = true;
    } else if (mid == "nemochonk") {
        out.default_context  = clamp_default_context(32768, trained_ctx);
        const int64_t eff_ctx = requested_ctx > 0 ? requested_ctx : out.default_context;
        const auto nc_kv = resolve_nemochonk_kv_format("auto", "", "", repeatable, 256ull, 256ull, 128ull, eff_ctx);
        out.kv_preferred_v1  = (eff_ctx >= kNemochonkKvAutoSwitchCtx) ? "q8" : "f16";
        out.kv_format        = nc_kv.ok ? nc_kv.format : (repeatable ? "f32" : "f16");
        out.default_drafter  = "mtp";
        out.default_drafting = is_cpu ? "off" : "auto";
        out.draft_window     = 4;
        out.draft_floor      = 0.50f;
        out.temperature      = 1.0f;
        out.top_p            = 1.0f;
        out.top_k            = 0;
        out.min_p            = 0.005f;
        out.thinking_budget  = 32768;
        out.reasoning_effort = "high";
    }
    return out;
}

// Clean-room V1-parity drafter VRAM reservation estimator across all 6 models:
//   - hy4 mtp: 0.56 * raw_bytes when BF16 (rounded to Q8_0 at load) else 1.0 * raw_bytes
//   - hy4 dfly2: raw_bytes + 32 MiB extra scratch
//   - ds4 dspark: rounded up to 32 MiB granularity step
//   - nemochonk mtp: raw_bytes + 1 extra sparse MTP layer KV (680 B/row Q8, 1280 B/row F16, 2560 B/row F32)
//   - ik2 dspark: raw_bytes (caller checks draft_resident_only invariant so experts remain VRAM-resident)
//   - qwen4moe / glm53: raw_bytes (+ 32 MiB scratch margin)
inline uint64_t estimate_drafter_vram_reserve_bytes(const std::string &raw_model_id,
                                                    const std::string &raw_drafter_kind,
                                                    uint64_t drafter_raw_bytes,
                                                    int64_t n_ctx = 0,
                                                    int parallel = 1,
                                                    const std::string &kv_format = "f16",
                                                    bool mtp_weights_are_bf16 = false) noexcept {
    constexpr uint64_t kStep32MiB = 32ull * kMiB;
    auto round_up_32m = [](uint64_t b) noexcept -> uint64_t {
        constexpr uint64_t kStep = 32ull * kMiB;
        if (b == 0ull) return 0ull;
        const uint64_t rem = b % kStep;
        if (rem == 0ull) return b;
        return (b > UINT64_MAX - (kStep - rem)) ? UINT64_MAX : (b + (kStep - rem));
    };
    const std::string mid = to_lower_trim(raw_model_id);
    const std::string dk  = to_lower_trim(raw_drafter_kind);
    if (dk.empty() || dk == "off" || dk == "none") return 0ull;

    if (mid == "hy4") {
        if (dk == "dfly2" || dk == "dfly2.1") {
            return (drafter_raw_bytes > UINT64_MAX - kStep32MiB) ? UINT64_MAX : (drafter_raw_bytes + kStep32MiB);
        }
        // hy4 mtp: BF16 matrices round to Q8_0 at load (0.56 factor); pre-quantized keeps 1.0x.
        const double scale = mtp_weights_are_bf16 ? 0.56 : 1.0;
        return static_cast<uint64_t>(std::ceil(static_cast<double>(drafter_raw_bytes) * scale));
    }
    if (mid == "ds4") {
        return round_up_32m(drafter_raw_bytes);
    }
    if (mid == "nemochonk") {
        const std::string kv = to_lower_trim(kv_format);
        const uint64_t row_b = (kv == "f32" || kv == "fp32") ? 2560ull
                               : ((kv == "q8" || kv == "q8_0" || kv == "int8") ? 680ull : 1280ull);
        const uint64_t rows  = (n_ctx > 0) ? static_cast<uint64_t>(n_ctx) : 0ull;
        const uint64_t par   = static_cast<uint64_t>(std::max(1, parallel));
        const uint64_t kv_b  = (rows > 0ull && row_b <= UINT64_MAX / rows && (rows * row_b) <= UINT64_MAX / par)
                                   ? (rows * row_b * par)
                                   : 0ull;
        return (drafter_raw_bytes > UINT64_MAX - kv_b) ? UINT64_MAX : (drafter_raw_bytes + kv_b);
    }
    if (mid == "ik2") {
        return drafter_raw_bytes;
    }
    // qwen4moe / glm53 / generic: raw drafter weights + 32 MiB working scratch.
    if (drafter_raw_bytes == 0ull) return 0ull;
    return (drafter_raw_bytes > UINT64_MAX - kStep32MiB) ? UINT64_MAX : (drafter_raw_bytes + kStep32MiB);
}

}  // namespace maya::policy
