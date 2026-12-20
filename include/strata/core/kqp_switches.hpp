// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/kqp_switches.hpp - opt-in switch helpers for kquants parallel (Metal & consumer spill/tiers).
//
// Contract (AGENT-RULES-GPU.md §§1-2):
//   - Both master switches are OFF by default (unset or "0" preserves stock behavior byte-for-byte).
//   - STRATA_KQP_METAL=1 (+ STRATA_KQP_METAL_EXACT=1): Apple Metal M-series kquant C1, prompt & parallel batching.
//   - STRATA_KQP_SPILL=1 (+ STRATA_KQP_SPILL_EXACT=1): VRAM-constrained (8 GB / 16 GB) hot-set protection & offload.
//   - Device/card matching is checked explicitly; unsupported devices refuse cleanly without crash or wrong answers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline bool kqp_env_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool kqp_env_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

// ---- Apple Metal M-series kquant optimizations ----
inline bool kqp_metal_enabled() noexcept {
    return kqp_env_on("STRATA_KQP_METAL");
}

inline bool kqp_metal_exact() noexcept {
    return kqp_env_on("STRATA_KQP_METAL_EXACT") || kqp_env_on("STRATA_EXACT");
}

inline bool kqp_metal_fast() noexcept {
    return kqp_metal_enabled() && !kqp_metal_exact();
}

/// Match real Apple Silicon M-series GPUs (e.g. "Apple M1...", "Apple M4...", "Apple M5 Max").
inline bool kqp_metal_device_ok(const std::string& device_name) noexcept {
    return device_name.rfind("Apple M", 0) == 0;
}

inline bool kqp_metal_active_for(const std::string& device_name) noexcept {
    return kqp_metal_enabled() && kqp_metal_device_ok(device_name);
}

// ---- VRAM-constrained consumer spill / residency optimizations (8 GB / 16 GB tiers) ----
inline bool kqp_spill_enabled() noexcept {
    return kqp_env_on("STRATA_KQP_SPILL");
}

inline bool kqp_spill_exact() noexcept {
    return kqp_env_on("STRATA_KQP_SPILL_EXACT") || kqp_env_on("STRATA_EXACT");
}

inline bool kqp_spill_fast() noexcept {
    return kqp_spill_enabled() && !kqp_spill_exact();
}

/// Match discrete GPUs with finite VRAM (refuse cleanly on integrated/UMA or unknown 0-byte devices).
/// Active whenever experts actually spill (live_gpu_slots < total_expert_pairs) on a discrete GPU,
/// especially targeting 8 GB / 12 GB / 16 GB consumer cards.
inline bool kqp_spill_device_ok(bool discrete, uint64_t total_vram_bytes) noexcept {
    return discrete && total_vram_bytes > 0;
}

/// True when `profile` is empty or matches the synthetic uniform placeholder written by setup/adopt
/// (expert-major `(i % n_layers, i / n_layers)` or layer-major `(i / n_expert, i % n_expert)`).
inline bool kqp_profile_is_uniform(const std::vector<std::pair<int32_t, int32_t>>& profile,
                                   int64_t n_layers, int64_t n_expert) noexcept {
    if (profile.empty()) return true;
    const int64_t want = n_layers * n_expert;
    if (want <= 0 || (int64_t) profile.size() != want) return false;
    bool exp_major = true, lay_major = true;
    for (int64_t i = 0; i < want && (exp_major || lay_major); ++i) {
        const auto [l, e] = profile[(size_t) i];
        if (l != (int32_t) (i % n_layers) || e != (int32_t) (i / n_layers)) exp_major = false;
        if (l != (int32_t) (i / n_expert) || e != (int32_t) (i % n_expert)) lay_major = false;
    }
    return exp_major || lay_major;
}

/// Locate the bundled calibrated STRP profile (`qwen4_strp_ranks.bin`) for Qwen4-35B-A3B (40x256).
inline std::string kqp_find_strp_profile(const std::string& profile_hint, const std::string& pack_hint,
                                         const std::string& exe_path) {
    std::error_code ec;
    auto check = [&](const std::filesystem::path& p) -> std::string {
        if (!p.empty() && std::filesystem::is_regular_file(p, ec)) return p.string();
        return {};
    };
    if (const char* envp = std::getenv("STRATA_KQP_SPILL_PROFILE"); envp && envp[0]) {
        if (auto r = check(envp); !r.empty()) return r;
    }
    const std::string fname = "qwen4_strp_ranks.bin";
    std::vector<std::filesystem::path> dirs;
    if (!profile_hint.empty()) dirs.push_back(std::filesystem::path(profile_hint).parent_path());
    if (!exe_path.empty()) {
        auto ed = std::filesystem::path(exe_path).parent_path();
        dirs.push_back(ed);
        dirs.push_back(ed.parent_path() / "terminal" / "data");
        dirs.push_back(ed.parent_path() / "src" / "terminal" / "data");
        dirs.push_back(ed.parent_path().parent_path() / "terminal" / "data");
    }
    if (!pack_hint.empty()) {
        auto pd = std::filesystem::path(pack_hint);
        dirs.push_back(pd);
        dirs.push_back(pd.parent_path().parent_path() / "terminal" / "data");
        dirs.push_back(pd.parent_path().parent_path().parent_path() / "src" / "terminal" / "data");
    }
    dirs.push_back(std::filesystem::path("terminal") / "data");
    dirs.push_back(std::filesystem::path("data"));
    for (const auto& d : dirs) {
        if (auto r = check(d / fname); !r.empty()) return r;
    }
    return {};
}

/// Extended fast-adapt coverage range under STRATA_KQP_SPILL=1 (covers Q3_K 85% and Q3_K_XL 73% as well as Q4_K_S 63%).
inline bool kqp_spill_fast_adapt_applies(double cov) noexcept {
    return cov >= 0.25 && cov < 0.98;
}

/// Protected Zipf-head pin fraction against eviction when calibrated STRP is loaded.
inline double kqp_spill_pin_frac(double cov, bool calibrated_strp) noexcept {
    if (!calibrated_strp) return 0.0;
    if (cov >= 0.55) return 0.35;
    if (cov >= 0.20) return 0.20;
    return 0.0;
}

/// Decide whether missed experts should run 100% over PCIe on GPU (pcie_frac = 1.0, 0% CPU):
/// - True under STRATA_KQP_SPILL_EXACT=1 (eliminates CPU-vs-GPU 1-ULP rounding across all coverages and batch sizes).
/// - False in fast mode (STRATA_KQP_SPILL=1): keeping hybrid CPU+PCIe lets the CPU worker pool overlap missed experts
///   concurrently with GPU-resident experts (measured +10..15% faster on warm 4K/16K C1 and +7..22% on 8 GB cap & batch
///   compared to forcing pcie_frac = 1.0, which serializes PCIe transfers onto the GPU verify stream).
inline bool kqp_spill_want_all_gpu(bool exact, int /*batch*/, double /*cov*/, double /*pcie_gbps*/) noexcept {
    return exact;
}

/// Auto-size async layer l+1 cold-expert PCIe DMA prefetch ring (ForesightSwap) under STRATA_KQP_SPILL=1.
/// Returns 0 when switch is off, when all experts fit in VRAM, or when free VRAM headroom cannot safely hold the ring.
/// Does not alter router indices or weights -> 0.000000 ULP bit-exact!
inline int kqp_spill_fs_auto_slots(bool spill_active, bool all_resident, uint64_t total_vram_bytes,
                                   uint64_t free_vram_bytes, uint64_t bytes_per_slot_all_layers) noexcept {
    if (!spill_active || all_resident || bytes_per_slot_all_layers == 0) return 0;
    if (kqp_env_set("STRATA_FS_SLOTS")) return 0;   // explicit user override wins
    // Keep at least 192 MiB of VRAM safety headroom untouched so CUDA graphs / KV never OOM.
    constexpr uint64_t kHeadroom = 192ull << 20;
    if (free_vram_bytes <= kHeadroom) return 0;
    const uint64_t avail = free_vram_bytes - kHeadroom;
    const int target = (total_vram_bytes >= (12ull << 30)) ? 4 : 2;
    int s = target;
    while (s > 0 && (uint64_t) s * bytes_per_slot_all_layers > avail) --s;
    return s;
}

inline int kqp_spill_fs_auto_budget() noexcept { return 256; }
inline int kqp_spill_fs_auto_depth(bool pipelined) noexcept { return pipelined ? 4 : 2; }

}  // namespace strata::core
