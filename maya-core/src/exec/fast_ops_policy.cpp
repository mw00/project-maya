// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// fast_ops_policy.cpp - Implementation of H41j2 Track 3A/3B fast-op policies,
// DS4 #2108/#2137 helpers, same-vendor APU helper planner, and HY4_LEND (#1432).
#include "fast_ops_policy.h"

#include "ds4_v1243_policy.h"
#include "nc_ik2_v1243_helpers.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace maya::exec {
namespace {

bool env_bool_opt(const char *primary, const char *fallback, bool default_val) {
    const char *v = std::getenv(primary);
    if ((v == nullptr || *v == '\0') && fallback != nullptr) {
        v = std::getenv(fallback);
    }
    if (v == nullptr || *v == '\0') return default_val;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0;
}

int env_int_opt(const char *primary, const char *fallback, int default_val) {
    const char *v = std::getenv(primary);
    if ((v == nullptr || *v == '\0') && fallback != nullptr) {
        v = std::getenv(fallback);
    }
    if (v == nullptr || *v == '\0') return default_val;
    char *end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    return static_cast<int>(parsed);
}

std::string to_lower_ascii(const std::string &s) {
    std::string out = s;
    for (char &c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

}  // namespace

FastOpsConfig FastOpsConfig::from_env() {
    FastOpsConfig cfg{};
    cfg.ik2_cape_pool      = std::max(0, env_int_opt("MAYA_IK2_CAPE_POOL", "IK2_CAPE_POOL", 0));
    cfg.ik2_case_skip      = std::max(0, env_int_opt("MAYA_IK2_CASE_SKIP", "IK2_CASE_SKIP", 0));
    cfg.ik2_profimoe       = maya::v1243::ik2_parse_profimoe_drop(std::getenv("MAYA_IK2_PROFIMOE"));
    cfg.nc_seal4           = env_bool_opt("MAYA_NC_SEAL4", nullptr, false);
    cfg.nc_q8_float_gemv   = env_bool_opt("MAYA_NC_Q8_FLOAT_GEMV", nullptr, true);
    cfg.ds4_sdot4_indexer  = env_bool_opt("MAYA_DS4_SDOT4_INDEXER", nullptr, true);
    cfg.ds4_mxfp4_down_r2  = env_bool_opt("MAYA_DS4_MXFP4_DOWN_R2", nullptr, true);
    cfg.hy4_row_top_2stage = env_bool_opt("MAYA_HY4_ROW_TOP_2STAGE", nullptr, true);
    cfg.hy4_mla_prompt_f16 = env_bool_opt("MAYA_HY4_MLA_PROMPT_F16", nullptr, true);
    cfg.hy4_lend           = env_bool_opt("MAYA_HY4_LEND", "HY4_LEND", false);
    return cfg;
}

bool allow_nc_q8_float_gemv(uint32_t T, int32_t n_in, int32_t n_out, bool is_q8_0,
                            bool repeatable, bool env_enabled) noexcept {
    if (!env_enabled || repeatable || !is_q8_0) return false;
    if (T < 1u || T > 8u) return false;
    if (n_in <= 0 || (n_in & 31) != 0 || n_out <= 0) return false;
    return true;
}

bool allow_nc_seal4_codec(int32_t dim, bool kv_is_seal4, bool env_enabled) noexcept {
    if (!kv_is_seal4 && !env_enabled) return false;
    return dim > 0 && (dim & 31) == 0;
}

bool allow_hy4_row_top_2stage(uint32_t n_rows, uint32_t n_cols, bool env_enabled) noexcept {
    if (!env_enabled) return false;
    return n_rows >= 1u && n_rows <= 64u && n_cols >= 64u;
}

bool allow_hy4_mla_prompt_f16(uint32_t T, uint32_t H, uint32_t KM, uint32_t KL,
                              bool is_f16_kv, bool has_sinks, bool sparse_mode,
                              bool env_enabled) noexcept {
    if (!env_enabled || !is_f16_kv || has_sinks || sparse_mode) return false;
    return T >= 16u && H >= 1u && KM == 192u && KL == 128u;
}

bool allow_ds4_sdot4_indexer(const std::string &arch, int cuda_cc, int32_t IH, int32_t ID,
                             int32_t n_keys, bool is_i8_keys, bool env_enabled) noexcept {
    if (!env_enabled || !is_i8_keys) return false;
    if (IH <= 0 || ID <= 0 || (ID & 3) != 0 || n_keys <= 0) return false;
    return maya::ds4::arch_supports_sdot4_indexer(arch, cuda_cc);
}

bool allow_ds4_mxfp4_down_r2(int ne_bucket, int n_embd, uint32_t grid_x,
                             bool is_mxfp4, bool env_enabled) noexcept {
    if (!env_enabled || !is_mxfp4) return false;
    return maya::ds4::allow_mx_down_rows2(ne_bucket, n_embd, grid_x);
}

// -----------------------------------------------------------------------------
// DS4 #2108 & #2137
// -----------------------------------------------------------------------------

uint32_t ds4_prompt_chunk_cap(uint32_t requested_chunk, uint64_t free_vram_bytes,
                              uint64_t per_tok_scratch_bytes, uint64_t reserve_bytes,
                              uint32_t min_chunk) noexcept {
    if (requested_chunk == 0u) return min_chunk;
    if (per_tok_scratch_bytes == 0u) return requested_chunk;
    const uint64_t usable = (free_vram_bytes > reserve_bytes) ? (free_vram_bytes - reserve_bytes) : 0u;
    const uint64_t fit    = usable / per_tok_scratch_bytes;
    if (fit == 0u) return std::min(requested_chunk, min_chunk);
    const uint32_t clamped = static_cast<uint32_t>(std::min<uint64_t>(requested_chunk, fit));
    return std::max<uint32_t>(std::min(requested_chunk, min_chunk), clamped);
}

bool ds4_should_stream_layer(uint64_t layer_bytes, uint64_t remaining_vram_bytes,
                             uint64_t reserve_bytes, bool currently_streamed,
                             uint64_t hysteresis_bytes) noexcept {
    const uint64_t needed_keep = layer_bytes + reserve_bytes;
    if (currently_streamed) {
        // Require extra hysteresis headroom before promoting a streamed layer back to resident VRAM.
        return remaining_vram_bytes < needed_keep + hysteresis_bytes;
    }
    return remaining_vram_bytes < needed_keep;
}

// -----------------------------------------------------------------------------
// Same-Vendor APU Helper Planner
// -----------------------------------------------------------------------------

GpuVendor detect_gpu_vendor(const std::string &name_or_backend) noexcept {
    const std::string low = to_lower_ascii(name_or_backend);
    if (low.find("nvidia") != std::string::npos || low.find("geforce") != std::string::npos ||
        low.find("rtx") != std::string::npos || low.find("cuda") != std::string::npos) {
        return GpuVendor::nvidia;
    }
    if (low.find("amd") != std::string::npos || low.find("radeon") != std::string::npos ||
        low.find("gfx") != std::string::npos || low.find("hip") != std::string::npos ||
        low.find("rocm") != std::string::npos) {
        return GpuVendor::amd;
    }
    if (low.find("intel") != std::string::npos || low.find("arc") != std::string::npos ||
        low.find("sycl") != std::string::npos || low.find("battlemage") != std::string::npos) {
        return GpuVendor::intel;
    }
    if (low.find("apple") != std::string::npos || low.find("metal") != std::string::npos) {
        return GpuVendor::apple;
    }
    return GpuVendor::unknown;
}

ApuHelperPlan plan_same_vendor_apu_helper(const ApuDeviceDesc &discrete_gpu,
                                          const std::vector<ApuDeviceDesc> &candidates,
                                          uint64_t system_ram_avail_bytes,
                                          uint64_t reserve_bytes) {
    ApuHelperPlan plan{};
    if (discrete_gpu.vendor == GpuVendor::unknown || discrete_gpu.integrated) {
        plan.reason = "primary_not_discrete_known_vendor";
        return plan;
    }
    const uint64_t ram_cap = system_ram_avail_bytes / 2u;
    if (ram_cap <= reserve_bytes) {
        plan.reason = "insufficient_host_ram_headroom";
        return plan;
    }

    int best_idx = -1;
    uint64_t best_budget = 0u;
    for (const auto &c : candidates) {
        if (!c.integrated || c.index == discrete_gpu.index) continue;
        if (c.vendor != discrete_gpu.vendor) continue;  // strict same-vendor guard
        const uint64_t raw_cap = std::min(c.free_bytes, ram_cap);
        if (raw_cap <= reserve_bytes) continue;
        const uint64_t usable = raw_cap - reserve_bytes;
        if (usable > best_budget) {
            best_budget = usable;
            best_idx    = c.index;
        }
    }
    if (best_idx < 0 || best_budget == 0u) {
        plan.reason = "no_same_vendor_apu_with_headroom";
        return plan;
    }
    plan.eligible     = true;
    plan.helper_index = best_idx;
    plan.budget_bytes = best_budget;
    plan.reason       = "ok_same_vendor_apu";
    return plan;
}

// -----------------------------------------------------------------------------
// Reversible HY4_LEND Idle Prompt-Arena Lending (#1432)
// -----------------------------------------------------------------------------

PromptArenaLender::PromptArenaLender(uint64_t arena_bytes, bool enabled) noexcept
    : enabled_(enabled), arena_bytes_(arena_bytes) {}

void PromptArenaLender::configure(uint64_t arena_bytes, bool enabled) noexcept {
    if (lent_bytes_ > 0u) {
        reclaim_for_prefill();
    }
    arena_bytes_ = arena_bytes;
    enabled_     = enabled;
}

uint64_t PromptArenaLender::lend_for_decode(uint64_t requested_bytes) noexcept {
    if (!enabled_ || requested_bytes == 0u || arena_bytes_ <= lent_bytes_) return 0u;
    const uint64_t avail = arena_bytes_ - lent_bytes_;
    const uint64_t grant = std::min(requested_bytes, avail);
    if (grant == 0u) return 0u;
    lent_bytes_ += grant;
    if (lent_bytes_ > peak_lent_bytes_) peak_lent_bytes_ = lent_bytes_;
    ++generation_;
    ++total_lends_;
    return grant;
}

uint64_t PromptArenaLender::reclaim_for_prefill() noexcept {
    if (lent_bytes_ == 0u) return 0u;
    const uint64_t reclaimed = lent_bytes_;
    lent_bytes_ = 0u;
    ++generation_;
    ++total_reclaims_;
    return reclaimed;
}

std::string PromptArenaLender::check() const {
    if (lent_bytes_ > arena_bytes_) return "lent_bytes exceeds arena_bytes";
    if (!enabled_ && lent_bytes_ > 0u) return "lent_bytes non-zero while disabled";
    if (peak_lent_bytes_ > arena_bytes_) return "peak_lent_bytes exceeds arena_bytes";
    return {};
}

}  // namespace maya::exec
