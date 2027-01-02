// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// fast_ops_policy.h - Shared-core Track 3A/3B fast-op admission policies,
// DS4 #2108/#2137/#2199 policy helpers, same-vendor APU helper planner,
// and reversible HY4_LEND idle prompt-arena lending (#1432).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::exec {

// -----------------------------------------------------------------------------
// 1. Track 3A/3B Fast-Op Runtime Configuration & Eligibility Predicates
// -----------------------------------------------------------------------------

struct FastOpsConfig {
    int  ik2_cape_pool      = 0;     // MAYA_IK2_CAPE_POOL / IK2_CAPE_POOL (0 = off, >K = pool size)
    int  ik2_case_skip      = 0;     // MAYA_IK2_CASE_SKIP / IK2_CASE_SKIP (0 = off, 1..K-1)
    int  ik2_profimoe       = 0;     // MAYA_IK2_PROFIMOE (0 = off, 1 -> drop 2 of 8, 2..4 = drop count)
    bool nc_seal4           = false; // MAYA_NC_SEAL4=1
    bool nc_q8_float_gemv   = true;  // MAYA_NC_Q8_FLOAT_GEMV (default on when eligible)
    bool ds4_sdot4_indexer  = true;  // MAYA_DS4_SDOT4_INDEXER (default on when arch supports sdot4)
    bool ds4_mxfp4_down_r2  = true;  // MAYA_DS4_MXFP4_DOWN_R2 (default on when shape eligible)
    bool hy4_row_top_2stage = true;  // MAYA_HY4_ROW_TOP_2STAGE (default on when n_keys > top_k)
    bool hy4_mla_prompt_f16 = true;  // MAYA_HY4_MLA_PROMPT_F16 (default on for FP16 prompt T >= 16)
    bool hy4_lend           = false; // MAYA_HY4_LEND / HY4_LEND (#1432 reversible prompt-arena lending)

    static FastOpsConfig from_env();
};

bool allow_nc_q8_float_gemv(uint32_t T, int32_t n_in, int32_t n_out, bool is_q8_0,
                            bool repeatable, bool env_enabled) noexcept;

bool allow_nc_seal4_codec(int32_t dim, bool kv_is_seal4, bool env_enabled) noexcept;

bool allow_hy4_row_top_2stage(uint32_t n_rows, uint32_t n_cols, bool env_enabled) noexcept;

bool allow_hy4_mla_prompt_f16(uint32_t T, uint32_t H, uint32_t KM, uint32_t KL,
                              bool is_f16_kv, bool has_sinks, bool sparse_mode,
                              bool env_enabled) noexcept;

bool allow_ds4_sdot4_indexer(const std::string &arch, int cuda_cc, int32_t IH, int32_t ID,
                             int32_t n_keys, bool is_i8_keys, bool env_enabled) noexcept;

bool allow_ds4_mxfp4_down_r2(int ne_bucket, int n_embd, uint32_t grid_x,
                             bool is_mxfp4, bool env_enabled) noexcept;

// -----------------------------------------------------------------------------
// 2. DS4 #2108 (VRAM-bounded prompt chunk cap) & #2137 (tier hysteresis)
// -----------------------------------------------------------------------------

// #2108: clamp prefill chunk size so per-token scratch fits within available VRAM headroom.
uint32_t ds4_prompt_chunk_cap(uint32_t requested_chunk, uint64_t free_vram_bytes,
                              uint64_t per_tok_scratch_bytes, uint64_t reserve_bytes,
                              uint32_t min_chunk = 32u) noexcept;

// #2137: decide whether a layer should remain streamed instead of resident when remaining VRAM
// hovers near reserve, applying hysteresis so layers do not thrash between tiers.
bool ds4_should_stream_layer(uint64_t layer_bytes, uint64_t remaining_vram_bytes,
                             uint64_t reserve_bytes, bool currently_streamed,
                             uint64_t hysteresis_bytes = (128ULL << 20)) noexcept;

// -----------------------------------------------------------------------------
// 3. Same-Vendor APU Helper Detection & Memory Budget Planner
// -----------------------------------------------------------------------------

enum class GpuVendor : uint8_t {
    unknown = 0,
    nvidia  = 1,
    amd     = 2,
    intel   = 3,
    apple   = 4,
};

GpuVendor detect_gpu_vendor(const std::string &name_or_backend) noexcept;

struct ApuDeviceDesc {
    int       index       = -1;
    GpuVendor vendor      = GpuVendor::unknown;
    bool      integrated  = false;
    uint64_t  total_bytes = 0;
    uint64_t  free_bytes  = 0;
};

struct ApuHelperPlan {
    bool        eligible      = false;
    int         helper_index  = -1;
    uint64_t    budget_bytes  = 0;
    std::string reason;
};

ApuHelperPlan plan_same_vendor_apu_helper(const ApuDeviceDesc &discrete_gpu,
                                          const std::vector<ApuDeviceDesc> &candidates,
                                          uint64_t system_ram_avail_bytes,
                                          uint64_t reserve_bytes);

// -----------------------------------------------------------------------------
// 4. Reversible HY4_LEND Idle Prompt-Arena Lending (#1432)
// -----------------------------------------------------------------------------

class PromptArenaLender {
public:
    PromptArenaLender() = default;
    PromptArenaLender(uint64_t arena_bytes, bool enabled) noexcept;

    void configure(uint64_t arena_bytes, bool enabled) noexcept;

    // Called during steady-state decode (T == 1) when the large prompt arena is idle.
    uint64_t lend_for_decode(uint64_t requested_bytes) noexcept;

    // Called before any prefill chunk (T > 1): atomically reclaims 100% of lent bytes.
    uint64_t reclaim_for_prefill() noexcept;

    bool     enabled() const noexcept { return enabled_; }
    uint64_t arena_bytes() const noexcept { return arena_bytes_; }
    uint64_t lent_bytes() const noexcept { return lent_bytes_; }
    uint64_t available_to_lend() const noexcept {
        return (enabled_ && arena_bytes_ > lent_bytes_) ? (arena_bytes_ - lent_bytes_) : 0u;
    }
    uint64_t generation() const noexcept { return generation_; }
    uint64_t total_lends() const noexcept { return total_lends_; }
    uint64_t total_reclaims() const noexcept { return total_reclaims_; }
    uint64_t peak_lent_bytes() const noexcept { return peak_lent_bytes_; }

    // Empty when all invariants hold.
    std::string check() const;

private:
    bool     enabled_         = false;
    uint64_t arena_bytes_     = 0;
    uint64_t lent_bytes_      = 0;
    uint64_t peak_lent_bytes_ = 0;
    uint64_t generation_      = 0;
    uint64_t total_lends_     = 0;
    uint64_t total_reclaims_  = 0;
};

}  // namespace maya::exec
