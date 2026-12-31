// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// box_index.h - Unified Cache Phase 2: clean-room exact min-max bounding-box
// index for non-indexed dense dot-product attention layers (e.g., nemochonk
// dense fallback / long-context non-SWA layers).
//
// Each block of `block_size` (default 16) tokens per KV head stores conservative
// int8 bounds [floor(min_k / s), ceil(max_k / s)] with an FP16 scale rounded up
// so that for every token t in the block and every dimension d:
//     lo_q[d] * s <= k[t][d] <= hi_q[d] * s.
// Consequently, the bounding-box score
//     UB(q, b) = s * sum_d (q[d] >= 0 ? q[d] * hi_q[d] : q[d] * lo_q[d])
// is a mathematically guaranteed upper bound on max_{t in b} dot(q, k[t]).
//
// Zero trained MLP / LoRA weights; exact refresh_interval = 1.
#pragma once

#include "src/mem/kv_cold_store.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::kv {

struct BoxIndexConfig {
    uint32_t n_kv_heads       = 0;     // number of KV heads
    uint32_t head_dim         = 0;     // key dimension per head
    uint32_t block_size       = 16u;   // tokens per bounding-box block (default 16)
    uint32_t refresh_interval = 1u;    // exact refresh interval (must be 1 for strict soundness)
};

struct BoxQueryParams {
    uint32_t n_q_heads       = 0;    // query heads (must be a positive multiple of n_kv_heads)
    uint32_t top_k_blocks    = 32u;  // blocks selected per query head before union
    uint32_t neighbor_radius = 1u;   // [-r .. +r] neighbor block expansion (default 1)
    uint32_t sink_blocks     = 2u;   // always-included prefix sink blocks [0, sink_blocks)
    uint32_t local_blocks    = 4u;   // always-included trailing local window blocks
    uint32_t max_blocks      = 0u;   // optional hard cap on returned blocks (0 = uncapped union)
};

struct BoxIndexStats {
    uint64_t total_tokens      = 0;
    uint64_t total_blocks      = 0;
    uint64_t index_bytes       = 0;
    uint64_t appends           = 0;
    uint64_t queries           = 0;
    uint64_t blocks_scored     = 0;
    uint64_t blocks_selected   = 0;
    uint64_t truncations       = 0;
};

struct BoxSelection {
    std::vector<uint32_t> block_ids;      // sorted unique block IDs after per-head union + expansion
    uint32_t              n_pre_expand = 0;  // unique blocks before [-r..+r] neighbor expansion
};

class BoxIndex {
public:
    explicit BoxIndex(const BoxIndexConfig &cfg);
    ~BoxIndex() = default;

    BoxIndex(const BoxIndex &)            = default;
    BoxIndex &operator=(const BoxIndex &) = default;
    BoxIndex(BoxIndex &&) noexcept        = default;
    BoxIndex &operator=(BoxIndex &&) noexcept = default;

    const BoxIndexConfig &config() const { return cfg_; }
    uint32_t              n_tokens() const { return n_tokens_; }
    uint32_t              n_blocks() const { return n_blocks_; }
    size_t                index_bytes() const;
    BoxIndexStats         stats() const;

    // Append `count` contiguous tokens starting at `pos0` (must equal n_tokens()).
    // `keys` layout: [count][n_kv_heads][head_dim] contiguous FP32.
    void append_tokens(uint32_t pos0, uint32_t count, const float *keys);

    // Compute exact bounding-box upper-bound score UB(q, kv_head, block_id).
    float score_block(const float *q_head, uint32_t kv_head, uint32_t block_id) const;

    // Score all blocks for `q` ([n_q_heads][head_dim] FP32), select top-K per query head,
    // take the union across heads, apply [-neighbor_radius .. +neighbor_radius] expansion,
    // and include pinned sink + trailing local blocks.
    BoxSelection select_blocks(const float *q, const BoxQueryParams &params) const;

    // Convenience: select blocks and plan gap-coalesced sector-aligned ColdKvStore runs.
    std::vector<CoalescedRun> plan_cold_fetch(const float *q, const BoxQueryParams &params,
                                              size_t block_disk_bytes, uint32_t max_gap_blocks,
                                              size_t max_span_bytes) const;

    // Truncate index to `new_token_count` tokens (must be <= n_tokens()).
    // If `new_token_count` falls inside a block (not a multiple of block_size) and
    // `tail_keys` is provided ([rem][n_kv_heads][head_dim]), recomputes exact tight
    // bounds for the partial tail block; if `tail_keys` is null, preserves conservative
    // upper/lower bounds (still mathematically sound, never underestimates).
    void truncate(uint32_t new_token_count, const float *tail_keys = nullptr);

    void clear();

    // Exact binary round-trip for Q4RS state checkpoints.
    void serialize(std::vector<uint8_t> &out) const;
    static BoxIndex deserialize(const uint8_t *data, size_t nbytes);

    // Direct read-only accessors for GPU upload or inspection.
    const int8_t   *block_lo(uint32_t kv_head, uint32_t block_id) const;
    const int8_t   *block_hi(uint32_t kv_head, uint32_t block_id) const;
    uint16_t        block_scale_f16(uint32_t kv_head, uint32_t block_id) const;
    float           block_scale_f32(uint32_t kv_head, uint32_t block_id) const;

private:
    void ensure_block_capacity(uint32_t want_blocks);
    void quantize_active_block(uint32_t block_id);
    void reset_active_block_bounds();

    BoxIndexConfig cfg_{};
    uint32_t       n_tokens_ = 0;
    uint32_t       n_blocks_ = 0;
    uint32_t       cap_blocks_ = 0;

    // Compact quantized storage: [block_id][kv_head][head_dim] int8 + [block_id][kv_head] FP16 scale.
    std::vector<int8_t>   lo_q_;
    std::vector<int8_t>   hi_q_;
    std::vector<uint16_t> scale_f16_;

    // Exact FP32 running bounds for the currently open (last) block so incremental
    // single-token decode appends never accumulate quantization drift.
    std::vector<float>    tail_min_;
    std::vector<float>    tail_max_;
    bool                  tail_valid_ = false;

    mutable BoxIndexStats stats_{};
};

}  // namespace maya::kv
