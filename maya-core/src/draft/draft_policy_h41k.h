// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// draft_policy_h41k.h - Wave-4B Tier-2 H41k shared-core policies:
//   - #2069: quant-block-aligned TP weight/shard byte ranges (`align_tp_byte_range`, `split_tp_quant_ranges`)
//   - #1816: DraftPolicy least-squares quadratic verify cost fit (`t(k) = c0 + c1*k + c2*k^2`)
//            + `MAYA_DS4_DRAFT_MAX` (`parse_ds4_draft_max`)
//   - #1280: 16-token Hy4 copy-draft verify window support (`kHy4CopyDraftMax = 16`)
//   - #2052: tied `token_embd.weight` / `output.weight` deduplication (`dedup_tied_embed_output`)
#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <vector>

namespace maya::draft {

// -----------------------------------------------------------------------------
// #2069: Quant-block-aligned TP byte ranges
// -----------------------------------------------------------------------------

struct TpByteRange {
    uint64_t begin_byte  = 0;  // inclusive byte offset aligned to quant block size
    uint64_t end_byte    = 0;  // exclusive byte offset aligned to quant block size
    uint64_t begin_elem  = 0;  // inclusive element offset aligned to block_elems
    uint64_t end_elem    = 0;  // exclusive element offset aligned to block_elems
    uint64_t block_bytes = 0;  // bytes per single quant block
    uint32_t block_elems = 0;  // elements per single quant block

    uint64_t byte_len() const { return end_byte > begin_byte ? (end_byte - begin_byte) : 0ull; }
    uint64_t elem_count() const { return end_elem > begin_elem ? (end_elem - begin_elem) : 0ull; }
    bool     aligned() const {
        return block_bytes > 0 && (begin_byte % block_bytes) == 0 && (end_byte % block_bytes) == 0 &&
               begin_byte <= end_byte;
    }
};

// Aligns [req_begin_byte, req_end_byte) within [0, total_bytes] to exact quant-block boundaries
// for `q4_type` (using q4::get_type_info / q4::row_bytes) so split TP reads never tear a quant block.
TpByteRange align_tp_byte_range(uint32_t q4_type, uint64_t req_begin_byte, uint64_t req_end_byte,
                                uint64_t total_bytes);

// Partitions a quantized row of `total_elems` elements across `world_size` TP ranks into
// contiguous, non-overlapping, quant-block-aligned byte/element ranges.
std::vector<TpByteRange> split_tp_quant_ranges(uint32_t q4_type, uint64_t total_elems, uint32_t world_size);

// -----------------------------------------------------------------------------
// #1816: DraftPolicy quadratic cost fit + MAYA_DS4_DRAFT_MAX
// -----------------------------------------------------------------------------

inline constexpr int kDraftMaxHardCap = 16;

// Parses MAYA_DS4_DRAFT_MAX (or env_override when non-null). Falls back to default_max when unset/invalid,
// and clamps to [1, kDraftMaxHardCap].
int parse_ds4_draft_max(int default_max, const char *env_override = nullptr);

struct QuadraticCostFit {
    double c0    = 0.0;
    double c1    = 0.0;
    double c2    = 0.0;
    bool   valid = false;

    double eval(double k) const { return c0 + c1 * k + c2 * k * k; }
};

class DraftPolicy {
  public:
    explicit DraftPolicy(int max_drafts = 8);

    void set_max_drafts(int max_drafts);
    int  max_drafts() const { return max_drafts_; }

    // Record an observed verify round timing (k drafted tokens, verify latency in ms).
    void observe_timing(int k, double verify_ms);

    // Record observed draft acceptance counts (proposed >= 0, 0 <= accepted <= proposed).
    void observe_accept(int proposed, int accepted);

    double accept_rate() const;
    size_t timing_samples() const { return samples_.size(); }

    // Fits t(k) = c0 + c1*k + c2*k^2 via least-squares normal equations.
    QuadraticCostFit fit() const;

    // Selects optimal draft count k* in [0, max_drafts_] maximizing expected tokens per ms:
    //   E[tokens(k)] / t(k), where E[tokens(k)] = sum_{i=0}^{k} alpha^i.
    // Pass alpha_override in [0, 1] to evaluate for a fixed acceptance probability, or < 0 to use observed rate.
    int optimal_k(double alpha_override = -1.0) const;

    void reset();

  private:
    struct Sample {
        int    k  = 0;
        double ms = 0.0;
    };

    int                 max_drafts_ = 8;
    std::vector<Sample> samples_;
    double              acc_num_ = 0.0;
    double              acc_den_ = 0.0;
};

// -----------------------------------------------------------------------------
// #1280: 16-token Hy4 copy-draft verify support
// -----------------------------------------------------------------------------

inline constexpr uint32_t kHy4CopyDraftMax = 16u;

// Computes the effective Hy4 copy-draft verify window (up to kHy4CopyDraftMax = 16 tokens),
// bounded by remaining context room without clamping at 8.
uint32_t hy4_copy_draft_verify_window(uint32_t requested_drafts, uint32_t remaining_ctx);

// -----------------------------------------------------------------------------
// #2052: Tied token_embd.weight / output.weight deduplication
// -----------------------------------------------------------------------------

struct TiedEmbedDedupResult {
    bool     tied        = false;
    uint64_t bytes_saved = 0;
};

// Detects when token_embd.weight and output.weight are tied (same pointer, shared data pointer,
// or byte-identical shape/type/payload) so GPU loaders upload once and avoid duplicate VRAM allocation.
TiedEmbedDedupResult dedup_tied_embed_output(const q4::gguf_tensor *tok_embd,
                                             const q4::gguf_tensor *output_w);

}  // namespace maya::draft
