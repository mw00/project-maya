// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Phase C.2 (#2008, #2014):
// - DS4 DSpark 2-block chaining gate, block-2 trim, sampled drafting knobs
//   (DS4_DSPARK_CHAIN, DS4_DSPARK_CHAIN_CUM, DS4_DSPARK_CHAIN_C4, DS4_DSPARK_CHAIN_SCALE,
//   DS4_DSPARK_SAMPLE, DS4_DSPARK_QTEMP).
// - Per-sequence MtpGraphCache compatible with `--parallel N` (#2014, #2096).
// - Bit-exact lower-bound coarse pre-filter top-k selector (#2014 sampler_kernel).
// - Prompt-chunk token embedding deduplication (#2008 upload_chunk_embed).

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace maya::draft {

// #2008: Prompt-chunk token embedding deduplication.
// Maps tokens[0..n-1] to a compact unique_tokens list and per-position index tok_map[t]
// such that unique_tokens[tok_map[t]] == tokens[t], minimizing PCIe H2D traffic on
// repetitive prompts.
struct ChunkEmbedDedup {
    std::vector<uint32_t> unique_tokens;
    std::vector<int32_t> tok_map;
};

ChunkEmbedDedup dedup_chunk_tokens(const uint32_t *tokens, size_t n);

// #2014: Opt-in 2-block chained DSpark policy & sampled drafting configuration.
struct DSparkChainConfig {
    bool chain_enabled = false;     // DS4_DSPARK_CHAIN=1
    float chain_cum_min = 0.55f;    // DS4_DSPARK_CHAIN_CUM: cumulative block-1 confidence gate
    float chain_last_min = 0.65f;   // DS4_DSPARK_CHAIN_C4: last block-1 token confidence gate
    float chain_scale = 1.0f;       // DS4_DSPARK_CHAIN_SCALE: block-2 confidence scale
    bool sample_drafts = false;     // DS4_DSPARK_SAMPLE=1: draw drafts from q for sampled requests
    float q_temp_scale = 1.0f;      // DS4_DSPARK_QTEMP: draft temperature multiplier

    static DSparkChainConfig from_env();
};

// Decides whether block 1 (conf[0..n_b1-1]) qualifies for chaining a second DSpark block.
bool should_chain_dspark_block2(const DSparkChainConfig &cfg, const float *b1_conf, uint32_t n_b1,
                                uint32_t b1_block_drafts, uint32_t max_drafts, uint32_t max_n);

// Computes exact trimmed block-2 output rows: T2_out = min(2*T, max_drafts, max_n) - T.
uint32_t dspark_block2_trim_rows(uint32_t b1_drafts, uint32_t max_drafts, uint32_t max_n);

// #2014: Per-sequence MTP / DSpark graph cache compatible with `--parallel N`.
struct MtpGraphKey {
    uint32_t seq_slot = 0;
    uint32_t n_tokens = 0;
    bool is_chain_block2 = false;

    bool operator==(const MtpGraphKey &o) const {
        return seq_slot == o.seq_slot && n_tokens == o.n_tokens && is_chain_block2 == o.is_chain_block2;
    }
};

struct MtpGraphKeyHash {
    size_t operator()(const MtpGraphKey &k) const noexcept {
        return (static_cast<size_t>(k.seq_slot) << 17) ^ (static_cast<size_t>(k.n_tokens) << 1) ^
               static_cast<size_t>(k.is_chain_block2 ? 1u : 0u);
    }
};

class MtpGraphCache {
public:
    using DestroyFn = std::function<void(int32_t)>;

    explicit MtpGraphCache(DestroyFn destroy_fn = {});
    ~MtpGraphCache();

    MtpGraphCache(const MtpGraphCache &) = delete;
    MtpGraphCache &operator=(const MtpGraphCache &) = delete;

    // Returns cached graph handle (>= 0) or -1 on miss.
    int32_t find(const MtpGraphKey &key) const;
    // Inserts or replaces a graph handle for key (destroying any previous handle).
    void put(const MtpGraphKey &key, int32_t handle);
    // Invalidates all cached graphs belonging to seq_slot (e.g., on seq_free / seq_clear / KV resize).
    void invalidate_seq(uint32_t seq_slot);
    // Invalidates and destroys every cached graph.
    void invalidate_all();

    size_t size() const { return map_.size(); }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    DestroyFn destroy_;
    std::unordered_map<MtpGraphKey, int32_t, MtpGraphKeyHash> map_;
    mutable uint64_t hits_ = 0;
    mutable uint64_t misses_ = 0;
};

// #2014: Bit-exact lower-bound coarse pre-filter top-k selection (CPU reference of
// sampler_kernel's 1024-bucket ordered-float lower-bound pre-filter with exact fallback).
// Returns sorted top-k (logit descending, id ascending) pairs.
std::vector<std::pair<int32_t, float>> topk_coarse_prefilter(const float *logits, int32_t n_vocab, int32_t k);

}  // namespace maya::draft
