// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// prefix_block_pool.h - Content-addressed, reference-counted immutable prefix
// block pool (128-bit chained content hashing, Hot/Warm/Cold O_DIRECT L4
// multi-tier residency, and Q4RF recurrent checkpoint store) for cross-slot
// --parallel prefix sharing.
#pragma once

#include "src/mem/kv_cold_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::kv {

constexpr uint32_t kDefaultPrefixBlockTokens = 16u;

// 128-bit content hash for chained prefix blocks and Q4RF checkpoints.
struct Hash128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;

    bool is_zero() const noexcept { return lo == 0u && hi == 0u; }
    bool operator==(const Hash128 &o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Hash128 &o) const noexcept { return !(*this == o); }
    bool operator<(const Hash128 &o) const noexcept { return hi != o.hi ? hi < o.hi : lo < o.lo; }

    std::string to_hex() const;
};

struct Hash128Hasher {
    size_t operator()(const Hash128 &h) const noexcept {
        uint64_t x = h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        return static_cast<size_t>(x);
    }
};

// Compose a distinct layer_or_src_id incorporating a sub-stream tag (e.g. K vs V vs IK vs MLA).
inline uint32_t make_prefix_stream_id(uint32_t layer_or_src, uint32_t sub_stream) noexcept {
    return (layer_or_src << 8u) | (sub_stream & 0xffu);
}

// Inputs defining a content-addressed immutable prefix block key.
struct PrefixBlockKeyInput {
    std::string    model_key;
    uint32_t       kv_format        = 0u;
    uint32_t       layer_or_src_id  = 0u;
    Hash128        parent_block_hash{};
    const int32_t *token_ids        = nullptr;
    uint32_t       block_tokens     = kDefaultPrefixBlockTokens;
};

// Compute 128-bit chained content hash over
// (model_key, kv_format, layer_or_src_id, parent_block_hash, token_ids[0..block_tokens-1]).
Hash128 hash_prefix_block(const PrefixBlockKeyInput &in);

// Convenience overload accepting uint32_t token IDs.
Hash128 hash_prefix_block_u32(const std::string &model_key, uint32_t kv_format, uint32_t layer_or_src_id,
                              const Hash128 &parent_block_hash, const uint32_t *token_ids, uint32_t block_tokens);

// Compute a layer-independent 128-bit chained prefix token hash step for matching
// shared prefixes and keying Q4RF recurrent checkpoints at block/turn boundaries.
Hash128 hash_prefix_chain_step(const std::string &model_key, uint32_t kv_format,
                               const Hash128 &parent_chain_hash, const int32_t *token_ids, uint32_t count);

Hash128 hash_prefix_chain_step_u32(const std::string &model_key, uint32_t kv_format,
                                   const Hash128 &parent_chain_hash, const uint32_t *token_ids, uint32_t count);

// Compute 128-bit content hash for a Q4RF recurrent checkpoint at `token_pos`.
Hash128 hash_checkpoint_key(const std::string &model_key, uint32_t kv_format,
                            const Hash128 &prefix_chain_hash, uint32_t token_pos);

enum class BlockTier : uint8_t {
    hot  = 0,
    warm = 1,
    cold = 2,
};

struct PrefixBlockPoolConfig {
    uint32_t       block_tokens            = kDefaultPrefixBlockTokens;  // 16 default, 16/64 supported, %4==0
    size_t         hot_bytes_cap           = 256u << 20;                 // Hot resident budget (0 = unlimited)
    size_t         warm_bytes_cap          = 0u;                         // Optional Warm RAM tier cap (0 = disabled)
    std::string    cold_spill_dir;                                       // Optional NVMe L4 spill dir (refuses HDDs)
    size_t         cold_warm_cache_bytes   = 0u;                         // ColdKvStore internal Warm Pinned-RAM LRU cap
    bool           cold_direct_io          = true;
    bool           cold_require_direct_io     = false;
    bool           cold_remove_on_close       = true;
    bool           cold_write_back            = false;
    bool           cold_async_writer          = false;
    size_t         cold_async_queue_max_bytes = 64u << 20;
    size_t         checkpoint_bytes_cap       = 128u << 20;                 // Q4RF checkpoint budget (0 = unlimited)
    StorageProbeFn storage_probe;                                        // Optional test override for HDD refusal

    // Optional pinned-RAM allocator hooks forwarded to ColdKvStore's Warm LRU slab.
    void *(*alloc_warm)(size_t bytes, void *ctx) = nullptr;
    void (*free_warm)(void *ptr, void *ctx)      = nullptr;
    void *alloc_ctx                              = nullptr;
};

// Zero-copy read-only handle to a pinned immutable prefix block payload.
struct PrefixBlockView {
    Hash128                                     hash{};
    std::shared_ptr<const std::vector<uint8_t>> data;
    uint32_t                                    layer_or_src_id = 0u;
    uint32_t                                    block_tokens    = 0u;
    uint32_t                                    ref_count       = 0u;
    BlockTier                                   tier            = BlockTier::hot;

    const uint8_t *bytes() const noexcept { return data ? data->data() : nullptr; }
    size_t         size() const noexcept { return data ? data->size() : 0u; }
};

// Zero-copy read-only handle to a pinned Q4RF recurrent checkpoint.
struct PrefixCheckpointView {
    Hash128                                     key{};
    uint32_t                                    token_pos   = 0u;
    bool                                        is_boundary = true;
    uint32_t                                    ref_count   = 0u;
    std::shared_ptr<const std::vector<uint8_t>> q4rf_bytes;

    const uint8_t *bytes() const noexcept { return q4rf_bytes ? q4rf_bytes->data() : nullptr; }
    size_t         size() const noexcept { return q4rf_bytes ? q4rf_bytes->size() : 0u; }
};

struct PrefixPoolStats {
    uint32_t block_tokens          = kDefaultPrefixBlockTokens;
    uint64_t total_blocks          = 0u;
    uint64_t hot_blocks            = 0u;
    uint64_t warm_blocks           = 0u;
    uint64_t cold_blocks           = 0u;
    uint64_t pinned_blocks         = 0u;
    uint64_t total_pins            = 0u;
    uint64_t unique_bytes_hot      = 0u;
    uint64_t unique_bytes_warm     = 0u;
    uint64_t unique_bytes_cold     = 0u;
    uint64_t logical_pinned_bytes  = 0u;  // sum(ref_count * bytes) across pinned blocks
    uint64_t shared_bytes_saved    = 0u;  // sum((ref_count - 1) * bytes) across blocks with ref_count > 1
    uint64_t acquire_hits          = 0u;
    uint64_t acquire_misses        = 0u;
    uint64_t warm_promotions       = 0u;
    uint64_t cold_promotions       = 0u;
    uint64_t warm_demotions        = 0u;
    uint64_t cold_demotions        = 0u;
    uint64_t evictions             = 0u;
    bool     cold_direct_io_active = false;
    uint64_t cold_disk_read_ops    = 0u;
    uint64_t cold_disk_write_ops   = 0u;
    uint64_t cold_warm_hits        = 0u;
    uint64_t checkpoints           = 0u;
    uint64_t checkpoint_bytes      = 0u;
    uint64_t checkpoint_hits       = 0u;
    uint64_t checkpoint_misses     = 0u;
    uint64_t checkpoint_evictions  = 0u;
};

// Thread-safe content-addressed, reference-counted immutable prefix block pool
// with 3-tier residency (Hot -> Warm RAM -> Cold O_DIRECT NVMe via ColdKvStore)
// and Q4RF recurrent checkpoint storage.
class PrefixBlockPool {
public:
    explicit PrefixBlockPool(const PrefixBlockPoolConfig &cfg = {});
    ~PrefixBlockPool();

    PrefixBlockPool(const PrefixBlockPool &)            = delete;
    PrefixBlockPool &operator=(const PrefixBlockPool &) = delete;
    PrefixBlockPool(PrefixBlockPool &&) noexcept;
    PrefixBlockPool &operator=(PrefixBlockPool &&) noexcept;

    uint32_t block_tokens() const;
    bool     has_block(const Hash128 &hash) const;

    // Insert an immutable prefix block payload. If `hash` already exists, deduplicates
    // without allocating a second copy (returns false); otherwise stores once in Hot
    // tier (returns true). When `pin` is true, increments ref_count and populates `out`
    // if non-null (caller must later call release_block(hash)).
    bool insert_block(const Hash128 &hash, const uint8_t *data, size_t nbytes,
                      uint32_t layer_or_src_id = 0u, bool pin = false,
                      PrefixBlockView *out = nullptr);

    // Pin an existing block by hash, promoting from Warm RAM or Cold O_DIRECT NVMe L4
    // to Hot if needed. Multiple concurrent callers receive the exact same read-only
    // shared_ptr buffer (zero-copy sharing). Returns false on cache miss.
    bool acquire_block(const Hash128 &hash, PrefixBlockView &out);

    // Unpin a previously acquired/pinned block. When ref_count reaches 0, the block
    // becomes eligible for LRU demotion/eviction but stays cached until pressure hits.
    bool release_block(const Hash128 &hash);

    // Demote or evict unpinned (ref_count == 0) blocks in strict LRU order until at
    // least `target_free_bytes` are freed from Hot (or no unpinned Hot blocks remain).
    // Pinned blocks (ref_count > 0) are NEVER evicted.
    // Returns bytes freed from the Hot tier.
    size_t evict_lru_unpinned(size_t target_free_bytes, bool allow_demote = true);

    // Demote all currently unpinned Hot/Warm blocks into Cold O_DIRECT NVMe L4
    // (requires cold_spill_dir to be configured). Returns number of blocks demoted.
    size_t demote_all_unpinned_to_cold();

    // Store a Q4RF recurrent state checkpoint keyed by prefix hash at block/turn boundaries.
    // Deduplicates if `key` already exists. When `pin` is true, increments ref_count.
    bool put_checkpoint(const Hash128 &key, uint32_t token_pos, const uint8_t *q4rf_data, size_t nbytes,
                        bool is_boundary = true, bool pin = false);

    bool has_checkpoint(const Hash128 &key) const;
    bool acquire_checkpoint(const Hash128 &key, PrefixCheckpointView &out);
    bool release_checkpoint(const Hash128 &key);
    size_t evict_lru_checkpoints(size_t target_free_bytes);

    void            clear();
    PrefixPoolStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace maya::kv
