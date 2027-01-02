// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// prefix_block_pool.cpp - Clean-room content-addressed, reference-counted
// immutable prefix block pool with 128-bit chained hashing, Hot/Warm/Cold
// O_DIRECT NVMe L4 multi-tier residency (via ColdKvStore), and Q4RF checkpoint store.
#include "prefix_block_pool.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace maya::kv {
namespace {

// Clean-room 128-bit ARX/multiply sponge mixer (two independent 64-bit lanes
// with cross-lane diffusion and domain separation).
struct Mixer128 {
    uint64_t a = 0x243f6a8885a308d3ull;
    uint64_t b = 0x13198a2e03707344ull;

    static inline uint64_t rotl64(uint64_t x, unsigned r) noexcept {
        return (x << r) | (x >> (64u - r));
    }

    static inline uint64_t mix64(uint64_t z) noexcept {
        z ^= z >> 30;
        z *= 0xbf58476d1ce4e5b9ull;
        z ^= z >> 27;
        z *= 0x94d049bb133111ebull;
        z ^= z >> 31;
        return z;
    }

    void absorb_u64(uint64_t v) noexcept {
        a ^= mix64(v ^ 0x9e3779b97f4a7c15ull);
        a  = rotl64(a, 29) * 0xd6e8feb86659fd93ull;
        b ^= a;
        b  = rotl64(b + v, 37) * 0xa5a3564e27f8862dull;
        a ^= b >> 23;
    }

    void absorb_bytes(const void *data, size_t n) noexcept {
        absorb_u64(static_cast<uint64_t>(n));
        if (!data || n == 0u) return;
        const auto *p = static_cast<const uint8_t *>(data);
        size_t i = 0u;
        while (i + 8u <= n) {
            uint64_t word = 0u;
            std::memcpy(&word, p + i, 8u);
            absorb_u64(word);
            i += 8u;
        }
        if (i < n) {
            uint64_t tail = 0u;
            for (size_t k = 0u; i + k < n; ++k) {
                tail |= static_cast<uint64_t>(p[i + k]) << (8u * k);
            }
            absorb_u64(tail ^ (static_cast<uint64_t>(n - i) << 56u));
        }
    }

    Hash128 finish() noexcept {
        // Two final cross-lane diffusion rounds.
        a ^= b;
        a  = mix64(a ^ 0x6a09e667f3bcc908ull);
        b ^= a;
        b  = mix64(b ^ 0xbb67ae8584caa73bull);
        a ^= rotl64(b, 31);
        b ^= rotl64(a, 17);
        Hash128 h{a, b};
        // Avoid the reserved all-zero sentinel hash.
        if (h.is_zero()) h.lo = 1u;
        return h;
    }
};

std::string join_path(const std::string &dir, const std::string &file) {
    if (dir.empty()) return file;
    std::filesystem::path p(dir);
    p /= file;
    return p.string();
}

}  // namespace

std::string Hash128::to_hex() const {
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(hi),
                  static_cast<unsigned long long>(lo));
    return std::string(buf, 32u);
}

Hash128 hash_prefix_block(const PrefixBlockKeyInput &in) {
    Mixer128 m;
    m.absorb_u64(0x4d41594150424c4bull);  // domain tag: "MAYAPBLK"
    m.absorb_bytes(in.model_key.data(), in.model_key.size());
    m.absorb_u64(in.kv_format);
    m.absorb_u64(in.layer_or_src_id);
    m.absorb_u64(in.parent_block_hash.lo);
    m.absorb_u64(in.parent_block_hash.hi);
    m.absorb_u64(in.block_tokens);
    if (in.token_ids != nullptr && in.block_tokens > 0u) {
        size_t i = 0u;
        while (i + 2u <= in.block_tokens) {
            const uint64_t pair = static_cast<uint64_t>(static_cast<uint32_t>(in.token_ids[i])) |
                                  (static_cast<uint64_t>(static_cast<uint32_t>(in.token_ids[i + 1u])) << 32u);
            m.absorb_u64(pair);
            i += 2u;
        }
        if (i < in.block_tokens) {
            m.absorb_u64(static_cast<uint64_t>(static_cast<uint32_t>(in.token_ids[i])) | (1ull << 63u));
        }
    }
    return m.finish();
}

Hash128 hash_prefix_block_u32(const std::string &model_key, uint32_t kv_format, uint32_t layer_or_src_id,
                              const Hash128 &parent_block_hash, const uint32_t *token_ids, uint32_t block_tokens) {
    PrefixBlockKeyInput in{};
    in.model_key         = model_key;
    in.kv_format         = kv_format;
    in.layer_or_src_id   = layer_or_src_id;
    in.parent_block_hash = parent_block_hash;
    in.token_ids         = reinterpret_cast<const int32_t *>(token_ids);
    in.block_tokens      = block_tokens;
    return hash_prefix_block(in);
}

Hash128 hash_prefix_chain_step(const std::string &model_key, uint32_t kv_format,
                               const Hash128 &parent_chain_hash, const int32_t *token_ids, uint32_t count) {
    Mixer128 m;
    m.absorb_u64(0x4d4159415043484eull);  // domain tag: "MAYAPCHN"
    m.absorb_bytes(model_key.data(), model_key.size());
    m.absorb_u64(kv_format);
    m.absorb_u64(parent_chain_hash.lo);
    m.absorb_u64(parent_chain_hash.hi);
    m.absorb_u64(count);
    if (token_ids != nullptr && count > 0u) {
        size_t i = 0u;
        while (i + 2u <= count) {
            const uint64_t pair = static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) |
                                  (static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i + 1u])) << 32u);
            m.absorb_u64(pair);
            i += 2u;
        }
        if (i < count) {
            m.absorb_u64(static_cast<uint64_t>(static_cast<uint32_t>(token_ids[i])) | (1ull << 63u));
        }
    }
    return m.finish();
}

Hash128 hash_prefix_chain_step_u32(const std::string &model_key, uint32_t kv_format,
                                   const Hash128 &parent_chain_hash, const uint32_t *token_ids, uint32_t count) {
    return hash_prefix_chain_step(model_key, kv_format, parent_chain_hash,
                                  reinterpret_cast<const int32_t *>(token_ids), count);
}

Hash128 hash_checkpoint_key(const std::string &model_key, uint32_t kv_format,
                            const Hash128 &prefix_chain_hash, uint32_t token_pos) {
    Mixer128 m;
    m.absorb_u64(0x4d41594151345246ull);  // domain tag: "MAYAQ4RF"
    m.absorb_bytes(model_key.data(), model_key.size());
    m.absorb_u64(kv_format);
    m.absorb_u64(prefix_chain_hash.lo);
    m.absorb_u64(prefix_chain_hash.hi);
    m.absorb_u64(token_pos);
    return m.finish();
}

struct PrefixBlockPool::Impl {
    using LruList = std::list<Hash128>;

    struct BlockEntry {
        Hash128                                     hash{};
        uint32_t                                    layer_or_src_id = 0u;
        size_t                                      payload_bytes   = 0u;
        uint32_t                                    ref_count       = 0u;
        BlockTier                                   tier            = BlockTier::hot;
        std::shared_ptr<const std::vector<uint8_t>> data;  // populated in hot & warm tiers; null in cold
        uint32_t                                    cold_slot       = 0u;
        bool                                        has_cold_slot   = false;
        bool                                        in_hot_lru      = false;
        LruList::iterator                           hot_lru_it{};
        bool                                        in_warm_lru     = false;
        LruList::iterator                           warm_lru_it{};
        bool                                        in_cold_lru     = false;
        LruList::iterator                           cold_lru_it{};
        LruList                                     lru_node;  // preallocated 1-node holder for noexcept splice
    };

    struct ColdBucket {
        size_t                       payload_bytes = 0u;
        std::unique_ptr<ColdKvStore> store;
        uint32_t                     next_slot = 0u;
        std::vector<uint32_t>        free_slots;
    };

    struct CheckpointEntry {
        Hash128                                     key{};
        uint32_t                                    token_pos   = 0u;
        bool                                        is_boundary = true;
        uint32_t                                    ref_count   = 0u;
        size_t                                      nbytes      = 0u;
        std::shared_ptr<const std::vector<uint8_t>> data;
        bool                                        in_lru = false;
        LruList::iterator                           lru_it{};
        LruList                                     lru_node;  // preallocated 1-node holder for noexcept splice
    };

    PrefixBlockPoolConfig cfg{};
    mutable std::mutex    mu;
    uint64_t              instance_salt = 0u;

    std::unordered_map<Hash128, BlockEntry, Hash128Hasher>      blocks;
    LruList                                                     hot_unpinned_lru;
    LruList                                                     warm_unpinned_lru;
    LruList                                                     cold_unpinned_lru;
    std::unordered_map<size_t, ColdBucket>                      cold_buckets;

    std::unordered_map<Hash128, CheckpointEntry, Hash128Hasher> checkpoints;
    LruList                                                     cp_unpinned_lru;

    uint64_t hot_blocks       = 0u;
    uint64_t warm_blocks      = 0u;
    uint64_t cold_blocks      = 0u;
    uint64_t hot_bytes        = 0u;
    uint64_t warm_bytes       = 0u;
    uint64_t cold_bytes       = 0u;
    uint64_t acquire_hits     = 0u;
    uint64_t acquire_misses   = 0u;
    uint64_t warm_promotions  = 0u;
    uint64_t cold_promotions  = 0u;
    uint64_t warm_demotions   = 0u;
    uint64_t cold_demotions   = 0u;
    uint64_t evictions        = 0u;

    uint64_t cp_bytes         = 0u;
    uint64_t cp_hits          = 0u;
    uint64_t cp_misses        = 0u;
    uint64_t cp_evictions     = 0u;

    explicit Impl(const PrefixBlockPoolConfig &c) : cfg(c) {
        if (cfg.block_tokens == 0u || (cfg.block_tokens % 4u) != 0u) {
            throw std::runtime_error("PrefixBlockPool: block_tokens must be a positive multiple of 4 (e.g. 16 or 64)");
        }
        instance_salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this));
        if (!cfg.cold_spill_dir.empty()) {
            // Strictly refuse rotational spinning HDDs upfront before any spill file is created.
            require_non_rotational_storage(cfg.cold_spill_dir, cfg.storage_probe);
            std::error_code ec;
            std::filesystem::create_directories(cfg.cold_spill_dir, ec);
        }
    }

    ColdBucket &get_cold_bucket(size_t payload_bytes) {
        auto it = cold_buckets.find(payload_bytes);
        if (it != cold_buckets.end()) return it->second;

        ColdBucket b{};
        b.payload_bytes = payload_bytes;
        ColdKvConfig ccfg{};
        char fname[96];
        std::snprintf(fname, sizeof(fname), "maya_prefix_pool_%llx_b%zu.kv",
                      static_cast<unsigned long long>(instance_salt), payload_bytes);
        ccfg.path                    = join_path(cfg.cold_spill_dir, fname);
        ccfg.row_bytes               = payload_bytes;
        ccfg.block_rows              = 1u;
        ccfg.direct_io               = cfg.cold_direct_io;
        ccfg.require_direct_io       = cfg.cold_require_direct_io;
        ccfg.warm_cache_bytes        = cfg.cold_warm_cache_bytes;
        ccfg.max_coalesce_gap_blocks = 2u;
        ccfg.remove_on_close         = cfg.cold_remove_on_close;
        ccfg.write_back              = cfg.cold_write_back;
        ccfg.async_writer            = cfg.cold_async_writer;
        ccfg.async_queue_max_bytes   = cfg.cold_async_queue_max_bytes;
        ccfg.storage_probe           = cfg.storage_probe;
        ccfg.alloc_warm              = cfg.alloc_warm;
        ccfg.free_warm               = cfg.free_warm;
        ccfg.alloc_ctx               = cfg.alloc_ctx;
        b.store                      = std::make_unique<ColdKvStore>(ccfg);
        auto res                     = cold_buckets.emplace(payload_bytes, std::move(b));
        return res.first->second;
    }

    void unlink_lru(BlockEntry &e) noexcept {
        if (e.in_hot_lru) {
            e.lru_node.splice(e.lru_node.begin(), hot_unpinned_lru, e.hot_lru_it);
            e.in_hot_lru = false;
        }
        if (e.in_warm_lru) {
            e.lru_node.splice(e.lru_node.begin(), warm_unpinned_lru, e.warm_lru_it);
            e.in_warm_lru = false;
        }
        if (e.in_cold_lru) {
            e.lru_node.splice(e.lru_node.begin(), cold_unpinned_lru, e.cold_lru_it);
            e.in_cold_lru = false;
        }
    }

    void push_lru_for_tier(BlockEntry &e) noexcept {
        if (e.ref_count > 0u) return;
        unlink_lru(e);
        if (e.lru_node.empty()) return;
        if (e.tier == BlockTier::hot) {
            hot_unpinned_lru.splice(hot_unpinned_lru.begin(), e.lru_node, e.lru_node.begin());
            e.hot_lru_it = hot_unpinned_lru.begin();
            e.in_hot_lru = true;
        } else if (e.tier == BlockTier::warm) {
            warm_unpinned_lru.splice(warm_unpinned_lru.begin(), e.lru_node, e.lru_node.begin());
            e.warm_lru_it = warm_unpinned_lru.begin();
            e.in_warm_lru = true;
        } else {
            cold_unpinned_lru.splice(cold_unpinned_lru.begin(), e.lru_node, e.lru_node.begin());
            e.cold_lru_it = cold_unpinned_lru.begin();
            e.in_cold_lru = true;
        }
    }

    void unlink_cp_lru(CheckpointEntry &ce) noexcept {
        if (ce.in_lru) {
            ce.lru_node.splice(ce.lru_node.begin(), cp_unpinned_lru, ce.lru_it);
            ce.in_lru = false;
        }
    }

    void push_cp_lru(CheckpointEntry &ce) noexcept {
        if (ce.ref_count > 0u) return;
        unlink_cp_lru(ce);
        if (ce.lru_node.empty()) return;
        cp_unpinned_lru.splice(cp_unpinned_lru.begin(), ce.lru_node, ce.lru_node.begin());
        ce.lru_it = cp_unpinned_lru.begin();
        ce.in_lru = true;
    }

    void write_to_cold_tier(BlockEntry &e) {
        if (!e.data) throw std::runtime_error("PrefixBlockPool: cannot demote empty block to cold");
        ColdBucket &bucket = get_cold_bucket(e.payload_bytes);
        uint32_t slot          = 0u;
        bool     reused_free   = false;
        bool     allocated_new = false;
        if (e.has_cold_slot) {
            slot = e.cold_slot;
        } else if (!bucket.free_slots.empty()) {
            slot        = bucket.free_slots.back();
            reused_free = true;
        } else {
            // Finding 07: Reserve free_slots capacity BEFORE allocating a new slot so
            // noexcept release_cold_slot() can never allocate or terminate.
            if (bucket.free_slots.capacity() <= bucket.next_slot) {
                bucket.free_slots.reserve(std::max<size_t>(bucket.free_slots.capacity() * 2u,
                                                           static_cast<size_t>(bucket.next_slot) + 16u));
            }
            slot          = bucket.next_slot;
            allocated_new = true;
        }
        bucket.store->write_blocks(slot, 1u, e.data->data());
        if (reused_free) {
            bucket.free_slots.pop_back();
            e.cold_slot     = slot;
            e.has_cold_slot = true;
        } else if (allocated_new) {
            ++bucket.next_slot;
            e.cold_slot     = slot;
            e.has_cold_slot = true;
        }
    }

    void release_cold_slot(BlockEntry &e) noexcept {
        if (!e.has_cold_slot) return;
        auto it = cold_buckets.find(e.payload_bytes);
        if (it != cold_buckets.end() &&
            it->second.free_slots.size() < it->second.free_slots.capacity()) {
            it->second.free_slots.push_back(e.cold_slot);
        }
        e.has_cold_slot = false;
    }

    // Demote an unpinned Warm block to Cold L4 (or drop if Cold L4 is not configured).
    void demote_or_drop_warm_entry(const Hash128 &h) {
        auto it = blocks.find(h);
        if (it == blocks.end()) return;
        BlockEntry &e = it->second;
        if (e.ref_count > 0u || e.tier != BlockTier::warm) return;
        if (!cfg.cold_spill_dir.empty()) {
            // Finding 07: Perform potentially throwing cold spill BEFORE mutating
            // tier counters or moving LRU links (push_lru_for_tier is noexcept splice).
            write_to_cold_tier(e);
            unlink_lru(e);
            e.data.reset();
            --warm_blocks;
            warm_bytes -= e.payload_bytes;
            e.tier = BlockTier::cold;
            ++cold_blocks;
            cold_bytes += e.payload_bytes;
            ++cold_demotions;
            push_lru_for_tier(e);
        } else {
            unlink_lru(e);
            --warm_blocks;
            warm_bytes -= e.payload_bytes;
            release_cold_slot(e);
            blocks.erase(it);
            ++evictions;
        }
    }

    void enforce_warm_budget_for(size_t target_max_warm_bytes) {
        if (cfg.warm_bytes_cap == 0u) return;
        while (warm_bytes > target_max_warm_bytes && !warm_unpinned_lru.empty()) {
            const Hash128 victim = warm_unpinned_lru.back();
            demote_or_drop_warm_entry(victim);
        }
    }

    void enforce_warm_budget() {
        enforce_warm_budget_for(cfg.warm_bytes_cap);
    }

    // Demote or drop a single unpinned Hot block; returns bytes freed from Hot.
    size_t demote_or_drop_hot_entry(const Hash128 &h, bool allow_demote) {
        auto it = blocks.find(h);
        if (it == blocks.end()) return 0u;
        BlockEntry &e = it->second;
        if (e.ref_count > 0u || e.tier != BlockTier::hot) return 0u;
        const size_t freed = e.payload_bytes;

        if (allow_demote && cfg.warm_bytes_cap >= freed) {
            // Finding 07: Make room in Warm BEFORE moving `e` out of Hot so a
            // throwing cold spill on an older Warm victim leaves `e` and tier
            // counters completely untouched.
            enforce_warm_budget_for(cfg.warm_bytes_cap - freed);
            unlink_lru(e);
            --hot_blocks;
            hot_bytes -= freed;
            e.tier = BlockTier::warm;
            ++warm_blocks;
            warm_bytes += freed;
            ++warm_demotions;
            push_lru_for_tier(e);
            return freed;
        }
        if (allow_demote && !cfg.cold_spill_dir.empty()) {
            // Finding 07: Perform throwing cold spill BEFORE mutating Hot state.
            write_to_cold_tier(e);
            unlink_lru(e);
            --hot_blocks;
            hot_bytes -= freed;
            e.data.reset();
            e.tier = BlockTier::cold;
            ++cold_blocks;
            cold_bytes += freed;
            ++cold_demotions;
            push_lru_for_tier(e);
            return freed;
        }
        unlink_lru(e);
        --hot_blocks;
        hot_bytes -= freed;
        release_cold_slot(e);
        blocks.erase(it);
        ++evictions;
        return freed;
    }

    void enforce_hot_budget() {
        if (cfg.hot_bytes_cap == 0u) return;
        while (hot_bytes > cfg.hot_bytes_cap && !hot_unpinned_lru.empty()) {
            const Hash128 victim = hot_unpinned_lru.back();
            if (demote_or_drop_hot_entry(victim, /*allow_demote=*/true) == 0u) break;
        }
    }

    void promote_to_hot(BlockEntry &e) {
        if (e.tier == BlockTier::hot) return;
        if (e.tier == BlockTier::warm) {
            unlink_lru(e);
            --warm_blocks;
            warm_bytes -= e.payload_bytes;
            e.tier = BlockTier::hot;
            ++hot_blocks;
            hot_bytes += e.payload_bytes;
            ++warm_promotions;
        } else {
            // Finding 07: Stage Cold L4 allocation and read BEFORE unlinking from
            // cold_unpinned_lru or mutating tier counters so a failed read never
            // strands the entry off its replacement list.
            auto bit = cold_buckets.find(e.payload_bytes);
            if (bit == cold_buckets.end() || !e.has_cold_slot) {
                throw std::runtime_error("PrefixBlockPool: missing cold bucket for cold block");
            }
            auto buf = std::make_shared<std::vector<uint8_t>>(e.payload_bytes);
            bit->second.store->read_blocks(&e.cold_slot, 1u, buf->data());
            unlink_lru(e);
            e.data = std::move(buf);
            --cold_blocks;
            cold_bytes -= e.payload_bytes;
            e.tier = BlockTier::hot;
            ++hot_blocks;
            hot_bytes += e.payload_bytes;
            ++cold_promotions;
        }
        try {
            enforce_hot_budget();
        } catch (...) {
            if (e.ref_count == 0u) {
                push_lru_for_tier(e);
            }
            throw;
        }
    }

    void fill_view(const BlockEntry &e, PrefixBlockView &out) const {
        out.hash            = e.hash;
        out.data            = e.data;
        out.layer_or_src_id = e.layer_or_src_id;
        out.block_tokens    = cfg.block_tokens;
        out.ref_count       = e.ref_count;
        out.tier            = e.tier;
    }

    // Explicit lower-tier purge helper (Warm then Cold unpinned LRU) used when
    // demotion is disabled and Hot eviction alone did not satisfy caller pressure.
    // Never modifies Hot accounting; returns lower-tier bytes purged.
    size_t purge_unpinned_lower_tiers(size_t target_bytes) noexcept {
        size_t purged = 0u;
        while (purged < target_bytes && !warm_unpinned_lru.empty()) {
            const Hash128 victim = warm_unpinned_lru.back();
            auto it = blocks.find(victim);
            if (it == blocks.end() || it->second.ref_count > 0u) {
                warm_unpinned_lru.pop_back();
                continue;
            }
            const size_t sz = it->second.payload_bytes;
            unlink_lru(it->second);
            --warm_blocks;
            warm_bytes -= sz;
            release_cold_slot(it->second);
            blocks.erase(it);
            ++evictions;
            purged += sz;
        }
        while (purged < target_bytes && !cold_unpinned_lru.empty()) {
            const Hash128 victim = cold_unpinned_lru.back();
            auto it = blocks.find(victim);
            if (it == blocks.end() || it->second.ref_count > 0u) {
                cold_unpinned_lru.pop_back();
                continue;
            }
            const size_t sz = it->second.payload_bytes;
            unlink_lru(it->second);
            --cold_blocks;
            cold_bytes -= sz;
            release_cold_slot(it->second);
            blocks.erase(it);
            ++evictions;
            purged += sz;
        }
        return purged;
    }

    void enforce_checkpoint_budget() noexcept {
        if (cfg.checkpoint_bytes_cap == 0u) return;
        while (cp_bytes > cfg.checkpoint_bytes_cap && !cp_unpinned_lru.empty()) {
            const Hash128 victim = cp_unpinned_lru.back();
            auto it = checkpoints.find(victim);
            if (it == checkpoints.end()) {
                cp_unpinned_lru.pop_back();
                continue;
            }
            if (it->second.ref_count > 0u) {
                unlink_cp_lru(it->second);
                continue;
            }
            unlink_cp_lru(it->second);
            cp_bytes -= it->second.nbytes;
            checkpoints.erase(it);
            ++cp_evictions;
        }
    }
};

PrefixBlockPool::PrefixBlockPool(const PrefixBlockPoolConfig &cfg) : p_(std::make_unique<Impl>(cfg)) {}
PrefixBlockPool::~PrefixBlockPool() = default;
PrefixBlockPool::PrefixBlockPool(PrefixBlockPool &&) noexcept = default;
PrefixBlockPool &PrefixBlockPool::operator=(PrefixBlockPool &&) noexcept = default;

uint32_t PrefixBlockPool::block_tokens() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->cfg.block_tokens;
}

bool PrefixBlockPool::has_block(const Hash128 &hash) const {
    if (hash.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->blocks.find(hash) != p_->blocks.end();
}

bool PrefixBlockPool::insert_block(const Hash128 &hash, const uint8_t *data, size_t nbytes,
                                   uint32_t layer_or_src_id, bool pin, PrefixBlockView *out) {
    if (hash.is_zero() || !data || nbytes == 0u) {
        throw std::runtime_error("PrefixBlockPool::insert_block: invalid hash or empty payload");
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->blocks.find(hash);
    if (it != p_->blocks.end()) {
        Impl::BlockEntry &e = it->second;
        if (e.payload_bytes != nbytes) {
            throw std::runtime_error("PrefixBlockPool::insert_block: payload size mismatch for existing hash");
        }
        if (pin || out != nullptr) {
            p_->promote_to_hot(e);
            if (pin) {
                p_->unlink_lru(e);
                ++e.ref_count;
            } else {
                p_->push_lru_for_tier(e);
            }
            if (out != nullptr) p_->fill_view(e, *out);
        }
        return false;
    }

    auto buf = std::make_shared<std::vector<uint8_t>>(nbytes);
    std::memcpy(buf->data(), data, nbytes);

    Impl::BlockEntry e{};
    e.hash            = hash;
    e.layer_or_src_id = layer_or_src_id;
    e.payload_bytes   = nbytes;
    e.ref_count       = pin ? 1u : 0u;
    e.tier            = BlockTier::hot;
    e.data            = std::move(buf);
    e.lru_node.push_back(hash);

    // Finding 28: Stage an owning view BEFORE enforce_hot_budget() can demote
    // or self-evict an unpinned insertion, and publish only on success.
    PrefixBlockView staged_view{};
    if (out != nullptr) {
        p_->fill_view(e, staged_view);
    }

    auto ins = p_->blocks.emplace(hash, std::move(e));
    Impl::BlockEntry &stored = ins.first->second;
    ++p_->hot_blocks;
    p_->hot_bytes += nbytes;
    if (!pin) {
        p_->push_lru_for_tier(stored);
    }
    // Finding 07: Make insertion exception-safe across eviction/spill throws by
    // looking up the hash again and rolling back its ACTUAL tier if still present.
    try {
        p_->enforce_hot_budget();
    } catch (...) {
        auto cur_it = p_->blocks.find(hash);
        if (cur_it != p_->blocks.end()) {
            Impl::BlockEntry &cur = cur_it->second;
            p_->unlink_lru(cur);
            if (cur.tier == BlockTier::hot) {
                --p_->hot_blocks;
                p_->hot_bytes -= cur.payload_bytes;
            } else if (cur.tier == BlockTier::warm) {
                --p_->warm_blocks;
                p_->warm_bytes -= cur.payload_bytes;
            } else {
                --p_->cold_blocks;
                p_->cold_bytes -= cur.payload_bytes;
            }
            p_->release_cold_slot(cur);
            p_->blocks.erase(cur_it);
        }
        throw;
    }
    if (out != nullptr) {
        auto post_it = p_->blocks.find(hash);
        if (post_it != p_->blocks.end()) {
            staged_view.tier      = post_it->second.tier;
            staged_view.ref_count = post_it->second.ref_count;
        }
        *out = std::move(staged_view);
    }
    return true;
}

bool PrefixBlockPool::acquire_block(const Hash128 &hash, PrefixBlockView &out) {
    if (hash.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->blocks.find(hash);
    if (it == p_->blocks.end()) {
        ++p_->acquire_misses;
        return false;
    }
    Impl::BlockEntry &e = it->second;
    if (e.tier != BlockTier::hot) {
        p_->promote_to_hot(e);
    }
    ++p_->acquire_hits;
    p_->unlink_lru(e);
    ++e.ref_count;
    p_->fill_view(e, out);
    return true;
}

bool PrefixBlockPool::release_block(const Hash128 &hash) {
    if (hash.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->blocks.find(hash);
    if (it == p_->blocks.end() || it->second.ref_count == 0u) return false;
    Impl::BlockEntry &e = it->second;
    // Finding 07: Unambiguous non-throwing atomic ownership transfer.
    // Preallocated LRU node splice cannot allocate or throw; fallible spill/eviction
    // stays separate (triggered by insert/promote/evict calls).
    --e.ref_count;
    if (e.ref_count == 0u) {
        p_->push_lru_for_tier(e);
    }
    return true;
}

size_t PrefixBlockPool::evict_lru_unpinned(size_t target_free_bytes, bool allow_demote) {
    std::lock_guard<std::mutex> lk(p_->mu);
    const size_t hot_before = p_->hot_bytes;
    size_t hot_freed = 0u;
    while (hot_freed < target_free_bytes && !p_->hot_unpinned_lru.empty()) {
        const Hash128 victim = p_->hot_unpinned_lru.back();
        const size_t  f      = p_->demote_or_drop_hot_entry(victim, allow_demote);
        if (f == 0u) break;
        hot_freed += f;
    }
    // Finding 35: When demotion is disabled, optionally purge unpinned Warm/Cold
    // entries via the explicit lower-tier helper, but NEVER add Warm or Cold disk
    // bytes into the Hot bytes freed return value (contract: prefix_block_pool.h:193-197).
    if (!allow_demote && hot_freed < target_free_bytes) {
        (void)p_->purge_unpinned_lower_tiers(target_free_bytes - hot_freed);
    }
    return (hot_before >= p_->hot_bytes) ? (hot_before - p_->hot_bytes) : 0u;
}

size_t PrefixBlockPool::demote_all_unpinned_to_cold() {
    std::lock_guard<std::mutex> lk(p_->mu);
    if (p_->cfg.cold_spill_dir.empty()) {
        throw std::runtime_error("PrefixBlockPool::demote_all_unpinned_to_cold: cold_spill_dir is not configured");
    }
    size_t moved = 0u;
    std::vector<Hash128> to_move;
    for (const Hash128 &h : p_->hot_unpinned_lru) to_move.push_back(h);
    for (const Hash128 &h : p_->warm_unpinned_lru) to_move.push_back(h);

    for (const Hash128 &h : to_move) {
        auto it = p_->blocks.find(h);
        if (it == p_->blocks.end()) continue;
        Impl::BlockEntry &e = it->second;
        if (e.ref_count > 0u || e.tier == BlockTier::cold) continue;
        // Finding 07: Spill to cold BEFORE unlinking or mutating tier state.
        p_->write_to_cold_tier(e);
        p_->unlink_lru(e);
        e.data.reset();
        if (e.tier == BlockTier::hot) {
            --p_->hot_blocks;
            p_->hot_bytes -= e.payload_bytes;
        } else {
            --p_->warm_blocks;
            p_->warm_bytes -= e.payload_bytes;
        }
        e.tier = BlockTier::cold;
        ++p_->cold_blocks;
        p_->cold_bytes += e.payload_bytes;
        ++p_->cold_demotions;
        p_->push_lru_for_tier(e);
        ++moved;
    }
    return moved;
}

bool PrefixBlockPool::put_checkpoint(const Hash128 &key, uint32_t token_pos, const uint8_t *q4rf_data,
                                     size_t nbytes, bool is_boundary, bool pin) {
    if (key.is_zero() || !q4rf_data || nbytes == 0u) {
        throw std::runtime_error("PrefixBlockPool::put_checkpoint: invalid key or empty Q4RF payload");
    }
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->checkpoints.find(key);
    if (it != p_->checkpoints.end()) {
        Impl::CheckpointEntry &ce = it->second;
        if (pin) {
            p_->unlink_cp_lru(ce);
            ++ce.ref_count;
        }
        return false;
    }

    auto buf = std::make_shared<std::vector<uint8_t>>(nbytes);
    std::memcpy(buf->data(), q4rf_data, nbytes);

    Impl::CheckpointEntry ce{};
    ce.key         = key;
    ce.token_pos   = token_pos;
    ce.is_boundary = is_boundary;
    ce.ref_count   = pin ? 1u : 0u;
    ce.nbytes      = nbytes;
    ce.data        = std::move(buf);
    ce.lru_node.push_back(key);

    auto ins = p_->checkpoints.emplace(key, std::move(ce));
    Impl::CheckpointEntry &stored = ins.first->second;
    p_->cp_bytes += nbytes;
    if (!pin) {
        p_->push_cp_lru(stored);
    }
    p_->enforce_checkpoint_budget();
    return true;
}

bool PrefixBlockPool::has_checkpoint(const Hash128 &key) const {
    if (key.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    return p_->checkpoints.find(key) != p_->checkpoints.end();
}

bool PrefixBlockPool::acquire_checkpoint(const Hash128 &key, PrefixCheckpointView &out) {
    if (key.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->checkpoints.find(key);
    if (it == p_->checkpoints.end()) {
        ++p_->cp_misses;
        return false;
    }
    Impl::CheckpointEntry &ce = it->second;
    ++p_->cp_hits;
    p_->unlink_cp_lru(ce);
    ++ce.ref_count;
    out.key         = ce.key;
    out.token_pos   = ce.token_pos;
    out.is_boundary = ce.is_boundary;
    out.ref_count   = ce.ref_count;
    out.q4rf_bytes  = ce.data;
    return true;
}

bool PrefixBlockPool::release_checkpoint(const Hash128 &key) {
    if (key.is_zero()) return false;
    std::lock_guard<std::mutex> lk(p_->mu);
    auto it = p_->checkpoints.find(key);
    if (it == p_->checkpoints.end() || it->second.ref_count == 0u) return false;
    Impl::CheckpointEntry &ce = it->second;
    --ce.ref_count;
    if (ce.ref_count == 0u) {
        p_->push_cp_lru(ce);
    }
    return true;
}

size_t PrefixBlockPool::evict_lru_checkpoints(size_t target_free_bytes) {
    std::lock_guard<std::mutex> lk(p_->mu);
    size_t freed = 0u;
    while (freed < target_free_bytes && !p_->cp_unpinned_lru.empty()) {
        const Hash128 victim = p_->cp_unpinned_lru.back();
        auto it = p_->checkpoints.find(victim);
        if (it == p_->checkpoints.end()) {
            p_->cp_unpinned_lru.pop_back();
            continue;
        }
        if (it->second.ref_count > 0u) {
            p_->unlink_cp_lru(it->second);
            continue;
        }
        const size_t sz = it->second.nbytes;
        p_->unlink_cp_lru(it->second);
        p_->cp_bytes -= sz;
        p_->checkpoints.erase(it);
        ++p_->cp_evictions;
        freed += sz;
    }
    return freed;
}

void PrefixBlockPool::clear() {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->blocks.clear();
    p_->hot_unpinned_lru.clear();
    p_->warm_unpinned_lru.clear();
    p_->cold_unpinned_lru.clear();
    p_->cold_buckets.clear();
    p_->checkpoints.clear();
    p_->cp_unpinned_lru.clear();
    p_->hot_blocks  = 0u;
    p_->warm_blocks = 0u;
    p_->cold_blocks = 0u;
    p_->hot_bytes   = 0u;
    p_->warm_bytes  = 0u;
    p_->cold_bytes  = 0u;
    p_->cp_bytes    = 0u;
}

PrefixPoolStats PrefixBlockPool::stats() const {
    std::lock_guard<std::mutex> lk(p_->mu);
    PrefixPoolStats s{};
    s.block_tokens      = p_->cfg.block_tokens;
    s.total_blocks      = p_->blocks.size();
    s.hot_blocks        = p_->hot_blocks;
    s.warm_blocks       = p_->warm_blocks;
    s.cold_blocks       = p_->cold_blocks;
    s.unique_bytes_hot  = p_->hot_bytes;
    s.unique_bytes_warm = p_->warm_bytes;
    s.unique_bytes_cold = p_->cold_bytes;
    s.acquire_hits      = p_->acquire_hits;
    s.acquire_misses    = p_->acquire_misses;
    s.warm_promotions   = p_->warm_promotions;
    s.cold_promotions   = p_->cold_promotions;
    s.warm_demotions    = p_->warm_demotions;
    s.cold_demotions    = p_->cold_demotions;
    s.evictions         = p_->evictions;
    s.checkpoints       = p_->checkpoints.size();
    s.checkpoint_bytes  = p_->cp_bytes;
    s.checkpoint_hits   = p_->cp_hits;
    s.checkpoint_misses = p_->cp_misses;
    s.checkpoint_evictions = p_->cp_evictions;

    for (const auto &kv : p_->blocks) {
        const auto &e = kv.second;
        if (e.ref_count > 0u) {
            ++s.pinned_blocks;
            s.total_pins += e.ref_count;
            s.logical_pinned_bytes += static_cast<uint64_t>(e.ref_count) * e.payload_bytes;
            if (e.ref_count > 1u) {
                s.shared_bytes_saved += static_cast<uint64_t>(e.ref_count - 1u) * e.payload_bytes;
            }
        }
    }
    for (const auto &kv : p_->cold_buckets) {
        if (!kv.second.store) continue;
        const ColdKvStats cs = kv.second.store->stats();
        s.cold_direct_io_active = s.cold_direct_io_active || cs.direct_io_active;
        s.cold_disk_read_ops   += cs.disk_read_ops;
        s.cold_disk_write_ops  += cs.disk_write_ops;
        s.cold_warm_hits       += cs.warm_hits;
    }
    return s;
}

}  // namespace maya::kv
