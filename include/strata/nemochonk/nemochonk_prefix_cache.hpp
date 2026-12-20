#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_prefix_cache.hpp
//
// Content-Addressed Radix & Message/Tool-Boundary Prefix Cache for
// `NemoChonk-Nano-95B-A7B` (`strata::nemochonk`):
//   - 64-token page granularity + explicit message/tool turn boundaries
//   - Rolling XXH64 + FNV-1a-64 chain hashing so divergent suffixes never collide
//   - Compressed BF16 (or optional exact FP32) snapshots of all `n_gdp_layers`
//     recurrent GDP P=3 states (`s_state [H, Dv, Dk]` + 3-tap `conv_state`)
//     and 3-stream `WideResidual` boundary state (`[3, dim]`)
//   - Copy-on-Write (`CoW`) `DsaKvPage` block sharing (`FP8_E4M3`, `K8V4_Paged`,
//     `BF16_Exact`) across cached Radix nodes and forked `C1..C8` slots
//   - O(longest_prefix_blocks) lookup + LRU eviction within `max_ram_bytes`
//     (default 1 GiB, holding ~64 production ~16 MiB BF16 GDP snapshots)
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"
#include "strata/nemochonk/nemochonk_kernels.hpp"
#include "strata/nemochonk/nemochonk_engine.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Rolling XXH64 + FNV-1a-64 Prefix Chain Hash Primitives
// -----------------------------------------------------------------------------
struct PrefixChainHash {
    uint64_t xxh64 = 0ull;
    uint64_t fnv1a = 0ull;

    bool operator==(const PrefixChainHash& other) const noexcept {
        return xxh64 == other.xxh64 && fnv1a == other.fnv1a;
    }
    bool operator!=(const PrefixChainHash& other) const noexcept {
        return !(*this == other);
    }
};

uint64_t fnv1a64_init(uint64_t boundary_salt = 0ull) noexcept;
uint64_t fnv1a64_chain(uint64_t prev_hash, const int32_t* tokens, size_t count, uint64_t boundary_salt = 0ull) noexcept;

uint64_t xxh64_init(uint64_t boundary_salt = 0ull) noexcept;
uint64_t xxh64_chain(uint64_t prev_hash, const int32_t* tokens, size_t count, uint64_t boundary_salt = 0ull) noexcept;

PrefixChainHash init_prefix_chain_hash(uint64_t boundary_salt = 0ull) noexcept;
PrefixChainHash advance_prefix_chain_hash(
    PrefixChainHash prev,
    const int32_t*  tokens,
    size_t          count,
    uint64_t        boundary_salt = 0ull
) noexcept;

// -----------------------------------------------------------------------------
// 2. Copy-on-Write (`CoW`) `DsaKvPage` Layer & Slot Containers
// -----------------------------------------------------------------------------
uint64_t dsa_kv_page_payload_bytes(const DsaKvPage& page) noexcept;

struct CowDsaLayerCache {
    KvCacheFormat                             format           = KvCacheFormat::FP8_E4M3;
    uint32_t                                  head_dim         = 256u;
    uint32_t                                  idx_dim          = 128u;
    uint32_t                                  len              = 0u;
    uint32_t                                  vram_page_budget = 0u;
    std::vector<std::shared_ptr<const DsaKvPage>> pages;
    std::shared_ptr<DsaKvPage>                owned_tail; // Non-null only when tail page is uniquely owned for mutation

    void init(KvCacheFormat fmt, uint32_t hd, uint32_t idxd, uint32_t page_budget = 0u);
    void reset() noexcept;
    void init_from_dsa_kv_cache(const DsaKvCache& src);
    void materialize_to_dsa_kv_cache(DsaKvCache& dst) const;
    void append_token(const float* k_f32, const float* v_f32, const float* ik_f32);
    void truncate(uint32_t new_len);
    CowDsaLayerCache fork() const;

    const DsaKvPage* page_ptr(uint32_t page_idx) const noexcept {
        return (page_idx < pages.size()) ? pages[page_idx].get() : nullptr;
    }
    long page_use_count(uint32_t page_idx) const noexcept {
        return (page_idx < pages.size()) ? pages[page_idx].use_count() : 0L;
    }
};

struct CowDsaSlotState {
    std::vector<CowDsaLayerCache> layers;

    void init(const ModelConfig& cfg, KvCacheFormat fmt, uint32_t vram_page_budget = 0u);
    void reset() noexcept;
    void init_from_dsa_slot(const DsaSlotState& src);
    void materialize_to_dsa_slot(DsaSlotState& dst) const;
    void append_token(uint32_t dsa_layer_idx, const float* k_f32, const float* v_f32, const float* ik_f32);
    void truncate(uint32_t new_len);
    CowDsaSlotState fork() const;
};

// -----------------------------------------------------------------------------
// 3. Prefix Cache Configuration, Snapshot Records & Telemetry
// -----------------------------------------------------------------------------
enum class PrefixBoundaryKind : uint8_t {
    Page64      = 0,
    MessageTurn = 1,
    ToolTurn    = 2,
    Custom      = 3,
};

struct PrefixCacheOptions {
    uint64_t max_ram_bytes        = 1024ull * 1024ull * 1024ull; // 1 GiB (~64 prod 16 MiB BF16 GDP snapshots)
    uint32_t page_tokens          = 64u;                         // Canonical 64-token page granularity
    bool     store_fp32_exact     = false;                       // false = BF16 GDP/WideResidual; true = exact FP32
    bool     store_wide_residual  = true;                        // Save 3-stream WideResidual boundary state
    bool     strict_boundary_only = false;                       // true => require (len % page_tokens == 0) || turn boundary
};

struct PrefixGdpLayerSnapshot {
    uint32_t              num_heads     = 0u;
    uint32_t              dk            = 0u;
    uint32_t              dv            = 0u;
    uint32_t              conv_channels = 0u;
    bool                  fp32_exact    = false;
    std::vector<uint16_t> s_bf16;
    std::vector<uint16_t> conv_bf16;
    std::vector<float>    s_f32;
    std::vector<float>    conv_f32;

    uint64_t byte_size() const noexcept;
};

struct PrefixDsaLayerSnapshot {
    KvCacheFormat                                 format           = KvCacheFormat::FP8_E4M3;
    uint32_t                                      head_dim         = 256u;
    uint32_t                                      idx_dim          = 128u;
    uint32_t                                      len              = 0u;
    uint32_t                                      vram_page_budget = 0u;
    std::vector<std::shared_ptr<const DsaKvPage>> pages;
};

struct PrefixSnapshot {
    uint32_t                             token_len    = 0u;
    bool                                 fp32_exact   = false;
    std::vector<PrefixGdpLayerSnapshot>  gdp_layers;
    std::vector<PrefixDsaLayerSnapshot>  dsa_layers;
    std::vector<uint16_t>                wide_bf16;   // [3 * dim] when !fp32_exact
    std::vector<float>                   wide_f32;    // [3 * dim] when fp32_exact

    uint64_t gdp_bytes() const noexcept;
    uint64_t wide_bytes() const noexcept;
};

struct PrefixLookupResult {
    bool               hit            = false;
    uint32_t           matched_tokens = 0u;
    uint32_t           matched_blocks = 0u;
    PrefixChainHash    matched_hash{};
    PrefixBoundaryKind boundary_kind  = PrefixBoundaryKind::Page64;
    uint64_t           node_id        = 0ull;
};

struct PrefixCacheStats {
    uint64_t current_ram_bytes     = 0ull;
    uint64_t max_ram_bytes         = 0ull;
    uint64_t gdp_snapshot_bytes    = 0ull;
    uint64_t wide_snapshot_bytes   = 0ull;
    uint64_t kv_unique_page_bytes  = 0ull;
    size_t   num_nodes             = 0u;
    size_t   num_snapshots         = 0u;
    size_t   num_unique_kv_pages   = 0u;
    uint64_t lookups               = 0ull;
    uint64_t hits                  = 0ull;
    uint64_t inserts               = 0ull;
    uint64_t evictions             = 0ull;
    uint64_t cow_shared_page_reuse = 0ull;
};

// -----------------------------------------------------------------------------
// 4. `NemoChonkPrefixCache`
// -----------------------------------------------------------------------------
class NemoChonkPrefixCache {
public:
    NemoChonkPrefixCache() = default;
    explicit NemoChonkPrefixCache(const ModelConfig& cfg, const PrefixCacheOptions& opts = PrefixCacheOptions{});

    void configure(const ModelConfig& cfg, const PrefixCacheOptions& opts = PrefixCacheOptions{});
    void clear() noexcept;

    const ModelConfig&        config() const noexcept { return cfg_; }
    const PrefixCacheOptions& options() const noexcept { return opts_; }

    // Checks whether `token_pos` aligns with `page_tokens` or any explicit turn boundary.
    bool is_checkpoint_position(uint32_t token_pos, const std::vector<uint32_t>& turn_boundaries = {}) const noexcept;

    // Inserts a prefix snapshot from value-owned `DsaSlotState` (automatically deduplicating
    // identical full 16-token `DsaKvPage` blocks with ancestor CoW snapshots).
    bool insert_prefix(
        const int32_t*     tokens,
        uint32_t           num_tokens,
        const GdpSlotState& gdp_state,
        const DsaSlotState& dsa_state,
        const float*       wide_streams  = nullptr,
        PrefixBoundaryKind boundary      = PrefixBoundaryKind::Page64,
        uint64_t           boundary_salt = 0ull
    );

    // Inserts a prefix snapshot directly sharing `CowDsaSlotState`'s `shared_ptr<const DsaKvPage>` blocks.
    bool insert_prefix_cow(
        const int32_t*        tokens,
        uint32_t              num_tokens,
        const GdpSlotState&   gdp_state,
        const CowDsaSlotState& cow_dsa_state,
        const float*          wide_streams  = nullptr,
        PrefixBoundaryKind    boundary      = PrefixBoundaryKind::Page64,
        uint64_t              boundary_salt = 0ull
    );

    // Convenience helper capturing directly from `BatchSlotState` (`slot 0..7`).
    bool insert_from_slot(
        const int32_t*        tokens,
        uint32_t              num_tokens,
        const BatchSlotState& slot,
        PrefixBoundaryKind    boundary      = PrefixBoundaryKind::Page64,
        uint64_t              boundary_salt = 0ull
    );

    // O(longest_prefix_blocks) Radix lookup returning exact longest matched token length.
    PrefixLookupResult lookup_longest_prefix(
        const int32_t* tokens,
        uint32_t       num_tokens,
        uint32_t       max_match_tokens = UINT32_MAX,
        uint64_t       boundary_salt    = 0ull
    );

    // Restores GDP FP32 state, DSA KV cache, WideResidual boundary state, and `seq_pos` into `BatchSlotState`.
    bool restore_to_slot(const PrefixLookupResult& match, BatchSlotState& dst_slot) const;

    // Restores GDP FP32 state + value-owned `DsaSlotState` (safe independent copy for slot mutation).
    bool restore_state(
        const PrefixLookupResult& match,
        GdpSlotState&             dst_gdp,
        DsaSlotState&             dst_dsa,
        std::vector<float>*       dst_wide_streams = nullptr,
        uint32_t*                 dst_seq_pos      = nullptr
    ) const;

    // Restores GDP FP32 state + zero-copy CoW `CowDsaSlotState` sharing cached `DsaKvPage` blocks.
    bool restore_cow_state(
        const PrefixLookupResult& match,
        GdpSlotState&             dst_gdp,
        CowDsaSlotState&          dst_cow_dsa,
        std::vector<float>*       dst_wide_streams = nullptr,
        uint32_t*                 dst_seq_pos      = nullptr
    ) const;

    bool erase_node(uint64_t node_id);

    PrefixCacheStats stats() const noexcept { return stats_; }

    static uint64_t estimate_snapshot_bytes(
        const ModelConfig& cfg,
        KvCacheFormat      kv_fmt,
        uint32_t           kv_tokens,
        bool               store_fp32_exact    = false,
        bool               store_wide_residual = true
    ) noexcept;

private:
    struct RadixNode {
        uint64_t                                 id            = 0ull;
        uint64_t                                 parent_id     = 0ull;
        std::vector<int32_t>                     edge_tokens;
        uint32_t                                 total_tokens  = 0u;
        uint64_t                                 boundary_salt = 0ull;
        PrefixBoundaryKind                       boundary_kind = PrefixBoundaryKind::Page64;
        PrefixChainHash                          chain_hash{};
        std::unordered_map<int32_t, uint64_t>    children;
        bool                                     has_snapshot  = false;
        std::unique_ptr<PrefixSnapshot>          snapshot;
        std::list<uint64_t>::iterator            lru_it{};
    };

    void ensure_root();
    void touch_lru(uint64_t node_id);
    void release_node_snapshot(RadixNode& node);
    void prune_empty_ancestors(uint64_t start_node_id);
    bool evict_one_lru();
    void register_snapshot_bytes(const PrefixSnapshot& snap);
    void unregister_snapshot_bytes(const PrefixSnapshot& snap);
    uint64_t estimate_delta_bytes(const PrefixSnapshot& new_snap, const PrefixSnapshot* replacing_snap) const noexcept;

    bool insert_snapshot_internal(
        const int32_t*                  tokens,
        uint32_t                        num_tokens,
        std::unique_ptr<PrefixSnapshot> snap,
        PrefixBoundaryKind              boundary,
        uint64_t                        boundary_salt
    );

    ModelConfig        cfg_{};
    PrefixCacheOptions opts_{};
    uint64_t           next_node_id_ = 1ull;

    std::unordered_map<uint64_t, RadixNode> nodes_;
    std::list<uint64_t>                     lru_order_; // front = MRU, back = LRU

    struct TrackedKvPage {
        std::shared_ptr<const DsaKvPage> keep_ref;
        uint64_t                         bytes     = 0ull;
        uint64_t                         ref_count = 0ull;
    };
    std::unordered_map<const DsaKvPage*, TrackedKvPage> live_kv_pages_;

    PrefixCacheStats stats_{};
};

} // namespace strata::nemochonk
