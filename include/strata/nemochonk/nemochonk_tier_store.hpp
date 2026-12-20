#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_tier_store.hpp
//
// Adaptive Multi-Tier Expert Residency Store, Elastic 2 MiB VMM Pool,
// 1M-Token Pinned Host KV Ring, K=2 Router Lookahead + Non-Evicting Scratch,
// Peer GPU Duplicate Fallback, Page-Locked Parked Conversation Cache, and
// Atomic "STPROF31" Learned Profile Persistence for `strata-nemochonk`.
//
// 100% first-party Strata C++20; compiles identically under g++ -std=c++20,
// nvcc, and hipcc.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_hw_policy.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Tiering Constants & Learned Profile Binary Format ("STPROF31")
// -----------------------------------------------------------------------------
inline constexpr uint64_t kTierPoolAutoMaxDiscreteVramBytes = 34896609280ull; // 32.5 GiB
inline constexpr uint32_t kPrefillHostPinnedRoofPct         = 45u;            // <= 45% host pinned roof
inline constexpr uint8_t  kLearnedProfileMagic[8]           = {'S', 'T', 'P', 'R', 'O', 'F', '3', '1'};
inline constexpr uint32_t kLearnedProfileVersion            = 310u;

#pragma pack(push, 1)
struct LearnedProfileHeaderV31 {
    uint8_t  magic[8];          // "STPROF31"
    uint32_t version;           // 310
    uint32_t flags;             // 0
    uint32_t n_moe_layers;
    uint32_t n_experts;
    uint64_t num_records;       // n_moe_layers * n_experts
    uint64_t resident_count;
    uint64_t total_tokens_seen;
    uint8_t  reserved[16];
};
static_assert(sizeof(LearnedProfileHeaderV31) == 64);

struct LearnedProfileRecordV31 {
    uint16_t moe_slot;
    uint16_t expert_id;
    uint8_t  resident;          // 1 if resident in GPU0 VRAM / UMA, 0 otherwise
    uint8_t  reserved[3];
    float    decayed_heat;
    float    strp_prior;
    uint32_t rank_index;
};
static_assert(sizeof(LearnedProfileRecordV31) == 20);
#pragma pack(pop)

// -----------------------------------------------------------------------------
// 2. Configuration, Location Enums, and Dispatch Plan Structures
// -----------------------------------------------------------------------------
struct TierStoreOptions {
    TargetArchFamily   target_arch                      = TargetArchFamily::HostSimGpu;
    bool               is_windows_wddm                  = false;
    bool               vram_budget_is_total_device_vram = false;

    uint64_t           vram_budget_bytes                = 0ull;
    uint64_t           ram_budget_bytes                 = 0ull;
    uint64_t           kv_floor_tokens                  = 0ull; // --kv-pool on|full|N
    KvCacheFormat      kv_format                        = KvCacheFormat::FP8_E4M3;
    uint64_t           kv_host_ring_bytes               = 0ull; // --kv-host (e.g. 4 GiB pinned DDR5 ring)

    // -1 auto = 100% dynamic slot pool when discrete VRAM <= 32.5 GiB, 1 = force on, 0 = force off
    int32_t            tier_pool_mode                   = -1;
    bool               vram_elastic_vmm                 = false; // --vram-elastic 2 MiB physical granules
    bool               non_borrowing_prefill            = true;  // dedicated prefill workspace <= 45% host pinned roof
    uint64_t           host_pinned_total_bytes          = 0ull;  // optional explicit host pinned pool size

    // Adaptive hysteresis & decay
    uint32_t           victim_half_life_tokens          = 256u;
    uint32_t           admit_min_uses                   = 2u;
    float              admit_margin                     = 1.25f;
    uint32_t           adapt_swaps_per_step             = 4u;
    uint32_t           fetch_scratch_slots              = 8u;    // non-evicting single-miss scratch slots
    std::vector<float> layer_weights;                            // optional per-moe-slot hysteresis weights

    // K=2 lookahead & prefetch throttling
    uint32_t           lookahead_k                      = 2u;
    uint32_t           lookahead_hint_rank              = 12u;
    uint64_t           lookahead_inflight_cap_bytes     = 16ull * 1024ull * 1024ull;

    // NVMe O_DIRECT / TurboSSD tail-skip
    bool               turbo_ssd                        = false;
    float              turbo_mass_cutoff                = 0.90f;
    uint32_t           odirect_ring_slots               = 16u;

    // Multi-GPU peer expert card (--peer-ampere / peer mode)
    bool               peer_card_enabled                = false;
    uint64_t           peer_vram_bytes                  = 0ull;
    bool               peer_ampere_arch                 = false;
    double             peer_pcie_gbps                   = 0.0;

    // Page-locked parked conversation cache
    uint64_t           conversation_cache_ram_bytes        = 0ull;
    uint64_t           conversation_cache_disk_queue_bytes = 4ull << 30;
    std::string        conversation_spill_dir;
};

enum class ExpertLocationKind : uint8_t {
    UmaZeroCopy      = 0,
    VramResident     = 1,
    PeerCardResident = 2,
    RamPinnedInPlace = 3,
    SsdODirectRing   = 4,
    SkippedTurbo     = 5,
};

struct RoutedExpertAssignment {
    uint32_t              expert_id  = 0u;
    ExpertLocationKind    location   = ExpertLocationKind::RamPinnedInPlace;
    int32_t               slot_index = -1;
    const uint8_t*        data_ptr   = nullptr;
    std::vector<uint32_t> token_rows;
    std::vector<float>    gate_weights;
};

struct BackgroundPromotionOp {
    uint32_t       moe_slot          = 0u;
    uint32_t       admit_expert_id   = 0u;
    uint32_t       evict_expert_id   = 0xFFFFFFFFu;
    int32_t        target_slot_index = -1;
    const uint8_t* src_host_ptr      = nullptr;
    uint8_t*       dst_device_ptr    = nullptr;
    uint32_t       bytes             = 0u;
    bool           use_scratch_slot  = false;
    float          admit_heat        = 0.0f;
    float          victim_heat       = 0.0f;
};

struct LayerDispatchPlan {
    uint32_t                            moe_slot = 0u;
    uint32_t                            batch_rows = 0u;
    uint32_t                            top_k = 0u;
    std::vector<RoutedExpertAssignment> vram_gpu_assignments;
    std::vector<RoutedExpertAssignment> peer_gpu_assignments;
    std::vector<RoutedExpertAssignment> cpu_ram_in_place_assignments;
    std::vector<RoutedExpertAssignment> ssd_ring_assignments;
    std::vector<RoutedExpertAssignment> skipped_turbo_assignments;
    std::vector<BackgroundPromotionOp>  background_promotions;

    uint32_t                            total_routed_selections = 0u;
    uint32_t                            vram_hits               = 0u;
    uint32_t                            scratch_hits            = 0u;
    uint32_t                            peer_hits               = 0u;
    uint32_t                            cpu_ram_misses          = 0u;
    uint32_t                            ssd_misses              = 0u;
    uint32_t                            skipped_turbo           = 0u;
};

struct LookaheadK2Result {
    uint32_t                           target_moe_slot     = 0u;
    bool                               valid               = false;
    std::vector<uint32_t>              predicted_experts;
    std::vector<int32_t>               shielded_vram_slots;
    std::vector<BackgroundPromotionOp> staged_scratch_ops;
    uint64_t                           inflight_bytes_used = 0ull;
};

struct ElasticVmmResizeResult {
    bool                  ok                    = false;
    uint64_t              granules_changed      = 0ull;
    uint64_t              bytes_changed         = 0ull;
    uint64_t              mapped_granules       = 0ull;
    uint64_t              total_granules        = 0ull;
    uint32_t              live_main_vram_slots  = 0u;
    uint32_t              retired_expert_count  = 0u;
    uint32_t              peer_fallback_count   = 0u;
    uint32_t              ram_fallback_count    = 0u;
    uint32_t              ssd_fallback_count    = 0u;
    std::vector<uint32_t> retired_expert_global_ids;
};

struct ClearConversationCacheResult {
    size_t   cleared_entries   = 0u;
    size_t   skipped_in_flight = 0u;
    uint64_t freed_ram_bytes   = 0ull;
    uint64_t freed_disk_bytes  = 0ull;
};

struct TierStoreStats {
    bool     initialized                  = false;
    bool     uma_mode                     = false;
    bool     dynamic_tier_pool_active     = false;
    bool     vram_elastic_active          = false;
    bool     non_borrowing_prefill        = false;
    bool     prefill_borrows_expert_slots = false;

    uint32_t n_moe_layers                 = 0u;
    uint32_t n_experts_per_layer          = 0u;
    uint32_t total_experts                = 0u;

    uint32_t uma_resident_experts         = 0u;
    uint32_t full_main_vram_slots         = 0u;
    uint32_t live_main_vram_slots         = 0u;
    uint32_t main_vram_resident_experts   = 0u;
    uint32_t scratch_slots_total          = 0u;
    uint32_t scratch_slots_used           = 0u;
    uint32_t peer_slots_total             = 0u;
    uint32_t peer_unique_experts          = 0u;
    uint32_t peer_duplicate_experts       = 0u;
    uint32_t ram_resident_experts         = 0u;
    uint32_t ssd_resident_experts         = 0u;

    uint64_t vram_reserve_bytes           = 0ull;
    uint64_t kv_bytes_per_token           = 0ull;
    uint64_t kv_vram_floor_bytes          = 0ull;
    uint64_t kv_elastic_borrowed_bytes    = 0ull;
    uint64_t host_kv_ring_capacity_bytes  = 0ull;
    uint64_t host_kv_ring_capacity_tokens = 0ull;
    uint64_t host_kv_ring_used_tokens     = 0ull;
    uint64_t prefill_host_pinned_roof_bytes = 0ull;
    uint64_t prefill_workspace_bytes      = 0ull;

    uint64_t mapped_vmm_granules          = 0ull;
    uint64_t total_vmm_granules           = 0ull;
    uint64_t vram_virtual_base            = 0ull;

    uint64_t total_tokens_processed       = 0ull;
    uint64_t total_promotions_queued      = 0ull;
    uint64_t total_lookahead_shields      = 0ull;
    uint64_t total_lookahead_stages       = 0ull;

    size_t   parked_conversations         = 0u;
    uint64_t parked_ram_bytes             = 0ull;
    uint64_t parked_disk_bytes            = 0ull;
};

/// Optional backend callbacks so CUDA/HIP/SYCL/Metal runtimes can bind real device
/// memory and async H2D streams without introducing driver link dependencies.
struct TierDeviceHooks {
    void* user_ctx = nullptr;
    bool (*vmm_reserve)(void* ctx, uint64_t bytes, uint64_t granule_bytes, uintptr_t* out_va) = nullptr;
    void (*vmm_release)(void* ctx, uintptr_t va, uint64_t bytes) = nullptr;
    bool (*vmm_map_granule)(void* ctx, uintptr_t va, uint64_t offset, uint64_t granule_bytes) = nullptr;
    bool (*vmm_unmap_granule)(void* ctx, uintptr_t va, uint64_t offset, uint64_t granule_bytes) = nullptr;
    bool (*h2d_copy_async)(void* ctx, uint8_t* dst_device, const uint8_t* src_host, uint64_t bytes) = nullptr;
    bool (*h2d_peer_copy_async)(void* ctx, uint8_t* dst_peer, const uint8_t* src_host, uint64_t bytes) = nullptr;
};

// -----------------------------------------------------------------------------
// 3. Policy Helpers
// -----------------------------------------------------------------------------

/// Resolves `--kv-pool on|full|N` into a floor token count.
uint64_t resolve_kv_pool_tokens(std::string_view flag, uint64_t max_context) noexcept;

/// Evaluates whether 100% dynamic slot pooling is active given TierStoreOptions.
bool is_dynamic_tier_pool_enabled(const TierStoreOptions& opts) noexcept;

// -----------------------------------------------------------------------------
// 4. AdaptiveExpertTierStore
// -----------------------------------------------------------------------------
class AdaptiveExpertTierStore {
public:
    AdaptiveExpertTierStore() = default;
    ~AdaptiveExpertTierStore();

    AdaptiveExpertTierStore(const AdaptiveExpertTierStore&) = delete;
    AdaptiveExpertTierStore& operator=(const AdaptiveExpertTierStore&) = delete;

    void set_hooks(const TierDeviceHooks& hooks) noexcept;
    void set_layer_weights(const std::vector<float>& weights);

    /// Initializes tier placement from Section-3 StrataExpertEntryV11 and Section-2 STRP
    /// (or an optional "STPROF31" learned profile).
    bool init(
        const ModelConfig&                       model_cfg,
        const TierStoreOptions&                  opts,
        const std::vector<StrataExpertEntryV11>& expert_entries,
        const std::vector<StrpProfileRecord>&    strp_records,
        const uint8_t*                           section4_host_base,
        const std::string&                       learned_profile_path,
        std::string&                             err);

    bool init(
        const ModelConfig&                       model_cfg,
        const TierStoreOptions&                  opts,
        const std::vector<StrataExpertEntryV11>& expert_entries,
        const std::vector<StrpProfileRecord>&    strp_records,
        const uint8_t*                           section4_host_base,
        std::string&                             err);

    void reset();

    /// Plans MoE dispatch for `moe_slot`, applies exponential decay (`victim_half_life_tokens`),
    /// evaluates `(admit_min_uses, admit_margin, layer_weights)` hysteresis against unshielded
    /// lowest-heat resident victims, and emits non-blocking background promotions.
    LayerDispatchPlan plan_and_learn_layer(
        uint32_t        moe_slot,
        const uint32_t* selected_experts,
        const float*    selected_weights,
        uint32_t        batch_rows,
        uint32_t        top_k);

    /// Predicts `current_moe_slot + lookahead_k` top experts from `latent_768 * lookahead_router_w`
    /// and `coactivation_top16`, shields resident hits, and stages cold misses into non-evicting
    /// `fetch_scratch_slots` within `lookahead_inflight_cap_bytes`.
    LookaheadK2Result apply_lookahead_k2(
        uint32_t        current_moe_slot,
        const float*    latent_768,
        const float*    lookahead_router_w,
        const uint16_t* coactivation_top16);

    /// Elastic VMM: retires coldest 2 MiB-granule tail expert slots (falling back seamlessly
    /// to PeerCardResident or RamPinnedInPlace) without changing base virtual table pointers.
    ElasticVmmResizeResult grow_kv_elastic(uint64_t extra_kv_bytes);

    /// Elastic VMM: re-maps physical 2 MiB granules back to the expert pool without changing
    /// base virtual table pointers.
    ElasticVmmResizeResult shrink_kv_elastic(uint64_t freed_kv_bytes);

    /// Host 1M-context KV ring reservation accounting.
    bool allocate_host_kv_ring_tokens(uint64_t tokens) noexcept;
    void free_host_kv_ring_tokens(uint64_t tokens) noexcept;

    /// Page-locked parked conversation cache (with optional LRU disk spill).
    bool park_conversation(
        const std::string& conv_id,
        const void*        kv_data,
        size_t             bytes,
        bool               allow_disk_spill);

    bool restore_conversation(
        const std::string& conv_id,
        void*              out_kv_data,
        size_t             max_bytes,
        size_t&            out_bytes,
        bool               erase_on_restore = false);

    bool restore_conversation(
        const std::string&    conv_id,
        std::vector<uint8_t>& out_kv_data,
        bool                  erase_on_restore = false);

    bool mark_conversation_in_flight(const std::string& conv_id, bool in_flight);
    ClearConversationCacheResult clear_conversation_cache();

    /// Atomic learned profile persistence ("STPROF31").
    bool save_learned_profile(const std::string& path, std::string& err) const;
    bool load_learned_profile(const std::string& path, std::string& err, bool rebalance_resident_tiers = true);

    /// Inspection helpers.
    ExpertLocationKind expert_location(uint32_t moe_slot, uint32_t expert_id) const noexcept;
    int32_t            expert_vram_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept;
    int32_t            expert_peer_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept;
    bool               is_slot_lookahead_shielded(int32_t vram_slot) const noexcept;
    const uint8_t*     vram_slot_virtual_ptr(int32_t vram_slot) const noexcept;
    TierStoreStats     stats() const noexcept;

private:
    struct ExpertState {
        uint32_t       moe_slot       = 0u;
        uint32_t       expert_id      = 0u;
        uint64_t       body_offset    = 0ull;
        uint32_t       body_bytes     = 0u;
        float          strp_prior     = 0.0f;
        float          decayed_heat   = 0.0f;
        uint32_t       recent_uses    = 0u;
        uint32_t       learned_rank   = 0xFFFFFFFFu;
        int32_t        uma_slot       = -1;
        int32_t        vram_slot      = -1; // main GPU0 VRAM slot
        int32_t        scratch_slot   = -1; // non-evicting GPU0 scratch slot
        int32_t        peer_slot      = -1; // GPU1 peer VRAM slot
        bool           in_ram         = false;
        bool           on_ssd         = false;
        const uint8_t* host_ptr       = nullptr;
    };

    struct VramSlotState {
        uint32_t capacity_bytes        = 0u;
        uint64_t byte_offset           = 0ull;
        uint64_t byte_end              = 0ull;
        int32_t  resident_global_idx   = -1;
        bool     mapped                = false;
        bool     lookahead_shielded    = false;
        uint32_t shield_until_moe_slot = 0u;
    };

    struct ScratchSlotState {
        uint32_t capacity_bytes      = 0u;
        uint64_t byte_offset         = 0ull;
        int32_t  staged_global_idx   = -1;
        uint32_t target_moe_slot     = 0u;
        bool     ready               = false;
        uint64_t lru_seq             = 0ull;
        uint32_t staged_bytes        = 0u;
    };

    struct PeerSlotState {
        uint32_t capacity_bytes      = 0u;
        uint64_t byte_offset         = 0ull;
        int32_t  resident_global_idx = -1;
        bool     is_duplicate_of_gpu0 = false;
    };

    struct ParkedConversationEntry {
        std::string conv_id;
        uint64_t    byte_size       = 0ull;
        uint64_t    lru_seq         = 0ull;
        bool        in_ram          = false;
        bool        page_locked     = false;
        bool        spilled_to_disk = false;
        bool        in_flight       = false;
        void*       locked_buf      = nullptr;
        size_t      locked_alloc_sz = 0u;
        std::string disk_spill_path;
    };

    ExpertLocationKind resolve_effective_location_locked(const ExpertState& e) const noexcept;
    const uint8_t*     resolve_effective_ptr_locked(const ExpertState& e, ExpertLocationKind loc) const noexcept;
    float              effective_heat_locked(const ExpertState& e) const noexcept;
    void               clear_expired_shields_locked(uint32_t finished_moe_slot) noexcept;
    void               copy_to_vram_slot_locked(int32_t slot_idx, const ExpertState& src) noexcept;
    void               copy_to_scratch_slot_locked(int32_t scratch_idx, const ExpertState& src) noexcept;
    void               copy_to_peer_slot_locked(int32_t peer_idx, const ExpertState& src) noexcept;
    bool               evict_tail_slots_past_locked(uint32_t new_live_slots, ElasticVmmResizeResult& res);
    bool               rebalance_from_ranks_locked(const std::vector<uint32_t>& sorted_global_indices, std::string& err);
    void               free_parked_entry_resources(ParkedConversationEntry& entry) noexcept;
    bool               evict_one_parked_ram_entry_locked(bool allow_disk_spill);
    bool               evict_one_parked_disk_entry_locked();
    void               release_vram_backing_locked() noexcept;

    mutable std::mutex tier_mu_;
    mutable std::mutex conv_mu_;

    bool               initialized_              = false;
    ModelConfig        model_cfg_{};
    TierStoreOptions   opts_{};
    TierDeviceHooks    hooks_{};
    const uint8_t*     section4_host_base_       = nullptr;

    uint32_t           n_moe_layers_             = 0u;
    uint32_t           n_experts_                = 0u;
    std::vector<float> layer_weights_;
    std::vector<ExpertState> experts_;

    bool               uma_mode_                 = false;
    bool               dynamic_pool_active_      = false;
    uint64_t           vram_reserve_bytes_       = 0ull;
    uint64_t           kv_bytes_per_token_       = 0ull;
    uint64_t           kv_vram_floor_bytes_      = 0ull;
    uint64_t           kv_elastic_borrowed_bytes_ = 0ull;
    uint64_t           host_kv_ring_cap_bytes_   = 0ull;
    uint64_t           host_kv_ring_cap_tokens_  = 0ull;
    uint64_t           host_kv_ring_used_tokens_ = 0ull;
    uint64_t           prefill_roof_bytes_       = 0ull;
    uint64_t           prefill_workspace_bytes_  = 0ull;

    // GPU0 main VRAM pool (2 MiB elastic VMM granules when enabled)
    uintptr_t          vram_virtual_base_        = 0u;
    bool               vram_va_from_hook_        = false;
    uint64_t           vram_virtual_span_bytes_  = 0ull;
    uint64_t           total_vmm_granules_       = 0ull;
    uint64_t           mapped_vmm_granules_      = 0ull;
    uint32_t           live_main_slots_          = 0u;
    std::vector<VramSlotState> vram_slots_;
    std::vector<uint8_t>       sim_vram_backing_;

    // Non-evicting single-miss scratch slots
    uintptr_t          scratch_virtual_base_     = 0u;
    std::vector<ScratchSlotState> scratch_slots_;
    std::vector<uint8_t>          sim_scratch_backing_;
    uint64_t           scratch_lru_counter_      = 0ull;
    uint64_t           lookahead_inflight_bytes_ = 0ull;
    std::vector<uint32_t> last_selected_per_layer_;

    // Multi-GPU peer VRAM pool
    uintptr_t          peer_virtual_base_        = 0u;
    std::vector<PeerSlotState> peer_slots_;
    std::vector<uint8_t>       sim_peer_backing_;

    // O_DIRECT ring state
    uint32_t           odirect_ring_cursor_      = 0u;

    // Counters
    uint64_t           total_tokens_processed_   = 0ull;
    uint64_t           total_promotions_queued_  = 0ull;
    uint64_t           total_lookahead_shields_  = 0ull;
    uint64_t           total_lookahead_stages_   = 0ull;

    // Parked conversation cache
    std::unordered_map<std::string, ParkedConversationEntry> parked_convs_;
    uint64_t           conv_lru_counter_         = 0ull;
    uint64_t           conv_ram_used_bytes_      = 0ull;
    uint64_t           conv_disk_used_bytes_     = 0ull;
    std::string        spill_dir_path_;
};

} // namespace strata::nemochonk
