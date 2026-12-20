#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_ep_multigpu.hpp
//
// Tier 3 Multi-GPU Disjoint Expert Parallelism (`EP-1` / `EP-2` / `EP-4`)
// in `768`-Dim Latent Space for `NemoChonk-Nano-95B-A7B`:
//
//   1. `EpDisjointPlanner`:
//      - Disjoint `(moe_slot, expert_id) -> rank in [0..W-1]` placement across
//        `world_size in {1, 2, 4}` with replicated trunk and zero duplicate
//        expert slabs across GPUs.
//      - Capacity-bounded min-load greedy + 1-opt/2-opt swap balancer over
//        `STRP` `p_hit` (falling back to `body_bytes` / uniform prior) and
//        `body_bytes`, guaranteeing `< 2.0%` compute-load skew on Zipfian
//        distributions and exact per-rank VRAM fit planning (`2x 24 GiB`
//        Compact, `2x 32 GiB` / `4x 16 GiB` Ultra -> 100% VRAM resident).
//
//   2. `LatentEpTransport`:
//      - Three selectable transport backends:
//          * `TransportKind::NvlinkOrPcieP2P`
//          * `TransportKind::HostPinnedRing`
//          * `TransportKind::SimInProcess`
//      - Compresses `[M, latent_dim]` (`768` BF16 = `1,536 B/row`, `4x` smaller
//        than `dim = 3072`) + compact routing bitmap (skipping transmitting
//        row `r` to rank `p` when none of row `r`'s `top-k` experts live on
//        rank `p`), dispatches concurrently across `W` rank worker streams/
//        threads, and reduces `[M, latent_dim]` + sharded `SharedExpert`
//        partials in strict ascending rank order (`0 + 1 + ... + W-1`).
//
//   3. `EpShortcutMoEExecutor`:
//      - Executes all `28` `ShortcutMoE` sublayers across `EP-1`, `EP-2`, `EP-4`
//        for `C1..C8` (`M = 1..64` rows) and all 6 production codecs (`MXFP4`,
//        `S2_E8P`, `S3_K`, `S4_K`, `S6_K`, `S8_K`), sharding `SharedExpert`
//        `[dim -> shared_hidden_dim -> dim]` column/row-wise across the `W`
//        ranks (`shared_hidden_dim / W` columns per rank) and exposing exact
//        byte-traffic telemetry.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "strata/nemochonk/nemochonk_engine.hpp"
#include "strata/nemochonk/nemochonk_kernels.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Disjoint Multi-GPU Expert Placement Planner (`EpDisjointPlanner`)
// -----------------------------------------------------------------------------
struct EpClusterPlan {
    bool        ok                            = false;
    std::string error;

    uint32_t    world_size                    = 1u; // 1, 2, or 4
    uint32_t    n_moe_layers                  = 0u;
    uint32_t    n_experts                     = 0u;

    uint64_t    per_gpu_vram_bytes            = 0ull;
    uint64_t    trunk_bytes_per_gpu           = 0ull;
    uint64_t    kv_bytes_per_gpu              = 0ull;
    uint64_t    available_expert_vram_per_gpu = 0ull;
    uint64_t    total_expert_bytes            = 0ull;

    bool        zero_pcie_miss_all_vram       = false;
    bool        fits_100pct_vram              = false;

    double      max_strp_heat_skew_pct        = 0.0; // max(global_heat_skew_pct, max_layer_heat_skew_pct)
    double      global_heat_skew_pct          = 0.0;
    double      max_layer_heat_skew_pct       = 0.0;
    double      max_byte_skew_pct             = 0.0;
    double      max_layer_byte_skew_pct       = 0.0;

    // [moe_slot][expert_id] -> owner rank in [0 .. world_size - 1]
    std::vector<std::vector<uint8_t>> owner_rank;
    // [moe_slot][expert_id] -> 1 if resident in owner GPU VRAM, 0 if spilled to host
    std::vector<std::vector<uint8_t>> resident_in_vram;

    // Per-rank summaries [world_size]
    std::vector<uint32_t> rank_expert_counts;
    std::vector<uint32_t> rank_vram_resident_counts;
    std::vector<uint32_t> rank_host_spill_counts;
    std::vector<uint64_t> rank_expert_bytes;
    std::vector<uint64_t> rank_vram_expert_bytes;
    std::vector<uint64_t> rank_total_vram_used_bytes;
    std::vector<double>   rank_heat_sums;

    uint8_t owner_of(uint32_t moe_slot, uint32_t expert_id) const noexcept {
        if (moe_slot >= owner_rank.size() || expert_id >= owner_rank[moe_slot].size()) {
            return 0u;
        }
        return owner_rank[moe_slot][expert_id];
    }

    bool is_vram_resident(uint32_t moe_slot, uint32_t expert_id) const noexcept {
        if (moe_slot >= resident_in_vram.size() || expert_id >= resident_in_vram[moe_slot].size()) {
            return false;
        }
        return resident_in_vram[moe_slot][expert_id] != 0u;
    }

    uint32_t total_assigned_experts() const noexcept {
        uint32_t tot = 0u;
        for (uint32_t c : rank_expert_counts) {
            tot += c;
        }
        return tot;
    }

    uint32_t vram_resident_expert_count() const noexcept {
        uint32_t tot = 0u;
        for (uint32_t c : rank_vram_resident_counts) {
            tot += c;
        }
        return tot;
    }

    uint32_t host_spill_expert_count() const noexcept {
        uint32_t tot = 0u;
        for (uint32_t c : rank_host_spill_counts) {
            tot += c;
        }
        return tot;
    }

    std::string to_summary() const;
};

class EpDisjointPlanner {
public:
    static EpClusterPlan plan_ep_cluster(
        uint32_t                                 world_size,
        uint64_t                                 per_gpu_vram_bytes,
        uint64_t                                 trunk_bytes,
        uint64_t                                 kv_per_gpu_bytes,
        const std::vector<StrataExpertEntryV11>& experts,
        const std::vector<StrpProfileRecord>&    strp = {},
        uint32_t                                 n_moe_layers_hint = 0u,
        uint32_t                                 n_experts_hint    = 0u
    );

    static EpClusterPlan plan_ep_cluster(
        const ModelConfig&                       cfg,
        uint32_t                                 world_size,
        uint64_t                                 per_gpu_vram_bytes,
        uint64_t                                 trunk_bytes,
        uint64_t                                 kv_per_gpu_bytes,
        const std::vector<StrataExpertEntryV11>& experts,
        const std::vector<StrpProfileRecord>&    strp = {}
    );
};

// -----------------------------------------------------------------------------
// 2. Latent-768 P2P & Pinned Host-Exchange Ring Transport (`LatentEpTransport`)
// -----------------------------------------------------------------------------
enum class TransportKind : uint8_t {
    SimInProcess    = 0, // Deterministic multi-rank in-process worker pool
    HostPinnedRing  = 1, // Page-locked host ring buffer for consumer PCIe boards without P2P BAR
    NvlinkOrPcieP2P = 2, // Direct GPU-to-GPU NVLink / PCIe P2P staging & peer transfer
};

enum class TransportPrecision : uint8_t {
    Fp32 = 0, // Exact 4 B/elem (`3,072 B/row` at latent_dim=768)
    Bf16 = 1, // Compressed 2 B/elem (`1,536 B/row` at latent_dim=768)
};

struct EpTransportOptions {
    uint32_t           world_size       = 1u; // 1, 2, or 4
    uint32_t           max_rows         = kMaxBatchVerifyRows; // 64
    uint32_t           dim              = 3072u;
    uint32_t           latent_dim       = 768u;
    TransportKind      transport_kind   = TransportKind::SimInProcess;
    TransportPrecision latent_precision = TransportPrecision::Bf16;
    TransportPrecision shared_precision = TransportPrecision::Fp32;
    std::vector<int>   gpu_device_ids; // Optional device ordinals [world_size]
};

struct EpTransportStepStats {
    uint64_t bytes_transferred_latent       = 0ull; // scatter + gather + bitmap
    uint64_t bytes_transferred_scatter      = 0ull;
    uint64_t bytes_transferred_gather       = 0ull;
    uint64_t bytes_transferred_bitmap       = 0ull;
    uint64_t bytes_transferred_shared       = 0ull;
    uint32_t skipped_rank_row_transmissions = 0u;
    std::vector<uint64_t> per_rank_rows_dispatched;
};

class LatentEpTransport {
public:
    LatentEpTransport() = default;
    ~LatentEpTransport();

    LatentEpTransport(const LatentEpTransport&) = delete;
    LatentEpTransport& operator=(const LatentEpTransport&) = delete;

    bool init(const EpTransportOptions& opts, std::string* err = nullptr);
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    const EpTransportOptions& options() const noexcept { return opts_; }
    bool pinned_ring_locked() const noexcept { return pinned_locked_; }
    uint64_t pinned_ring_bytes() const noexcept { return pinned_ring_bytes_; }
    bool p2p_peer_access_enabled(uint32_t src_rank, uint32_t dst_rank) const noexcept;

    // Compact routing bitmap helpers (`world_size` bits per row)
    static void build_routing_bitmap(
        uint32_t             M,
        uint32_t             top_k,
        const int32_t*       topk_ids,
        const uint8_t*       active_mask,
        uint32_t             moe_slot,
        const EpClusterPlan& plan,
        uint32_t             world_size,
        std::vector<uint8_t>& out_packed_bitmap,
        std::vector<uint8_t>& out_row_masks
    );

    static bool query_routing_bitmap(
        const uint8_t* packed_bitmap,
        uint32_t       row,
        uint32_t       rank,
        uint32_t       world_size
    ) noexcept;

    // Per-rank input view handed to each rank's concurrent worker during dispatch.
    struct RankDispatchView {
        uint32_t        rank            = 0u;
        uint32_t        M               = 0u;
        uint32_t        dim             = 0u;
        uint32_t        latent_dim      = 0u;
        const uint32_t* hit_rows        = nullptr; // [hit_row_count] ascending global row indices
        uint32_t        hit_row_count   = 0u;
        const float*    z_in_packed_f32 = nullptr; // [hit_row_count, latent_dim] unpacked on rank
        const float*    x_shared_f32    = nullptr; // [M, dim] (replicated trunk post-mixer input)
        const uint8_t*  active_mask     = nullptr; // [M]
        float*          z_partial_out   = nullptr; // [hit_row_count, latent_dim]
        float*          u_shared_out    = nullptr; // [M, dim]
        gpu::Stream*    stream          = nullptr;
    };

    using RankWorkerFn = std::function<void(RankDispatchView& view)>;

    // 1. Packs compact routing bitmap + compressed `[M, latent_dim]` rows per rank
    //    (skipping rows with 0 expert hits on rank `p`).
    // 2. Dispatches `worker_fn(rank)` concurrently across `world_size` worker threads/streams.
    // 3. Compresses/transfers partials via the selected backend and reduces `[M, latent_dim]`
    //    and `[M, dim]` partials in strict ascending rank order `0 + 1 + ... + (W - 1)`.
    bool dispatch_and_reduce(
        uint32_t              M,
        const float*          z_in,            // [M, latent_dim]
        const float*          x_shared,        // [M, dim]
        const uint8_t*        active_mask,     // [M] (nullable)
        const uint8_t*        row_rank_masks,  // [M] bit `p` set iff row `r` hits rank `p`
        uint32_t              bitmap_bytes,
        const RankWorkerFn&   worker_fn,
        float*                z_routed_out,    // [M, latent_dim]
        float*                u_shared_out,    // [M, dim]
        EpTransportStepStats* out_stats = nullptr,
        std::string*          err       = nullptr
    );

private:
    struct alignas(64) RankBuffers {
        uint32_t              rank = 0u;
        std::vector<uint32_t> hit_rows;
        std::vector<uint8_t>  scatter_wire;    // Compressed incoming latent packet for this rank
        std::vector<uint8_t>  gather_latent_wire;
        std::vector<uint8_t>  gather_shared_wire;
        std::vector<uint8_t>  p2p_peer_rx_slot;
        std::vector<uint8_t>  p2p_peer_tx_slot;
        std::vector<float>    z_in_unpacked;   // [max_rows, latent_dim]
        std::vector<float>    z_partial_f32;   // [max_rows, latent_dim]
        std::vector<float>    u_shared_f32;    // [max_rows, dim]
        gpu::Stream           stream;
    };

    void worker_loop(uint32_t rank_idx);
    void release_pinned_ring() noexcept;

    EpTransportOptions                        opts_{};
    bool                                      initialized_       = false;
    std::vector<std::unique_ptr<RankBuffers>> ranks_;

    // HostPinnedRing backing
    uint8_t*                 pinned_ring_ptr_   = nullptr;
    size_t                   pinned_alloc_sz_   = 0u;
    uint64_t                 pinned_ring_bytes_ = 0ull;
    bool                     pinned_locked_     = false;
    uint32_t                 ring_slot_cursor_  = 0u;
    uint64_t                 ring_slot_stride_  = 0ull;
    bool                     pinned_cuda_alloc_ = false;

    // P2P peer matrix [world_size * world_size]
    std::vector<uint8_t>     p2p_accessible_;

    // Persistent multi-rank worker pool
    std::vector<std::thread> workers_;
    std::mutex               mu_;
    std::condition_variable  cv_;
    std::condition_variable  done_cv_;
    uint64_t                 epoch_             = 0ull;
    bool                     stop_              = false;
    std::atomic<uint32_t>    pending_workers_{0u};
    const RankWorkerFn*      active_fn_         = nullptr;
    uint32_t                 active_M_          = 0u;
    const float*             active_x_shared_   = nullptr;
    const uint8_t*           active_mask_       = nullptr;
};

// -----------------------------------------------------------------------------
// 3. Multi-GPU Disjoint ShortcutMoE Executor (`EpShortcutMoEExecutor`)
// -----------------------------------------------------------------------------
struct EpLayerMetrics {
    uint32_t              moe_slot                       = 0u;
    uint32_t              batch_rows                     = 0u;
    uint32_t              active_rows                    = 0u;
    uint64_t              bytes_transferred_latent       = 0ull;
    uint64_t              bytes_transferred_scatter      = 0ull;
    uint64_t              bytes_transferred_gather       = 0ull;
    uint64_t              bytes_transferred_bitmap       = 0ull;
    uint64_t              bytes_transferred_shared       = 0ull;
    uint64_t              full_dim_fp32_oneway_bytes     = 0ull; // M * dim * 4 * world_size
    uint64_t              full_dim_fp32_bidir_bytes      = 0ull; // 2 * M * dim * 4 * world_size
    double                compression_ratio_vs_full_dim  = 1.0;  // full_dim_fp32_bidir_bytes / bytes_transferred_latent
    double                latent_to_full_oneway_ratio    = 0.0;  // bytes_transferred_latent / full_dim_fp32_oneway_bytes
    uint32_t              skipped_rank_row_transmissions = 0u;
    uint32_t              host_miss_dispatches           = 0u;
    std::vector<uint64_t> per_rank_hit_counts;
    std::vector<uint64_t> per_rank_rows_dispatched;
    std::vector<uint64_t> per_rank_shared_cols;
    std::vector<uint64_t> per_rank_shared_weight_bytes;
};

struct EpExecutorTelemetry {
    uint32_t              world_size                           = 1u;
    TransportKind         transport_kind                       = TransportKind::SimInProcess;
    TransportPrecision    latent_precision                     = TransportPrecision::Bf16;
    TransportPrecision    shared_precision                     = TransportPrecision::Fp32;
    bool                  zero_pcie_miss_all_vram              = false;
    uint64_t              total_layer_calls                    = 0ull;
    uint64_t              bytes_transferred_latent               = 0ull;
    uint64_t              bytes_transferred_shared               = 0ull;
    uint64_t              full_dim_fp32_oneway_bytes           = 0ull;
    uint64_t              full_dim_fp32_bidir_bytes            = 0ull;
    double                compression_ratio_vs_full_dim        = 1.0;
    uint64_t              total_skipped_rank_row_transmissions = 0ull;
    uint64_t              total_host_miss_dispatches           = 0ull;
    uint64_t              total_shared_weight_bytes            = 0ull;
    std::vector<uint64_t> per_rank_hit_counts;
    std::vector<uint64_t> per_rank_shared_weight_bytes;
};

class EpShortcutMoEExecutor {
public:
    EpShortcutMoEExecutor() = default;
    ~EpShortcutMoEExecutor() = default;

    EpShortcutMoEExecutor(const EpShortcutMoEExecutor&) = delete;
    EpShortcutMoEExecutor& operator=(const EpShortcutMoEExecutor&) = delete;

    bool init(
        const ModelConfig&                 cfg,
        const std::vector<MoeLayerParams>& moe_layers,
        const EpClusterPlan&               plan,
        const EpTransportOptions&          transport_opts,
        const uint8_t*                     e8p_table = nullptr,
        const CodecOps*                    codec_ops = nullptr,
        std::string*                       err       = nullptr
    );

    bool init(
        const NemoChonkModelWeights& weights,
        const EpClusterPlan&         plan,
        const EpTransportOptions&    transport_opts,
        const CodecOps*              codec_ops = nullptr,
        std::string*                 err       = nullptr
    );

    bool forward_layer(
        uint32_t        moe_slot,
        const float*    x_sc,        // [M, dim]
        const float*    x_shared,    // [M, dim]
        float*          u_ffn,       // [M, dim]
        uint32_t        M,
        const uint8_t*  active_mask = nullptr,
        EpLayerMetrics* out_metrics = nullptr,
        std::string*    err         = nullptr
    );

    // Executes all `cfg.n_moe_layers` (`28` in production) sequentially with
    // unit-RMS residual chaining so all 28 layers can be verified end-to-end.
    bool forward_all_moe_layers(
        const float*                 x_sc_init,            // [M, dim]
        const float*                 x_shared_init,        // [M, dim]
        float*                       u_ffn_out,            // [M, dim]
        uint32_t                     M,
        const uint8_t*               active_mask           = nullptr,
        std::vector<EpLayerMetrics>* out_per_layer_metrics = nullptr,
        std::string*                 err                   = nullptr
    );

    void reset_telemetry() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    const ModelConfig& config() const noexcept { return cfg_; }
    const EpClusterPlan& plan() const noexcept { return plan_; }
    const EpTransportOptions& transport_options() const noexcept { return transport_.options(); }
    const EpExecutorTelemetry& telemetry() const noexcept { return telemetry_; }
    const LatentEpTransport& transport() const noexcept { return transport_; }

private:
    struct SharedExpertRankShard {
        uint32_t        col_begin  = 0u;
        uint32_t        col_count  = 0u;
        QuantizedMatrix w1_shard;   // [col_count, dim]
        QuantizedMatrix w2_shard;   // [dim, col_count]
        uint64_t        shard_bytes = 0ull;
    };

    struct LayerShards {
        std::vector<SharedExpertRankShard> shared_by_rank; // [world_size]
    };

    bool build_shared_expert_shards(std::string* err);

    ModelConfig                        cfg_{};
    const std::vector<MoeLayerParams>* moe_layers_ = nullptr;
    EpClusterPlan                      plan_{};
    LatentEpTransport                  transport_{};
    std::array<uint8_t, 2048>          e8p_storage_{};
    const uint8_t*                     e8p_table_  = nullptr;
    CodecOps                           codec_ops_{};
    bool                               has_codec_ops_ = false;
    bool                               initialized_   = false;

    std::vector<LayerShards>           layer_shards_;

    // Reusable buffers for up to `max_rows`
    std::vector<float>                 router_logits_;
    std::vector<int32_t>               topk_ids_;
    std::vector<float>                 topk_weights_;
    std::vector<float>                 z_in_;
    std::vector<float>                 z_routed_;
    std::vector<float>                 z_norm_;
    std::vector<float>                 u_routed_;
    std::vector<float>                 u_shared_;
    std::vector<uint8_t>               packed_bitmap_;
    std::vector<uint8_t>               row_rank_masks_;
    std::vector<std::vector<float>>    rank_sh_hidden_;
    std::vector<std::vector<float>>    rank_exp_hidden_;
    std::vector<std::vector<float>>    rank_exp_out_;

    EpExecutorTelemetry                telemetry_{};
};

} // namespace strata::nemochonk
