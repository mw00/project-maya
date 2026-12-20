#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_tier1_accel.hpp
//
// Tier 1 Kernel & Long-Context Accelerators for `NemoChonk-Nano-95B-A7B`:
//   1. `BucketedShortcutMoE`: CSR Token-Expert Histogram Bucketer & Fused
//      Tile-Batched `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2` Bridge
//      (all 6 codecs + concurrent SharedExpert + JoinWord CPU miss split)
//   2. `TwoStageDsaIndexer`: Hierarchical Per-64-Token Bounding-Envelope
//      Two-Stage Lightning Indexer (provably 0 false negatives, exact Top-K
//      and tie-break parity vs full brute-force scan)
//   3. `BlackwellMxfp4BlockScaleGemm`: Blackwell (`sm_100/120/121`) Native
//      Block-Scaled `MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)` Prefill Kernel,
//      Hopper (`sm_90a`) TMA Ping-Pong Staging, and Automatic `0.0`-ULP
//      `2 * E2M1` INT8 Isomorphism Fallback (`M < 16` or pre-Blackwell)
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"
#include "strata/nemochonk/nemochonk_kernels.hpp"

#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Fused `ShortcutMoE` Token-Expert Histogram Bucketer & Q8_1 Bridge
// -----------------------------------------------------------------------------
struct BucketItem {
    uint32_t row_idx     = 0u;
    uint32_t route_slot  = 0u;
    float    gate_weight = 0.0f;
};

struct ExpertBucketTable {
    uint32_t                num_rows                = 0u;
    uint32_t                n_experts               = 0u;
    uint32_t                top_k                   = 0u;
    uint32_t                total_token_expert_hits = 0u;
    uint32_t                active_experts          = 0u;
    std::vector<uint32_t>   expert_counts;  // [n_experts]
    std::vector<uint32_t>   expert_offsets; // [n_experts + 1] CSR offsets
    std::vector<BucketItem> bucket_items;   // [total_token_expert_hits]
};

struct BucketedMoeOptions {
    uint32_t tile_m                     = 32u;   // M = 8 / 16 / 32 tile batching per slab load
    uint32_t tile_h                     = 256u;  // Working tile width along H_e (no full [M*top_k, H_e] VRAM alloc)
    bool     use_q8_1_bridge            = true;  // true: W1 -> ReLU^2 -> FWHT -> Q8_1 -> W2; false: FP32 W2
    bool     use_zero_block_skip        = true;  // Skip all-zero 128-wide post-ReLU^2 subtiles
    bool     compute_shared_concurrently = true; // Overlap SharedExpert on aux_stream when provided
};

struct BucketedMoeTelemetry {
    uint32_t active_rows             = 0u;
    uint32_t total_token_expert_hits = 0u;
    uint32_t unique_experts_hit      = 0u;
    uint32_t unique_expert_loads     = 0u;
    uint32_t gpu_expert_loads        = 0u;
    uint32_t cpu_miss_expert_loads   = 0u;
    uint32_t zero_tiles_skipped      = 0u;
    uint32_t total_tiles_processed   = 0u;
};

struct BucketedMoeWorkspace {
    std::vector<float>         logits;       // [M, n_experts]
    std::vector<int32_t>       topk_ids;     // [M, top_k]
    std::vector<float>         topk_weights; // [M, top_k]
    std::vector<float>         z_in;         // [M, latent_dim]
    std::vector<float>         pair_out;     // [M * top_k, latent_dim] (no [M * top_k, H_e] alloc!)
    std::vector<float>         z_routed;     // [M, latent_dim]
    std::vector<float>         z_norm;       // [M, latent_dim]
    std::vector<float>         u_routed;     // [M, dim]
    std::vector<float>         sh_hidden;    // [M, shared_hidden_dim]
    std::vector<float>         u_shared;     // [M, dim]
    std::vector<float>         host_partial; // [M, latent_dim]

    // Compact per-tile working buffers (`[tile_m, tile_h]` bounded in L1/shared memory)
    std::vector<float>         tile_hidden;  // [tile_m, tile_h]
    std::vector<float>         tile_y;       // [tile_m, latent_dim]
    std::vector<BlockQ8_1_G32> tile_q8_g32;  // [tile_m, tile_h / 32]
    std::vector<BlockQ8_1_G64> tile_q8_g64;  // [tile_m, tile_h / 64]
    std::vector<float>         w_row_scratch;// [max(latent_dim, tile_h)]
    std::vector<uint8_t>       tile_nz_mask; // [tile_m * max_subtiles]

    ExpertBucketTable          buckets;

    void ensure(uint32_t max_rows, const ModelConfig& cfg, const BucketedMoeOptions& opts = BucketedMoeOptions{});
};

class BucketedShortcutMoE {
public:
    static void build_expert_buckets(
        const int32_t*     topk_ids,
        const float*       topk_weights,
        uint32_t           M,
        uint32_t           top_k_stride,
        uint32_t           active_top_k,
        uint32_t           n_experts,
        const uint8_t*     active_mask,
        ExpertBucketTable& out_table
    ) noexcept;

    // Full ShortcutMoE pass with internal sigmoid top-k routing, CSR bucketing,
    // tile-batched `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2`, concurrent
    // SharedExpert, CPU JoinWord miss split, and RMSNorm_no_weight combine.
    static BucketedMoeTelemetry forward(
        gpu::Stream&              compute_stream,
        gpu::Stream*              aux_stream,
        const ModelConfig&        cfg,
        const MoeLayerParams&     params,
        uint32_t                  moe_slot,
        const float*              x_sc,
        const float*              x_shared,
        float*                    u_ffn,
        BucketedMoeWorkspace&     ws,
        uint32_t                  M,
        const BucketedMoeOptions& opts          = BucketedMoeOptions{},
        JoinWord*                 join_word     = nullptr,
        uint64_t*                 epoch_counter = nullptr,
        const uint8_t*            active_mask   = nullptr,
        const uint8_t*            e8p_table     = nullptr,
        const CodecOps*           codec_ops     = nullptr,
        const TierDispatchHook*   tier_hook     = nullptr
    );

    // Pre-routed variant (uses caller-supplied `topk_ids [M, top_k]` and `topk_weights [M, top_k]`).
    static BucketedMoeTelemetry forward_prerouted(
        gpu::Stream&              compute_stream,
        gpu::Stream*              aux_stream,
        const ModelConfig&        cfg,
        const MoeLayerParams&     params,
        uint32_t                  moe_slot,
        const float*              x_sc,
        const float*              x_shared,
        const int32_t*            topk_ids,
        const float*              topk_weights,
        float*                    u_ffn,
        BucketedMoeWorkspace&     ws,
        uint32_t                  M,
        const BucketedMoeOptions& opts          = BucketedMoeOptions{},
        JoinWord*                 join_word     = nullptr,
        uint64_t*                 epoch_counter = nullptr,
        const uint8_t*            active_mask   = nullptr,
        const uint8_t*            e8p_table     = nullptr,
        const CodecOps*           codec_ops     = nullptr,
        const TierDispatchHook*   tier_hook     = nullptr
    );

    // Unbucketed per-(row, k) reference executing the identical arithmetic without bucketing.
    static BucketedMoeTelemetry forward_unbucketed_reference(
        const ModelConfig&        cfg,
        const MoeLayerParams&     params,
        uint32_t                  moe_slot,
        const float*              x_sc,
        const float*              x_shared,
        const int32_t*            topk_ids,
        const float*              topk_weights,
        float*                    u_ffn,
        uint32_t                  M,
        const BucketedMoeOptions& opts        = BucketedMoeOptions{},
        const uint8_t*            active_mask = nullptr,
        const uint8_t*            e8p_table   = nullptr,
        const CodecOps*           codec_ops   = nullptr,
        const TierDispatchHook*   tier_hook   = nullptr
    );
};

// -----------------------------------------------------------------------------
// 2. Two-Stage Hierarchical `DSA` Lightning Indexer (`TwoStageDsaIndexer`)
// -----------------------------------------------------------------------------
struct TwoStageDsaConfig {
    uint32_t idx_heads         = 4u;
    uint32_t idx_dim           = 128u;
    uint32_t page_tokens       = 64u;
    uint32_t seed_margin_pages = 2u;
    bool     quantize_ik_fp8   = false;
};

struct DsaScorePos {
    float    score = 0.0f;
    uint32_t pos   = 0u;
};

struct TwoStageDsaTelemetry {
    uint32_t kv_len       = 0u;
    uint32_t topk         = 0u;
    uint32_t pages_total  = 0u;
    uint32_t pages_scored = 0u;
    uint32_t pages_pruned = 0u;
    double   pruned_pct   = 0.0;
};

struct TwoStageDsaResult {
    std::vector<DsaScorePos> ranked;             // Sorted (score desc, pos asc)
    std::vector<int32_t>     indices_by_rank;    // Ranked token indices
    std::vector<int32_t>     indices_sorted_asc; // Ascending token indices
    TwoStageDsaTelemetry     telemetry;
};

class TwoStageDsaIndexer {
public:
    TwoStageDsaIndexer() = default;
    explicit TwoStageDsaIndexer(const TwoStageDsaConfig& cfg);

    void init(const TwoStageDsaConfig& cfg);
    void reset() noexcept;
    void reserve_tokens(uint32_t max_tokens);

    void append_token(const float* ik_f32);
    void append_tokens(const float* ik_batch_f32, uint32_t count);
    void truncate(uint32_t new_len);
    void sync_from_dsa_kv_cache(const DsaKvCache& cache);

    uint32_t                 len() const noexcept { return len_; }
    uint32_t                 num_pages() const noexcept;
    const TwoStageDsaConfig& config() const noexcept { return cfg_; }
    const float*             page_ik_min_data() const noexcept { return page_ik_min_.data(); }
    const float*             page_ik_max_data() const noexcept { return page_ik_max_.data(); }
    const float*             ik_data() const noexcept { return ik_storage_.data(); }

    // Provably 0-false-negative page upper bound UB(t, p).
    float page_upper_bound(
        uint32_t     page_idx,
        const float* iq_f32,
        const float* w_idx = nullptr,
        float*       out_abs_err_bound = nullptr
    ) const noexcept;

    float exact_token_score(
        uint32_t     pos,
        const float* iq_f32,
        const float* w_idx = nullptr
    ) const noexcept;

    // Two-stage hierarchical pruning + Stage 2 exact token scoring.
    TwoStageDsaResult select_topk_two_stage(
        gpu::Stream& stream,
        const float* iq_f32,
        uint32_t     topk,
        const float* w_idx       = nullptr,
        uint32_t     visible_len = UINT32_MAX
    ) const;

    // Full-scan brute-force reference with identical tie-breaking (score desc, pos asc).
    TwoStageDsaResult select_topk_bruteforce(
        const float* iq_f32,
        uint32_t     topk,
        const float* w_idx       = nullptr,
        uint32_t     visible_len = UINT32_MAX
    ) const;

private:
    TwoStageDsaConfig  cfg_{};
    uint32_t           len_ = 0u;
    std::vector<float> ik_storage_;   // [len_, idx_dim]
    std::vector<float> page_ik_min_;  // [num_pages, idx_dim]
    std::vector<float> page_ik_max_;  // [num_pages, idx_dim]
};

// -----------------------------------------------------------------------------
// 3. Blackwell (`sm_100/120/121`) Native Block-Scaled `MXFP4` GEMM
//    + Hopper (`sm_90a`) TMA Ping-Pong + `2 * E2M1` INT8 Isomorphism Fallback
// -----------------------------------------------------------------------------
enum class GemmExecPath : uint8_t {
    BlackwellMxfp4BlockScale = 0, // M >= 16 on Blackwell/DGX Spark/SimGpu: MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)
    HopperTmaPingPongInt8    = 1, // Hopper sm_90a TMA async-bulk ping-pong + 2*E2M1 INT8 isomorphism
    Int8Isomorphism2xE2m1    = 2, // M < 16 or pre-Blackwell: 0.0-ULP 2*E2M1 INT8 isomorphism + Q8_1
};

struct BlackwellGemmOptions {
    TargetArchFamily target_arch              = TargetArchFamily::CudaBlackwellSm100_120;
    uint32_t         m_blackwell_threshold    = 16u;
    bool             enable_hopper_tma_pingpong = true;
};

struct BlackwellGemmTelemetry {
    GemmExecPath path              = GemmExecPath::BlackwellMxfp4BlockScale;
    uint32_t     M                 = 0u;
    uint32_t     N                 = 0u;
    uint32_t     K                 = 0u;
    uint32_t     k_blocks_32       = 0u;
    bool         used_tma_pingpong = false;
};

class BlackwellMxfp4BlockScaleGemm {
public:
    static bool arch_supports_mxf4_block_scale(TargetArchFamily arch) noexcept;
    static bool arch_supports_tma_pingpong(TargetArchFamily arch) noexcept;

    // Quantize activations `A [M, K]` into OCP MXFP8 (`E4M3 [M, K]` + `UE8M0 [M, K / 32]`).
    static void quantize_activations_mxfp8_ue8m0(
        const float* A_f32,
        uint32_t     M,
        uint32_t     K,
        uint8_t*     out_e4m3,
        uint8_t*     out_ue8m0
    ) noexcept;

    // Computes `C [M, N] = A [M, K] @ W_mxfp4 [N, K]^T` from planar `CODEC_MXFP4` weights.
    static BlackwellGemmTelemetry gemm(
        gpu::Stream&                stream,
        const uint8_t*              w_mxfp4_planar,
        const float*                A_f32,
        float*                      C_f32,
        uint32_t                    M,
        uint32_t                    N,
        uint32_t                    K,
        const BlackwellGemmOptions& opts = BlackwellGemmOptions{}
    );

    // Exact FP32 dequantized reference GEMM for verification.
    static void reference_fp32_dequant_gemm(
        const uint8_t* w_mxfp4_planar,
        const float*   A_f32,
        float*         C_f32,
        uint32_t       M,
        uint32_t       N,
        uint32_t       K
    ) noexcept;
};

} // namespace strata::nemochonk
