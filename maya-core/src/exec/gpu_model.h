// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include "include/maya/core_blocks.h"
#include "include/maya/side_table.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_draft.h"
#include "src/backend/backend_abi.h"
#include "src/draft/draft_policy_h41k.h"
#include "src/draft/dspark_chain.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/ds4_exl3_fitq_latch.h"
#include "src/exec/exl3_ik2_loader.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/probe_plan.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/mem/box_index.h"
#include "src/mem/prefix_block_pool.h"
#include "src/vision/vision_live.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::exec {
class ExpertWorkerPool;
class MultiGpuAllReduce;
}

namespace maya::e2e {

struct gpu_model_stats {
    uint64_t gpu_launches = 0;
    uint64_t weight_tensors_uploaded = 0;
    uint64_t weight_bytes_gpu = 0;
    uint64_t device_bytes_allocated = 0;
    uint64_t live_device_bytes = 0;
    uint64_t peak_device_bytes = 0;
    uint64_t live_device_allocs = 0;
    uint64_t side_table_ram_bytes = 0;
    uint64_t side_table_h2d_bytes = 0;
    uint64_t side_table_reads = 0;
    bool     side_table_direct_io = false;
    uint64_t kv_step_ops = 0;
    uint64_t kv_vram_bytes = 0;
    uint64_t kv_spill_bytes = 0;
    uint64_t kv_cold_bytes = 0;
    uint64_t kv_warm_hits = 0;
    uint64_t kv_warm_misses = 0;
    bool     kv_cold_direct_io = false;
    uint64_t box_index_blocks = 0;
    uint64_t box_index_queries = 0;
    uint64_t box_index_blocks_selected = 0;
    uint64_t kv_cold_prefetch_ops = 0;
    uint64_t kv_cold_prefetch_bytes = 0;
    uint64_t mla_fp4_cold_pages_spilled = 0;
    uint64_t mla_fp4_cold_pages_reloaded = 0;
    bool     indexer_quant = false;
    bool     prefix_sharing = false;
    uint64_t prefix_pool_blocks = 0;
    uint64_t prefix_pool_bytes = 0;
    uint64_t prefix_pool_hits = 0;
    uint64_t prefix_pool_misses = 0;
    uint64_t prefix_tokens_reused = 0;
    uint64_t prefix_kv_bytes_saved = 0;
    uint64_t prefix_private_suffix_bytes = 0;
    uint64_t prefix_checkpoints = 0;
    uint64_t prefix_checkpoint_hits = 0;
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t graph_capture_failures = 0;
    uint64_t ablate_gpu_launches = 0;
    uint64_t batch_decode_calls = 0;
    uint64_t batch_decode_tokens = 0;
    uint64_t batch_graph_captures = 0;
    uint64_t batch_graph_replays = 0;
    uint64_t batch_graph_invalidations = 0;
    uint64_t batch_mtp_verifies = 0;
    uint64_t dspark_steps = 0;
    uint64_t dspark_proposed = 0;
    uint64_t dspark_accepted = 0;
    uint64_t dspark_emitted = 0;
    uint64_t dspark_weight_bytes_gpu = 0;
    uint64_t dspark_graph_captures = 0;
    uint64_t dspark_graph_replays = 0;
    uint64_t dspark_verify_graph_captures = 0;
    uint64_t dspark_verify_graph_replays = 0;
    uint32_t dspark_xs2_gpu_layers = 0;
    uint64_t dspark_xs2_gpu_rounds = 0;
    uint64_t dspark_chain_blocks2 = 0;
    uint64_t tied_embed_bytes_saved = 0;
    uint64_t chunk_embed_dedup_saved = 0;
    bool     tok_embd_host_mapped = false;
    uint64_t tok_embd_mapped_bytes = 0;
    bool     dspark_auto_yielded = false;
    uint64_t dfly2_shared_head_bytes_saved = 0;
    uint64_t dfly2_snap_captures = 0;
    uint64_t dfly2_snap_invalidations = 0;
    bool     dfly2_head_tp_guarded = false;
    uint32_t mtp_draft_vocab = 0;
    uint64_t expert_vram_slots = 0;
    uint64_t expert_ram_slots = 0;
    uint64_t expert_disk_slots = 0;
    uint64_t expert_vram_bytes = 0;
    uint64_t expert_ram_bytes = 0;
    uint64_t expert_lookups = 0;
    uint64_t expert_vram_hits = 0;
    uint64_t expert_ram_hits = 0;
    uint64_t expert_promotions = 0;
    uint64_t expert_demotions = 0;
    uint64_t expert_swap_fences = 0;
    uint64_t expert_residency_gen = 0;
    uint64_t expert_cpu_ram_evals = 0;
    uint64_t vram_reserve_effective = 0;
    uint64_t vram_external_vision_bytes = 0;
    uint64_t vram_external_drafter_bytes = 0;
    uint64_t vram_usable_budget = 0;
    uint64_t late_alloc_guard_denials = 0;
    uint64_t late_alloc_spills_to_ram = 0;
    uint64_t late_alloc_bytes_reclaimed = 0;
    uint64_t mapped_embed_bytes_saved = 0;
    uint64_t nc_scores_vram_bytes = 0;
    uint64_t nc_shared_scratch_bytes = 0;
    uint64_t glm53_tp_expert_scratch_bytes = 0;
    uint64_t glm53_tp_eg_scratch_bytes = 0;
    uint64_t glm53_tp_eu_scratch_bytes = 0;
    uint64_t ledger_allocated_bytes = 0;
    uint64_t ledger_peak_allocated_bytes = 0;
    bool     ledger_oversubscribed = false;
    uint64_t ping_pong_chunks = 0;
    uint64_t ping_pong_halves = 0;
    uint64_t ping_pong_events = 0;
    uint64_t yoco_kv_stages = 0;
    uint64_t yoco_kv_bytes = 0;
    uint32_t ds4_rhelper_tp_degree = 0;
    uint64_t vision_encode_calls = 0;
    uint64_t vision_encode_skips = 0;
    uint64_t vision_vram_borrows = 0;
    uint64_t vision_peak_vram_bytes = 0;
    uint64_t vision_idle_vram_bytes = 0;
    uint64_t vision_expert_borrows = 0;
    uint64_t vision_expert_borrowed_bytes = 0;
    uint64_t vision_expert_reclaimed_count = 0;
    uint64_t vision_expert_restored_count = 0;
    std::string kv_format = "f32";
    // Live multi-GPU TP=2/3/4/8 telemetry (H21).
    uint32_t tp_degree = 1;
    uint32_t tp_rank = 0;
    std::string tp_transport = "none";
    bool tp_head_sharded = false;
    bool tp_head_dfly2_guard = false;
    bool tp_shared_experts_replicated = false;
    uint64_t tp_all_reduce_calls = 0;
    uint64_t tp_wire_bytes = 0;
    uint64_t tp_graph_captures = 0;
    uint64_t tp_graph_replays = 0;
    uint64_t tp_graph_invalidations = 0;
    uint64_t tp_host_kv_saved_bytes = 0;
    // Live DS4 EXL3 mixed dense batch & H42c3 2x TP4 / NUMA / DS4_TP_BORROW telemetry.
    uint64_t ds4_exl3_mixed_batches = 0;
    uint64_t ds4_exl3_gemm_launches = 0;
    uint64_t ds4_exl3_weight_bytes_gpu = 0;
    uint64_t ds4_exl3_exp_vram_slots = 0;
    uint64_t ds4_exl3_exp_lookups = 0;
    uint64_t ds4_exl3_exp_vram_hits = 0;
    uint64_t ds4_exl3_exp_cpu_evals = 0;
    uint64_t ds4_exl3_numa_cold_bytes = 0;
    uint64_t ds4_tp_borrow_lends = 0;
    uint64_t ds4_tp_borrow_reclaims = 0;
    uint64_t ds4_tp_borrow_lent_bytes = 0;
    uint64_t ds4_tp_borrow_peak_bytes = 0;
    int      ds4_cpu_numa_nodes = 0;
    int      ds4_cpu_pinned_workers = 0;
    // Inkling-2 Mini EXL3 & #1537 shortlist telemetry (H41m1).
    uint64_t exl3_weight_bytes_gpu = 0;
    uint64_t exl3_dense_tensors = 0;
    uint64_t exl3_moe_tensors = 0;
    uint64_t exl3_gpu_dispatches = 0;
    uint64_t exl3_cpu_fallbacks = 0;
    uint64_t exl3_shortlist_lookups = 0;
    uint64_t exl3_shortlist_hits = 0;
    uint64_t exl3_shortlist_misses = 0;
    uint64_t exl3_shortlist_admissions = 0;
    uint64_t exl3_shortlist_evictions = 0;
    uint64_t exl3_shortlist_full_scans = 0;
    uint64_t exl3_shortlist_experts_touched = 0;
    uint64_t exl3_shortlist_experts_skipped = 0;
    uint64_t exl3_shortlist_h2d_bytes = 0;
    // Finding 39: Explicit unresolved (retained or unknown) release accounting.
    uint64_t unresolved_release_allocs = 0;
    uint64_t unresolved_release_bytes = 0;
};

struct dspark_step_result {
    uint32_t proposed = 0;
    uint32_t accepted = 0;
    uint32_t emitted_count = 0;
    uint32_t emitted[32] = {};
};

struct dfly2_snap_info {
    bool     active = false;
    bool     shares_q6k_head = false;
    bool     shares_target_head = false;
    bool     head_tp_guarded = false;
    bool     graph_captured = false;
    int64_t  snap_p0 = -1;
    uint32_t snap_T = 0;
    uint32_t snap_cap = 0;
    uint64_t snap_captures = 0;
    uint64_t snap_invalidations = 0;
    uint64_t shared_head_bytes_saved = 0;
    uint32_t max_draft_tokens = 0;
};

// Shared T=1 routing handoff from TP rank 0 to peer ranks 1..W-1 in prepare_ds4_exl3_moe_layer
// (eliminates per-rank D2H + stream sync on ranks 1..W-1 while keeping strict stream ordering).
struct Ds4TpSharedRouteT1 {
    std::atomic<int> state{0};  // 0 = pending, 1 = ready, -1 = failed
    uint32_t         k_exp = 0u;
    int32_t          sel[16]{};
    float            wts[16]{};
};

// In-pool atomic consensus state for fused single-barrier T=1 EXL3 FFN
// (prepare + parallel late-bank wait + atomic consensus + execute inside one TpWorkerPool::run).
struct Ds4TpConsensusT1 {
    std::atomic<uint32_t> can_gpu_mask{0xffffffffu};  // bit k set iff every rank can execute sel[k] on GPU
    std::atomic<uint32_t> arrived{0u};
    std::atomic<int32_t>  aborted{0};                 // set to 1 on any rank exception to wake siblings

    // Atomically ANDs this rank's bitmask into can_gpu_mask, arrives at the barrier, and
    // spin-waits until all n_ranks arrive (throwing immediately if any sibling sets aborted
    // or if timeout_ms elapses).
    uint32_t exchange(uint32_t my_mask, uint32_t n_ranks, uint64_t timeout_ms = 30000ull);
};

// Unified GPU executor for Maya-Core plug-in model modules (W1-W7: qwen38,
// ling, hy4, ik2, mm3, ds4, glm53, including real Inkling-2-Mini NVFP4 GGUFs).
//
// Executes full multi-layer prefill and autoregressive decode on a GPU device
// through maya_backend_ops_v1 / q4_dev_ops (using the wired structural *_ext
// kernels, quantized GEMV/GEMM, norm, elem, router, and async O_DIRECT H2D
// side-table staging). Never silently falls back to CPU for layer compute.
class gpu_model {
public:
    // Opens and owns a backend context from a maya_backend_ops_v1 table.
    // Throws std::runtime_error if any required GPU structural ext hook is null.
    gpu_model(const maya::loader::Module &module, maya_arch *instance,
              const maya::loader::gguf_source &source, const maya::loader::role_binder &binder,
              uint32_t n_layer, const maya::loader::geometry_values &geom,
              const maya_backend_ops_v1 *backend_ops, int device_index = 0, bool repeatable = true);

    // Borrows an already-open q4_dev_ops handle (must outlive gpu_model).
    gpu_model(const maya::loader::Module &module, maya_arch *instance,
              const maya::loader::gguf_source &source, const maya::loader::role_binder &binder,
              uint32_t n_layer, const maya::loader::geometry_values &geom,
              q4_dev_ops &dev_ops, int device_index = 0, bool repeatable = true);

    ~gpu_model();

    gpu_model(const gpu_model &) = delete;
    gpu_model &operator=(const gpu_model &) = delete;

    void reset();
    // Optional layer cap for partial-depth parity verification on large checkpoints (0 = all layers).
    void set_max_layers(uint32_t max_layers);

    // Attach an optional bounded direct-I/O side-table reader (non-owning).
    // Rows are streamed via pinned async H2D DMA (q4g_ple_stager) so
    // side_table_ram_bytes stays 0 when the reader cache budget is 0.
    void attach_side_table(maya::side::Reader *reader);

    // Append count tokens at the current position and run the full model
    // forward on GPU. Returns n_vocab FP32 logits for the last token.
    // allow_prefix_seal=false prevents temporary/read-only requests (keep=0) from
    // sealing completed blocks into the shared prefix pool.
    std::vector<float> forward(const uint32_t *tokens, uint32_t count, bool allow_prefix_attach = true,
                               bool allow_prefix_seal = true);

    // Single-token autoregressive decode returning only the greedy argmax token ID
    // (computes argmax on device and copies 4 bytes D2H, avoiding full logits transfer).
    uint32_t forward_argmax(uint32_t token);

    // Enable or disable HIP/CUDA graph capture for T=1 decode (enabled by default
    // when repeatable=false and backend supports graphs; explicit opt-out supported).
    void set_graph_capture(bool enable);
    bool graph_capture_enabled() const;

    // Configure KV cache storage format (MAYA_KV_F16 default on non-repeatable path, MAYA_KV_F32 on repeatable).
    // When explicit_choice is false, ds4 preserves its automatic small-VRAM mla_fp4 promotion eligibility.
    void set_kv_format(maya_kv_format fmt, bool explicit_choice = true);
    maya_kv_format kv_format() const;

    // Optional VRAM residency cap for GpuStore KV caches (0 = unlimited VRAM; >0 spills to host_mapped).
    void set_kv_resident(uint32_t max_vram_rows);
    uint32_t kv_resident() const;

    // Optional NVMe L4 Direct-I/O cold KV spill directory + Warm Pinned-RAM LRU cache budget.
    // Strictly refuses rotational spinning HDDs. Empty dir (default) disables L4 spill.
    void set_kv_cold_spill_dir(const std::string &dir, size_t warm_cache_bytes = 0u);
    const std::string &kv_cold_spill_dir() const;
    size_t kv_cold_warm_cache_bytes() const;

    // Live BoxIndex + ColdKvStore async pinned-DMA paging for dense attention (128K..1M decode).
    void set_box_index_config(const maya::kv::BoxQueryParams &params, uint32_t block_size = 16u,
                              uint32_t cold_trigger_tokens = 0u);
    bool box_index_enabled() const;

    // Rewind sequence position to new_pos <= position(), truncating BoxIndex & ColdKvStore blocks.
    void rewind(uint32_t new_pos);

    // Opt-in symmetric int8 + FP16-scale quantized indexer keys for ds4 / glm53 (~4x smaller than FP32).
    void set_indexer_quant(bool enable);
    bool indexer_quant() const;
    void set_engram_ram(bool enable);
    bool engram_ram() const;

    // Cross-slot immutable prefix block sharing + Q4RF checkpoints (Unified Cache Phase 3).
    void set_prefix_sharing(bool enable, uint32_t block_tokens = maya::kv::kDefaultPrefixBlockTokens);
    bool prefix_sharing() const;
    uint32_t prefix_block_tokens() const;
    void set_prefix_pool_config(const maya::kv::PrefixBlockPoolConfig &cfg);
    uint32_t attach_shared_prefix(const uint32_t *tokens, uint32_t count);
    uint32_t shared_prefix_tokens() const;
    maya::kv::PrefixPoolStats prefix_pool_stats() const;

    // Optional VRAM reserve headroom passed to ExpertPool::finalize (default 512 MiB).
    void set_vram_reserve(uint64_t bytes);

    // Optional planned --max-context and --prefill-chunk hints for upfront ledger headroom sizing.
    void set_planned_max_context(uint32_t max_ctx);
    uint32_t planned_max_context() const;
    void set_planned_prefill_chunk(uint32_t chunk);
    uint32_t planned_prefill_chunk() const;

    // Optional explicit RAM cap in bytes for offloaded experts (--ram-gb; 0 = SSD/disk tier).
    void set_ram_budget_cap(uint64_t bytes);

    // Optional shared host RAM budget across pipeline stages and late demotions.
    void set_shared_ram_budget(std::shared_ptr<maya::exec::SharedRamBudget> budget);

    // Dynamic trunk routed expert count derived from model metadata (actual MoE layers * n_expert).
    uint64_t trunk_expert_count() const;

    // Live trunk-only ExpertPool residency stats (reports draft RAM/VRAM/disk bytes separately).
    maya::exec::ExpertPoolStats trunk_expert_stats() const;

    // Truthful TP sharded expert placement telemetry (disjoint shards separate from replicas).
    using tp_expert_layer_range = maya::policy::TpExpertLayerRange;
    using tp_expert_placement   = maya::policy::TpExpertPlacement;
    tp_expert_placement tp_expert_stats() const;

    // Truthful NC KV cache layout telemetry (actual configured formats and row strides).
    struct nc_kv_layout_info {
        maya_kv_format trunk_fmt       = MAYA_KV_F32;
        maya_kv_format mtp_fmt         = MAYA_KV_F32;
        bool           mtp_active      = false;
        size_t         k_row_bytes     = 0;
        size_t         v_row_bytes     = 0;
        size_t         ki_row_bytes    = 0;
        size_t         mtp_k_row_bytes = 0;
        size_t         mtp_v_row_bytes = 0;
        size_t         mtp_ki_row_bytes = 0;
    };
    nc_kv_layout_info nc_kv_layout() const;

    // Shared pinned host-mapped tok_embd export/import for multi-stage pipeline MTP gathers.
    void *mapped_tok_embd_host_ptr() const;
    size_t mapped_tok_embd_bytes() const;
    void set_shared_host_tok_embd(void *host_ptr, size_t nbytes);
    // Test seam for verifying mapped tok_embd RAII rollback on late metadata-copy / cache-insert faults.
    enum class tok_embd_map_fault : uint8_t {
        none            = 0,
        after_copy      = 1,
        on_cache_insert = 2,
    };
    void set_tok_embd_map_fault_once(tok_embd_map_fault fault);

    // #2119 External VRAM reserve accounting (mmproj vision lender peak, DFly2.1/DSpark external drafters,
    // and MAYA_NC_RESERVE_COVERS_EXTERNAL).
    void set_external_vram_consumers(uint64_t vision_mmproj_bytes, uint64_t external_drafter_bytes);
    void set_reserve_covers_external(bool covers);
    maya::exec::VramBudgetBreakdown vram_budget_breakdown() const;
    void set_device_memory_budget(uint64_t usable_bytes);
    void clear_device_memory_budget();
    void install_fit_plan(const maya::exec::FitPlanResult &plan);
    maya::exec::DeviceMemoryLedger device_memory_ledger() const;
    q4_dev_ops &ledger_dev_ops();

    // Live CpuRamExpertLane configuration (default enabled on discrete devices when RAM experts exist).
    void set_cpu_ram_lane(bool enable, int n_threads = 0);
    bool cpu_ram_lane_enabled() const;

    // Hysteresis configuration for ExpertPool hot/cold promotion & demotion.
    void set_expert_hysteresis(uint64_t cooldown_steps, uint64_t cool_interval = 0);
    uint64_t expert_residency_generation() const;

    // #2162 Low-reserve late VRAM allocation guard (checks live headroom, spills cold experts to RAM).
    maya::exec::LateAllocDecision check_late_vram_alloc(uint64_t request_bytes,
                                                        maya::exec::LateAllocKind kind,
                                                        bool essential = false);

    // Configure contiguous pipeline stage layer range [begin_layer, end_layer) for multi-GPU layer split.
    // Must be called before the first forward/prepare_stage_step.
    void set_layer_range(uint32_t begin_layer, uint32_t end_layer, bool is_first_stage, bool is_last_stage);
    // Asymmetric Lead+Helper stage role configuration: allows Lead (stage 0) to hold BOTH
    // embeddings and the LM head (holds_lm_head=true) while Helpers hold offloaded tail layers.
    void set_stage_roles(uint32_t begin_layer, uint32_t end_layer, bool is_first_stage, bool is_last_stage,
                         bool holds_lm_head);
    bool stage_holds_head() const;
    bool supports_lm_head_on_lead() const;
    bool supports_layer_split() const;
    uint32_t effective_n_layers() const;

    // Configure optional YOCO / cross-layer KV sharing map for hy4 (layer_kv_src[il] = producer layer or -1).
    void set_hy4_yoco_kv_map(const std::vector<int32_t> &layer_kv_src);
    const std::vector<int32_t> &hy4_yoco_kv_map() const;

    // Configure DS4 MAYA_DS4_RHELPER_TP homogeneous helper TP subgroup (devices in shared q4_dev_ops).
    void set_ds4_helper_tp_group(std::vector<int> helper_tp_devs, int tp_root_dev = -1);
    void set_hy4_expert_helper_device(int helper_dev);
    bool hy4_expert_helper_active() const;
    int  hy4_expert_helper_device() const;
    bool hy4_has_ram_experts() const;
    uint64_t hy4_ram_expert_count() const;
    uint64_t hy4_vram_expert_count() const;
    uint64_t hy4_lend_cold_experts_to_peer(int peer_dev, uint64_t peer_reserve_bytes, uint32_t plan_max_t = 512u);
    bool is_unusable() const;
    struct hy4_helper_group_tables {
        const uint8_t *const *lead_d_ptrs[3]   = {nullptr, nullptr, nullptr};
        const uint8_t        *lead_contig[3]   = {nullptr, nullptr, nullptr};
        uint64_t              lead_stride[3]   = {0ull, 0ull, 0ull};
        const uint8_t *const *helper_d_ptrs[3] = {nullptr, nullptr, nullptr};
        std::vector<const uint8_t *> expected_lead_ptrs[3];
        std::vector<const uint8_t *> expected_helper_ptrs[3];
        uint32_t              n_expert         = 0u;
        uint32_t              cold_count       = 0u;
    };
    uint32_t hy4_expert_helper_group_count() const;
    bool hy4_expert_helper_group_tables_info(uint32_t group, hy4_helper_group_tables &out) const;
    void set_expert_pool_test_mutation_fault_once(maya::exec::ExpertPool::MutationFaultPoint pt);
    static bool hy4_helper_incremental_fit_bytes(uint64_t slabs_and_tables_b, uint32_t cur_cap_t,
                                                 uint32_t target_t, uint32_t nlat, uint32_t k_c, uint32_t ffe,
                                                 size_t fast_res_floats, size_t prev_fast_res_floats,
                                                 uint64_t safety_margin_b, uint64_t &out_req_bytes) noexcept;
    static bool hy4_helper_fits_live_vram(uint64_t mem_total, uint64_t mem_free, uint64_t slabs_and_tables_b,
                                          uint32_t cur_cap_t, uint32_t target_t, uint32_t nlat, uint32_t k_c,
                                          uint32_t ffe, size_t fast_res_floats, size_t prev_fast_res_floats,
                                          uint64_t safety_margin_b, bool check_free_even_if_no_slabs = true,
                                          uint64_t *out_req_bytes = nullptr) noexcept;
    uint32_t ds4_helper_tp_degree() const;

    // H41m2: DS4 EXL3 2.9 bpw mixed dense batch attachment & live dispatch.
    void attach_ds4_exl3_spec(const maya::exec::Ds4Exl3Spec &spec);
    bool has_ds4_exl3_spec() const;
    maya::exec::Ds4MixedBatchStats run_ds4_exl3_mixed_batch(const maya::exec::Ds4Exl3MixedBatch &batch,
                                                            const float *d_x, uint32_t T);

    // H41m2: FirstFaultLatch structured layer/chunk diagnostics & optional chunked prefill size.
    void set_prefill_chunk_size(uint32_t chunk_tokens);
    uint32_t prefill_chunk_size() const;
    maya::exec::FaultRecord last_fault() const;
    bool has_fault() const;
    uint64_t total_faults() const;
    void clear_fault_latch();

    // Compute per-layer weight bytes, embed/head bytes, and atomic pairing flags for multi-GPU planning.
    void layer_split_geometry(std::vector<uint64_t> &layer_bytes, uint64_t &embed_bytes, uint64_t &head_bytes,
                              std::vector<uint8_t> &atomic_with_prev) const;

    // Live multi-GPU TP=2/3/4/8 configuration, geometry, head_tp (with DFly2.1 guard), and TP graph coordination.
    struct tp_rank_config {
        uint32_t tp_degree = 1;                  // 1..8 (TP=2/3/4/8)
        uint32_t tp_rank = 0;                    // 0 .. tp_degree - 1
        std::vector<int> tp_devices;             // device IDs in this TP clique
        bool homogeneous = true;
        bool replicate_shared_experts = true;    // shared experts, norms, routers replicated across TP ranks
        bool head_tp = false;
        bool dflash2_bias = false;                    // homogeneous LM head sharding (guarded by DFly2.1)
        bool head_tp_dfly2_guard = false;        // true when DFly2.1 forced head_tp=false
        uint32_t vocab_begin = 0;                // [vocab_begin, vocab_end) when head_tp == true
        uint32_t vocab_end = 0;
        std::string transport = "none";          // p2p-bf16-direct | p2p-bf16-copy | host-bf16 | host-fp64
        std::string split_summary;               // canonical formatted split_summary_
    };

    struct tp_model_geometry {
        std::string module_id;
        std::string architecture;
        uint32_t n_layer = 0;
        uint32_t n_embd = 0;
        uint32_t n_head = 0;
        uint32_t n_kv_head = 0;
        uint32_t n_expert = 0;
        uint32_t n_expert_used = 0;
        uint32_t n_vocab = 0;
        uint64_t expert_bytes_per_layer = 0;
        uint64_t dense_bytes_total = 0;
        bool has_shared_experts = false;
    };

    void configure_tp(const tp_rank_config &cfg);
    const tp_rank_config &tp_config() const;
    bool is_tp_enabled() const;
    bool supports_tp() const;
    tp_model_geometry tp_geometry() const;

    bool has_dfly2_drafter() const;
    bool dfly2_has_own_lm_head() const;
    void set_dfly2_active(bool active, bool own_lm_head = false);

    const std::string &split_summary() const;
    void set_split_summary(const std::string &summary);

    void invalidate_tp_graphs();
    void quarantine_active_slot() noexcept;
    void preflight_tp_rank_step(uint32_t expected_pos, uint32_t count, bool record_window, const char *who) const;
    void sync_tp_comm_identity(uint64_t comm_uid);
    void invalidate_cached_graphs() noexcept;
    void sync_tp_coord_generation(uint64_t coord_gen) noexcept;
    bool has_dfly2_trunk_graphs() const;
    void seed_dfly2_trunk_graph_for_test(int slot, int graph_id, uint64_t key);
    bool is_expert_pool_quarantined() const;
    uint64_t tp_graph_generation() const;
    void bump_tp_graph_generation();
    void record_tp_stats(uint64_t all_reduce_calls, uint64_t wire_bytes,
                         uint64_t graph_captures, uint64_t graph_replays,
                         uint64_t graph_invalidations);

    // Live sharded LM head projection on this rank: projects rows [vocab_begin, vocab_end)
    // when head_tp is enabled, or full [0, V) when replicated / guarded by DFly2.1.
    std::vector<float> compute_tp_head_logits(const float *d_hidden_normed, uint32_t count = 1);
    void compute_tp_head_argmax(const float *d_hidden_normed, float &local_max_val, uint32_t &local_best_id);

    // Multi-GPU pipeline & Lead+Helper stage execution helpers (used by module_backend / run_multistage_step).
    void prepare_stage_step(const uint32_t *tokens, uint32_t count, bool bind_tp_finish = false,
                            bool need_all_logits = false);
    void run_stage_t1(uint32_t token, bool want_argmax, bool want_logits, uint32_t *argmax_out,
                      std::vector<float> *logits_out);
    void run_stage_prefill(const uint32_t *tokens, uint32_t count, std::vector<float> *logits_out);
    // Half-chunk ping-pong prefill slice execution (zero internal host sync unless emitting final logits).
    void run_stage_prefill_slice(const uint32_t *tokens, uint32_t count, uint32_t eg_row_offset,
                                 uint32_t eg_total_rows, uint32_t xfer_slot, bool emit_head_logits,
                                 std::vector<float> *logits_out);
    // Execute output norm + LM head (+ optional argmax) on the stage that holds the LM head
    // (used when lm_head_on_lead=true after the final Helper copies last hidden row back to Lead).
    void run_stage_head(uint32_t count, bool want_argmax, bool want_logits, uint32_t *argmax_out,
                        std::vector<float> *logits_out);
    // Double-buffered cross-stage transfer slots for half-chunk ping-pong overlap.
    void *stage_xfer_ptr(uint32_t slot, uint32_t count);
    void copy_stage_xfer_to_stream(uint32_t slot, uint32_t count);
    void *ds4_pre_xfer_ptr(uint32_t slot, uint32_t count);
    void *ds4_cand_xfer_ptr(uint32_t slot, uint32_t count);
    void *ds4_topk_xfer_ptr(uint32_t slot, uint32_t count);
    void copy_ds4_xfer_to_live(uint32_t slot, uint32_t count, bool copy_cand, bool copy_topk);
    // Live Split-Chunk Remote YOCO KV Staging (24ff33f79 invariant): stages [pos_start .. pos_start + count)
    // from producer stage's GpuStore(s) into this consumer stage's GpuStore(s) BEFORE cross-decoder execution.
    uint64_t stage_remote_yoco_kv_from(const gpu_model &producer, int src_dev, uint32_t pos_start,
                                       uint32_t count, uint64_t *slices_staged_out = nullptr);
    void record_ping_pong_telemetry(uint64_t chunks, uint64_t halves, uint64_t events);
    // Batched multi-token verification (logits or argmax for ALL count rows in one pass; optional window rollback).
    void forward_all(const uint32_t *tokens, uint32_t count, bool verify_window,
                     std::vector<float> *logits_out, std::vector<int32_t> *argmax_out);
    void run_stage_prefill_all(const uint32_t *tokens, uint32_t count, bool verify_window,
                               std::vector<float> *logits_out, std::vector<int32_t> *argmax_out);
    struct window_identity {
        bool                  active      = false;
        uint32_t              slot        = 0;
        uint32_t              pos0        = 0;
        uint32_t              len         = 0;
        uint32_t              position    = 0;
        uint64_t              win_gen     = 0;
        uint64_t              tokens_hash = 0;
        std::vector<uint32_t> tokens;
    };
    window_identity active_window_identity() const;
    bool can_window_keep(uint32_t keep_pos, std::string *err_out = nullptr) const;
    void window_keep(uint32_t keep_pos);
    // Two-phase atomic window_keep primitives used by coordinate_multistage_window_keep():
    // apply retains recovery state/snapshots until commit; rollback restores pre-apply state cleanly.
    void window_keep_apply(uint32_t keep_pos);
    void window_keep_commit() noexcept;
    bool window_keep_rollback() noexcept;
    bool is_window_quarantined() const;
    void mark_window_quarantined() noexcept;
    friend void coordinate_multistage_window_keep(const std::vector<gpu_model *> &stages, uint32_t keep_pos);
    // Test seam: inject a one-shot late-stage window_keep apply (and optional rollback) failure.
    void set_window_keep_fault_once(const std::string &msg, bool fail_rollback = false);
    int32_t verify_window_max() const;
    void set_verify_window_mode(bool on);
    bool verify_window_mode() const noexcept;
    void restore_verify_window_mode_noexcept(bool on) noexcept;
    void require_usable(const char *op) const;

    // Built-in / external GPU MTP & DFly2.1 speculative drafting (NemoChonk, Hy4, GLM-5.3, DS4/IK2).
    void set_mtp_enabled(bool enable);
    void attach_mtp(const std::string &mtp_gguf_path);
    void attach_dfly2(const std::string &dfly2_gguf_path);
    bool has_mtp() const;
    bool has_dfly2() const;
    dfly2_snap_info dfly2_snap() const;
    void invalidate_dfly2_snap();
    std::vector<float> read_dfly2_snap_row(uint32_t row_idx) const;
    void set_head_tp(bool enable);
    bool head_tp_enabled() const;
    void set_mtp_draft_vocab(uint32_t short_vocab, const std::vector<int32_t> *remap = nullptr);
    uint32_t mtp_draft_vocab() const;
    int32_t draft_mtp(uint32_t last_token, int32_t n_max, float p_min,
                      std::vector<int32_t> &tokens_out, std::vector<float> &p_out);
    void *stage_stream_ptr() const;
    size_t stage_stream_row_bytes() const;

    // DS4 cross-stage peer-sync helpers (lagged mHC pre vector, candidate blocks, top-k, and shared compressed KV).
    struct ds4_kv_sync_slice {
        uint32_t src_idx     = 0;
        void    *ckv_row_ptr = nullptr;
        size_t   ckv_bytes   = 0;
        void    *ik_row_ptr  = nullptr;
        size_t   ik_bytes    = 0;
    };
    bool is_ds4_real() const;
    bool is_glm53_real() const;
    bool has_offloaded_experts() const;
    void *ds4_pre_ptr() const;
    size_t ds4_pre_row_bytes() const;
    void *ds4_cand_ptr() const;
    size_t ds4_cand_row_bytes() const;
    int32_t ds4_cand_src_layer() const;
    void *ds4_topk_ptr() const;
    size_t ds4_topk_row_bytes() const;
    bool ds4_needs_incoming_topk() const;
    std::vector<ds4_kv_sync_slice> ds4_kv_slices_for_step(uint32_t pos0, uint32_t count, bool produced_here) const;

    // Optional expert profile path for ExpertPool hot-order initialization & persistence.
    // is_auto == true marks an auto-discovered sidecar so unusable files warn & fall back.
    void set_expert_profile(const std::string &path, bool is_auto = false);
    void save_expert_profile(const std::string &path) const;
    // Reset ExpertPool to deterministic cold placement (for fair A/B --bench --compare runs).
    void reset_expert_pool_cold();

    // Inkling-2 Mini EXL3 & #1537 active-expert shortlist control (H41m1).
    void set_ik2_exl3_shortlist(const maya::exl3_ik2::Exl3ShortlistConfig &cfg);
    maya::exl3_ik2::Exl3ShortlistConfig ik2_exl3_shortlist_config() const;
    maya::exl3_ik2::Exl3ShortlistStats ik2_exl3_shortlist_stats() const;
    bool ik2_exl3_active() const;
    void set_ik2_exl3_cpu_fallback(bool force_cpu);

    // Attach an Inkling-2 / DS4 DSpark speculative drafter (GGUF arch="dflash" or DSpark XS2 .json/.bin).
    // Honors DS4_DSPARK_VRAM auto-yield when free VRAM headroom is tight.
    void set_dspark_vram_policy(const std::string &policy);
    void attach_dspark(const std::string &dspark_path);
    bool has_dspark() const;
    bool has_dspark_xs2() const;
    int32_t draft_dspark(uint32_t last_token, int32_t n_max,
                         std::vector<int32_t> &tokens_out, std::vector<float> &p_out);
    bool dspark_auto_yielded() const;
    const std::string &dspark_yield_reason() const;
    uint32_t dspark_block_size() const;

    // Run one speculative decoding step (anchor + up to block_size - 1 drafts):
    // proposes drafts on GPU, verifies all K tokens in one batched target pass,
    // accepts the longest greedy-exact prefix + bonus token, rolls back shortconv/KV,
    // and populates DSpark context KV cache + f_rnn for the committed tokens.
    dspark_step_result forward_dspark_step(uint32_t anchor_token, uint32_t max_drafts = 0);
    // Budgeted greedy decoding. A plain step reports zero proposals and emits one token.
    dspark_step_result forward_dspark_auto(uint32_t anchor_token, uint32_t remaining);
    // On-device rollback of the immediately preceding forward_dspark_step() when EOS or
    // max_new truncates emission mid-block (1 <= keep_emitted < prev_emitted).
    void rollback_dspark_last_step(uint32_t prev_emitted, uint32_t keep_emitted);

    // Multi-slot sequence state management (--parallel N).
    void select_slot(uint32_t slot);
    void free_slot(uint32_t slot);
    void copy_slot(uint32_t src_slot, uint32_t dst_slot);
    uint32_t active_slot() const;
    uint32_t active_slot_count() const;

    // Live batched B=1..8 multi-slot decode + batched CUDA/HIP Graph capture + multi-conv MTP verify (#2238/#2240).
    maya::exec::BatchDecodeResult decode_batch(const std::vector<maya::exec::BatchDecodeItem> &items);
    maya::exec::BatchMtpVerifyResult verify_batch_mtp(const std::vector<maya::exec::BatchMtpVerifyItem> &items,
                                                      bool auto_rewind = true);
    void set_batch_graph_capture(bool enable);
    bool batch_graph_capture_enabled() const;
    uint64_t batch_graph_generation() const;
    maya::exec::StepGraphStats batch_graph_stats() const;

    // #2199: DS4 parallel lookup gate (MAYA_DS4_PAR_LOOKUP).
    void set_par_lookup_gate(const q4::par_lookup_gate_config &cfg);
    bool par_lookup_allowed(uint32_t parallel_n, uint32_t active_slots);
    q4::par_lookup_gate_stats par_lookup_stats() const;

    // #2241: NemoChonk JSON prompt lookup (MAYA_NC_LOOKUP_JSON).
    void load_nc_lookup_json(const std::string &json_or_path, int32_t min_match = 2);
    size_t nc_lookup_json_entries() const;
    int32_t match_nc_lookup_json(const int32_t *hist, size_t n_hist, int32_t n_max,
                                 std::vector<int32_t> &out_tokens, std::vector<float> *out_cum = nullptr) const;

    // Clean-room refusal ablation / residual steering (--ablate FILE, GEN ablate=0|1, MAYA_ABLATE_CAPTURE).
    void set_steer(const q4::steer_table &table);
    void set_ablate_active(bool active);
    bool ablate_active() const;
    bool active_slot_step_graph_enabled() const;
    uint64_t steer_generation() const;
    maya::exec::StepGraphFailureInfo first_graph_failure() const;

    // Q4RS (full sequence state) and Q4RF (fixed/uncuttable restore point) serialization.
    void save_state(std::vector<uint8_t> &out) const;
    void load_state(const uint8_t *data, size_t n);
    void save_fixed_state(std::vector<uint8_t> &out) const;
    void restore_fixed_state(const uint8_t *data, size_t n);
    // Internal cancel-rollback helper: restores pre-step fixed state and exports clean Q4RS
    // immediately before full reset()+load_state() recovery (never clears slot poison on its own).
    void rollback_cancel_to_fixed_state(const uint8_t *fixed_data, size_t fixed_n,
                                        std::vector<uint8_t> &clean_full_out);
    uint64_t state_per_seq_bytes() const;
    uint64_t kv_per_input_bytes() const;

    // Vision runtime, live GPU mmproj encoder & VRAM lending (VLEND / VRECLAIM) across all
    // vision-capable modules (qwen4moe, ik2, nemochonk, glm53 Flash, ds4, hy_v4_flash).
    bool supports_vision() const;
    uint64_t init_vision_lender(uint64_t max_lend_bytes = 0, uint32_t patch = 14, uint32_t merge = 2);
    uint64_t vision_lend_cap() const;
    uint64_t vision_lend(uint64_t requested_bytes);
    uint64_t vision_reclaim(uint64_t requested_bytes);
    uint64_t vision_lent_bytes() const;
    uint64_t vision_generation() const;
    void attach_mmproj(std::shared_ptr<const q4::mmproj> proj);
    bool has_mmproj() const;
    q4::vision_output encode_image(const q4::rgb_image &picture, int32_t p0 = 0,
                                   const std::atomic<bool> *cancel = nullptr);
    bool vision_last_encode_used_gpu() const;
    std::vector<float> forward_embd(const float *embd, uint32_t count);
    // Stage-0 multi-stage pipeline prefill directly from vision embeddings (H41b).
    void prepare_stage_step_embd(uint32_t count);
    void run_stage_prefill_embd(const float *embd, uint32_t count, std::vector<float> *logits_out);
    // Per-request cancel atomic checked inside GPU block/layer loops (H41b).
    void set_cancel_flag(const std::atomic<bool> *cancel);
    // #2215 multimodal forward with reused-KV vision prefix skip (integrated with Phase 3 PrefixBlockPool):
    // images whose [start, start + length) lies strictly inside the reused KV prefix with matching
    // content hash skip mmproj encoding and VisionLender VRAM borrowing completely.
    std::vector<float> forward_multimodal(const uint32_t *tokens, uint32_t count,
                                          const std::vector<maya::vision::MultimodalImageInput> &images);

    uint32_t n_vocab() const;
    uint32_t position() const;
    uint64_t steps() const;
    bool slot_poisoned() const noexcept;
    gpu_model_stats stats() const;
    q4_dev_info device_info() const;

    // Last token's post-layer hidden row captured at layer (empty if not run).
    std::vector<float> last_tap(uint32_t layer) const;

    // DFlash2 multi-layer hidden-state tap capture & target head/embedding helpers (glm53).
    struct dflash_gpu_ctx {
        q4_dev_ops *ops = nullptr;
        int         dev = 0;
        q4_launch   launch{};
    };
    bool configure_dflash_taps(const std::vector<int32_t> &target_layers);
    bool dflash_taps_active() const;
    bool dflash_read_taps(int64_t first_pos, int64_t end_pos, std::vector<float> &out) const;
    bool dflash_read_taps_for_slot(uint32_t slot, int64_t first_pos, int64_t end_pos, std::vector<float> &out);
    // #1702: Per-slot KDA backup/restore isolation for concurrent --parallel N > 1 DFlash2 verification.
    void snapshot_kda_slot(uint32_t slot);
    bool restore_kda_slot(uint32_t slot);
    // #1816 / #2014: Live DSpark chaining & DraftPolicy configuration hooks.
    void set_dspark_chain_config(const maya::draft::DSparkChainConfig &cfg);
    maya::draft::DSparkChainConfig dspark_chain_config() const;
    maya::draft::DraftPolicy &dspark_draft_policy();
    void decode_tok_embd_row(uint32_t token_id, float *dst) const;
    void project_lm_head_rows(const float *hidden_rows, uint32_t count, float *logits_out);
    dflash_gpu_ctx get_dflash_gpu_ctx();
    void project_lm_head_rows_dev(const float *d_hidden_rows, uint32_t count, float *logits_out,
                                  int32_t *argmax_out = nullptr);
    bool project_lm_head_rows_top_dev(const float *d_hidden_rows, uint32_t count, uint32_t k,
                                      std::vector<int32_t> &ids_out, std::vector<float> &vals_out);

    // Intra-layer TP=2..8 execution hooks for hy4 + cross-stage DFly2.1 trunk KV tap streaming (H40b).
    struct hy4_eg_slice_info {
        void *d_rows   = nullptr;
        size_t rows_b  = 0;
        void *d_valid  = nullptr;
        size_t valid_b = 0;
        void *d_scales = nullptr;
        size_t scales_b = 0;
        const void *h_rows   = nullptr;
        const void *h_valid  = nullptr;
        const void *h_scales = nullptr;
    };
    bool hy4_tp_can_shard(uint32_t tp_degree) const;
    uint32_t hy4_n_trunk() const;
    uint32_t hy4_max_context() const;
    void hy4_tp_decode_tokens_host(const uint32_t *tokens, uint32_t count, float *out_f32) const;
    uint64_t hy4_tp_host_emb_decodes() const;
    void hy4_tp_begin_step(const uint32_t *tokens, uint32_t count, const float *predecoded_emb = nullptr,
                           uint32_t logical_count = 0u, bool need_all_logits = false);
    hy4_eg_slice_info hy4_tp_engram_bufs(uint32_t count, bool ensure_scales = false);
    float *hy4_tp_layer_attn(uint32_t il, uint32_t count, uint32_t pos0);
    std::pair<float *, uint64_t> hy4_tp_layer_ffn(uint32_t il, uint32_t count, bool skip_attn_post_norm = false);
    void hy4_tp_layer_post_ffn(uint32_t il, uint32_t count);
    bool hy4_tp_graphs_enabled() const;
    void hy4_tp_stage_pos(uint32_t pos0);
    bool hy4_tp_graph_ready(uint32_t count, bool verify_window, uint32_t pos0, uint64_t comm_gen = 0u,
                            uint64_t coord_gen = 0u) const;
    bool hy4_tp_capture_trunk_graph(uint32_t count, bool verify_window, uint32_t pos0, size_t rank,
                                    maya::exec::MultiGpuAllReduce &comm, uint64_t coord_gen = 0u);
    void hy4_tp_replay_trunk_graph(uint32_t count, bool verify_window, uint32_t pos0);
    void hy4_tp_emit_trunk_device_sync(uint32_t count, uint32_t pos0, size_t rank,
                                       maya::exec::MultiGpuAllReduce &comm, bool use_d_pos);
    void hy4_tp_invalidate_trunk_graphs() noexcept;
    uint64_t hy4_tp_graph_captures() const;
    uint64_t hy4_tp_graph_replays() const;
    void hy4_tp_finish_step(uint32_t count, bool emit_head, bool all_logits, bool want_argmax, bool want_logits,
                            uint32_t *argmax_out, std::vector<float> *logits_out,
                            std::vector<int32_t> *argmax_all_out,
                            bool record_window = false, const uint32_t *tokens = nullptr);
    bool hy4_tp_has_sharded_head() const;
    void hy4_tp_launch_sharded_head(uint32_t count, bool all_logits);
    void hy4_tp_sync_sharded_head(uint32_t rows, float *vals_out, int32_t *ids_out);
    const void *hy4_tp_head_h_ptr() const;
    void hy4_dfly2_record_external_snap_from(const gpu_model &producer, int src_dev, uint32_t pos0, uint32_t rows);
    void run_stage_head_all(uint32_t count, bool want_argmax, bool want_logits,
                            std::vector<int32_t> *argmax_out, std::vector<float> *logits_out);
    bool hy4_dfly2_active() const;
    uint64_t hy4_stream_dfly2_taps_from(const gpu_model &producer, int src_dev, uint32_t pos_start, uint32_t count);
    uint64_t hy4_dfly2_shadow_rows() const;
    uint32_t hy4_dfly2_shadow_committed_len(int32_t target_layer) const;

    // Intra-layer TP=2..8 execution hooks for nemochonk (H42e).
    bool nc_tp_can_shard(uint32_t tp_degree) const;
    uint32_t nc_n_layers() const;
    bool nc_layer_is_paired_moe(uint32_t il) const;
    bool nc_layer_has_paired_moe(uint32_t il) const;
    char nc_layer_kind(uint32_t il) const;
    bool nc_tp_can_capture_segments() const;
    maya::exec::StepGraphKey nc_tp_graph_key(uint32_t pos0, bool all_logits, bool want_argmax,
                                             uint64_t comm_gen = 0u, uint64_t coord_gen = 0u) const;
    void nc_tp_begin_step(const uint32_t *tokens, uint32_t count, bool use_graph_seg, uint32_t seg_id,
                          const maya::exec::StepGraphKey &seg_key);
    std::pair<float *, uint64_t> nc_tp_layer_mixer(uint32_t il, uint32_t count, uint32_t pos0, bool record_window,
                                                   bool use_graph_seg, uint32_t seg_id,
                                                   const maya::exec::StepGraphKey &seg_key);
    void nc_tp_layer_post_mixer(uint32_t il, uint32_t count, bool use_graph_seg, uint32_t seg_id,
                                const maya::exec::StepGraphKey &seg_key);
    std::pair<float *, uint64_t> nc_tp_layer_moe(uint32_t il, uint32_t count, bool use_sc_pre,
                                                 bool use_graph_seg, uint32_t seg_id,
                                                 const maya::exec::StepGraphKey &seg_key);
    void nc_tp_layer_post_moe(uint32_t il, uint32_t count, bool use_graph_seg, uint32_t seg_id,
                              const maya::exec::StepGraphKey &seg_key);
    std::pair<float *, uint64_t> nc_tp_post_mixer_and_moe(uint32_t il, uint32_t count, bool use_graph_seg,
                                                          uint32_t seg_id, const maya::exec::StepGraphKey &seg_key);
    std::pair<float *, uint64_t> nc_tp_post_and_next_start(uint32_t prev_il, bool prev_was_moe, uint32_t next_il,
                                                           uint32_t count, uint32_t pos0, bool record_window,
                                                           bool use_graph_seg, uint32_t seg_id,
                                                           const maya::exec::StepGraphKey &seg_key);
    void nc_tp_finish_step(uint32_t prev_il, bool prev_was_moe, uint32_t count, bool all_logits, bool want_argmax,
                           bool want_logits, bool record_window, const uint32_t *tokens, bool use_graph_seg,
                           uint32_t seg_id, const maya::exec::StepGraphKey &seg_key, float *local_max_val_out,
                           uint32_t *local_best_id_out, std::vector<float> *local_logits_out,
                           std::vector<float> *local_all_vals_out, std::vector<int32_t> *local_all_ids_out);
    void nc_tp_prepare_whole_step(uint32_t count);
    bool nc_tp_has_whole_graph(const maya::exec::StepGraphKey &key) const;
    bool nc_tp_capture_whole_graph(uint32_t token, uint32_t pos0, bool want_argmax, bool want_logits,
                                   const maya::exec::StepGraphKey &key,
                                   const std::vector<uint32_t> &active_layers,
                                   maya::exec::MultiGpuAllReduce &comm, uint32_t *ar_count_out);
    uint32_t nc_tp_whole_graph_ar_count() const noexcept;
    uint64_t nc_tp_whole_graph_ar_floats() const noexcept;
    void nc_tp_launch_whole_graph(uint32_t token, bool want_argmax, bool want_logits);
    void nc_tp_read_whole_graph_result(uint32_t token, bool want_argmax, bool want_logits,
                                       float *local_max_val_out, uint32_t *local_best_id_out,
                                       std::vector<float> *local_logits_out);

    // H42e2: GLM-5.3-Flash intra-layer TP=2..8 hooks + whole-step TP CUDA Graph.
    bool glm53_tp_can_shard(uint32_t tp_degree) const;
    uint32_t glm53_n_trunk() const;
    bool glm53_tp_can_capture_graph() const;
    maya::exec::StepGraphKey glm53_tp_graph_key(uint64_t comm_gen = 0u) const;
    maya::exec::StepGraphKey glm53_tp_graph_key(bool want_argmax, bool want_logits,
                                                uint64_t coord_gen = 0u, uint64_t comm_gen = 0u) const;
    void glm53_tp_prepare_step(const uint32_t *tokens, uint32_t count, bool record_window = false,
                               bool all_logits = false);
    void glm53_tp_begin_step(const uint32_t *tokens, uint32_t count);
    std::pair<float *, uint64_t> glm53_tp_layer_attn(uint32_t il, uint32_t count, uint32_t pos0,
                                                     bool record_window, bool &has_hc_a);
    std::pair<float *, uint64_t> glm53_tp_layer_post_attn_and_ffn(uint32_t il, uint32_t count,
                                                                  bool has_hc_a, bool &has_hc_f);
    void glm53_tp_layer_post_ffn(uint32_t il, uint32_t count, bool has_hc_f);
    void glm53_tp_emit_head(uint32_t count, bool all_logits, bool with_argmax);
    void glm53_tp_finish_step(const uint32_t *tokens, uint32_t count, uint32_t pos0, bool all_logits,
                              bool want_argmax, bool want_logits, bool record_window,
                              uint32_t *argmax_out, std::vector<float> *logits_out,
                              std::vector<int32_t> *argmax_all_out);
    bool glm53_tp_has_whole_graph(uint32_t seg_id, const maya::exec::StepGraphKey &key) const;
    bool glm53_tp_capture_whole_graph(const uint32_t *tokens, uint32_t count, uint32_t pos0,
                                      bool all_logits, bool record_window, bool with_argmax,
                                      uint32_t seg_id, const maya::exec::StepGraphKey &key,
                                      maya::exec::MultiGpuAllReduce &comm, uint32_t *ar_count_out);
    void glm53_tp_launch_whole_graph(const uint32_t *tokens, uint32_t count, uint32_t pos0, uint32_t seg_id);

    // H42c3: DS4 intra-layer TP=2..8 hooks, hot-expert VRAM cache cap, and reversible DS4_TP_BORROW lending.
    bool is_repeatable() const noexcept;
    maya::exec::ExpertWorkerPool *ds4_numa_worker_pool() noexcept;
    bool ds4_tp_can_shard(uint32_t tp_degree) const;
    bool ds4_has_exl3_experts() const;
    bool ds4_exl3_active() const;
    bool ds4_exl3_tp_sliced() const;
    bool ds4_tp_late_part_allowed() const;
    uint32_t ds4_expert_top_k() const;
    void set_ds4_tp_comm_preallocated(bool preallocated);
    uint32_t ds4_exl3_effective_prefill_chunk() const;
    uint32_t ds4_exl3_max_exec_chunk() const;
    void set_test_fail_ds4_tp_head_after(int32_t ok_calls);
    void set_test_fail_ds4_tp_borrow_after(int32_t ok_calls);
    void set_test_fail_ds4_tp_reclaim_after(int32_t ok_calls);
    void set_test_ds4_cpu_async_delay_ms(uint32_t delay_ms);
    bool ds4_cpu_async_idle() const;
    uint64_t ds4_cpu_async_completed_jobs() const;
    void set_ds4_exl3_vram_slots_cap(uint32_t max_slots);
    uint32_t ds4_exl3_active_vram_slots() const;
    uint32_t ds4_exl3_borrowed_slots() const;
    uint32_t ds4_exl3_stream_slot_count() const;
    std::vector<uint64_t> ds4_exl3_resident_keys() const;
    std::vector<uint64_t> ds4_exl3_static_resident_keys() const;
    std::vector<uint64_t> ds4_exl3_recent_resident_keys() const;
    std::vector<uint64_t> ds4_exl3_layer_recent_lru_keys(uint32_t il) const;
    uint32_t ds4_exl3_layer_vram_slots(uint32_t il) const;
    uint32_t ds4_exl3_layer_static_slots(uint32_t il) const;
    uint32_t ds4_exl3_layer_recent_slots(uint32_t il) const;
    size_t   ds4_exl3_layer_slot_bytes(uint32_t il) const;
    uint64_t ds4_exl3_exp_promotions() const;
    uint32_t ds4_exl3_async_promo_in_flight() const;
    void sync_ds4_exl3_vram_slots_cap(uint32_t aligned_slots);
    void sync_ds4_exl3_tp_group_caps(uint32_t aligned_res_slots, uint32_t aligned_stream_slots);
    void prepopulate_ds4_exl3_expert_cache();
    void prepopulate_ds4_exl3_cold_store();
    uint64_t ds4_exl3_cold_store_experts() const;
    uint64_t ds4_exl3_cold_store_bytes() const;
    bool     ds4_exl3_cold_store_has_expert(uint32_t il, uint32_t eid) const;
    uint32_t ds4_tp_borrow_plan_slots(uint64_t requested_bytes) const;
    uint64_t ds4_tp_borrow_slots_for_prompt(uint32_t slots);
    uint64_t ds4_tp_borrow_for_prompt(uint64_t requested_bytes);
    uint64_t ds4_tp_reclaim_for_decode();
    uint64_t ds4_tp_borrowed_bytes() const;
    uint64_t ds4_tp_borrow_limit_bytes() const;
    uint64_t ds4_tp_borrow_available_bytes() const;
    void ds4_tp_save_pre_window(const uint32_t *tokens, uint32_t count);
    bool ds4_tp_can_restore_pre_window(uint32_t keep_pos) const;
    void ds4_tp_restore_pre_window_only(uint32_t keep_pos, std::vector<uint32_t> *replay_tokens_out);
    void ds4_tp_begin_step(const uint32_t *tokens, uint32_t count);
    float *ds4_tp_layer_attn(uint32_t il, uint32_t count, uint32_t pos0);
    bool ds4_tp_layer_is_exl3_sliced(uint32_t il) const;
    void ds4_tp_layer_ffn_prepare(uint32_t il, uint32_t count, bool run_cpu_cold,
                                  std::vector<uint8_t> &can_gpu_out,
                                  Ds4TpSharedRouteT1 *shared_route = nullptr);
    float *ds4_tp_layer_ffn_execute(uint32_t il, uint32_t count, const std::vector<uint8_t> &group_can_gpu,
                                    bool defer_cpu_wait = false, uint32_t late_cpu_bank = 0u);
    const float *ds4_tp_finish_late_cpu(size_t te_n, uint32_t bank);
    void ds4_tp_abort_late_cpu() noexcept;
    void ds4_tp_add_late_cpu_part(const float *h_cpu_out, uint32_t count, uint32_t bank);
    void ds4_tp_wait_late_cpu_bank(uint32_t bank, bool throw_on_err = true);
    float *ds4_tp_layer_ffn(uint32_t il, uint32_t count, bool run_cpu_cold);
    void ds4_tp_layer_post_ffn(uint32_t il, uint32_t count);
    void ds4_tp_run_single_stage(uint32_t count, uint32_t pos0);
    void ds4_tp_finish_step(uint32_t count, bool emit_head, bool all_logits, bool want_argmax, bool want_logits,
                            uint32_t *argmax_out, std::vector<float> *logits_out,
                            std::vector<int32_t> *argmax_all_out,
                            bool record_window = false, const uint32_t *tokens = nullptr);
    void ds4_tp_dispatch_async_promos() noexcept;

    // Cold weight upload & H41j1 lifecycle hooks (parallel per-GPU upload, 1-copy TP host KV, lease-safe GGUF unmap).
    bool weights_preloaded() const;
    void preload_weights(uint32_t plan_max_t = 0u);
    void prepare_for_gguf_unmap();
    bool try_release_gguf_mmap(uint64_t threshold_bytes = maya::exec::kDefaultGgufUnmapThresholdBytes);
    void attach_shared_tp_host_kv(uint32_t layer, std::shared_ptr<maya::kv::SharedTpHostKvSlab> slab);
    uint64_t shared_tp_host_kv_saved_bytes() const;

    // Global counter of currently live device allocations across all gpu_model
    // instances (verified == 0 after destruction for leak-free teardown).
    static uint64_t global_live_allocs();

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

// Returns true when backend_ops exposes all 8 GPU structural extension hooks
// required by gpu_model without CPU fallback.
bool gpu_backend_has_all_ext_ops(const maya_backend_ops_v1 *backend_ops);

// Live multi-stage Lead+Helper execution options & telemetry (half-chunk ping-pong
// prompt overlap, lm_head_on_lead return path, and 24ff33f79 remote YOCO KV staging).
struct multi_stage_exec_options {
    uint32_t ping_pong_min_tokens = 64u;   // T >= 64 splits into (T/2, T - T/2) overlapped halves
    bool     lm_head_on_lead      = false; // true when stage 0 (Lead) holds LM head
    int      ds4_cand_stage       = -1;    // stage index owning ds4 candidate source layer
    bool     sync_yoco_kv         = true;  // stage remote YOCO/DS4 KV slices before consumer execution
    uint32_t pipeline_chunk       = 0u;    // >0: chunk size for 2-stage overlapped multi-chunk prefill
};

struct multi_stage_exec_stats {
    bool     used_ping_pong        = false;
    uint32_t half_a_tokens         = 0;
    uint32_t half_b_tokens         = 0;
    uint64_t events_recorded       = 0;
    uint64_t yoco_kv_slices_staged = 0;
    uint64_t yoco_kv_bytes_staged  = 0;
};

// Atomic multi-stage window_keep coordinator: verifies matching window identity, tokens, and
// shape across all stages before any mutation, retains recovery snapshots through the final stage,
// and rolls back all stages (or quarantines the group if rollback fails) on any late-stage failure.
void coordinate_multistage_window_keep(const std::vector<gpu_model *> &stages, uint32_t keep_pos);

// Live multi-GPU Lead+Helper step executor (wired directly into module_backend.cpp).
// For T >= ping_pong_min_tokens across >=2 stages, overlaps Lead processing half B with
// Helper processing half A using double-buffered transfer slots and non-blocking events,
// staging remote YOCO/DS4 KV slices for each half before consumer layers execute.
void run_multistage_step(q4_dev_ops &ops,
                         const std::vector<gpu_model *> &stages,
                         const std::vector<int> &stage_devs,
                         const uint32_t *tokens, uint32_t count,
                         bool want_argmax, bool want_logits,
                         uint32_t *argmax_out, std::vector<float> *logits_out,
                         const multi_stage_exec_options &opt = {},
                         multi_stage_exec_stats *exec_stats = nullptr);

// Live intra-layer TP=2..8 step executor for hy4 (optional separate fast Lead head_helper GPU
// plus cross-stage DFly2.1 trunk KV tap streaming into the head/drafter GPU's shadow ring).
void run_hy4_tp_step(q4_dev_ops &ops,
                     const std::vector<gpu_model *> &tp_ranks,
                     const std::vector<int> &tp_devs,
                     maya::exec::MultiGpuAllReduce &comm,
                     gpu_model *head_helper,
                     int head_helper_dev,
                     const uint32_t *tokens, uint32_t count,
                     bool all_logits, bool want_argmax, bool want_logits,
                     uint32_t *argmax_out, std::vector<float> *logits_out,
                     std::vector<int32_t> *argmax_all_out = nullptr,
                     bool record_window = false,
                     uint64_t coord_gen = 0u);

// Live multi-group intra-layer TP step executor for ds4 (H42c3: supports Lead GPU 0 + 2x TP4 on 9 GPUs,
// 1x TP4 on 4 homogeneous GPUs, 2x TP4 on 8 GPUs, and arbitrary TP=1/2/4/8 stage chains).
struct ds4_tp_stage_exec {
    std::vector<gpu_model *>       ranks;
    std::vector<int>               devs;
    maya::exec::MultiGpuAllReduce *comm        = nullptr;
    uint32_t                       layer_begin = 0;
    uint32_t                       layer_end   = 0;
    bool                           holds_head  = false;
};

void run_ds4_multigroup_tp_step(q4_dev_ops &ops,
                                const std::vector<ds4_tp_stage_exec> &stages,
                                const uint32_t *tokens, uint32_t count,
                                bool all_logits, bool want_argmax, bool want_logits,
                                uint32_t *argmax_out, std::vector<float> *logits_out,
                                std::vector<int32_t> *argmax_all_out = nullptr,
                                bool record_window = false,
                                uint64_t coord_gen = 0u);

// Live intra-layer TP=2..8 step executor for nemochonk (H42e).
void run_nc_tp_step(q4_dev_ops &ops,
                    const std::vector<gpu_model *> &tp_ranks,
                    const std::vector<int> &tp_devs,
                    maya::exec::MultiGpuAllReduce &comm,
                    const uint32_t *tokens, uint32_t count,
                    bool all_logits, bool want_argmax, bool want_logits,
                    uint32_t *argmax_out, std::vector<float> *logits_out,
                    std::vector<int32_t> *argmax_all_out = nullptr,
                    bool record_window = false,
                    uint64_t coord_gen = 0u);

// Live intra-layer TP=2..8 step executor for glm53 (H42e2).
void run_glm53_tp_step(q4_dev_ops &ops,
                       const std::vector<gpu_model *> &tp_ranks,
                       const std::vector<int> &tp_devs,
                       maya::exec::MultiGpuAllReduce &comm,
                       const uint32_t *tokens, uint32_t count,
                       bool all_logits, bool want_argmax, bool want_logits,
                       uint32_t *argmax_out, std::vector<float> *logits_out,
                       std::vector<int32_t> *argmax_all_out = nullptr,
                       bool record_window = false,
                       uint64_t coord_gen = 0u);

// P2.3: Testable cgroup v2 mountinfo/namespace-relative headroom parser & per-source buffered range tracker.
enum class EngramCgroupReadStatus : uint8_t {
    Ok         = 0,
    NotFound   = 1,
    Unreadable = 2,
};

using EngramCgroupReadFn =
    std::function<EngramCgroupReadStatus(const std::string &path, std::string &content_out)>;

uint64_t compute_engram_host_headroom_from_proc(uint64_t meminfo_avail_bytes,
                                                const std::string &cgroup_text,
                                                const std::string &mountinfo_text,
                                                const EngramCgroupReadFn &read_fn,
                                                uint64_t pending_bytes = 0ull);

struct EngramBufferedTracker {
    struct Range {
        std::string source_id;
        uint64_t    offset   = 0ull;
        uint64_t    bytes    = 0ull;
        bool        buffered = false;
        std::string role;
    };

    void clear() noexcept { ranges_.clear(); }
    void record(const Range &r);
    bool erase_role(const std::string &role);
    bool find_role(const std::string &role, Range &out) const;
    bool update_role_buffered(const std::string &role, bool buffered);
    bool sync_reader_role(const std::string &role, const maya::side::Reader *reader);

    // Sync active readers' live direct_io() state into the tracker, compute pending buffered bytes
    // for a candidate table/scale, query headroom(pending), and decide whether O_DIRECT must stay on.
    template <class HeadroomFn>
    bool sync_and_select_direct_io(const std::vector<std::pair<std::string, const maya::side::Reader *>> &active,
                                   const std::string &cand_source_id, uint64_t cand_offset, uint64_t cand_bytes,
                                   uint64_t budget_bytes, uint64_t extra_pending, HeadroomFn &&headroom_fn,
                                   uint64_t *pending_out = nullptr, uint64_t *avail_out = nullptr) {
        for (const auto &entry : active) {
            if (entry.second != nullptr && !entry.first.empty()) {
                (void) sync_reader_role(entry.first, entry.second);
            }
        }
        const uint64_t tracked_pending = cand_source_id.empty()
                                             ? total_buffered_bytes()
                                             : other_buffered_bytes_for(cand_source_id, cand_offset, cand_bytes);
        const uint64_t total_pending =
            (extra_pending > std::numeric_limits<uint64_t>::max() - tracked_pending)
                ? std::numeric_limits<uint64_t>::max()
                : (extra_pending + tracked_pending);
        const uint64_t avail_bytes = headroom_fn(total_pending);
        if (pending_out != nullptr) *pending_out = total_pending;
        if (avail_out != nullptr) *avail_out = avail_bytes;
        if (budget_bytes > 0ull && budget_bytes < std::numeric_limits<uint64_t>::max() &&
            avail_bytes > 0ull && budget_bytes <= (avail_bytes / 2ull)) {
            return false;
        }
        return true;
    }

    // Transactional open + record: pre-reserves tracker capacity and prepares any output role string
    // BEFORE mutating live tracker state or *role_id_out, committing both strictly noexcept ONLY AFTER
    // make_reader() and role copy both succeed.
    template <class MakeReaderFn, class CopyRoleFn>
    auto open_and_record(const Range &range_template, MakeReaderFn &&make_reader, std::string *role_id_out,
                         CopyRoleFn &&copy_role) -> decltype(make_reader()) {
        Range actual = range_template;
        bool found_existing = false;
        if (!actual.role.empty()) {
            for (const auto &ex : ranges_) {
                if (ex.role == actual.role) {
                    found_existing = true;
                    break;
                }
            }
        }
        if (!found_existing) {
            ranges_.reserve(ranges_.size() + 1u);
        }
        auto reader = make_reader();
        if (reader) {
            std::string prepared_role;
            if (role_id_out != nullptr) {
                prepared_role = copy_role(actual.role);
            }
            actual.buffered = !reader->direct_io();
            commit_prepared_noexcept(std::move(actual));
            if (role_id_out != nullptr) {
                role_id_out->swap(prepared_role);
            }
        }
        return reader;
    }

    template <class MakeReaderFn>
    auto open_and_record(const Range &range_template, MakeReaderFn &&make_reader,
                         std::string *role_id_out = nullptr) -> decltype(make_reader()) {
        return open_and_record(
            range_template, std::forward<MakeReaderFn>(make_reader), role_id_out,
            [](const std::string &r) { return std::string(r); });
    }

    uint64_t total_buffered_bytes() const;
    // Returns the exact buffered byte total of all OTHER recorded buffered commitments when
    // considering adding candidate (source_id, offset, bytes), deduplicating shared byte ranges
    // on the same source_id and never mis-subtracting a direct-I/O source from a distinct buffered source.
    uint64_t other_buffered_bytes_for(const std::string &source_id, uint64_t offset, uint64_t bytes) const;
    size_t entry_count() const noexcept { return ranges_.size(); }

private:
    void commit_prepared_noexcept(Range &&r) noexcept;
    static uint64_t union_buffered_bytes(const std::vector<Range> &items, const Range *extra = nullptr);
    std::vector<Range> ranges_;
};

// Creates a standalone ledger-tracked q4_dev_ops proxy wrapping a borrowed raw backend so
// multi-GPU communicators (MultiGpuAllReduce / TpGraphCoordinator) share the per-physical-device
// R3 memory ledger with gpu_model stages and outlive communicator teardown cleanly.
std::unique_ptr<q4_dev_ops> make_ledger_dev_ops_proxy(q4_dev_ops &raw_ops, int default_local_dev = 0);

// Wave 2 pure/zero-symbol-coupling helpers (testable standalone without coupling to CUDA/HIP pack symbols):
// - GLM-5.3 INT8 latent KV record stride: KVR + KVR/16 bytes (544 B for KVR=512: 512 int8 + 16 FP16 scales).
uint64_t glm53_q8_row_bytes(uint32_t kv_lora_rank) noexcept;
uint64_t glm53_kv_row_bytes(maya_kv_format fmt, uint32_t kv_lora_rank);

// Zero-symbol-coupling 128-byte 0xA5-sentinel device self-probe for GLM-5.3 kv_fmt=3 (544 B Q8 latent KV).
// Returns true iff q4_glm53_dsa_cache_append (T=1, KVR=32, kv_fmt=3) writes the 34-byte Q8 payload
// (zero-padded up to 16 B alignment = 48 B) while preserving sentinel bytes 48..127 == 0xA5
// (whereas F16 writes 64 bytes and pre-Wave-1 F32 fallback writes all 128 bytes).
bool probe_glm53_backend_kv_q8(q4_dev_ops &ops, int dev, const q4_launch &launch) noexcept;

// #2522: Compute layer-partition row offset into shared `per_layer_token_embd.weight`, avoiding
// double-counting when `head_offsets` already carries global row offsets vs per-layer local offsets.
uint64_t compute_ds4_ple_partition_row_offset(uint32_t eg_li, uint32_t cols,
                                              const std::vector<int64_t> &engram_offsets,
                                              const std::vector<int64_t> &engram_primes) noexcept;

// #2465: Compute DS4 GGUF deferred extra GPU scratch headroom (excluding split gate/up buffers when
// fused q4_ds4_moe_gu_clamp is active and excluding host_pinned Engram stager buffers from GPU VRAM).
uint64_t compute_ds4_gguf_extra_scratch_bytes(uint32_t chunk, uint32_t k_exp, uint32_t ff, uint32_t embd,
                                              bool needs_split_gu, uint32_t n_engram_layers,
                                              uint32_t engram_cols, uint32_t engram_raw_bytes) noexcept;

}  // namespace maya::e2e
