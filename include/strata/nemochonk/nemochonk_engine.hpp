#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_engine.hpp
//
// `NemoChonkModelWeights` + `NemoChonkBatchEngine` (`C1 .. C8` Continuous
// Batching, Bucketed Zero-Doorbell Graph Capture `{1,2,4,8,16,32,64}`,
// Short-Prompt Folding, Decode Preemption Over Long Prefill Chunks,
// C1 vs C8 Bitwise Identity, and `forward_naive_fp32_oracle`).
// =============================================================================

#include "nemochonk_abi.hpp"
#include "nemochonk_kernels.hpp"
#include "nemochonk_sim_cuda.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Model Weights Descriptor & Synthetic / Pack Population Helpers
// -----------------------------------------------------------------------------
struct NemoChonkBlockConnWeights {
    WideResidualCoeffs attn_conn{};
    std::vector<float> attn_norm; // [dim]
    WideResidualCoeffs ffn_conn{};
    std::vector<float> ffn_norm;  // [dim]
};

struct NemoChonkModelWeights {
    ModelConfig                            config{};
    std::vector<uint8_t>                   e8p_tables;     // [256, 8] = 2048 B
    QuantizedMatrix                        tok_embeddings; // [vocab_size, dim]
    std::vector<NemoChonkBlockConnWeights> block_conns;    // [config.blocks.size()]
    std::vector<GdpLayerParams>            gdp_layers;     // [n_gdp_layers]
    std::vector<DsaLayerParams>            dsa_layers;     // [n_dsa_layers]
    std::vector<DenseLayerParams>          dense_layers;   // [n_dense_layers]
    std::vector<MoeLayerParams>            moe_layers;     // [n_moe_layers]
    WideResidualCoeffs                     final_readout{};
    std::vector<float>                     final_norm;     // [dim]
    QuantizedMatrix                        output_weight;  // [vocab_size, dim]

    void allocate_topology_containers();
    bool validate(std::string* err = nullptr) const;

    // Populate a trunk tensor by exact `.strata v3.1` manifest tensor name
    bool set_trunk_tensor(
        const std::string& name,
        const uint8_t*     data,
        size_t             byte_len,
        uint32_t           rows,
        uint32_t           cols,
        uint8_t            code_id,
        bool               fwht128 = false,
        std::string*       err     = nullptr
    );

    // Populate a Section-4 routed expert slab (`w1` at `slab_ptr`, `w2` at `slab_ptr + entry.w2_offset`)
    bool set_expert_slab(
        uint32_t                    moe_slot,
        const StrataExpertEntryV11& entry,
        const uint8_t*              slab_ptr,
        std::string*                err = nullptr
    );

    // Deterministic synthetic weight builder for unit, graph-parity & C1/C8 CTests
    static NemoChonkModelWeights make_synthetic_for_test(
        const ModelConfig& cfg,
        uint64_t           seed        = 20261218ull,
        uint8_t            weight_code = CODEC_BF16
    );
};

// -----------------------------------------------------------------------------
// 2. Engine Options, Per-Slot State (`C1 .. C8`) & Batch Scheduler Telemetry
// -----------------------------------------------------------------------------
struct NemoChonkEngineOptions {
    uint32_t         max_running            = 1u;     // 1 .. 8 (--max-running)
    uint32_t         max_context            = 4096u;  // Up to 1,048,576
    KvCacheFormat    kv_format              = KvCacheFormat::FP8_E4M3;
    uint32_t         short_read_limit       = 64u;    // Prompts <= 64 fold into batched decode window
    uint32_t         chunk_size             = 8192u;  // Long-prompt chunk size (yields to decode between chunks)
    uint32_t         vram_kv_page_budget    = 0u;     // 0 = all pages local; >0 spills cold pages to host ring
    bool             enable_graphs          = true;   // Bucketed zero-doorbell graph capture
    bool             enable_lazy_gdp_commit = true;   // Defer GDP state writeback onto forked aux stream
    bool             enable_vmm_arena       = true;   // 2 MiB-granule VMM virtual reservation per slot
    CodecOps         codec_ops{};
    TierDispatchHook tier_hook{};
};

struct BatchSlotState {
    uint32_t           slot_id             = 0u;
    bool               active              = false;
    bool               finished            = false;
    bool               ready_for_decode    = false;
    uint64_t           request_id          = 0u;
    uint32_t           seq_pos             = 0u;
    std::vector<float> streams_cur;        // [3 * dim]
    GdpSlotState       gdp;
    DsaSlotState       dsa;
    gpu::VmmArena      vmm_arena;

    std::vector<int32_t> prompt_tokens;
    uint32_t             prompt_cursor     = 0u;
    std::vector<int32_t> generated_tokens;
    std::vector<float>   last_logits;
    int32_t              next_decode_token = -1;
    int32_t              eos_token         = 2;
    uint32_t             max_new_tokens    = 0u;
    uint32_t             prefill_chunks_run = 0u;
    uint32_t             decode_steps_run   = 0u;
};

struct WindowTokenTask {
    uint32_t slot_id     = 0u;
    int32_t  token_id    = 0;
    bool     want_logits = true;
};

struct BatchStepReport {
    bool                  ran_batched_decode_window  = false;
    bool                  ran_long_prefill_chunk     = false;
    bool                  preempted_long_prefill     = false;
    uint32_t              bucket_width               = 0u;
    uint32_t              active_rows                = 0u;
    uint32_t              folded_short_prompt_slots  = 0u;
    std::vector<uint32_t> stepped_slots;
    std::vector<int32_t>  emitted_tokens;
};

inline constexpr std::array<uint32_t, 7> kGraphBucketWidths = {1u, 2u, 4u, 8u, 16u, 32u, 64u};

// -----------------------------------------------------------------------------
// 3. `NemoChonkBatchEngine`
// -----------------------------------------------------------------------------
class NemoChonkBatchEngine {
public:
    NemoChonkBatchEngine() = default;
    ~NemoChonkBatchEngine() = default;
    NemoChonkBatchEngine(const NemoChonkBatchEngine&) = delete;
    NemoChonkBatchEngine& operator=(const NemoChonkBatchEngine&) = delete;

    bool init(
        const NemoChonkModelWeights&  weights,
        const NemoChonkEngineOptions& opts = NemoChonkEngineOptions{},
        std::string*                  err  = nullptr
    );

    // Pre-captures all 7 bucketed graphs `{1, 2, 4, 8, 16, 32, 64}` at load time
    // and executes 2 warm passes with pad-row zeroing + `sanitize_gdp_warmup_state`.
    bool capture_and_warmup_graphs(std::string* err = nullptr);

    void reset_all_slots() noexcept;
    void reset_slot(uint32_t slot_id) noexcept;

    bool submit_request(
        uint32_t                    slot_id,
        const std::vector<int32_t>& prompt,
        uint32_t                    max_new_tokens,
        int32_t                     eos_token  = 2,
        uint64_t                    request_id = 0u,
        std::string*                err        = nullptr
    );

    bool release_slot(uint32_t slot_id) noexcept;
    bool has_unfinished_slots() const noexcept;

    bool step_continuous_batch(BatchStepReport* out_report = nullptr, std::string* err = nullptr);
    bool run_until_all_finished(uint32_t max_steps = 100000u, std::string* err = nullptr);

    // Direct single-slot & batched-window forward APIs for unit & parity CTests
    bool forward_tokens(
        uint32_t            slot_id,
        const int32_t*      tokens,
        uint32_t            num_tokens,
        std::vector<float>* out_last_logits,
        std::vector<float>* out_last_hidden = nullptr,
        bool                force_eager     = false,
        std::string*        err             = nullptr
    );

    bool forward_batch_window(
        const std::vector<WindowTokenTask>& tasks,
        std::vector<std::vector<float>>*    out_logits,
        std::vector<std::vector<float>>*    out_hidden  = nullptr,
        bool                                force_eager = false,
        std::string*                        err         = nullptr
    );

    // Pure sequential single-token FP32 oracle forward pass (independent reference)
    bool forward_naive_fp32_oracle(
        const int32_t*      tokens,
        uint32_t            num_tokens,
        std::vector<float>* out_last_logits,
        std::vector<float>* out_last_hidden = nullptr,
        std::string*        err             = nullptr
    ) const;

    const BatchSlotState& slot(uint32_t slot_id) const { return slots_.at(slot_id); }
    BatchSlotState&       mutable_slot(uint32_t slot_id) { return slots_.at(slot_id); }
    const NemoChonkModelWeights* weights() const noexcept { return weights_; }
    const NemoChonkEngineOptions& options() const noexcept { return opts_; }
    uint32_t max_running() const noexcept { return opts_.max_running; }

    size_t   graph_bucket_count() const noexcept { return bucket_graphs_.size(); }
    uint64_t graph_warmup_passes() const noexcept { return warmup_passes_; }
    uint64_t graph_launch_count() const noexcept;
    uint64_t executed_graph_nodes() const noexcept;
    uint64_t skipped_conditional_nodes() const noexcept;
    uint64_t eager_chunk_count() const noexcept { return eager_chunks_; }

    const gpu::Stream& compute_stream() const noexcept { return compute_stream_; }
    const gpu::Stream& aux_stream() const noexcept { return aux_stream_; }

private:
    struct BucketGraphEntry {
        uint32_t                         width = 1u;
        std::unique_ptr<gpu::CondHandle> cond_active = std::make_unique<gpu::CondHandle>(1u);
        gpu::GraphExec                   exec;
    };

    struct FixedBatchWorkspace {
        uint32_t                   max_rows = kMaxBatchVerifyRows; // 64
        std::vector<int32_t>       row_token_ids;     // [64]
        std::vector<int32_t>       row_slots;         // [64]
        std::vector<uint8_t>       active_mask;       // [64]
        std::vector<uint8_t>       want_logits_mask;  // [64]
        std::vector<float>         streams_cur;       // [64, 3, dim]
        std::vector<float>         streams_pre;       // [64, 3, dim]
        std::vector<float>         streams_mid;       // [64, 3, dim]
        std::vector<float>         x_mix;             // [64, dim]
        std::vector<float>         u_mix;             // [64, dim]
        std::vector<float>         x_ffn;             // [64, dim]
        std::vector<float>         x_sc;              // [64, dim]
        std::vector<float>         x_shared;          // [64, dim]
        std::vector<float>         u_ffn;             // [64, dim]
        std::vector<float>         h_final;           // [64, dim]
        std::vector<float>         logits_out;        // [64, vocab_size]

        // Per-layer, per-row fixed pointer tables read dynamically at GraphExec replay
        std::vector<float*>                      slot_stream_ptrs; // [64]
        std::vector<std::vector<GdpLayerState*>> gdp_ptrs;         // [n_gdp_layers][64]
        std::vector<std::vector<DsaKvCache*>>    dsa_ptrs;         // [n_dsa_layers][64]
        std::vector<GdpLazyCommitToken>          gdp_lazy_tokens;  // [n_gdp_layers]

        GdpWorkspace gdp_ws;
        DsaWorkspace dsa_ws;
        MoeWorkspace moe_ws;

        void ensure(uint32_t rows, const ModelConfig& cfg);
    };

    bool ensure_slot_vmm_capacity(BatchSlotState& slot, uint32_t target_tokens);
    void populate_bucket_descriptors(
        uint32_t                            bucket_width,
        const std::vector<WindowTokenTask>& tasks,
        BatchSlotState*                     target_slot_override = nullptr
    );
    bool execute_window_eager(
        const std::vector<WindowTokenTask>& tasks,
        BatchSlotState*                     target_slot_override = nullptr
    );
    bool execute_long_prefill_chunk(
        BatchSlotState& slot,
        const int32_t*  tokens,
        uint32_t        chunk_len,
        bool            compute_last_logits,
        std::vector<float>* out_last_logits,
        std::vector<float>* out_last_hidden
    );
    static int32_t argmax_fp32(const float* logits, uint32_t vocab_size) noexcept;

    const NemoChonkModelWeights* weights_ = nullptr;
    NemoChonkEngineOptions       opts_{};
    bool                         initialized_ = false;

    gpu::Stream compute_stream_;
    gpu::Stream aux_stream_;
    JoinWord    join_word_{};
    uint64_t    join_epoch_ = 0u;

    std::vector<BatchSlotState>   slots_;
    BatchSlotState                warmup_slot_{};
    FixedBatchWorkspace           batch_ws_{};
    std::vector<BucketGraphEntry> bucket_graphs_;

    uint64_t warmup_passes_ = 0u;
    uint64_t eager_chunks_  = 0u;
};

} // namespace strata::nemochonk
