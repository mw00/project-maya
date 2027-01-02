// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once

#include "include/maya/core_blocks.h"
#include "include/maya/side_table.h"
#include "q4_backend.h"
#include "q4_draft.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/mem/prefix_block_pool.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace maya::e2e {

struct kv_ring_stats {
    uint64_t evictions = 0;
    uint64_t spill_writes = 0;
    uint64_t spill_reloads = 0;
    uint64_t spill_dropped = 0;
    uint64_t resident_count = 0;
    uint64_t spill_bytes = 0;
};

// Compute the validated padded KV ring row width (in floats) for (n_kv_head, head_dim, format).
// Throws std::runtime_error on zero dimension, product or alignment overflow, or unsupported width.
uint32_t kv_ring_aligned_row_width(uint32_t n_kv_head, uint32_t head_dim, maya_kv_format format);

// Deterministic CPU reference of one step of a model module's forward graph.
// It executes the ops-table callbacks emitted by the module over the weights
// resolved by the binder, keeps the per-layer KV / recurrent state between
// calls, and returns the last row's logits. Structural reference: arithmetic
// is simple FP32/double accumulation and is not bit-matched to the legacy
// parity oracle.
class cpu_model {
public:
    cpu_model(const maya::loader::Module &module, maya_arch *instance,
              const maya::loader::gguf_source &source, const maya::loader::role_binder &binder,
              uint32_t n_layer, const maya::loader::geometry_values &geom);
    ~cpu_model();

    void reset();
    // Limit execution to the first max_layers layers (0 = all layers).
    void set_max_layers(uint32_t max_layers);
    // Select KV quantization format for models that support quantized CPU KV (e.g. nemochonk q8).
    void set_kv_format(maya_kv_format format);
    maya_kv_format kv_format() const;
    // Attach an optional bounded direct-I/O side-table reader (non-owning).
    // Side layers gather rows for the current token ids through this reader.
    void attach_side_table(maya::side::Reader *reader);
    // Back attention layers with a bounded resident KV ring and optional spill
    // tier (maya::kv::Store). Call before forward() or after reset().
    void enable_kv_ring(uint64_t ring_cells, bool spill_enabled, uint64_t spill_limit_bytes = 0,
                        maya_kv_format format = MAYA_KV_F32);
    // Append count tokens at the current position and run the module forward.
    // Returns n_vocab logits for the last token. Throws std::runtime_error on
    // any callback, tensor or non-finite failure.
    // allow_prefix_attach=false disables automatic cross-slot prefix reuse
    // (cold=1 / no-reuse requests; D2 / R12).
    // allow_prefix_seal=false prevents temporary/read-only requests (keep=0) from
    // sealing completed blocks into the shared prefix pool.
    std::vector<float> forward(const uint32_t *tokens, uint32_t count, bool allow_prefix_attach = true,
                               bool allow_prefix_seal = true);

    // Append count embedding rows (count * n_embd floats, e.g. from VisionRuntime)
    // and run the module forward. Returns n_vocab logits for the last row.
    std::vector<float> forward_embd(const float *embd, uint32_t count);

    // Per-request cancel atomic checked inside CPU block/layer loops (H41b).
    void set_cancel_flag(const std::atomic<bool> *cancel);

    // Multi-slot sequence state management (--parallel N).
    void select_slot(uint32_t slot);
    void free_slot(uint32_t slot);
    void copy_slot(uint32_t src_slot, uint32_t dst_slot);
    uint32_t active_slot() const;
    uint32_t active_slot_count() const;
    // Optional observer invoked before non-trivial slot reloads (testing recovery paths).
    void set_slot_reload_hook(std::function<void(uint32_t target_slot, bool recovery_mode)> hook);
    // Direct diagnostic counter of batch-lane flushes performed (Finding 24 verification).
    uint64_t batch_lane_flush_count() const;

    // Live batched B=1..8 multi-slot decode & multi-conv MTP verify (#2238/#2240).
    maya::exec::BatchDecodeResult decode_batch(const std::vector<maya::exec::BatchDecodeItem> &items);
    maya::exec::BatchMtpVerifyResult verify_batch_mtp(const std::vector<maya::exec::BatchMtpVerifyItem> &items,
                                                      bool auto_rewind = true);
    void forward_all(const uint32_t *tokens, uint32_t count, bool verify_window,
                     std::vector<float> *logits_out, std::vector<int32_t> *argmax_out);
    void window_keep(uint32_t keep_pos);
    int32_t verify_window_max() const;
    maya::exec::StepGraphStats batch_graph_stats() const;
    uint64_t batch_graph_generation() const;

    // #2199: DS4 parallel lookup gate (MAYA_DS4_PAR_LOOKUP).
    void set_par_lookup_gate(const q4::par_lookup_gate_config &cfg);
    bool par_lookup_allowed(uint32_t parallel_n, uint32_t active_slots);
    q4::par_lookup_gate_stats par_lookup_stats() const;

    // #2241: NemoChonk JSON prompt lookup (MAYA_NC_LOOKUP_JSON).
    void load_nc_lookup_json(const std::string &json_or_path, int32_t min_match = 2);
    size_t nc_lookup_json_entries() const;
    int32_t match_nc_lookup_json(const int32_t *hist, size_t n_hist, int32_t n_max,
                                 std::vector<int32_t> &out_tokens, std::vector<float> *out_cum = nullptr) const;

    // Cross-slot immutable prefix block sharing + Q4RF checkpoints (Unified Cache Phase 3).
    void set_prefix_sharing(bool enable, uint32_t block_tokens = maya::kv::kDefaultPrefixBlockTokens);
    bool prefix_sharing() const;
    uint32_t prefix_block_tokens() const;
    void set_prefix_pool_config(const maya::kv::PrefixBlockPoolConfig &cfg);
    uint32_t attach_shared_prefix(const uint32_t *tokens, uint32_t count);
    uint32_t shared_prefix_tokens() const;
    maya::kv::PrefixPoolStats prefix_pool_stats() const;
    uint64_t prefix_tokens_reused() const;
    uint64_t forwarded_tokens() const;
    uint64_t kv_resident_bytes() const;

    // Clean-room refusal ablation / residual steering (--ablate FILE, GEN ablate=0|1, MAYA_ABLATE_CAPTURE).
    void set_steer(const q4::steer_table &table);
    void set_ablate_active(bool active);
    bool ablate_active() const;

    // Q4RS (full sequence state) and Q4RF (fixed/uncuttable restore point) serialization.
    void save_state(std::vector<uint8_t> &out) const;
    void load_state(const uint8_t *data, size_t n);
    void save_fixed_state(std::vector<uint8_t> &out) const;
    void restore_fixed_state(const uint8_t *data, size_t n);
    uint64_t state_per_seq_bytes() const;
    uint64_t kv_per_input_bytes() const;

    uint32_t n_vocab() const;
    uint64_t trunk_expert_count() const;
    uint32_t position() const;
    uint64_t steps() const;
    bool slot_poisoned() const noexcept;
    kv_ring_stats kv_stats() const;
    // Last token's post-layer hidden row captured at layer (empty if not run).
    std::vector<float> last_tap(uint32_t layer) const;
    // Optional thread-local step phase observer for deterministic boundary diagnostics.
    using step_phase_observer_fn = void (*)(const char *phase, uint32_t layer, void *ctx);
    static void set_thread_step_phase_observer(step_phase_observer_fn fn, void *ctx) noexcept;

private:
    struct impl;
    std::unique_ptr<impl> impl_;
};

}  // namespace maya::e2e
