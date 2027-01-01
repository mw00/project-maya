// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Phase B / H23: External Drafters loader, metadata validator, TP shadow-KV streamer,
// DFly2.1 shared-head execution, DSpark XS2 VRAM auto-yield, short draft vocab remapping
// (MAYA_NC_MTP_DRAFT_VOCAB), and runtime adapters for:
//   - DFly2 / DFly2.1 (`hy_v4_flash_dfly` GGUF v3, e.g. Hy4.1-flash-INT4-drafter.dfly2)
//     with `fuse012`, low-rank logit correction (`rank=128`, 7 slots), confidence head,
//     and TP shadow-KV streaming when the trunk runs with TP > 1 outside the head GPU.
//   - DSpark XS2 (`dspark-xs2.json` + `dspark-xs2.bin` for `ds4` & `ik2`, plus GGUF DSpark).
//   - DFlash2 (`dflash` GGUF v3, unified probe/inspection over `q4::dflash_model`).
//
// Strict 6-model scope: qwen4moe, ik2, nemochonk, glm53 (Flash), ds4, hy4 (incl. Hy4.1-Flash).

#pragma once

#include "q4_check.h"
#include "q4_draft.h"
#include "q4_gguf.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::draft {

enum class ExternalDrafterKind : uint8_t {
    Unknown = 0,
    DFly2,       // hy_v4_flash_dfly GGUF v3 (DFly2 / DFly2.1)
    DSparkXs2,   // dspark-xs2.json + dspark-xs2.bin (non-GGUF manifest + binary blob)
    DSparkGguf,  // GGUF DSpark / dflash drafter (e.g. dspark-Inkling-2-Mini-Q8_0.gguf)
    DFlash2,     // Qwen4 DFlash2 GGUF (general.architecture == "dflash" + dflash.target_feature == "hc_mixed")
    MtpGguf,     // Standalone MTP drafter GGUF
};

const char *external_drafter_kind_name(ExternalDrafterKind k);

struct ExternalDrafterSummary {
    ExternalDrafterKind kind = ExternalDrafterKind::Unknown;
    std::string path;
    std::string architecture;
    std::string name;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_heads = 0;
    uint32_t max_draft_tokens = 0;
    uint32_t n_tensors = 0;
    uint64_t weight_bytes = 0;
    bool has_fuse012 = false;
    bool has_logit_correction = false;
    bool has_confidence_head = false;
    bool has_own_lm_head = false;
    std::vector<int32_t> target_layers;
};

// Probes any drafter file (.dfly2, .gguf, dspark-xs2.json, dspark-xs2.bin) without
// allocating GPU memory. Throws q4::error on unreadable/corrupt inputs.
ExternalDrafterSummary probe_external_drafter(const std::string &path);
// Probes an already-opened (e.g. H3-verified handle) GGUF external drafter without reopening by pathname.
ExternalDrafterSummary probe_external_drafter_opened(std::unique_ptr<q4::gguf_model_file> gf);
// P1-01: Probes either a verified GGUF drafter handle or a verified non-GGUF DSpark XS2 pair (.json + .bin)
// directly from pinned H3 OS handles (zero pathname reopen!).
ExternalDrafterSummary probe_external_drafter_verified(
    const std::shared_ptr<const q4::check::verified_shard_set> &verified,
    std::unique_ptr<q4::gguf_model_file> opened_gguf = nullptr);

// -----------------------------------------------------------------------------
// DFly2 / DFly2.1 (`hy_v4_flash_dfly` GGUF v3) + TP Shadow-KV Streamer
// -----------------------------------------------------------------------------

struct DFly2LayerTensors {
    const q4::gguf_tensor *input_layernorm = nullptr;
    const q4::gguf_tensor *post_attention_layernorm = nullptr;
    const q4::gguf_tensor *post_proj_norm = nullptr;
    const q4::gguf_tensor *q_a_layernorm = nullptr;
    const q4::gguf_tensor *kv_a_layernorm = nullptr;
    const q4::gguf_tensor *learnable_sink = nullptr;
    const q4::gguf_tensor *q_a_proj = nullptr;
    const q4::gguf_tensor *q_b_proj = nullptr;
    const q4::gguf_tensor *kv_a_proj = nullptr;
    const q4::gguf_tensor *kv_b_proj = nullptr;
    const q4::gguf_tensor *linear_gate = nullptr;
    const q4::gguf_tensor *o_proj = nullptr;
    const q4::gguf_tensor *mlp_gate = nullptr;
    const q4::gguf_tensor *mlp_up = nullptr;
    const q4::gguf_tensor *mlp_down = nullptr;
};

struct DFly2Spec {
    std::string name;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_heads = 0;
    uint32_t q_lora_rank = 0;
    uint32_t kv_lora_rank = 0;
    uint32_t key_length_mla = 0;
    uint32_t value_length_mla = 0;
    float rms_eps = 1e-5f;
    int32_t mask_token_id = -1;
    uint32_t num_speculative_tokens = 5;
    std::string mtp_fusion;  // "" or "fuse012"
    bool fuse012 = false;
    bool hidden_correction = false;
    bool logit_correction = false;
    uint32_t logit_correction_rank = 0;
    uint32_t logit_correction_intermediate = 0;
    uint32_t logit_correction_slots = 0;
    bool sample_from_anchor = false;
    bool has_own_lm_head = false;
    bool confidence_head = false;
    bool confidence_head_with_lc = false;
    uint32_t n_vocab = 0;
    std::vector<int32_t> target_kv_layers;
    std::vector<int32_t> target_index_layers;
};

// TP Shadow-KV Streamer for DFly2 / DFly2.1:
// When the target trunk runs in Tensor Parallelism (tp_size > 1) and the head/drafter
// GPU is outside the TP group (matching hy4_model.cu's df.tp_shadow), rank 0 streams
// compacted KV latent rows from each target layer into the head GPU's shadow KV ring.
class TPShadowKvStreamer {
public:
    TPShadowKvStreamer() = default;

    static bool needs_shadow_kv(uint32_t tp_size, bool head_in_tp_group) {
        return tp_size > 1 && !head_in_tp_group;
    }

    // Configures shadow rings for n_dfly_layers, each holding up to max_ctx rows of row_bytes.
    void configure(const std::vector<int32_t> &target_layers, uint32_t max_ctx, uint32_t row_bytes);

    bool active() const { return !target_layers_.empty() && max_ctx_ > 0 && row_bytes_ > 0; }
    uint32_t num_layers() const { return static_cast<uint32_t>(target_layers_.size()); }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t row_bytes() const { return row_bytes_; }
    uint64_t shadow_bytes() const { return static_cast<uint64_t>(storage_.size()); }
    uint32_t committed_len(uint32_t layer_slot) const;
    int32_t slot_for_target_layer(int32_t target_layer) const;

    // Streams n_rows of compacted KV rows from TP rank 0 starting at position pos.
    void stream_write(uint32_t layer_slot, uint32_t pos, const uint8_t *src_rows, uint32_t n_rows);
    // Records a direct GPU-to-GPU peer KV stream into device shadow storage without CPU memcpy.
    void record_streamed(uint32_t layer_slot, uint32_t pos, uint32_t n_rows) {
        if (layer_slot >= lens_.size() || n_rows == 0u || pos + n_rows > max_ctx_) return;
        const uint32_t end = pos + n_rows;
        if (end > lens_[layer_slot]) lens_[layer_slot] = end;
        streamed_rows_ += n_rows;
    }
    // Reads one shadow KV row at position pos for layer_slot.
    const uint8_t *shadow_row(uint32_t layer_slot, uint32_t pos) const;
    // Rolls back all shadow rings to new_len (on speculative draft rejection).
    void rollback(uint32_t new_len);
    void reset();

    uint64_t total_streamed_rows() const { return streamed_rows_; }
    uint64_t total_rollbacks() const { return rollbacks_; }

private:
    std::vector<int32_t> target_layers_;
    uint32_t max_ctx_ = 0;
    uint32_t row_bytes_ = 0;
    std::vector<uint8_t> storage_;
    std::vector<uint32_t> lens_;
    uint64_t streamed_rows_ = 0;
    uint64_t rollbacks_ = 0;
};

class DFly2Loader {
public:
    static std::unique_ptr<DFly2Loader> load(const std::string &path);
    static std::unique_ptr<DFly2Loader> load_from_opened(std::unique_ptr<q4::gguf_model_file> file);

    const DFly2Spec &spec() const { return spec_; }
    const std::vector<DFly2LayerTensors> &layers() const { return layers_; }
    const q4::gguf_model_file &file() const { return *file_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    ExternalDrafterSummary summary() const;

    const q4::gguf_tensor *final_norm() const { return final_norm_; }
    const q4::gguf_tensor *lm_head() const { return lm_head_; }
    const q4::gguf_tensor *fusion_eh_proj() const { return fusion_eh_proj_; }
    const q4::gguf_tensor *fusion_enorm() const { return fusion_enorm_; }
    const q4::gguf_tensor *fusion_hnorm() const { return fusion_hnorm_; }
    const q4::gguf_tensor *fusion_gate(uint32_t idx) const { return idx < 3u ? fusion_gate_[idx] : nullptr; }
    const q4::gguf_tensor *lc_hidden_norm() const { return lc_hidden_norm_; }
    const q4::gguf_tensor *lc_embed_norm() const { return lc_embed_norm_; }
    const q4::gguf_tensor *lc_gate_proj() const { return lc_gate_proj_; }
    const q4::gguf_tensor *lc_up_proj() const { return lc_up_proj_; }
    const q4::gguf_tensor *lc_down_proj() const { return lc_down_proj_; }
    const q4::gguf_tensor *lc_out_proj() const { return lc_out_proj_; }
    const q4::gguf_tensor *lc_slot_scale() const { return lc_slot_scale_; }
    const q4::gguf_tensor *conf_weight() const { return conf_weight_; }
    const q4::gguf_tensor *conf_bias() const { return conf_bias_; }

    // Estimates VRAM footprint (weights + optional TP shadow KV cache).
    uint64_t estimate_vram_bytes(uint32_t max_ctx, uint32_t kv_row_bytes, bool tp_shadow) const;

    // Reference CPU execution of the DFly2.1 fusion, low-rank logit correction latent,
    // and confidence head on real GGUF weights (used for verification & CPU fallback).
    //
    // fuse012: mixes RMSNorm(h) and RMSNorm(e) via mtp_fusion.eh_proj + per-slot gate
    // (slot 0 -> gate, slot 1 -> gate1, slot 2 -> gate2).
    void run_fuse012(uint32_t slot, const float *hidden_e, const float *embed_e, float *out_e) const;

    // Computes the rank-r logit-correction bottleneck z[rank] = down(SiLU(gate([h_norm, e_norm])) * up([h_norm, e_norm])) * slot_scale[slot].
    void run_logit_correction_latent(uint32_t slot, const float *hidden_e, const float *embed_e,
                                     float *out_rank) const;

    // Evaluates sigmoid(dot(confidence_head.weight, feat) + bias), where feat is
    // [hidden (n_embd)] or [hidden (n_embd), lc_latent (rank)] when confidence_head_with_lc is set.
    float eval_confidence(const float *hidden_e, const float *lc_latent_or_null) const;

    // Proposes up to n_max draft tokens + confidences using DFly2.1 fuse012, optional
    // logit_correction latent, confidence_head, and the TARGET model's shared embedding
    // and LM-head tensors (e.g. Q6_K token_embd.weight / output.weight) with zero duplicate
    // head memory.
    uint32_t propose_with_shared_head(const float *snap_hidden_e, uint32_t last_token,
                                      uint32_t n_max, float p_min,
                                      const q4::gguf_tensor *target_tok_embd,
                                      const q4::gguf_tensor *target_lm_head,
                                      std::vector<int32_t> &tokens_out,
                                      std::vector<float> &conf_out) const;

private:
    DFly2Loader() = default;

    std::unique_ptr<q4::gguf_model_file> file_;
    std::string path_;
    DFly2Spec spec_;
    uint64_t weight_bytes_ = 0;
    std::vector<DFly2LayerTensors> layers_;

    const q4::gguf_tensor *final_norm_ = nullptr;
    const q4::gguf_tensor *lm_head_ = nullptr;
    const q4::gguf_tensor *fusion_eh_proj_ = nullptr;
    const q4::gguf_tensor *fusion_enorm_ = nullptr;
    const q4::gguf_tensor *fusion_hnorm_ = nullptr;
    const q4::gguf_tensor *fusion_gate_[3] = {nullptr, nullptr, nullptr};
    const q4::gguf_tensor *lc_hidden_norm_ = nullptr;
    const q4::gguf_tensor *lc_embed_norm_ = nullptr;
    const q4::gguf_tensor *lc_gate_proj_ = nullptr;
    const q4::gguf_tensor *lc_up_proj_ = nullptr;
    const q4::gguf_tensor *lc_down_proj_ = nullptr;
    const q4::gguf_tensor *lc_out_proj_ = nullptr;
    const q4::gguf_tensor *lc_slot_scale_ = nullptr;
    const q4::gguf_tensor *conf_weight_ = nullptr;
    const q4::gguf_tensor *conf_bias_ = nullptr;
};

// -----------------------------------------------------------------------------
// DSpark XS2 (`dspark-xs2.json` + `dspark-xs2.bin`) non-GGUF drafter loader
// -----------------------------------------------------------------------------

struct DSparkTensorEntry {
    std::string name;
    std::string dtype;       // "BF16", "F32", "F16", "MXFP4", "Q8_0", "Q4_K", "IQ2_XXS", ...
    uint64_t offset = 0;     // byte offset inside dspark-xs2.bin
    uint64_t bytes = 0;      // byte length
    std::vector<int64_t> shape;
};

struct DSparkXs2Config {
    uint32_t block_size = 6;
    int32_t noise_token_id = -1;
    uint32_t markov_rank = 256;
    uint32_t num_layers = 0;
    uint32_t num_experts = 0;
    uint32_t num_experts_per_tok = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_heads = 0;
    uint32_t head_dim = 0;
    uint32_t q_lora_rank = 0;
    uint32_t out_group_count = 0;
    uint32_t out_lora_rank = 0;
    uint32_t hc_mult = 4;
    uint32_t sliding_window = 128;
    uint32_t rope_dim = 64;
    uint32_t hc_sinkhorn_iters = 20;
    float rms_eps = 1e-6f;
    float hc_eps = 1e-6f;
    float rope_theta = 10000.0f;
    float routed_scaling_factor = 1.5f;
    float swiglu_limit = 7.0f;
    bool has_full_layers = false;
    std::vector<int32_t> target_layer_ids;
    std::unordered_map<std::string, std::string> raw_config;
};

struct DSparkXs2CpuRingState {
    uint32_t win = 0;
    uint32_t head_dim = 0;
    uint32_t seeded_pos = 0;
    // Per-block sliding window rings: rings[b][(p % win) * head_dim ..]
    std::vector<std::vector<float>> rings;
    void reset(uint32_t n_layers, uint32_t w, uint32_t hd) {
        win = w;
        head_dim = hd;
        seeded_pos = 0;
        rings.assign(n_layers, std::vector<float>(static_cast<size_t>(w) * hd, 0.0f));
    }
};

class DSparkXs2Loader {
public:
    // Accepts either the manifest path (.../dspark-xs2.json) or the binary path
    // (.../dspark-xs2.bin, resolving sibling .json automatically).
    static std::unique_ptr<DSparkXs2Loader> load(const std::string &path);
    // P1-01: Loads directly from pinned H3 verified OS handles for the .json manifest and .bin weights
    // without any pathname reopen!
    static std::unique_ptr<DSparkXs2Loader> load_verified(
        const std::shared_ptr<const q4::check::verified_shard_set> &verified);

    // Maps a dspark-xs2.json dtype string ("F32", "BF16", "F16", "MXFP4", "Q8_0", "Q4_K", ...)
    // to a q4::T_* quant type id, or UINT32_MAX when unknown.
    static uint32_t dtype_to_gguf_type(const std::string &dtype);

    const std::string &json_path() const { return json_path_; }
    const std::string &bin_path() const { return bin_path_; }
    const DSparkXs2Config &config() const { return cfg_; }
    bool has_full_layers() const { return cfg_.has_full_layers; }
    const std::vector<DSparkTensorEntry> &tensors() const { return tensors_; }
    const DSparkTensorEntry *find(const std::string &name) const;
    uint64_t bin_size() const { return bin_size_; }
    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }
    ExternalDrafterSummary summary() const;

    // Reads raw bytes of tensor `name` from dspark-xs2.bin.
    void read_raw(const DSparkTensorEntry &entry, std::vector<uint8_t> &out) const;
    // Reads and decodes tensor `name` to FP32 (supports F32, BF16, F16, MXFP4, Q8_0, and all GGML K/IQ quants).
    void read_f32(const DSparkTensorEntry &entry, std::vector<float> &out) const;

    // Estimates VRAM footprint for DSpark XS2 weights + scratch buffers.
    uint64_t estimate_vram_bytes(uint32_t n_embd) const;

    // Reference CPU full-layer seeding: projects target stream-mean taps [n_rows, n_taps * E]
    // through mtp.0.main_proj + mtp.0.main_norm into every block's sliding window ring at pos0..pos0+n_rows-1.
    void seed_taps_cpu(DSparkXs2CpuRingState &ring, uint32_t pos0, const float *taps, uint32_t n_rows,
                       uint32_t n_taps, uint32_t n_embd, uint32_t sliding_window, uint32_t rope_dim,
                       float rope_theta, float rms_eps) const;

    // Reference CPU full-layer DSpark-XS2 forward pass matching DeepSeek-V4.1-Flash DSparkBlock /
    // DSparkAttention / Markov head / confidence head (used for CPU execution and GPU parity checks).
    uint32_t propose_full_layers_cpu(const DSparkXs2CpuRingState *ring, uint32_t pos0, uint32_t last_token,
                                     uint32_t n_max, float p_min, float cum_min,
                                     const q4::gguf_tensor *target_tok_embd,
                                     const q4::gguf_tensor *target_lm_head,
                                     uint32_t hc_mult, uint32_t sliding_window, uint32_t rope_dim,
                                     float rope_theta, float rms_eps, float hc_eps, uint32_t hc_sinkhorn_iters,
                                     float routed_scaling, float swiglu_limit,
                                     bool sample_drafts, float q_temp_scale, uint64_t rng_seed,
                                     std::vector<int32_t> &tokens_out,
                                     std::vector<float> &conf_out,
                                     std::vector<float> *collapsed_h_out = nullptr) const;

    // Proposes up to n_max draft tokens + confidences from the committed hidden state
    // using loaded DSpark XS2 tensors + target shared embedding / LM head + confidence cutoff.
    uint32_t propose_tokens(const float *hidden_e, uint32_t n_embd, uint32_t last_token,
                            uint32_t n_max, float p_min, float cum_min,
                            const q4::gguf_tensor *target_tok_embd,
                            const q4::gguf_tensor *target_lm_head,
                            std::vector<int32_t> &tokens_out,
                            std::vector<float> &conf_out) const;

    // Extended proposer supporting sampled DSpark drafting (DS4_DSPARK_SAMPLE / DS4_DSPARK_QTEMP)
    // and returning the final hidden state for 2-block DSpark chaining.
    uint32_t propose_tokens_ext(const float *hidden_e, uint32_t n_embd, uint32_t last_token,
                                uint32_t n_max, float p_min, float cum_min,
                                const q4::gguf_tensor *target_tok_embd,
                                const q4::gguf_tensor *target_lm_head,
                                bool sample_drafts, float q_temp_scale, uint64_t rng_seed,
                                std::vector<int32_t> &tokens_out,
                                std::vector<float> &conf_out,
                                std::vector<float> *final_hidden_out = nullptr) const;

private:
    DSparkXs2Loader() = default;
    static std::unique_ptr<DSparkXs2Loader> parse_from_manifest(
        const std::string &jpath, const std::string &bpath,
        const std::string &text, uint64_t bsize);

    std::string json_path_;
    std::string bin_path_;
    DSparkXs2Config cfg_;
    uint64_t bin_size_ = 0;
    uint64_t total_tensor_bytes_ = 0;
    std::vector<DSparkTensorEntry> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::shared_ptr<const q4::check::verified_shard_set> verified_proof_;
    std::shared_ptr<q4::check::verified_os_handle> bin_handle_;
};

// Confidence + cumulative-product drafter cutoff helper matching `--dspark-conf`
// and `MAYA_DS4_DSPARK_CUM` / DFly2 `--draft-floor`.
uint32_t trim_drafts_by_confidence(const float *confidences, uint32_t n_drafts, float per_token_floor,
                                   float cumulative_floor);

// -----------------------------------------------------------------------------
// DS4_DSPARK_VRAM Auto-Yield Policy (ik2 / ds4 DSpark headroom protection)
// -----------------------------------------------------------------------------

struct DSparkVramDecision {
    bool allow_dspark = true;
    bool auto_yielded = false;
    uint64_t required_bytes = 0;
    uint64_t free_vram_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t budget_bytes = 0;
    std::string reason;
};

// Evaluates whether DSpark / DSpark XS2 should load into GPU VRAM or auto-yield to
// preserve target KV-cache headroom. Honors `DS4_DSPARK_VRAM` ("0"/"off", "auto",
// or a MiB/GiB budget like "512", "512M", "2G") when env_override is null.
DSparkVramDecision evaluate_dspark_vram_yield(uint64_t required_bytes, uint64_t free_vram_bytes,
                                              uint64_t reserve_bytes,
                                              const char *env_override = nullptr);

// Opt-in trunk-fit auto-yield policy (MAYA_DS4_DSPARK_AUTO_YIELD):
// When enabled and main trunk routed experts fit less than `threshold` (default 0.60,
// MAYA_DS4_DSPARK_AUTO_YIELD_THRESHOLD) of `trunk_routed_bytes` in `remaining_vram_bytes`
// before DSpark allocates, keeps DSpark routed experts on CPU/RAM (at most `hot_per_block`
// in VRAM, MAYA_DS4_DSPARK_AUTO_YIELD_HOT default 0). An explicit `MAYA_DS4_DRAFT_VRAM`
// or `DS4_DSPARK_VRAM` cap wins over this auto rule.
struct DSparkTrunkAutoYieldDecision {
    bool policy_enabled = false;
    bool explicit_cap_wins = false;
    bool yield_to_cpu = false;
    double trunk_fit_share = 1.0;
    double threshold = 0.60;
    uint32_t max_hot_per_block = 0;
    std::string reason;
};

DSparkTrunkAutoYieldDecision evaluate_dspark_trunk_auto_yield(
    uint64_t trunk_routed_bytes, uint64_t remaining_vram_bytes,
    const char *auto_yield_env = nullptr,
    const char *threshold_env = nullptr,
    const char *hot_env = nullptr,
    const char *explicit_draft_vram_env = nullptr);

// -----------------------------------------------------------------------------
// MAYA_NC_MTP_DRAFT_VOCAB / MAYA_NC_MTP_DRAFT_VOCAB_FILE / MAYA_NC_MTP_DRAFT_VOCAB_DYN
// Short Draft Vocab Cap, Custom Vocabulary File Loading, and Dynamic Ring Extension
// -----------------------------------------------------------------------------

class DraftVocabRemap {
public:
    DraftVocabRemap() = default;

    // Loads an int32_t binary token-ID list (most likely first) from `path`, deduplicating
    // and validating against [0, full_vocab). Stops once `max_entries` unique IDs are loaded
    // (0 means load all valid unique entries in the file). Returns true if at least one valid
    // entry was loaded.
    static bool load_vocab_file(const char *path, uint32_t full_vocab,
                                uint32_t max_entries, std::vector<int32_t> &out_ids);

    // Configures from MAYA_NC_MTP_DRAFT_VOCAB (or env_override if non-null), optional
    // MAYA_NC_MTP_DRAFT_VOCAB_FILE (or file_override if non-null) for custom language/code
    // dictionaries (e.g. Japanese + code 32k vocab), and optional MAYA_NC_MTP_DRAFT_VOCAB_DYN
    // (or dyn_override if non-null) dynamic ring capacity.
    // Values <= 0 or >= full_vocab keep the full vocabulary active.
    void configure_from_env(uint32_t full_vocab,
                            const char *env_override = nullptr,
                            const char *file_override = nullptr,
                            const char *dyn_override = nullptr);

    // Configures an explicit short draft vocabulary cap (and optional short -> full remap table,
    // plus optional dynamic ring slot capacity appended after the base short_vocab entries).
    void configure(uint32_t full_vocab, uint32_t short_vocab,
                   const std::vector<int32_t> *remap = nullptr,
                   uint32_t dynamic_slots = 0);

    void reset();

    bool active() const { return active_; }
    bool has_custom_remap() const { return active_ && !remap_.empty(); }
    uint32_t full_vocab() const { return full_vocab_; }
    uint32_t base_vocab() const { return active_ ? base_vocab_ : full_vocab_; }
    uint32_t dynamic_slots() const { return active_ ? dyn_slots_ : 0u; }
    uint32_t draft_vocab() const { return active_ ? draft_vocab_ : full_vocab_; }
    const std::vector<int32_t> &remap() const { return remap_; }

    // Notes a live prompt/generated token into the dynamic ring slots when not already present
    // in the draft vocabulary. Returns the assigned short slot index in [base_vocab_, draft_vocab_),
    // or -1 if already present, out of range, or dynamic slots are disabled.
    int32_t note_token(int32_t full_id);

    // Remaps a short-vocab token index [0, draft_vocab()) to its full target vocabulary ID.
    // Returns -1 if out of range.
    int32_t to_target_token(int32_t short_id) const;

private:
    bool active_ = false;
    uint32_t full_vocab_ = 0;
    uint32_t base_vocab_ = 0;
    uint32_t dyn_slots_ = 0;
    uint32_t dyn_next_ = 0;
    uint32_t draft_vocab_ = 0;
    std::vector<int32_t> remap_;
    std::vector<uint8_t> present_;
};

}  // namespace maya::draft
