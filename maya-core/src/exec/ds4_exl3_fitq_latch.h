// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// ds4_exl3_fitq_latch.h - Shared-core H41m2 primitives:
//   1. Ds4Exl3Spec / Ds4Exl3MixedBatch: DS4 2.9 bpw heterogeneous/mixed bit-width
//      EXL3 + GGUF dense projection batch dispatch (T == 1 GEMV and T > 1 GEMM).
//   2. Explicit clean FITQ refusal for non-Qwen4MoE plug-in modules (preserving
//      Qwen4MoE FITQ support untouched).
//   3. FirstFaultLatch: thread-safe, lock-free fast-path first-fault capture with
//      layer_idx, chunk_idx, token_offset, n_tokens, seq_slot, stage, op_name,
//      error_code, and detail that cannot be overwritten by cascading faults.
#pragma once

#include "gpu/q4a_mm.h"
#include "q4_dev.h"
#include "q4_gguf.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::exec {

// ============================================================================
// 1. Thread-safe FirstFaultLatch with structured layer/chunk execution context
// ============================================================================

enum class FaultCode : int32_t {
    None            = 0,
    NonFinite       = 1,
    BoundsError     = 2,
    BackendError    = 3,
    FitqUnsupported = 4,
    Exl3Invalid     = 5,
    ShapeMismatch   = 6,
    RuntimeError    = 7,
};

const char *fault_code_name(FaultCode code) noexcept;

struct ExecutionContext {
    int32_t     layer_idx    = -1;
    int32_t     chunk_idx    = -1;
    uint32_t    token_offset = 0;
    uint32_t    n_tokens     = 0;
    uint32_t    seq_slot     = 0;
    std::string stage;
    std::string op_name;
};

struct FaultRecord {
    bool        latched      = false;
    int32_t     layer_idx    = -1;
    int32_t     chunk_idx    = -1;
    uint32_t    token_offset = 0;
    uint32_t    n_tokens     = 0;
    uint32_t    seq_slot     = 0;
    std::string stage;
    std::string op_name;
    int32_t     error_code   = 0;
    std::string detail;
    uint64_t    total_faults = 0;

    std::string format() const;
};

class FirstFaultLatch {
public:
    FirstFaultLatch() = default;
    FirstFaultLatch(const FirstFaultLatch &) = delete;
    FirstFaultLatch &operator=(const FirstFaultLatch &) = delete;

    // Captures the first fault atomically. Returns true iff this call latched
    // the first fault; returns false on any subsequent cascading fault without
    // modifying the stored first FaultRecord.
    bool record(const FaultRecord &rec);
    bool record(const ExecutionContext &ctx, FaultCode code, const std::string &detail);
    bool record(int32_t layer_idx, int32_t chunk_idx, uint32_t token_offset, uint32_t n_tokens,
                uint32_t seq_slot, const std::string &stage, const std::string &op_name,
                int32_t error_code, const std::string &detail);

    bool        has_fault() const noexcept;
    uint64_t    total_faults() const noexcept;
    FaultRecord snapshot() const;
    std::string format() const;

    // Resets the latch cleanly at request/run boundaries.
    void reset();

private:
    std::atomic<bool>     tripped_{false};
    std::atomic<uint64_t> total_faults_{0};
    mutable std::mutex    mu_;
    FaultRecord           first_{};
};

// Classifies an exception message into a FaultCode when latching caught errors.
FaultCode classify_fault_message(const std::string &msg) noexcept;

// ============================================================================
// 2. Explicit clean FITQ refusal for non-Qwen4MoE plug-in modules
// ============================================================================

struct FitqRefusalCheck {
    bool        allowed        = true;
    bool        detected       = false;
    std::string module_id;
    std::string offending_item;
    std::string reason;
    std::string message;
};

// Returns true iff the named module supports FITQ weights (only "qwen4moe").
bool module_supports_fitq(const std::string &module_id);
bool is_fitq_filename(const std::string &path);
bool is_fitq_tensor_name(const std::string &name);
bool is_fitq_metadata_kv(const q4::gguf_kv &kv);

FitqRefusalCheck check_fitq_tensor(const std::string &module_id, const q4::gguf_tensor &tensor);
FitqRefusalCheck check_fitq_policy(const std::string &module_id, const q4::gguf_model_file &file);

// Throws q4::error with an actionable message when FITQ is unsupported for module_id.
void enforce_fitq_tensor(const std::string &module_id, const q4::gguf_tensor &tensor);
void enforce_fitq_policy(const std::string &module_id, const q4::gguf_model_file &file);

// ============================================================================
// 3. DS4 EXL3 2.9 bpw specification & heterogeneous mixed dense batch dispatch
// ============================================================================

enum class Ds4DenseWeightKind : uint8_t {
    Gguf = 0,
    Exl3 = 1,
};

struct Ds4Exl3TensorSpec {
    std::string          name;
    int32_t              layer_idx    = -1;
    uint32_t             n_out        = 0;
    uint32_t             n_in         = 0;       // must be a positive multiple of 256
    uint32_t             bits_x2      = 6u;      // 3,4,5,6,7,8,10,12,16 (1.5..8.0 bpw)
    bool                 has_hadamard = false;
    bool                 is_moe       = false;
    std::vector<uint8_t> packed_bytes;           // optional host EXL3 payload

    size_t expected_bytes() const noexcept;
    double bpw() const noexcept { return 0.5 * static_cast<double>(bits_x2); }
    void   validate() const;
};

struct Ds4Exl3Spec {
    double                                  target_bpw = 2.9;
    std::vector<Ds4Exl3TensorSpec>          tensors;
    std::unordered_map<std::string, size_t> index_by_name;

    void                     clear();
    void                     add_tensor(Ds4Exl3TensorSpec spec);
    const Ds4Exl3TensorSpec *find(const std::string &name) const;
    bool                     empty() const noexcept { return tensors.empty(); }
    size_t                   size() const noexcept { return tensors.size(); }
    double                   effective_bpw() const noexcept;
    bool                     is_heterogeneous() const noexcept;
    void                     validate_all() const;

    // Builds a canonical heterogeneous DS4 2.9 bpw layout across attention,
    // shared experts, and routed experts (mixing 2.5/3.0/3.5/4.0/6.0 bpw).
    static Ds4Exl3Spec make_ds4_2p9bpw_profile(uint32_t n_layer, uint32_t n_embd, uint32_t q_lora_rank,
                                               uint32_t kv_lora_rank, uint32_t n_head, uint32_t n_ff,
                                               uint32_t n_expert);

    // Parses optional DS4 EXL3 k_map / target_bpw metadata from a GGUF file.
    // Returns true if EXL3 metadata was found and populated.
    static bool parse_from_gguf_metadata(const q4::gguf_model_file &file, Ds4Exl3Spec &out);
};

struct Ds4MixedBatchItem {
    Ds4DenseWeightKind kind         = Ds4DenseWeightKind::Gguf;
    std::string        name;
    uint32_t           n_out        = 0;
    uint32_t           n_in         = 0;
    float             *d_y          = nullptr;
    int32_t            epi          = q4_epi_none;
    float              alpha        = 1.0f;
    const float       *col_scale    = nullptr;

    // GGUF dense weight descriptor (used when kind == Gguf).
    q4_wdesc           gguf_w{};

    // EXL3 device weight descriptor (used when kind == Exl3).
    const uint8_t     *d_exl3       = nullptr;
    uint32_t           bits_x2      = 8u;
    bool               has_hadamard = false;
};

struct Ds4MixedBatchStats {
    uint32_t total_items             = 0;
    uint32_t exl3_items              = 0;
    uint32_t gguf_items              = 0;
    uint32_t exl3_launches           = 0;
    uint32_t gguf_launches           = 0;
    uint32_t distinct_exl3_bitwidths = 0;
};

class Ds4Exl3MixedBatch {
public:
    void clear();
    void reserve(size_t n);

    void add_exl3(const std::string &name, const uint8_t *d_exl3, uint32_t n_out, uint32_t n_in,
                  uint32_t bits_x2, bool has_hadamard, float *d_y, int32_t epi = q4_epi_none,
                  float alpha = 1.0f);

    void add_gguf(const std::string &name, const q4_wdesc &w, float *d_y,
                  int32_t epi = q4_epi_none, float alpha = 1.0f, const float *col_scale = nullptr);

    size_t size() const noexcept { return items_.size(); }
    bool   empty() const noexcept { return items_.empty(); }
    bool   has_exl3() const noexcept;
    bool   is_mixed() const noexcept;

    const std::vector<Ds4MixedBatchItem> &items() const noexcept { return items_; }

    void validate(const float *d_x, uint32_t T) const;

    // Dispatches all items sharing input d_x[T, n_in] on GPU through ops.
    // Supports T == 1 (GEMV) and T > 1 (batched GEMM), mixing distinct EXL3
    // bit-widths with GGUF dense tensors cleanly without host syncs or leaks.
    Ds4MixedBatchStats execute(q4_dev_ops &ops, const q4_launch &launch, const float *d_x, uint32_t T,
                               bool repeatable, bool ds4_exact_prefill_t32 = true,
                               FirstFaultLatch *latch = nullptr,
                               const ExecutionContext *ctx = nullptr) const;

private:
    std::vector<Ds4MixedBatchItem> items_;
};

// Exact FP64 host reference helpers for verifying GPU mixed-bpw EXL3 + dense batches.
void exl3_gemm_fp64_ref(const uint8_t *w_packed, const float *x, float *y,
                        uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2);

void f32_gemm_fp64_ref(const float *w_rowmajor, const float *x, float *y,
                       uint32_t T, uint32_t n_out, uint32_t n_in);

}  // namespace maya::exec
