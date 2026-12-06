// include/maya/core/layout.hpp - the pack's LAYOUT, resolved by name and checked against the kernels.
//
// `WeightTable` answers "where are the bytes".  This answers "is this the tensor I think it is", and it is
// the layer where a pack and a kernel disagree - which is the failure this project keeps paying for.  Two
// examples, both real:
//
//   * round 194 sized the indexer key store from `indexer.head_count = 4`, which counts QUERY heads.  The
//     cached key is ONE shared head of 128 (`indexer.k_proj` is [2560, 128]), so the term was 4x too big and
//     the error survived a round because it moved in the direction that TIGHTENS the budget.
//   * `docs/semantics.md` and the tensor manifest agree on every dimension here, but nothing CHECKED that a
//     named tensor had the shape the kernel reading it assumes.
//
// So this header does two things: it names the tensors per layer type, and it asserts every shape the
// kernels depend on.  A mismatch is reported with the tensor name, the shape found and the shape required,
// at LOAD time - not as a wrong number inside a GEMV at token 4000.
#pragma once

#include "maya/core/weights.hpp"

#include <cstdint>
#include <string>

#include "maya/core/qwen_variant.hpp"

namespace maya::core {

/// The model's geometry, taken from `docs/semantics.md` and the artifact's own metadata.  Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
/// The defaults come from `qwen_variant.hpp`: the canonical Qwen3.8-Flash-Next geometry, or the
/// Qwen4-35B-A3B variant when this build was configured with MAYA_QWEN_VARIANT_35B.
struct ModelGeometry {
    int64_t n_embd = qwen_geom::n_embd;
    int64_t n_layers = qwen_geom::n_layers;
    int64_t qsa_interval = qwen_geom::qsa_interval;   ///< every 4th layer is full attention

    // GDN (the recurrent layers)
    int64_t ssm_state_size = qwen_geom::ssm_state_size;
    int64_t ssm_k_heads = qwen_geom::ssm_k_heads;
    int64_t ssm_v_heads = qwen_geom::ssm_v_heads;
    int64_t ssm_d_conv = qwen_geom::ssm_d_conv;
    int64_t ssm_conv_channels = qwen_geom::ssm_conv_channels;   ///< 2*state*k_heads + state*v_heads
    int64_t ssm_value_dim = qwen_geom::ssm_value_dim;           ///< state * v_heads

    // QSA (the full-attention layers)
    int64_t n_head = qwen_geom::n_head;
    int64_t n_head_kv = qwen_geom::n_head_kv;
    int64_t head_dim = qwen_geom::head_dim;
    int64_t idx_q_heads = qwen_geom::idx_q_heads;
    int64_t idx_key_dim = qwen_geom::idx_key_dim;

    // gated residual, on every layer
    int64_t hc = qwen_geom::hc;
    int64_t hc_lr = qwen_geom::hc_lr;

    // MoE, on every layer
    int64_t n_expert = qwen_geom::n_expert;
    int64_t n_ff = qwen_geom::n_ff;

    int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and this is the first of the two.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

/// Every shape the kernels depend on, asserted for ONE layer.  Returns false and fills `err` with the first
/// mismatch, naming the tensor, what it has and what is required.
///
/// This is deliberately a separate function from `LayerView`: a caller that only wants the pointers should
/// not pay for the checks, and a caller that wants the checks should get ALL of them rather than the ones
/// its own call site happens to touch.
bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err);

/// `check_layer` over every layer, plus the cross-layer properties: exactly 12 QSA layers at the right
/// indices, every GDN layer having the GDN set and no QSA tensor, and vice versa.  Returns the first failure.
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}  // namespace maya::core
