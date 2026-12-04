// src/core/layout.cpp - the shape checks.  See the header for why this exists.
#include "maya/core/layout.hpp"
#include "maya/artifact/gguf_reader.hpp"
#include "maya/kernels/native_mmvq.hpp"

#include <climits>
#include <cmath>
#include <cstdio>

namespace maya::core {
namespace {

enum class ScalarActivation { None, BothQ8Images, Q8K, WeightDefined };

/// A required 2-D shape.  `ne0` is the CONTIGUOUS axis, matching the manifest and `s_gemv`'s convention
/// (`y[o] = sum_i x[i]*W[i][o]`, row o contiguous of length ne0).
struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    bool qsa_only;
    bool gdn_only;
    ScalarActivation scalar_activation = ScalarActivation::None;
};

/// A required element count and ENGINE FORM for a 1-D tensor.
///
/// `kind` is not decoration.  The engine form of a 1-D tensor is whatever `WeightKind` the loader applied -
/// `F32` copies 4 B/elem, `Bf16InF32` re-rounds to 2 - and a consumer that casts either one to `const float*`
/// reads 2x its length.  **THAT IS NOT HYPOTHETICAL: `ffn_gate_inp_shexp.weight` is BF16, so the arena holds
/// 5120 B for 2560 elements, and `shared_expert` read it as f32.  Every one of the 2560 MoE outputs came out
/// non-finite** - a wrong answer loud enough to notice, which is the lucky version.  Reading 5120 B past the
/// end of a tensor inside a 4.5 GiB arena does not fault, so the same mistake on a tensor followed by
/// plausible bytes would have produced plausible logits.
struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    bool qsa_only;
    bool gdn_only;
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

bool canonical_projection(const WeightRef& w, ScalarActivation activation) {
    const int group = w.group_elems;
    if (!w.resident || !w.data || w.kind != WeightKind::Verbatim ||
        reinterpret_cast<uintptr_t>(w.data) % alignof(float) ||
        w.ne0 <= 0 || w.ne0 > INT_MAX || w.ne1 <= 0 || w.ne1 > INT_MAX ||
        w.elements != w.ne0 * w.ne1 || group <= 0 || (group & (group - 1)) || w.ne0 % group ||
        (w.act_kind != 0 && w.act_kind != 1))
        return false;
    const bool q8k = activation == ScalarActivation::Q8K || w.wants_q8k();
    const int block = q8k || activation == ScalarActivation::BothQ8Images ? 256 : 32;
    if (w.ne0 % block) return false;
    if (w.code_bits == 2) {
        if (q8k || group != 64 || w.code_bias != -1 || w.codebook_iq4nl || w.has_offset) return false;
    } else if ((w.code_bits != 4 && w.code_bits != 8) || group % 16) {
        // The split GEMV uses one scale and offset for each lane's 16 weights.
        return false;
    }
    const uint64_t codes = (uint64_t) w.elements / (8 / w.code_bits);
    const uint64_t scales = (uint64_t) (w.elements / group) * sizeof(float);
    const uint64_t offsets = w.has_offset ? scales : 0;
    return w.codes_bytes == codes && w.scales_bytes == scales && w.offset_bytes == offsets &&
           w.bytes == codes + scales + offsets;
}

bool check_matrices(const WeightTable& t, const ModelGeometry& g, int64_t layer, const ProjectionPath* path,
                    std::string& err) {
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);

    // ---- the 2-D tensor set, per layer family
    const Want2 want2[] = {
        // gated residual, EVERY layer - `gr_read` takes w_down (hc_lr, hc_dim) and w_up (hc_lr, hc_dim)
        // after its own transpose, so the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim].
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, false, false},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, false, false},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, false, false},
        {"ffn_gate_shexp.weight", g.n_embd, g.n_ff, false, false, ScalarActivation::BothQ8Images},
        {"ffn_up_shexp.weight", g.n_embd, g.n_ff, false, false, ScalarActivation::BothQ8Images},
        {"ffn_down_shexp.weight", g.n_ff, g.n_embd, false, false, ScalarActivation::WeightDefined},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, false, true, ScalarActivation::BothQ8Images},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, false, true, ScalarActivation::BothQ8Images},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, false, true, ScalarActivation::BothQ8Images},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, false, true},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, false, true},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, false, true},
        // QSA only
        {"attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, true, false, ScalarActivation::BothQ8Images},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false, ScalarActivation::BothQ8Images},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false, ScalarActivation::BothQ8Images},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, true, false, ScalarActivation::Q8K},
        // THE INDEXER.  `q_proj` is the QUERY count and `k_proj` is the KEY width, and they are different
        // numbers - conflating them is what made the planner's indexer term 4x too big in round 194.
        {"indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, true, false},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, true, false},
    };
    for (const Want2& w : want2) {
        if (path && w.scalar_activation == ScalarActivation::None) continue;
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
        if (!path) continue;
        if (r->native_data || r->native_q8_1 || r->native_type != -1) {
            int block_elements, block_bytes;
            if (!r->native_data || !r->native_q8_1 || !r->quantized() ||
                !maya::kernels::native_mmvq_supported(r->native_type) ||
                !maya::block_geometry(r->native_type, block_elements, block_bytes) ||
                w.ne0 <= 0 || w.ne0 > INT_MAX || w.ne0 % block_elements || w.ne1 <= 0 || w.ne1 > INT_MAX) {
                err = v.name(w.suffix) + ": invalid native projection override";
                return false;
            }
        } else if (!packed_bf16_matrix(*r)) {
            const bool scalar = *path == ProjectionPath::Scalar;
            if (scalar && canonical_projection(*r, w.scalar_activation)) continue;
            err = v.name(w.suffix) + ": expected native projection or resident packed BF16" +
                  (scalar ? " or valid scalar canonical quantized weights" : "") + ", got form " +
                  std::to_string((int) r->kind) + " with " + std::to_string(r->bytes) + " bytes" +
                  (r->resident && r->data ? "" : " (no resident data)");
            return false;
        }
    }
    return true;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err) {
    if (!check_matrices(t, g, layer, nullptr, err)) return false;
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);
    // ---- the 1-D set.  EVERY ONE OF THESE IS `F32` EXCEPT the shared expert's scalar gate, which is BF16 -
    // and that single exception is the one a reader would not guess, so it is written down rather than
    // inferred from the tensor count.
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32, false, false},
        {"ssm_a", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_dt.bias", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_norm.weight", g.ssm_state_size, WeightKind::F32, false, true},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
        {"indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
    };
    for (const Want1& w : want1) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        if (r->kind != w.kind) {
            // The byte count is what makes this a REAL check and not a label: a 4 B/elem tensor holds
            // `elements * 4`, a 2 B/elem one holds `elements * 2`, and a consumer reading it as the wrong one
            // walks off the end.
            const uint64_t want_bytes = (uint64_t) w.elements *
                                        (w.kind == WeightKind::Bf16InF32 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

ModelGeometry ModelGeometry::from_gguf(const GgufFile& file, bool draft) {
    const std::string arch_error = check_architecture(file);
    if (!arch_error.empty()) throw std::runtime_error(arch_error);
    const std::string prefix = "qwen4exp.";
    auto invalid = [&](const char* key) { return std::runtime_error("missing or invalid GGUF field " + prefix + key); };
    auto integer = [&](const char* key, int minimum = 1) -> int64_t {
        const auto* v = file.get(prefix + key);
        if (!v || (v->type != MetaType::U32 && v->type != MetaType::I32) ||
            v->u < uint64_t(minimum) || v->u > INT_MAX) throw invalid(key);
        return static_cast<int64_t>(v->u);
    };
    auto real = [&](const char* key) -> float {
        const auto* v = file.get(prefix + key);
        if (!v || v->type != MetaType::F32 || !std::isfinite(v->f) || v->f <= 0) throw invalid(key);
        return static_cast<float>(v->f);
    };
    ModelGeometry g;
    const auto blocks = integer("block_count");
    const auto nextn = file.get(prefix + "nextn_predict_layers") ? integer("nextn_predict_layers", 0) : 0;
    g.n_layers = blocks - nextn;
    g.n_embd = integer("embedding_length");
    g.qsa_interval = integer("full_attention_interval");
    g.n_head = integer("attention.head_count");
    g.n_head_kv = integer("attention.head_count_kv");
    g.head_dim = integer("attention.key_length");
    g.n_rot = integer("rope.dimension_count");
    g.rope_freq_base = real("rope.freq_base");
    g.norm_eps = real("attention.layer_norm_rms_epsilon");
    g.idx_q_heads = integer("attention.indexer.head_count");
    g.idx_key_dim = integer("attention.indexer.key_length");
    g.idx_top_k = integer("attention.indexer.top_k");
    g.ssm_state_size = integer("ssm.state_size");
    g.ssm_k_heads = integer("ssm.group_count");
    g.ssm_v_heads = integer("ssm.time_step_rank");
    g.ssm_d_conv = integer("ssm.conv_kernel");
    g.ssm_value_dim = integer("ssm.inner_size");
    g.hc = integer("hyper_connection.count");
    g.hc_lr = integer("hyper_connection.low_rank");
    g.n_expert = integer("expert_count");
    g.experts_per_token = integer("expert_used_count");
    g.n_ff = integer("expert_feed_forward_length");
    if (g.n_layers <= 0 || g.n_layers % g.qsa_interval != 0 || g.n_layers < g.qsa_interval)
        throw invalid("block_count");
    if (g.n_head % g.n_head_kv) throw invalid("attention.head_count_kv");
    if (g.head_dim != integer("attention.value_length")) throw invalid("attention.value_length");
    if (g.experts_per_token > g.n_expert) throw invalid("expert_used_count");
    if (g.n_ff != integer("expert_shared_feed_forward_length")) throw invalid("expert_shared_feed_forward_length");
    if (g.ssm_state_size * g.ssm_v_heads != g.ssm_value_dim || g.ssm_v_heads % g.ssm_k_heads)
        throw invalid("ssm.inner_size");
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (g.ssm_conv_channels > INT_MAX || g.hc_dim() > INT_MAX) throw invalid("embedding_length");
    MetaValue ratios;
    if (!file.get_full(prefix + "attention.compress_ratios", ratios) || ratios.type != MetaType::ARRAY ||
        (ratios.elem != MetaType::I32 && ratios.elem != MetaType::U32) ||
        ratios.items.size() != static_cast<size_t>(blocks)) throw invalid("attention.compress_ratios");
    g.idx_block = ratios.items[g.qsa_interval - 1].u;
    if (g.idx_block < 1 || g.idx_block > INT_MAX) throw invalid("attention.compress_ratios");
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (ratios.items[l].u != uint64_t(is_qsa_layer(g, l) ? g.idx_block : 0))
            throw invalid("attention.compress_ratios");
    }
    MetaValue recurrent;
    if (file.get_full(prefix + "attention.recurrent_layers", recurrent)) {
        if (recurrent.type != MetaType::ARRAY || recurrent.elem != MetaType::BOOL ||
            recurrent.items.size() != static_cast<size_t>(blocks)) throw invalid("attention.recurrent_layers");
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (bool(recurrent.items[l].u) == is_qsa_layer(g, l)) throw invalid("attention.recurrent_layers");
    }
    if (!draft) {
        const auto* ple = file.get(prefix + "ple.layers");
        if (!ple || ple->type != MetaType::ARRAY || (ple->elem != MetaType::I32 && ple->elem != MetaType::U32) ||
            ple->count != 1 || ple->items[0].u >= uint64_t(g.n_layers))
            throw invalid("ple.layers");
        g.ple_layer = ple->items[0].u;
    }
    const auto* vocab = file.get("tokenizer.ggml.tokens");
    if (vocab && vocab->type == MetaType::ARRAY && vocab->elem == MetaType::STRING && vocab->count && vocab->count <= INT_MAX)
        g.n_vocab = vocab->count;
    else if (!draft) throw std::runtime_error("missing or invalid GGUF tokenizer.ggml.tokens");
    return g;
}

std::string LayerView::name(const char* suffix) const {
    return "blk." + std::to_string(layer_) + "." + suffix;
}

bool check_projection_backing(const WeightTable& table, const ModelGeometry& g, ProjectionPath path, std::string& err) {
    for (int64_t layer = 0; layer < g.n_layers; ++layer)
        if (!check_matrices(table, g, layer, &path, err)) return false;
    return true;
}

bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    if (layer < 0 || layer >= g.n_layers) {
        err = "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers - 1);
        return false;
    }
    return check_one(table, g, layer, err);
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    int64_t n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, err)) return false;
        if (is_qsa_layer(g, l)) {
            ++n_qsa;
        } else {
            ++n_gdn;
        }
    }
    // The split is derived twice over in `docs/semantics.md` - the interval and an explicit ratio array -
    // and both give 36 GDN and 12 QSA.  Counting them here is the check that the LAYER TYPE PREDICATE and
    // the pack agree, which no per-tensor shape check can see.
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

}  // namespace maya::core
