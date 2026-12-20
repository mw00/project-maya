// include/strata/q4lite/q4_manifest.hpp - the Qwen4-35B-A3B (qwen4_moe) config and tensor tables, parsed from the Section 0 manifest of a
// `.strata v1.1` file (Compact / Balanced / Ultra, the MTP sidecar, shard files).  Header only, no GPU.
//
// What the real Compact file says (phaseA-tests/qwen4/core/compact_tensors.txt):
//   * tensor names are the HF ones: model.language_model.layers.N.linear_attn.in_proj_qkv.weight, ... (no per-layer input layernorm: the
//     hyper-connection's hc_norm does the normalising);
//   * Section 1 holds the trunk, Section 2 the pre-knowing blocks (section2_preknowing: name / offset / bytes only, no format / shape);
//   * formats: S8_K, S6_K dense; BF16 (router gate, shared_expert_gate, GDN in_proj_a/b); F32 (norms, conv1d, A_log, dt_bias); U8 / BIN / I16 tables.
#pragma once

#include "strata/ling32/ling32_manifest.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::q4lite {

using ling32::Fmt;
namespace json = ling32::json;

struct Q4Cfg {
    int n_layers = 40, D = 2048, V = 248320;
    int n_head = 16, n_kv = 2, head_dim = 256, rope_dim = 64;          // full attention
    double rope_theta = 1.0e7;
    int gdn_kheads = 16, gdn_vheads = 32, gdn_kdim = 128, gdn_vdim = 128, conv_k = 4;
    int n_exp = 256, top_k = 8, I_moe = 512, I_shared = 512;
    int hc = 4, hc_rank = 256;
    int ix_heads = 4, ix_kv_heads = 1, ix_dim = 128, ix_budget = 2048, ix_group = 4;   // QSA indexer
    int ngram = 3, ngram_heads = 8, ple_dim = 2048, ple_conv_k = 4, split_parts = 128, divisible_by = 512;
    int64_t ngram_vocab_base = 10000000;
    int ngram_seed = 1234;
    std::vector<int> ple_layers;                                         // ple_layer_ids (layer_idx + 1)
    std::vector<uint8_t> is_full;                                        // per layer: 1 = full attention (QSA), 0 = GDN
    float eps = 1e-6f;
    int eos_id = 248044, pad_id = 248044;
    bool norm_topk = true;

    int key_dim() const { return gdn_kheads * gdn_kdim; }                // 2048
    int val_dim() const { return gdn_vheads * gdn_vdim; }                // 4096
    int conv_dim() const { return 2 * key_dim() + val_dim(); }           // 8192
    int q_dim() const { return n_head * head_dim; }                      // 4096
    int kv_dim() const { return n_kv * head_dim; }                       // 512
    int hcD() const { return hc * D; }                                   // 8192
    bool has_ple(int il) const { for (int l : ple_layers) if (l == il + 1) return true; return false; }
};

struct TensorInfo {
    std::string name, fmt_str;
    Fmt fmt = Fmt::Unknown;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;      // relative to the start of its section (1 or 2)
    int64_t rows() const { return shape.size() > 1 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

struct Manifest {
    Q4Cfg cfg;
    std::unordered_map<std::string, TensorInfo> trunk;   // Section 1
    std::unordered_map<std::string, TensorInfo> sec2;    // Section 2 (section2_preknowing)
    std::string tier, model_name, geometry, format, shard_role;
    std::string chat_template, tokenizer_json;
    int n_moe = 0, n_experts_per_layer = 0;
    std::vector<int> hot_expert_ids;                     // MTP sidecar

    const TensorInfo* find(const std::string& n) const { auto it = trunk.find(n); return it == trunk.end() ? nullptr : &it->second; }
    const TensorInfo* find2(const std::string& n) const { auto it = sec2.find(n); return it == sec2.end() ? nullptr : &it->second; }
};

namespace detail {
inline int geti(const json::JVal& o, const char* k, int dflt) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Num) ? (int)v->i() : dflt; }
inline int64_t geti64(const json::JVal& o, const char* k, int64_t dflt) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Num) ? v->i() : dflt; }
inline double getf(const json::JVal& o, const char* k, double dflt) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Num) ? v->f() : dflt; }
inline std::string gets(const json::JVal& o, const char* k) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Str) ? v->s : std::string(); }
inline void load_table(const json::JVal* arr, std::unordered_map<std::string, TensorInfo>& out) {
    if (!arr || arr->t != json::JVal::Arr) return;
    for (const auto& t : arr->a) {
        TensorInfo ti;
        ti.name = t.at("name").str();
        if (const json::JVal* f = t.get("format")) { ti.fmt_str = f->str(); ti.fmt = ling32::fmt_from_string(ti.fmt_str); }
        if (const json::JVal* s = t.get("shape")) for (const auto& d : s->a) ti.shape.push_back(d.i());
        ti.off = (uint64_t)t.at("offset").i();
        ti.bytes = (uint64_t)t.at("bytes").i();
        out[ti.name] = std::move(ti);
    }
}
}  // namespace detail

// False with `err` on a manifest that is not a Qwen4 (qwen4_moe) one.  keep_text: also copy the tokenizer JSON / chat template when present.
inline bool parse_manifest(const std::string& text, Manifest& m, std::string& err, bool keep_text = false) {
    try {
        json::JVal man = json::json_parse(text);
        const json::JVal* cfgv = man.get("config");
        if (cfgv) {
            const json::JVal* mt = cfgv->get("model_type");
            if (!mt || mt->str() != "qwen4_moe") { err = "manifest model_type is not qwen4_moe"; return false; }
            const json::JVal* tc = cfgv->get("text_config");
            if (!tc) { err = "manifest config has no text_config"; return false; }
            Q4Cfg& c = m.cfg;
            c.n_layers = detail::geti(*tc, "num_hidden_layers", c.n_layers);
            c.D = detail::geti(*tc, "hidden_size", c.D);
            c.V = detail::geti(*tc, "vocab_size", c.V);
            c.n_head = detail::geti(*tc, "num_attention_heads", c.n_head);
            c.n_kv = detail::geti(*tc, "num_key_value_heads", c.n_kv);
            c.head_dim = detail::geti(*tc, "head_dim", c.head_dim);
            double prf = detail::getf(*tc, "partial_rotary_factor", 0.25);
            if (const json::JVal* rp = tc->get("rope_parameters")) {
                c.rope_theta = detail::getf(*rp, "rope_theta", c.rope_theta);
                prf = detail::getf(*rp, "partial_rotary_factor", prf);
            }
            c.rope_dim = (int)(c.head_dim * prf);
            c.gdn_kheads = detail::geti(*tc, "linear_num_key_heads", c.gdn_kheads);
            c.gdn_vheads = detail::geti(*tc, "linear_num_value_heads", c.gdn_vheads);
            c.gdn_kdim = detail::geti(*tc, "linear_key_head_dim", c.gdn_kdim);
            c.gdn_vdim = detail::geti(*tc, "linear_value_head_dim", c.gdn_vdim);
            c.conv_k = detail::geti(*tc, "linear_conv_kernel_dim", c.conv_k);
            c.n_exp = detail::geti(*tc, "num_experts", c.n_exp);
            c.top_k = detail::geti(*tc, "num_experts_per_tok", c.top_k);
            c.I_moe = detail::geti(*tc, "moe_intermediate_size", c.I_moe);
            c.I_shared = detail::geti(*tc, "shared_expert_intermediate_size", c.I_shared);
            c.hc = detail::geti(*tc, "hc_count", c.hc);
            c.hc_rank = detail::geti(*tc, "hc_lowrank", c.hc_rank);
            c.ix_heads = detail::geti(*tc, "indexer_n_heads", c.ix_heads);
            c.ix_kv_heads = detail::geti(*tc, "indexer_kv_heads", c.ix_kv_heads);
            c.ix_dim = detail::geti(*tc, "indexer_head_dim", c.ix_dim);
            c.ix_budget = detail::geti(*tc, "indexer_budget", c.ix_budget);
            c.ix_group = detail::geti(*tc, "indexer_compress_ratio", c.ix_group);
            c.ngram = detail::geti(*tc, "ngram_size", c.ngram);
            c.ngram_heads = detail::geti(*tc, "heads_per_ngram", c.ngram_heads);
            c.ple_dim = detail::geti(*tc, "ple_embed_dim", c.ple_dim);
            c.ple_conv_k = detail::geti(*tc, "ple_conv_kernel_size", c.ple_conv_k);
            c.split_parts = detail::geti(*tc, "split_ngram_parts", c.split_parts);
            c.divisible_by = detail::geti(*tc, "make_ngram_vocab_size_divisible_by", c.divisible_by);
            c.ngram_vocab_base = detail::geti64(*tc, "ngram_vocab_size_base", c.ngram_vocab_base);
            c.ngram_seed = detail::geti(*tc, "seed", c.ngram_seed);
            c.eps = (float)detail::getf(*tc, "rms_norm_eps", c.eps);
            c.eos_id = detail::geti(*tc, "eos_token_id", c.eos_id);
            c.pad_id = detail::geti(*tc, "pad_token_id", c.pad_id);
            if (const json::JVal* a = tc->get("ple_layer_ids")) for (const auto& v : a->a) c.ple_layers.push_back((int)v.i());
            c.is_full.assign(c.n_layers, 0);
            if (const json::JVal* lt = tc->get("layer_types"))
                for (size_t i = 0; i < lt->a.size() && i < c.is_full.size(); ++i) c.is_full[i] = lt->a[i].str() == "full_attention";
            else
                for (int i = 0; i < c.n_layers; ++i) c.is_full[i] = ((i + 1) % detail::geti(*tc, "full_attention_interval", 4)) == 0;
        } else if (!man.get("shard_role")) {
            err = "manifest has no config";
            return false;
        }
        m.tier = detail::gets(man, "tier");
        m.model_name = detail::gets(man, "model_name");
        m.geometry = detail::gets(man, "geometry");
        m.format = detail::gets(man, "format");
        m.shard_role = detail::gets(man, "shard_role");
        m.n_moe = m.shard_role.rfind("mtp", 0) == 0 ? 1 : m.cfg.n_layers;   // the MTP sidecar holds the experts of its one layer
        m.n_experts_per_layer = detail::geti(man, "num_experts", m.cfg.n_exp);
        if (const json::JVal* h = man.get("hot_expert_ids")) for (const auto& v : h->a) m.hot_expert_ids.push_back((int)v.i());
        detail::load_table(man.get("trunk_tensors"), m.trunk);
        detail::load_table(man.get("section2_preknowing"), m.sec2);
        if (keep_text) {
            if (const json::JVal* t = man.get("chat_template")) m.chat_template = t->str();
            if (const json::JVal* t = man.get("tokenizer_json")) m.tokenizer_json = t->str();
        }
        if (m.trunk.empty()) { err = "manifest has no trunk_tensors"; return false; }
        return true;
    } catch (const std::exception& e) {
        err = std::string("manifest JSON: ") + e.what();
        return false;
    }
}

}  // namespace strata::q4lite
