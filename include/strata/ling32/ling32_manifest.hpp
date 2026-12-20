// include/strata/ling32/ling32_manifest.hpp - the Ling-3.2-Air (bailing_moe_v3) model config, tensor tables and the embedded
// tokenizer / chat template, parsed from the Section 0 manifest of a `.strata v1.1` file.  Header only, no GPU.
//
// What the real file says (checked against Ling-3.2-Air-SQ-96's trunk index, not only against the hand-off pack's prose):
//   * dense layers L0..1 use intermediate_size (6144 on the real file, not the 9216 of pack doc 02);
//   * attention.kv_b_proj.weight is BF16 [8192, 512] (pack doc 02 says S8_K);
//   * Section 1 also carries sq.e8p_tables, sq.resident_fallback and sq.tail_comp, which this engine does not read.
#pragma once

#include "strata/ling32/ling32_json.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ling32 {

enum class Fmt : uint8_t { F32, BF16, F16, U16, I32, I8, S4_K, S5_K, S6_K, S8_K, Unknown, S2_K, S3_K };   // S2_K / S3_K: the MTP sidecar only

inline Fmt fmt_from_string(const std::string& s) {
    if (s == "F32") return Fmt::F32;
    if (s == "BF16") return Fmt::BF16;
    if (s == "F16") return Fmt::F16;
    if (s == "U16") return Fmt::U16;
    if (s == "I32") return Fmt::I32;
    if (s == "I8") return Fmt::I8;
    if (s == "S2_K") return Fmt::S2_K;
    if (s == "S3_K") return Fmt::S3_K;
    if (s == "S4_K") return Fmt::S4_K;
    if (s == "S5_K") return Fmt::S5_K;
    if (s == "S6_K") return Fmt::S6_K;
    if (s == "S8_K") return Fmt::S8_K;
    return Fmt::Unknown;
}
inline bool fmt_is_sk(Fmt f) { return f == Fmt::S2_K || f == Fmt::S3_K || f == Fmt::S4_K || f == Fmt::S5_K || f == Fmt::S6_K || f == Fmt::S8_K; }
inline int fmt_sk_code(Fmt f) { return f == Fmt::S2_K ? 2 : f == Fmt::S3_K ? 3 : f == Fmt::S4_K ? 4 : f == Fmt::S5_K ? 5 : f == Fmt::S6_K ? 6 : f == Fmt::S8_K ? 8 : 0; }
inline int sk_superblock_bytes(int code) { return code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 8 ? 262 : 0; }

struct Cfg {
    int n_layers = 42, first_k_dense = 2, layer_group_size = 6;
    int D = 2560, I_dense = 6144, I_moe = 768, I_shared = 768, V = 157184;
    int H = 32, hd = 128;                                   // KDA heads and head dim (also the MLA head count)
    int kv_lora = 512, nope = 128, rope = 64, vhead = 128;  // MLA
    int n_exp = 512, top_k = 8, n_group = 8, topk_group = 4;
    int conv_k = 4;
    float routed_scale = 2.5f, eps = 1e-6f, kda_lower_bound = -5.0f;
    double rope_theta = 6.0e6;
    std::vector<float> expert_lim, share_lim;               // per layer; 0 = no clamp
    int eos_id = 156895, pad_id = 156892;
    bool kda_safe_gate = true;

    bool is_mla(int il) const { return (il + 1) % layer_group_size == 0; }
    bool is_moe(int il) const { return il >= first_k_dense; }
    int n_moe() const { return n_layers - first_k_dense; }
    int kda_channels() const { return H * hd; }
    int mla_q_dim() const { return H * (nope + rope); }
    int mla_latent_vals() const { return kv_lora + rope; }  // 576 per token and layer
    float routed_limit(int il) const { return il < (int)expert_lim.size() ? expert_lim[il] : 0.0f; }
    float shared_limit(int il) const { return il < (int)share_lim.size() ? share_lim[il] : 0.0f; }
};

struct TensorInfo {
    std::string name;
    Fmt fmt = Fmt::Unknown;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;  // relative to the start of its section (1 or 2)
    int64_t rows() const { return shape.size() > 1 ? shape[0] : 1; }
    int64_t cols() const { return shape.empty() ? 0 : shape.back(); }
    int64_t numel() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
};

struct Manifest {
    Cfg cfg;
    std::unordered_map<std::string, TensorInfo> trunk;  // Section 1
    std::unordered_map<std::string, TensorInfo> sec2;   // Section 2: rank map, lookahead routers, screen head
    std::string chat_template, tokenizer_json, model_type, family;
    int n_moe = 0, n_experts_per_layer = 0;

    const TensorInfo* find(const std::string& n) const { auto it = trunk.find(n); return it == trunk.end() ? nullptr : &it->second; }
    const TensorInfo* find2(const std::string& n) const { auto it = sec2.find(n); return it == sec2.end() ? nullptr : &it->second; }
};

namespace detail {
inline int geti(const json::JVal& o, const char* k, int dflt) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Num) ? (int)v->i() : dflt; }
inline double getf(const json::JVal& o, const char* k, double dflt) { const json::JVal* v = o.get(k); return (v && v->t == json::JVal::Num) ? v->f() : dflt; }
inline void load_table(const json::JVal* arr, std::unordered_map<std::string, TensorInfo>& out) {
    if (!arr || arr->t != json::JVal::Arr) return;
    for (const auto& t : arr->a) {
        TensorInfo ti;
        ti.name = t.at("name").str();
        ti.fmt = fmt_from_string(t.at("format").str());
        for (const auto& d : t.at("shape").a) ti.shape.push_back(d.i());
        ti.off = (uint64_t)t.at("offset").i();
        ti.bytes = (uint64_t)t.at("bytes").i();
        out[ti.name] = std::move(ti);
    }
}
}  // namespace detail

// False with `err` on a manifest that is not a Ling-3.2-Air one.  keep_text: also copy the tokenizer JSON and the chat template (long strings).
inline bool parse_manifest(const std::string& text, Manifest& m, std::string& err, bool keep_text = true) {
    try {
        json::JVal man = json::json_parse(text);
        const json::JVal* cfgv = man.get("config");
        if (!cfgv) { err = "manifest has no config"; return false; }
        const json::JVal* tc = cfgv->get("text_config");
        if (!tc) { err = "manifest config has no text_config"; return false; }
        if (const json::JVal* mt = cfgv->get("model_type")) m.model_type = mt->str();
        if (const json::JVal* sf = man.get("strata_family")) m.family = sf->str();
        Cfg& c = m.cfg;
        c.n_layers = detail::geti(*tc, "num_hidden_layers", c.n_layers);
        c.first_k_dense = detail::geti(*tc, "first_k_dense_replace", c.first_k_dense);
        c.layer_group_size = detail::geti(*tc, "layer_group_size", c.layer_group_size);
        c.D = detail::geti(*tc, "hidden_size", c.D);
        c.I_dense = detail::geti(*tc, "intermediate_size", c.I_dense);
        c.I_moe = detail::geti(*tc, "moe_intermediate_size", c.I_moe);
        c.I_shared = detail::geti(*tc, "moe_shared_expert_intermediate_size", c.I_moe);
        c.V = detail::geti(*tc, "vocab_size", c.V);
        c.H = detail::geti(*tc, "num_attention_heads", c.H);
        c.hd = detail::geti(*tc, "head_dim", c.hd);
        c.kv_lora = detail::geti(*tc, "kv_lora_rank", c.kv_lora);
        c.nope = detail::geti(*tc, "qk_nope_head_dim", c.nope);
        c.rope = detail::geti(*tc, "qk_rope_head_dim", c.rope);
        c.vhead = detail::geti(*tc, "v_head_dim", c.vhead);
        c.n_exp = detail::geti(*tc, "num_experts", c.n_exp);
        c.top_k = detail::geti(*tc, "num_experts_per_tok", c.top_k);
        c.n_group = detail::geti(*tc, "n_group", c.n_group);
        c.topk_group = detail::geti(*tc, "topk_group", c.topk_group);
        c.conv_k = detail::geti(*tc, "short_conv_kernel_size", c.conv_k);
        c.routed_scale = (float)detail::getf(*tc, "routed_scaling_factor", c.routed_scale);
        c.eps = (float)detail::getf(*tc, "rms_norm_eps", c.eps);
        c.rope_theta = detail::getf(*tc, "rope_theta", c.rope_theta);
        c.kda_lower_bound = (float)detail::getf(*tc, "kda_lower_bound", c.kda_lower_bound);
        c.eos_id = detail::geti(*tc, "eos_token_id", c.eos_id);
        c.pad_id = detail::geti(*tc, "pad_token_id", c.pad_id);
        if (const json::JVal* sg = tc->get("kda_safe_gate")) c.kda_safe_gate = sg->b;
        c.expert_lim.assign(c.n_layers, 0.0f);
        c.share_lim.assign(c.n_layers, 0.0f);
        if (const json::JVal* a = tc->get("expert_swiglu_limit_list"))
            for (size_t i = 0; i < a->a.size() && i < c.expert_lim.size(); ++i) c.expert_lim[i] = (float)a->a[i].f();
        if (const json::JVal* a = tc->get("share_expert_swiglu_limit_list"))
            for (size_t i = 0; i < a->a.size() && i < c.share_lim.size(); ++i) c.share_lim[i] = (float)a->a[i].f();
        m.n_moe = detail::geti(man, "n_moe_layers", c.n_moe());
        m.n_experts_per_layer = detail::geti(man, "n_experts_per_layer", c.n_exp);
        detail::load_table(man.get("trunk_tensors"), m.trunk);
        detail::load_table(man.get("section2_tensors"), m.sec2);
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

}  // namespace strata::ling32
