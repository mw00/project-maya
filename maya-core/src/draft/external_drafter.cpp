// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Phase B / H23: External Drafters loader, metadata validator, TP shadow-KV streamer,
// DFly2.1 shared-head execution, DSpark XS2 VRAM auto-yield, short draft vocab remapping,
// and reference execution for DFly2/DFly2.1, DSpark XS2 (dspark-xs2.bin), and DFlash2.

#include "src/draft/external_drafter.h"

#include "q4_quant.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace maya::draft {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ends_with(const std::string &s, const std::string &suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

void rms_norm_vec(const float *x, const float *w, uint32_t n, float eps, float *out) {
    double sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(n)) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

void decode_vec_f32(const q4::gguf_tensor *t, std::vector<float> &out) {
    if (!t) throw q4::error("external_drafter: null tensor");
    int64_t n = 1;
    for (uint32_t d = 0; d < t->n_dims; ++d) n *= t->ne[d];
    out.resize(static_cast<size_t>(n));
    if (t->type == q4::T_F32) {
        std::memcpy(out.data(), t->data, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const int64_t row_elems = t->ne[0];
    const int64_t n_rows = n / row_elems;
    const size_t rb = q4::row_bytes(t->type, row_elems);
    for (int64_t r = 0; r < n_rows; ++r) {
        q4::dequantize_row(t->type, t->data + static_cast<size_t>(r) * rb, out.data() + r * row_elems, row_elems);
    }
}

void matvec_gguf(const q4::gguf_tensor *w, const float *x, float *y) {
    if (!w || w->n_dims != 2) throw q4::error("external_drafter: expected 2D matrix weight");
    const int64_t n_in = w->ne[0];
    const int64_t n_out = w->ne[1];
    const size_t rb = q4::row_bytes(w->type, n_in);
    std::vector<float> row(static_cast<size_t>(n_in));
    for (int64_t o = 0; o < n_out; ++o) {
        const float *rw = nullptr;
        if (w->type == q4::T_F32) {
            rw = reinterpret_cast<const float *>(w->data + static_cast<size_t>(o) * rb);
        } else {
            q4::dequantize_row(w->type, w->data + static_cast<size_t>(o) * rb, row.data(), n_in);
            rw = row.data();
        }
        double acc = 0.0;
        for (int64_t i = 0; i < n_in; ++i) acc += static_cast<double>(rw[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(acc);
    }
}

// Minimal strict JSON parser for dspark-xs2.json (no external dependency).
struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, std::unique_ptr<JsonVal>> obj;

    JsonVal() = default;
    JsonVal(const JsonVal &) = delete;
    JsonVal &operator=(const JsonVal &) = delete;
    JsonVal(JsonVal &&) = default;
    JsonVal &operator=(JsonVal &&) = default;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string &s) : s_(s) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) throw q4::error("dspark-xs2.json: trailing characters after root JSON object");
        return v;
    }

private:
    const std::string &s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    char get() {
        if (pos_ >= s_.size()) throw q4::error("dspark-xs2.json: unexpected end of file");
        return s_[pos_++];
    }

    void expect(char ch) {
        skip_ws();
        if (get() != ch) {
            throw q4::error(std::string("dspark-xs2.json: expected '") + ch + "'");
        }
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw q4::error("dspark-xs2.json: unterminated string");
    }

    JsonVal parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') {
            get();
            JsonVal v;
            v.type = JsonVal::Object;
            skip_ws();
            if (peek() == '}') {
                get();
                return v;
            }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                expect(':');
                v.obj.emplace(std::move(k), std::make_unique<JsonVal>(parse_value()));
                skip_ws();
                if (peek() == ',') {
                    get();
                    continue;
                }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            get();
            JsonVal v;
            v.type = JsonVal::Array;
            skip_ws();
            if (peek() == ']') {
                get();
                return v;
            }
            for (;;) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (peek() == ',') {
                    get();
                    continue;
                }
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::String;
            v.str = parse_string();
            return v;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            JsonVal v;
            v.type = JsonVal::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            JsonVal v;
            v.type = JsonVal::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonVal{};
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            const size_t start = pos_;
            if (c == '-') ++pos_;
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' || s_[pos_] == 'e' ||
                    s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            JsonVal v;
            v.type = JsonVal::Number;
            v.num = std::stod(s_.substr(start, pos_ - start));
            return v;
        }
        throw q4::error("dspark-xs2.json: invalid JSON token");
    }
};

}  // namespace

const char *external_drafter_kind_name(ExternalDrafterKind k) {
    switch (k) {
        case ExternalDrafterKind::DFly2: return "dfly2";
        case ExternalDrafterKind::DSparkXs2: return "dspark-xs2";
        case ExternalDrafterKind::DSparkGguf: return "dspark-gguf";
        case ExternalDrafterKind::DFlash2: return "dflash2";
        case ExternalDrafterKind::MtpGguf: return "mtp-gguf";
        case ExternalDrafterKind::Unknown: return "unknown";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------
// TPShadowKvStreamer
// -----------------------------------------------------------------------------

void TPShadowKvStreamer::configure(const std::vector<int32_t> &target_layers, uint32_t max_ctx, uint32_t row_bytes) {
    if (target_layers.empty() || max_ctx == 0 || row_bytes == 0) {
        throw q4::error("TPShadowKvStreamer: invalid configuration (empty layers or zero ctx/row_bytes)");
    }
    target_layers_ = target_layers;
    max_ctx_ = max_ctx;
    row_bytes_ = row_bytes;
    const uint64_t total = static_cast<uint64_t>(target_layers.size()) * max_ctx * row_bytes;
    storage_.assign(static_cast<size_t>(total), 0u);
    lens_.assign(target_layers.size(), 0u);
    streamed_rows_ = 0;
    rollbacks_ = 0;
}

uint32_t TPShadowKvStreamer::committed_len(uint32_t layer_slot) const {
    if (layer_slot >= lens_.size()) throw q4::error("TPShadowKvStreamer: layer_slot out of range");
    return lens_[layer_slot];
}

int32_t TPShadowKvStreamer::slot_for_target_layer(int32_t target_layer) const {
    for (size_t i = 0; i < target_layers_.size(); ++i) {
        if (target_layers_[i] == target_layer) return static_cast<int32_t>(i);
    }
    return -1;
}

void TPShadowKvStreamer::stream_write(uint32_t layer_slot, uint32_t pos, const uint8_t *src_rows, uint32_t n_rows) {
    if (layer_slot >= target_layers_.size()) throw q4::error("TPShadowKvStreamer: layer_slot out of range");
    if (n_rows == 0) return;
    if (!src_rows) throw q4::error("TPShadowKvStreamer: null src_rows");
    if (static_cast<uint64_t>(pos) + n_rows > max_ctx_) {
        throw q4::error("TPShadowKvStreamer: write exceeds configured max_ctx");
    }
    const size_t layer_stride = static_cast<size_t>(max_ctx_) * row_bytes_;
    uint8_t *dst = storage_.data() + static_cast<size_t>(layer_slot) * layer_stride +
                   static_cast<size_t>(pos) * row_bytes_;
    std::memcpy(dst, src_rows, static_cast<size_t>(n_rows) * row_bytes_);
    lens_[layer_slot] = std::max(lens_[layer_slot], pos + n_rows);
    streamed_rows_ += n_rows;
}

const uint8_t *TPShadowKvStreamer::shadow_row(uint32_t layer_slot, uint32_t pos) const {
    if (layer_slot >= target_layers_.size()) throw q4::error("TPShadowKvStreamer: layer_slot out of range");
    if (pos >= lens_[layer_slot]) throw q4::error("TPShadowKvStreamer: pos beyond committed shadow KV length");
    const size_t layer_stride = static_cast<size_t>(max_ctx_) * row_bytes_;
    return storage_.data() + static_cast<size_t>(layer_slot) * layer_stride + static_cast<size_t>(pos) * row_bytes_;
}

void TPShadowKvStreamer::rollback(uint32_t new_len) {
    for (uint32_t &len : lens_) {
        if (new_len < len) len = new_len;
    }
    ++rollbacks_;
}

void TPShadowKvStreamer::reset() {
    std::fill(lens_.begin(), lens_.end(), 0u);
}

// -----------------------------------------------------------------------------
// DFly2Loader
// -----------------------------------------------------------------------------

std::unique_ptr<DFly2Loader> DFly2Loader::load(const std::string &path) {
    return load_from_opened(q4::gguf_model_file::open(path));
}

std::unique_ptr<DFly2Loader> DFly2Loader::load_from_opened(std::unique_ptr<q4::gguf_model_file> file) {
    if (!file) throw q4::error("DFly2Loader::load_from_opened: null gguf_model_file");
    std::unique_ptr<DFly2Loader> out(new DFly2Loader());
    out->path_ = file->path();
    out->file_ = std::move(file);
    const std::string &path = out->path_;
    const q4::gguf_model_file &f = *out->file_;

    std::string arch;
    if (!f.get("general.architecture", arch) || arch != "hy_v4_flash_dfly") {
        throw q4::error(path + ": expected general.architecture == \"hy_v4_flash_dfly\", got \"" + arch + "\"");
    }
    std::string gtype;
    if (f.get("general.type", gtype) && gtype != "drafter") {
        throw q4::error(path + ": expected general.type == \"drafter\", got \"" + gtype + "\"");
    }

    DFly2Spec &s = out->spec_;
    f.get("general.name", s.name);

    auto req_u32 = [&](const char *key) -> uint32_t {
        uint32_t v = 0;
        if (!f.get(key, v) || v == 0) throw q4::error(path + ": missing or zero key " + key);
        return v;
    };
    s.n_layers = req_u32("hy_v4_flash_dfly.block_count");
    s.n_embd = req_u32("hy_v4_flash_dfly.embedding_length");
    s.n_ff = req_u32("hy_v4_flash_dfly.feed_forward_length");
    s.n_heads = req_u32("hy_v4_flash_dfly.attention.head_count");
    s.q_lora_rank = req_u32("hy_v4_flash_dfly.attention.q_lora_rank");
    s.kv_lora_rank = req_u32("hy_v4_flash_dfly.attention.kv_lora_rank");
    if (!f.get("hy_v4_flash_dfly.attention.key_length_mla", s.key_length_mla) || s.key_length_mla == 0) {
        const q4::gguf_tensor *qb = f.tensor("model.dfly_layers.0.self_attn.q_b_proj.weight");
        if (!qb || qb->n_dims != 2 || qb->ne[1] <= 0 ||
            (qb->ne[1] % static_cast<int64_t>(s.n_heads)) != 0) {
            throw q4::error(path + ": missing or zero key hy_v4_flash_dfly.attention.key_length_mla");
        }
        s.key_length_mla = static_cast<uint32_t>(qb->ne[1] / static_cast<int64_t>(s.n_heads));
    }
    if (!f.get("hy_v4_flash_dfly.attention.value_length_mla", s.value_length_mla) || s.value_length_mla == 0) {
        const q4::gguf_tensor *lg = f.tensor("model.dfly_layers.0.self_attn.linear_gate.weight");
        const q4::gguf_tensor *op = f.tensor("model.dfly_layers.0.self_attn.o_proj.weight");
        int64_t h_vm = 0;
        if (lg && lg->n_dims == 2 && lg->ne[1] > 0) {
            h_vm = lg->ne[1];
        } else if (op && op->n_dims == 2 && op->ne[0] > 0) {
            h_vm = op->ne[0];
        }
        if (h_vm <= 0 || (h_vm % static_cast<int64_t>(s.n_heads)) != 0) {
            throw q4::error(path + ": missing or zero key hy_v4_flash_dfly.attention.value_length_mla");
        }
        s.value_length_mla = static_cast<uint32_t>(h_vm / static_cast<int64_t>(s.n_heads));
    }
    f.get("hy_v4_flash_dfly.attention.layer_norm_rms_epsilon", s.rms_eps);
    f.get("hy_v4_flash_dfly.mask_token_id", s.mask_token_id);
    f.get("hy_v4_flash_dfly.num_speculative_tokens", s.num_speculative_tokens);
    f.get("hy_v4_flash_dfly.mtp_fusion", s.mtp_fusion);
    s.fuse012 = (s.mtp_fusion == "fuse012");
    f.get("hy_v4_flash_dfly.hidden_correction", s.hidden_correction);
    f.get("hy_v4_flash_dfly.logit_correction", s.logit_correction);
    f.get("hy_v4_flash_dfly.logit_correction_rank", s.logit_correction_rank);
    f.get("hy_v4_flash_dfly.logit_correction_intermediate_size", s.logit_correction_intermediate);
    f.get("hy_v4_flash_dfly.logit_correction_num_slots", s.logit_correction_slots);
    f.get("hy_v4_flash_dfly.sample_from_anchor", s.sample_from_anchor);
    f.get("hy_v4_flash_dfly.has_own_lm_head", s.has_own_lm_head);
    f.get("hy_v4_flash_dfly.confidence_head", s.confidence_head);
    f.get("hy_v4_flash_dfly.confidence_head_with_lc", s.confidence_head_with_lc);

    if (!f.get_arr("hy_v4_flash_dfly.target_kv_layers", s.target_kv_layers) ||
        s.target_kv_layers.size() != s.n_layers) {
        throw q4::error(path + ": hy_v4_flash_dfly.target_kv_layers missing or count mismatch");
    }
    f.get_arr("hy_v4_flash_dfly.target_index_layers", s.target_index_layers);

    auto req_tensor = [&](const std::string &name, std::initializer_list<int64_t> shape) -> const q4::gguf_tensor * {
        const q4::gguf_tensor *t = f.tensor(name);
        if (!t) throw q4::error(path + ": missing tensor " + name);
        if (t->n_dims != shape.size()) {
            throw q4::error(path + ": tensor " + name + " has wrong rank");
        }
        size_t d = 0;
        for (int64_t dim : shape) {
            if (dim > 0 && t->ne[d] != dim) {
                throw q4::error(path + ": tensor " + name + " shape mismatch at dim " + std::to_string(d));
            }
            ++d;
        }
        if (!q4::quant_can_dequantize(t->type)) {
            throw q4::error(path + ": unsupported quant type on tensor " + name);
        }
        return t;
    };

    const int64_t E = s.n_embd;
    const int64_t F = s.n_ff;
    const int64_t H = s.n_heads;
    const int64_t QL = s.q_lora_rank;
    const int64_t KL = s.kv_lora_rank;
    const int64_t KM = s.key_length_mla;
    const int64_t VM = s.value_length_mla;

    out->layers_.resize(s.n_layers);
    for (uint32_t i = 0; i < s.n_layers; ++i) {
        DFly2LayerTensors &L = out->layers_[i];
        const std::string p = "model.dfly_layers." + std::to_string(i) + ".";
        const std::string a = p + "self_attn.";
        L.input_layernorm = req_tensor(p + "input_layernorm.weight", {E});
        L.post_attention_layernorm = req_tensor(p + "post_attention_layernorm.weight", {E});
        L.post_proj_norm = req_tensor(a + "post_proj_norm.weight", {E});
        L.q_a_layernorm = req_tensor(a + "q_a_layernorm.weight", {QL});
        L.kv_a_layernorm = req_tensor(a + "kv_a_layernorm.weight", {KL});
        L.learnable_sink = req_tensor(a + "learnable_sink_param", {H});
        L.q_a_proj = req_tensor(a + "q_a_proj.weight", {E, QL});
        L.q_b_proj = req_tensor(a + "q_b_proj.weight", {QL, H * KM});
        L.kv_a_proj = req_tensor(a + "kv_a_proj_with_mqa.weight", {E, 0});
        L.kv_b_proj = req_tensor(a + "kv_b_proj.weight", {KL, 0});
        L.linear_gate = req_tensor(a + "linear_gate.weight", {E, H * VM});
        L.o_proj = req_tensor(a + "o_proj.weight", {H * VM, E});
        L.mlp_gate = req_tensor(p + "mlp.gate_proj.weight", {E, F});
        L.mlp_up = req_tensor(p + "mlp.up_proj.weight", {E, F});
        L.mlp_down = req_tensor(p + "mlp.down_proj.weight", {F, E});
    }

    const std::string top = "model.dfly_layers.";
    out->final_norm_ = req_tensor(top + "final_norm.weight", {E});
    if (s.has_own_lm_head) {
        out->lm_head_ = req_tensor(top + "lm_head.weight", {E, 0});
        if (out->lm_head_->ne[1] <= 0) {
            throw q4::error(path + ": lm_head.weight must have positive vocab dimension");
        }
        s.n_vocab = static_cast<uint32_t>(out->lm_head_->ne[1]);
    }
    out->fusion_eh_proj_ = req_tensor(top + "mtp_fusion.eh_proj.weight", {2 * E, E});
    out->fusion_enorm_ = req_tensor(top + "mtp_fusion.enorm.weight", {E});
    out->fusion_hnorm_ = req_tensor(top + "mtp_fusion.hnorm.weight", {E});
    out->fusion_gate_[0] = req_tensor(top + "mtp_fusion.gate", {E});
    if (s.fuse012) {
        out->fusion_gate_[1] = req_tensor(top + "mtp_fusion.gate1", {E});
        out->fusion_gate_[2] = req_tensor(top + "mtp_fusion.gate2", {E});
    }
    if (s.logit_correction) {
        const int64_t R = s.logit_correction_rank;
        int64_t I = s.logit_correction_intermediate;
        if (I == 0) {
            const q4::gguf_tensor *gp = f.tensor(top + "logit_correction.gate_proj.weight");
            I = (gp && gp->n_dims == 2 && gp->ne[1] > 0) ? gp->ne[1] : E;
            s.logit_correction_intermediate = static_cast<uint32_t>(I);
        }
        const int64_t SL = s.logit_correction_slots ? s.logit_correction_slots : s.num_speculative_tokens;
        out->lc_hidden_norm_ = req_tensor(top + "logit_correction.hidden_norm.weight", {E});
        out->lc_embed_norm_ = req_tensor(top + "logit_correction.embed_norm.weight", {E});
        out->lc_gate_proj_ = req_tensor(top + "logit_correction.gate_proj.weight", {2 * E, I});
        out->lc_up_proj_ = req_tensor(top + "logit_correction.up_proj.weight", {2 * E, I});
        out->lc_down_proj_ = req_tensor(top + "logit_correction.down_proj.weight", {I, R});
        out->lc_out_proj_ = req_tensor(top + "logit_correction.out_proj.weight", {R, s.n_vocab ? (int64_t) s.n_vocab : 0});
        if (s.n_vocab == 0) s.n_vocab = static_cast<uint32_t>(out->lc_out_proj_->ne[1]);
        out->lc_slot_scale_ = req_tensor(top + "logit_correction.slot_scale", {SL});
    }
    if (s.confidence_head) {
        const int64_t cin = E + (s.confidence_head_with_lc ? static_cast<int64_t>(s.logit_correction_rank) : 0);
        out->conf_weight_ = req_tensor(top + "confidence_head.proj.weight", {cin, 1});
        out->conf_bias_ = req_tensor(top + "confidence_head.proj.bias", {1});
    }

    uint64_t total_b = 0;
    for (const auto &t : f.tensors()) total_b += t.nbytes;
    out->weight_bytes_ = total_b;
    return out;
}

ExternalDrafterSummary DFly2Loader::summary() const {
    ExternalDrafterSummary s;
    s.kind = ExternalDrafterKind::DFly2;
    s.path = path_;
    s.architecture = "hy_v4_flash_dfly";
    s.name = spec_.name;
    s.n_layers = spec_.n_layers;
    s.n_embd = spec_.n_embd;
    s.n_ff = spec_.n_ff;
    s.n_heads = spec_.n_heads;
    s.max_draft_tokens = spec_.num_speculative_tokens;
    s.n_tensors = static_cast<uint32_t>(file_->tensors().size());
    s.weight_bytes = weight_bytes_;
    s.has_fuse012 = spec_.fuse012;
    s.has_logit_correction = spec_.logit_correction;
    s.has_confidence_head = spec_.confidence_head;
    s.has_own_lm_head = spec_.has_own_lm_head;
    s.target_layers = spec_.target_kv_layers;
    return s;
}

uint64_t DFly2Loader::estimate_vram_bytes(uint32_t max_ctx, uint32_t kv_row_bytes, bool tp_shadow) const {
    const uint64_t sh = tp_shadow ? static_cast<uint64_t>(spec_.n_layers) * max_ctx * kv_row_bytes : 0ull;
    const uint64_t scratch = static_cast<uint64_t>(spec_.num_speculative_tokens + 1) *
                             (static_cast<uint64_t>(spec_.n_embd) * 8 + spec_.n_ff * 4) * sizeof(float);
    return weight_bytes_ + sh + scratch;
}

void DFly2Loader::run_fuse012(uint32_t slot, const float *hidden_e, const float *embed_e, float *out_e) const {
    const uint32_t E = spec_.n_embd;
    const uint32_t g_idx = spec_.fuse012 ? std::min<uint32_t>(slot, 2u) : 0u;
    std::vector<float> hn_w, en_w, gate_w;
    decode_vec_f32(fusion_hnorm_, hn_w);
    decode_vec_f32(fusion_enorm_, en_w);
    decode_vec_f32(fusion_gate_[g_idx], gate_w);

    std::vector<float> cat(static_cast<size_t>(2u * E));
    rms_norm_vec(embed_e, en_w.data(), E, spec_.rms_eps, cat.data());
    rms_norm_vec(hidden_e, hn_w.data(), E, spec_.rms_eps, cat.data() + E);

    std::vector<float> proj(E, 0.0f);
    matvec_gguf(fusion_eh_proj_, cat.data(), proj.data());
    for (uint32_t i = 0; i < E; ++i) {
        const float g = 1.0f / (1.0f + std::exp(-gate_w[i]));
        out_e[i] = embed_e[i] + g * proj[i];
    }
}

void DFly2Loader::run_logit_correction_latent(uint32_t slot, const float *hidden_e, const float *embed_e,
                                              float *out_rank) const {
    if (!spec_.logit_correction) {
        throw q4::error("DFly2Loader: drafter has no logit_correction head");
    }
    const uint32_t E = spec_.n_embd;
    const uint32_t I = static_cast<uint32_t>(lc_gate_proj_->ne[1]);
    const uint32_t R = spec_.logit_correction_rank;

    std::vector<float> hn_w, en_w, scales;
    decode_vec_f32(lc_hidden_norm_, hn_w);
    decode_vec_f32(lc_embed_norm_, en_w);
    decode_vec_f32(lc_slot_scale_, scales);

    std::vector<float> cat(static_cast<size_t>(2u * E));
    rms_norm_vec(hidden_e, hn_w.data(), E, spec_.rms_eps, cat.data());
    rms_norm_vec(embed_e, en_w.data(), E, spec_.rms_eps, cat.data() + E);

    std::vector<float> gate(I, 0.0f), up(I, 0.0f);
    matvec_gguf(lc_gate_proj_, cat.data(), gate.data());
    matvec_gguf(lc_up_proj_, cat.data(), up.data());
    for (uint32_t i = 0; i < I; ++i) {
        const float silu = gate[i] / (1.0f + std::exp(-gate[i]));
        gate[i] = silu * up[i];
    }
    matvec_gguf(lc_down_proj_, gate.data(), out_rank);
    const float sc = slot < scales.size() ? scales[slot] : 1.0f;
    for (uint32_t r = 0; r < R; ++r) out_rank[r] *= sc;
}

float DFly2Loader::eval_confidence(const float *hidden_e, const float *lc_latent_or_null) const {
    if (!spec_.confidence_head || !conf_weight_ || !conf_bias_) {
        throw q4::error("DFly2Loader: drafter has no confidence_head");
    }
    std::vector<float> w, b;
    decode_vec_f32(conf_weight_, w);
    decode_vec_f32(conf_bias_, b);
    const uint32_t E = spec_.n_embd;
    const uint32_t R = spec_.confidence_head_with_lc ? spec_.logit_correction_rank : 0u;
    if (w.size() != static_cast<size_t>(E + R) || b.size() != 1u) {
        throw q4::error("DFly2Loader: confidence_head weight/bias dimension mismatch");
    }
    double acc = static_cast<double>(b[0]);
    for (uint32_t i = 0; i < E; ++i) acc += static_cast<double>(w[i]) * static_cast<double>(hidden_e[i]);
    if (R > 0) {
        if (!lc_latent_or_null) {
            throw q4::error("DFly2Loader: confidence_head requires logit_correction latent");
        }
        for (uint32_t r = 0; r < R; ++r) {
            acc += static_cast<double>(w[E + r]) * static_cast<double>(lc_latent_or_null[r]);
        }
    }
    return static_cast<float>(1.0 / (1.0 + std::exp(-acc)));
}

uint32_t DFly2Loader::propose_with_shared_head(const float *snap_hidden_e, uint32_t last_token,
                                               uint32_t n_max, float p_min,
                                               const q4::gguf_tensor *target_tok_embd,
                                               const q4::gguf_tensor *target_lm_head,
                                               std::vector<int32_t> &tokens_out,
                                               std::vector<float> &conf_out) const {
    tokens_out.clear();
    conf_out.clear();
    if (!snap_hidden_e || !target_tok_embd || !target_lm_head || n_max == 0) return 0;
    const uint32_t E = spec_.n_embd;
    const uint32_t V = static_cast<uint32_t>(target_lm_head->ne[1]);
    if (E == 0 || V == 0 || last_token >= V) return 0;
    if (target_tok_embd->ne[0] != static_cast<int64_t>(E) || target_lm_head->ne[0] != static_cast<int64_t>(E)) {
        throw q4::error("DFly2Loader: shared target embedding/lm_head width mismatch");
    }

    const uint32_t cap = std::min<uint32_t>(n_max, std::max<uint32_t>(1u, spec_.num_speculative_tokens));
    const size_t emb_rb = q4::row_bytes(target_tok_embd->type, E);
    std::vector<float> cur_h(snap_hidden_e, snap_hidden_e + E);
    std::vector<float> emb(E, 0.0f);
    std::vector<float> fused(E, 0.0f);
    std::vector<float> normed(E, 0.0f);
    std::vector<float> fn_w;
    decode_vec_f32(final_norm_, fn_w);
    std::vector<float> lc_lat;
    if (spec_.logit_correction) lc_lat.assign(spec_.logit_correction_rank, 0.0f);
    std::vector<float> logits(V, 0.0f);

    uint32_t tok = last_token;
    for (uint32_t step = 0; step < cap; ++step) {
        if (target_tok_embd->type == q4::T_F32) {
            std::memcpy(emb.data(), target_tok_embd->data + static_cast<size_t>(tok) * emb_rb,
                        static_cast<size_t>(E) * sizeof(float));
        } else {
            q4::dequantize_row(target_tok_embd->type,
                               target_tok_embd->data + static_cast<size_t>(tok) * emb_rb,
                               emb.data(), E);
        }
        run_fuse012(step, cur_h.data(), emb.data(), fused.data());
        rms_norm_vec(fused.data(), fn_w.data(), E, spec_.rms_eps, normed.data());
        matvec_gguf(target_lm_head, normed.data(), logits.data());

        float conf = 1.0f;
        if (spec_.logit_correction) {
            run_logit_correction_latent(step, fused.data(), emb.data(), lc_lat.data());
            if (lc_out_proj_ && lc_out_proj_->ne[1] == static_cast<int64_t>(V)) {
                std::vector<float> delta(V, 0.0f);
                matvec_gguf(lc_out_proj_, lc_lat.data(), delta.data());
                for (uint32_t v = 0; v < V; ++v) logits[v] += delta[v];
            }
        }

        int32_t best = 0;
        float mx = logits[0];
        for (uint32_t v = 1; v < V; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = static_cast<int32_t>(v);
            }
        }
        if (!std::isfinite(mx)) break;

        if (spec_.confidence_head) {
            conf = eval_confidence(fused.data(), spec_.confidence_head_with_lc ? lc_lat.data() : nullptr);
        } else {
            double denom = 0.0;
            for (uint32_t v = 0; v < V; ++v) denom += std::exp(static_cast<double>(logits[v] - mx));
            conf = denom > 0.0 ? static_cast<float>(1.0 / denom) : 0.0f;
        }
        if (conf < p_min) break;

        tokens_out.push_back(best);
        conf_out.push_back(conf);
        cur_h = fused;
        tok = static_cast<uint32_t>(best);
    }
    return static_cast<uint32_t>(tokens_out.size());
}

// -----------------------------------------------------------------------------
// DSparkXs2Loader
// -----------------------------------------------------------------------------

uint32_t DSparkXs2Loader::dtype_to_gguf_type(const std::string &dtype) {
    if (dtype == "F32") return q4::T_F32;
    if (dtype == "F16") return q4::T_F16;
    if (dtype == "BF16") return q4::T_BF16;
    if (dtype == "Q8_0") return q4::T_Q8_0;
    if (dtype == "Q2_K") return q4::T_Q2_K;
    if (dtype == "Q3_K") return q4::T_Q3_K;
    if (dtype == "Q4_K") return q4::T_Q4_K;
    if (dtype == "Q5_K") return q4::T_Q5_K;
    if (dtype == "Q6_K") return q4::T_Q6_K;
    if (dtype == "IQ2_XXS") return q4::T_IQ2_XXS;
    if (dtype == "IQ3_XXS") return q4::T_IQ3_XXS;
    if (dtype == "IQ1_S") return q4::T_IQ1_S;
    if (dtype == "IQ3_S") return q4::T_IQ3_S;
    if (dtype == "IQ2_S") return q4::T_IQ2_S;
    if (dtype == "IQ4_XS") return q4::T_IQ4_XS;
    if (dtype == "IQ1_M") return q4::T_IQ1_M;
    if (dtype == "MXFP4") return q4::T_MXFP4;
    if (dtype == "Q4_0") return q4::T_Q4_0;
    if (dtype == "Q4_1") return q4::T_Q4_1;
    if (dtype == "Q5_0") return q4::T_Q5_0;
    if (dtype == "Q5_1") return q4::T_Q5_1;
    if (dtype == "IQ4_NL") return q4::T_IQ4_NL;
    return UINT32_MAX;
}

std::unique_ptr<DSparkXs2Loader> DSparkXs2Loader::parse_from_manifest(
    const std::string &jpath, const std::string &bpath,
    const std::string &text, uint64_t bsize) {
    MiniJsonParser parser(text);
    const JsonVal root = parser.parse();
    if (root.type != JsonVal::Object) throw q4::error(jpath + ": root JSON must be an object");

    std::unique_ptr<DSparkXs2Loader> out(new DSparkXs2Loader());
    out->json_path_ = jpath;
    out->bin_path_ = bpath;
    out->bin_size_ = bsize;

    const auto tit = root.obj.find("tensors");
    if (tit == root.obj.end() || !tit->second || tit->second->type != JsonVal::Array) {
        throw q4::error(jpath + ": missing \"tensors\" array");
    }

    uint32_t inferred_layers = 0;
    uint32_t inferred_experts = 0;
    for (const JsonVal &item : tit->second->arr) {
        if (item.type != JsonVal::Array || item.arr.size() != 5 || item.arr[0].type != JsonVal::String ||
            item.arr[1].type != JsonVal::String || item.arr[2].type != JsonVal::Number ||
            item.arr[3].type != JsonVal::Number || item.arr[4].type != JsonVal::Array) {
            throw q4::error(jpath + ": malformed tensor entry (expected [name, dtype, offset, bytes, shape])");
        }
        DSparkTensorEntry e;
        e.name = item.arr[0].str;
        e.dtype = item.arr[1].str;
        if (item.arr[2].num < 0.0 || item.arr[3].num < 0.0) {
            throw q4::error(jpath + ": negative offset/bytes for tensor " + e.name);
        }
        e.offset = static_cast<uint64_t>(item.arr[2].num);
        e.bytes = static_cast<uint64_t>(item.arr[3].num);
        if (e.offset > bsize || e.bytes > bsize - e.offset) {
            throw q4::error(jpath + ": tensor " + e.name + " exceeds dspark-xs2.bin size (" +
                            std::to_string(bsize) + " bytes)");
        }
        for (const JsonVal &dv : item.arr[4].arr) {
            if (dv.type != JsonVal::Number || dv.num < 0.0) {
                throw q4::error(jpath + ": invalid shape dimension for tensor " + e.name);
            }
            e.shape.push_back(static_cast<int64_t>(dv.num));
        }
        // Infer mtp layer count and routed expert count from canonical DeepSeek-V4.1-Flash tensor names.
        if (e.name.rfind("mtp.", 0) == 0) {
            const size_t dot = e.name.find('.', 4);
            if (dot != std::string::npos && dot > 4) {
                bool all_digits = true;
                for (size_t i = 4; i < dot; ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(e.name[i]))) {
                        all_digits = false;
                        break;
                    }
                }
                if (all_digits) {
                    const uint32_t li = static_cast<uint32_t>(std::stoul(e.name.substr(4, dot - 4)));
                    if (li + 1u > inferred_layers) inferred_layers = li + 1u;
                }
            }
            const size_t epos = e.name.find(".ffn.experts.");
            if (epos != std::string::npos) {
                const size_t e0 = epos + 13u;
                const size_t edot = e.name.find('.', e0);
                if (edot != std::string::npos && edot > e0) {
                    bool all_digits = true;
                    for (size_t i = e0; i < edot; ++i) {
                        if (!std::isdigit(static_cast<unsigned char>(e.name[i]))) {
                            all_digits = false;
                            break;
                        }
                    }
                    if (all_digits) {
                        const uint32_t ei = static_cast<uint32_t>(std::stoul(e.name.substr(e0, edot - e0)));
                        if (ei + 1u > inferred_experts) inferred_experts = ei + 1u;
                    }
                }
            }
        }
        out->total_tensor_bytes_ += e.bytes;
        out->index_[e.name] = out->tensors_.size();
        out->tensors_.push_back(std::move(e));
    }

    const auto cit = root.obj.find("config");
    if (cit != root.obj.end() && cit->second && cit->second->type == JsonVal::Object) {
        for (const auto &kv : cit->second->obj) {
            if (!kv.second) continue;
            if (kv.second->type == JsonVal::Number) {
                const double dv = kv.second->num;
                const int64_t iv = static_cast<int64_t>(dv);
                out->cfg_.raw_config[kv.first] = std::to_string(iv);
                if (kv.first == "dspark_block_size") out->cfg_.block_size = static_cast<uint32_t>(std::max<int64_t>(1, iv));
                else if (kv.first == "dspark_noise_token_id") out->cfg_.noise_token_id = static_cast<int32_t>(iv);
                else if (kv.first == "dspark_markov_rank") out->cfg_.markov_rank = static_cast<uint32_t>(std::max<int64_t>(1, iv));
                else if (kv.first == "dspark_num_layers") out->cfg_.num_layers = static_cast<uint32_t>(std::max<int64_t>(0, iv));
                else if (kv.first == "dspark_num_experts" || kv.first == "dspark_n_routed_experts") {
                    out->cfg_.num_experts = static_cast<uint32_t>(std::max<int64_t>(0, iv));
                } else if (kv.first == "dspark_num_experts_per_tok") {
                    out->cfg_.num_experts_per_tok = static_cast<uint32_t>(std::max<int64_t>(0, iv));
                } else if (kv.first == "sliding_window") {
                    out->cfg_.sliding_window = static_cast<uint32_t>(std::max<int64_t>(1, iv));
                } else if (kv.first == "qk_rope_head_dim") {
                    out->cfg_.rope_dim = static_cast<uint32_t>(std::max<int64_t>(0, iv));
                } else if (kv.first == "hc_mult") {
                    out->cfg_.hc_mult = static_cast<uint32_t>(std::max<int64_t>(1, iv));
                } else if (kv.first == "hc_sinkhorn_iters") {
                    out->cfg_.hc_sinkhorn_iters = static_cast<uint32_t>(std::max<int64_t>(1, iv));
                } else if (kv.first == "rms_norm_eps" && std::isfinite(dv) && dv > 0.0) {
                    out->cfg_.rms_eps = static_cast<float>(dv);
                } else if (kv.first == "hc_eps" && std::isfinite(dv) && dv > 0.0) {
                    out->cfg_.hc_eps = static_cast<float>(dv);
                } else if (kv.first == "rope_theta" && std::isfinite(dv) && dv > 0.0) {
                    out->cfg_.rope_theta = static_cast<float>(dv);
                } else if (kv.first == "routed_scaling_factor" && std::isfinite(dv) && dv > 0.0) {
                    out->cfg_.routed_scaling_factor = static_cast<float>(dv);
                } else if (kv.first == "swiglu_limit" && std::isfinite(dv) && dv >= 0.0) {
                    out->cfg_.swiglu_limit = static_cast<float>(dv);
                }
            } else if (kv.second->type == JsonVal::String) {
                out->cfg_.raw_config[kv.first] = kv.second->str;
            } else if (kv.second->type == JsonVal::Array && kv.first == "dspark_target_layer_ids") {
                out->cfg_.target_layer_ids.clear();
                for (const JsonVal &el : kv.second->arr) {
                    if (el.type == JsonVal::Number) {
                        out->cfg_.target_layer_ids.push_back(static_cast<int32_t>(el.num));
                    }
                }
            }
        }
    }

    if (out->cfg_.num_layers == 0u && inferred_layers > 0u) {
        out->cfg_.num_layers = inferred_layers;
    }
    if (out->cfg_.num_experts == 0u && inferred_experts > 0u) {
        out->cfg_.num_experts = inferred_experts;
    }
    if (out->cfg_.num_experts > 0u && out->cfg_.num_experts_per_tok == 0u) {
        out->cfg_.num_experts_per_tok = std::min<uint32_t>(3u, out->cfg_.num_experts);
    }

    // Infer full DSpark-XS2 multi-block geometry from mtp.* tensors when present.
    if (out->cfg_.num_layers > 0u && out->find("mtp.0.attn.wq_a.weight") != nullptr) {
        out->cfg_.has_full_layers = true;
        if (const auto *an = out->find("mtp.0.attn_norm.weight"); an && !an->shape.empty() && an->shape[0] > 0) {
            out->cfg_.n_embd = static_cast<uint32_t>(an->shape[0]);
        } else if (const auto *mn = out->find("mtp.0.main_norm.weight"); mn && !mn->shape.empty() && mn->shape[0] > 0) {
            out->cfg_.n_embd = static_cast<uint32_t>(mn->shape[0]);
        }
        if (const auto *sn = out->find("mtp.0.attn.attn_sink"); sn && !sn->shape.empty() && sn->shape[0] > 0) {
            out->cfg_.n_heads = static_cast<uint32_t>(sn->shape[0]);
        }
        if (const auto *kn = out->find("mtp.0.attn.kv_norm.weight"); kn && !kn->shape.empty() && kn->shape[0] > 0) {
            out->cfg_.head_dim = static_cast<uint32_t>(kn->shape[0]);
        }
        if (const auto *qn = out->find("mtp.0.attn.q_norm.weight"); qn && !qn->shape.empty() && qn->shape[0] > 0) {
            out->cfg_.q_lora_rank = static_cast<uint32_t>(qn->shape[0]);
        }
        if (const auto *sh1 = out->find("mtp.0.ffn.shared_experts.w1.weight");
            sh1 && sh1->shape.size() == 2 && sh1->shape[0] > 0) {
            out->cfg_.n_ff = static_cast<uint32_t>(sh1->shape[0]);
        } else if (const auto *ex1 = out->find("mtp.0.ffn.experts.0.w1.weight");
                   ex1 && ex1->shape.size() == 2 && ex1->shape[0] > 0) {
            out->cfg_.n_ff = static_cast<uint32_t>(ex1->shape[0]);
        }
        if (const auto *hcf = out->find("mtp.0.hc_attn_fn");
            hcf && hcf->shape.size() == 2 && out->cfg_.n_embd > 0 && hcf->shape[1] > 0 &&
            (hcf->shape[1] % static_cast<int64_t>(out->cfg_.n_embd)) == 0) {
            out->cfg_.hc_mult = static_cast<uint32_t>(hcf->shape[1] / static_cast<int64_t>(out->cfg_.n_embd));
        }
        if (const auto *woa = out->find("mtp.0.attn.wo_a.weight")) {
            if (woa->shape.size() == 3 && woa->shape[0] > 0 && woa->shape[1] > 0) {
                out->cfg_.out_group_count = static_cast<uint32_t>(woa->shape[0]);
                out->cfg_.out_lora_rank = static_cast<uint32_t>(woa->shape[1]);
            } else if (woa->shape.size() == 2 && woa->shape[0] > 0 && woa->shape[1] > 0 &&
                       out->cfg_.n_heads > 0 && out->cfg_.head_dim > 0) {
                const uint64_t h_hd = static_cast<uint64_t>(out->cfg_.n_heads) * out->cfg_.head_dim;
                if ((h_hd % static_cast<uint64_t>(woa->shape[1])) == 0) {
                    const uint32_t og = static_cast<uint32_t>(h_hd / static_cast<uint64_t>(woa->shape[1]));
                    if (og > 0 && (static_cast<uint64_t>(woa->shape[0]) % og) == 0) {
                        out->cfg_.out_group_count = og;
                        out->cfg_.out_lora_rank = static_cast<uint32_t>(static_cast<uint64_t>(woa->shape[0]) / og);
                    }
                }
            }
        }
        const std::string last_p = "mtp." + std::to_string(out->cfg_.num_layers - 1u) + ".";
        if (const auto *me = out->find(last_p + "markov_head.embed.weight");
            me && me->shape.size() == 2 && me->shape[1] > 0) {
            out->cfg_.markov_rank = static_cast<uint32_t>(me->shape[1]);
        }
    } else if (const auto *fc = out->find("dspark.fc.weight"); fc && !fc->shape.empty() && fc->shape[0] > 0) {
        out->cfg_.n_embd = static_cast<uint32_t>(fc->shape[0]);
    }

    return out;
}

std::unique_ptr<DSparkXs2Loader> DSparkXs2Loader::load_verified(
    const std::shared_ptr<const q4::check::verified_shard_set> &verified) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw q4::error("DSparkXs2Loader::load_verified: unverified or empty shard set");
    }
    const q4::check::verified_shard_member * json_mem = nullptr;
    const q4::check::verified_shard_member * bin_mem  = nullptr;
    for (const auto & mem : verified->members) {
        if (mem.role != "drafter" && mem.role != "drafter_aux") continue;
        const std::string low = to_lower_ascii(mem.rel_path);
        if (ends_with(low, ".json") && !json_mem) json_mem = &mem;
        else if (ends_with(low, ".bin") && !bin_mem) bin_mem = &mem;
    }
    if (!json_mem || !json_mem->handle || !json_mem->handle->valid()) {
        throw q4::error("DSparkXs2Loader::load_verified: missing verified .json manifest member handle");
    }
    if (!bin_mem || !bin_mem->handle || !bin_mem->handle->valid()) {
        throw q4::error("DSparkXs2Loader::load_verified: missing verified .bin weight member handle");
    }
    std::string text, rerr;
    if (!q4::check::read_verified_member_bytes(*json_mem, text, rerr)) {
        throw q4::error("DSparkXs2Loader::load_verified: " + rerr);
    }
    const std::string jpath = json_mem->display_path(verified->verified_root);
    const std::string bpath = bin_mem->display_path(verified->verified_root);
    auto out = parse_from_manifest(jpath, bpath, text, bin_mem->size);
    out->verified_proof_ = verified;
    out->bin_handle_ = bin_mem->handle;
    return out;
}

std::unique_ptr<DSparkXs2Loader> DSparkXs2Loader::load(const std::string &path) {
    namespace fs = std::filesystem;
    std::string jpath = path;
    std::string bpath;
    const std::string low = to_lower_ascii(path);
    if (ends_with(low, ".bin")) {
        bpath = path;
        jpath = path.substr(0, path.size() - 4) + ".json";
    } else if (ends_with(low, ".json")) {
        jpath = path;
        bpath = path.substr(0, path.size() - 5) + ".bin";
    } else {
        throw q4::error(path + ": DSpark XS2 loader expects a .json or .bin path");
    }

    std::ifstream jf(jpath, std::ios::binary);
    if (!jf) throw q4::error(jpath + ": cannot open DSpark XS2 manifest");
    std::string text((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    if (jf.bad()) throw q4::error(jpath + ": error reading DSpark XS2 manifest");

    std::error_code ec;
    const uint64_t bsize = fs::file_size(bpath, ec);
    if (ec) throw q4::error(bpath + ": cannot stat DSpark XS2 binary file");

    return parse_from_manifest(jpath, bpath, text, bsize);
}

const DSparkTensorEntry *DSparkXs2Loader::find(const std::string &name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

ExternalDrafterSummary DSparkXs2Loader::summary() const {
    ExternalDrafterSummary s;
    s.kind = ExternalDrafterKind::DSparkXs2;
    s.path = bin_path_;
    s.architecture = "dspark_xs2";
    s.name = std::filesystem::path(bin_path_).filename().string();
    s.n_layers = cfg_.num_layers;
    s.n_embd = cfg_.n_embd;
    s.n_ff = cfg_.n_ff;
    s.n_heads = cfg_.n_heads;
    s.max_draft_tokens = cfg_.block_size > 1 ? cfg_.block_size - 1 : cfg_.block_size;
    s.n_tensors = static_cast<uint32_t>(tensors_.size());
    s.weight_bytes = total_tensor_bytes_;
    s.target_layers = cfg_.target_layer_ids;
    const std::string last_conf =
        cfg_.num_layers > 0u ? ("mtp." + std::to_string(cfg_.num_layers - 1u) + ".confidence_head.proj.weight")
                             : std::string();
    s.has_confidence_head = (find("confidence_head.weight") != nullptr ||
                             find("dspark.confidence_head.weight") != nullptr ||
                             (!last_conf.empty() && find(last_conf) != nullptr));
    return s;
}

void DSparkXs2Loader::read_raw(const DSparkTensorEntry &entry, std::vector<uint8_t> &out) const {
    if (bin_handle_ && bin_handle_->valid()) {
        std::string rerr;
        if (!q4::check::read_verified_handle_range(*bin_handle_, bin_size_, entry.offset, entry.bytes, out, rerr)) {
            throw q4::error(bin_path_ + ": verified handle read failed for tensor " + entry.name + ": " + rerr);
        }
        return;
    }
    std::ifstream bf(bin_path_, std::ios::binary);
    if (!bf) throw q4::error(bin_path_ + ": cannot open DSpark XS2 binary");
    bf.seekg(static_cast<std::streamoff>(entry.offset), std::ios::beg);
    out.resize(static_cast<size_t>(entry.bytes));
    if (entry.bytes > 0) {
        bf.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(entry.bytes));
        if (!bf) throw q4::error(bin_path_ + ": truncated read for tensor " + entry.name);
    }
}

void DSparkXs2Loader::read_f32(const DSparkTensorEntry &entry, std::vector<float> &out) const {
    std::vector<uint8_t> raw;
    read_raw(entry, raw);
    if (entry.shape.empty()) {
        throw q4::error(entry.name + ": empty tensor shape");
    }
    uint64_t n_u64 = 1u;
    for (int64_t d : entry.shape) {
        if (d < 0) throw q4::error(entry.name + ": negative tensor dimension");
        const uint64_t du = static_cast<uint64_t>(d);
        if (du > 0 && n_u64 > (std::numeric_limits<uint64_t>::max() / du)) {
            throw q4::error(entry.name + ": tensor element count overflow");
        }
        n_u64 *= du;
    }
    if (n_u64 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw q4::error(entry.name + ": tensor element count too large");
    }
    const int64_t n = static_cast<int64_t>(n_u64);
    out.resize(static_cast<size_t>(n));
    if (n == 0) return;
    if (entry.dtype == "F32") {
        if (raw.size() != static_cast<size_t>(n) * 4u) throw q4::error(entry.name + ": F32 byte size mismatch");
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (entry.dtype == "BF16") {
        if (raw.size() != static_cast<size_t>(n) * 2u) throw q4::error(entry.name + ": BF16 byte size mismatch");
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + static_cast<size_t>(i) * 2u, 2u);
            out[static_cast<size_t>(i)] = q4::bf16_to_fp32(b);
        }
    } else if (entry.dtype == "F16") {
        if (raw.size() != static_cast<size_t>(n) * 2u) throw q4::error(entry.name + ": F16 byte size mismatch");
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw.data() + static_cast<size_t>(i) * 2u, 2u);
            out[static_cast<size_t>(i)] = q4::fp16_to_fp32(h);
        }
    } else {
        const uint32_t qtype = dtype_to_gguf_type(entry.dtype);
        if (qtype == UINT32_MAX || !q4::quant_can_dequantize(qtype)) {
            throw q4::error(entry.name + ": read_f32 unsupported dtype \"" + entry.dtype + "\"");
        }
        const int64_t row_w = entry.shape.back();
        if (row_w <= 0 || (n % row_w) != 0) {
            throw q4::error(entry.name + ": invalid quantized row shape");
        }
        const int64_t nrows = n / row_w;
        const size_t rb = q4::row_bytes(qtype, row_w);
        if (raw.size() != static_cast<size_t>(nrows) * rb) {
            throw q4::error(entry.name + ": " + entry.dtype + " byte size mismatch");
        }
        for (int64_t r = 0; r < nrows; ++r) {
            q4::dequantize_row(qtype, raw.data() + static_cast<size_t>(r) * rb,
                               out.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w), row_w);
        }
    }
}

namespace {

float dspark_e4m3_round(float x) {
    if (x == 0.0f) return 0.0f;
    const bool neg = x < 0.0f;
    float ax = neg ? -x : x;
    if (ax > 448.0f) ax = 448.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &ax, 4);
    int exp = static_cast<int>((bits >> 23) & 0xffu) - 127;
    float val = 0.0f;
    if (exp < -6) {
        const float scaled = ax * 512.0f;
        const int q = static_cast<int>(std::nearbyintf(scaled));
        val = static_cast<float>(q) * (1.0f / 512.0f);
    } else {
        const float mant = static_cast<float>(bits & 0x7fffffu) * (1.0f / 8388608.0f);
        int m3 = static_cast<int>(std::nearbyintf(mant * 8.0f));
        if (m3 == 8) {
            m3 = 0;
            ++exp;
        }
        if (exp > 8 || (exp == 8 && m3 > 6)) {
            val = 448.0f;
        } else {
            val = std::ldexp(1.0f + static_cast<float>(m3) * 0.125f, exp);
        }
    }
    return neg ? -val : val;
}

float dspark_pow2_ceil(float x) {
    if (!(x > 0.0f)) return 0.0f;
    int e = 0;
    const float m = std::frexp(x, &e);
    return (m == 0.5f) ? std::ldexp(1.0f, e - 1) : std::ldexp(1.0f, e);
}

void dspark_finish_vec_cpu(float *vec, uint32_t D, const float *norm_w, float eps,
                           uint32_t rd, const float *freqs, uint32_t pos, bool inverse,
                           bool fp8_round, bool to_bf16) {
    if (norm_w != nullptr) {
        rms_norm_vec(vec, norm_w, D, eps, vec);
    }
    if (rd > 0u && freqs != nullptr && rd <= D) {
        const uint32_t r0 = D - rd;
        const uint32_t pairs = rd >> 1;
        for (uint32_t i = 0; i < pairs; ++i) {
            const float ang = static_cast<float>(pos) * freqs[i];
            const float c = std::cos(ang);
            const float sn = inverse ? -std::sin(ang) : std::sin(ang);
            const float va = vec[r0 + 2u * i];
            const float vb = vec[r0 + 2u * i + 1u];
            vec[r0 + 2u * i] = va * c - vb * sn;
            vec[r0 + 2u * i + 1u] = va * sn + vb * c;
        }
    }
    if (fp8_round && D >= 32u) {
        const uint32_t ng = D / 32u;
        for (uint32_t bi = 0; bi < ng; ++bi) {
            float *blk = vec + static_cast<size_t>(bi) * 32u;
            float am = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) am = std::max(am, std::fabs(blk[j]));
            const float sc = dspark_pow2_ceil(std::max(am, 1e-4f) * (1.0f / 448.0f));
            for (uint32_t j = 0; j < 32u; ++j) {
                float qv = blk[j] / sc;
                if (qv > 448.0f) qv = 448.0f;
                if (qv < -448.0f) qv = -448.0f;
                blk[j] = dspark_e4m3_round(qv) * sc;
            }
        }
    }
    if (to_bf16) {
        for (uint32_t i = 0; i < D; ++i) {
            vec[i] = q4::bf16_to_fp32(q4::fp32_to_bf16(vec[i]));
        }
    }
}

void dspark_matvec_f32(const float *w, uint32_t n_out, uint32_t n_in, const float *x, float *y) {
    for (uint32_t o = 0; o < n_out; ++o) {
        const float *rw = w + static_cast<size_t>(o) * n_in;
        double acc = 0.0;
        for (uint32_t i = 0; i < n_in; ++i) acc += static_cast<double>(rw[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(acc);
    }
}

}  // namespace

void DSparkXs2Loader::seed_taps_cpu(DSparkXs2CpuRingState &ring, uint32_t pos0, const float *taps,
                                    uint32_t n_rows, uint32_t n_taps, uint32_t n_embd,
                                    uint32_t sliding_window, uint32_t rope_dim,
                                    float rope_theta, float rms_eps) const {
    if (!cfg_.has_full_layers || !taps || n_rows == 0u || n_taps == 0u || n_embd == 0u) return;
    const uint32_t nb = cfg_.num_layers;
    const uint32_t HD = cfg_.head_dim;
    const uint32_t W = sliding_window ? sliding_window : cfg_.sliding_window;
    if (nb == 0u || HD == 0u || W == 0u) return;
    if (ring.rings.size() != nb || ring.win != W || ring.head_dim != HD) {
        ring.reset(nb, W, HD);
    }

    const auto *mp_e = find("mtp.0.main_proj.weight");
    const auto *mn_e = find("mtp.0.main_norm.weight");
    if (!mp_e || !mn_e) return;
    std::vector<float> mp_w, mn_w;
    read_f32(*mp_e, mp_w);
    read_f32(*mn_e, mn_w);
    const uint32_t in_dim = n_taps * n_embd;
    if (mp_w.size() != static_cast<size_t>(n_embd) * in_dim || mn_w.size() != n_embd) {
        throw q4::error("DSparkXs2Loader::seed_taps_cpu: main_proj/main_norm shape mismatch");
    }

    std::vector<float> freqs(rope_dim >> 1, 0.0f);
    for (uint32_t i = 0; i < (rope_dim >> 1); ++i) {
        freqs[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2u * i) / static_cast<float>(rope_dim));
    }

    std::vector<float> main_x(static_cast<size_t>(n_rows) * n_embd, 0.0f);
    for (uint32_t r = 0; r < n_rows; ++r) {
        float *dst = main_x.data() + static_cast<size_t>(r) * n_embd;
        dspark_matvec_f32(mp_w.data(), n_embd, in_dim, taps + static_cast<size_t>(r) * in_dim, dst);
        rms_norm_vec(dst, mn_w.data(), n_embd, rms_eps, dst);
    }

    std::vector<float> wkv, kvn, kv(HD, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const std::string ap = "mtp." + std::to_string(b) + ".attn.";
        const auto *wkv_e = find(ap + "wkv.weight");
        const auto *kvn_e = find(ap + "kv_norm.weight");
        if (!wkv_e || !kvn_e) continue;
        read_f32(*wkv_e, wkv);
        read_f32(*kvn_e, kvn);
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint32_t p = pos0 + r;
            dspark_matvec_f32(wkv.data(), HD, n_embd, main_x.data() + static_cast<size_t>(r) * n_embd, kv.data());
            dspark_finish_vec_cpu(kv.data(), HD, kvn.data(), rms_eps, rope_dim, freqs.data(), p,
                                  /*inverse=*/false, /*fp8_round=*/true, /*to_bf16=*/true);
            float *slot = ring.rings[b].data() + static_cast<size_t>(p % W) * HD;
            std::memcpy(slot, kv.data(), static_cast<size_t>(HD) * sizeof(float));
        }
    }
    ring.seeded_pos = std::max(ring.seeded_pos, pos0 + n_rows);
}

uint32_t DSparkXs2Loader::propose_full_layers_cpu(
    const DSparkXs2CpuRingState *ring, uint32_t pos0, uint32_t last_token,
    uint32_t n_max, float p_min, float cum_min,
    const q4::gguf_tensor *target_tok_embd,
    const q4::gguf_tensor *target_lm_head,
    uint32_t hc_mult, uint32_t sliding_window, uint32_t rope_dim,
    float rope_theta, float rms_eps, float hc_eps, uint32_t hc_sinkhorn_iters,
    float routed_scaling, float swiglu_limit,
    bool sample_drafts, float q_temp_scale, uint64_t rng_seed,
    std::vector<int32_t> &tokens_out,
    std::vector<float> &conf_out,
    std::vector<float> *collapsed_h_out) const {
    tokens_out.clear();
    conf_out.clear();
    if (collapsed_h_out) collapsed_h_out->clear();
    if (!cfg_.has_full_layers || !target_tok_embd || !target_lm_head || n_max == 0u) return 0;

    const uint32_t E = cfg_.n_embd;
    const uint32_t V = static_cast<uint32_t>(target_lm_head->ne[1]);
    const uint32_t nb = cfg_.num_layers;
    const uint32_t H = cfg_.n_heads;
    const uint32_t HD = cfg_.head_dim;
    const uint32_t QR = cfg_.q_lora_rank;
    const uint32_t HC = hc_mult ? hc_mult : cfg_.hc_mult;
    const uint32_t WIN = sliding_window ? sliding_window : cfg_.sliding_window;
    const uint32_t T = std::min<uint32_t>(n_max, std::max<uint32_t>(1u, cfg_.block_size));
    if (E == 0u || V == 0u || nb == 0u || H == 0u || HD == 0u || last_token >= V) return 0;
    if (target_tok_embd->ne[0] != static_cast<int64_t>(E) ||
        target_lm_head->ne[0] != static_cast<int64_t>(E)) {
        throw q4::error("DSparkXs2Loader::propose_full_layers_cpu: target embed/lm_head width mismatch");
    }

    const uint32_t noise_tok =
        (cfg_.noise_token_id >= 0 && static_cast<uint32_t>(cfg_.noise_token_id) < V)
            ? static_cast<uint32_t>(cfg_.noise_token_id)
            : last_token;

    std::vector<float> freqs(rope_dim >> 1, 0.0f);
    for (uint32_t i = 0; i < (rope_dim >> 1); ++i) {
        freqs[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2u * i) / static_cast<float>(rope_dim));
    }

    // 1. Gather embeddings for [last_token, noise, ..., noise] and replicate across HC streams.
    const size_t emb_rb = q4::row_bytes(target_tok_embd->type, E);
    std::vector<float> h(static_cast<size_t>(T) * HC * E, 0.0f);
    std::vector<float> pre(static_cast<size_t>(T) * HC, 0.0f);
    std::vector<float> emb_row(E, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tid = (t == 0u) ? last_token : noise_tok;
        if (target_tok_embd->type == q4::T_F32) {
            std::memcpy(emb_row.data(), target_tok_embd->data + static_cast<size_t>(tid) * emb_rb,
                        static_cast<size_t>(E) * sizeof(float));
        } else {
            q4::dequantize_row(target_tok_embd->type,
                               target_tok_embd->data + static_cast<size_t>(tid) * emb_rb,
                               emb_row.data(), E);
        }
        for (uint32_t s = 0; s < HC; ++s) {
            std::memcpy(h.data() + (static_cast<size_t>(t) * HC + s) * E, emb_row.data(),
                        static_cast<size_t>(E) * sizeof(float));
        }
        pre[static_cast<size_t>(t) * HC] = 1.0f;
    }

    auto hc_mixes_cpu = [&](const std::vector<float> &cur_h, const std::string &prefix,
                            std::vector<float> &out_pre, std::vector<float> &out_post,
                            std::vector<float> &out_comb) {
        out_pre.assign(static_cast<size_t>(T) * HC, 0.0f);
        out_post.assign(static_cast<size_t>(T) * HC, 1.0f);
        out_comb.assign(static_cast<size_t>(T) * HC * HC, 0.0f);
        const auto *fn_e = find(prefix + "_fn");
        const auto *sc_e = find(prefix + "_scale");
        const auto *bs_e = find(prefix + "_base");
        if (!fn_e || !sc_e || !bs_e || HC <= 1u) {
            for (uint32_t t = 0; t < T; ++t) {
                out_pre[static_cast<size_t>(t) * HC] = 1.0f;
                for (uint32_t j = 0; j < HC; ++j) {
                    out_comb[(static_cast<size_t>(t) * HC + j) * HC + j] = 1.0f;
                }
            }
            return;
        }
        std::vector<float> fn_w, sc_w, bs_w;
        read_f32(*fn_e, fn_w);
        read_f32(*sc_e, sc_w);
        read_f32(*bs_e, bs_w);
        const uint32_t nmix = HC * HC + 2u * HC;
        const uint32_t flat = HC * E;
        std::vector<float> mixes(nmix, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const float *xf = cur_h.data() + static_cast<size_t>(t) * flat;
            double sq = 0.0;
            for (uint32_t i = 0; i < flat; ++i) sq += static_cast<double>(xf[i]) * static_cast<double>(xf[i]);
            const float inv_r = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(flat)) + rms_eps);
            dspark_matvec_f32(fn_w.data(), nmix, flat, xf, mixes.data());
            for (uint32_t k = 0; k < nmix; ++k) mixes[k] *= inv_r;
            for (uint32_t s = 0; s < HC; ++s) {
                const float v_pre = mixes[s] * sc_w[0] + bs_w[s];
                out_pre[static_cast<size_t>(t) * HC + s] = 1.0f / (1.0f + std::exp(-v_pre)) + hc_eps;
                const float v_post = mixes[HC + s] * sc_w[1] + bs_w[HC + s];
                out_post[static_cast<size_t>(t) * HC + s] = 2.0f / (1.0f + std::exp(-v_post));
            }
            float *cb = out_comb.data() + static_cast<size_t>(t) * HC * HC;
            for (uint32_t r = 0; r < HC; ++r) {
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t c = 0; c < HC; ++c) {
                    const float z = mixes[2u * HC + r * HC + c] * sc_w[2] + bs_w[2u * HC + r * HC + c];
                    cb[r * HC + c] = z;
                    if (z > mx) mx = z;
                }
                float sm = 0.0f;
                for (uint32_t c = 0; c < HC; ++c) {
                    cb[r * HC + c] = std::exp(cb[r * HC + c] - mx);
                    sm += cb[r * HC + c];
                }
                for (uint32_t c = 0; c < HC; ++c) cb[r * HC + c] = cb[r * HC + c] / sm + hc_eps;
            }
            for (uint32_t it = 0; it < hc_sinkhorn_iters; ++it) {
                if (it > 0u) {
                    for (uint32_t r = 0; r < HC; ++r) {
                        float rs = 0.0f;
                        for (uint32_t c = 0; c < HC; ++c) rs += cb[r * HC + c];
                        for (uint32_t c = 0; c < HC; ++c) cb[r * HC + c] /= (rs + hc_eps);
                    }
                }
                for (uint32_t c = 0; c < HC; ++c) {
                    float cs = 0.0f;
                    for (uint32_t r = 0; r < HC; ++r) cs += cb[r * HC + c];
                    for (uint32_t r = 0; r < HC; ++r) cb[r * HC + c] /= (cs + hc_eps);
                }
            }
        }
    };

    auto hc_pre_norm_cpu = [&](const std::vector<float> &cur_h, const std::vector<float> &cur_pre,
                               const float *nw, std::vector<float> &dst) {
        dst.assign(static_cast<size_t>(T) * E, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            float *row = dst.data() + static_cast<size_t>(t) * E;
            for (uint32_t s = 0; s < HC; ++s) {
                const float w = cur_pre[static_cast<size_t>(t) * HC + s];
                const float *hs = cur_h.data() + (static_cast<size_t>(t) * HC + s) * E;
                for (uint32_t e = 0; e < E; ++e) row[e] += w * hs[e];
            }
            rms_norm_vec(row, nw, E, rms_eps, row);
        }
    };

    auto hc_post_cpu = [&](const std::vector<float> &y, const std::vector<float> &in_h,
                           const std::vector<float> &post, const std::vector<float> &comb,
                           std::vector<float> &out_h) {
        out_h.assign(static_cast<size_t>(T) * HC * E, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < HC; ++j) {
                float *dst = out_h.data() + (static_cast<size_t>(t) * HC + j) * E;
                const float pj = post[static_cast<size_t>(t) * HC + j];
                const float *yt = y.data() + static_cast<size_t>(t) * E;
                for (uint32_t e = 0; e < E; ++e) dst[e] = pj * yt[e];
                for (uint32_t i = 0; i < HC; ++i) {
                    const float cij = comb[(static_cast<size_t>(t) * HC + i) * HC + j];
                    const float *hi = in_h.data() + (static_cast<size_t>(t) * HC + i) * E;
                    for (uint32_t e = 0; e < E; ++e) dst[e] += cij * hi[e];
                }
            }
        }
    };

    // 2. Run all nb DSpark blocks (mHC + bidirectional window attention + MoE).
    std::vector<float> a_pre, a_post, a_comb, f_pre, f_post, f_comb, h_next, x_norm;
    for (uint32_t b = 0; b < nb; ++b) {
        const std::string bp = "mtp." + std::to_string(b) + ".";
        const std::string ap = bp + "attn.";
        const std::string mp = bp + "ffn.";

        hc_mixes_cpu(h, bp + "hc_attn", a_pre, a_post, a_comb);
        std::vector<float> an_w;
        read_f32(*find(bp + "attn_norm.weight"), an_w);
        hc_pre_norm_cpu(h, pre, an_w.data(), x_norm);

        // Attention Q & KV
        std::vector<float> wqa, qn, wqb, wkv, kvn, sink;
        read_f32(*find(ap + "wq_a.weight"), wqa);
        read_f32(*find(ap + "q_norm.weight"), qn);
        read_f32(*find(ap + "wq_b.weight"), wqb);
        read_f32(*find(ap + "wkv.weight"), wkv);
        read_f32(*find(ap + "kv_norm.weight"), kvn);
        if (const auto *se = find(ap + "attn_sink")) read_f32(*se, sink);

        std::vector<float> q_all(static_cast<size_t>(T) * H * HD, 0.0f);
        std::vector<float> kv_blk(static_cast<size_t>(T) * HD, 0.0f);
        std::vector<float> qr(QR, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const float *xt = x_norm.data() + static_cast<size_t>(t) * E;
            dspark_matvec_f32(wqa.data(), QR, E, xt, qr.data());
            rms_norm_vec(qr.data(), qn.data(), QR, rms_eps, qr.data());
            float *qt = q_all.data() + static_cast<size_t>(t) * H * HD;
            dspark_matvec_f32(wqb.data(), H * HD, QR, qr.data(), qt);
            for (uint32_t hi = 0; hi < H; ++hi) {
                dspark_finish_vec_cpu(qt + static_cast<size_t>(hi) * HD, HD, nullptr, rms_eps,
                                      rope_dim, freqs.data(), pos0 + t, /*inverse=*/false,
                                      /*fp8_round=*/false, /*to_bf16=*/false);
            }
            float *kvt = kv_blk.data() + static_cast<size_t>(t) * HD;
            dspark_matvec_f32(wkv.data(), HD, E, xt, kvt);
            dspark_finish_vec_cpu(kvt, HD, kvn.data(), rms_eps, rope_dim, freqs.data(), pos0 + t,
                                  /*inverse=*/false, /*fp8_round=*/true, /*to_bf16=*/true);
        }

        // Gather ring [max(0, pos0 - WIN) .. pos0 - 1] + current block [0 .. T - 1]
        std::vector<const float *> all_kv;
        const uint32_t ring_avail =
            (ring != nullptr && b < ring->rings.size() && ring->win == WIN && ring->head_dim == HD)
                ? std::min(pos0, std::min(ring->seeded_pos, WIN))
                : 0u;
        const uint32_t ring_start = (pos0 > ring_avail) ? (pos0 - ring_avail) : 0u;
        all_kv.reserve(static_cast<size_t>(ring_avail) + T);
        for (uint32_t p = ring_start; p < pos0; ++p) {
            all_kv.push_back(ring->rings[b].data() + static_cast<size_t>(p % WIN) * HD);
        }
        for (uint32_t t = 0; t < T; ++t) {
            all_kv.push_back(kv_blk.data() + static_cast<size_t>(t) * HD);
        }

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));
        std::vector<float> o_all(static_cast<size_t>(T) * H * HD, 0.0f);
        std::vector<float> scores(all_kv.size(), 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t hi = 0; hi < H; ++hi) {
                const float *qh = q_all.data() + (static_cast<size_t>(t) * H + hi) * HD;
                float mx = (hi < sink.size()) ? sink[hi] : -std::numeric_limits<float>::infinity();
                for (size_t k = 0; k < all_kv.size(); ++k) {
                    const float *kvk = all_kv[k];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(kvk[d]);
                    scores[k] = static_cast<float>(dot) * attn_scale;
                    if (scores[k] > mx) mx = scores[k];
                }
                double den = (hi < sink.size()) ? std::exp(static_cast<double>(sink[hi] - mx)) : 0.0;
                float *oh = o_all.data() + (static_cast<size_t>(t) * H + hi) * HD;
                std::fill(oh, oh + HD, 0.0f);
                for (size_t k = 0; k < all_kv.size(); ++k) {
                    const float pr = std::exp(scores[k] - mx);
                    den += static_cast<double>(pr);
                    const float *kvk = all_kv[k];
                    for (uint32_t d = 0; d < HD; ++d) oh[d] += pr * kvk[d];
                }
                const float inv_den = den > 0.0 ? static_cast<float>(1.0 / den) : 0.0f;
                for (uint32_t d = 0; d < HD; ++d) oh[d] *= inv_den;
                dspark_finish_vec_cpu(oh, HD, nullptr, rms_eps, rope_dim, freqs.data(), pos0 + t,
                                      /*inverse=*/true, /*fp8_round=*/true, /*to_bf16=*/false);
            }
        }

        std::vector<float> attn_y(static_cast<size_t>(T) * E, 0.0f);
        if (const auto *woa_e = find(ap + "wo_a.weight")) {
            std::vector<float> woa, wob;
            read_f32(*woa_e, woa);
            read_f32(*find(ap + "wo_b.weight"), wob);
            const uint32_t OG = cfg_.out_group_count;
            const uint32_t OL = cfg_.out_lora_rank;
            const uint32_t per = (H / OG) * HD;
            std::vector<float> oa(static_cast<size_t>(OG) * OL, 0.0f);
            for (uint32_t t = 0; t < T; ++t) {
                const float *ot = o_all.data() + static_cast<size_t>(t) * H * HD;
                for (uint32_t gi = 0; gi < OG; ++gi) {
                    dspark_matvec_f32(woa.data() + static_cast<size_t>(gi) * OL * per, OL, per,
                                      ot + static_cast<size_t>(gi) * per,
                                      oa.data() + static_cast<size_t>(gi) * OL);
                }
                dspark_matvec_f32(wob.data(), E, OG * OL, oa.data(), attn_y.data() + static_cast<size_t>(t) * E);
            }
        } else {
            std::vector<float> wo;
            read_f32(*find(ap + "wo.weight"), wo);
            for (uint32_t t = 0; t < T; ++t) {
                dspark_matvec_f32(wo.data(), E, H * HD, o_all.data() + static_cast<size_t>(t) * H * HD,
                                  attn_y.data() + static_cast<size_t>(t) * E);
            }
        }

        hc_post_cpu(attn_y, h, a_post, a_comb, h_next);
        h.swap(h_next);

        // FFN mHC + MoE + shared experts
        hc_mixes_cpu(h, bp + "hc_ffn", f_pre, f_post, f_comb);
        std::vector<float> fn_w;
        read_f32(*find(bp + "ffn_norm.weight"), fn_w);
        hc_pre_norm_cpu(h, a_pre, fn_w.data(), x_norm);

        std::vector<float> ffn_y(static_cast<size_t>(T) * E, 0.0f);
        const uint32_t NE = cfg_.num_experts;
        const uint32_t KE = std::min(cfg_.num_experts_per_tok, NE);
        const uint32_t FF = cfg_.n_ff;
        if (NE > 0u && KE > 0u && find(mp + "gate.weight") != nullptr) {
            std::vector<float> gw, gb;
            read_f32(*find(mp + "gate.weight"), gw);
            if (const auto *gbe = find(mp + "gate.bias")) read_f32(*gbe, gb);
            std::vector<float> rlog(NE, 0.0f), scores_e(NE, 0.0f);
            std::vector<float> w1, w3, w2, eg(FF), eu(FF), eh(FF), ey(E);
            for (uint32_t t = 0; t < T; ++t) {
                const float *xt = x_norm.data() + static_cast<size_t>(t) * E;
                dspark_matvec_f32(gw.data(), NE, E, xt, rlog.data());
                for (uint32_t e = 0; e < NE; ++e) {
                    const float z = rlog[e];
                    const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                    scores_e[e] = std::sqrt(std::max(0.0f, sp));
                }
                std::vector<uint32_t> order(NE);
                for (uint32_t e = 0; e < NE; ++e) order[e] = e;
                std::partial_sort(order.begin(), order.begin() + KE, order.end(), [&](uint32_t a, uint32_t bb) {
                    const float sa = scores_e[a] + (a < gb.size() ? gb[a] : 0.0f);
                    const float sb = scores_e[bb] + (bb < gb.size() ? gb[bb] : 0.0f);
                    return (sa != sb) ? (sa > sb) : (a < bb);
                });
                float wsum = 0.0f;
                for (uint32_t k = 0; k < KE; ++k) wsum += scores_e[order[k]];
                const float inv_w = routed_scaling / (wsum + 1e-20f);
                for (uint32_t k = 0; k < KE; ++k) {
                    const uint32_t e = order[k];
                    const float wt = scores_e[e] * inv_w;
                    const std::string ep = mp + "experts." + std::to_string(e) + ".";
                    read_f32(*find(ep + "w1.weight"), w1);
                    read_f32(*find(ep + "w3.weight"), w3);
                    read_f32(*find(ep + "w2.weight"), w2);
                    dspark_matvec_f32(w1.data(), FF, E, xt, eg.data());
                    dspark_matvec_f32(w3.data(), FF, E, xt, eu.data());
                    for (uint32_t f = 0; f < FF; ++f) {
                        const float g_cl = (swiglu_limit > 0.0f) ? std::min(eg[f], swiglu_limit) : eg[f];
                        const float u_cl = (swiglu_limit > 0.0f)
                                               ? std::max(-swiglu_limit, std::min(eu[f], swiglu_limit))
                                               : eu[f];
                        const float silu = g_cl / (1.0f + std::exp(-g_cl));
                        eh[f] = silu * u_cl;
                    }
                    dspark_matvec_f32(w2.data(), E, FF, eh.data(), ey.data());
                    float *yt = ffn_y.data() + static_cast<size_t>(t) * E;
                    for (uint32_t i = 0; i < E; ++i) yt[i] += wt * ey[i];
                }
            }
        }
        if (find(mp + "shared_experts.w1.weight") != nullptr) {
            std::vector<float> sw1, sw3, sw2;
            read_f32(*find(mp + "shared_experts.w1.weight"), sw1);
            read_f32(*find(mp + "shared_experts.w3.weight"), sw3);
            read_f32(*find(mp + "shared_experts.w2.weight"), sw2);
            const uint32_t SFF = static_cast<uint32_t>(sw1.size() / E);
            std::vector<float> sg(SFF), su(SFF), sh(SFF), sy(E);
            for (uint32_t t = 0; t < T; ++t) {
                const float *xt = x_norm.data() + static_cast<size_t>(t) * E;
                dspark_matvec_f32(sw1.data(), SFF, E, xt, sg.data());
                dspark_matvec_f32(sw3.data(), SFF, E, xt, su.data());
                for (uint32_t f = 0; f < SFF; ++f) {
                    const float g_cl = (swiglu_limit > 0.0f) ? std::min(sg[f], swiglu_limit) : sg[f];
                    const float u_cl = (swiglu_limit > 0.0f)
                                           ? std::max(-swiglu_limit, std::min(su[f], swiglu_limit))
                                           : su[f];
                    const float silu = g_cl / (1.0f + std::exp(-g_cl));
                    sh[f] = silu * u_cl;
                }
                dspark_matvec_f32(sw2.data(), E, SFF, sh.data(), sy.data());
                float *yt = ffn_y.data() + static_cast<size_t>(t) * E;
                for (uint32_t i = 0; i < E; ++i) yt[i] += sy[i];
            }
        }

        hc_post_cpu(ffn_y, h, f_post, f_comb, h_next);
        h.swap(h_next);
        pre.swap(f_pre);
    }

    // 3. Final collapse xh[T, E] = sum_s pre[t, s] * h[t, s, :], final norm, shared LM head + Markov head.
    std::vector<float> xh(static_cast<size_t>(T) * E, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        float *row = xh.data() + static_cast<size_t>(t) * E;
        for (uint32_t s = 0; s < HC; ++s) {
            const float w = pre[static_cast<size_t>(t) * HC + s];
            const float *hs = h.data() + (static_cast<size_t>(t) * HC + s) * E;
            for (uint32_t e = 0; e < E; ++e) row[e] += w * hs[e];
        }
    }
    if (collapsed_h_out) *collapsed_h_out = xh;

    const std::string zp = "mtp." + std::to_string(nb - 1u) + ".";
    std::vector<float> final_nw;
    if (const auto *fne = find(zp + "norm.weight")) read_f32(*fne, final_nw);
    std::vector<float> mk_emb, mk_head, conf_w, conf_b;
    const uint32_t R = cfg_.markov_rank;
    if (const auto *me = find(zp + "markov_head.embed.weight")) read_f32(*me, mk_emb);
    if (const auto *mh = find(zp + "markov_head.head.weight")) read_f32(*mh, mk_head);
    if (const auto *cw = find(zp + "confidence_head.proj.weight")) read_f32(*cw, conf_w);
    if (const auto *cb = find(zp + "confidence_head.proj.bias")) read_f32(*cb, conf_b);
    const bool has_mk = (mk_emb.size() == static_cast<size_t>(V) * R &&
                         mk_head.size() == static_cast<size_t>(V) * R);

    const double inv_temp = (sample_drafts && std::isfinite(q_temp_scale) && q_temp_scale > 1e-6f)
                                ? (1.0 / static_cast<double>(q_temp_scale))
                                : 1.0;
    uint64_t rng = rng_seed ? rng_seed : 0x243f6a8885a308d3ull;
    auto next_u01 = [&]() -> double {
        uint64_t z = (rng += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    };

    std::vector<float> xn(E, 0.0f), logits(V, 0.0f), bias(V, 0.0f);
    std::vector<int32_t> cand_toks;
    std::vector<float> cand_confs;
    cand_toks.reserve(T);
    cand_confs.reserve(T);

    uint32_t prev_tok = last_token;
    for (uint32_t t = 0; t < T; ++t) {
        const float *xht = xh.data() + static_cast<size_t>(t) * E;
        rms_norm_vec(xht, final_nw.empty() ? nullptr : final_nw.data(), E, rms_eps, xn.data());
        matvec_gguf(target_lm_head, xn.data(), logits.data());
        if (has_mk) {
            const float *me_row = mk_emb.data() + static_cast<size_t>(prev_tok) * R;
            dspark_matvec_f32(mk_head.data(), V, R, me_row, bias.data());
            for (uint32_t v = 0; v < V; ++v) logits[v] += bias[v];
        }

        int32_t best = 0;
        float mx = logits[0];
        for (uint32_t v = 1; v < V; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = static_cast<int32_t>(v);
            }
        }
        if (!std::isfinite(mx)) break;

        int32_t picked = best;
        double denom = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            const double d = static_cast<double>(logits[v] - mx) * inv_temp;
            if (d > -60.0) denom += std::exp(d);
        }
        if (sample_drafts && denom > 0.0) {
            const double target_u = next_u01() * denom;
            double acc = 0.0;
            picked = static_cast<int32_t>(V - 1u);
            for (uint32_t v = 0; v < V; ++v) {
                const double d = static_cast<double>(logits[v] - mx) * inv_temp;
                if (d > -60.0) acc += std::exp(d);
                if (acc >= target_u) {
                    picked = static_cast<int32_t>(v);
                    break;
                }
            }
        }

        float conf = 1.0f;
        if (has_mk && conf_w.size() == static_cast<size_t>(E + R)) {
            double acc = conf_b.empty() ? 0.0 : static_cast<double>(conf_b[0]);
            for (uint32_t i = 0; i < E; ++i) acc += static_cast<double>(conf_w[i]) * static_cast<double>(xht[i]);
            const float *me_row = mk_emb.data() + static_cast<size_t>(prev_tok) * R;
            for (uint32_t r = 0; r < R; ++r) acc += static_cast<double>(conf_w[E + r]) * static_cast<double>(me_row[r]);
            conf = static_cast<float>(1.0 / (1.0 + std::exp(-acc)));
        } else if (conf_w.size() == static_cast<size_t>(E)) {
            double acc = conf_b.empty() ? 0.0 : static_cast<double>(conf_b[0]);
            for (uint32_t i = 0; i < E; ++i) acc += static_cast<double>(conf_w[i]) * static_cast<double>(xht[i]);
            conf = static_cast<float>(1.0 / (1.0 + std::exp(-acc)));
        } else if (denom > 0.0) {
            const double dp = static_cast<double>(logits[static_cast<size_t>(picked)] - mx) * inv_temp;
            conf = (dp > -60.0) ? static_cast<float>(std::exp(dp) / denom) : 0.0f;
        } else {
            conf = 0.0f;
        }
        cand_toks.push_back(picked);
        cand_confs.push_back(conf);
        prev_tok = static_cast<uint32_t>(picked);
    }

    const uint32_t keep = trim_drafts_by_confidence(
        cand_confs.data(), static_cast<uint32_t>(cand_confs.size()), p_min, cum_min);
    tokens_out.assign(cand_toks.begin(), cand_toks.begin() + keep);
    conf_out.assign(cand_confs.begin(), cand_confs.begin() + keep);
    return keep;
}

uint64_t DSparkXs2Loader::estimate_vram_bytes(uint32_t n_embd) const {
    const uint64_t scratch = static_cast<uint64_t>(std::max<uint32_t>(2u, cfg_.block_size)) *
                             (static_cast<uint64_t>(std::max<uint32_t>(64u, n_embd)) * 12u +
                              static_cast<uint64_t>(cfg_.markov_rank) * 8u) *
                             sizeof(float);
    return total_tensor_bytes_ + scratch;
}

uint32_t DSparkXs2Loader::propose_tokens(const float *hidden_e, uint32_t n_embd, uint32_t last_token,
                                         uint32_t n_max, float p_min, float cum_min,
                                         const q4::gguf_tensor *target_tok_embd,
                                         const q4::gguf_tensor *target_lm_head,
                                         std::vector<int32_t> &tokens_out,
                                         std::vector<float> &conf_out) const {
    return propose_tokens_ext(hidden_e, n_embd, last_token, n_max, p_min, cum_min, target_tok_embd,
                              target_lm_head, /*sample_drafts=*/false, /*q_temp_scale=*/1.0f,
                              /*rng_seed=*/0ull, tokens_out, conf_out, nullptr);
}

uint32_t DSparkXs2Loader::propose_tokens_ext(const float *hidden_e, uint32_t n_embd, uint32_t last_token,
                                             uint32_t n_max, float p_min, float cum_min,
                                             const q4::gguf_tensor *target_tok_embd,
                                             const q4::gguf_tensor *target_lm_head,
                                             bool sample_drafts, float q_temp_scale, uint64_t rng_seed,
                                             std::vector<int32_t> &tokens_out,
                                             std::vector<float> &conf_out,
                                             std::vector<float> *final_hidden_out) const {
    tokens_out.clear();
    conf_out.clear();
    if (final_hidden_out) final_hidden_out->clear();
    if (!hidden_e || !target_tok_embd || !target_lm_head || n_embd == 0 || n_max == 0) return 0;
    const uint32_t V = static_cast<uint32_t>(target_lm_head->ne[1]);
    if (V == 0 || last_token >= V) return 0;
    if (target_tok_embd->ne[0] != static_cast<int64_t>(n_embd) ||
        target_lm_head->ne[0] != static_cast<int64_t>(n_embd)) {
        throw q4::error("DSparkXs2Loader: target embedding/lm_head width mismatch");
    }

    if (cfg_.has_full_layers) {
        std::vector<float> xh;
        const uint32_t got = propose_full_layers_cpu(
            nullptr, 0u, last_token, n_max, p_min, cum_min, target_tok_embd, target_lm_head,
            cfg_.hc_mult, cfg_.sliding_window, cfg_.rope_dim, cfg_.rope_theta, cfg_.rms_eps, cfg_.hc_eps,
            cfg_.hc_sinkhorn_iters, cfg_.routed_scaling_factor, cfg_.swiglu_limit, sample_drafts,
            q_temp_scale, rng_seed, tokens_out, conf_out, final_hidden_out ? &xh : nullptr);
        if (final_hidden_out && !xh.empty() && xh.size() >= n_embd) {
            final_hidden_out->assign(xh.end() - static_cast<ptrdiff_t>(n_embd), xh.end());
        }
        return got;
    }

    const uint32_t block_drafts = cfg_.block_size > 1u ? (cfg_.block_size - 1u) : 1u;
    const uint32_t cap = std::min<uint32_t>(n_max, block_drafts);
    const size_t emb_rb = q4::row_bytes(target_tok_embd->type, n_embd);

    std::vector<float> fc_w;
    if (const auto *e_fc = find("dspark.fc.weight")) {
        read_f32(*e_fc, fc_w);
    }
    std::vector<float> conf_w;
    if (const auto *e_cw = find("confidence_head.weight")) {
        read_f32(*e_cw, conf_w);
    } else if (const auto *e_cw2 = find("dspark.confidence_head.weight")) {
        read_f32(*e_cw2, conf_w);
    }

    std::vector<float> state(hidden_e, hidden_e + n_embd);
    std::vector<float> emb(n_embd, 0.0f);
    std::vector<float> next_h(n_embd, 0.0f);
    std::vector<float> logits(V, 0.0f);
    std::vector<int32_t> cand_toks;
    std::vector<float> cand_confs;
    cand_toks.reserve(cap);
    cand_confs.reserve(cap);

    const double inv_temp = (sample_drafts && std::isfinite(q_temp_scale) && q_temp_scale > 1e-6f)
                                ? (1.0 / static_cast<double>(q_temp_scale))
                                : 1.0;
    uint64_t rng = rng_seed ? rng_seed : 0x243f6a8885a308d3ull;
    auto next_u01 = [&]() -> double {
        uint64_t z = (rng += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return static_cast<double>((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0);
    };

    uint32_t tok = last_token;
    for (uint32_t step = 0; step < cap; ++step) {
        if (target_tok_embd->type == q4::T_F32) {
            std::memcpy(emb.data(), target_tok_embd->data + static_cast<size_t>(tok) * emb_rb,
                        static_cast<size_t>(n_embd) * sizeof(float));
        } else {
            q4::dequantize_row(target_tok_embd->type,
                               target_tok_embd->data + static_cast<size_t>(tok) * emb_rb,
                               emb.data(), n_embd);
        }
        if (fc_w.size() == static_cast<size_t>(n_embd) * n_embd) {
            for (uint32_t o = 0; o < n_embd; ++o) {
                double acc = 0.0;
                const float *rw = fc_w.data() + static_cast<size_t>(o) * n_embd;
                for (uint32_t i = 0; i < n_embd; ++i) {
                    acc += static_cast<double>(rw[i]) * static_cast<double>(state[i] + emb[i]);
                }
                next_h[o] = static_cast<float>(acc);
            }
        } else if (fc_w.size() == static_cast<size_t>(n_embd)) {
            for (uint32_t i = 0; i < n_embd; ++i) {
                next_h[i] = state[i] + fc_w[i] * emb[i];
            }
        } else {
            for (uint32_t i = 0; i < n_embd; ++i) {
                next_h[i] = 0.5f * (state[i] + emb[i]);
            }
        }
        rms_norm_vec(next_h.data(), nullptr, n_embd, 1e-6f, next_h.data());
        matvec_gguf(target_lm_head, next_h.data(), logits.data());

        int32_t best = 0;
        float mx = logits[0];
        for (uint32_t v = 1; v < V; ++v) {
            if (logits[v] > mx) {
                mx = logits[v];
                best = static_cast<int32_t>(v);
            }
        }
        if (!std::isfinite(mx)) break;

        int32_t picked = best;
        double denom = 0.0;
        for (uint32_t v = 0; v < V; ++v) {
            const double d = static_cast<double>(logits[v] - mx) * inv_temp;
            if (d > -60.0) denom += std::exp(d);
        }
        if (sample_drafts && denom > 0.0) {
            const double target_u = next_u01() * denom;
            double acc = 0.0;
            picked = static_cast<int32_t>(V - 1u);
            for (uint32_t v = 0; v < V; ++v) {
                const double d = static_cast<double>(logits[v] - mx) * inv_temp;
                if (d > -60.0) acc += std::exp(d);
                if (acc >= target_u) {
                    picked = static_cast<int32_t>(v);
                    break;
                }
            }
        }

        float conf = 1.0f;
        if (conf_w.size() == static_cast<size_t>(n_embd)) {
            double acc = 0.0;
            for (uint32_t i = 0; i < n_embd; ++i) acc += static_cast<double>(conf_w[i]) * next_h[i];
            conf = static_cast<float>(1.0 / (1.0 + std::exp(-acc)));
        } else if (denom > 0.0) {
            const double dp = static_cast<double>(logits[static_cast<size_t>(picked)] - mx) * inv_temp;
            conf = (dp > -60.0) ? static_cast<float>(std::exp(dp) / denom) : 0.0f;
        } else {
            conf = 0.0f;
        }
        cand_toks.push_back(picked);
        cand_confs.push_back(conf);
        state = next_h;
        tok = static_cast<uint32_t>(picked);
    }

    const uint32_t keep = trim_drafts_by_confidence(
        cand_confs.data(), static_cast<uint32_t>(cand_confs.size()), p_min, cum_min);
    tokens_out.assign(cand_toks.begin(), cand_toks.begin() + keep);
    conf_out.assign(cand_confs.begin(), cand_confs.begin() + keep);
    if (final_hidden_out) *final_hidden_out = state;
    return keep;
}

// -----------------------------------------------------------------------------
// Unified probe + confidence trimmer
// -----------------------------------------------------------------------------

ExternalDrafterSummary probe_external_drafter_opened(std::unique_ptr<q4::gguf_model_file> gf) {
    if (!gf) throw q4::error("probe_external_drafter_opened: null gguf_model_file");
    const std::string path = gf->path();
    std::string arch;
    gf->get("general.architecture", arch);
    if (arch == "hy_v4_flash_dfly") {
        auto df = DFly2Loader::load_from_opened(std::move(gf));
        return df->summary();
    }

    ExternalDrafterSummary s;
    s.path = path;
    s.architecture = arch;
    gf->get("general.name", s.name);
    s.n_tensors = static_cast<uint32_t>(gf->tensors().size());
    for (const auto &t : gf->tensors()) s.weight_bytes += t.nbytes;

    if (arch == "dflash") {
        std::string feat;
        gf->get("dflash.target_feature", feat);
        s.kind = (feat == "hc_mixed") ? ExternalDrafterKind::DFlash2 : ExternalDrafterKind::DSparkGguf;
        gf->get("dflash.block_count", s.n_layers);
        gf->get("dflash.embedding_length", s.n_embd);
        gf->get("dflash.feed_forward_length", s.n_ff);
        gf->get("dflash.attention.head_count", s.n_heads);
        uint32_t blk = 0;
        if (gf->get("dflash.block_size", blk) && blk > 1) s.max_draft_tokens = blk - 1;
        gf->get_arr("dflash.target_layers", s.target_layers);
        return s;
    }

    if (gf->tensor("mtp.fc.weight") != nullptr || gf->tensor("blk.0.mtp.fc.weight") != nullptr) {
        s.kind = ExternalDrafterKind::MtpGguf;
        s.max_draft_tokens = 1;
        return s;
    }

    s.kind = ExternalDrafterKind::Unknown;
    return s;
}

ExternalDrafterSummary probe_external_drafter(const std::string &path) {
    const std::string low = to_lower_ascii(path);
    if (ends_with(low, ".json") || ends_with(low, ".bin")) {
        auto ds = DSparkXs2Loader::load(path);
        return ds->summary();
    }
    return probe_external_drafter_opened(q4::gguf_model_file::open(path));
}

ExternalDrafterSummary probe_external_drafter_verified(
    const std::shared_ptr<const q4::check::verified_shard_set> &verified,
    std::unique_ptr<q4::gguf_model_file> opened_gguf) {
    if (opened_gguf) {
        return probe_external_drafter_opened(std::move(opened_gguf));
    }
    auto ds = DSparkXs2Loader::load_verified(verified);
    return ds->summary();
}

uint32_t trim_drafts_by_confidence(const float *confidences, uint32_t n_drafts, float per_token_floor,
                                   float cumulative_floor) {
    if (!confidences || n_drafts == 0) return 0;
    double cum = 1.0;
    uint32_t keep = 0;
    for (uint32_t i = 0; i < n_drafts; ++i) {
        const float p = confidences[i];
        if (!std::isfinite(p) || p < per_token_floor) break;
        cum *= static_cast<double>(std::max(0.0f, std::min(1.0f, p)));
        if (cumulative_floor > 0.0f && cum < static_cast<double>(cumulative_floor)) break;
        ++keep;
    }
    return keep;
}

// -----------------------------------------------------------------------------
// DS4_DSPARK_VRAM Auto-Yield Policy
// -----------------------------------------------------------------------------

DSparkVramDecision evaluate_dspark_vram_yield(uint64_t required_bytes, uint64_t free_vram_bytes,
                                              uint64_t reserve_bytes, const char *env_override) {
    DSparkVramDecision d{};
    d.required_bytes = required_bytes;
    d.free_vram_bytes = free_vram_bytes;
    d.reserve_bytes = reserve_bytes;
    const uint64_t avail = free_vram_bytes > reserve_bytes ? (free_vram_bytes - reserve_bytes) : 0ull;
    d.budget_bytes = avail;

    const char *raw = env_override != nullptr ? env_override : std::getenv("DS4_DSPARK_VRAM");
    std::string val;
    if (raw) {
        val = to_lower_ascii(raw);
        while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) val.erase(val.begin());
        while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) val.pop_back();
    }

    if (val == "0" || val == "off" || val == "false" || val == "no") {
        d.allow_dspark = false;
        d.auto_yielded = true;
        d.budget_bytes = 0;
        d.reason = "DS4_DSPARK_VRAM disabled DSpark drafter";
        return d;
    }

    bool has_explicit_budget = false;
    uint64_t explicit_budget = 0;
    if (!val.empty() && val != "auto" && val != "on" && val != "true") {
        char *end = nullptr;
        const double num = std::strtod(val.c_str(), &end);
        if (end && end != val.c_str() && std::isfinite(num) && num >= 0.0) {
            std::string unit(end);
            while (!unit.empty() && std::isspace(static_cast<unsigned char>(unit.front()))) unit.erase(unit.begin());
            uint64_t mult = 1024ull * 1024ull;  // default MiB
            if (unit == "b" || unit == "bytes") mult = 1ull;
            else if (unit == "k" || unit == "kb" || unit == "kib") mult = 1024ull;
            else if (unit == "m" || unit == "mb" || unit == "mib" || unit.empty()) mult = 1024ull * 1024ull;
            else if (unit == "g" || unit == "gb" || unit == "gib") mult = 1024ull * 1024ull * 1024ull;
            explicit_budget = static_cast<uint64_t>(num * static_cast<double>(mult));
            has_explicit_budget = true;
        }
    }

    if (has_explicit_budget) {
        d.budget_bytes = std::min<uint64_t>(avail, explicit_budget);
        if (required_bytes > explicit_budget) {
            d.allow_dspark = false;
            d.auto_yielded = true;
            d.reason = "DS4_DSPARK_VRAM budget auto-yield (required exceeds configured cap)";
            return d;
        }
    }

    if (required_bytes > avail) {
        d.allow_dspark = false;
        d.auto_yielded = true;
        d.reason = "DS4_DSPARK_VRAM auto-yield (tight free VRAM headroom)";
        return d;
    }

    d.allow_dspark = true;
    d.auto_yielded = false;
    d.reason = "ok";
    return d;
}

DSparkTrunkAutoYieldDecision evaluate_dspark_trunk_auto_yield(
    uint64_t trunk_routed_bytes, uint64_t remaining_vram_bytes,
    const char *auto_yield_env, const char *threshold_env,
    const char *hot_env, const char *explicit_draft_vram_env) {
    DSparkTrunkAutoYieldDecision out{};
    const char *raw_en = auto_yield_env != nullptr ? auto_yield_env : std::getenv("MAYA_DS4_DSPARK_AUTO_YIELD");
    std::string en = raw_en ? to_lower_ascii(raw_en) : std::string();
    while (!en.empty() && std::isspace(static_cast<unsigned char>(en.front()))) en.erase(en.begin());
    while (!en.empty() && std::isspace(static_cast<unsigned char>(en.back()))) en.pop_back();
    out.policy_enabled = (en == "1" || en == "true" || en == "on" || en == "yes");

    const char *raw_thr = threshold_env != nullptr ? threshold_env : std::getenv("MAYA_DS4_DSPARK_AUTO_YIELD_THRESHOLD");
    if (raw_thr && *raw_thr) {
        char *end = nullptr;
        const double v = std::strtod(raw_thr, &end);
        if (end && end != raw_thr && std::isfinite(v) && v > 0.0 && v <= 1.0) {
            out.threshold = v;
        }
    }

    const char *raw_hot = hot_env != nullptr ? hot_env : std::getenv("MAYA_DS4_DSPARK_AUTO_YIELD_HOT");
    if (raw_hot && *raw_hot) {
        char *end = nullptr;
        const long long h = std::strtoll(raw_hot, &end, 10);
        if (end && end != raw_hot && h >= 0 && h <= 1024) {
            out.max_hot_per_block = static_cast<uint32_t>(h);
        }
    }

    out.trunk_fit_share = (trunk_routed_bytes == 0)
                              ? 1.0
                              : std::min(1.0, static_cast<double>(remaining_vram_bytes) /
                                                  static_cast<double>(trunk_routed_bytes));

    const char *raw_cap = explicit_draft_vram_env != nullptr ? explicit_draft_vram_env : std::getenv("MAYA_DS4_DRAFT_VRAM");
    if (!raw_cap || !*raw_cap) {
        const char *ds_vram = std::getenv("DS4_DSPARK_VRAM");
        if (ds_vram && *ds_vram) {
            const std::string low = to_lower_ascii(ds_vram);
            if (low != "auto" && low != "on" && low != "true") {
                raw_cap = ds_vram;
            }
        }
    }
    if (raw_cap && *raw_cap) {
        out.explicit_cap_wins = true;
        out.yield_to_cpu = false;
        out.reason = "explicit MAYA_DS4_DRAFT_VRAM / DS4_DSPARK_VRAM cap overrides auto-yield";
        return out;
    }

    if (!out.policy_enabled) {
        out.yield_to_cpu = false;
        out.reason = "MAYA_DS4_DSPARK_AUTO_YIELD off (default)";
        return out;
    }

    if (trunk_routed_bytes > 0 && out.trunk_fit_share < out.threshold) {
        out.yield_to_cpu = true;
        out.reason = "MAYA_DS4_DSPARK_AUTO_YIELD triggered (trunk routed expert fit below threshold)";
        return out;
    }

    out.yield_to_cpu = false;
    out.reason = "MAYA_DS4_DSPARK_AUTO_YIELD: trunk fit meets threshold";
    return out;
}

// -----------------------------------------------------------------------------
// MAYA_NC_MTP_DRAFT_VOCAB / MAYA_NC_MTP_DRAFT_VOCAB_FILE / MAYA_NC_MTP_DRAFT_VOCAB_DYN
// Short Draft Vocab Cap, Custom Vocabulary File Loading, and Dynamic Ring Extension
// -----------------------------------------------------------------------------

bool DraftVocabRemap::load_vocab_file(const char *path, uint32_t full_vocab,
                                      uint32_t max_entries, std::vector<int32_t> &out_ids) {
    out_ids.clear();
    if (!path || !*path || full_vocab == 0) return false;
    std::FILE *fp = std::fopen(path, "rb");
    if (!fp) return false;
    std::vector<uint8_t> seen(full_vocab, 0u);
    int32_t buf[4096];
    while (true) {
        const size_t n = std::fread(buf, sizeof(int32_t), 4096, fp);
        if (n == 0) break;
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = buf[i];
            if (id < 0 || static_cast<uint32_t>(id) >= full_vocab) continue;
            if (seen[static_cast<size_t>(id)]) continue;
            seen[static_cast<size_t>(id)] = 1u;
            out_ids.push_back(id);
            if (max_entries > 0 && out_ids.size() >= static_cast<size_t>(max_entries)) {
                std::fclose(fp);
                return !out_ids.empty();
            }
        }
    }
    std::fclose(fp);
    return !out_ids.empty();
}

void DraftVocabRemap::reset() {
    active_ = false;
    full_vocab_ = 0;
    base_vocab_ = 0;
    dyn_slots_ = 0;
    dyn_next_ = 0;
    draft_vocab_ = 0;
    remap_.clear();
    present_.clear();
}

void DraftVocabRemap::configure_from_env(uint32_t full_vocab,
                                         const char *env_override,
                                         const char *file_override,
                                         const char *dyn_override) {
    reset();
    full_vocab_ = full_vocab;
    if (full_vocab == 0) return;

    const char *raw = env_override != nullptr ? env_override : std::getenv("MAYA_NC_MTP_DRAFT_VOCAB");
    uint32_t base_k = 0;
    if (raw && *raw) {
        char *end = nullptr;
        const long long parsed = std::strtoll(raw, &end, 10);
        if (end && end != raw && parsed > 0 && static_cast<uint64_t>(parsed) < static_cast<uint64_t>(full_vocab)) {
            base_k = static_cast<uint32_t>(parsed);
        }
    }

    const char *dyn_raw = dyn_override != nullptr ? dyn_override : std::getenv("MAYA_NC_MTP_DRAFT_VOCAB_DYN");
    uint32_t dyn_k = 0;
    if (dyn_raw && *dyn_raw) {
        char *end = nullptr;
        const long long parsed = std::strtoll(dyn_raw, &end, 10);
        if (end && end != dyn_raw && parsed > 0) {
            dyn_k = static_cast<uint32_t>(std::min<long long>(parsed, static_cast<long long>(full_vocab)));
        }
    }

    const char *file_path = file_override != nullptr ? file_override : std::getenv("MAYA_NC_MTP_DRAFT_VOCAB_FILE");
    if (file_path && *file_path) {
        std::vector<int32_t> file_ids;
        const uint32_t want_total = (base_k > 0) ? (base_k + dyn_k) : 0u;
        if (load_vocab_file(file_path, full_vocab, want_total, file_ids)) {
            const uint32_t eff_base = (base_k > 0)
                ? std::min<uint32_t>(base_k, static_cast<uint32_t>(file_ids.size()))
                : static_cast<uint32_t>(file_ids.size());
            if (eff_base > 0 && eff_base < full_vocab) {
                const uint32_t max_dyn = full_vocab - eff_base;
                const uint32_t eff_dyn = std::min<uint32_t>(dyn_k, max_dyn);
                configure(full_vocab, eff_base, &file_ids, eff_dyn);
                return;
            }
        }
    }

    if (base_k == 0) return;
    const uint32_t eff_dyn = std::min<uint32_t>(dyn_k, full_vocab - base_k);
    configure(full_vocab, base_k, nullptr, eff_dyn);
}

void DraftVocabRemap::configure(uint32_t full_vocab, uint32_t short_vocab,
                                const std::vector<int32_t> *remap,
                                uint32_t dynamic_slots) {
    reset();
    full_vocab_ = full_vocab;
    if (full_vocab == 0 || short_vocab == 0 || short_vocab >= full_vocab) return;

    const uint32_t eff_dyn = std::min<uint32_t>(dynamic_slots, full_vocab - short_vocab);
    const uint32_t total = short_vocab + eff_dyn;

    if (remap != nullptr) {
        if (remap->size() < static_cast<size_t>(short_vocab)) {
            throw q4::error("DraftVocabRemap: remap table smaller than short_vocab");
        }
        present_.assign(full_vocab, 0u);
        remap_.reserve(total);
        for (uint32_t i = 0; i < short_vocab; ++i) {
            const int32_t id = (*remap)[static_cast<size_t>(i)];
            if (id < 0 || static_cast<uint32_t>(id) >= full_vocab) {
                throw q4::error("DraftVocabRemap: remapped token id out of target vocabulary range");
            }
            remap_.push_back(id);
            present_[static_cast<size_t>(id)] = 1u;
        }
        // Pre-seed dynamic ring slots with subsequent entries from remap if provided, else unused IDs.
        for (size_t i = short_vocab; i < remap->size() && remap_.size() < static_cast<size_t>(total); ++i) {
            const int32_t id = (*remap)[i];
            if (id >= 0 && static_cast<uint32_t>(id) < full_vocab && !present_[static_cast<size_t>(id)]) {
                remap_.push_back(id);
                present_[static_cast<size_t>(id)] = 1u;
            }
        }
        for (uint32_t id = 0; id < full_vocab && remap_.size() < static_cast<size_t>(total); ++id) {
            if (!present_[static_cast<size_t>(id)]) {
                remap_.push_back(static_cast<int32_t>(id));
                present_[static_cast<size_t>(id)] = 1u;
            }
        }
    } else if (eff_dyn > 0) {
        present_.assign(full_vocab, 0u);
        remap_.resize(total);
        for (uint32_t i = 0; i < total; ++i) {
            remap_[i] = static_cast<int32_t>(i);
            present_[i] = 1u;
        }
    }

    base_vocab_ = short_vocab;
    dyn_slots_ = eff_dyn;
    dyn_next_ = 0;
    draft_vocab_ = total;
    active_ = true;
}

int32_t DraftVocabRemap::note_token(int32_t full_id) {
    if (!active_ || dyn_slots_ == 0 || full_id < 0 || static_cast<uint32_t>(full_id) >= full_vocab_) {
        return -1;
    }
    if (present_.size() != full_vocab_ || remap_.size() < static_cast<size_t>(base_vocab_ + dyn_slots_)) {
        return -1;
    }
    if (present_[static_cast<size_t>(full_id)]) {
        return -1;
    }
    const uint32_t slot = base_vocab_ + (dyn_next_ % dyn_slots_);
    ++dyn_next_;
    const int32_t evicted = remap_[slot];
    if (evicted >= 0 && static_cast<uint32_t>(evicted) < full_vocab_) {
        present_[static_cast<size_t>(evicted)] = 0u;
    }
    remap_[slot] = full_id;
    present_[static_cast<size_t>(full_id)] = 1u;
    return static_cast<int32_t>(slot);
}

int32_t DraftVocabRemap::to_target_token(int32_t short_id) const {
    if (short_id < 0) return -1;
    if (!active_) {
        return static_cast<uint32_t>(short_id) < full_vocab_ ? short_id : -1;
    }
    if (static_cast<uint32_t>(short_id) >= draft_vocab_) return -1;
    if (!remap_.empty()) {
        return remap_[static_cast<size_t>(short_id)];
    }
    return short_id;
}

}  // namespace maya::draft
