// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Loader of vision projector (mmproj) GGUFs across all 6 vision-capable model families
// (qwen3vl_merger, inkling2v, pixtral/nemochonk, glm4v, moonvit, hy_v4_flash). See q4_mmproj.h.

#include "q4_mmproj.h"

#include "q4_quant.h"

#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace q4 {

const char * mmproj_family_name(mmproj_family f) {
    switch (f) {
        case mmproj_family::qwen3vl_merger: return "qwen3vl_merger";
        case mmproj_family::inkling2v:      return "inkling2v";
        case mmproj_family::pixtral:        return "pixtral";
        case mmproj_family::glm4v:          return "glm4v";
        case mmproj_family::moonvit:        return "moonvit";
        case mmproj_family::hy_v4_flash:    return "hy_v4_flash";
    }
    return "unknown";
}

namespace {

std::string fmt(const char * f, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

std::string shape_of(const gguf_tensor & t) {
    std::string s = "[";
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        s += fmt("%s%lld", d ? ", " : "", (long long) t.ne[d]);
    }
    return s + "]";
}

std::string blk(uint32_t il, const char * what) { return fmt("v.blk.%u.%s", il, what); }
std::string nc_blk(uint32_t il, const char * what) {
    return fmt("vision_encoder.transformer.layers.%u.%s", il, what);
}

bool parse_projector_family(const std::string & proj, mmproj_family & out) {
    if (proj == "qwen3vl_merger") {
        out = mmproj_family::qwen3vl_merger;
        return true;
    }
    if (proj == "hy_v4_flash") {
        out = mmproj_family::hy_v4_flash;
        return true;
    }
    if (proj == "inkling2v" || proj == "ik2_merger") {
        out = mmproj_family::inkling2v;
        return true;
    }
    if (proj == "pixtral" || proj == "nemochonk" || proj == "patch_merge") {
        out = mmproj_family::pixtral;
        return true;
    }
    if (proj == "glm4v" || proj == "glm53_merger" || proj == "siglip_merger") {
        out = mmproj_family::glm4v;
        return true;
    }
    if (proj == "moonvit" || proj == "deepseek_vl" || proj == "ds4_merger") {
        out = mmproj_family::moonvit;
        return true;
    }
    return false;
}

class checker {
public:
    checker(const gguf_model_file & f, const std::string & path) : f_(f), path_(path) {}

    // A tensor with exactly these dimensions (ggml order); nullptr when absent and optional.
    const gguf_tensor * get(const std::string & name, std::initializer_list<int64_t> ne, bool required = true) const {
        const gguf_tensor * t = f_.tensor(name);
        if (!t) {
            if (required) {
                throw error(path_ + ": the mmproj has no tensor " + name + " (not a Qwen3-VL vision projector?)");
            }
            return nullptr;
        }
        bool ok = t->n_dims == ne.size();
        size_t d = 0;
        for (int64_t want : ne) {
            ok = ok && t->ne[d] == want;
            ++d;
        }
        if (!ok) {
            std::string want = "[";
            d = 0;
            for (int64_t v : ne) {
                want += fmt("%s%lld", d++ ? ", " : "", (long long) v);
            }
            throw error(path_ + ": tensor " + name + " has shape " + shape_of(*t) + ", the tower needs " + want + "]");
        }
        if (!quant_can_dequantize(t->type)) {
            throw error(path_ + ": tensor " + name + " has type " + type_name(t->type) +
                        ", which this engine cannot read");
        }
        return t;
    }

    const gguf_tensor * get_either(const std::string & a, const std::string & b,
                                   std::initializer_list<int64_t> ne, bool required = true) const {
        if (f_.tensor(a)) return get(a, ne, required);
        if (!b.empty() && f_.tensor(b)) return get(b, ne, required);
        if (required) {
            throw error(path_ + ": the mmproj has no tensor " + a + (b.empty() ? "" : (" or " + b)));
        }
        return nullptr;
    }

    uint32_t u32(const std::string & key) const {
        uint32_t v = 0;
        if (!f_.get(key, v)) {
            throw error(path_ + ": the mmproj has no key " + key + " (not a Qwen3-VL vision projector?)");
        }
        return v;
    }

    uint32_t u32_either(const std::string & k1, const std::string & k2, bool required = true, uint32_t def = 0) const {
        uint32_t v = 0;
        if (f_.get(k1, v)) return v;
        if (!k2.empty() && f_.get(k2, v)) return v;
        if (required) {
            throw error(path_ + ": the mmproj has no key " + k1);
        }
        return def;
    }

private:
    const gguf_model_file & f_;
    const std::string &     path_;
};

}  // namespace

std::unique_ptr<mmproj> mmproj::load(const std::string & path, const mmproj_options & opt) {
    return load_from_opened(gguf_model_file::open(path), opt);
}

std::unique_ptr<mmproj> mmproj::load_from_opened(std::unique_ptr<gguf_model_file> file, const mmproj_options & opt) {
    if (!file) {
        throw error("mmproj::load_from_opened: null gguf_model_file");
    }
    std::unique_ptr<mmproj> m(new mmproj());
    m->file_ = std::move(file);
    const gguf_model_file & f    = *m->file_;
    const std::string &     path = f.path();
    mmproj_hparams &        hp   = m->hp_;
    mmproj_tensors &        w    = m->w_;
    const checker           c(f, path);

    // --- what the file is ------------------------------------------------------------------------------------------
    std::string arch;
    if (f.get("general.architecture", arch) && arch != "clip") {
        throw error(path + ": not a vision projector (general.architecture is \"" + arch + "\", an mmproj says \"clip\")");
    }
    bool has_vision = false;
    f.get("clip.has_vision_encoder", has_vision);
    if (!has_vision) {
        throw error(path + ": the mmproj has no vision encoder (clip.has_vision_encoder is not true)");
    }
    // mtmd: clip.projector_type, else clip.vision.projector_type (files with several encoders)
    if (!f.get("clip.projector_type", hp.projector) || hp.projector.empty()) {
        f.get("clip.vision.projector_type", hp.projector);
    }
    if (!parse_projector_family(hp.projector, hp.family)) {
        throw error(path + ": projector \"" + hp.projector +
                    "\" is not a supported vision projector (qwen3vl_merger, inkling2v, pixtral, glm4v, moonvit, "
                    "hy_v4_flash)");
    }
    const bool is_qwen3vl  = (hp.family == mmproj_family::qwen3vl_merger);
    const bool is_hy4      = (hp.family == mmproj_family::hy_v4_flash);
    const bool is_inkling  = (hp.family == mmproj_family::inkling2v);
    const bool is_pixtral  = (hp.family == mmproj_family::pixtral);
    const bool is_glm4v    = (hp.family == mmproj_family::glm4v);
    const bool is_moonvit  = (hp.family == mmproj_family::moonvit);

    // --- hyperparameters (load_hparams) ------------------------------------------------------------------------------
    hp.n_embd         = c.u32_either("clip.vision.embedding_length",
                                     is_pixtral ? "nemochonk.vision_encoder.hidden_size" : "");
    hp.n_head         = c.u32_either("clip.vision.attention.head_count",
                                     is_pixtral ? "nemochonk.vision_encoder.num_attention_heads" : "");
    hp.n_ff           = c.u32_either("clip.vision.feed_forward_length",
                                     is_pixtral ? "nemochonk.vision_encoder.intermediate_size" : "");
    hp.n_layer        = c.u32_either("clip.vision.block_count",
                                     is_pixtral ? "nemochonk.vision_encoder.num_hidden_layers" : "");
    hp.projection_dim = c.u32_either("clip.vision.projection_dim", "", !is_pixtral, 0);
    hp.image_size     = c.u32_either("clip.vision.image_size",
                                     is_pixtral ? "nemochonk.vision_encoder.max_image_size" : "",
                                     is_qwen3vl || is_hy4, 0);
    hp.patch_size     = c.u32_either("clip.vision.patch_size",
                                     is_pixtral ? "nemochonk.vision_encoder.patch_size" : "");
    if (!f.get("clip.vision.attention.layer_norm_epsilon", hp.eps)) {
        if (is_qwen3vl || is_hy4) {
            throw error(path + ": the mmproj has no key clip.vision.attention.layer_norm_epsilon");
        }
        hp.eps = 1e-5f;
    }
    if (!f.get("clip.vision.rope.freq_base", hp.rope_theta)) {
        f.get("nemochonk.vision_encoder.rope_theta", hp.rope_theta);
    }
    if (!std::isfinite(hp.rope_theta) || hp.rope_theta <= 0.0f) {
        hp.rope_theta = 10000.0f;
    }
    uint32_t head_dim = 0;
    f.get("clip.vision.attention.head_dim", head_dim);
    if (hp.n_embd == 0 || hp.n_head == 0 || hp.n_layer == 0 || hp.n_ff == 0 || hp.patch_size == 0) {
        throw error(path + fmt(": implausible vision sizes (width %u, %u heads, %u layers, ffn %u, patch %u)", hp.n_embd,
                               hp.n_head, hp.n_layer, hp.n_ff, hp.patch_size));
    }
    hp.d_head = head_dim > 0 ? head_dim : hp.n_embd / hp.n_head;
    if (hp.d_head * hp.n_head != hp.n_embd || hp.d_head % 2 != 0 || hp.d_head < 4) {
        throw error(path + fmt(": %u heads of %u do not make the vision width %u (the head size must be even and at "
                               "least 4)",
                               hp.n_head, hp.d_head, hp.n_embd));
    }
    if (!(hp.eps >= 0.0f) || !std::isfinite(hp.eps)) {
        throw error(path + ": the LayerNorm epsilon is not a finite non-negative number");
    }

    // FFN activation check: strict for Qwen3-VL / Hy4 (matches converter & existing refusal tests).
    bool use_gelu = false, use_silu = false;
    f.get("clip.use_gelu", use_gelu);
    f.get("clip.use_silu", use_silu);
    if (is_qwen3vl || is_hy4) {
        if (!use_gelu || use_silu) {
            throw error(path + fmt(": the ViT's FFN activation is %s; the Qwen3-VL converter writes clip.use_gelu (GELU)",
                                   use_gelu ? "both GELU and SiLU" : (use_silu ? "SiLU" : "quick GELU")));
        }
    }

    std::vector<float> mean, stdv;
    const bool has_mean = f.get_arr("clip.vision.image_mean", mean);
    const bool has_std  = f.get_arr("clip.vision.image_std", stdv);
    if ((has_mean && mean.size() < 3) || (has_std && stdv.size() < 3)) {
        throw error(path + fmt(": image_mean/image_std must have at least 3 elements when present, got %zu and %zu",
                               mean.size(), stdv.size()));
    }
    if ((!has_mean || !has_std) && (is_qwen3vl || is_hy4)) {
        throw error(path + fmt(": image_mean/image_std must have at least 3 elements, got %zu and %zu", mean.size(),
                               stdv.size()));
    }
    constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float kClipStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};
    for (int i = 0; i < 3; ++i) {
        hp.image_mean[i] = has_mean ? mean[(size_t) i] : (is_pixtral ? kClipMean[i] : 0.5f);
        hp.image_std[i]  = has_std  ? stdv[(size_t) i] : (is_pixtral ? kClipStd[i]  : 0.5f);
        if (!std::isfinite(hp.image_mean[i]) || !std::isfinite(hp.image_std[i]) || hp.image_std[i] <= 0.0f) {
            throw error(path + ": image_mean/image_std hold a non-finite value or a non-positive deviation");
        }
    }

    hp.n_merge = 2;
    if (!f.get("clip.vision.spatial_merge_size", hp.n_merge) && is_pixtral) {
        f.get("nemochonk.vision_encoder.spatial_merge_size", hp.n_merge);
    }
    if (hp.n_merge != 2) {
        throw error(path + fmt(": spatial_merge_size (%u) must be 2", hp.n_merge));
    }

    // Family arithmetic flags
    hp.use_rms_norm = is_pixtral && (f.tensor("vision_encoder.ln_pre.weight") != nullptr ||
                                     f.tensor("vision_encoder.transformer.layers.0.attention_norm.weight") != nullptr);
    hp.use_2d_rope  = is_qwen3vl || is_pixtral || is_glm4v || is_moonvit;
    bool meta_gelu_tanh = false;
    const bool has_proj_gelu_tanh =
        is_pixtral && f.get("nemochonk.vision_encoder.projector_gelu_tanh_approximate", meta_gelu_tanh);
    const bool is_nc_pixtral = is_pixtral &&
        (hp.projector == "nemochonk" || hp.projector == "pixtral" ||
         f.tensor("vision_encoder.patch_conv.weight") != nullptr ||
         f.tensor("vision_encoder.ln_pre.weight") != nullptr ||
         f.tensor("vision_encoder.transformer.layers.0.attention_norm.weight") != nullptr ||
         has_proj_gelu_tanh);
    const bool use_tanh_gelu = has_proj_gelu_tanh ? meta_gelu_tanh : is_nc_pixtral;
    hp.use_erf_gelu = is_hy4 || (is_pixtral && !use_tanh_gelu);
    if (is_pixtral) {
        if (is_nc_pixtral) {
            hp.image_token_id       = 10;
            hp.image_break_token_id = 12;
            hp.image_end_token_id   = 13;
        }
        auto read_tok_id = [&](const char *key, int32_t &dst) {
            int32_t iv = 0;
            uint32_t uv = 0;
            if (f.get(key, iv)) {
                if (iv < 0) {
                    throw error(path + ": token id metadata " + key + " must be non-negative (got " +
                                std::to_string(iv) + ")");
                }
                dst = iv;
            } else if (f.get(key, uv)) {
                if (uv > static_cast<uint32_t>(INT32_MAX)) {
                    throw error(path + ": token id metadata " + key + " exceeds INT32_MAX");
                }
                dst = static_cast<int32_t>(uv);
            }
        };
        read_tok_id("nemochonk.vision_encoder.image_token_id", hp.image_token_id);
        read_tok_id("nemochonk.vision_encoder.image_break_token_id", hp.image_break_token_id);
        read_tok_id("nemochonk.vision_encoder.image_end_token_id", hp.image_end_token_id);
    }

    // Pixel budget
    const int64_t patch_area = (int64_t) hp.patch_size * hp.patch_size * hp.n_merge * hp.n_merge;
    const int64_t min_tok    = opt.image_min_tokens > 0 ? opt.image_min_tokens : 8;
    const int64_t max_tok    = opt.image_max_tokens > 0 ? opt.image_max_tokens : 4096;
    if (min_tok * patch_area > INT32_MAX || max_tok * patch_area > INT32_MAX) {
        throw error(path + ": the picture token budget does not fit 32-bit pixel counts");
    }
    hp.image_min_pixels = (int32_t) (min_tok * patch_area);
    hp.image_max_pixels = (int32_t) (max_tok * patch_area);
    if (is_hy4) {
        uint32_t kv_min = 0, kv_max = 0;
        if (opt.image_min_tokens <= 0 && f.get("clip.vision.image_min_pixels", kv_min) && kv_min > 0 && kv_min <= INT32_MAX) {
            hp.image_min_pixels = (int32_t) kv_min;
        }
        if (opt.image_max_tokens <= 0 && f.get("clip.vision.image_max_pixels", kv_max) && kv_max > 0 && kv_max <= INT32_MAX) {
            hp.image_max_pixels = (int32_t) kv_max;
        }
    }
    if (hp.image_min_pixels <= 0 || hp.image_max_pixels <= 0) {
        throw error(path + fmt(": the picture pixel budget [%d, %d] is empty", hp.image_min_pixels, hp.image_max_pixels));
    }

    // --- tensors ------------------------------------------------------------------------------------------------------
    const int64_t E  = hp.n_embd;
    const int64_t ps = hp.patch_size;
    const int64_t F  = hp.n_ff;

    if (is_qwen3vl || is_hy4) {
        if (f.tensor("v.class_embd")) {
            throw error(path + ": the mmproj has a class embedding; this vision tower has none");
        }
    } else {
        w.class_embd     = c.get("v.class_embd", { E }, false);
        w.class_pos_embd = c.get("v.class_position_embd.weight", { E }, false);
    }

    // Patch embedding
    const bool nc_naming = is_pixtral && f.tensor("vision_encoder.patch_conv.weight") != nullptr;
    if (nc_naming) {
        const gguf_tensor * pc = f.tensor("vision_encoder.patch_conv.weight");
        if (pc && pc->n_dims == 2) {
            w.patch_w0 = c.get("vision_encoder.patch_conv.weight", { 3 * ps * ps, E });
        } else {
            w.patch_w0 = c.get("vision_encoder.patch_conv.weight", { ps, ps, 3, E });
        }
        w.patch_w1 = nullptr;
        w.patch_b  = c.get("vision_encoder.patch_conv.bias", { E }, false);
    } else {
        const gguf_tensor * pw = f.tensor("v.patch_embd.weight");
        if (!is_qwen3vl && !is_hy4 && pw && pw->n_dims == 2) {
            w.patch_w0 = c.get("v.patch_embd.weight", { 3 * ps * ps, E });
        } else {
            w.patch_w0 = c.get("v.patch_embd.weight", { ps, ps, 3, E });
        }
        w.patch_w1 = is_qwen3vl ? c.get("v.patch_embd.weight.1", { ps, ps, 3, E })
                                : (is_hy4 ? nullptr : c.get("v.patch_embd.weight.1", { ps, ps, 3, E }, false));
        w.patch_b  = c.get("v.patch_embd.bias", { E }, is_qwen3vl || is_hy4);
    }

    // Position embeddings (required for Qwen3-VL / Hy4, optional for rotary-only Pixtral)
    const gguf_tensor * pe = f.tensor("v.position_embd.weight");
    if (!pe) {
        if (is_qwen3vl || is_hy4) {
            throw error(path + ": the mmproj has no tensor v.position_embd.weight");
        }
        hp.n_pos_side = 0;
        w.pos_embd    = nullptr;
    } else {
        if (pe->n_dims != 2 || pe->ne[0] != E) {
            throw error(path + ": tensor v.position_embd.weight has shape " + shape_of(*pe) +
                        fmt(", the tower needs [%lld, n]", (long long) E));
        }
        hp.n_pos_side = (uint32_t) std::sqrt((double) pe->ne[1]);
        while ((int64_t) (hp.n_pos_side + 1) * (hp.n_pos_side + 1) <= pe->ne[1]) {
            ++hp.n_pos_side;
        }
        if ((int64_t) hp.n_pos_side * hp.n_pos_side != pe->ne[1] || hp.n_pos_side == 0) {
            throw error(path + fmt(": the %lld position embeddings do not form a square grid", (long long) pe->ne[1]));
        }
        w.pos_embd = c.get("v.position_embd.weight", { E, pe->ne[1] });
    }

    if (nc_naming) {
        w.pre_ln_w      = c.get("vision_encoder.ln_pre.weight", { E }, false);
        w.pre_ln_b      = nullptr;
        w.mm_pre_norm_w = c.get("pre_mm_projector_norm.weight", { E }, false);
    } else {
        w.pre_ln_w      = c.get("v.pre_ln.weight", { E }, false);
        w.pre_ln_b      = c.get("v.pre_ln.bias", { E }, false);
        w.post_ln_w     = c.get("v.post_ln.weight", { E }, false);
        w.post_ln_b     = c.get("v.post_ln.bias", { E }, false);
        w.mm_pre_norm_w = c.get("mm.pre_norm.weight", { E }, is_hy4);
    }

    w.layers.resize(hp.n_layer);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        mmproj_layer & L = w.layers[il];
        if (nc_naming) {
            L.ln1_w  = c.get(nc_blk(il, "attention_norm.weight"), { E });
            L.q_w    = c.get(nc_blk(il, "attention.wq.weight"), { E, E });
            L.k_w    = c.get(nc_blk(il, "attention.wk.weight"), { E, E });
            L.v_w    = c.get(nc_blk(il, "attention.wv.weight"), { E, E });
            L.o_w    = c.get(nc_blk(il, "attention.wo.weight"), { E, E });
            L.ln2_w  = c.get(nc_blk(il, "ffn_norm.weight"), { E });
            L.gate_w = c.get(nc_blk(il, "feed_forward.w1.weight"), { E, F });
            L.down_w = c.get(nc_blk(il, "feed_forward.w2.weight"), { F, E });
            L.up_w   = c.get(nc_blk(il, "feed_forward.w3.weight"), { E, F });
            hp.use_swiglu_ffn = true;
            continue;
        }
        L.ln1_w = c.get(blk(il, "ln1.weight"), { E }, is_hy4);
        L.ln1_b = c.get(blk(il, "ln1.bias"), { E }, is_hy4);
        const bool has_split = is_hy4 || is_inkling || (f.tensor(blk(il, "attn_q.weight")) != nullptr);
        if (has_split && !is_qwen3vl) {
            L.q_w = c.get(blk(il, "attn_q.weight"), { E, E });
            L.q_b = c.get(blk(il, "attn_q.bias"), { E }, is_hy4);
            L.k_w = c.get(blk(il, "attn_k.weight"), { E, E });
            L.k_b = c.get(blk(il, "attn_k.bias"), { E }, is_hy4);
            L.v_w = c.get(blk(il, "attn_v.weight"), { E, E });
            L.v_b = c.get(blk(il, "attn_v.bias"), { E }, is_hy4);
        } else {
            L.qkv_w = c.get(blk(il, "attn_qkv.weight"), { E, 3 * E });
            L.qkv_b = c.get(blk(il, "attn_qkv.bias"), { 3 * E }, is_qwen3vl);
        }
        L.o_w   = c.get(blk(il, "attn_out.weight"), { E, E });
        L.o_b   = c.get(blk(il, "attn_out.bias"), { E }, is_hy4);
        L.ls1_w = c.get(blk(il, "ls1.weight"), { E }, false);
        L.ln2_w = c.get(blk(il, "ln2.weight"), { E }, is_hy4);
        L.ln2_b = c.get(blk(il, "ln2.bias"), { E }, is_hy4);
        L.up_w  = c.get(blk(il, "ffn_up.weight"), { E, F });
        L.up_b  = c.get(blk(il, "ffn_up.bias"), { F }, is_hy4);
        L.down_w = c.get(blk(il, "ffn_down.weight"), { F, E });
        L.down_b = c.get(blk(il, "ffn_down.bias"), { E }, is_hy4);
        L.ls2_w  = c.get(blk(il, "ls2.weight"), { E }, false);
        if (f.tensor(blk(il, "ffn_gate.weight"))) {
            if (is_qwen3vl || is_hy4) {
                throw error(path + fmt(": layer %u has a gated FFN; this ViT's FFN has no gate", il));
            }
            L.gate_w = c.get(blk(il, "ffn_gate.weight"), { E, F });
            L.gate_b = c.get(blk(il, "ffn_gate.bias"), { F }, false);
            hp.use_swiglu_ffn = true;
        }
        if (f.tensor(fmt("v.deepstack.%u.fc1.weight", il))) {
            ++hp.n_deepstack;
        }
    }

    // --- projector / merger tensors ----------------------------------------------------------------------------------
    if (is_hy4) {
        const gguf_tensor * mm0 = f.tensor("mm.0.weight");
        const gguf_tensor * mm2 = f.tensor("mm.2.weight");
        if (!mm0 || !mm2) {
            throw error(path + ": the hy_v4_flash mmproj has no projector (mm.0.weight, mm.2.weight)");
        }
        if (mm0->n_dims == 4) {
            hp.n_mm_hidden = (uint32_t) mm0->ne[3];
            w.mm0_w = c.get("mm.0.weight", { 2, 2, E, (int64_t) hp.n_mm_hidden });
        } else {
            hp.n_mm_hidden = (uint32_t) mm0->ne[1];
            w.mm0_w = c.get("mm.0.weight", { 4 * E, (int64_t) hp.n_mm_hidden });
        }
        w.mm0_b = c.get("mm.0.bias", { (int64_t) hp.n_mm_hidden });
        if (mm2->n_dims == 4) {
            hp.n_out = (uint32_t) mm2->ne[3];
            w.mm2_w = c.get("mm.2.weight", { 1, 1, (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        } else {
            hp.n_out = (uint32_t) mm2->ne[1];
            w.mm2_w = c.get("mm.2.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        }
        w.mm2_b         = c.get("mm.2.bias", { (int64_t) hp.n_out });
        w.image_newline = c.get("v.image_newline", { (int64_t) hp.n_out });
    } else if (nc_naming) {
        w.patch_merger_w = c.get("patch_merger.merging_layer.weight", { 4 * E, E });
        const gguf_tensor * win  = f.tensor("vision_language_adapter.w_in.weight");
        const gguf_tensor * wout = f.tensor("vision_language_adapter.w_out.weight");
        if (!win || !wout || win->n_dims != 2 || wout->n_dims != 2) {
            throw error(path + ": pixtral/nemochonk mmproj missing vision_language_adapter.w_in/w_out.weight");
        }
        hp.n_mm_hidden = (uint32_t) win->ne[1];
        hp.n_out       = (uint32_t) wout->ne[1];
        w.mm0_w = c.get("vision_language_adapter.w_in.weight", { E, (int64_t) hp.n_mm_hidden });
        w.mm0_b = c.get("vision_language_adapter.w_in.bias", { (int64_t) hp.n_mm_hidden }, false);
        w.mm2_w = c.get("vision_language_adapter.w_out.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        w.mm2_b = c.get("vision_language_adapter.w_out.bias", { (int64_t) hp.n_out }, false);
    } else {
        // qwen3vl_merger, inkling2v, glm4v, moonvit, or v.*-named pixtral
        const char * mm0_name = f.tensor("mm.0.weight") ? "mm.0.weight" : (is_inkling ? "mm.1.weight" : "mm.0.weight");
        const char * mm0_bias = f.tensor("mm.0.weight") ? "mm.0.bias"   : (is_inkling ? "mm.1.bias"   : "mm.0.bias");
        const gguf_tensor * mm0 = f.tensor(mm0_name);
        const gguf_tensor * mm2 = f.tensor("mm.2.weight");
        if (!mm0 || !mm2) {
            throw error(path + ": the mmproj has no merger (mm.0.weight, mm.2.weight)");
        }
        if (mm0->n_dims != 2 || mm2->n_dims != 2) {
            throw error(path + ": the merger weights mm.0 / mm.2 must be matrices");
        }
        w.patch_merger_w = c.get("patch_merger.merging_layer.weight", { 4 * E, E }, false);
        const int64_t mm0_in = w.patch_merger_w ? E : (4 * E);
        hp.n_mm_hidden = (uint32_t) mm0->ne[1];
        hp.n_out       = (uint32_t) mm2->ne[1];
        w.mm0_w        = c.get(mm0_name, { mm0_in, (int64_t) hp.n_mm_hidden });
        w.mm0_b        = c.get(mm0_bias, { (int64_t) hp.n_mm_hidden }, is_qwen3vl);
        w.mm2_w        = c.get("mm.2.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
        w.mm2_b        = c.get("mm.2.bias", { (int64_t) hp.n_out }, is_qwen3vl);
        (void) is_glm4v;
        (void) is_moonvit;
    }

    // --- the width check (mtmd.cpp; plan 2.2c) -------------------------------------------------------------------------
    if (hp.n_deepstack > 0) {
        if (opt.n_embd_text > 0 && hp.n_mmproj_embd() == opt.n_embd_text) {
            throw error(path + fmt(": the mmproj's rows are %u wide (merger %u x (1 + %u deepstack layers)); the width "
                                   "matches n_embd, but Qwen4 takes no deepstack input (llama.cpp would take the file "
                                   "and read the deepstack features as embedding values); pictures are off",
                                   hp.n_mmproj_embd(), hp.n_out, hp.n_deepstack));
        }
        if (opt.n_embd_text > 0) {
            throw error(path + fmt(": the mmproj's rows are %u wide (merger %u x (1 + %u deepstack layers)), the text "
                                   "model's n_embd is %u: a deepstack mmproj does not fit Qwen4 (llama.cpp refuses it "
                                   "too); pictures are off",
                                   hp.n_mmproj_embd(), hp.n_out, hp.n_deepstack, opt.n_embd_text));
        }
        throw error(path + fmt(": the mmproj has %u deepstack layers (rows %u wide); Qwen4 takes no deepstack input",
                               hp.n_deepstack, hp.n_mmproj_embd()));
    }
    if (opt.n_embd_text > 0 && hp.n_mmproj_embd() != opt.n_embd_text) {
        throw error(path + fmt(": the mmproj's rows are %u wide, the text model's n_embd is %u: wrong mmproj for this "
                               "model; pictures are off",
                               hp.n_mmproj_embd(), opt.n_embd_text));
    }
    return m;
}

uint64_t mmproj::weight_bytes() const {
    uint64_t total = 0;
    if (file_) {
        for (const auto & t : file_->tensors()) {
            total += t.nbytes;
        }
    }
    return total;
}

std::vector<std::string> mmproj::describe() const {
    const mmproj_hparams & h = hp_;
    std::vector<std::string> out;
    out.push_back(fmt("mmproj: %s (%s), %u layers, width %u, %u heads x %u, ffn %u, eps %g", h.projector.c_str(),
                      mmproj_family_name(h.family), h.n_layer, h.n_embd, h.n_head, h.d_head, h.n_ff, (double) h.eps));
    out.push_back(fmt("mmproj: patch %u, merge %u (factor %u), position grid %ux%u, merger %u -> %u -> %u", h.patch_size,
                      h.n_merge, h.factor(), h.n_pos_side, h.n_pos_side, 4 * h.n_embd, h.n_mm_hidden, h.n_out));
    const int64_t area = (int64_t) h.factor() * h.factor();
    out.push_back(fmt("mmproj: pixels %d to %d (%lld to %lld tokens)", h.image_min_pixels, h.image_max_pixels,
                      (long long) (h.image_min_pixels / area), (long long) (h.image_max_pixels / area)));
    out.push_back("mmproj: types " + type_summary());
    return out;
}

std::string mmproj::type_summary() const {
    std::map<std::string, uint64_t> bytes;
    for (const auto & t : file_->tensors()) {
        bytes[type_name(t.type)] += t.nbytes;
    }
    std::string s;
    for (const auto & kv : bytes) {
        s += fmt("%s%s:%.1fM", s.empty() ? "" : " ", kv.first.c_str(), (double) kv.second / 1e6);
    }
    return s;
}

}  // namespace q4
