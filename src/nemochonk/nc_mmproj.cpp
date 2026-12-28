// Project Maya - nemochonk
//
// NemoChonk mmproj GGUF loader and shape/metadata validator.
#include "nc_mmproj.h"
#include "nc_quant.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace nc {
namespace {

const gguf_tensor * req_tensor(const gguf_model_file & f, const std::string & name, const std::string & alt = "") {
    const gguf_tensor * t = f.tensor(name);
    if (!t && !alt.empty()) { t = f.tensor(alt); }
    if (!t) { throw error("mmproj: missing tensor '" + name + "'"); }
    if (!quant_can_dequantize(t->type)) {
        throw error("mmproj: tensor '" + t->name + "' has unsupported type " + std::string(type_name(t->type)));
    }
    return t;
}

void check_1d(const gguf_tensor * t, int64_t n0) {
    if (t->nelements() != n0) {
        throw error("mmproj: tensor '" + t->name + "' has shape " + t->shape_str() + ", expected [" +
                    std::to_string(n0) + "]");
    }
}

void check_2d(const gguf_tensor * t, int64_t n0, int64_t n1) {
    if (t->n_dims != 2 || t->ne[0] != n0 || t->ne[1] != n1) {
        throw error("mmproj: tensor '" + t->name + "' has shape " + t->shape_str() + ", expected [" +
                    std::to_string(n0) + ", " + std::to_string(n1) + "]");
    }
}

}  // namespace

std::unique_ptr<mmproj> mmproj::load(const std::string & path, const mmproj_options & opt) {
    std::unique_ptr<gguf_model_file> f = gguf_model_file::open_file(path);

    std::string arch;
    if (!f->get("general.architecture", arch) || arch != "clip") {
        throw error("mmproj: '" + path + "' is not a vision projector (general.architecture is '" + arch +
                    "', expected 'clip')");
    }
    bool has_vis = true;
    if (f->get("clip.has_vision_encoder", has_vis) && !has_vis) {
        throw error("mmproj: '" + path + "' has no vision encoder");
    }

    std::unique_ptr<mmproj> mp(new mmproj());
    mmproj_hparams & hp = mp->hp_;

    std::string proj;
    if (!f->get("clip.projector_type", proj)) {
        f->get("nemochonk.vision_encoder.mm_projector_id", proj);
    }
    if (!proj.empty() && proj != "nemochonk" && proj != "patch_merge" && proj != "pixtral") {
        throw error("mmproj: unsupported projector type '" + proj +
                    "' (expected 'nemochonk', 'patch_merge' or 'pixtral')");
    }
    hp.projector = proj.empty() ? "nemochonk" : proj;

    auto get_u32 = [&](const char * k1, const char * k2, uint32_t & dst) {
        uint32_t v = 0;
        if (f->get(k1, v) || (k2 && f->get(k2, v))) { dst = v; }
    };
    auto get_i32 = [&](const char * k1, const char * k2, int32_t & dst) {
        int32_t v = 0;
        if (f->get(k1, v) || (k2 && f->get(k2, v))) { dst = v; }
    };
    auto get_f32 = [&](const char * k1, const char * k2, float & dst) {
        float v = 0.0f;
        if (f->get(k1, v) || (k2 && f->get(k2, v))) { dst = v; }
    };
    auto get_bool = [&](const char * k1, const char * k2, bool & dst) {
        bool v = false;
        if (f->get(k1, v) || (k2 && f->get(k2, v))) { dst = v; }
    };

    get_u32("clip.vision.embedding_length", "nemochonk.vision_encoder.hidden_size", hp.n_embd);
    get_u32("clip.vision.feed_forward_length", "nemochonk.vision_encoder.intermediate_size", hp.n_ff);
    get_u32("clip.vision.block_count", "nemochonk.vision_encoder.num_hidden_layers", hp.n_layer);
    get_u32("clip.vision.attention.head_count", "nemochonk.vision_encoder.num_attention_heads", hp.n_head);
    get_u32("clip.vision.patch_size", "nemochonk.vision_encoder.patch_size", hp.patch_size);
    get_u32("nemochonk.vision_encoder.max_image_size", "clip.vision.image_size", hp.image_size);
    get_u32("clip.vision.spatial_merge_size", "nemochonk.vision_encoder.spatial_merge_size", hp.spatial_merge_size);
    get_u32("clip.vision.projection_dim", nullptr, hp.n_out);
    get_u32("nemochonk.vision_encoder.num_channels", nullptr, hp.n_channels);
    get_f32("clip.vision.rope.freq_base", "nemochonk.vision_encoder.rope_theta", hp.rope_theta);
    if (!f->has("clip.vision.rope.freq_base") && !f->has("nemochonk.vision_encoder.rope_theta")) {
        get_f32("clip.rope.freq_base", nullptr, hp.rope_theta);
    }
    get_f32("clip.vision.attention.layer_norm_epsilon", nullptr, hp.eps);
    get_bool("nemochonk.vision_encoder.add_pre_mm_projector_layer_norm", nullptr, hp.pre_proj_norm);
    get_bool("nemochonk.vision_encoder.adapter_bias", nullptr, hp.adapter_bias);
    get_bool("nemochonk.vision_encoder.projector_gelu_tanh_approximate", nullptr, hp.gelu_tanh);
    get_i32("nemochonk.vision_encoder.image_token_id", nullptr, hp.image_token_id);
    get_i32("nemochonk.vision_encoder.image_break_token_id", nullptr, hp.image_break_id);
    get_i32("nemochonk.vision_encoder.image_end_token_id", nullptr, hp.image_end_id);

    std::vector<float> arr;
    if (f->get_arr("clip.vision.image_mean", arr) && arr.size() == 3) {
        for (int i = 0; i < 3; ++i) { hp.image_mean[i] = arr[(size_t) i]; }
    }
    if (f->get_arr("clip.vision.image_std", arr) && arr.size() == 3) {
        for (int i = 0; i < 3; ++i) { hp.image_std[i] = arr[(size_t) i]; }
    }

    if (hp.n_embd == 0 || hp.n_embd > 65536 || hp.n_ff == 0 || hp.n_ff > 262144 ||
        hp.n_layer == 0 || hp.n_layer > 256 || hp.n_head == 0 || (hp.n_embd % hp.n_head) != 0) {
        throw error("mmproj: invalid vision encoder dimensions");
    }
    hp.d_head = hp.n_embd / hp.n_head;
    if ((hp.d_head % 4) != 0) {
        throw error("mmproj: vision head_dim must be a multiple of 4 for 2D RoPE");
    }
    if (hp.patch_size == 0 || hp.patch_size > 256 || hp.spatial_merge_size == 0 || hp.spatial_merge_size > 16 ||
        hp.n_channels != 3 || hp.image_size < hp.factor() || hp.image_size > 16384) {
        throw error("mmproj: invalid patch/merge/image geometry");
    }
    if (!std::isfinite(hp.eps) || hp.eps < 0.0f || !std::isfinite(hp.rope_theta) || hp.rope_theta <= 0.0f) {
        throw error("mmproj: invalid norm epsilon or RoPE theta");
    }
    for (int i = 0; i < 3; ++i) {
        if (!std::isfinite(hp.image_mean[i]) || !std::isfinite(hp.image_std[i]) || hp.image_std[i] <= 0.0f) {
            throw error("mmproj: invalid image normalization mean/std");
        }
    }

    mmproj_tensors & w = mp->w_;
    w.patch_conv = req_tensor(*f, "vision_encoder.patch_conv.weight", "v.patch_embd.weight");
    const int64_t patch_in = (int64_t) hp.n_channels * (int64_t) hp.patch_size * (int64_t) hp.patch_size;
    if (!((w.patch_conv->n_dims == 4 && w.patch_conv->ne[0] == (int64_t) hp.patch_size &&
           w.patch_conv->ne[1] == (int64_t) hp.patch_size && w.patch_conv->ne[2] == (int64_t) hp.n_channels &&
           w.patch_conv->ne[3] == (int64_t) hp.n_embd) ||
          (w.patch_conv->n_dims == 2 && w.patch_conv->ne[0] == patch_in &&
           w.patch_conv->ne[1] == (int64_t) hp.n_embd))) {
        throw error("mmproj: patch_conv.weight has unexpected shape " + w.patch_conv->shape_str());
    }

    w.ln_pre = req_tensor(*f, "vision_encoder.ln_pre.weight", "v.pre_ln.weight");
    check_1d(w.ln_pre, (int64_t) hp.n_embd);

    w.layers.resize(hp.n_layer);
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        const std::string p  = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        const std::string up = "v.blk." + std::to_string(i) + ".";
        mmproj_layer & l = w.layers[i];
        l.attn_norm = req_tensor(*f, p + "attention_norm.weight", up + "ln1.weight");
        l.wq        = req_tensor(*f, p + "attention.wq.weight", up + "attn_q.weight");
        l.wk        = req_tensor(*f, p + "attention.wk.weight", up + "attn_k.weight");
        l.wv        = req_tensor(*f, p + "attention.wv.weight", up + "attn_v.weight");
        l.wo        = req_tensor(*f, p + "attention.wo.weight", up + "attn_out.weight");
        l.ffn_norm  = req_tensor(*f, p + "ffn_norm.weight", up + "ln2.weight");
        l.w1        = req_tensor(*f, p + "feed_forward.w1.weight", up + "ffn_gate.weight");
        l.w2        = req_tensor(*f, p + "feed_forward.w2.weight", up + "ffn_down.weight");
        l.w3        = req_tensor(*f, p + "feed_forward.w3.weight", up + "ffn_up.weight");
        check_1d(l.attn_norm, (int64_t) hp.n_embd);
        check_2d(l.wq, (int64_t) hp.n_embd, (int64_t) hp.n_embd);
        check_2d(l.wk, (int64_t) hp.n_embd, (int64_t) hp.n_embd);
        check_2d(l.wv, (int64_t) hp.n_embd, (int64_t) hp.n_embd);
        check_2d(l.wo, (int64_t) hp.n_embd, (int64_t) hp.n_embd);
        check_1d(l.ffn_norm, (int64_t) hp.n_embd);
        check_2d(l.w1, (int64_t) hp.n_embd, (int64_t) hp.n_ff);
        check_2d(l.w2, (int64_t) hp.n_ff, (int64_t) hp.n_embd);
        check_2d(l.w3, (int64_t) hp.n_embd, (int64_t) hp.n_ff);
    }

    if (hp.pre_proj_norm) {
        w.pre_proj_norm = req_tensor(*f, "pre_mm_projector_norm.weight", "mm.input_norm.weight");
        check_1d(w.pre_proj_norm, (int64_t) hp.n_embd);
    } else {
        w.pre_proj_norm = f->tensor("pre_mm_projector_norm.weight");
        if (!w.pre_proj_norm) { w.pre_proj_norm = f->tensor("mm.input_norm.weight"); }
        if (w.pre_proj_norm) { check_1d(w.pre_proj_norm, (int64_t) hp.n_embd); }
    }

    if (hp.spatial_merge_size > 1) {
        w.patch_merger = req_tensor(*f, "patch_merger.merging_layer.weight", "mm.patch_merger.weight");
        const int64_t m2 = (int64_t) hp.spatial_merge_size * (int64_t) hp.spatial_merge_size;
        check_2d(w.patch_merger, (int64_t) hp.n_embd * m2, (int64_t) hp.n_embd);
    }

    w.adapter_w_in  = req_tensor(*f, "vision_language_adapter.w_in.weight", "mm.1.weight");
    w.adapter_w_out = req_tensor(*f, "vision_language_adapter.w_out.weight", "mm.2.weight");
    if (hp.n_out == 0) {
        if (w.adapter_w_out->n_dims != 2 || w.adapter_w_out->ne[1] <= 0 || w.adapter_w_out->ne[1] > 65536) {
            throw error("mmproj: adapter w_out has invalid output dimension");
        }
        hp.n_out = (uint32_t) w.adapter_w_out->ne[1];
    }
    check_2d(w.adapter_w_in, (int64_t) hp.n_embd, (int64_t) hp.n_out);
    check_2d(w.adapter_w_out, (int64_t) hp.n_out, (int64_t) hp.n_out);

    w.adapter_b_in  = f->tensor("vision_language_adapter.w_in.bias");
    w.adapter_b_out = f->tensor("vision_language_adapter.w_out.bias");
    if (hp.adapter_bias) {
        if (!w.adapter_b_in || !w.adapter_b_out) {
            throw error("mmproj: adapter_bias is true but bias tensors are missing");
        }
    }
    if (w.adapter_b_in)  { check_1d(w.adapter_b_in, (int64_t) hp.n_out); }
    if (w.adapter_b_out) { check_1d(w.adapter_b_out, (int64_t) hp.n_out); }

    if (opt.n_embd_text > 0 && hp.n_out != opt.n_embd_text) {
        throw error("mmproj: vision output dim is " + std::to_string(hp.n_out) +
                    ", but the text model expects " + std::to_string(opt.n_embd_text));
    }

    mp->file_ = std::move(f);
    return mp;
}

std::string mmproj::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "%uL ViT (h=%u, heads=%u, ff=%u, patch=%u, merge=%u, max=%u -> %u), %.2f GiB",
                  hp_.n_layer, hp_.n_embd, hp_.n_head, hp_.n_ff, hp_.patch_size, hp_.spatial_merge_size,
                  hp_.image_size, hp_.n_out, (double) file_->file_bytes() / (double) (1u << 30));
    return buf;
}

}  // namespace nc
