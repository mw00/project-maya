// Project Maya - qwen4moe
//
// Loader of the Qwen3-VL vision projector (mmproj) GGUF: keys, tensors and the checks that decide whether the tower
// can run it. See q4_mmproj.h.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - tools/mtmd/mtmd-model.cpp, tools/mtmd/mtmd.cpp,
// tools/mtmd/models/qwen3vl.cpp, conversion/qwen3vl.py and conversion/base.py (MmprojModel).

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

// the tensor-name helpers of mtmd-impl.h (TN_*), with the vision prefix "v"
std::string blk(uint32_t il, const char * what) { return fmt("v.blk.%u.%s", il, what); }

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

    uint32_t u32(const std::string & key) const {
        uint32_t v = 0;
        if (!f_.get(key, v)) {
            throw error(path_ + ": the mmproj has no key " + key + " (not a Qwen3-VL vision projector?)");
        }
        return v;
    }

private:
    const gguf_model_file & f_;
    const std::string &     path_;
};

}  // namespace

std::unique_ptr<mmproj> mmproj::load(const std::string & path, const mmproj_options & opt) {
    std::unique_ptr<mmproj> m(new mmproj());
    m->file_ = gguf_model_file::open(path);
    const gguf_model_file & f  = *m->file_;
    mmproj_hparams &        hp = m->hp_;
    mmproj_tensors &        w  = m->w_;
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
    if (hp.projector != "qwen3vl_merger") {
        throw error(path + ": projector \"" + hp.projector +
                    "\" is not the Qwen3-VL projector (qwen3vl_merger) that Qwen4 uses");
    }

    // --- hyperparameters (load_hparams) ------------------------------------------------------------------------------
    hp.n_embd         = c.u32("clip.vision.embedding_length");
    hp.n_head         = c.u32("clip.vision.attention.head_count");
    hp.n_ff           = c.u32("clip.vision.feed_forward_length");
    hp.n_layer        = c.u32("clip.vision.block_count");
    hp.projection_dim = c.u32("clip.vision.projection_dim");
    hp.image_size     = c.u32("clip.vision.image_size");
    hp.patch_size     = c.u32("clip.vision.patch_size");
    if (!f.get("clip.vision.attention.layer_norm_epsilon", hp.eps)) {
        throw error(path + ": the mmproj has no key clip.vision.attention.layer_norm_epsilon");
    }
    uint32_t head_dim = 0;
    f.get("clip.vision.attention.head_dim", head_dim);
    if (hp.n_embd == 0 || hp.n_head == 0 || hp.n_layer == 0 || hp.n_ff == 0 || hp.patch_size == 0) {
        throw error(path + fmt(": implausible vision sizes (width %u, %u heads, %u layers, ffn %u, patch %u)", hp.n_embd,
                               hp.n_head, hp.n_layer, hp.n_ff, hp.patch_size));
    }
    hp.d_head = head_dim > 0 ? head_dim : hp.n_embd / hp.n_head;
    // the graph cuts q, k and v out of one row at offsets 0, n_embd and 2*n_embd, each n_head x d_head; the vision
    // M-RoPE has four sections of d_head/4 (ggml asserts one is not empty) over d_head/2 rotated pairs
    if (hp.d_head * hp.n_head != hp.n_embd || hp.d_head % 2 != 0 || hp.d_head < 4) {
        throw error(path + fmt(": %u heads of %u do not make the vision width %u (the head size must be even and at "
                               "least 4)",
                               hp.n_head, hp.d_head, hp.n_embd));
    }
    if (!(hp.eps >= 0.0f) || !std::isfinite(hp.eps)) {
        throw error(path + ": the LayerNorm epsilon is not a finite non-negative number");
    }

    // FFN activation: clip.use_gelu -> GELU, clip.use_silu -> SiLU, neither -> quick GELU. The converter writes
    // use_gelu for Qwen3-VL; the merger always uses GELU.
    bool use_gelu = false, use_silu = false;
    f.get("clip.use_gelu", use_gelu);
    f.get("clip.use_silu", use_silu);
    if (!use_gelu || use_silu) {
        throw error(path + fmt(": the ViT's FFN activation is %s; the Qwen3-VL converter writes clip.use_gelu (GELU)",
                               use_gelu ? "both GELU and SiLU" : (use_silu ? "SiLU" : "quick GELU")));
    }

    std::vector<float> mean, stdv;
    f.get_arr("clip.vision.image_mean", mean);
    f.get_arr("clip.vision.image_std", stdv);
    if (mean.size() < 3 || stdv.size() < 3) {
        throw error(path + fmt(": image_mean/image_std must have at least 3 elements, got %zu and %zu", mean.size(),
                               stdv.size()));
    }
    for (int i = 0; i < 3; ++i) {
        hp.image_mean[i] = mean[(size_t) i];
        hp.image_std[i]  = stdv[(size_t) i];
        if (!std::isfinite(hp.image_mean[i]) || !std::isfinite(hp.image_std[i]) || hp.image_std[i] == 0.0f) {
            throw error(path + ": image_mean/image_std hold a non-finite value or a zero deviation");
        }
    }

    hp.n_merge = 2;
    f.get("clip.vision.spatial_merge_size", hp.n_merge);
    if (hp.n_merge != 2) {
        // mtmd: the temporal merge input and the merger use a 2x2 patch grid
        throw error(path + fmt(": spatial_merge_size (%u) must be 2", hp.n_merge));
    }

    // the pixel budget: set_limit_image_tokens(8, 4096), the caller's token counts overriding either end. The Qwen3-VL
    // case of mtmd reads no clip.vision.image_min_pixels / image_max_pixels key, so neither do we.
    const int64_t patch_area = (int64_t) hp.patch_size * hp.patch_size * hp.n_merge * hp.n_merge;
    const int64_t min_tok    = opt.image_min_tokens > 0 ? opt.image_min_tokens : 8;
    const int64_t max_tok    = opt.image_max_tokens > 0 ? opt.image_max_tokens : 4096;
    if (min_tok * patch_area > INT32_MAX || max_tok * patch_area > INT32_MAX) {
        throw error(path + ": the picture token budget does not fit 32-bit pixel counts");
    }
    hp.image_min_pixels = (int32_t) (min_tok * patch_area);
    hp.image_max_pixels = (int32_t) (max_tok * patch_area);
    if (hp.image_min_pixels <= 0 || hp.image_max_pixels <= 0) {
        // mtmd asserts both are positive before it sizes a picture
        throw error(path + fmt(": the picture pixel budget [%d, %d] is empty", hp.image_min_pixels, hp.image_max_pixels));
    }

    // --- tensors (load_tensors, the Qwen3-VL case) ---------------------------------------------------------------------
    const int64_t E  = hp.n_embd;
    const int64_t ps = hp.patch_size;
    if (f.tensor("v.class_embd")) {
        throw error(path + ": the mmproj has a class embedding; the Qwen3-VL tower has none");
    }
    w.patch_w0 = c.get("v.patch_embd.weight", { ps, ps, 3, E });
    w.patch_w1 = c.get("v.patch_embd.weight.1", { ps, ps, 3, E });
    w.patch_b  = c.get("v.patch_embd.bias", { E });

    const gguf_tensor * pe = f.tensor("v.position_embd.weight");
    if (!pe) {
        throw error(path + ": the mmproj has no tensor v.position_embd.weight (not a Qwen3-VL vision projector?)");
    }
    if (pe->n_dims != 2 || pe->ne[0] != E) {
        throw error(path + ": tensor v.position_embd.weight has shape " + shape_of(*pe) + fmt(", the tower needs [%lld, n]",
                                                                                                  (long long) E));
    }
    hp.n_pos_side = (uint32_t) std::sqrt((double) pe->ne[1]);
    while ((int64_t) (hp.n_pos_side + 1) * (hp.n_pos_side + 1) <= pe->ne[1]) {
        ++hp.n_pos_side;
    }
    if ((int64_t) hp.n_pos_side * hp.n_pos_side != pe->ne[1] || hp.n_pos_side == 0) {
        throw error(path + fmt(": the %lld position embeddings do not form a square grid", (long long) pe->ne[1]));
    }
    w.pos_embd = c.get("v.position_embd.weight", { E, pe->ne[1] });

    w.pre_ln_w  = c.get("v.pre_ln.weight", { E }, false);
    w.pre_ln_b  = c.get("v.pre_ln.bias", { E }, false);
    w.post_ln_w = c.get("v.post_ln.weight", { E }, false);
    w.post_ln_b = c.get("v.post_ln.bias", { E }, false);

    const int64_t F = hp.n_ff;
    w.layers.resize(hp.n_layer);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        mmproj_layer & L = w.layers[il];
        L.ln1_w  = c.get(blk(il, "ln1.weight"), { E }, false);
        L.ln1_b  = c.get(blk(il, "ln1.bias"), { E }, false);
        L.qkv_w  = c.get(blk(il, "attn_qkv.weight"), { E, 3 * E });
        L.qkv_b  = c.get(blk(il, "attn_qkv.bias"), { 3 * E });
        L.o_w    = c.get(blk(il, "attn_out.weight"), { E, E });
        L.o_b    = c.get(blk(il, "attn_out.bias"), { E }, false);
        L.ln2_w  = c.get(blk(il, "ln2.weight"), { E }, false);
        L.ln2_b  = c.get(blk(il, "ln2.bias"), { E }, false);
        L.up_w   = c.get(blk(il, "ffn_up.weight"), { E, F });
        L.up_b   = c.get(blk(il, "ffn_up.bias"), { F }, false);
        L.down_w = c.get(blk(il, "ffn_down.weight"), { F, E });
        L.down_b = c.get(blk(il, "ffn_down.bias"), { E }, false);
        if (f.tensor(blk(il, "ffn_gate.weight"))) {
            throw error(path + fmt(": layer %u has a gated FFN; the Qwen3-VL ViT's FFN has no gate", il));
        }
        if (f.tensor(fmt("v.deepstack.%u.fc1.weight", il))) {  // mtmd: has_deepstack() is fc1's presence
            ++hp.n_deepstack;
        }
    }

    const gguf_tensor * mm0 = f.tensor("mm.0.weight");
    const gguf_tensor * mm2 = f.tensor("mm.2.weight");
    if (!mm0 || !mm2) {
        throw error(path + ": the mmproj has no merger (mm.0.weight, mm.2.weight)");
    }
    if (mm0->n_dims != 2 || mm2->n_dims != 2) {
        throw error(path + ": the merger weights mm.0 / mm.2 must be matrices");
    }
    hp.n_mm_hidden = (uint32_t) mm0->ne[1];
    hp.n_out       = (uint32_t) mm2->ne[1];
    w.mm0_w        = c.get("mm.0.weight", { 4 * E, (int64_t) hp.n_mm_hidden });
    w.mm0_b        = c.get("mm.0.bias", { (int64_t) hp.n_mm_hidden });
    w.mm2_w        = c.get("mm.2.weight", { (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out });
    w.mm2_b        = c.get("mm.2.bias", { (int64_t) hp.n_out });

    // --- the width check (mtmd.cpp; plan 2.2c) -------------------------------------------------------------------------
    if (hp.n_deepstack > 0) {
        // Stricter than llama.cpp on purpose: c1ba741d takes a deepstack mmproj whose total width happens to equal
        // n_embd and feeds the deepstack features in as plain embedding values; Qwen4 has no deepstack input.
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

std::vector<std::string> mmproj::describe() const {
    const mmproj_hparams & h = hp_;
    std::vector<std::string> out;
    out.push_back(fmt("mmproj: %s, %u layers, width %u, %u heads x %u, ffn %u, eps %g", h.projector.c_str(), h.n_layer,
                      h.n_embd, h.n_head, h.d_head, h.n_ff, (double) h.eps));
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
