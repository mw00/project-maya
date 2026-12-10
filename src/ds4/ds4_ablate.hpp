// src/ds4/ds4_ablate.hpp - direction projection on Maya: a unit direction r ([dim]) that the layers project out of
// every residual write - y <- y - scale * r (r . y) on the attention output and on the MoE output, right before each
// hc_post (ds4_model.cu's ablate()).  The use it is written for is abliteration, r a refusal direction.
//
// The direction comes from one of two GGUF files:
//   a llama-cvector-generator file   direction.<layer> F32 [dim]            (--ablate FILE --ablate-layer N)
//   a rank-1 abliteration adapter    general.type "adapter"; blk.N.{attn_output_b,ffn_down_shexp,ffn_down_exps}.weight
//                                    .lora_a = s r^T W, .lora_b = -r on every block (--ablate FILE; layer / scale from
//                                    its abliterate.direction_layer / abliterate.scale)
// Of an adapter only r and the scale are taken, not its A halves (s r^T W of the weights it was computed against).
// On those weights the two agree: (W - s r r^T W) x = y - s r (r . y) for each writer, and the MoE output is the sum
// of the shared and routed writers.  On other weights they differ by s r r^T (W - W_source) x, so this is the model
// llama.cpp --lora runs only on the adapter's own source weights.  An adapter that does not carry the same -r on all
// three writers of every block (one made for some blocks only, or without the routed experts, or any other LoRA) is
// refused: projecting every write is not what it does.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "maya/artifact/gguf_reader.hpp"

namespace maya::ds4::ablate {

// the integer `key` of g, in [lo, hi]; absent -> true with `out` untouched
inline bool meta_int(const GgufFile& g, const std::string& path, const char* key, long long lo, long long hi,
                     long long& out, std::string& err) {
    const MetaValue* v = g.get(key);
    if (v == nullptr) return true;
    long long x = 0;
    switch (v->type) {
        case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
            if (v->u > (uint64_t) hi) { err = path + ": " + key + " out of range"; return false; }
            x = (long long) v->u;
            break;
        case MetaType::I8: case MetaType::I16: case MetaType::I32: case MetaType::I64:
            x = (long long) (int64_t) v->u;   // (the reader sign-extends into u)
            break;
        default:
            err = path + ": " + key + " is not an integer";
            return false;
    }
    if (x < lo || x > hi) { err = path + ": " + key + " out of range"; return false; }
    out = x;
    return true;
}

// the positive finite number `key` of g; absent -> true with `out` untouched
inline bool meta_pos(const GgufFile& g, const std::string& path, const char* key, double& out, std::string& err) {
    const MetaValue* v = g.get(key);
    if (v == nullptr) return true;
    const double x = v->is_num() ? v->num() : NAN;
    if (!std::isfinite(x) || !(x > 0.0) || x > 1e6) {
        err = path + ": " + key + " is not a positive finite number";
        return false;
    }
    out = x;
    return true;
}

// the F32 tensor `name` (its first `want` values; 0: all, up to 2^20), every byte of it inside the file
inline bool read_f32(const GgufFile& g, const std::string& path, const std::string& name, uint64_t want,
                     std::vector<float>& out, std::string& err) {
    const maya::TensorInfo* t = g.find(name);
    if (t == nullptr) { err = path + ": no " + name; return false; }
    if (t->type != 0) { err = path + ": " + name + " is not F32"; return false; }
    const uint64_t cap = want != 0 ? (1ull << 32) : (1ull << 20);   // (a routed lora_b is [1, dim, n_exp]: 2M at 384)
    uint64_t n = 1;
    for (uint64_t d : t->shape) {   // bound each dim and the running product first
        if (d == 0 || d > cap || n > cap / d) { err = path + ": " + name + " has an odd size"; return false; }
        n *= d;
    }
    if (want != 0) {
        if (n < want) { err = path + ": " + name + " has an odd size"; return false; }
        n = want;
    }
    const uint64_t size = g.file_size(), data = g.data_start(), bytes = n * 4;
    if (data > size || t->offset > size - data || bytes > size - data - t->offset) {   // (no sum that can wrap)
        err = path + ": " + name + " lies outside the file";
        return false;
    }
    out.resize((size_t) n);
    std::memcpy(out.data(), g.tensor_data(*t), (size_t) bytes);
    return true;
}

/// The direction of `path` (see the file comment): r unit length; `scale` 0 takes the file's (an adapter's
/// abliterate.scale x adapter.lora.alpha, else 1); `layer` 0 takes an adapter's own, or a one-layer control vector's.
/// An adapter must cover the model's `n_layer` blocks exactly.  `what` describes the pick for the start-up log.
inline bool load_direction(const std::string& path, int layer, int n_layer, float& scale, std::vector<float>& r,
                           std::string& what, std::string& err) {
    try {
        GgufFile g(path);
        const MetaValue* type = g.get("general.type");
        const bool adapter = type != nullptr && type->s == "adapter";
        if (adapter) {
            const std::string b0 = "blk.0.attn_output_b.weight.lora_b";
            if (!read_f32(g, path, b0, 0, r, err)) {
                err += " (not a rank-1 abliteration adapter)";
                return false;
            }
            const maya::TensorInfo* t0 = g.find(b0);
            if (t0->shape.size() != 2 || t0->shape[0] != 1) { err = path + ": " + b0 + " is not rank 1"; return false; }
            // the same -r on every writer of every block, or this is not a whole-model projection
            std::vector<float> b;
            for (int il = 0; il < n_layer; ++il)
                for (const char* w : {"attn_output_b", "ffn_down_shexp", "ffn_down_exps"}) {
                    const std::string base = "blk." + std::to_string(il) + "." + w + ".weight";
                    if (g.find(base + ".lora_a") == nullptr || g.find(base + ".lora_b") == nullptr) {
                        err = path + ": no " + base + " pair - only an adapter on every writer of every block is a "
                              "projection of every write";
                        return false;
                    }
                    if (!read_f32(g, path, base + ".lora_b", r.size(), b, err)) return false;
                    if (std::memcmp(b.data(), r.data(), r.size() * sizeof(float)) != 0) {
                        err = path + ": " + base + ".lora_b is not " + b0 + " - not a one-direction adapter";
                        return false;
                    }
                }
            if (g.find("blk." + std::to_string(n_layer) + ".attn_output_b.weight.lora_b") != nullptr) {
                err = path + ": an adapter for more than this model's " + std::to_string(n_layer) + " blocks";
                return false;
            }
            long long dl = layer;
            if (!meta_int(g, path, "abliterate.direction_layer", 1, 4096, dl, err)) return false;
            layer = (int) dl;
            if (scale == 0.0f) {
                double s = 1.0, alpha = 1.0;   // llama.cpp applies B A * alpha / rank, and the rank is 1
                if (!meta_pos(g, path, "abliterate.scale", s, err) || !meta_pos(g, path, "adapter.lora.alpha", alpha, err))
                    return false;
                scale = (float) (s * alpha);
            }
        } else {
            long long n_dirs = 0;
            if (!meta_int(g, path, "controlvector.layer_count", 0, 4096, n_dirs, err)) return false;
            if (layer <= 0) {
                if (n_dirs == 1) layer = 1;
                else {
                    err = path + ": a control vector with " + std::to_string(n_dirs) +
                          " directions: say which with --ablate-layer N (1-based)";
                    return false;
                }
            }
            const std::string tname = "direction." + std::to_string(layer);
            if (g.find(tname) == nullptr) {
                err = path + ": no " + tname + (n_dirs > 0 ? " (layers 1.." + std::to_string(n_dirs) + ")" : "");
                return false;
            }
            if (!read_f32(g, path, tname, 0, r, err)) return false;
            if (scale == 0.0f) {   // (a Maya direction file's own strength - maya.ablate.scale - else 1)
                double s = 1.0;
                if (!meta_pos(g, path, "maya.ablate.scale", s, err)) return false;
                scale = (float) s;
            }
        }
        if (!std::isfinite(scale) || !(scale > 0.0f)) {   // must not reach the GPU
            err = path + ": ablation scale is not a positive finite number";
            return false;
        }
        double ss = 0.0;
        for (float v : r) ss += (double) v * v;
        if (!(ss > 0.0) || !std::isfinite(ss)) {
            err = path + ": the direction is zero or not finite";
            return false;
        }
        const double inv = 1.0 / std::sqrt(ss);
        if (!std::isfinite(inv)) {   // a tiny-but-finite norm would overflow a float reciprocal; normalize in double
            err = path + ": the direction cannot be normalized (norm too small)";
            return false;
        }
        // an adapter's lora_b is -r; the projection r (r . y) does not care about the sign, r is kept as the direction
        for (float& v : r) v = (float) (adapter ? -(double) v * inv : (double) v * inv);
        char buf[200];
        if (adapter)
            std::snprintf(buf, sizeof buf, "adapter (direction layer %d), scale %.3g", layer, scale);
        else
            std::snprintf(buf, sizeof buf, "direction.%d, scale %.3g", layer, scale);
        what = "ds4: abliteration: " + path + " " + buf + ", projected out of every layer's attention and MoE writes";
        return true;
    } catch (const std::exception& e) {   // GgufFile refuses a malformed header by throwing
        err = path + ": " + e.what();
        return false;
    }
}

/// Rank-2 per-layer orthogonal subspace ablation (e.g. mrfakename Lucid rank-2 edit):
///   general.type = "ablate_subspace", abliterate.rank = 2
///   subspace.q      F32 [dim, 2]      -> stored row-major [2][dim] (q0, q1 orthonormal)
///   subspace.scales F32 [2, n_layer]  -> stored row-major [n_layer][2] ([il*2+0]=attn wo_b, [il*2+1]=shared ffn w2)
struct Subspace {
    int rank = 0;
    int dim = 0;
    std::vector<float> q;       // [2 * dim]
    std::vector<float> scales;  // [n_layer * 2]
};

/// Returns true with `matched=true` if `path` is an `ablate_subspace` GGUF and loaded cleanly;
/// returns true with `matched=false` if `path` is not a subspace file (caller falls back to load_direction);
/// returns false with `err` on a malformed subspace file.
inline bool load_subspace(const std::string& path, int n_layer, int dim, float scale_mult, Subspace& out,
                          bool& matched, std::string& what, std::string& err) {
    matched = false;
    try {
        GgufFile g(path);
        const MetaValue* type = g.get("general.type");
        if (type == nullptr || type->type != MetaType::STRING || type->s != "ablate_subspace") return true;
        matched = true;
        long long rk = 2;
        if (!meta_int(g, path, "abliterate.rank", 2, 2, rk, err)) return false;
        const maya::TensorInfo* tq = g.find("subspace.q");
        if (tq == nullptr || tq->shape.size() != 2 || (int) tq->shape[0] != dim || (int) tq->shape[1] != 2) {
            err = path + ": subspace.q must be F32 [" + std::to_string(dim) + ", 2]";
            return false;
        }
        const maya::TensorInfo* ts = g.find("subspace.scales");
        if (ts == nullptr || ts->shape.size() != 2 || (int) ts->shape[0] != 2 || (int) ts->shape[1] != n_layer) {
            err = path + ": subspace.scales must be F32 [2, " + std::to_string(n_layer) + "]";
            return false;
        }
        Subspace s;
        s.rank = (int) rk;
        s.dim = dim;
        if (!read_f32(g, path, "subspace.q", (uint64_t) dim * 2, s.q, err)) return false;
        if (!read_f32(g, path, "subspace.scales", (uint64_t) n_layer * 2, s.scales, err)) return false;
        for (float v : s.q)
            if (!std::isfinite(v)) { err = path + ": subspace.q has non-finite values"; return false; }
        for (float v : s.scales)
            if (!std::isfinite(v) || v < 0.0f) { err = path + ": subspace.scales has invalid values"; return false; }
        // Re-orthonormalize (Gram-Schmidt in double) to guarantee unit orthogonal q0, q1
        double n0 = 0.0;
        for (int i = 0; i < dim; ++i) n0 += (double) s.q[i] * s.q[i];
        if (!(n0 > 0.0) || !std::isfinite(n0)) { err = path + ": subspace.q[0] is zero"; return false; }
        const double inv0 = 1.0 / std::sqrt(n0);
        for (int i = 0; i < dim; ++i) s.q[i] = (float) ((double) s.q[i] * inv0);
        double dot01 = 0.0;
        for (int i = 0; i < dim; ++i) dot01 += (double) s.q[i] * s.q[dim + i];
        double n1 = 0.0;
        for (int i = 0; i < dim; ++i) {
            const double v = (double) s.q[dim + i] - dot01 * (double) s.q[i];
            n1 += v * v;
            s.q[dim + i] = (float) v;
        }
        if (!(n1 > 0.0) || !std::isfinite(n1)) { err = path + ": subspace.q[1] is zero"; return false; }
        const double inv1 = 1.0 / std::sqrt(n1);
        for (int i = 0; i < dim; ++i) s.q[dim + i] = (float) ((double) s.q[dim + i] * inv1);

        const float mult = scale_mult > 0.0f ? scale_mult : 1.0f;
        if (!std::isfinite(mult) || !(mult > 0.0f)) {
            err = path + ": ablation scale multiplier is not positive finite";
            return false;
        }
        int n_attn = 0, n_sh = 0;
        for (int il = 0; il < n_layer; ++il) {
            s.scales[(size_t) il * 2 + 0] *= mult;
            s.scales[(size_t) il * 2 + 1] *= mult;
            if (s.scales[(size_t) il * 2 + 0] > 0.0f) ++n_attn;
            if (s.scales[(size_t) il * 2 + 1] > 0.0f) ++n_sh;
        }
        out = std::move(s);
        char buf[256];
        std::snprintf(buf, sizeof buf, "rank-2 subspace (%d attn layers, %d shared-FFN layers, routed untouched), mult %.3g",
                      n_attn, n_sh, mult);
        what = "ds4: abliteration: " + path + " " + buf;
        return true;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

}  // namespace maya::ds4::ablate
