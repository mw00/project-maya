// src/hy4/hy4_lora.hpp - Hy4-flash LoRA GGUF adapter loader and CPU oracle (no CUDA/ggml dependency).
//
// Format: GGUF v3 adapter with `general.architecture=hy_v4_flash`, `general.type=adapter`,
// `adapter.type=lora`, and rank-1 F32 pairs named `blk.<layer>.<writer>.weight.lora_{a,b}`
// where writer is one of `attn_output`, `ffn_routed_up`, `ffn_down_shexp`.  GGUF dims put ne[0]
// first: lora_a is [K, 1] (input side), lora_b is [1, E] (output side).
//
// `adapter.lora.alpha=0.0` is llama.cpp's sentinel for "skip alpha/rank scaling": the effective
// strength is `adapter_scale` (default 1.0), NOT zero.  Non-zero alpha multiplies by alpha/rank.
// The forward delta is an ADD on the writer's output: y += scale * (x . a) * b, which is not
// equivalent to the project-out performed by hy4_cvec.hpp.
#pragma once

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../include/maya/artifact/gguf_reader.hpp"

namespace hy4 {

using maya::GgufFile;
using maya::MetaType;
using maya::MetaValue;

enum class LoraWriter : int { AttnOutput = 0, FfnRoutedUp = 1, FfnDownShexp = 2 };

struct LoraEntry {
    int layer = -1;
    LoraWriter writer = LoraWriter::AttnOutput;
    uint64_t K = 0, E = 0;
    // Pointers into LoraFile::file_'s read-only mmap; valid only while that LoraFile lives.
    const float* a = nullptr;              // [K] (rank 1)
    const float* b = nullptr;              // [E] (rank 1)
};

// Plain CPU reference for the CUDA kernel `k::lora_add`: y[T,E] += scale * (x[T,K] . a[K]) * b[E].
// `scale == 0` leaves y bit-for-bit unchanged; no scratch, no allocation.
inline void lora_add_cpu(float* y, const float* x, const float* a, const float* b,
                         int T, uint64_t K, uint64_t E, float scale) {
    if (!std::isfinite(scale) || scale == 0.0f || T <= 0 || K == 0 || E == 0 ||
        y == nullptr || x == nullptr || a == nullptr || b == nullptr) return;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * K;
        float* yt = y + (size_t) t * E;
        float dot = 0.0f;
        for (uint64_t k = 0; k < K; ++k) dot += xt[k] * a[k];
        const float s = scale * dot;
        for (uint64_t d = 0; d < E; ++d) yt[d] += s * b[d];
    }
}

struct LoraFile {
    bool loaded = false;
    float scale = 1.0f;
    double alpha = 0.0;
    int rank = 1;
    std::string digest;                    // 32 hex (XXH3-128 over the adapter payload)
    std::string tag;                       // " lora=1:<digest>:scale=...:mode=lora_add:pairs=..."
    std::string notes;
    std::vector<LoraEntry> entries;

    void clear() {
        loaded = false; scale = 1.0f; alpha = 0.0; rank = 1;
        digest.clear(); tag.clear(); notes.clear(); entries.clear(); file_.reset();
    }

    const LoraEntry* find(int layer, LoraWriter writer) const {
        if (!loaded) return nullptr;
        for (const auto& e : entries)
            if (e.layer == layer && e.writer == writer) return &e;
        return nullptr;
    }

    size_t payload_bytes() const {
        size_t n = 0;
        for (const auto& e : entries) n += (size_t) (e.K + e.E) * sizeof(float);
        return n;
    }

    // `want_scale` is the --lora-scale value (1.0 by default); 0 disables the effect.
    // `want_E` is the model's n_embd (3072 for Hy4-flash); mismatched lora_b output dims are rejected.
    // `strict_geometry` enforces Hy4-flash's per-writer lora_a input dims and layer ranges (on for the real model).
    bool load(const std::string& path, float want_scale, std::string& err,
              uint64_t want_E = 3072, bool strict_geometry = true) {
        clear();
        if (!std::isfinite(want_scale) || want_scale < 0.0f) {
            err = "lora: scale must be finite and >= 0";
            return false;
        }
        try {
            file_ = std::make_shared<GgufFile>(path);
        } catch (const std::exception& e) {
            err = std::string("lora: ") + e.what();
            return false;
        }
        const GgufFile& f = *file_;
        if (f.version() != 3) {
            err = "lora: unsupported GGUF version " + std::to_string(f.version()) + " (expected 3)";
            return false;
        }
        const MetaValue* arch = f.get("general.architecture");
        const MetaValue* kind = f.get("general.type");
        const MetaValue* atype = f.get("adapter.type");
        if (!arch || arch->type != MetaType::STRING || arch->s != "hy_v4_flash" ||
            !kind || kind->type != MetaType::STRING || kind->s != "adapter" ||
            !atype || atype->type != MetaType::STRING || atype->s != "lora") {
            err = "lora: expected GGUF adapter (general.architecture=hy_v4_flash, general.type=adapter, adapter.type=lora)";
            return false;
        }
        const MetaValue* am = f.get("adapter.lora.alpha");
        if (!am) { err = "lora: missing adapter.lora.alpha"; return false; }
        switch (am->type) {
        case MetaType::F32: case MetaType::F64: alpha = am->f; break;
        case MetaType::U8: case MetaType::U16: case MetaType::U32: case MetaType::U64:
        case MetaType::BOOL: alpha = (double) am->u; break;
        case MetaType::I8:  alpha = (double) (int8_t) am->u; break;
        case MetaType::I16: alpha = (double) (int16_t) am->u; break;
        case MetaType::I32: alpha = (double) (int32_t) am->u; break;
        case MetaType::I64: alpha = (double) (int64_t) am->u; break;
        default: err = "lora: adapter.lora.alpha is not numeric"; return false;
        }
        if (!std::isfinite(alpha) || alpha < 0.0) {
            err = "lora: adapter.lora.alpha must be finite and >= 0"; return false;
        }

        // Parse every tensor name: blk.<il>.<writer>.weight.lora_{a,b}.
        struct RawPair {
            int layer = -1;
            LoraWriter writer = LoraWriter::AttnOutput;
            uint64_t K = 0, E = 0;
            const float* a = nullptr;
            const float* b = nullptr;
            bool has_a = false, has_b = false;
        };
        std::map<std::pair<int, int>, RawPair> by_key;
        std::vector<const float*> payloads;
        std::vector<size_t> payload_elems;
        const uint64_t data_bytes = f.file_size() - f.data_start();
        for (const auto& t : f.tensors()) {
            const std::string& n = t.name;
            const size_t dot1 = n.find('.');
            if (dot1 == std::string::npos || n.compare(0, dot1, "blk") != 0) {
                err = "lora: unexpected tensor name " + n; return false;
            }
            const size_t dot2 = n.find('.', dot1 + 1);
            if (dot2 == std::string::npos) { err = "lora: bad tensor name " + n; return false; }
            int layer = -1;
            try { layer = std::stoi(n.substr(dot1 + 1, dot2 - dot1 - 1)); }
            catch (...) { err = "lora: bad layer in " + n; return false; }
            if (layer < 0 || layer > 127) { err = "lora: layer out of range in " + n; return false; }
            const size_t wpos = dot2 + 1;
            const size_t dot3 = n.find('.', wpos);
            if (dot3 == std::string::npos) { err = "lora: bad tensor name " + n; return false; }
            const std::string wname = n.substr(wpos, dot3 - wpos);
            LoraWriter writer;
            if (wname == "attn_output") writer = LoraWriter::AttnOutput;
            else if (wname == "ffn_routed_up") writer = LoraWriter::FfnRoutedUp;
            else if (wname == "ffn_down_shexp") writer = LoraWriter::FfnDownShexp;
            else { err = "lora: unsupported writer " + wname + " in " + n; return false; }
            const std::string suffix = ".weight.lora_";
            if (n.compare(dot3, suffix.size(), suffix) != 0) {
                err = "lora: bad suffix in " + n; return false;
            }
            const std::string side = n.substr(dot3 + suffix.size());
            const bool is_a = side == "a", is_b = side == "b";
            if (!is_a && !is_b) { err = "lora: bad side in " + n; return false; }
            if (t.type != 0) { err = "lora: expected F32 tensor " + n; return false; }
            const uint64_t elems = t.elements();
            if (t.offset > data_bytes || elems > (data_bytes - t.offset) / sizeof(float)) {
                err = "lora: tensor data out of bounds in " + n; return false;
            }
            const float* ptr = reinterpret_cast<const float*>(f.tensor_data(t));
            for (uint64_t i = 0; i < elems; ++i) {
                if (!std::isfinite(ptr[i])) { err = "lora: non-finite value in " + n; return false; }
            }
            payloads.push_back(ptr);
            payload_elems.push_back((size_t) elems);
            auto& p = by_key[{(int) writer, layer}];
            p.layer = layer; p.writer = writer;
            if (is_a) {
                if (p.has_a) { err = "lora: duplicate lora_a for " + n; return false; }
                if (t.shape.size() < 2 || t.shape[1] != 1 || t.shape[0] == 0) {
                    err = "lora: lora_a must be [K,1] in " + n; return false;
                }
                for (size_t i = 2; i < t.shape.size(); ++i)
                    if (t.shape[i] != 1) { err = "lora: lora_a rank > 1 in " + n; return false; }
                p.K = t.shape[0]; p.a = ptr; p.has_a = true;
            } else {
                if (p.has_b) { err = "lora: duplicate lora_b for " + n; return false; }
                if (t.shape.size() < 2 || t.shape[0] != 1 || t.shape[1] == 0) {
                    err = "lora: lora_b must be [1,E] in " + n; return false;
                }
                for (size_t i = 2; i < t.shape.size(); ++i)
                    if (t.shape[i] != 1) { err = "lora: lora_b rank > 1 in " + n; return false; }
                p.E = t.shape[1]; p.b = ptr; p.has_b = true;
            }
        }
        if (by_key.empty()) { err = "lora: adapter has no lora_a/lora_b pairs"; return false; }
        for (auto& kv : by_key) {
            const auto& p = kv.second;
            if (!p.has_a || !p.has_b) {
                err = "lora: unpaired lora_a/lora_b at layer " + std::to_string(p.layer); return false;
            }
            if (p.E != want_E) {
                err = "lora: lora_b output dim " + std::to_string(p.E) + " != " + std::to_string(want_E);
                return false;
            }
            if (strict_geometry) {
                bool ok = false;
                if (p.writer == LoraWriter::AttnOutput)
                    ok = (p.layer >= 0 && p.layer <= 41) && (p.K == 8192 || p.K == 16384);
                else if (p.writer == LoraWriter::FfnRoutedUp)
                    ok = (p.layer >= 26 && p.layer <= 41) && p.K == 1536;
                else
                    ok = (p.layer >= 31 && p.layer <= 37) && p.K == 1536;
                if (!ok) {
                    err = "lora: unexpected geometry at layer " + std::to_string(p.layer) +
                          " writer " + std::to_string((int) p.writer) + " K=" + std::to_string(p.K);
                    return false;
                }
            }
            entries.push_back({p.layer, p.writer, p.K, p.E, p.a, p.b});
        }
        rank = 1;     // lora_b.shape[0] == 1 (rank-1 adapter); llama.cpp uses b->ne[0], NOT a->ne[0]
        scale = (alpha != 0.0) ? (float) ((double) want_scale * alpha / (double) rank) : want_scale;
        if (!std::isfinite(scale)) { err = "lora: effective scale overflows float"; return false; }
        XXH128_hash_t h = XXH3_128bits_withSeed(nullptr, 0, 0x9e3779b97f4a7c15ULL);
        for (size_t i = 0; i < payloads.size(); ++i)
            h = XXH3_128bits_withSeed(payloads[i], payload_elems[i] * sizeof(float), h.low64 ^ h.high64);
        char hex[33];
        std::snprintf(hex, sizeof hex, "%016llx%016llx",
                      (unsigned long long) h.low64, (unsigned long long) h.high64);
        digest = hex;
        char sc[32];
        std::snprintf(sc, sizeof sc, "%.9g", (double) scale);
        tag = std::string(" lora=1:") + digest + ":scale=" + sc +
              ":mode=lora_add:pairs=" + std::to_string(entries.size());
        if (alpha == 0.0) notes = "alpha=0 is llama.cpp's sentinel: strength uses --lora-scale (default 1.0)";
        loaded = true;
        return true;
    }

    // Apply one writer's LoRA add on CPU; returns false when that (layer, writer) has no adapter.
    bool apply_cpu(float* y, const float* x, int T, int layer, LoraWriter writer) const {
        const LoraEntry* e = find(layer, writer);
        if (!e) return false;
        lora_add_cpu(y, x, e->a, e->b, T, e->K, e->E, scale);
        return true;
    }

private:
    std::shared_ptr<GgufFile> file_;        // owns the mmap backing a/b pointers
};

// Packed device-table layout: one flat F32 buffer holding every entry's a[K] then b[E],
// copied to each GPU so lora_add needs only (layer, writer) -> (off_a, off_b) lookup.
struct LoraSlot {
    int layer = -1;
    LoraWriter writer = LoraWriter::AttnOutput;
    uint64_t K = 0, E = 0;
    size_t off_a = 0, off_b = 0;
};
inline std::vector<LoraSlot> lora_layout(const LoraFile& f, std::vector<float>& host) {
    host.clear();
    std::vector<LoraSlot> slots;
    if (!f.loaded) return slots;
    for (const auto& e : f.entries) {
        LoraSlot s;
        s.layer = e.layer; s.writer = e.writer; s.K = e.K; s.E = e.E;
        s.off_a = host.size();
        host.insert(host.end(), e.a, e.a + e.K);
        s.off_b = host.size();
        host.insert(host.end(), e.b, e.b + e.E);
        slots.push_back(s);
    }
    return slots;
}

// Combine the independent cvec and lora cache-tag suffixes in a fixed order.
inline std::string ctrl_combined_tag(const char* cvec_tag, const char* lora_tag) {
    const std::string c = cvec_tag ? cvec_tag : "";
    const std::string l = lora_tag ? lora_tag : "";
    return c + l;
}

} // namespace hy4
