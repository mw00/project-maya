// src/ds4/ds4_loop.hpp - a looped DeepSeek-V4.1 adapter (tools/ds4/loop_pack.py's GGUF) read and checked on the host.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "maya/artifact/gguf_reader.hpp"

namespace maya::ds4::loop {

/// The model's sizes the adapter's tensors must fit.
struct Shapes {
    int dim = 0, hc = 0, nl = 0, q_lora = 0, hd = 0, heads = 0, o_groups = 0, o_lora = 0, ff = 0;
};

/// A site's LoRA pair: a [groups][in][rank], b [groups][rank][out], row-major.
struct Pair {
    std::vector<float> a, b;
    int in = 0, out = 0, groups = 1;
    bool zero = true;   // every value of b is 0
};
enum Site { kWqA, kWkv, kWqB, kWoA, kWoB, kS1, kS3, kS2, kSites };
inline const char* site_name(int s) {
    static const char* n[kSites] = {"wq_a", "wkv", "wq_b", "wo_a", "wo_b", "s1", "s3", "s2"};
    return n[s];
}

/// Pass q's workspace entry (q >= 1): gs, gm [hc][dim], a [2 dim][rank], b [rank][dim].
struct Entry {
    std::vector<float> gs, gm, a, b;
    bool zero = false;   // gs and gm all 0: the entry is the anchor itself
};

struct Adapter {
    int core_first = 0, core_end = 0, coda_end = 0, passes = 0, entry_rank = 0, rank = 0;
    float scale = 0.0f;
    bool control = false;
    std::string digest, source;
    std::vector<Entry> entry;                    // pass q's at q - 1
    std::vector<std::array<Pair, kSites>> lora;  // layer il's at il - core_first
};

namespace detail {

inline const MetaValue& meta(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    if (v == nullptr) throw std::runtime_error(std::string("no ") + key);
    return *v;
}
inline int meta_int(const GgufFile& g, const char* key, int lo, int hi) {
    const MetaValue& v = meta(g, key);
    if (!v.is_num() || v.num() < lo || v.num() > hi || v.num() != std::floor(v.num()))
        throw std::runtime_error(std::string(key) + " out of range");
    return (int) v.num();
}
inline std::string meta_str(const GgufFile& g, const char* key) {
    const MetaValue& v = meta(g, key);
    if (v.type != MetaType::STRING) throw std::runtime_error(std::string(key) + " is not a string");
    return v.s;
}
// the F32 tensor `name` of [rows][cols] (ne[0] = cols), every value finite
inline std::vector<float> f32(const GgufFile& g, const std::string& name, uint64_t rows, uint64_t cols) {
    const TensorInfo* t = g.find(name);
    if (t == nullptr) throw std::runtime_error("no " + name);
    if (t->type != 0) throw std::runtime_error(name + " is not F32");
    if (t->shape.size() != 2 || t->shape[0] != cols || t->shape[1] != rows)
        throw std::runtime_error(name + ": not [" + std::to_string(rows) + "][" + std::to_string(cols) + "]");
    const uint64_t bytes = rows * cols * 4, size = g.file_size(), data = g.data_start();
    if (data > size || t->offset > size - data || bytes > size - data - t->offset)
        throw std::runtime_error(name + " lies outside the file");
    std::vector<float> v((size_t) (rows * cols));
    std::memcpy(v.data(), g.tensor_data(*t), (size_t) bytes);
    for (float x : v)
        if (!std::isfinite(x)) throw std::runtime_error(name + ": a value that is not finite");
    return v;
}
inline bool all_zero(const std::vector<float>& v) {
    for (float x : v)
        if (x != 0.0f) return false;
    return true;
}

}  // namespace detail

/// The adapter of `path` for a model of shapes m into out; false with err on any mismatch.
inline bool load(const std::string& path, const Shapes& m, Adapter& out, std::string& err) {
    try {
        GgufFile g(path);
        using namespace detail;
        if (meta_int(g, "maya.loop.version", 1, 1) != 1) throw std::runtime_error("maya.loop.version");
        Adapter a;
        a.core_first = meta_int(g, "maya.loop.core_first", 1, m.nl - 1);
        a.core_end = meta_int(g, "maya.loop.core_end", a.core_first + 1, m.nl);
        a.coda_end = meta_int(g, "maya.loop.coda_end", a.core_end, m.nl);
        if (a.coda_end != m.nl) throw std::runtime_error("the coda does not end at the model's last layer");
        a.passes = meta_int(g, "maya.loop.passes", 2, 64);
        a.entry_rank = meta_int(g, "maya.loop.entry_rank", 1, 1 << 20);
        a.rank = meta_int(g, "maya.loop.lora_rank", 1, 1 << 20);
        if (meta_int(g, "maya.loop.hidden", 1, 1 << 20) != m.dim || meta_int(g, "maya.loop.hc", 1, 64) != m.hc)
            throw std::runtime_error("another model's hidden size or streams");
        if (meta_int(g, "maya.loop.wo_a_groups", 1, 64) != m.o_groups) throw std::runtime_error("wo_a's groups");
        const MetaValue& sc = meta(g, "maya.loop.lora_scale");
        if (!sc.is_num() || !std::isfinite(sc.num()) || !(sc.num() > 0)) throw std::runtime_error("maya.loop.lora_scale");
        a.scale = (float) sc.num();
        const MetaValue& ctl = meta(g, "maya.loop.control");
        if (ctl.type != MetaType::BOOL) throw std::runtime_error("maya.loop.control is not a bool");
        a.control = ctl.u != 0;
        a.digest = meta_str(g, "maya.loop.digest");
        a.source = meta_str(g, "maya.loop.source");
        const uint64_t D = (uint64_t) m.dim, H = (uint64_t) m.hc, E = (uint64_t) a.entry_rank, R = (uint64_t) a.rank;
        for (int q = 1; q < a.passes; ++q) {
            const std::string p = "entry." + std::to_string(q) + ".";
            Entry e;
            e.gs = f32(g, p + "gs", H, D);
            e.gm = f32(g, p + "gm", H, D);
            e.a = f32(g, p + "a", 2 * D, E);
            e.b = f32(g, p + "b", E, D);
            e.zero = all_zero(e.gs) && all_zero(e.gm);
            a.entry.push_back(std::move(e));
        }
        const int QB = m.heads * m.hd, OG = m.o_groups;
        if (OG <= 0 || QB % OG != 0) throw std::runtime_error("the model's wo_a groups");
        const int io[kSites][2] = {{m.dim, m.q_lora}, {m.dim, m.hd},     {m.q_lora, QB}, {QB / OG, m.o_lora},
                                   {OG * m.o_lora, m.dim}, {m.dim, m.ff}, {m.dim, m.ff}, {m.ff, m.dim}};
        for (int il = a.core_first; il < a.coda_end; ++il) {
            std::array<Pair, kSites> ps;
            for (int s = 0; s < kSites; ++s) {
                Pair& pr = ps[(size_t) s];
                pr.in = io[s][0], pr.out = io[s][1], pr.groups = s == kWoA ? OG : 1;
                for (int gi = 0; gi < pr.groups; ++gi) {
                    const std::string n = "blk." + std::to_string(il) + "." + site_name(s) +
                                          (s == kWoA ? "." + std::to_string(gi) : std::string());
                    const std::vector<float> va = f32(g, n + ".lora_a", (uint64_t) pr.in, R);
                    const std::vector<float> vb = f32(g, n + ".lora_b", R, (uint64_t) pr.out);
                    pr.a.insert(pr.a.end(), va.begin(), va.end());
                    pr.b.insert(pr.b.end(), vb.begin(), vb.end());
                }
                pr.zero = all_zero(pr.b);
            }
            a.lora.push_back(std::move(ps));
        }
        out = std::move(a);
        return true;
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
}

}  // namespace maya::ds4::loop
