// src/hy4/hy4_exl3_pack.hpp - a layer's routed experts in EXL3 form, where they lie in the model's files.  No GPU here.
//
// Two more kinds of lines in tensors.txt (beside `file` and `t`, for layers without ffn_*_exps tensors):
//   x <layer> <k2> <cb> <in> <out> <bytes> <gate: suh svh trellis> <up: ...> <down: ...>
//       k2 = twice the bits a weight, cb = the codebook, in / out = the gate's (the down's are the reverse), bytes = one
//       expert from its first byte to its last (more than its parts' sum: the files keep 4 bytes before a trellis), the nine numbers = its parts' offsets from that first byte
//       (each layer has its own k2 and bytes: a pack can have K 1.5, 2 and 2.5 in different layers)
//   e <layer> <expert> <file> <offset>       the expert's first byte in that file (any address)
// and the pack's sources.json: the size and time of every `file`, in the same order (tools/hy4/pack_exl3.py).
// Every expert of a layer has the same inner offsets.  The order of the experts in the file is free.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace hy4 {

/// A file the pack reads, as it is now
struct Exl3File {
    std::string path;
    uint64_t bytes = 0;
    int64_t mtime_ns = 0;
};

/// Whether the files are still those the pack was made from.  One exchanged for another that is long enough would be
/// read at the old places: other bytes as weights, and no error anywhere
inline bool exl3_files_kept(const std::string& json, const std::vector<Exl3File>& now, std::string& err) {
    size_t at = json.find("\"files\"");
    // (the next number of that name.  In a file's name the quotes are escaped, so it is never taken for one)
    const auto next = [&](const char* key, int64_t& v) {
        const std::string k = std::string("\"") + key + "\":";
        if (at != std::string::npos) at = json.find(k, at);
        if (at == std::string::npos) return false;
        v = std::strtoll(json.c_str() + (at += k.size()), nullptr, 10);
        return true;
    };
    const std::string again = " Make the pack again with tools/hy4/pack_exl3.py (it copies no weights)";
    int64_t size = 0, time = 0;
    for (const Exl3File& f : now) {
        if (!next("size", size) || !next("mtime_ns", time)) {
            err = "sources.json does not name every model file of this pack." + again;
            return false;
        }
        if ((uint64_t) size != f.bytes || time != f.mtime_ns) {
            err = f.path + " changed after this pack was made, so the answers would be wrong." + again;
            return false;
        }
    }
    return true;
}

struct Exl3Layer {
    int k2 = 0, cb = 0, n_in = 0, n_out = 0;
    size_t bytes = 0;                                         // an expert in the file
    size_t suh[3] = {}, svh[3] = {}, trellis[3] = {};         // gate, up, down: from the expert's first byte
    std::vector<int> file;                                    // [expert] (-1: no line)
    std::vector<uint64_t> off;
    std::vector<const uint8_t*> at;                           // [expert] its first byte in the mapping (bind)

    /// an expert's slot in VRAM: its bytes as they are from the slot's start, whatever its address in the file was, so
    /// that each part lies there as the offsets say
    size_t slot() const { return (bytes + 255) / 256 * 256; }
    size_t trellis_bytes() const { return (size_t) (n_in / 16) * (size_t) (n_out / 16) * 16u * (size_t) k2; }
};

struct Exl3Experts {
    std::map<int, Exl3Layer> layers;

    bool any() const { return !layers.empty(); }
    const Exl3Layer* get(int il) const {
        const auto it = layers.find(il);
        return it == layers.end() ? nullptr : &it->second;
    }

    /// Which layers have which K, in half bits, where not all have the same ("1-5:3,6-15:4,16-20:5"; "" for one K): for the key
    /// of times measured with a pack.  Its largest expert says the K of a pack with one, not that of a mixed one
    std::string k2_mix() const {
        std::string s;
        bool mixed = false;
        for (auto a = layers.begin(); a != layers.end();) {
            auto b = a, last = a;
            while (++b != layers.end() && b->second.k2 == a->second.k2 && b->first == last->first + 1) last = b;
            mixed = mixed || a->second.k2 != layers.begin()->second.k2;
            s += (s.empty() ? "" : ",") + std::to_string(a->first) + "-" + std::to_string(last->first) + ":" + std::to_string(a->second.k2);
            a = b;
        }
        return mixed ? s : "";
    }

    /// An `x` or `e` line behind its tag
    bool line(const std::string& tag, std::istringstream& is, int n_expert, std::string& err) {
        int il = -1;
        if (!(is >> il) || il < 0) return bad(err, tag + " line without a layer");
        if (n_expert <= 0) return bad(err, "a model of " + std::to_string(n_expert) + " experts");
        if (tag == "x") {
            Exl3Layer l;
            is >> l.k2 >> l.cb >> l.n_in >> l.n_out >> l.bytes;
            for (int r = 0; r < 3; ++r) is >> l.suh[r] >> l.svh[r] >> l.trellis[r];
            if (!is) return bad(err, "x line of layer " + std::to_string(il) + " cut short");
            l.file.assign((size_t) n_expert, -1);
            l.off.assign((size_t) n_expert, 0);
            if (!layers.emplace(il, std::move(l)).second) return bad(err, "layer " + std::to_string(il) + " twice");
            return true;
        }
        int e = -1, f = -1;
        uint64_t off = 0;
        if (!(is >> e >> f >> off)) return bad(err, "e line of layer " + std::to_string(il) + " cut short");
        const auto it = layers.find(il);
        if (it == layers.end()) return bad(err, "an expert of layer " + std::to_string(il) + " before its x line");
        if (e < 0 || e >= n_expert || f < 0) return bad(err, where(il, e) + " is not one of " + std::to_string(n_expert));
        if (it->second.file[(size_t) e] >= 0) return bad(err, where(il, e) + " twice");
        it->second.file[(size_t) e] = f;
        it->second.off[(size_t) e] = off;
        return true;
    }

    /// Every layer of [first, n_layer) there and whole: a bitrate and shape the kernels take, the parts inside an expert
    /// and apart, every expert inside its file and none over another.  Two experts exchanged cannot be seen here (the
    /// files' names are gone): the pack's writer checks that
    bool check(int first, int n_layer, int lat, int ff, const std::vector<size_t>& file_bytes, std::string& err) const {
        for (int il = first; il < n_layer; ++il)
            if (!get(il)) return bad(err, "layer " + std::to_string(il) + " has no EXL3 experts (all layers or none)");
        std::map<int, std::vector<std::pair<uint64_t, uint64_t>>> used;   // (file: each expert's first byte and end)
        for (const auto& [il, l] : layers) {
            const std::string w = "layer " + std::to_string(il);
            if (il < first || il >= n_layer) return bad(err, w + " has no routed experts");
            if (l.cb != 2)
                return bad(err, w + ": made with codebook " + std::to_string(l.cb) + ".  maya-hy4 runs EXL3 experts with codebook 2 (mul1)");
            if (l.k2 < 3 || l.k2 > 6)
                return bad(err, w + ": made at K " + std::to_string(l.k2 / 2) + (l.k2 % 2 ? ".5" : "") + ".  maya-hy4 runs EXL3 experts at K 1.5, 2, 2.5 and 3");
            if (l.n_in != lat || l.n_out != ff || lat % 128 || ff % 128)
                return bad(err, w + ": experts of " + std::to_string(l.n_in) + " x " + std::to_string(l.n_out) + ", not " +
                                    std::to_string(lat) + " x " + std::to_string(ff));
            std::vector<std::pair<size_t, size_t>> part;
            for (int r = 0; r < 3; ++r) {
                const size_t in = (size_t) (r == 2 ? ff : lat), out = (size_t) (r == 2 ? lat : ff);
                if (l.suh[r] % 2 || l.svh[r] % 2 || l.trellis[r] % 4)
                    return bad(err, w + ": a part on an address the kernels do not take");
                part.emplace_back(l.suh[r], 2 * in);
                part.emplace_back(l.svh[r], 2 * out);
                part.emplace_back(l.trellis[r], l.trellis_bytes());
            }
            if (!apart(part, l.bytes)) return bad(err, w + ": an expert's parts overlap or leave its bytes");
            size_t sum = 0;
            for (const auto& p : part) sum += p.second;
            if (l.bytes - sum >= l.trellis_bytes() / (size_t) l.k2)   // (one matrix, half a bit more.  The files keep 12 bytes)
                return bad(err, w + ": an expert has " + std::to_string(l.bytes - sum) + " bytes more than its parts (a K too low?)");
            for (size_t e = 0; e < l.file.size(); ++e) {
                const int f = l.file[e];
                if (f < 0) return bad(err, where(il, (int) e) + " is missing");
                if ((size_t) f >= file_bytes.size() || l.bytes > file_bytes[(size_t) f] ||
                    l.off[e] > file_bytes[(size_t) f] - l.bytes)
                    return bad(err, where(il, (int) e) + " is outside its file (cut short, or not the file this pack was made from)");
                used[f].emplace_back(l.off[e], l.off[e] + l.bytes);
            }
        }
        for (auto& [f, v] : used) {
            std::sort(v.begin(), v.end());
            for (size_t i = 1; i < v.size(); ++i)
                if (v[i].first < v[i - 1].second) return bad(err, "two experts overlap in file " + std::to_string(f));
        }
        return true;
    }

    /// The experts' addresses in the files' mappings (after check)
    void bind(const std::vector<const uint8_t*>& map) {
        for (auto& [il, l] : layers) {
            (void) il;
            l.at.resize(l.file.size());
            for (size_t e = 0; e < l.file.size(); ++e) l.at[e] = map[(size_t) l.file[e]] + l.off[e];
        }
    }

private:
    static bool bad(std::string& err, const std::string& what) {
        err = "EXL3 experts: " + what;
        return false;
    }
    static std::string where(int il, int e) { return "layer " + std::to_string(il) + ", expert " + std::to_string(e); }
    static bool apart(std::vector<std::pair<size_t, size_t>> part, size_t all) {
        std::sort(part.begin(), part.end());
        size_t end = 0;
        for (const auto& [a, n] : part) {
            if (a < end || n > all || a > all - n) return false;
            end = a + n;
        }
        return true;
    }
};

/// Whether MAYA_GLM_EXL3_DECODE<n> (one: that GPU's, counts first) or MAYA_GLM_EXL3_DECODE (all) asks the shared EXL3
/// kernels for the ones of older cards: their window sums the experts itself, for GLM's plan, and hy4 has none
inline bool exl3_old_kernels(const char* one, const char* all) {
    for (const char* v : {one, all}) {
        const std::string s = v ? v : "";
        if (s == "legacy" || s == "legacy-f32") return true;
        if (s == "new") return false;
    }
    return false;
}

/// Why a GPU cannot run EXL3 experts here, or nothing.  major.minor: its compute capability, 0: not an NVIDIA one.  Below 8.0
/// the shared kernels take the older cards' set by themselves (exl3_old_kernels: when asked to)
inline std::string exl3_card_why_not(int major, int minor, const char* one, const char* all) {
    if (major <= 0) return "EXL3 experts run on NVIDIA GPUs only";
    if (major < 8)
        return "EXL3 experts need an NVIDIA GPU of compute capability 8.0 or newer (RTX 30 series on), this one has " +
               std::to_string(major) + "." + std::to_string(minor);
    if (exl3_old_kernels(one, all)) return "EXL3 experts do not run with MAYA_GLM_EXL3_DECODE=legacy (the kernels of older GPUs)";
    return "";
}

}  // namespace hy4
