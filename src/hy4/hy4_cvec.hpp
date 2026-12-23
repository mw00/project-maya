// src/hy4/hy4_cvec.hpp - Hy4-flash refusal-direction control vector file loader
// and cache-identity helpers.  Format (little-endian):
//   int32 points, hc, k, E  then float32 [points][hc][k][E].
// points == n_layer + 1 (point 0 = embedding / layer 0 entry, 1..n_layer-1 =
// layer entries, n_layer = output before hc_head).  Semantics: project out k
// orthogonal directions per HC stream at each point:
//   for j: d = dot(x_s, v[point,s,j]); x_s -= (scale * d) * v[point,s,j].
#pragma once

#ifndef XXH_INLINE_ALL
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace hy4 {

struct CvecFile {
    bool loaded = false;
    int points = 0, hc = 0, k = 0, E = 0;
    float scale = 1.0f;
    std::vector<float> data;          // [points][hc][k][E]
    std::string digest;               // 32 hex (XXH3-128 of the file bytes)
    std::string tag;                  // " cvec=1:<digest>:k=...:scale=...:mode=project:points=..."
    std::vector<std::string> notes;

    void clear() {
        loaded = false; points = hc = k = E = 0; scale = 1.0f;
        data.clear(); digest.clear(); tag.clear(); notes.clear();
    }

    size_t point_stride() const { return (size_t) hc * (size_t) k * (size_t) E; }
    const float* point_table(int p) const {
        if (!loaded || p < 0 || p >= points) return nullptr;
        return data.data() + (size_t) p * point_stride();
    }

    bool load(const std::string& path, int n_layer, int want_hc, int want_E, float want_scale,
              std::string& err) {
        clear();
        if (path.empty()) { err = "control vector: empty path"; return false; }
        if (!std::isfinite(want_scale) || !(want_scale > 0.0f)) {
            err = "control vector: scale must be finite and > 0";
            return false;
        }
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "control vector: cannot open " + path; return false; }
        const std::streamoff sz = f.tellg();
        if (sz < 16) { err = path + ": too short for a control vector header"; return false; }
        if ((uint64_t) sz > (uint64_t) std::numeric_limits<size_t>::max()) {
            err = path + ": file too large"; return false;
        }
        f.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes((size_t) sz);
        if (!f.read((char*) bytes.data(), (std::streamsize) bytes.size())) {
            err = path + ": cannot read the file";
            return false;
        }
        if (bytes.size() >= 4 &&
            (std::memcmp(bytes.data(), "GGUF", 4) == 0 || std::memcmp(bytes.data(), "GGML", 4) == 0)) {
            err = path + ": GGUF/GGML control vectors are not supported by Hy4; use its multi-point .bin direction file";
            return false;
        }
        int32_t h[4] = {0, 0, 0, 0};
        std::memcpy(h, bytes.data(), 16);
        if (h[0] <= 0 || h[1] <= 0 || h[2] <= 0 || h[3] <= 0) {
            err = path + ": invalid header dimensions";
            return false;
        }
        const int P = h[0], H = h[1], K = h[2], E = h[3];
        if (P != n_layer + 1) {
            err = path + ": points " + std::to_string(P) + " != n_layer+1 (" + std::to_string(n_layer + 1) + ")";
            return false;
        }
        if (H != want_hc) {
            err = path + ": streams " + std::to_string(H) + " != model hc " + std::to_string(want_hc);
            return false;
        }
        if (E != want_E) {
            err = path + ": hidden " + std::to_string(E) + " != model n_embd " + std::to_string(want_E);
            return false;
        }
        if (K < 1 || K > 64) {
            err = path + ": unsupported directions per stream " + std::to_string(K);
            return false;
        }
        const size_t n = (size_t) P * (size_t) H * (size_t) K * (size_t) E;
        if (n > (std::numeric_limits<size_t>::max() - 16) / sizeof(float)) {
            err = path + ": shape overflows"; return false;
        }
        const size_t need = 16 + n * sizeof(float);
        if (bytes.size() != need) {
            err = path + ": size " + std::to_string(bytes.size()) + " != expected " + std::to_string(need);
            return false;
        }
        data.resize(n);
        std::memcpy(data.data(), bytes.data() + 16, n * sizeof(float));
        // Point 0 is allowed to be all zero (the upstream fit starts at point 1).
        // Every direction at point >= 1 must be finite and non-zero.
        bool any_nonzero = false;
        bool warned_norm = false;
        for (int p = 0; p < P; ++p) {
            for (int s = 0; s < H; ++s) {
                for (int j = 0; j < K; ++j) {
                    const float* v = data.data() + (((size_t) p * H + s) * K + j) * (size_t) E;
                    double ss = 0.0;
                    for (int d = 0; d < E; ++d) {
                        if (!std::isfinite(v[d])) {
                            err = path + ": non-finite value at point " + std::to_string(p) +
                                  " stream " + std::to_string(s) + " dir " + std::to_string(j);
                            return false;
                        }
                        ss += (double) v[d] * (double) v[d];
                    }
                    if (p == 0) continue;
                    const double nrm = std::sqrt(ss);
                    if (!(nrm > 0.0)) {
                        err = path + ": zero direction at point " + std::to_string(p) +
                              " stream " + std::to_string(s) + " dir " + std::to_string(j);
                        return false;
                    }
                    any_nonzero = true;
                    if (!warned_norm && std::fabs(nrm - 1.0) > 1e-2) {
                        warned_norm = true;
                        notes.push_back(path + ": direction norm " + std::to_string(nrm) +
                                        " differs from 1 (kept as-is)");
                    }
                }
            }
        }
        if (!any_nonzero) {
            err = path + ": all directions at points >= 1 are zero";
            return false;
        }
        const XXH128_hash_t dg = XXH3_128bits_withSeed(bytes.data(), bytes.size(), 0x9e3779b97f4a7c15ULL);
        char hex[33];
        std::snprintf(hex, sizeof hex, "%016llx%016llx", (unsigned long long) dg.low64,
                      (unsigned long long) dg.high64);
        this->points = P; this->hc = H; this->k = K; this->E = E;
        scale = want_scale;
        digest = hex;
        char sc[32];
        std::snprintf(sc, sizeof sc, "%.9g", (double) scale);
        tag = std::string(" cvec=1:") + digest + ":k=" + std::to_string(K) + ":scale=" + sc +
              ":mode=project:points=0-" + std::to_string(P - 1);
        loaded = true;
        return true;
    }
};

inline const char* cvec_tag_of(const CvecFile& c, bool on) { return (on && c.loaded) ? c.tag.c_str() : ""; }

// Parse an identity string made by adding optional suffixes to `base`:
//   base + optional(" cvec=...") + optional(" lora=...") + optional(" swatail=none")
// The optional lora suffix is folded into *cvec_out so the combined control tag is compared
// as one exact string by existing callers.  Without a lora suffix the parse is byte-identical
// to before, so old caches (both switches off) keep matching.
// Returns false for any other/duplicate/unknown suffix.
inline bool split_cvec_identity(const std::string& ex_id, const std::string& base, std::string* cvec_out,
                                bool* swatail_out) {
    if (cvec_out) cvec_out->clear();
    if (swatail_out) *swatail_out = false;
    if (ex_id.size() < base.size() || ex_id.compare(0, base.size(), base) != 0) return false;
    std::string rem = ex_id.substr(base.size());
    if (rem.empty()) return true;
    if (rem.compare(0, 6, " cvec=") == 0) {
        const size_t sp = rem.find(' ', 1);
        if (sp == std::string::npos) {
            if (cvec_out) *cvec_out = rem;
            return true;
        }
        if (cvec_out) *cvec_out = rem.substr(0, sp);
        rem = rem.substr(sp);
    }
    if (rem.compare(0, 6, " lora=") == 0) {
        const size_t sp = rem.find(' ', 1);
        const std::string lora_seg = (sp == std::string::npos) ? rem : rem.substr(0, sp);
        if (cvec_out) *cvec_out += lora_seg;
        rem = (sp == std::string::npos) ? std::string() : rem.substr(sp);
    }
    if (rem == " swatail=none") {
        if (swatail_out) *swatail_out = true;
        return true;
    }
    return rem.empty();
}

inline bool cvec_identity_matches(const std::string& ex_id, const std::string& base) {
    return split_cvec_identity(ex_id, base, nullptr, nullptr);
}

}  // namespace hy4
