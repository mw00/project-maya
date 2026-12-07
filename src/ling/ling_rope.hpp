#pragma once
// Opt-in YaRN RoPE scaling for Ling.  Default-off behavior is byte-identical to native RoPE.
// The device kernels receive a prepared POD; all host normalization (JSON, ramp bounds, mscale)
// lives here so every call site shares one formula.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ling {

struct LingRopeScaling {
    bool enabled = false;             // true only for type=yarn
    double factor = 1.0;
    int original = 0;                 // original_max_position_embeddings
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    double mscale = 1.0;
    double mscale_all_dim = 0.0;
    double attention_factor = 0.0;    // <=0 means derive from factor/mscale

    // Prepared fields (do not set by hand):
    float base = 0.0f;
    int dim = 0;
    float low = 0.0f;
    float high = 1.0f;
    float attn = 1.0f;

    void prepare(int dim_, double base_, int default_original = 262144) {
        dim = dim_;
        base = (float) base_;
        low = 0.0f;
        high = 1.0f;
        attn = 1.0f;
        if (!enabled || dim <= 0 || base_ <= 0.0) return;
        factor = factor > 0.0 ? factor : 1.0;
        beta_fast = beta_fast > 0.0 ? beta_fast : 32.0;
        beta_slow = beta_slow > 0.0 ? beta_slow : 1.0;
        int orig = original > 0 ? original : default_original;
        auto corr = [&](double rot) {
            return (double) dim * std::log((double) orig / (rot * 6.28318530717958647692)) /
                   (2.0 * std::log(base_));
        };
        const double l = std::max(std::floor(corr(beta_fast)), 0.0);
        const double h = std::min(std::ceil(corr(beta_slow)), (double) (dim - 1));
        low = (float) l;
        high = (float) std::max(h, l + 1e-3);
        auto mscale_of = [](double scale, double m) {
            return scale <= 1.0 ? 1.0 : 0.1 * m * std::log(scale) + 1.0;
        };
        if (attention_factor > 0.0) {
            attn = (float) attention_factor;
        } else if (mscale != 0.0 && mscale_all_dim != 0.0) {
            attn = (float) (mscale_of(factor, mscale) / mscale_of(factor, mscale_all_dim));
        } else {
            attn = (float) mscale_of(factor, 1.0);
        }
    }

    // Stable suffix appended to engine_version so KV snapshots from different RoPE
    // configurations never hit each other.  Empty when disabled => byte-identical.
    std::string fingerprint_suffix() const {
        if (!enabled) return std::string();
        char buf[256];
        std::snprintf(buf, sizeof(buf), "|yarn:f=%.9g,o=%d,bf=%.9g,bs=%.9g,m=%.9g,ma=%.9g,af=%.9g",
                      factor, original, beta_fast, beta_slow, mscale, mscale_all_dim, attention_factor);
        return std::string(buf);
    }
};

// Minimal flat-JSON reader: {"type":"yarn","factor":4,...}
// Returns false on malformed input; unknown keys are ignored for forward compatibility.
inline bool parse_rope_scaling(const std::string& s, LingRopeScaling& r) {
    r = LingRopeScaling{};
    std::string type;
    auto str_key = [&](const char* key, std::string& out) {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return false;
        p = s.find(':', p + pat.size());
        if (p == std::string::npos) return false;
        p = s.find('"', p + 1);
        if (p == std::string::npos) return false;
        size_t e = s.find('"', p + 1);
        if (e == std::string::npos) return false;
        out = s.substr(p + 1, e - p - 1);
        return true;
    };
    auto num_key = [&](const char* key, double& out) {
        std::string pat = std::string("\"") + key + "\"";
        size_t p = s.find(pat);
        if (p == std::string::npos) return false;
        p = s.find(':', p + pat.size());
        if (p == std::string::npos) return false;
        const char* q = s.c_str() + p + 1;
        while (*q == ' ' || *q == '\t' || *q == '\n') ++q;
        char* end = nullptr;
        double v = std::strtod(q, &end);
        if (end == q) return false;
        out = v;
        return true;
    };
    if (!str_key("type", type)) return false;
    std::transform(type.begin(), type.end(), type.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    if (type == "off" || type == "none" || type == "default") { r.enabled = false; return true; }
    if (type != "yarn") return false;
    r.enabled = true;
    double d = 0.0;
    if (num_key("factor", d)) r.factor = d;
    if (num_key("original_max_position_embeddings", d)) r.original = (int) d;
    if (num_key("beta_fast", d)) r.beta_fast = d;
    if (num_key("beta_slow", d)) r.beta_slow = d;
    if (num_key("mscale", d)) r.mscale = d;
    if (num_key("mscale_all_dim", d)) r.mscale_all_dim = d;
    if (num_key("attention_factor", d)) r.attention_factor = d;
    return r.factor > 0.0;
}

}  // namespace ling
