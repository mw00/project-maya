#pragma once
// include/maya/core/glm_tp_auto.hpp - host-only decision logic for automatic Volta TP=3+ when drafting is off.
//
// Automatic TP activates ONLY when:
//   - MAYA_GLM_TP is unset/empty (MAYA_GLM_TP=1/0 disables; MAYA_GLM_TP=N>=2 forces TP=N as before),
//   - the Volta sm_70 kernel library is compiled in (non-Volta/HIP/SYCL builds stay unchanged),
//   - drafting is off (no DFlash2 and either NO_MTP, NO_SPEC, or the model has no NextN block),
//   - no explicit layer split (MAYA_GLM_SPLIT / --layer-split is empty or "auto") and no expert helper,
//   - at least 3 candidate GPUs are visible/selected and ALL of them are homogeneous Volta sm_70 (cc 7.0),
//   - the model is TP-eligible (GLM-5.3-Flash mHC GGUF pack), P2P is available on all pairs, and it fits in VRAM.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <cmath>

namespace maya::core {

struct GlmAutoTpDev {
    int dev = 0;
    int major = 0;
    int minor = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    std::string name;
};

struct GlmAutoTpInput {
    const char* env_tp = nullptr;
    const char* env_split = nullptr;
    const char* layer_split = nullptr;
    bool has_helper = false;
    bool has_dflash = false;
    bool no_mtp = false;
    bool no_spec = false;
    bool model_has_mtp = true;
    bool v100_compiled = false;
    bool model_tp_eligible = false;
    bool p2p_ok = false;
    bool plan_fits = false;
    std::vector<GlmAutoTpDev> devs;
};

struct GlmAutoTpDecision {
    bool use_tp = false;
    bool forced = false;
    std::vector<int> devs;
    const char* reason = "";
};

inline GlmAutoTpDecision glm_auto_tp_select(const GlmAutoTpInput& in) {
    GlmAutoTpDecision out;
    if (in.env_tp != nullptr && in.env_tp[0] != '\0') {
        const int n = std::atoi(in.env_tp);
        if (n >= 2) {
            out.use_tp = true;
            out.forced = true;
            for (const auto& d : in.devs) {
                if ((int) out.devs.size() >= n) break;
                if (std::find(out.devs.begin(), out.devs.end(), d.dev) == out.devs.end()) out.devs.push_back(d.dev);
            }
            for (int d = 0; (int) out.devs.size() < n; ++d)
                if (std::find(out.devs.begin(), out.devs.end(), d) == out.devs.end()) out.devs.push_back(d);
            out.devs.resize((size_t) n);
            out.reason = "explicit MAYA_GLM_TP";
            return out;
        }
        out.reason = "disabled by MAYA_GLM_TP";
        return out;
    }

    if (!in.v100_compiled) {
        out.reason = "Volta kernel library not compiled";
        return out;
    }
    if (in.has_helper) {
        out.reason = "expert helper active";
        return out;
    }
    if (in.has_dflash) {
        out.reason = "DFlash2 drafting active";
        return out;
    }
    const bool drafting_off = in.no_mtp || in.no_spec || !in.model_has_mtp;
    if (!drafting_off) {
        out.reason = "MTP drafting active";
        return out;
    }
    const std::string spec = in.env_split != nullptr ? std::string(in.env_split)
                                                     : (in.layer_split != nullptr ? std::string(in.layer_split) : std::string());
    if (!spec.empty() && spec != "auto") {
        out.reason = "explicit layer split";
        return out;
    }
    if (!in.model_tp_eligible) {
        out.reason = "model not TP-eligible";
        return out;
    }
    if (in.devs.size() < 3) {
        out.reason = "fewer than 3 GPUs";
        return out;
    }
    for (const auto& d : in.devs) {
        if (d.major != 7 || d.minor != 0) {
            out.reason = "non-Volta GPU present";
            return out;
        }
        if (!in.devs[0].name.empty() && !d.name.empty() && d.name != in.devs[0].name) {
            out.reason = "heterogeneous GPUs";
            return out;
        }
    }
    if (!in.p2p_ok) {
        out.reason = "P2P unavailable";
        return out;
    }
    if (!in.plan_fits) {
        out.reason = "model does not fit in VRAM under TP";
        return out;
    }
    const size_t n = std::min<size_t>(in.devs.size(), 8);
    out.use_tp = true;
    out.forced = false;
    out.devs.reserve(n);
    for (size_t i = 0; i < n; ++i) out.devs.push_back(in.devs[i].dev);
    out.reason = "auto Volta TP (drafting off)";
    return out;
}

}  // namespace maya::core
