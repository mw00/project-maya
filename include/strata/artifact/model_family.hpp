// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  The ENGINE runs only the families `model_family_runs`
// names; a recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Hy4Flash,     ///< Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool + 4-Module Engram + 5L DFly2)
    Inkling2Loop, ///< Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24->48 Looped MoE + SITU + AttnRes + ShortConv + DSpark)
    Ling32Air,    ///< inclusionAI Ling-3.2-Air 100B-A6B (35 KDA + 7 absorbed MLA, 40 x 512-expert ALF-LB MoE with FWHT-128 slabs, .strata v1.1)
    MuseGlimmer,  ///< Meta Muse Glimmer 30B / 1.5-30B (dense 52-layer hybrid sliding/full attention + QK-norm + logit softcap)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "inkling2" || arch == "inkling2_loop" || arch == "inkling2_loop_text") return ModelFamily::Inkling2Loop;
    // Ling-3.2-Air's Section 0 names no top-level "arch": config.model_type is bailing_moe_v3_vl and strata_family bailing_moe_v3
    if (arch == "bailing_moe_v3" || arch == "bailing_moe_v3_vl" || arch == "bailing_moe_v3_vision" || arch == "ling_3_2_air") return ModelFamily::Ling32Air;
    if (arch == "muse-glimmer" || arch == "muse_glimmer") return ModelFamily::MuseGlimmer;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Inkling2Loop:
        return "inkling2_loop";
    case ModelFamily::Ling32Air:
        return "bailing_moe_v3";
    case ModelFamily::MuseGlimmer:
        return "muse-glimmer";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Hy4Flash:
        return "Tencent Hy4-Flash";
    case ModelFamily::Inkling2Loop:
        return "Thinking Machines Inkling 2 Mini";
    case ModelFamily::Ling32Air:
        return "Ling-3.2-Air";
    case ModelFamily::MuseGlimmer:
        return "Muse Glimmer";
    default:
        return "an unknown model";
    }
}

/// Qwen3.6 and hy4-flash use separate engines from Flash-Next.
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    if (f == ModelFamily::Hy4Flash)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') needs a build made with -DSTRATA_BUILD_HY4_FLASH=ON; this build does not run it yet. "
               "`strata --families` lists what this build runs";
    if (f == ModelFamily::MuseGlimmer)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') needs a CUDA build made with -DSTRATA_BUILD_MUSE_GLIMMER=ON; this build does not run it yet. "
               "`strata --families` lists what this build runs";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata
