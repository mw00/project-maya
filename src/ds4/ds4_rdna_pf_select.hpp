#pragma once

#include <cstdlib>
#include <cstring>

namespace ds4::iq::rdna_pf {

// Parse DS4_IQ1_RDNA_PF environment variable:
//   unset / empty / "auto" -> 6 (hardware-adaptive auto)
//   "0" or negative        -> 0 (disabled)
//   "1".."5"               -> explicit opt-in mode (1..5)
inline int parse_rdna_pf_env(const char* v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return 6;
    const int n = std::atoi(v);
    return n > 0 ? n : 0;
}

// Return true when gcn_arch is RDNA 3 (gfx11xx) or RDNA 4 (gfx12xx).
inline bool rdna_pf_arch_supported(const char* gcn_arch) {
    if (gcn_arch == nullptr) return false;
    return std::strncmp(gcn_arch, "gfx11", 5) == 0 || std::strncmp(gcn_arch, "gfx12", 5) == 0;
}

// Resolve DS4_IQ1_RDNA_PF launch mode for one GPU.
// Returns 0 when disabled, or the launch mode (1..5):
//   - Explicit opt_env in 1..5 stays enabled on both RDNA 3 (gfx11xx) and RDNA 4 (gfx12xx).
//   - Auto (opt_env == 6):
//       * RDNA 4 (gfx12xx, e.g. gfx1200 / gfx1201): disabled (0). On 64-CU discrete RDNA 4
//         cards (Radeon AI PRO R9700, issue #2031), set_rdna_pf* regresses IQ1_S/IQ2_XXS/IQ3_XXS
//         prefill by 20 to 42% compared to the fallback path.
//         rdna4_auto (a build's DS4_IQ_RDNA4_PF_AUTO, maya-hy4's): the RDNA 3 rule below instead -
//         Hy4's down sets run about 20% faster on these kernels there.
//       * RDNA 3 / 3.5 (gfx11xx): integrated or <= 60 CU GPUs (e.g. Gorgon Halo / Strix Halo)
//         pick 2-tier BM=32/64 max-occupancy (5); wider discrete GPUs (e.g. RX 7900 XTX)
//         pick 3-tier BM=32/64/128 (4).
//       * Non-RDNA3/4 or unknown arch: disabled (0).
inline int resolve_rdna_pf_opt(int opt_env, const char* gcn_arch, int integrated, int effective_cus,
                               bool rdna4_auto = false) {
    if (opt_env <= 0 || !rdna_pf_arch_supported(gcn_arch)) return 0;
    if (opt_env != 6) return opt_env;
    if (!rdna4_auto && std::strncmp(gcn_arch, "gfx12", 5) == 0) return 0;
    return (integrated != 0 || (effective_cus > 0 && effective_cus <= 60)) ? 5 : 4;
}

}  // namespace ds4::iq::rdna_pf
