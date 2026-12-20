// Resolve DFlash2 block-attention mode independently of the device backend.
#pragma once

#include <string_view>

namespace strata::core {

inline constexpr bool dflash2_causal_attention(std::string_view mode, std::string_view geometry) {
    if (mode == "causal") return true;
    if (mode == "noncausal") return false;
    return geometry == "q4_lite";
}

}  // namespace strata::core
