// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include <cstddef>
#include <string_view>

namespace maya::exec {

inline constexpr char hy4_staged_vision_reason[] =
    "staged HY4 GPU execution is text-only: embedding inputs are not supported";

// Even a single stage takes the staged embedding path. A request for several
// devices can instead resolve to the ordinary single-GPU executor (no stages).
constexpr bool staged_hy4(std::string_view id, std::size_t stages_count) noexcept {
    return stages_count != 0 && (id == "hy4" || id == "hy4_flash" || id == "hy_v4_flash");
}

// Narrow the model's existing capability, never enable vision on a text-only
// architecture. Keep the helper independent of the loader and GPU headers.
template<class ModuleInfo>
bool resolve_hy4_vision(ModuleInfo &info, std::size_t stages_count, bool requested) {
    if (!staged_hy4(info.module_id, stages_count)) return info.vision_supported;
    info.vision_supported = false;
    info.mmproj.reset();
    info.mmproj_loaded = false;
    info.mmproj_projector.clear();
    info.vision_lend_cap = 0;
    if (requested && info.mmproj_error.empty()) info.mmproj_error = hy4_staged_vision_reason;
    return false;
}

}  // namespace maya::exec
