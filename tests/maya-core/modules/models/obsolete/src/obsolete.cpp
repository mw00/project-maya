// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "module_abi.h"

// Stale manifest next to a binary built for a different major.
extern "C" MAYA_EXPORT const maya_module_v1 *MAYA_ENTRY(uint32_t) {
    static const auto incompatible = [] {
        maya_module_v1 m{};
        m.abi_major = MAYA_MODULE_ABI_MAJOR + 1;
        m.struct_size = sizeof m;
        return m;
    }();
    return &incompatible;
}
