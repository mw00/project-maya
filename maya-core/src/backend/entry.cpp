// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#include "pack_abi.h"

#include <cstring>

namespace {
const char *vendor_for_pack_id(const char *id) noexcept {
    if (!id) return nullptr;
    if (std::strncmp(id, "cuda", 4) == 0) return "cuda";
    if (std::strncmp(id, "hip", 3) == 0) return "hip";
    if (std::strncmp(id, "sycl", 4) == 0) return "sycl";
    if (std::strncmp(id, "metal", 5) == 0) return "metal";
    if (std::strncmp(id, "cpu", 3) == 0) return "cpu";
    return nullptr;
}
} // namespace

extern "C" MAYA_PACK_EXPORT const maya_pack_v2 *maya_backend_entry_v2() {
    static const maya_pack_v2 pack = []() {
#ifdef Q4_WITH_SYCL
        const auto factory = maya_sycl_ops_v1;
        const char *detected = vendor_for_pack_id(Q4_PACK_ID);
        const char *vendor = detected ? detected : "sycl";
#else
        const auto factory = maya_gpu_ops_v1;
        const char *vendor = vendor_for_pack_id(Q4_PACK_ID);
#endif
        return maya_pack_v2{
            MAYA_PACK_ABI_MAJOR,
            MAYA_PACK_ABI_MINOR,
            sizeof(maya_pack_v2),
            0u,
            Q4_PACK_ID,
            vendor,
            Q4_PACK_BUILD,
            factory(),
        };
    }();
    return &pack;
}
