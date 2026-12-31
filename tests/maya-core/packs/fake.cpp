// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#include "fake.h"
#include <cstdlib>
#include <string_view>

extern "C" MAYA_PACK_EXPORT const maya_pack_v2 *maya_backend_entry_v2() {
    static auto ops = pack_fixture::table();
    static maya_pack_v2 pack{
        MAYA_PACK_ABI_MAJOR,
        MAYA_PACK_ABI_MINOR,
        sizeof(maya_pack_v2),
        0u,
        Q4_PACK_ID,
        "cuda",
        Q4_PACK_BUILD,
        &ops,
    };
    const char *value = std::getenv("Q4_TEST_PACK");
    const std::string_view fault = value ? value : "";
    if (fault == "null") return nullptr;
    if (fault == "major") ++pack.abi_major;
    if (fault == "minor") pack.abi_minor = 0u;
    if (fault == "short") pack.struct_size = 8u;
    if (fault == "wrong") pack.id = "sycl";
    if (fault == "vendor") pack.vendor = "hip";
    if (fault == "build") pack.build_id = "another-build";
    if (fault == "abi") ++ops.abi_major;
    if (fault == "size") --ops.struct_size;
    if (fault == "missing") ops.sync = nullptr;
    if (fault == "probe") ops.probe = pack_fixture::unexpected;
    return &pack;
}
