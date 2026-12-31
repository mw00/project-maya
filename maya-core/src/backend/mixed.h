// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#pragma once
#include "client.h"

namespace q4 {
std::unique_ptr<q4_dev_ops> open_mixed(const maya_backend_ops_v1 *cuda, const maya_backend_ops_v1 *sycl,
                                       const gpu_backend_options &options);
} // namespace q4
