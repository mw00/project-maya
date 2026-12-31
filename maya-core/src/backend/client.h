// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once
#include "backend_abi.h"
#include "q4_dev.h"

namespace q4 {
void validate_backend(const maya_backend_ops_v1 *);

std::unique_ptr<q4_dev_ops> open_backend(const maya_backend_ops_v1 *, const gpu_backend_options &);
std::vector<q4_dev_info> probe_backend(const maya_backend_ops_v1 *);
} // namespace q4
