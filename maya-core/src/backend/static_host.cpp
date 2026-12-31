// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "client.h"

namespace q4 {
namespace {
const maya_backend_ops_v1 *linked_table() {
#if defined(Q4_WITH_SYCL) || defined(Q4_GPU_SYCL)
    return maya_sycl_ops_v1();
#else
    return maya_gpu_ops_v1();
#endif
}
} // namespace

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options &opt) {
    return open_backend(linked_table(), opt);
}

std::vector<q4_dev_info> probe_gpu_devices() {
    return probe_backend(linked_table());
}

std::unique_ptr<backend> make_gpu_backend(const model &m, const gpu_backend_options &opt) {
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}
} // namespace q4
