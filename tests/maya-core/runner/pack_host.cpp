// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#include <stdexcept>
#include "src/backend/client.h"
#include "src/backend/packs.h"

namespace q4 {
namespace {
const maya_backend_ops_v1 *installed_table() {
    static const auto packs = maya::loader::discover_packs(Q4_RUNNER);
    if (const auto *ops = packs.find(Q4_RUNNER)) return ops;
    throw std::runtime_error(packs.warnings.empty() ? "missing " Q4_RUNNER " pack" : packs.warnings.front());
}
}

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options &options) {
    return open_backend(installed_table(), options);
}

std::vector<q4_dev_info> probe_gpu_devices() {
    return probe_backend(installed_table());
}

std::unique_ptr<backend> make_gpu_backend(const model &m, const gpu_backend_options &options) {
    return make_dev_backend(m, options, make_gpu_dev_ops(options));
}
}
