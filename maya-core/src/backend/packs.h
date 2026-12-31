// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#pragma once

#include "pack_abi.h"
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace maya::backend {
class DynamicLibrary;
}

namespace maya::loader {

struct Pack {
    std::string id;
    std::shared_ptr<maya::backend::DynamicLibrary> library;
    const maya_backend_ops_v1 *ops = nullptr;
    std::string build_id;
    std::string loaded_path;
};

// One registry per engine invocation. Keep it in scope across every context,
// including the temporary ones opened during calibration.
struct Packs {
    std::map<std::string, Pack> by_vendor;
    std::vector<std::string> warnings;
    const maya_backend_ops_v1 *find(const std::string &vendor) const;
    int list(bool devices) const;
};

Packs discover_packs(const std::string &vendor = {}, bool allow_pack_v1 = false);

// Instrumentation hook (null in shipping binaries; used by unit tests and dedicated traced CLI).
using DiscoverPacksObserver = void (*)(const std::string &vendor);
void set_discover_packs_observer(DiscoverPacksObserver fn) noexcept;
uint64_t discover_packs_call_count() noexcept;
void reset_discover_packs_call_count() noexcept;

} // namespace maya::loader
