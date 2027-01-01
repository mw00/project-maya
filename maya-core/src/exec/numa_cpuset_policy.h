// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace maya::exec {

struct NumaCpu {
    int cpu_id = -1;
    int node   = 0;
};

struct NumaCoreLayout {
    int                  numa_nodes = 1;
    std::vector<NumaCpu> physical_cpus;

    int auto_threads(int fallback) const noexcept {
        if (physical_cpus.empty()) return fallback;
        return static_cast<int>(std::min<std::size_t>(physical_cpus.size(), 64));
    }

    // Slot 0 belongs to the caller. Explicit thread counts may wrap the layout.
    NumaCpu slot(std::size_t id) const noexcept {
        if (physical_cpus.empty()) return {};
        return physical_cpus[id % physical_cpus.size()];
    }
};

// The affinity list is sorted by logical CPU ID. Look up only allowed CPUs so
// an excluded SMT sibling cannot claim a (package, core) pair first.
template <typename Topology>
NumaCoreLayout select_numa_physical_cores(const std::vector<int> &allowed, Topology topology) {
    std::map<int, std::vector<int>> by_node;
    std::set<std::pair<int, int>> seen;
    std::size_t max_len = 0;
    for (int cpu : allowed) {
        const auto [node, core] = topology(cpu);
        if (!seen.emplace(node, core).second) continue;
        auto &cpus = by_node[node];
        cpus.push_back(cpu);
        max_len = std::max(max_len, cpus.size());
    }

    NumaCoreLayout layout;
    layout.numa_nodes = std::max(1, static_cast<int>(by_node.size()));
    layout.physical_cpus.reserve(seen.size());
    for (std::size_t i = 0; i < max_len; ++i) {
        for (const auto &[node, cpus] : by_node) {
            if (i < cpus.size()) layout.physical_cpus.push_back({cpus[i], node});
        }
    }
    return layout;
}

// Empty when the calling thread's affinity is unavailable.
NumaCoreLayout discover_numa_physical_cores();

}  // namespace maya::exec
