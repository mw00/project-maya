// src/ds4/ds4_reader_cpus.hpp - NUMA-local core ordering for prefill reader pools.
// CPU-lane decode pools take a node's physical cores from index 0 forward (and the service thread runs on core 0).
// Ordering each GPU's reader pool from the tail of its NUMA node (and advancing an offset across GPUs sharing a node)
// keeps prefill readers off the decode workers' cores and off each other when multiple GPUs share a socket.
#pragma once

#include <cstddef>
#include <vector>

namespace maya::ds4 {

/// Return `node_cpus` ordered from the tail, rotated by `offset` (modulo `node_cpus.size()`).
/// Empty input returns an empty vector.
inline std::vector<int> reader_core_order(const std::vector<int>& node_cpus, size_t offset) {
    const size_t n = node_cpus.size();
    std::vector<int> out;
    if (n == 0) return out;
    out.reserve(n);
    const size_t start = offset % n;
    for (size_t i = 0; i < n; ++i) {
        const size_t back = (start + i) % n;
        out.push_back(node_cpus[n - 1 - back]);
    }
    return out;
}

}  // namespace maya::ds4
