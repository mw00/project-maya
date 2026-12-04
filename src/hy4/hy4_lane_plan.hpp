// src/hy4/hy4_lane_plan.hpp - pure C++ planning helpers for small-batch CPU lane dispatch.
#pragma once

#include <algorithm>
#include <cstdint>

namespace hy4 {

inline constexpr int kDefaultLaneRowChunk = 128;
inline constexpr uint8_t kLaneAllNodes = 0xffu;
inline constexpr uint8_t kLaneNoWorkerCap = 255u;

struct SmallDispatchPlan {
    int row_chunk = kDefaultLaneRowChunk;
    uint8_t node_mask = kLaneAllNodes;
    uint8_t worker_cap = kLaneNoWorkerCap;
    bool caller_helps = true;
};

/// Pack a 48-bit job generation sequence alongside an 8-bit active NUMA node mask and an 8-bit per-node worker cap.
inline uint64_t pack_gen_cfg(uint64_t gen, uint8_t node_mask, uint8_t worker_cap) {
    return (gen << 16) | (static_cast<uint64_t>(node_mask) << 8) | static_cast<uint64_t>(worker_cap);
}

inline uint64_t cfg_gen(uint64_t gc) { return gc >> 16; }
inline uint8_t cfg_node_mask(uint64_t gc) { return static_cast<uint8_t>((gc >> 8) & 0xffu); }
inline uint8_t cfg_worker_cap(uint64_t gc) { return static_cast<uint8_t>(gc & 0xffu); }

/// Choose a row chunk size for Gate/Up or Down projections.
/// When fast_on is false (or outside T==1 small-group regimes), preserves the 128-row default.
inline int choose_row_chunk(int n_groups, int n_rows, int T, bool fast_on, int env_chunk_override = 0) {
    if (!fast_on || T != 1 || n_groups <= 0 || n_groups > 4 || n_rows <= 0) return kDefaultLaneRowChunk;
    if (env_chunk_override > 0) {
        const int c = std::max(16, std::min(kDefaultLaneRowChunk, env_chunk_override));
        return std::min(c, n_rows);
    }
    int c = kDefaultLaneRowChunk;
    if (n_groups <= 4) c = 32;
    return std::min(c, n_rows);
}

/// Plan which NUMA nodes and how many workers per node participate in a small-batch parallel_for call.
inline SmallDispatchPlan plan_small_dispatch(int n_items, int n_nodes, int caller_node, const int* node_items,
                                             const int* node_active_workers, int total_active_workers, int row_chunk,
                                             bool fast_on, bool single_node_only, int cap_override = 0,
                                             bool caller_helps_remote = false) {
    SmallDispatchPlan plan;
    plan.row_chunk = row_chunk > 0 ? row_chunk : kDefaultLaneRowChunk;
    if (!fast_on || n_items <= 1 || n_nodes <= 0 || total_active_workers <= 0 || node_items == nullptr ||
        node_active_workers == nullptr) {
        return plan;
    }

    const int capped_nodes = std::min(n_nodes, 8);
    uint8_t used_mask = 0;
    int active_nodes = 0;
    int first_node = -1;
    int masked_workers = 0;
    for (int q = 0; q < capped_nodes; ++q) {
        if (node_items[q] > 0) {
            used_mask = static_cast<uint8_t>(used_mask | (1u << q));
            ++active_nodes;
            if (first_node < 0) first_node = q;
            masked_workers += std::max(0, node_active_workers[q]);
        }
    }

    if (active_nodes == 0) return plan;

    if (single_node_only && masked_workers > 0) {
        plan.node_mask = used_mask;
        const bool caller_on_used = caller_node >= 0 && caller_node < capped_nodes && ((used_mask >> caller_node) & 1u) != 0;
        plan.caller_helps = caller_on_used || caller_helps_remote;
        if (active_nodes == 1) {
            const int q = first_node;
            const int nw = std::max(0, node_active_workers[q]);
            const int need = std::max(1, n_items - (plan.caller_helps ? 1 : 0));
            const int want = cap_override > 0 ? std::min(cap_override, nw) : std::min(need, nw);
            plan.worker_cap = want >= nw ? kLaneNoWorkerCap : static_cast<uint8_t>(std::max(1, std::min(254, want)));
            return plan;
        }
        if (cap_override > 0) {
            plan.worker_cap = static_cast<uint8_t>(std::max(1, std::min(254, cap_override)));
            return plan;
        }
        int max_per_node = 0;
        for (int q = 0; q < capped_nodes; ++q) {
            if (node_items[q] > 0) {
                const int help = (plan.caller_helps && q == caller_node) ? 1 : 0;
                max_per_node = std::max(max_per_node, std::max(1, node_items[q] - help));
            }
        }
        if (n_items < masked_workers) {
            plan.worker_cap = static_cast<uint8_t>(std::max(1, std::min(254, max_per_node)));
        }
        return plan;
    }

    // Spread across all nodes (may still cap workers per node if total items < total workers).
    plan.node_mask = kLaneAllNodes;
    plan.caller_helps = true;
    if (cap_override > 0) {
        plan.worker_cap = static_cast<uint8_t>(std::max(1, std::min(254, cap_override)));
        return plan;
    }
    if (n_items < total_active_workers) {
        const int need = std::max(1, n_items - 1);
        const int per_node = std::max(1, (need + capped_nodes - 1) / capped_nodes);
        plan.worker_cap = static_cast<uint8_t>(std::min(254, per_node));
    }
    return plan;
}

}  // namespace hy4
