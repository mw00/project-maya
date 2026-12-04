// tests/hy4_lane_plan_test.cpp - standalone unit tests for hy4::SmallDispatchPlan & gen_cfg helpers (no GPU).
#include "../src/hy4/hy4_lane_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define HY4_REQUIRE(cond)                                                                         \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                  \
            std::abort();                                                                         \
        }                                                                                         \
    } while (0)

namespace {

void test_pack_unpack() {
    const uint64_t g = 0x123456789abcull;
    const uint64_t gc = hy4::pack_gen_cfg(g, 0x02u, 15u);
    HY4_REQUIRE(hy4::cfg_gen(gc) == g);
    HY4_REQUIRE(hy4::cfg_node_mask(gc) == 0x02u);
    HY4_REQUIRE(hy4::cfg_worker_cap(gc) == 15u);

    const uint64_t gc_all = hy4::pack_gen_cfg(1ull, hy4::kLaneAllNodes, hy4::kLaneNoWorkerCap);
    HY4_REQUIRE(hy4::cfg_gen(gc_all) == 1ull);
    HY4_REQUIRE(hy4::cfg_node_mask(gc_all) == 0xffu);
    HY4_REQUIRE(hy4::cfg_worker_cap(gc_all) == 255u);
}

void test_choose_row_chunk() {
    // Baseline preserved when disabled or T != 1 or n_groups > 4.
    HY4_REQUIRE(hy4::choose_row_chunk(1, 1536, 1, false) == 128);
    HY4_REQUIRE(hy4::choose_row_chunk(1, 1536, 4, true) == 128);
    HY4_REQUIRE(hy4::choose_row_chunk(5, 1536, 1, true) == 128);
    HY4_REQUIRE(hy4::choose_row_chunk(16, 1536, 1, true) == 128);

    // Small-group T=1 picks finer row chunks (32) for balanced dual-socket parallelism.
    HY4_REQUIRE(hy4::choose_row_chunk(1, 1536, 1, true) == 32);
    HY4_REQUIRE(hy4::choose_row_chunk(2, 1536, 1, true) == 32);
    HY4_REQUIRE(hy4::choose_row_chunk(3, 1536, 1, true) == 32);
    HY4_REQUIRE(hy4::choose_row_chunk(4, 1536, 1, true) == 32);
    HY4_REQUIRE(hy4::choose_row_chunk(1, 1536, 1, true, 64) == 64);
    HY4_REQUIRE(hy4::choose_row_chunk(1, 20, 1, true, 64) == 20);
}

void test_single_node_plan() {
    const int node_workers[2] = {31, 32};
    {
        // Single expert on remote NUMA node 1 (48 chunks, 32 workers on node 1).
        const int node_items[2] = {0, 48};
        const auto p = hy4::plan_small_dispatch(48, 2, 0, node_items, node_workers, 63, 32, true, true);
        HY4_REQUIRE(p.node_mask == 0x02u);
        HY4_REQUIRE(!p.caller_helps);
        HY4_REQUIRE(p.worker_cap == hy4::kLaneNoWorkerCap);
    }
    {
        // Single expert on local NUMA node 0 (12 chunks -> caller + 11 node-0 workers).
        const int node_items[2] = {12, 0};
        const auto p = hy4::plan_small_dispatch(12, 2, 0, node_items, node_workers, 63, 128, true, true);
        HY4_REQUIRE(p.node_mask == 0x01u);
        HY4_REQUIRE(p.caller_helps);
        HY4_REQUIRE(p.worker_cap == 11u);
    }
    {
        // Two experts, one on each node (24 items each).
        const int node_items[2] = {24, 24};
        const auto p = hy4::plan_small_dispatch(48, 2, 0, node_items, node_workers, 63, 64, true, true);
        HY4_REQUIRE(p.node_mask == 0x03u);
        HY4_REQUIRE(p.caller_helps);
        HY4_REQUIRE(p.worker_cap == 24u);
    }
    {
        // Zero-worker edge case on target node: safely falls back to caller/all nodes without deadlock.
        const int sparse_workers[2] = {1, 0};
        const int remote_items[2] = {0, 12};
        const auto p = hy4::plan_small_dispatch(12, 2, 0, remote_items, sparse_workers, 1, 128, true, true);
        int active_masked = 0;
        for (int q = 0; q < 2; ++q) {
            if ((p.node_mask >> q) & 1u) active_masked += sparse_workers[q];
        }
        HY4_REQUIRE(active_masked > 0 || p.caller_helps);
    }
}

void test_spread_plan() {
    const int node_workers[2] = {31, 32};
    const int node_items[2] = {0, 48};
    const auto p = hy4::plan_small_dispatch(48, 2, 0, node_items, node_workers, 63, 32, true, false);
    HY4_REQUIRE(p.node_mask == hy4::kLaneAllNodes);
    HY4_REQUIRE(p.caller_helps);
    HY4_REQUIRE(p.worker_cap == 24u);

    const auto off = hy4::plan_small_dispatch(48, 2, 0, node_items, node_workers, 63, 32, false, true);
    HY4_REQUIRE(off.node_mask == hy4::kLaneAllNodes);
    HY4_REQUIRE(off.worker_cap == hy4::kLaneNoWorkerCap);
    HY4_REQUIRE(off.caller_helps);
}

}  // namespace

int main() {
    test_pack_unpack();
    test_choose_row_chunk();
    test_single_node_plan();
    test_spread_plan();
    std::printf("hy4_lane_plan_test: ALL PASS\n");
    return 0;
}
