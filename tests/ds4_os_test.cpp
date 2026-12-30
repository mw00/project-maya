// tests/ds4_os_test.cpp - unit tests for Windows multi-processor-group CPU pinning and NUMA core discovery
// (issue #2201; src/ds4/ds4_os.hpp). Runs on both Linux and Windows hosts.
#include "../src/ds4/ds4_os.hpp"

#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_cpu_affinity_mapping() {
    uint16_t grp = 99;
    uint64_t mask = 0;
    check(maya::ds4::os::detail::win_cpu_affinity(0, grp, mask) && grp == 0 && mask == (uint64_t{1} << 0),
          "cpu 0 -> group 0 bit 0");
    check(maya::ds4::os::detail::win_cpu_affinity(63, grp, mask) && grp == 0 && mask == (uint64_t{1} << 63),
          "cpu 63 -> group 0 bit 63");
    check(maya::ds4::os::detail::win_cpu_affinity(64, grp, mask) && grp == 1 && mask == (uint64_t{1} << 0),
          "cpu 64 -> group 1 bit 0");
    check(maya::ds4::os::detail::win_cpu_affinity(127, grp, mask) && grp == 1 && mask == (uint64_t{1} << 63),
          "cpu 127 -> group 1 bit 63");
    check(maya::ds4::os::detail::win_cpu_affinity(130, grp, mask) && grp == 2 && mask == (uint64_t{1} << 2),
          "cpu 130 -> group 2 bit 2");
    check(!maya::ds4::os::detail::win_cpu_affinity(-1, grp, mask), "negative cpu rejected");
    check(!maya::ds4::os::detail::win_cpu_affinity(64 * 64, grp, mask), "out-of-range cpu rejected");
}

void test_dual_socket_128_cpu_group1_inheritance() {
    using namespace maya::ds4::os::detail;
    // Dual-socket EPYC (2 sockets x 32 cores x 2 SMT = 128 logical CPUs across groups 0 and 1).
    // Deliberately pass NUMA node 1 before node 0 to verify NodeNumber sorting.
    std::vector<WinNumaRecord> numa = {
        {1, {{1, ~uint64_t{0}}}},
        {0, {{0, ~uint64_t{0}}}},
    };
    std::vector<WinCoreRecord> cores;
    for (uint16_t g = 0; g < 2; ++g) {
        for (int c = 0; c < 32; ++c) {
            const uint64_t smt = (uint64_t{3} << (2 * c));
            cores.push_back({0, {{g, smt}}});
        }
    }
    // Simulate process launched in Group 1 with unrestricted process mask (proc_mask == sys_mask).
    auto nodes = build_win_numa_nodes(numa, cores, /*single_group=*/true, /*pgrp=*/1, ~uint64_t{0}, ~uint64_t{0});
    check(nodes.size() == 2, "dual-socket 128-CPU discovers both NUMA nodes");
    check(nodes.size() == 2 && nodes[0].size() == 32 && nodes[1].size() == 32,
          "each NUMA node has 32 physical cores");
    if (nodes.size() == 2 && nodes[0].size() == 32 && nodes[1].size() == 32) {
        check(nodes[0][0].cpus.size() == 2 && nodes[0][0].cpus[0] == 0 && nodes[0][0].cpus[1] == 1,
              "node 0 first core is group 0 cpus 0,1");
        check(nodes[0][31].cpus[0] == 62 && nodes[0][31].cpus[1] == 63,
              "node 0 last core is group 0 cpus 62,63");
        check(nodes[1][0].cpus.size() == 2 && nodes[1][0].cpus[0] == 64 && nodes[1][0].cpus[1] == 65,
              "node 1 first core is group 1 cpus 64,65");
        check(nodes[1][31].cpus[0] == 126 && nodes[1][31].cpus[1] == 127,
              "node 1 last core is group 1 cpus 126,127");
    }
}

void test_single_numa_node_over_64_cpus() {
    using namespace maya::ds4::os::detail;
    // RelationNumaNodeEx: single NUMA node 0 spanning 2 processor groups (96 logical CPUs = 48 cores).
    std::vector<WinNumaRecord> numa = {
        {0, {{0, ~uint64_t{0}}, {1, (uint64_t{1} << 32) - 1}}},
    };
    std::vector<WinCoreRecord> cores;
    for (int c = 0; c < 32; ++c) cores.push_back({1, {{0, uint64_t{3} << (2 * c)}}});
    for (int c = 0; c < 16; ++c) cores.push_back({1, {{1, uint64_t{3} << (2 * c)}}});
    auto nodes = build_win_numa_nodes(numa, cores, /*single_group=*/false, /*pgrp=*/0, 0, 0);
    check(nodes.size() == 1 && nodes[0].size() == 48,
          "single NUMA node spanning >64 logical CPUs includes all 48 cores");
    if (nodes.size() == 1 && nodes[0].size() == 48) {
        check(nodes[0].front().cpus[0] == 0 && nodes[0].back().cpus[0] == 94,
              "multi-group NUMA node cpu IDs span 0..95");
    }
}

void test_explicit_single_group_affinity_restriction() {
    using namespace maya::ds4::os::detail;
    // User launched with start /affinity 0x0F (confined to 4 logical CPUs / 2 cores in Group 0).
    std::vector<WinNumaRecord> numa = {
        {0, {{0, ~uint64_t{0}}}},
        {1, {{1, ~uint64_t{0}}}},
    };
    std::vector<WinCoreRecord> cores;
    for (uint16_t g = 0; g < 2; ++g)
        for (int c = 0; c < 8; ++c) cores.push_back({0, {{g, uint64_t{3} << (2 * c)}}});
    auto nodes = build_win_numa_nodes(numa, cores, /*single_group=*/true, /*pgrp=*/0, 0x0Fu, ~uint64_t{0});
    check(nodes.size() == 1 && nodes[0].size() == 2,
          "explicit single-group affinity mask restricts discovery to allowed cores in that group");
    if (nodes.size() == 1 && nodes[0].size() == 2) {
        check(nodes[0][0].cpus[0] == 0 && nodes[0][1].cpus[0] == 2,
              "restricted affinity keeps only masked cores 0 and 1");
    }
}

void test_live_host_api() {
    check(maya::ds4::os::logical_cpu_count() >= 1u, "logical_cpu_count >= 1");
#if defined(_WIN32)
    const auto nodes = maya::ds4::os::node_core_threads();
    check(!nodes.empty() && !nodes[0].empty() && !nodes[0][0].cpus.empty(),
          "Windows live node_core_threads returns at least one core");
    if (!nodes.empty() && !nodes[0].empty() && !nodes[0][0].cpus.empty()) {
        const int target_cpu = nodes[0][0].cpus[0];
        bool worker_ok = false;
        std::thread th([&] {
            maya::ds4::os::pin_self(target_cpu);
            GROUP_AFFINITY ga{};
            if (GetThreadGroupAffinity(GetCurrentThread(), &ga)) {
                uint16_t want_g = 0;
                uint64_t want_m = 0;
                worker_ok = maya::ds4::os::detail::win_cpu_affinity(target_cpu, want_g, want_m) &&
                            ga.Group == (WORD) want_g && (uint64_t) ga.Mask == want_m;
            }
        });
        th.join();
        check(worker_ok, "Windows live pin_self sets exact GROUP_AFFINITY");
    }
#endif
}

void test_win_group_mask_for_cpus() {
    using namespace maya::ds4::os::detail;
    uint16_t grp = 99;
    uint64_t mask = 0;
    check(win_group_mask_for_cpus({64, 66, 70}, grp, mask) && grp == 1 &&
              mask == ((uint64_t{1} << 0) | (uint64_t{1} << 2) | (uint64_t{1} << 6)),
          "group 1 cpus map cleanly into single GROUP_AFFINITY mask");
    check(win_group_mask_for_cpus({-1, 65, 2, 67}, grp, mask) && grp == 1 &&
              mask == ((uint64_t{1} << 1) | (uint64_t{1} << 3)),
          "mixed-group cpu list keeps target group of first valid cpu");
    check(!win_group_mask_for_cpus({}, grp, mask), "empty cpu list rejected");
    check(!win_group_mask_for_cpus({-5, 64 * 64}, grp, mask), "invalid cpu list rejected");
}

void test_win_l3_domains_multigroup_equal_masks() {
    using namespace maya::ds4::os::detail;
    // Dual-socket >64-CPU host where Group 0 and Group 1 have identical 0xFFFF bitmasks per CCD.
    // Dedup must compare full (group, mask) so Group 1 CCDs are NOT dropped as duplicates of Group 0.
    std::vector<WinL3Record> caches = {
        {32ULL << 20, {{0, 0xFFFFULL}}},
        {32ULL << 20, {{0, 0xFFFFULL}}},   // true duplicate inside Group 0
        {96ULL << 20, {{0, 0xFFFF0000ULL}}},   // 3D V-Cache CCD in Group 0 (must sort first)
        {32ULL << 20, {{1, 0xFFFFULL}}},   // same bitmask 0xFFFF in Group 1!
        {32ULL << 20, {{1, 0xFFFF0000ULL}}},
    };
    std::vector<WinCoreRecord> cores;
    for (uint16_t g = 0; g < 2; ++g) {
        for (int c = 0; c < 16; ++c) cores.push_back({1, {{g, uint64_t{3} << (2 * c)}}});
    }
    auto doms = build_win_l3_domains(caches, cores, /*single_group=*/true, /*pgrp=*/1, ~uint64_t{0}, ~uint64_t{0});
    check(doms.size() == 4, "dual-socket equal-mask L3 domains keep all 4 CCDs across Groups 0 and 1");
    if (doms.size() == 4) {
        check(doms[0].cache_bytes == (96ULL << 20) && doms[0].cores.size() == 8 && doms[0].cores[0].cpus[0] == 16,
              "96 MB V-Cache CCD sorts first");
        check(doms[1].cores.size() == 8 && doms[1].cores[0].cpus[0] == 0, "Group 0 CCD0 follows");
        check(doms[2].cores.size() == 8 && doms[2].cores[0].cpus[0] == 64, "Group 1 CCD0 preserved at cpu 64");
        check(doms[3].cores.size() == 8 && doms[3].cores[0].cpus[0] == 80, "Group 1 CCD1 preserved at cpu 80");
    }
    // Explicit single-group affinity restriction (start /affinity 0x0F in Group 0): only 2 cores in Group 0 remain.
    auto rdoms = build_win_l3_domains(caches, cores, /*single_group=*/true, /*pgrp=*/0, 0x0FULL, ~uint64_t{0});
    check(rdoms.size() == 1 && rdoms[0].cores.size() == 2 && rdoms[0].cores[0].cpus[0] == 0 &&
              rdoms[0].cores[1].cpus[0] == 2,
          "explicit single-group affinity restricts L3 domains to allowed Group 0 cores");
}

}  // namespace

int main() {
    test_cpu_affinity_mapping();
    test_win_group_mask_for_cpus();
    test_dual_socket_128_cpu_group1_inheritance();
    test_win_l3_domains_multigroup_equal_masks();
    test_single_numa_node_over_64_cpus();
    test_explicit_single_group_affinity_restriction();
    test_live_host_api();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_os_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("ds4_os_test: PASS\n");
    return 0;
}
