// tests/ds4_reader_cpus_test.cpp - unit tests for maya::ds4::reader_core_order.
#include "ds4/ds4_reader_cpus.hpp"

#include <cstdio>
#include <numeric>
#include <set>
#include <vector>

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            return 1;                                                                                 \
        }                                                                                             \
    } while (0)

int main() {
    using maya::ds4::reader_core_order;

    // Empty input stays empty for any offset.
    CHECK(reader_core_order({}, 0).empty());
    CHECK(reader_core_order({}, 7).empty());

    // Single-core node.
    {
        auto v = reader_core_order({42}, 0);
        CHECK(v.size() == 1 && v[0] == 42);
        auto v2 = reader_core_order({42}, 5);
        CHECK(v2.size() == 1 && v2[0] == 42);
    }

    // Two GPUs sharing a 40-core NUMA node with 7 reader workers each:
    // GPU 0 takes cores 39..33, GPU 1 takes cores 32..26, zero overlap with each other
    // and zero overlap with cores 0..25 (service + decode workers).
    {
        std::vector<int> node0(40);
        std::iota(node0.begin(), node0.end(), 0);
        auto g0 = reader_core_order(node0, 0);
        auto g1 = reader_core_order(node0, 7);
        CHECK(g0.size() == 40 && g1.size() == 40);
        for (int i = 0; i < 7; ++i) {
            CHECK(g0[(size_t) i] == 39 - i);
            CHECK(g1[(size_t) i] == 32 - i);
        }
        std::set<int> used;
        for (int i = 0; i < 7; ++i) {
            CHECK(used.insert(g0[(size_t) i]).second);
            CHECK(used.insert(g1[(size_t) i]).second);
        }
        CHECK(used.size() == 14);
        CHECK(*used.begin() == 26);
        CHECK(*used.rbegin() == 39);
    }

    // Offset wraparound preserves a full bijection of node cores.
    {
        std::vector<int> small = {10, 11, 12, 13};
        auto w = reader_core_order(small, 6);
        const std::vector<int> expected = {11, 10, 13, 12};
        CHECK(w == expected);
    }

    std::printf("ds4_reader_cpus_test: PASS\n");
    return 0;
}
