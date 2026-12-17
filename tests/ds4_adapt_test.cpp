// Exercise the same memory limits and measured split as the engine, also in Release builds.
#include "../src/ds4/ds4_adapt.hpp"
#include "../src/ds4/ds4_prompt_mem.hpp"

#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace maya::ds4::adapt;
    constexpr size_t gib = size_t(1) << 30;
    // Synthetic 128 GiB APU. Use the production memory cap for both firmware layouts.
    const size_t shared = maya::ds4::uma_cap_free_dedicated(120 * gib, 116 * gib, 13 * gib, true, gib, gib);
    const size_t bios = maya::ds4::uma_cap_free_dedicated(120 * gib, 20 * gib, 8 * gib, true, 96 * gib, 2 * gib);
    CHECK(shared == 103 * gib && bios == 106 * gib);
    CHECK(host_charge(pool_bytes(shared, gib, gib), gib, gib) == pool_bytes(shared, gib, gib));
    CHECK(host_charge(pool_bytes(bios, gib, gib), 96 * gib, 2 * gib) < 12 * gib);
    CHECK(host_charge(80 * gib, 96 * gib, 2 * gib) == 0);
    CHECK(host_charge(80 * gib, 0, 0) == 80 * gib);
    CHECK(pool_bytes(0, 1, 0) == 0);
    CHECK(pool_bytes(gib, gib, 0) == 0);
    CHECK(pool_bytes(4 * gib, gib, 5 * gib) == 0);
    CHECK(pool_bytes(16 * gib, 2 * gib, gib) == 14 * gib);
    CHECK(pool_bytes(16 * gib, gib, 3 * gib) == 13 * gib);
    for (const size_t gb : {96u, 112u, 178u}) {
        const size_t pool = pool_bytes(gb * gib, gib, 2 * gib);
        CHECK(pool > 0 && pool <= gb * gib - 2 * gib && pool % 256 == 0);
    }
    CHECK(parse_rates("5.6,7", 2) == std::vector<double>({5.6, 7}));
    for (const char* bad : {"", "1", "1,", "1,0", "1,nan", "inf,2", "-1,2", "1,2,3"})
        CHECK(parse_rates(bad, 2).empty());
    const std::vector<double> layers(12, 1);
    CHECK(split({}, {}, layers).empty());
    CHECK(split({5}, {13}, layers) == std::vector<int>({12}));
    CHECK(split({5}, {12}, layers).empty());
    CHECK(split({2, 1}, {12, 12}, layers) == std::vector<int>({8, 4}));
    CHECK(split({2, 1}, {5, 12}, layers) == std::vector<int>({4, 8}));
    CHECK(split({2, 1}, {5, 8}, layers).empty());
    CHECK(split({2, 1}, {5, 0}, layers).empty());
    CHECK(split({2, 1}, {5, 3}, {3, 3}).empty());
    CHECK(split({1, 1, 1}, {8, 8, 8}, {1, 1}).empty());
    CHECK(split({1, 2, 3}, {8, 8, 8}, layers) == std::vector<int>({2, 4, 6}));
    return 0;
}
