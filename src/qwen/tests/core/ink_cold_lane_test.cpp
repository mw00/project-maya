// ink_cold_lane.hpp: the probe's median / best round / spread and the lane rule (no GPU).
#include "maya/qwen/core/ink_cold_lane.hpp"

#include <cstdio>

using namespace maya::qwen::core;

static int failed = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "ink_cold_lane_test: FAILED line %d: %s\n", __LINE__, #c); ++failed; } } while (0)

int main() {
    // the median
    CHECK(ink_probe_median({}) == 0.0);
    CHECK(ink_probe_median({8.6}) == 8.6);
    CHECK(ink_probe_median({9.5, 9.0, 12.4}) == 9.5);          // an outlier does not move it
    CHECK(ink_probe_median({3.0, 1.0}) == 2.0);
    CHECK(ink_probe_median({5.0, 1.0, 3.0, 2.0}) == 2.5);

    // the best round and the spread
    CHECK(ink_probe_best({}) == 0.0);
    CHECK(ink_probe_best({145.4, 68.9, 70.1}) == 68.9);
    CHECK(ink_probe_spread({8.6}) == 1.0);
    CHECK(ink_probe_spread({}) == 1.0);
    CHECK(ink_probe_spread({68.9, 70.1, 69.5}) < 1.25);        // a quiet start: no extra rounds
    CHECK(ink_probe_spread({68.9, 145.4, 70.1}) > 1.25);       // one throttled round: three more

    // the quiet RTX 5070 of the published packages: CPU lane 9.0 to 9.5 ms, copy-in 8.6 to 8.8 ms: the exact lane (the 0.2.24 rule kept the CPU lane and lost 11 to 64 %)
    CHECK(ink_cold_lane_exact(9.1, 8.6, false));
    CHECK(ink_cold_lane_exact(9.0, 8.7, false));
    CHECK(ink_cold_lane_exact(9.5, 8.8, false));
    CHECK(!ink_cold_lane_exact(9.1, 8.6, true));
    // the RTX 3070 8 GB (SQ-20, 17.5 tok/s on the CPU lane against 14.3 on the copy-in lane): CPU lane 68.6 to 70.4 ms, copy-in 78.3 to 79.6 ms: the CPU lane, with room on both rules
    CHECK(!ink_cold_lane_exact(70.4, 79.6, false));
    CHECK(!ink_cold_lane_exact(69.5, 78.3, false));
    CHECK(!ink_cold_lane_exact(68.9, 79.4, false));
    CHECK(!ink_cold_lane_exact(68.6, 78.7, false));
    // a CPU reading of 71.5 ms (ratio 0.905) was over the 0.2.25 line of 0.9 and went to the copy-in lane; now it stays on the CPU lane
    CHECK(!ink_cold_lane_exact(71.5, 79.0, false));
    // the slow reading of a throttled start (145 ms): the exact lane under both rules
    CHECK(ink_cold_lane_exact(145.4, 78.9, false));
    CHECK(ink_cold_lane_exact(145.4, 78.9, true));
    // a busy PC: CPU lane 12.1 ms, copy-in 8.6: the exact lane under both rules
    CHECK(ink_cold_lane_exact(12.1, 8.6, false));
    CHECK(ink_cold_lane_exact(12.1, 8.6, true));
    // the CPU lane clearly faster (RTX A4000, SQ-15 made hybrid: 31.9 against 42.7 ms; 7.0 against 8.6): the CPU lane under both rules
    CHECK(!ink_cold_lane_exact(31.9, 42.7, false));
    CHECK(!ink_cold_lane_exact(7.0, 8.6, false));
    CHECK(!ink_cold_lane_exact(7.0, 8.6, true));
    // a tie goes to the exact lane (the old rule kept the CPU lane)
    CHECK(ink_cold_lane_exact(8.6, 8.6, false));
    CHECK(!ink_cold_lane_exact(8.6, 8.6, true));
    // the CPU lane 3 % faster: not clearly, so the exact lane (the hysteresis is on the CPU side)
    CHECK(ink_cold_lane_exact(0.97 * 8.6, 8.6, false));
    // exactly the margin is not "clearly": the boundary stays with the exact lane
    CHECK(ink_cold_lane_exact(kCpuClearlyFaster * 8.6, 8.6, false));
    CHECK(!ink_cold_lane_exact(0.94 * 8.6, 8.6, false));

    if (failed) { std::fprintf(stderr, "ink_cold_lane_test: %d failure(s)\n", failed); return 1; }
    std::printf("ink_cold_lane_test: ok\n");
    return 0;
}
