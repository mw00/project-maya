// tests/ds4_lane_wave_test.cpp - CPU-only checks for MAYA_DS4_LANE_WAVE small-ne row-block wave balancing.
#include "../src/ds4/ds4_lane_wave.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using maya::ds4::kLaneWaveDefaultRows;
using maya::ds4::kLaneWaveMaxNe;
using maya::ds4::lane_row_block;
using maya::ds4::lane_wave_enabled;
using maya::ds4::lane_wave_rows;

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
            return 1;                                                    \
        }                                                                \
    } while (0)

static long long wave_cost(int rows, int ne, int threads, int r) {
    const long long blocks = ((long long) rows + r - 1) / r;
    const long long jobs = (long long) ne * blocks;
    const long long waves = (jobs + threads - 1) / threads;
    return waves * (long long) r;
}

// Verify row-partitioning under a chosen row-block size covers every row on every NUMA node exactly once,
// producing bit-identical outputs (memcmp == 0) against the stock 64-row partition.
static int check_partition_equivalence(int total_rows, int nh, int rb) {
    const int per_node = total_rows / nh;
    const int gb_ref = (per_node + 64 - 1) / 64;
    const int gb_new = (per_node + rb - 1) / rb;
    std::vector<float> y_ref((size_t) total_rows, -1.0f);
    std::vector<float> y_new((size_t) total_rows, -2.0f);
    std::vector<int> visits((size_t) total_rows, 0);

    for (int x = 0; x < nh; ++x) {
        for (int b = 0; b < gb_ref; ++b) {
            const int r0 = x * per_node + b * 64;
            const int r1 = std::min(x * per_node + per_node, r0 + 64);
            for (int r = r0; r < r1; ++r) y_ref[(size_t) r] = (float) (r * 3 + 7) * 0.125f;
        }
        for (int b = 0; b < gb_new; ++b) {
            const int r0 = x * per_node + b * rb;
            const int r1 = std::min(x * per_node + per_node, r0 + rb);
            CHECK(r0 >= x * per_node && r1 <= (x + 1) * per_node && r1 > r0);
            for (int r = r0; r < r1; ++r) {
                visits[(size_t) r] += 1;
                y_new[(size_t) r] = (float) (r * 3 + 7) * 0.125f;
            }
        }
    }
    for (int r = 0; r < total_rows; ++r) CHECK(visits[(size_t) r] == 1);
    CHECK(std::memcmp(y_ref.data(), y_new.data(), (size_t) total_rows * sizeof(float)) == 0);
    return 0;
}

int main() {
    // 1. Environment switch parsing (strictly opt-in on "1").
    CHECK(!lane_wave_enabled(nullptr));
    CHECK(!lane_wave_enabled(""));
    CHECK(!lane_wave_enabled("0"));
    CHECK(!lane_wave_enabled("false"));
    CHECK(!lane_wave_enabled("off"));
    CHECK(!lane_wave_enabled("2"));
    CHECK(lane_wave_enabled("1"));

    // 2. Default-off invariance: always returns stock 64 when jobs == 0 and wave_on == false.
    for (int rows : {128, 1152, 2304, 2560, 5120}) {
        for (int ne : {1, 2, 3, 6, 16}) {
            for (int t : {1, 4, 8, 16, 32, 64}) {
                CHECK(lane_row_block(rows, ne, t, 0, 8, false, 4, 96) == kLaneWaveDefaultRows);
                CHECK(lane_row_block(rows, ne, t, 0, 0, false, 32, 64) == kLaneWaveDefaultRows);
            }
        }
    }

    // 3. Explicit MAYA_DS4_LANE_JOBS > 0 takes precedence and matches stock lane_rows().
    CHECK(lane_row_block(1152, 1, 32, 2, 8, true, 4, 96) == 16);
    CHECK(lane_row_block(2560, 1, 32, 2, 8, true, 8, 96) == 40);
    CHECK(lane_row_block(1152, 8, 32, 2, 8, true, 4, 96) == 64);
    CHECK(lane_row_block(1152, 1, 32, 2, 32, true, 32, 64) == 32);
    // Pure MXFP4 path passes jobs_unit == 0 so explicit MAYA_DS4_LANE_JOBS still keeps stock 64 there.
    CHECK(lane_row_block(1152, 2, 32, 2, 0, true, 32, 64) == 64);
    CHECK(lane_row_block(2560, 2, 32, 2, 0, true, 8, 96) == 64);

    // 4. DeepSeek-V4.1-Flash exact shapes on 2-NUMA 32 threads/node (FFh=1152, Eh=2560).
    // IQ gate/up (unit=4, max_r=96): ne=1 -> 36 (32 exact jobs = 1 wave); ne=2 -> 72 (32 exact jobs = 1 wave); ne>=3 -> 64.
    CHECK(lane_row_block(1152, 1, 32, 0, 8, true, 4, 96) == 36);
    CHECK(lane_row_block(1152, 2, 32, 0, 8, true, 4, 96) == 72);
    CHECK(lane_row_block(1152, 3, 32, 0, 8, true, 4, 96) == 64);
    // IQ / MXFP4 down (unit=8, max_r=96): ne=1,2 -> 80 (32 exact jobs/entry); ne>=3 -> 64.
    CHECK(lane_row_block(2560, 1, 32, 0, 8, true, 8, 96) == 80);
    CHECK(lane_row_block(2560, 2, 32, 0, 8, true, 8, 96) == 80);
    CHECK(lane_row_block(2560, 3, 32, 0, 8, true, 8, 96) == 64);
    // MXFP4 gate/up (unit=32, max_r=64 for band_q & yg[64] stack bound):
    // ne=1 on 32T ties cost=64 (32 vs 64) -> keeps 64 (18 jobs); ne=2 picks 32 (cost 96 < 128); ne=1 on 64T picks 32 (cost 32 < 64).
    CHECK(lane_row_block(1152, 1, 32, 0, 0, true, 32, 64) == 64);
    CHECK(lane_row_block(1152, 2, 32, 0, 0, true, 32, 64) == 32);
    CHECK(lane_row_block(1152, 1, 64, 0, 0, true, 32, 64) == 32);
    CHECK(lane_row_block(1152, 3, 64, 0, 0, true, 32, 64) == 64);
    // Smaller core counts (8T / 16T) also eliminate partial-wave tails on FFh=1152 (72 vs 64).
    CHECK(lane_row_block(1152, 1, 8, 0, 8, true, 4, 96) == 72);
    CHECK(lane_row_block(1152, 1, 16, 0, 8, true, 4, 96) == 72);

    // 5. Degenerate / boundary inputs stay safe.
    CHECK(lane_wave_rows(1152, 0, 32, 4, 96) == 64);
    CHECK(lane_wave_rows(1152, kLaneWaveMaxNe + 1, 32, 4, 96) == 64);
    CHECK(lane_wave_rows(1152, 1, 1, 4, 96) == 64);
    CHECK(lane_wave_rows(0, 1, 32, 4, 96) == 64);
    CHECK(lane_wave_rows(1152, 1, 32, 0, 96) == 64);
    CHECK(lane_wave_rows(1152, 1, 32, 32, 16) == 16);

    // 6. Exhaustive optimality, alignment, and stack-bound invariants across geometries and core counts.
    const int row_set[] = {64, 256, 576, 1152, 2304, 2560, 5120};
    const int thr_set[] = {2, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64};
    struct Spec {
        int unit;
        int max_r;
    };
    const Spec specs[] = {{4, 96}, {8, 96}, {32, 64}};

    for (int rows : row_set) {
        for (int ne = 1; ne <= kLaneWaveMaxNe; ++ne) {
            for (int t : thr_set) {
                for (Spec sp : specs) {
                    const int chosen = lane_wave_rows(rows, ne, t, sp.unit, sp.max_r);
                    CHECK(chosen >= sp.unit && chosen <= sp.max_r);
                    CHECK(chosen % sp.unit == 0);
                    const long long best_c = wave_cost(rows, ne, t, chosen);
                    // Must match or beat stock 64 (when 64 is an admissible candidate) and every valid candidate.
                    for (int cand = sp.unit; cand <= sp.max_r; cand += sp.unit) {
                        const long long c = wave_cost(rows, ne, t, cand);
                        CHECK(best_c <= c);
                        if (c == best_c) CHECK(chosen >= cand);
                    }
                    // MXFP4 gate/up band_q and stack buffer invariant: RB <= 64 and divisible by 32.
                    if (sp.unit == 32 && sp.max_r == 64) {
                        CHECK(chosen == 32 || chosen == 64);
                        if (rows % 32 == 0) {
                            const int gb = (rows + chosen - 1) / chosen;
                            for (int b = 0; b < gb; ++b) {
                                const int r0 = b * chosen;
                                const int r1 = std::min(rows, r0 + chosen);
                                CHECK(r0 % 32 == 0 && r1 % 32 == 0 && (r1 - r0) <= 64);
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. Full row-partition coverage & bit-exactness across NH in {1, 2, 4}.
    for (int nh : {1, 2, 4}) {
        for (int t : {8, 16, 32, 48}) {
            for (int ne : {1, 2}) {
                const int rb_iq = lane_row_block(2304 / nh, ne, t, 0, 8, true, 4, 96);
                const int rd_iq = lane_row_block(5120 / nh, ne, t, 0, 8, true, 8, 96);
                const int rb_mx = lane_row_block(2304 / nh, ne, t, 0, 0, true, 32, 64);
                CHECK(check_partition_equivalence(2304, nh, rb_iq) == 0);
                CHECK(check_partition_equivalence(5120, nh, rd_iq) == 0);
                CHECK(check_partition_equivalence(2304, nh, rb_mx) == 0);
            }
        }
    }

    std::printf("ds4_lane_wave_test: all checks passed\n");
    return 0;
}
