#include "../src/ds4/ds4_index_tc_policy.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

int main() {
    using namespace maya::ds4;

    // 1. parse_index_tc_min_n edge cases
    CHECK(parse_index_tc_min_n(nullptr) == 0);
    CHECK(parse_index_tc_min_n("") == 0);
    CHECK(parse_index_tc_min_n("0") == 0);
    CHECK(parse_index_tc_min_n("-1") == 0);
    CHECK(parse_index_tc_min_n("-4096") == 0);
    CHECK(parse_index_tc_min_n("abc") == 0);
    CHECK(parse_index_tc_min_n("   ") == 0);
    CHECK(parse_index_tc_min_n("1") == 1);
    CHECK(parse_index_tc_min_n("4096") == 4096);
    CHECK(parse_index_tc_min_n("16384") == 16384);
    CHECK(parse_index_tc_min_n("1048576") == 1048576);
    CHECK(parse_index_tc_min_n("9999999999999") == INT_MAX);

    // 2. resolve_index_tc_min_n precedence (MAYA_ overrides bare DS4_)
    CHECK(resolve_index_tc_min_n(nullptr, nullptr) == 0);
    CHECK(resolve_index_tc_min_n("", "") == 0);
    CHECK(resolve_index_tc_min_n(nullptr, "4096") == 4096);
    CHECK(resolve_index_tc_min_n("", "4096") == 4096);
    CHECK(resolve_index_tc_min_n("8192", "4096") == 8192);
    CHECK(resolve_index_tc_min_n("0", "4096") == 0);

    // 3. Default min_n == 0 preserves existing behavior identically
    const int n_vals[] = {0, 1, 64, 512, 1024, 4095, 4096, 4097, 16384, 137216, 524288, 1048576};
    for (int n : n_vals) {
        CHECK(!index_tc_admits(false, n, 0));
        CHECK(index_tc_admits(true, n, 0));
        CHECK(index_tc_allows_batched_rows(false, n, 0));
        CHECK(!index_tc_allows_batched_rows(true, n, 0));
    }

    // 4. Active min_n gate: single-run TC admission & multi-run index_score_rows exact complement invariant
    const int gates[] = {1, 512, 4096, 8192, 16384, 65536};
    int checked = 0;
    for (int g : gates) {
        // Probe n_max == 0: with min_n > 0, batched rows are allowed for short multi-conversation runs
        CHECK(index_tc_allows_batched_rows(false, 0, g));
        CHECK(index_tc_allows_batched_rows(true, 0, g));

        const int probes[] = {1, g - 1, g, g + 1, 16384, 179793, 361823, 727613, 1048576};
        for (int n : probes) {
            if (n <= 0) continue;
            // TC off: never admits TC, always allows batched rows
            CHECK(!index_tc_admits(false, n, g));
            CHECK(index_tc_allows_batched_rows(false, n, g));

            // TC on: admits TC iff n >= g; batched rows allowed iff n < g (exact complement)
            const bool admit = index_tc_admits(true, n, g);
            const bool batch = index_tc_allows_batched_rows(true, n, g);
            CHECK(admit == (n >= g));
            CHECK(batch == (n < g));
            CHECK(admit != batch);
            ++checked;
        }
    }

    std::printf("ds4_index_tc_policy_test: OK (%d matrix checks)\n", checked);
    return 0;
}
