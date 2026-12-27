// CPU-only unit tests for MAYA_DS4_DRAFT_MULTI_FIT4 clamping and mk_ints sizing
// (src/ds4/ds4_draft_multi_fit_policy.hpp).
#include "ds4_draft_multi_fit_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                                       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

using namespace maya::ds4;

void test_env_parsing() {
    CHECK(!parse_draft_multi_fit4_env(nullptr, nullptr));
    CHECK(!parse_draft_multi_fit4_env("", nullptr));
    CHECK(!parse_draft_multi_fit4_env("0", "1"));
    CHECK(!parse_draft_multi_fit4_env("2", nullptr));
    CHECK(!parse_draft_multi_fit4_env("10", nullptr));
    CHECK(!parse_draft_multi_fit4_env("true", nullptr));
    CHECK(parse_draft_multi_fit4_env("1", nullptr));
    CHECK(parse_draft_multi_fit4_env("1", "0"));
    CHECK(parse_draft_multi_fit4_env(nullptr, "1"));
    CHECK(!parse_draft_multi_fit4_env(nullptr, "0"));
}

void test_mk_ints_sizing() {
    CHECK(mk_ints_cap(0) == 0);
    CHECK(mk_ints_cap(-1) == 0);
    CHECK(mk_ints_cap(16) == 32);
    CHECK(mk_ints_cap(std::numeric_limits<int>::max()) == 0);
    CHECK(mk_ints_cap(std::numeric_limits<int>::max() / 2) == (std::numeric_limits<int>::max() / 2) * 2);

    // Default (fit_on == false): exact stock allocation kWin + 2 (0 extra bytes).
    CHECK(mk_ints_alloc_count(16, false) == 18u);
    CHECK(mk_ints_alloc_count(16, true) == 32u);
    CHECK(mk_ints_alloc_count(0, false) == 0u);
    CHECK(mk_ints_alloc_count(0, true) == 0u);
    CHECK(mk_ints_alloc_count(-4, true) == 0u);
    CHECK(mk_ints_alloc_count(std::numeric_limits<int>::max(), false) == 0u);
    CHECK(mk_ints_alloc_count(std::numeric_limits<int>::max(), true) == 0u);
}

void test_stock_exact_parity() {
    // Exhaustively verify fit_on == false matches stock (n*T <= k_win && n*(T+1) <= k_win+2).
    for (int k_win = 1; k_win <= 32; ++k_win) {
        for (int n = 0; n <= 16; ++n) {
            for (int d_block = 0; d_block <= 16; ++d_block) {
                const bool stock_ok =
                    n >= 2 && d_block >= 1 && k_win >= 2 && n * d_block <= k_win && n * (d_block + 1) <= k_win + 2;
                const int expected = stock_ok ? d_block : 0;
                CHECK(draft_multi_block(n, d_block, k_win, false) == expected);
            }
        }
    }
}

void test_fit4_clamping_and_invariants() {
    // DeepSeek-V4.1-Flash DSpark (d_block = 5, kWin = 16):
    CHECK(draft_multi_block(1, 5, 16, true) == 0);
    CHECK(draft_multi_block(2, 5, 16, true) == 5);   // 2x5=10 <= 16, 2x6=12 <= 32
    CHECK(draft_multi_block(3, 5, 16, true) == 5);   // 3x5=15 <= 16, 3x6=18 <= 32
    CHECK(draft_multi_block(4, 5, 16, true) == 4);   // clamped 4x4=16 <= 16, 4x5=20 <= 32
    CHECK(draft_multi_block(5, 5, 16, true) == 3);   // clamped 5x3=15 <= 16, 5x4=20 <= 32
    CHECK(draft_multi_block(6, 5, 16, true) == 2);   // clamped 6x2=12 <= 16, 6x3=18 <= 32
    CHECK(draft_multi_block(7, 5, 16, true) == 2);   // clamped 7x2=14 <= 16, 7x3=21 <= 32
    CHECK(draft_multi_block(8, 5, 16, true) == 2);   // clamped 8x2=16 <= 16, 8x3=24 <= 32
    CHECK(draft_multi_block(9, 5, 16, true) == 0);   // floor(16/9)=1 < 2 -> rejected

    // Even when d_block == 4 and n == 4, stock rejects (4*5=20 > 18), while fit_on admits (20 <= 32).
    CHECK(draft_multi_block(4, 4, 16, false) == 0);
    CHECK(draft_multi_block(4, 4, 16, true) == 4);

    // Exhaustive buffer bound invariants across all (k_win, n, d_block) with fit_on == true.
    for (int k_win = 1; k_win <= 32; ++k_win) {
        const int cap_ints = mk_ints_cap(k_win);
        for (int n = -1; n <= 20; ++n) {
            for (int d_block = -1; d_block <= 20; ++d_block) {
                const int t = draft_multi_block(n, d_block, k_win, true);
                if (t > 0) {
                    CHECK(n >= 2);
                    CHECK(d_block >= 1);
                    CHECK(t <= d_block);
                    CHECK(n * t <= k_win);
                    CHECK(n * (t + 1) <= cap_ints);
                    if (t < d_block) CHECK(t >= 2);
                }
            }
        }
    }

    // Overflow safety at INT_MAX boundaries.
    const int imax = std::numeric_limits<int>::max();
    CHECK(draft_multi_block(4, 5, imax, false) == 0);
    CHECK(draft_multi_block(4, 5, imax, true) == 0);
    CHECK(draft_multi_block(imax, 5, 16, true) == 0);
    CHECK(draft_multi_block(4, imax, 16, true) == 4);
    CHECK(draft_multi_block(4, imax, 16, false) == 0);
}

}  // namespace

int main() {
    test_env_parsing();
    test_mk_ints_sizing();
    test_stock_exact_parity();
    test_fit4_clamping_and_invariants();
    std::printf("ds4_draft_multi_fit_policy_test: all checks passed\n");
    return 0;
}
