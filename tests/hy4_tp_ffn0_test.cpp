// tests/hy4_tp_ffn0_test.cpp - standalone unit tests for hy4::parse_tp_ffn0_fast and FFN0 overlap invariants (no GPU).
#include "../src/hy4/hy4_tp_ffn0.hpp"

#include <cstdio>
#include <cstdlib>

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            return 1;                                                             \
        }                                                                         \
    } while (0)

int main() {
    // 1. Env parsing and clamping.
    CHECK(hy4::parse_tp_ffn0_fast(nullptr) == 0);
    CHECK(hy4::parse_tp_ffn0_fast("") == 0);
    CHECK(hy4::parse_tp_ffn0_fast("0") == 0);
    CHECK(hy4::parse_tp_ffn0_fast("-3") == 0);
    CHECK(hy4::parse_tp_ffn0_fast("off") == 0);
    CHECK(hy4::parse_tp_ffn0_fast("1") == 1);
    CHECK(hy4::parse_tp_ffn0_fast("2") == 2);
    CHECK(hy4::parse_tp_ffn0_fast("5") == 2);

    // 2. Mode 0 preserves baseline behavior identically across all boolean combinations.
    for (int mask = 0; mask < (1 << 9); ++mask) {
        const bool ffn_fork_on = (mask >> 0) & 1;
        const bool q8f_t = (mask >> 1) & 1;
        const bool tp_member = (mask >> 2) & 1;
        const bool dense = (mask >> 3) & 1;
        const bool model_sum = (mask >> 4) & 1;
        const bool partial = (mask >> 5) & 1;
        const bool has_side = (mask >> 6) & 1;
        const bool t_decode = (mask >> 7) & 1;
        const bool lane_empty = (mask >> 8) & 1;

        const bool base_forked = ffn_fork_on && q8f_t && tp_member && !dense && model_sum && has_side && !partial;
        const bool pfork0 = hy4::tp_ffn0_partial_fork(0, ffn_fork_on, q8f_t, tp_member, dense, model_sum, partial,
                                                      has_side, true, true, true);
        CHECK(!pfork0);
        const bool sh0 = hy4::tp_ffn0_sh_early(0, t_decode, base_forked, pfork0, tp_member, model_sum);
        CHECK(sh0 == (t_decode && !base_forked && !tp_member));
        CHECK(!hy4::tp_ffn0_skip_zero_miss(0, lane_empty));
    }

    // 3. Mode 1 & Mode 2 mutual exclusion: on any TP model_sum MoE layer, shared-expert down executes exactly once
    //    (either forked, pforked, sh_early, or post-rup fallback).
    for (int mode = 0; mode <= 2; ++mode) {
        for (int mask = 0; mask < (1 << 8); ++mask) {
            const bool ffn_fork_on = (mask >> 0) & 1;
            const bool q8f_t = (mask >> 1) & 1;
            const bool partial = (mask >> 2) & 1;
            const bool has_side = (mask >> 3) & 1;
            const bool xf_pre = (mask >> 4) & 1;
            const bool t_decode = (mask >> 5) & 1;
            const bool lane_on = (mask >> 6) & 1;
            const bool ps_use = (mask >> 7) & 1;

            const bool forked = xf_pre && ffn_fork_on && q8f_t && has_side && !partial;
            const bool pforked = !forked && xf_pre &&
                                 hy4::tp_ffn0_partial_fork(mode, ffn_fork_on, q8f_t, true, false, true, partial,
                                                           has_side, true, true, true);
            const bool sh_early =
                (lane_on && !ps_use) && hy4::tp_ffn0_sh_early(mode, t_decode, forked, pforked, true, true);
            const bool post_rup = !forked && !pforked && !sh_early;

            const int runs = (int) forked + (int) pforked + (int) sh_early + (int) post_rup;
            CHECK(runs == 1);
        }
    }

    // 4. Positive activation checks for mode 1 and mode 2.
    CHECK(!hy4::tp_ffn0_partial_fork(1, true, true, true, false, true, true, true, true, true, true));
    CHECK(hy4::tp_ffn0_partial_fork(2, true, true, true, false, true, true, true, true, true, true));
    CHECK(!hy4::tp_ffn0_partial_fork(2, true, true, true, false, true, false, true, true, true, true));
    CHECK(!hy4::tp_ffn0_partial_fork(2, true, true, true, false, true, true, true, false, true, true));
    CHECK(!hy4::tp_ffn0_partial_fork(2, true, true, true, false, true, true, true, true, false, true));
    CHECK(!hy4::tp_ffn0_partial_fork(2, true, true, true, false, true, true, true, true, true, false));

    CHECK(hy4::tp_ffn0_sh_early(1, true, false, false, true, true));
    CHECK(!hy4::tp_ffn0_sh_early(1, true, false, false, true, false));
    CHECK(!hy4::tp_ffn0_sh_early(2, true, false, true, true, true));

    CHECK(hy4::tp_ffn0_skip_zero_miss(1, true));
    CHECK(hy4::tp_ffn0_skip_zero_miss(2, true));
    CHECK(!hy4::tp_ffn0_skip_zero_miss(1, false));
    CHECK(!hy4::tp_ffn0_skip_zero_miss(2, false));

    std::printf("hy4_tp_ffn0_test: PASS\n");
    return 0;
}
