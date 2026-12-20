// Project Maya - nemochonk
//
// Unit tests for draft_policy repeatable mode (--repeatable / MAYA_NC_REPEATABLE=1):
// verifies that draft_policy decisions are 100% deterministic under injected wall-clock
// timing jitter when repeatable mode is enabled, while default mode continues to adapt
// to measured verify_ms / draft_ms timings.
#include "nc_draft.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

bool exact_eq(double a, double b) {
    return a == b && std::isfinite(a) && std::isfinite(b);
}

void test_repeatable_ignores_timing_jitter() {
    nc::draft_policy pa;
    nc::draft_policy pb;
    pa.set_repeatable(true);
    pb.set_repeatable(true);

    check(pa.repeatable(), "pa.repeatable() should be true");
    check(pa.summary().find("repeatable") != std::string::npos, "summary() should indicate repeatable");

    const float step_p_high[8] = {0.95f, 0.90f, 0.85f, 0.78f, 0.70f, 0.62f, 0.55f, 0.48f};
    const float step_p_low[4]  = {0.60f, 0.45f, 0.30f, 0.20f};
    const int64_t contexts[5]  = {128, 4096, 10000, 70000, 512};

    for (int round = 0; round < 60; ++round) {
        const int64_t ctx = contexts[round % 5];
        pa.set_context(ctx);
        pb.set_context(ctx);

        // Compare all cost queries before observing
        for (int t = 1; t <= nc::draft_policy::kMaxT; ++t) {
            check(exact_eq(pa.row_ms(t), pb.row_ms(t)), "row_ms(t) must be bit-identical under repeatable");
        }
        check(exact_eq(pa.draft_step_ms(), pb.draft_step_ms()), "draft_step_ms() must be bit-identical");
        for (int k = 0; k < nc::draft_policy::kMaxT; ++k) {
            check(exact_eq(pa.mtp_draft_ms(k), pb.mtp_draft_ms(k)), "mtp_draft_ms(k) must be bit-identical");
        }
        check(exact_eq(pa.mtp_tps(), pb.mtp_tps()), "mtp_tps() must be bit-identical");

        // Compare all planning decisions
        const int ask_a = pa.plan_mtp_ask(8, 0);
        const int ask_b = pb.plan_mtp_ask(8, 0);
        check(ask_a == ask_b, "plan_mtp_ask() must match under injected timing jitter");

        const float mp_a = pa.plan_mtp_min_p(0.5f);
        const float mp_b = pb.plan_mtp_min_p(0.5f);
        check(mp_a == mp_b, "plan_mtp_min_p() must match under injected timing jitter");

        const float * sp = (round % 3 == 0) ? step_p_low : step_p_high;
        const int n_sp   = (round % 3 == 0) ? 4 : 8;
        const int tr_a   = pa.trim_mtp(sp, n_sp, 0);
        const int tr_b   = pb.trim_mtp(sp, n_sp, 0);
        check(tr_a == tr_b, "trim_mtp() must match under injected timing jitter");

        const int match = (round % 4 == 0) ? 3 : (round % 4 == 1) ? 5 : (round % 4 == 2) ? 8 : 16;
        const int lk_a  = pa.choose_lookup(8, 6, match, true, false);
        const int lk_b  = pb.choose_lookup(8, 6, match, true, false);
        check(lk_a == lk_b, "choose_lookup() must match under injected timing jitter");

        // Feed identical token/acceptance outcomes with wildly different wall-clock timings
        const double jitter_v_a = 12.0 + 0.3 * (double) (round % 7);
        const double jitter_d_a = 1.8 + 0.1 * (double) (round % 5);
        double       jitter_v_b = (round % 2 == 0) ? 0.05 : 2400.0;
        double       jitter_d_b = (round % 3 == 0) ? 0.0 : (round % 3 == 1 ? 850.0 : 0.002);
        if (round == 17) {
            jitter_v_b = std::numeric_limits<double>::quiet_NaN();
            jitter_d_b = std::numeric_limits<double>::infinity();
        }

        if (round % 5 == 0) {
            const int offered  = 4;
            const int accepted = (round % 10 == 0) ? 4 : 2;
            pa.observe_lookup(offered, accepted, match, jitter_v_a);
            pb.observe_lookup(offered, accepted, match, jitter_v_b);
        } else if (round % 7 == 0) {
            pa.observe_verify(1, jitter_v_a);
            pb.observe_verify(1, jitter_v_b);
        } else {
            const int offered   = std::min(n_sp, std::max(1, tr_a));
            const int accepted  = std::min(offered, (round % 3 == 0) ? 1 : (offered - 1));
            const int steps_run = std::max(1, offered);
            const int asked_k   = std::max(1, ask_a);
            pa.observe_mtp(sp, offered, accepted, steps_run, asked_k, jitter_d_a, jitter_v_a);
            pb.observe_mtp(sp, offered, accepted, steps_run, asked_k, jitter_d_b, jitter_v_b);
        }
    }
}

void test_repeatable_still_responds_to_acceptance() {
    nc::draft_policy p_good;
    nc::draft_policy p_bad;
    p_good.set_repeatable(true);
    p_bad.set_repeatable(true);

    const float sp[6] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f};
    for (int i = 0; i < 20; ++i) {
        p_good.observe_mtp(sp, 6, 6, 6, 6, 5.0, 20.0);
        p_bad.observe_mtp(sp, 6, 0, 6, 6, 5.0, 20.0);
    }

    check(p_good.mtp_tps() > p_bad.mtp_tps(), "repeatable policy should reflect higher acceptance in mtp_tps()");
    check(p_good.plan_mtp_ask(8, 0) > p_bad.plan_mtp_ask(8, 0),
          "repeatable policy should plan larger burst for high acceptance than zero acceptance");
}

void test_default_mode_unchanged() {
    nc::draft_policy p_fast;
    nc::draft_policy p_slow;
    check(!p_fast.repeatable(), "repeatable() must be false by default");

    for (int i = 0; i < 10; ++i) {
        p_fast.observe_verify(1, 5.0);
        p_fast.observe_verify(4, 6.0);
        p_fast.observe_draft_steps(3, 0.6);

        p_slow.observe_verify(1, 50.0);
        p_slow.observe_verify(4, 180.0);
        p_slow.observe_draft_steps(3, 45.0);
    }

    check(p_fast.row_ms(1) < 10.0 && p_slow.row_ms(1) > 40.0, "default mode should track measured verify_ms");
    check(p_fast.draft_step_ms() < 1.0 && p_slow.draft_step_ms() > 10.0,
          "default mode should track measured draft_ms");
}

}  // namespace

int main() {
    test_repeatable_ignores_timing_jitter();
    test_repeatable_still_responds_to_acceptance();
    test_default_mode_unchanged();

    if (g_fail > 0) {
        std::fprintf(stderr, "nc_test_draft_policy: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_draft_policy: PASS\n");
    return 0;
}
