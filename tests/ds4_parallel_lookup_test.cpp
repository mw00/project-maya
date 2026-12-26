// tests/ds4_parallel_lookup_test.cpp - unit tests for ParLookupGate and DraftPolicy marginal/fade helpers.
#include "ds4_parallel_lookup.hpp"
#include "maya/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using maya::ds4::ParLookupGate;
using maya::spec::DraftPolicy;

namespace {
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool approx(double a, double b, double eps = 1e-6) {
    return std::fabs(a - b) <= eps;
}

void run_plan(const DraftPolicy& sp, const std::vector<std::vector<double>>& qs, const std::vector<int>& caps,
              int max_rows, int fixed_rows, double fixed_tok, std::vector<int>& out) {
    std::vector<const double*> pq(qs.size());
    std::vector<int> plen(qs.size());
    for (size_t j = 0; j < qs.size(); ++j) {
        pq[j] = qs[j].data();
        plen[j] = (int) qs[j].size();
    }
    out.assign(qs.size(), 1);
    sp.plan(pq.data(), plen.data(), caps.data(), (int) qs.size(), max_rows, fixed_rows, fixed_tok, out.data());
}
}  // namespace

int main() {
    std::printf("ds4_parallel_lookup_test\n");

    // 1. Token-0 bias immunity, right-censoring, clamping, and out_q clearing on rejection.
    {
        ParLookupGate p;
        for (int i = 0; i < 20; ++i) p.observe(8, 2, 0);
        check(p.rate(8) < 0.12, "token-0 bias eliminated: 0-hit continuation rate falls below 0.12");
        const double before = p.rate(16);
        p.observe(16, 0, 0);
        p.observe(16, -2, 1);
        check(approx(p.rate(16), before), "zero/negative cont_off leaves continuation rate untouched");
        ParLookupGate q;
        q.observe(16, 2, 99);
        check(q.rate(16) <= 1.0 && q.rate(16) > 0.85, "out-of-range cont_acc clamped safely");

        std::vector<double> out_q = {1.0, 2.0};
        const double q_ds[2] = {0.90, 0.80};
        bool faded = true;
        check(p.extend(q_ds, 2, 2, 8, 0.30, out_q, &faded) == 0 && out_q.empty() && !faded,
              "cand_k <= n_ds clears out_q and does not fade");
    }

    // 2. Low-hit workload under DS4_DRAFT_COST=1 shuts off quickly with minimal steady-state probe rate.
    {
        ParLookupGate p;
        DraftPolicy sp(16);
        for (int i = 0; i < 40; ++i) {
            const int r = (i % 2 == 0) ? 10 : 14;
            const double ms = 14.0 + 2.0 * (r - 1);
            sp.observe_cost(r, ms, 0.136 * ms);
        }
        const double tau = std::max(ParLookupGate::kTauFloor, sp.marginal_row_cost(12, 10.0));
        check(tau >= 0.26 && tau <= 0.30, "marginal_row_cost matches fitted Dinkelbach slope lam * c1");

        const double q_ds[3] = {0.92, 0.80, 0.68};
        int taken_b0 = 0, taken_b1 = 0, taken_b2 = 0;
        std::vector<double> ext_q;
        for (int step = 0; step < 300; ++step) {
            if (p.extend(q_ds, 3, 6, 4, tau, ext_q) > 3) {
                ++taken_b0;
                p.observe(4, (int) ext_q.size() - 3, 0);
            }
            if (p.extend(q_ds, 3, 6, 8, tau, ext_q) > 3) {
                ++taken_b1;
                p.observe(8, (int) ext_q.size() - 3, 0);
            }
            if (p.extend(q_ds, 3, 6, 16, tau, ext_q) > 3) {
                ++taken_b2;
                p.observe(16, (int) ext_q.size() - 3, 0);
            }
        }
        check(taken_b0 == 0, "low-hit bucket 0 never fires when prior * q_ds <= tau");
        check(taken_b1 <= 6, "low-hit bucket 1 shuts off within a handful of misses over 300 steps");
        check(taken_b2 <= 8, "low-hit bucket 2 shuts off quickly with minimal steady-state fade probes");
    }

    // 3. High-hit coding workload under DS4_DRAFT_COST=0 (cold/warmed par_cost borrowing spare rows past share)
    //    and DS4_DRAFT_COST=1 (n_ds = prow_ds - 1 pure extension despite cmin=0.05 tail).
    {
        ParLookupGate p;
        DraftPolicy pc(16);
        const double tau_cold = pc.marginal_row_cost(9, 7.5);
        check(tau_cold > 0.50 && tau_cold < 0.85, "cold par_cost uses conservative kShape marginal slope");

        for (int i = 0; i < 30; ++i) {
            const int r = 6 + (i % 5) * 2;
            const double ms = 32.0 + 3.5 * (r - 1);
            pc.observe_cost(r, ms, 0.095 * ms);
        }
        const double tau_warm = std::max(ParLookupGate::kTauFloor, pc.marginal_row_cost(12, 10.3));
        check(tau_warm <= 0.40, "warmed par_cost measures true machine slope");

        for (int i = 0; i < 10; ++i) {
            p.observe(8, 3, 3);
            p.observe(16, 4, 4);
        }
        const double q_ds_coding[3] = {0.90, 0.81, 0.73};
        const int batch_rows0 = (1 + 3) + (1 + 0) + (1 + 1);
        const int free_rows = std::max(0, 16 - batch_rows0);
        const int cand_k = std::min({7, 3 + free_rows, 15});
        std::vector<double> ext_q;
        const int ext_k = p.extend(q_ds_coding, 3, cand_k, 8, tau_warm, ext_q);
        check(ext_k == 7 && (int) ext_q.size() == 7 && batch_rows0 + (ext_k - 3) <= 16,
              "DS4_DRAFT_COST=0 warmed par_cost extends coding stream past share within max_rows");

        bool mono = true;
        for (size_t j = 1; j < ext_q.size(); ++j) mono = mono && (ext_q[j] <= ext_q[j - 1] + 1e-12);
        check(mono, "extended chain is strictly non-increasing for DraftPolicy::plan");

        const double q_ds_plan[5] = {0.94, 0.85, 0.12, 0.04, 0.01};
        check(p.extend(q_ds_plan, 2, 6, 16, 0.35, ext_q) == 6,
              "DS4_DRAFT_COST=1 with n_ds=prow_ds-1 extends cleanly despite cmin=0.05 tail");
    }

    // 4. Single-pass sp.plan() pure-extension properties: max_rows=16 truncation, full-budget q_evict,
    //    and mixed pix + fixed-cut free_rows cap (both free_rows > 0 and free_rows == 0).
    {
        DraftPolicy sp(16);
        for (int i = 0; i < 40; ++i) {
            const int r = (i % 2 == 0) ? 10 : 16;
            const double ms = 14.0 + 2.0 * (r - 1);
            sp.observe_cost(r, ms, 0.136 * ms);
        }
        ParLookupGate p_hi, p_mid;
        for (int i = 0; i < 10; ++i) p_hi.observe(16, 4, 4);   // q_cont ~ 0.98
        p_mid.observe(16, 4, 2);                               // q_cont = 3.6 / 5.0 = 0.72

        // 4a. Partial budget (14 of 16 rows): sp.plan() cleanly truncates +5 extension to +2 rows.
        std::vector<std::vector<double>> qs_ds = {
            {0.95, 0.90, 0.85},
            {0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88},
        };
        std::vector<int> caps = {16, 16}, prow_ds, prow;
        run_plan(sp, qs_ds, caps, 16, 0, 0.0, prow_ds);
        const int base_rows = prow_ds[0] + prow_ds[1];
        const double base_tok = DraftPolicy::tokens(qs_ds[0].data(), prow_ds[0] - 1) +
                                DraftPolicy::tokens(qs_ds[1].data(), prow_ds[1] - 1);
        const double tau_eff = std::max(ParLookupGate::kTauFloor, sp.marginal_row_cost(base_rows, base_tok));
        std::vector<double> ext_q;
        const int ext_k = p_hi.extend(qs_ds[0].data(), prow_ds[0] - 1, 8, 16, tau_eff, ext_q);
        check(base_rows == 14 && ext_k == 8, "pure extension proposes +5 tokens when 2 rows are free");

        std::vector<std::vector<double>> qs_plan = qs_ds;
        qs_plan[0] = ext_q;
        run_plan(sp, qs_plan, caps, 16, 0, 0.0, prow);
        const int new_rows = prow[0] + prow[1];
        const double new_tok = DraftPolicy::tokens(qs_plan[0].data(), prow[0] - 1) +
                               DraftPolicy::tokens(qs_plan[1].data(), prow[1] - 1);
        check(new_rows == 16 && prow[0] == 6 && new_tok > base_tok + tau_eff * 2.0,
              "single-pass sp.plan() truncates pure extension at max_rows=16 with strict gain");

        // 4b. Full budget (base_rows == 16, q_evict = 0.65):
        //     - medium lookup (q_ds * q_cont = 0.85 * 0.72 = 0.612 > tau_raw=0.27 but < q_evict=0.65) is blocked!
        //     - strong lookup (q_ds * q_cont = 0.85 * 0.98 = 0.833 > q_evict=0.65) displaces 0.65 with strict gain!
        std::vector<std::vector<double>> qs_full = {
            {0.95, 0.90, 0.85},
            {0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.70, 0.65},
        };
        run_plan(sp, qs_full, caps, 16, 0, 0.0, prow_ds);
        const int br_f = prow_ds[0] + prow_ds[1];
        const double bt_f = DraftPolicy::tokens(qs_full[0].data(), prow_ds[0] - 1) +
                            DraftPolicy::tokens(qs_full[1].data(), prow_ds[1] - 1);
        const double q_evict = std::min(qs_full[0][(size_t) (prow_ds[0] - 2)], qs_full[1][(size_t) (prow_ds[1] - 2)]);
        const double tau_f = std::max(ParLookupGate::kTauFloor, std::max(sp.marginal_row_cost(br_f, bt_f), q_evict));
        check(br_f == 16 && approx(q_evict, 0.65), "full-budget baseline hits max_rows=16 with q_evict=0.65");
        check(p_mid.extend(qs_full[0].data(), 3, 7, 16, tau_f, ext_q) == 0,
              "full-budget q_evict blocks extension above tau_raw but below q_evict");
        const int ek_f = p_hi.extend(qs_full[0].data(), 3, 7, 16, tau_f, ext_q);
        check(ek_f > 3, "full-budget q_evict allows stronger extension above q_evict");
        qs_plan = qs_full;
        qs_plan[0] = ext_q;
        run_plan(sp, qs_plan, caps, 16, 0, 0.0, prow);
        const double nt_f = DraftPolicy::tokens(qs_plan[0].data(), prow[0] - 1) +
                            DraftPolicy::tokens(qs_plan[1].data(), prow[1] - 1);
        check(prow[0] + prow[1] == 16 && prow[0] > prow_ds[0] && nt_f > bt_f,
              "full-budget strong extension displaces weaker sibling rows with strict token gain");

        // 4c. Mixed pix + fixed-cut stream: verify free_rows cap for both free_rows == 2 and free_rows == 0.
        std::vector<std::vector<double>> qs_pix = {{0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55}};
        std::vector<int> caps_pix = {16}, prow_mix;
        const double q_fix[3] = {0.92, 0.84, 0.76};
        // Fixed stream has 4 rows (1 + 3 drafts), pix stream takes 10 rows (1 + 9 drafts) -> 14 rows total (2 free).
        run_plan(sp, qs_pix, caps_pix, 16, 4, DraftPolicy::tokens(q_fix, 3), prow_mix);
        const int br_mix = 4 + prow_mix[0];
        const int fr_mix = std::max(0, 16 - br_mix);
        const int ck_mix = std::min({10, 15, 3 + fr_mix, 15});
        const int ek_mix = p_hi.extend(q_fix, 3, ck_mix, 16, tau_eff, ext_q);
        check(br_mix == 14 && fr_mix == 2 && ek_mix == 5 && br_mix + (ek_mix - 3) == 16,
              "mixed pix+fixed step extends fixed-cut stream by exactly free_rows=2 up to 16");
        // When fixed stream has 6 rows -> sp.plan() fills all 16 rows (free_rows == 0) -> fixed stream cannot extend!
        run_plan(sp, qs_pix, caps_pix, 16, 6, 5.0, prow_mix);
        const int br_full = 6 + prow_mix[0];
        const int fr_full = std::max(0, 16 - br_full);
        const int ck_full = std::min({10, 15, 3 + fr_full, 15});
        check(br_full == 16 && fr_full == 0 && p_hi.extend(q_fix, 3, ck_full, 16, tau_eff, ext_q) == 0,
              "mixed pix+fixed step with free_rows=0 blocks fixed-cut extension past max_rows");
    }

    // 5. Bayesian fade recovery (dead-zone, saturated bad=20, healthy untouched, DraftPolicy::fade_lookup trust safety).
    {
        ParLookupGate p;
        for (int i = 0; i < 10; ++i) p.observe(16, 4, 4);
        const double healthy = p.rate(16);
        check(!p.fade_if_below_prior(16) && approx(p.rate(16), healthy),
              "fade_if_below_prior leaves healthy buckets untouched");

        // Dead-zone check: rate >= kMinQ (0.405), q_ds * rate (0.324) <= bar (0.4635), q_ds * prior (0.64) > bar -> fades and recovers!
        ParLookupGate dz;
        dz.observe(16, 2, 0);
        dz.observe(16, 2, 0);
        check(dz.rate(16) >= ParLookupGate::kMinQ && dz.rate(16) < 0.45, "bucket sits inside dead zone");
        const double q_dz[2] = {0.90, 0.80};
        std::vector<double> ext_q;
        bool did_fade = false;
        check(dz.extend(q_dz, 2, 5, 16, 0.45, ext_q, &did_fade) == 0 && did_fade,
              "dead-zone rejection sets faded=true when fresh prior would extend");
        int dz_rec = -1;
        for (int step = 0; step < 300; ++step) {
            if (dz.extend(q_dz, 2, 5, 16, 0.45, ext_q) > 2) { dz_rec = step; break; }
        }
        check(dz_rec >= 0 && dz_rec < 250, "dead-zone bucket fades smoothly out of dead zone and resumes");

        // Saturated bad=20 recovery across all 4 buckets via gradual fade + two 2-token hits:
        const int matches[4] = {4, 8, 16, 30};
        for (int bi = 0; bi < 4; ++bi) {
            const int m = matches[bi];
            ParLookupGate g;
            for (int i = 0; i < 200; ++i) g.observe(m, 2, 0);
            check(g.rate(m) < 0.15, "saturated misses drive bucket rate below 0.15");
            const double q_ds[2] = {0.95, 0.90};
            int recovered_at = -1;
            for (int step = 0; step < 1000; ++step) {
                if (g.extend(q_ds, 2, 5, m, 0.25, ext_q) > 2) {
                    recovered_at = step;
                    g.observe(m, 2, 2);
                    break;
                }
            }
            const double r1 = g.rate(m);
            g.observe(m, 2, 2);
            check(recovered_at >= 200 && r1 > 0.54 && g.rate(m) > 0.65,
                  "saturated bucket fades back smoothly and recovers above 0.65 on two 2-token hits");
        }

        // DraftPolicy::fade_lookup: healthy bucket untouched; low-hit and 75%-hit buckets never trigger false trust().
        DraftPolicy solo(16);
        for (int i = 0; i < 30; ++i) solo.observe(false, 4, 2, 0, 25.0);
        for (int t = 1; t <= 16; ++t) solo.observe_round_ms(t, 12.0 + 4.0 * (t - 1));
        for (int i = 0; i < 10; ++i) solo.observe(true, 4, 3, 16, 0.0);
        const double solo_healthy = solo.lookup_rate(16);
        solo.fade_lookup(16);
        check(approx(solo.lookup_rate(16), solo_healthy), "DraftPolicy::fade_lookup leaves healthy bucket untouched");

        DraftPolicy solo75 = solo;
        for (int i = 0; i < 20; ++i) solo.observe(true, 4, 0, 30, 0.0);     // pure 0% in bucket 3
        for (int i = 0; i < 20; ++i) solo75.observe(true, 5, 3, 30, 0.0);   // pure 75% in bucket 3 (< 84%)
        bool false_trust = false;
        for (int s = 0; s < 1200; ++s) {
            solo.fade_lookup(30);
            solo75.fade_lookup(30);
            if (solo.trust(4, 10, 30) || solo75.trust(4, 10, 30)) false_trust = true;
        }
        check(!false_trust && solo.choose(4, 10, 30).lookup && solo75.choose(4, 10, 30).lookup,
              "DraftPolicy::fade_lookup recovers choose() without false trust() on 0% or 75% buckets");
    }

    // 6. eff_t_mtp vs t_mtp=1 guard in solo round().
    {
        DraftPolicy solo(16);
        for (int i = 0; i < 40; ++i) solo.observe(false, 3, 2, 0, 20.0);
        for (int t = 1; t <= 8; ++t) solo.observe_round_ms(t, 12.0 + 4.0 * (t - 1));
        for (int i = 0; i < 3; ++i) solo.observe(true, 3, 0, 16, 0.0);
        check(solo.choose(1, 6, 16).lookup && !solo.choose(3, 6, 16).lookup,
              "eff_t_mtp=3 rejects weak bucket that stale t_mtp=1 falsely accepts");
    }

    // 7. Flat c1==0 independent kTauFloor check, non-finite rejection on cold/warm/fitted paths, clamping, NaN-safety.
    {
        // Cold (!fit_params) and partially warmed (fit_params && !fit_ready) base_tokens sanitization:
        DraftPolicy cold(16);
        const double c_nan = cold.marginal_row_cost(8, std::numeric_limits<double>::quiet_NaN());
        const double c_inf = cold.marginal_row_cost(8, std::numeric_limits<double>::infinity());
        const double c_neg = cold.marginal_row_cost(8, -5.0);
        const double c_one = cold.marginal_row_cost(8, 1.0);
        check(std::isfinite(c_nan) && approx(c_nan, c_one) && approx(c_inf, c_one) && approx(c_neg, c_one),
              "cold marginal_row_cost sanitizes NaN/+inf/negative base_tokens to 1.0");

        DraftPolicy partial(16);
        for (int i = 0; i < 3; ++i) partial.observe_cost(4, 30.0, 3.0);   // f.n=3 < kFitMinN -> uses base_tokens
        const double p_nan = partial.marginal_row_cost(4, std::numeric_limits<double>::quiet_NaN());
        const double p_one = partial.marginal_row_cost(4, 1.0);
        check(std::isfinite(p_nan) && approx(p_nan, p_one),
              "warming marginal_row_cost sanitizes NaN base_tokens to 1.0");

        // Flat c1==0: independently test kTauFloor with rate >= kMinQ (fresh bucket 0 rate=0.40, q_ds=0.60 -> 0.24 < 0.25*1.03).
        DraftPolicy sp(16);
        for (int i = 0; i < 30; ++i) sp.observe_cost((i % 2 == 0) ? 8 : 14, 20.0, 10.0);
        const double raw_tau = sp.marginal_row_cost(12, 10.0);
        check(std::isfinite(raw_tau) && approx(raw_tau, 0.0), "flat c1==0 yields raw marginal_row_cost == 0.0");

        ParLookupGate p;
        const double q_low_tail[2] = {0.90, 0.60};
        std::vector<double> ext_q;
        check(p.rate(4) >= ParLookupGate::kMinQ && p.extend(q_low_tail, 2, 5, 4, raw_tau, ext_q) == 0,
              "kTauFloor blocks weak extension independently of kMinQ even when raw_tau == 0");

        const double q_ds[2] = {0.90, 0.80};
        const double q_nan[2] = {0.90, std::numeric_limits<double>::quiet_NaN()};
        check(p.extend(q_ds, 2, 5, 16, std::numeric_limits<double>::infinity(), ext_q) == 0,
              "extend() rejects +inf tau_eff");
        check(p.extend(q_ds, 2, 5, 16, std::numeric_limits<double>::quiet_NaN(), ext_q) == 0,
              "extend() rejects NaN tau_eff");
        check(p.extend(q_nan, 2, 5, 16, 0.30, ext_q) == 0, "extend() rejects NaN q_ds[n_ds - 1]");

        check(approx(ParLookupGate::unit_prob(std::numeric_limits<float>::infinity()), 0.0),
              "unit_prob maps +inf to 0.0");
        const float conf[3] = {0.9f, std::numeric_limits<float>::quiet_NaN(), 0.8f};
        double q[3] = {};
        ParLookupGate::conf_chain(conf, 3, q);
        check(approx(q[0], 0.9) && approx(q[1], 0.0) && approx(q[2], 0.0), "conf_chain handles NaN safely");

        DraftPolicy solo(16);
        for (int i = 0; i < 15; ++i) solo.observe(true, 4, 0, 16, 0.0);
        const double low_r = solo.lookup_rate(16);
        solo.observe_round_ms(4, 25.0);
        solo.observe_round_ms(4, std::numeric_limits<double>::quiet_NaN());
        solo.observe_round_ms(99, 30.0);
        check(approx(solo.lookup_rate(16), low_r) && approx(solo.cost_ms(4), 25.0) && approx(solo.cost_ms(16), 30.0),
              "observe_round_ms updates cost_ms, clamps t=99 to kMaxT, ignores NaN, preserves lookup_rate");
    }

    if (g_fail) {
        std::printf("FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
