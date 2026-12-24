// src/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with the costs measured on the RTX 5070 (window-cost: ~10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap.
#include "maya/spec/draft_policy.hpp"

#include <cstdio>
#include <limits>

using maya::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {
        DraftPolicy p(16);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));      // the drafter: 3 tokens a round
        for (int t = 2; t <= 16; ++t) p.observe(false, t, 1, 0, cost(t));
        check(!p.trust(4, 15, 40), "trust: not from the prior alone (no lookup window measured)");
        for (int i = 0; i < 8; ++i) p.observe(true, 16, 15, 40, cost(16));   // long matches, all held
        check(p.trust(4, 15, 40), "trust: measured long matches that hold are verified alone");
        check(!p.trust(4, 15, 8), "trust: never for a match under kTrustMatch");
        check(!p.trust(4, 1, 40), "trust: never for a one-token proposal");
        for (int i = 0; i < 30; ++i) p.observe(true, 16, 2, 40, cost(16));   // then they stop holding
        check(!p.trust(4, 15, 40), "trust: withdrawn once its drafts stop holding");
    }
    {
        DraftPolicy p(16);
        p.set_context(512);
        for (int i = 0; i < 6; ++i) p.observe_cost(16, 80.0);
        const double short_before = p.cost_ms(16);
        p.set_context(70000);
        for (int i = 0; i < 6; ++i) p.observe_cost(16, 140.0);
        const double long_cost = p.cost_ms(16);
        p.set_context(512);
        const double short_after = p.cost_ms(16);
        check(short_after == short_before && long_cost > short_before + 30.0,
              "set_context before observe_cost keeps >=64K costs out of <8K band");
    }
    // Cost-aware window: affine fit immunity to cold-miss bursts + Dinkelbach global optimum
    {
        DraftPolicy p(16);
        p.set_context(100000);
        // Warm rounds at T=2 (62 ms) and T=5 (107 ms): true curve 47 + 15*(T-1)
        for (int i = 0; i < 40; ++i) {
            p.observe_cost(2, 62.0, 1.8);
            p.observe_cost(5, 107.0, 3.8);
        }
        // Inject 3 cold-miss bursts at T=4 and T=6 (200 ms each) that previously poisoned buckets
        for (int i = 0; i < 3; ++i) {
            p.observe_cost(4, 200.0, 2.5);
            p.observe_cost(6, 200.0, 4.0);
        }
        // Strong 4th draft q=[0.98, 0.96, 0.94, 0.65, 0.10]: lam ~ 0.033 tok/ms, c1 ~ 15 ms -> lam*c1 ~ 0.50
        // Draft 4 has q3=0.65 > 0.50 -> must pick rows=5 (not collapse to T=2 or skip T=4!)
        const double q1[5] = {0.98, 0.96, 0.94, 0.65, 0.10};
        check(p.window(q1, 5, 6) == 5, "affine fit + Dinkelbach: keeps profitable 4th draft despite T=4/T=6 bursts");
        // Medium 3-draft chain q=[0.95, 0.85, 0.70, 0.30, 0.10]: must pick rows=4 (T=4 not blacklisted!)
        const double q2[5] = {0.95, 0.85, 0.70, 0.30, 0.10};
        check(p.window(q2, 5, 6) == 4, "affine fit: T=4 is not blacklisted after cold-burst samples");
        // Full strong 5-draft chain: must pick rows=6 (T=6 not blacklisted!)
        const double q3[5] = {0.99, 0.97, 0.95, 0.90, 0.80};
        check(p.window(q3, 5, 6) == 6, "affine fit: T=6 is not blacklisted after cold-burst samples");
        // Dinkelbach vs per-round E/C: on a steep curve, weak 2nd draft q=[0.90, 0.35] (0.35 < 0.50) stops at rows=2
        const double q4[2] = {0.90, 0.35};
        check(p.window(q4, 2, 6) == 2, "Dinkelbach: cuts marginal draft below global tok/ms * slope");
        // High-leverage T=16 lookup bursts (450 ms) must not tilt T=1..6 slope enough to kill q=[0.98,0.96,0.94,0.65]
        for (int i = 0; i < 6; ++i) p.observe_cost(16, 450.0, 15.0);
        check(p.window(q1, 5, 6) == 5, "affine fit: T=16 lookup bursts do not tilt T=1..6 slope");
    }
    {
        // Flat GPU-resident curve: c(T) = 30 + 1*(T-1) -> accepts even modest 0.25 drafts
        DraftPolicy p(16);
        for (int i = 0; i < 30; ++i) {
            p.observe_cost(2, 31.0, 2.0);
            p.observe_cost(6, 35.0, 4.5);
        }
        const double q[5] = {0.90, 0.70, 0.50, 0.35, 0.25};
        check(p.window(q, 5, 6) == 6, "flat GPU curve: keeps all drafts down to 0.25");
    }
    {
        // Parallel plan() with 2 conversations shares budget and favors stronger drafts
        DraftPolicy p(16);
        for (int i = 0; i < 30; ++i) {
            p.observe_cost(4, 90.0, 3.5);
            p.observe_cost(10, 180.0, 6.5);
        }
        const double qa[5] = {0.98, 0.95, 0.90, 0.85, 0.80};
        const double qb[5] = {0.80, 0.30, 0.15, 0.08, 0.04};
        const double* qs[2] = {qa, qb};
        const int lens[2] = {5, 5}, caps[2] = {6, 6};
        int out[2] = {1, 1};
        p.plan(qs, lens, caps, 2, 16, 0, 0.0, out);
        check(out[0] == 6 && out[1] == 2, "parallel plan: allocates full window to strong conv and 1 draft to weak");
    }
    {
        // High-T --parallel par2 (T=8..12) and par3 (T=9..15) must NOT starve fit_ready / Dinkelbach!
        DraftPolicy p2(16);
        for (int i = 0; i < 15; ++i) {
            p2.observe_cost(8, 130.0, 5.0);
            p2.observe_cost(12, 210.0, 7.0);
        }
        // True slope c1=20 ms/row, lam ~ 6/170 = 0.0353 tok/ms -> cutoff ~ 0.706
        // Drafts below 0.70 must be cut (if starved on prior or always probing, it would over-extend!)
        const double qa[5] = {0.95, 0.90, 0.80, 0.60, 0.50};
        const double qb[5] = {0.90, 0.65, 0.40, 0.20, 0.10};
        const double* qs[2] = {qa, qb};
        const int lens[2] = {5, 5}, caps[2] = {6, 6};
        int out[2] = {1, 1};
        p2.plan(qs, lens, caps, 2, 16, 0, 0.0, out);
        check(out[0] == 4 && out[1] == 2, "par2 (T=8..12): affine fit + Dinkelbach converges without starving");
        // par3 (T=9..15) + inf/NaN resilience
        DraftPolicy p3(16);
        p3.observe_cost(9, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity());
        p3.observe_cost(9, std::numeric_limits<double>::quiet_NaN(), 3.0);
        for (int i = 0; i < 15; ++i) {
            p3.observe_cost(9, 150.0, 6.0);
            p3.observe_cost(15, 270.0, 9.0);
        }
        p3.observe_cost(12, std::numeric_limits<double>::infinity(), 7.0);
        const double qc[5] = {0.85, 0.55, 0.30, 0.15, 0.05};
        const double* qs3[3] = {qa, qb, qc};
        const int lens3[3] = {5, 5, 5}, caps3[3] = {6, 6, 6};
        int out3[3] = {1, 1, 1};
        p3.plan(qs3, lens3, caps3, 3, 16, 0, 0.0, out3);
        check(out3[0] == 4 && out3[1] == 2 && out3[2] == 2, "par3 (T=9..15) + inf/NaN: converges cleanly and ignores non-finite inputs");
    }
    {
        // Convex VRAM+CPU curve: shallow T=1..3 (VRAM hits), steep T=4..6 (CPU-lane misses).
        // Quadratic fit + thresholded dx_far must keep T=4 (cutoff ~0.72) and cut T=5 (cutoff ~1.00).
        DraftPolicy p(16);
        const double cvx[7] = {0.0, 10.0, 11.0, 12.0, 16.0, 24.0, 34.0};
        for (int i = 0; i < 20; ++i)
            for (int t = 1; t <= 6; ++t) p.observe_cost(t, cvx[t], 1.0 + 0.7 * (t - 1));
        const double q[5] = {0.92, 0.85, 0.80, 0.72, 0.50};
        check(p.window(q, 5, 6) == 4, "convex VRAM+CPU curve: keeps T=4 and cuts steep T=5..6 CPU-lane cliff");
        const double q_hi[5] = {0.96, 0.95, 0.94, 0.93, 0.50};
        check(p.window(q_hi, 5, 6) == 4, "convex VRAM+CPU curve: unweighted dx<=4 keeps T=5 cutoff above 0.93");
    }
    {
        // Stochastic 2.33x CPU-lane misses (> kFitSpike=1.5): unified (wf, ms_fit) in ew_tok/ew_ms removes double bias.
        DraftPolicy p(16);
        for (int i = 0; i < 80; ++i) {
            const int t = 2 + (i % 4);   // T=2..5
            const double base = 10.0 + 2.0 * (t - 1);
            const bool miss = ((i / 4) % 4) == 0;   // 25% 2.33x spikes uniformly across all T=2..5
            p.observe_cost(t, miss ? 2.33 * base : base, 1.0 + 0.75 * (t - 1));
        }
        // Consistent lam*c1 ~ 0.39 (vs ~0.32 under unweighted ew_ms): draft at 0.35 must be cut, 0.65 kept.
        const double q[4] = {0.95, 0.85, 0.65, 0.35};
        check(p.window(q, 4, 6) == 4, "stochastic 2.33x misses: consistent lam/c1 avoids double-biased over-extension");
    }
    {
        // Convex --parallel 4 curve (T=4: 35, T=8: 55, T=12: 95, T=16: 155): local slope > my/mx must not be flattened.
        DraftPolicy p(16);
        for (int i = 0; i < 25; ++i) {
            p.observe_cost(4, 35.0, 4.0);
            p.observe_cost(8, 55.0, 7.2);
            p.observe_cost(12, 95.0, 9.6);
            p.observe_cost(16, 155.0, 11.2);
        }
        const double q4[4] = {0.92, 0.80, 0.65, 0.50};
        const double* qs4[4] = {q4, q4, q4, q4};
        const int lens4[4] = {4, 4, 4, 4}, caps4[4] = {6, 6, 6, 6};
        int out4[4] = {1, 1, 1, 1};
        p.plan(qs4, lens4, caps4, 4, 16, 0, 0.0, out4);
        const int sum4 = out4[0] + out4[1] + out4[2] + out4[3];
        check(sum4 <= 10 && sum4 >= 8, "convex --parallel 4 curve: tightens window well below linear over-extension");
    }
    {
        // Mildly concave curve must keep strictly non-negative curvature (d >= 0 KKT) with no 0-ms right-tail plateau.
        DraftPolicy p(16);
        const double cc[7] = {0.0, 20.0, 38.0, 52.0, 62.0, 68.0, 70.0};
        for (int i = 0; i < 20; ++i)
            for (int t = 1; t <= 6; ++t) p.observe_cost(t, cc[t], 1.0 + 0.7 * (t - 1));
        const double q_tail[12] = {0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15};
        check(p.window(q_tail, 12, 16) <= 7, "concave curve: d>=0 KKT prevents 0-ms extrapolation plateau past T=6");
    }
    {
        // Closed-loop cold start on high-confidence convex drafts (hitting T=4..6 before fit_ready) followed by
        // medium-confidence prose: left-tail spike guard !(x <= mx && ms <= my) prevents clamping normal T=2..3
        // observations into a T=1 collapse.
        DraftPolicy p(16);
        const double cvx[7] = {0.0, 10.0, 11.0, 12.0, 16.0, 24.0, 34.0};
        const double q0[5] = {0.97, 0.95, 0.93, 0.90, 0.85};
        const double q1[5] = {0.95, 0.92, 0.88, 0.30, 0.10};
        for (int r = 0; r < 100; ++r) {
            const double* q = (r % 2 == 0) ? q0 : q1;
            const int t = p.window(q, 5, 6);
            double tok = 1.0;
            for (int i = 0; i < t - 1; ++i) tok += q[i];
            p.observe_cost(t, cvx[t], tok);
        }
        const double qp[5] = {0.95, 0.90, 0.85, 0.30, 0.10};
        int last_t = 0;
        for (int r = 0; r < 20; ++r) {
            const int t = p.window(qp, 5, 6);
            double tok = 1.0;
            for (int i = 0; i < t - 1; ++i) tok += qp[i];
            p.observe_cost(t, cvx[t], tok);
            last_t = t;
        }
        const int wp = p.window(qp, 5, 6);
        const int w0 = p.window(q0, 5, 6);
        check(last_t >= 3 && last_t <= 4 && wp >= 3 && wp <= 4 && w0 >= 3 && w0 <= 4,
              "closed-loop cold-start convex: recovers cleanly without left-tail spike-clamp collapse");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
