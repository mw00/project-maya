// Project Maya - nemochonk
//
// Unit tests for draft_policy repeatable mode (--repeatable / MAYA_NC_REPEATABLE=1):
// verifies that draft_policy decisions are 100% deterministic under injected wall-clock
// timing jitter when repeatable mode is enabled, while default mode continues to adapt
// to measured verify_ms / draft_ms timings.
#include "nc_draft.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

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

// Minimal mock backend exercising sampled MTP drafting through either draft_nucleus or draft_row.
class MockDraftBackend final : public nc::backend {
  public:
    nc::backend_info info_;
    bool enable_nucleus = true;
    std::vector<float> step_p_top;  // per-step p_top returned by draft_nucleus / draft_row
    int32_t step_idx = 0;
    int32_t nucleus_calls = 0;
    int32_t row_calls = 0;
    int64_t seq_length = 1;

    explicit MockDraftBackend(uint32_t n_vocab = 8u) {
        info_.name    = "mock";
        info_.n_vocab = n_vocab;
        info_.n_ctx   = 128;
        info_.n_seq_max = 4;
        info_.mtp     = true;
        info_.verify_window = 8;
    }

    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return {}; }
    nc::backend_counters     counters() const override { return {}; }

    int32_t seq_new() override { return 0; }
    void    seq_free(int32_t) override {}
    void    seq_clear(int32_t) override { seq_length = 0; }
    void    seq_copy(int32_t, int32_t) override {}
    int64_t seq_len(int32_t) const override { return seq_length; }

    nc::append_result append(int32_t, const nc::seq_input & in, const nc::append_options & opt) override {
        seq_length += in.n;
        if (opt.logits_out) {
            const size_t rows = (opt.logits == nc::logits_mode::all) ? (size_t) in.n : (size_t) (opt.logits == nc::logits_mode::last ? 1 : 0);
            opt.logits_out->assign(rows * (size_t) info_.n_vocab, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                for (uint32_t v = 0; v < info_.n_vocab; ++v) {
                    (*opt.logits_out)[r * (size_t) info_.n_vocab + v] = 4.0f - 0.5f * (float) v;
                }
            }
        }
        nc::append_result res{};
        res.n_done = in.n;
        return res;
    }

    nc::restore_point rp_take(int32_t) override { return nc::restore_point{ 1, seq_length, 0 }; }
    void              rp_free(int32_t) override {}
    void              seq_restore(int32_t, int32_t) override {}
    void              window_keep(int32_t, int64_t len) override { seq_length = len; }

    void make_logits(int32_t step, std::vector<float> & row) const {
        row.assign((size_t) info_.n_vocab, -4.0f);
        // Deterministic spread over 4 tokens so sampling is genuinely stochastic with a fixed seed.
        const int32_t base = step % 4;
        for (int32_t j = 0; j < 4; ++j) {
            row[(size_t) ((base + j) % (int32_t) info_.n_vocab)] = 3.0f - 0.6f * (float) j;
        }
    }

    bool draft_nucleus(int32_t, int32_t, bool first, nc::top_nucleus & out, float & p_top) override {
        if (!enable_nucleus) {
            out.ok = false;
            out.n  = 0;
            return false;
        }
        if (first) { step_idx = 0; }
        if ((size_t) step_idx >= step_p_top.size()) {
            out.ok = false;
            out.n  = 0;
            return false;
        }
        ++nucleus_calls;
        p_top = step_p_top[(size_t) step_idx];
        std::vector<float> row;
        make_logits(step_idx, row);
        ++step_idx;

        std::vector<nc::top_logit> sorted;
        sorted.reserve(info_.n_vocab);
        for (uint32_t v = 0; v < info_.n_vocab; ++v) {
            sorted.push_back(nc::top_logit{ row[v], (int32_t) v });
        }
        std::sort(sorted.begin(), sorted.end(), [](const nc::top_logit & a, const nc::top_logit & b) {
            return a.v > b.v || (a.v == b.v && a.id < b.id);
        });
        out.ok     = true;
        out.n      = (int32_t) sorted.size();
        out.lmax   = sorted[0].v;
        out.total1 = uint64_t(1) << 40;
        for (int32_t j = 0; j < out.n; ++j) {
            out.top[j] = sorted[(size_t) j];
        }
        return true;
    }

    bool draft_row(int32_t, int32_t, bool first, std::vector<float> & row, float & p_top) override {
        if (first) { step_idx = 0; }
        if ((size_t) step_idx >= step_p_top.size()) {
            row.clear();
            return false;
        }
        ++row_calls;
        p_top = step_p_top[(size_t) step_idx];
        make_logits(step_idx, row);
        ++step_idx;
        return true;
    }
};

void run_sampled_propose_case(bool use_nucleus, const std::vector<float> & step_ps,
                              int32_t n_max, int32_t n_free, float p_min, bool prog_conf,
                              nc::draft_proposal & out, uint64_t & rng_after) {
    MockDraftBackend be(8u);
    be.enable_nucleus = use_nucleus;
    be.step_p_top     = step_ps;

    nc::sampling_params sp;
    sp.temperature = 0.8f;
    sp.top_k       = 4;
    sp.top_p       = 1.0f;
    sp.min_p       = 0.0f;

    nc::sampler smp(8);
    smp.reset(sp, 12345ull);
    nc::rng256 rng(77777ull);

    const int32_t hist[2] = { 1, 2 };
    nc::draft_query q;
    q.be               = &be;
    q.seq              = 0;
    q.hist             = hist;
    q.n_hist           = 2;
    q.n_max            = n_max;
    q.n_free           = n_free;
    q.p_min            = p_min;
    q.q_smp            = &smp;
    q.rng              = &rng;
    q.progressive_conf = prog_conf;

    nc::mtp_drafter dr;
    dr.propose(q, out);
    rng_after = rng.next();

    if (use_nucleus) {
        check(be.nucleus_calls > 0 && be.row_calls == 0, "nucleus path should not fall back to draft_row");
    } else {
        check(be.nucleus_calls == 0 && be.row_calls > 0, "full-row path should use draft_row");
    }
}

void test_sampled_mtp_confidence_boundaries() {
    // Direct helper boundary checks
    check(nc::sampled_mtp_step_min_p(0, 0.90f, false) == 0.90f, "default step 0 honours p_min=0.90");
    check(nc::sampled_mtp_step_min_p(2, 0.00f, false) == 0.00f, "default step 2 honours p_min=0.00");
    check(nc::sampled_mtp_step_min_p(0, 0.90f, true) == 0.22f, "progressive step 0 caps at 0.22");
    check(nc::sampled_mtp_step_min_p(0, 0.10f, true) == 0.10f, "progressive step 0 keeps lower p_min");
    check(nc::sampled_mtp_step_min_p(1, 0.50f, true) == 0.50f, "progressive step 1 leaves p_min alone");
    check(nc::sampled_mtp_step_min_p(2, 0.50f, true) == 0.65f, "progressive step 2 floors at 0.65");
    check(nc::sampled_mtp_step_min_p(3, 0.80f, true) == 0.80f, "progressive step 3 keeps higher p_min");

    // Case 1: explicit p_min = 0.90, n_free = 0, step 0 p_top = 0.30.
    // Default mode MUST reject at step 0 in BOTH nucleus and full-row paths (0 tokens proposed).
    {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.30f, 0.95f, 0.95f }, 4, 0, 0.90f, false, pn, rn);
        run_sampled_propose_case(false, { 0.30f, 0.95f, 0.95f }, 4, 0, 0.90f, false, pr, rr);
        check(pn.tokens.empty() && pn.steps_run == 1, "default nucleus p_min=0.90 rejects p_top=0.30 at step 0");
        check(pr.tokens.empty() && pr.steps_run == 1, "default full-row p_min=0.90 rejects p_top=0.30 at step 0");
        check(rn == rr, "default nucleus and full-row keep identical RNG state at p_min=0.90");
    }

    // Case 2: explicit p_min = 0.0, n_free = 0, step 2+ p_top = 0.60.
    // Default mode MUST keep all 4 steps in BOTH nucleus and full-row paths.
    {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.10f, 0.20f, 0.60f, 0.05f }, 4, 0, 0.0f, false, pn, rn);
        run_sampled_propose_case(false, { 0.10f, 0.20f, 0.60f, 0.05f }, 4, 0, 0.0f, false, pr, rr);
        check(pn.tokens.size() == 4 && pr.tokens.size() == 4, "default p_min=0.0 keeps step 3+ with p_top=0.60 in both paths");
        check(pn.tokens == pr.tokens && rn == rr, "default nucleus and full-row produce identical tokens and RNG stream");
    }

    // Case 3: n_free = 2 with high p_min = 0.90 and low p_top = 0.10 must honour free steps in BOTH default and progressive modes.
    for (bool prog : { false, true }) {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.10f, 0.10f, 0.10f, 0.95f }, 4, 2, 0.90f, prog, pn, rn);
        run_sampled_propose_case(false, { 0.10f, 0.10f, 0.10f, 0.95f }, 4, 2, 0.90f, prog, pr, rr);
        check(pn.tokens.size() == 2 && pr.tokens.size() == 2, "n_free=2 honoured in both nucleus and full-row paths");
        check(pn.tokens == pr.tokens && rn == rr, "free-step nucleus and full-row match exactly");
    }

    // Case 4: Opt-in progressive schedule (progressive_conf=true, p_min=0.50, n_free=0):
    // - step 0 p_top=0.25 (>= 0.22) passes, step 1 p_top=0.55 (>= 0.50) passes, step 2 p_top=0.60 (< 0.65) stops -> 2 drafts in BOTH paths.
    {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.25f, 0.55f, 0.60f, 0.90f }, 4, 0, 0.50f, true, pn, rn);
        run_sampled_propose_case(false, { 0.25f, 0.55f, 0.60f, 0.90f }, 4, 0, 0.50f, true, pr, rr);
        check(pn.tokens.size() == 2 && pr.tokens.size() == 2, "progressive opt-in accepts 0.25 at step 0 and cuts 0.60 at step 2 in both paths");
        check(pn.tokens == pr.tokens && rn == rr, "progressive opt-in nucleus and full-row produce identical tokens and RNG stream");
    }
    // - step 0 p_top=0.20 (< 0.22) stops -> 0 drafts in BOTH paths.
    {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.20f, 0.90f, 0.90f }, 4, 0, 0.50f, true, pn, rn);
        run_sampled_propose_case(false, { 0.20f, 0.90f, 0.90f }, 4, 0, 0.50f, true, pr, rr);
        check(pn.tokens.empty() && pr.tokens.empty(), "progressive opt-in cuts p_top=0.20 (< 0.22) at step 0 in both paths");
    }
    // - step 2 p_top=0.70 (>= 0.65) passes -> 3 drafts in BOTH paths.
    {
        nc::draft_proposal pn, pr;
        uint64_t rn = 0, rr = 0;
        run_sampled_propose_case(true,  { 0.25f, 0.55f, 0.70f }, 3, 0, 0.50f, true, pn, rn);
        run_sampled_propose_case(false, { 0.25f, 0.55f, 0.70f }, 3, 0, 0.50f, true, pr, rr);
        check(pn.tokens.size() == 3 && pr.tokens.size() == 3, "progressive opt-in accepts p_top=0.70 (>= 0.65) at step 2 in both paths");
        check(pn.tokens == pr.tokens && rn == rr, "progressive opt-in 3-step nucleus and full-row match");
    }

    // Case 5: spec_decoder integration — progressive_conf is ignored when min_p_explicit=true or policy is repeatable.
    auto run_decoder_prepare = [](bool prog_conf, bool min_p_explicit, float min_p, bool repeatable) -> size_t {
        MockDraftBackend be(8u);
        be.enable_nucleus = true;
        be.step_p_top     = { 0.30f, 0.90f, 0.90f };

        nc::sampling_params sp;
        sp.temperature = 0.8f;
        sp.top_k       = 4;
        sp.top_p       = 1.0f;
        sp.min_p       = 0.0f;
        nc::sampler smp(8);
        smp.reset(sp, 9999ull);

        nc::draft_policy pol;
        pol.set_repeatable(repeatable);

        std::vector<int32_t> live = { 1, 2 };
        std::vector<uint8_t> end_mask(8, 0u);
        std::vector<int32_t> written;
        nc::decode_setup ds;
        ds.be             = &be;
        ds.seq            = 0;
        ds.smp            = &smp;
        ds.live           = &live;
        ds.end_mask       = end_mask.data();
        ds.prompt         = live.data();
        ds.n_prompt       = live.size();
        ds.max_new        = 4;
        ds.draft.mtp      = true;
        ds.draft.lookup   = false;
        ds.draft.window   = 4;
        ds.draft.n_min    = 0;
        ds.draft.min_p    = min_p;
        ds.draft.min_p_explicit   = min_p_explicit;
        ds.draft.progressive_conf = prog_conf;
        ds.policy         = &pol;
        ds.emit           = [](const std::string &) {};
        ds.wrote          = [&](int32_t id) { written.push_back(id); };

        nc::spec_decoder dec(ds);
        std::vector<float> first_row(8, 0.0f);
        first_row[0] = 3.0f;
        dec.begin(first_row.data());
        const auto & pl = dec.prepare();
        // pl.input has 1 pending token + k drafted tokens
        return pl.input.size() > 0 ? pl.input.size() - 1 : 0;
    };

    check(run_decoder_prepare(false, false, 0.50f, false) == 0, "spec_decoder default rejects step-0 p_top=0.30 < 0.50");
    check(run_decoder_prepare(true,  false, 0.50f, false) == 2, "spec_decoder progressive opt-in accepts step-0 p_top=0.30 >= 0.22");
    check(run_decoder_prepare(true,  true,  0.50f, false) == 0, "spec_decoder explicit min_p overrides progressive opt-in");
    check(run_decoder_prepare(true,  false, 0.50f, true)  == 0, "spec_decoder repeatable mode disables progressive opt-in");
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

void test_mtp_lockout_bounded_cooldown_and_recovery() {
    // Mixed lead+helper timings (e.g. RX 7900 XTX + Gorgon Halo): plain v1=13.0ms (~77 tok/s),
    // v2=15.0ms, v4=18.5ms, dstep=2.5ms. A hard-entropy stretch briefly dips mtp_tps below
    // 0.94 * plain_v and triggers lockout; once cooldown (16 plain rounds) expires, a 4-round
    // high-acceptance re-probe must unlock MTP and keep it active on the next segment.
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 13.0);
        pol.observe_verify(2, 15.0);
        pol.observe_verify(4, 18.5);
    }
    const float sp_low[2] = {0.40f, 0.35f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp_low, 1, 0, 1, 1, 2.5, 15.0);  // 1 tok / 17.5ms = 57.1 tok/s < 72.3 tok/s
    }
    check(pol.plan_mtp_ask(6, 0) == 0, "hard-entropy stretch should engage temporary MTP lockout");

    // Lockout holds during the 16-round cooldown.
    for (int i = 0; i < 15; ++i) {
        pol.observe_verify(1, 13.0);
    }
    check(pol.plan_mtp_ask(6, 0) == 0, "MTP lockout should hold before cooldown expires");

    // On round 16 of cooldown, re-probe opens instead of waiting 256 rounds.
    pol.observe_verify(1, 13.0);
    check(pol.plan_mtp_ask(6, 0) >= 1, "MTP re-probe must open once 16-round cooldown expires");

    // 4-round segment-2 coding burst (~95+ tok/s) unlocks MTP and refreshes EMA so it stays unlocked.
    const float sp_hi[3] = {0.92f, 0.88f, 0.84f};
    for (int i = 0; i < 4; ++i) {
        check(pol.plan_mtp_ask(6, 0) >= 1, "re-probe must stay open for full 4-round probe burst");
        pol.observe_mtp(sp_hi, 3, 2, 3, 3, 7.5, 18.5);  // 3 tok / 26.0ms = 115.4 tok/s
    }
    check(pol.plan_mtp_ask(6, 0) >= 2, "successful re-probe must unlock MTP with multi-token ask");
    // Must not immediately re-lock on the next normal round.
    pol.observe_mtp(sp_hi, 3, 2, 3, 3, 7.5, 18.5);
    check(pol.plan_mtp_ask(6, 0) >= 2, "unlocked MTP must stay active after recovery");
}

void test_mtp_lockout_backoff_on_unprofitable_hardware() {
    // Heavy CPU-offload timings where even 100%-accepted MTP loses to plain decode:
    // plain v1=40ms (25 tok/s), v2=95ms, dstep=15ms -> 2 tok / 110ms = 18.2 tok/s < 23.5 tok/s.
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 40.0);
        pol.observe_verify(2, 95.0);
    }
    const float sp[1] = {0.95f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp, 1, 1, 1, 1, 15.0, 95.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "unprofitable hardware should lock out MTP");

    // Expire initial 16-round cooldown, run 4-round re-probe that still loses -> backs off to 32 rounds.
    for (int i = 0; i < 16; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) >= 1, "initial cooldown expiry should allow re-probe");
    for (int i = 0; i < 4; ++i) {
        pol.observe_mtp(sp, 1, 1, 1, 1, 15.0, 95.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "failed re-probe must re-lock MTP");
    for (int i = 0; i < 24; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "backed-off 32-round cooldown must still hold at round 24");
    for (int i = 0; i < 8; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) >= 1, "backed-off 32-round cooldown should re-probe at round 32");
}

void test_mtp_outlier_spike_and_warmup_do_not_lockout() {
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 13.0);
        pol.observe_verify(2, 15.0);
        pol.observe_verify(4, 18.5);
    }
    const float sp[3] = {0.90f, 0.85f, 0.80f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp, 3, 2, 3, 3, 7.0, 18.5);
    }
    // Inject a warmup step (verify_ms=0) and a large transient latency spike (500ms).
    pol.observe_mtp(sp, 3, 0, 3, 3, 50.0, 0.0);
    pol.observe_mtp(sp, 3, 2, 3, 3, 7.0, 500.0);
    check(pol.plan_mtp_ask(6, 0) >= 2, "transient spike and warmup step must not falsely lock out MTP");

    // A short burst of 0-draft rounds while empirical mtp_tps is still profitable must tighten
    // burst depth to k=1 rather than silently returning 0 without engaging cooldown recovery.
    for (int i = 0; i < 6; ++i) {
        pol.observe_mtp(nullptr, 0, 0, 1, 3, 2.5, 13.0);
    }
    check(pol.plan_mtp_ask(6, 0) >= 1, "profitable MTP must tighten to k>=1 instead of silent 0-freeze");
}

}  // namespace

int main() {
    test_repeatable_ignores_timing_jitter();
    test_repeatable_still_responds_to_acceptance();
    test_default_mode_unchanged();
    test_sampled_mtp_confidence_boundaries();
    test_mtp_lockout_bounded_cooldown_and_recovery();
    test_mtp_lockout_backoff_on_unprofitable_hardware();
    test_mtp_outlier_spike_and_warmup_do_not_lockout();

    if (g_fail > 0) {
        std::fprintf(stderr, "nc_test_draft_policy: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_draft_policy: PASS\n");
    return 0;
}
