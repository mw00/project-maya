// tests/ds4_rsd_test.cpp - GPU-free unit tests for <think>-scoped Guarded RSD
// (all 4 safety layers, monotone coupling, beta=1.0 lossless limit, Radon-Nikodym drift budget,
//  mid-window </think> / DSML shutdown, and all hardened UTF-8 Syntax FSM corner cases).
#include "ds4_rsd.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace maya::ds4;
using namespace maya::kernels;

static int fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++fails; } \
} while (0)

static void write_txt(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary);
    f.write(s.data(), (std::streamsize) s.size());
}

static RsdVocab make_test_vocab(const fs::path& dir) {
    std::string tj = R"({
        "decoder": null,
        "added_tokens": [],
        "model": {
            "vocab": {
                "<｜end▁of▁sentence｜>": 0,
                "<｜User｜>": 1,
                "<｜Assistant｜>": 2,
                "<think>": 3,
                "</think>": 4,
                "｜DSML｜": 5,
                "<｜tool▁outputs▁end｜>": 6,
                "Ġthe": 7,
                "Ġlet": 8,
                "Ġwait": 9,
                "Ġ42": 10,
                "Ġ{": 11,
                "`": 12,
                "```": 13,
                "\"": 14,
                "'": 15,
                "'t": 16,
                "Ġdon": 17,
                "Ċ": 18,
                "Ġfoo_bar": 19,
                "Ġ(": 20,
                "Ġand": 21,
                "Ġcheck": 22,
                "Ġnext": 23,
                "Ġfirst": 24,
                "Ġwe": 25,
                "Ġshould": 26,
                "Ġsee": 27,
                "Ġthis": 28,
                "Ġnow": 29
            }
        }
    })";
    write_txt(dir / "tokenizer/tokenizer.json", tj);
    write_txt(dir / "tokenizer/token_type.json",
              "[3,4,4,4,4,4,4,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]");
    RsdVocab v;
    std::string warn;
    CHECK(v.load_from_pack(dir.string(), 30, -1, -1, &warn), "load test vocab");
    return v;
}

static VerifyRowDiag mk_diag(int pick, int top1, float pd, float pm, float qd, float ent, int rnk, float u) {
    VerifyRowDiag d;
    d.pick = pick; d.top1 = top1; d.p_draft = pd; d.p_max = pm; d.q_draft = qd;
    d.entropy = ent; d.rank = rnk; d.u_accept = u;
    d.log_ratio = std::log(std::max(pm, 1e-12f) / std::max(pd, 1e-12f));
    return d;
}

int main() {
    const fs::path tmp = fs::temp_directory_path() / "maya_rsd_unit_pack";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    RsdVocab v = make_test_vocab(tmp);

    // 1. Hardened Syntax FSM corner cases
    {
        auto feed_str = [](RsdSyntaxFsm& f, const std::string& s, bool strict = false) {
            f.feed_bytes(s.data(), s.size(), strict);
        };
        // 1a. English contractions don't / it's / users' do NOT open in_squote
        RsdSyntaxFsm f;
        feed_str(f, "We don't think it's the users' fault.");
        CHECK(!f.in_squote && !f.is_guarded(kRsdGuardsDefault), "English contractions stay unguarded");

        // 1b. Closing 'args' and 'users' ALWAYS close in_squote (no deadlock!)
        f.reset();
        feed_str(f, "check 'args' and 'users' ok");
        CHECK(!f.in_squote && !f.is_guarded(kRsdGuardsDefault), "'args' and 'users' close cleanly");

        // 1c. char c = 't' (prev_word_len == 0 before ') MUST enter in_squote and then close cleanly
        f.reset();
        feed_str(f, "char c = 't");
        CHECK(f.in_squote && f.is_guarded(kRsdGuardsDefault), "char c = 't enters in_squote");
        feed_str(f, "';");
        CHECK(!f.in_squote, "char c = 't'; closes cleanly");

        // 1d. Python f'hello' / r'\d+' / rb'abc' MUST enter in_squote!
        for (const char* py : {"f'hello", "r'\\d+", "b'bytes", "rb'raw"}) {
            f.reset();
            feed_str(f, py);
            CHECK(f.in_squote, (std::string("Python prefix enters in_squote: ") + py).c_str());
        }

        // 1e. Windows path "C:\\" backslash escape parity closes cleanly; "foo\"bar" stays open
        f.reset();
        feed_str(f, "path \"C:\\\\\" done");
        CHECK(!f.in_dquote, "\"C:\\\\\" closes cleanly");
        f.reset();
        feed_str(f, "str \"foo\\\"bar");
        CHECK(f.in_dquote, "\"foo\\\"bar stays open");

        // 1f. Double backticks ``code`` and nested markdown fences ```` wrapping ```
        f.reset();
        feed_str(f, "use ``a ` b`` now");
        CHECK(f.tick_delim_len == 0 && !f.is_guarded(kRsdGuardsDefault), "double backticks close cleanly");
        f.reset();
        feed_str(f, "````md\n```cpp\nint x = 'a';\n```\nstill inside");
        CHECK(f.fence_len == 4 && f.is_guarded(kRsdGuardsDefault), "nested ``` does NOT close 4-tick fence");
        feed_str(f, "\n````\noutside");
        CHECK(f.fence_len == 0 && !f.in_squote && !f.is_guarded(kRsdGuardsDefault), "4-tick fence closes cleanly with zero quote leak");

        // 1g. Cross-quote & inline-tick isolation: "it's a 'test", 'say "hi', `char c = '`
        f.reset();
        feed_str(f, "\"it's a 'test\" done");
        CHECK(!f.in_dquote && !f.in_squote, "single quotes inside double quotes do NOT leak");
        f.reset();
        feed_str(f, "'say \"hi' done");
        CHECK(!f.in_squote && !f.in_dquote, "double quote inside single quotes does NOT leak");
        f.reset();
        feed_str(f, "`char c = '` done");
        CHECK(f.tick_delim_len == 0 && !f.in_squote, "quote inside inline backtick does NOT leak");

        // 1h. 3-state triple-quote FSM: "foo""bar" != triple; split "" + " == triple; triple survives \n\n; single heals on \n\n
        f.reset();
        feed_str(f, "\"foo\"\"bar\" ok");
        CHECK(!f.in_dquote && !f.in_triple_dquote, "\"foo\"\"bar\" does NOT falsely enter triple quote");
        f.reset();
        feed_str(f, "\"\"");
        CHECK(f.consec_dquotes == 2 && f.is_guarded(kRsdGuardsDefault), "split \"\" pending is guarded");
        feed_str(f, "\"docstring\n\nline2");
        CHECK(f.in_triple_dquote && f.is_guarded(kRsdGuardsDefault), "triple quote survives blank line \\n\\n");
        feed_str(f, "\"\"\" done");
        CHECK(!f.in_triple_dquote && !f.in_dquote, "triple quote closes cleanly");
        f.reset();
        feed_str(f, "unmatched \"quote\n\nnew paragraph");
        CHECK(!f.in_dquote && !f.is_guarded(kRsdGuardsDefault), "unmatched single-line quote recovers at \\n\\n");

        // 1i. guard_mask == kRsdGuardSpecial (DS4_RSD_GUARDS=none) disables all syntax span checks!
        f.reset();
        feed_str(f, "```cpp\nint x = \"hello");
        CHECK(f.is_guarded(kRsdGuardsDefault), "default guards block inside fence");
        CHECK(!f.is_guarded(kRsdGuardSpecial), "guards=none disables fence/quote span checks");
    }

    // 2. Lossless identity at beta == 1.0 for both S1a and S1b (even when q=1.0 > p_max)
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};  // <User> the <Assistant> <think>
        for (RsdSampleMode sm : {RsdSampleMode::kS1a, RsdSampleMode::kS1b}) {
            RsdCfg cfg = rsd_preset("balanced");
            cfg.sample_mode = sm;
            cfg.sample_beta = 1.0f;
            RsdSeqState st;
            st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
            int drafts[2] = {9, 21};
            // Point draft q=1.0 > p_max=0.45, u_accept=0.46 > p_draft=0.45 -> lossless rejected; beta=1.0 MUST ALSO REJECT!
            VerifyRowDiag dg[2] = {
                mk_diag(22, 9, 0.45f, 0.45f, 1.0f, 1.4f, 0, 0.46f),
                mk_diag(21, 21, 0.80f, 0.80f, 1.0f, 0.5f, 0, 0.10f),
            };
            uint32_t rm = 0;
            int m = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st, nullptr, &rm);
            CHECK(m == 0 && rm == 0u, "beta=1.0 MUST be bit-identical lossless for S1a and S1b even when q=1>p_max");
        }
    }

    // 3. Monotone acceptance + Radon-Nikodym drift budget on --parallel point drafts (q=1.0) & d_k==top1 collapse guard
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        // S1a with q=1.0, p_d=0.20, p_max=0.25, beta=0.35 -> r_rn = min(ln(5), ln(1/0.35)=1.05) <= budget 1.8 -> NO DEADLOCK!
        RsdCfg cfg = rsd_preset("balanced");
        cfg.sample_mode = RsdSampleMode::kS1a;
        cfg.sample_beta = 0.35f;
        cfg.min_p = 0.10f;
        cfg.typ_eps = 0.20f;
        cfg.fly_ratio = 0.0f;
        RsdSeqState st;
        st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
        int drafts[2] = {9, 21};
        VerifyRowDiag dg[2] = {
            mk_diag(22, 22, 0.20f, 0.25f, 1.0f, 1.8f, 1, 0.40f),  // 0.40 * 0.35 * 1.0 = 0.14 < 0.20 -> accept!
            mk_diag(21, 21, 0.80f, 0.80f, 1.0f, 0.4f, 0, 0.10f),  // exact match follows -> m == 2!
        };
        uint32_t rm = 0;
        int m = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st, nullptr, &rm);
        CHECK(m == 2 && rm == 1u, "S1a on --parallel q=1.0 accepts without deadlock and chains slot 1");
        CHECK(st.drift_sum >= 0.15f && st.drift_sum <= 1.10f, "S1a Radon-Nikodym cost bounded by ln(1/beta)");

        // Mode S2 d_k == top1 (log_ratio==0) STILL charges >= max(ln(q/p), drift_min) -> prevents greedy collapse!
        RsdCfg c2 = rsd_preset("balanced");
        c2.sample_mode = RsdSampleMode::kS2;
        c2.drift_budget = 0.25f;
        c2.drift_min = 0.15f;
        RsdSeqState st2;
        st2.sync_to(v, prompt.data(), 4, 8, 1, c2);
        VerifyRowDiag dg_top1[1] = {mk_diag(22, 9, 0.45f, 0.45f, 0.45f, 1.4f, 0, 0.99f)};
        int d1[1] = {9};
        CHECK(rsd_extend(0, 1, d1, dg_top1, 1.0f, v, c2, st2) == 1, "first top1 relax allowed");
        CHECK(st2.drift_sum >= 0.149f, "top1 relax charged >= drift_min (0.15)");
        // Next step with exact anchor y pushes 0.0 (budget still 0.15; 0.15+0.15=0.30 > 0.25 -> blocked!)
        st2.consec_relaxed = 0;
        CHECK(rsd_extend(0, 1, d1, dg_top1, 1.0f, v, c2, st2) == 0, "second top1 relax blocked by drift_min budget");
    }

    // 4. Dual-side guard check (target wanted digit 42 or code_op { or </think> -> blocks prose draft "the"!)
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        RsdCfg cfg = rsd_preset("balanced");
        cfg.sample_mode = RsdSampleMode::kS2;
        for (int target_tok : {10, 11, 4, 5}) {  // 42, {, </think>, ｜DSML｜
            RsdSeqState st;
            st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
            int d_prose[1] = {7};  // harmless prose " the"
            VerifyRowDiag dg[1] = {mk_diag(target_tok, target_tok, 0.45f, 0.50f, 0.50f, 1.2f, 1, 0.10f)};
            CHECK(rsd_extend(0, 1, d_prose, dg, 1.0f, v, cfg, st) == 0,
                  "dual-side guard blocks prose draft when target wanted digit/op/close tag");
        }
    }

    // 5. Mid-window </think> and DSML instantly flip slots k+1..n-1 to 100% lossless!
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        RsdCfg cfg = rsd_preset("balanced");
        cfg.sample_mode = RsdSampleMode::kS2;
        for (int close_tok : {4, 5}) {  // </think> and ｜DSML｜
            RsdSeqState st;
            st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
            int drafts[2] = {close_tok, 9};
            // Slot 0 accepted losslessly (close_tok); slot 1 is a plausible prose mismatch -> MUST NOT relax!
            VerifyRowDiag dg[2] = {
                mk_diag(close_tok, close_tok, 0.90f, 0.90f, 0.90f, 0.3f, 0, 0.10f),
                mk_diag(22, 22, 0.45f, 0.50f, 0.50f, 1.2f, 1, 0.10f),
            };
            int m = rsd_extend(1, 2, drafts, dg, 1.0f, v, cfg, st);
            CHECK(m == 1 && !st.think.in_think && st.think.think_closed,
                  "mid-window </think> or DSML forces remaining window slots 100% lossless");
        }
    }

    // 6. EASD H_max cap & Non-degenerate Medusa Typical Acceptance
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        RsdCfg cfg = rsd_preset("conservative");
        cfg.sample_mode = RsdSampleMode::kS2;
        RsdSeqState st;
        st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
        int d1[1] = {9};
        // High entropy H=3.0 > H_max=2.5 -> rejected by EASD
        VerifyRowDiag dg_hi[1] = {mk_diag(22, 22, 0.40f, 0.45f, 0.50f, 3.0f, 1, 0.10f)};
        CHECK(rsd_extend(0, 1, d1, dg_hi, 1.0f, v, cfg, st) == 0, "EASD blocks H > H_max");
        // Low entropy H=0.1 -> typ_floor = min(0.30, 0.50*exp(-0.1)) = 0.30 > min_p=0.12!
        // p_d=0.25 >= 0.45*0.50=0.225 and >= min_p=0.12, BUT < typ_floor=0.30 -> Typical Acceptance actively blocks!
        VerifyRowDiag dg_lo[1] = {mk_diag(22, 22, 0.25f, 0.50f, 0.50f, 0.1f, 1, 0.10f)};
        CHECK(rsd_extend(0, 1, d1, dg_lo, 1.0f, v, cfg, st) == 0, "Typical Acceptance actively tightens low-entropy token");
    }

    // 7. Hybrid Target-Confirmed Lookahead: unlocks soft ratio when pick[k+1]==d[k+1], still blocked by syntax guards!
    {
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        RsdCfg cfg = rsd_preset("conservative");
        RsdSeqState st;
        st.sync_to(v, prompt.data(), 4, 8, 1, cfg);
        int drafts[2] = {9, 21};
        // p_d=0.05 fails single-token min_p=0.12, BUT pick[1]==d[1] AND p_d>=max(0.015, 0.05*0.50)=0.025 -> Hybrid accepts BOTH!
        VerifyRowDiag dg[2] = {
            mk_diag(22, 22, 0.05f, 0.50f, 0.50f, 1.5f, 2, 0.90f),
            mk_diag(21, 21, 0.85f, 0.85f, 0.85f, 0.4f, 0, 0.10f),
        };
        RsdStats sts;
        int m = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st, &sts);
        CHECK(m == 2 && sts.relaxed_fly == 1 && sts.relaxed_tok == 0, "Hybrid lookahead unlocks confirmed continuation");
        // Same lookahead when draft is digit 42 (tok 10) -> STILL BLOCKED by Layer 3 syntax guard!
        RsdSeqState st2;
        st2.sync_to(v, prompt.data(), 4, 8, 2, cfg);
        int d_dig[2] = {10, 21};
        CHECK(rsd_extend(0, 2, d_dig, dg, 1.0f, v, cfg, st2) == 0, "Hybrid lookahead STILL blocked on digit token");
    }

    // 8. Regression tests for backtick/quote transitions, lookahead drift cost, null drafts, and stats
    {
        auto feed_str = [](RsdSyntaxFsm& f, const std::string& s) { f.feed_bytes(s.data(), s.size(), false); };
        // Backtick inside quote: escaped backtick inside double quote closes cleanly
        RsdSyntaxFsm f;
        feed_str(f, "\"foo\\`\" done");
        CHECK(!f.in_dquote && !f.is_guarded(kRsdGuardsDefault), "backtick: \"foo\\`\" closes cleanly");
        // Backtick escape reset: empty "" followed by inline `x` followed by "hi" must NOT enter in_triple_dquote!
        f.reset();
        feed_str(f, "\"\"`x`\"hi\" ok");
        CHECK(!f.in_triple_dquote && !f.in_dquote, "backtick escape reset: \"\" `x` \"hi\" does NOT latch in_triple_dquote");
        // Backtick quote/word-length reset: inside triple quote, "" + ` + " must NOT prematurely exit triple quote!
        f.reset();
        feed_str(f, "\"\"\"a\"\"`\"b");
        CHECK(f.in_triple_dquote, "backtick state reset: \"\"\"a\"\"`\"b stays inside in_triple_dquote");
        feed_str(f, "\"\"\"");
        CHECK(!f.in_triple_dquote, "backtick state reset: triple quote closes on real \"\"\"");

        // Case A has_fly at T=1.0 charges 0.5 * r_raw_fly (blocks greedy collapse on q=0.85, p=0.25!)
        std::vector<int32_t> prompt = {1, 7, 2, 3};
        RsdCfg c = rsd_preset("conservative");
        RsdSeqState st;
        st.sync_to(v, prompt.data(), 4, 8, 1, c);
        int dr[2] = {9, 21};
        VerifyRowDiag dg[2] = {
            mk_diag(22, 9, 0.25f, 0.25f, 0.85f, 1.5f, 0, 0.90f),
            mk_diag(21, 21, 0.85f, 0.85f, 0.85f, 0.4f, 0, 0.10f),
        };
        RsdStats sts;
        CHECK(rsd_extend(0, 2, dr, dg, 1.0f, v, c, st, &sts) == 2 && sts.relaxed_fly == 1 && sts.unlocked == 1,
              "lookahead drift: Case A accepts and tracks unlocked==1");
        CHECK(st.drift_sum > 0.55f && st.drift_sum < 0.70f, "Case A charged 0.5 * ln(0.85/0.25) = 0.612 nats");

        // drafts == nullptr & out-of-range m_exact never crash or advance synced_pos
        RsdSeqState st_null;
        st_null.think.synced_pos = 10;
        CHECK(rsd_extend(99, 4, nullptr, dg, 1.0f, v, c, st_null) == 4 && st_null.think.synced_pos == 10,
              "drafts==nullptr clamps m_exact without deref");
    }

    // Expanded coverage: greedy T=0, CRLF recovery, NaN hardening, exact W-window eviction,
    // Case A/B min monotonicity, S1b monotone acceptance, max_consec/max_per_win, env/guard parser, sync_to/reinit.
    {
        // CRLF \r\n\r\n single-line quote recovery
        RsdSyntaxFsm f;
        const char* crlf = "\"unclosed\r\n\r\nprose"; f.feed_bytes(crlf, std::strlen(crlf), false);
        CHECK(!f.in_dquote && !f.is_guarded(kRsdGuardsDefault), "CRLF blank line heals unclosed single-line quote");
    }
    {
        // Greedy T=0 acceptance + Case A/B min(delta_a, delta_b) monotonicity + NaN hardening + exact W=1 eviction
        RsdCfg cfg = rsd_preset("balanced");
        cfg.sample_mode = RsdSampleMode::kS1a;
        cfg.sample_beta = 0.50f;
        cfg.drift_win = 1;
        cfg.drift_budget = 1.0f;
        cfg.max_consec = 2;
        cfg.max_per_win = 2;
        RsdSeqState st;
        st.think.in_think = true;
        int drafts[2] = {7, 8};  // " the", " let" (ordinary prose tokens in make_test_vocab)
        VerifyRowDiag dg[2] = {
            mk_diag(8, 8, 0.30f, 0.45f, 1.0f, 1.0f, 1, 0.0f),
            mk_diag(7, 7, 0.30f, 0.45f, 1.0f, 1.0f, 1, 0.0f),
        };
        RsdStats stats{};
        int m0 = rsd_extend(0, 2, drafts, dg, 0.0f, v, cfg, st, &stats);
        CHECK(m0 == 2, "greedy T=0 accepts 2 tokens with exact W=1 eviction");

        // Case A/B min monotonicity: S1a q_d=1.0, p_max=0.20, p_d=0.12, H=1.5 (typ_floor=0.089 <= 0.12)
        // delta_B = -ln(0.50) = 0.693 <= 0.80 < delta_A = 0.5*ln(1/0.12) = 1.060
        st.clear_drift();
        cfg.drift_budget = 0.80f;
        dg[0] = mk_diag(8, 8, 0.12f, 0.20f, 1.0f, 1.5f, 1, 0.10f);
        dg[1] = mk_diag(8, 8, 0.60f, 0.60f, 0.60f, 0.8f, 0, 0.10f);  // pick==draft[1]=8 -> triggers has_fly=true!
        int m_mono = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st, &stats);
        CHECK(m_mono == 2, "Case A/B min(delta_a, delta_b) picks lower Case B drift (0.693 <= 0.80)");

        // NaN rejection
        st.clear_drift();
        dg[0].entropy = std::numeric_limits<float>::quiet_NaN();
        int m_nan = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st, &stats);
        CHECK(m_nan == 0 && std::isfinite(st.drift_sum), "NaN entropy safely rejected without poisoning drift_sum");
    }
    {
        // S1b monotone acceptance + max_consec / max_per_win caps
        RsdCfg cfg = rsd_preset("balanced");
        cfg.sample_mode = RsdSampleMode::kS1b;
        cfg.sample_beta = 0.35f;
        cfg.fly_ratio = 0.0f;
        cfg.max_consec = 1;
        cfg.max_per_win = 1;
        RsdSeqState st;
        st.think.in_think = true;
        int drafts[2] = {7, 8};  // " the", " let"
        VerifyRowDiag dg[2] = {
            mk_diag(8, 8, 0.30f, 0.50f, 0.80f, 1.0f, 1, 0.50f),
            mk_diag(7, 7, 0.30f, 0.50f, 0.80f, 1.0f, 1, 0.50f),
        };
        int m1 = rsd_extend(0, 2, drafts, dg, 1.0f, v, cfg, st);
        CHECK(m1 == 1, "S1b accepts slot 0 and max_consec=1 stops before slot 1");
    }
    {
        // rsd_parse_guards + rsd_parse_env clamping & special lock
        uint16_t gm = kRsdGuardsDefault;
        bool sqs = false;
        rsd_parse_guards("none", gm, sqs);
        CHECK(gm == kRsdGuardSpecial && !sqs, "guards=none keeps kRsdGuardSpecial locked");
        rsd_parse_guards("default,+squote_strict,-ident", gm, sqs);
        CHECK(sqs && (gm & kRsdGuardSQuote) && !(gm & kRsdGuardIdent) && (gm & kRsdGuardSpecial), "guards diff modifiers work");
        auto dummy_env = [](const char* k) -> const char* {
            if (std::strcmp(k, "DS4_RSD_TOPK") == 0) return "999";
            if (std::strcmp(k, "DS4_RSD_SAMPLE_BETA") == 0) return "0.0";
            if (std::strcmp(k, "DS4_RSD_ALPHA") == 0) return "nan";
            if (std::strcmp(k, "DS4_RSD_DRIFT_WIN") == 0) return "200";
            return nullptr;
        };
        RsdCfg pc = rsd_parse_env("balanced", dummy_env);
        CHECK(pc.enabled && pc.topk == 64 && pc.sample_beta >= 1e-4f && std::isfinite(pc.alpha) && pc.drift_win == 64,
              "rsd_parse_env clamps domains and ignores NaN");
    }
    {
        // RsdSeqState::sync_to / reinit epoch transitions & null toks guard
        RsdCfg cfg = rsd_preset("balanced");
        RsdSeqState st;
        int32_t toks[4] = {3, 7, 8, 4};  // <think> " the" " let" </think>
        st.sync_to(v, toks, 2, 8, 1, cfg);
        CHECK(st.think.in_think && st.think.synced_pos == 3, "sync_to enters <think>");
        st.sync_to(v, toks, 3, 4, 1, cfg);  // anchor = </think>
        CHECK(!st.think.in_think, "sync_to closes on </think>");
        st.sync_to(v, nullptr, 3, 7, 1, cfg);  // null toks incremental catchup safe
        CHECK(!st.think.in_think, "sync_to handles null toks safely");
        st.sync_to(v, toks, 2, 8, 2, cfg);  // epoch bump triggers full reinit back into <think>
        CHECK(st.think.in_think && st.think.synced_epoch == 2, "epoch bump triggers clean reinit");
    }

    fs::remove_all(tmp, ec);
    if (fails == 0) {
        std::printf("ds4_rsd_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_rsd_test: %d FAILURES\n", fails);
    return 1;
}
