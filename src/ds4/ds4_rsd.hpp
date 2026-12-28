// src/ds4/ds4_rsd.hpp - Opt-in <think>-scoped Guarded Relaxed Speculative Decoding.
//
// Pure-host C++ decision engine + hardened UTF-8 syntax FSM + Radon-Nikodym drift budget, operating on
// compact GPU-side VerifyRowDiag (36 B/row) with zero 517 KB D2H logits copies. 100% GPU-free unit-testable.
//
// Four stacked safety layers:
//   Layer 1: Unified KMAX=64 GPU VerifyRowDiag + rank cap + EASD H_max + non-degenerate Medusa Typical
//            Acceptance + monotone Philox u_accept coupling (S1a / interpolated S1b / S2; beta=1 == lossless).
//   Layer 2: Canonical epoch-gated 2-pass <think> context gate with interleaved tool-output reset and
//            one-way mid-window shutdown on </think>, DSML, tool_call, <｜answer｜>, turn delims, and EOS.
//   Layer 3: Configurable intra-<think> UTF-8 syntax & token-class FSM (nested fences, single/double ticks,
//            isolated single/double/triple quotes, Python prefix + contraction-aware apostrophe rule,
//            backslash escape parity, \n\n single-line recovery, dual-side d_k + top1/pick check).
//   Layer 4: Consecutive/per-window cap + sliding-window mode-exact Radon-Nikodym drift budget with
//            positive floor delta_min (blocking both greedy collapse at T=1.0 and --parallel q=1 deadlock).
#pragma once

#include "ds4_rsd_vocab.hpp"
#include "maya/kernels/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace maya::ds4 {

enum class RsdSampleMode : uint8_t {
    kS1a = 0,  // Pure fuzzy ratio: u * beta * q < p
    kS1b = 1,  // Lossless-limit mode-interpolated: q_eff = min(q, p_max) + beta * max(0, q - p_max)
    kS2  = 2,  // Deterministic plausibility (protected by unclipped Radon-Nikodym drift budget)
};

struct RsdCfg {
    bool          enabled = false;                // Default OFF (100% strict lossless)
    float         alpha = 0.45f;                  // Min ratio p_t(d) / p_max
    float         min_p = 0.12f;                  // Min absolute target probability p_min
    float         typ_eps = 0.30f;                // Medusa Typical Acceptance eps (> min_p to stay active!)
    float         typ_delta = 0.50f;              // Medusa Typical Acceptance delta (> min_p)
    float         max_entropy = 2.5f;             // EASD high-entropy safety cap H_max (nats)
    int           topk = 8;                       // Max 0-based rank (< topk)
    RsdSampleMode sample_mode = RsdSampleMode::kS1b;
    float         sample_beta = 0.50f;            // Clamped to (0, 1]; 1.0 == bit-identical lossless for S1a/S1b
    float         fly_ratio = 0.05f;              // Target-confirmed lookahead (pick[k+1]==d[k+1]) ratio p_d/p_max (<=0 off)
    float         fly_min_p = 0.015f;             // Target-confirmed lookahead absolute prob floor p_d >= fly_min_p
    int           max_consec = 1;                 // Max consecutive relaxed tokens
    int           max_per_win = 1;                // Max relaxed tokens per verify window
    float         drift_budget = 2.2f;            // Max cumulative Radon-Nikodym nats over drift_win tokens
    float         drift_min = 0.15f;              // Positive per-event floor (prevents d_k==top1 greedy collapse)
    int           drift_win = 32;                 // Sliding window length (clamped 1..64)
    uint16_t      guard_mask = kRsdGuardsDefault; // Always OR'd with kRsdGuardSpecial
    bool          squote_strict = false;          // Disable English contraction exception on '
    int           think_open_override = -1;
    int           think_end_override = -1;
    bool          stats = false;                  // Periodic stderr telemetry (DS4_RSD_STATS=1)
};

struct RsdStats {
    uint64_t windows = 0;
    uint64_t think_windows = 0;
    uint64_t think_drafts = 0;
    uint64_t exact_kept = 0;
    uint64_t relaxed = 0;
    uint64_t relaxed_fly = 0;
    uint64_t relaxed_tok = 0;
    uint64_t unlocked = 0;
    uint64_t blk_span = 0;
    uint64_t blk_tokflag = 0;
    uint64_t blk_entropy = 0;
    uint64_t blk_rank = 0;
    uint64_t blk_prob = 0;
    uint64_t blk_sample = 0;
    uint64_t blk_budget = 0;
    uint64_t blk_consec = 0;
    double   sum_drift = 0.0;
};

inline void rsd_parse_guards(const char* spec, uint16_t& mask, bool& squote_strict) {
    if (spec == nullptr || spec[0] == '\0') {
        mask |= kRsdGuardSpecial;
        return;
    }
    std::string s(spec);
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        // Trim whitespace
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
        if (!tok.empty()) {
            std::string lo = RsdVocab::ascii_lower(tok);
            if (lo == "all") {
                mask = kRsdGuardsDefault | kRsdGuardSoftPunct;
                squote_strict = false;
            } else if (lo == "default") {
                mask = kRsdGuardsDefault;
                squote_strict = false;
            } else if (lo == "none") {
                mask = kRsdGuardSpecial;  // special is ALWAYS locked ON!
                squote_strict = false;
            } else if (lo == "squote_strict" || lo == "+squote_strict") {
                mask |= kRsdGuardSQuote;
                squote_strict = true;
            } else if (lo == "-squote_strict") {
                squote_strict = false;
            } else {
                bool add = true;
                if (lo[0] == '+') { add = true; lo.erase(lo.begin()); }
                else if (lo[0] == '-') { add = false; lo.erase(lo.begin()); }
                uint16_t bit = 0;
                if (lo == "fence") bit = kRsdGuardFence;
                else if (lo == "tick") bit = kRsdGuardTick;
                else if (lo == "dquote") bit = kRsdGuardDQuote;
                else if (lo == "squote") bit = kRsdGuardSQuote;
                else if (lo == "digit") bit = kRsdGuardDigit;
                else if (lo == "code_op") bit = kRsdGuardCodeOp;
                else if (lo == "soft_punct") bit = kRsdGuardSoftPunct;
                else if (lo == "ident") bit = kRsdGuardIdent;
                if (bit != 0) {
                    if (add) mask |= bit;
                    else mask &= (uint16_t) ~bit;
                }
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    mask |= kRsdGuardSpecial;  // non-disableable invariant
}

inline RsdCfg rsd_preset(const std::string& mode_in) {
    RsdCfg c;
    const std::string m = RsdVocab::ascii_lower(mode_in);
    if (m.empty() || m == "0" || m == "off" || m == "false") {
        c.enabled = false;
        return c;
    }
    c.enabled = true;
    if (m == "conservative" || m == "1" || m == "cons") {
        c.alpha = 0.45f; c.min_p = 0.12f; c.typ_eps = 0.30f; c.typ_delta = 0.50f;
        c.max_entropy = 2.5f; c.topk = 8; c.sample_mode = RsdSampleMode::kS1b;
        c.sample_beta = 0.50f; c.fly_ratio = 0.05f; c.fly_min_p = 0.015f; c.max_consec = 1; c.max_per_win = 1;
        c.drift_budget = 2.2f; c.drift_min = 0.15f; c.drift_win = 32;
        c.guard_mask = kRsdGuardsDefault;
    } else if (m == "balanced" || m == "2" || m == "bal") {
        c.alpha = 0.30f; c.min_p = 0.08f; c.typ_eps = 0.22f; c.typ_delta = 0.40f;
        c.max_entropy = 2.8f; c.topk = 8; c.sample_mode = RsdSampleMode::kS1b;
        c.sample_beta = 0.35f; c.fly_ratio = 0.03f; c.fly_min_p = 0.010f; c.max_consec = 1; c.max_per_win = 2;
        c.drift_budget = 2.8f; c.drift_min = 0.15f; c.drift_win = 32;
        c.guard_mask = kRsdGuardsDefault;
    } else if (m == "aggressive" || m == "3" || m == "plus") {
        c.alpha = 0.22f; c.min_p = 0.06f; c.typ_eps = 0.18f; c.typ_delta = 0.35f;
        c.max_entropy = 3.0f; c.topk = 8; c.sample_mode = RsdSampleMode::kS1b;
        c.sample_beta = 0.25f; c.fly_ratio = 0.02f; c.fly_min_p = 0.005f; c.max_consec = 1; c.max_per_win = 2;
        c.drift_budget = 3.2f; c.drift_min = 0.15f; c.drift_win = 32;
        c.guard_mask = kRsdGuardsDefault;
    } else if (m == "custom" || m == "on") {
        c.alpha = 0.45f; c.min_p = 0.12f; c.typ_eps = 0.30f; c.typ_delta = 0.50f;
        c.max_entropy = 2.5f; c.topk = 8; c.sample_mode = RsdSampleMode::kS1b;
        c.sample_beta = 0.50f; c.fly_ratio = 0.05f; c.fly_min_p = 0.015f; c.max_consec = 1; c.max_per_win = 1;
        c.drift_budget = 2.2f; c.drift_min = 0.15f; c.drift_win = 32;
        c.guard_mask = kRsdGuardsDefault;
    } else {
        std::fprintf(stderr, "ds4 rsd: unknown --rsd-think / DS4_RSD_THINK mode '%s' (keeping off)\n", mode_in.c_str());
        c.enabled = false;
    }
    return c;
}

inline RsdCfg rsd_parse_env(const char* mode_cli, const char* (*env_fn)(const char*)) {
    const char* ms = (mode_cli != nullptr && mode_cli[0] != '\0') ? mode_cli : env_fn("DS4_RSD_THINK");
    RsdCfg c = rsd_preset(ms != nullptr ? ms : "");
    if (!c.enabled) return c;
    auto fenv = [&](const char* k, float& dst) {
        if (const char* v = env_fn(k); v != nullptr && v[0] != '\0') {
            const float x = (float) std::atof(v);
            if (std::isfinite(x)) dst = x;
        }
    };
    auto ienv = [&](const char* k, int& dst) {
        if (const char* v = env_fn(k); v != nullptr && v[0] != '\0') dst = std::atoi(v);
    };
    fenv("DS4_RSD_ALPHA", c.alpha);
    fenv("DS4_RSD_MIN_P", c.min_p);
    fenv("DS4_RSD_TYPICAL_EPS", c.typ_eps);
    fenv("DS4_RSD_TYPICAL_DELTA", c.typ_delta);
    fenv("DS4_RSD_MAX_ENTROPY", c.max_entropy);
    ienv("DS4_RSD_TOPK", c.topk);
    fenv("DS4_RSD_SAMPLE_BETA", c.sample_beta);
    fenv("DS4_RSD_FLY_RATIO", c.fly_ratio);
    fenv("DS4_RSD_FLY_MIN_P", c.fly_min_p);
    ienv("DS4_RSD_MAX_CONSEC", c.max_consec);
    ienv("DS4_RSD_MAX_PER_WIN", c.max_per_win);
    fenv("DS4_RSD_DRIFT_BUDGET", c.drift_budget);
    fenv("DS4_RSD_DRIFT_MIN", c.drift_min);
    ienv("DS4_RSD_DRIFT_WIN", c.drift_win);
    ienv("DS4_RSD_THINK_OPEN", c.think_open_override);
    ienv("DS4_RSD_THINK_END", c.think_end_override);
    if (const char* sm = env_fn("DS4_RSD_SAMPLE_MODE"); sm != nullptr && sm[0] != '\0') {
        const std::string lo = RsdVocab::ascii_lower(sm);
        if (lo == "s1a") c.sample_mode = RsdSampleMode::kS1a;
        else if (lo == "s1b") c.sample_mode = RsdSampleMode::kS1b;
        else if (lo == "s2") c.sample_mode = RsdSampleMode::kS2;
    }
    if (const char* g = env_fn("DS4_RSD_GUARDS"); g != nullptr && g[0] != '\0')
        rsd_parse_guards(g, c.guard_mask, c.squote_strict);
    if (const char* st = env_fn("DS4_RSD_STATS"); st != nullptr && std::atoi(st) != 0) c.stats = true;

    // Sanitize numeric domains (zero div-by-zero / NaN / OOB risk)
    c.sample_beta = std::max(1e-4f, std::min(1.0f, c.sample_beta));
    c.alpha = std::max(0.0f, std::min(1.0f, c.alpha));
    c.min_p = std::max(0.0f, std::min(1.0f, c.min_p));
    c.typ_eps = std::max(0.0f, std::min(1.0f, c.typ_eps));
    c.typ_delta = std::max(0.0f, c.typ_delta);
    c.max_entropy = std::max(0.0f, c.max_entropy);
    c.topk = std::max(0, std::min(64, c.topk));
    c.fly_ratio = (c.fly_ratio > 0.0f) ? std::min(1.0f, c.fly_ratio) : 0.0f;
    c.fly_min_p = std::max(0.0f, std::min(1.0f, c.fly_min_p));
    c.drift_budget = std::max(0.0f, c.drift_budget);
    c.drift_min = std::max(0.0f, c.drift_min);
    c.drift_win = std::max(1, std::min(64, c.drift_win));
    c.max_consec = std::max(1, c.max_consec);
    c.max_per_win = std::max(1, c.max_per_win);
    c.guard_mask |= kRsdGuardSpecial;
    return c;
}

// Hardened Layer-3 UTF-8 syntax FSM.
struct RsdSyntaxFsm {
    uint8_t fence_len = 0;          // 0 = outside fence; >= 3 = opening backtick run length
    uint8_t tick_delim_len = 0;     // 0 = none; 1 = `...`; 2 = ``...``
    uint8_t consec_backticks = 0;   // pending backtick run across token boundaries
    bool    in_dquote = false;
    bool    in_squote = false;
    bool    in_triple_dquote = false;
    bool    in_triple_squote = false;
    uint8_t consec_dquotes = 0;
    uint8_t consec_squotes = 0;
    bool    escaped = false;
    bool    prev_nl = false;
    uint8_t prev_word_len = 0;      // clamped 0..3 ASCII letters immediately before current byte
    char    prev2[2] = {0, 0};      // last 2 ASCII letters of current word

    void reset() { *this = RsdSyntaxFsm{}; }

    void clear_inner_on_fence() {
        in_dquote = in_squote = false;
        in_triple_dquote = in_triple_squote = false;
        tick_delim_len = 0;
        consec_dquotes = consec_squotes = 0;
        escaped = false;
    }

    void flush_backticks() {
        const uint8_t k = consec_backticks;
        if (k == 0) return;
        consec_backticks = 0;
        if (fence_len == 0 && k >= 3) {
            fence_len = k;
            clear_inner_on_fence();
        } else if (fence_len > 0 && k >= fence_len) {
            fence_len = 0;
            clear_inner_on_fence();
        } else if (fence_len == 0 && (k == 1 || k == 2)) {
            if (!(in_dquote || in_triple_dquote || in_squote || in_triple_squote)) {
                if (tick_delim_len == 0) tick_delim_len = k;
                else if (tick_delim_len == k) tick_delim_len = 0;
            }
        }
    }

    bool is_guarded(uint16_t guard_mask) const {
        if ((guard_mask & kRsdGuardFence) && (fence_len > 0 || consec_backticks >= 3)) return true;
        if ((guard_mask & kRsdGuardTick) && (tick_delim_len > 0 || consec_backticks > 0)) return true;
        if ((guard_mask & kRsdGuardDQuote) && (in_dquote || in_triple_dquote || consec_dquotes == 2)) return true;
        if ((guard_mask & kRsdGuardSQuote) && (in_squote || in_triple_squote || consec_squotes == 2)) return true;
        return false;
    }

    static inline bool is_ascii_alpha(unsigned char b) {
        return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z');
    }
    static inline bool is_ascii_alnum(unsigned char b) {
        return is_ascii_alpha(b) || (b >= '0' && b <= '9');
    }
    static inline char to_lo(char c) { return (c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : c; }

    bool is_python_prefix() const {
        if (prev_word_len == 1) {
            const char c = to_lo(prev2[1]);
            return c == 'f' || c == 'r' || c == 'b' || c == 'u';
        }
        if (prev_word_len == 2) {
            const char a = to_lo(prev2[0]), b = to_lo(prev2[1]);
            return (a == 'f' && b == 'r') || (a == 'r' && b == 'f') ||
                   (a == 'b' && b == 'r') || (a == 'r' && b == 'b');
        }
        return false;
    }

    bool is_english_contraction(const char* data, size_t len, size_t idx, bool squote_strict) const {
        if (squote_strict || consec_squotes != 0 || prev_word_len < 1) return false;
        if (is_python_prefix()) return false;
        const size_t rem_len = (idx + 1 < len) ? (len - (idx + 1)) : 0;
        const char* rem = data + idx + 1;
        // Plural possessive: word_len >= 2 ending in 's'/'S' followed by non-alnum or end-of-token
        if (prev_word_len >= 2 && to_lo(prev2[1]) == 's') {
            if (rem_len == 0 || !is_ascii_alnum((unsigned char) rem[0])) return true;
        }
        static constexpr const char* kSuf[7] = {"re", "ve", "ll", "s", "t", "d", "m"};
        for (const char* suf : kSuf) {
            const size_t sl = std::strlen(suf);
            if (rem_len >= sl) {
                bool eq = true;
                for (size_t j = 0; j < sl; ++j) {
                    if (to_lo(rem[j]) != suf[j]) { eq = false; break; }
                }
                if (eq && (rem_len == sl || !is_ascii_alnum((unsigned char) rem[sl]))) return true;
            }
        }
        return false;
    }

    void feed_bytes(const char* data, size_t len, bool squote_strict) {
        for (size_t i = 0; i < len; ++i) {
            const unsigned char b = (unsigned char) data[i];
            if (b == '`') {
                if (consec_backticks < 16) ++consec_backticks;
                prev_nl = false;
                escaped = false;
                consec_dquotes = 0;
                consec_squotes = 0;
                prev_word_len = 0;
                prev2[0] = prev2[1] = 0;
                continue;
            }
            if (consec_backticks > 0) flush_backticks();

            const bool is_nl = (b == '\n');
            const bool blank = is_nl && prev_nl;
            if (b != '\r') prev_nl = is_nl;

            // Inside fenced code block: track ONLY backticks
            if (fence_len > 0) continue;
            // Inside inline backticks: track ONLY backticks and \n\n
            if (tick_delim_len > 0) {
                if (blank) tick_delim_len = 0;
                continue;
            }

            if (blank) {
                in_dquote = false;
                in_squote = false;
                consec_dquotes = 0;
                consec_squotes = 0;
                escaped = false;
            }

            // Inside double or triple double quotes (symmetrically isolated from ' and inline `)
            if (in_dquote || in_triple_dquote) {
                if (b == '\\') {
                    escaped = !escaped;
                    consec_dquotes = 0;
                } else if (b == '"' && !escaped) {
                    if (in_triple_dquote) {
                        if (++consec_dquotes >= 3) { in_triple_dquote = false; consec_dquotes = 0; }
                    } else {
                        if (consec_dquotes == 1) { in_dquote = false; consec_dquotes = 2; }
                        else { in_dquote = false; consec_dquotes = 0; }
                    }
                } else {
                    escaped = false;
                    consec_dquotes = 0;
                }
                prev_word_len = 0;
                continue;
            }

            // Inside single or triple single quotes (symmetrically isolated from " and inline `)
            if (in_squote || in_triple_squote) {
                if (b == '\\') {
                    escaped = !escaped;
                    consec_squotes = 0;
                } else if (b == '\'' && !escaped) {
                    if (in_triple_squote) {
                        if (++consec_squotes >= 3) { in_triple_squote = false; consec_squotes = 0; }
                    } else {
                        if (consec_squotes == 1) { in_squote = false; consec_squotes = 2; }
                        else { in_squote = false; consec_squotes = 0; }
                    }
                } else {
                    escaped = false;
                    consec_squotes = 0;
                }
                prev_word_len = 0;
                continue;
            }

            // Outside any quote span:
            if (b == '"') {
                consec_squotes = 0;
                if (consec_dquotes == 2) { in_triple_dquote = true; consec_dquotes = 0; }
                else { in_dquote = true; consec_dquotes = 1; }
                escaped = false;
                prev_word_len = 0;
            } else if (b == '\'') {
                consec_dquotes = 0;
                if (consec_squotes == 2) {
                    in_triple_squote = true;
                    consec_squotes = 0;
                } else if (!is_english_contraction(data, len, i, squote_strict)) {
                    in_squote = true;
                    consec_squotes = 1;
                }
                escaped = false;
                prev_word_len = 0;
            } else {
                consec_dquotes = 0;
                consec_squotes = 0;
                escaped = false;
                if (is_ascii_alpha(b)) {
                    if (prev_word_len < 3) ++prev_word_len;
                    prev2[0] = prev2[1];
                    prev2[1] = (char) b;
                } else {
                    prev_word_len = 0;
                    prev2[0] = prev2[1] = 0;
                }
            }
        }
    }
};

struct RsdSeqState {
    ThinkState   think;
    RsdSyntaxFsm fsm;
    std::array<float, 64> drift_ring = {};
    int          drift_pos = 0;
    float        drift_sum = 0.0f;
    int          consec_relaxed = 0;

    void clear_drift() {
        drift_ring.fill(0.0f);
        drift_pos = 0;
        drift_sum = 0.0f;
        consec_relaxed = 0;
    }

    void push_drift(float cost, int win) {
        const int w = std::max(1, std::min(64, win));
        if (drift_pos >= w) drift_pos = 0;
        drift_ring[(size_t) drift_pos] = cost;
        drift_pos = (drift_pos + 1) % w;
        float s = 0.0f;
        for (int i = 0; i < w; ++i) s += drift_ring[(size_t) i];
        drift_sum = s;
    }

    void advance_token(const RsdVocab& v, int tok, bool allow_prompt_tool_reset, bool squote_strict) {
        const bool was_in = think.in_think;
        think.step_token(v, tok, allow_prompt_tool_reset);
        if (!was_in && think.in_think) {
            fsm.reset();  // fresh <think> block starts with clean syntax state
        } else if (think.in_think) {
            size_t len = 0;
            const char* p = v.token_data(tok, len);
            if (len > 0) fsm.feed_bytes(p, len, squote_strict);
        } else if (was_in && !think.in_think) {
            fsm.reset();
        }
    }

    // Exact 2-pass forward-consistent re-init over toks[0 .. p0 - 1].
    void reinit(const RsdVocab& v, const int32_t* toks, int64_t p0, uint64_t epoch, bool squote_strict) {
        think.reset_turn();
        fsm.reset();
        clear_drift();
        think.synced_pos = p0;
        think.synced_epoch = epoch;
        if (!v.ok || toks == nullptr || p0 <= 0) return;
        int64_t turn_start = 0;
        for (int64_t i = p0 - 1; i >= 0; --i) {
            const int t = toks[i];
            if (t >= 0 && t < v.vocab_size &&
                (v.role[(size_t) t] & (kRsdRoleTurnDelim | kRsdRoleToolOutEnd))) {
                turn_start = i + 1;
                break;
            }
        }
        for (int64_t i = turn_start; i < p0; ++i) {
            advance_token(v, toks[i], true, squote_strict);
        }
        think.tail_utf8.clear();
    }

    // Canonical sync against pre-window p0 + lossless anchor y (pushes 0.0 drift + resets consec_relaxed!).
    void sync_to(const RsdVocab& v, const int32_t* toks, int64_t p0, int y, uint64_t epoch, const RsdCfg& cfg) {
        if (think.synced_pos < 0 || p0 < think.synced_pos || think.synced_epoch != epoch) {
            reinit(v, toks, p0, epoch, cfg.squote_strict);
        } else {
            if (toks != nullptr) {
                for (int64_t i = think.synced_pos; i < p0; ++i) {
                    advance_token(v, toks[i], false, cfg.squote_strict);
                    push_drift(0.0f, cfg.drift_win);
                    consec_relaxed = 0;
                }
            }
            think.synced_pos = p0;
        }
        advance_token(v, y, false, cfg.squote_strict);
        push_drift(0.0f, cfg.drift_win);
        consec_relaxed = 0;
        think.synced_pos = p0 + 1;
    }
};

// Pure-host verify extension: takes exact lossless `m_exact`, evaluates slots m_exact..n-1 on a stack copy
// `tmp = state`, commits ONLY [0 .. m_final - 1] back into `state`, and returns `m_final >= m_exact`.
inline int rsd_extend(int m_exact, int n, const int* drafts, const maya::kernels::VerifyRowDiag* diag,
                      float temperature, const RsdVocab& vocab, const RsdCfg& cfg, RsdSeqState& state,
                      RsdStats* stats = nullptr, uint32_t* relaxed_mask = nullptr) {
    if (relaxed_mask != nullptr) *relaxed_mask = 0u;
    if (stats != nullptr) ++stats->windows;
    m_exact = std::max(0, std::min(m_exact, std::max(0, n)));
    if (!cfg.enabled || !vocab.ok || drafts == nullptr || diag == nullptr || n <= 0) {
        // Still advance think/fsm state over exact accepted drafts when valid
        if (drafts != nullptr) {
            for (int k = 0; k < m_exact; ++k) {
                state.advance_token(vocab, drafts[k], false, cfg.squote_strict);
                state.push_drift(0.0f, cfg.drift_win);
                state.consec_relaxed = 0;
            }
            state.think.synced_pos += m_exact;
        }
        return m_exact;
    }

    const uint16_t gmask = (uint16_t) (cfg.guard_mask | kRsdGuardSpecial);
    const double beta = (double) std::max(1e-4f, std::min(1.0f, cfg.sample_beta));
    RsdSeqState tmp = state;

    // Advance scratch state over exact lossless accepted prefix [0 .. m_exact - 1]
    for (int k = 0; k < m_exact && k < n; ++k) {
        tmp.advance_token(vocab, drafts[k], false, cfg.squote_strict);
        tmp.push_drift(0.0f, cfg.drift_win);
        tmp.consec_relaxed = 0;
    }
    if (stats != nullptr) {
        if (state.think.in_think || tmp.think.in_think) {
            ++stats->think_windows;
            stats->think_drafts += (uint64_t) n;
            stats->exact_kept += (uint64_t) m_exact;
        }
    }

    int m = m_exact;
    int win_relaxed = 0;
    uint32_t rmask = 0u;

    while (m < n) {
        const int d_k = drafts[m];
        const maya::kernels::VerifyRowDiag& dg = diag[m];
        if (dg.pick == d_k) {
            // Subsequent exact lossless match unlocked after an earlier relaxed token in the same window!
            tmp.advance_token(vocab, d_k, false, cfg.squote_strict);
            tmp.push_drift(0.0f, cfg.drift_win);
            tmp.consec_relaxed = 0;
            if (stats != nullptr) ++stats->unlocked;
            ++m;
            continue;
        }

        // Layer 2: strictly inside <think> only!
        if (!tmp.think.in_think) break;

        // Layer 2 mid-window hard-close check on BOTH draft d_k AND target top1 / exact pick
        auto is_close_tok = [&](int id) -> bool {
            if (id < 0 || id >= vocab.vocab_size) return true;
            return (vocab.role[(size_t) id] & (kRsdRoleThinkClose | kRsdRoleLiveClose | kRsdRoleTurnDelim)) != 0;
        };
        if (is_close_tok(d_k) || is_close_tok(dg.top1) || is_close_tok(dg.pick)) {
            if (stats != nullptr) ++stats->blk_tokflag;
            break;
        }

        // Layer 3: syntax span check (gated by cfg.guard_mask) + dual-side token-class check
        if (tmp.fsm.is_guarded(gmask)) {
            if (stats != nullptr) ++stats->blk_span;
            break;
        }
        auto tok_flag = [&](int id) -> uint16_t {
            if (id < 0 || id >= vocab.vocab_size) return kRsdGuardSpecial;
            return (uint16_t) (vocab.flags[(size_t) id] & gmask);
        };
        if ((tok_flag(d_k) | tok_flag(dg.top1) | tok_flag(dg.pick)) != 0u) {
            if (stats != nullptr) ++stats->blk_tokflag;
            break;
        }

        // Layer 4: consecutive & per-window cap
        if (tmp.consec_relaxed >= cfg.max_consec || win_relaxed >= cfg.max_per_win) {
            if (stats != nullptr) ++stats->blk_consec;
            break;
        }

        // Layer 1: NaN/domain hardening, non-empty draft, rank cap, EASD entropy cap, unified plausibility floor
        if (!std::isfinite(dg.p_draft) || !std::isfinite(dg.p_max) || !std::isfinite(dg.entropy) ||
            dg.p_draft <= 0.0f || dg.p_max <= 0.0f || dg.entropy < 0.0f) {
            if (stats != nullptr) ++stats->blk_prob;
            break;
        }
        if (temperature > 0.0f &&
            (!std::isfinite(dg.q_draft) || dg.q_draft <= 0.0f || !std::isfinite(dg.u_accept) || dg.u_accept < 0.0f)) {
            if (stats != nullptr) ++stats->blk_sample;
            break;
        }
        const int eff_topk = std::max(0, std::min(64, cfg.topk));
        if (dg.rank < 0 || dg.rank >= eff_topk) {
            if (stats != nullptr) ++stats->blk_rank;
            break;
        }
        if (!(dg.entropy <= cfg.max_entropy)) {
            if (stats != nullptr) ++stats->blk_entropy;
            break;
        }
        // Preserve strict beta == 1.0 lossless limit for S1a/S1b modes on sampled requests.
        // Note: set DS4_RSD_FLY_RATIO=0 for smooth continuous beta -> 1.0 sweeps without Case A lookahead.
        if (temperature > 0.0f && cfg.sample_mode != RsdSampleMode::kS2 && beta >= 1.0) {
            if (stats != nullptr) ++stats->blk_sample;
            break;
        }
        const double pd = std::max((double) dg.p_draft, 1e-12);
        const double pm = std::max((double) dg.p_max, 1e-12);
        const double r_base = std::max(0.0, std::log(pm / pd));

        // Case A: Target-confirmed lookahead (target forward pass with d_m in context already matched d_{m+1}!)
        // Strictly inside Layers 2-4 (prose-only <think>, all syntax guards ON, rank & EASD H_max ON).
        // Charges symmetric 0.5 * r_raw_fly Radon-Nikodym cost at T > 0 to block mode collapse without deadlocking --parallel q=1.0.
        const bool has_fly = (cfg.fly_ratio > 0.0f) && (m + 1 < n) && (diag[m + 1].pick == drafts[m + 1]);
        bool ok_a = false;
        double delta_a = 0.0;
        if (has_fly && (double) dg.p_draft >= std::max((double) cfg.fly_min_p, (double) cfg.fly_ratio * pm)) {
            ok_a = true;
            const double qd_fly = std::max((double) dg.q_draft, 1e-12);
            const double r_raw_fly = (temperature > 0.0f) ? std::log(std::max(qd_fly, pd) / pd) : 0.0;
            delta_a = std::max({0.5 * r_base, 0.5 * r_raw_fly, (double) cfg.drift_min});
        }

        // Case B: Single-token plausibility (Ratio + Min-Prob + Non-degenerate Typical Acceptance) + S1a/S1b/S2
        bool ok_b = false;
        bool b_fail_prob = false;
        double delta_b = std::max(r_base, (double) cfg.drift_min);
        {
            const double typ_floor = std::min((double) cfg.typ_eps,
                                              (double) cfg.typ_delta * std::exp(-(double) dg.entropy));
            const double req_p = std::max({(double) cfg.min_p, (double) cfg.alpha * pm, typ_floor});
            if (!((double) dg.p_draft >= req_p)) {
                b_fail_prob = true;
            } else if (temperature > 0.0f) {
                const double qd = std::max((double) dg.q_draft, 1e-12);
                const double r_raw = std::log(std::max(qd, pd) / pd);
                double r_rn = r_raw;
                bool pass_smp = true;
                if (cfg.sample_mode == RsdSampleMode::kS1a) {
                    pass_smp = ((double) dg.u_accept * beta * qd < (double) dg.p_draft);
                    r_rn = std::min(r_raw, std::log(1.0 / beta));
                } else if (cfg.sample_mode == RsdSampleMode::kS1b) {
                    const double q_eff = std::min(qd, pm) + beta * std::max(0.0, qd - pm);
                    const double denom = std::max(beta * q_eff, 1e-12);
                    pass_smp = ((double) dg.u_accept * denom < (double) dg.p_draft);
                    r_rn = std::min(r_raw, std::log(std::max(qd, denom) / denom));
                }
                if (pass_smp) {
                    ok_b = true;
                    delta_b = std::max({r_base, r_rn, (double) cfg.drift_min});
                }
            } else {
                ok_b = true;
            }
        }

        if (!ok_a && !ok_b) {
            if (stats != nullptr) {
                if (b_fail_prob) ++stats->blk_prob;
                else ++stats->blk_sample;
            }
            break;
        }
        const bool used_fly = ok_a && (!ok_b || delta_a < delta_b);
        const double delta_k = used_fly ? delta_a : delta_b;

        // Layer 4: exact W-token sliding-window cumulative drift budget check (accounting for evicted oldest slot)
        const int w_eff = std::max(1, std::min(64, cfg.drift_win));
        const double evicted = (double) tmp.drift_ring[(size_t) (tmp.drift_pos < w_eff ? tmp.drift_pos : 0)];
        if (!std::isfinite(delta_k) || !(((double) tmp.drift_sum - evicted + delta_k) <= (double) cfg.drift_budget)) {
            if (stats != nullptr) ++stats->blk_budget;
            break;
        }

        // Accept slot m under Guarded RSD!
        if (m < 32) rmask |= (1u << m);
        tmp.advance_token(vocab, d_k, false, cfg.squote_strict);
        tmp.push_drift((float) delta_k, cfg.drift_win);
        ++tmp.consec_relaxed;
        ++win_relaxed;
        ++m;
        if (stats != nullptr) {
            ++stats->relaxed;
            if (used_fly) ++stats->relaxed_fly; else ++stats->relaxed_tok;
            stats->sum_drift += delta_k;
        }
    }

    // Commit strictly [0 .. m - 1]
    tmp.think.synced_pos = state.think.synced_pos + m;
    state = std::move(tmp);
    if (relaxed_mask != nullptr) *relaxed_mask = rmask;
    return m;
}

}  // namespace maya::ds4
