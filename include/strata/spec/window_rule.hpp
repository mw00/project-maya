// include/strata/spec/window_rule.hpp - which rule picks a round's verify window, by the round's ACTIVE draft source.
//
// `use_mtp` means "the MTP layer is loaded"; with DFlash2 it stays true because the MTP is the fallback.  The decisions below
// read what the MTP chain just produced (the cost-aware rule's `chain_rows`, the draft probabilities), so they apply only when
// the MTP chain is the source of this round's candidates.  With DFlash2 as the source, `chain_rows` is never written (the chain
// callback does not run) and would pin the window at one row.  Header only, no device types: the CLI loop and the serve loop of
// every backend call it.
#pragma once

#include <cmath>
#include <cstdlib>
#include <algorithm>

namespace strata::spec {

struct WindowRuleIn {
    bool use_mtp = false;        ///< the MTP layer is loaded (a fallback beside DFlash2 counts)
    bool draft_on = false;       ///< some drafter proposes (the MTP, or DFlash2 alone with no MTP loaded)
    bool df2_active = false;     ///< DFlash2 drew this round's candidates (CLI: use_df2; serve: this request's drafter)
    bool spec_cost = false;      ///< STRATA_SPEC_COST=1: the cost-aware MTP window
    bool first_window = false;   ///< the prompt's last token alone: the caller sets its own width afterwards
    int chain_rows = 1;          ///< the window the cost rule kept in the MTP chain just drafted (MTP only)
    int cap = 1;                 ///< S_mtp: the widest window of this source
    int start = 1;               ///< the width before any rule (CLI: cap; serve: cap with the MTP, 1 without)
    double spec_min_p = 0.0;     ///< --spec-min-p: stop at the first draft whose probability is below it (0: off)
    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)
    const float* dprob = nullptr;   ///< the drafts' probabilities, dprob[j] for draft j (the row j + 1 of the window)
};

/// The cost-aware MTP window applies only to the MTP chain's own candidates.
inline bool cost_window_applies(bool use_mtp, bool spec_cost, bool df2_active, bool first_window) {
    return use_mtp && spec_cost && !df2_active && !first_window;
}

/// The MTP's q lists (STRATA_SPEC_PROB) are the proposal law only for candidates the MTP drew.
inline bool mtp_q_applies(bool use_mtp, bool df2_active, bool mtp_prob, bool from_lookup, bool first_window, int mtp_rows) {
    return use_mtp && !df2_active && mtp_prob && !from_lookup && !first_window && mtp_rows > 1;
}

/// DFlash2 with a LONG suffix match: the lookup window is taken without a DFlash2 draft round.  The choice "lookup or DFlash2" needs the draft only to
/// test that its first token agrees; when the match is long the lookup is the likelier winner and the draft (2.4 ms on Metal, 1.2 ms on the RTX PRO
/// 5000) would be thrown away.  The round's draft is then DEFERRED to the start of the next iteration, where the policy decides (lookup: the committed
/// rows only update the drafter's ring; otherwise the draft is made then, from the same taps).  min_match 0 = off.
inline bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// STRATA_DF2_LOOKUP_SKIP=N (match length in tokens; 0 = off).  `build_default`: what a build without the variable uses (Metal 8, others 0 until measured).
inline int df2_lookup_skip_min(int build_default) {
    static const int v = [build_default] {
        const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
    }();
    return v;
}

/// STRATA_DF2_SHADOW_SKIP=N (match length in tokens for ShadowSam json/diff matches; 0 = off, >0 = source >= 3
/// [json+diff shadow], <0 = source == 3 [json shadow only] at threshold -N). Default 8 so transformed shadow copies
/// skip the redundant DFlash2 draft without removing DFlash2's veto on raw code edits (last_source == 1).
inline int df2_shadow_skip_min(int build_default) {
    const char* e = std::getenv("STRATA_DF2_SHADOW_SKIP");
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
}

inline bool skip_draft_for_shadow_lookup(bool df2_active, int global_min_match, int shadow_min_match,
                                         int lookup_k, int match, int source) {
    if (skip_draft_for_lookup(df2_active, global_min_match, lookup_k, match)) return true;
    if (shadow_min_match > 0) return source >= 3 && skip_draft_for_lookup(df2_active, shadow_min_match, lookup_k, match);
    if (shadow_min_match < 0) return source == 3 && skip_draft_for_lookup(df2_active, -shadow_min_match, lookup_k, match);
    return false;
}

/// Parses an opt-in MTP cumulative confidence threshold in (0, 1]; returns 0 for null, empty,
/// non-finite, out-of-range, or malformed strings.
inline float parse_mtp_tau(const char* e) {
    if (e == nullptr || e[0] == '\0') return 0.0f;
    char* end = nullptr;
    const float x = std::strtof(e, &end);
    if (end == e) return 0.0f;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 0.0f;
    return (std::isfinite(x) && x > 0.0f && x <= 1.0f) ? x : 0.0f;
}

/// STRATA_MTP_CONF_TAU=x (opt-in, default 0 = off): cumulative MTP draft confidence threshold.
/// Stops further draft steps once prod_{i<=j} p_i < x, keeping all already-computed drafts
/// (minimum 1 draft verified when cap >= 2 and dprob[0] > 0).
inline float mtp_conf_tau_env() {
    static const float v = parse_mtp_tau(std::getenv("STRATA_MTP_CONF_TAU"));
    return v;
}

/// STRATA_MTP_STOCH_TAU=x (opt-in, default 0 = off): cumulative p_top1 threshold for stochastic
/// MTP drafting (STRATA_SPEC_PROB=1 with STRATA_SPEC_PROB_GATE=top, or STRATA_SPEC_COUPLED=1).
/// Stopping further draft steps on prod_{i<=j} p_top1(i) < x depends only on q_j, not the drawn
/// token d_j, preserving the exact target distribution.
inline float mtp_stoch_tau_env() {
    static const float v = parse_mtp_tau(std::getenv("STRATA_MTP_STOCH_TAU"));
    return v;
}

/// Per-thread active cumulative tau published by MtpDrafter::draft() on the most recent round
/// (< 0 = unset, use mtp_conf_tau_env(); 0 = per-step spec_min_p; > 0 = cumulative tau).
inline float& mtp_round_cum_tau() {
    static thread_local float tau = -1.0f;
    return tau;
}

/// Pure helper deciding MTP draft continuation after step j with probability pj: updates cum_p
/// (initialized to 1.0f before step 0) and returns whether step j + 1 should execute.
inline bool mtp_continue_draft(float pj, float min_p, float cum_tau, float& cum_p) {
    cum_p *= pj;
    if (cum_tau > 0.0f) return cum_p >= cum_tau;
    return min_p <= 0.0f || pj >= min_p;
}

inline int choose_window_with_cum_tau(const WindowRuleIn& in, float cum_tau) {
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && !in.df2_active && !in.first_window && cum_tau > 0.0f && in.dprob != nullptr) {
        T = 1;
        if (in.cap >= 2 && in.dprob[0] > 0.0f) {
            T = 2;
            float cum = in.dprob[0];
            while (T < in.cap && cum >= cum_tau && in.dprob[T - 1] > 0.0f) {
                cum *= in.dprob[T - 1];
                ++T;
            }
        }
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0 && in.dprob != nullptr) {   // DFlash2's own confidence: every draft so far holds
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
    }
    return T;
}

inline int choose_window(const WindowRuleIn& in) {
    const float env_conf = mtp_conf_tau_env();
    const float env_stoch = mtp_stoch_tau_env();
    float cum_tau = 0.0f;
    if (env_conf > 0.0f || env_stoch > 0.0f) {
        const float active = mtp_round_cum_tau();
        cum_tau = active >= 0.0f ? active : env_conf;
    }
    return choose_window_with_cum_tau(in, cum_tau);
}

// (An opt-in calibrated DFlash2 window gate, STRATA_DF2_GATE / STRATA_DF2_ROW_MS, was removed in 0.2.13: it measured 2.7-4.9% slower.)

}  // namespace strata::spec
