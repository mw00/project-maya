// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx30_q4_draft.hpp - PR 10: Adaptive Expected-Value Speculative Width & Tree16 Selector
// for NVIDIA Ampere sm_86 (STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT).
//
// 100% lossless / exact on temp=0: selects ONLY the verify window width T (or exact TreePlan16 prefix size)
// maximizing expected committed tokens per millisecond:
//
//   T* = argmax_{T in [1..cap]}  E_cal[C(T)] / c_eff(T, ctx_bucket)
//
// where:
//   - Linear (DFlash2 / MTP): E_cal[C(T)] = 1 + sum_{d=0..T-2} clamp(pos_cal[d] * prod_{j=0..d} p[j], 0, 1)
//     with online per-depth empirical acceptance calibration pos_cal[d] = EWMA(accept > d) / EWMA(raw_surv[d]).
//   - Tree16:                 E_cal[C(T)] = 1 + tree_cal * sum_{u=1..T-1} reach[u]
//   - c_eff(T, b) uses 3 context-length buckets (<3K, 3K..12K, >=12K) of online EWMA round latency ms[b][T],
//     smoothly interpolated between sm_86 resident and spilling priors by continuous miss_frac_ema (no sticky latch!),
//     plus expected GDN recovery penalty and short-term miss spike cost.
//   - Hysteresis between committed rounds (default 1.5%, STRATA_RTX30_Q4_HYST) prevents width thrashing.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "strata/core/rtx30_q4.hpp"
#include "strata/spec/ubtree.hpp"

namespace strata::core {

/// Online calibrated expected-value speculative width selector for sm_86 (resident 24 GiB & spilling 6-16 GiB).
struct Rtx30SpecSelector {
    static constexpr int kMaxN = 32;
    static constexpr int kCtxBuckets = 3;   // 0: <3K, 1: 3K..12K, 2: >=12K

    double ms[kCtxBuckets][kMaxN + 1] = {};
    int    obs[kCtxBuckets][kMaxN + 1] = {};
    int    cur_b_ = 0;

    bool   is_df2_ = true;
    bool   spilling_hint_ = false;
    double miss_frac_ema_ = 0.0;
    double miss_cost_per_row_ms_ = 0.0;
    double gdn_recover_ms_per_rej_ = 0.06;
    double hyst_margin_ = 0.015;
    int    last_T_ = 0;

    // Online per-depth empirical acceptance calibration (prevents uncalibrated DFlash2 parallel over-drafting).
    double obs_hit_[kMaxN] = {};
    double obs_raw_[kMaxN] = {};
    double tree_obs_hit_ = 0.0;
    double tree_obs_raw_ = 0.0;

    // Saved raw predictions from the most recent choose_* call for post-round calibration update.
    mutable double last_raw_[kMaxN] = {};
    mutable int    last_raw_n_ = 0;
    mutable double last_tree_raw_acc_ = 0.0;

    // Measured RTX 3090 Ti (24 GiB sm_86, resident GSQ-RCO-IQ3_S + kIlRows58_86) round latency shape (ms).
    static constexpr double kPriorResident[kMaxN + 1] = {
        5.80, 6.00, 7.05, 7.80, 8.55, 9.45, 10.35, 11.30, 12.30,
        13.35, 14.40, 15.45, 16.50, 17.55, 18.60, 19.65, 20.70,
        21.80, 22.90, 24.00, 25.10, 26.20, 27.30, 28.40, 29.50,
        30.60, 31.70, 32.80, 33.90, 35.00, 36.10, 37.20, 38.30
    };

    // Spilling sm_86 prior (12 GiB RTX 3080 Ti / 8-16 GiB cards): steeper marginal cost per added row
    // due to unique missed expert bytes across 40 layers (online EWMA replaces this within ~4 rounds).
    static constexpr double kPriorSpilling[kMaxN + 1] = {
        11.00, 11.50, 14.80, 17.80, 21.00, 24.40, 27.80, 31.30, 34.80,
        38.40, 42.00, 45.60, 49.20, 52.80, 56.40, 60.00, 63.60,
        67.20, 70.80, 74.40, 78.00, 81.60, 85.20, 88.80, 92.40,
        96.00, 99.60, 103.2, 106.8, 110.4, 114.0, 117.6, 121.2
    };

    explicit Rtx30SpecSelector(bool spilling = false) {
        const char* he = std::getenv("STRATA_RTX30_Q4_HYST");
        if (he && he[0]) hyst_margin_ = std::clamp(std::atof(he), 0.0, 0.25);
        const char* ge = std::getenv("STRATA_RTX30_Q4_GDN_RECOV_MS");
        if (ge && ge[0]) gdn_recover_ms_per_rej_ = std::clamp(std::atof(ge), 0.0, 2.0);
        reset(spilling);
    }

    static int ctx_bucket_of(int64_t pos) {
        if (pos < 3072) return 0;
        if (pos < 12288) return 1;
        return 2;
    }

    double spill_weight() const {
        return std::clamp(miss_frac_ema_ / 0.12, 0.0, 1.0);
    }

    double prior_of(int t, int b = -1) const {
        const int idx = std::clamp(t, 0, kMaxN);
        const int bb = (b >= 0 && b < kCtxBuckets) ? b : cur_b_;
        const double w = spill_weight();
        const double base = (1.0 - w) * kPriorResident[idx] + w * kPriorSpilling[idx];
        // Mild long-context attention/KV additive offset before online EWMA takes over.
        const double ctx_add = (bb == 0) ? 0.0 : (bb == 1 ? (0.45 + 0.12 * idx) : (1.10 + 0.25 * idx));
        return base + ctx_add;
    }

    void reset_calibration(bool is_df2) {
        is_df2_ = is_df2;
        // Light empirical prior: DFlash2 parallel masks are slightly overconfident at deeper steps; MTP is near-calibrated.
        for (int d = 0; d < kMaxN; ++d) {
            const double prior_cal = is_df2
                ? (d == 0 ? 0.94 : d == 1 ? 0.86 : d == 2 ? 0.78 : d == 3 ? 0.70 : 0.64)
                : (d == 0 ? 0.98 : 0.94);
            obs_raw_[d] = 0.60;
            obs_hit_[d] = 0.60 * prior_cal;
        }
        tree_obs_raw_ = 2.0;
        tree_obs_hit_ = is_df2 ? 1.50 : 1.85;
        last_raw_n_ = 0;
        last_tree_raw_acc_ = 0.0;
    }

    void reset(bool spilling = false) {
        spilling_hint_ = spilling;
        miss_frac_ema_ = spilling ? 0.12 : 0.0;
        miss_cost_per_row_ms_ = 0.0;
        cur_b_ = 0;
        last_T_ = 0;
        for (int b = 0; b < kCtxBuckets; ++b) {
            for (int t = 0; t <= kMaxN; ++t) {
                ms[b][t] = prior_of(t, b);
                obs[b][t] = 0;
            }
        }
        reset_calibration(true);
    }

    /// Call once at the start of each request to select context bucket and soften calibration without forgetting learned ms[b][T].
    void begin_request(int64_t prompt_len, bool is_df2, bool spilling_hint) {
        const bool mode_changed = (is_df2 != is_df2_);
        spilling_hint_ = spilling_hint;
        if (!spilling_hint && miss_frac_ema_ > 0.02) {
            miss_frac_ema_ = 0.01;   // never let a cold warmup latch a mostly-resident model into spilling mode
        }
        cur_b_ = ctx_bucket_of(prompt_len);
        last_T_ = 0;
        miss_cost_per_row_ms_ = 0.0;
        if (mode_changed) {
            reset_calibration(is_df2);
        } else {
            // Pull calibration 35% toward prior on new request so prompt transitions (chat -> code -> lowrep) adapt fast.
            for (int d = 0; d < kMaxN; ++d) {
                const double prior_cal = is_df2
                    ? (d == 0 ? 0.94 : d == 1 ? 0.86 : d == 2 ? 0.78 : d == 3 ? 0.70 : 0.64)
                    : (d == 0 ? 0.98 : 0.94);
                obs_raw_[d] = 0.65 * obs_raw_[d] + 0.35 * 0.60;
                obs_hit_[d] = 0.65 * obs_hit_[d] + 0.35 * (0.60 * prior_cal);
            }
            tree_obs_raw_ = 0.65 * tree_obs_raw_ + 0.35 * 2.0;
            tree_obs_hit_ = 0.65 * tree_obs_hit_ + 0.35 * (is_df2 ? 1.50 : 1.85);
        }
    }

    void set_context(int64_t pos) {
        const int b = ctx_bucket_of(pos);
        if (b != cur_b_) {
            cur_b_ = b;
            last_T_ = 0;
        }
    }

    double pos_cal(int d) const {
        if (d < 0 || d >= kMaxN) return 0.65;
        return std::clamp(obs_hit_[d] / std::max(0.05, obs_raw_[d]), 0.05, 1.05);
    }

    double tree_cal() const {
        return std::clamp(tree_obs_hit_ / std::max(0.10, tree_obs_raw_), 0.05, 1.05);
    }

    /// Record one completed round's width T, wall-clock duration round_ms, accepted draft count [0..T-1],
    /// whether this round used Tree16, and optional expert miss fraction [0..1].
    void observe(int T, double round_ms, int accepted = -1, bool is_tree = false, double miss_frac = -1.0) {
        if (T < 1 || T > kMaxN || !(round_ms > 0.1) || round_ms > 1000.0) return;
        last_T_ = T;
        const int b = cur_b_;

        // Update online empirical acceptance calibration before timing filters (even slow rounds have exact acceptance!).
        if (accepted >= 0 && T >= 2) {
            if (is_tree && last_tree_raw_acc_ > 0.05) {
                const double a_d = (double) std::clamp(accepted, 0, T - 1);
                tree_obs_hit_ = 0.88 * tree_obs_hit_ + 0.12 * a_d;
                tree_obs_raw_ = 0.88 * tree_obs_raw_ + 0.12 * last_tree_raw_acc_;
            } else if (!is_tree && last_raw_n_ > 0) {
                const int n_upd = std::min(T - 1, last_raw_n_);
                for (int d = 0; d < n_upd; ++d) {
                    const double hit = (accepted > d) ? 1.0 : 0.0;
                    obs_hit_[d] = 0.88 * obs_hit_[d] + 0.12 * hit;
                    obs_raw_[d] = 0.88 * obs_raw_[d] + 0.12 * last_raw_[d];
                }
            }
        }

        if (miss_frac >= 0.0 && miss_frac <= 1.0) {
            const double prev = miss_frac_ema_;
            miss_frac_ema_ = (obs[b][T] == 0 && prev == 0.0) ? miss_frac : (0.85 * prev + 0.15 * miss_frac);
            // Short-term miss spike delta before EWMA catches up (only matters when spilling noticeably)
            const double spike = std::max(0.0, miss_frac - miss_frac_ema_);
            miss_cost_per_row_ms_ = 0.7 * miss_cost_per_row_ms_ + 0.3 * (spike * 4.0);
        }

        // Reject single-round graph-capture / OS stall spikes so they never poison ms[b][T]
        const double max_jump = (spill_weight() > 0.25) ? 25.0 : 12.0;
        if (obs[b][T] >= 1 && round_ms > 1.60 * ms[b][T]) return;
        if (obs[b][T] == 0 && T >= 2 && round_ms > ms[b][T - 1] + max_jump) return;

        const double alpha = (obs[b][T] < 4) ? 0.35 : 0.12;
        ms[b][T] = (obs[b][T] == 0) ? round_ms : ((1.0 - alpha) * ms[b][T] + alpha * round_ms);
        ++obs[b][T];

        // Re-anchor unobserved widths in this bucket by average observed shift from prior, preserving monotonicity
        double off_sum = 0.0;
        int off_n = 0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[b][u] > 0) { off_sum += (ms[b][u] - prior_of(u, b)); ++off_n; }
        }
        const double shift = (off_n > 0) ? (off_sum / (double) off_n) : 0.0;
        for (int u = 1; u <= kMaxN; ++u) {
            if (obs[b][u] == 0) ms[b][u] = std::max(1.0, prior_of(u, b) + shift);
            if (u >= 2 && ms[b][u] < ms[b][u - 1] + 0.12) ms[b][u] = ms[b][u - 1] + 0.12;
        }
    }

    double est_ms(int T) const {
        const int b = cur_b_;
        if (T < 1) return ms[b][1];
        if (T > kMaxN) return ms[b][kMaxN] + (1.05 + 2.4 * spill_weight()) * (double) (T - kMaxN);
        return ms[b][T];
    }

    double effective_ms(int T, double ec, double draft_ms_saved) const {
        const double base = std::max(0.5, est_ms(T) - draft_ms_saved);
        const double exp_rej = std::max(0.0, (double) T - ec);
        const double gdn_pen = (T >= 4) ? (gdn_recover_ms_per_rej_ * exp_rej) : 0.0;
        const double miss_pen = (T >= 2) ? (miss_cost_per_row_ms_ * (double) (T - 1)) : 0.0;
        return base + gdn_pen + miss_pen;
    }

    /// Optimal linear window width T* in [1..cap] for per-draft probabilities dprob[0..cap-2].
    int choose_linear_T(const float* dprob, int cap, double draft_ms_saved = 0.0) const {
        const int lim = std::min(cap, kMaxN);
        last_raw_n_ = 0;
        if (lim <= 1 || dprob == nullptr) return 1;
        double rates[kMaxN + 1] = {};
        rates[1] = 1.0 / effective_ms(1, 1.0, draft_ms_saved);
        int best_T = 1;
        double best_rate = rates[1];
        double raw_surv = 1.0;
        double ec = 1.0;
        int max_eval = 1;
        for (int t = 2; t <= lim; ++t) {
            const int d = t - 2;
            const double p = std::clamp((double) dprob[d], 0.0, 1.0);
            raw_surv *= p;
            last_raw_[d] = raw_surv;
            last_raw_n_ = d + 1;
            const double eff_surv = std::clamp(raw_surv * pos_cal(d), 0.0, 1.0);
            ec += eff_surv;
            rates[t] = ec / effective_ms(t, ec, draft_ms_saved);
            max_eval = t;
            if (rates[t] > best_rate) {
                best_rate = rates[t];
                best_T = t;
            }
            if (eff_surv < 0.02) break;
        }
        // Hysteresis: stick with last_T_ if still competitive within hyst_margin_
        if (hyst_margin_ > 0.0 && last_T_ >= 1 && last_T_ <= max_eval && best_T != last_T_) {
            if (best_rate <= rates[last_T_] * (1.0 + hyst_margin_)) {
                return last_T_;
            }
        }
        return best_T;
    }

    /// Optimal prefix size T* in [1..cap] for a reach-sorted TreePlan16 maximizing E_cal[C(T)] / c_eff(T).
    int choose_tree16_T(const strata::spec::TreePlan16& plan, int cap, double draft_ms_saved = 0.0) const {
        const int lim = std::min({cap, plan.T, kMaxN});
        last_tree_raw_acc_ = 0.0;
        if (lim <= 1) return std::max(1, lim);
        const double tc = tree_cal();
        double rates[kMaxN + 1] = {};
        double raw_acc_at[kMaxN + 1] = {};
        rates[1] = 1.0 / effective_ms(1, 1.0, draft_ms_saved);
        int best_T = 1;
        double best_rate = rates[1];
        double raw_acc = 0.0;
        double ec = 1.0;
        int max_eval = 1;
        for (int t = 2; t <= lim; ++t) {
            const double r = std::clamp((double) plan.reach[t - 1], 0.0, 1.0);
            if (r <= 1e-4) break;
            raw_acc += r;
            raw_acc_at[t] = raw_acc;
            ec += std::clamp(r * tc, 0.0, 1.0);
            rates[t] = ec / effective_ms(t, ec, draft_ms_saved);
            max_eval = t;
            if (rates[t] > best_rate) {
                best_rate = rates[t];
                best_T = t;
            }
        }
        int chosen = best_T;
        if (hyst_margin_ > 0.0 && last_T_ >= 1 && last_T_ <= max_eval && best_T != last_T_) {
            if (best_rate <= rates[last_T_] * (1.0 + hyst_margin_)) {
                chosen = last_T_;
            }
        }
        last_tree_raw_acc_ = raw_acc_at[chosen];
        return chosen;
    }
};

}  // namespace strata::core
