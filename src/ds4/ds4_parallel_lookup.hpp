// src/ds4/ds4_parallel_lookup.hpp - unbiased continuation tracking and pure-extension gating for parallel lookup.
//
// Conditioning lookup on agreement with DSpark's first draft biases raw window-level acceptance toward DSpark's own
// token-0 accuracy even when lookup continuations miss. ParLookupGate tracks continuation acceptance strictly past
// the agreed DSpark prefix (geometric MLE, right-censored when verification fails inside the shared prefix), extends
// a stream's planned DSpark chain only while marginal expected tokens beat the batch row cost, and gently fades
// below-prior buckets on skipped opportunities so workload shifts recover smoothly on subsequent matches.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace maya::ds4 {

class ParLookupGate {
public:
    static constexpr int kBuckets = 4;
    static constexpr double kPriorQ[kBuckets] = {0.40, 0.65, 0.80, 0.88};
    static constexpr double kPriorN = 2.0;
    static constexpr double kDecay = 0.95;
    static constexpr double kFade = 0.995;
    static constexpr double kMinQ = 0.35;
    static constexpr double kTauFloor = 0.25;
    static constexpr double kMargin = 0.03;

    static int bucket(int match) {
        return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
    }

    static double unit_prob(float c) {
        return (std::isfinite(c) && c > 0.0f) ? std::min<double>((double) c, 1.0) : 0.0;
    }

    static void conf_chain(const float* conf, int n, double* out) {
        double all = 1.0;
        for (int i = 0; i < n; ++i) {
            all *= unit_prob(conf[i]);
            out[i] = all;
        }
    }

    double rate(int match) const {
        const size_t b = (size_t) bucket(match);
        return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
    }

    /// Record outcomes strictly for tested continuation tokens (caller must verify acc >= div).
    void observe(int match, int cont_off, int cont_acc) {
        if (cont_off <= 0) return;
        cont_acc = std::clamp(cont_acc, 0, cont_off);
        const size_t b = (size_t) bucket(match);
        ok_[b] = kDecay * ok_[b] + (double) cont_acc;
        bad_[b] = kDecay * bad_[b] + (cont_acc < cont_off ? 1.0 : 0.0);
    }

    /// Gently decay accumulated misses back toward the bucket prior without degrading healthy buckets.
    bool fade_if_below_prior(int match) {
        const size_t b = (size_t) bucket(match);
        if (rate(match) >= kPriorQ[b]) return false;
        ok_[b] *= kFade;
        bad_[b] *= kFade;
        return true;
    }

    /// Pure extension past an agreed DSpark prefix `q_ds[0..n_ds-1]` up to `cand_k` drafts.
    /// Returns the extended draft count (> n_ds) with monotonic probabilities in `out_q`, or 0 if not extended.
    int extend(const double* q_ds, int n_ds, int cand_k, int match, double tau_eff, std::vector<double>& out_q,
               bool* faded = nullptr) {
        out_q.clear();
        if (faded != nullptr) *faded = false;
        if (q_ds == nullptr || n_ds <= 0 || cand_k <= n_ds || !std::isfinite(tau_eff) ||
            !std::isfinite(q_ds[n_ds - 1]))
            return 0;
        tau_eff = std::max(kTauFloor, tau_eff);
        const size_t b = (size_t) bucket(match);
        const double q_cont = rate(match);
        const double bar = tau_eff * (1.0 + kMargin);
        if (q_cont >= kMinQ && q_ds[n_ds - 1] * q_cont > bar) {
            out_q.assign(q_ds, q_ds + n_ds);
            double q = q_ds[n_ds - 1] * q_cont;
            while ((int) out_q.size() < cand_k && q > bar) {
                out_q.push_back(q);
                q *= q_cont;
            }
            return (int) out_q.size();
        }
        if (q_ds[n_ds - 1] * kPriorQ[b] > bar) {
            const bool did_fade = fade_if_below_prior(match);
            if (faded != nullptr) *faded = did_fade;
        }
        return 0;
    }

private:
    std::array<double, kBuckets> ok_{}, bad_{};
};

}  // namespace maya::ds4
