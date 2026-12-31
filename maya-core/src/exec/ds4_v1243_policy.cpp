// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// ds4_v1243_policy.cpp - Implementation of v1.2.43 DeepSeek-V4.1-Flash policies & guards.

#include "ds4_v1243_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

namespace {

bool env_truthy(const char *name, bool default_val) {
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') return default_val;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

bool env_set(const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

}  // namespace

// ---- #2229 / #2239 --------------------------------------------------------------------------------

bool allow_hc_pre_norm4_vec8(int hc, int dim, int T, uintptr_t h_ptr, uintptr_t x_ptr, uintptr_t w_ptr,
                             uintptr_t x16_ptr) {
    if (hc != 4 || dim <= 0 || dim > 8192 || T <= 16) return false;
    if ((dim & 7) != 0) return false;
    if (((h_ptr | x_ptr | w_ptr) & 31u) != 0u) return false;
    if (x16_ptr != 0u && (x16_ptr & 15u) != 0u) return false;
    return true;
}

bool allow_hc_post_inplace4_inv_vec8(int hc, int dim, int T, uintptr_t y16_ptr, uintptr_t h_ptr,
                                     bool has_next_norm, uintptr_t next_x_ptr, uintptr_t next_w_ptr,
                                     uintptr_t next_x16_ptr) {
    if (hc != 4 || dim <= 0 || dim > 8192 || T <= 16) return false;
    if ((dim & 7) != 0) return false;
    if ((y16_ptr & 15u) != 0u || (h_ptr & 31u) != 0u) return false;
    if (has_next_norm) {
        if (((next_x_ptr | next_w_ptr) & 31u) != 0u) return false;
        if (next_x16_ptr != 0u && (next_x16_ptr & 15u) != 0u) return false;
    }
    return true;
}

// ---- #2233 ----------------------------------------------------------------------------------------

int select_moe_group_ne(int ne_max) {
    if (ne_max <= 1) return 1;
    if (ne_max <= 2) return 2;
    if (ne_max <= 4) return 4;
    if (ne_max <= 8) return 8;
    return 16;
}

bool allow_mx_down_rows2(int ne_bucket, int n_embd, uint32_t grid_x) {
    if (ne_bucket != 1 && ne_bucket != 2 && ne_bucket != 8) return false;
    return (n_embd & 1) == 0 && (grid_x & 1u) == 0u;
}

// ---- #2237 ----------------------------------------------------------------------------------------

bool arch_supports_sdot4_indexer(const std::string &arch, int cuda_cc) {
    if (cuda_cc >= 61) return true;
    if (arch.rfind("gfx906", 0) == 0) return true;
    if (arch.rfind("gfx1030", 0) == 0) return true;
    return false;
}

// ---- #2236 ----------------------------------------------------------------------------------------

bool stream_prio_enabled() {
    if (env_set("MAYA_DS4_STREAM_PRIO")) return env_truthy("MAYA_DS4_STREAM_PRIO", false);
    if (env_set("DS4_STREAM_PRIO")) return env_truthy("DS4_STREAM_PRIO", false);
    return false;  // opt-in per #2236
}

// ---- #2199 ----------------------------------------------------------------------------------------

bool parallel_lookup_enabled() {
    if (env_set("MAYA_DS4_PARALLEL_LOOKUP")) return env_truthy("MAYA_DS4_PARALLEL_LOOKUP", true);
    if (env_set("DS4_PARALLEL_LOOKUP")) return env_truthy("DS4_PARALLEL_LOOKUP", true);
    return true;
}

int ParLookupGate::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double ParLookupGate::unit_prob(float c) {
    return (std::isfinite(c) && c > 0.0f) ? std::min<double>((double) c, 1.0) : 0.0;
}

void ParLookupGate::conf_chain(const float *conf, int n, double *out) {
    double all = 1.0;
    for (int i = 0; i < n; ++i) {
        all *= unit_prob(conf[i]);
        out[i] = all;
    }
}

double ParLookupGate::rate(int match) const {
    const size_t b = (size_t) bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

void ParLookupGate::observe(int match, int cont_off, int cont_acc) {
    if (cont_off <= 0) return;
    cont_acc = std::clamp(cont_acc, 0, cont_off);
    const size_t b = (size_t) bucket(match);
    ok_[b]  = kDecay * ok_[b] + (double) cont_acc;
    bad_[b] = kDecay * bad_[b] + (cont_acc < cont_off ? 1.0 : 0.0);
}

bool ParLookupGate::fade_if_below_prior(int match) {
    const size_t b = (size_t) bucket(match);
    if (rate(match) >= kPriorQ[b]) return false;
    ok_[b] *= kFade;
    bad_[b] *= kFade;
    return true;
}

int ParLookupGate::extend(const double *q_ds, int n_ds, int cand_k, int match, double tau_eff,
                          std::vector<double> &out_q, bool *faded) {
    out_q.clear();
    if (faded != nullptr) *faded = false;
    if (q_ds == nullptr || n_ds <= 0 || cand_k <= n_ds || !std::isfinite(tau_eff) ||
        !std::isfinite(q_ds[n_ds - 1])) {
        return 0;
    }
    tau_eff = std::max(kTauFloor, tau_eff);
    const size_t b      = (size_t) bucket(match);
    const double q_cont = rate(match);
    const double bar    = tau_eff * (1.0 + kMargin);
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

// ---- #2048 ----------------------------------------------------------------------------------------

RemoteHelperTpConfig resolve_rhelper_tp_config(bool has_remote_helper, int tp_world_size) {
    RemoteHelperTpConfig cfg{};
    if (!has_remote_helper || tp_world_size <= 1) return cfg;
    const bool opt_in = env_set("MAYA_DS4_RHELPER_TP") ? env_truthy("MAYA_DS4_RHELPER_TP", false)
                                                       : env_truthy("DS4_RHELPER_TP", false);
    cfg.enabled                 = opt_in;
    cfg.exclude_helper_from_lru = opt_in;
    cfg.keep_moe_late_part      = opt_in;
    return cfg;
}

// ---- #2162 ----------------------------------------------------------------------------------------

size_t hip_cold_late_floor_bytes(size_t reserve_b, bool is_hip, bool is_integrated, bool has_explicit_late_mb) {
    if (!is_hip || is_integrated || has_explicit_late_mb) return 0u;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0u;
    return kHipMinTotalHeadroom - reserve_b;
}

int hip_post_load_headroom_risk(size_t free_b, size_t reserve_b, bool is_hip, bool is_integrated) {
    if (!is_hip || is_integrated) return 0;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    constexpr size_t kHipWarnFree         = (size_t) 384u << 20;
    constexpr size_t kHipCriticalFree     = (size_t) 192u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0;
    if (free_b < kHipCriticalFree) return 2;
    if (free_b < kHipWarnFree) return 1;
    return 0;
}

size_t vram_late_shortfall_tolerance(size_t reserve_b) {
    constexpr size_t kMaxTol     = (size_t) 64u << 20;
    constexpr size_t kSmallLimit = (size_t) 512u << 20;
    if (reserve_b >= kSmallLimit) return kMaxTol;
    return std::min<size_t>(kMaxTol, reserve_b / 16u);
}

// ---- v1.2.42 P2 -----------------------------------------------------------------------------------

bool trim_tp_member_slots(std::vector<TpTrimLayer> &layers,
                          const std::vector<double> &own,
                          std::vector<int> *trimmed_per_member,
                          int *fail_member) {
    const size_t nm = own.size();
    if (trimmed_per_member != nullptr) trimmed_per_member->assign(nm, 0);
    if (fail_member != nullptr) *fail_member = -1;
    for (size_t mi = 0; mi < nm; ++mi) {
        double b = 0.0;
        for (const TpTrimLayer &l : layers) {
            if (mi < l.member_bytes.size()) b += l.member_bytes[mi] * (double) l.n_vram;
        }
        int trimmed = 0;
        while (b > own[mi]) {
            TpTrimLayer *pick = nullptr;
            for (TpTrimLayer &l : layers) {
                const double mb = mi < l.member_bytes.size() ? l.member_bytes[mi] : 0.0;
                if (mb > 0.0 && l.n_vram > 0 &&
                    (pick == nullptr || (!pick->split && l.split) ||
                     (pick->split == l.split && l.n_vram > pick->n_vram))) {
                    pick = &l;
                }
            }
            if (pick == nullptr) {
                if (fail_member != nullptr) *fail_member = (int) mi;
                return false;
            }
            --pick->n_vram;
            b -= pick->member_bytes[mi];
            ++trimmed;
        }
        if (trimmed_per_member != nullptr) (*trimmed_per_member)[mi] = trimmed;
    }
    return true;
}

double dspark_main_fit(double main_budget, double main_want) {
    return main_want > 0.0 ? main_budget / main_want : 0.0;
}

bool dspark_auto_yield(const DsparkAutoYieldInput &in) {
    if (!in.enabled || in.explicit_cap) return false;
    if (!(in.main_want > 0.0) || !(in.main_budget >= 0.0)) return false;
    if (!(in.threshold > 0.0)) return false;
    return in.main_budget < in.threshold * in.main_want;
}

int dspark_auto_yield_keep(int hot, int n_exp, double member_room, double ucount) {
    if (hot <= 0 || n_exp <= 0 || !(member_room > 0.0) || !(ucount > 0.0)) return 0;
    const int    cap        = std::min(hot, n_exp);
    const double raw        = member_room / ucount;
    const int    room_slots = raw >= (double) cap ? cap : std::max(0, (int) raw);
    return std::min(cap, room_slots);
}

}  // namespace maya::ds4
