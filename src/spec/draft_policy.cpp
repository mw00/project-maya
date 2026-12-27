// src/spec/draft_policy.cpp - see include/maya/spec/draft_policy.hpp.
#include "maya/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace maya::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split; past 8 tokens the
// last slope, extrapolated.
constexpr double kShape[DraftPolicy::kMaxT + 1] = {0.0,  1.0,  1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                                                   3.95, 4.3,  4.65, 5.0, 5.35, 5.7,  6.05, 6.4};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it

// The cost-aware window
constexpr long long kBandEdge[DraftPolicy::kBands - 1] = {8192, 65536};   // (a band from each edge on)
constexpr double kOutlier = 2.0;      // a round time counts as at most this x what its size is known to cost,
constexpr double kOutlierW = 0.25;    // and then as this much of a round
constexpr double kStale = 256.0;      // rounds without a measurement after which a size's cost is taken again
constexpr double kTryOdds = 0.5;      // a size not known well enough is tried while its drafts all hold this often
constexpr double kOddsDecay = 0.995;  // the block drafts' acceptance table: older drafts fade (per cell)
constexpr double kFitDecay = 0.985;   // cost curve fit: older rounds fade (~67-round window)
constexpr double kFitSpike = 1.5;     // cold-miss spike clamp relative to predicted round cost
constexpr double kFitMinN = 8.0;      // minimum unweighted decayed observations before fitted curve & Dinkelbach
constexpr double kFitMinVarX = 0.25;  // scale-invariant weighted variance of (rows - 1) for slope identifiability
constexpr double kFitPriorSlope = 0.35; // initial slope ratio c1/c0 (matches kShape[2]-kShape[1]) before enough spread
constexpr double kQuadRidge = 160.0;  // ridge penalty (rows^4) shrinking noisy curvature back to linear
constexpr double kLamDecay = 0.98;    // global throughput EMA (tok/ms) for Dinkelbach sizing

double unit(double c) { return c > 0.0 ? std::min(c, 1.0) : 0.0; }   // (NaN: 0)

}  // namespace

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_(margin) {}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    return (ok_[b] + kPriorN * kPriorQ[b]) / (ok_[b] + bad_[b] + kPriorN);
}

double DraftPolicy::cost_ms(int t) const {
    t = std::clamp(t, 1, kMaxT);
    const auto& c = cost_[(size_t) band_];
    const auto& cn = cost_n_[(size_t) band_];
    if (cn[t] > 0) return c[t];
    // scale from the measured sizes, weighting each by how often it was seen
    double num = 0.0, den = 0.0;
    for (int u = 1; u <= kMaxT; ++u)
        if (cn[u] > 0) {
            const double w = std::min(cn[u], 20.0);
            num += w * c[u] * kShape[t] / kShape[u];
            den += w;
        }
    return den > 0 ? num / den : kShape[t];
}

double DraftPolicy::mtp_tokens(int t) const {
    if (mtp_n_[t] > 0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match) const {
    Pick p;
    p.t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) return p;
    const double base = mtp_tokens(p.t) / cost_ms(p.t);
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    for (int k = 1; k <= std::min(lookup_k, max_t_ - 1); ++k) {
        qi *= q;
        e += qi;
        const double r = e / cost_ms(k + 1);
        if (r > best) { best = r; best_t = k + 1; }
    }
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    const int t_full = std::min(lookup_k, max_t_ - 1) + 1;
    if (t_full > p.t && cost_n_[(size_t) band_][t_full] < kProbes && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
    }
    return p;
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    if (round_ms > 0) {
        double& c = cost_[(size_t) band_][t];
        double& cn = cost_n_[(size_t) band_][t];
        c = cn > 0 ? (1.0 - kCostAlpha) * c + kCostAlpha * round_ms : round_ms;
        cn += 1.0;
    }
    if (lookup) {
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
        win_[b] = kDecay * win_[b] + 1.0;
    } else {
        const double got = accepted + 1.0;
        mtp_tok_[t] = mtp_n_[t] > 0 ? (1.0 - kTokAlpha) * mtp_tok_[t] + kTokAlpha * got : got;
        mtp_n_[t] += 1.0;
    }
}

void DraftPolicy::observe_round_ms(int t, double round_ms) {
    const size_t ti = (size_t) std::clamp(t, 1, kMaxT);
    if (!(std::isfinite(round_ms) && round_ms > 0.0)) return;
    double& c = cost_[(size_t) band_][ti];
    double& cn = cost_n_[(size_t) band_][ti];
    c = cn > 0 ? (1.0 - kCostAlpha) * c + kCostAlpha * round_ms : round_ms;
    cn += 1.0;
}

void DraftPolicy::fade_lookup(int match) {
    const size_t b = (size_t) bucket(match);
    if (lookup_rate(match) >= kPriorQ[b]) return;
    constexpr double kFade = 0.995;
    ok_[b] *= kFade;
    bad_[b] *= kFade;
    win_[b] *= kFade;
}

bool DraftPolicy::trust(int t_mtp, int lookup_k, int match) const {
    if (lookup_k < 2 || match < kTrustMatch) return false;
    const int b = bucket(match);
    if (win_[b] < kTrustN || lookup_rate(match) < kTrustQ) return false;   // (measured, not the prior)
    return choose(t_mtp, lookup_k, match).lookup;
}

// ---- the cost-aware window

void DraftPolicy::set_context(long long pos) {
    int b = 0;
    while (b < kBands - 1 && pos >= kBandEdge[b]) ++b;
    if (b == band_) return;
    const auto measured = [&](int k) {
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[(size_t) k][t] > 0) return true;
        return false;
    };
    if (!measured(b))   // (the nearest band that has costs, the shorter first: each size as one round of it)
        for (int d = 1; d < kBands; ++d) {
            const int src = b - d >= 0 && measured(b - d) ? b - d : b + d < kBands && measured(b + d) ? b + d : -1;
            if (src < 0) continue;
            for (int t = 1; t <= kMaxT; ++t)
                if (cost_n_[(size_t) src][t] > 0) {
                    cost_[(size_t) b][t] = cost_[(size_t) src][t];
                    cost_n_[(size_t) b][t] = 1.0;
                    last_[(size_t) b][t] = rounds_;
                }
            const Fit& sf = fit_[(size_t) src];
            if (sf.n > 0.0 && sf.sw > 0.0 && fit_[(size_t) b].n == 0.0) {
                const double sc = std::min(1.0, 2.0 / sf.n);
                Fit& dst = fit_[(size_t) b];
                dst.n      = sf.n * sc;
                dst.sw     = sf.sw * sc;
                dst.sx     = sf.sx * sc;
                dst.sxx    = sf.sxx * sc;
                dst.sxxx   = sf.sxxx * sc;
                dst.sxxxx  = sf.sxxxx * sc;
                dst.sy     = sf.sy * sc;
                dst.sxy    = sf.sxy * sc;
                dst.sxxy   = sf.sxxy * sc;
                dst.ew_tok = sf.ew_tok * sc;
                dst.ew_ms  = sf.ew_ms * sc;
            }
            break;
        }
    band_ = b;
}

double DraftPolicy::accept_rate(int i, double conf) const {
    conf = unit(conf);
    const int p = std::clamp(i, 0, kOddsPos - 1), b = std::min((int) (conf * kOddsBins), kOddsBins - 1);
    return (held_[(size_t) p][(size_t) b] + kPriorN * conf) / (seen_[(size_t) p][(size_t) b] + kPriorN);
}

void DraftPolicy::chain(const float* conf, int n, double* q) const {
    double all = 1.0;
    for (int i = 0; i < n; ++i) q[i] = all *= accept_rate(i, conf[i]);
}

double DraftPolicy::tokens(const double* q, int k) {
    double e = 1.0;
    for (int i = 0; i < k; ++i) e += q[i];
    return e;
}

bool DraftPolicy::stale(int rows) const {
    return cost_n_[(size_t) band_][rows] > 0 && rounds_ - last_[(size_t) band_][rows] > kStale;
}

bool DraftPolicy::fit_curve(int band, double curve[kMaxT + 1], double& c0, double& c1, double* d_out,
                            bool* fit_ready_out) const {
    const Fit& f = fit_[(size_t) band];
    if (d_out != nullptr) *d_out = 0.0;
    if (fit_ready_out != nullptr) *fit_ready_out = false;
    if (!(f.n > 0.0) || !(f.sw > 0.0)) return false;
    curve[0] = 0.0;
    const double my = f.sy / f.sw, mx = f.sx / f.sw;
    if (!std::isfinite(my) || !(my > 0.0) || !std::isfinite(mx)) return false;
    const double e2 = f.sxx / f.sw, e3 = f.sxxx / f.sw, e4 = f.sxxxx / f.sw;
    const double ey1 = f.sxy / f.sw, ey2 = f.sxxy / f.sw;
    const double m2 = std::max(0.0, e2 - mx * mx);
    const bool ready = f.n >= kFitMinN && m2 > kFitMinVarX;
    if (fit_ready_out != nullptr) *fit_ready_out = ready;
    if (!ready) {
        c0 = my / (1.0 + kFitPriorSlope * mx);
        c1 = kFitPriorSlope * c0;
        for (int r = 1; r <= kMaxT; ++r) curve[r] = c0 + c1 * (double) (r - 1);
        return true;
    }
    // Centered ridge-regularized convex-or-linear quadratic fit y(x) = my + b*u + d*(u^2 - m2), u = x - mx, d >= 0.
    const double m3 = e3 - 3.0 * mx * e2 + 2.0 * mx * mx * mx;
    const double m4 = std::max(0.0, e4 - 4.0 * mx * e3 + 6.0 * mx * mx * e2 - 3.0 * mx * mx * mx * mx);
    const double r1 = ey1 - mx * my;
    const double r2 = (ey2 - 2.0 * mx * ey1 + mx * mx * my) - m2 * my;
    const double a11 = m2, a12 = m3, a22 = std::max(0.0, m4 - m2 * m2) + kQuadRidge / f.sw;
    const double det = a11 * a22 - a12 * a12;
    double b = r1 / m2, d = 0.0;
    if (det > 1e-12) {
        b = (a22 * r1 - a12 * r2) / det;
        d = (a11 * r2 - a12 * r1) / det;
    }
    // Exact KKT projection onto convex-or-linear (d >= 0) and non-decreasing linear fallback (b >= 0 when d == 0).
    if (!std::isfinite(d) || d < 0.0) {
        d = 0.0;
        b = r1 / m2;
    }
    if (!std::isfinite(b)) {
        b = 0.0;
        d = 0.0;
    }
    if (d == 0.0 && b < 0.0) b = 0.0;

    double raw[kMaxT + 1];
    for (int r = 1; r <= kMaxT; ++r) {
        const double u = (double) (r - 1) - mx;
        raw[r] = my + b * u + d * (u * u - m2);
    }
    const int mid = std::clamp((int) std::llround(mx) + 1, 1, kMaxT);
    const double floor_ms = std::max(1e-3, 0.05 * my);
    curve[mid] = std::max(floor_ms, raw[mid]);
    for (int r = mid + 1; r <= kMaxT; ++r) curve[r] = std::max(curve[r - 1], raw[r]);
    for (int r = mid - 1; r >= 1; --r) curve[r] = std::clamp(raw[r], floor_ms, curve[r + 1]);
    c0 = curve[1];
    c1 = std::max(0.0, b);
    if (d_out != nullptr) *d_out = d;
    return true;
}

double DraftPolicy::row_ms(int rows) const {
    rows = std::clamp(rows, 1, kMaxT);
    double curve[kMaxT + 1], c0 = 0.0, c1 = 0.0;
    if (fit_curve(band_, curve, c0, c1)) return curve[rows];
    return cost_ms(rows);
}

double DraftPolicy::sample_cap(int rows) const {
    const auto& c = cost_[(size_t) band_];
    const auto& cn = cost_n_[(size_t) band_];
    if (cn[rows] > 0) return kOutlier * c[rows];
    for (int u = rows + 1; u <= kMaxT; ++u)   // (a size not measured yet: twice a larger one's, else the shape's step up)
        if (cn[u] > 0) return kOutlier * c[u];
    for (int u = rows - 1; u >= 1; --u)
        if (cn[u] > 0) return kOutlier * c[u] * kShape[rows] / kShape[u];
    return std::numeric_limits<double>::infinity();
}

void DraftPolicy::plan(const double* const* q, const int* len, const int* cap, int n, int max_rows, int fixed_rows,
                       double fixed_tokens, int* rows) const {
    max_rows = std::min(max_rows, max_t_);
    std::vector<int> top((size_t) std::max(n, 0)), at((size_t) std::max(n, 0), 1);
    for (int i = 0; i < n; ++i) {
        top[(size_t) i] = std::max(0, std::min(len[i], cap[i] - 1));   // (the most drafts window i can take)
        rows[i] = 1;
    }
    const int base = fixed_rows + n;
    if (n <= 0 || base >= max_rows) return;   // (no row left for a draft)
    // the drafts in the order they are likeliest to hold, across the windows (a window's chain only falls, so its
    // own order is kept): for every size of the step, its first drafts are the most tokens that size can commit
    const Fit& f = fit_[(size_t) band_];
    double curve[kMaxT + 1], c0 = 0.0, c1 = 0.0;
    bool fit_ready = false;
    const bool has_curve = fit_curve(band_, curve, c0, c1, nullptr, &fit_ready);
    const auto r_ms = [&](int r) { return has_curve ? curve[std::clamp(r, 1, kMaxT)] : cost_ms(r); };
    const bool use_dink = fit_ready && f.ew_ms > 0.0 && f.ew_tok > 0.0;
    const double lam = use_dink ? f.ew_tok / f.ew_ms : 0.0;
    std::vector<int> order;
    double tok = fixed_tokens + n;
    double best_v = use_dink ? (tok - lam * r_ms(base)) : (tok / r_ms(base));
    int best_r = base;
    for (int r = base; r < max_rows;) {
        int bi = -1;
        double bq = -1.0;
        for (int i = 0; i < n; ++i)
            if (at[(size_t) i] - 1 < top[(size_t) i] && q[i][at[(size_t) i] - 1] > bq)
                bq = q[i][at[(size_t) i] - 1], bi = i;
        if (bi < 0) break;
        order.push_back(bi);
        ++at[(size_t) bi];
        tok += bq;
        ++r;
        const double v = use_dink ? (tok - lam * r_ms(r)) : (tok / r_ms(r));
        if (v > best_v) best_v = v, best_r = r;
    }
    const int planned = best_r - base;
    for (int j = 0; j < planned; ++j) ++rows[order[(size_t) j]];
    // While the cost curve is not yet identifiable (too few observations or low spread in rows), add one
    // confident draft beyond the plan so the fit observes larger window sizes without per-bucket blacklisting.
    if (!fit_ready && planned < (int) order.size()) {
        const int i = order[(size_t) planned];
        if (q[i][rows[i] - 1] >= kTryOdds) ++rows[i];
    }
}

int DraftPolicy::window(const double* q, int n, int cap) const {
    int rows = 1;
    plan(&q, &n, &cap, 1, kMaxT, 0, 0.0, &rows);
    return rows;
}

void DraftPolicy::observe_cost(int rows, double ms, double committed) {
    rows = std::clamp(rows, 1, kMaxT);
    rounds_ += 1.0;
    if (!std::isfinite(ms) || !(ms > 0.0)) return;
    // Smooth per-band convex-or-linear cost fit with cold-burst clamping; thresholded tail damping attenuates
    // extreme T=16 lookup jumps while keeping normal DSpark window spreads (dx <= 4) unweighted.
    Fit& f = fit_[(size_t) band_];
    const double x = (double) (rows - 1);
    const bool has_mean = f.n >= 1.0 && f.sw > 0.0;
    const double mx = has_mean ? f.sx / f.sw : x;
    const double my = has_mean ? f.sy / f.sw : 0.0;
    const double pred = f.n >= 4.0 ? row_ms(rows) : 0.0;
    double ms_fit = ms;
    double wf = 1.0;
    if (pred > 0.0 && ms > kFitSpike * pred && !(x <= mx && ms <= my)) {
        ms_fit = kFitSpike * pred;
        wf = kOutlierW;
    }
    const double dx = has_mean ? std::max(0.0, x - mx) : 0.0;
    const double dx_far = std::max(0.0, dx - 4.0);
    const double w_lev = wf / (1.0 + 0.50 * dx_far * dx_far);
    const double x2 = x * x, x3 = x2 * x, x4 = x2 * x2;
    f.n     = kFitDecay * f.n     + wf;
    f.sw    = kFitDecay * f.sw    + w_lev;
    f.sx    = kFitDecay * f.sx    + w_lev * x;
    f.sxx   = kFitDecay * f.sxx   + w_lev * x2;
    f.sxxx  = kFitDecay * f.sxxx  + w_lev * x3;
    f.sxxxx = kFitDecay * f.sxxxx + w_lev * x4;
    f.sy    = kFitDecay * f.sy    + w_lev * ms_fit;
    f.sxy   = kFitDecay * f.sxy   + w_lev * x * ms_fit;
    f.sxxy  = kFitDecay * f.sxxy  + w_lev * x2 * ms_fit;
    if (std::isfinite(committed) && committed > 0.0) {
        f.ew_tok = kLamDecay * f.ew_tok + wf * committed;
        f.ew_ms  = kLamDecay * f.ew_ms  + wf * ms_fit;
    }
    // Also maintain raw per-size EMA for cost_text() diagnostics.
    double& c = cost_[(size_t) band_][rows];
    double& cn = cost_n_[(size_t) band_][rows];
    const double cap = sample_cap(rows), w = ms > cap ? kOutlierW : 1.0;
    ms = std::min(ms, cap);
    if (stale(rows)) {
        c = ms;
        cn = kProbes;
    } else {
        const double a = w * std::max(kCostAlpha, 1.0 / (cn + w));
        c = cn > 0 ? (1.0 - a) * c + a * ms : ms;
        cn += w;
    }
    last_[(size_t) band_][rows] = rounds_;
}

void DraftPolicy::observe_drafts(const float* conf, int offered, int accepted) {
    // draft i was verified with every draft before it kept (i <= accepted); it held when i < accepted
    for (int i = 0; i < offered && i <= accepted; ++i) {
        const double c = unit(conf[i]);
        const size_t p = (size_t) std::min(i, kOddsPos - 1), b = (size_t) std::min((int) (c * kOddsBins), kOddsBins - 1);
        held_[p][b] = kOddsDecay * held_[p][b] + (i < accepted ? 1.0 : 0.0);
        seen_[p][b] = kOddsDecay * seen_[p][b] + 1.0;
    }
}

double DraftPolicy::marginal_row_cost(int base_rows, double base_tokens) const {
    base_rows = std::clamp(base_rows, 1, kMaxT);
    base_tokens = (std::isfinite(base_tokens) && base_tokens > 1.0) ? base_tokens : 1.0;
    const Fit& f = fit_[(size_t) band_];
    const int r0 = std::min(base_rows, kMaxT - 1);
    if (f.n > 0.0 && f.sw > 0.0) {
        const double dc = std::max(0.0, row_ms(r0 + 1) - row_ms(r0));
        const double var_x = (f.sw * f.sxx - f.sx * f.sx) / (f.sw * f.sw);
        const bool fit_ready = f.n >= kFitMinN && var_x > kFitMinVarX;
        if (fit_ready && f.ew_ms > 0.0 && f.ew_tok > 0.0) return (f.ew_tok / f.ew_ms) * dc;
        return (base_tokens / std::max(row_ms(base_rows), 1e-6)) * dc;
    }
    return (base_tokens / kShape[base_rows]) * (kShape[r0 + 1] - kShape[r0]);
}

std::string DraftPolicy::cost_text() const {
    static const char* const kName[kBands] = {"ctx<8K:", "ctx<64K:", "ctx>=64K:"};
    std::string s;
    char b[48];
    for (int k = 0; k < kBands; ++k) {
        std::string row;
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[(size_t) k][t] > 0) {
                std::snprintf(b, sizeof b, " %d:%.1f(%.0f)", t, cost_[(size_t) k][t], cost_n_[(size_t) k][t]);
                row += b;
            }
        if (row.empty()) continue;
        double curve[kMaxT + 1], c0 = 0.0, c1 = 0.0, qd = 0.0;
        if (fit_curve(k, curve, c0, c1, &qd)) {
            char fb[128];
            const Fit& f = fit_[(size_t) k];
            const bool has_q = qd >= 0.005;
            if (f.ew_ms > 0.0 && has_q)
                std::snprintf(fb, sizeof fb, " [fit %.1f+%.1f*(T-1) q=%.2f lam=%.1f/s]", c0, c1, qd,
                              1000.0 * f.ew_tok / f.ew_ms);
            else if (f.ew_ms > 0.0)
                std::snprintf(fb, sizeof fb, " [fit %.1f+%.1f*(T-1) lam=%.1f/s]", c0, c1, 1000.0 * f.ew_tok / f.ew_ms);
            else if (has_q)
                std::snprintf(fb, sizeof fb, " [fit %.1f+%.1f*(T-1) q=%.2f]", c0, c1, qd);
            else
                std::snprintf(fb, sizeof fb, " [fit %.1f+%.1f*(T-1)]", c0, c1);
            row += fb;
        }
        s += (s.empty() ? "" : " | ") + std::string(kName[k]) + row;
    }
    return s;
}

}  // namespace maya::spec
