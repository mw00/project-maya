#pragma once
#include "mm3_sample.hpp"
#include <cstdlib>
namespace hy4 {
using ToppList = std::vector<std::pair<int, float>>;
enum class ToppStep { skip, sampled, failed };
inline bool topp_enabled(const char* v) { return v && v[0] == '1' && !v[1]; }
inline bool topp_on() { static const bool on = topp_enabled(std::getenv("HY4_GPU_TOPP")); return on; }

// A miss uses the logits already computed. Match row_dist's floor and mask -inf.
inline bool topp_fallback(ToppList& c, const float* row, int n, float t) {
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(row[i]) || row[i] == INFINITY) return false;
        mx = std::max(mx, row[i]);
    }
    const float floor = mx - 40.0f * t;
    for (int i = 0; i < n; ++i) {
        if (row[i] == -INFINITY || row[i] < floor) continue;
        if (!std::isfinite(row[i] / t)) return false;
        c.emplace_back(i, row[i]);
    }
    return !c.empty();
}

// Called only for k == 0. A bypass leaves the original forward, RNG and error path in charge.
template<class Engine, class State>
ToppStep try_topp(bool on, Engine& model, State& s, float* row, std::string& error) {
    if (!on || s.spec || s.lk.on || model.n_seq() != 1) return ToppStep::skip;
    const auto& r = s.r;
    const float t = r.temperature, p = r.top_p;
    if (r.top_k != 0 || !(t > 0 && std::isnormal(t) && p > 0 && p < 1) || r.min_p != 0 ||
        mm3::sample::penalised(r) || !model.gpu_topp()) return ToppStep::skip;
    ToppList c;
    if (!model.forward_topp(s.tok, s.state.size(), t, p, c, row, error)) return ToppStep::failed;
    mm3::sample::Req q;
    q.temperature = t;
    q.top_k = 0;
    q.top_p = c.empty() ? p : 1.0f;  // Only normalize a certified prefix.
    if (c.empty() && !topp_fallback(c, row, model.vocab(), t)) {
        error = "invalid nucleus logits";
        return ToppStep::failed;
    }
    const auto d = mm3::sample::dist_c(std::move(c), {}, {}, q, {});
    if (d.empty() || std::any_of(d.begin(), d.end(), [](auto x) { return !(x.second > 0 && x.second <= 1); })) {
        error = "invalid nucleus distribution";
        return ToppStep::failed;
    }
    s.state.push_back(s.tok);
    s.tok = mm3::sample::draw(d, s.rng);
    return ToppStep::sampled;
}

// Pass winners by value. No kernel reads a host proposal after the next request starts.
struct ToppCut {
    float mx, floor, best, last;
    int id, count, ids[64];
    float values[64];
};
inline bool topp_propose(ToppList& c, float t, int vocab, ToppCut& cut) {
    if (c.empty()) return false;
    cut.mx = -INFINITY;
    for (auto [id, x] : c) {
        if (id < 0 || id >= vocab || !std::isfinite(x) || !std::isfinite(x / t)) return false;
        cut.mx = std::max(cut.mx, x);
    }
    cut.floor = cut.mx - 40.0f * t;
    c.erase(std::remove_if(c.begin(), c.end(), [&](auto x) { return x.second < cut.floor; }), c.end());
    cut.count = (int) std::min<size_t>(64, c.size());
    std::partial_sort(c.begin(), c.begin() + cut.count, c.end(), [t](auto a, auto b) {
        const float x = a.second / t, y = b.second / t;
        return x == y ? a.first < b.first : x > y;
    });
    c.resize(cut.count);
    for (int i = 0; i < cut.count; ++i) {
        cut.ids[i] = c[i].first;
        cut.values[i] = c[i].second;
        for (int j = 0; j < i; ++j) if (cut.ids[j] == cut.ids[i]) return false;
    }
    cut.best = c.front().second / t;
    cut.last = c.back().second / t;
    cut.id = c.back().first;
    return true;
}

// The last winner's global rank detects missing tokens, including ties. Fall back on close cuts.
inline bool topp_certify(ToppList& c, float t, float p, double z, int rank) {
    if (c.empty() || rank != (int) c.size() || !std::isfinite(z) || z < 1) return false;
    const float best = c.front().second / t;
    double sum = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        sum += std::exp(double(c[i].second / t - best));
        if (std::abs(sum - p * z) <= 1e-8 * z) return false;
        if (sum > p * z) { c.resize(i + 1); return true; }
    }
    return false;
}
}  // namespace hy4
