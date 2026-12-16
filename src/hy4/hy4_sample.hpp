// maya-hy4's sampling from whole rows of logits (hy4_main.cpp's serve loop), the part with no GPU in it: a row's largest
// value, its distribution without a sorted copy of the vocabulary, plain sampling's weights, and a request's penalties.
// mm3_sample.hpp is the reference, tests/hy4_sample_test.cpp checks against it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "mm3_sample.hpp"

namespace hy4 {

// The largest value's index (of equals the lowest): the maximum first, in 16 lanes - a loop the compiler vectorizes,
// where one that carries the index goes a value at a time (a row of logits is 120 thousand, a decode round reads a few)
// - then the first index that holds it
inline int argmax(const float* r, int n) {
    int i = 0;
    float mx = r[0];
    if (n >= 32) {
        float m[16];
        for (int j = 0; j < 16; ++j) m[j] = r[j];
        for (i = 16; i + 16 <= n; i += 16)
            for (int j = 0; j < 16; ++j) m[j] = r[i + j] > m[j] ? r[i + j] : m[j];
        for (int j = 0; j < 16; ++j) mx = m[j] > mx ? m[j] : mx;
    }
    for (; i < n; ++i) mx = r[i] > mx ? r[i] : mx;
    for (i = 0; i + 16 <= n; i += 16) {
        int any = 0;
        for (int j = 0; j < 16; ++j) any |= r[i + j] == mx;
        if (any) break;
    }
    for (; i < n; ++i)
        if (r[i] == mx) return i;
    int b = 0;   // (a NaN among them: the plain walk)
    for (i = 1; i < n; ++i)
        if (r[i] > r[b]) b = i;
    return b;
}

// A row's next-token distribution, as mm3::sample::dist gives it, without a copy of the whole row where it is not
// needed: greedy without penalties is the row's argmax (ties: the lower id); sampling without penalties takes the
// tokens within 40 nats of the top (temperature-scaled) - the rest hold under 1e-12 of the mass - to mm3's candidate
// form.  Penalties: the whole row (maya-hy4's serve loop has put them on the row before: Penalties).
// (top: the row's largest value's index when the engine has it - Model::row_top - else -1, the walk)
inline std::vector<std::pair<int, double>> row_dist(const float* row, int V, const mm3::sample::Req& r,
                                                    const std::vector<int>& hist, int top = -1) {
    if (mm3::sample::penalised(r)) return mm3::sample::dist(row, V, r, hist);
    int b = top;
    if (b < 0) {
        b = 0;
        for (int i = 1; i < V; ++i)
            if (row[i] > row[b]) b = i;
    }
    if (!(r.temperature > 0.0f)) return {{b, 1.0}};
    if (r.top_k > 0 && r.top_k < V) {
        // top_k: the k largest (ties: the lower id, as dist_c's sort) without sorting the row - every block of 1024's
        // largest value (a pass), the k-th largest of those a floor the k largest are all at or above (k distinct
        // values reach it), the values at or above it (a second pass: a few hundred) to dist_c
        const int bs = 1024, nb = (V + bs - 1) / bs;
        const size_t k = (size_t) r.top_k;
        if ((size_t) nb >= k) {
            std::vector<float> bm((size_t) nb);
            for (int q = 0; q < nb; ++q) {
                const int a0 = q * bs, a1 = std::min(V, a0 + bs);
                float mx = row[a0];
                for (int i = a0 + 1; i < a1; ++i) mx = row[i] > mx ? row[i] : mx;
                bm[(size_t) q] = mx;
            }
            std::nth_element(bm.begin(), bm.begin() + (long) (k - 1), bm.end(), std::greater<float>());
            const float floor_v = bm[k - 1];
            std::vector<std::pair<int, float>> c;
            for (int i = 0; i < V; ++i)
                if (row[i] >= floor_v) c.push_back({i, row[i]});
            return mm3::sample::dist_c(std::move(c), {}, {}, r, hist);
        }
    }
    const float cut = row[b] - 40.0f * r.temperature;
    if (!(r.top_k > 0) && !(r.top_p < 1.0f) && !(r.min_p > 0.0f)) {
        // plain sampling: the softmax itself, nothing to cut or sort - the top first, the others by id (a draw from
        // them is a draw from the distribution, whatever their order)
        std::vector<std::pair<int, double>> d;
        d.push_back({b, 1.0});
        double z = 1.0;
        const double inv_t = 1.0 / r.temperature;
        for (int i = 0; i < V; ++i)
            if (i != b && row[i] >= cut) {
                const double q = std::exp((double) (row[i] - row[b]) * inv_t);
                d.push_back({i, q});
                z += q;
            }
        for (auto& e : d) e.second /= z;
        return d;
    }
    std::vector<std::pair<int, float>> c;
    for (int i = 0; i < V; ++i)
        if (row[i] >= cut) c.push_back({i, row[i]});
    return mm3::sample::dist_c(std::move(c), {}, {}, r, hist);
}

// Plain sampling (a temperature, no penalties, no top_k / top_p / min_p): a row's weights e[i] = exp((x_i - max) / T)
// in float (a polynomial on [-0.5, 0.5] after the power of two, ~1e-7 relative - a loop the compiler vectorizes), their
// sum, and a walk over them only for a draw: a round's few rows cost a pass each, not a sorted copy of the vocabulary
inline float exp_neg(float x) {   // x <= 0
    x = x < -87.0f ? -87.0f : x;
    const float t = x * 1.44269504f;
    const float n = (t + 12582912.0f) - 12582912.0f;   // (round to nearest)
    const float f = t - n;
    const float p =
        1.0f + f * (0.693147182f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f +
                                                                                   f * (0.00133335581f + f * 0.000154035304f)))));
    int32_t bits;
    std::memcpy(&bits, &p, 4);
    bits += (int32_t) n << 23;
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}
struct Weights {
    int top = 0;
    double z = 0;
    std::vector<float> e;
    void of(const float* row, int V, float temperature, int top_known = -1) {
        top = top_known >= 0 ? top_known : argmax(row, V);
        e.resize((size_t) V);
        const float m = row[top], it = 1.0f / temperature;
        float* w = e.data();
        for (int i = 0; i < V; ++i) w[i] = exp_neg((row[i] - m) * it);
        float part[16] = {0};
        int i = 0;
        for (; i + 16 <= V; i += 16)
            for (int j = 0; j < 16; ++j) part[j] += w[i + j];
        double sz = 0;
        for (int j = 0; j < 16; ++j) sz += part[j];
        for (; i < V; ++i) sz += w[i];
        z = sz;
    }
    double p(int t) const { return e[(size_t) t] / z; }
    // a draw (u in [0, 1)), without `skip` (renormalised; -1: none)
    int draw(double u, int skip = -1) const {
        double tot = z - (skip >= 0 ? e[(size_t) skip] : 0.0);
        if (!(tot > 0)) return top;
        double target = u * tot, acc = 0;
        int last = top;
        for (int i = 0; i < (int) e.size(); ++i) {
            if (i == skip) continue;
            acc += e[(size_t) i];
            last = i;
            if (acc > target) return i;
        }
        return last;
    }
};
inline bool plain_sampling(const mm3::sample::Req& r) {
    return r.temperature > 0.0f && !mm3::sample::penalised(r) && !(r.top_k > 0) && !(r.top_p < 1.0f) &&
           !(r.min_p > 0.0f);
}

// A request's penalties (llama.cpp's repeat, frequency and presence over the last n tokens), put on a row of logits in
// place: only the window's own ids change, so the row is then read as one without penalties - no copy, no sort.  The same
// values as mm3::sample::dist_c gives them.  The window's counts are carried from row to row: a long history
// (penalty_last_n=-1) is counted once.
struct Penalties {
    bool on = false;
    int n = 0;                  // (the window, < 0: all)
    float repeat = 1.0f, freq = 0.0f, present = 0.0f;
    std::vector<int> cnt, at;   // (by id: how often in the window; its place in ids)
    std::vector<int> ids;       // (the window's, each once)
    size_t lo = 0, hi = 0;      // (the history's tokens counted: lo .. hi - 1)

    // r's penalties, for an answer of its own; r is a request without any from then on
    void take(mm3::sample::Req& r, int V) {
        *this = Penalties();
        on = mm3::sample::penalised(r);
        if (on) {
            n = r.pen_n;
            repeat = r.pen_repeat;
            freq = r.pen_freq;
            present = r.pen_present;
            cnt.assign((size_t) V, 0);
            at.assign((size_t) V, 0);
        }
        r.pen_n = 0;
    }
    // the row after hist, which only grows from call to call: each row once (it keeps the penalties).  top: the row's largest
    // value's index, of equals the lowest (-1: not known) -> the same of the row with its penalties
    int apply(float* row, const std::vector<int>& hist, int top) {
        if (!on) return top;
        const size_t from = n < 0 || hist.size() <= (size_t) n ? 0 : hist.size() - (size_t) n;
        if (hi == 0) lo = hi = from;
        for (; hi < hist.size(); ++hi) count(hist[hi], 1);
        for (; lo < from; ++lo) count(hist[lo], -1);
        const float was = top >= 0 ? row[top] : 0.0f;
        for (const int t : ids) {
            float& x = row[t];
            if (repeat > 0.0f && repeat != 1.0f) x = x > 0 ? x / repeat : x * repeat;
            x -= freq * (float) cnt[(size_t) t] + present;
        }
        // (a top that is lower now: any other may be the largest.  Else it is still the largest of those not in the window)
        if (top < 0 || row[top] < was) return argmax(row, (int) cnt.size());
        for (const int t : ids)
            if (row[t] > row[top] || (row[t] == row[top] && t < top)) top = t;
        return top;
    }

  private:
    void count(int t, int d) {
        if (t < 0 || (size_t) t >= cnt.size()) return;   // (outside the vocabulary)
        int& c = cnt[(size_t) t];
        if (c == 0) {
            at[(size_t) t] = (int) ids.size();
            ids.push_back(t);
        }
        c += d;
        if (c == 0) {   // (the last one takes its place)
            const int i = at[(size_t) t];
            ids[(size_t) i] = ids.back();
            at[(size_t) ids.back()] = i;
            ids.pop_back();
        }
    }
};

}  // namespace hy4
