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

// exp(x) for x <= 0 in float: a polynomial on [-0.5, 0.5] after the power of two, a loop the compiler vectorizes.  ~1e-7
// relative near 0, under 1e-5 down to -87 (the argument's own rounding).  Always inlined: a call would keep the loops over
// a row at a value at a time
#if defined(_MSC_VER) && !defined(__clang__)
__forceinline
#else
__attribute__((always_inline)) inline
#endif
float exp_neg(float x) {   // x <= 0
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

// The k largest values of a row (ties: the lower id first, as dist_c sorts) and perhaps a few more, without sorting it:
// every block of 128's largest value, the k-th largest of those a floor the k largest are all at or above (k values reach
// it), then the values at or above it from the blocks that hold any.  For k up to the number of blocks
constexpr int kRowBlock = 128;
inline std::vector<std::pair<int, float>> row_largest(const float* row, int V, size_t k) {
    constexpr int bs = kRowBlock;
    const int nb = (V + bs - 1) / bs;
    std::vector<float> bm((size_t) nb);
    for (int q = 0; q < nb; ++q) {
        const float* x = row + (size_t) q * bs;
        const int n = std::min(bs, V - q * bs);
        float mx = x[0];
        int i = 0;
        if (n == bs) {
            float m[16];
            for (int j = 0; j < 16; ++j) m[j] = x[j];
            for (i = 16; i < bs; i += 16)
                for (int j = 0; j < 16; ++j) m[j] = x[i + j] > m[j] ? x[i + j] : m[j];
            for (int j = 0; j < 16; ++j) mx = m[j] > mx ? m[j] : mx;
        }
        for (; i < n; ++i) mx = x[i] > mx ? x[i] : mx;
        bm[(size_t) q] = mx;
    }
    std::vector<float> o(bm);
    std::nth_element(o.begin(), o.begin() + (long) (k - 1), o.end(), std::greater<float>());
    // (a hair lower: dist_c sorts by x / T, where two values next to each other may be equal and the lower id goes first)
    const float at = o[k - 1], least = std::isfinite(at) ? at - std::fabs(at) * 1e-6f : at;
    std::vector<std::pair<int, float>> c;
    for (int q = 0; q < nb; ++q)
        if (bm[(size_t) q] >= least)
            for (int i = q * bs; i < std::min(V, (q + 1) * bs); ++i)
                if (row[i] >= least) c.push_back({i, row[i]});
    return c;
}

// A row's distribution with a temperature and any of top_k, top_p and min_p, for lists of any length.  What is kept is a
// prefix of the row sorted, so only where it ends needs an order: the ids go into buckets by their distance from the top
// (u = (top - x) / T, with dist_c's own rounding), up to the bucket the prefix must have ended in.  The first 8 units are
// tried alone (nearly always enough), then 40: what lies past them holds under 1e-12 of the mass.  Lists of up to 4096 are
// sorted, and are dist_c's to the bit.  Longer ones are sorted only in the buckets the end can lie in.
// top_p's share is of the whole row's sum, taken in float.  Where its error could move the end, it is taken again in double
inline std::vector<std::pair<int, double>> row_cut(const float* row, int V, float T, int top_k, float top_p, float min_p,
                                                   int top) {
    constexpr int nb = 2048;
    constexpr double err = 1e-5;   // (the float sum's, relative, at most)
    const size_t k = top_k > 0 && top_k < V ? (size_t) top_k : 0;
    const bool tp = top_p < 1.0f, share = tp && k == 0;   // (with a top_k the sum is its k ids': all of them listed)
    const float v0 = row[top] / T;
    static thread_local std::vector<float> us;
    us.resize((size_t) V);
    float* const u = us.data();
    for (int i = 0; i < V; ++i) {
        const float d = v0 - row[i] / T;
        u[i] = d >= 0 ? d : 1e30f;   // (not a number: never kept, nothing in the sum)
    }
    double S = 0;
    if (share)
        for (int i = 0; i < V; i += 256) {
            const int n = std::min(256, V - i);
            float part[16] = {0}, w[256];
            for (int j = 0; j < n; ++j) w[j] = exp_neg(-u[i + j]);
            int j = 0;
            for (; j + 16 <= n; j += 16)
                for (int l = 0; l < 16; ++l) part[l] += w[j + l];
            for (int l = 0; l < 16; ++l) S += part[l];
            for (; j < n; ++j) S += w[j];
        }
    float most = 40.0f;
    if (min_p > 0.0f && !(tp && k)) most = std::min(most, std::max(0.0f, -std::log(min_p)) + 1e-3f);
    static thread_local std::vector<std::pair<int, float>> c;   // (id, u, by id)
    std::vector<int> cnt;
    std::vector<double> sum;
    float scale = 0;
    for (float r = std::min(8.0f, most);; r = most) {
        c.clear();
        cnt.assign(nb + 1, 0);
        sum.assign(nb, 0.0);
        scale = (float) nb / r;
        double W = 0;
        for (int i = 0; i < V; i += 16) {
            const int n = std::min(16, V - i);
            int any = 0;
            for (int j = 0; j < n; ++j) any |= u[i + j] <= r;
            if (!any) continue;
            for (int j = i; j < i + n; ++j)
                if (u[j] <= r) {
                    c.push_back({j, u[j]});
                    const int b = std::min(nb - 1, (int) (u[j] * scale));
                    ++cnt[(size_t) b];
                    if (share) {
                        const double w = exp_neg(-u[j]);
                        sum[(size_t) b] += w;
                        W += w;
                    }
                }
        }
        if (r >= most || (k && c.size() >= k) || (share && W >= top_p * S * (1 + 4 * err))) break;
    }
    if (c.empty()) return {{top, 1.0}};   // (not a number)
    // the buckets the end can lie in: first .. last
    int first = nb - 1, last = nb - 1;
    const auto ends = [&](int b) { first = std::min(first, b); };
    if (min_p > 0.0f) ends(std::min(nb - 1, (int) (std::max(0.0f, -std::log(min_p) - 1e-3f) * scale)));
    size_t n = 0;
    double W = 0;
    for (int b = 0; b < nb; ++b) {
        n += (size_t) cnt[(size_t) b];
        W += sum[(size_t) b];
        if (share && W >= top_p * S * (1 - 4 * err)) ends(b);
        if (k && n >= k) ends(b);
        if ((k && n >= k) || (share && W >= top_p * S * (1 + 4 * err))) {
            last = b;
            break;
        }
    }
    if (tp && k) first = 0;   // (the share of the k ids' sum: anywhere)
    // into the buckets' order
    std::vector<size_t> at(nb + 1, 0);
    for (int b = 0; b < nb; ++b) at[(size_t) b + 1] = at[(size_t) b] + (b <= last ? (size_t) cnt[(size_t) b] : 0);
    const std::vector<size_t> from(at);
    n = at[nb];
    std::vector<std::pair<int, float>> v(n);
    for (const auto& e : c) {
        const int b = std::min(nb - 1, (int) (e.second * scale));
        if (b <= last) v[at[(size_t) b]++] = e;
    }
    const bool whole = n <= 4096;
    const auto sorted = [&](int lo, int hi) { for (int b = lo; b < hi; ++b)
        if (cnt[(size_t) b] > 1)
            std::sort(v.begin() + (long) from[(size_t) b], v.begin() + (long) from[(size_t) b + 1], [&](const auto& x, const auto& y) {
                if (x.second != y.second) return x.second < y.second;
                const float a = row[x.first] / T, b = row[y.first] / T;   // (a hair apart: the same distance, rounded)
                return a > b || (a == b && x.first < y.first);
            }); };
    sorted(whole ? 0 : first, last + 1);
    // dist_c's walk
    if (k) n = std::min(n, k);
    std::vector<std::pair<int, double>> out(n);
    double all = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i] = {v[i].first, std::exp((double) -v[i].second)};
        all += out[i].second;
    }
    if (!share) S = all;
    const auto walk = [&](double slack, bool& near) {
        double cum = 0;
        for (size_t i = 0; i < n; ++i) {
            cum += out[i].second / S;
            // (the top's is 1.  It need not be out[0]: the first buckets of a long list are not sorted)
            if (min_p > 0.0f && out[i].second < (double) min_p) return std::max<size_t>(1, i);
            if (tp && std::fabs(cum - top_p) <= slack) near = true;
            if (tp && cum >= top_p) return i + 1;
        }
        return n;
    };
    bool near = false;
    size_t keep = walk(share ? 2 * err : 0.0, near);
    if (share && near) {
        S = 0;
        for (int i = 0; i < V; ++i) S += std::exp((double) -u[i]);
        keep = walk(0.0, near);
    }
    if (!whole && keep <= 4096 && first > 0) {   // (a short list after all: in dist_c's order too)
        sorted(0, first);
        for (size_t i = 0; i < keep; ++i) out[i] = {v[i].first, std::exp((double) -v[i].second)};
    }
    out.resize(keep);
    double s2 = 0;
    for (const auto& e : out) s2 += e.second;
    for (auto& e : out) e.second /= s2;
    return out;
}

// A row's next-token distribution, as mm3::sample::dist gives it, without a sorted copy of the whole row: greedy is the
// row's largest value (ties: the lower id), a short top_k list goes to mm3's candidate form, every other cut to row_cut.
// Penalties: the whole row (maya-hy4's serve loop has put them on the row before: Penalties).
// (top: the row's largest value's index when the engine has it - Model::row_top - else -1, the walk)
inline std::vector<std::pair<int, double>> row_dist(const float* row, int V, const mm3::sample::Req& r,
                                                    const std::vector<int>& hist, int top = -1) {
    if (mm3::sample::penalised(r)) return mm3::sample::dist(row, V, r, hist);
    const int b = top >= 0 ? top : argmax(row, V);
    if (!(r.temperature > 0.0f)) return {{b, 1.0}};
    if (r.top_k > 0 && r.top_k < V && r.top_k <= (V + kRowBlock - 1) / kRowBlock)
        return mm3::sample::dist_c(row_largest(row, V, (size_t) r.top_k), {}, {}, r, hist);
    if (r.top_k > 0 || r.top_p < 1.0f || r.min_p > 0.0f)
        return row_cut(row, V, r.temperature, r.top_k, r.top_p, r.min_p, b);
    // plain sampling: the softmax itself, nothing to cut or sort - the top first, the others by id (a draw from them is a
    // draw from the distribution, whatever their order), without those 40 nats under the top
    const float cut = row[b] - 40.0f * r.temperature;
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

// Plain sampling (a temperature, no penalties, no top_k / top_p / min_p): a row's weights e[i] = exp((x_i - max) / T)
// in float (exp_neg), their sum, and a walk over them only for a draw: a round's few rows cost a pass each, not a sorted copy of the vocabulary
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
