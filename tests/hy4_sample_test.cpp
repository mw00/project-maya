// maya-hy4's sampling from whole rows (src/hy4/hy4_sample.hpp) against mm3::sample::dist, the reference: random rows with
// planted ties, every combination of the penalties and the sampling settings, windows 0, 1, 64, 4096 and all, over an
// answer that grows.  Greedy: the same id.  Sampled: the same probabilities and, but for plain sampling (its draw walks the
// ids in their own order), the same draw for a seed.  With an argument: the time a row as well.
#include "hy4_sample.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>

using mm3::sample::Req;
using Dist = std::vector<std::pair<int, double>>;

static int failed = 0;
#define CHECK(c, ...) \
    do { \
        if (!(c) && ++failed <= 10) { \
            std::printf("FAIL line %d: %s  ", __LINE__, #c); \
            std::printf(__VA_ARGS__); \
            std::printf("\n"); \
        } \
    } while (0)

static std::vector<float> a_row(int V, std::mt19937& g) {
    std::normal_distribution<float> d(0.0f, 4.0f);
    std::vector<float> r((size_t) V);
    for (float& x : r) x = d(g);
    const bool ties = g() % 2 == 0;
    if (ties)
        for (float& x : r) x = std::round(x * 2.0f) / 2.0f;   // (many equal values, at the top too)
    if (g() % 4 == 0)
        for (float& x : r) x -= 30.0f;   // (all negative: a repeat penalty multiplies)
    return r;
}

int main(int argc, char**) {
    std::mt19937 g(12345);
    const int V = 2500, lens[4] = {0, 3, 70, 5000};
    long long rows = 0, greedy = 0, plain = 0, others = 0, draws = 0, moved = 0;
    double off_plain = 0, off_others = 0;
    for (float rep : {1.0f, 1.1f, 0.8f, 0.0f})
    for (float freq : {0.0f, 0.5f, -0.5f})
    for (float pres : {0.0f, 0.6f, -0.7f})
    for (int win : {0, 1, 64, 4096, -1})
    for (float temp : {0.0f, 0.2f, 0.9f})
    for (int top_k : {0, 1, 2, 40, 3000})
    for (float top_p : {1.0f, 0.9f})
    for (float min_p : {0.0f, 0.05f}) {
        if (temp == 0.0f && (top_k != 0 || top_p != 1.0f || min_p != 0.0f) && g() % 4) continue;
        Req r;
        r.temperature = temp;
        r.top_k = top_k;
        r.top_p = top_p;
        r.min_p = min_p;
        r.pen_n = win;
        r.pen_repeat = rep;
        r.pen_freq = freq;
        r.pen_present = pres;
        std::vector<int> hist;
        const int n0 = lens[g() % 4];
        for (int i = 0; i < n0; ++i) hist.push_back(g() % 50 == 0 ? (g() % 2 ? -1 : V + 7) : (int) (g() % (g() % 2 ? 30 : V)));
        Req q = r;
        hy4::Penalties pen;
        pen.take(q, V);
        CHECK(!mm3::sample::penalised(q) && pen.on == mm3::sample::penalised(r), "take");
        for (int step = 0; step < 4; ++step, ++rows) {
            std::vector<float> row = a_row(V, g);
            const int top0 = hy4::argmax(row.data(), V);
            if (g() % 2) hist.push_back(top0);   // (the top itself in the window)
            if (g() % 3 == 0) hist.push_back((int) (g() % V));
            const Dist want = mm3::sample::dist(row.data(), V, r, hist);
            const int top = pen.apply(row.data(), hist, g() % 3 ? top0 : -1);
            const int b = top >= 0 ? top : hy4::argmax(row.data(), V);
            moved += b != top0;
            CHECK(b == hy4::argmax(row.data(), V), "top %d", b);
            // (the penalties alone: the reference on the row as it is now, without any, is the reference with them, to the bit)
            CHECK(mm3::sample::dist(row.data(), V, q, hist) == want, "the row with its penalties");
            if (!(temp > 0.0f)) {
                const Dist d = hy4::row_dist(row.data(), V, q, hist, top);
                CHECK(d.size() == 1 && d[0].first == want[0].first, "greedy %d, %d wanted", d[0].first, want[0].first);
                ++greedy;
                continue;
            }
            std::vector<double> p((size_t) V, 0.0);
            for (const auto& [t, x] : want) p[(size_t) t] = x;
            const Dist d = hy4::row_dist(row.data(), V, q, hist, top);
            std::vector<double> p1((size_t) V, 0.0);
            for (const auto& [t, x] : d) p1[(size_t) t] = x;
            double off = 0;
            for (int t = 0; t < V; ++t) off = std::max(off, std::fabs(p[(size_t) t] - p1[(size_t) t]));
            // (plain sampling: the reference rounds x / temperature to a float first, hy4's do not - 1e-5 at the most here)
            CHECK(off < (hy4::plain_sampling(q) ? 1e-5 : 1e-12), "off by %g", off);
            if (hy4::plain_sampling(q)) {
                hy4::Weights w;
                w.of(row.data(), V, temp, top);
                double o = 0;
                for (int t = 0; t < V; ++t) o = std::max(o, std::fabs(p[(size_t) t] - w.p(t)));
                CHECK(o < 1e-5, "plain off by %g", o);
                off_plain = std::max(off_plain, std::max(o, off));
                ++plain;
            } else {
                // (a draw without the top, after a draft turned down: where the top is as good as certain a draft of it is
                //  always kept, and what is left is the tail that hy4's leave out)
                const bool rest = want[0].second < 1.0 - 1e-9;
                for (int k = 0; k < (rest ? 4 : 3); ++k, ++draws) {
                    std::mt19937_64 a(rows * 4 + k), c(rows * 4 + k);
                    const int skip = k == 3 ? want[0].first : -1;
                    CHECK(mm3::sample::draw(want, a, skip) == mm3::sample::draw(d, c, skip), "draw");
                }
                off_others = std::max(off_others, off);
                ++others;
            }
        }
    }
    std::printf("hy4_sample_test: %lld rows (the top moved in %lld): greedy %lld, plain %lld (off by %.1e at most), others %lld "
                "(%.1e, %lld draws)\n", rows, moved, greedy, plain, off_plain, others, off_others, draws);
    // rows of the vocabulary's size, peaked as a model's and flat: every cut against the reference, lists of up to 4096 to
    // the bit, longer ones the same ids and probabilities
    long long big = 0, longer = 0;
    for (int n : {20001, 120832})
        for (int kind = 0; kind < 4; ++kind)
            for (int top_k : {0, 1, 64, 150, 944, 945, 5000, 100000})
                for (float top_p : {1.0f, 0.95f, 0.5f, 0.0f})
                    for (float min_p : {0.0f, 0.05f, 1e-6f, 1.0f})
                        for (float temp : {0.1f, 0.9f, 2.0f}) {
                            if (n > 100000 && g() % 6) continue;
                            std::vector<float> row = a_row(n, g);
                            if (kind < 2)
                                for (int i = 0; i < 40; ++i) row[g() % (size_t) n] += 12.0f + (float) (g() % 100) * 0.1f;
                            if (kind == 3)
                                for (float& x : row) x *= 0.25f;
                            if (kind == 1)   // (neighbours a hair apart: the same distance from the top once rounded)
                                for (size_t i = 1; i < row.size(); i += 2) row[i] = std::nextafter(row[i - 1], 1e9f);
                            Req r;
                            r.temperature = temp;
                            r.top_k = top_k;
                            r.top_p = top_p;
                            r.min_p = min_p;
                            if (hy4::plain_sampling(r)) continue;
                            Dist want = mm3::sample::dist(row.data(), n, r, {}), d = hy4::row_dist(row.data(), n, r, {});
                            ++big;
                            // (the reference also lists what lies 40 nats under the top)
                            double tail = 0;
                            while (want.size() > d.size()) tail += want.back().second, want.pop_back();
                            CHECK(tail < 1e-12 && d.size() == want.size(), "n %d kind %d T %g k %d p %g min %g: %zu ids, %zu wanted, tail %g",
                                  n, kind, temp, top_k, top_p, min_p, d.size(), want.size(), tail);
                            if (d.size() != want.size()) continue;
                            if (d.size() > 4096) {
                                ++longer;
                                std::sort(d.begin(), d.end());
                                std::sort(want.begin(), want.end());
                            }
                            bool same = true;
                            double off = 0;
                            for (size_t i = 0; i < d.size(); ++i) {
                                same = same && d[i].first == want[i].first;
                                off = std::max(off, std::fabs(d[i].second - want[i].second));
                            }
                            CHECK(same && off < 1e-12, "n %d kind %d T %g k %d p %g min %g: off %g", n, kind, temp, top_k, top_p, min_p, off);
                            if (d.size() <= 4096 && tail == 0) CHECK(d == want, "to the bit");
                        }
    std::printf("hy4_sample_test: %lld long rows, %lld of them with a list over 4096\n", big, longer);
    long long cut = 0;   // (top_p a hair under 1: over 4096 ids listed, fewer kept - still the reference's order, to the bit)
    for (int i = 0; i < 300; ++i) {
        const int n = i % 2 ? 5003 : 20001;
        std::vector<float> row = a_row(n, g);
        Req r;
        r.temperature = i % 3 ? 0.7f : 0.4f;
        r.top_k = 0;
        r.top_p = i % 5 ? 0.99999994f : 0.99999f;
        const float top = row[(size_t) hy4::argmax(row.data(), n)];
        long long within = 0;
        for (float x : row) within += (top - x) / r.temperature <= 40.0f;
        Dist want = mm3::sample::dist(row.data(), n, r, {}), d = hy4::row_dist(row.data(), n, r, {});
        if (d.size() > 4096) continue;
        cut += within > 4096;
        if (want.size() > d.size()) {   // (the 40 nats again: the rest is the same ids in the same order)
            want.resize(d.size());
            bool same = true;
            for (size_t j = 0; j < d.size(); ++j) same = same && d[j].first == want[j].first;
            CHECK(same, "a short list of a long one: n %d p %g", n, r.top_p);
        } else {
            CHECK(d == want, "a short list of a long one, to the bit: n %d T %g p %.8f, %zu ids", n, r.temperature, r.top_p, d.size());
        }
    }
    CHECK(cut > 0, "no short list of a long one");
    std::printf("hy4_sample_test: %lld lists of up to 4096 ids out of more\n", cut);
    {   // (a value that is not a number: as if it were not there)
        std::vector<float> row = a_row(20000, g), low = row;
        const size_t at = (size_t) (hy4::argmax(row.data(), 20000) + 1) % 20000;
        row[at] = std::nanf("");
        low[at] = -1e30f;
        Req r;
        r.temperature = 0.9f;
        r.top_k = 0;
        r.top_p = 0.95f;
        CHECK(hy4::row_dist(row.data(), 20000, r, {}, hy4::argmax(low.data(), 20000)) == mm3::sample::dist(low.data(), 20000, r, {}), "nan");
    }
    if (argc > 1) {
        const int N = 120832, reps = 60;
        std::vector<int> hist;
        for (int i = 0; i < 43000; ++i) hist.push_back((int) (g() % (g() % 4 ? 2000 : N)));
        std::vector<std::vector<float>> rs;
        for (int i = 0; i < reps; ++i) rs.push_back(a_row(N, g));
        for (const auto& [temp, top_k] : {std::pair<float, int>{0.0f, 0}, {0.9f, 0}, {0.9f, 64}})
            for (int win : {0, 64, 4096, -1}) {
                Req r;
                r.temperature = temp;
                r.top_k = top_k;
                r.pen_n = win;
                r.pen_present = 0.5f;
                double ms[3] = {0, 0, 0};
                long long sum = 0;
                Req q = r;
                hy4::Penalties pen;
                std::vector<int> h = hist;
                for (int i = -1; i < reps; ++i) {
                    std::vector<float> row = rs[(size_t) std::max(0, i)];
                    const int top0 = hy4::argmax(row.data(), N);
                    h.push_back(top0);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (i >= 0) sum += mm3::sample::dist(row.data(), N, r, h)[0].first;
                    const auto t1 = std::chrono::steady_clock::now();
                    if (i < 0) pen.take(q, N);
                    const int top = pen.apply(row.data(), h, top0);
                    if (hy4::plain_sampling(q)) {
                        hy4::Weights w;
                        w.of(row.data(), N, temp, top);
                        sum += w.draw(0.5);
                    } else {
                        sum += hy4::row_dist(row.data(), N, q, h, top)[0].first;
                    }
                    const auto t2 = std::chrono::steady_clock::now();
                    const double b = std::chrono::duration<double, std::milli>(t2 - t1).count();
                    if (i < 0) ms[2] = b;
                    else ms[0] += std::chrono::duration<double, std::milli>(t1 - t0).count(), ms[1] += b;
                }
                std::printf("  %d ids, temperature %.1f, top_k %2d, window %5d: %7.3f ms a row before, %6.3f now (an answer's first %.3f) [%lld]\n",
                            N, temp, top_k, win, ms[0] / reps, ms[1] / reps, ms[2], sum % 10);
            }
    }
    std::printf("hy4_sample_test: %s\n", failed ? "FAIL" : "ok");
    return failed != 0;
}
