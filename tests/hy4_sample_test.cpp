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
