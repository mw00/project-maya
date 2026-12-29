// tests/ds4_fly_test.cpp - src/ds4/ds4_fly.hpp: FLy's deferral rule (fly_extend), its guard (fly_guard_host) and its
// settings (fly_parse): w = 0 / 1 / 2, the window's tail, the guard's rank / min_p / temperature / disabled forms, chained
// deferrals, and 20,000 random windows against a plain reference.  No GPU.
//
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc/ds4 tests/ds4_fly_test.cpp -o ds4_fly_test && ./ds4_fly_test
#include "ds4_fly.hpp"
#include <cstdio>
#include <random>
#include <vector>
using namespace maya::ds4;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static int exact(int n, const int* pick, const int* d) { int m = 0; while (m < n && pick[m] == d[m]) ++m; return m; }
int main() {
    auto yes = [](int, int) { return true; };
    auto no = [](int, int) { return false; };
    FlyCfg w0, w1, w2;
    w1.window = 1; w2.window = 2;
    { // w = 0: untouched, whatever the picks
        int d[4] = {1, 2, 3, 4}, p[5] = {1, 9, 3, 4, 5};
        CHECK(fly_extend(1, 4, p, d, w0, yes) == 1);
        CHECK(fly_extend(0, 4, p, d, w0, yes) == 0);
    }
    { // w = 1: a mismatch at 1 with d_2 matching its pick is deferred, the rest matches: all 4 kept
        int d[4] = {1, 2, 3, 4}, p[5] = {1, 9, 3, 4, 5};
        uint64_t df = 0;
        CHECK(fly_extend(exact(4, p, d), 4, p, d, w1, yes, &df) == 4 && df == 1);
        // the follower does not match: the exact result stands
        int p2[5] = {1, 9, 8, 4, 5};
        df = 0;
        CHECK(fly_extend(1, 4, p2, d, w1, yes, &df) == 1 && df == 0);
    }
    { // w = 2: both followers must match
        int d[5] = {1, 2, 3, 4, 5}, a[6] = {1, 9, 3, 4, 5, 6}, b[6] = {1, 9, 3, 8, 5, 6};
        CHECK(fly_extend(1, 5, a, d, w2, yes) == 5);
        CHECK(fly_extend(1, 5, b, d, w2, yes) == 1);
    }
    { // tail boundary: a mismatch with fewer than w drafts after it is never deferred
        int d[4] = {1, 2, 3, 4};
        int a[5] = {1, 2, 3, 9, 5};   // mismatch at n - 1 = 3
        CHECK(fly_extend(3, 4, a, d, w1, yes) == 3);
        int b[5] = {1, 2, 9, 4, 5};   // mismatch at n - 2 = 2: exactly one follower, w = 1 fits
        CHECK(fly_extend(2, 4, b, d, w1, yes) == 4);
        CHECK(fly_extend(2, 4, b, d, w2, yes) == 2);   // w = 2 does not fit
    }
    { // guard rejection stops it, even when the followers match
        int d[4] = {1, 2, 3, 4}, p[5] = {1, 9, 3, 4, 5};
        CHECK(fly_extend(1, 4, p, d, w1, no) == 1);
        int seen_row = -1, seen_tok = -1;
        CHECK(fly_extend(1, 4, p, d, w1, [&](int r, int t) { seen_row = r; seen_tok = t; return true; }) == 4);
        CHECK(seen_row == 1 && seen_tok == 2);   // the guard sees the mismatch's row and the draft there
    }
    { // chained deferrals: mismatches at 1 and 3
        int d[6] = {1, 2, 3, 4, 5, 6}, p[7] = {1, 9, 3, 9, 5, 6, 7};
        uint64_t df = 0;
        CHECK(fly_extend(1, 6, p, d, w1, yes, &df) == 6 && df == 2);
        // the second one fails its guard: stops there, keeping the first deferral
        df = 0;
        CHECK(fly_extend(1, 6, p, d, w1, [](int r, int) { return r != 3; }, &df) == 3 && df == 1);
    }
    { // n = 0 and all-exact windows
        int d[1] = {0}, p[1] = {0};
        CHECK(fly_extend(0, 0, p, d, w2, yes) == 0);
        int d4[3] = {1, 2, 3}, p4[4] = {1, 2, 3, 4};
        CHECK(fly_extend(3, 3, p4, d4, w2, yes) == 3);
    }
    { // the logits guard: rank and min_p
        const int V = 6;
        const float lg[V] = {5.0f, 4.0f, 3.0f, 2.0f, 1.0f, -3.0f};
        FlyCfg c = fly_parse("1", "3", "0.1");
        CHECK(c.window == 1 && c.topk == 3 && c.min_p > 0.09f && c.min_p < 0.11f);
        CHECK(fly_guard_host(lg, V, 0, 1.0f, c));          // rank 0
        CHECK(fly_guard_host(lg, V, 2, 1.0f, c));          // rank 2 < 3 and exp(-2) = 0.135 >= 0.1
        CHECK(!fly_guard_host(lg, V, 3, 1.0f, c));         // rank 3: the top-k check
        FlyCfg m = fly_parse("1", "0", "0.1");             // top-k off, min_p only
        CHECK(fly_guard_host(lg, V, 2, 1.0f, m));
        CHECK(!fly_guard_host(lg, V, 3, 1.0f, m));         // exp(-3) = 0.0498 < 0.1
        CHECK(fly_guard_host(lg, V, 3, 2.0f, m));          // temperature 2: exp(-1.5) = 0.223
        CHECK(fly_guard_host(lg, V, 3, 0.0f, m) == false); // temperature 0 reads as 1
        FlyCfg k = fly_parse("1", "2", "0");               // min_p off, top-k only
        CHECK(fly_guard_host(lg, V, 1, 1.0f, k));
        CHECK(!fly_guard_host(lg, V, 2, 1.0f, k));
        FlyCfg none = fly_parse("1", "0", "0");            // both off: any token in range
        CHECK(fly_guard_host(lg, V, 5, 1.0f, none));
        CHECK(!fly_guard_host(lg, V, 6, 1.0f, none) && !fly_guard_host(lg, V, -1, 1.0f, none));
        FlyCfg dflt = fly_parse(nullptr, nullptr, nullptr);
        CHECK(dflt.window == 0 && dflt.topk == 8 && dflt.min_p > 0.019f && dflt.min_p < 0.021f);
        CHECK(fly_parse("7", nullptr, nullptr).window == 2 && fly_parse("-3", nullptr, nullptr).window == 0);
    }
    { // fuzz against a plain reference; invariants: m0 <= m <= n, window 0 = exact, deferred accounting
        std::mt19937 rng(12345);
        for (int it = 0; it < 20000; ++it) {
            const int n = (int) (rng() % 9);
            std::vector<int> d(n + 1), p(n + 2);
            for (int i = 0; i <= n; ++i) d[i] = (int) (rng() % 5);
            for (int i = 0; i <= n + 1; ++i) p[i] = (rng() % 3) ? (i < n ? d[i] : 7) : (int) (rng() % 5);
            std::vector<char> gk(n + 1);
            for (int i = 0; i <= n; ++i) gk[i] = (char) (rng() % 4 != 0);
            auto guard = [&](int r, int) { return gk[r] != 0; };
            FlyCfg c;
            c.window = (int) (rng() % 3);
            const int m0 = exact(n, p.data(), d.data());
            uint64_t df = 0;
            const int m = fly_extend(m0, n, p.data(), d.data(), c, guard, &df);
            CHECK(m >= m0 && m <= n);
            if (c.window == 0) CHECK(m == m0 && df == 0);
            // reference: walk the drafts, deferring by the written rule
            int r = 0;
            uint64_t rdf = 0;
            while (r < n) {
                if (p[r] == d[r]) { ++r; continue; }
                bool ok = r + c.window <= n - 1 && c.window > 0 && gk[r];
                for (int j = 1; ok && j <= c.window; ++j) ok = p[r + j] == d[r + j];
                if (!ok) break;
                ++rdf;
                ++r;
            }
            CHECK(m == r && df == rdf);
            // every kept draft was either the exact pick or a deferral whose guard passed and whose followers match
            for (int k = m0; k < m; ++k)
                if (p[k] != d[k]) {
                    CHECK(gk[k] && k + c.window <= n - 1);
                    for (int j = 1; j <= c.window; ++j) CHECK(p[k + j] == d[k + j]);
                }
            // the correction `next` stays p[m] (m < n) or the bonus row (m == n): both indices are valid picks
            CHECK(m <= n && (size_t) m < p.size());
        }
    }
    std::printf(fails == 0 ? "ds4_fly_test: OK\n" : "ds4_fly_test: %d failures\n", fails);
    return fails != 0;
}
