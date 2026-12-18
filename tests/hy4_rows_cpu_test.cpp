// tests/hy4_rows_cpu_test.cpp - --parallel N's Rows on the CPU (src/hy4/hy4_rows.hpp): share_rows' shares, rows_build's
// layout and refusals, rows_check finding every broken Rows, rows_slot_of and RowsLog.  No GPU, no model
#include "hy4_rows.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace hy4;

static int fails = 0, checks = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        ++checks;                                                          \
        if (!(cond)) {                                                     \
            ++fails;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                             \
            std::fprintf(stderr, "\n");                                    \
        }                                                                  \
    } while (0)

static std::string join(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

static int sum(const std::vector<int>& v) {
    int s = 0;
    for (int x : v) s += x;
    return s;
}

// share_rows: ds4's shares for equal wants, uneven wants, never below 1, never above the cap, ties to the later one
static void test_share() {
    struct Case { std::vector<int> drafts; std::vector<int> want; };
    const Case cases[] = {
        {{7}, {8}},                                   // one request: all it wants
        {{15}, {16}},
        {{20}, {16}},                                 // more than the cap: cut to it
        {{7, 7}, {8, 8}},                             // 2 requests: 7 drafts each
        {{7, 7, 7, 7}, {4, 4, 4, 4}},                 // 4: 3 each
        {{7, 7, 7, 7, 7, 7, 7, 7}, {2, 2, 2, 2, 2, 2, 2, 2}},  // 8: 1 each
        {{0, 7}, {1, 8}},                             // what one does not want goes to the other
        {{0, 0, 0, 15}, {1, 1, 1, 13}},
        {{3, 15}, {4, 12}},
        {{8, 8}, {8, 8}},                             // 18 wanted: the later one gives up first, then the earlier
        {{9, 8}, {8, 8}},
        {{-3, 2}, {1, 3}},                            // a negative want counts as 0
        {{5, 5, 5}, {6, 5, 5}},                       // the header's own example
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 1}},
    };
    for (const Case& c : cases) {
        std::vector<int> r = share_rows(c.drafts);
        CHECK(r == c.want, "drafts %s: rows %s, want %s", join(c.drafts).c_str(), join(r).c_str(), join(c.want).c_str());
        CHECK(sum(r) <= kRowsMax, "drafts %s: %d rows", join(c.drafts).c_str(), sum(r));
        for (int x : r) CHECK(x >= 1, "drafts %s: a request without a row", join(c.drafts).c_str());
    }
    // ties: equal rows, the LATER request gives one up
    std::vector<int> r = share_rows({8, 8, 8}, 16);   // 27 -> 16: 6,5,5
    CHECK(r == std::vector<int>({6, 5, 5}), "ties: rows %s, want 6,5,5", join(r).c_str());
    // every want of 1 to 8 requests with 0 to 15 drafts: sum within the cap, each 1 .. its want, and nobody below
    // another by more than 1 unless it wanted less (the share is fair)
    for (int n = 1; n <= kParMax; ++n)
        for (int seed = 0; seed < 200; ++seed) {
            std::vector<int> d(n);
            unsigned x = 2654435761u * (unsigned) (seed * 31 + n);
            for (int i = 0; i < n; ++i) d[i] = (x >> (i * 3 % 29)) % 16;
            std::vector<int> rr = share_rows(d);
            CHECK(sum(rr) <= kRowsMax, "drafts %s: %d rows", join(d).c_str(), sum(rr));
            for (int i = 0; i < n; ++i) {
                CHECK(rr[i] >= 1 && rr[i] <= 1 + d[i], "drafts %s: rows %s", join(d).c_str(), join(rr).c_str());
                for (int j = 0; j < n; ++j)
                    if (rr[i] < 1 + d[i]) CHECK(rr[j] <= rr[i] + 1, "drafts %s: rows %s not fair", join(d).c_str(), join(rr).c_str());
            }
            if (sum(d) + n <= kRowsMax)
                for (int i = 0; i < n; ++i) CHECK(rr[i] == 1 + d[i], "drafts %s fit: rows %s", join(d).c_str(), join(rr).c_str());
        }
}

static std::vector<RowWant> wants(int n, int64_t pos0 = 100) {
    std::vector<RowWant> w(n);
    for (int i = 0; i < n; ++i) w[i] = RowWant{1000 + i, 7 - i, pos0 * (i + 1) + i, 50 + i, 7};
    return w;
}

static int draft_id(int i, int d) { return 10000 + 100 * i + d; }

// rows_build: back to back, ids (token then its drafts), positions pos + k, the row's segment; rows_check says ""
static void test_build() {
    for (int n = 1; n <= kParMax; ++n) {
        std::vector<RowWant> w = wants(n);
        std::vector<int> d(n, 7);
        std::vector<int> rows = share_rows(d);
        Rows p;
        std::string why = rows_build(w, rows, n > 1 ? 1 : 0, draft_id, p);
        CHECK(why.empty(), "n %d: rows_build: %s", n, why.c_str());
        CHECK(rows_check(p).empty(), "n %d: %s", n, rows_check(p).c_str());
        CHECK(p.n == n, "n %d: %d segments", n, p.n);
        CHECK(p.T == sum(rows), "n %d: T %d, rows %d", n, p.T, sum(rows));
        int t = 0;
        for (int i = 0; i < p.n; ++i) {
            const RowSeg& s = p.seg[i];
            CHECK(s.rid == w[i].rid && s.place == w[i].place && s.pos == w[i].pos, "n %d seg %d", n, i);
            CHECK(s.first == t && s.rows == rows[i], "n %d seg %d: first %d rows %d", n, i, s.first, s.rows);
            for (int k = 0; k < s.rows; ++k, ++t) {
                CHECK(p.ids[t] == (k ? draft_id(i, k - 1) : w[i].tok), "n %d row %d: id %d", n, t, p.ids[t]);
                CHECK(p.row_seg[t] == i && p.row_pos[t] == s.pos + k, "n %d row %d", n, t);
            }
        }
    }
    // far apart positions (0, 4,095, 60,000) and segments of 1 row beside long ones
    std::vector<RowWant> w = {{1, 0, 0, 5, 0}, {2, 1, 4095, 6, 5}, {3, 2, 60000, 7, 15}};
    std::vector<int> rows = share_rows({0, 5, 15});
    Rows p;
    CHECK(rows_build(w, rows, 0, draft_id, p).empty(), "far apart: refused");
    CHECK(rows_check(p).empty(), "far apart: %s", rows_check(p).c_str());
    CHECK(p.T == kRowsMax && p.seg[2].pos == 60000 && p.row_pos[p.T - 1] == 60000 + p.seg[2].rows - 1, "far apart");
}

// rows_check finds each broken Rows (a good one changed in one thing)
static void test_check() {
    std::vector<RowWant> w = wants(3);
    Rows good;
    CHECK(rows_build(w, share_rows({3, 2, 1}), 1, draft_id, good).empty(), "good: refused");
    CHECK(rows_check(good).empty(), "good: %s", rows_check(good).c_str());
    struct Bad { const char* what; void (*spoil)(Rows&); };
    const Bad bads[] = {
        {"no segment", [](Rows& p) { p.n = 0; }},
        {"9 segments", [](Rows& p) { p.n = kParMax + 1; }},
        {"no rows", [](Rows& p) { p.T = 0; }},
        {"17 rows", [](Rows& p) { p.T = kRowsMax + 1; }},
        {"slot 2", [](Rows& p) { p.slot = kRowSlots; }},
        {"slot -1", [](Rows& p) { p.slot = -1; }},
        {"a gap", [](Rows& p) { p.seg[1].first += 1; }},
        {"an overlap", [](Rows& p) { p.seg[2].first -= 1; }},
        {"a segment of 0 rows", [](Rows& p) { p.seg[1].rows = 0; }},
        {"no place", [](Rows& p) { p.seg[0].place = -1; }},
        {"no request", [](Rows& p) { p.seg[1].rid = -1; }},
        {"no token", [](Rows& p) { p.ids[p.seg[2].first] = -1; }},
        {"a place twice", [](Rows& p) { p.seg[2].place = p.seg[0].place; }},
        {"a request twice", [](Rows& p) { p.seg[1].rid = p.seg[0].rid; }},
        {"a row of the wrong segment", [](Rows& p) { p.row_seg[p.seg[1].first] = 0; }},
        {"a row at the wrong position", [](Rows& p) { p.row_pos[p.seg[2].first + 1] += 1; }},
        {"a position off by one in a segment", [](Rows& p) { p.seg[1].pos += 1; }},
        {"rows past the last segment", [](Rows& p) { p.T += 1; }},
        {"T short of the last segment", [](Rows& p) { p.T -= 1; }},
    };
    for (const Bad& b : bads) {
        Rows p = good;
        b.spoil(p);
        CHECK(!rows_check(p).empty(), "rows_check did not find %s", b.what);
    }
}

// rows_build refuses, never cuts: more requests than kParMax, rows for another count, a request with no row, over 16 rows.
// `out` stays as it was
static void test_build_refuses() {
    Rows keep;
    keep.round = 77;
    struct Case { const char* what; int n; std::vector<int> rows; };
    const Case cases[] = {
        {"no request", 0, {}},
        {"9 requests", kParMax + 1, std::vector<int>(kParMax + 1, 1)},
        {"rows for 2 of 3", 3, {1, 1}},
        {"rows for 4 of 3", 3, {1, 1, 1, 1}},
        {"a request with no row", 3, {2, 0, 2}},
        {"17 rows", 3, {8, 8, 1}},
        {"24 rows", kParMax, std::vector<int>(kParMax, 3)},
    };
    for (const Case& c : cases) {
        Rows out = keep;
        std::string why = rows_build(wants(c.n), c.rows, 0, draft_id, out);
        CHECK(!why.empty(), "rows_build took %s", c.what);
        CHECK(out.round == 77 && out.n == 0 && out.T == 0, "%s: out changed", c.what);
    }
    // exactly 16 rows and exactly 8 requests are taken
    Rows out;
    CHECK(rows_build(wants(3), {8, 7, 1}, 0, draft_id, out).empty() && out.T == kRowsMax, "16 rows refused");
    CHECK(rows_build(wants(kParMax), std::vector<int>(kParMax, 2), 1, draft_id, out).empty() && out.n == kParMax, "8 requests refused");
}

// rows_slot_of: one card or one request: slot 0, two stages: alternate
static void test_slot() {
    for (int run = 1; run <= kParMax; ++run)
        for (int i = 0; i < run; ++i) {
            CHECK(rows_slot_of(i, run, false) == 0, "one card i %d of %d", i, run);
            CHECK(rows_slot_of(i, run, true) == (run > 1 ? i % 2 : 0), "two stages i %d of %d", i, run);
        }
}

// RowsLog: no line with one request, a line when the requests or their rows change, none when they stay, the count at the end
static void test_log() {
    RowsLog log;
    Rows one, three, three_b, two;
    CHECK(rows_build(wants(1), {5}, 0, draft_id, one).empty(), "one");
    CHECK(rows_build(wants(3), {4, 3, 2}, 0, draft_id, three).empty(), "three");
    CHECK(rows_build(wants(3), {4, 2, 2}, 0, draft_id, three_b).empty(), "three_b");
    CHECK(rows_build(wants(2), {8, 8}, 1, draft_id, two).empty(), "two");
    CHECK(log.step(one).empty(), "a line with one request");
    CHECK(log.step(three) == "maya-hy4: rows: 3 requests, 9 rows (4+3+2)", "line '%s'", log.step(three).c_str());
    CHECK(log.step(three).empty(), "a line again for the same rows");
    CHECK(log.step(three_b) == "maya-hy4: rows: 3 requests, 8 rows (4+2+2)", "rows changed: no line");
    CHECK(log.step(two) == "maya-hy4: rows: 2 requests, 16 rows (8+8)", "requests changed: no line");
    CHECK(log.step(one).empty(), "a line with one request");
    CHECK(!log.step(two).empty(), "no line after one request came between");
    // steps of 2 or more: three, three (again, inside the CHECK above too), three, three_b, two, two
    CHECK(log.end() == "maya-hy4: rows: " + std::to_string(log.multi) + " steps of 2 or more requests", "end '%s'", log.end().c_str());
    RowsLog fresh;
    for (int i = 0; i < 5; ++i) fresh.step(three);
    fresh.step(one);
    CHECK(fresh.multi == 5, "5 steps of 3 counted as %lld", fresh.multi);
}

int main() {
    // (written for the integrated --parallel N: 8 requests, 16 rows.  A tree with another cap is not the one under test)
    if (kParMax != 8 || kRowsMax != 16) {
        std::fprintf(stderr, "hy4_rows_cpu_test: kParMax %d, kRowsMax %d: this test is for 8 and 16\n", kParMax, kRowsMax);
        return 1;
    }
    test_share();
    test_build();
    test_check();
    test_build_refuses();
    test_slot();
    test_log();
    std::printf("hy4_rows_cpu_test: %d checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
