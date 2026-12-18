// tests/hy4_rows_attn_test.cpp - --parallel N's attention on the CPU (src/hy4/hy4_rows_attn.hpp): a segment's pools are
// the ones its request's window alone completes and scores (attn_core's arithmetic, written out here on its own), and a
// request's windows one after the other complete every pool exactly once, whatever rows each window had and whatever
// other requests shared them.  No GPU, no model
#include "hy4_rows.hpp"
#include "hy4_rows_attn.hpp"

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

// attn_core for a token window [p0, p0 + T) alone (hy4_model.cu): the groups whose last member is in the window,
// "last = p0 + T - 1, g0 = p0 / KP, g1 = (last + 1) / KP", and pick(0, T)'s "n_pool = (p0 + t0 + ts - 1) / KP"
static void alone(int64_t p0, int T, int KP, int64_t& g0, int64_t& g1, int& n_pool) {
    const int64_t last = p0 + T - 1;
    g0 = p0 / KP;
    g1 = (last + 1) / KP;
    n_pool = (int) ((p0 + 0 + T - 1) / KP);
}

int main() {
    const int kps[] = {1, 2, 4, 7, 16, 64, 128};
    // 1. a segment's pools = its window's alone, every position and row count a token window has
    for (int KP : kps)
        for (int64_t p0 = 0; p0 < 4 * 128 + 40; ++p0)
            for (int n = 1; n <= kRowsMax; ++n) {
                int64_t g0, g1;
                int np;
                alone(p0, n, KP, g0, g1, np);
                const SegPools s = seg_pools(p0, n, KP);
                CHECK(s.g0 == g0 && s.g1 == g1 && s.n_pool == np, "KP %d p0 %lld n %d: (%lld %lld %d) against (%lld %lld %d)",
                      KP, (long long) p0, n, (long long) s.g0, (long long) s.g1, s.n_pool, (long long) g0, (long long) g1,
                      np);
                // every pool the last row scores is complete when the window's rows are stored
                CHECK(s.n_pool <= s.g1, "KP %d p0 %lld n %d: scores pool %d, only %lld complete", KP, (long long) p0, n,
                      s.n_pool, (long long) s.g1);
            }
    // 2. one request's windows, each with the rows a Rows gave it (share_rows: 1 + its drafts, fewer beside others),
    //    complete each pool once: the next window's g0 is the last one's g1, none skipped, none twice
    for (int KP : kps)
        for (int64_t start : {(int64_t) 0, (int64_t) 5, (int64_t) 127, (int64_t) 128, (int64_t) 1000}) {
            int64_t pos = start, done = start / KP;
            for (int w = 0; w < 300; ++w) {
                const int rows = 1 + (w * 7 + (int) start) % kRowsMax;   // (any rows 1 .. 16)
                const SegPools s = seg_pools(pos, rows, KP);
                CHECK(s.g0 == done, "KP %d start %lld window %d: starts at pool %lld, %lld were complete", KP,
                      (long long) start, w, (long long) s.g0, (long long) done);
                CHECK(s.g1 >= s.g0, "KP %d window %d: g1 %lld before g0 %lld", KP, w, (long long) s.g1, (long long) s.g0);
                done = s.g1;
                pos += rows;   // (all rows kept: the next window starts after them; fewer accepted only moves pos back
                               //  within the window, where the pools of the kept rows are the same ones)
            }
            CHECK(done == pos / KP, "KP %d start %lld: %lld pools complete at position %lld", KP, (long long) start,
                  (long long) done, (long long) pos);
        }
    // 3. in a Rows the segments' picks and outputs are rows [first, first + rows): back to back, each request's own
    {
        std::vector<RowWant> want;
        for (int i = 0; i < 4; ++i) want.push_back(RowWant{100 + i, i, 1000 + 333 * i, 7 + i, 4});
        const std::vector<int> rows = share_rows({4, 4, 4, 4});
        Rows r;
        const std::string why = rows_build(want, rows, 0, [](int, int d) { return d; }, r);
        CHECK(why.empty(), "rows_build: %s", why.c_str());
        CHECK(rows_check(r).empty(), "%s", rows_check(r).c_str());
        int next = 0;
        for (int i = 0; i < r.n; ++i) {
            CHECK(r.seg[i].first == next, "segment %d first %d, expected %d", i, r.seg[i].first, next);
            const SegPools s = seg_pools(r.seg[i].pos, r.seg[i].rows, 128);
            int64_t g0, g1;
            int np;
            alone(want[(size_t) i].pos, rows[(size_t) i], 128, g0, g1, np);
            CHECK(s.g0 == g0 && s.g1 == g1 && s.n_pool == np, "segment %d: not its request's window alone", i);
            next += r.seg[i].rows;
        }
        CHECK(next == r.T, "segments end at %d of %d rows", next, r.T);
    }
    std::printf("hy4_rows_attn_test: %d checks, %d failed\n", checks, fails);
    return fails == 0 ? 0 : 1;
}
