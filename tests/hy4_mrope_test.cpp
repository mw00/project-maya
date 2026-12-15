// tests/hy4_mrope_test.cpp - hy4_mrope.hpp: the rotary positions of texts, pictures and the text behind them.
// With arguments (n start rows cols [start rows cols ...]) it prints the table instead, a line an index, for a
// comparison with the model's reference code.
#include "../src/hy4/hy4_mrope.hpp"

#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main(int argc, char** argv) {
    using hy4::PicSpan;
    if (argc > 1) {
        const int n = std::atoi(argv[1]);
        std::vector<PicSpan> v;
        for (int i = 2; i + 2 < argc; i += 3) v.push_back({std::atoll(argv[i]), std::atoi(argv[i + 1]), std::atoi(argv[i + 2])});
        std::vector<int> p((size_t) n * 3);
        if (!hy4::mrope_positions(v, n, p.data())) return 1;
        for (int i = 0; i < n; ++i) std::printf("%d %d %d\n", p[3 * i], p[3 * i + 1], p[3 * i + 2]);
        return 0;
    }
    int p[3 * 40];
    CHECK(hy4::mrope_positions({}, 40, p));
    for (int i = 0; i < 120; ++i) CHECK(p[i] == i / 3);                      // a text: the running index
    // 5 tokens, a picture of 2 rows x 3 (2 blocks and the newline), one token, one of 4 x 2, text
    const std::vector<PicSpan> v = {{5, 2, 3}, {12, 4, 2}};
    CHECK(hy4::mrope_positions(v, 40, p));
    auto at = [&](int i, int t, int h, int w) { return p[3 * i] == t && p[3 * i + 1] == h && p[3 * i + 2] == w; };
    CHECK(at(4, 4, 4, 4) && at(5, 5, 5, 5) && at(7, 5, 5, 7) && at(8, 5, 6, 5) && at(10, 5, 6, 7));
    CHECK(at(11, 8, 8, 8));                                                   // 5 + max(2, 3)
    CHECK(at(12, 9, 9, 9) && at(13, 9, 9, 10) && at(19, 9, 12, 10));
    CHECK(at(20, 13, 13, 13) && at(39, 32, 32, 32));                          // 9 + max(4, 2)
    // a table cut inside a picture is the longer one's start (reuse and restore points rely on it)
    for (int n = 1; n < 40; ++n) {
        int q[3 * 40];
        CHECK(hy4::mrope_positions(v, n, q));
        for (int i = 0; i < 3 * n; ++i) CHECK(q[i] == p[i]);
    }
    CHECK(!hy4::mrope_positions({{5, 2, 3}, {10, 1, 1}}, 40, p));             // one inside the other
    int n[3] = {0, 0, 0};
    for (int i = 0; i < 32; ++i) ++n[hy4::mrope_axis(i)];
    CHECK(n[0] == 12 && n[1] == 10 && n[2] == 10);
    CHECK(hy4::mrope_axis(0) == 0 && hy4::mrope_axis(1) == 1 && hy4::mrope_axis(2) == 2 && hy4::mrope_axis(29) == 2 &&
          hy4::mrope_axis(30) == 0 && hy4::mrope_axis(31) == 0);
    std::printf(fails ? "%d failures\n" : "hy4_mrope_test: ok\n", fails);
    return fails != 0;
}
