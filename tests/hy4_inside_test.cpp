// maya-hy4's HY4_HOT_INSIDE - src/hy4/hy4_inside.hpp: the points of an answer where experts are swapped hang on its
// tokens alone.  An answer is run as the server's loop runs it, with any number of drafts offered and kept: the swaps
// come at the same tokens, with the same tokens read before them, as with no drafts.
#include "../src/hy4/hy4_inside.hpp"

#include <cstdio>
#include <random>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

struct At {
    long long produced, read;
    bool operator==(const At& o) const { return produced == o.produced && read == o.read; }
};

// the server's answer loop: a token out, the swap, then a window of the token and k drafts of which some are kept
std::vector<At> answer(const hy4::InsidePoints& p, long long max_new, int most, unsigned seed, bool& crossed) {
    std::mt19937 rng(seed);
    hy4::InsideCursor cur(&p);
    std::vector<At> swaps;
    long long produced = 0, read = 0;
    for (;;) {
        if (++produced >= max_new) break;
        if (cur.due(produced)) swaps.push_back({produced, read});
        const long long room = cur.drafts(produced, max_new - produced);
        const long long k = std::min<long long>(room, most > 0 ? (long long) (rng() % (unsigned) (most + 1)) : 0);
        const long long kept = k > 0 ? (long long) (rng() % (unsigned) (k + 1)) : 0;
        if (cur.next >= 0 && produced + k >= cur.next) crossed = true;
        read += 1 + kept;
        produced += kept;
        if (produced >= max_new) break;
    }
    return swaps;
}

}  // namespace

int main() {
    hy4::InsidePoints p;
    CHECK(hy4::InsidePoints::parse(nullptr, p) && !p.on() && hy4::InsidePoints::parse("", p) && !p.on());
    CHECK(hy4::InsidePoints::parse("0", p) && !p.on() && p.after(0) == -1);
    for (const char* bad : {"600,", ",600", "600,600", "600,500", "a", "600x", "+0", "+128,600", "-5", "600 1200", "+", "0,5"})
        CHECK(!hy4::InsidePoints::parse(bad, p) && !p.on());
    CHECK(hy4::InsidePoints::parse("600,1200,2048,+2048", p) && p.on());
    CHECK(p.after(0) == 600 && p.after(599) == 600 && p.after(600) == 1200 && p.after(2047) == 2048);
    CHECK(p.after(2048) == 4096 && p.after(4095) == 4096 && p.after(4096) == 6144);
    CHECK(hy4::InsidePoints::parse("600", p) && p.after(600) == -1);
    CHECK(hy4::InsidePoints::parse("+128", p) && p.after(0) == 128 && p.after(127) == 128 && p.after(128) == 256);
    for (const char* s : {"600,1200,2048,+2048", "+128", "1,2,3", "+1", "5,+7"}) {
        CHECK(hy4::InsidePoints::parse(s, p));
        for (long long max_new : {1ll, 2ll, 600ll, 601ll, 5000ll}) {
            bool crossed = false;
            const std::vector<At> want = answer(p, max_new, 0, 0, crossed);
            for (const At& a : want) CHECK(a.read == a.produced - 1);
            for (unsigned seed = 1; seed <= 40; ++seed)
                for (int most : {1, 3, 8}) CHECK(answer(p, max_new, most, seed, crossed) == want);
            CHECK(!crossed);
        }
    }
    CHECK(hy4::InsidePoints::most(nullptr) == 1 << 30 && hy4::InsidePoints::most("all") == 1 << 30);
    CHECK(hy4::InsidePoints::most("200") == 200 && hy4::InsidePoints::most("0") == 0);
    CHECK(hy4::InsidePoints::most("99999999999999") == 1 << 30);
    for (const char* bad : {"some", "-1", "20x", " 5"}) CHECK(hy4::InsidePoints::most(bad) == -1);
    hy4::InsideCursor none(nullptr);
    CHECK(!none.due(5) && none.drafts(5, 7) == 7);
    {   // swap_batches: every swap once, on its own GPU, no batch over the bounce, the direct ones first, the GPUs in turn
        std::mt19937 rng(7);
        for (int round = 0; round < 300; ++round) {
            const int n = (int) (rng() % 400), n_gpu = 1 + (int) (rng() % 3), slots = 1 + (int) (rng() % 40);
            const unsigned share = rng() % 101;
            std::vector<int> gpu;
            std::vector<char> direct;
            for (int i = 0; i < n; ++i) gpu.push_back((int) (rng() % (unsigned) n_gpu)), direct.push_back(rng() % 100 < share);
            for (bool pipe : {true, false}) {
                std::vector<int> seen((size_t) n, 0);
                bool through = false;
                int before = -1;
                for (const hy4::SwapBatch& b : hy4::swap_batches(gpu, direct, n_gpu, slots, pipe)) {
                    CHECK(!b.items.empty() && (b.direct || (int) b.items.size() <= slots) && !(b.direct && (through || !pipe)));
                    through |= !b.direct;
                    CHECK(pipe || b.gpu >= before);
                    before = b.gpu;
                    for (int i : b.items) {
                        CHECK(gpu[(size_t) i] == b.gpu && (!pipe || (direct[(size_t) i] != 0) == b.direct));
                        ++seen[(size_t) i];
                    }
                }
                for (int c : seen) CHECK(c == 1);
            }
        }
    }
    {   // --parallel 2: moves by default, the points as set
        struct Case { const char *move, *at, *most; bool on; long long first; int n; };
        for (const Case& c : {Case{nullptr, nullptr, nullptr, true, 128, 200}, Case{"", "", "", true, 128, 200},
                              Case{"1", nullptr, nullptr, true, 128, 200}, Case{"0", nullptr, nullptr, false, -1, 1 << 30},
                              Case{"0", "+64", "7", false, 64, 7}, Case{nullptr, "0", nullptr, false, -1, 1 << 30},
                              Case{"1", "0", nullptr, false, -1, 1 << 30}, Case{nullptr, "600,+2048", nullptr, true, 600, 1 << 30},
                              Case{nullptr, nullptr, "50", true, 128, 50}, Case{nullptr, nullptr, "0", false, 128, 0}}) {
            hy4::InsidePoints p;
            CHECK(hy4::InsidePoints::parse(c.at, p));
            int most = hy4::InsidePoints::most(c.most);
            CHECK(hy4::two_move(c.move, c.at, c.most, p, most) == c.on);
            CHECK(p.after(0) == c.first && most == c.n);
        }
    }
    std::puts("hy4_inside_test: ok");
    return 0;
}
