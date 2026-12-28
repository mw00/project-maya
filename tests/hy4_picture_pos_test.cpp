// tests/hy4_picture_pos_test.cpp - a conversation's M-RoPE positions (hy4_picture_pos.hpp) against the reference's: the
// numbers and the FNV-1a sums below are HYV4VLModel.get_rope_index's (transformers) for the same layouts.
#include "hy4/hy4_picture_pos.hpp"

#include <cstdio>

struct Layout {
    std::vector<hy4::PictureSpan> pics;
    int n, delta;
    uint64_t fnv;
};

int main() {
    int bad = 0;
    // (text before, rows x tokens a row with the newline: 5 text, 2 x 4, 4 text; ...)
    const Layout L[] = {{{{5, 2, 4}}, 17, -4, 9563714334965835681ull},
                        {{{7, 4, 3}, {20, 1, 6}}, 32, -8, 15451590795946957873ull},
                        {{{3, 15, 21}}, 358, -294, 14463698527123716662ull},
                        {{{2, 44, 17}, {753, 3, 4}}, 767, -712, 3051649533919985160ull}};
    for (const Layout& l : L) {
        uint64_t h = 1469598103934665603ull;
        int q[3] = {};
        for (int p = 0; p < l.n; ++p) {
            hy4::picture_pos(l.pics, p, q);
            for (int x : q) h = (h ^ (uint64_t) x) * 1099511628211ull;
        }
        if (h != l.fnv || q[0] != l.n - 1 + l.delta || q[1] != q[0] || q[2] != q[0]) {
            std::printf("FAIL: %d tokens: sum %llu, last %d %d %d\n", l.n, (unsigned long long) h, q[0], q[1], q[2]);
            ++bad;
        }
    }
    const std::vector<hy4::PictureSpan> none;
    for (int64_t p : {0ll, 1ll, 4095ll, 1048575ll}) {   // (no pictures: the token's place itself)
        int q[3];
        hy4::picture_pos(none, p, q);
        if (q[0] != p || q[1] != p || q[2] != p) ++bad;
    }
    int q[3];
    hy4::picture_pos(L[0].pics, 10, q);   // (row 1, column 1 of the picture that starts at 5)
    if (q[0] != 5 || q[1] != 6 || q[2] != 6) ++bad;
    std::printf(bad ? "%d checks failed\n" : "all picture position checks passed\n", bad);
    return bad != 0;
}
