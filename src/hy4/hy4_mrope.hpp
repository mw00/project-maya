// src/hy4/hy4_mrope.hpp - maya-hy4: the rotary positions of a context with pictures (config.json's rope_parameters:
// mrope_interleaved, mrope_section [12, 10, 10])
//
// A text token has one position, the same on all three axes (time, height, width).  A picture of `rows` x `cols` tokens
// (cols with the newline token that ends each row) starts at the next free position p: its token (r, c) is at time p,
// height p + r, width p + c, and the token behind the picture is at p + max(rows, cols) - not p + rows * cols.  A
// rotated part of 32 pairs takes its angles' positions from the axes in turn (time, height, width, time, ...), the
// pairs from 30 on from time.  Without a picture that is the running position, what the engine's index of a row is.
// The index itself (the caches' rows, the window, the indexer's groups) stays the running one.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HY4_MR_FN __host__ __device__ __forceinline__
#else
#define HY4_MR_FN inline
#endif

namespace hy4 {

struct PicSpan {   // a picture's image tokens: the first one's index, rows x cols of them
    int64_t start = 0;
    int rows = 0, cols = 0;
    bool operator==(const PicSpan& o) const { return start == o.start && rows == o.rows && cols == o.cols; }
};

constexpr int kMrSide = 10;   // mrope_section's height and width pairs (time has the other 12 of 32)

// the axis a rotated pair's position is on (0 time, 1 height, 2 width)
HY4_MR_FN int mrope_axis(int pair) { return pair < 3 * kMrSide ? pair % 3 : 0; }

// HY4_MROPE=0: running positions for pictures too, as before
inline bool mrope_on() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_MROPE");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return on;
}

// p [n][3]: the positions of the context's indices 0 .. n - 1, the pictures in order of their start (false: a picture
// that starts inside the one before it, or has no tokens)
inline bool mrope_positions(const std::vector<PicSpan>& pics, int64_t n, int* p) {
    int64_t i = 0, next = 0;   // (the next index, its position)
    auto text = [&](int64_t end) {
        for (; i < end && i < n; ++i, ++next) p[3 * i] = p[3 * i + 1] = p[3 * i + 2] = (int) next;
    };
    for (const PicSpan& q : pics) {
        if (q.start < i || q.rows < 1 || q.cols < 1) return false;
        text(q.start);
        if (i >= n) return true;
        for (int r = 0; r < q.rows; ++r)
            for (int c = 0; c < q.cols && i < n; ++c, ++i) {
                p[3 * i] = (int) next;
                p[3 * i + 1] = (int) (next + r);
                p[3 * i + 2] = (int) (next + c);
            }
        next += q.rows > q.cols ? q.rows : q.cols;
    }
    text(n);
    return true;
}

}  // namespace hy4
