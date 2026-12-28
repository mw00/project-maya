// src/hy4/hy4_picture_pos.hpp - where a conversation's tokens turn (M-RoPE), apart from their place in the caches
//
// The model numbers a picture's tokens by row and column (its config: mrope_section [12, 10, 10], interleaved).  A picture
// of gh rows of gw tokens (its last column the newline token) that starts at position b: every token has the time b, the
// row b + r and the column b + c, and the next token goes on at b + max(gh, gw) - not at b + gh gw.  A text token's three
// numbers are equal.  The caches, the sliding window and the indexer's groups keep counting tokens.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace hy4 {

struct PictureSpan {
    int64_t start = 0;    // the first image token's place in the conversation
    int gh = 0, gw = 0;   // rows; tokens a row, its newline counted
};

/// out[3]: the time, the row and the column of the token at place p.  spans: the conversation's pictures, by start.
template <typename Spans>
inline void picture_pos(const Spans& spans, int64_t p, int* out) {
    int64_t shift = 0;
    for (const auto& s : spans) {
        const int64_t n = (int64_t) s.gh * s.gw;
        if (p < s.start || n <= 0) break;
        const int64_t b = s.start + shift;
        if (p < s.start + n) {
            const int64_t k = p - s.start;
            out[0] = (int) b;
            out[1] = (int) (b + k / s.gw);
            out[2] = (int) (b + k % s.gw);
            return;
        }
        shift += (int64_t) std::max(s.gh, s.gw) - n;
    }
    out[0] = out[1] = out[2] = (int) (p + shift);
}

}  // namespace hy4
