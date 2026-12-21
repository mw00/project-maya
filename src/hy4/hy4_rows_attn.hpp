// src/hy4/hy4_rows_attn.hpp - --parallel N: what a segment's attention (hy4_rows_attn.inc) computes from its window
// alone, as plain C++ for the CPU tests (tests/hy4_rows_attn_test.cpp)
#pragma once

#include <cstdint>

namespace hy4 {

// The indexer's pools for a window [p0, p0 + n) of one request (n <= kMaxWin: a token window is one sub-batch), as
// attn_core computes them: the pools it completes, [g0, g1) (ix_pool's: pool j holds positions j kpool .. (j + 1)
// kpool - 1, complete once the last of them is stored), and the pools its last row scores, n_pool (ix_score's: the
// ones before that row's own)
struct SegPools {
    int64_t g0 = 0, g1 = 0;
    int n_pool = 0;
};
inline SegPools seg_pools(int64_t p0, int n, int kpool) {
    SegPools r;
    r.g0 = p0 / kpool;
    r.g1 = (p0 + n) / kpool;   // ((last + 1) / kpool, last = p0 + n - 1)
    r.n_pool = (int) ((p0 + n - 1) / kpool);
    return r;
}

}  // namespace hy4
