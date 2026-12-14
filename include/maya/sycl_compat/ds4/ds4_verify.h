// maya-ds4 on Intel Xe2 (Arc Pro B70): the dense GEMVs of a window of a few rows (a verify window, DSpark's drafts).
// ds4_iq.cu's mv_nc picks, for Q6_K and Q8_0 weights of 2+ columns, mv_rows_kernel (R = 2 rows a warp, every column's
// int8 activations held a lane while the rows decode) where CUDA measured it faster.  On the B70s it is the 4-row cliff
// measured there: a verify window of 4 rows 245.8 ms against 69.5 with mv_kernel (R 1), 3 rows 65.0 against 58.1 - the dense
// Q6_K stages 6-7x at 4 columns (four B70s, Maya-XS).  mv_kernel's
// row sums are mv_rows_kernel's - a row's lanes, sub-blocks, decode, sub_dot and fmaf order, then the warp sum - so the
// bits are the same (ds4_iq.cu's comment; held by a reference run's tensors and by drafted = plain token ids).
//   DS4_XE_MV_ROWS unset: mv_kernel (R 1) for 2+ columns on Intel; one column (a plain step) as before - R 1 there was
//   27.48 against 27.78 tok/s, plain 576 decode.  DS4_XE_MV_ROWS=1: CUDA's choice at every column count, as before.
//   MAYA_IQ_MV_ROWS=1/2/4 still forces R on any GPU (it is read first).
#pragma once
#include <cstdlib>

namespace maya::ds4::xe {
inline bool mv_one(int max_c) {
    static const bool cuda_choice = [] {
        const char* e = std::getenv("DS4_XE_MV_ROWS");
        return e != nullptr && std::atoi(e) == 1;
    }();
    return !cuda_choice && max_c >= 2;
}
}  // namespace maya::ds4::xe

// (ds4_iq.cu's rows_a_warp: R 1 on Intel; ds4_iq.cuh gives other builds false)
#define DS4_XE_MV_ONE(max_c) ::maya::ds4::xe::mv_one(max_c)
