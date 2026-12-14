// maya-ds4 on Intel Xe2 (Arc Pro B70): the drafted step (DSpark drafts, then the verify window).
#pragma once
#include <cstdlib>

#define MAYA_DS4_XE_WIN 1

namespace maya::sycl_compat::ds4 {

// DS4_XE_DRAFT_HEAD=0: the lazy drafter's trunk head in its stages as before - rows 0-1, then, if the cut has not
// stopped, rows 2 .. lim, each a pass over the whole head (Maya-XS: 0.94 ms a pass on a B70 whatever its 2 to 6 columns,
// a read of the head's 434 MB).  Default on: the first stage that needs the head computes it for all lim rows in one pass;
// the later stage then only takes its picks (markov, argmax) and confidences.  Every row of the head is its own sum
// (xe_mvx_kernel's bits do not depend on the column count), so the logits, drafts and confidences are the same bits and
// the cut is the same; a stage the cut skips costs only the extra columns.
inline bool xe_draft_head_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_DRAFT_HEAD");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace maya::sycl_compat::ds4
