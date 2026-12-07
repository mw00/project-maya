// Project Maya - qwen4moe
//
// q4_dev_mm_multi.h - two or three independent projections of the same activation rows, in one launch. A backend
// whose family has a multi launcher implements q4_dev_mm_multi_ops; every other backend (and every set the launcher
// cannot take) keeps the canonical calls, one projection at a time.
//
// The caller sets the weight class and the fast flag first (q4_dev_fb::set_fast_class / set_fast), exactly as it does
// before a single mm, so a backend reads the same class for the whole set.
//
#pragma once

#include "q4_dev.h"

class q4_dev_mm_multi_ops {
  public:
    virtual ~q4_dev_mm_multi_ops() = default;
    virtual void mm_multi(const q4_launch & l, const q4a_mm * a, int n) = 0;
};

inline void q4_dev_mm_multi(q4_dev_ops & ops, const q4_launch & l, const q4a_mm * a, int n) {
    if (auto * f = dynamic_cast<q4_dev_mm_multi_ops *>(&ops)) {
        f->mm_multi(l, a, n);
        return;
    }
    for (int i = 0; i < n; ++i) {
        ops.mm(l, a[i]);
    }
}
