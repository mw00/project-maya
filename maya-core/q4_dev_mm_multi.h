// A multi-projection request shares one activation and one dispatch descriptor.
#pragma once
#include "q4_dev.h"

inline void q4_dev_mm_multi(q4_dev_ops & ops, const q4_launch & l, const q4a_mm * a, int n) {
    ops.mm_multi(l, a, n);
}
