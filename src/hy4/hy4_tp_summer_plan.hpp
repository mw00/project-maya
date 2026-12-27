// src/hy4/hy4_tp_summer_plan.hpp - Summer::sum16 divides whole rows among the caller and its helpers.
#pragma once

#include <cstddef>

namespace hy4 {

struct Sum16Plan {
    size_t per;   // rows per thread, except possibly the last
    int active;   // includes the caller
};

constexpr Sum16Plan plan_sum16(size_t rows, int threads) {
    if (rows < 4 || threads <= 1) return {rows, 1};
    // The minimum and cache-line rounding for sums of individual values do not apply to rows.
    const size_t per = 1 + (rows - 1) / (size_t) threads;
    return {per, 1 + (int) ((rows - 1) / per)};
}

#if defined(HY4_TP_HOST_ONLY)
// Only the host regression test builds this path. Set between jobs, read by each participating thread.
namespace summer_test {
inline bool force_scalar = false;
inline void (*observe_rows)(size_t first, size_t last, bool f16c) = nullptr;
}  // namespace summer_test
#endif

}  // namespace hy4
