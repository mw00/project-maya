// src/hy4/hy4_load_threads.hpp - load-time CPU thread count bounded by --cpu-threads.
#pragma once

#include <algorithm>

namespace hy4 {

// Choose the number of worker threads for load-time weight quantization (draft_head_q4k, bf16_to_q4_k, bf16_to_q8_0).
// When the user explicitly sets --cpu-threads (> 0), honor it as the ceiling (still clamped to [1, cap]);
// otherwise fall back to hardware concurrency clamped to [1, cap].
inline int load_threads(int cpu_threads, int hw_threads, int cap) {
    const int base = (cpu_threads > 0) ? cpu_threads : std::max(1, hw_threads);
    const int lim = std::max(1, cap);
    return std::max(1, std::min(lim, base));
}

}  // namespace hy4
