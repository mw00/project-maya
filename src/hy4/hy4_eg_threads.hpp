#pragma once
#include <algorithm>
#include <cstdio>

namespace hy4 {

struct EgThreads {
    int effective;
    bool overridden;
};

// A positive decimal override is bounded by the lane CPU count and by a 64-thread limit.
inline EgThreads eg_threads(const char* raw, int hardware, int allowed, bool direct, bool embedding = false) {
    const int automatic = embedding ? std::min(24, std::max(8, hardware / 3)) :
                          std::max(4, std::min(direct ? 16 : 8, hardware > 0 ? hardware : 8));
    if (!raw) return {automatic, false};
    int n = 0;
    for (; *raw; ++raw) {
        if (*raw < '0' || *raw > '9') return {automatic, false};
        n = std::min(64, n * 10 + (*raw - '0'));
    }
    if (n == 0) return {automatic, false};
    return {std::min(n, std::max(1, allowed)), true};
}

inline int eg_report_threads(EgThreads choice) {
    if (choice.overridden) std::fprintf(stderr, "HY4_EG_THREADS: effective=%d\n", choice.effective);
    return choice.effective;
}

}  // namespace hy4
