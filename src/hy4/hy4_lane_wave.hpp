// CPU lane decode only. Keep contiguous row boundaries, the row kernel and the final reduction intact.
#pragma once

#include <cstdlib>
#include <cstring>

namespace hy4 {

inline bool lane_wave_on(const char* s) { return s && std::strcmp(s, "1") == 0; }

// The scheduler and its memo key must agree for the lifetime of the process.
inline bool lane_wave_enabled() {
#if defined(MAYA_LING_SWIGLU)
    constexpr bool wave = false;
#else
    static const bool wave = lane_wave_on(std::getenv("HY4_LANE_WAVE"));
#endif
    return wave;
}

// A fixed 128-row job can leave most of a last wave empty. Choose the largest aligned block with
// the shortest ideal critical path. No cost model for ragged tails or multi-token expert reuse here.
inline int lane_wave_chunk(int stock, int rows, int groups, int tokens, int workers, bool on) {
    if (!on || tokens != 1 || groups < 5 || groups > 16 || workers < 1 || stock != 128 ||
        rows <= 0 || rows % 128 != 0) return stock;
    const long long team = 1LL + workers;  // the caller helps in this regime
    const auto cost = [=](int chunk) {
        const long long jobs = 1LL * groups * (rows / chunk);
        return ((jobs + team - 1) / team) * chunk;
    };
    int best = stock;
    for (int chunk = 96; chunk >= 32; chunk -= 32)
        if (rows % chunk == 0 && cost(chunk) < cost(best)) best = chunk;
    return best;
}

}  // namespace hy4
