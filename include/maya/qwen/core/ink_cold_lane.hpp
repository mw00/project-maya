// strata-inkling CUDA, hybrid placement: which lane computes the cold experts (the ones that are not on the card), decided by a short probe at the start.
//
// STRATA_INK_EXACT unset: the same few decode steps are timed with the CPU lane and with the card's own copy-in lane (the "exact" lane: the same bits as an all-resident run), the lanes
// alternating for three rounds (a noisy start gets three more), and the best round of each lane is compared. The CPU lane is kept only when it is clearly faster: its best time is
// below kCpuClearlyFaster (0.95) of the copy-in lane's best time; a tie goes to the exact lane.
//
// Why 0.95 and the best round (0.2.26; 0.2.25 had 0.9 and the median):
//  - RTX 5070 12 GB (Windows, SQ-10, drafter off): CPU lane 9.0 to 9.5 ms, copy-in 8.6 to 8.8 ms, so t_cpu / t_copy is 1.03 to 1.10; the copy-in lane decodes 11 to 64 % faster there (65-68 against
//    73 tok/s, 34.5 against 56.4 on a 4K document). The CPU lane must not win at that ratio.
//  - RTX 3070 8 GB (rented box, SQ-20, 17.5 tok/s on the CPU lane against 14.3 on the copy-in lane): CPU lane 68.6 to 70.4 ms, copy-in 78.3 to 79.6 ms, t_cpu / t_copy 0.87 to 0.89, which is only
//    1 to 3 % under the 0.9 line of 0.2.25. 0.95 leaves 6 to 8 % on that side and 6 to 10 % on the 5070 side.
//  - the best round, not the median: a noisy neighbour or a throttled start only makes a reading slower, never faster; the minimum of the rounds is the reading of the lane itself.
//
// STRATA_INK_LANE_PROBE_OLD=1 brings the 0.2.24 rule back (one probe per lane, the CPU lane unless the copy-in lane is 10 % faster).
#pragma once

#include <algorithm>
#include <vector>

namespace maya::qwen::core {

/// The CPU lane has to be this much faster (its time below this fraction of the copy-in lane's) to be kept.
inline constexpr double kCpuClearlyFaster = 0.95;

/// The median of the timed probes of one lane (the middle one of an odd count, the mean of the two middle ones of an even count); 0 for no probe.
inline double ink_probe_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// The best (smallest) round of one lane; 0 for no probe.
inline double ink_probe_best(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

/// Slowest round over the best round of one lane (1.0 = all rounds equal); 1.0 for fewer than two rounds.
inline double ink_probe_spread(const std::vector<double>& v) {
    if (v.size() < 2) return 1.0;
    const auto mm = std::minmax_element(v.begin(), v.end());
    return *mm.first > 0.0 ? *mm.second / *mm.first : 1.0;
}

/// true: the cold experts are copied into the card and computed by its kernels (the exact lane); false: computed on the CPU where they are.
/// `t_cpu`, `t_card`: the probe's time per token with each lane (the best round of each). `old_rule`: STRATA_INK_LANE_PROBE_OLD=1.
inline bool ink_cold_lane_exact(double t_cpu, double t_card, bool old_rule) {
    if (old_rule) return t_card < 0.9 * t_cpu;
    return !(t_cpu < kCpuClearlyFaster * t_card);
}

}  // namespace strata::core
