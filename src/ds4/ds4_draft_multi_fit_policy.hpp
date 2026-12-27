#pragma once

#include <cstddef>
#include <limits>

namespace maya::ds4 {

inline bool parse_draft_multi_fit4_env(const char* maya_val, const char* ds4_val) {
    const char* v = maya_val != nullptr ? maya_val : ds4_val;
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

constexpr int mk_ints_cap(int k_win) noexcept {
    return k_win > 0 && k_win <= (std::numeric_limits<int>::max() / 2) ? 2 * k_win : 0;
}

constexpr std::size_t mk_ints_alloc_count(int k_win, bool fit_on) noexcept {
    if (k_win <= 0) return 0;
    if (fit_on) return (std::size_t) mk_ints_cap(k_win);
    return k_win <= std::numeric_limits<int>::max() - 2 ? (std::size_t) (k_win + 2) : 0;
}

// Effective causal MTP draft block length per conversation for draft_multi:
// - When fit_on == false: preserves stock exact-d_block check (n*T <= k_win and n*(T+1) <= k_win+2).
// - When fit_on == true: clamps T_eff = min(d_block, k_win / n_conv) provided T_eff >= 2 and
//   n*(T_eff+1) <= mk_ints_cap(k_win), allowing n=4 under kWin=16 to run in one causal pass of
//   4x4=16 rows instead of splitting into 3+1 two passes.
constexpr int draft_multi_block(int n_conv, int d_block, int k_win, bool fit_on) noexcept {
    if (n_conv < 2 || d_block < 1 || k_win < 2) return 0;
    const int max_t = k_win / n_conv;
    const int cap_ints = fit_on ? mk_ints_cap(k_win)
                                : (k_win <= std::numeric_limits<int>::max() - 2 ? k_win + 2 : 0);
    if (cap_ints <= 0) return 0;
    const int max_w = cap_ints / n_conv;
    if (d_block <= max_t) {
        return d_block < max_w ? d_block : 0;
    }
    if (!fit_on || max_t < 2) return 0;
    return max_t < max_w ? max_t : 0;
}

}  // namespace maya::ds4
