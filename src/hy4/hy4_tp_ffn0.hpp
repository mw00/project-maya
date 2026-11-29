// src/hy4/hy4_tp_ffn0.hpp - pure C++ policy helpers for opt-in HY4_TP_FFN0_FAST (0-miss CPU lane bypass and
// tensor-parallel partial-layer FFN overlap on the member that owns the CPU lane).
#pragma once

#include <cstdlib>

namespace hy4 {

/// Parse HY4_TP_FFN0_FAST into a clamped mode:
///   0 (default): off, baseline behavior unchanged
///   1: skip empty CPU-lane dispatch + zero-buffer H2D/add on 0-miss layers, and overlap shared-expert down on
///      partial TP layers with model-space sum
///   2: mode 1 + fork rdown / shared-expert chain onto the side stream (gp.s4 / evf2) on partial TP layers
inline int parse_tp_ffn0_fast(const char* env_val) {
    if (!env_val || !env_val[0]) return 0;
    const int v = std::atoi(env_val);
    if (v <= 0) return 0;
    return v >= 2 ? 2 : 1;
}

/// Whether a partial (CPU-lane) tensor-parallel MoE layer forks its rdown + shared-expert chain onto gp.s4.
inline bool tp_ffn0_partial_fork(int mode, bool ffn_fork_on, bool q8f_t, bool tp_member, bool dense, bool model_sum,
                                 bool partial, bool has_side_events, bool fx_off, bool profile_off,
                                 bool check_tp_off) {
    return mode >= 2 && ffn_fork_on && q8f_t && tp_member && !dense && model_sum && partial && has_side_events &&
           fx_off && profile_off && check_tp_off;
}

/// Whether a partial (CPU-lane) layer queues shared-expert swiglu + sh_down early on the main stream alongside the
/// CPU lane (preserving baseline single-GPU behavior when mode == 0, extending to TP model_sum when mode >= 1).
inline bool tp_ffn0_sh_early(int mode, bool t_decode, bool forked, bool pforked, bool tp_member, bool model_sum) {
    return t_decode && !forked && !pforked && (!tp_member || (mode >= 1 && model_sum));
}

/// Whether a 0-miss CPU-lane layer can bypass cpu_experts(), zero H2D copy, and k::add().
inline bool tp_ffn0_skip_zero_miss(int mode, bool lane_entries_empty) {
    return mode >= 1 && lane_entries_empty;
}

}  // namespace hy4
