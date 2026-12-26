#pragma once

#include <algorithm>
#include <vector>

namespace hy4 {

struct TpFfeLayer {
    bool unsplit = false;
    int block_values = 0;   // the down matrix's block width, before the 64-value minimum
    int c = 0;              // slice_blocks: most blocks of one expert on one unit
};

// Bound expert_slices' l.ffe. A helper holds w consecutive units, but its exact
// block count (bn), when set, already covers all of them.
inline int tp_layer_unit_ffe(int n_ff_exp, TpFfeLayer layer, int w, int tp_ex_bv, int bn) {
    if (layer.unsplit) return n_ff_exp;
    if (layer.c == 0) return 0;   // no routed experts here
    if (tp_ex_bv > 0 && layer.block_values == tp_ex_bv)
        return std::max(1, bn) * tp_ex_bv;
    const int bv = std::max(layer.block_values, 64), B = n_ff_exp / bv;
    return (int) std::min<long long>(B, std::max(1LL, (long long) layer.c * w)) * bv;
}

// The same sh16 serves every routed layer. Round once, after taking the widest.
inline int tp_unit_max_ffe(int n_ff_exp, const std::vector<TpFfeLayer>& layers, int w,
                           int tp_ex_bv = 0, int bn = 0) {
    int width = 0;
    for (const auto& layer : layers) {
        width = std::max(width, tp_layer_unit_ffe(n_ff_exp, layer, w, tp_ex_bv, bn));
        if (width >= n_ff_exp) return n_ff_exp;
    }
    return (int) std::min<long long>(n_ff_exp, (width + 63LL) & ~63LL);
}

// Zero reserves full width. A later CPU-lane fallback pays only the remaining difference.
template <class ScratchBytes>
inline void tp_grow_ffe(int& current, int width, double& free_bytes, ScratchBytes scratch_bytes) {
    if (current == 0 || width <= current) return;
    const double before = (double) scratch_bytes(current);
    const double after = (double) scratch_bytes(width);
    free_bytes -= after - before;
    current = width;
}

}  // namespace hy4
