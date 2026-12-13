#pragma once
// Pure-C++ KV-grow geometry, hysteresis, and safety invariant math (0 CUDA dependencies).
// Used by src/ds4/ds4_model.cu and exhaustively property-tested on CPU by tests/ds4_kv_grow_sim_test.cpp.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ds4::kv_grow {

static constexpr int64_t kMargin = 8192;
static constexpr int64_t kClose  = 24576;
static constexpr int     kBoundsCap = 2048;

inline size_t align256_up(size_t x) { return (x + 255u) & ~size_t(255); }
inline size_t align256_down(size_t x) { return x & ~size_t(255); }

// Number of cells of size U at the end of [0, top) that stay strictly clear of `tokens` KV rows.
inline int clear_cells(size_t top, size_t U, int max_cells, int ratio, size_t ckv_rb, int64_t tokens) {
    if (U == 0 || max_cells <= 0) return 0;
    const int r = std::max(1, ratio);
    const size_t used = (size_t) (std::max<int64_t>(tokens, 0) / r + 2) * ckv_rb;
    if (used >= top) return 0;
    return (int) std::min<size_t>((top - used) / U, (size_t) max_cells);
}

// Number of live slots in strip k (out of n interleaved layers) when `cells` tail cells are free.
inline int strip_live(int cap, int k, int n, int cells) {
    if (cap <= 0 || n <= 0 || cells <= k) return 0;
    return std::min(cap, (cells - k - 1) / n + 1);
}

// Hysteresis rule: shrink immediately when h < live; grow only by full layer rows (or all cells)
// so +/-1-token draft rollbacks never thrash expert slot mapping.
inline int hysteresis_hard(int h, int live, int n_layers, int max_cells) {
    return (h < live || h >= live + n_layers || h == max_cells) ? h : live;
}

// Upper bound on additional recent slots a layer can accept without overflowing c.bounds[2048].
inline int max_add_slots(int n_exp, int pve) {
    return std::max(0, kBoundsCap - 1 - n_exp - pve);
}

// Byte offset from KV array base for slot `slot_i` (0 <= slot_i < cap) in strip k of n interleaved layers.
inline size_t strip_slot_offset(size_t top, size_t U, int cap, int n_layers, int k, int slot_i) {
    const size_t base_off = top - ((size_t) (cap - 1) * (size_t) n_layers + (size_t) k + 1) * U;
    return base_off + (size_t) slot_i * (size_t) n_layers * U;
}

// True iff the current live region [top - live * U, top) is strictly disjoint from KV [0, used_bytes).
inline bool no_overlap(size_t top, size_t U, int live, size_t used_bytes) {
    if (live <= 0) return true;
    const size_t lent_bytes = (size_t) live * U;
    if (lent_bytes > top) return false;
    return used_bytes <= (top - lent_bytes);
}

}  // namespace ds4::kv_grow
