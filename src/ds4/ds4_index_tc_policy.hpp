#pragma once

#include <climits>
#include <cstdlib>

namespace maya::ds4 {

// Parse MAYA_DS4_INDEX_TC_MIN_N (or DS4_INDEX_TC_MIN_N): minimum key-row count N required
// before dispatching to the int8 tensor-core / WMMA indexer kernel when DS4_INDEX_TC is active.
// 0 (default): no key-row gate (existing behavior unchanged).
// Empty, invalid, or non-positive strings resolve to 0; values above INT_MAX clamp to INT_MAX.
inline int parse_index_tc_min_n(const char* raw) {
    if (raw == nullptr || *raw == '\0') return 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (end == raw || v <= 0) return 0;
    if (v > INT_MAX) return INT_MAX;
    return static_cast<int>(v);
}

// Resolve effective minimum key-row gate with MAYA_DS4_INDEX_TC_MIN_N taking precedence over
// bare DS4_INDEX_TC_MIN_N when set to a non-empty string.
inline int resolve_index_tc_min_n(const char* maya_val, const char* bare_val) {
    if (maya_val != nullptr && *maya_val != '\0') return parse_index_tc_min_n(maya_val);
    return parse_index_tc_min_n(bare_val);
}

// Whether a single-run index_score call with key-row count `n` should enter the int8 TC / WMMA path.
// When min_n <= 0, identical to `tc_base_on`.
inline bool index_tc_admits(bool tc_base_on, int n, int min_n) {
    if (!tc_base_on) return false;
    if (min_n <= 0) return true;
    return n >= min_n;
}

// Whether portable multi-conversation `index_score_rows` matches single-run dispatch for a batch
// whose maximum key-row span is `n_max` (0 probes whether batched rows can ever run on this device).
// - When TC is off (`!tc_base_on`): always true.
// - When TC is on and `min_n <= 0`: always false (existing behavior: TC runs at every n).
// - When TC is on and `min_n > 0`: true while `n_max < min_n` so short multi-conversation batches
//   keep single-launch `index_score_rows`, falling back to per-run TC once any run reaches `min_n`.
inline bool index_tc_allows_batched_rows(bool tc_base_on, int n_max, int min_n) {
    if (!tc_base_on) return true;
    if (min_n <= 0) return false;
    return n_max < min_n;
}

}  // namespace maya::ds4
