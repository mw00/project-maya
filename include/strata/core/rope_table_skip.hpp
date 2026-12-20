#pragma once
// include/strata/core/rope_table_skip.hpp - pure decision rule for STRATA_ROPE_TABLE_SKIP=1 (src/core/layer.cpp).
//
// Two kinds of QSA kernels read the precomputed RoPE cos/sin table (64 MiB at 262K cells, 256 MiB at 1M cells):
//   - non-native kernels (rope_neox_apply, indexer_key_append) always read it;
//   - native kernels (native_rope, native_qsa_indexer) compute angles on device unless STRATA_ROPE_TABLE=1 opts in.
//
// With STRATA_ROPE_TABLE_SKIP=1 (opt-in; default off so the default VRAM layout stays byte-identical to upstream),
// the session omits allocating and uploading cos_tab/sin_tab when both native kernels are active and STRATA_ROPE_TABLE
// is not set. Applies to Flash-Next QsaState only (q4lite manages its own g_cos/g_sin table).
//
// Adapted from dzubakin/strata-scoria (MIT, commit ac4ddf19c8), made opt-in and guarded against fallback null derefs.

namespace strata::core {

/// True when the session must allocate and populate QsaState's RoPE cos/sin table.
constexpr bool qsa_rope_table_needed(bool skip_opt_in, bool native_rope, bool native_indexer, bool rope_table_opt_in) {
    if (!skip_opt_in || rope_table_opt_in) return true;
    return !(native_rope && native_indexer);
}

}  // namespace strata::core
