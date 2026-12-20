// include/strata/program/slot_slim.hpp - opt-in slim batch slot sessions (header-only, CPU).
//
// STRATA_SLOT_SLIM=1 (opt-in; unset or 0: legacy full SessionState per slot): batch slot sessions (`bslot_ss`)
// never run single-token decode (`session_token` / `session_replay`), so they never touch their own single-token
// scratch arenas (`gdn_buffers`, `qsa_buffers`, `moe_buffers`, `block_buffers`), and their RoPE `cos_tab`/`sin_tab`
// is an identical read-only copy of the stage's main session table (`qsa_state_init` already supports `share_rope`).
//
// Skipping those scratch arenas and borrowing the main session's RoPE table is 0-ULP bit-exact and reclaims
// ~10.5 MiB/slot at 8K, ~16.5 MiB/slot at 32K, ~24.8 MiB/slot at 64K, and ~41.0 MiB/slot at 128K on q4_lite
// (~336 MiB to ~1.31 GiB at --batch 32).
#pragma once

#include <cstdint>

namespace strata::program {

/// Parse STRATA_SLOT_SLIM (strictly opt-in: only non-empty, non-"0" values enable it).
inline bool slot_slim_enabled(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

/// Exact RoPE cos+sin bytes saved per batch slot when borrowing the main session's table.
inline uint64_t slot_slim_rope_bytes(int64_t max_cells, int64_t n_rot) {
    if (max_cells <= 0 || n_rot <= 0) return 0;
    return (uint64_t) max_cells * (uint64_t) (n_rot / 2) * sizeof(float) * 2;
}

}  // namespace strata::program
