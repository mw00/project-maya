// src/ds4/ds4_attn_split_rule.hpp - pure-host rules for the split-KV sparse attention path (MAYA_DS4_ATTN_SPLIT):
// the switch and the few-queries eligibility.  No CUDA; unit tested by tests/ds4_attn_split_rule_test.cpp.
#pragma once
#include <cstdlib>

namespace maya::ds4 {

// MAYA_DS4_ATTN_SPLIT (else DS4_ATTN_SPLIT): a non-zero whole number turns the split-KV attention on; unset, "0" or
// not a whole number turns it off.  The MAYA_ value wins when set (as the engine's other MAYA_DS4_ settings).
inline bool attn_split_env_on(const char* maya_value, const char* plain_value) {
    const char* v = maya_value != nullptr ? maya_value : plain_value;
    if (v == nullptr || *v == '\0') return false;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return end != v && *end == '\0' && n != 0;
}

// attn_split_go's gate: a gen-0 few-queries call (a decode step or a DSpark verify window) of packed FP4 rows, heads
// a multiple of the block's head group G, T within the row scratch's queries (max_t), the part scratch allocated
// (scratch_ok: split_part non-null), the largest query's rows (total_max = nwin + nsel) within max_rows and the
// chunks (rows_a_chunk rows each) within the chunk cap nsplit_cap.  Anything else keeps the incumbent path.
// A tree verification window (AttnRows::tree / anc) is NOT gated here: the split kernels remap the window rows
// themselves (attn_split_part's anc lookup), the same rows as the incumbent kernel's.
inline bool attn_split_eligible(bool env_on, bool fp4_rows, int gen, int heads, int G, int T, int max_t,
                                bool scratch_ok, int total_max, int max_rows, int nsplit_cap, int rows_a_chunk) {
    return env_on && fp4_rows && gen == 0 && heads > 0 && G > 0 && heads % G == 0 && scratch_ok && T >= 1 &&
           T <= max_t && total_max > 0 && total_max <= max_rows && rows_a_chunk > 0 &&
           (total_max + rows_a_chunk - 1) / rows_a_chunk <= nsplit_cap;
}

}  // namespace maya::ds4
