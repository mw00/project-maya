// src/ds4/ds4_markov_q8_rule.hpp - pure-host rules for the drafter's markov head Q8_0 (DS4_MARKOV_Q8): the env
// switch and the default-on rule.  No CUDA; unit tested by tests/ds4_markov_q8_rule_test.cpp.
#pragma once
#include <cstdint>
#include <cstring>

namespace maya::ds4 {

// The env value: -1 not "0" / "1" (the load fails), 0 explicit off, 1 requested on (the caller checks the drafter and
// the rank), 2 unset (the default rule below).
inline int markov_q8_env(const char* value) {
    if (value == nullptr) return 2;
    if (std::strcmp(value, "1") == 0) return 1;
    if (std::strcmp(value, "0") == 0) return 0;
    return -1;
}

// The default (env unset) since v1.2.34 (Strata 0.2.7's default): Q8_0 blocks when the drafter is loaded, the rank is
// whole 32-value blocks and the pack's markov head is an F16 / BF16 [vocab][rank] table (2 bytes a value: the Q8_0
// rounding reads it whole; a pack already in Q8_0 or another layout keeps its way).  The drafts may change; every
// draft is verified, so the answer's tokens stay the model's own choices.
inline bool markov_q8_default_on(int n_mtp, int d_rank, bool head_f16_bf16, uint64_t head_bytes, int vocab) {
    return n_mtp > 0 && d_rank > 0 && d_rank % 32 == 0 && head_f16_bf16 &&
           head_bytes == (uint64_t) vocab * (uint64_t) d_rank * 2;
}

}  // namespace maya::ds4
