#pragma once
// Opt-in experimental high-throughput prefill switch for RTX 30 (sm_86).
//
// Plain STRATA_RTX30_Q4=1 (and STRATA_RTX30_Q4_EXACT=1) activates ONLY 0-ULP
// bit-exact prefill speedups (mean KL = 0.000000, 100% top-1, 400/400 greedy parity).
// Setting STRATA_RTX30_Q4_PF_EXP=1 alongside STRATA_RTX30_Q4=1 (without _EXACT=1)
// opts into the reduced-precision / non-bitwise INT8 Tensor Core and PR 5/6/7
// prefill kernels whose Qwen4 MoE router-amplified 48-prompt KL exceeds 0.0015.

#include "strata/core/rtx30_q4.hpp"
#include <cstdlib>

namespace strata::prefill {

inline bool rtx30_q4_pf_exp(int device = -1) noexcept {
    const bool fast = (device >= 0) ? strata::core::rtx30_q4_fast(device) : strata::core::rtx30_q4_fast();
    if (!fast) return false;
    return strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_PF_EXP", false);
}

}  // namespace strata::prefill
