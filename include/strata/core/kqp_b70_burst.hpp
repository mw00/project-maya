// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/kqp_b70_burst.hpp - whether the SYCL engine's B70 burst co-read admission is on (header-only, no GPU).
//
// Owner, 2026-12-17: STRATA_KQP_B70_BURST_ADMIT stays off unless it is set explicitly.  It no longer follows STRATA_KQP_B70=1:
// with the burst admission on, two or more BGEN lines arriving together on a raw `--serve --batch N` with the conversation cache
// off ended the engine with an access violation on the Arc Pro B70 (KQP-INTEL, 0.2.34 review; root cause open).  HANDOFF 2.2
// already said a plain STRATA_KQP_B70=1 leaves the co-read off.  "0", empty or unset: off; any other number: on.
#pragma once

#include <cstdlib>

namespace strata::core {

/// `v`: the value of STRATA_KQP_B70_BURST_ADMIT (nullptr when unset).
inline bool kqp_b70_burst_admit_from(const char* v) {
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

}  // namespace strata::core
