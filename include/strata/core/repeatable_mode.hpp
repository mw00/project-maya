// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/repeatable_mode.hpp - what STRATA_REPEATABLE=1 sets on the command-line options (header-only, no GPU).
//
// Opt-in, prepared for the owner's decision on a repeatable default (KQP-TAKE, 0.2.34).  Same answer for a single chat on the
// same card, whatever the RAM state; parallel chats can still differ, because batched arithmetic depends on how the chats overlap.
// Every expert that is not in the GPU cache runs on the CPU (--pcie-frac 0 when none is given), so the CPU / GPU split no longer
// follows the pinned RAM complement that the free RAM at start-up sizes.  The adaptive swaps stay on (their rounds fall at fixed
// windows of the one request); freezing them was measured and dropped: it does not make --batch repeat (the window make-up still
// varies with the timing) and it costs decode (RTX 5070 single chat about half the short decode, --batch 4 -11..-17%).
// Measured with this form: RTX 5070 pinned budgets 1 and 8 GiB give byte-identical logits; R9700 3 of 3 starts the same, decode
// within noise; RTX 3090 Flash-Next one chat at a time repeats.  The other parts (prefill CPU share 0, fixed window table, no
// adaptive overlap) are env defaults set in generate.cpp.  A value given on the command line always wins.
#pragma once

namespace strata::core {

struct RepeatableOpts {
    double pcie_frac = -1.0;         ///< < 0: not given
    int adapt_every = 4;
    bool adapt_every_given = false;
    int adapt_swaps = 96;
    bool adapt_swaps_given = false;
    int batch = 0;                   ///< --batch N (0: no batch server); the rule is the same for every N
};

/// Sets --pcie-frac 0 when none is given; the adaptive tier and --batch are left as they are.
inline void apply_repeatable(RepeatableOpts& o) {
    if (o.pcie_frac < 0.0) o.pcie_frac = 0.0;
}

}  // namespace strata::core
