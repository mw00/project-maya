// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/slot_drafter_fit.hpp - the --batch VRAM rule for per-chat drafters (header-only, no GPU).
//
// Owner, 2026-12-16 ("Keep both chats running"): when one card is short of VRAM for --batch N with per-chat MTP
// (--batch-mtp / STRATA_BATCH_MTP=1), the per-chat drafters give way and every requested slot stays.  The rule never
// lowers the slot count, and it says nothing without per-chat drafters (a plain --batch keeps the 0.2.33 path, where the
// solo draft layer is the last thing to go).  The VRAM order stays the owner's: the drafter first, then the picture reader,
// then the experts fill the rest; no fixed headroom besides the person's reserve (--vram-reserve-mib).
#pragma once

#include <cstdint>

namespace strata::core {

struct SlotDrafterFit {
    int slots = 0;                   ///< always the slots asked for
    bool drop_slot_drafters = false; ///< true: run every slot without its per-chat drafter
};

/// slots: the slots carved (>= 2); slot_bytes: one slot session; drafter_bytes: one slot's per-chat drafter;
/// free_bytes: free VRAM before the expert cache; keep_free: what the solo drafter, head, prompt path, the person's
/// reserve and a minimal expert cache need; per_chat_drafters: --batch-mtp / STRATA_BATCH_MTP=1 is on.
inline SlotDrafterFit slot_drafter_fit(int slots, uint64_t slot_bytes, uint64_t drafter_bytes, uint64_t free_bytes,
                                       uint64_t keep_free, bool per_chat_drafters) {
    SlotDrafterFit r;
    r.slots = slots;
    if (!per_chat_drafters || slots < 2 || drafter_bytes == 0) return r;
    const uint64_t avail = free_bytes > keep_free ? free_bytes - keep_free : 0;
    const uint64_t need = (uint64_t) slots * (slot_bytes + drafter_bytes);
    r.drop_slot_drafters = need > avail;
    return r;
}

}  // namespace strata::core
