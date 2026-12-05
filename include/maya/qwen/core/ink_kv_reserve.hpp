// strata-inkling CUDA: what the K/V auto-offload keeps free for the workspaces the runner allocates AFTER the global K/V.
//
// The engine sizes the window of the global K/V that stays on the card (3/4 of what fits) from the memory left after the experts, minus this reserve.
// v0.2.20 reserved 640 MiB (1280 from 8 slots) plus 160 MiB when the file carries a drafter. 759ccf6c6 raised that to 768 (+256), more than the loader
// leaves for the same workspaces on a card of up to 13 GB (512 MiB, +224 with a drafter), and on a 12 GB card the window fell from 7168 to 2304 positions
// (SQ-10) and from 5120 to 0 (UD-Q4_K_XL): decode at a 4K prompt 39.5 -> 29.2 and 10.2 -> 8.9 tok/s.
// These are v0.2.20's values again, exactly.
#pragma once

#include <cstddef>

namespace maya::qwen::core {

constexpr size_t kInkWsReserveFewSlotsBytes  = 640ull << 20;    // under 8 slots
constexpr size_t kInkWsReserveManySlotsBytes = 1280ull << 20;   // 8 slots and more
constexpr size_t kInkWsReserveDrafterBytes   = 160ull << 20;    // when the file carries a drafter

inline size_t ink_runner_ws_reserve_bytes(int max_slots, bool drafter_in_file) {
    return (max_slots >= 8 ? kInkWsReserveManySlotsBytes : kInkWsReserveFewSlotsBytes) + (drafter_in_file ? kInkWsReserveDrafterBytes : 0);
}

// A compact trunk whose experts are all on the card but not all SF4 (COMPACT_HYBRID with e.g. SQ-15, one slot): the workspaces after the K/V keep their
// non-compact sizes (moe_ws S_K buffers, d_w_scratch, d_ctrl_*, d_img_emb, the BF16 screen, cuBLAS' own workspace, no slab), about 144 KiB more per batch row
// and 116 MiB more fixed than COMPACT's 520 KiB per row + 237 MiB. RTX 5080, SQ-15, max_batch 256: ~471 MiB measured after the K/V; this gives 519 MiB.
constexpr size_t kInkCompactResidentWsPerRowBytes = 664ull << 10;
constexpr size_t kInkCompactResidentWsConstBytes  = 353ull << 20;

inline size_t ink_compact_resident_ws_reserve_bytes(int max_batch) {
    return (size_t)(max_batch > 0 ? max_batch : 1) * kInkCompactResidentWsPerRowBytes + kInkCompactResidentWsConstBytes;
}

}  // namespace strata::core
