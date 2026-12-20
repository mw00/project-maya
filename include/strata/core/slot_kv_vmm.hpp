// include/strata/core/slot_kv_vmm.hpp - per-slot 2 MiB elastic VMM chunk sizing & cache-borrow planning (header-only, CPU).
//
// STRATA_SLOT_KV_ELASTIC (opt-in; unset or 0: legacy static per-slot KV arena):
//   =1      reserve full max_context virtual addresses per batch slot, map 0 physical chunks while idle,
//           grow on demand in 4096-cell (2 MiB) steps on admission/decode (free VRAM first, then borrowing
//           2 MiB VMM chunks from the expert cache and refilling on shrink), and unmap back to 0 when
//           uncached slots end.
//   =N>=256 same elastic VMM range, pre-mapping N initial cells per slot at startup (reserving room before auto cache).
//
// Attribution:
//   - 2 MiB elastic VMM chunk-plan math (zero-idle-chunk floor, tail-block guard for indexer pooled keys,
//     non-VMM placement of sub-granule scale tables): clean-room adaptation of ElasticVmmChunkPlan from
//     PcificLtd/perence (MIT License, Copyright (c) 2026 Pcific Marketplaces Ltd), layered onto Strata's
//     VmmRange (strata/core/vmm.hpp).
//   - Free-VRAM-first + expert-cache VMM borrow/return fallback: adapted from @nentor's PR #8782
//     (commit 3736eddc3, STRATA_BATCH_KV_GROW) to eliminate multi-slot growth OOMs on 16/24 GB GPUs.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// Parse STRATA_SLOT_KV_ELASTIC.
/// Returns false when unset, empty, "0", or invalid.
/// When true, sets `init_cells` to 0 for "=1" (lazy idle=0 MiB) or to N when N >= 256.
inline bool slot_kv_elastic_parse(const char* env, int64_t& init_cells) {
    init_cells = 0;
    if (env == nullptr || env[0] == '\0') return false;
    char* end = nullptr;
    const long long v = std::strtoll(env, &end, 10);
    if (end == env || v <= 0) return false;
    init_cells = v >= 256 ? (int64_t) v : 0;
    return true;
}

/// Only back `idx_pooled` with VMM when its full size exceeds one VMM granule (2 MiB on CUDA, i.e. max_ctx > 16K
/// on q4_lite). At 8K/16K keeping `idx_pooled` (1-2 MiB/layer) in the session arena avoids 2 MiB rounding waste.
inline bool slot_kv_idx_uses_vmm(int64_t pooled_rows, int64_t idx_dim, uint64_t granule) {
    if (pooled_rows <= 0 || idx_dim <= 0 || granule == 0) return false;
    const uint64_t bytes = (uint64_t) pooled_rows * (uint64_t) idx_dim * sizeof(float);
    return bytes > granule;
}

/// Number of page slots needed for `cells` (0 when cells <= 0 so idle slots map 0 physical chunks).
inline int64_t slot_kv_slots_for_cells(int64_t cells, int64_t page_size, int64_t max_slots) {
    if (cells <= 0 || page_size <= 0 || max_slots <= 0) return 0;
    const int64_t s = (cells + page_size - 1) / page_size;
    return s < max_slots ? s : max_slots;
}

/// Whole VMM chunks needed to cover `slots * per_slot` bytes (0 when slots <= 0).
inline int64_t slot_kv_chunks_for_slots(int64_t slots, uint64_t per_slot, uint64_t granule) {
    if (slots <= 0 || per_slot == 0 || granule == 0) return 0;
    return (int64_t) (((uint64_t) slots * per_slot + granule - 1) / granule);
}

/// Whole VMM chunks needed to cover `idx_pooled` up to `cells` plus a tail guard of `guard_blocks` rows.
inline int64_t slot_kv_idx_chunks_for_cells(int64_t cells, int64_t idx_block, int64_t idx_dim, int64_t pooled_rows,
                                            uint64_t granule, int64_t guard_blocks = 64) {
    if (cells <= 0 || idx_block <= 0 || idx_dim <= 0 || pooled_rows <= 0 || granule == 0) return 0;
    const int64_t rows = std::min<int64_t>(pooled_rows, cells / idx_block + 2 + guard_blocks);
    const uint64_t bytes = (uint64_t) rows * (uint64_t) idx_dim * sizeof(float);
    return (int64_t) ((bytes + granule - 1) / granule);
}

/// Target cell count when growing a slot: round up to `step_cells` (4096 = one 2 MiB INT8 K/V chunk on q4_lite).
inline int64_t slot_kv_target_cells(int64_t need_cells, int64_t max_cells, int64_t step_cells = 4096) {
    if (need_cells <= 0 || max_cells <= 0) return 0;
    if (step_cells <= 0) step_cells = 4096;
    const int64_t rounded = ((need_cells + step_cells - 1) / step_cells) * step_cells;
    return rounded < max_cells ? rounded : max_cells;
}

/// Free VRAM headroom to leave untouched before borrowing from the expert cache (384 MiB floor or
/// --vram-reserve-mib when larger, matching @nentor's #8782 commit 3736eddc3).
inline uint64_t slot_kv_free_vram_keep_bytes(int vram_reserve_mib, bool vram_reserve_given) {
    const int keep_mib = std::max(384, vram_reserve_given ? vram_reserve_mib : 0);
    return (uint64_t) keep_mib << 20;
}

/// How many whole VMM chunks can be allocated from free VRAM above `keep_bytes` (capped at `need_chunks`).
inline int64_t slot_kv_free_vram_chunks(uint64_t free_bytes, uint64_t keep_bytes, uint64_t granule,
                                        int64_t need_chunks) {
    if (need_chunks <= 0 || granule == 0 || free_bytes <= keep_bytes) return 0;
    const int64_t avail = (int64_t) ((free_bytes - keep_bytes) / granule);
    return avail < need_chunks ? avail : need_chunks;
}

struct SlotKvBorrowPlan {
    int64_t from_spare = 0;     ///< already-held spare chunks reused first
    int64_t from_free = 0;      ///< chunks allocated from free VRAM above keep_bytes (avoids expert eviction)
    int64_t from_cache = 0;     ///< chunks to borrow from expert cache below kvg.top down to kvg.floor
    int64_t from_fallback = 0;  ///< remaining chunks that must come from below-keep free VRAM / park release
    bool cache_floor_hit = false;
};

/// Plan how `need_chunks` physical VMM chunks are sourced:
///   1) existing `spare_chunks`,
///   2) `free_chunks` above VRAM keep floor (keeps all experts resident while free VRAM exists),
///   3) `cache_avail_chunks` borrowed from the VMM expert cache,
///   4) residual `from_fallback` (attempted from remaining free VRAM after cache hits its floor).
inline SlotKvBorrowPlan slot_kv_plan_borrow(int64_t need_chunks, int64_t spare_chunks, int64_t free_chunks,
                                            int64_t cache_avail_chunks) {
    SlotKvBorrowPlan plan{};
    if (need_chunks <= 0) return plan;
    int64_t rem = need_chunks;
    if (spare_chunks > 0) {
        plan.from_spare = std::min(rem, spare_chunks);
        rem -= plan.from_spare;
    }
    if (rem > 0 && free_chunks > 0) {
        plan.from_free = std::min(rem, free_chunks);
        rem -= plan.from_free;
    }
    if (rem > 0 && cache_avail_chunks > 0) {
        plan.from_cache = std::min(rem, cache_avail_chunks);
        rem -= plan.from_cache;
        if (rem > 0) plan.cache_floor_hit = true;
    } else if (rem > 0) {
        plan.cache_floor_hit = true;
    }
    plan.from_fallback = rem;
    return plan;
}

}  // namespace strata::core
