// Project Maya - nemochonk
//
// Prefill staging ring-state tracking, explicit bank/pair bounds checks, and
// long-context sparse-prefill WDDM flush cadence helpers (issue #2277).
#pragma once

#include <cstddef>
#include <cstdint>

namespace nc {

static constexpr int kPrefillStageMaxBanks = 8;
static constexpr int kPrefillStageBatch    = 8;

struct PrefillStageRingState {
    bool bank_in_flight[kPrefillStageMaxBanks] = {};

    bool needs_wait(int bank) const {
        return bank >= 0 && bank < kPrefillStageMaxBanks && bank_in_flight[bank];
    }

    void mark_enqueued(int bank) {
        if (bank >= 0 && bank < kPrefillStageMaxBanks) {
            bank_in_flight[bank] = true;
        }
    }

    void reset_all() {
        for (int b = 0; b < kPrefillStageMaxBanks; ++b) {
            bank_in_flight[b] = false;
        }
    }
};

// Validates that one staged MoE expert batch fits inside the pre-allocated
// host/device ring bank buffers and pair index table.
inline bool stage_batch_bounds_ok(int bank, int n_banks, int bc, int max_batch,
                                  uint64_t up_stride, uint64_t dn_stride,
                                  uint64_t bank_up_bytes, uint64_t bank_dn_bytes,
                                  size_t meta_ints, size_t bank_meta_ints,
                                  int64_t g_tot, int64_t s_tot, size_t max_pairs) {
    if (n_banks <= 0 || n_banks > kPrefillStageMaxBanks) { return false; }
    if (bank < 0 || bank >= n_banks) { return false; }
    if (bc <= 0 || max_batch <= 0 || bc > max_batch) { return false; }
    if (up_stride == 0 || dn_stride == 0) { return false; }
    if ((uint64_t) bc > bank_up_bytes / up_stride) { return false; }
    if ((uint64_t) bc > bank_dn_bytes / dn_stride) { return false; }
    if (meta_ints == 0 || meta_ints > bank_meta_ints) { return false; }
    if (g_tot < 0 || s_tot < 0) { return false; }
    if ((uint64_t) g_tot + (uint64_t) s_tot > (uint64_t) max_pairs) { return false; }
    return true;
}

// Periodic compute-stream flush cadence for long-context sparse prefill chunks.
// Splitting large back-to-back sparse-attention loops keeps WDDM command packets
// short so cross-stream MoE staging waits cannot stall behind >1K queued kernels.
inline bool should_flush_sparse_prefill_batch(int batch_idx, int n_vis_mx, int T) {
    if (T < 256 || n_vis_mx < 16384 || batch_idx <= 0) { return false; }
    return (batch_idx & 3) == 0;
}

}  // namespace nc
