// Regression tests for NemoChonk prefill staging ring-state tracking, bank/pair
// bounds validation, and sparse-prefill WDDM flush cadence (issue #2277).
#include "nc_prefill_stage_guard.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond, msg)                                                                            \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                    \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

int main() {
    // 1. Ring state tracks per-bank in-flight status across wraps and across layers.
    nc::PrefillStageRingState ring{};
    for (int b = 0; b < nc::kPrefillStageMaxBanks; ++b) {
        CHECK(!ring.needs_wait(b), "fresh bank should not require wait");
    }
    // Layer 0 uses banks 0 and 1 (no intra-layer wrap for n_banks=2, n_stage_u=16).
    ring.mark_enqueued(0);
    ring.mark_enqueued(1);
    CHECK(ring.needs_wait(0), "bank 0 must require wait when reused by next layer or wrap");
    CHECK(ring.needs_wait(1), "bank 1 must require wait when reused by next layer or wrap");
    CHECK(!ring.needs_wait(2), "unused bank 2 must remain clear");
    CHECK(!ring.needs_wait(-1), "out-of-range negative bank must return false");
    CHECK(!ring.needs_wait(nc::kPrefillStageMaxBanks), "out-of-range bank must return false");

    // Full stream sync clears all bank in-flight flags.
    ring.reset_all();
    for (int b = 0; b < nc::kPrefillStageMaxBanks; ++b) {
        CHECK(!ring.needs_wait(b), "reset_all must clear every bank");
    }

    // 2. Explicit staging bank and pair bounds checks for Nano 95B MXFP4 geometry
    // (L=1024, Fx=2688, k=6, T=4096 -> max_pairs=24576, up_stride=dn_stride=1462272).
    const uint64_t up_stride = (1024ull / 32ull) * 17ull * 2688ull;
    const uint64_t dn_stride = (2688ull / 32ull) * 17ull * 1024ull;
    const uint64_t bank_up_b = (uint64_t) nc::kPrefillStageBatch * up_stride;
    const uint64_t bank_dn_b = (uint64_t) nc::kPrefillStageBatch * dn_stride;
    const size_t meta_ints = (size_t) (2 * nc::kPrefillStageBatch + 2);
    const size_t max_pairs = 4096u * 6u;

    CHECK(nc::stage_batch_bounds_ok(0, 2, 8, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                    meta_ints, 32u, 4096, 20480, max_pairs),
          "exact full-batch T=4096 staging parameters must pass");
    CHECK(nc::stage_batch_bounds_ok(1, 2, 5, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                    meta_ints, 32u, 0, 24576, max_pairs),
          "partial tail batch with all pairs staged must pass");
    CHECK(!nc::stage_batch_bounds_ok(2, 2, 8, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                     meta_ints, 32u, 0, 1024, max_pairs),
          "bank >= n_banks must be rejected");
    CHECK(!nc::stage_batch_bounds_ok(0, 2, 9, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                     meta_ints, 32u, 0, 1024, max_pairs),
          "bc > max_batch must be rejected");
    CHECK(!nc::stage_batch_bounds_ok(0, 2, 8, 8, up_stride, dn_stride + 17ull, bank_up_b, bank_dn_b,
                                     meta_ints, 32u, 0, 1024, max_pairs),
          "oversized dn_stride must be rejected before H2D copy");
    CHECK(!nc::stage_batch_bounds_ok(0, 2, 8, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                     33u, 32u, 0, 1024, max_pairs),
          "oversized meta_ints must be rejected");
    CHECK(!nc::stage_batch_bounds_ok(0, 2, 8, 8, up_stride, dn_stride, bank_up_b, bank_dn_b,
                                     meta_ints, 32u, 4096, 20481, max_pairs),
          "g_tot + s_tot exceeding max_pairs must be rejected");

    // 3. Sparse-prefill WDDM flush cadence.
    CHECK(!nc::should_flush_sparse_prefill_batch(4, 8192, 4096), "short context does not need flush");
    CHECK(!nc::should_flush_sparse_prefill_batch(4, 98304, 128), "small chunk does not need flush");
    CHECK(!nc::should_flush_sparse_prefill_batch(3, 98304, 4096), "non-multiple of 4 does not flush");
    CHECK(nc::should_flush_sparse_prefill_batch(4, 98304, 4096), "every 4th batch on long T=4096 chunk flushes");
    CHECK(nc::should_flush_sparse_prefill_batch(8, 249603, 1024), "every 4th batch on long T=1024 chunk flushes");

    std::printf("nc_test_prefill_stage: PASS\n");
    return 0;
}
