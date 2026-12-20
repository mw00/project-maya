// include/strata/kernels/qsa_decode_attn.hpp - plan v0.3 P3/P7: split-K decode attention over the selected cells.
//
// The first attention kernel runs one block per query head (24 blocks on a 48-SM part), reads each key row with one
// thread (uncoalesced) and walks every selected cell serially for the values; at a 4K context (2,051 selected
// cells) that costs ~0.3-0.5 ms per QSA layer.  This one reads the KV POOLS directly through the page table and the
// selection ids (no gather copy), in chunks of CHUNK cells per block, and serves all `n_head / n_head_kv` query
// heads that share a KV head from one read of the chunk:
//
//     grid (ceil(cap / CHUNK), n_head_kv):  s = q.k * scale for 12 heads x CHUNK cells, chunk max m and sum l,
//                                           acc = p . V  ->  partials
//     grid (n_head):                        merge the chunks with the usual log-sum-exp rescale
//
// FP16 pools or INT8 pools (codes + fp16 scale per 64 values, `kv_q8.hpp`).  The grid is sized by the capacity;
// the real count comes from `step[kStepWidth]` as for every other capturable QSA kernel.
#pragma once

#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< q4_0 block_q4_0 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    /// `--kv fp8` (kv_fp8.hpp): k_q / v_q hold E4M3 bytes instead of int8 codes (same layout and scales).  Takes the process-wide
    /// switch at construction, so every site that builds pools gets it; false (the default) leaves every kernel as it was.
#if defined(STRATA_KV_FP8)
    bool fp8 = kv_fp8_enabled();
#endif
};
/// True when the pools hold E4M3 bytes (--kv fp8); constant false in a build without STRATA_KV_FP8.
STRATA_KVF8_HD bool qsa_pools_fp8(const QsaAttnPools& p) {
#if defined(STRATA_KV_FP8)
    return p.fp8;
#else
    (void) p;
    return false;
#endif
}

/// Batch windows: every query's own K/V pools - query z reads p[z] (z < n).  n = 0: the call's one `pools`.
inline constexpr int kAttnRowsMax = kWindowMaxT < 16 ? kWindowMaxT : 16;
struct QsaAttnPoolsRows {
    QsaAttnPools p[kAttnRowsMax];
    int n = 0;
};
static_assert(sizeof(QsaAttnPoolsRows) <= 2048, "sm_86 4KB kernel param limit");

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

/// Plan v0.3 P5: `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

/// Host-side descriptor capacity; individual device kernels use compact or smaller by-value descriptors.
constexpr int kQsaAttnMaxSlots = 64;

/// One KV pool set per query of a qsa_decode_attn_slots call (host-side descriptor).
struct QsaAttnSlotPools {
    QsaAttnPools p[kQsaAttnMaxSlots];
};

/// qsa_decode_attn_batch for `n_q` queries that each attend over their OWN pools (`pools.p[i]`, one KV cache per batch
/// slot): the same per-query arithmetic. STRATA_QSA_ATTN_BATCH64=1 enables up to 64 homogeneous slots;
/// otherwise calls split into groups of at most 8. Unsupported combinations return false for caller fallback.
bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);
/// For src/kernels/qsa_merge_daily_parity.cpp only: qsa_decode_attn_batch's two passes apart, whatever the environment
/// says.  `chunks_only` runs the chunk pass into `scratch` with `daily_chunk` 0: attn_chunk_kernel (upstream's default),
/// 1: the Daily's (attn_chunk_kernel_pre75, what STRATA_ATTN_DAILY=1 picks on CUDA).  `merge_only` merges those
/// partials with `v2` 0: attn_merge_kernel, 1: attn_merge_v2_kernel (STRATA_ATTN_MERGE_V2, on with STRATA_ATTN_DAILY).
/// Width must not exceed an unaligned cap (the chunk pass keeps its upstream contract); for aligned caps the grid
/// bounds widths above cap.  One input can go through every pair and the outputs be compared bit for bit.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream);
void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream);
/// qsa_decode_attn_batch for up to kAttnRowsMax queries of DIFFERENT sequences (batch slots), query z attending
/// over rows.p[z] - one launch instead of one per query, the same per-query arithmetic (bit-identical outputs).
void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

/// RX 6700 XT (gfx1031) single-pass LDS-grouped GQA prompt attention (`n_q >= 16`, fp16 or non-fp8 int8 KV).
/// Returns false on other devices/modes so the caller keeps the standard decode fallback.
bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);

/// PR 3.1 (STRATA_QSA_VERIFY_SHARE): QSA Anchor Block-Index Sharing across M = 2..9 verify rows.
/// Reads each selected KV page ONCE across all `n_q` verify rows over `shared_ids[0 .. *d_shared_n - 1]`,
/// applying exact per-row causal masking `cell <= steps[m][kStepPos]`. 100% CUDA-Graph capturable.
bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream);

/// R9700 (gfx1201) 0-ULP fused batch attention + sigmoid gate (from q_full) + Q8_1 quantization directly into x_q8_1.
/// Bit-identical to qsa_decode_attn_batch + native_qsa_gate_apply + native_quantize_q8_1, eliminating 2 launches & 14 MB traffic.
void qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                    const float* q_full, void* x_q8_1, int64_t n_q, void* stream);

}  // namespace strata::kernels
