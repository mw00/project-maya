// Project Maya - Maya-Core
//
// gpu/q4a_attn.h - the argument structs of the QSA (sparse attention) indexer and the attention kernels
// (docs/maya-core/GPU_DESIGN.md 4.8; the pieces q4a_seq, q4a_state, q4a_kv of 4.14):
//   q4a_attn_prep  q4k_attn_prep (4.8.2, 4.8.4): q, k and the indexer queries normed and rotated, the gate copied,
//                  K and V written into the pages in the KV type;
//   q4a_qsa_pool   q4k_qsa_pool and q4k_qsa_tail (4.8.3): the pools the step completes, the unfinished block;
//   q4a_qsa_sel    q4k_qsa_score and q4k_qsa_topk (4.8.5, 4.8.6): one sub-batch of at most q4a_attn_ta tokens;
//   q4a_attn       q4k_attn and q4k_attn_merge (4.8.7): one sub-batch, partial slots, merge, the output gate.
// Plain structs (pointers, integers, floats), passed by value as kernel arguments. No device code here.
//
// Architecture: llama.cpp PR 33626 (MIT): build_layer_attn, build_qsa_sel, build_attn_qsa (qwen4exp.cpp) and the
// indexer cache of llama-memory-hybrid-idx.cpp.

#pragma once

#include "q4a_common.h"

#include <cstdint>

constexpr int q4a_attn_ta     = 32;  // tokens per sub-batch of the score, top-k and attention launches (4.8.5)
constexpr int q4a_attn_chunk  = 64;  // kept entries per chunk (4.8.7)
constexpr int q4a_attn_slots  = 64;  // partial slots per (token, head) at most (4.8.7)
constexpr int q4a_topk_bins   = 2048;  // radix histogram of q4k_qsa_topk (11 bits)

// llama.cpp's padded pool count (hidx.cpp:364-367; q4_ref.cpp kpool_pad): max(64, round_up(n + 1, 64))
Q4A_HD int32_t q4a_kpool_pad(int32_t n_pools) {
    const int32_t p = ((n_pools + 1 + 63) / 64) * 64;
    return p > 64 ? p : 64;
}

// the pools token rank sees: the complete pools that end at or before it (hidx.cpp:937-954)
Q4A_HD int32_t q4a_pools_visible(int32_t n_pools, int32_t rank, int32_t kp) {
    const int32_t v = (rank + 1) / kp;
    return v < n_pools ? v : n_pools;
}

// pools picked per token: min(kpool_pad(n_pools), top_k / kp) (qwen4exp.cpp:832, :885-887)
Q4A_HD int32_t q4a_qsa_n_top(int32_t n_pools, int32_t top_k, int32_t kp) {
    const int32_t a = q4a_kpool_pad(n_pools), b = top_k / kp;
    return a < b ? a : b;
}

// partial slots of a token with n_kept entries: min(ceil(n_kept / 64), 64)
Q4A_HD int32_t q4a_attn_ns(int32_t n_kept) {
    const int32_t c = (n_kept + q4a_attn_chunk - 1) / q4a_attn_chunk;
    return c < q4a_attn_slots ? c : q4a_attn_slots;
}

// q4k_attn_prep<256>: one 16-group per row of a token: nh q heads, nkv k heads, nkv v heads, then ih indexer-query
// heads (QSA layers; ih = 0 elsewhere); grid (ceil((nh + 2*nkv + ih)/16), T_cap). q head h: RMSNorm (eps) of
// qg[t][h*2*hd .. +hd) times q_norm, RoPE at the token's row -> q[t][h]; gate[t][h] = qg[t][h*2*hd + hd .. +hd).
// k head h: RMSNorm of k[t][h*hd ..] times k_norm, RoPE -> the K row of cell n0 + t in the KV type. v head h:
// v[t][h*hd ..] -> the V row in the KV type. Indexer head h: RMSNorm of iq[t][h*idim ..] times iq_norm, RoPE ->
// iq_out[t][h]. Rows of tokens t >= T (the record's live T) are not touched.
struct q4a_attn_prep {
    // Optional contiguous staging planes for this append only, copied into host pages before QSA.
    uint8_t * dma_k = nullptr;
    uint8_t * dma_v = nullptr;
    q4a_seq       seq;
    q4a_kv        kv;
    const float * qg   = nullptr;  int32_t ldqg = 0;  // [T][ldqg]: wq output, per head [q_h | gate_h]
    const float * k    = nullptr;  int32_t ldk  = 0;  // [T][ldk]:  wk output, nkv*hd
    const float * v    = nullptr;  int32_t ldv  = 0;  // [T][ldv]:  wv output, nkv*hd
    const float * q_norm = nullptr;                   // [hd]
    const float * k_norm = nullptr;                   // [hd]
    float *       q    = nullptr;                     // [T][nh][hd]
    float *       gate = nullptr;                     // [T][nh][hd]
    int32_t       nh = 0, n_rot = 0;
    float         eps = 0.0f;
    const float * iq      = nullptr;  int32_t ldiq = 0;  // [T][ldiq]: idx_q output, ih*idim (QSA layers)
    const float * iq_norm = nullptr;                     // [idim]
    float *       iq_out  = nullptr;                     // [T][ih][idim]
    int32_t       ih = 0, idim = 0;
};

// q4k_qsa_pool<64>: one 16-group per pool the step completes (pool0 .. n_pools - 1 of the record), grid
// (ceil(pools_cap/4)). Members in order: cells before n0 from the state's unfinished block (raw keys in the KV
// type), the others from kraw rounded through the KV type; acc = first, acc = acc + next, acc = acc*(1/kp), RMSNorm
// (eps), * k_norm, RoPE at the pool's row (q4a_rope_pool_rows) -> the pooled key in the KV type (q4a_pool_key).
// q4k_qsa_tail<64>, grid (1), launched after it: every cell of the step goes to the whole-cell rows (ka, when its base
// is not null) rounded to the KV type, and the cells from max(n_pools*kp, n0) to n0 + T - 1 to the unfinished block at
// index c % kp.
struct q4a_qsa_pool {
    q4a_seq       seq;
    q4a_kv        kv;
    q4a_state     st;                                  // the layer's unfinished block: [kp] rows of idim, kv_type
    q4a_state     ka{};                                // the whole-cell rows of this layer: [n_ctx] rows, kv_type
                                                       // (base null: the backend keeps none: a state record then has no
                                                       // raw keys to re-pool a cut from)
    const float * kraw   = nullptr;  int32_t ldk = 0;  // [T][ldk]: idx_k output (raw keys, FP32)
    const float * k_norm = nullptr;                    // [idim]
    int32_t       kp = 0, idim = 0, n_rot = 0;
    float         eps = 0.0f;
};

// q4k_qsa_score<256>, grid (ceil(kpool_pad(max_pools)/64), Ta): token t = t0 + y, 64 pools per work-group (4 per
// 16-group): pool p < nv(t): s = sum over heads h of max(dot(iq_h, key_p), 0)*wgt (mul then add), score s + 0;
// nv(t) <= p < kpool_pad(n_pools): -inf. q4k_qsa_topk<512>, grid (Ta): the min(nv, n_top) best visible pools by
// (score descending, pool ascending), written ascending to pools[t][..], their count to n_sel[t].
struct q4a_qsa_sel {
    q4a_seq       seq;
    q4a_kv        kv;
    const float * iq = nullptr;          // [T][ih][idim] indexer queries (q4k_attn_prep)
    int32_t       ih = 0, idim = 0, kp = 0, top_k = 0;
    float         wgt = 0.0f;            // 1/sqrt(idim), as the reference rounds it
    int32_t       t0 = 0;                // the sub-batch: tokens t0 .. t0 + Ta - 1 (those < T)
    float *       score = nullptr;       // [Ta][ld_score], ld_score >= kpool_pad(n_pools)
    int32_t       ld_score = 0;
    int32_t *     pools = nullptr;       // [T][ld_pools], ld_pools >= n_top
    int32_t       ld_pools = 0;
    int32_t *     n_sel = nullptr;       // [T]
};

// q4k_attn<256>, grid (ns_max, nkv, Ta): work-group (s, g, y) folds the chunks s, s + NS, ... of token t0 + y for
// the nh/nkv query heads of kv head g into a partial (m, l, o[hd]) per head at part[((y*nh + h)*64 + s)*(hd + 2)]
// (o, then m, then l); NS = q4a_attn_ns(n_kept). Kept entries of a QSA layer (kp > 0): the cells of the selected
// pools ascending, then the tail (rank + 1) % kp cells up to rank; of a dense layer (kp == 0): cells 0 .. rank,
// each kept when the causal position rule lets it through (q4_ref.cpp:1468-1481). q4k_attn_merge<256>, grid
// (nh, Ta): the slots ascending, att = o/l, out = att*sigmoid(gate) (and pregate = att when set).
struct q4a_attn {
    const int *     pf_fallback = nullptr;  // device flag for bounded packed prefill scratch
    q4a_seq         seq;
    q4a_kv          kv;
    const float *   q    = nullptr;      // [T][nh][hd] (q4k_attn_prep)
    const float *   gate = nullptr;      // [T][nh][hd]
    int32_t         nh = 0;
    float           scale = 0.0f;        // kq_scale = 1/sqrt(hd)
    int32_t         kp = 0;              // QSA pool size; 0: a dense layer
    const int32_t * pools = nullptr;     // QSA: [T][ld_pools] selected pools ascending (q4k_qsa_topk)
    int32_t         ld_pools = 0;
    const int32_t * n_sel = nullptr;     // QSA: [T]
    int32_t         t0 = 0;              // the sub-batch's first token
    int32_t         ns_max = 0;          // canonical grid x (<= 64)
    int32_t         fast_slots = 0;      // fast decode attention slots_max (0 -> q4a_attn_slots; graph-safe per device)
    float *         part = nullptr;      // [Ta][nh][max(64, fast_slots)][hd + 2]
    float *         out  = nullptr;      // [T][nh][hd]: att*sigmoid(gate)
    float *         pregate = nullptr;   // [T][nh][hd]: att, when set
};

// The argument of the q4_dev_ops QSA family (q4_dev.h declares q4a_qsa): qsa_pool reads pool and pools_cap (the
// most pools one step completes, q4_step_layout::pools_cap); qsa_score reads sel and max_pools (>= the record's
// n_pools) and runs the score and the top-k of every sub-batch, so qsa_topk has nothing of its own. Host only.
struct q4a_qsa {
    q4a_qsa_pool pool;
    q4a_qsa_sel  sel;
    int32_t      pools_cap = 0, max_pools = 0;
};
