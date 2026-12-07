// Project Maya - qwen4moe
//
// gpu/q4a_head.h - the argument struct of the output head's hand-off and the MTP block's kernels
// (docs/qwen4moe/GPU_DESIGN.md 4.11, 6.4; row G11 of section 8): the token embedding (embed), the MTP block's input
// (mtp_in) and the on-device draft pick (draft_pick). One plain struct of pointers, integers and floats (at most
// 4 KB), passed by value as a kernel argument - a SYCL kernel capture and a CUDA kernel parameter - and built from
// the step's record (q4a_common.h) plus the fields each kernel reads.
//
// The head itself has no kernel of its own: the trunk's hc-wide residual (h_nextn) goes through hc_mix with the head
// weights and no inject (G6, 4.11), whose mixed rows are `result_norm`, and those rows go through the output
// projection (G3, mm) for the step's output rows only. What this package owns of that path is the hand-off: the rows
// the head mixer reads and the shape of the logits the projection writes.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp (the head at :577-587, the MTP
// graph at :590-679) and common/speculative.cpp (the drafter's top-k 10, its top candidate and the p_min stop at
// :1999-2001, :2337-2345, :2358). The code here is written for this engine.

#pragma once

#include "q4a_common.h"  // q4a_seq, q4a_tok, q4a_embd: the record's live sizes and the token / row areas
#include "q4a_mm.h"      // q4_wdesc: the weights as the kernels see them

#include <cstdint>

// The top-k the MTP drafter samples over (design 4.11, 6.4: llama.cpp's draft-mtp is top-k 10). The draft pick's
// lists live in registers and in group-local memory sized from this constant, so it is a compile-time bound.
#define Q4A_DRAFT_K 10

// One entry of the draft pick's top-k list: the logit and its id (-1: the slot is empty). Ordered by (logit
// descending, id ascending), with a NaN after every number; the list in group-local memory has that order.
struct q4a_top {
    float   v;
    int32_t id;
};

struct q4a_head {
    // every kernel: the step's record. T, n0, slot and the flags are read on the device; the grids are sized from
    // T_cap, and a work-group past the live T returns at once (a captured graph replays the record's bytes, 6.3).
    q4a_seq seq;

    // ---- embed (4.13): the token rows of the embedding table and the hc identical copies that start the residual
    q4_wdesc embd;               // the table: n_in = n_embd values per row, n_out rows; data == nullptr: the
                                 // record carries the rows (a table kept on the host, 3.3) or there are none
    int32_t  hc     = 0;         // streams (hc_mult; hc_dim = hc * n_embd)
    int32_t  n_embd = 0;         // E
    uint32_t seg    = 0;         // decoder segment length: 0 takes q4_seg_len(n_embd)
    float *  res    = nullptr;   // [T][hc][n_embd]: the residual after the embedding (may be null)
    float *  rows   = nullptr;   // [T][n_embd]: the embedding rows themselves (the MTP block's e; may be null)

    // ---- mtp_in (4.11): hn = norm(h rows per stream) * hnorm[s], en = norm(e) * enorm, and
    // cat [T*hc][2*n_embd] = [en_t ; hn_(t,s)] for eh_proj (G3's mm) over the T*hc rows
    const float * h     = nullptr;  // [T][hc][n_embd]: the hc-wide hidden state token t pairs with
    const float * e     = nullptr;  // [T][n_embd]: the token embedding rows (embed's `rows`)
    const float * hnorm = nullptr;  // [hc][n_embd]: the per-stream gate (nextn.hnorm)
    const float * enorm = nullptr;  // [n_embd]: the embedding gate (nextn.enorm)
    float         eps   = 0.0f;     // f_norm_rms_eps, as the reference's rms_norm_row takes it
    float *       hn    = nullptr;  // [T][hc][n_embd]: the gated hidden norms (may be null; the dumps' mtp_hnorm)
    float *       cat   = nullptr;  // [T][hc][2*n_embd]: eh_proj's input

    // ---- draft_pick (4.11): the top-k of one logits row, its top id and probability, and the loop's stop flag
    const float * logits  = nullptr;  // [n_vocab]: one row of the MTP block's logits
    int32_t       n_vocab = 0;
    int32_t       k       = Q4A_DRAFT_K;  // the top-k the drafter samples over, 1 .. Q4A_DRAFT_K
    float         p_min   = 0.0f;         // a top probability below it stops the draft loop
    int32_t       i       = 0;            // the iteration of the loop: where tokens[i] and p_top[i] go
    int32_t       n_max   = 0;            // iterations the loop runs at most
    int32_t *     stop    = nullptr;      // [1] 0 while the loop may go on; the stopping iteration sets it to its
                                          //     index + 1, so the loop's one copy back gives the count as well
                                          //     (count = stop - 1, or n_max when nothing stopped)
    int32_t *     tokens  = nullptr;      // [n_max]: the top id of each iteration
    float *       p_top   = nullptr;      // [n_max]: its probability among the top k
    q4a_top *     scratch = nullptr;      // optional [n_blocks * Q4A_DRAFT_K] scratch for 2-stage parallel pick
    q4a_top *     part    = nullptr;      // optional [n_part * Q4A_DRAFT_K] scratch for 2-stage parallel draft_pick
    int32_t       n_part  = 0;            // number of Stage-1 blocks (> 1 enables 2-stage parallel pick)
    int32_t       id_off  = 0;            // added to output token ids (sharded lm_head vocab slice offset)
    q4a_top *     top_out = nullptr;      // optional [k] (draft_pick) or [n_max] (greedy_pick) output with scores
};
