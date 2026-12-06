// Project Maya - qwen4moe
//
// gpu/q4a_fast.h - Plain POD argument structs for fast GPU MoE routing/planning/accumulation and zero-copy TP
// mailbox collectives (shared between q4_dev_forward.h and gpu/q4k_*.h; no device code or vendor headers).
#pragma once

#include "q4a_mm.h"

#include <cstdint>

struct q4a_moe_plan {
    const int32_t * sel      = nullptr;  // [T * k0] chosen expert per slot
    const uint8_t * dev_mask = nullptr;  // [ne] 1 if expert resides on this device (nullptr: all)
    int32_t *       tok_in   = nullptr;  // [T * k0] token index s / k0 for each sorted local position
    int32_t *       cexp     = nullptr;  // [T * k0] expert index e for each sorted local position
    int32_t *       slot_pos = nullptr;  // [T * k0] slot s -> sorted local position (or -1 if not local)
    int32_t *       tiles    = nullptr;  // [3 * (T * k0 + ne)] {e, c0, nc}
    int32_t *       meta     = nullptr;  // [2]: meta[0] = n_local, meta[1] = n_tiles
    int32_t         T        = 0;
    int32_t         k0       = 0;
    int32_t         k_il     = 0;
    int32_t         ne       = 0;
    int32_t         tw       = 64;
};

struct q4a_moe_accum {
    const float *   down     = nullptr;  // [n_local][E] local routed expert down outputs
    const int32_t * slot_pos = nullptr;  // [T * k0] slot -> local row (or -1 if on another device)
    const float *   wts      = nullptr;  // [T * k0] routing weights
    const float *   sh       = nullptr;  // optional [T][E] shared expert output
    const float *   sg       = nullptr;  // optional [T] shared expert sigmoid gate
    float *         y        = nullptr;  // [T][E] output partial sum
    int32_t         T        = 0;
    int32_t         E        = 0;
    int32_t         k0       = 0;
    int32_t         k_il     = 0;
};

struct q4a_fitq_moe_dyn {
    q4a_mm          mm;
    const int32_t * tok_in    = nullptr;  // gate_up: [n_local] token indices into x[T][K]; down: nullptr
    const int32_t * d_meta    = nullptr;  // device [2]: {n_local, n_tiles}
    int32_t         x_rows    = 0;        // gate_up: T; down: T * k0 (upper bound, gated by d_meta[0])
    int32_t         max_tiles = 0;        // upper bound on local tiles (gated by d_meta[1])
    int32_t         est_tiles = 0;        // expected local tiles for split-K heuristic
};
