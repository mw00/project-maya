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
    int32_t         k_il      = 0;
    uint32_t        add_to_y  = 0u;  // when non-zero, accumulate (+=) into existing y instead of overwriting
    uint32_t        down_bf16 = 0u;  // when non-zero, a.down holds compact BF16 [n_local][E] instead of FP32
};

struct q4a_fitq_moe_dyn {
    q4a_mm          mm;
    const int32_t * tok_in    = nullptr;  // gate_up: [n_local] token indices into x[T][K]; down: nullptr
    const int32_t * d_meta    = nullptr;  // device [2]: {n_local, n_tiles}
    int32_t         x_rows    = 0;        // gate_up: T; down: T * k0 (upper bound, gated by d_meta[0])
    int32_t         max_tiles = 0;        // upper bound on local tiles (gated by d_meta[1])
    int32_t         est_tiles = 0;        // expected local tiles for split-K heuristic
    bool            bf16_in   = false;    // when true, mm.x holds compact BF16 rows (down_exps after BF16 gate_up)
    bool            bf16_out  = false;    // when true and tile_max > 16, write compact BF16 rows to mm.y
};

// Zero-copy mapped pinned host 2-GPU mailbox (4-slot ring per direction, per-block ready flags + tail ACK)
constexpr uint32_t q4_tp_mb_slots       = 4u;
constexpr uint32_t q4_tp_mb_max_blocks  = 64u;
constexpr uint32_t q4_tp_mb_flag_stride = 32u;  // 128 B cache line per flag

enum q4_tp_recv_mode : uint32_t {
    q4_tp_recv_copy    = 0u,  // copy 1..3 packed buffers into dst[0..2]
    q4_tp_recv_add_f32 = 1u,  // add peer float32 buffer in-place into float * dst[0]
    q4_tp_recv_rows    = 2u,  // scatter rows of n_runs contiguous run_bytes chunks into dst[0]
};

inline uint64_t q4_tp_mb_align16(uint64_t n) {
    return (n + 15u) & ~uint64_t(15u);
}

inline uint32_t q4_tp_mb_blocks(uint64_t total_bytes) {
    if (total_bytes <= 32768u) {
        return 1u;
    }
    const uint64_t b = (total_bytes + 32767u) / 32768u;
    return b > 16u ? 16u : (uint32_t) b;
}

struct q4a_tp_send {
    const uint8_t *  src[3]     = { nullptr, nullptr, nullptr };
    uint64_t         len[3]     = { 0u, 0u, 0u };
    uint64_t         off[3]     = { 0u, 0u, 0u };
    uint8_t *        slots      = nullptr;  // [4 * slot_bytes] mapped pinned host (sender device ptr)
    uint32_t *       data_flags = nullptr;  // [4 * 16 * 32] mapped pinned host
    const uint32_t * ack_flag   = nullptr;  // [1] mapped pinned host (receiver consumed seq)
    uint32_t *       state      = nullptr;  // [4] device-local: {seq, tail_cnt, poison, pad}
    const uint32_t * ctrl       = nullptr;  // [64] mapped pinned host: ctrl[0] = abort
    uint64_t         slot_bytes = 0u;
    uint64_t         timeout_ns = 15000000000ull;
    uint32_t         bf16_0     = 0u;  // 1: pack payload 0 FP32 -> BF16 on the wire (len[0] is FP32 bytes, % 32 == 0)
};

struct q4a_tp_recv {
    uint8_t *        dst[3]     = { nullptr, nullptr, nullptr };
    uint64_t         len[3]     = { 0u, 0u, 0u };
    uint64_t         off[3]     = { 0u, 0u, 0u };
    const uint8_t *  slots      = nullptr;  // [4 * slot_bytes] mapped pinned host (receiver device ptr)
    const uint32_t * data_flags = nullptr;  // [4 * 16 * 32] mapped pinned host
    uint32_t *       ack_flag   = nullptr;  // [1] mapped pinned host (written by last block)
    uint32_t *       state      = nullptr;  // [4] device-local: {seq, tail_cnt, poison, pad}
    const uint32_t * ctrl       = nullptr;  // [64] mapped pinned host
    uint64_t         slot_bytes = 0u;
    uint64_t         timeout_ns = 15000000000ull;
    uint32_t         mode       = q4_tp_recv_copy;
    uint32_t         bf16_0     = 0u;  // 1: unpack payload 0 BF16 -> FP32 from the wire
    uint32_t         n_runs     = 1u;   // q4_tp_recv_rows: runs per token row (1 for attn/lm_head, 2 for GDN)
    uint64_t         run_bytes  = 0u;   // bytes per run (uncompressed FP32 bytes)
    uint64_t         run_stride = 0u;   // byte offset between consecutive runs within an output row
    uint64_t         out_pitch  = 0u;   // byte stride between output token rows
};

// High-level descriptors passed from q4_dev_forward.cpp to q4_dev_fb (channel = 0 for 0->1, 1 for 1->0)
struct q4a_tp_xfer {
    const void * src[3]     = { nullptr, nullptr, nullptr };
    void *       dst[3]     = { nullptr, nullptr, nullptr };
    uint64_t     len[3]     = { 0u, 0u, 0u };
    uint32_t     mode       = q4_tp_recv_copy;
    uint32_t     bf16_0     = 0u;
    uint32_t     n_runs     = 1u;
    uint64_t     run_bytes  = 0u;
    uint64_t     run_stride = 0u;
    uint64_t     out_pitch  = 0u;
};

// Pipelined 2-block (TX + RX) full-duplex symmetric BF16 exchange kernel arguments (one per GPU).
struct q4a_tp_xchg {
    const uint8_t *  src        = nullptr;  // local source [len] FP32 (read-only; must not alias dst in add mode)
    uint8_t *        dst        = nullptr;  // remote receive target (add output or remote rows start)
    uint8_t *        local_dst  = nullptr;  // optional local rows scatter target (rows mode only; nullptr for add)
    uint64_t         len        = 0u;       // uncompressed FP32 bytes (% 32 == 0)
    uint8_t *        slots_out  = nullptr;
    uint32_t *       flags_out  = nullptr;
    const uint32_t * ack_out    = nullptr;
    const uint8_t *  slots_in   = nullptr;
    const uint32_t * flags_in   = nullptr;
    uint32_t *       ack_in     = nullptr;
    uint32_t *       state_s    = nullptr;  // sender state [4] (owned by block 0)
    uint32_t *       state_r    = nullptr;  // receiver state [4] (owned by block 1)
    const uint32_t * ctrl       = nullptr;
    uint64_t         slot_bytes = 0u;
    uint64_t         timeout_ns = 15000000000ull;
    uint32_t         mode       = q4_tp_recv_add_f32;
    uint32_t         n_tx       = 1u;       // TX blocks (0..n_tx-1) and RX blocks (n_tx..2*n_tx-1)
    uint32_t         n_waves    = 1u;       // pipelined waves per block (n_tx * n_waves <= q4_tp_mb_max_blocks)
    uint32_t         n_runs     = 1u;
    uint64_t         run_bytes  = 0u;
    uint64_t         run_stride = 0u;
    uint64_t         out_pitch  = 0u;
};

// High-level 2-GPU symmetric full-duplex exchange request (dev 0 <-> dev 1 simultaneously).
struct q4a_tp_xchg_req {
    const void * src[2]       = { nullptr, nullptr };
    void *       dst[2]       = { nullptr, nullptr };
    void *       local_dst[2] = { nullptr, nullptr };
    uint64_t     len          = 0u;
    uint32_t     mode         = q4_tp_recv_add_f32;
    uint32_t     n_runs       = 1u;
    uint64_t     run_bytes    = 0u;
    uint64_t     run_stride   = 0u;
    uint64_t     out_pitch    = 0u;
};

// Fused HC up-projection + sigmoid-gated stream mix (replaces hc_up GEMM/GEMV + hc_mix kernel).
struct q4a_hc_up_mix {
    q4_wdesc      up;
    const float * lo      = nullptr;  // [T][n_lo] FP32
    const void *  xn      = nullptr;  // [T][hc * E] FP32 (xn_bf16 == 0) or uint16_t BF16 (xn_bf16 == 1)
    float *       y       = nullptr;  // [T][E] FP32
    int32_t       T       = 0;
    int32_t       E       = 0;
    int32_t       hc      = 4;
    int32_t       n_lo    = 0;
    float         alpha   = 0.25f;
    uint32_t      xn_bf16 = 0u;
};

// GPU greedy argmax + non-finite check output per logits row (bit-exact with host check_row + greedy argmax).
struct q4a_argmax {
    float    v   = 0.0f;
    int32_t  id  = -1;
    uint32_t bad = 0u;  // non-zero if any logit in the row was NaN or +/-Inf
    uint32_t pad = 0u;
};
