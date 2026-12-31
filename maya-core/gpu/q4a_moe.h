// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4a_moe.h - the argument structs of the MoE kernels (docs/maya-core/GPU_DESIGN.md 4.7, row G7 of section 8):
//   q4a_router  the router of one FFN layer: logits in, the chosen experts, their normalised weights and the
//               shared expert's sigmoid gate out (the struct of 4.7, with one field added at the end);
//   q4a_moe     the routed experts: their gate/up and down products over the selected slots, the combine of the
//               slots in slot order, and the prefill dispatch (counts, tiles, slot lists).
// Plain structs (pointers, integers, floats), passed by value as kernel arguments (SYCL captures, CUDA / HIP kernel
// parameters). This header has no device code and includes no vendor header.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/llama-graph.cpp build_moe_ffn (softmax gating,
// group-limited routing, ggml_argsort_top_k, the renormalisation with its clamp) and src/models/qwen4exp.cpp
// build_layer_ffn / build_ffn (the shared expert and its sigmoid gate). The CPU reference (q4_ref.cpp:ffn_layer)
// writes the same arithmetic operation by operation; the code here is written for this engine.
//
// Layouts (all strides in floats):
//   logits      [T][ld]            the router logits, one row of n_expert per token
//   sg_logit    [T]                the shared expert's gate logit per token
//   sel         [T][k0]            the chosen experts, slot order
//   wts         [T][k0]            their weights after renormalisation and the clamp
//   sg          [T]                sigmoid(sg_logit)
//   cur         [T][ldx]           the FFN input (n_embd values per token)
//   act         [T * k0][lda]      the routed experts' swiglu output, one row of n_ff per slot
//   lane        [T * k0][ldlane]   the CPU lane's down rows, one row of n_embd per slot (in: read for a slot whose
//                                  expert is not resident; out: written by the prefill down pass)
//   sh          [T][ldh]           the shared expert's output, already multiplied by its sigmoid gate (n_embd)
//   out         [T][ldo]           moe + sh
// A slot of token t, expert index j is slot t * k0 + j; the routed kernels compute the first k_il = min(k0,
// n_expert_used[layer]) slots only (the reference computes k0 products but sums k_il of them, q4_ref.cpp:1642).
//
// Prefill (T > 8, docs 4.7): q4k_moe_count fills counts[n_expert] with integer atomics, q4k_moe_scan turns them into
// the experts' exclusive prefix sums and cuts each expert's slots into tiles of at most 64 (at most
// ceil(T * k_il / 64) + n_expert of them), q4k_moe_fill writes the slot lists into bucket[] with integer atomics, and
// then q4k_moe_up_slots / q4k_moe_down_slots run one work-group per slot of the bucket (the same lists, which the
// tiles describe for a grouped GEMM launch, 4.3), and q4k_moe_combine adds the slots up. The router fills counts[]
// itself when the field is set (used both by the small prefill dispatcher and by the callers that route on the
// device); q4k_moe_count does the same for a selection made elsewhere, so a caller runs one of the two, never both.
// counts[] must be zero before either; q4a_moe::zero_counts makes the count launcher zero it. q4k_moe_fill consumes
// counts[] (an expert's entry becomes its bucket cursor), so the sequence is count, scan, fill.

#pragma once

#include <cstddef>
#include <cstdint>

#include "q4a_mm.h"  // q4_wdesc

// The router of one layer (4.7). The shared expert's gate logit is one float per token (ffn_gate_inp_shexp has one
// row); sg is sigmoid(sg_logit) in the canonical arithmetic (q4x_sigmoid).
struct q4a_router {
    const float * logits   = nullptr;  // [T][ld] from mm(ffn_gate_inp)
    int32_t       ld       = 0;        // >= ne
    const float * sg_logit = nullptr;  // [T]
    int32_t       T = 0, ne = 0, k0 = 0, n_groups = 0, n_group_used = 0;
    int32_t *     sel = nullptr;  // [T][k0]: the chosen experts, slot order
    float *       wts = nullptr;  // [T][k0]: their normalised weights
    float *       sg  = nullptr;  // [T]: sigmoid(sg_logit)
    int32_t *     counts = nullptr;  // [ne] (prefill dispatch), or nullptr: this launch adds 1 per chosen slot
    // The slots the prefill dispatch uses (4.7): 0 means k0. The router counts k_il slots when counts is set, as
    // q4k_moe_count does, so the two agree.
    int32_t k_il = 0;
    // Optional fused shared-input FITQ rot_a8 hint for the immediately following moe_up (parallel CTA execution).
    const float *              rot_x    = nullptr;
    int32_t                    rot_ldx  = 0;
    const q4_fitq_slice_desc * rot_fitq = nullptr;
    int32_t                    rot_k    = 0;
};

// The routed experts, the combine and the prefill dispatch. gate_up is the merged [gate | up] expert tensor (rows
// < n_ff are the gate rows of the expert, then its up rows, q4_ref.cpp:1589); when it is empty, gate and up are the
// separate tensors. The gate/up kernels run on the gate/up type and the down kernels on the down type, which quantised
// files often make different (Q4_K_M: Q4_K gate/up with Q6_K down; UD-IQ1_S: IQ1_S with IQ2_XXS); separate gate and up
// must share one type (the launchers refuse otherwise).
struct q4a_moe {
    q4_wdesc gate_up;  // [n_embd][2 * n_ff] per expert (empty: separate gate / up)
    q4_wdesc gate;     // [n_embd][n_ff] per expert
    q4_wdesc up;       // [n_embd][n_ff] per expert
    q4_wdesc down;     // [n_ff][n_embd] per expert

    const float * cur = nullptr;  // [T][ldx] the FFN input
    int32_t       ldx = 0;        // >= n_embd
    int32_t       T   = 0;

    const int32_t * sel  = nullptr;  // [T][lsel] the chosen experts, slot order
    int32_t         lsel = 0;        // >= k0
    int32_t         k0 = 0;          // slots the reference computes
    int32_t         k_il = 0;        // slots it sums (1 .. k0): the routed kernels compute these

    const float * wts = nullptr;  // [T][lwt] the normalised weights
    int32_t       lwt = 0;        // >= k0

    float * act = nullptr;  // [T * k0][lda] the swiglu output of each slot
    int32_t lda = 0;        // >= n_ff

    float * lane  = nullptr;  // [T * k0][ldlane] the CPU lane's rows (in) / the prefill down rows (out)
    int32_t ldlane = 0;       // >= n_embd

    const float * sh = nullptr;  // [T][ldh] the shared expert, already gated
    int32_t       ldh = 0;       // >= n_embd

    float * out = nullptr;  // [T][ldo]
    int32_t ldo = 0;        // >= n_embd

    int32_t n_ff   = 0;  // feed-forward length of one routed expert
    int32_t n_embd = 0;
    int32_t n_expert = 0;

    // prefill dispatch (4.7)
    int32_t * counts = nullptr;  // [n_expert]: the experts' counts, then their exclusive prefix sums, then cursors
    int32_t * tiles  = nullptr;  // [n_tiles][3]: expert, first slot of its bucket, columns (<= 64); [0] < 0: empty
    int32_t   n_tiles = 0;       // the tiles the scan may fill and the slot kernels read
    int32_t * bucket  = nullptr; // [T * k0]: the slot indices grouped by expert
    int32_t * inv_bucket = nullptr;  // optional [T * k0]: inverse map inv_bucket[slot] = bucket_pos
    int32_t * n_tiles_used = nullptr;  // optional: the scan writes the tiles it filled
    int32_t   zero_counts  = 0;        // the count launcher zeroes counts[] first
};

// The tiles a dispatch may need (4.7): ceil(T * k_il / 64) + n_expert.
inline int32_t q4a_moe_tile_cap(int32_t T, int32_t k_il, int32_t n_expert) {
    const int64_t slots = (int64_t) T * (int64_t) k_il;
    return (int32_t) ((slots + 63) / 64) + n_expert;
}

// The routed gate/up tensor of a q4a_moe: the merged one, or the separate gate and up.
inline bool q4a_moe_merged(const q4a_moe & a) { return a.gate_up.data != nullptr || a.gate_up.experts != nullptr; }

// The weight type of the gate/up kernels (the down kernels run on down.type).
inline uint32_t q4a_moe_gu_type(const q4a_moe & a) { return q4a_moe_merged(a) ? a.gate_up.type : a.gate.type; }

// The group-local memory of q4k_router: two rows of n_expert floats (the probabilities and the masked copy the
// selection works on), the group scores and their keep flags (n_groups floats and n_groups ints), the chosen slots
// (k0 ints) and the ordered reduction's scratch (NT / 16 floats and ints). Carved in that order by the body.
#if defined(__CUDACC__) || defined(__HIP__)
__host__ __device__
#endif
inline size_t q4a_lds_step(size_t off, size_t bytes) { return off + ((bytes + 15u) & ~(size_t) 15); }

inline size_t q4a_router_lds(int32_t nt, int32_t ne, int32_t k0, int32_t n_groups) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) ne * 4u);          // p
    b        = q4a_lds_step(b, (size_t) ne * 4u);          // pm
    b        = q4a_lds_step(b, (size_t) n_groups * 4u);    // gsc
    b        = q4a_lds_step(b, (size_t) n_groups * 4u);    // gkeep
    b        = q4a_lds_step(b, (size_t) k0 * 4u);          // psel
    b        = q4a_lds_step(b, (size_t) (nt / 16) * 4u);   // redf
    b        = q4a_lds_step(b, (size_t) (nt / 16) * 4u);   // redi
    return b;
}
