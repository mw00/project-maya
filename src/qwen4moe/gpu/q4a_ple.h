// Project Maya - qwen4moe
//
// gpu/q4a_ple.h - the argument struct of the PLE kernels (docs/qwen4moe/GPU_DESIGN.md 4.10; package G10). One q4a_ple
// describes one PLE layer of one step (the family's struct of q4_dev.h: ple_gate and ple_conv both take it); the two
// kernels read the parts they need:
//   ple_gate   keyn, query, value -> the gate of one PLE layer, the gated value, and the grouped norm before the
//              convolution (gate, gated, normalized)
//   ple_conv   normalized, gated, the history of the slot -> the dilated causal convolution over [history | this
//              step], the residual add and the history update (conv, res)
// The table rows, the two matmuls (ple_key, ple_value) and the first two grouped norms are the step's own work (the
// record's PLE area and the norm family of 4.4); these kernels read their results. Plain struct of pointers and
// integers, passed by value (CUDA / HIP kernel parameters, SYCL captures); T and the state slot come from the step
// record through q4a_seq (4.14), so a captured graph replays them.
//
// Layouts, in ggml order (ne[0] contiguous, one token after the other):
//   keyn, query, gated, normalized, conv, res   [T][hc_dim]   hc_dim = hc * n_embd, stream s at s * n_embd
//   value                                       [T][n_embd]
//   norm_w                                      [hc][n_embd]
//   conv_w                                      [hc_dim][kern]
//   gate                                        [T][hc]
//   history                                     the layer's part of the state block: [hc_dim][hist] FP32
//                                               (q4_state_layout::ple_hist)

#pragma once

#include "q4a_common.h"

#include <cstdint>

struct q4a_ple {
    q4a_seq       seq{};                   // T (rows t = row / hc), the sequence's state slot; T_cap sizes the grid
    q4a_state     st{};                    // ple_conv: this layer's part of the state block, the history
    const float * keyn = nullptr;          // [T][hc_dim]: ple_key x ple rows, grouped-normed with ple_norm_key
    const float * query = nullptr;         // [T][hc_dim]: the residual, grouped-normed with ple_norm_query
    const float * value = nullptr;         // [T][n_embd]: ple_value x ple rows
    const float * norm_w = nullptr;        // [hc][n_embd]: ple_norm_conv
    const float * conv_w = nullptr;        // [hc_dim][kern]: ple_conv1d
    float *       gate = nullptr;          // [T][hc]        ple_gate out
    float *       gated = nullptr;         // [T][hc_dim]    ple_gate out: value * gate; ple_conv in
    float *       normalized = nullptr;    // [T][hc_dim]    ple_gate out: the grouped norm of gated; ple_conv in
    float *       conv = nullptr;          // [T][hc_dim]    ple_conv out: silu of the tap sum
    float *       res = nullptr;           // [T][hc_dim]    ple_conv in and out
    int32_t       n_embd = 0;              // E
    int32_t       hc = 1;                  // streams
    int32_t       kern = 0;                // conv kernel (taps)
    int32_t       ngram = 0;               // the n-gram size: the dilation
    int32_t       hist = 0;                // (kern - 1) * ngram: the history this layer keeps
    float         eps = 1e-6f;             // the model's RMS epsilon
    uint8_t *     snap_tail = nullptr;     // optional prefill n-1 restore-point slot base (writes T-1 history at st.off)
};
