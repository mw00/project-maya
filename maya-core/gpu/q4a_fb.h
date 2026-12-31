// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// gpu/q4a_fb.h - the argument struct of G12's fallback kernels (q4_dev_fb::fb, q4_dev_forward.h; the bodies in
// gpu/q4k_fb.h): plain enum and struct, read by the host compilers and every device compiler, the Metal compiler
// included (which cannot read q4_dev_forward.h itself).
#pragma once

#include "q4a_common.h"  // q4a_seq

#include <cstdint>

// The fallback kernels (q4_dev_fb::fb). Each op reads the fields its comment names; T, n0 and slot come from the device
// record (seq), the grid is sized for seq.T_cap, so a captured step replays them (6.3).
enum : int32_t {
    q4fb_embed,     // y[t][s][:] = a[t][:]                                       rows T, n = E, hc
    q4fb_tap,       // y[t][i] = (sum_s a[t][s][i]) * alpha                      T, n = E, hc (backend::tap_read)
    q4fb_mtp_cat,   // y[t][s][0:n] = a[t][:], y[t][s][n:2n] = b[t][s][:]        (MTP: [enorm(e); hnorm(h_s)]) T, n = E, hc
    q4fb_cell_pos,  // yi[slot][n0 + t][0..2] = the record's input positions (t, y, x) of input t; n_ctx: yi's cells
    q4fb_moe_x,         // y[s][:] = a[s / k0][:] (row s of the prefill's gathered FFN input, s a slot) T * k_il, n = E
    q4fb_moe_comb,      // y[t][:] = sum_j a[t * k0 + j][:] * wts[t][j] + b[t][:]    T, n = E, k_il slots
    q4fb_moe_comb_bf16, // same as q4fb_moe_comb, with a stored as compact BF16 (uint16_t*) [T*k0][n] (fast mode only)
    q4fb_n_ops
};

struct q4a_fb {
    int32_t       op = 0;
    q4a_seq       seq{};                  // the step record on the device; T_cap sizes the grid
    int32_t       n = 0, hc = 1;
    const float * a = nullptr;            // a row stride of n
    const float * b = nullptr;
    float *       y = nullptr;
    float         alpha = 1.0f;
    int32_t *     yi = nullptr;           // cell_pos: the cell position table [n_slots][n_ctx][3]
    int32_t       n_ctx = 0;
    int32_t       k0 = 0, k_il = 0;       // moe_x, moe_comb: the slots per input, the slots summed (in slot order)
    const float * wts = nullptr;          // moe_comb: the routing weights [T][lwt]
    int32_t       lwt = 0;
    const int32_t * idx = nullptr;        // optional moe_comb_bf16 row remap: idx[slot] -> row in a
};
