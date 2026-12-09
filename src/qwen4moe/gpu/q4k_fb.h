// Project Maya - qwen4moe
//
// gpu/q4k_fb.h - the bodies of G12's fallback kernels (q4a_fb, q4_dev_forward.h; row G12 of docs/qwen4moe/GPU_DESIGN.md
// section 8): small, correct, not fast, for the kernel families whose packages have not landed. One body for every
// compilation (5.1): the CUDA/HIP entry points and launcher are in gpu/q4g_backend.cu (also the emulation's), the SYCL
// ones in sycl/q4s_backend.cpp. Each op's grid is sized for seq.T_cap by the launcher, and the body reads the live T,
// n0 and slot from the device record, so a captured step replays it (6.3).
//   q4fb_embed     y[t][s][:] = a[t][:]                      rows T, n = E, hc
//   q4fb_tap       y[t][i] = (sum_s a[t][s][i]) * alpha       T, n = E, hc (backend::tap_read)
//   q4fb_mtp_cat   [enorm(e); hnorm(h_s)]                    rows T, n = E, hc
//   q4fb_cell_pos  the cell position table of the dense attention mask: yi[slot][n0 + t][0..2]
//   q4fb_moe_x     the prefill's gathered FFN input: y[slot][:] = a[slot / k0][:]
//   q4fb_moe_comb  y[t][:] = sum_j a[t * k0 + j][:] * wts[t][j] + b[t][:]
#pragma once
#include "../q4_dev_forward.h"
#include "../q4_exact.h"
#include "q4_gpu.h"

constexpr int q4fb_nt = 256;  // elementwise and per-row kernels

template <int OP> Q4_DEV void q4fb_elementwise(const q4_item & it, const q4a_fb & a) {
    const int      i  = it.bx() * it.nt() + it.tid();
    const int      r  = it.by();
    const q4_step & s = *a.seq.step;
    const int64_t  E = a.n, hc = a.hc;
    if (OP == q4fb_embed) {  // r: input * hc + stream
        if (i < a.n && r < s.T * hc) {
            a.y[(int64_t) r * E + i] = a.a[(r / hc) * E + i];
        }
    } else if (OP == q4fb_tap) {
        if (i < a.n && r < s.T) {
            float acc = a.a[(int64_t) r * hc * E + i];
            for (int64_t k = 1; k < hc; ++k) {
                acc = acc + a.a[((int64_t) r * hc + k) * E + i];
            }
            a.y[(int64_t) r * E + i] = acc * a.alpha;
        }
    } else if (OP == q4fb_mtp_cat) {  // r: input * hc + stream
        if (i < 2 * a.n && r < s.T * hc) {
            a.y[(int64_t) r * 2 * E + i] = i < E ? a.a[(r / hc) * E + i] : a.b[(int64_t) r * E + (i - E)];
        }
    } else if (OP == q4fb_cell_pos) {  // i: t, y, x; r: input
        if (i < 3 && r < s.T) {
            const int32_t * pin = q4a_pin(a.seq) + (int64_t) r * 4;
            a.yi[((int64_t) s.slot * a.n_ctx + s.n0 + r) * 3 + i] = pin[i];
        }
    } else if (OP == q4fb_moe_x) {  // r: slot (s = r / k0 is its input)
        if (i < a.n && r < s.T * a.k_il) {
            a.y[(int64_t) r * a.n + i] = a.a[(int64_t) (r / a.k0) * a.n + i];
        }
    } else if (OP == q4fb_moe_comb) {  // r: input; the slots in slot order (mul then add, as the reference sums them)
        if (i < a.n && r < s.T) {
            float acc = 0.0f;
            for (int32_t j = 0; j < a.k_il; ++j) {
                const float v = a.a[(int64_t) (r * a.k0 + j) * a.n + i] * a.wts[(int64_t) r * a.lwt + j];
                acc           = j == 0 ? v : acc + v;
            }
            a.y[(int64_t) r * a.n + i] = acc + a.b[(int64_t) r * a.n + i];
        }
    }
}
