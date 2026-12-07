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
    const int     i      = it.bx() * it.nt() + it.tid();
    const int     r      = it.by();
    const int32_t live_T = a.T > 0 ? a.T : a.seq.step->T;
    const int64_t E = a.n, hc = a.hc;
    if (OP == q4fb_embed) {  // r: input * hc + stream
        if (i < a.n && r < live_T * hc) {
            a.y[(int64_t) r * E + i] = a.a[(r / hc) * E + i];
        }
    } else if (OP == q4fb_tap) {
        if (i < a.n && r < live_T) {
            float acc = a.a[(int64_t) r * hc * E + i];
            for (int64_t k = 1; k < hc; ++k) {
                acc = acc + a.a[((int64_t) r * hc + k) * E + i];
            }
            a.y[(int64_t) r * E + i] = acc * a.alpha;
        }
    } else if (OP == q4fb_mtp_cat) {  // r: input * hc + stream
        if (i < 2 * a.n && r < live_T * hc) {
            a.y[(int64_t) r * 2 * E + i] = i < E ? a.a[(r / hc) * E + i] : a.b[(int64_t) r * E + (i - E)];
        }
    } else if (OP == q4fb_cell_pos) {  // i: t, y, x; r: input
        if (i < 3 && r < live_T) {
            const q4_step & s   = *a.seq.step;
            const int32_t * pin = q4a_pin(a.seq) + (int64_t) r * 4;
            a.yi[((int64_t) s.slot * a.n_ctx + s.n0 + r) * 3 + i] = pin[i];
        }
    } else if (OP == q4fb_moe_x) {  // r: slot (s = r / k0 is its input)
        if (i < a.n && r < live_T * a.k_il) {
            a.y[(int64_t) r * a.n + i] = a.a[(int64_t) (r / a.k0) * a.n + i];
        }
    } else if (OP == q4fb_moe_comb) {  // r: input; the slots in slot order (mul then add, as the reference sums them)
        if (i < a.n && r < live_T) {
            float acc = 0.0f;
            for (int32_t j = 0; j < a.k_il; ++j) {
                const float v = a.a[(int64_t) (r * a.k0 + j) * a.n + i] * a.wts[(int64_t) r * a.lwt + j];
                acc           = j == 0 ? v : acc + v;
            }
            a.y[(int64_t) r * a.n + i] = acc + a.b[(int64_t) r * a.n + i];
        }
    } else if (OP == q4fb_moe_combine) {  // r: input; EXL3 / helper combine with optional shared-expert gate c[r]
        if (i < a.n && r < live_T) {
            const int64_t s0 = (int64_t) r * a.k0;
            const int64_t w0 = (int64_t) r * (a.lwt > 0 ? a.lwt : a.k0);
            float         o  = a.a[s0 * a.n + i] * a.wts[w0];
            for (int32_t j = 1; j < a.k_il; ++j) {
                o = o + a.a[(s0 + j) * a.n + i] * a.wts[w0 + j];
            }
            if (a.b != nullptr) {
                const float cg = a.c != nullptr ? a.c[r] : 1.0f;
                o              = o + a.b[(int64_t) r * a.n + i] * cg;
            }
            a.y[(int64_t) r * a.n + i] = o;
        }
    } else if (OP == q4fb_last_h) {  // r = 0, i < E (hc_dim): slot-independent MTP last_h update
        if (i < a.n && r == 0 && live_T > 0) {
            const q4_step & s  = *a.seq.step;
            float *         lh = reinterpret_cast<float *>(q4a_state_at(a.st, s.slot));
            if (a.y != nullptr) {
                a.y[i] = lh[i];
                for (int32_t t = 1; t < live_T; ++t) {
                    a.y[(int64_t) t * a.n + i] = a.a[(int64_t) (t - 1) * a.n + i];
                }
            }
            lh[i] = a.a[(int64_t) (live_T - 1) * a.n + i];
        }
    } else if (OP == q4fb_steer_add) {  // residual steering (add): y[r][i] += alpha * dir[i]
        if (i < a.n && r < live_T * hc) {
            float * y = a.y + (int64_t) r * a.n + i;
            *y        = *y + a.alpha * a.a[i];
        }
    }
}

// residual steering (project): one work-group per row r < s.T * hc; y[r][j] -= (alpha * (y[r] . dir)) * dir[j]
Q4_DEV void q4fb_steer_proj_body(const q4_item & it, unsigned char * lds, const q4a_fb & a) {
    constexpr int  NT  = q4fb_nt;
    const q4_step & s  = *a.seq.step;
    const int32_t  r   = it.bx();
    if (r >= s.T * a.hc) {
        return;
    }
    float *       red = reinterpret_cast<float *>(lds);  // [NT / 16 + 1]
    const int32_t tid = it.tid();
    const int32_t n   = a.n;
    float *       row = a.y + (int64_t) r * n;
    const float * dir = a.a;
    float         d   = 0.0f;
    if (a.eps != 0.0f) {  // repeatable: exact sequential dot matching q4_steer.h
        if (tid == 0) {
            for (int32_t j = 0; j < n; ++j) {
                d = d + row[j] * dir[j];
            }
            red[0] = a.alpha * d;
        }
        q4_sync(it);
        d = red[0];
    } else {
        float part = 0.0f;
        for (int32_t j = tid; j < n; j += NT) {
            part = part + row[j] * dir[j];
        }
        const float sum = q4_block_sum16<NT>(it, part, red);
        if (tid == 0) {
            red[0] = a.alpha * sum;
        }
        q4_sync(it);
        d = red[0];
    }
    for (int32_t j = tid; j < n; j += NT) {
        row[j] = row[j] - d * dir[j];
    }
}
