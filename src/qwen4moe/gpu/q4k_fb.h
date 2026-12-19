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
    } else if (OP == q4fb_moe_comb_bf16) {
        if (i < a.n && r < s.T) {
            const uint16_t * const ab  = reinterpret_cast<const uint16_t *>(a.a);
            float                  acc = 0.0f;
            for (int32_t j = 0; j < a.k_il; ++j) {
                const int32_t slot = r * a.k0 + j;
                const int32_t row  = (a.idx != nullptr) ? a.idx[slot] : slot;
                const float   v    = q4_bf16_to_f32(ab[(int64_t) row * a.n + i]) * a.wts[(int64_t) r * a.lwt + j];
                acc                = j == 0 ? v : acc + v;
            }
            a.y[(int64_t) r * a.n + i] = acc + a.b[(int64_t) r * a.n + i];
        }
    }
}

// Vectorized 4-element-per-thread MoE combine (reads 4 BF16s via uint2 or 4 F32s via float4, exact slot order).
template <bool BF16> Q4_DEV void q4fb_moe_comb_vec4(const q4_item & it, const q4a_fb & a) {
    const int       i4 = it.bx() * it.nt() + it.tid();
    const int       r  = it.by();
    const q4_step & s  = *a.seq.step;
    const int       n4 = a.n >> 2;
    if (i4 >= n4 || r >= s.T) {
        return;
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t j = 0; j < a.k_il; ++j) {
        const float w = a.wts[(int64_t) r * a.lwt + j];
        float       x0, x1, x2, x3;
        if constexpr (BF16) {
            const int32_t          slot = r * a.k0 + j;
            const int32_t          row  = (a.idx != nullptr) ? a.idx[slot] : slot;
            const uint16_t * const p    = reinterpret_cast<const uint16_t *>(a.a) + (int64_t) row * a.n +
                                          (int64_t) i4 * 4;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            const uint2 u = *reinterpret_cast<const uint2 *>(p);
            x0            = q4_bf16_to_f32((uint16_t) (u.x & 0xFFFFu));
            x1            = q4_bf16_to_f32((uint16_t) (u.x >> 16));
            x2            = q4_bf16_to_f32((uint16_t) (u.y & 0xFFFFu));
            x3            = q4_bf16_to_f32((uint16_t) (u.y >> 16));
#else
            x0 = q4_bf16_to_f32(p[0]);
            x1 = q4_bf16_to_f32(p[1]);
            x2 = q4_bf16_to_f32(p[2]);
            x3 = q4_bf16_to_f32(p[3]);
#endif
        } else {
            const float * const p = a.a + (int64_t) (r * a.k0 + j) * a.n + (int64_t) i4 * 4;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            const float4 u = *reinterpret_cast<const float4 *>(p);
            x0             = u.x;
            x1             = u.y;
            x2             = u.z;
            x3             = u.w;
#else
            x0 = p[0];
            x1 = p[1];
            x2 = p[2];
            x3 = p[3];
#endif
        }
        const float v0 = x0 * w;
        const float v1 = x1 * w;
        const float v2 = x2 * w;
        const float v3 = x3 * w;
        a0             = j == 0 ? v0 : a0 + v0;
        a1             = j == 0 ? v1 : a1 + v1;
        a2             = j == 0 ? v2 : a2 + v2;
        a3             = j == 0 ? v3 : a3 + v3;
    }
    const float * const bp = a.b + (int64_t) r * a.n + (int64_t) i4 * 4;
    float * const       yp = a.y + (int64_t) r * a.n + (int64_t) i4 * 4;
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    const float4 bv = *reinterpret_cast<const float4 *>(bp);
    *reinterpret_cast<float4 *>(yp) = make_float4(a0 + bv.x, a1 + bv.y, a2 + bv.z, a3 + bv.w);
#else
    yp[0] = a0 + bp[0];
    yp[1] = a1 + bp[1];
    yp[2] = a2 + bp[2];
    yp[3] = a3 + bp[3];
#endif
}
