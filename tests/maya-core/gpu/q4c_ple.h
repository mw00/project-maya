// Project Maya - qwen4moe
//
// q4c_ple.h - the CPU twins of the PLE kernels (tests/maya-core/gpu/test_ple.cpp, docs/maya-core/GPU_DESIGN.md 4.10,
// 5.3, 7.3; package G10): the same arithmetic as q4k_ple_gate and q4k_ple_conv, built from q4_canon.h, so the kernel
// tests can compare bit for bit (class B). Also the grouped RMS norm of 4.4 the test uses to build the gate's inputs
// (in the engine that norm is the norm family's; here it is the test's reference).
//
//   q4c_ple_grouped_norm(x, w, y, rows, n, hc, eps)
//       per row r of [rows][n]: ss = q4c_dot16(row, row), mean = ss / n, scale = 1 / sqrt(mean + eps),
//       y[i] = (x[i] * scale) * w[(r % hc) * n + i]
//   q4c_ple_gate(...)    gate[r] (r = t * hc + s), gated = value * gate, normalized = the norm of gated with w
//   q4c_ple_conv(...)    conv = silu of the dilated taps over [history | normalized], res = res + (gated + conv),
//                        history = the last hist values of the window

#pragma once

#include "q4_canon.h"
#include "q4_exact.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// the grouped RMS norm of 4.4: [rows][n] rows, the weight row (r % hc) of w (hc * n values)
inline void q4c_ple_grouped_norm(const float * x, const float * w, float * y, int32_t rows, int32_t n, int32_t hc,
                                 float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const float * xr    = x + (int64_t) r * n;
        const float   ss    = q4c_dot16(xr, xr, n);
        const float   mean  = ss / (float) n;
        const float   scale = 1.0f / std::sqrt(mean + eps);
        const float * wr    = w + (int64_t) (r % hc) * n;
        float *       yr    = y + (int64_t) r * n;
        for (int32_t i = 0; i < n; ++i) {
            yr[i] = (xr[i] * scale) * wr[i];
        }
    }
}

// q4k_ple_gate: the gate, the gated value and the grouped norm of the gated value of one PLE layer.
// keyn, query, gated, normalized: [T][hc][n]; value: [T][n]; w: [hc][n]; gate: [T][hc].
inline void q4c_ple_gate(const float * keyn, const float * query, const float * value, const float * w, float * gate,
                         float * gated, float * normalized, int32_t T, int32_t n, int32_t hc, float eps) {
    for (int32_t r = 0; r < T * hc; ++r) {
        const int32_t t  = r / hc, s = r % hc;
        const float * kn = keyn + (int64_t) r * n;
        const float * qy = query + (int64_t) r * n;
        float *       gd = gated + (int64_t) r * n;
        const float * vl = value + (int64_t) t * n;
        const float   d  = q4c_dot16(kn, qy, n);
        const float   sc = d * (1.0f / std::sqrt((float) n));
        const float   mg = std::sqrt(std::max(std::fabs(sc), 1e-6f));  // q4_max's rule: a NaN stays NaN
        const float   sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate[r]          = q4x_sigmoid(sg * mg);
        for (int32_t i = 0; i < n; ++i) {
            gd[i] = vl[i] * gate[r];
        }
        const float   ss    = q4c_dot16(gd, gd, n);
        const float   mean  = ss / (float) n;
        const float   scale = 1.0f / std::sqrt(mean + eps);
        const float * wr    = w + (int64_t) s * n;
        float *       nm    = normalized + (int64_t) r * n;
        for (int32_t i = 0; i < n; ++i) {
            nm[i] = (gd[i] * scale) * wr[i];
        }
    }
}

// q4k_ple_conv: the dilated causal convolution, the residual add and the history update of one PLE layer.
// normalized, gated, conv, res: [T][hc][n]; w: [hc*n][kern]; hist: [hc*n][hist] in and out (hist = (kern-1)*ngram).
inline void q4c_ple_conv(const float * normalized, const float * gated, const float * w, float * conv, float * res,
                         float * hist, int32_t T, int32_t n, int32_t hc, int32_t kern, int32_t ngram) {
    const int32_t d        = hc * n;
    const int32_t hist_len = (kern - 1) * ngram;
    for (int32_t c = 0; c < d; ++c) {
        float *       h  = hist + (int64_t) c * hist_len;
        const float * wc = w + (int64_t) c * kern;
        for (int32_t t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int32_t k = 0; k < kern; ++k) {
                const int32_t p = t + k * ngram;
                const float   v = p < hist_len ? h[p] : normalized[(int64_t) (p - hist_len) * d + c];
                sum             = sum + wc[k] * v;
            }
            const float   cv = q4x_silu(sum);
            const int64_t o  = (int64_t) t * d + c;
            conv[o]          = cv;
            res[o]           = res[o] + (gated[o] + cv);
        }
        for (int32_t j = 0; j < hist_len; ++j) {
            const int32_t p = T + j;
            h[j]            = p < hist_len ? h[p] : normalized[(int64_t) (p - hist_len) * d + c];
        }
    }
}
