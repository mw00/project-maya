// Project Maya - qwen4moe
//
// q4c_norm.h - the CPU twins of G5's kernels (docs/qwen4moe/GPU_DESIGN.md 4.4, 4.5, 5.3): the same arithmetic as
// src/qwen4moe/gpu/q4k_norm.h and q4k_elem.h, in plain C++ on host memory, so the kernels are compared with them bit
// for bit (class B) at every width and on every backend.
//
//   q4c_norm_row(x, n, eps, w, post, z, rope, n_rot, y)   one row: q4c_dot16(x, x, n) (q4_canon.h), mean = ss / n,
//                                                         scale = 1 / sqrt(mean + eps), x*scale, *w, *post,
//                                                         *q4x_sigmoid(z), then q4_rope_rotate (q4_dev_step.h, G1's
//                                                         twin of the rotation) on the first n_rot values
//   q4c_norm(a)    every row of a q4a_norm;  q4c_rope(a) every row of a q4a_rope;  q4c_elem(a) a q4a_elem
// The pointers of the argument structs are host pointers here. y may be x (in place), as on the device.
//
// Header only; compile with -ffp-contract=off (every product and sum a rounding of its own).

#pragma once

#include "q4_canon.h"
#include "q4_dev_step.h"  // q4_rope_rotate
#include "q4_exact.h"

#include "gpu/q4a_norm.h"

#include <cmath>
#include <cstdint>
#include <vector>

inline void q4c_norm_row(const float * x, int n, float eps, const float * w, float post, const float * z,
                         const float * rope, int n_rot, float * y) {
    const float        ss    = q4c_dot16(x, x, n);
    const float        mean  = ss / (float) n;
    const float        scale = 1.0f / std::sqrt(mean + eps);
    std::vector<float> v((size_t) n);
    for (int e = 0; e < n; ++e) {
        float t = x[e] * scale;
        if (w != nullptr) {
            t = t * w[e];
        }
        if (post != 1.0f) {
            t = t * post;
        }
        if (z != nullptr) {
            t = t * q4x_sigmoid(z[e]);
        }
        v[(size_t) e] = t;
    }
    if (rope != nullptr && n_rot > 0) {
        q4_rope_rotate(rope, n_rot, v.data());
    }
    for (int e = 0; e < n; ++e) {
        y[e] = v[(size_t) e];
    }
}

inline void q4c_norm(const q4a_norm & a) {
    for (int r = 0; r < a.rows; ++r) {
        const float * w    = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * a.n : nullptr;
        const float * z    = a.z != nullptr ? a.z + (int64_t) r * a.ldz : nullptr;
        const float * rope = a.rope != nullptr ? a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld : nullptr;
        q4c_norm_row(a.x + (int64_t) r * a.ldx, a.n, a.eps, w, a.post, z, rope, a.n_rot, a.y + (int64_t) r * a.ldy);
    }
}

inline void q4c_rope(const q4a_rope & a) {
    std::vector<float> v((size_t) a.n);
    for (int r = 0; r < a.rows; ++r) {
        const float * x = a.x + (int64_t) r * a.ldx;
        v.assign(x, x + a.n);
        q4_rope_rotate(a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld, a.n_rot, v.data());
        float * y = a.y + (int64_t) r * a.ldy;
        for (int e = 0; e < a.n; ++e) {
            y[e] = v[(size_t) e];
        }
    }
}

inline float q4c_elem_op(int op, float a, float b, float alpha) {
    switch (op) {
        case q4_elem_copy: return a;
        case q4_elem_scale: return a * alpha;
        case q4_elem_add: return a + b;
        case q4_elem_mul: return a * b;
        case q4_elem_silu: return q4x_silu(a);
        case q4_elem_sigmoid: return q4x_sigmoid(a);
        case q4_elem_swiglu: return q4x_silu(a) * b;
        default: return a * q4x_sigmoid(b);  // q4_elem_mul_sigmoid
    }
}

inline void q4c_elem(const q4a_elem & a) {
    const bool has_b = a.op == q4_elem_add || a.op == q4_elem_mul || a.op == q4_elem_swiglu ||
                       a.op == q4_elem_mul_sigmoid;
    for (int r = 0; r < a.rows; ++r) {
        for (int i = 0; i < a.n; ++i) {
            const float av = a.a[(int64_t) r * a.lda + i];
            const float bv = has_b ? a.b[(int64_t) r * a.ldb + i] : 0.0f;
            a.y[(int64_t) r * a.ldy + i] = q4c_elem_op(a.op, av, bv, a.alpha);
        }
    }
}
