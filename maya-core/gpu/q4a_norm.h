// Project Maya - Maya-Core
//
// q4a_norm.h - the argument structs of the norm, RoPE and elementwise kernels (docs/maya-core/GPU_DESIGN.md 4.4, 4.5;
// row G5 of section 8):
//   q4a_norm  RMSNorm and its variants: a weight (grouped over the hc streams), a post scale (the GDN L2 norm), a
//             sigmoid gate (the GDN output norm) and the IMRoPE rotation of 4.5 (fixed in 4.4: it only grows at the
//             end); q4_dev_ops::norm, gpu/q4k_norm.h;
//   q4a_rope  the rotation of 4.5 alone (q4_dev_ops::rope), gpu/q4k_norm.h;
//   q4a_elem  the elementwise kernels (q4_dev_ops::elem): q4_elem_swiglu (the shared expert, 4.7) and the other
//             q4_elem_* operations, gpu/q4k_elem.h.
// Plain structs (pointers, integers, floats), passed by value as kernel arguments (SYCL captures, CUDA / HIP kernel
// parameters). No device code and no vendor header: the host compiler and every GPU compiler read it.
//
// Rows: row r of an operand starts at its pointer + r * its ld (floats); 64-bit offsets are computed on the device.
// An output may be its input (y == x with ldy == ldx: in place, every kernel here reads a value before it writes it,
// and only the thread that reads it writes it); other overlaps are undefined.

#pragma once

#if !defined(__METAL_VERSION__)
#    include <cstdint>
#endif

// RMSNorm (4.4): y = x * (1 / sqrt(mean(x * x) + eps)), then, each a separate rounding in this order, * w, * post,
// * sigmoid(z), and the RoPE rotation of the first n_rot values. The mean square is the canonical dot product of the
// row with itself (5.3); 1/sqrt is a correctly rounded sqrt and divide.
struct q4a_norm {
    const float * x = nullptr;  int32_t ldx = 0;   // rows of n values
    float *       y = nullptr;  int32_t ldy = 0;
    int32_t rows = 0, n = 0;
    float   eps  = 0.0f;
    const float * w = nullptr;  int32_t w_groups = 1;  // y *= w[(row % w_groups)*n + i]: grouped (hc streams)
    float   post = 1.0f;          // then y *= post (GDN L2 norm: 1/sqrt(S))
    const float * z = nullptr;  int32_t ldz = 0;       // gated: y *= sigmoid(z) (GDN output)
    const float * rope = nullptr; int32_t rope_ld = 0, rope_rows_per = 1, n_rot = 0;  // then IMRoPE (4.5)
};

// The rotation of 4.5 alone (NeoX halves, no FMA): with (c, s) = (rope_row[2i], rope_row[2i + 1]),
// y[i] = x[i]*c - x[i + n_rot/2]*s and y[i + n_rot/2] = x[i]*s + x[i + n_rot/2]*c for i < n_rot/2; the values from
// n_rot to n - 1 are copied. Row r rotates with the row rope + (r / rope_rows_per) * rope_ld (n_rot floats: the
// (cos, sin) pairs the host made, q4_rope_row of q4_dev_step.h).
struct q4a_rope {
    const float * x = nullptr;  int32_t ldx = 0;   // rows of n values
    float *       y = nullptr;  int32_t ldy = 0;
    int32_t rows = 0, n = 0;
    const float * rope = nullptr; int32_t rope_ld = 0, rope_rows_per = 1, n_rot = 0;
};

// q4a_elem::op, y[r][i] from a[r][i] (and b[r][i]), numbered 0 to 7 in this order:
//   copy         y = a                 scale    y = a * alpha
//   add          y = a + b             mul      y = a * b
//   silu         y = silu(a)           sigmoid  y = sigmoid(a)
//   swiglu       y = silu(a) * b       (a: the gate, b: the up projection; q4_ref.cpp ffn_layer)
//   mul_sigmoid  y = a * sigmoid(b)    (an output gate)
// silu and sigmoid are the exact functions of q4_exact.h.
enum : int32_t {
    q4_elem_copy, q4_elem_scale, q4_elem_add, q4_elem_mul,
    q4_elem_silu, q4_elem_sigmoid, q4_elem_swiglu, q4_elem_mul_sigmoid,
    q4_elem_n_ops  // 8
};

// Elementwise over rows x n values. A merged [gate | up] buffer of rows of 2*nff is a = buf, b = buf + nff,
// lda = ldb = 2*nff.
struct q4a_elem {
    int32_t       op = q4_elem_copy;
    const float * a = nullptr;  int32_t lda = 0;
    const float * b = nullptr;  int32_t ldb = 0;  // the ops with two inputs
    float *       y = nullptr;  int32_t ldy = 0;
    int32_t       rows = 0, n = 0;
    float         alpha = 1.0f;                   // q4_elem_scale
};

// The refusal-direction projection of one residual write (q4_dev_ops::steer, gpu/q4k_elem.h q4k_steer; the engine's
// --ablate, q4_steer.h): every row y of rows x n values becomes
//   d = canonical dot(y, dir) (5.3: the bits of q4_dot16 / q4c_dot16), k = scale * d, y[i] = y[i] - k * dir[i]
// (a product and a difference, two roundings, as q4::steer_row writes it). The dot's order depends on n only, so a
// row gets the same bits whatever the step's row count (a prompt chunk, a decode step, a verify window). In place.
struct q4a_steer {
    float *       y = nullptr;  int32_t ldy = 0;  // rows of n values, rewritten in place
    int32_t       rows = 0, n = 0;
    const float * dir = nullptr;                  // n values (a unit direction)
    float         scale = 0.0f;                   // 0: nothing to do (the launcher queues nothing)
};
