// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// q4a_vision.h - the argument structs of the vision tower's kernels (gpu/q4k_vision.h, launched by gpu/q4g_vision.cu):
// plain structs that the host and every GPU compiler read, with no vendor header. Rows are contiguous: row t of a
// buffer of rows of n starts at t * n.
//   q4a_vln       LayerNorm of T rows of n (the ViT's ln1 / ln2, the pre- and post-LayerNorm)
//   q4a_vadd      v = a (+ c) (+ b[col]) (+ d), then GELU, over T rows of n: the patch embedding's sums, the biases, the
//                 residuals, the FFN's and the merger's GELU
//   q4a_vrope     the qkv bias and the vision rotation of q and k, in place on the qkv rows
//   q4a_vsoftmax  the scaled softmax of rows of attention scores, in place
//   q4a_vpack     head h's keys as rows and its values transposed, from the qkv rows (the attention GEMMs' weights)
//   q4a_vround    values rounded to BF16 in place (a BF16 matrix's activations, as ggml's CPU matmul converts them)

#pragma once

#include <cstdint>

// q4a_vadd::gelu
enum : int32_t {
    q4_vgelu_none    = 0,
    q4_vgelu_formula = 1,  // 0.5 x (1 + tanh(sqrt(2 / pi) x (1 + 0.044715 x^2))), written as x * sigmoid(2 z)
    q4_vgelu_table   = 2,  // ggml's F16 table: the value at the F16 of x (x <= -10: 0, x >= 10: x)
};

struct q4a_vln {
    const float * x  = nullptr;  // T rows of n
    float *       y  = nullptr;  // T rows of n (may be x)
    const float * w  = nullptr;  // n, or nullptr
    const float * b  = nullptr;  // n, or nullptr
    int64_t       T  = 0;
    int32_t       n  = 0;
    float         eps = 0.0f;
};

struct q4a_vadd {
    float *          y     = nullptr;  // T rows of n (may be a, c or d)
    const float *    a     = nullptr;  // T rows of n
    const float *    c     = nullptr;  // T rows of n, or nullptr
    const float *    b     = nullptr;  // n (a bias over the columns), or nullptr
    const float *    d     = nullptr;  // T rows of n, or nullptr
    const uint16_t * table = nullptr;  // q4_vgelu_table: 65536 F16 values
    int64_t          T     = 0;
    int32_t          n     = 0;
    int32_t          gelu  = q4_vgelu_none;
};

struct q4a_vrope {
    float *       qkv    = nullptr;  // N rows of 3 E: q | k | v, each n_head x d_head
    const float * bias   = nullptr;  // 3 E, or nullptr
    const float * rope   = nullptr;  // N rows of d_head: (cos, sin) for the pairs (i, i + d_head / 2)
    int64_t       N      = 0;
    int32_t       n_head = 0;
    int32_t       d_head = 0;
};

struct q4a_vsoftmax {
    float * s     = nullptr;  // rows of n scores, row stride ld
    int64_t rows  = 0;
    int32_t n     = 0;
    int32_t ld    = 0;
    float   scale = 1.0f;
};

struct q4a_vpack {
    const float * qkv    = nullptr;  // N rows of 3 E
    float *       kh     = nullptr;  // N rows of d_head: head h's keys
    float *       vt     = nullptr;  // d_head rows of N: head h's values, transposed
    int64_t       N      = 0;
    int32_t       E      = 0;
    int32_t       d_head = 0;
    int32_t       h      = 0;
};

struct q4a_vround {
    float * x     = nullptr;
    int64_t total = 0;
};
