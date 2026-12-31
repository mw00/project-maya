// Project Maya - Maya-Core
//
// q4k_elem.h - the elementwise kernels (docs/maya-core/GPU_DESIGN.md 4.7 q4k_swiglu and the other elementwise ops of
// q4_dev_ops::elem; row G5 of section 8). The arguments are gpu/q4a_norm.h's q4a_elem.
//
//   q4k_elem_op<OP>(a, b, alpha)          one value: the q4_elem_* operation OP
//   q4k_elem<NT = 256, OP>(it, lds, a)    a thread per value of a row, grid (ceil(n / NT), min(rows, 65535)); the
//                                         work-groups of one y walk the rows r = by, by + nby, ...
//   q4k_steer<NT = 64>(it, lds, a)        the refusal-direction projection of q4a_steer (q4_dev_ops::steer): one
//                                         16-group per row, grid (ceil(rows / (NT / 16))); the canonical dot of the
//                                         row with the direction (q4_dot16), then y -= (scale * d) * dir
//
// Numerics: one rounding per operation as written (no FMA), silu and sigmoid are q4x_silu and q4x_sigmoid
// (q4_exact.h): the same bits on every backend and as the CPU twin q4c_elem (tests/maya-core/gpu/q4c_norm.h, class B).
// q4k_steer's dot is the canonical order of n alone (5.3), so a row's bits do not depend on the step's rows, the
// sub-group width or the backend, and equal its CPU twin q4c_steer (q4c_norm.h); q4::steer_row (the CPU reference)
// sums in plain order: a tolerance apart.
// The reference (q4_ref.cpp) calls the platform's exp in its op_silu / op_sigmoid: U(4) against its dumps.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - the shared expert's swiglu (build_ffn with
// LLM_FFN_SILU, LLM_FFN_PAR: silu(gate) * up). The code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_norm.h"

#include "../q4_gguf.h"  // q4::error (the host checks)

#include <string>

template <int OP>
Q4_DEV float q4k_elem_op(float a, float b, float alpha) {
    if (OP == q4_elem_copy) {
        return a;
    } else if (OP == q4_elem_scale) {
        return a * alpha;
    } else if (OP == q4_elem_add) {
        return a + b;
    } else if (OP == q4_elem_mul) {
        return a * b;
    } else if (OP == q4_elem_silu) {
        return q4x_silu(a);
    } else if (OP == q4_elem_sigmoid) {
        return q4x_sigmoid(a);
    } else if (OP == q4_elem_swiglu) {
        return q4x_silu(a) * b;
    } else {
        return a * q4x_sigmoid(b);  // q4_elem_mul_sigmoid
    }
}

// the ops that read b
Q4_HD bool q4k_elem_has_b(int op) {
    return op == q4_elem_add || op == q4_elem_mul || op == q4_elem_swiglu || op == q4_elem_mul_sigmoid;
}

template <int NT, int OP>
Q4_DEV void q4k_elem(const q4_item & it, unsigned char * lds, const q4a_elem & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_elem: NT is a multiple of 64, at most Q4_NT_MAX");
    static_assert(OP >= 0 && OP < q4_elem_n_ops, "q4k_elem: unknown op");
    (void) lds;
    const int i = it.bx() * NT + it.tid();
    if (i >= a.n) {
        return;
    }
    for (int r = it.by(); r < a.rows; r += it.nby()) {
        const float av = a.a[(int64_t) r * a.lda + i];
        const float bv = q4k_elem_has_b(OP) ? a.b[(int64_t) r * a.ldb + i] : 0.0f;
        a.y[(int64_t) r * a.ldy + i] = q4k_elem_op<OP>(av, bv, a.alpha);
    }
}

// The projection of q4a_steer: the 16-group g of work-group bx takes row bx * (NT / 16) + g. Every lane of the
// 16-group runs the dot (rule R5; a 16-group past the last row runs it with no values and stores nothing), then lane
// l rewrites the values l, l + 16, ... (each lane's reads of the dot are done before its shuffles, so the row is read
// whole before any lane writes it).
template <int NT>
Q4_DEV void q4k_steer(const q4_item & it, unsigned char * lds, const q4a_steer & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_steer: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int     r    = it.bx() * (NT / 16) + q4_group16(it);
    const bool    live = r < a.rows;
    float * const y    = a.y + (int64_t) (live ? r : 0) * a.ldy;
    const float   d    = q4_dot16(it, y, a.dir, live ? a.n : 0);
    if (!live) {
        return;
    }
    const float k = a.scale * d;
    for (int i = q4_lane16(it); i < a.n; i += 16) {
        y[i] = y[i] - k * a.dir[i];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_elem.cu, sycl/q4s_elem.cpp)

constexpr int q4k_elem_nt = 256;  // the work-group size of every elementwise launch (rule R4)
#if !defined(__METAL_VERSION__)  // the launchers' host side: the Metal compiler reads only the kernels and the sizes

inline unsigned q4a_elem_groups_x(const q4a_elem & a) {
    return (unsigned) (((int64_t) a.n + q4k_elem_nt - 1) / q4k_elem_nt);
}

inline unsigned q4a_elem_groups_y(const q4a_elem & a) {
    return (unsigned) (a.rows < 65535 ? a.rows : 65535);
}

// the checks of a launch, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_elem(const q4a_elem & a) {
    std::string why;
    const bool  has_b = q4k_elem_has_b(a.op);
    if (a.op < 0 || a.op >= q4_elem_n_ops) {
        why = "unknown op";
    } else if (a.rows < 0 || a.n < 0) {
        why = "rows and n must not be negative";
    } else if (a.rows == 0 || a.n == 0) {
        return;
    } else if (a.a == nullptr || a.y == nullptr || (has_b && a.b == nullptr)) {
        why = "missing an input or the output";
    } else if (a.lda < a.n || a.ldy < a.n || (has_b && a.ldb < a.n)) {
        why = "the row strides must be at least n";
    } else if (((const void *) a.y == (const void *) a.a && a.ldy != a.lda) ||
               (has_b && (const void *) a.y == (const void *) a.b && a.ldy != a.ldb)) {
        why = "in place (y == a or y == b) needs the same row stride";
    }
    if (!why.empty()) {
        throw q4::error("elem: " + why + " (op " + std::to_string(a.op) + ", rows " + std::to_string(a.rows) + ", n " +
                        std::to_string(a.n) + ")");
    }
}

#endif  // !__METAL_VERSION__

constexpr int q4k_steer_nt = 64;  // the work-group size of the projection (rule R4): 4 rows a work-group
#if !defined(__METAL_VERSION__)

inline unsigned q4a_steer_groups(const q4a_steer & a) {
    return (unsigned) (((int64_t) a.rows + q4k_steer_nt / 16 - 1) / (q4k_steer_nt / 16));
}

// the checks of a projection, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_steer(const q4a_steer & a) {
    std::string why;
    if (a.rows < 0 || a.n < 0) {
        why = "rows and n must not be negative";
    } else if (a.rows == 0 || a.n == 0 || a.scale == 0.0f) {
        return;
    } else if (a.y == nullptr || a.dir == nullptr) {
        why = "missing the rows or the direction";
    } else if (a.ldy < a.n) {
        why = "the row stride must be at least n";
    } else if (!(a.scale == a.scale)) {
        why = "the scale is NaN";
    }
    if (!why.empty()) {
        throw q4::error("steer: " + why + " (rows " + std::to_string(a.rows) + ", n " + std::to_string(a.n) + ")");
    }
}

// the launchers (gpu/q4g_elem.cu for CUDA, HIP and the emulation; sycl/q4s_elem.cpp for SYCL): queued on the stream,
// a bad argument throws q4::error before anything is queued; nothing is queued for zero rows, zero values or scale 0
#if defined(Q4_GPU_SYCL)
void q4s_elem(sycl::queue & q, const q4a_elem & a);
void q4s_steer(sycl::queue & q, const q4a_steer & a);
void q4s_elem_check(sycl::queue & q);  // at context creation (rule R4): every instance (q4k_steer too) runs NT items
#else
void q4g_elem(q4g_stream_t s, const q4a_elem & a);
void q4g_steer(q4g_stream_t s, const q4a_steer & a);
void q4g_elem_check();  // at context creation (rule R4): every instance (q4k_steer too) runs NT threads here
#endif
#endif  // !__METAL_VERSION__
