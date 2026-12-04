// Project Maya - qwen4moe
//
// q4k_elem.h - the elementwise kernels (docs/qwen4moe/GPU_DESIGN.md 4.7 q4k_swiglu and the other elementwise ops of
// q4_dev_ops::elem; row G5 of section 8). The arguments are gpu/q4a_norm.h's q4a_elem.
//
//   q4k_elem_op<OP>(a, b, alpha)          one value: the q4_elem_* operation OP
//   q4k_elem<NT = 256, OP>(it, lds, a)    a thread per value of a row, grid (ceil(n / NT), min(rows, 65535)); the
//                                         work-groups of one y walk the rows r = by, by + nby, ...
//
// Numerics: one rounding per operation as written (no FMA), silu and sigmoid are q4x_silu and q4x_sigmoid
// (q4_exact.h): the same bits on every backend and as the CPU twin q4c_elem (tests/qwen4moe/gpu/q4c_norm.h, class B).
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

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_elem.cu, sycl/q4s_elem.cpp)

constexpr int q4k_elem_nt = 256;  // the work-group size of every elementwise launch (rule R4)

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

// the launchers (gpu/q4g_elem.cu for CUDA, HIP and the emulation; sycl/q4s_elem.cpp for SYCL): queued on the stream,
// a bad argument throws q4::error before anything is queued
#if defined(Q4_GPU_SYCL)
void q4s_elem(sycl::queue & q, const q4a_elem & a);
void q4s_elem_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
void q4g_elem(q4g_stream_t s, const q4a_elem & a);
void q4g_elem_check();  // at context creation (rule R4): every instance runs NT threads on the current device
#endif
