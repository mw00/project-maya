// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// q4_metal.h - the Metal half of the portability layer (gpu/q4_gpu.h includes it when __METAL_VERSION__ is defined),
// the twin of sycl/q4_sycl.h: the work-item, the sub-group width, the entry-point macros and the C math names the
// bodies use. Metal Shading Language only: the Metal compiler reads it, never the host compiler.
//   - Metal Shading Language 4.1 (macOS 27) or newer: pointers and references need no address space there (they are
//     generic), so the kernel bodies compile as written for CUDA, HIP and SYCL.
//   - Apple GPUs of family Apple7 and newer (M1 and later) run SIMD-groups of 32 threads; the backend checks
//     threadExecutionWidth == 32 for every pipeline it makes, so Q4_WARP is 32 here.
//   - The entry points (metal/q4m_*.metal) read the built-in indices from their attributes and make a q4_item of
//     them; the bodies see the same accessors as under CUDA, HIP and SYCL.
//   - The library is compiled with MTLMathModeSafe and precise math functions (no reassociation, IEEE NaN and
//     infinity handling) and with `#pragma METAL fp contract(off)` below: the safe mode alone still fuses a*b + c into
//     an FMA (measured on the M4 Max: 1 + 2^-23 times 1 - 2^-23, minus 1, gives -2^-46 without the pragma and 0 with
//     it), and the canonical bodies round every product and sum on its own (kernel rule R8; q4x_fma where a fused
//     step is meant). Division and square root are correctly rounded, with subnormal inputs and results flushed to
//     zero (measured: tests/qwen4moe/metal/test_selftest_metal.cpp).
#pragma once

#if !defined(__METAL_VERSION__)
#    error "q4_metal.h is Metal Shading Language: compile it with the Metal compiler (gpu/q4_gpu.h includes it)"
#endif
#if __METAL_VERSION__ < 410
#    error "the qwen4moe Metal kernels need Metal Shading Language 4.1 (macOS 27): generic pointers and references"
#endif

#include <metal_stdlib>

// no contraction of a*b + c anywhere in the library (see above)
#pragma METAL fp contract(off)

#define Q4_METAL_SG 32

// The C limits the shared headers use (<cstdint> and <cmath> are the host compilers'; metal_flatten.py drops them)
#if !defined(UINT64_MAX)
#    define UINT64_MAX 0xffffffffffffffffull
#endif
#if !defined(INT32_MIN)
#    define INT32_MIN (-2147483647 - 1)
#endif
#if !defined(INT32_MAX)
#    define INT32_MAX 2147483647
#endif
#if !defined(UINT32_MAX)
#    define UINT32_MAX 0xffffffffu
#endif

// The calling thread of a kernel body: its indices, copied from the entry point's attributes.
struct q4_item {
    uint t, n;        // thread in its 1-D work-group, and NT
    uint x, y, z;     // work-group in the grid
    uint gx, gy, gz;  // grid size in work-groups

    int tid() const { return (int) t; }
    int nt() const { return (int) n; }
    int bx() const { return (int) x; }
    int by() const { return (int) y; }
    int bz() const { return (int) z; }
    int nbx() const { return (int) gx; }
    int nby() const { return (int) gy; }
    int nbz() const { return (int) gz; }
};

// The entry point's attributes, and the q4_item made of them:
//   kernel void q4m_x(..., Q4M_ITEM_ARGS) { q4k_x<NT>(Q4M_ITEM, ...); }
#define Q4M_ITEM_ARGS                                                                                  \
    uint q4m_t_ [[thread_index_in_threadgroup]], uint3 q4m_tg_ [[threadgroup_position_in_grid]],       \
        uint3 q4m_ng_ [[threadgroups_per_grid]], uint3 q4m_tpg_ [[threads_per_threadgroup]]
#define Q4M_ITEM (q4_item{ q4m_t_, q4m_tpg_.x, q4m_tg_.x, q4m_tg_.y, q4m_tg_.z, q4m_ng_.x, q4m_ng_.y, q4m_ng_.z })

// An entry point: a kernel of at most NT threads per work-group named NAME, whose argument struct ARGS (a q4a_* struct,
// set with setBytes at buffer index 0) is read in place, and whose group-local memory is at threadgroup index 0. The
// body is called as BODY(it, lds, a); BODY may hold template arguments. The struct arrives as bytes: a struct with a
// table of pointers (q4_wdesc::experts) is no valid buffer type, but a generic reference to it is.
//   Q4M_ENTRY(q4m_norm, q4k_norm_nt, q4a_norm, q4k_norm<q4k_norm_nt>)
#define Q4M_ENTRY(NAME, NT, ARGS, ...)                                                                        \
    [[kernel, max_total_threads_per_threadgroup(NT)]] void NAME(                                               \
        device const uchar * q4m_args_ [[buffer(0)]], threadgroup unsigned char * q4m_lds_ [[threadgroup(0)]], \
        Q4M_ITEM_ARGS) {                                                                                      \
        __VA_ARGS__(Q4M_ITEM, q4m_lds_, *reinterpret_cast<const device ARGS *>(q4m_args_));                   \
    }
// The same for a body that takes no group-local memory: BODY(it, a).
#define Q4M_ENTRY_NOLDS(NAME, NT, ARGS, ...)                                                                  \
    [[kernel, max_total_threads_per_threadgroup(NT)]] void NAME(device const uchar * q4m_args_ [[buffer(0)]],  \
                                                                Q4M_ITEM_ARGS) {                              \
        __VA_ARGS__(Q4M_ITEM, *reinterpret_cast<const device ARGS *>(q4m_args_));                             \
    }

// The C names of the math the bodies call (fmaxf, fminf, fabsf). Metal's are overloaded and in namespace metal.
inline float fmaxf(float a, float b) {
    return metal::fmax(a, b);
}
inline float fminf(float a, float b) {
    return metal::fmin(a, b);
}
inline float fabsf(float a) {
    return metal::fabs(a);
}
