// Project Maya - Maya-Core
//
// q4a_hc.h - the argument structs of the hyper-connection kernels (docs/maya-core/GPU_DESIGN.md 4.6):
//   q4a_hc_mix      the stream mixer's last step: the hc gate rows of w_up against the low-rank projection, then the
//                   sigmoid-gated sum over the streams (q4k_hc_up_mix);
//   q4a_hc_combine  the scatter of a block's output back into the hc residual streams (q4k_hc_combine).
// Plain structs (pointers, integers, floats), passed by value as kernel arguments (SYCL captures, CUDA / HIP kernel
// parameters), at most 4 KB (rule R12). This header has no device code and includes no vendor header: the host
// compiler and every GPU compiler read it.
//
// The residual is FP32 [T][hc][n_embd] with stream s of token t at t*hc*n_embd + s*n_embd (the reference's layout,
// q4_ref.cpp:1745); the block output and the mixed stream input are [T][n_embd]. n_rank is the low rank R of the
// mixer (the reference's n_lo, the input width of w_up). The grouped norm that makes the mixer's input, and the
// down / inject projection that makes its low-rank input, are the norm family (G5, 4.4) and the GEMV / GEMM families
// (G3, G4; q4a_mm's q4_epi_scale_silu_lo epilogue): this package owns what design 4.6 gives it, the gate dots of
// w_up and the two elementwise steps around them.

#pragma once

#include "q4a_mm.h"  // q4_wdesc

#include <cstdint>

// The mixer (design 4.6 step 3): for every token t and element i,
//   gate_s = row s*n_embd + i of w_up . lo[t]        (the canonical dot of n_rank values, 16 lanes)
//   sum    = sum over s = 0, 1, ..., hc-1 of xn[t][s][i] * sigmoid(gate_s)      (mul, then add, in stream order)
//   mixed[t][i] = sum * (1/hc)
// The rows of w_up are the reference's [hc][n_embd] gate matrix (qwen4exp.cpp:394, q4_ref.cpp:916); stream s of
// element i is row s*n_embd + i, so a block of 16 outputs reads hc runs of 16 consecutive rows.
struct q4a_hc_mix {
    q4_wdesc      w_up;                // [hc][n_embd] rows of R = w_up.n_in values; w_up.scale after the dot
    const float * xn;  int32_t ldx;    // [T][hc*n_embd]: the grouped norm output (hc streams of n_embd)
    const float * lo;  int32_t ldl;    // [T][R]: the silu'd low-rank projection
    float *       mixed;  int32_t ldm; // [T][n_embd]: where the mixed stream input is written
    int32_t       T;                   // tokens (columns)
    int32_t       hc;                  // streams
    int32_t       n_embd;              // stream width E
};

// The scatter (design 4.6, hc_combine): for every token t, stream s and element i,
//   w = sigmoid(inject[t][s]) * 2
//   res[t][s][i] = blk[t][i] * w + res[t][s][i]                                    (mul, then add)
// A zero injection is a plain residual add (the head mixer has none: design 4.6). Read and written in place.
struct q4a_hc_combine {
    float *       res;    int32_t ldr;  // [T][hc*n_embd], in place
    const float * blk;    int32_t ldb;  // [T][n_embd]: the block's output (attention, GDN or FFN)
    const float * inject;               // [T][hc]: the injection the mixer left (hc_inject)
    int32_t       T;                    // tokens
    int32_t       hc;                   // streams
    int32_t       n_embd;               // stream width E
};

// The argument of the two q4_dev_ops families of this package (q4_dev.h declares q4a_hc): hc_up_mix reads mix,
// hc_combine reads combine.
struct q4a_hc {
    q4a_hc_mix     mix;
    q4a_hc_combine combine;
};
