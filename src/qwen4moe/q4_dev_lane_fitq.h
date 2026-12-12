// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// q4_dev_lane_fitq.h - the CPU lane of the GPU backend for FITQ routed experts (docs/qwen4moe/GPU_DESIGN.md 6.2).
//
// A GPU backend that does not hold a routed expert in VRAM may read it from host memory through the bus, or have the
// host compute it. This is the host side for a FITQ expert, in the arithmetic of the GPU's FAST path
// (gpu/q4k_fitq_rot_a8.h and the integer kernels behind gpu/q4g_fitq.cu, sycl/q4s_fitq.cpp), so that the down rows
// d_r it writes have the bits the device writes for the same slot and a step's result does not depend on which side
// computed an expert:
//
//   1. the input row is sign-flipped, rotated (Walsh-Hadamard over blocks of rot_in, the butterflies in increasing
//      stride, one multiplication by 1/sqrt(rot_in) at the end) and rounded to int8 with one scale for the row:
//      amax = max |v|, q = clamp(rint(v * (127 / amax)), -127, 127), scale = amax * (1 / 127), xsum = sum q;
//   2. every stored row's product is an exact int32: dot = sum_c (w[r][c] - 128) * q[c] (the CPU strip kernels of
//      cpu/q4_cpu_kernels.h give sum_c w * q; 128 * xsum is taken off here);
//   3. v[r] = ((float) dot - (centre - 128) * (float) xsum) * ((unit * scale) * s_row[r]), then the inverse output
//      rotation over blocks of rot_out (same butterfly order, one multiplication by 1/sqrt(rot_out)) and the output
//      signs;
//   4. between the two products a_i = silu(gate_i) * up_i with q4x_silu (q4_exact.h), as gpu/q4k_fitq_canon.h's
//      q4k_fitq_moe_swiglu.
//
// Only additions, subtractions and single multiplications of floats occur (no fused multiply-add: the engine is built
// with contraction off on every side), and the sums are integers, so the bits do not depend on the order of the
// work, on the thread count or on the CPU's vector width. The exact (--repeatable) path never comes here: it keeps
// q4_dev_lane.h's canonical arithmetic.
//
// Host code (q4_core), C++17. No device type appears here.

#pragma once

#include "gpu/q4a_mm.h"  // q4_fitq_slice_desc

#include <cstdint>
#include <string>

#include <functional>
#include <memory>

// The lane's worker threads. A decode step asks for short bursts of work a fraction of a millisecond apart (a few
// per MoE layer), which a pool that sleeps between jobs answers too late. A worker here that has just finished keeps
// looking for the next burst for about as long as the bursts have lately been apart (never longer than the gap this
// run has measured between them, so an idle engine has every worker asleep), then sleeps until it is woken.
// run() calls fn(i) once for every i in [0, n), on the calling thread and the workers, and returns when all are
// done; fn must not call run() on the same pool. An exception thrown by fn is rethrown by run() (the first one).
class q4_lane_pool {
  public:
    // n_threads counts the calling thread; 0: the physical cores the system reports for this process
    explicit q4_lane_pool(int n_threads = 0);
    ~q4_lane_pool();
    q4_lane_pool(const q4_lane_pool &)             = delete;
    q4_lane_pool & operator=(const q4_lane_pool &) = delete;

    int  size() const;      // threads that take work, the calling thread included
    int  max_size() const;  // threads it has
    void set_active(int n); // from now on only n of them take work (1 .. max_size(); between jobs only)
    void run(int64_t n, const std::function<void(int64_t)> & fn);

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// One FITQ matrix of one expert on the host: its slice descriptor (every pointer a host pointer) and the base of the
// expert's span (out_signs | s_row | streams, at the descriptor's offsets).
struct q4_lane_fitq_mat {
    q4_fitq_slice_desc d;
    const uint8_t *    base = nullptr;
    int32_t            n_in = 0, n_out = 0;
};

// Empty when the lane computes this matrix, else why not (a null span, a shape that is not whole 16x16 tiles, an
// output rotation between 2 and 8, a code the format does not have, a rotation that does not divide the width).
std::string q4_lane_fitq_check(const q4_lane_fitq_mat & m);

// One slot of a step: an expert (its merged gate_up: rows [0, n_ff) gate, rows [n_ff, 2 n_ff) up; its down), the
// input row x[0 .. gate_up.n_in) and where its down row d[0 .. down.n_out) goes.
struct q4_lane_fitq_slot {
    q4_lane_fitq_mat gate_up, down;
    const float *    x = nullptr;
    float *          d = nullptr;
};

// Computes every slot. Slots of the same expert (the same gate_up.base) decode its weights once. The pool, when
// there is one, takes blocks of output rows; no value is reduced across threads. Throws q4::error for a slot
// q4_lane_fitq_check refuses, for a null row, or for a gate_up that does not have 2 * down.n_in rows.
void q4_lane_fitq_slots(const q4_lane_fitq_slot * slots, int32_t n, q4_lane_pool * pool);

// The CPU kernels the lane's integer sums go through, one token ("avx2", "avx512+vnni", ...): part of the key under
// which a PC's CPU-or-card measurement is kept, so that other kernels measure again.
std::string q4_lane_fitq_kernels();

// The rounded input row of step 1 above, for the tests: q[0 .. K) int8, its scale and its sum.
void q4_lane_fitq_quant(const q4_fitq_slice_desc & d, const float * x, int32_t K, int8_t * q, float & scale,
                        int32_t & xsum);
