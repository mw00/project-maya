// x3cpu.h - EXL3 (exllamav3 trellis, K = 3 / k2 = 6, codebook mul1) routed experts on the CPU, AVX2 + FMA + F16C.
//
// A matrix part (what the engine stores per expert matrix) is [suh FP16 x k | svh FP16 x n | trellis], the trellis
// [k/16][n/16][96 bytes] (16x16 tiles, 256 3-bit steps, tail-biting, MSB-first in uint32 words).  y = H(H(x suh) W') svh
// with H the orthonormal 128-point Sylvester Hadamard per 128 values.  The trellis is decoded on the fly (never
// materialized); the codebook value is bit-exact with the GPU's FP16 FMA; the products and sums are F32 FMA.
#pragma once
#include <cstddef>
#include <cstdint>

/// Bytes of one matrix part (k inputs, n outputs).
inline size_t x3_part_bytes(int k, int n, int k2) {
    return 2 * (size_t) k + 2 * (size_t) n + (size_t) (k / 16) * (size_t) (n / 16) * 16u * (size_t) k2;
}

/// Thread pool size used by the calls below (workers persist; the caller's thread is one of them).  Call once
/// before use, or the first call creates n_threads - 1 workers.  0 / 1: single-threaded.
void x3_set_threads(int n_threads);

/// y[n] = matrix(part)(x[k]).  k, n multiples of 128; k2 must be 6.  Returns false if unsupported.
bool x3_matvec(const uint8_t* part, int k, int n, int k2, const float* x, float* y, int n_threads);

/// One routed expert: g = gate(x) sg, u = up(x) su, h = fp16(gcap tanh(g/gcap) sigmoid(g) ucap tanh(u/ucap)),
/// y = down(h).  gate/up: k = C, n = F; down: k = F, n = C.  y: C floats (overwritten).
bool x3_expert_forward(const uint8_t* gate_part, const uint8_t* up_part, const uint8_t* down_part, int C, int F,
                       int k2, const float* x, float sg, float su, float gcap, float ucap, float* y, int n_threads);

/// Several experts at once (all share the thread pool's parallel regions: one region for every gate/up, one for
/// every down).  parts[3 e + r], x[e], y[e], sg[e], su[e].
bool x3_experts_forward(int n_exp, const uint8_t* const* parts, int C, int F, int k2, const float* const* x,
                        const float* sg, const float* su, float gcap, float ucap, float* const* y, int n_threads);
