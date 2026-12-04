// Project Maya - qwen4moe
//
// q4t_hash.h - the hashes of the exact functions (src/qwen4moe/q4_exact.h) that every backend reproduces: the host
// (tests/qwen4moe/test_exact.cpp), the CPU emulation and SYCL (tests/qwen4moe/gpu/test_layer.cpp) and, in Step 9,
// each GPU. Callable from host and device code (Q4X_HD), so it follows the kernel rules of q4_gpu.h (no 64-bit
// floating point, no library call); the golden values are in q4_test_util.h.
//
// Inputs: input i of N is the bit pattern i * 0x9E3779B1 (mod 2^32), spread over the whole range; N = 2^22 for the
// sample hashes, 2^32 (every float, the multiplier is odd) for the full ones. The N inputs are cut into 4096 parts;
// the hash of a part is FNV-1a over 32-bit words of its results (every NaN counted as 0x7fc00000, since payloads
// differ between devices), and the hash of a function is FNV-1a over its parts' hashes in order (low word, then high
// word), so 4096 work-items compute a function's hash in parallel.

#pragma once

#include "q4_exact.h"

#include <cstdint>

namespace q4t {

// FNV-1a over 32-bit words (one xor and one multiply per word)
Q4X_HD uint64_t fnv_word(uint64_t h, uint32_t w) {
    return (h ^ w) * 0x100000001b3ull;
}

constexpr uint64_t fnv_init = 0xcbf29ce484222325ull;

// the bits that a result contributes to a hash: every NaN counts as 0x7fc00000
Q4X_HD uint32_t hash_bits(float f) {
    const uint32_t u = q4x_u32(f);
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : u;
}

// input i of the exact-function tests
Q4X_HD uint32_t exact_input(uint64_t i) {
    return (uint32_t) i * 0x9E3779B1u;
}

constexpr int      exact_n_fn    = 6;  // expf, log1pf, sigmoid, silu, softplus, roundf
constexpr int      exact_parts   = 4096;
constexpr uint64_t exact_n_small = 1ull << 22;

// result j of input x: q4x_expf, q4x_log1pf, q4x_sigmoid, q4x_silu, q4x_softplus, q4x_roundf
Q4X_HD float exact_eval(int j, float x) {
    switch (j) {
        case 0: return q4x_expf(x);
        case 1: return q4x_log1pf(x);
        case 2: return q4x_sigmoid(x);
        case 3: return q4x_silu(x);
        case 4: return q4x_softplus(x);
        default: return q4x_roundf(x);
    }
}

// the hash of part p (inputs [p*N/parts, (p+1)*N/parts)) of function j
Q4X_HD uint64_t exact_part_hash(int j, uint64_t n, int p) {
    const uint64_t per = n / exact_parts;
    uint64_t       h   = fnv_init;
    for (uint64_t i = (uint64_t) p * per; i < (uint64_t) (p + 1) * per; ++i) {
        h = fnv_word(h, hash_bits(exact_eval(j, q4x_f32(exact_input(i)))));
    }
    return h;
}

// the hash of a function from its exact_parts part hashes
Q4X_HD uint64_t exact_combine(const uint64_t * part_hashes) {
    uint64_t h = fnv_init;
    for (int p = 0; p < exact_parts; ++p) {
        h = fnv_word(h, (uint32_t) part_hashes[p]);
        h = fnv_word(h, (uint32_t) (part_hashes[p] >> 32));
    }
    return h;
}

}  // namespace q4t
