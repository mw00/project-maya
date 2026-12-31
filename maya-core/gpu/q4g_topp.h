// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_topp.h - Host-safe descriptor and launcher declarations for the exact GPU
// nucleus / top-p sampler (F31). Free of vendor types so plain C++ callers
// (q4_dev.h, q4_sampler.cpp, backend_abi.h, tests) can include it directly.
//
// Exact mathematical contract matches maya-core/q4_sampler.cpp:
//   - Greedy when temperature <= 0.0f (largest finite logit, lowest id on ties;
//     +inf clamped to FLT_MAX; -inf and NaN excluded; returns -1 if none valid).
//   - Sampled chain order: top_k -> top_p (temperature 1, Q40 integer weights) ->
//     min_p (temperature 1, Q40 integer weights) -> temperature scaling ->
//     deterministic CDF draw in ascending token id order using mulhi64(rng_u64, wsum).
//   - At least 1 valid token is always preserved when any valid logit exists.

#pragma once

#include <cmath>
#include <cstdint>

struct q4a_topp {
    const float * logits      = nullptr;  // device pointer [n_vocab]
    int32_t *     out_token   = nullptr;  // device pointer [1]
    int32_t       n_vocab     = 0;        // 1 .. 2^23
    int32_t       top_k       = 0;        // <= 0 or >= n_vocab: off
    float         temperature = 0.0f;     // <= 0: greedy; +inf: uniform over survivors
    float         top_p       = 1.0f;     // >= 1: off; <= 0: best token only
    float         min_p       = 0.0f;     // <= 0: off; > 1: best token only
    uint32_t      flags       = 0u;       // reserved (must be 0)
    uint64_t      rng_u64     = 0u;       // 64-bit uniform draw bits (floor(u * 2^64))
};

// Converts a uniform variate u in [0, 1) into the exact 64-bit integer representation
// used by mulhi64(rng_u64, wsum) in q4_sampler.cpp and q4k_topp.h.
inline uint64_t q4_topp_rng_from_uniform(double u) {
    if (!(u > 0.0)) {
        return 0ull;
    }
    if (u >= 1.0) {
        return UINT64_MAX;
    }
    const double   scaled = u * 4294967296.0;
    const double   hi_d   = std::floor(scaled);
    const uint64_t hi     = static_cast<uint64_t>(hi_d);
    const double   rem    = scaled - hi_d;
    const uint64_t lo     = static_cast<uint64_t>(std::floor(rem * 4294967296.0));
    return (hi << 32) | (lo & 0xffffffffull);
}

// Launch-time resource check (rule R4) and GPU launcher (implemented in q4g_topp.cu).
// `stream` is an opaque cudaStream_t / hipStream_t (nullptr = default stream).
void q4g_topp_check();
bool q4g_topp_sample(void * stream, const q4a_topp & a);
