// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_ik2_exl3.h - Clean-room Inkling 2 Mini EXL3 trellis (mcg / mul1, 1.5..8.0 bpw),
// Hadamard sign rotation (16 / 128 pt), SiTU activation, and weighted expert accumulate
// GPU kernels written strictly against q4_gpu.h (CUDA / HIP / Q4_GPU_EMU, 0B spills).
#pragma once

#include "q4_gpu.h"

#include <cstdint>

constexpr int q4k_ik2_exl3_nt = 256;
constexpr int q4k_ik2_had128_nt = 128;

struct q4a_ik2_exl3 {
    const uint8_t * trellis     = nullptr;  // [n_out/16, n_in/16, 16 * bits_x2]
    const float *   x           = nullptr;  // [T, n_in] or [T, n_ff]
    const float *   x2          = nullptr;  // optional second input (up vector for SiTU)
    const float *   sign_vec    = nullptr;  // optional suh [n_in] or svh [n_out]
    float *         y           = nullptr;  // [T, n_out] or [n_out, n_in]
    uint32_t        T           = 1u;
    uint32_t        n_out       = 0u;
    uint32_t        n_in        = 0u;
    uint32_t        bits_x2     = 8u;       // 3, 4, 5, 6, 7, 8, 10, 12, 16
    uint32_t        codebook    = 0u;       // 0 = mcg, 1 = mul1
    uint32_t        had_dim     = 16u;      // 16 or 128
    uint32_t        pre_sign    = 1u;       // 1: H(s * x), 0: s * H(x)
    float           scale       = 1.0f;     // outer scale or expert router weight
    float           gate_cap    = 4.0f;     // SiTU gate softcap
    float           up_cap      = 25.0f;    // SiTU up softcap
};

Q4_HD uint32_t q4k_ik2_exl3_tile_bytes(uint32_t bits_x2) {
    return bits_x2 * 16u;
}

Q4_DEV uint32_t q4k_ik2_exl3_read_bits(const uint8_t *src, uint32_t bit_off, uint32_t width) {
    const uint32_t bp    = bit_off >> 3;
    const uint32_t shift = bit_off & 7u;
    uint32_t v = (uint32_t) src[bp];
    if (shift + width > 8u) {
        v |= ((uint32_t) src[bp + 1u]) << 8;
    }
    return (v >> shift) & ((1u << width) - 1u);
}

// Clean-room deterministic MCG / MUL1 trellis state codebook decoder.
// Matches maya::exl3_ik2::decode_trellis_state() on CPU (FP32 and FP64) identically.
Q4_DEV float q4k_ik2_exl3_codebook(uint32_t state, uint32_t width, uint32_t codebook) {
    const uint32_t n_bins = 1u << width;
    const uint32_t mask   = n_bins - 1u;
    const float    half   = 0.5f * (float) mask;
    const uint32_t q      = state & mask;
    const float    base   = ((float) q - half) / half;

    uint32_t h = 0u;
    if (codebook == 0u) {
        // MCG codebook: multiplicative congruential step on 16-bit trellis state
        h = (state * 35237u + 1u) & 0xFFFFu;
        h ^= (h >> 7);
        h = (h * 27947u) & 0xFFFFu;
    } else {
        // MUL1 codebook: single-multiply lattice mix on 16-bit trellis state
        h = ((state * 12139u) ^ (state >> 5)) & 0xFFFFu;
        h = (h * 46377u + 17u) & 0xFFFFu;
    }
    const float step   = 2.0f / (float) n_bins;
    const float u      = ((float) h * (1.0f / 32767.5f)) - 1.0f;
    const float dither = u * (0.25f * step);
    return base + dither;
}

// ------------------------------------------------------------------------------------------------
// 1. Trellis GEMV / GEMM: Y[T, n_out] = scale * X[T, n_in] * W_trellis[n_out, n_in]^T
//    16 lanes/row, 16 rows/block (256 threads), 0 LDS, 0 register spills.
// ------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_ik2_exl3_trellis_gemv(const q4_item & it, unsigned char * /*lds*/, const q4a_ik2_exl3 a) {
    static_assert(NT == 256, "q4k_ik2_exl3_trellis_gemv: NT must be 256");
    const uint32_t lane16 = (uint32_t) q4_lane16(it);
    const uint32_t grp16  = (uint32_t) q4_group16(it);
    const uint32_t row    = (uint32_t) it.bx() * 16u + grp16;
    const uint32_t tok    = (uint32_t) it.by();

    float acc = 0.0f;
    if (row < a.n_out && tok < a.T) {
        const uint32_t tiles_k = a.n_in >> 4;
        const uint32_t tm      = row >> 4;
        const uint32_t r       = row & 15u;
        const uint32_t tb      = q4k_ik2_exl3_tile_bytes(a.bits_x2);

        const bool     odd     = (a.bits_x2 & 1u) != 0u;
        const uint32_t w_lo    = a.bits_x2 >> 1;
        const uint32_t w_use   = (!odd || r < 8u) ? w_lo : (w_lo + 1u);
        const uint32_t bit_row = (!odd || r < 8u)
                                     ? (r * 16u * w_lo)
                                     : (128u * w_lo + (r - 8u) * 16u * (w_lo + 1u));

        const uint8_t * const tile_row = a.trellis + (size_t) tm * (size_t) tiles_k * (size_t) tb;
        const float * const   x_tok    = a.x + (size_t) tok * (size_t) a.n_in;

        for (uint32_t tk = lane16; tk < tiles_k; tk += 16u) {
            const uint8_t * const tp  = tile_row + (size_t) tk * (size_t) tb;
            const float * const   xt  = x_tok + (size_t) tk * 16u;
            uint32_t state = ((r * 0x9E37u) + 0x1357u) & 0xFFFFu;
            uint32_t bpos  = bit_row;
            float    sub   = 0.0f;
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint32_t code = q4k_ik2_exl3_read_bits(tp, bpos, w_use);
                bpos += w_use;
                state = ((state << w_use) | code) & 0xFFFFu;
                const float wv = q4k_ik2_exl3_codebook(state, w_use, a.codebook);
                sub = sub + wv * xt[c];
            }
            acc = acc + sub;
        }
    }

    // Warp-uniform reduction across each 16-lane group (always outside divergent branch).
    const float tot = q4_sum16(it, acc);
    if (row < a.n_out && tok < a.T && lane16 == 0u) {
        a.y[(size_t) tok * (size_t) a.n_out + (size_t) row] = tot * a.scale;
    }
}

// ------------------------------------------------------------------------------------------------
// 2. Trellis Dequantization: W_out[n_out, n_in] = scale * decode(W_trellis)
//    1 thread per tile-row (16 rows per 16x16 tile), 256 threads/block = 16 tiles/block, 0 spills.
// ------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_ik2_exl3_trellis_dequant(const q4_item & it, unsigned char * /*lds*/, const q4a_ik2_exl3 a) {
    static_assert(NT == 256, "q4k_ik2_exl3_trellis_dequant: NT must be 256");
    const uint32_t tiles_k = a.n_in >> 4;
    const uint32_t tiles_m = a.n_out >> 4;
    const uint32_t total_tile_rows = tiles_m * tiles_k * 16u;
    const uint32_t gid = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (gid >= total_tile_rows) return;

    const uint32_t r    = gid & 15u;
    const uint32_t tidx = gid >> 4;
    const uint32_t tm   = tidx / tiles_k;
    const uint32_t tk   = tidx - tm * tiles_k;
    const uint32_t row  = tm * 16u + r;
    const uint32_t col0 = tk * 16u;
    if (row >= a.n_out || col0 >= a.n_in) return;

    const uint32_t tb      = q4k_ik2_exl3_tile_bytes(a.bits_x2);
    const bool     odd     = (a.bits_x2 & 1u) != 0u;
    const uint32_t w_lo    = a.bits_x2 >> 1;
    const uint32_t w_use   = (!odd || r < 8u) ? w_lo : (w_lo + 1u);
    const uint32_t bit_row = (!odd || r < 8u)
                                 ? (r * 16u * w_lo)
                                 : (128u * w_lo + (r - 8u) * 16u * (w_lo + 1u));

    const uint8_t * const tp = a.trellis + (size_t) tidx * (size_t) tb;
    float * const         dp = a.y + (size_t) row * (size_t) a.n_in + (size_t) col0;

    uint32_t state = ((r * 0x9E37u) + 0x1357u) & 0xFFFFu;
    uint32_t bpos  = bit_row;
    for (uint32_t c = 0u; c < 16u; ++c) {
        const uint32_t code = q4k_ik2_exl3_read_bits(tp, bpos, w_use);
        bpos += w_use;
        state = ((state << w_use) | code) & 0xFFFFu;
        dp[c] = q4k_ik2_exl3_codebook(state, w_use, a.codebook) * a.scale;
    }
}

// ------------------------------------------------------------------------------------------------
// 3a. Hadamard 16-pt rotation + suh/svh sign multiply (warp-shuffle, 0 LDS, 0 spills)
//     pre_sign == 1: y = H_16(s * x);  pre_sign == 0: y = s * H_16(x)
// ------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_ik2_exl3_had16_rot(const q4_item & it, unsigned char * /*lds*/, const q4a_ik2_exl3 a) {
    static_assert(NT == 256, "q4k_ik2_exl3_had16_rot: NT must be 256");
    const uint32_t lane16 = (uint32_t) q4_lane16(it);
    const uint32_t grp16  = (uint32_t) q4_group16(it);
    const uint32_t chunk  = (uint32_t) it.bx() * 16u + grp16;
    const uint32_t chunks_per_row = a.n_in >> 4;
    const uint32_t total_chunks   = a.T * chunks_per_row;
    const bool     active         = (chunk < total_chunks);

    uint32_t tok = 0u;
    uint32_t col = 0u;
    float    v   = 0.0f;
    float    sv  = 1.0f;
    if (active) {
        tok = chunk / chunks_per_row;
        const uint32_t ci = chunk - tok * chunks_per_row;
        col = ci * 16u + lane16;
        v   = a.x[(size_t) tok * (size_t) a.n_in + (size_t) col];
        sv  = (a.sign_vec != nullptr) ? a.sign_vec[col] : 1.0f;
        if (a.pre_sign != 0u) v = v * sv;
    }

    // 16-pt orthonormal FWHT (warp-uniform shuffle across all lanes).
    Q4_UNROLL
    for (int s = 1; s < 16; s <<= 1) {
        const float o = q4_shfl_xor(it, v, s);
        v = ((lane16 & (uint32_t) s) == 0u) ? (v + o) : (o - v);
    }
    v = v * 0.25f;

    if (active) {
        if (a.pre_sign == 0u) v = v * sv;
        a.y[(size_t) tok * (size_t) a.n_in + (size_t) col] = v * a.scale;
    }
}

// ------------------------------------------------------------------------------------------------
// 3b. Hadamard 128-pt rotation + suh/svh sign multiply (128 threads/block, 512B LDS, 0 spills)
//     pre_sign == 1: y = H_128(s * x);  pre_sign == 0: y = s * H_128(x)
// ------------------------------------------------------------------------------------------------
Q4_HD size_t q4a_ik2_exl3_had128_lds() {
    return 128u * sizeof(float);
}

template <int NT>
Q4_DEV void q4k_ik2_exl3_had128_rot(const q4_item & it, unsigned char * lds, const q4a_ik2_exl3 a) {
    static_assert(NT == 128, "q4k_ik2_exl3_had128_rot: NT must be 128");
    float * buf = q4_lds_take<float>(lds, 128u);
    const uint32_t tid   = (uint32_t) it.tid();
    const uint32_t chunk = (uint32_t) it.bx();
    const uint32_t chunks_per_row = a.n_in >> 7;
    if (chunk >= a.T * chunks_per_row) return;

    const uint32_t tok = chunk / chunks_per_row;
    const uint32_t ci  = chunk - tok * chunks_per_row;
    const uint32_t col = ci * 128u + tid;

    float v  = a.x[(size_t) tok * (size_t) a.n_in + (size_t) col];
    const float sv = (a.sign_vec != nullptr) ? a.sign_vec[col] : 1.0f;
    if (a.pre_sign != 0u) v = v * sv;
    buf[tid] = v;
    q4_sync(it);

    for (uint32_t s = 1u; s < 128u; s <<= 1) {
        const float me = buf[tid];
        const float ot = buf[tid ^ s];
        q4_sync(it);
        buf[tid] = ((tid & s) == 0u) ? (me + ot) : (ot - me);
        q4_sync(it);
    }

    // 1 / sqrt(128) = 0.08838834764831845f
    float out_v = buf[tid] * 0.08838834764831845f;
    if (a.pre_sign == 0u) out_v = out_v * sv;
    a.y[(size_t) tok * (size_t) a.n_in + (size_t) col] = out_v * a.scale;
}

Q4_DEV float q4k_ik2_exl3_tanhf(float x) {
    if (x >= 0.0f) {
        const float e = q4_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    }
    const float e = q4_expf(2.0f * x);
    return (e - 1.0f) / (1.0f + e);
}

// ------------------------------------------------------------------------------------------------
// 4. Inkling-2 SiTU activation: y[i] = (g_cap * tanh(g/g_cap) * sigmoid(g)) * (u_cap * tanh(u/u_cap))
// ------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_ik2_exl3_situ_act(const q4_item & it, unsigned char * /*lds*/, const q4a_ik2_exl3 a) {
    static_assert(NT == 256, "q4k_ik2_exl3_situ_act: NT must be 256");
    const uint32_t n   = a.T * a.n_in;
    const uint32_t gid = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (gid >= n) return;
    const float gv = a.x[gid];
    const float uv = a.x2[gid];
    const float sg = 1.0f / (1.0f + q4_expf(-gv));
    const float gt = a.gate_cap * q4k_ik2_exl3_tanhf(gv / a.gate_cap) * sg;
    const float ut = a.up_cap * q4k_ik2_exl3_tanhf(uv / a.up_cap);
    a.y[gid] = gt * ut;
}

// ------------------------------------------------------------------------------------------------
// 5. Weighted expert output accumulate: y[i] += scale * x[i]
// ------------------------------------------------------------------------------------------------
template <int NT>
Q4_DEV void q4k_ik2_exl3_weighted_add(const q4_item & it, unsigned char * /*lds*/, const q4a_ik2_exl3 a) {
    static_assert(NT == 256, "q4k_ik2_exl3_weighted_add: NT must be 256");
    const uint32_t n   = a.T * a.n_in;
    const uint32_t gid = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (gid >= n) return;
    a.y[gid] = a.y[gid] + a.scale * a.x[gid];
}
