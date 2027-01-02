// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_w34.h - single-source CUDA / HIP / emulation GPU kernels for Wave 3 & Wave 4 core blocks:
//   - SWA (sliding-window attention) + attention sinks + relative position bias + L2 clip (ops.swa_ext)
//   - Four-stream hyper-connection combine & mix (ops.hc_stream_ext)
//   - KV cache quantize / dequantize / signed Walsh-Hadamard rotate across all 8 maya_kv_format types (ops.kv_step_ext)
//   - KV ring streaming & spill-slot GPU pack / unpack (FP16 & FP8 E4M3+UE8M0)
//   - Paged FP8 / FP16 sliding-window & full attention GPU kernel (with sinks, relative bias, L2 clip)
//   - MXFP8 side-table fused GPU dequantization & optional gated residual add (pairs with q4g_ple_stager async H2D)
//   - NVFP4 (with optional per-tensor / per-expert scale) & wave32/RDNA-friendly IQ decode and GEMV kernel paths
//   - Multi-tap speculative drafter verification & scoring GPU kernel (exact argmax, non-finite guard, log-prob)
//   - Fused multi-tap drafter head forward & logit scoring GPU kernel (tap fuse, RMSNorm, SiLU proj, scoring)
//
// Portable across NVIDIA CUDA, AMD ROCm HIP (wave32 & wave64), and CPU emulation (warp 16/32/64).

#pragma once

#include "q4_gpu.h"
#include "q4a_ik2.h"
#include "q4k_decode.h"
#include "q4k_w12.h"
#include "../include/maya/core_blocks.h"
#include "../q4_gguf.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

// ----------------------------------------------------------------------------------------------------------------
// Shared device encoding / hashing helpers (bit-exact match to CPU side_table & kv_cache codecs)

Q4_DEV void q4w34_st16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
}

Q4_DEV void q4w34_st32(uint8_t * p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
    p[2] = (uint8_t) ((v >> 16) & 0xffu);
    p[3] = (uint8_t) ((v >> 24) & 0xffu);
}

Q4_DEV float q4w34_cosf(float x) {
#if defined(__METAL_VERSION__)
    return metal::precise::cos(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::cos(x);
#else
    return cosf(x);
#endif
}

Q4_DEV float q4w34_sinf(float x) {
#if defined(__METAL_VERSION__)
    return metal::precise::sin(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::sin(x);
#else
    return sinf(x);
#endif
}

Q4_DEV uint64_t q4w34_round_shift_even(uint64_t v, int shift) {
    if (shift <= 0) {
        return v;
    }
    if (shift >= 64) {
        return 0u;
    }
    const uint64_t half = ((uint64_t) 1u) << (shift - 1);
    const uint64_t mask = (((uint64_t) 1u) << shift) - 1u;
    const uint64_t rem  = v & mask;
    uint64_t       q    = v >> shift;
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
        ++q;
    }
    return q;
}

// IEEE FP32 -> FP16 round-to-nearest-even (bit-exact with side_table::float_to_half).
Q4_DEV uint16_t q4w34_f32_to_f16(float f) {
    const uint32_t x    = q4_as_u32(f);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint32_t exp  = (x >> 23) & 0xffu;
    const uint32_t man  = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (man != 0u) {
            return (uint16_t) (sign | 0x7e00u | ((man >> 13) & 0x1ffu));
        }
        return (uint16_t) (sign | 0x7c00u);
    }
    const int32_t  e = (int32_t) exp - 127;
    const uint64_t m = (uint64_t) (man | 0x800000u);
    if (e > 15) {
        return (uint16_t) (sign | 0x7c00u);
    }
    if (e >= -14) {
        uint64_t q  = q4w34_round_shift_even(m, 13);
        int32_t  he = e + 15;
        if (q == 0x800u) {
            q = 0x400u;
            ++he;
        }
        if (he >= 31) {
            return (uint16_t) (sign | 0x7c00u);
        }
        return (uint16_t) (sign | ((uint16_t) he << 10) | ((uint16_t) q & 0x3ffu));
    }
    const int s = -e - 1;
    if (s >= 32) {
        return sign;
    }
    const uint64_t q = q4w34_round_shift_even(m, s);
    if (q >= 0x400u) {
        return (uint16_t) (sign | 0x0400u);
    }
    return (uint16_t) (sign | (uint16_t) q);
}

// IEEE FP32 -> E4M3FN round-to-nearest-even via integer significand rounding (bit-exact with side_table::float_to_e4m3).
Q4_DEV uint8_t q4w34_f32_to_e4m3(float value) {
    const uint32_t bits     = q4_as_u32(value);
    const uint8_t  sign     = (uint8_t) ((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        return 0x7fu;  // NaN
    }
    if (abs_bits == 0u) {
        return sign;
    }
    if (abs_bits >= 0x43e00000u) {
        return (uint8_t) (sign | 0x7eu);  // clamp to +/- 448.0
    }
    const uint32_t exp = (abs_bits >> 23) & 0xffu;
    const uint32_t man = abs_bits & 0x7fffffu;
    if (exp < 121u) {
        // Subnormal E4M3 (< 2^-6): round_even(a * 2^9)
        if (exp == 0u) {
            return sign;
        }
        const int s = 141 - (int) exp;
        if (s >= 32) {
            return sign;
        }
        const uint32_t m    = man | 0x800000u;
        const uint32_t half = 1u << (s - 1);
        const uint32_t mask = (1u << s) - 1u;
        uint32_t       q    = m >> s;
        const uint32_t rem  = m & mask;
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q >= 8u) {
            return (uint8_t) (sign | 0x08u);
        }
        return (uint8_t) (sign | (uint8_t) q);
    }
    // Normal E4M3: unbiased in [-6, 8], shift 23-bit mantissa down to 3 bits (>> 20)
    int            unbiased = (int) exp - 127;
    uint32_t       q        = man >> 20;
    const uint32_t rem      = man & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u) != 0u)) {
        ++q;
    }
    if (q >= 8u) {
        q = 0u;
        ++unbiased;
    }
    const int biased = unbiased + 7;
    if (biased > 15 || (biased == 15 && q >= 7u)) {
        return (uint8_t) (sign | 0x7eu);
    }
    if (biased < 1) {
        return sign;
    }
    return (uint8_t) (sign | (uint8_t) ((uint32_t) biased << 3) | (uint8_t) q);
}

// Smallest UE8M0 exponent e in [0..254] with amax <= 448.0 * 2^(e - 127) (127 when amax <= 0).
Q4_DEV uint8_t q4w34_mxfp8_e8(float amax) {
    if (!(amax > 0.0f)) {
        return 127u;
    }
    const uint32_t ab  = q4_as_u32(amax) & 0x7fffffffu;
    const uint32_t exp = (ab >> 23) & 0xffu;
    const uint32_t man = ab & 0x7fffffu;
    if (exp == 0u) {
        return 0u;
    }
    if (exp == 0xffu) {
        return 254u;
    }
    // 448.0 * 2^(e - 127) = 1.75 * 2^(e - 119); 0.75 * 2^23 = 0x600000
    int e = (man <= 0x600000u) ? ((int) exp - 8) : ((int) exp - 7);
    if (e < 0) {
        e = 0;
    }
    if (e > 254) {
        e = 254;
    }
    return (uint8_t) e;
}

// Round-to-nearest-even into [-127, 127] for Q8_0 quantization.
Q4_DEV int8_t q4w34_round_even_i8(float x) {
    if (x != x) {
        return 0;
    }
    if (x >= 127.0f) {
        return 127;
    }
    if (x <= -127.0f) {
        return -127;
    }
    const int q = (int) q4_rintf(x);
    if (q > 127) {
        return 127;
    }
    if (q < -127) {
        return -127;
    }
    return (int8_t) q;
}

// E2M1 FP4 nearest-even encoder (bit-exact with side_table::fp4_encode).
Q4_DEV uint8_t q4w34_fp4_encode(float value) {
    const uint32_t bits     = q4_as_u32(value);
    const uint8_t  sign     = (bits & 0x80000000u) ? 0x8u : 0u;
    const float    a        = q4_fabsf(value);
    const float    vals[8]  = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t        best     = 0u;
    float          best_err = q4_fabsf(a - vals[0]);
    Q4_UNROLL
    for (uint8_t i = 1u; i < 8u; ++i) {
        const float err = q4_fabsf(a - vals[i]);
        if (err < best_err || (err == best_err && (i & 1u) == 0u && (best & 1u) != 0u)) {
            best     = i;
            best_err = err;
        }
    }
    return (uint8_t) (sign | best);
}

Q4_DEV uint32_t q4w34_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    x *= 3266489917u;
    x ^= x >> 16;
    return x;
}

Q4_DEV float q4w34_sign_of(uint32_t i, uint32_t seed) {
    return (q4w34_mix32((i + 1u) * 2654435761u + seed) >> 31) ? 1.0f : -1.0f;
}

Q4_HD bool q4w34_is_pow2(uint32_t v) {
    return v != 0u && (v & (v - 1u)) == 0u;
}

Q4_HD size_t q4w34_kv_row_bytes(uint32_t format, uint32_t values) {
    if (values == 0u) {
        return 0u;
    }
    switch (format) {
        case MAYA_KV_F32: return (size_t) values * 4u;
        case MAYA_KV_F16: return (size_t) values * 2u;
        case MAYA_KV_Q8: return (values % 32u == 0u) ? (size_t) (values / 32u) * 34u : 0u;
        case MAYA_KV_FP8:
        case MAYA_KV_MLA_FP8: return (values % 32u == 0u) ? (size_t) (values / 32u) * 33u : 0u;
        case MAYA_KV_FP4:
        case MAYA_KV_MLA_FP4: return (values % 16u == 0u) ? (size_t) (values / 16u) * 9u : 0u;
        case MAYA_KV_FP4_HADAMARD:
            return (values >= 16u && values <= 4096u && q4w34_is_pow2(values)) ? (size_t) (values / 16u) * 9u : 0u;
        default: return 0u;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 1. SWA (Sliding-Window Attention) + Attention Sinks + Relative Bias + L2 Clip (ops.swa_ext)

constexpr int q4k_swa_nt = 128;

Q4_HD size_t q4a_swa_lds(int32_t nt, uint32_t head_dim) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));     // q_buf
    b        = q4a_lds_step(b, (size_t) head_dim * sizeof(float));     // acc
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * 4u);       // red
    return b;
}

template <int NT>
Q4_DEV void q4k_swa_ext(const q4_item & it, unsigned char * lds, const maya_swa_desc d) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_swa_ext: NT multiple of 64");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const int      tid = it.tid();
    const uint32_t T   = d.tokens;
    const uint32_t H   = d.n_head;
    const uint32_t KVH = d.n_kv_head;
    const uint32_t D   = d.head_dim;
    const uint32_t W   = d.window;
    if (h >= H || t >= T) {
        return;
    }
    const uint32_t group = H / KVH;
    const uint32_t kvh   = h / group;

    float * const q_buf = q4_lds_take<float>(lds, (size_t) D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) D);
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * const q_src = d.q + ((size_t) t * H + h) * D;
    float               q_sq  = 0.0f;
    for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
        const float qv = q_src[i];
        q_buf[i]       = qv;
        acc[i]         = 0.0f;
        q_sq += qv * qv;
    }
    q4_sync(it);

    if (d.l2_clip > 0.0f) {
        const float q_norm = q4_sqrtf(q4_block_sum16<NT>(it, q_sq, red));
        if (q_norm > d.l2_clip) {
            const float qs = d.l2_clip / q_norm;
            for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
                q_buf[i] *= qs;
            }
            q4_sync(it);
        }
    }

    const float    scale    = d.scale > 0.0f ? d.scale : (1.0f / q4_sqrtf((float) D));
    const uint32_t lo       = (t + 1u > W) ? (t + 1u - W) : 0u;
    const uint32_t hi       = d.causal ? t : ((t + W - 1u < T - 1u) ? (t + W - 1u) : (T - 1u));
    const size_t   bias_row = (size_t) 2u * W + 1u;

    bool  has_m = false;
    float m     = 0.0f;
    float denom = 0.0f;

    // Fold attention sinks into (m, denom); sinks do not add to value accumulator.
    for (uint32_t s = 0u; s < d.n_sinks; ++s) {
        const float sk = d.sinks[(size_t) h * d.n_sinks + s];
        if (!has_m) {
            m     = sk;
            denom = 1.0f;
            has_m = true;
        } else if (sk > m) {
            denom = denom * q4x_expf(m - sk) + 1.0f;
            m     = sk;
        } else {
            denom += q4x_expf(sk - m);
        }
    }

    for (uint32_t j = lo; j <= hi; ++j) {
        const float * const k_src = d.k + ((size_t) j * KVH + kvh) * D;
        const float * const v_src = d.v + ((size_t) j * KVH + kvh) * D;
        float               dot_p = 0.0f;
        float               ksq_p = 0.0f;
        for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
            const float kv = k_src[i];
            dot_p += q_buf[i] * kv;
            if (d.l2_clip > 0.0f) {
                ksq_p += kv * kv;
            }
        }
        float dot = q4_block_sum16<NT>(it, dot_p, red);
        if (d.l2_clip > 0.0f) {
            const float kn = q4_sqrtf(q4_block_sum16<NT>(it, ksq_p, red));
            if (kn > d.l2_clip) {
                dot *= (d.l2_clip / kn);
            }
        }
        float score = dot * scale;
        if (d.rel_bias != nullptr) {
            const int64_t off = (int64_t) j - (int64_t) t + (int64_t) W;
            if (off >= 0 && off < (int64_t) bias_row) {
                score += d.rel_bias[(size_t) h * bias_row + (size_t) off];
            }
        }
        float alpha = 1.0f;
        float w     = 0.0f;
        if (!has_m) {
            m     = score;
            denom = 1.0f;
            has_m = true;
            alpha = 0.0f;
            w     = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            w     = 1.0f;
        } else {
            w = q4x_expf(score - m);
            denom += w;
        }
        for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
            acc[i] = acc[i] * alpha + w * v_src[i];
        }
        q4_sync(it);
    }

    float * const out_dst = d.out + ((size_t) t * H + h) * D;
    const float   inv_d   = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
        out_dst[i] = acc[i] * inv_d;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 2. Four-Stream Hyper-Connection Combine & Mix (ops.hc_stream_ext)

constexpr int q4k_hc_stream_nt = 256;

template <int NT>
Q4_DEV void q4k_hc_stream_ext(const q4_item & it, unsigned char * lds, const maya_hc_stream_desc d) {
    (void) lds;
    const uint32_t e = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint32_t E = d.n_embd;
    const uint32_t S = d.streams;
    if (e >= E) {
        return;
    }
    const float inv_s = 1.0f / (float) S;
    for (uint32_t r = (uint32_t) it.by(); r < d.rows; r += (uint32_t) it.nby()) {
        float in_v[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
        float out_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0u; s < S; ++s) {
            in_v[s] = d.res[((size_t) r * S + s) * E + e];
        }
        if (d.kind == MAYA_HC_STREAM_COMBINE) {
            for (uint32_t s = 0u; s < S; ++s) {
                out_v[s] = in_v[s];
            }
            if (d.write != nullptr) {
                out_v[d.target_stream] += d.write[(size_t) r * E + e];
            }
            for (uint32_t s = 0u; s < S; ++s) {
                d.out[((size_t) r * S + s) * E + e] = out_v[s];
            }
            if (d.mixed != nullptr) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < S; ++s) {
                    const float ws = (d.mix_weights != nullptr) ? d.mix_weights[(size_t) r * S + s] : inv_s;
                    acc += ws * out_v[s];
                }
                d.mixed[(size_t) r * E + e] = acc;
            }
        } else {
            for (uint32_t o = 0u; o < S; ++o) {
                float acc = 0.0f;
                for (uint32_t i = 0u; i < S; ++i) {
                    const float w = (d.mix_weights != nullptr)
                                        ? d.mix_weights[((size_t) r * S + o) * S + i]
                                        : (o == i ? 1.0f : 0.0f);
                    acc += w * in_v[i];
                }
                out_v[o] = acc;
            }
            if (d.write != nullptr) {
                out_v[d.target_stream] += d.write[(size_t) r * E + e];
            }
            for (uint32_t s = 0u; s < S; ++s) {
                d.out[((size_t) r * S + s) * E + e] = out_v[s];
            }
            if (d.mixed != nullptr) {
                float acc = 0.0f;
                for (uint32_t s = 0u; s < S; ++s) {
                    acc += out_v[s] * inv_s;
                }
                d.mixed[(size_t) r * E + e] = acc;
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 3. KV Step Quantize / Dequantize / Signed Walsh-Hadamard Rotate (ops.kv_step_ext)

constexpr int q4k_kv_step_nt = 256;

Q4_DEV void q4w34_encode_q8_block(const float * src32, uint8_t * dst34) {
    float amax = 0.0f;
    Q4_UNROLL
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float a = q4_fabsf(src32[i]);
        if (a > amax) {
            amax = a;
        }
    }
    const uint16_t hs = q4w34_f32_to_f16(amax / 127.0f);
    const float    d  = q4w_half_to_f32(hs);
    q4w34_st16(dst34, hs);
    for (uint32_t i = 0u; i < 32u; ++i) {
        const int8_t q = (d > 0.0f) ? q4w34_round_even_i8(src32[i] / d) : (int8_t) 0;
        dst34[2u + i]  = (uint8_t) q;
    }
}

Q4_DEV void q4w34_encode_mxfp8_block(const float * src32, uint8_t * dst33) {
    float amax = 0.0f;
    Q4_UNROLL
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float a = q4_fabsf(src32[i]);
        if (a > amax) {
            amax = a;
        }
    }
    const uint8_t e8 = q4w34_mxfp8_e8(amax);
    dst33[0]         = e8;
    const float inv_d = q4w_ue8m0_to_f32((uint8_t) (254u - e8));
    // Note: ue8m0(e8) = 2^(e8 - 127), so dividing by 2^(e8 - 127) is exact multiplication by 2^(127 - e8)
    // except at e8 == 0 where 2^127 is exact in FP32 and ue8m0(254) = 2^127.
    const float d = q4w_ue8m0_to_f32(e8);
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float scaled = (e8 >= 1u && e8 <= 253u) ? (src32[i] * inv_d) : (src32[i] / d);
        dst33[1u + i]      = q4w34_f32_to_e4m3(scaled);
    }
}

Q4_DEV void q4w34_encode_nvfp4_block(const float * src16, uint8_t * dst9) {
    float amax = 0.0f;
    Q4_UNROLL
    for (uint32_t i = 0u; i < 16u; ++i) {
        const float a = q4_fabsf(src16[i]);
        if (a > amax) {
            amax = a;
        }
    }
    uint8_t sbyte = q4w34_f32_to_e4m3(amax / 6.0f);
    if (sbyte == 0u || sbyte == 0x80u) {
        sbyte = (amax > 0.0f) ? 0x01u : 0u;
    }
    dst9[0]       = sbyte;
    const float d = q4w_e4m3_to_f32(sbyte);
    for (uint32_t p = 0u; p < 8u; ++p) {
        const uint8_t n0 = (d > 0.0f) ? q4w34_fp4_encode(src16[2u * p] / d) : 0u;
        const uint8_t n1 = (d > 0.0f) ? q4w34_fp4_encode(src16[2u * p + 1u] / d) : 0u;
        dst9[1u + p]     = (uint8_t) (n0 | (uint8_t) (n1 << 4));
    }
}

template <int NT>
Q4_DEV void q4w34_fwht_lds(const q4_item & it, float * buf, uint32_t n) {
    const uint32_t tid  = (uint32_t) it.tid();
    const uint32_t half = n >> 1;
    uint32_t       shift = 0u;
    for (uint32_t len = 1u; len < n; len <<= 1, ++shift) {
        const uint32_t mask = len - 1u;
        for (uint32_t p = tid; p < half; p += (uint32_t) NT) {
            const uint32_t blk  = p >> shift;
            const uint32_t j    = p & mask;
            const uint32_t idx0 = (blk << (shift + 1u)) | j;
            const uint32_t idx1 = idx0 | len;
            const float    a    = buf[idx0];
            const float    b    = buf[idx1];
            buf[idx0]           = a + b;
            buf[idx1]           = a - b;
        }
        q4_sync(it);
    }
    const float norm = 1.0f / q4_sqrtf((float) n);
    for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
        buf[i] *= norm;
    }
    q4_sync(it);
}

// Non-Hadamard KV encode / decode (any vector length).
template <int NT>
Q4_DEV void q4k_kv_step_plain(const q4_item & it, unsigned char * lds, const maya_kv_step_desc d) {
    (void) lds;
    const uint32_t gid = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    const uint32_t n   = d.values;
    if (d.op == 0u) {
        switch (d.format) {
            case MAYA_KV_F32:
                if (gid < n) {
                    q4w34_st32(d.bytes + (size_t) gid * 4u, q4_as_u32(d.src[gid]));
                }
                break;
            case MAYA_KV_F16:
                if (gid < n) {
                    q4w34_st16(d.bytes + (size_t) gid * 2u, q4w34_f32_to_f16(d.src[gid]));
                }
                break;
            case MAYA_KV_Q8:
                if (gid < n / 32u) {
                    q4w34_encode_q8_block(d.src + (size_t) gid * 32u, d.bytes + (size_t) gid * 34u);
                }
                break;
            case MAYA_KV_FP8:
            case MAYA_KV_MLA_FP8:
                if (gid < n / 32u) {
                    q4w34_encode_mxfp8_block(d.src + (size_t) gid * 32u, d.bytes + (size_t) gid * 33u);
                }
                break;
            case MAYA_KV_FP4:
            case MAYA_KV_MLA_FP4:
                if (gid < n / 16u) {
                    q4w34_encode_nvfp4_block(d.src + (size_t) gid * 16u, d.bytes + (size_t) gid * 9u);
                }
                break;
            default: break;
        }
    } else if (d.op == 1u) {
        if (gid >= n) {
            return;
        }
        switch (d.format) {
            case MAYA_KV_F32:
                d.dst[gid] = q4_as_f32(q4w_ld32(d.encoded + (size_t) gid * 4u));
                break;
            case MAYA_KV_F16:
                d.dst[gid] = q4w_half_to_f32(q4w_ld16(d.encoded + (size_t) gid * 2u));
                break;
            case MAYA_KV_Q8: {
                const uint8_t * const b = d.encoded + (size_t) (gid >> 5) * 34u;
                d.dst[gid]              = (float) (int8_t) b[2u + (gid & 31u)] * q4w_half_to_f32(q4w_ld16(b));
                break;
            }
            case MAYA_KV_FP8:
            case MAYA_KV_MLA_FP8: {
                const uint8_t * const b = d.encoded + (size_t) (gid >> 5) * 33u;
                d.dst[gid]              = q4w_e4m3_to_f32(b[1u + (gid & 31u)]) * q4w_ue8m0_to_f32(b[0]);
                break;
            }
            case MAYA_KV_FP4:
            case MAYA_KV_MLA_FP4: {
                const uint8_t * const b   = d.encoded + (size_t) (gid >> 4) * 9u;
                const uint32_t        sub = gid & 15u;
                const uint8_t         by  = b[1u + (sub >> 1)];
                const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                d.dst[gid]                = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
                break;
            }
            default: break;
        }
    }
}

// Hadamard KV step: op == 2 (signed FWHT forward/inverse) OR MAYA_KV_FP4_HADAMARD op == 0 / op == 1.
template <int NT>
Q4_DEV void q4k_kv_step_hadamard(const q4_item & it, unsigned char * lds, const maya_kv_step_desc d) {
    const uint32_t tid = (uint32_t) it.tid();
    const uint32_t n   = d.values;
    float * const  buf = q4_lds_take<float>(lds, (size_t) n);

    if (d.op == 2u) {
        if (!d.inverse) {
            for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
                buf[i] = d.src[i] * q4w34_sign_of(i, d.seed);
            }
            q4_sync(it);
            q4w34_fwht_lds<NT>(it, buf, n);
            for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
                d.dst[i] = buf[i];
            }
        } else {
            for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
                buf[i] = d.src[i];
            }
            q4_sync(it);
            q4w34_fwht_lds<NT>(it, buf, n);
            for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
                d.dst[i] = buf[i] * q4w34_sign_of(i, d.seed);
            }
        }
        return;
    }

    if (d.op == 0u) {
        // Forward signed FWHT -> NVFP4 encode
        for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
            buf[i] = d.src[i] * q4w34_sign_of(i, d.seed);
        }
        q4_sync(it);
        q4w34_fwht_lds<NT>(it, buf, n);
        const uint32_t nb = n / 16u;
        for (uint32_t b = tid; b < nb; b += (uint32_t) NT) {
            q4w34_encode_nvfp4_block(buf + (size_t) b * 16u, d.bytes + (size_t) b * 9u);
        }
        return;
    }

    if (d.op == 1u) {
        // NVFP4 decode -> inverse signed FWHT
        for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
            const uint8_t * const b   = d.encoded + (size_t) (i >> 4) * 9u;
            const uint32_t        sub = i & 15u;
            const uint8_t         by  = b[1u + (sub >> 1)];
            const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
            buf[i]                    = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
        }
        q4_sync(it);
        q4w34_fwht_lds<NT>(it, buf, n);
        for (uint32_t i = tid; i < n; i += (uint32_t) NT) {
            d.dst[i] = buf[i] * q4w34_sign_of(i, d.seed);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 4. KV Ring Streaming / Spill-Slot GPU Pack & Unpack (FP16 & FP8) + Paged FP8/FP16 Attention

constexpr int q4k_kv_ring_nt = 256;

struct q4a_kv_ring_op {
    uint32_t         format            = MAYA_KV_FP8;  // MAYA_KV_F16, MAYA_KV_FP8, MAYA_KV_MLA_FP8
    uint32_t         n_tokens          = 0;
    uint32_t         vals_per_token    = 0;            // n_kv_head * head_dim
    uint32_t         ring_cells        = 0;            // > 0: ring wrap (pos % ring_cells); 0: linear slot
    uint32_t         slot_stride_bytes = 0;            // >= row_bytes(format, vals_per_token)
    const uint64_t * positions         = nullptr;      // [n_tokens], optional if slot_map is given
    const uint32_t * slot_map          = nullptr;      // [n_tokens], explicit ring/spill slot override
    const uint8_t *  evict_mask        = nullptr;      // [n_tokens], non-zero exports prior ring slot to spill
    const float *    k_f32_in          = nullptr;      // [n_tokens, vals_per_token] (pack)
    const float *    v_f32_in          = nullptr;      // [n_tokens, vals_per_token] (pack)
    float *          k_f32_out         = nullptr;      // [n_tokens, vals_per_token] (unpack)
    float *          v_f32_out         = nullptr;      // [n_tokens, vals_per_token] (unpack)
    uint8_t *        ring_k            = nullptr;      // [ring_cells, slot_stride_bytes]
    uint8_t *        ring_v            = nullptr;      // [ring_cells, slot_stride_bytes]
    uint8_t *        spill_k           = nullptr;      // [n_tokens, slot_stride_bytes], optional export on pack
    uint8_t *        spill_v           = nullptr;      // [n_tokens, slot_stride_bytes], optional export on pack
};

template <int NT>
Q4_DEV void q4k_kv_ring_pack(const q4_item & it, unsigned char * lds, const q4a_kv_ring_op a) {
    (void) lds;
    const uint32_t tok = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (tok >= a.n_tokens) {
        return;
    }
    uint32_t slot = tok;
    if (a.slot_map != nullptr) {
        slot = a.slot_map[tok];
    } else if (a.positions != nullptr && a.ring_cells > 0u) {
        slot = (uint32_t) (a.positions[tok] % (uint64_t) a.ring_cells);
    }

    const size_t  rbytes = q4w34_kv_row_bytes(a.format, a.vals_per_token);
    uint8_t * const rk   = a.ring_k + (size_t) slot * a.slot_stride_bytes;
    uint8_t * const rv   = a.ring_v + (size_t) slot * a.slot_stride_bytes;

    // Optional fused spill export of the evicted slot before overwriting.
    if (a.evict_mask != nullptr && a.evict_mask[tok] != 0u && a.spill_k != nullptr && a.spill_v != nullptr) {
        uint8_t * const sk = a.spill_k + (size_t) tok * a.slot_stride_bytes;
        uint8_t * const sv = a.spill_v + (size_t) tok * a.slot_stride_bytes;
        for (size_t b = tid; b < rbytes; b += (size_t) NT) {
            sk[b] = rk[b];
            sv[b] = rv[b];
        }
        q4_sync(it);
    }

    const float * const k_src = a.k_f32_in + (size_t) tok * a.vals_per_token;
    const float * const v_src = a.v_f32_in + (size_t) tok * a.vals_per_token;

    if (a.format == MAYA_KV_F16) {
        for (uint32_t i = tid; i < a.vals_per_token; i += (uint32_t) NT) {
            q4w34_st16(rk + (size_t) i * 2u, q4w34_f32_to_f16(k_src[i]));
            q4w34_st16(rv + (size_t) i * 2u, q4w34_f32_to_f16(v_src[i]));
        }
    } else {
        // MAYA_KV_FP8 / MAYA_KV_MLA_FP8 (MXFP8: 33B per 32 vals)
        const uint32_t nb = a.vals_per_token / 32u;
        for (uint32_t b = tid; b < nb; b += (uint32_t) NT) {
            q4w34_encode_mxfp8_block(k_src + (size_t) b * 32u, rk + (size_t) b * 33u);
            q4w34_encode_mxfp8_block(v_src + (size_t) b * 32u, rv + (size_t) b * 33u);
        }
    }
}

template <int NT>
Q4_DEV void q4k_kv_ring_unpack(const q4_item & it, unsigned char * lds, const q4a_kv_ring_op a) {
    (void) lds;
    const uint32_t tok = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (tok >= a.n_tokens) {
        return;
    }
    uint32_t slot = tok;
    if (a.slot_map != nullptr) {
        slot = a.slot_map[tok];
    } else if (a.positions != nullptr && a.ring_cells > 0u) {
        slot = (uint32_t) (a.positions[tok] % (uint64_t) a.ring_cells);
    }

    const uint8_t * const rk    = a.ring_k + (size_t) slot * a.slot_stride_bytes;
    const uint8_t * const rv    = a.ring_v + (size_t) slot * a.slot_stride_bytes;
    float * const         k_dst = a.k_f32_out + (size_t) tok * a.vals_per_token;
    float * const         v_dst = a.v_f32_out + (size_t) tok * a.vals_per_token;

    if (a.format == MAYA_KV_F16) {
        for (uint32_t i = tid; i < a.vals_per_token; i += (uint32_t) NT) {
            k_dst[i] = q4w_half_to_f32(q4w_ld16(rk + (size_t) i * 2u));
            v_dst[i] = q4w_half_to_f32(q4w_ld16(rv + (size_t) i * 2u));
        }
    } else {
        for (uint32_t i = tid; i < a.vals_per_token; i += (uint32_t) NT) {
            const size_t          boff = (size_t) (i >> 5) * 33u;
            const uint32_t        sub  = i & 31u;
            const uint8_t * const kb   = rk + boff;
            const uint8_t * const vb   = rv + boff;
            k_dst[i]                   = q4w_e4m3_to_f32(kb[1u + sub]) * q4w_ue8m0_to_f32(kb[0]);
            v_dst[i]                   = q4w_e4m3_to_f32(vb[1u + sub]) * q4w_ue8m0_to_f32(vb[0]);
        }
    }
}

struct q4a_kv_paged_attn {
    uint32_t        format       = MAYA_KV_FP8;  // MAYA_KV_F16 or MAYA_KV_FP8
    uint32_t        tokens       = 0;            // query count
    uint32_t        kv_len       = 0;            // total cached KV positions [0..kv_len)
    uint32_t        q_pos0       = 0;            // logical position of query 0
    uint32_t        n_head       = 0;
    uint32_t        n_kv_head    = 0;
    uint32_t        head_dim     = 0;
    uint32_t        page_size    = 0;            // tokens per physical page
    uint32_t        window       = 0;            // 0 -> full kv_len; > 0 -> sliding window
    uint32_t        causal       = 1;
    uint32_t        n_sinks      = 0;
    float           scale        = 0.0f;         // <= 0 -> 1 / sqrt(head_dim)
    float           l2_clip      = 0.0f;         // 0 disables
    const int32_t * page_table   = nullptr;      // [(kv_len + page_size - 1) / page_size]
    const uint8_t * k_pages      = nullptr;      // [n_pages, page_size, n_kv_head, head_bytes]
    const uint8_t * v_pages      = nullptr;      // [n_pages, page_size, n_kv_head, head_bytes]
    const float *   q            = nullptr;      // [tokens, n_head, head_dim]
    const float *   sinks        = nullptr;      // [n_head, n_sinks], optional
    const float *   rel_bias     = nullptr;      // [n_head, 2 * window + 1], optional
    float *         out          = nullptr;      // [tokens, n_head, head_dim]
};

constexpr int q4k_kv_paged_nt = 128;

Q4_DEV float q4w34_decode_kv_elem(uint32_t format, const uint8_t * head_ptr, uint32_t i) {
    if (format == MAYA_KV_F16) {
        return q4w_half_to_f32(q4w_ld16(head_ptr + (size_t) i * 2u));
    }
    const uint8_t * const b = head_ptr + (size_t) (i >> 5) * 33u;
    return q4w_e4m3_to_f32(b[1u + (i & 31u)]) * q4w_ue8m0_to_f32(b[0]);
}

template <int NT>
Q4_DEV void q4k_kv_paged_attn(const q4_item & it, unsigned char * lds, const q4a_kv_paged_attn a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_kv_paged_attn: NT multiple of 64");
    const uint32_t h   = (uint32_t) it.bx();
    const uint32_t t   = (uint32_t) it.by();
    const int      tid = it.tid();
    const uint32_t H   = a.n_head;
    const uint32_t KVH = a.n_kv_head;
    const uint32_t D   = a.head_dim;
    if (h >= H || t >= a.tokens) {
        return;
    }
    const uint32_t kvh        = h / (H / KVH);
    const size_t   head_bytes = q4w34_kv_row_bytes(a.format, D);
    const size_t   tok_bytes  = (size_t) KVH * head_bytes;
    const size_t   page_bytes = (size_t) a.page_size * tok_bytes;

    float * const q_buf = q4_lds_take<float>(lds, (size_t) D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) D);
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * const q_src = a.q + ((size_t) t * H + h) * D;
    float               q_sq  = 0.0f;
    for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
        const float qv = q_src[i];
        q_buf[i]       = qv;
        acc[i]         = 0.0f;
        q_sq += qv * qv;
    }
    q4_sync(it);

    if (a.l2_clip > 0.0f) {
        const float qn = q4_sqrtf(q4_block_sum16<NT>(it, q_sq, red));
        if (qn > a.l2_clip) {
            const float qs = a.l2_clip / qn;
            for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
                q_buf[i] *= qs;
            }
            q4_sync(it);
        }
    }

    const uint32_t qpos     = a.q_pos0 + t;
    const uint32_t W        = (a.window > 0u) ? a.window : a.kv_len;
    const uint32_t lo       = (qpos + 1u > W) ? (qpos + 1u - W) : 0u;
    const uint32_t max_hi   = (a.kv_len > 0u) ? (a.kv_len - 1u) : 0u;
    const uint32_t raw_hi   = a.causal ? qpos : (qpos + W - 1u);
    const uint32_t hi       = (raw_hi < max_hi) ? raw_hi : max_hi;
    const float    scale    = a.scale > 0.0f ? a.scale : (1.0f / q4_sqrtf((float) D));
    const size_t   bias_row = (size_t) 2u * W + 1u;

    bool  has_m = false;
    float m     = 0.0f;
    float denom = 0.0f;

    for (uint32_t s = 0u; s < a.n_sinks; ++s) {
        const float sk = a.sinks[(size_t) h * a.n_sinks + s];
        if (!has_m) {
            m     = sk;
            denom = 1.0f;
            has_m = true;
        } else if (sk > m) {
            denom = denom * q4x_expf(m - sk) + 1.0f;
            m     = sk;
        } else {
            denom += q4x_expf(sk - m);
        }
    }

    if (a.kv_len > 0u && lo <= hi) {
        for (uint32_t j = lo; j <= hi; ++j) {
            const int32_t         phys = a.page_table[j / a.page_size];
            const uint32_t        off  = j % a.page_size;
            const size_t          base = (size_t) phys * page_bytes + (size_t) off * tok_bytes + (size_t) kvh * head_bytes;
            const uint8_t * const kp   = a.k_pages + base;
            const uint8_t * const vp   = a.v_pages + base;

            float dot_p = 0.0f;
            float ksq_p = 0.0f;
            for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
                const float kv = q4w34_decode_kv_elem(a.format, kp, i);
                dot_p += q_buf[i] * kv;
                if (a.l2_clip > 0.0f) {
                    ksq_p += kv * kv;
                }
            }
            float dot = q4_block_sum16<NT>(it, dot_p, red);
            if (a.l2_clip > 0.0f) {
                const float kn = q4_sqrtf(q4_block_sum16<NT>(it, ksq_p, red));
                if (kn > a.l2_clip) {
                    dot *= (a.l2_clip / kn);
                }
            }
            float score = dot * scale;
            if (a.rel_bias != nullptr && a.window > 0u) {
                const int64_t bo = (int64_t) j - (int64_t) qpos + (int64_t) W;
                if (bo >= 0 && bo < (int64_t) bias_row) {
                    score += a.rel_bias[(size_t) h * bias_row + (size_t) bo];
                }
            }
            float alpha = 1.0f;
            float w     = 0.0f;
            if (!has_m) {
                m     = score;
                denom = 1.0f;
                has_m = true;
                alpha = 0.0f;
                w     = 1.0f;
            } else if (score > m) {
                alpha = q4x_expf(m - score);
                m     = score;
                denom = denom * alpha + 1.0f;
                w     = 1.0f;
            } else {
                w = q4x_expf(score - m);
                denom += w;
            }
            for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
                const float vv = q4w34_decode_kv_elem(a.format, vp, i);
                acc[i]         = acc[i] * alpha + w * vv;
            }
            q4_sync(it);
        }
    }

    float * const out_dst = a.out + ((size_t) t * H + h) * D;
    const float   inv_d   = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (uint32_t i = (uint32_t) tid; i < D; i += (uint32_t) NT) {
        out_dst[i] = acc[i] * inv_d;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 5. MXFP8 Engram Side-Table Fused GPU Dequant & Gated Residual Add (pairs with q4g_ple_stager async H2D)

constexpr int q4k_engram_nt = 256;

struct q4a_engram_dequant {
    uint32_t        n_rows      = 0;
    uint32_t        values      = 0;     // multiple of 32
    uint32_t        row_bytes   = 0;     // (values / 32) * 33
    uint32_t        ldy         = 0;     // >= values
    float           table_scale = 1.0f;  // positive scale from side::table_desc
    const uint8_t * raw_mxfp8   = nullptr;
    const float *   row_gate    = nullptr;  // optional [n_rows]
    const float *   residual    = nullptr;  // optional [n_rows, ldy]
    float *         out         = nullptr;  // [n_rows, ldy]
};

template <int NT>
Q4_DEV void q4k_engram_dequant(const q4_item & it, unsigned char * lds, const q4a_engram_dequant a) {
    (void) lds;
    const uint32_t row = (uint32_t) it.by();
    const uint32_t col = (uint32_t) it.bx() * (uint32_t) NT + (uint32_t) it.tid();
    if (row >= a.n_rows || col >= a.values) {
        return;
    }
    const uint8_t * const src = a.raw_mxfp8 + (size_t) row * a.row_bytes;
    const uint8_t * const blk = src + (size_t) (col >> 5) * 33u;
    const float           d   = q4w_ue8m0_to_f32(blk[0]) * a.table_scale;
    float                 val = q4w_e4m3_to_f32(blk[1u + (col & 31u)]) * d;
    if (a.row_gate != nullptr) {
        val *= a.row_gate[row];
    }
    const size_t idx = (size_t) row * a.ldy + col;
    if (a.residual != nullptr) {
        val += a.residual[idx];
    }
    a.out[idx] = val;
}

// ----------------------------------------------------------------------------------------------------------------
// 6. NVFP4 (with optional per-tensor / per-expert .scale) & RDNA-Friendly Wave32 IQ Decode / GEMV Paths

#define Q4W34_RDNA_IQ_TYPES(F) \
    F(NVFP4)                   \
    F(IQ4_NL)                  \
    F(IQ4_XS)                  \
    F(IQ3_S)                   \
    F(IQ3_XXS)                 \
    F(IQ2_S)                   \
    F(IQ2_XS)                  \
    F(IQ2_XXS)                 \
    F(IQ1_S)                   \
    F(IQ1_M)

constexpr int q4k_rdna_iq_nt = 256;

struct q4a_rdna_iq_decode {
    q4_wdesc      w{};
    float *       y                = nullptr;  // [n_experts, n_rows, ldy]
    int32_t       ldy              = 0;
    int32_t       row0             = 0;
    int32_t       n_rows           = 0;
    int32_t       expert0          = 0;
    int32_t       n_experts        = 1;
    float         tensor_scale     = 1.0f;     // NVFP4 global / tensor .scale (1.0f if none)
    const float * per_expert_scale = nullptr;  // optional [expert0 + n_experts] per-expert .scale
};

struct q4a_rdna_iq_gemv {
    q4_wdesc      w{};
    const float * x                = nullptr;  // [T, ldx]
    float *       y                = nullptr;  // [T, ldy]
    int32_t       T                = 0;
    int32_t       ldx              = 0;
    int32_t       ldy              = 0;
    int32_t       expert           = 0;        // 0 for 2-D weights
    float         tensor_scale     = 1.0f;     // NVFP4 global / expert .scale
    const float * per_expert_scale = nullptr;  // optional [expert + 1]
};

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nvfp4_iq_decode_rdna(const q4_item & it, unsigned char * lds, const q4a_rdna_iq_decode a) {
    (void) lds;
    using D             = q4d<TYPE>;
    constexpr int L     = (D::RUN < 16) ? D::RUN : 16;
    const int     exp_i = a.expert0 + it.by();
    const uint8_t * base = q4d_expert(a.w, exp_i);
    if (base == nullptr) {
        return;
    }
    const int             r      = a.row0 + it.bx();
    const uint8_t * const row    = base + (uint64_t) r * a.w.row_bytes;
    float * const         y      = a.y + ((int64_t) it.by() * a.n_rows + it.bx()) * a.ldy;
    const float           sc     = (a.per_expert_scale != nullptr) ? a.per_expert_scale[exp_i] : a.tensor_scale;
    const bool            do_sc  = (sc != 1.0f);
    const int             n_in   = a.w.n_in;
    const int             n_segs = n_in / L;

    for (int seg = it.tid(); seg < n_segs; seg += NT) {
        const int e0 = seg * L;
        float     v[L];
        D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
        Q4_UNROLL
        for (int j = 0; j < L; ++j) {
            y[e0 + j] = do_sc ? (v[j] * sc) : v[j];
        }
    }
}

// Wave32-friendly zero-LDS GEMV: 16 lanes per output row (2 rows per RDNA wave32 wavefront), canonical q4_sum16.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nvfp4_iq_gemv_rdna(const q4_item & it, unsigned char * lds, const q4a_rdna_iq_gemv a) {
    (void) lds;
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_nvfp4_iq_gemv_rdna: NT multiple of 64");
    using D               = q4d<TYPE>;
    constexpr int L       = (D::RUN < 16) ? D::RUN : 16;
    constexpr int ROWS_BG = NT / 16;

    const int     t    = it.by();
    const int     row  = it.bx() * ROWS_BG + q4_group16(it);
    const int     lane = q4_lane16(it);
    const uint8_t * base = q4d_expert(a.w, a.expert);
    const bool    valid = (base != nullptr && row < a.w.n_out && t < a.T);

    float acc = 0.0f;
    if (valid) {
        const uint8_t * const wrow   = base + (uint64_t) row * a.w.row_bytes;
        const float * const   xrow   = a.x + (int64_t) t * a.ldx;
        const int             n_segs = a.w.n_in / L;
        for (int seg = lane; seg < n_segs; seg += 16) {
            const int e0 = seg * L;
            float     v[L];
            D::template run<L>(wrow + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                acc = q4x_fma(v[j], xrow[e0 + j], acc);
            }
        }
    }
    const float sum = q4_sum16(it, acc);
    if (valid && lane == 0) {
        const float sc                = (a.per_expert_scale != nullptr) ? a.per_expert_scale[a.expert] : a.tensor_scale;
        a.y[(int64_t) t * a.ldy + row] = (sc != 1.0f) ? (sum * sc) : sum;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 7. Speculative Drafter Kernels: DFly2 Verification / Scoring & DSpark Fused Head / Scoring

constexpr int q4k_drafter_nt = 256;

struct q4a_dfly2_verify {
    uint32_t         n_drafts       = 0;        // 0 .. 32
    uint32_t         vocab          = 0;        // > 0
    uint32_t         ldl            = 0;        // >= vocab
    const float *    logits         = nullptr;  // [(n_drafts + 1), ldl]
    const uint32_t * drafts         = nullptr;  // [n_drafts]
    int32_t *        model_argmax   = nullptr;  // [n_drafts + 1], -1 if row contains any NaN/Inf
    float *          draft_logprob  = nullptr;  // optional [n_drafts]: log p_model(drafts[i])
    uint32_t *       accepted_count = nullptr;  // [1]
    uint32_t *       emitted_count  = nullptr;  // [1]
    uint32_t *       emitted        = nullptr;  // [n_drafts + 1]
};

Q4_HD size_t q4a_dfly2_argmax_lds(int32_t nt) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));    // redf
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));  // redi
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));  // red_bad
    return b;
}

template <int NT>
Q4_DEV void q4k_dfly2_argmax(const q4_item & it, unsigned char * lds, const q4a_dfly2_verify a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dfly2_argmax: NT multiple of 64");
    const uint32_t r   = (uint32_t) it.bx();
    const uint32_t tid = (uint32_t) it.tid();
    if (r > a.n_drafts) {
        return;
    }
    float * const   redf    = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi    = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));
    int32_t * const red_bad = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const float * const row     = a.logits + (size_t) r * a.ldl;
    float               best_v  = q4_neg_inf();
    int32_t             best_i  = (int32_t) a.vocab;
    int32_t             has_bad = 0;

    for (uint32_t j = tid; j < a.vocab; j += (uint32_t) NT) {
        const float    v    = row[j];
        const uint32_t bits = q4_as_u32(v);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            has_bad = 1;
        } else if (v > best_v || (v == best_v && (int32_t) j < best_i)) {
            best_v = v;
            best_i = (int32_t) j;
        }
    }

    // Reduce non-finite flag + (best_v, best_i) across 16-lane groups then across block.
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        const float   ov = q4_shfl_xor(it, best_v, o);
        const int32_t oi = q4_shfl_xor(it, best_i, o);
        const int32_t ob = q4_shfl_xor(it, has_bad, o);
        has_bad |= ob;
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    constexpr int NG = NT / 16;
    if ((tid & 15u) == 0u) {
        const uint32_t g = tid >> 4;
        redf[g]          = best_v;
        redi[g]          = best_i;
        red_bad[g]       = has_bad;
    }
    q4_sync(it);

    float   gv = q4_neg_inf();
    int32_t gi = (int32_t) a.vocab;
    int32_t gb = 0;
    for (int g = 0; g < NG; ++g) {
        gb |= red_bad[g];
        if (redf[g] > gv || (redf[g] == gv && redi[g] < gi)) {
            gv = redf[g];
            gi = redi[g];
        }
    }
    q4_sync(it);

    if (gb != 0) {
        if (tid == 0u) {
            a.model_argmax[r] = -1;
            if (a.draft_logprob != nullptr && r < a.n_drafts) {
                a.draft_logprob[r] = q4_neg_inf();
            }
        }
        return;
    }

    if (tid == 0u) {
        a.model_argmax[r] = gi;
    }

    if (a.draft_logprob != nullptr && r < a.n_drafts) {
        float sum_e = 0.0f;
        for (uint32_t j = tid; j < a.vocab; j += (uint32_t) NT) {
            sum_e += q4x_expf(row[j] - gv);
        }
        const float tot = q4_block_sum16<NT>(it, sum_e, redf);
        if (tid == 0u) {
            const uint32_t dt = a.drafts[r];
            if (dt < a.vocab && tot > 0.0f) {
                a.draft_logprob[r] = row[dt] - (gv + q4_logf(tot));
            } else {
                a.draft_logprob[r] = q4_neg_inf();
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_dfly2_verify_reduce(const q4_item & it, unsigned char * lds, const q4a_dfly2_verify a) {
    (void) lds;
    if (it.bx() != 0 || it.tid() != 0) {
        return;
    }
    uint32_t accepted = 0u;
    uint32_t out      = 0u;
    bool     mismatch = false;
    for (uint32_t i = 0u; i < a.n_drafts; ++i) {
        const int32_t am = a.model_argmax[i];
        if (am < 0) {
            mismatch = true;
            break;
        }
        const uint32_t dt = a.drafts[i];
        if (dt >= a.vocab) {
            mismatch = true;
            break;
        }
        if (am == (int32_t) dt) {
            a.emitted[out++] = dt;
            ++accepted;
        } else {
            a.emitted[out++] = (uint32_t) am;
            mismatch         = true;
            break;
        }
    }
    if (!mismatch && a.model_argmax[a.n_drafts] >= 0) {
        a.emitted[out++] = (uint32_t) a.model_argmax[a.n_drafts];
    }
    *a.accepted_count = accepted;
    *a.emitted_count  = out;
}

struct q4a_dspark_head {
    uint32_t      n_taps          = 0;        // 1 .. 16
    uint32_t      n_embd          = 0;        // > 0
    uint32_t      draft_dim       = 0;        // > 0
    uint32_t      vocab           = 0;        // 0 skips head logit scoring
    uint32_t      step            = 0;        // speculative step index (0 .. 31)
    float         rms_eps         = 1e-5f;
    const float * taps            = nullptr;  // [n_taps, n_embd]
    const float * fuse_w          = nullptr;  // optional [n_taps]; default 1/n_taps
    const float * norm_w          = nullptr;  // optional [n_embd]; default 1
    const float * proj_w          = nullptr;  // [draft_dim, n_embd]
    const float * proj_b          = nullptr;  // optional [draft_dim]
    const float * head_w          = nullptr;  // [vocab, draft_dim], required when vocab > 0
    float *       fused_out       = nullptr;  // [n_embd]
    float *       hidden_out      = nullptr;  // [draft_dim]
    float *       logits_out      = nullptr;  // [vocab], required when vocab > 0
    uint32_t *    best_token      = nullptr;  // optional [1]
    float *       best_score      = nullptr;  // optional [1]
    float *       step_confidence = nullptr;  // optional [1]: 0.95 / (step + 1)
};

Q4_HD size_t q4a_dspark_norm_lds(int32_t nt) {
    return q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
}

Q4_HD size_t q4a_dspark_pick_lds(int32_t nt) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

// Stage 1: multi-tap fusion + RMSNorm -> fused_out[n_embd].
template <int NT>
Q4_DEV void q4k_dspark_fuse_norm(const q4_item & it, unsigned char * lds, const q4a_dspark_head a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dspark_fuse_norm: NT multiple of 64");
    const uint32_t tid   = (uint32_t) it.tid();
    float * const  red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float    inv_t = 1.0f / (float) a.n_taps;
    float          sq    = 0.0f;
    for (uint32_t e = tid; e < a.n_embd; e += (uint32_t) NT) {
        float acc = 0.0f;
        for (uint32_t k = 0u; k < a.n_taps; ++k) {
            const float fw = (a.fuse_w != nullptr) ? a.fuse_w[k] : inv_t;
            acc += fw * a.taps[(size_t) k * a.n_embd + e];
        }
        a.fused_out[e] = acc;
        sq += acc * acc;
    }
    const float mean_sq = q4_block_sum16<NT>(it, sq, red) / (float) a.n_embd;
    const float rstd    = 1.0f / q4_sqrtf(mean_sq + a.rms_eps);
    for (uint32_t e = tid; e < a.n_embd; e += (uint32_t) NT) {
        const float nw = (a.norm_w != nullptr) ? a.norm_w[e] : 1.0f;
        a.fused_out[e] = a.fused_out[e] * rstd * nw;
    }
}

// Stage 2: drafter hidden projection + bias + SiLU -> hidden_out[draft_dim] (16 lanes per row).
template <int NT>
Q4_DEV void q4k_dspark_proj(const q4_item & it, unsigned char * lds, const q4a_dspark_head a) {
    (void) lds;
    constexpr int  ROWS_BG = NT / 16;
    const uint32_t row     = (uint32_t) (it.bx() * ROWS_BG + q4_group16(it));
    const uint32_t lane    = (uint32_t) q4_lane16(it);
    const bool     valid   = row < a.draft_dim;
    float          acc     = 0.0f;
    if (valid) {
        const float * const w = a.proj_w + (size_t) row * a.n_embd;
        for (uint32_t e = lane; e < a.n_embd; e += 16u) {
            acc = q4x_fma(w[e], a.fused_out[e], acc);
        }
    }
    const float sum = q4_sum16(it, acc);
    if (valid && lane == 0u) {
        const float b     = (a.proj_b != nullptr) ? a.proj_b[row] : 0.0f;
        a.hidden_out[row] = q4x_silu(sum + b);
    }
}

// Stage 3a: vocab logit projection -> logits_out[vocab] (16 lanes per row).
template <int NT>
Q4_DEV void q4k_dspark_logits(const q4_item & it, unsigned char * lds, const q4a_dspark_head a) {
    (void) lds;
    constexpr int  ROWS_BG = NT / 16;
    const uint32_t row     = (uint32_t) (it.bx() * ROWS_BG + q4_group16(it));
    const uint32_t lane    = (uint32_t) q4_lane16(it);
    const bool     valid   = row < a.vocab;
    float          acc     = 0.0f;
    if (valid) {
        const float * const w = a.head_w + (size_t) row * a.draft_dim;
        for (uint32_t d = lane; d < a.draft_dim; d += 16u) {
            acc = q4x_fma(w[d], a.hidden_out[d], acc);
        }
    }
    const float sum = q4_sum16(it, acc);
    if (valid && lane == 0u) {
        a.logits_out[row] = sum;
    }
}

// Stage 3b: argmax + step confidence decay 0.95 / (step + 1).
template <int NT>
Q4_DEV void q4k_dspark_pick(const q4_item & it, unsigned char * lds, const q4a_dspark_head a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_dspark_pick: NT multiple of 64");
    const uint32_t tid  = (uint32_t) it.tid();
    float * const  redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    float   best_v = q4_neg_inf();
    int32_t best_i = (int32_t) a.vocab;
    for (uint32_t v = tid; v < a.vocab; v += (uint32_t) NT) {
        const float x = a.logits_out[v];
        if (x > best_v || (x == best_v && (int32_t) v < best_i)) {
            best_v = x;
            best_i = (int32_t) v;
        }
    }
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        const float   ov = q4_shfl_xor(it, best_v, o);
        const int32_t oi = q4_shfl_xor(it, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    constexpr int NG = NT / 16;
    if ((tid & 15u) == 0u) {
        redf[tid >> 4] = best_v;
        redi[tid >> 4] = best_i;
    }
    q4_sync(it);
    if (tid == 0u) {
        float   gv = q4_neg_inf();
        int32_t gi = 0;
        for (int g = 0; g < NG; ++g) {
            if (redf[g] > gv || (redf[g] == gv && redi[g] < gi)) {
                gv = redf[g];
                gi = redi[g];
            }
        }
        if (a.best_token != nullptr) {
            *a.best_token = (uint32_t) gi;
        }
        if (a.best_score != nullptr) {
            *a.best_score = gv;
        }
        if (a.step_confidence != nullptr) {
            float c = 0.95f / (float) (a.step + 1u);
            if (c < 0.0f) {
                c = 0.0f;
            }
            if (c > 1.0f) {
                c = 1.0f;
            }
            *a.step_confidence = c;
        }
    }
}

#if !defined(__METAL_VERSION__)
// ----------------------------------------------------------------------------------------------------------------
// Host-side validators & launcher declarations (gpu/q4g_w34.cu)

inline void q4a_check_swa_ext(const maya_swa_desc & d) {
    if (d.struct_size != sizeof(maya_swa_desc)) {
        throw q4::error("swa_ext: invalid struct_size");
    }
    if (d.tokens == 0u || d.n_head == 0u || d.n_kv_head == 0u || d.head_dim == 0u || d.window == 0u) {
        throw q4::error("swa_ext: zero dimension or window");
    }
    if (d.n_head % d.n_kv_head != 0u) {
        throw q4::error("swa_ext: n_head must be a multiple of n_kv_head");
    }
    if (d.q == nullptr || d.k == nullptr || d.v == nullptr || d.out == nullptr) {
        throw q4::error("swa_ext: null tensor pointer");
    }
    if (d.n_sinks > 0u && d.sinks == nullptr) {
        throw q4::error("swa_ext: n_sinks > 0 with null sinks");
    }
    if (!(d.l2_clip >= 0.0f) || !std::isfinite(d.l2_clip)) {
        throw q4::error("swa_ext: invalid l2_clip");
    }
    if (d.scale > 0.0f && !std::isfinite(d.scale)) {
        throw q4::error("swa_ext: non-finite scale");
    }
    if (q4a_swa_lds(q4k_swa_nt, d.head_dim) > (size_t) Q4_LDS_MAX) {
        throw q4::error("swa_ext: head_dim exceeds LDS budget");
    }
}

inline void q4a_check_hc_stream_ext(const maya_hc_stream_desc & d) {
    if (d.struct_size != sizeof(maya_hc_stream_desc)) {
        throw q4::error("hc_stream_ext: invalid struct_size");
    }
    if (d.rows == 0u || d.n_embd == 0u || d.streams == 0u || d.streams > 4u) {
        throw q4::error("hc_stream_ext: invalid rows, n_embd or streams");
    }
    if (d.kind != MAYA_HC_STREAM_COMBINE && d.kind != MAYA_HC_STREAM_MIX) {
        throw q4::error("hc_stream_ext: unknown kind");
    }
    if (d.res == nullptr || d.out == nullptr) {
        throw q4::error("hc_stream_ext: null res or out");
    }
    if (d.target_stream >= d.streams) {
        throw q4::error("hc_stream_ext: target_stream out of range");
    }
}

inline void q4a_check_kv_step_ext(const maya_kv_step_desc & d) {
    if (d.struct_size != sizeof(maya_kv_step_desc)) {
        throw q4::error("kv_step_ext: invalid struct_size");
    }
    if (d.values == 0u) {
        throw q4::error("kv_step_ext: values must be positive");
    }
    if (d.op == 0u) {
        if (d.src == nullptr || d.bytes == nullptr) {
            throw q4::error("kv_step_ext: encode requires src and bytes");
        }
        const size_t need = q4w34_kv_row_bytes(d.format, d.values);
        if (need == 0u || d.bytes_cap < need) {
            throw q4::error("kv_step_ext: invalid format/values or bytes_cap too small");
        }
        return;
    }
    if (d.op == 1u) {
        if (d.dst == nullptr || d.encoded == nullptr) {
            throw q4::error("kv_step_ext: decode requires dst and encoded");
        }
        const size_t need = q4w34_kv_row_bytes(d.format, d.values);
        if (need == 0u || d.encoded_len < need) {
            throw q4::error("kv_step_ext: invalid format/values or encoded_len too small");
        }
        return;
    }
    if (d.op == 2u) {
        if (d.src == nullptr || d.dst == nullptr) {
            throw q4::error("kv_step_ext: hadamard requires src and dst");
        }
        if (d.values < 4u || d.values > 4096u || !q4w34_is_pow2(d.values)) {
            throw q4::error("kv_step_ext: hadamard values must be power of two in [4, 4096]");
        }
        return;
    }
    throw q4::error("kv_step_ext: unknown op");
}

inline void q4a_check_kv_ring_op(const q4a_kv_ring_op & a, bool is_pack) {
    if (a.format != MAYA_KV_F16 && a.format != MAYA_KV_FP8 && a.format != MAYA_KV_MLA_FP8) {
        throw q4::error("kv_ring_op: format must be FP16 or FP8");
    }
    if (a.vals_per_token == 0u) {
        throw q4::error("kv_ring_op: vals_per_token must be positive");
    }
    const size_t need = q4w34_kv_row_bytes(a.format, a.vals_per_token);
    if (need == 0u || a.slot_stride_bytes < need) {
        throw q4::error("kv_ring_op: invalid vals_per_token or slot_stride_bytes");
    }
    if (a.n_tokens > 0u) {
        if (a.ring_k == nullptr || a.ring_v == nullptr) {
            throw q4::error("kv_ring_op: null ring buffer");
        }
        if (is_pack && (a.k_f32_in == nullptr || a.v_f32_in == nullptr)) {
            throw q4::error("kv_ring_pack: null k_f32_in or v_f32_in");
        }
        if (!is_pack && (a.k_f32_out == nullptr || a.v_f32_out == nullptr)) {
            throw q4::error("kv_ring_unpack: null k_f32_out or v_f32_out");
        }
    }
}

inline void q4a_check_kv_paged_attn(const q4a_kv_paged_attn & a) {
    if (a.format != MAYA_KV_F16 && a.format != MAYA_KV_FP8 && a.format != MAYA_KV_MLA_FP8) {
        throw q4::error("kv_paged_attn: format must be FP16 or FP8");
    }
    if (a.tokens == 0u || a.n_head == 0u || a.n_kv_head == 0u || a.head_dim == 0u || a.page_size == 0u) {
        throw q4::error("kv_paged_attn: zero dimension or page_size");
    }
    if (a.n_head % a.n_kv_head != 0u) {
        throw q4::error("kv_paged_attn: n_head must be a multiple of n_kv_head");
    }
    if (q4w34_kv_row_bytes(a.format, a.head_dim) == 0u) {
        throw q4::error("kv_paged_attn: head_dim incompatible with format");
    }
    if (a.q == nullptr || a.out == nullptr) {
        throw q4::error("kv_paged_attn: null q or out");
    }
    if (a.kv_len > 0u && (a.page_table == nullptr || a.k_pages == nullptr || a.v_pages == nullptr)) {
        throw q4::error("kv_paged_attn: null page_table or KV pages");
    }
    if (a.n_sinks > 0u && a.sinks == nullptr) {
        throw q4::error("kv_paged_attn: n_sinks > 0 with null sinks");
    }
    if (!(a.l2_clip >= 0.0f) || !std::isfinite(a.l2_clip)) {
        throw q4::error("kv_paged_attn: invalid l2_clip");
    }
    if (q4a_swa_lds(q4k_kv_paged_nt, a.head_dim) > (size_t) Q4_LDS_MAX) {
        throw q4::error("kv_paged_attn: head_dim exceeds LDS budget");
    }
}

inline void q4a_check_engram_dequant(const q4a_engram_dequant & a) {
    if (a.values == 0u || (a.values % 32u) != 0u) {
        throw q4::error("engram_dequant: values must be a positive multiple of 32");
    }
    const uint32_t need = (a.values / 32u) * 33u;
    if (a.row_bytes != need) {
        throw q4::error("engram_dequant: row_bytes does not match MXFP8 geometry");
    }
    if (a.ldy < a.values || !(a.table_scale > 0.0f) || !std::isfinite(a.table_scale)) {
        throw q4::error("engram_dequant: invalid ldy or table_scale");
    }
    if (a.n_rows > 0u && (a.raw_mxfp8 == nullptr || a.out == nullptr)) {
        throw q4::error("engram_dequant: null raw_mxfp8 or out");
    }
}

inline bool q4g_rdna_iq_type_supported(uint32_t type) {
    switch (type) {
#define Q4W34_SUPP(T) case q4::T_##T: return true;
        Q4W34_RDNA_IQ_TYPES(Q4W34_SUPP)
#undef Q4W34_SUPP
        default: return false;
    }
}

inline void q4a_check_rdna_iq_decode(const q4a_rdna_iq_decode & a) {
    int qk = 0, bytes = 0;
    if (!q4g_rdna_iq_type_supported(a.w.type) || !q4d_block_of(a.w.type, qk, bytes)) {
        throw q4::error("rdna_iq_decode: unsupported type " + std::to_string(a.w.type));
    }
    if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % qk != 0) {
        throw q4::error("rdna_iq_decode: n_in must be a positive multiple of QK");
    }
    if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        throw q4::error("rdna_iq_decode: row_bytes mismatch");
    }
    if (a.row0 < 0 || a.n_rows < 0 || (int64_t) a.row0 + a.n_rows > (int64_t) a.w.n_out) {
        throw q4::error("rdna_iq_decode: rows out of range");
    }
    if (a.expert0 < 0 || a.n_experts < 0 || a.n_experts > 65535) {
        throw q4::error("rdna_iq_decode: experts out of range");
    }
    if (!std::isfinite(a.tensor_scale)) {
        throw q4::error("rdna_iq_decode: non-finite tensor_scale");
    }
    if (a.n_rows > 0 && a.n_experts > 0 &&
        (a.y == nullptr || a.ldy < a.w.n_in || (a.w.data == nullptr && a.w.experts == nullptr))) {
        throw q4::error("rdna_iq_decode: null buffer or ldy < n_in");
    }
}

inline void q4a_check_rdna_iq_gemv(const q4a_rdna_iq_gemv & a) {
    int qk = 0, bytes = 0;
    if (!q4g_rdna_iq_type_supported(a.w.type) || !q4d_block_of(a.w.type, qk, bytes)) {
        throw q4::error("rdna_iq_gemv: unsupported type " + std::to_string(a.w.type));
    }
    if (a.w.n_in <= 0 || a.w.n_out <= 0 || a.w.n_in % qk != 0) {
        throw q4::error("rdna_iq_gemv: invalid weight dimensions");
    }
    if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        throw q4::error("rdna_iq_gemv: row_bytes mismatch");
    }
    if (a.T < 0 || a.expert < 0 || !std::isfinite(a.tensor_scale)) {
        throw q4::error("rdna_iq_gemv: invalid T, expert or scale");
    }
    if (a.T > 0 && (a.x == nullptr || a.y == nullptr || a.ldx < a.w.n_in || a.ldy < a.w.n_out ||
                    (a.w.data == nullptr && a.w.experts == nullptr))) {
        throw q4::error("rdna_iq_gemv: null buffer or stride too small");
    }
}

inline void q4a_check_dfly2_verify(const q4a_dfly2_verify & a) {
    if (a.n_drafts > 32u || a.vocab == 0u || a.ldl < a.vocab) {
        throw q4::error("dfly2_verify: invalid n_drafts, vocab or ldl");
    }
    if (a.logits == nullptr || a.model_argmax == nullptr || a.accepted_count == nullptr ||
        a.emitted_count == nullptr || a.emitted == nullptr) {
        throw q4::error("dfly2_verify: null buffer");
    }
    if (a.n_drafts > 0u && a.drafts == nullptr) {
        throw q4::error("dfly2_verify: null drafts");
    }
}

inline void q4a_check_dspark_head(const q4a_dspark_head & a) {
    if (a.n_taps == 0u || a.n_taps > 16u || a.n_embd == 0u || a.draft_dim == 0u) {
        throw q4::error("dspark_head: invalid n_taps, n_embd or draft_dim");
    }
    if (!(a.rms_eps > 0.0f) || !std::isfinite(a.rms_eps)) {
        throw q4::error("dspark_head: invalid rms_eps");
    }
    if (a.taps == nullptr || a.proj_w == nullptr || a.fused_out == nullptr || a.hidden_out == nullptr) {
        throw q4::error("dspark_head: null core buffer");
    }
    if (a.vocab > 0u && (a.head_w == nullptr || a.logits_out == nullptr)) {
        throw q4::error("dspark_head: vocab > 0 requires head_w and logits_out");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// 8. Production Inkling-2 GPU Kernels (AttnRes, Loop Control, ShortConv, Head Prep, Dynamic-Rel-Bias Attention,
//    Sigmoid Top-K Router, Fused SiTU MoE Up/Down, Softcap Tanh)

Q4_DEV float q4w34_fast_expf(float x) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return exp2f(x * 1.4426950408889634f);
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return q4x_expf(x);
#endif
}

Q4_DEV float q4w34_fast_sigmoid(float x) {
    return 1.0f / (1.0f + q4w34_fast_expf(-x));
}

Q4_DEV float q4w34_fast_tanhf(float x) {
    if (x >= 0.0f) {
        const float e = q4w34_fast_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    }
    const float e = q4w34_fast_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

Q4_DEV float q4w34_tanhf(float x) {
    if (x >= 0.0f) {
        const float e = q4x_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    }
    const float e = q4x_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

constexpr int q4k_ik2_nt      = 256;
constexpr int q4k_ik2_moe_nt  = 64;
constexpr int q4k_ik2_attn_nt = 128;

Q4_DEV void q4w34_ld4f_fast(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    typedef float v4f_t __attribute__((ext_vector_type(4)));
    const v4f_t v = *reinterpret_cast<const v4f_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
    v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    const float4 v = __ldg(reinterpret_cast<const float4 *>(p));
    v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
#else
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
#endif
}

Q4_DEV void q4w34_ld4f(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        typedef float v4f_t __attribute__((ext_vector_type(4)));
        const v4f_t v = *reinterpret_cast<const v4f_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
        return;
    }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(p));
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        return;
    }
#endif
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
}

Q4_DEV uint32_t q4w34_ld_u32_g(const void * p) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<const uint32_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    return __ldg(reinterpret_cast<const uint32_t *>(p));
#else
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
#endif
}

Q4_DEV void q4w34_ld_u32x2_g(const void * p, uint32_t & q0, uint32_t & q1) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t v2u_a4_t __attribute__((ext_vector_type(2), aligned(4)));
    const v2u_a4_t v = *reinterpret_cast<const v2u_a4_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
    q0 = v[0];
    q1 = v[1];
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    const uint32_t * wp = reinterpret_cast<const uint32_t *>(p);
    q0                  = __ldg(wp);
    q1                  = __ldg(wp + 1);
#else
    q0 = q4w34_ld_u32_g(p);
    q1 = q4w34_ld_u32_g(static_cast<const uint8_t *>(p) + 4);
#endif
}

Q4_DEV void q4w34_ld_u32x4_g(const void * p, uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    typedef uint32_t v4u_a4_t __attribute__((ext_vector_type(4), aligned(4)));
    const v4u_a4_t v = *reinterpret_cast<const v4u_a4_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
    q0 = v[0]; q1 = v[1]; q2 = v[2]; q3 = v[3];
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(p));
        q0 = v.x; q1 = v.y; q2 = v.z; q3 = v.w;
    } else {
        const uint32_t * wp = reinterpret_cast<const uint32_t *>(p);
        q0 = __ldg(wp + 0); q1 = __ldg(wp + 1); q2 = __ldg(wp + 2); q3 = __ldg(wp + 3);
    }
#else
    q4w34_ld_u32x2_g(p, q0, q1);
    q4w34_ld_u32x2_g(static_cast<const uint8_t *>(p) + 8, q2, q3);
#endif
}

// Branchless 2-byte-aligned Q8_0 half-block loader (16 int8s + fp16 scale d).
// On CUDA, replaces 16x LDG.U8 byte loads with 4x aligned LDG.U32 + 1x LDG.U16 + funnelshift (0 OOB, 0 divergence).
Q4_DEV void q4w34_ld_q8_half(const uint8_t * b, int half, uint16_t & dh,
                             uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    dh                  = __ldg(reinterpret_cast<const uint16_t *>(b));
    const uint8_t * p   = b + 2 + half * 16;
    const uintptr_t a   = reinterpret_cast<uintptr_t>(p);
    const uint32_t  mis = (uint32_t) (a & 2u);
    const uint32_t  sh  = mis << 3;
    const uint32_t * wp = reinterpret_cast<const uint32_t *>(a - mis);
    const uint32_t  w0  = __ldg(wp + 0);
    const uint32_t  w1  = __ldg(wp + 1);
    const uint32_t  w2  = __ldg(wp + 2);
    const uint32_t  w3  = __ldg(wp + 3);
    const uint32_t  hi  = (uint32_t) __ldg(reinterpret_cast<const uint16_t *>(p + 14));
    q0 = __funnelshift_r(w0, w1, sh);
    q1 = __funnelshift_r(w1, w2, sh);
    q2 = __funnelshift_r(w2, w3, sh);
    q3 = __funnelshift_r(w3, hi, sh);
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    typedef uint16_t u16_a2 __attribute__((aligned(2)));
    typedef uint32_t u32_a2 __attribute__((aligned(2)));
    const uint8_t __attribute__((address_space(1))) * const gb =
        reinterpret_cast<const uint8_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(b));
    dh = *reinterpret_cast<const u16_a2 __attribute__((address_space(1))) *>(gb);
    const uint8_t __attribute__((address_space(1))) * const qp = gb + 2 + half * 16;
    q0 = *reinterpret_cast<const u32_a2 __attribute__((address_space(1))) *>(qp + 0);
    q1 = *reinterpret_cast<const u32_a2 __attribute__((address_space(1))) *>(qp + 4);
    q2 = *reinterpret_cast<const u32_a2 __attribute__((address_space(1))) *>(qp + 8);
    q3 = *reinterpret_cast<const u32_a2 __attribute__((address_space(1))) *>(qp + 12);
#else
    memcpy(&dh, b, 2);
    uint32_t qw[4];
    memcpy(qw, b + 2 + half * 16, 16);
    q0 = qw[0]; q1 = qw[1]; q2 = qw[2]; q3 = qw[3];
#endif
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
#    define Q4W34_DEV_NOINLINE inline __device__ __noinline__
#else
#    define Q4W34_DEV_NOINLINE Q4_DEV
#endif

Q4_DEV uint8_t q4w34_ld_u8_g(const void * p) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<const uint8_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
#else
    return *static_cast<const uint8_t *>(p);
#endif
}

// Fast NVFP4 4-weight dot product (low or high nibbles of a 32-bit word q) against x0..x3.
// Uses single-cycle hardware v_perm_b32 on HIP, __byte_perm on CUDA, and exact table fallback elsewhere.
Q4_DEV void q4w34_nvfp4_unpack4(uint32_t q, bool hi_nib, float & w0, float & w1, float & w2, float & w3) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t sel = (hi_nib ? (q >> 4) : q) & 0x07070707u;
    const uint32_t sgn = (hi_nib ? q : (q << 4)) & 0x80808080u;
    const uint32_t hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel) | sgn;
    const uint32_t h01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    const uint32_t h23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
    w0                 = q4_f16_to_f32((uint16_t) (h01 & 0xffffu));
    w1                 = q4_f16_to_f32((uint16_t) (h01 >> 16));
    w2                 = q4_f16_to_f32((uint16_t) (h23 & 0xffffu));
    w3                 = q4_f16_to_f32((uint16_t) (h23 >> 16));
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    auto pair = [hi_nib](uint32_t s, float & fa, float & fb) {
        const uint32_t sel = hi_nib ? (s & 0x7070u) : ((s << 4) & 0x7070u);
        const uint32_t sgn = hi_nib ? (((s & 0x80u) << 8) | ((s & 0x8000u) << 16))
                                    : (((s & 8u) << 12) | ((s & 0x800u) << 20));
        const uint32_t h2u = __byte_perm(0x42403c00u, 0x4a484644u, sel) | sgn;
        __half2        h2;
        memcpy(&h2, &h2u, 4);
        const float2   f2  = __half22float2(h2);
        fa                 = f2.x;
        fb                 = f2.y;
    };
    pair(q, w0, w1);
    pair(q >> 16, w2, w3);
#else
    const int sh = hi_nib ? 4 : 0;
    w0           = (float) mq::fp4.twiceE2M1[(q >> (sh + 0)) & 15u];
    w1           = (float) mq::fp4.twiceE2M1[(q >> (sh + 8)) & 15u];
    w2           = (float) mq::fp4.twiceE2M1[(q >> (sh + 16)) & 15u];
    w3           = (float) mq::fp4.twiceE2M1[(q >> (sh + 24)) & 15u];
#endif
}

#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
Q4_DEV void q4w34_nvfp4_pack_h2_hip(uint32_t q, bool hi_nib, uint32_t & h01, uint32_t & h23) {
    const uint32_t sel = (hi_nib ? (q >> 4) : q) & 0x07070707u;
    const uint32_t sgn = (hi_nib ? q : (q << 4)) & 0x80808080u;
    const uint32_t hi4 = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel) | sgn;
    h01 = __builtin_amdgcn_perm(0u, hi4, 0x01040004u);
    h23 = __builtin_amdgcn_perm(0u, hi4, 0x03040204u);
}

Q4_DEV float q4w34_h2_quad_dot(uint32_t h01, uint32_t h23, float x0, float x1, float x2, float x3, float acc) {
    acc = q4_fma(q4_f16_to_f32((uint16_t) (h01 & 0xffffu)), x0, acc);
    acc = q4_fma(q4_f16_to_f32((uint16_t) (h01 >> 16)), x1, acc);
    acc = q4_fma(q4_f16_to_f32((uint16_t) (h23 & 0xffffu)), x2, acc);
    acc = q4_fma(q4_f16_to_f32((uint16_t) (h23 >> 16)), x3, acc);
    return acc;
}
#endif

Q4_DEV float q4w34_quad_fma(float w0, float w1, float w2, float w3, float x0, float x1, float x2, float x3, float acc) {
    acc = q4_fma(w0, x0, acc);
    acc = q4_fma(w1, x1, acc);
    acc = q4_fma(w2, x2, acc);
    acc = q4_fma(w3, x3, acc);
    return acc;
}

Q4_DEV float q4w34_nvfp4_quad_dot(uint32_t q, bool hi_nib, float x0, float x1, float x2, float x3, float acc) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    uint32_t h01, h23;
    q4w34_nvfp4_pack_h2_hip(q, hi_nib, h01, h23);
    return q4w34_h2_quad_dot(h01, h23, x0, x1, x2, x3, acc);
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    auto pair = [hi_nib](uint32_t s, float xa, float xb, float a) -> float {
        const uint32_t sel = hi_nib ? (s & 0x7070u) : ((s << 4) & 0x7070u);
        const uint32_t sgn = hi_nib ? (((s & 0x80u) << 8) | ((s & 0x8000u) << 16))
                                    : (((s & 8u) << 12) | ((s & 0x800u) << 20));
        const uint32_t h2u = __byte_perm(0x42403c00u, 0x4a484644u, sel) | sgn;
        __half2        h2;
        memcpy(&h2, &h2u, 4);
        const float2   f2  = __half22float2(h2);
        a = q4_fma(f2.x, xa, a);
        a = q4_fma(f2.y, xb, a);
        return a;
    };
    acc = pair(q, x0, x1, acc);
    acc = pair(q >> 16, x2, x3, acc);
    return acc;
#else
    const int sh = hi_nib ? 4 : 0;
    acc = q4_fma((float) mq::fp4.twiceE2M1[(q >> (sh + 0)) & 15u], x0, acc);
    acc = q4_fma((float) mq::fp4.twiceE2M1[(q >> (sh + 8)) & 15u], x1, acc);
    acc = q4_fma((float) mq::fp4.twiceE2M1[(q >> (sh + 16)) & 15u], x2, acc);
    acc = q4_fma((float) mq::fp4.twiceE2M1[(q >> (sh + 24)) & 15u], x3, acc);
    return acc;
#endif
}

Q4_DEV float q4w34_nvfp4_sub_dot(uint32_t q0, uint32_t q1, const float * x) {
    float x0, x1, x2, x3;
    float a0 = 0.0f;
    float a1 = 0.0f;
    q4w34_ld4f(x + 0, x0, x1, x2, x3);
    a0 = q4w34_nvfp4_quad_dot(q0, false, x0, x1, x2, x3, a0);
    q4w34_ld4f(x + 4, x0, x1, x2, x3);
    a0 = q4w34_nvfp4_quad_dot(q1, false, x0, x1, x2, x3, a0);
    q4w34_ld4f(x + 8, x0, x1, x2, x3);
    a1 = q4w34_nvfp4_quad_dot(q0, true, x0, x1, x2, x3, a1);
    q4w34_ld4f(x + 12, x0, x1, x2, x3);
    a1 = q4w34_nvfp4_quad_dot(q1, true, x0, x1, x2, x3, a1);
    return a0 + a1;
}

Q4_HD size_t q4a_ik2_attn_res_lds(int32_t nt) {
    return q4a_lds_step(0u, ((size_t) 17u * (size_t) Q4_RED_FLOATS(nt) + 16u) * sizeof(float));
}

template <int NT, int MAX_NS = 16>
Q4_DEV void q4k_ik2_attn_res(const q4_item & it, unsigned char * lds, const q4a_ik2 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_attn_res: NT multiple of 64");
    const int t   = it.bx();
    const int qi  = it.by();
    const int tid = it.tid();
    if (t >= a.T || qi >= a.nq) {
        return;
    }
    constexpr int NG         = NT / 16;
    float * const red        = q4_lds_take<float>(lds, (size_t) 17u * (size_t) Q4_RED_FLOATS(NT) + 16u);
    float * const sc_lds     = red + 17 * NG;
    const int     E          = a.E;
    const int     ns         = a.n_states;
    const float   inv_sqrt_e = 1.0f / q4_sqrtf((float) E);
    const float * qrow       = (a.w2 != nullptr && qi >= 2) ? (a.w2 + (size_t) (qi - 2) * (size_t) E)
                                                            : (a.w + (size_t) qi * (size_t) E);

    // Single-pass dot products + optional inline sum-of-squares for a.x (compile-time unrolled -> 0 stack spill).
    const float * xrow  = (a.x != nullptr) ? (a.x + (size_t) t * (size_t) E) : nullptr;
    const int     n_pre = (xrow != nullptr) ? (ns - 1) : ns;
    float         part[MAX_NS];
    Q4_UNROLL
    for (int k = 0; k < MAX_NS; ++k) {
        part[k] = 0.0f;
    }
    float sq_x = 0.0f;
    if ((E & 3) == 0) {
        const int e4 = E >> 2;
        for (int i = tid; i < e4; i += NT) {
            const int e0 = i << 2;
            float     q0, q1, q2, q3;
            q4w34_ld4f(qrow + e0, q0, q1, q2, q3);
            Q4_UNROLL
            for (int k = 0; k < MAX_NS; ++k) {
                if (k < n_pre) {
                    float s0, s1, s2, s3;
                    q4w34_ld4f(a.states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
                    part[k] = q4_fma(q0, s0, q4_fma(q1, s1, q4_fma(q2, s2, q4_fma(q3, s3, part[k]))));
                }
            }
            if (xrow != nullptr) {
                float x0, x1, x2, x3;
                q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
                const float qx = q4_fma(q0, x0, q4_fma(q1, x1, q4_fma(q2, x2, q3 * x3)));
                Q4_UNROLL
                for (int k = 0; k < MAX_NS; ++k) {
                    if (k == n_pre) {
                        part[k] += qx;
                    }
                }
                sq_x = q4_fma(x0, x0, q4_fma(x1, x1, q4_fma(x2, x2, q4_fma(x3, x3, sq_x))));
            }
        }
    } else {
        for (int e = tid; e < E; e += NT) {
            const float qv = qrow[e];
            Q4_UNROLL
            for (int k = 0; k < MAX_NS; ++k) {
                if (k < n_pre) {
                    part[k] += qv * a.states[k][(size_t) t * (size_t) E + (size_t) e];
                }
            }
            if (xrow != nullptr) {
                const float xv = xrow[e];
                const float qx = qv * xv;
                Q4_UNROLL
                for (int k = 0; k < MAX_NS; ++k) {
                    if (k == n_pre) {
                        part[k] += qx;
                    }
                }
                sq_x = q4x_fma(xv, xv, sq_x);
            }
        }
    }

    // Reduce partials across groups of 16 (or wave32 on HIP/CUDA -> 2x fewer LDS ops in warp 0).
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    constexpr int NW    = NT / 32;
    const int     w32   = tid >> 5;
    const int     l32   = tid & 31;
    Q4_UNROLL
    for (int k = 0; k < MAX_NS; ++k) {
        if (k < ns) {
            float s32 = q4_sum16(it, part[k]);
            s32       = s32 + q4_shfl_xor(it, s32, 16);
            if (l32 == 0) {
                red[k * NW + w32] = s32;
            }
        }
    }
    if (xrow != nullptr) {
        float s32 = q4_sum16(it, sq_x);
        s32       = s32 + q4_shfl_xor(it, s32, 16);
        if (l32 == 0) {
            red[16 * NW + w32] = s32;
        }
    }
    q4_sync(it);

    if (w32 == 0) {
        float inv_rms = 1.0f;
        if (xrow != nullptr) {
            float gs = 0.0f;
            for (int g = l16; g < NW; g += 16) {
                gs += red[16 * NW + g];
            }
            inv_rms = 1.0f / q4_sqrtf(q4_sum16(it, gs) / (float) E + a.eps);
        }
        float sc_k = q4_neg_inf();
        if (l16 < ns) {
            float d = 0.0f;
            for (int g = 0; g < NW; ++g) {
                d += red[l16 * NW + g];
            }
            if (xrow != nullptr && l16 == ns - 1) {
                d *= inv_rms;
            }
            sc_k = d * inv_sqrt_e;
        }
        float mx = sc_k;
        mx = q4_max(mx, q4_shfl_xor(it, mx, 8));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 4));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 2));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 1));
        const float ek    = (l16 < ns) ? ((a.fast_moe != 0) ? q4w34_fast_expf(sc_k - mx) : q4x_expf(sc_k - mx)) : 0.0f;
        const float denom = q4_sum16(it, ek);
        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        if (g16 == 0 && l16 < ns) {
            float w = ek * inv_d;
            if (xrow != nullptr && l16 == ns - 1) {
                w *= inv_rms;
            }
            sc_lds[l16] = w;
        }
    }
    q4_sync(it);
#else
    Q4_UNROLL
    for (int k = 0; k < MAX_NS; ++k) {
        if (k < ns) {
            const float s16 = q4_sum16(it, part[k]);
            if (l16 == 0) {
                red[k * NG + g16] = s16;
            }
        }
    }
    if (xrow != nullptr) {
        const float s16 = q4_sum16(it, sq_x);
        if (l16 == 0) {
            red[16 * NG + g16] = s16;
        }
    }
    q4_sync(it);

    if (q4_warp_id(it) == 0) {
        float inv_rms = 1.0f;
        if (xrow != nullptr) {
            float gs = 0.0f;
            for (int g = l16; g < NG; g += 16) {
                gs += red[16 * NG + g];
            }
            inv_rms = 1.0f / q4_sqrtf(q4_sum16(it, gs) / (float) E + a.eps);
        }
        float sc_k = q4_neg_inf();
        if (l16 < ns) {
            float d = 0.0f;
            for (int g = 0; g < NG; ++g) {
                d += red[l16 * NG + g];
            }
            if (xrow != nullptr && l16 == ns - 1) {
                d *= inv_rms;
            }
            sc_k = d * inv_sqrt_e;
        }
        float mx = sc_k;
        mx = q4_max(mx, q4_shfl_xor(it, mx, 8));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 4));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 2));
        mx = q4_max(mx, q4_shfl_xor(it, mx, 1));
        const float ek    = (l16 < ns) ? ((a.fast_moe != 0) ? q4w34_fast_expf(sc_k - mx) : q4x_expf(sc_k - mx)) : 0.0f;
        const float denom = q4_sum16(it, ek);
        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        if (g16 == 0 && l16 < ns) {
            float w = ek * inv_d;
            if (xrow != nullptr && l16 == ns - 1) {
                w *= inv_rms;
            }
            sc_lds[l16] = w;
        }
    }
    q4_sync(it);
#endif

    // Optional fused output RMSNorm when norm_ws[qi] != nullptr (supports qi = 0..2).
    const float * out_nw = (qi < 3) ? a.norm_ws[qi] : nullptr;
    float *       dst    = a.outs[qi] + (size_t) t * (size_t) E;
    if (out_nw != nullptr) {
        if ((E & 3) == 0) {
            const int e4 = E >> 2;
            if (e4 <= 2 * NT) {
                float r00 = 0.0f, r01 = 0.0f, r02 = 0.0f, r03 = 0.0f;
                float r10 = 0.0f, r11 = 0.0f, r12 = 0.0f, r13 = 0.0f;
                float sq_o = 0.0f;
                if (tid < e4) {
                    const int e0 = tid << 2;
                    for (int k = 0; k < n_pre; ++k) {
                        float s0, s1, s2, s3;
                        q4w34_ld4f(a.states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
                        const float c = sc_lds[k];
                        r00 = q4_fma(c, s0, r00); r01 = q4_fma(c, s1, r01);
                        r02 = q4_fma(c, s2, r02); r03 = q4_fma(c, s3, r03);
                    }
                    if (xrow != nullptr) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
                        const float c = sc_lds[ns - 1];
                        r00 = q4_fma(c, x0, r00); r01 = q4_fma(c, x1, r01);
                        r02 = q4_fma(c, x2, r02); r03 = q4_fma(c, x3, r03);
                    }
                    sq_o = q4_fma(r00, r00, q4_fma(r01, r01, q4_fma(r02, r02, q4_fma(r03, r03, sq_o))));
                }
                if (tid + NT < e4) {
                    const int e0 = (tid + NT) << 2;
                    for (int k = 0; k < n_pre; ++k) {
                        float s0, s1, s2, s3;
                        q4w34_ld4f(a.states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
                        const float c = sc_lds[k];
                        r10 = q4_fma(c, s0, r10); r11 = q4_fma(c, s1, r11);
                        r12 = q4_fma(c, s2, r12); r13 = q4_fma(c, s3, r13);
                    }
                    if (xrow != nullptr) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
                        const float c = sc_lds[ns - 1];
                        r10 = q4_fma(c, x0, r10); r11 = q4_fma(c, x1, r11);
                        r12 = q4_fma(c, x2, r12); r13 = q4_fma(c, x3, r13);
                    }
                    sq_o = q4_fma(r10, r10, q4_fma(r11, r11, q4_fma(r12, r12, q4_fma(r13, r13, sq_o))));
                }
                const float inv_o = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq_o, red) / (float) E + a.eps);
                if (tid < e4) {
                    const int e0 = tid << 2;
                    float     w0, w1, w2, w3;
                    q4w34_ld4f(out_nw + e0, w0, w1, w2, w3);
                    dst[e0 + 0] = (r00 * inv_o) * w0; dst[e0 + 1] = (r01 * inv_o) * w1;
                    dst[e0 + 2] = (r02 * inv_o) * w2; dst[e0 + 3] = (r03 * inv_o) * w3;
                }
                if (tid + NT < e4) {
                    const int e0 = (tid + NT) << 2;
                    float     w0, w1, w2, w3;
                    q4w34_ld4f(out_nw + e0, w0, w1, w2, w3);
                    dst[e0 + 0] = (r10 * inv_o) * w0; dst[e0 + 1] = (r11 * inv_o) * w1;
                    dst[e0 + 2] = (r12 * inv_o) * w2; dst[e0 + 3] = (r13 * inv_o) * w3;
                }
                return;
            }
            float sq_o = 0.0f;
            for (int i = tid; i < e4; i += NT) {
                const int e0 = i << 2;
                float     a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int k = 0; k < n_pre; ++k) {
                    float s0, s1, s2, s3;
                    q4w34_ld4f(a.states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
                    const float c = sc_lds[k];
                    a0 = q4_fma(c, s0, a0); a1 = q4_fma(c, s1, a1);
                    a2 = q4_fma(c, s2, a2); a3 = q4_fma(c, s3, a3);
                }
                if (xrow != nullptr) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
                    const float c = sc_lds[ns - 1];
                    a0 = q4_fma(c, x0, a0); a1 = q4_fma(c, x1, a1);
                    a2 = q4_fma(c, x2, a2); a3 = q4_fma(c, x3, a3);
                }
                dst[e0 + 0] = a0; dst[e0 + 1] = a1; dst[e0 + 2] = a2; dst[e0 + 3] = a3;
                sq_o = q4_fma(a0, a0, q4_fma(a1, a1, q4_fma(a2, a2, q4_fma(a3, a3, sq_o))));
            }
            const float inv_o = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq_o, red) / (float) E + a.eps);
            for (int e = tid; e < E; e += NT) {
                dst[e] = (dst[e] * inv_o) * out_nw[e];
            }
            return;
        }
        float sq_o = 0.0f;
        for (int e = tid; e < E; e += NT) {
            float acc = 0.0f;
            for (int k = 0; k < n_pre; ++k) {
                acc += sc_lds[k] * a.states[k][(size_t) t * (size_t) E + (size_t) e];
            }
            if (xrow != nullptr) {
                acc += sc_lds[ns - 1] * xrow[e];
            }
            dst[e] = acc;
            sq_o   = q4x_fma(acc, acc, sq_o);
        }
        const float inv_o = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq_o, red) / (float) E + a.eps);
        for (int e = tid; e < E; e += NT) {
            dst[e] = (dst[e] * inv_o) * out_nw[e];
        }
        return;
    }

    if ((E & 3) == 0) {
        const int e4 = E >> 2;
        for (int i = tid; i < e4; i += NT) {
            const int e0 = i << 2;
            float     a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k = 0; k < n_pre; ++k) {
                float s0, s1, s2, s3;
                q4w34_ld4f(a.states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
                const float c = sc_lds[k];
                a0 = q4_fma(c, s0, a0); a1 = q4_fma(c, s1, a1);
                a2 = q4_fma(c, s2, a2); a3 = q4_fma(c, s3, a3);
            }
            if (xrow != nullptr) {
                float x0, x1, x2, x3;
                q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
                const float c = sc_lds[ns - 1];
                a0 = q4_fma(c, x0, a0); a1 = q4_fma(c, x1, a1);
                a2 = q4_fma(c, x2, a2); a3 = q4_fma(c, x3, a3);
            }
            dst[e0 + 0] = a0; dst[e0 + 1] = a1; dst[e0 + 2] = a2; dst[e0 + 3] = a3;
        }
    } else {
        for (int e = tid; e < E; e += NT) {
            float acc = 0.0f;
            for (int k = 0; k < n_pre; ++k) {
                acc += sc_lds[k] * a.states[k][(size_t) t * (size_t) E + (size_t) e];
            }
            if (xrow != nullptr) {
                acc += sc_lds[ns - 1] * xrow[e];
            }
            dst[e] = acc;
        }
    }
}

template <int NT>
Q4_DEV void q4k_ik2_loop_ctrl(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int e = it.bx() * NT + it.tid();
    const int t = it.by();
    if (e >= a.E || t >= a.T) {
        return;
    }
    const size_t idx = (size_t) t * (size_t) a.E + (size_t) e;
    const float  fg  = q4w34_tanhf(a.f_pre[idx]);
    const float  gn  = q4w34_tanhf(a.g_pre[idx]);
    a.out[idx]       = (1.0f - fg) * a.x[idx] + gn * a.y_in[idx];
}

Q4W34_DEV_NOINLINE void q4k_ik2_shortconv_general(int c, int C, int taps, int T, int heads, const float * x_p,
                                                     const float * w_p, const float * d_p, float * h_p, float * o_p,
                                                     float * rec_p, int add_mode, const float * y_in) {
    float hist[8];
    float wf[8];
    for (int j = 0; j < taps - 1; ++j) {
        hist[j] = h_p[(size_t) j * (size_t) C + (size_t) c];
        if (rec_p != nullptr) {
            rec_p[(size_t) j * (size_t) C + (size_t) c] = hist[j];
        }
    }
    for (int j = 0; j < taps; ++j) {
        wf[j] = w_p[(size_t) c * (size_t) taps + (size_t) j];
    }
    const int hd_ch = (d_p != nullptr && heads > 0) ? (C / heads) : 1;
    const int h_idx = (d_p != nullptr && heads > 0) ? (c / hd_ch) : 0;

    for (int t = 0; t < T; ++t) {
        const size_t idx = (size_t) t * (size_t) C + (size_t) c;
        const float  cur = x_p[idx];
        if (rec_p != nullptr) {
            rec_p[(size_t) (taps - 1 + t) * (size_t) C + (size_t) c] = cur;
        }
        float acc = wf[taps - 1] * cur;
        for (int j = 0; j < taps - 1; ++j) {
            acc += wf[j] * hist[j];
        }
        if (d_p != nullptr) {
            const float * dh = d_p + ((size_t) t * (size_t) heads + (size_t) h_idx) * (size_t) taps;
            acc += dh[0] * cur;
            for (int lag = 1; lag < taps; ++lag) {
                acc += dh[lag] * hist[taps - 1 - lag];
            }
        }
        o_p[idx] = (add_mode != 0 && y_in != nullptr) ? (y_in[idx] + acc) : acc;
        for (int j = 0; j < taps - 2; ++j) {
            hist[j] = hist[j + 1];
        }
        if (taps > 1) {
            hist[taps - 2] = cur;
        }
    }
    for (int j = 0; j < taps - 1; ++j) {
        h_p[(size_t) j * (size_t) C + (size_t) c] = hist[j];
    }
}

template <int NT, bool TAPS4 = false>
Q4_DEV void q4k_ik2_shortconv(const q4_item & it, unsigned char * lds, const q4a_ik2 & a) {
    (void) lds;
    const int c = it.bx() * NT + it.tid();
    const int C = a.E;
    if (c >= C) {
        return;
    }
    const int taps = (a.taps > 8) ? 8 : a.taps;
    if (taps <= 0) {
        return;
    }
    if constexpr (TAPS4) {
        float h0 = a.hist[(size_t) 0 * (size_t) C + (size_t) c];
        float h1 = a.hist[(size_t) 1 * (size_t) C + (size_t) c];
        float h2 = a.hist[(size_t) 2 * (size_t) C + (size_t) c];
        if (a.rec_out != nullptr) {
            a.rec_out[(size_t) 0 * (size_t) C + (size_t) c] = h0;
            a.rec_out[(size_t) 1 * (size_t) C + (size_t) c] = h1;
            a.rec_out[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        }
        float w0, w1, w2, w3;
        q4w34_ld4f(a.w + (size_t) c * 4u, w0, w1, w2, w3);
        const int heads = a.H;
        const int hd_ch = (a.dyn != nullptr && heads > 0) ? (C / heads) : 1;
        const int h_idx = (a.dyn != nullptr && heads > 0) ? (c / hd_ch) : 0;
        for (int t = 0; t < a.T; ++t) {
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            const float  cur = a.x[idx];
            if (a.rec_out != nullptr) {
                a.rec_out[(size_t) (3 + t) * (size_t) C + (size_t) c] = cur;
            }
            float acc = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            if (a.dyn != nullptr) {
                const float * dh = a.dyn + ((size_t) t * (size_t) heads + (size_t) h_idx) * 4u;
                acc              = q4_fma(dh[0], cur, q4_fma(dh[1], h2, q4_fma(dh[2], h1, q4_fma(dh[3], h0, acc))));
            }
            a.out[idx] = acc;
            h0 = h1; h1 = h2; h2 = cur;
        }
        a.hist[(size_t) 0 * (size_t) C + (size_t) c] = h0;
        a.hist[(size_t) 1 * (size_t) C + (size_t) c] = h1;
        a.hist[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        return;
    } else {
        q4k_ik2_shortconv_general(c, C, taps, a.T, a.H, a.x, a.w, a.dyn, a.hist, a.out, a.rec_out, 0, nullptr);
    }
}

Q4_HD size_t q4a_ik2_head_prep_lds(int32_t nt, int32_t head_dim = 0) {
    size_t b = q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    if (head_dim > 0) {
        b = q4a_lds_step(b, (size_t) head_dim * sizeof(float));
    }
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_head_prep(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_head_prep: NT multiple of 64");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) {
        return;
    }
    float * const red      = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int     D        = a.D;
    const int     pos0     = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int     dst_row0 = (a.dst_row_from_pos != 0 && a.d_pos != nullptr) ? a.d_pos[0] : a.dst_row0;
    const float * src      = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    float *       dst      = a.out + ((size_t) (dst_row0 + t) * (size_t) a.H + (size_t) h) * (size_t) D;

    if (a.mode == 0) {
        const float * wrow = (a.w != nullptr) ? (a.w + (size_t) h * (size_t) D) : nullptr;
        float         sq   = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            sq += v * v;
        }
        const float norm = q4_sqrtf(q4_block_sum16<NT>(it, sq, red));
        float       sc   = (a.clip_th > 0.0f) ? (a.clip_th / (norm + 1e-6f)) : 1.0f;
        if (sc > 1.0f) {
            sc = 1.0f;
        }
        if (a.apply_tau != 0 && a.log_floor > 0) {
            const float ratio = (float) (pos0 + t + 1) / (float) a.log_floor;
            if (ratio > 1.0f) {
                sc *= (1.0f + a.log_alpha * q4_logf(ratio));
            }
        }
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            dst[i]        = v * sc;
        }
    } else {
        float sq = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = src[i];
            sq += v * v;
        }
        const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) D + a.eps);
        for (int i = tid; i < D; i += NT) {
            dst[i] = src[i] * inv_rms;
        }
    }
}

Q4_HD size_t q4a_ik2_attn_lds(int32_t nt, int32_t head_dim, int32_t d_rel) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) 4u * (size_t) head_dim * sizeof(float));  // 4-warp acc or q_buf + acc
    b        = q4a_lds_step(b, (size_t) d_rel * sizeof(float));
    b        = q4a_lds_step(b, (size_t) (Q4_RED_FLOATS(nt) + 8) * sizeof(float));
    return b;
}

constexpr int q4k_ik2_attn_splits = 8;

Q4_HD bool q4k_ik2_batch_pos_valid(int64_t pos0_64, int32_t T, int32_t kv_cap) {
    return (pos0_64 >= 0) && (T > 0) &&
           (kv_cap <= 0 || pos0_64 + static_cast<int64_t>(T) <= static_cast<int64_t>(kv_cap));
}

// Split-KV stage 1 for T <= 8, D == 128, dense contiguous cache: grid (H, T, 8), NT = 128.
// Writes partial (mw, dw, acc[128]) per split to ((float *) a.aux_out) at stride 130 floats.
template <int NT>
Q4_DEV void q4k_ik2_attn_split_p1(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    static_assert(NT == 128, "q4k_ik2_attn_split_p1: NT == 128");
    const int h   = it.bx();
    const int t   = it.by();
    const int sk  = it.bz();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T || sk >= q4k_ik2_attn_splits) return;
    const int H     = a.H;
    const int KVH   = a.KVH;
    const int d_rel = a.d_rel;
    const int kvh   = h / (H / KVH);
    const int64_t pos0   = static_cast<int64_t>((a.d_pos != nullptr) ? a.d_pos[0] : a.pos0);
    const bool pos_valid = q4k_ik2_batch_pos_valid(pos0, a.T, a.kv_cap);
    const int pt         = pos_valid ? static_cast<int>(pos0 + static_cast<int64_t>(t)) : -1;

    float * const w_acc = q4_lds_take<float>(lds, 4u * 128u);
    float * const r_buf = q4_lds_take<float>(lds, (size_t) d_rel);
    float * const w_md  = q4_lds_take<float>(lds, 8u);

    const int     w     = tid >> 5;
    const int     lane  = tid & 31;
    const int     l16   = lane & 15;
    const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) lane * 4u;
    float         q0, q1, q2, q3;
    q4w34_ld4f(q_src, q0, q1, q2, q3);

    const float * r_src = a.r + ((size_t) t * (size_t) H + (size_t) h) * (size_t) d_rel;
    const bool    rel16 = (d_rel == 16);
    float         r_reg = 0.0f;
    if (rel16) {
        r_reg = r_src[l16];
    } else {
        for (int u = tid; u < d_rel; u += NT) r_buf[u] = r_src[u];
        q4_sync(it);
    }

    const int   lo       = !pos_valid ? 1 : ((a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0);
    const int   hi       = !pos_valid ? 0 : pt;
    const float scale    = 1.0f / q4_sqrtf(128.0f);
    const bool  fast_exp = (a.fast_moe != 0);

    float mw   = q4_neg_inf();
    float dw   = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto do_exp = [fast_exp](float x) -> float {
        return fast_exp ? q4w34_fast_expf(x) : q4x_expf(x);
    };

    auto ld4_kv = [&](const float * base, int row_s, float & v0, float & v1, float & v2, float & v3) {
        if (a.kv_fmt == 1) {
            uint64_t w64 = 0u;
            memcpy(&w64,
                   reinterpret_cast<const uint16_t *>(base) +
                       ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u,
                   sizeof(w64));
            const uint32_t w0 = (uint32_t) (w64 & 0xffffffffull);
            const uint32_t w1 = (uint32_t) (w64 >> 32);
            v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
            v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
            v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
            v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
        } else if (a.kv_fmt == 2) {
            const uint8_t * head_u8 = reinterpret_cast<const uint8_t *>(base) +
                                      ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 4u * 33u;
            const int blk = (lane * 4) >> 5;
            const int sub = (lane * 4) & 31;
            const uint8_t * b = head_u8 + (size_t) blk * 33u;
            const float sc = q4w_ue8m0_to_f32(b[0]);
            v0 = q4w_e4m3_to_f32(b[1 + sub + 0]) * sc;
            v1 = q4w_e4m3_to_f32(b[1 + sub + 1]) * sc;
            v2 = q4w_e4m3_to_f32(b[1 + sub + 2]) * sc;
            v3 = q4w_e4m3_to_f32(b[1 + sub + 3]) * sc;
        } else {
            const size_t kv_off = ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
            q4w34_ld4f(base + kv_off, v0, v1, v2, v3);
        }
    };

    auto step_kv = [&](float k0, float k1, float k2, float k3,
                       float v0, float v1, float v2, float v3,
                       float bp_in, int s_cur) {
        const float dp  = q4_fma(q0, k0, q4_fma(q1, k1, q4_fma(q2, k2, q3 * k3)));
        float       dot = q4_sum16(it, dp);
        dot             = dot + q4_shfl_xor(it, dot, 16);

        float     bias = 0.0f;
        const int dist = pt - s_cur;
        if (dist < a.extent && a.rel_proj != nullptr) {
            if (rel16) {
                bias = q4_sum16(it, bp_in);
            } else {
                const float * rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                float         bp = 0.0f;
                for (int u = l16; u < d_rel; u += 16) bp = q4_fma(r_buf[u], rp[u], bp);
                bias = q4_sum16(it, bp);
            }
        }

        const float score = dot * scale + bias;
        if (score <= -3.4028234e38f) {
            return;
        }
        float       alpha = 1.0f;
        float       wt    = 0.0f;
        if (dw == 0.0f) {
            mw = score; dw = 1.0f; alpha = 0.0f; wt = 1.0f;
        } else if (score > mw) {
            alpha = do_exp(mw - score);
            mw = score;
            dw = dw * alpha + 1.0f;
            wt = 1.0f;
        } else {
            wt = do_exp(score - mw);
            dw += wt;
        }
        acc0 = q4_fma(wt, v0, acc0 * alpha);
        acc1 = q4_fma(wt, v1, acc1 * alpha);
        acc2 = q4_fma(wt, v2, acc2 * alpha);
        acc3 = q4_fma(wt, v3, acc3 * alpha);
    };

    constexpr int stride = q4k_ik2_attn_splits * 4;  // 32 positions per step across 8 splits x 4 warps
    int s = lo + sk * 4 + w;
    for (; s + stride <= hi; s += 2 * stride) {
        float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
        float kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3;
        ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
        ld4_kv(a.v, s, va0, va1, va2, va3);
        ld4_kv(a.k, s + stride, kb0, kb1, kb2, kb3);
        ld4_kv(a.v, s + stride, vb0, vb1, vb2, vb3);
        float bpa = 0.0f, bpb = 0.0f;
        if (rel16 && a.rel_proj != nullptr) {
            const int da = pt - s;
            const int db = pt - (s + stride);
            if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
            if (db < a.extent) bpb = r_reg * a.rel_proj[(size_t) db * 16u + (size_t) l16];
        }
        step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
        step_kv(kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, bpb, s + stride);
    }
    if (s <= hi) {
        float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
        ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
        ld4_kv(a.v, s, va0, va1, va2, va3);
        float bpa = 0.0f;
        if (rel16 && a.rel_proj != nullptr) {
            const int da = pt - s;
            if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
        }
        step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
    }

    float * dst_w = w_acc + (size_t) w * 128u + (size_t) lane * 4u;
    dst_w[0] = acc0; dst_w[1] = acc1; dst_w[2] = acc2; dst_w[3] = acc3;
    if (lane == 0) {
        w_md[w]     = mw;
        w_md[4 + w] = dw;
    }
    q4_sync(it);

    float m_sk = q4_neg_inf();
    Q4_UNROLL
    for (int ww = 0; ww < 4; ++ww) {
        if (w_md[4 + ww] > 0.0f && w_md[ww] > m_sk) m_sk = w_md[ww];
    }
    float d_sk = 0.0f;
    float o_sk = 0.0f;
    if (m_sk > -3.4028234e38f) {
        Q4_UNROLL
        for (int ww = 0; ww < 4; ++ww) {
            const float dww = w_md[4 + ww];
            if (dww > 0.0f) {
                const float scw = do_exp(w_md[ww] - m_sk);
                d_sk += dww * scw;
                o_sk = q4_fma(w_acc[ww * 128 + tid], scw, o_sk);
            }
        }
    }
    float * const slot = static_cast<float *>(a.aux_out) +
                         (((size_t) t * (size_t) H + (size_t) h) * (size_t) q4k_ik2_attn_splits + (size_t) sk) * 130u;
    slot[2 + tid] = o_sk;
    if (tid == 0) {
        slot[0] = m_sk;
        slot[1] = d_sk;
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Fused 8-split RDNA HIP decode/verify attention (grid (H, T, q4k_ik2_attn_splits), NT=128):
// keeps full 8*H*T WG parallelism (192 WGs at T=1 on 24-head models) and performs the p2 merge
// directly on the last arriving split WG (zero split_p2 launch, zero spin-wait).
template <int NT>
Q4_DEV void q4k_ik2_attn_split_fused_hip(const q4_item & it, unsigned char * lds, const q4a_ik2 a,
                                         uint32_t * split_done) {
    static_assert(NT == 128, "q4k_ik2_attn_split_fused_hip: NT == 128");
    const int h   = it.bx();
    const int t   = it.by();
    const int sk  = it.bz();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T || sk >= q4k_ik2_attn_splits) return;
    const int H     = a.H;
    const int KVH   = a.KVH;
    const int d_rel = a.d_rel;
    const int kvh   = h / (H / KVH);
    const int64_t pos0   = static_cast<int64_t>((a.d_pos != nullptr) ? a.d_pos[0] : a.pos0);
    const bool pos_valid = q4k_ik2_batch_pos_valid(pos0, a.T, a.kv_cap);
    const int pt         = pos_valid ? static_cast<int>(pos0 + static_cast<int64_t>(t)) : -1;

    float * const w_acc = q4_lds_take<float>(lds, 4u * 128u);
    float * const r_buf = q4_lds_take<float>(lds, (size_t) d_rel);
    float * const w_md  = q4_lds_take<float>(lds, 8u);

    const int     w     = tid >> 5;
    const int     lane  = tid & 31;
    const int     l16   = lane & 15;
    const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) lane * 4u;
    float         q0, q1, q2, q3;
    q4w34_ld4f(q_src, q0, q1, q2, q3);

    const float * r_src = a.r + ((size_t) t * (size_t) H + (size_t) h) * (size_t) d_rel;
    const bool    rel16 = (d_rel == 16);
    float         r_reg = 0.0f;
    if (rel16) {
        r_reg = r_src[l16];
    } else {
        for (int u = tid; u < d_rel; u += NT) r_buf[u] = r_src[u];
        q4_sync(it);
    }

    // Keep split_done arrival balanced even on out-of-bounds device pos (empty KV loop, zero OOB reads).
    const int   lo       = !pos_valid ? 1 : ((a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0);
    const int   hi       = !pos_valid ? 0 : pt;
    const float scale    = 1.0f / q4_sqrtf(128.0f);
    const bool  fast_exp = (a.fast_moe != 0);

    float mw   = q4_neg_inf();
    float dw   = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto do_exp = [fast_exp](float x) -> float {
        return fast_exp ? q4w34_fast_expf(x) : q4x_expf(x);
    };

    auto ld4_kv = [&](const float * base, int row_s, float & v0, float & v1, float & v2, float & v3) {
        if (a.kv_fmt == 1) {
            uint64_t w64 = 0u;
            memcpy(&w64,
                   reinterpret_cast<const uint16_t *>(base) +
                       ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u,
                   sizeof(w64));
            const uint32_t w0 = (uint32_t) (w64 & 0xffffffffull);
            const uint32_t w1 = (uint32_t) (w64 >> 32);
            v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
            v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
            v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
            v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
        } else if (a.kv_fmt == 2) {
            const uint8_t * head_u8 = reinterpret_cast<const uint8_t *>(base) +
                                      ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 4u * 33u;
            const int blk = (lane * 4) >> 5;
            const int sub = (lane * 4) & 31;
            const uint8_t * b = head_u8 + (size_t) blk * 33u;
            const float sc = q4w_ue8m0_to_f32(b[0]);
            v0 = q4w_e4m3_to_f32(b[1 + sub + 0]) * sc;
            v1 = q4w_e4m3_to_f32(b[1 + sub + 1]) * sc;
            v2 = q4w_e4m3_to_f32(b[1 + sub + 2]) * sc;
            v3 = q4w_e4m3_to_f32(b[1 + sub + 3]) * sc;
        } else {
            const size_t kv_off = ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
            q4w34_ld4f(base + kv_off, v0, v1, v2, v3);
        }
    };

    auto step_kv = [&](float k0, float k1, float k2, float k3,
                       float v0, float v1, float v2, float v3,
                       float bp_in, int s_cur) {
        const float dp  = q4_fma(q0, k0, q4_fma(q1, k1, q4_fma(q2, k2, q3 * k3)));
        float       dot = q4_sum16(it, dp);
        dot             = dot + q4_shfl_xor(it, dot, 16);

        float     bias = 0.0f;
        const int dist = pt - s_cur;
        if (dist < a.extent && a.rel_proj != nullptr) {
            if (rel16) {
                bias = q4_sum16(it, bp_in);
            } else {
                const float * rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                float         bp = 0.0f;
                for (int u = l16; u < d_rel; u += 16) bp = q4_fma(r_buf[u], rp[u], bp);
                bias = q4_sum16(it, bp);
            }
        }

        const float score = dot * scale + bias;
        if (score <= -3.4028234e38f) {
            return;
        }
        float       alpha = 1.0f;
        float       wt    = 0.0f;
        if (dw == 0.0f) {
            mw = score; dw = 1.0f; alpha = 0.0f; wt = 1.0f;
        } else if (score > mw) {
            alpha = do_exp(mw - score);
            mw = score;
            dw = dw * alpha + 1.0f;
            wt = 1.0f;
        } else {
            wt = do_exp(score - mw);
            dw += wt;
        }
        acc0 = q4_fma(wt, v0, acc0 * alpha);
        acc1 = q4_fma(wt, v1, acc1 * alpha);
        acc2 = q4_fma(wt, v2, acc2 * alpha);
        acc3 = q4_fma(wt, v3, acc3 * alpha);
    };

    constexpr int stride = q4k_ik2_attn_splits * 4;
    int s = lo + sk * 4 + w;
    for (; s + stride <= hi; s += 2 * stride) {
        float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
        float kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3;
        ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
        ld4_kv(a.v, s, va0, va1, va2, va3);
        ld4_kv(a.k, s + stride, kb0, kb1, kb2, kb3);
        ld4_kv(a.v, s + stride, vb0, vb1, vb2, vb3);
        float bpa = 0.0f, bpb = 0.0f;
        if (rel16 && a.rel_proj != nullptr) {
            const int da = pt - s;
            const int db = pt - (s + stride);
            if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
            if (db < a.extent) bpb = r_reg * a.rel_proj[(size_t) db * 16u + (size_t) l16];
        }
        step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
        step_kv(kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, bpb, s + stride);
    }
    if (s <= hi) {
        float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
        ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
        ld4_kv(a.v, s, va0, va1, va2, va3);
        float bpa = 0.0f;
        if (rel16 && a.rel_proj != nullptr) {
            const int da = pt - s;
            if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
        }
        step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
    }

    float * dst_w = w_acc + (size_t) w * 128u + (size_t) lane * 4u;
    dst_w[0] = acc0; dst_w[1] = acc1; dst_w[2] = acc2; dst_w[3] = acc3;
    if (lane == 0) {
        w_md[w]     = mw;
        w_md[4 + w] = dw;
    }
    q4_sync(it);

    float m_sk = q4_neg_inf();
    Q4_UNROLL
    for (int ww = 0; ww < 4; ++ww) {
        if (w_md[4 + ww] > 0.0f && w_md[ww] > m_sk) m_sk = w_md[ww];
    }
    float d_sk = 0.0f;
    float o_sk = 0.0f;
    if (m_sk > -3.4028234e38f) {
        Q4_UNROLL
        for (int ww = 0; ww < 4; ++ww) {
            const float dww = w_md[4 + ww];
            if (dww > 0.0f) {
                const float scw = do_exp(w_md[ww] - m_sk);
                d_sk += dww * scw;
                o_sk = q4_fma(w_acc[ww * 128 + tid], scw, o_sk);
            }
        }
    }
    float * const base = static_cast<float *>(a.aux_out) +
                         ((size_t) t * (size_t) H + (size_t) h) * (size_t) q4k_ik2_attn_splits * 130u;
    float * const slot = base + (size_t) sk * 130u;
    slot[2 + tid] = o_sk;
    if (tid == 0) {
        slot[0] = m_sk;
        slot[1] = d_sk;
    }
    q4_sync(it);

    // Last arriving split WG performs the exact p2 merge and resets the arrival counter.
    __shared__ uint32_t s_is_last;
    if (tid == 0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t arrived =
            __hip_atomic_fetch_add(&split_done[(size_t) t * (size_t) H + (size_t) h], 1u,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_is_last = (arrived == (uint32_t) q4k_ik2_attn_splits) ? 1u : 0u;
        if (s_is_last != 0u) {
            __hip_atomic_store(&split_done[(size_t) t * (size_t) H + (size_t) h], 0u,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    q4_sync(it);
    if (s_is_last == 0u) return;

    const float sink_m   = a.sinks[(size_t) t * (size_t) H + (size_t) h];
    const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
    float       m_all    = has_sink ? sink_m : q4_neg_inf();
    float       ms[q4k_ik2_attn_splits];
    float       ds[q4k_ik2_attn_splits];
    Q4_UNROLL
    for (int s2 = 0; s2 < q4k_ik2_attn_splits; ++s2) {
        ms[s2] = base[s2 * 130 + 0];
        ds[s2] = base[s2 * 130 + 1];
        if (ds[s2] > 0.0f && ms[s2] > m_all) m_all = ms[s2];
    }
    float d_all = (has_sink && m_all > -3.4028234e38f) ? do_exp(sink_m - m_all) : 0.0f;
    float o_val = 0.0f;
    if (m_all > -3.4028234e38f) {
        Q4_UNROLL
        for (int s2 = 0; s2 < q4k_ik2_attn_splits; ++s2) {
            if (ds[s2] > 0.0f) {
                const float sc = do_exp(ms[s2] - m_all);
                d_all += ds[s2] * sc;
                o_val = q4_fma(base[s2 * 130 + 2 + tid], sc, o_val);
            }
        }
    }
    const size_t o_idx = ((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) tid;
    float        ov    = (pos_valid && d_all > 0.0f) ? (o_val / d_all) : 0.0f;
    if (pos_valid && a.gate != nullptr) {
        const float gv = a.gate[o_idx];
        ov *= fast_exp ? q4w34_fast_sigmoid(gv) : q4x_sigmoid(gv);
    }
    a.out[o_idx] = ov;
}
#endif

// Split-KV stage 2 merge: grid (H, T, 1), NT = 128.
template <int NT>
Q4_DEV void q4k_ik2_attn_split_p2(const q4_item & it, const q4a_ik2 a) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    static_assert(NT == 128, "q4k_ik2_attn_split_p2: NT == 128");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) return;
    const int     H         = a.H;
    const int64_t pos0_64   = static_cast<int64_t>((a.d_pos != nullptr) ? a.d_pos[0] : a.pos0);
    const bool    pos_valid = q4k_ik2_batch_pos_valid(pos0_64, a.T, a.kv_cap);
    const bool    fast_exp  = (a.fast_moe != 0);
    auto do_exp = [fast_exp](float x) -> float {
        return fast_exp ? q4w34_fast_expf(x) : q4x_expf(x);
    };
    const float * const base = static_cast<const float *>(a.aux_out) +
                               ((size_t) t * (size_t) H + (size_t) h) * (size_t) q4k_ik2_attn_splits * 130u;
    const float sink_m   = a.sinks[(size_t) t * (size_t) H + (size_t) h];
    const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
    float       m_all    = has_sink ? sink_m : q4_neg_inf();
    float       ms[q4k_ik2_attn_splits];
    float       ds[q4k_ik2_attn_splits];
    Q4_UNROLL
    for (int sk = 0; sk < q4k_ik2_attn_splits; ++sk) {
        ms[sk] = base[sk * 130 + 0];
        ds[sk] = base[sk * 130 + 1];
        if (ds[sk] > 0.0f && ms[sk] > m_all) m_all = ms[sk];
    }
    float d_all = (has_sink && m_all > -3.4028234e38f) ? do_exp(sink_m - m_all) : 0.0f;
    float o_val = 0.0f;
    if (m_all > -3.4028234e38f) {
        Q4_UNROLL
        for (int sk = 0; sk < q4k_ik2_attn_splits; ++sk) {
            if (ds[sk] > 0.0f) {
                const float sc = do_exp(ms[sk] - m_all);
                d_all += ds[sk] * sc;
                o_val = q4_fma(base[sk * 130 + 2 + tid], sc, o_val);
            }
        }
    }
    float         ov    = (pos_valid && d_all > 0.0f) ? (o_val / d_all) : 0.0f;
    const float * g_row = (a.gate != nullptr) ? (a.gate + ((size_t) t * (size_t) H + (size_t) h) * 128u) : nullptr;
    if (pos_valid && g_row != nullptr) {
        ov *= fast_exp ? q4w34_fast_sigmoid(g_row[tid]) : q4x_sigmoid(g_row[tid]);
    }
    a.out[((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) tid] = ov;
#else
    (void) it; (void) a;
#endif
}


// RDNA3/3.5/4 WMMA FlashAttention for Inkling-2 prefill (D==128, BM=64 queries, BN=16 keys, 4 waves, ~20 KiB LDS).
// Supports causal + sliding window + d_rel relative bias + attention sinks + optional sigmoid output gate.
Q4_HD size_t q4k_ik2_attn_wmma_rdna_lds(int d_rel) {
    auto a32 = [](size_t n) -> size_t { return (n + 31u) & ~(size_t) 31u; };
    const size_t dr = (d_rel > 0) ? (size_t) d_rel : 16u;
    size_t b = 0;
    b += a32(16u * 136u * sizeof(uint16_t));       // s_k[16][136]
    b += a32(16u * 136u * sizeof(uint16_t));       // s_v[16][136]
    b += a32(4u * 16u * 24u * sizeof(uint16_t));   // s_p[4][16][24]
    b += a32(4u * 256u * sizeof(float));           // s_s[4][256]
    b += a32(64u * dr * sizeof(float));            // s_r[64][d_rel]
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_attn_wmma_rdna(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 128, "q4k_ik2_attn_wmma_rdna: NT == 128");
    typedef _Float16 q4ik_h16 __attribute__((ext_vector_type(16)));
    typedef _Float16 q4ik_h8  __attribute__((ext_vector_type(8), unused));
    typedef float    q4ik_f8  __attribute__((ext_vector_type(8)));

    const int h      = it.bx();
    const int t0     = it.by() * 64;
    const int tid    = it.tid();
    if (h >= a.H || t0 >= a.T) return;
    const int nt_loc = (a.T - t0 < 64) ? (a.T - t0) : 64;
    const int H      = a.H;
    const int KVH    = a.KVH;
    const int kvh    = h / (H / KVH);
    const int d_rel     = a.d_rel;
    const int pos0      = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int64_t pos0_64 = static_cast<int64_t>(pos0);
    if (!q4k_ik2_batch_pos_valid(pos0_64, a.T, a.kv_cap)) {
        for (int qi = 0; qi < nt_loc; ++qi) {
            float * const dst = a.out + ((size_t) (t0 + qi) * (size_t) H + (size_t) h) * 128u;
            for (int d = tid; d < 128; d += NT) dst[d] = 0.0f;
        }
        return;
    }
    const int w      = tid >> 5;   // 0..3 (each wave owns 16 queries)
    const int lane   = tid & 31;
    const int row    = lane & 15;
    const int hi     = lane >> 4;  // 0..1

    auto take32 = [](unsigned char *& p, size_t nbytes) -> void * {
        void * r = p;
        p += (nbytes + 31u) & ~(size_t) 31u;
        return r;
    };
    unsigned char * p_lds = lds;
    uint16_t * s_k = static_cast<uint16_t *>(take32(p_lds, 16u * 136u * sizeof(uint16_t)));
    uint16_t * s_v = static_cast<uint16_t *>(take32(p_lds, 16u * 136u * sizeof(uint16_t)));
    uint16_t * s_p = static_cast<uint16_t *>(take32(p_lds, 4u * 16u * 24u * sizeof(uint16_t)));
    float *    s_s = static_cast<float *>(take32(p_lds, 4u * 256u * sizeof(float)));
    float *    s_r = static_cast<float *>(take32(p_lds, 64u * (size_t) (d_rel > 0 ? d_rel : 16) * sizeof(float)));

    auto clamp_f16 = [](float v) -> uint16_t {
        if (v > 65500.0f) v = 65500.0f;
        if (v < -65500.0f) v = -65500.0f;
        return q4_f32_to_f16(v);
    };
    auto u16_to_h = [](uint16_t u) -> _Float16 {
        return __builtin_bit_cast(_Float16, u);
    };
    auto mma_row = [](int i, int h_half) -> int {
#if defined(__GFX12__)
        return h_half * 8 + i;
#else
        return 2 * i + h_half;
#endif
    };
    auto do_wmma = [](auto af, auto bf, q4ik_f8 acc) -> q4ik_f8 {
#if defined(__GFX12__)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
    };

    if (d_rel > 0 && a.r != nullptr) {
        const int tot_r = nt_loc * d_rel;
        for (int idx = tid; idx < tot_r; idx += NT) {
            const int qi = idx / d_rel;
            const int u  = idx % d_rel;
            s_r[(size_t) qi * (size_t) d_rel + (size_t) u] =
                a.r[((size_t) (t0 + qi) * (size_t) H + (size_t) h) * (size_t) d_rel + (size_t) u];
        }
    }

#if defined(__GFX12__)
    q4ik_h8 q_frag[8];
#else
    q4ik_h16 q_frag[8];
#endif
    const int qt_lane = w * 16 + row;
    const float * const q_ptr =
        (qt_lane < nt_loc) ? (a.q + ((size_t) (t0 + qt_lane) * (size_t) H + (size_t) h) * 128u) : nullptr;
    Q4_UNROLL
    for (int d = 0; d < 8; ++d) {
#if defined(__GFX12__)
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            q_frag[d][k] = u16_to_h(q_ptr != nullptr ? clamp_f16(q_ptr[d * 16 + hi * 8 + k]) : 0u);
        }
#else
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) {
            q_frag[d][k] = u16_to_h(q_ptr != nullptr ? clamp_f16(q_ptr[d * 16 + k]) : 0u);
        }
#endif
    }

    q4ik_f8 o_acc[8];
    Q4_UNROLL
    for (int d = 0; d < 8; ++d) o_acc[d] = q4ik_f8{};

    float m_loc[8];
    float l_loc[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        m_loc[i] = q4_neg_inf();
        l_loc[i] = 0.0f;
    }

    const int pt0   = pos0 + t0;
    const int pt_hi = pos0 + t0 + nt_loc - 1;
    const int lo    = (a.window > 0 && pt0 + 1 > a.window) ? (pt0 + 1 - a.window) : 0;
    const int hi_k  = pt_hi;
    const float scale = 1.0f / q4_sqrtf(128.0f);
    constexpr float kLog2E = 1.44269504088896340736f;

    uint16_t * const ws_p = s_p + (size_t) w * 16u * 24u;
    float * const    ws_s = s_s + (size_t) w * 256u;
    const uint16_t * const k16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.k) : nullptr;
    const uint16_t * const v16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.v) : nullptr;
    const int tw0 = w * 16;

    q4_sync(it);

    for (int s0 = lo; s0 <= hi_k; s0 += 16) {
        for (int p = tid; p < 16 * 32; p += NT) {
            const int rk = p >> 5;
            const int dc = (p & 31) * 4;
            const int ks = s0 + rk;
            uint16_t * kd = s_k + (size_t) rk * 136u + (size_t) dc;
            uint16_t * vd = s_v + (size_t) rk * 136u + (size_t) dc;
            if (ks <= hi_k) {
                const size_t off = ((size_t) ks * (size_t) KVH + (size_t) kvh) * 128u + (size_t) dc;
                if (k16_base != nullptr) {
                    uint64_t kv, vv;
                    __builtin_memcpy(&kv, k16_base + off, 8);
                    __builtin_memcpy(&vv, v16_base + off, 8);
                    __builtin_memcpy(kd, &kv, 8);
                    __builtin_memcpy(vd, &vv, 8);
                } else {
                    float kf[4], vf[4];
                    __builtin_memcpy(kf, a.k + off, 16);
                    __builtin_memcpy(vf, a.v + off, 16);
                    kd[0] = clamp_f16(kf[0]); kd[1] = clamp_f16(kf[1]); kd[2] = clamp_f16(kf[2]); kd[3] = clamp_f16(kf[3]);
                    vd[0] = clamp_f16(vf[0]); vd[1] = clamp_f16(vf[1]); vd[2] = clamp_f16(vf[2]); vd[3] = clamp_f16(vf[3]);
                }
            } else {
                const uint64_t z = 0u;
                __builtin_memcpy(kd, &z, 8);
                __builtin_memcpy(vd, &z, 8);
            }
        }
        q4_sync(it);

        const int w_nt = (nt_loc - tw0 > 16) ? 16 : (nt_loc - tw0);
        const int w_pt_hi = pt0 + tw0 + (w_nt > 0 ? (w_nt - 1) : 0);
        if (w_nt > 0 && s0 <= w_pt_hi) {
            q4ik_f8 s_acc{};
            Q4_UNROLL
            for (int d = 0; d < 8; ++d) {
#if defined(__GFX12__)
                q4ik_h8 kf;
                const uint16_t * kp = s_k + (size_t) row * 136u + (size_t) (d * 16 + hi * 8);
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) kf[k] = u16_to_h(kp[k]);
#else
                q4ik_h16 kf;
                const uint16_t * kp = s_k + (size_t) row * 136u + (size_t) (d * 16);
                Q4_UNROLL
                for (int k = 0; k < 16; ++k) kf[k] = u16_to_h(kp[k]);
#endif
                s_acc = do_wmma(q_frag[d], kf, s_acc);
            }
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                ws_s[(size_t) mma_row(i, hi) * 16u + (size_t) row] = s_acc[i];
            }

            float a_loc[8];
            const int rk = row;
            const int ks = s0 + rk;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int qr = mma_row(i, hi);
                const int qi = tw0 + qr;
                const int pt = pt0 + qi;
                const int lo_q = (a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0;
                const bool valid = (qi < nt_loc) && (ks >= lo_q) && (ks <= pt);
                float sc = q4_neg_inf();
                if (valid) {
                    float bias = 0.0f;
                    const int dist = pt - ks;
                    if (dist < a.extent && a.rel_proj != nullptr && d_rel > 0) {
                        const float * const rq = s_r + (size_t) qi * (size_t) d_rel;
                        const float * const rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                        if (d_rel == 16) {
                            Q4_UNROLL
                            for (int u = 0; u < 16; ++u) bias = q4_fma(rq[u], rp[u], bias);
                        } else {
                            for (int u = 0; u < d_rel; ++u) bias = q4_fma(rq[u], rp[u], bias);
                        }
                    }
                    sc = ws_s[(size_t) qr * 16u + (size_t) rk] * scale + bias;
                }
                float blk_max = sc;
                float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
                float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
                float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
                float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

                const float m_old = m_loc[i];
                const float m_new = (blk_max > m_old) ? blk_max : m_old;
                const float p_val = (valid && !(sc <= -3.4028234e38f) && !(m_new <= -3.4028234e38f))
                                        ? exp2f((sc - m_new) * kLog2E)
                                        : 0.0f;
                const float blk_l = q4_sum16(it, p_val);
                const float alpha = (l_loc[i] > 0.0f && !(m_new <= -3.4028234e38f))
                                        ? exp2f((m_old - m_new) * kLog2E)
                                        : 0.0f;
                a_loc[i] = alpha;
                l_loc[i] = l_loc[i] * alpha + blk_l;
                m_loc[i] = m_new;
                ws_p[(size_t) qr * 24u + (size_t) rk] = q4_f32_to_f16(p_val);
            }

#if defined(__GFX12__)
            q4ik_h8 pf;
            const uint16_t * pp = ws_p + (size_t) row * 24u + (size_t) (hi * 8);
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) pf[k] = u16_to_h(pp[k]);
#else
            q4ik_h16 pf;
            const uint16_t * pp = ws_p + (size_t) row * 24u;
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) pf[k] = u16_to_h(pp[k]);
#endif
            Q4_UNROLL
            for (int d = 0; d < 8; ++d) {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) o_acc[d][i] *= a_loc[i];
#if defined(__GFX12__)
                q4ik_h8 vf;
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) vf[k] = u16_to_h(s_v[(size_t) (hi * 8 + k) * 136u + (size_t) (d * 16 + row)]);
#else
                q4ik_h16 vf;
                Q4_UNROLL
                for (int k = 0; k < 16; ++k) vf[k] = u16_to_h(s_v[(size_t) k * 136u + (size_t) (d * 16 + row)]);
#endif
                o_acc[d] = do_wmma(pf, vf, o_acc[d]);
            }
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int qr = mma_row(i, hi);
        const int qi = tw0 + qr;
        if (qi < nt_loc) {
            const int   t_cur    = t0 + qi;
            const float sink_m   = a.sinks[(size_t) t_cur * (size_t) H + (size_t) h];
            const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
            const float m_old    = m_loc[i];
            const float l_old    = l_loc[i];
            float inv_d = 0.0f;
            if (l_old > 0.0f) {
                if (has_sink) {
                    const float m_all = (m_old > sink_m) ? m_old : sink_m;
                    const float sc_o  = exp2f((m_old - m_all) * kLog2E);
                    const float d_all = l_old * sc_o + exp2f((sink_m - m_all) * kLog2E);
                    inv_d             = (d_all > 0.0f) ? (sc_o / d_all) : 0.0f;
                } else {
                    inv_d = 1.0f / l_old;
                }
            }
            float * const dst  = a.out + ((size_t) t_cur * (size_t) H + (size_t) h) * 128u;
            const float * const g_row =
                (a.gate != nullptr) ? (a.gate + ((size_t) t_cur * (size_t) H + (size_t) h) * 128u) : nullptr;
            Q4_UNROLL
            for (int d = 0; d < 8; ++d) {
                float ov = o_acc[d][i] * inv_d;
                if (g_row != nullptr) {
                    ov *= q4w34_fast_sigmoid(g_row[d * 16 + row]);
                }
                dst[d * 16 + row] = ov;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// CUDA sm_80+ Tensor-Core FlashAttention prefill for Inkling-2 (D==128, BM=64 queries, BN=32 keys, 4 warps = 128 threads).
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + XOR-swizzled ldmatrix + cp.async KV double buffering +
// register-resident FP32 online softmax (zero SMEM round-trip for S/P). Supports causal + SWA + d_rel relative bias
// (coalesced SMEM-staged rel_proj when d_rel==16) + attention sinks + optional sigmoid gate + kv_fmt 0/1/2.
Q4_HD size_t q4k_ik2_attn_tc_sm80_lds(int d_rel) {
    auto a16 = [](size_t n) -> size_t { return (n + 15u) & ~(size_t) 15u; };
    const size_t dr = (d_rel > 0) ? (size_t) d_rel : 16u;
    size_t b = 0;
    b += a16(64u * 128u * sizeof(uint16_t));                  // Q_smem[64][128]
    b += a16(32u * 128u * sizeof(uint16_t));                  // K_smem[32][128]
    b += a16(32u * 128u * sizeof(uint16_t));                  // V_smem[32][128]
    b += a16(64u * dr * sizeof(float));                       // s_r[64][d_rel]
    if (d_rel == 16) {
        b += a16(96u * 16u * sizeof(float));                  // s_rp[96][16]
    }
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_attn_tc_sm80(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 128, "q4k_ik2_attn_tc_sm80: NT == 128");
    const int h   = it.bx();
    const int t0  = it.by() * 64;
    const int tid = it.tid();
    if (h >= a.H || t0 >= a.T) return;
    const int nt_loc = (a.T - t0 < 64) ? (a.T - t0) : 64;
    const int H      = a.H;
    const int KVH    = a.KVH;
    const int kvh    = h / (H / KVH);
    const int d_rel  = a.d_rel;
    const int pos0   = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int64_t pos0_64 = static_cast<int64_t>(pos0);
    if (!q4k_ik2_batch_pos_valid(pos0_64, a.T, a.kv_cap)) {
        for (int qi = 0; qi < nt_loc; ++qi) {
            a.out[((size_t) (t0 + qi) * (size_t) H + (size_t) h) * 128u + (size_t) tid] = 0.0f;
        }
        return;
    }

    auto take16 = [](unsigned char *& p, size_t nbytes) -> void * {
        void * r = p;
        p += (nbytes + 15u) & ~(size_t) 15u;
        return r;
    };
    unsigned char * p_lds = lds;
    uint16_t * const Q_smem = static_cast<uint16_t *>(take16(p_lds, 64u * 128u * sizeof(uint16_t)));
    uint16_t * const K_smem = static_cast<uint16_t *>(take16(p_lds, 32u * 128u * sizeof(uint16_t)));
    uint16_t * const V_smem = static_cast<uint16_t *>(take16(p_lds, 32u * 128u * sizeof(uint16_t)));
    float * const    s_r    = static_cast<float *>(take16(p_lds, 64u * (size_t) (d_rel > 0 ? d_rel : 16) * sizeof(float)));
    float * const    s_rp   = (d_rel == 16) ? static_cast<float *>(take16(p_lds, 96u * 16u * sizeof(float))) : nullptr;

    auto swz8 = [](int row, int col8) -> int { return col8 ^ (row & 7); };
    auto clamp_f16 = [](float v) -> float {
        if (v > 65500.0f) v = 65500.0f;
        if (v < -65500.0f) v = -65500.0f;
        return v;
    };
    auto pack_h2 = [](float fa, float fb) -> uint32_t {
        const __half2 h2 = __floats2half2_rn(fa, fb);
        uint32_t u;
        memcpy(&u, &h2, 4);
        return u;
    };
    auto ldm_x4 = [](uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(addr));
    };
    auto ldm_x4_t = [](uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(addr));
    };
    auto mma_f32 = [](float & d0, float & d1, float & d2, float & d3,
                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                      uint32_t b0, uint32_t b1,
                      float c0, float c1, float c2, float c3) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                     : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    };
    auto cp_async16 = [](void * dst_smem, const void * src_gmem, bool valid) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     ::"r"(addr), "l"(src_gmem), "r"(valid ? 16 : 0) : "memory");
    };
    auto cp_commit = []() { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
    auto cp_wait0  = []() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); };

    // Load Q[64][128] into XOR-swizzled Q_smem (8 chunks per thread, 16B each).
    const int r_base = tid >> 4;   // 0..7
    const int c8     = tid & 15;   // 0..15 (8 elements per chunk)
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int qi = r_base + i * 8;
        uint4 * const dst = reinterpret_cast<uint4 *>(Q_smem + (size_t) qi * 128u + (size_t) swz8(qi, c8) * 8u);
        if (qi < nt_loc) {
            const float * const qp = a.q + ((size_t) (t0 + qi) * (size_t) H + (size_t) h) * 128u + (size_t) c8 * 8u;
            float f0, f1, f2, f3, f4, f5, f6, f7;
            q4w34_ld4f(qp + 0, f0, f1, f2, f3);
            q4w34_ld4f(qp + 4, f4, f5, f6, f7);
            *dst = make_uint4(pack_h2(clamp_f16(f0), clamp_f16(f1)),
                              pack_h2(clamp_f16(f2), clamp_f16(f3)),
                              pack_h2(clamp_f16(f4), clamp_f16(f5)),
                              pack_h2(clamp_f16(f6), clamp_f16(f7)));
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    // Load s_r[nt_loc][d_rel] if relative bias is active.
    const bool has_rel  = (d_rel > 0 && a.rel_proj != nullptr);
    const bool stage_rp = (d_rel == 16 && a.rel_proj != nullptr);
    if (has_rel) {
        const int tot_r = nt_loc * d_rel;
        for (int idx = tid; idx < tot_r; idx += NT) {
            const int qi = idx / d_rel;
            const int u  = idx % d_rel;
            s_r[(size_t) qi * (size_t) d_rel + (size_t) u] =
                a.r[((size_t) (t0 + qi) * (size_t) H + (size_t) h) * (size_t) d_rel + (size_t) u];
        }
    }

    const int   pt0    = pos0 + t0;
    const int   pt_hi  = pos0 + t0 + nt_loc - 1;
    const int   lo     = (a.window > 0 && pt0 + 1 > a.window) ? (pt0 + 1 - a.window) : 0;
    const int   hi_k   = pt_hi;
    const float scale  = 1.0f / q4_sqrtf(128.0f);
    const float ninf   = q4_neg_inf();

    const uint16_t * const k16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.k) : nullptr;
    const uint16_t * const v16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.v) : nullptr;
    const bool use_cp = (a.kv_fmt == 1) && ((((uintptr_t) a.k) & 15u) == 0u) && ((((uintptr_t) a.v) & 15u) == 0u);

    auto load_kv_tile = [&](uint16_t * dst_smem, const float * src_f, const uint16_t * src_h, int s_tile) {
        if (use_cp) {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int rk = r_base + i * 8;
                const int ks = s_tile + rk;
                const bool ok = (ks <= hi_k);
                uint16_t * const dp = dst_smem + (size_t) rk * 128u + (size_t) swz8(rk, c8) * 8u;
                const uint16_t * const sp =
                    ok ? (src_h + ((size_t) ks * (size_t) KVH + (size_t) kvh) * 128u + (size_t) c8 * 8u) : src_h;
                cp_async16(dp, sp, ok);
            }
            cp_commit();
        } else {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int rk = r_base + i * 8;
                const int ks = s_tile + rk;
                uint4 * const dp = reinterpret_cast<uint4 *>(dst_smem + (size_t) rk * 128u + (size_t) swz8(rk, c8) * 8u);
                if (ks <= hi_k) {
                    if (a.kv_fmt == 1) {
                        const uint16_t * const sp =
                            src_h + ((size_t) ks * (size_t) KVH + (size_t) kvh) * 128u + (size_t) c8 * 8u;
                        uint32_t w0, w1, w2, w3;
                        memcpy(&w0, sp + 0, 4); memcpy(&w1, sp + 2, 4);
                        memcpy(&w2, sp + 4, 4); memcpy(&w3, sp + 6, 4);
                        *dp = make_uint4(w0, w1, w2, w3);
                    } else if (a.kv_fmt == 2) {
                        const uint8_t * const head_u8 =
                            reinterpret_cast<const uint8_t *>(src_f) + ((size_t) ks * (size_t) KVH + (size_t) kvh) * 4u * 33u;
                        const int blk = c8 >> 2;
                        const int sub = (c8 & 3) * 8;
                        const uint8_t * const b = head_u8 + (size_t) blk * 33u;
                        const float sc = q4w_ue8m0_to_f32(b[0]);
                        const float f0 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 0]) * sc);
                        const float f1 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 1]) * sc);
                        const float f2 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 2]) * sc);
                        const float f3 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 3]) * sc);
                        const float f4 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 4]) * sc);
                        const float f5 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 5]) * sc);
                        const float f6 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 6]) * sc);
                        const float f7 = clamp_f16(q4w_e4m3_to_f32(b[1 + sub + 7]) * sc);
                        *dp = make_uint4(pack_h2(f0, f1), pack_h2(f2, f3), pack_h2(f4, f5), pack_h2(f6, f7));
                    } else {
                        const float * const sp =
                            src_f + ((size_t) ks * (size_t) KVH + (size_t) kvh) * 128u + (size_t) c8 * 8u;
                        float f0, f1, f2, f3, f4, f5, f6, f7;
                        q4w34_ld4f(sp + 0, f0, f1, f2, f3);
                        q4w34_ld4f(sp + 4, f4, f5, f6, f7);
                        *dp = make_uint4(pack_h2(clamp_f16(f0), clamp_f16(f1)),
                                         pack_h2(clamp_f16(f2), clamp_f16(f3)),
                                         pack_h2(clamp_f16(f4), clamp_f16(f5)),
                                         pack_h2(clamp_f16(f6), clamp_f16(f7)));
                    }
                } else {
                    *dp = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    auto load_rp_tile = [&](int s_tile) {
        if (!stage_rp) return;
        const int d_base = (pt0 - (s_tile + 31) > 0) ? (pt0 - (s_tile + 31)) : 0;
        for (int p = tid; p < 95 * 4; p += NT) {
            const int dr   = p >> 2;
            const int dc   = (p & 3) * 4;
            const int dist = d_base + dr;
            float4 * const dst = reinterpret_cast<float4 *>(s_rp + (size_t) dr * 16u + (size_t) dc);
            if (dist < a.extent) {
                float r0, r1, r2, r3;
                q4w34_ld4f(a.rel_proj + (size_t) dist * 16u + (size_t) dc, r0, r1, r2, r3);
                *dst = make_float4(r0, r1, r2, r3);
            } else {
                *dst = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    const int w     = tid >> 5;   // 0..3 (16 queries/warp)
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  // 0..7
    const int cid   = lane & 3;   // 0..3
    const int tw0   = w * 16;
    const int qr0   = tw0 + gid;
    const int qr1   = tw0 + gid + 8;
    const int w_nt  = (nt_loc - tw0 > 16) ? 16 : (nt_loc - tw0);
    const int w_pt0 = pt0 + tw0;
    const int w_pt1 = pt0 + tw0 + (w_nt > 0 ? (w_nt - 1) : 0);
    const int w_lo_min = (a.window > 0 && w_pt0 + 1 > a.window) ? (w_pt0 + 1 - a.window) : 0;
    const int w_lo_max = (a.window > 0 && w_pt1 + 1 > a.window) ? (w_pt1 + 1 - a.window) : 0;

    float o_reg[16][4];
    Q4_UNROLL
    for (int nt = 0; nt < 16; ++nt) {
        o_reg[nt][0] = 0.0f; o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f; o_reg[nt][3] = 0.0f;
    }
    float m0 = ninf, m1 = ninf;
    float l0 = 0.0f, l1 = 0.0f;

    if (lo <= hi_k) {
        load_kv_tile(K_smem, a.k, k16_base, lo);
        load_rp_tile(lo);
        if (use_cp) cp_wait0();
    }
    q4_sync(it);

    const int row_a  = tw0 + (lane & 15);
    const int row_b0 = lane & 15;
    const int row_b1 = 16 + row_b0;
    const int hi8    = lane >> 4;
    const int pt_r0  = pt0 + qr0;
    const int pt_r1  = pt0 + qr1;
    const int lo_r0  = (a.window > 0 && pt_r0 + 1 > a.window) ? (pt_r0 + 1 - a.window) : 0;
    const int lo_r1  = (a.window > 0 && pt_r1 + 1 > a.window) ? (pt_r1 + 1 - a.window) : 0;

    for (int s0 = lo; s0 <= hi_k; s0 += 32) {
        // 1. Issue V[32][128] load into V_smem BEFORE QK^T (overlaps with QK^T + RelBias + Softmax).
        load_kv_tile(V_smem, a.v, v16_base, s0);

        const bool warp_active = (w_nt > 0) && (s0 <= w_pt1) && (s0 + 31 >= w_lo_min);
        uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
        uint32_t pb0 = 0u, pb1 = 0u, pb2 = 0u, pb3 = 0u;

        if (warp_active) {
            // 2. QK^T: [16][128] x [32][128]^T -> s_acc[4][4] in FP32.
            float s_acc[4][4];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            uint32_t a_p[2][4], k0_p[2][4], k1_p[2][4];
            ldm_x4(a_p[0][0],  a_p[0][1],  a_p[0][2],  a_p[0][3],  Q_smem + (size_t) row_a  * 128u + (size_t) swz8(row_a,  hi8) * 8u);
            ldm_x4(k0_p[0][0], k0_p[0][1], k0_p[0][2], k0_p[0][3], K_smem + (size_t) row_b0 * 128u + (size_t) swz8(row_b0, hi8) * 8u);
            ldm_x4(k1_p[0][0], k1_p[0][1], k1_p[0][2], k1_p[0][3], K_smem + (size_t) row_b1 * 128u + (size_t) swz8(row_b1, hi8) * 8u);
            Q4_UNROLL
            for (int dk = 0; dk < 128; dk += 16) {
                const int cur = (dk >> 4) & 1;
                const int nxt = cur ^ 1;
                if (dk + 16 < 128) {
                    const int c8n = ((dk + 16) >> 3) + hi8;
                    ldm_x4(a_p[nxt][0],  a_p[nxt][1],  a_p[nxt][2],  a_p[nxt][3],  Q_smem + (size_t) row_a  * 128u + (size_t) swz8(row_a,  c8n) * 8u);
                    ldm_x4(k0_p[nxt][0], k0_p[nxt][1], k0_p[nxt][2], k0_p[nxt][3], K_smem + (size_t) row_b0 * 128u + (size_t) swz8(row_b0, c8n) * 8u);
                    ldm_x4(k1_p[nxt][0], k1_p[nxt][1], k1_p[nxt][2], k1_p[nxt][3], K_smem + (size_t) row_b1 * 128u + (size_t) swz8(row_b1, c8n) * 8u);
                }
                mma_f32(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3], k0_p[cur][0], k0_p[cur][2], s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
                mma_f32(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3], k0_p[cur][1], k0_p[cur][3], s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
                mma_f32(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3], k1_p[cur][0], k1_p[cur][2], s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3]);
                mma_f32(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a_p[cur][0], a_p[cur][1], a_p[cur][2], a_p[cur][3], k1_p[cur][1], k1_p[cur][3], s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3]);
            }

            // 3. Scale + Relative Bias + Mask + Register-Resident Online Softmax.
            const bool full_tile = (w_nt == 16) && (s0 >= w_lo_max) && (s0 + 31 <= w_pt0);
            const int  d_base    = (pt0 - (s0 + 31) > 0) ? (pt0 - (s0 + 31)) : 0;
            float s0_v[8], s1_v[8];

            auto apply_row_bias = [&](int qr, int pt_r, int lo_r, float (&sv)[8], bool is_hi) {
                const bool q_ok = full_tile || (qr < nt_loc);
                if (stage_rp && q_ok) {
                    const float4 * const r4 = reinterpret_cast<const float4 *>(s_r + (size_t) qr * 16u);
                    const float4 rq0 = r4[0], rq1 = r4[1], rq2 = r4[2], rq3 = r4[3];
                    Q4_UNROLL
                    for (int nt = 0; nt < 4; ++nt) {
                        Q4_UNROLL
                        for (int sub = 0; sub < 2; ++sub) {
                            const int   ks    = s0 + nt * 8 + cid * 2 + sub;
                            const bool  valid = full_tile || (ks >= lo_r && ks <= pt_r);
                            const float dot   = is_hi ? s_acc[nt][2 + sub] : s_acc[nt][sub];
                            if (valid) {
                                float bias = 0.0f;
                                const int dist = pt_r - ks;
                                if (dist < a.extent) {
                                    const float4 * const rp4 = reinterpret_cast<const float4 *>(s_rp + (size_t) (dist - d_base) * 16u);
                                    const float4 p0 = rp4[0], p1 = rp4[1], p2 = rp4[2], p3 = rp4[3];
                                    bias = q4_fma(rq0.x, p0.x, q4_fma(rq0.y, p0.y, q4_fma(rq0.z, p0.z, rq0.w * p0.w)));
                                    bias = q4_fma(rq1.x, p1.x, q4_fma(rq1.y, p1.y, q4_fma(rq1.z, p1.z, q4_fma(rq1.w, p1.w, bias))));
                                    bias = q4_fma(rq2.x, p2.x, q4_fma(rq2.y, p2.y, q4_fma(rq2.z, p2.z, q4_fma(rq2.w, p2.w, bias))));
                                    bias = q4_fma(rq3.x, p3.x, q4_fma(rq3.y, p3.y, q4_fma(rq3.z, p3.z, q4_fma(rq3.w, p3.w, bias))));
                                }
                                const float sc = q4_fma(dot, scale, bias);
                                sv[2 * nt + sub] = (sc <= -3.4028234e38f) ? ninf : sc;
                            } else {
                                sv[2 * nt + sub] = ninf;
                            }
                        }
                    }
                } else {
                    const float * const rq = q_ok ? (s_r + (size_t) qr * (size_t) d_rel) : nullptr;
                    Q4_UNROLL
                    for (int nt = 0; nt < 4; ++nt) {
                        Q4_UNROLL
                        for (int sub = 0; sub < 2; ++sub) {
                            const int   ks    = s0 + nt * 8 + cid * 2 + sub;
                            const bool  valid = q_ok && (full_tile || (ks >= lo_r && ks <= pt_r));
                            const float dot   = is_hi ? s_acc[nt][2 + sub] : s_acc[nt][sub];
                            if (valid) {
                                float bias = 0.0f;
                                const int dist = pt_r - ks;
                                if (has_rel && dist < a.extent) {
                                    const float * const rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                                    for (int u = 0; u < d_rel; ++u) bias = q4_fma(rq[u], rp[u], bias);
                                }
                                const float sc = q4_fma(dot, scale, bias);
                                sv[2 * nt + sub] = (sc <= -3.4028234e38f) ? ninf : sc;
                            } else {
                                sv[2 * nt + sub] = ninf;
                            }
                        }
                    }
                }
            };
            apply_row_bias(qr0, pt_r0, lo_r0, s0_v, false);
            apply_row_bias(qr1, pt_r1, lo_r1, s1_v, true);

            float mt0 = fmaxf(fmaxf(fmaxf(s0_v[0], s0_v[1]), fmaxf(s0_v[2], s0_v[3])),
                              fmaxf(fmaxf(s0_v[4], s0_v[5]), fmaxf(s0_v[6], s0_v[7])));
            float mt1 = fmaxf(fmaxf(fmaxf(s1_v[0], s1_v[1]), fmaxf(s1_v[2], s1_v[3])),
                              fmaxf(fmaxf(s1_v[4], s1_v[5]), fmaxf(s1_v[6], s1_v[7])));
            mt0 = fmaxf(mt0, q4_shfl_xor(it, mt0, 1));
            mt0 = fmaxf(mt0, q4_shfl_xor(it, mt0, 2));
            mt1 = fmaxf(mt1, q4_shfl_xor(it, mt1, 1));
            mt1 = fmaxf(mt1, q4_shfl_xor(it, mt1, 2));

            const float m0_new = fmaxf(m0, mt0);
            const float m1_new = fmaxf(m1, mt1);
            const float alpha0 = (l0 > 0.0f && m0_new > -3.4028234e38f)
                                     ? ((m0_new == m0) ? 1.0f : q4w34_fast_expf(m0 - m0_new))
                                     : 0.0f;
            const float alpha1 = (l1 > 0.0f && m1_new > -3.4028234e38f)
                                     ? ((m1_new == m1) ? 1.0f : q4w34_fast_expf(m1 - m1_new))
                                     : 0.0f;

            float p0[8], p1[8];
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                p0[k] = (s0_v[k] > -3.4028234e38f && m0_new > -3.4028234e38f) ? q4w34_fast_expf(s0_v[k] - m0_new) : 0.0f;
                p1[k] = (s1_v[k] > -3.4028234e38f && m1_new > -3.4028234e38f) ? q4w34_fast_expf(s1_v[k] - m1_new) : 0.0f;
            }
            auto tile_sum = [&](const float * p) -> float {
                float e = (p[0] + p[4]) + (p[2] + p[6]);
                float o = (p[1] + p[5]) + (p[3] + p[7]);
                e += q4_shfl_xor(it, e, 2); o += q4_shfl_xor(it, o, 2);
                e += q4_shfl_xor(it, e, 1); o += q4_shfl_xor(it, o, 1);
                return e + o;
            };
            l0 = l0 * alpha0 + tile_sum(p0);
            l1 = l1 * alpha1 + tile_sum(p1);
            m0 = m0_new;
            m1 = m1_new;

            pa0 = pack_h2(p0[0] * 16.0f, p0[1] * 16.0f);
            pa1 = pack_h2(p1[0] * 16.0f, p1[1] * 16.0f);
            pa2 = pack_h2(p0[2] * 16.0f, p0[3] * 16.0f);
            pa3 = pack_h2(p1[2] * 16.0f, p1[3] * 16.0f);
            pb0 = pack_h2(p0[4] * 16.0f, p0[5] * 16.0f);
            pb1 = pack_h2(p1[4] * 16.0f, p1[5] * 16.0f);
            pb2 = pack_h2(p0[6] * 16.0f, p0[7] * 16.0f);
            pb3 = pack_h2(p1[6] * 16.0f, p1[7] * 16.0f);

            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                Q4_UNROLL
                for (int nt = 0; nt < 16; ++nt) {
                    o_reg[nt][0] *= alpha0;
                    o_reg[nt][1] *= alpha0;
                    o_reg[nt][2] *= alpha1;
                    o_reg[nt][3] *= alpha1;
                }
            }
        }

        // Wait for V_smem and ensure all warps finished reading K_smem and s_rp.
        if (use_cp) cp_wait0();
        q4_sync(it);

        // 4. Prefetch next tile's K_smem and s_rp BEFORE PV (overlaps with PV).
        const int s_nxt = s0 + 32;
        if (s_nxt <= hi_k) {
            load_kv_tile(K_smem, a.k, k16_base, s_nxt);
            load_rp_tile(s_nxt);
        }

        // 5. PV: [16][32] x [32][128] -> o_reg[16][4] in FP32.
        if (warp_active) {
            uint32_t b0_p[2][4], b1_p[2][4];
            ldm_x4_t(b0_p[0][0], b0_p[0][1], b0_p[0][2], b0_p[0][3], V_smem + (size_t) row_b0 * 128u + (size_t) swz8(row_b0, hi8) * 8u);
            ldm_x4_t(b1_p[0][0], b1_p[0][1], b1_p[0][2], b1_p[0][3], V_smem + (size_t) row_b1 * 128u + (size_t) swz8(row_b1, hi8) * 8u);
            Q4_UNROLL
            for (int nt2 = 0; nt2 < 8; ++nt2) {
                const int cur = nt2 & 1;
                const int nxt = cur ^ 1;
                if (nt2 + 1 < 8) {
                    const int c8n = 2 * (nt2 + 1) + hi8;
                    ldm_x4_t(b0_p[nxt][0], b0_p[nxt][1], b0_p[nxt][2], b0_p[nxt][3], V_smem + (size_t) row_b0 * 128u + (size_t) swz8(row_b0, c8n) * 8u);
                    ldm_x4_t(b1_p[nxt][0], b1_p[nxt][1], b1_p[nxt][2], b1_p[nxt][3], V_smem + (size_t) row_b1 * 128u + (size_t) swz8(row_b1, c8n) * 8u);
                }
                const int i0 = 2 * nt2;
                const int i1 = i0 + 1;
                mma_f32(o_reg[i0][0], o_reg[i0][1], o_reg[i0][2], o_reg[i0][3], pa0, pa1, pa2, pa3, b0_p[cur][0], b0_p[cur][1], o_reg[i0][0], o_reg[i0][1], o_reg[i0][2], o_reg[i0][3]);
                mma_f32(o_reg[i1][0], o_reg[i1][1], o_reg[i1][2], o_reg[i1][3], pa0, pa1, pa2, pa3, b0_p[cur][2], b0_p[cur][3], o_reg[i1][0], o_reg[i1][1], o_reg[i1][2], o_reg[i1][3]);
                mma_f32(o_reg[i0][0], o_reg[i0][1], o_reg[i0][2], o_reg[i0][3], pb0, pb1, pb2, pb3, b1_p[cur][0], b1_p[cur][1], o_reg[i0][0], o_reg[i0][1], o_reg[i0][2], o_reg[i0][3]);
                mma_f32(o_reg[i1][0], o_reg[i1][1], o_reg[i1][2], o_reg[i1][3], pb0, pb1, pb2, pb3, b1_p[cur][2], b1_p[cur][3], o_reg[i1][0], o_reg[i1][1], o_reg[i1][2], o_reg[i1][3]);
            }
        }

        if (s_nxt <= hi_k) {
            if (use_cp) cp_wait0();
            q4_sync(it);
        }
    }

    // Epilogue: normalize with attention sink, optional sigmoid gate, and store float2 outputs.
    auto store_row = [&](int qr, float m_old, float l_old, bool is_hi) {
        if (qr >= nt_loc) return;
        const int   t_cur    = t0 + qr;
        const float sink_m   = a.sinks[(size_t) t_cur * (size_t) H + (size_t) h];
        const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
        float inv_d = 0.0f;
        if (l_old > 0.0f) {
            if (has_sink) {
                const float m_all = (m_old > sink_m) ? m_old : sink_m;
                const float sc_o  = q4w34_fast_expf(m_old - m_all);
                const float d_all = l_old * sc_o + q4w34_fast_expf(sink_m - m_all);
                inv_d             = (d_all > 0.0f) ? (sc_o / d_all) : 0.0f;
            } else {
                inv_d = 1.0f / l_old;
            }
        }
        inv_d *= (1.0f / 16.0f);
        float * const dst = a.out + ((size_t) t_cur * (size_t) H + (size_t) h) * 128u;
        const float * const g_row =
            (a.gate != nullptr) ? (a.gate + ((size_t) t_cur * (size_t) H + (size_t) h) * 128u) : nullptr;
        Q4_UNROLL
        for (int nt = 0; nt < 16; ++nt) {
            const int d0 = nt * 8 + cid * 2;
            float ov0 = (is_hi ? o_reg[nt][2] : o_reg[nt][0]) * inv_d;
            float ov1 = (is_hi ? o_reg[nt][3] : o_reg[nt][1]) * inv_d;
            if (g_row != nullptr) {
                ov0 *= q4w34_fast_sigmoid(g_row[d0]);
                ov1 *= q4w34_fast_sigmoid(g_row[d0 + 1]);
            }
            dst[d0]     = ov0;
            dst[d0 + 1] = ov1;
        }
    };
    store_row(qr0, m0, l0, false);
    store_row(qr1, m1, l1, true);
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// 4-query shared-KV tiled prefill attention for Inkling-2 (D==128, dense causal cache, fast_moe!=0, T>=16).
template <int NT>
Q4_DEV void q4k_ik2_attn_pf4(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    static_assert(NT == 128, "q4k_ik2_attn_pf4: NT == 128");
    const int h   = it.bx();
    const int t0  = it.by() * 4;
    const int tid = it.tid();
    if (h >= a.H || t0 >= a.T) return;
    const int nt_loc = (a.T - t0 < 4) ? (a.T - t0) : 4;
    const int H      = a.H;
    const int KVH    = a.KVH;
    const int kvh    = h / (H / KVH);
    const int d_rel     = a.d_rel;
    const int pos0      = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int64_t pos0_64 = static_cast<int64_t>(pos0);
    if (!q4k_ik2_batch_pos_valid(pos0_64, a.T, a.kv_cap)) {
        for (int qi = 0; qi < nt_loc; ++qi) {
            a.out[((size_t) (t0 + qi) * (size_t) H + (size_t) h) * 128u + (size_t) tid] = 0.0f;
        }
        return;
    }
    const int w      = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;

    float * const w_acc = q4_lds_take<float>(lds, 4u * 128u);
    float * const r_buf = q4_lds_take<float>(lds, 4u * (size_t) d_rel);
    float * const w_md  = q4_lds_take<float>(lds, 8u);

    float qv[4][4];
    float av[4][4];
    float mw[4], dw[4];
    const bool rel16 = (d_rel == 16);
    float r_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    Q4_UNROLL
    for (int qi = 0; qi < 4; ++qi) {
        mw[qi] = q4_neg_inf();
        dw[qi] = 0.0f;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) av[qi][j] = 0.0f;
        if (qi < nt_loc) {
            const float * q_src = a.q + ((size_t) (t0 + qi) * (size_t) H + (size_t) h) * 128u + (size_t) lane * 4u;
            q4w34_ld4f(q_src, qv[qi][0], qv[qi][1], qv[qi][2], qv[qi][3]);
            const float * r_src = a.r + ((size_t) (t0 + qi) * (size_t) H + (size_t) h) * (size_t) d_rel;
            if (rel16) {
                r_reg[qi] = r_src[l16];
            } else {
                for (int u = tid; u < d_rel; u += NT) {
                    r_buf[(size_t) qi * (size_t) d_rel + (size_t) u] = r_src[u];
                }
            }
        } else {
            qv[qi][0] = qv[qi][1] = qv[qi][2] = qv[qi][3] = 0.0f;
        }
    }
    if (!rel16) q4_sync(it);

    const int pt0   = pos0 + t0;
    const int pt_hi = pos0 + t0 + nt_loc - 1;
    const int lo    = (a.window > 0 && pt0 + 1 > a.window) ? (pt0 + 1 - a.window) : 0;
    const int hi    = pt_hi;
    const float scale = 1.0f / q4_sqrtf(128.0f);

    auto ld4_kv = [&](const float * base, int row_s, float & v0, float & v1, float & v2, float & v3) {
        if (a.kv_fmt == 1) {
            const uint16_t * p16 = reinterpret_cast<const uint16_t *>(base) +
                                   ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
            const uint32_t * p32 = reinterpret_cast<const uint32_t *>(p16);
            const uint32_t   w0  = p32[0];
            const uint32_t   w1  = p32[1];
            v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
            v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
            v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
            v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
        } else if (a.kv_fmt == 2) {
            const uint8_t * head_u8 = reinterpret_cast<const uint8_t *>(base) +
                                      ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 4u * 33u;
            const int blk = (lane * 4) >> 5;
            const int sub = (lane * 4) & 31;
            const uint8_t * b = head_u8 + (size_t) blk * 33u;
            const float sc = q4w_ue8m0_to_f32(b[0]);
            v0 = q4w_e4m3_to_f32(b[1 + sub + 0]) * sc;
            v1 = q4w_e4m3_to_f32(b[1 + sub + 1]) * sc;
            v2 = q4w_e4m3_to_f32(b[1 + sub + 2]) * sc;
            v3 = q4w_e4m3_to_f32(b[1 + sub + 3]) * sc;
        } else {
            const size_t kv_off = ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
            q4w34_ld4f(base + kv_off, v0, v1, v2, v3);
        }
    };

    for (int s = lo + w; s <= hi; s += 4) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        ld4_kv(a.k, s, k0, k1, k2, k3);
        ld4_kv(a.v, s, v0, v1, v2, v3);
        Q4_UNROLL
        for (int qi = 0; qi < 4; ++qi) {
            const int pt   = pt0 + qi;
            const int lo_q = (a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0;
            if (qi < nt_loc && s >= lo_q && s <= pt) {
                const float dp  = q4_fma(qv[qi][0], k0, q4_fma(qv[qi][1], k1, q4_fma(qv[qi][2], k2, qv[qi][3] * k3)));
                float       dot = q4_sum16(it, dp);
                dot             = dot + q4_shfl_xor(it, dot, 16);
                float bias = 0.0f;
                const int dist = pt - s;
                if (dist < a.extent && a.rel_proj != nullptr) {
                    if (rel16) {
                        bias = q4_sum16(it, r_reg[qi] * a.rel_proj[(size_t) dist * 16u + (size_t) l16]);
                    } else {
                        const float * rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                        const float * rb = r_buf + (size_t) qi * (size_t) d_rel;
                        float bp = 0.0f;
                        for (int u = l16; u < d_rel; u += 16) bp = q4_fma(rb[u], rp[u], bp);
                        bias = q4_sum16(it, bp);
                    }
                }
                const float score = dot * scale + bias;
                if (score <= -3.4028234e38f) {
                    continue;
                }
                if (dw[qi] == 0.0f) {
                    mw[qi] = score;
                    dw[qi] = 1.0f;
                    av[qi][0] = v0; av[qi][1] = v1; av[qi][2] = v2; av[qi][3] = v3;
                } else if (score > mw[qi]) {
                    const float alpha = q4w34_fast_expf(mw[qi] - score);
                    mw[qi] = score;
                    dw[qi] = dw[qi] * alpha + 1.0f;
                    av[qi][0] = q4_fma(av[qi][0], alpha, v0);
                    av[qi][1] = q4_fma(av[qi][1], alpha, v1);
                    av[qi][2] = q4_fma(av[qi][2], alpha, v2);
                    av[qi][3] = q4_fma(av[qi][3], alpha, v3);
                } else {
                    const float wt = q4w34_fast_expf(score - mw[qi]);
                    dw[qi] += wt;
                    av[qi][0] = q4_fma(wt, v0, av[qi][0]);
                    av[qi][1] = q4_fma(wt, v1, av[qi][1]);
                    av[qi][2] = q4_fma(wt, v2, av[qi][2]);
                    av[qi][3] = q4_fma(wt, v3, av[qi][3]);
                }
            }
        }
    }

    Q4_UNROLL
    for (int qi = 0; qi < 4; ++qi) {
        if (qi >= nt_loc) break;
        float * dst_w = w_acc + (size_t) w * 128u + (size_t) lane * 4u;
        dst_w[0] = av[qi][0]; dst_w[1] = av[qi][1]; dst_w[2] = av[qi][2]; dst_w[3] = av[qi][3];
        if (lane == 0) {
            w_md[w]     = mw[qi];
            w_md[4 + w] = dw[qi];
        }
        q4_sync(it);
        const int   t_cur    = t0 + qi;
        const float sink_m   = a.sinks[(size_t) t_cur * (size_t) H + (size_t) h];
        const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
        float m_all = has_sink ? sink_m : q4_neg_inf();
        bool  any_k = false;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            if (w_md[4 + k] > 0.0f) {
                if (!any_k && !has_sink) {
                    m_all = w_md[k];
                } else if (w_md[k] > m_all) {
                    m_all = w_md[k];
                }
                any_k = true;
            }
        }
        float d_all = (has_sink && m_all > -3.4028234e38f) ? q4w34_fast_expf(sink_m - m_all) : 0.0f;
        float sum   = 0.0f;
        if (any_k && m_all > -3.4028234e38f) {
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float dww = w_md[4 + k];
                if (dww > 0.0f) {
                    const float sck = q4w34_fast_expf(w_md[k] - m_all);
                    d_all += dww * sck;
                    sum = q4_fma(sck, w_acc[(size_t) k * 128u + (size_t) tid], sum);
                }
            }
        }
        float ov = (d_all > 0.0f) ? (sum / d_all) : 0.0f;
        const float * g_row = (a.gate != nullptr) ? (a.gate + ((size_t) t_cur * (size_t) H + (size_t) h) * 128u) : nullptr;
        if (g_row != nullptr) {
            ov *= q4w34_fast_sigmoid(g_row[tid]);
        }
        a.out[((size_t) t_cur * (size_t) H + (size_t) h) * 128u + (size_t) tid] = ov;
        if (qi + 1 < nt_loc) q4_sync(it);
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_ik2_attn(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_attn: NT multiple of 64");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) {
        return;
    }
    const int     D         = a.D;
    const int     d_rel     = a.d_rel;
    const int     H         = a.H;
    const int     KVH       = a.KVH;
    const int     kvh       = h / (H / KVH);
    const int64_t pos0_64   = static_cast<int64_t>((a.d_pos != nullptr) ? a.d_pos[0] : a.pos0);
    const bool    pos_valid = q4k_ik2_batch_pos_valid(pos0_64, a.T, a.kv_cap);
    const int     pt        = pos_valid ? static_cast<int>(pos0_64 + static_cast<int64_t>(t)) : -1;

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Fast 4-warp split-KV attention path for any T >= 1, D == 128, dense contiguous cache (F32/F16/FP8):
    // zero barriers inside KV loop, overlapped K/V/rel loads + 2x software-pipelined unroll, 1 merge barrier at end.
    if (NT == 128 && D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr) {
        float * const w_acc = q4_lds_take<float>(lds, 4u * 128u);
        float * const r_buf = q4_lds_take<float>(lds, (size_t) d_rel);
        float * const w_md  = q4_lds_take<float>(lds, 8u);

        const int     w     = tid >> 5;
        const int     lane  = tid & 31;
        const int     l16   = lane & 15;
        const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) lane * 4u;
        float         q0, q1, q2, q3;
        q4w34_ld4f(q_src, q0, q1, q2, q3);

        const float * r_src  = a.r + ((size_t) t * (size_t) H + (size_t) h) * (size_t) d_rel;
        const bool    rel16  = (d_rel == 16);
        float         r_reg  = 0.0f;
        if (rel16) {
            r_reg = r_src[l16];
        } else {
            for (int u = tid; u < d_rel; u += NT) {
                r_buf[u] = r_src[u];
            }
            q4_sync(it);
        }

        const int   lo       = !pos_valid ? 1 : ((a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0);
        const int   hi       = !pos_valid ? 0 : pt;
        const float scale    = 1.0f / q4_sqrtf(128.0f);
        const bool  fast_exp = (a.fast_moe != 0);

        float mw   = q4_neg_inf();
        float dw   = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        auto do_exp = [fast_exp](float x) -> float {
            return fast_exp ? q4w34_fast_expf(x) : q4x_expf(x);
        };

        auto ld4_kv = [&](const float * base, int row_s, float & v0, float & v1, float & v2, float & v3) {
            if (a.kv_fmt == 1) {
                const uint16_t * p16 = reinterpret_cast<const uint16_t *>(base) +
                                       ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
                const uint32_t * p32 = reinterpret_cast<const uint32_t *>(p16);
                const uint32_t   w0  = p32[0];
                const uint32_t   w1  = p32[1];
                v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
                v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
                v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
                v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
            } else if (a.kv_fmt == 2) {
                // MXFP8: 4 blocks of 33 bytes per 128-element head.
                const uint8_t * head_u8 = reinterpret_cast<const uint8_t *>(base) +
                                          ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 4u * 33u;
                const int blk = (lane * 4) >> 5;
                const int sub = (lane * 4) & 31;
                const uint8_t * b = head_u8 + (size_t) blk * 33u;
                const float sc = q4w_ue8m0_to_f32(b[0]);
                v0 = q4w_e4m3_to_f32(b[1 + sub + 0]) * sc;
                v1 = q4w_e4m3_to_f32(b[1 + sub + 1]) * sc;
                v2 = q4w_e4m3_to_f32(b[1 + sub + 2]) * sc;
                v3 = q4w_e4m3_to_f32(b[1 + sub + 3]) * sc;
            } else {
                const size_t kv_off = ((size_t) row_s * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
                q4w34_ld4f(base + kv_off, v0, v1, v2, v3);
            }
        };

        auto step_kv = [&](float k0, float k1, float k2, float k3,
                           float v0, float v1, float v2, float v3,
                           float bp_in, int s_cur) {
            const float dp  = q4_fma(q0, k0, q4_fma(q1, k1, q4_fma(q2, k2, q3 * k3)));
            float       dot = q4_sum16(it, dp);
            dot             = dot + q4_shfl_xor(it, dot, 16);

            float     bias = 0.0f;
            const int dist = pt - s_cur;
            if (dist < a.extent && a.rel_proj != nullptr) {
                if (rel16) {
                    bias = q4_sum16(it, bp_in);
                } else {
                    const float * rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
                    float         bp = 0.0f;
                    for (int u = l16; u < d_rel; u += 16) {
                        bp = q4_fma(r_buf[u], rp[u], bp);
                    }
                    bias = q4_sum16(it, bp);
                }
            }

            const float score = dot * scale + bias;
            if (score <= -3.4028234e38f) {
                return;
            }
            float       alpha = 1.0f;
            float       wt    = 0.0f;
            if (dw == 0.0f) {
                mw    = score;
                dw    = 1.0f;
                alpha = 0.0f;
                wt    = 1.0f;
            } else if (score > mw) {
                alpha = do_exp(mw - score);
                mw    = score;
                dw    = dw * alpha + 1.0f;
                wt    = 1.0f;
            } else {
                wt = do_exp(score - mw);
                dw += wt;
            }
            acc0 = q4_fma(wt, v0, acc0 * alpha);
            acc1 = q4_fma(wt, v1, acc1 * alpha);
            acc2 = q4_fma(wt, v2, acc2 * alpha);
            acc3 = q4_fma(wt, v3, acc3 * alpha);
        };

        int s = lo + w;
        for (; s + 4 <= hi; s += 8) {
            float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
            float kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3;
            ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
            ld4_kv(a.v, s, va0, va1, va2, va3);
            ld4_kv(a.k, s + 4, kb0, kb1, kb2, kb3);
            ld4_kv(a.v, s + 4, vb0, vb1, vb2, vb3);
            float bpa = 0.0f, bpb = 0.0f;
            if (rel16 && a.rel_proj != nullptr) {
                const int da = pt - s;
                const int db = pt - (s + 4);
                if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
                if (db < a.extent) bpb = r_reg * a.rel_proj[(size_t) db * 16u + (size_t) l16];
            }
            step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
            step_kv(kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, bpb, s + 4);
        }
        if (s <= hi) {
            float ka0, ka1, ka2, ka3, va0, va1, va2, va3;
            ld4_kv(a.k, s, ka0, ka1, ka2, ka3);
            ld4_kv(a.v, s, va0, va1, va2, va3);
            float bpa = 0.0f;
            if (rel16 && a.rel_proj != nullptr) {
                const int da = pt - s;
                if (da < a.extent) bpa = r_reg * a.rel_proj[(size_t) da * 16u + (size_t) l16];
            }
            step_kv(ka0, ka1, ka2, ka3, va0, va1, va2, va3, bpa, s);
        }

        float * dst_w = w_acc + (size_t) w * 128u + (size_t) lane * 4u;
        dst_w[0]      = acc0;
        dst_w[1]      = acc1;
        dst_w[2]      = acc2;
        dst_w[3]      = acc3;
        if (lane == 0) {
            w_md[w]     = mw;
            w_md[4 + w] = dw;
        }
        q4_sync(it);

        const float sink_m   = a.sinks[(size_t) t * (size_t) H + (size_t) h];
        const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
        float       m_all    = has_sink ? sink_m : q4_neg_inf();
        Q4_UNROLL
        for (int ww = 0; ww < 4; ++ww) {
            if (w_md[4 + ww] > 0.0f && w_md[ww] > m_all) {
                m_all = w_md[ww];
            }
        }
        float d_all = (has_sink && m_all > -3.4028234e38f) ? do_exp(sink_m - m_all) : 0.0f;
        float o_val = 0.0f;
        if (m_all > -3.4028234e38f) {
            Q4_UNROLL
            for (int ww = 0; ww < 4; ++ww) {
                const float dww = w_md[4 + ww];
                if (dww > 0.0f) {
                    const float scw = do_exp(w_md[ww] - m_all);
                    d_all += dww * scw;
                    o_val = q4_fma(w_acc[ww * 128 + tid], scw, o_val);
                }
            }
        }
        float         ov    = (pos_valid && d_all > 0.0f) ? (o_val / d_all) : 0.0f;
        const float * g_row = (a.gate != nullptr) ? (a.gate + ((size_t) t * (size_t) H + (size_t) h) * 128u) : nullptr;
        if (pos_valid && g_row != nullptr) {
            ov *= fast_exp ? q4w34_fast_sigmoid(g_row[tid]) : q4x_sigmoid(g_row[tid]);
        }
        a.out[((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) tid] = ov;
        return;
    }
#endif

    float * const q_buf = q4_lds_take<float>(lds, (size_t) D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) D);
    float * const r_buf = q4_lds_take<float>(lds, (size_t) d_rel);
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
    for (int i = tid; i < D; i += NT) {
        q_buf[i] = q_src[i];
        acc[i]   = 0.0f;
    }
    const float * r_src = a.r + ((size_t) t * (size_t) H + (size_t) h) * (size_t) d_rel;
    for (int u = tid; u < d_rel; u += NT) {
        r_buf[u] = r_src[u];
    }
    q4_sync(it);

    const float sink_m   = a.sinks[(size_t) t * (size_t) H + (size_t) h];
    const bool  has_sink = !(sink_m != sink_m) && (sink_m > -3.4028234e38f);
    float       m        = has_sink ? sink_m : q4_neg_inf();
    float       denom    = has_sink ? 1.0f : 0.0f;
    const int   lo       = !pos_valid ? 1 : ((a.window > 0 && pt + 1 > a.window) ? (pt + 1 - a.window) : 0);
    const int   hi       = !pos_valid ? 0 : pt;
    const float scale    = 1.0f / q4_sqrtf((float) D);

    const bool    use_sel   = (a.sel_count > 0 && a.sel_pos != nullptr);
    const int     n_iters   = !pos_valid ? 0 : (use_sel ? a.sel_count : (hi - lo + 1));
    const size_t  fp8_row_b = (a.kv_fmt == 2) ? (size_t) (((size_t) KVH * (size_t) D) >> 5) * 33u : 0u;
    const size_t  fp8_h_off = (size_t) kvh * (size_t) D;

    for (int it_idx = 0; it_idx < n_iters; ++it_idx) {
        const int s_pos = use_sel ? a.sel_pos[it_idx] : (lo + it_idx);
        if (s_pos < lo || s_pos > hi || (a.kv_cap > 0 && s_pos >= a.kv_cap)) {
            continue;
        }
        const int kv_row = (use_sel && a.sel_packed != 0) ? it_idx : s_pos;
        float     dp     = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * ks16 =
                reinterpret_cast<const uint16_t *>(a.k) + ((size_t) kv_row * (size_t) KVH + (size_t) kvh) * (size_t) D;
            for (int i = tid; i < D; i += NT) {
                dp += q_buf[i] * q4_f16_to_f32(ks16[i]);
            }
        } else if (a.kv_fmt == 2) {
            const uint8_t * kr = reinterpret_cast<const uint8_t *>(a.k) + (size_t) kv_row * fp8_row_b;
            for (int i = tid; i < D; i += NT) {
                const size_t    fi = fp8_h_off + (size_t) i;
                const uint8_t * b  = kr + (fi >> 5) * 33u;
                const float     kv = q4w_e4m3_to_f32(b[1u + (fi & 31u)]) * q4w_ue8m0_to_f32(b[0]);
                dp += q_buf[i] * kv;
            }
        } else {
            const float * ks = a.k + ((size_t) kv_row * (size_t) KVH + (size_t) kvh) * (size_t) D;
            for (int i = tid; i < D; i += NT) {
                dp += q_buf[i] * ks[i];
            }
        }
        const float dot  = q4_block_sum16<NT>(it, dp, red);
        float       bias = 0.0f;
        const int   dist = pt - s_pos;
        if (dist < a.extent && a.rel_proj != nullptr) {
            const float * rp = a.rel_proj + (size_t) dist * (size_t) d_rel;
            for (int u = 0; u < d_rel; ++u) {
                bias += r_buf[u] * rp[u];
            }
        }
        const float score = dot * scale + bias;
        float       alpha = 1.0f;
        float       w     = 0.0f;
        if (!(score <= -3.4028234e38f)) {
            if (denom == 0.0f) {
                alpha = 0.0f;
                m     = score;
                denom = 1.0f;
                w     = 1.0f;
            } else if (score > m) {
                alpha = q4x_expf(m - score);
                m     = score;
                denom = denom * alpha + 1.0f;
                w     = 1.0f;
            } else {
                w = q4x_expf(score - m);
                denom += w;
            }
        }
        if (a.kv_fmt == 1) {
            const uint16_t * vs16 =
                reinterpret_cast<const uint16_t *>(a.v) + ((size_t) kv_row * (size_t) KVH + (size_t) kvh) * (size_t) D;
            for (int i = tid; i < D; i += NT) {
                acc[i] = acc[i] * alpha + w * q4_f16_to_f32(vs16[i]);
            }
        } else if (a.kv_fmt == 2) {
            const uint8_t * vr = reinterpret_cast<const uint8_t *>(a.v) + (size_t) kv_row * fp8_row_b;
            for (int i = tid; i < D; i += NT) {
                const size_t    fi = fp8_h_off + (size_t) i;
                const uint8_t * b  = vr + (fi >> 5) * 33u;
                const float     vv = q4w_e4m3_to_f32(b[1u + (fi & 31u)]) * q4w_ue8m0_to_f32(b[0]);
                acc[i]             = acc[i] * alpha + w * vv;
            }
        } else {
            const float * vs = a.v + ((size_t) kv_row * (size_t) KVH + (size_t) kvh) * (size_t) D;
            for (int i = tid; i < D; i += NT) {
                acc[i] = acc[i] * alpha + w * vs[i];
            }
        }
        q4_sync(it);
    }

    const float   inv_d = (pos_valid && denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float * g_row = (a.gate != nullptr) ? (a.gate + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D) : nullptr;
    float *       o_row = a.out + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
    for (int i = tid; i < D; i += NT) {
        float ov = acc[i] * inv_d;
        if (pos_valid && g_row != nullptr) {
            ov *= q4x_sigmoid(g_row[i]);
        }
        o_row[i] = ov;
    }
}

Q4_HD size_t q4a_ik2_router_lds(int32_t ne) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) ne * sizeof(float));            // scores
    b        = q4a_lds_step(b, (size_t) ne * sizeof(float));            // biased
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(256) * sizeof(float));    // redv
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(256) * sizeof(int32_t));  // redi
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_sigmoid_router(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_sigmoid_router: NT multiple of 64");
    const int t   = it.bx();
    const int tid = it.tid();
    if (t >= a.T) {
        return;
    }
    constexpr int NG     = NT / 16;
    const int     ne     = a.n_expert;
    const int     k_used = a.k_used;
    float * const scores = q4_lds_take<float>(lds, (size_t) ne);
    float * const biased = q4_lds_take<float>(lds, (size_t) ne);
    float * const redv   = q4_lds_take<float>(lds, (size_t) Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, (size_t) Q4_RED_FLOATS(NT));
    const float * lrow   = a.x + (size_t) t * (size_t) ne;

    for (int e = tid; e < ne; e += NT) {
        const float s = q4x_sigmoid(lrow[e]);
        scores[e]     = s;
        biased[e]     = s + (a.y_in != nullptr ? a.y_in[e] : 0.0f);
    }
    q4_sync(it);

    int32_t * sel = a.sel_out + (size_t) t * (size_t) k_used;
    float *   wts = a.wts_out + (size_t) t * (size_t) k_used;
    const int g16 = q4_group16(it);
    const int l16 = q4_lane16(it);
    double    sum = 0.0;

    // Parallel block-wide argmax for each top-k slot (exact tie-breaking: lower expert index wins).
    for (int j = 0; j < k_used; ++j) {
        float   mv = q4_neg_inf();
        int32_t mi = ne;
        for (int e = tid; e < ne; e += NT) {
            const float v = biased[e];
            if (v > mv || (v == mv && e < mi)) {
                mv = v;
                mi = e;
            }
        }
        Q4_UNROLL
        for (int off = 8; off > 0; off >>= 1) {
            const float   ov = q4_shfl_xor(it, mv, off);
            const int32_t oi = q4_shfl_xor(it, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (l16 == 0) {
            redv[g16] = mv;
            redi[g16] = mi;
        }
        q4_sync(it);

        float   gv = q4_neg_inf();
        int32_t gi = ne;
        for (int g = l16; g < NG; g += 16) {
            const float   ov = redv[g];
            const int32_t oi = redi[g];
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        Q4_UNROLL
        for (int off = 8; off > 0; off >>= 1) {
            const float   ov = q4_shfl_xor(it, gv, off);
            const int32_t oi = q4_shfl_xor(it, gi, off);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (tid == 0) {
            const int best_e = (gi < ne) ? gi : 0;
            biased[best_e]   = q4_neg_inf();
            sel[j]           = best_e;
            wts[j]           = scores[best_e];
            sum += (double) scores[best_e];
        }
        q4_sync(it);
    }
    if (tid == 0) {
        const double inv = (double) a.route_scale / (sum + 1e-20);
        for (int j = 0; j < k_used; ++j) {
            wts[j] = (float) ((double) wts[j] * inv);
        }
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// 4-wave (128-thread, 1 expert/thread) top-k sigmoid router for n_expert <= 128:
// executes only 1 q4x_sigmoid per thread (4x faster than 32-thread 4-experts/lane) and reduces 4 waves via 32B LDS.


Q4_DEV void q4k_ik2_sigmoid_router_w32(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    const int t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int     tid    = it.tid();
    const int     w32    = tid >> 5;
    const int     lane   = tid & 31;
    const int     ne     = a.n_expert;
    const int     k_used = a.k_used;
    const float * lrow   = a.x + (size_t) t * (size_t) ne;

    // Zero-barrier, zero-LDS single-wave32 fast path when fast_moe != 0 (hardware exp2f -> 4 experts/lane).
    if (a.fast_moe != 0 && ne <= 128) {
        if (w32 != 0) {
            return;
        }
        float s[4], b[4];
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int e = lane + i * 32;
            if (e < ne) {
                s[i] = q4w34_fast_sigmoid(lrow[e]);
                b[i] = s[i] + (a.y_in != nullptr ? a.y_in[e] : 0.0f);
            } else {
                s[i] = 0.0f;
                b[i] = q4_neg_inf();
            }
        }
        int32_t * sel = a.sel_out + (size_t) t * (size_t) k_used;
        float *   wts = a.wts_out + (size_t) t * (size_t) k_used;
        float     sum = 0.0f;
        for (int j = 0; j < k_used; ++j) {
            float   mv = b[0];
            float   ms = s[0];
            int32_t mi = lane;
            Q4_UNROLL
            for (int i = 1; i < 4; ++i) {
                const int32_t ei = lane + i * 32;
                if (b[i] > mv || (b[i] == mv && ei < mi)) {
                    mv = b[i];
                    ms = s[i];
                    mi = ei;
                }
            }
            Q4_UNROLL
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = q4_shfl_xor(it, mv, off);
                const float   os = q4_shfl_xor(it, ms, off);
                const int32_t oi = q4_shfl_xor(it, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov;
                    ms = os;
                    mi = oi;
                }
            }
            if ((mi & 31) == lane) {
                const int slot = mi >> 5;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    if (slot == i) {
                        b[i] = q4_neg_inf();
                    }
                }
            }
            if (lane == 0) {
                sel[j] = mi;
                wts[j] = ms;
                sum += ms;
            }
        }
        if (lane == 0) {
            const float inv = a.route_scale / (sum + 1e-20f);
            for (int j = 0; j < k_used; ++j) {
                wts[j] *= inv;
            }
        }
        return;
    }

    float * const s_lds  = q4_lds_take<float>(lds, 144u);
    float * const w_val0 = s_lds + 128;
    int32_t *     w_idx0 = reinterpret_cast<int32_t *>(s_lds + 136);

    float b = q4_neg_inf();
    if (tid < ne) {
        const float s = (a.fast_moe != 0) ? q4w34_fast_sigmoid(lrow[tid]) : q4x_sigmoid(lrow[tid]);
        s_lds[tid]    = s;
        b             = s + (a.y_in != nullptr ? a.y_in[tid] : 0.0f);
    }

    int32_t * sel = a.sel_out + (size_t) t * (size_t) k_used;
    float *   wts = a.wts_out + (size_t) t * (size_t) k_used;
    float     sum = 0.0f;
    for (int j = 0; j < k_used; ++j) {
        float * const   w_val = w_val0 + ((j & 1) << 2);
        int32_t * const w_idx = w_idx0 + ((j & 1) << 2);
        float           mv    = b;
        int32_t         mi    = tid;
        Q4_UNROLL
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = q4_shfl_xor(it, mv, off);
            const int32_t oi = q4_shfl_xor(it, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        if (lane == 0) {
            w_val[w32] = mv;
            w_idx[w32] = mi;
        }
        q4_sync(it);
        float   gv = w_val[0];
        int32_t gi = w_idx[0];
        Q4_UNROLL
        for (int w = 1; w < 4; ++w) {
            const float   ov = w_val[w];
            const int32_t oi = w_idx[w];
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (tid == gi) {
            b = q4_neg_inf();
        }
        if (tid == 0) {
            const float ms = s_lds[gi];
            sel[j]         = gi;
            wts[j]         = ms;
            sum += ms;
        }
    }
    if (tid == 0) {
        const float inv = a.route_scale / (sum + 1e-20f);
        for (int j = 0; j < k_used; ++j) {
            wts[j] *= inv;
        }
    }
}

// Fast NVFP4 (2 contiguous rows per 16-lane group -> 50% less x cache traffic, 0% tail waste for E=2304,
// global_load_b64 + v_perm_b32 + v_fma_mix_f32) & Q8_0 (32 lanes/row) MoE up.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_up_fast(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT == 256, "q4k_ik2_moe_up_fast: NT == 256");
    const int  tid    = it.tid();
    const int  slot   = it.by();
    const int  t      = slot / a.k_used;
    const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);

    if constexpr (TYPE == q4::T_NVFP4) {
        const int  g16    = tid >> 4;
        const int  l16    = tid & 15;
        const int  row0   = (it.bx() * 16 + g16) * 2;
        const int  row1   = row0 + 1;
        const bool v0     = (t < a.T && row0 < a.n_ff);
        const bool v1     = (t < a.T && row1 < a.n_ff);
        const int  ex        = v0 ? a.sel[slot] : -1;
        const bool skip_slot = (a.wts != nullptr && v0 && a.wts[slot] == 0.0f);
        const bool ex_ok     = v0 && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
        const uint8_t * g_base = ex_ok ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
        const uint8_t * u_base = ex_ok ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
        const bool w_ok   = ex_ok && (g_base != nullptr) && (u_base != nullptr);

        float g0_acc = 0.0f, u0_acc = 0.0f;
        float g1_acc = 0.0f, u1_acc = 0.0f;
        if (w_ok) {
            const uint64_t  rb_g   = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
            const uint64_t  rb_u   = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
            const uint8_t * g_r0   = g_base + (uint64_t) row0 * rb_g;
            const uint8_t * u_r0   = u_base + (uint64_t) (merged ? (row0 + a.n_ff) : row0) * rb_u;
            const uint8_t * g_r1   = v1 ? (g_r0 + rb_g) : g_r0;
            const uint8_t * u_r1   = v1 ? (u_r0 + rb_u) : u_r0;
            const float *   xrow   = a.x + (size_t) t * (size_t) a.E;
            const int       nsub   = a.E >> 4;
            for (int sb = l16; sb < nsub; sb += 16) {
                const uint64_t  blk_off = (uint64_t) (sb >> 2) * 36u;
                const int       sub     = sb & 3;
                const int       sh8     = sub << 3;
                const uint8_t * bg0     = g_r0 + blk_off;
                const uint8_t * bu0     = u_r0 + blk_off;
                const uint8_t * bg1     = g_r1 + blk_off;
                const uint8_t * bu1     = u_r1 + blk_off;
                const float *   xp      = xrow + (size_t) sb * 16u;

                float x0, x1, x2, x3, x4, x5, x6, x7;
                float x8, x9, x10, x11, x12, x13, x14, x15;
                q4w34_ld4f_fast(xp + 0, x0, x1, x2, x3);
                q4w34_ld4f_fast(xp + 4, x4, x5, x6, x7);
                q4w34_ld4f_fast(xp + 8, x8, x9, x10, x11);
                q4w34_ld4f_fast(xp + 12, x12, x13, x14, x15);

                {
                    const float dg0 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bg0) >> sh8));
                    const float du0 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bu0) >> sh8));
                    uint32_t    gq00, gq01, uq00, uq01;
                    q4w34_ld_u32x2_g(bg0 + 4 + sub * 8, gq00, gq01);
                    q4w34_ld_u32x2_g(bu0 + 4 + sub * 8, uq00, uq01);
                    float gs0 = 0.0f, us0 = 0.0f;
                    gs0 = q4w34_nvfp4_quad_dot(gq00, false, x0, x1, x2, x3, gs0);
                    us0 = q4w34_nvfp4_quad_dot(uq00, false, x0, x1, x2, x3, us0);
                    gs0 = q4w34_nvfp4_quad_dot(gq01, false, x4, x5, x6, x7, gs0);
                    us0 = q4w34_nvfp4_quad_dot(uq01, false, x4, x5, x6, x7, us0);
                    gs0 = q4w34_nvfp4_quad_dot(gq00, true, x8, x9, x10, x11, gs0);
                    us0 = q4w34_nvfp4_quad_dot(uq00, true, x8, x9, x10, x11, us0);
                    gs0 = q4w34_nvfp4_quad_dot(gq01, true, x12, x13, x14, x15, gs0);
                    us0 = q4w34_nvfp4_quad_dot(uq01, true, x12, x13, x14, x15, us0);
                    g0_acc = q4_fma(dg0, gs0, g0_acc);
                    u0_acc = q4_fma(du0, us0, u0_acc);
                }
                {
                    const float dg1 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bg1) >> sh8));
                    const float du1 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bu1) >> sh8));
                    uint32_t    gq10, gq11, uq10, uq11;
                    q4w34_ld_u32x2_g(bg1 + 4 + sub * 8, gq10, gq11);
                    q4w34_ld_u32x2_g(bu1 + 4 + sub * 8, uq10, uq11);
                    float gs1 = 0.0f, us1 = 0.0f;
                    gs1 = q4w34_nvfp4_quad_dot(gq10, false, x0, x1, x2, x3, gs1);
                    us1 = q4w34_nvfp4_quad_dot(uq10, false, x0, x1, x2, x3, us1);
                    gs1 = q4w34_nvfp4_quad_dot(gq11, false, x4, x5, x6, x7, gs1);
                    us1 = q4w34_nvfp4_quad_dot(uq11, false, x4, x5, x6, x7, us1);
                    gs1 = q4w34_nvfp4_quad_dot(gq10, true, x8, x9, x10, x11, gs1);
                    us1 = q4w34_nvfp4_quad_dot(uq10, true, x8, x9, x10, x11, us1);
                    gs1 = q4w34_nvfp4_quad_dot(gq11, true, x12, x13, x14, x15, gs1);
                    us1 = q4w34_nvfp4_quad_dot(uq11, true, x12, x13, x14, x15, us1);
                    g1_acc = q4_fma(dg1, gs1, g1_acc);
                    u1_acc = q4_fma(du1, us1, u1_acc);
                }
            }
        }
        const float g0_sum = q4_sum16(it, g0_acc);
        const float u0_sum = q4_sum16(it, u0_acc);
        const float g1_sum = q4_sum16(it, g1_acc);
        const float u1_sum = q4_sum16(it, u1_acc);
        if (v0 && l16 == 0) {
            const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
            const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
            const float gv0 = g0_sum * sg;
            const float uv0 = u0_sum * su;
            a.out[(size_t) slot * (size_t) a.n_ff + (size_t) row0] =
                w_ok ? ((a.gate_cap * q4w34_fast_tanhf(gv0 / a.gate_cap) * q4w34_fast_sigmoid(gv0)) *
                        (a.up_cap * q4w34_fast_tanhf(uv0 / a.up_cap)))
                     : 0.0f;
            if (v1) {
                const float gv1 = g1_sum * sg;
                const float uv1 = u1_sum * su;
                a.out[(size_t) slot * (size_t) a.n_ff + (size_t) row1] =
                    w_ok ? ((a.gate_cap * q4w34_fast_tanhf(gv1 / a.gate_cap) * q4w34_fast_sigmoid(gv1)) *
                            (a.up_cap * q4w34_fast_tanhf(uv1 / a.up_cap)))
                         : 0.0f;
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const int  w32   = tid >> 5;
        const int  lane  = tid & 31;
        const int  row   = it.bx() * 8 + w32;
        const bool valid = (t < a.T && row < a.n_ff);
        const int  ex        = valid ? a.sel[slot] : -1;
        const bool skip_slot = (a.wts != nullptr && valid && a.wts[slot] == 0.0f);
        const bool ex_ok     = valid && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
        const uint8_t * g_base = ex_ok ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
        const uint8_t * u_base = ex_ok ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
        const bool w_ok  = ex_ok && (g_base != nullptr) && (u_base != nullptr);
        float      g_acc = 0.0f;
        float      u_acc = 0.0f;
        if (w_ok) {
            const uint64_t  rb_g   = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
            const uint64_t  rb_u   = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
            const uint8_t * g_row  = g_base + (uint64_t) row * rb_g;
            const uint8_t * u_row  = u_base + (uint64_t) (merged ? (row + a.n_ff) : row) * rb_u;
            const float *   xrow   = a.x + (size_t) t * (size_t) a.E;
            const int       nb     = a.E >> 5;
            const int       b_in_w = lane >> 1;
            const int       half   = lane & 1;
            for (int bi = b_in_w; bi < nb; bi += 16) {
                const uint8_t * bg = g_row + (uint64_t) bi * 34u;
                const uint8_t * bu = u_row + (uint64_t) bi * 34u;
                uint16_t        dgh, duh;
                uint32_t        gqw[4], uqw[4];
                q4w34_ld_q8_half(bg, half, dgh, gqw[0], gqw[1], gqw[2], gqw[3]);
                q4w34_ld_q8_half(bu, half, duh, uqw[0], uqw[1], uqw[2], uqw[3]);
                const float   dg = q4_f16_to_f32(dgh);
                const float   du = q4_f16_to_f32(duh);
                const float * xp = xrow + (size_t) (bi * 32 + half * 16);
                float         sg = 0.0f, su = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xp + 4 * k, x0, x1, x2, x3);
                    const uint32_t gq = gqw[k];
                    sg = q4_fma((float) (int) (int8_t) (gq & 0xffu), x0,
                         q4_fma((float) (int) (int8_t) ((gq >> 8) & 0xffu), x1,
                         q4_fma((float) (int) (int8_t) ((gq >> 16) & 0xffu), x2,
                         q4_fma((float) (int) (int8_t) (gq >> 24), x3, sg))));
                    const uint32_t uq = uqw[k];
                    su = q4_fma((float) (int) (int8_t) (uq & 0xffu), x0,
                         q4_fma((float) (int) (int8_t) ((uq >> 8) & 0xffu), x1,
                         q4_fma((float) (int) (int8_t) ((uq >> 16) & 0xffu), x2,
                         q4_fma((float) (int) (int8_t) (uq >> 24), x3, su))));
                }
                g_acc = q4_fma(dg, sg, g_acc);
                u_acc = q4_fma(du, su, u_acc);
            }
        }
        float g_sum = q4_sum16(it, g_acc);
        g_sum       = g_sum + q4_shfl_xor(it, g_sum, 16);
        float u_sum = q4_sum16(it, u_acc);
        u_sum       = u_sum + q4_shfl_xor(it, u_sum, 16);
        if (valid && lane == 0) {
            const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
            const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
            const float gv = g_sum * sg;
            const float uv = u_sum * su;
            const float gt = a.gate_cap * q4w34_tanhf(gv / a.gate_cap) * q4x_sigmoid(gv);
            const float ut = a.up_cap * q4w34_tanhf(uv / a.up_cap);
            a.out[(size_t) slot * (size_t) a.n_ff + (size_t) row] = w_ok ? (gt * ut) : 0.0f;
        }
    }
}

// Fast MoE down: for NVFP4, wave-uniform expert + 2 contiguous rows per 8-lane group (16 rows/block, 50% less x
// cache traffic, 0% tail waste for n_ff=1152, global_load_b64 + v_perm_b32 + v_fma_mix_f32, 4 expert-stripes/block,
// 256B LDS reduce) + optional fused T=1 taps=4 post-FFN shortconv + residual add; for Q8_0, wave32-per-row + fused conv.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_down_fast(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT == 128 || NT == 256, "q4k_ik2_moe_down_fast: NT == 128 or 256");
    const int tid  = it.tid();
    const int w32  = tid >> 5;
    const int lane = tid & 31;
    const int t    = it.by();

    auto store_out = [&](int out_row, float cur) {
        if (a.T == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr) {
            const int   C   = a.E;
            const float h0  = a.hist[(size_t) 0 * (size_t) C + (size_t) out_row];
            const float h1  = a.hist[(size_t) 1 * (size_t) C + (size_t) out_row];
            const float h2  = a.hist[(size_t) 2 * (size_t) C + (size_t) out_row];
            float       w0, w1, w2, w3;
            q4w34_ld4f(a.w + (size_t) out_row * 4u, w0, w1, w2, w3);
            const float conv = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            a.out[out_row]   = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[out_row] + conv) : conv;
            a.hist[(size_t) 0 * (size_t) C + (size_t) out_row] = h1;
            a.hist[(size_t) 1 * (size_t) C + (size_t) out_row] = h2;
            a.hist[(size_t) 2 * (size_t) C + (size_t) out_row] = cur;
        } else {
            a.out[(size_t) t * (size_t) a.E + (size_t) out_row] = cur;
        }
    };

    if constexpr (TYPE == q4::T_NVFP4) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
        if constexpr (NT == 256) {
            // H29b CUDA 8-expert-stripe high-occupancy NVFP4 MoE down:
            //   8 warps = 8 expert stripes in parallel (0 expert loop for k_used=8), 4 rows/block (2 row pairs,
            //   16 lanes/pair -> 576 blocks = 7.0 blocks/SM on RTX 3090), exact FP32 (__half22float2).
            const int     k_part = w32;           // 0..7
            const int     p_loc  = lane >> 4;     // 0..1 (2 row pairs = 4 rows/block)
            const int     l16    = lane & 15;     // 0..15
            const int     row0   = it.bx() * 4 + p_loc * 2;
            const int     row1   = row0 + 1;
            const bool    v0     = (t < a.T && row0 < a.E);
            const bool    v1     = (t < a.T && row1 < a.E);
            const int     nsub   = a.n_ff >> 4;
            float * const red    = q4_lds_take<float>(lds, 32u);  // 8 stripes x 4 rows

            float tot0 = 0.0f;
            float tot1 = 0.0f;
            for (int k = k_part; k < a.k_used; k += 8) {
                const int64_t   slot      = (int64_t) t * (int64_t) a.k_used + (int64_t) k;
                const int       ex        = (t < a.T) ? a.sel[slot] : -1;
                const bool      skip_slot = (a.mode != 0 && a.wts != nullptr && t < a.T && a.wts[slot] == 0.0f);
                const bool      ex_ok     = v0 && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
                const uint8_t * base  = ex_ok ? q4d_expert(a.w_d, ex) : nullptr;
                const bool      w_ok  = ex_ok && (base != nullptr);
                float           a0    = 0.0f;
                float           a1    = 0.0f;
                if (w_ok) {
                    const uint64_t  rb   = a.w_d.row_bytes;
                    const uint8_t * wr0  = base + (uint64_t) row0 * rb;
                    const uint8_t * wr1  = v1 ? (wr0 + rb) : wr0;
                    const float *   xrow = a.x + (size_t) slot * (size_t) a.n_ff;
                    for (int sb = l16; sb < nsub; sb += 16) {
                        const uint64_t  bo  = (uint64_t) (sb >> 2) * 36u;
                        const int       sub = sb & 3;
                        const int       sh8 = sub << 3;
                        const uint8_t * b0  = wr0 + bo;
                        const uint8_t * b1  = wr1 + bo;
                        const float     d0  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b0) >> sh8));
                        uint32_t        q00, q01, q10, q11;
                        q4w34_ld_u32x2_g(b0 + 4 + sub * 8, q00, q01);
                        const float     d1  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b1) >> sh8));
                        q4w34_ld_u32x2_g(b1 + 4 + sub * 8, q10, q11);

                        const float * xp = xrow + (size_t) sb * 16u;
                        float         x0, x1, x2, x3;
                        float         s0 = 0.0f, s1 = 0.0f;
                        q4w34_ld4f_fast(xp + 0, x0, x1, x2, x3);
                        s0 = q4w34_nvfp4_quad_dot(q00, false, x0, x1, x2, x3, s0);
                        s1 = q4w34_nvfp4_quad_dot(q10, false, x0, x1, x2, x3, s1);
                        q4w34_ld4f_fast(xp + 4, x0, x1, x2, x3);
                        s0 = q4w34_nvfp4_quad_dot(q01, false, x0, x1, x2, x3, s0);
                        s1 = q4w34_nvfp4_quad_dot(q11, false, x0, x1, x2, x3, s1);
                        q4w34_ld4f_fast(xp + 8, x0, x1, x2, x3);
                        s0 = q4w34_nvfp4_quad_dot(q00, true, x0, x1, x2, x3, s0);
                        s1 = q4w34_nvfp4_quad_dot(q10, true, x0, x1, x2, x3, s1);
                        q4w34_ld4f_fast(xp + 12, x0, x1, x2, x3);
                        s0 = q4w34_nvfp4_quad_dot(q01, true, x0, x1, x2, x3, s0);
                        s1 = q4w34_nvfp4_quad_dot(q11, true, x0, x1, x2, x3, s1);
                        a0 = q4_fma(d0, s0, a0);
                        a1 = q4_fma(d1, s1, a1);
                    }
                }
                a0 = q4_sum16(it, a0);
                a1 = q4_sum16(it, a1);
                if (w_ok && l16 == 0) {
                    const float sc = ((a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f) * a.wts[slot];
                    tot0 += a0 * sc;
                    tot1 += a1 * sc;
                }
            }
            if (l16 == 0) {
                red[k_part * 4 + p_loc * 2]     = tot0;
                red[k_part * 4 + p_loc * 2 + 1] = tot1;
            }
            q4_sync(it);
            if (tid < 4) {
                const int out_row = it.bx() * 4 + tid;
                if (t < a.T && out_row < a.E) {
                    const float cur = (red[tid] + red[4 + tid] + red[8 + tid] + red[12 + tid]) +
                                      (red[16 + tid] + red[20 + tid] + red[24 + tid] + red[28 + tid]);
                    store_out(out_row, cur);
                }
            }
            return;
        }
#endif
        constexpr int ROWS_BLK = (NT == 128) ? 8 : 16;
        const int     r_half   = (NT == 128) ? 0 : (w32 & 1);
        const int     k_part   = (NT == 128) ? w32 : (w32 >> 1);  // 0..3 -> 4 expert stripes in parallel
        const int     r_in_w   = lane >> 3;                       // 0..3 -> 4 row pairs (8 contiguous rows) per wave32
        const int     l8       = lane & 7;                        // 0..7 -> 8 lanes/pair (72/8 = 9 exact iters)
        const int     p_loc    = r_half * 4 + r_in_w;
        const int     row0     = it.bx() * ROWS_BLK + p_loc * 2;
        const int     row1     = row0 + 1;
        const bool    v0       = (t < a.T && row0 < a.E);
        const bool    v1       = (t < a.T && row1 < a.E);
        const int     nsub     = a.n_ff >> 4;
        float * const red      = q4_lds_take<float>(lds, (size_t) (4 * ROWS_BLK));

        float tot0 = 0.0f;
        float tot1 = 0.0f;
        for (int k = k_part; k < a.k_used; k += 4) {
            const int64_t   slot      = (int64_t) t * (int64_t) a.k_used + (int64_t) k;
            const int       ex        = (t < a.T) ? a.sel[slot] : -1;
            const bool      skip_slot = (a.mode != 0 && a.wts != nullptr && t < a.T && a.wts[slot] == 0.0f);
            const bool      ex_ok     = v0 && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
            const uint8_t * base  = ex_ok ? q4d_expert(a.w_d, ex) : nullptr;
            const bool      w_ok  = ex_ok && (base != nullptr);
            float           a0    = 0.0f;
            float           a1    = 0.0f;
            if (w_ok) {
                const uint64_t  rb   = a.w_d.row_bytes;
                const uint8_t * wr0  = base + (uint64_t) row0 * rb;
                const uint8_t * wr1  = v1 ? (wr0 + rb) : wr0;
                const float *   xrow = a.x + (size_t) slot * (size_t) a.n_ff;
                for (int sb = l8; sb < nsub; sb += 8) {
                    const uint64_t  bo  = (uint64_t) (sb >> 2) * 36u;
                    const int       sub = sb & 3;
                    const int       sh8 = sub << 3;
                    const uint8_t * b0  = wr0 + bo;
                    const uint8_t * b1  = wr1 + bo;
                    const float     d0  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b0) >> sh8));
                    uint32_t        q00, q01, q10, q11;
                    q4w34_ld_u32x2_g(b0 + 4 + sub * 8, q00, q01);
                    const float     d1  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b1) >> sh8));
                    q4w34_ld_u32x2_g(b1 + 4 + sub * 8, q10, q11);

                    const float * xp = xrow + (size_t) sb * 16u;
                    float         x0, x1, x2, x3;
                    float         s0 = 0.0f, s1 = 0.0f;

                    q4w34_ld4f_fast(xp + 0, x0, x1, x2, x3);
                    s0 = q4w34_nvfp4_quad_dot(q00, false, x0, x1, x2, x3, s0);
                    s1 = q4w34_nvfp4_quad_dot(q10, false, x0, x1, x2, x3, s1);

                    q4w34_ld4f_fast(xp + 4, x0, x1, x2, x3);
                    s0 = q4w34_nvfp4_quad_dot(q01, false, x0, x1, x2, x3, s0);
                    s1 = q4w34_nvfp4_quad_dot(q11, false, x0, x1, x2, x3, s1);

                    q4w34_ld4f_fast(xp + 8, x0, x1, x2, x3);
                    s0 = q4w34_nvfp4_quad_dot(q00, true, x0, x1, x2, x3, s0);
                    s1 = q4w34_nvfp4_quad_dot(q10, true, x0, x1, x2, x3, s1);

                    q4w34_ld4f_fast(xp + 12, x0, x1, x2, x3);
                    s0 = q4w34_nvfp4_quad_dot(q01, true, x0, x1, x2, x3, s0);
                    s1 = q4w34_nvfp4_quad_dot(q11, true, x0, x1, x2, x3, s1);

                    a0 = q4_fma(d0, s0, a0);
                    a1 = q4_fma(d1, s1, a1);
                }
            }
            a0 = a0 + q4_shfl_xor(it, a0, 4);
            a0 = a0 + q4_shfl_xor(it, a0, 2);
            a0 = a0 + q4_shfl_xor(it, a0, 1);
            a1 = a1 + q4_shfl_xor(it, a1, 4);
            a1 = a1 + q4_shfl_xor(it, a1, 2);
            a1 = a1 + q4_shfl_xor(it, a1, 1);
            if (w_ok && l8 == 0) {
                const float sc = ((a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f) * a.wts[slot];
                tot0 += a0 * sc;
                tot1 += a1 * sc;
            }
        }
        if (l8 == 0) {
            red[k_part * ROWS_BLK + p_loc * 2]     = tot0;
            red[k_part * ROWS_BLK + p_loc * 2 + 1] = tot1;
        }
        q4_sync(it);
        if (tid < ROWS_BLK) {
            const int out_row = it.bx() * ROWS_BLK + tid;
            if (t < a.T && out_row < a.E) {
                const float cur = red[tid] + red[ROWS_BLK + tid] + red[2 * ROWS_BLK + tid] + red[3 * ROWS_BLK + tid];
                store_out(out_row, cur);
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_Q8_0) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
        if (a.k_used >= 8) {
            // H29b CUDA 8-expert-stripe high-occupancy Q8_0 MoE down:
            //   8 warps = 8 expert stripes x 4 rows/block x 8 lanes/row (576 blocks = 7.0 blocks/SM on RTX 3090).
            const int     k_part = w32;           // 0..7
            const int     r_loc  = lane >> 3;     // 0..3
            const int     l8     = lane & 7;      // 0..7
            const int     row    = it.bx() * 4 + r_loc;
            const bool    valid  = (t < a.T && row < a.E);
            const int     nb     = a.n_ff >> 5;
            const int     b_in_g = l8 >> 1;       // 0..3
            const int     half   = l8 & 1;        // 0..1
            float * const red    = q4_lds_take<float>(lds, 32u);

            float total = 0.0f;
            for (int k = k_part; k < a.k_used; k += 8) {
                const int64_t   slot      = (int64_t) t * (int64_t) a.k_used + (int64_t) k;
                const int       ex        = (t < a.T) ? a.sel[slot] : -1;
                const bool      skip_slot = (a.mode != 0 && a.wts != nullptr && t < a.T && a.wts[slot] == 0.0f);
                const bool      ex_ok     = valid && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
                const uint8_t * base  = ex_ok ? q4d_expert(a.w_d, ex) : nullptr;
                const bool      w_ok  = ex_ok && (base != nullptr);
                float           acc   = 0.0f;
                if (w_ok) {
                    const uint8_t * wrow = base + (uint64_t) row * a.w_d.row_bytes;
                    const float *   xrow = a.x + (size_t) slot * (size_t) a.n_ff;
                    for (int bi = b_in_g; bi < nb; bi += 4) {
                        const uint8_t * b = wrow + (uint64_t) bi * 34u;
                        uint16_t        dh;
                        uint32_t        qw[4];
                        q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
                        const float   d  = q4_f16_to_f32(dh);
                        const float * xp = xrow + (size_t) (bi * 32 + half * 16);
                        float         s  = 0.0f;
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f_fast(xp + 4 * j, x0, x1, x2, x3);
                            const uint32_t q = qw[j];
                            s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                                q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                                q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                                q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
                        }
                        acc = q4_fma(d, s, acc);
                    }
                }
                float sum = acc + q4_shfl_xor(it, acc, 4);
                sum       = sum + q4_shfl_xor(it, sum, 2);
                sum       = sum + q4_shfl_xor(it, sum, 1);
                if (w_ok && l8 == 0) {
                    const float sd = (a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
                    total += sum * sd * a.wts[slot];
                }
            }
            if (l8 == 0) {
                red[k_part * 4 + r_loc] = total;
            }
            q4_sync(it);
            if (tid < 4) {
                const int out_row = it.bx() * 4 + tid;
                if (t < a.T && out_row < a.E) {
                    const float cur = (red[tid] + red[4 + tid] + red[8 + tid] + red[12 + tid]) +
                                      (red[16 + tid] + red[20 + tid] + red[24 + tid] + red[28 + tid]);
                    store_out(out_row, cur);
                }
            }
            return;
        }
#endif
        // 4 parallel expert stripes x 8 rows/block x 8 lanes/row (4 Q8_0 blocks/iter -> 0% tail waste for n_ff=1152).
        const int     r_loc  = (tid >> 3) & 7;
        const int     k_part = tid >> 6;  // 0..3
        const int     l8     = tid & 7;
        const int     row    = it.bx() * 8 + r_loc;
        const bool    valid  = (t < a.T && row < a.E);
        const int     nb     = a.n_ff >> 5;
        const int     b_in_g = l8 >> 1;   // 0..3
        const int     half   = l8 & 1;    // 0..1
        float * const red    = q4_lds_take<float>(lds, 32u);

        float total = 0.0f;
        for (int k = k_part; k < a.k_used; k += 4) {
            const int64_t   slot      = (int64_t) t * (int64_t) a.k_used + (int64_t) k;
            const int       ex        = (t < a.T) ? a.sel[slot] : -1;
            const bool      skip_slot = (a.mode != 0 && a.wts != nullptr && t < a.T && a.wts[slot] == 0.0f);
            const bool      ex_ok     = valid && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
            const uint8_t * base  = ex_ok ? q4d_expert(a.w_d, ex) : nullptr;
            const bool      w_ok  = ex_ok && (base != nullptr);
            float           acc   = 0.0f;
            if (w_ok) {
                const uint8_t * wrow = base + (uint64_t) row * a.w_d.row_bytes;
                const float *   xrow = a.x + (size_t) slot * (size_t) a.n_ff;
                for (int bi = b_in_g; bi < nb; bi += 4) {
                    const uint8_t * b = wrow + (uint64_t) bi * 34u;
                    uint16_t        dh;
                    uint32_t        qw[4];
                    q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
                    const float   d  = q4_f16_to_f32(dh);
                    const float * xp = xrow + (size_t) (bi * 32 + half * 16);
                    float         s  = 0.0f;
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f(xp + 4 * j, x0, x1, x2, x3);
                        const uint32_t q = qw[j];
                        s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                            q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                            q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                            q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
                    }
                    acc = q4_fma(d, s, acc);
                }
            }
            float sum = acc + q4_shfl_xor(it, acc, 4);
            sum       = sum + q4_shfl_xor(it, sum, 2);
            sum       = sum + q4_shfl_xor(it, sum, 1);
            if (w_ok && l8 == 0) {
                const float sd = (a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
                total += sum * sd * a.wts[slot];
            }
        }
        if (l8 == 0) {
            red[k_part * 8 + r_loc] = total;
        }
        q4_sync(it);
        if (tid < 8) {
            const int out_row = it.bx() * 8 + tid;
            if (t < a.T && out_row < a.E) {
                const float cur = red[tid] + red[8 + tid] + red[16 + tid] + red[24 + tid];
                store_out(out_row, cur);
            }
        }
    }
}
#endif

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_up(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_moe_up: NT multiple of 64");
    using D               = q4d<TYPE>;
    constexpr int L       = (D::RUN < 16) ? D::RUN : 16;
    constexpr int ROWS_BG = NT / 16;

    const int  slot  = it.by();
    const int  row   = it.bx() * ROWS_BG + q4_group16(it);
    const int  lane  = q4_lane16(it);
    const int  t     = slot / a.k_used;
    const bool valid = (t < a.T && row < a.n_ff);

    const bool merged    = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
    const int  ex        = valid ? a.sel[slot] : -1;
    const bool skip_slot = (a.wts != nullptr && valid && a.wts[slot] == 0.0f);
    const bool ex_ok     = valid && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
    const uint8_t * g_base = ex_ok ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
    const uint8_t * u_base = ex_ok ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
    const bool w_ok   = ex_ok && (g_base != nullptr) && (u_base != nullptr);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (w_ok) {
        const uint64_t  rb_g   = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
        const uint64_t  rb_u   = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
        const uint8_t * g_row  = g_base + (uint64_t) row * rb_g;
        const uint8_t * u_row  = u_base + (uint64_t) (merged ? (row + a.n_ff) : row) * rb_u;
        const float *   xrow   = a.x + (size_t) t * (size_t) a.E;
        const int       n_segs = a.E / L;
        for (int seg = lane; seg < n_segs; seg += 16) {
            const int e0 = seg * L;
            float     v[L];
            D::template run<L>(g_row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                g_acc = q4x_fma(v[j], xrow[e0 + j], g_acc);
            }
            D::template run<L>(u_row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                u_acc = q4x_fma(v[j], xrow[e0 + j], u_acc);
            }
        }
    }
    const float g_sum = q4_sum16(it, g_acc);
    const float u_sum = q4_sum16(it, u_acc);
    if (valid && lane == 0) {
        const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
        const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
        const float gv = g_sum * sg;
        const float uv = u_sum * su;
        const float gt = a.gate_cap * q4w34_tanhf(gv / a.gate_cap) * q4x_sigmoid(gv);
        const float ut = a.up_cap * q4w34_tanhf(uv / a.up_cap);
        a.out[(size_t) slot * (size_t) a.n_ff + (size_t) row] = w_ok ? (gt * ut) : 0.0f;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_down(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_moe_down: NT multiple of 64");
    using D               = q4d<TYPE>;
    constexpr int L       = (D::RUN < 16) ? D::RUN : 16;
    constexpr int ROWS_BG = NT / 16;

    const int  t      = it.by();
    const int  row    = it.bx() * ROWS_BG + q4_group16(it);
    const int  lane   = q4_lane16(it);
    const bool valid  = (t < a.T && row < a.E);
    const int  n_segs = a.n_ff / L;

    float total = 0.0f;
    for (int k = 0; k < a.k_used; ++k) {
        const int64_t   slot      = (int64_t) t * (int64_t) a.k_used + (int64_t) k;
        const int       ex        = valid ? a.sel[slot] : -1;
        const bool      skip_slot = (a.mode != 0 && a.wts != nullptr && valid && a.wts[slot] == 0.0f);
        const bool      ex_ok     = valid && !skip_slot && (ex >= 0) && (a.n_expert <= 0 || ex < a.n_expert);
        const uint8_t * base  = ex_ok ? q4d_expert(a.w_d, ex) : nullptr;
        const bool      w_ok  = ex_ok && (base != nullptr);
        float           acc   = 0.0f;
        if (w_ok) {
            const uint8_t * wrow  = base + (uint64_t) row * a.w_d.row_bytes;
            const float *   xrow  = a.x + (size_t) slot * (size_t) a.n_ff;
            for (int seg = lane; seg < n_segs; seg += 16) {
                const int e0 = seg * L;
                float     v[L];
                D::template run<L>(wrow + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
                Q4_UNROLL
                for (int j = 0; j < L; ++j) {
                    acc = q4x_fma(v[j], xrow[e0 + j], acc);
                }
            }
        }
        const float sum = q4_sum16(it, acc);
        if (w_ok && lane == 0) {
            const float sd = (a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
            total += sum * sd * a.wts[slot];
        }
    }
    if (valid && lane == 0) {
        a.out[(size_t) t * (size_t) a.E + (size_t) row] = total;
    }
}

template <int NT>
Q4_DEV void q4k_ik2_softcap_tanh(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int idx = it.bx() * NT + it.tid();
    if (idx >= a.E) {
        return;
    }
    a.out[idx] = a.logit_cap * q4w34_tanhf(a.x[idx] / a.logit_cap);
}

Q4_HD size_t q4a_ik2_embed_norm_lds(int32_t nt) {
    return q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_embed_norm(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_embed_norm: NT multiple of 64");
    using D         = q4d<TYPE>;
    constexpr int L = (D::RUN < 16) ? D::RUN : 16;
    const int t     = it.bx();
    const int tid   = it.tid();
    if (t >= a.T) {
        return;
    }
    const int tok = (a.d_tok != nullptr) ? a.d_tok[t] : a.pos0;
    if (tok < 0 || tok >= a.w_d.n_out) {
        return;
    }
    const uint8_t * const base = q4d_expert(a.w_d, 0);
    if (base == nullptr) {
        return;
    }
    const uint8_t * const row  = base + (uint64_t) tok * a.w_d.row_bytes;
    float * const         dst  = a.out + (size_t) t * (size_t) a.E;
    const int             E    = a.E;
    const int             nseg = (E + L - 1) / L;

    float sq = 0.0f;
    for (int seg = tid; seg < nseg; seg += NT) {
        const int e0 = seg * L;
        if (e0 + L <= E) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                dst[e0 + j] = v[j];
                sq          = q4x_fma(v[j], v[j], sq);
            }
        } else {
            for (int e = e0; e < E; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                dst[e] = v1[0];
                sq     = q4x_fma(v1[0], v1[0], sq);
            }
        }
    }
    if (a.w != nullptr) {
        float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
        const float   ss    = q4_block_sum16<NT>(it, sq, red);
        const float   scale = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        for (int e = tid; e < E; e += NT) {
            dst[e] = (dst[e] * scale) * a.w[e];
        }
    }
}

// Fused Q/K/V/R head_prep + KV cache write in one launch: grid (2*H + 2*KVH, T), NT=128.
template <int NT>
Q4_DEV void q4k_ik2_head_prep_fused(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_head_prep_fused: NT multiple of 64");
    const int bx  = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (t >= a.T) {
        return;
    }
    const int     H        = a.H;
    const int     KVH      = a.KVH;
    const int     pos0     = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int     dst_row0 = (a.dst_row_from_pos != 0 && a.d_pos != nullptr) ? a.d_pos[0] : a.dst_row0;
    float * const red      = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    if (bx < H) {
        // Q head: L2-clip + optional tau in-place.
        const int     h    = bx;
        const int     D    = a.D;
        const float * src  = a.q + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
        float *       dst  = a.out + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
        const float * wrow = (a.w != nullptr) ? (a.w + (size_t) h * (size_t) D) : nullptr;
        float         sq   = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            sq += v * v;
        }
        const float norm = q4_sqrtf(q4_block_sum16<NT>(it, sq, red));
        float       sc   = (a.clip_th > 0.0f) ? (a.clip_th / (norm + 1e-6f)) : 1.0f;
        if (sc > 1.0f) {
            sc = 1.0f;
        }
        if (a.apply_tau != 0 && a.log_floor > 0) {
            const float ratio = (float) (pos0 + t + 1) / (float) a.log_floor;
            if (ratio > 1.0f) {
                sc *= (1.0f + a.log_alpha * q4_logf(ratio));
            }
        }
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            dst[i]        = v * sc;
        }
    } else if (bx < H + KVH) {
        // K head: optional fused T=1 taps=4 shortconv + L2-clip -> k_out[dst_row0 + t] (F32 / F16 / FP8).
        const int     h   = bx - H;
        const int     D   = a.D;
        const float * src = a.k + ((size_t) t * (size_t) KVH + (size_t) h) * (size_t) D;
        float *       stage_fp8 = (a.kv_fmt == 2) ? q4_lds_take<float>(lds, (size_t) D) : nullptr;
        const size_t  head_idx  = (size_t) (dst_row0 + t) * (size_t) KVH + (size_t) h;
        auto write_k_val = [&](int idx, float val) {
            if (a.kv_fmt == 1) {
                reinterpret_cast<uint16_t *>(a.k_out)[head_idx * (size_t) D + (size_t) idx] = q4w34_f32_to_f16(val);
            } else if (a.kv_fmt == 2) {
                stage_fp8[idx] = val;
            } else {
                a.k_out[head_idx * (size_t) D + (size_t) idx] = val;
            }
        };
        auto flush_k_fp8 = [&]() {
            if (a.kv_fmt != 2) return;
            q4_sync(it);
            const int nb = D >> 5;
            uint8_t * dst_u8 = reinterpret_cast<uint8_t *>(a.k_out) + head_idx * (size_t) nb * 33u;
            for (int bi = tid; bi < nb; bi += NT) {
                q4w34_encode_mxfp8_block(stage_fp8 + (size_t) bi * 32u, dst_u8 + (size_t) bi * 33u);
            }
        };
        if (a.T == 1 && a.taps == 4 && a.states[0] != nullptr && a.hist != nullptr && D <= NT) {
            float v = 0.0f;
            if (tid < D) {
                const int   C   = KVH * D;
                const int   c   = h * D + tid;
                const float h0  = a.hist[(size_t) 0 * (size_t) C + (size_t) c];
                const float h1  = a.hist[(size_t) 1 * (size_t) C + (size_t) c];
                const float h2  = a.hist[(size_t) 2 * (size_t) C + (size_t) c];
                float       w0, w1, w2, w3;
                q4w34_ld4f(a.states[0] + (size_t) c * 4u, w0, w1, w2, w3);
                const float cur = src[tid];
                v               = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
                if (a.dyn != nullptr) {
                    const float * dh = a.dyn + (size_t) h * 4u;
                    v                = q4_fma(dh[0], cur, q4_fma(dh[1], h2, q4_fma(dh[2], h1, q4_fma(dh[3], h0, v))));
                }
                a.hist[(size_t) 0 * (size_t) C + (size_t) c] = h1;
                a.hist[(size_t) 1 * (size_t) C + (size_t) c] = h2;
                a.hist[(size_t) 2 * (size_t) C + (size_t) c] = cur;
            }
            const float norm = q4_sqrtf(q4_block_sum16<NT>(it, v * v, red));
            float       sc   = (a.clip_th > 0.0f) ? (a.clip_th / (norm + 1e-6f)) : 1.0f;
            if (sc > 1.0f) {
                sc = 1.0f;
            }
            if (tid < D) {
                write_k_val(tid, v * sc);
            }
            flush_k_fp8();
            return;
        }
        float sq = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = src[i];
            sq += v * v;
        }
        const float norm = q4_sqrtf(q4_block_sum16<NT>(it, sq, red));
        float       sc   = (a.clip_th > 0.0f) ? (a.clip_th / (norm + 1e-6f)) : 1.0f;
        if (sc > 1.0f) {
            sc = 1.0f;
        }
        for (int i = tid; i < D; i += NT) {
            write_k_val(i, src[i] * sc);
        }
        flush_k_fp8();
    } else if (bx < H + 2 * KVH) {
        // V head: optional fused T=1 taps=4 shortconv + weightless RMSNorm -> v_out[dst_row0 + t] (F32 / F16 / FP8).
        const int     h   = bx - H - KVH;
        const int     D   = a.D;
        const float * src = a.v + ((size_t) t * (size_t) KVH + (size_t) h) * (size_t) D;
        float *       stage_fp8 = (a.kv_fmt == 2) ? q4_lds_take<float>(lds, (size_t) D) : nullptr;
        const size_t  head_idx  = (size_t) (dst_row0 + t) * (size_t) KVH + (size_t) h;
        auto write_v_val = [&](int idx, float val) {
            if (a.kv_fmt == 1) {
                reinterpret_cast<uint16_t *>(a.v_out)[head_idx * (size_t) D + (size_t) idx] = q4w34_f32_to_f16(val);
            } else if (a.kv_fmt == 2) {
                stage_fp8[idx] = val;
            } else {
                a.v_out[head_idx * (size_t) D + (size_t) idx] = val;
            }
        };
        auto flush_v_fp8 = [&]() {
            if (a.kv_fmt != 2) return;
            q4_sync(it);
            const int nb = D >> 5;
            uint8_t * dst_u8 = reinterpret_cast<uint8_t *>(a.v_out) + head_idx * (size_t) nb * 33u;
            for (int bi = tid; bi < nb; bi += NT) {
                q4w34_encode_mxfp8_block(stage_fp8 + (size_t) bi * 32u, dst_u8 + (size_t) bi * 33u);
            }
        };
        if (a.T == 1 && a.taps == 4 && a.states[1] != nullptr && a.hist2 != nullptr && D <= NT) {
            float v = 0.0f;
            if (tid < D) {
                const int   C   = KVH * D;
                const int   c   = h * D + tid;
                const float h0  = a.hist2[(size_t) 0 * (size_t) C + (size_t) c];
                const float h1  = a.hist2[(size_t) 1 * (size_t) C + (size_t) c];
                const float h2  = a.hist2[(size_t) 2 * (size_t) C + (size_t) c];
                float       w0, w1, w2, w3;
                q4w34_ld4f(a.states[1] + (size_t) c * 4u, w0, w1, w2, w3);
                const float cur = src[tid];
                v               = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
                if (a.dyn2 != nullptr) {
                    const float * dh = a.dyn2 + (size_t) h * 4u;
                    v                = q4_fma(dh[0], cur, q4_fma(dh[1], h2, q4_fma(dh[2], h1, q4_fma(dh[3], h0, v))));
                }
                a.hist2[(size_t) 0 * (size_t) C + (size_t) c] = h1;
                a.hist2[(size_t) 1 * (size_t) C + (size_t) c] = h2;
                a.hist2[(size_t) 2 * (size_t) C + (size_t) c] = cur;
            }
            const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, v * v, red) / (float) D + a.eps);
            if (tid < D) {
                write_v_val(tid, v * inv_rms);
            }
            flush_v_fp8();
            return;
        }
        float sq = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = src[i];
            sq += v * v;
        }
        const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) D + a.eps);
        for (int i = tid; i < D; i += NT) {
            write_v_val(i, src[i] * inv_rms);
        }
        flush_v_fp8();
    } else if (bx < 2 * H + 2 * KVH) {
        // R head: L2-clip + optional tau in-place.
        const int     h    = bx - H - 2 * KVH;
        const int     D    = a.d_rel;
        const float * src  = a.r + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
        float *       dst  = a.r_out + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
        const float * wrow = (a.w2 != nullptr) ? (a.w2 + (size_t) h * (size_t) D) : nullptr;
        float         sq   = 0.0f;
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            sq += v * v;
        }
        const float norm = q4_sqrtf(q4_block_sum16<NT>(it, sq, red));
        float       sc   = (a.clip_th2 > 0.0f) ? (a.clip_th2 / (norm + 1e-6f)) : 1.0f;
        if (sc > 1.0f) {
            sc = 1.0f;
        }
        if (a.apply_tau != 0 && a.log_floor > 0) {
            const float ratio = (float) (pos0 + t + 1) / (float) a.log_floor;
            if (ratio > 1.0f) {
                sc *= (1.0f + a.log_alpha * q4_logf(ratio));
            }
        }
        for (int i = tid; i < D; i += NT) {
            const float v = (wrow != nullptr) ? (src[i] * wrow[i]) : src[i];
            dst[i]        = v * sc;
        }
    }
}

// Fused K+V causal shortconv in one launch: grid (ceil(KV / NT), 2).
template <int NT, bool TAPS4 = false>
Q4_DEV void q4k_ik2_shortconv_kv(const q4_item & it, unsigned char * lds, const q4a_ik2 & a) {
    (void) lds;
    const int c = it.bx() * NT + it.tid();
    const int C = a.E;
    if (c >= C) {
        return;
    }
    const int taps = (a.taps > 8) ? 8 : a.taps;
    if (taps <= 0) {
        return;
    }
    const bool    is_v  = (it.by() != 0);
    const float * x_p   = is_v ? a.v : a.k;
    const float * w_p   = is_v ? a.w2 : a.w;
    const float * d_p   = is_v ? a.dyn2 : a.dyn;
    float *       h_p   = is_v ? a.hist2 : a.hist;
    float *       o_p   = is_v ? a.v_out : a.k_out;
    float *       rec_p = is_v ? a.rec_out2 : a.rec_out;
    if (w_p == nullptr || x_p == nullptr || o_p == nullptr) {
        return;
    }
    if constexpr (TAPS4) {
        float h0 = h_p[(size_t) 0 * (size_t) C + (size_t) c];
        float h1 = h_p[(size_t) 1 * (size_t) C + (size_t) c];
        float h2 = h_p[(size_t) 2 * (size_t) C + (size_t) c];
        if (rec_p != nullptr) {
            rec_p[(size_t) 0 * (size_t) C + (size_t) c] = h0;
            rec_p[(size_t) 1 * (size_t) C + (size_t) c] = h1;
            rec_p[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        }
        float w0, w1, w2, w3;
        q4w34_ld4f(w_p + (size_t) c * 4u, w0, w1, w2, w3);
        const int heads = a.H;
        const int hd_ch = (d_p != nullptr && heads > 0) ? (C / heads) : 1;
        const int h_idx = (d_p != nullptr && heads > 0) ? (c / hd_ch) : 0;
        for (int t = 0; t < a.T; ++t) {
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            const float  cur = x_p[idx];
            if (rec_p != nullptr) {
                rec_p[(size_t) (3 + t) * (size_t) C + (size_t) c] = cur;
            }
            float acc = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            if (d_p != nullptr) {
                const float * dh = d_p + ((size_t) t * (size_t) heads + (size_t) h_idx) * 4u;
                acc              = q4_fma(dh[0], cur, q4_fma(dh[1], h2, q4_fma(dh[2], h1, q4_fma(dh[3], h0, acc))));
            }
            o_p[idx] = acc;
            h0 = h1; h1 = h2; h2 = cur;
        }
        h_p[(size_t) 0 * (size_t) C + (size_t) c] = h0;
        h_p[(size_t) 1 * (size_t) C + (size_t) c] = h1;
        h_p[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        return;
    } else {
        q4k_ik2_shortconv_general(c, C, taps, a.T, a.H, x_p, w_p, d_p, h_p, o_p, rec_p, 0, nullptr);
    }
}

// Fused post-attn / post-ffn shortconv + optional residual add (out = add_mode ? y_in + conv(x) : conv(x)).
template <int NT, bool TAPS4 = false>
Q4_DEV void q4k_ik2_shortconv_add(const q4_item & it, unsigned char * lds, const q4a_ik2 & a) {
    (void) lds;
    const int c = it.bx() * NT + it.tid();
    const int C = a.E;
    if (c >= C) {
        return;
    }
    const int taps = (a.taps > 8) ? 8 : a.taps;
    if (taps <= 0) {
        return;
    }
    if constexpr (TAPS4) {
        if (a.T >= 16 && a.rec_out == nullptr && a.x != a.out) {
            const int t0 = it.by() * 16;
            if (t0 >= a.T) return;
            const int t1 = (t0 + 16 < a.T) ? (t0 + 16) : a.T;
            float w0, w1, w2, w3;
            q4w34_ld4f(a.w + (size_t) c * 4u, w0, w1, w2, w3);
            auto get_x = [&](int idx_t) -> float {
                if (idx_t < 0) return a.hist[(size_t) (3 + idx_t) * (size_t) C + (size_t) c];
                return a.x[(size_t) idx_t * (size_t) C + (size_t) c];
            };
            float h0 = get_x(t0 - 3);
            float h1 = get_x(t0 - 2);
            float h2 = get_x(t0 - 1);
            for (int t = t0; t < t1; ++t) {
                const size_t idx = (size_t) t * (size_t) C + (size_t) c;
                const float  cur = a.x[idx];
                const float  acc = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
                a.out[idx]       = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[idx] + acc) : acc;
                h0 = h1; h1 = h2; h2 = cur;
            }
            return;
        }
        float h0 = a.hist[(size_t) 0 * (size_t) C + (size_t) c];
        float h1 = a.hist[(size_t) 1 * (size_t) C + (size_t) c];
        float h2 = a.hist[(size_t) 2 * (size_t) C + (size_t) c];
        if (a.rec_out != nullptr) {
            a.rec_out[(size_t) 0 * (size_t) C + (size_t) c] = h0;
            a.rec_out[(size_t) 1 * (size_t) C + (size_t) c] = h1;
            a.rec_out[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        }
        float w0, w1, w2, w3;
        q4w34_ld4f(a.w + (size_t) c * 4u, w0, w1, w2, w3);
        for (int t = 0; t < a.T; ++t) {
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            const float  cur = a.x[idx];
            if (a.rec_out != nullptr) {
                a.rec_out[(size_t) (3 + t) * (size_t) C + (size_t) c] = cur;
            }
            const float acc = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            a.out[idx]      = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[idx] + acc) : acc;
            h0 = h1; h1 = h2; h2 = cur;
        }
        a.hist[(size_t) 0 * (size_t) C + (size_t) c] = h0;
        a.hist[(size_t) 1 * (size_t) C + (size_t) c] = h1;
        a.hist[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        return;
    } else {
        q4k_ik2_shortconv_general(c, C, taps, a.T, 0, a.x, a.w, nullptr, a.hist, a.out, a.rec_out, a.add_mode, a.y_in);
    }
}

template <int NT>
Q4_DEV void q4k_ik2_shortconv_hist_finish(const q4_item & it, const q4a_ik2 & a) {
    const int c = it.bx() * NT + it.tid();
    const int C = a.E;
    if (c >= C || a.T < 3) return;
    a.hist[(size_t) 0 * (size_t) C + (size_t) c] = a.x[(size_t) (a.T - 3) * (size_t) C + (size_t) c];
    a.hist[(size_t) 1 * (size_t) C + (size_t) c] = a.x[(size_t) (a.T - 2) * (size_t) C + (size_t) c];
    a.hist[(size_t) 2 * (size_t) C + (size_t) c] = a.x[(size_t) (a.T - 1) * (size_t) C + (size_t) c];
}

Q4_HD size_t q4a_ik2_loop_up_lds(int32_t R) {
    return q4a_lds_step(0u, (size_t) R * sizeof(float));
}

// Zero-LDS zero-barrier fused loop-controller up projections (forget + gain F32 GEMVs) + tanh + blend:
// grid (ceil(E / (NT/16)), T, nq), NT=64 (supports batched nq=1..3 via bz).
template <int NT>
Q4_DEV void q4k_ik2_loop_up_blend(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_loop_up_blend: NT multiple of 64");
    const int qi = it.bz();
    if (a.nq > 1 && qi >= a.nq) {
        return;
    }
    const int     R     = a.n_ff;
    const int     E     = a.E;
    const bool    batch = (a.nq > 1);
    const float * g_all = batch ? a.states[6 + qi] : a.f_pre;
    const float * w_f   = batch ? a.norm_ws[qi] : a.w;
    const float * w_g   = batch ? a.states[3 + qi] : a.w2;
    const float * x_src = batch ? a.norm_xs[qi] : a.x;
    const float * m_src = batch ? a.states[qi] : a.y_in;
    float *       o_dst = batch ? a.norm_outs[qi] : a.out;

    constexpr int ROWS_BG = NT / 16;
    const int     e       = it.bx() * ROWS_BG + q4_group16(it);
    const int     l16     = q4_lane16(it);
    const bool    valid   = (e < E);

    if (a.T >= 8) {
        const int t0 = it.by() * 8;
        if (t0 >= a.T) return;
        const int nt_loc = (a.T - t0 < 8) ? (a.T - t0) : 8;
        float fa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float ga[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            const float * wf = w_f + (size_t) e * (size_t) R;
            const float * wg = w_g + (size_t) e * (size_t) R;
            if ((R & 3) == 0) {
                const int r4 = R >> 2;
                for (int i = l16; i < r4; i += 16) {
                    const int r0 = i << 2;
                    float f0, f1, f2, f3, g0, g1, g2, g3;
                    q4w34_ld4f(wf + r0, f0, f1, f2, f3);
                    q4w34_ld4f(wg + r0, g0, g1, g2, g3);
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt_loc) {
                            float v0, v1, v2, v3;
                            q4w34_ld4f(g_all + (size_t) (t0 + k) * (size_t) R + r0, v0, v1, v2, v3);
                            fa[k] = q4_fma(f0, v0, q4_fma(f1, v1, q4_fma(f2, v2, q4_fma(f3, v3, fa[k]))));
                            ga[k] = q4_fma(g0, v0, q4_fma(g1, v1, q4_fma(g2, v2, q4_fma(g3, v3, ga[k]))));
                        }
                    }
                }
            } else {
                for (int r = l16; r < R; r += 16) {
                    const float fv = wf[r];
                    const float gv = wg[r];
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        if (k < nt_loc) {
                            const float xv = g_all[(size_t) (t0 + k) * (size_t) R + r];
                            fa[k]          = q4_fma(fv, xv, fa[k]);
                            ga[k]          = q4_fma(gv, xv, ga[k]);
                        }
                    }
                }
            }
        }
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k < nt_loc) {
                const float fp = q4_sum16(it, fa[k]);
                const float gp = q4_sum16(it, ga[k]);
                if (valid && l16 == 0) {
                    const size_t idx = (size_t) (t0 + k) * (size_t) E + (size_t) e;
                    const float  fg  = (a.fast_moe != 0) ? q4w34_fast_tanhf(fp) : q4w34_tanhf(fp);
                    const float  gn  = (a.fast_moe != 0) ? q4w34_fast_tanhf(gp) : q4w34_tanhf(gp);
                    o_dst[idx]       = (1.0f - fg) * x_src[idx] + gn * m_src[idx];
                }
            }
        }
        return;
    }

    const int t = it.by();
    if (t >= a.T) return;
    const float * g_src = g_all + (size_t) t * (size_t) R;
    float fa = 0.0f;
    float ga = 0.0f;
    if (valid) {
        const float * wf = w_f + (size_t) e * (size_t) R;
        const float * wg = w_g + (size_t) e * (size_t) R;
        if ((R & 3) == 0) {
            const int r4 = R >> 2;
            for (int i = l16; i < r4; i += 16) {
                const int r0 = i << 2;
                float     f0, f1, f2, f3, g0, g1, g2, g3, v0, v1, v2, v3;
                q4w34_ld4f(wf + r0, f0, f1, f2, f3);
                q4w34_ld4f(wg + r0, g0, g1, g2, g3);
                q4w34_ld4f(g_src + r0, v0, v1, v2, v3);
                fa = q4_fma(f0, v0, q4_fma(f1, v1, q4_fma(f2, v2, q4_fma(f3, v3, fa))));
                ga = q4_fma(g0, v0, q4_fma(g1, v1, q4_fma(g2, v2, q4_fma(g3, v3, ga))));
            }
        } else {
            for (int r = l16; r < R; r += 16) {
                const float gv = g_src[r];
                fa             = q4_fma(wf[r], gv, fa);
                ga             = q4_fma(wg[r], gv, ga);
            }
        }
    }
    const float fp = q4_sum16(it, fa);
    const float gp = q4_sum16(it, ga);
    if (valid && l16 == 0) {
        const size_t idx = (size_t) t * (size_t) E + (size_t) e;
        const float  fg  = (a.fast_moe != 0) ? q4w34_fast_tanhf(fp) : q4w34_tanhf(fp);
        const float  gn  = (a.fast_moe != 0) ? q4w34_fast_tanhf(gp) : q4w34_tanhf(gp);
        o_dst[idx]       = (1.0f - fg) * x_src[idx] + gn * m_src[idx];
    }
}

Q4_HD size_t q4a_ik2_loop_down_lds(int32_t nt) {
    return q4a_lds_step(0u, (size_t) 4u * (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
}

// Fused dual-RMSNorm + loop-controller down projection (F32):
// Grid: (R, T, nq), NT=256 (supports batched nq=1..3 via bz).
template <int NT>
Q4_DEV void q4k_ik2_loop_down(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_loop_down: NT multiple of 64");
    const int r   = it.bx();
    const int qi  = it.bz();
    const int tid = it.tid();
    if (r >= a.n_ff || (a.nq > 1 && qi >= a.nq)) {
        return;
    }
    constexpr int NG    = NT / 16;
    float * const red   = q4_lds_take<float>(lds, (size_t) 4u * (size_t) Q4_RED_FLOATS(NT));
    const int     E     = a.E;
    const bool    batch = (a.nq > 1);
    const float * xall  = batch ? a.norm_xs[qi] : a.x;
    const float * mall  = batch ? a.states[qi] : a.y_in;
    const float * wx    = (batch ? a.norm_ws[qi] : a.w) + (size_t) r * (size_t) (2 * E);
    const float * wm    = wx + E;
    float *       odst  = batch ? a.norm_outs[qi] : a.out;

    if (a.T >= 8) {
        const int t0 = it.by() * 8;
        if (t0 >= a.T) return;
        const int nt_loc = (a.T - t0 < 8) ? (a.T - t0) : 8;
        float dx[8] = {0,0,0,0,0,0,0,0}, dm[8] = {0,0,0,0,0,0,0,0};
        float sqx[8] = {0,0,0,0,0,0,0,0}, sqm[8] = {0,0,0,0,0,0,0,0};
        if ((E & 3) == 0) {
            const int e4 = E >> 2;
            for (int i = tid; i < e4; i += NT) {
                const int e0 = i << 2;
                float ax0, ax1, ax2, ax3, am0, am1, am2, am3;
                q4w34_ld4f(wx + e0, ax0, ax1, ax2, ax3);
                q4w34_ld4f(wm + e0, am0, am1, am2, am3);
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    if (k < nt_loc) {
                        float x0, x1, x2, x3, m0, m1, m2, m3;
                        q4w34_ld4f(xall + (size_t) (t0 + k) * (size_t) E + e0, x0, x1, x2, x3);
                        q4w34_ld4f(mall + (size_t) (t0 + k) * (size_t) E + e0, m0, m1, m2, m3);
                        dx[k]  = q4_fma(ax0, x0, q4_fma(ax1, x1, q4_fma(ax2, x2, q4_fma(ax3, x3, dx[k]))));
                        dm[k]  = q4_fma(am0, m0, q4_fma(am1, m1, q4_fma(am2, m2, q4_fma(am3, m3, dm[k]))));
                        sqx[k] = q4_fma(x0, x0, q4_fma(x1, x1, q4_fma(x2, x2, q4_fma(x3, x3, sqx[k]))));
                        sqm[k] = q4_fma(m0, m0, q4_fma(m1, m1, q4_fma(m2, m2, q4_fma(m3, m3, sqm[k]))));
                    }
                }
            }
        } else {
            for (int e = tid; e < E; e += NT) {
                const float axv = wx[e], amv = wm[e];
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    if (k < nt_loc) {
                        const float xv = xall[(size_t) (t0 + k) * (size_t) E + e];
                        const float mv = mall[(size_t) (t0 + k) * (size_t) E + e];
                        dx[k]  = q4_fma(axv, xv, dx[k]);
                        dm[k]  = q4_fma(amv, mv, dm[k]);
                        sqx[k] = q4_fma(xv, xv, sqx[k]);
                        sqm[k] = q4_fma(mv, mv, sqm[k]);
                    }
                }
            }
        }
        const int g16 = q4_group16(it);
        const int l16 = q4_lane16(it);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k < nt_loc) {
                const float sdx  = q4_sum16(it, dx[k]);
                const float sdm  = q4_sum16(it, dm[k]);
                const float ssqx = q4_sum16(it, sqx[k]);
                const float ssqm = q4_sum16(it, sqm[k]);
                if (l16 == 0) {
                    red[0 * NG + g16] = sdx;
                    red[1 * NG + g16] = sdm;
                    red[2 * NG + g16] = ssqx;
                    red[3 * NG + g16] = ssqm;
                }
                q4_sync(it);
                if (q4_warp_id(it) == 0) {
                    float gdx = 0.0f, gdm = 0.0f, gsqx = 0.0f, gsqm = 0.0f;
                    if (tid < NG) {
                        gdx  = red[0 * NG + tid];
                        gdm  = red[1 * NG + tid];
                        gsqx = red[2 * NG + tid];
                        gsqm = red[3 * NG + tid];
                    }
                    gdx  = q4_sum16(it, gdx);
                    gdm  = q4_sum16(it, gdm);
                    gsqx = q4_sum16(it, gsqx);
                    gsqm = q4_sum16(it, gsqm);
                    if (tid == 0) {
                        const float ix = 1.0f / q4_sqrtf(gsqx / (float) E + a.eps);
                        const float im = 1.0f / q4_sqrtf(gsqm / (float) E + a.eps);
                        odst[(size_t) (t0 + k) * (size_t) a.n_ff + (size_t) r] = gdx * ix + gdm * im;
                    }
                }
                q4_sync(it);
            }
        }
        return;
    }

    const int t = it.by();
    if (t >= a.T) return;
    const float * xrow  = xall + (size_t) t * (size_t) E;
    const float * mrow  = mall + (size_t) t * (size_t) E;

    float dx = 0.0f, dm = 0.0f, sqx = 0.0f, sqm = 0.0f;
    if ((E & 3) == 0) {
        const int e4 = E >> 2;
        for (int i = tid; i < e4; i += NT) {
            const int e0 = i << 2;
            float     x0, x1, x2, x3, m0, m1, m2, m3;
            float     ax0, ax1, ax2, ax3, am0, am1, am2, am3;
            q4w34_ld4f(xrow + e0, x0, x1, x2, x3);
            q4w34_ld4f(mrow + e0, m0, m1, m2, m3);
            q4w34_ld4f(wx + e0, ax0, ax1, ax2, ax3);
            q4w34_ld4f(wm + e0, am0, am1, am2, am3);
            dx  = q4_fma(ax0, x0, q4_fma(ax1, x1, q4_fma(ax2, x2, q4_fma(ax3, x3, dx))));
            dm  = q4_fma(am0, m0, q4_fma(am1, m1, q4_fma(am2, m2, q4_fma(am3, m3, dm))));
            sqx = q4_fma(x0, x0, q4_fma(x1, x1, q4_fma(x2, x2, q4_fma(x3, x3, sqx))));
            sqm = q4_fma(m0, m0, q4_fma(m1, m1, q4_fma(m2, m2, q4_fma(m3, m3, sqm))));
        }
    } else {
        for (int e = tid; e < E; e += NT) {
            const float xv = xrow[e];
            const float mv = mrow[e];
            dx             = q4_fma(wx[e], xv, dx);
            dm             = q4_fma(wm[e], mv, dm);
            sqx            = q4_fma(xv, xv, sqx);
            sqm            = q4_fma(mv, mv, sqm);
        }
    }
    const int   g16  = q4_group16(it);
    const int   l16  = q4_lane16(it);
    const float sdx  = q4_sum16(it, dx);
    const float sdm  = q4_sum16(it, dm);
    const float ssqx = q4_sum16(it, sqx);
    const float ssqm = q4_sum16(it, sqm);
    if (l16 == 0) {
        red[0 * NG + g16] = sdx;
        red[1 * NG + g16] = sdm;
        red[2 * NG + g16] = ssqx;
        red[3 * NG + g16] = ssqm;
    }
    q4_sync(it);

    if (q4_warp_id(it) == 0) {
        float gdx = 0.0f, gdm = 0.0f, gsqx = 0.0f, gsqm = 0.0f;
        for (int g = l16; g < NG; g += 16) {
            gdx += red[0 * NG + g];
            gdm += red[1 * NG + g];
            gsqx += red[2 * NG + g];
            gsqm += red[3 * NG + g];
        }
        gdx  = q4_sum16(it, gdx);
        gdm  = q4_sum16(it, gdm);
        gsqx = q4_sum16(it, gsqx);
        gsqm = q4_sum16(it, gsqm);
        if (tid == 0) {
            const float inv_x = 1.0f / q4_sqrtf(gsqx / (float) E + a.eps);
            const float inv_m = 1.0f / q4_sqrtf(gsqm / (float) E + a.eps);
            odst[(size_t) t * (size_t) a.n_ff + (size_t) r] = gdx * inv_x + gdm * inv_m;
        }
    }
}

// Fused 1..3-way RMSNorm in one launch: grid (nq, T), NT=256 (vectorized float4).
template <int NT>
Q4_DEV void q4k_ik2_multi_norm(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_multi_norm: NT multiple of 64");
    const int qi  = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (qi >= a.nq || t >= a.T) {
        return;
    }
    const int     E     = a.E;
    const int     ldo   = (a.n_ff > 0) ? a.n_ff : E;
    const float * src   = a.norm_xs[qi] + (size_t) t * (size_t) E;
    const float * w     = a.norm_ws[qi];
    float *       dst   = a.norm_outs[qi] + (size_t) t * (size_t) ldo;
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float sq = 0.0f;
    if ((E & 3) == 0) {
        const int e4 = E >> 2;
        for (int i = tid; i < e4; i += NT) {
            float x0, x1, x2, x3;
            q4w34_ld4f(src + (size_t) (i << 2), x0, x1, x2, x3);
            sq = q4_fma(x0, x0, q4_fma(x1, x1, q4_fma(x2, x2, q4_fma(x3, x3, sq))));
        }
        const float scale = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) E + a.eps);
        if (w != nullptr) {
            for (int i = tid; i < e4; i += NT) {
                const int e0 = i << 2;
                float     x0, x1, x2, x3, w0, w1, w2, w3;
                q4w34_ld4f(src + e0, x0, x1, x2, x3);
                q4w34_ld4f(w + e0, w0, w1, w2, w3);
                dst[e0 + 0] = (x0 * scale) * w0; dst[e0 + 1] = (x1 * scale) * w1;
                dst[e0 + 2] = (x2 * scale) * w2; dst[e0 + 3] = (x3 * scale) * w3;
            }
        } else {
            for (int i = tid; i < e4; i += NT) {
                const int e0 = i << 2;
                float     x0, x1, x2, x3;
                q4w34_ld4f(src + e0, x0, x1, x2, x3);
                dst[e0 + 0] = x0 * scale; dst[e0 + 1] = x1 * scale;
                dst[e0 + 2] = x2 * scale; dst[e0 + 3] = x3 * scale;
            }
        }
        return;
    }
    for (int e = tid; e < E; e += NT) {
        const float xv = src[e];
        sq             = q4x_fma(xv, xv, sq);
    }
    const float scale = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) E + a.eps);
    if (w != nullptr) {
        for (int e = tid; e < E; e += NT) {
            dst[e] = (src[e] * scale) * w[e];
        }
    } else {
        for (int e = tid; e < E; e += NT) {
            dst[e] = src[e] * scale;
        }
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Compile-time unrolled batched attention projection GEMV (T=2..8, TC in {2,3,4,8}):
// keeps accs[TC] strictly in registers (zero local-memory spills), unpacks each Q8_0 / BF16 weight block
// ONCE across all TC tokens, and uses 128-bit BF16 loads when E%8==0.
template <int NT, int TC>
Q4_DEV void q4k_ik2_attn_projs_batched(const q4_item & it, const q4a_ik2 a) {
    static_assert(NT == 256 && (TC == 2 || TC == 3 || TC == 4 || TC == 8),
                  "q4k_ik2_attn_projs_batched: NT=256, TC in {2,3,4,8}");
    const int n_outs[6] = {a.H, a.KVH, a.D, a.d_rel, a.n_ff, a.n_expert};
    const int bx        = it.bx();
    int       p         = 0;
    int       lbx       = bx;
    int       cum       = 0;
    for (int i = 0; i < a.nq; ++i) {
        const int si = (n_outs[i] + 7) >> 3;
        if (bx < cum + si) {
            p   = i;
            lbx = bx - cum;
            break;
        }
        cum += si;
    }
    const int  tid   = it.tid();
    const int  w32   = tid >> 5;
    const int  lane  = tid & 31;
    const int  r     = lbx * 8 + w32;
    const int  n_out = n_outs[p];
    const bool live  = (r < n_out);

    const uint8_t * const base  = reinterpret_cast<const uint8_t *>(a.states[p]);
    const int             E     = a.E;
    const float * const   x_all = a.states[6 + p];
    float * const         y_all = (p < 4) ? a.outs[p] : a.norm_outs[p - 4];
    const bool            is_bf = (((a.add_mode >> p) & 1) != 0);

    float accs[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        accs[t] = 0.0f;
    }
    if (live) {
        if (!is_bf) {
            const int       nb     = E >> 5;
            const uint64_t  rb     = (uint64_t) nb * 34u;
            const uint8_t * row    = base + (uint64_t) r * rb;
            const int       b_in_w = lane >> 1;
            const int       half   = lane & 1;
            for (int bi = b_in_w; bi < nb; bi += 16) {
                const uint8_t * b = row + (uint64_t) bi * 34u;
                uint16_t        dh;
                uint32_t        qw[4];
                q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
                const float  d    = q4_f16_to_f32(dh);
                const size_t xoff = (size_t) (bi * 32 + half * 16);
                float        s[TC];
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    s[t] = 0.0f;
                }
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint32_t q  = qw[k];
                    const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                    const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                    const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                    const float    w3 = (float) (int) (int8_t) (q >> 24);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC != 8 || t < a.T) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f_fast(x_all + (size_t) t * (size_t) E + xoff + (size_t) (4 * k), x0, x1, x2, x3);
                            s[t] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, s[t]))));
                        }
                    }
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC != 8 || t < a.T) {
                        accs[t] = q4_fma(d, s[t], accs[t]);
                    }
                }
            }
        } else if ((E & 7) == 0) {
            const uint8_t * row = base + (uint64_t) r * (uint64_t) E * 2u;
            const int       e8  = E >> 3;
            for (int i = lane; i < e8; i += 32) {
                uint32_t w01, w23, w45, w67;
                q4w34_ld_u32x4_g(row + (size_t) i * 16u, w01, w23, w45, w67);
                const float  b0   = q4_as_f32((w01 & 0xffffu) << 16);
                const float  b1   = q4_as_f32(w01 & 0xffff0000u);
                const float  b2   = q4_as_f32((w23 & 0xffffu) << 16);
                const float  b3   = q4_as_f32(w23 & 0xffff0000u);
                const float  b4   = q4_as_f32((w45 & 0xffffu) << 16);
                const float  b5   = q4_as_f32(w45 & 0xffff0000u);
                const float  b6   = q4_as_f32((w67 & 0xffffu) << 16);
                const float  b7   = q4_as_f32(w67 & 0xffff0000u);
                const size_t xoff = (size_t) (i << 3);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC != 8 || t < a.T) {
                        float x0, x1, x2, x3, x4, x5, x6, x7;
                        q4w34_ld4f_fast(x_all + (size_t) t * (size_t) E + xoff, x0, x1, x2, x3);
                        q4w34_ld4f_fast(x_all + (size_t) t * (size_t) E + xoff + 4u, x4, x5, x6, x7);
                        accs[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, accs[t]))));
                        accs[t] = q4_fma(b4, x4, q4_fma(b5, x5, q4_fma(b6, x6, q4_fma(b7, x7, accs[t]))));
                    }
                }
            }
        } else {
            const uint8_t * row = base + (uint64_t) r * (uint64_t) E * 2u;
            const int       e4  = E >> 2;
            for (int i = lane; i < e4; i += 32) {
                uint32_t w01, w23;
                q4w34_ld_u32x2_g(row + (size_t) i * 8u, w01, w23);
                const float  b0   = q4_as_f32((w01 & 0xffffu) << 16);
                const float  b1   = q4_as_f32(w01 & 0xffff0000u);
                const float  b2   = q4_as_f32((w23 & 0xffffu) << 16);
                const float  b3   = q4_as_f32(w23 & 0xffff0000u);
                const size_t xoff = (size_t) (i << 2);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC != 8 || t < a.T) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f_fast(x_all + (size_t) t * (size_t) E + xoff, x0, x1, x2, x3);
                        accs[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, accs[t]))));
                    }
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC != 8 || t < a.T) {
            float sum = q4_sum16(it, accs[t]);
            sum       = sum + q4_shfl_xor(it, sum, 16);
            if (live && lane == 0) {
                y_all[(size_t) t * (size_t) n_out + (size_t) r] = sum;
            }
        }
    }
}

// Fused up-to-6-projection T=1 attention GEMV (Q, K, V, Gate, Rel in Q8_0 + Sink in BF16/Q8_0) in ONE launch,
// with independent input vectors x[p] per projection (eliminates 124 graph nodes/tok and saturates all CUs).
// Packed slots in q4a_ik2: states[0..5]=weight base ptrs, states[6..11]=x ptrs, outs[0..3]+norm_outs[0..1]=y ptrs,
// n_outs={H, KVH, D, d_rel, n_ff, n_expert}, add_mode bitmask (bit p = 1 => BF16, 0 => Q8_0).
template <int NT>
Q4_DEV void q4k_ik2_attn_projs(const q4_item & it, const q4a_ik2 a) {
    static_assert(NT == 256, "q4k_ik2_attn_projs: NT == 256");
    const int n_outs[6] = {a.H, a.KVH, a.D, a.d_rel, a.n_ff, a.n_expert};
    const int bx        = it.bx();
    int       p         = 0;
    int       lbx       = bx;
    int       cum       = 0;
    for (int i = 0; i < a.nq; ++i) {
        const int si = (n_outs[i] + 7) >> 3;
        if (bx < cum + si) {
            p   = i;
            lbx = bx - cum;
            break;
        }
        cum += si;
    }
    const int  tid   = it.tid();
    const int  w32   = tid >> 5;
    const int  lane  = tid & 31;
    const int  r     = lbx * 8 + w32;
    const int  n_out = n_outs[p];
    const bool live  = (r < n_out);

    const uint8_t * const base  = reinterpret_cast<const uint8_t *>(a.states[p]);
    const int             E     = a.E;
    const float * const   x_all = a.states[6 + p];
    float * const         y_all = (p < 4) ? a.outs[p] : a.norm_outs[p - 4];
    const bool            is_bf = (((a.add_mode >> p) & 1) != 0);

    if (a.T >= 2 && a.T <= 8) {
        float accs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (live) {
            if (!is_bf) {
                const int       nb     = E >> 5;
                const uint64_t  rb     = (uint64_t) nb * 34u;
                const uint8_t * row    = base + (uint64_t) r * rb;
                const int       b_in_w = lane >> 1;
                const int       half   = lane & 1;
                for (int bi = b_in_w; bi < nb; bi += 16) {
                    const uint8_t * b = row + (uint64_t) bi * 34u;
                    uint16_t        dh;
                    uint32_t        qw[4];
                    q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
                    const float d = q4_f16_to_f32(dh);
                    const size_t xoff = (size_t) (bi * 32 + half * 16);
                    for (int t = 0; t < a.T; ++t) {
                        const float * xp = x_all + (size_t) t * (size_t) E + xoff;
                        float s = 0.0f;
                        Q4_UNROLL
                        for (int k = 0; k < 4; ++k) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f(xp + 4 * k, x0, x1, x2, x3);
                            const uint32_t q = qw[k];
                            s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                                q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                                q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                                q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
                        }
                        accs[t] = q4_fma(d, s, accs[t]);
                    }
                }
            } else {
                const uint8_t * row = base + (uint64_t) r * (uint64_t) E * 2u;
                const int       e4  = E >> 2;
                for (int i = lane; i < e4; i += 32) {
                    uint32_t w01, w23;
                    q4w34_ld_u32x2_g(row + (size_t) i * 8u, w01, w23);
                    const float b0 = q4_as_f32((w01 & 0xffffu) << 16);
                    const float b1 = q4_as_f32(w01 & 0xffff0000u);
                    const float b2 = q4_as_f32((w23 & 0xffffu) << 16);
                    const float b3 = q4_as_f32(w23 & 0xffff0000u);
                    const size_t xoff = (size_t) (i << 2);
                    for (int t = 0; t < a.T; ++t) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f(x_all + (size_t) t * (size_t) E + xoff, x0, x1, x2, x3);
                        accs[t] = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, accs[t]))));
                    }
                }
            }
        }
        for (int t = 0; t < a.T; ++t) {
            float sum = q4_sum16(it, accs[t]);
            sum       = sum + q4_shfl_xor(it, sum, 16);
            if (live && lane == 0) {
                y_all[(size_t) t * (size_t) n_out + (size_t) r] = sum;
            }
        }
        return;
    }

    const int t = it.by();
    if (t >= a.T) {
        return;
    }
    const float * const x = x_all + (size_t) t * (size_t) E;
    float * const       y = y_all + (size_t) t * (size_t) n_out;
    float acc = 0.0f;
    if (live) {
        if (!is_bf) {
            // Wave32 Q8_0 dot product (2 lanes/block, 16 blocks/iter, branchless 32-bit loads on CUDA).
            const int       nb     = E >> 5;
            const uint64_t  rb     = (uint64_t) nb * 34u;
            const uint8_t * row    = base + (uint64_t) r * rb;
            const int       b_in_w = lane >> 1;  // 0..15
            const int       half   = lane & 1;   // 0..1 (16 int8 values)
            for (int bi = b_in_w; bi < nb; bi += 16) {
                const uint8_t * b = row + (uint64_t) bi * 34u;
                uint16_t        dh;
                uint32_t        qw[4];
                q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
                const float   d  = q4_f16_to_f32(dh);
                const float * xp = x + (size_t) (bi * 32 + half * 16);
                float         s  = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xp + 4 * k, x0, x1, x2, x3);
                    const uint32_t q = qw[k];
                    s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                        q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                        q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                        q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
                }
                acc = q4_fma(d, s, acc);
            }
        } else {
            // Wave32 BF16 dot product (8 elements/lane/iter via 128-bit load when E%8==0).
            const uint8_t * row = base + (uint64_t) r * (uint64_t) E * 2u;
            if ((E & 7) == 0) {
                const int e8 = E >> 3;
                for (int i = lane; i < e8; i += 32) {
                    uint32_t w01, w23, w45, w67;
                    q4w34_ld_u32x4_g(row + (size_t) i * 16u, w01, w23, w45, w67);
                    float x0, x1, x2, x3, x4, x5, x6, x7;
                    q4w34_ld4f(x + (size_t) (i << 3), x0, x1, x2, x3);
                    q4w34_ld4f(x + (size_t) (i << 3) + 4u, x4, x5, x6, x7);
                    acc = q4_fma(q4_as_f32((w01 & 0xffffu) << 16), x0,
                          q4_fma(q4_as_f32(w01 & 0xffff0000u), x1,
                          q4_fma(q4_as_f32((w23 & 0xffffu) << 16), x2,
                          q4_fma(q4_as_f32(w23 & 0xffff0000u), x3, acc))));
                    acc = q4_fma(q4_as_f32((w45 & 0xffffu) << 16), x4,
                          q4_fma(q4_as_f32(w45 & 0xffff0000u), x5,
                          q4_fma(q4_as_f32((w67 & 0xffffu) << 16), x6,
                          q4_fma(q4_as_f32(w67 & 0xffff0000u), x7, acc))));
                }
            } else {
                const int e4 = E >> 2;
                for (int i = lane; i < e4; i += 32) {
                    uint32_t w01, w23;
                    q4w34_ld_u32x2_g(row + (size_t) i * 8u, w01, w23);
                    float x0, x1, x2, x3;
                    q4w34_ld4f(x + (size_t) (i << 2), x0, x1, x2, x3);
                    const float b0 = q4_as_f32((w01 & 0xffffu) << 16);
                    const float b1 = q4_as_f32(w01 & 0xffff0000u);
                    const float b2 = q4_as_f32((w23 & 0xffffu) << 16);
                    const float b3 = q4_as_f32(w23 & 0xffff0000u);
                    acc = q4_fma(b0, x0, q4_fma(b1, x1, q4_fma(b2, x2, q4_fma(b3, x3, acc))));
                }
            }
        }
    }
    float sum = q4_sum16(it, acc);
    sum       = sum + q4_shfl_xor(it, sum, 16);
    if (live && lane == 0) {
        if (a.T == 1 && a.nq == 1 && a.taps == 4 && a.w != nullptr && a.hist != nullptr) {
            const int   C   = n_out;
            const float h0  = a.hist[(size_t) 0 * (size_t) C + (size_t) r];
            const float h1  = a.hist[(size_t) 1 * (size_t) C + (size_t) r];
            const float h2  = a.hist[(size_t) 2 * (size_t) C + (size_t) r];
            float       w0, w1, w2, w3;
            q4w34_ld4f(a.w + (size_t) r * 4u, w0, w1, w2, w3);
            const float conv = q4_fma(w3, sum, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            y[r]             = (a.mode != 0 && a.y_in != nullptr) ? (a.y_in[r] + conv) : conv;
            a.hist[(size_t) 0 * (size_t) C + (size_t) r] = h1;
            a.hist[(size_t) 1 * (size_t) C + (size_t) r] = h2;
            a.hist[(size_t) 2 * (size_t) C + (size_t) r] = sum;
        } else {
            y[r] = sum;
        }
    }
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// Wave W4 DSpark speculative decoding & shortconv rollback kernels (clean-room, portable CUDA/HIP/CPU-emu)

// Batched shortconv history rollback: grid (n_entries, 1, 1), NT = 256.
// Copies rec[(m + j) * C + c] -> hist[j * C + c] for j = 0 .. taps - 2 where m = a.pos0.
template <int NT>
Q4_DEV void q4k_ik2_conv_rollback(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int idx = it.bx();
    if (idx >= a.n_states || a.aux_ptr == nullptr) {
        return;
    }
    const auto * const entries = reinterpret_cast<const q4_ik2_conv_rec_entry *>(a.aux_ptr);
    const auto         e       = entries[idx];
    if (e.hist == nullptr || e.rec == nullptr || e.C <= 0) {
        return;
    }
    const int n_hist = a.taps - 1;
    const int m      = a.pos0;
    const int tid    = it.tid();
    for (int j = 0; j < n_hist; ++j) {
        const float * src = e.rec + (size_t) (m + j) * (size_t) e.C;
        float *       dst = e.hist + (size_t) j * (size_t) e.C;
        for (int c = tid; c < e.C; c += NT) {
            dst[c] = src[c];
        }
    }
}

// DSpark multi-tap fusion + RMSNorm: grid (T, 1, 1), NT = 256.
// taps layout: [n_taps, tap_ld, E] where tap_ld = a.n_ff, row offset = a.pos0 + t.
template <int NT>
Q4_DEV void q4k_ik2_dspark_mix_rms(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_mix_rms: NT multiple of 64");
    const int t   = it.bx();
    const int tid = it.tid();
    if (t >= a.T) {
        return;
    }
    const int     E      = a.E;
    const int     n_taps = a.n_states;
    const size_t  t_str  = (size_t) a.n_ff * (size_t) E;
    const size_t  r_off  = (size_t) (a.pos0 + t) * (size_t) E;
    float * const dst    = a.out + (size_t) t * (size_t) E;
    float * const red    = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float sq = 0.0f;
    for (int c = tid; c < E; c += NT) {
        float acc = 0.0f;
        for (int k = 0; k < n_taps; ++k) {
            acc = q4_fma(a.w[k], a.x[(size_t) k * t_str + r_off + (size_t) c], acc);
        }
        dst[c] = acc;
        sq     = q4_fma(acc, acc, sq);
    }
    const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) E + a.eps);
    for (int c = tid; c < E; c += NT) {
        const float nw = (a.w2 != nullptr) ? a.w2[c] : 1.0f;
        dst[c]         = (dst[c] * inv_rms) * nw;
    }
}

// DSpark fused per-head RMSNorm + NeoX half-split RoPE + optional ring-KV scatter (and optional V ring copy):
// grid (H, T, 1), NT = 128.
// w = head_norm[D] (optional), w2 = inv_freq[D/2], window = ring_cap (0 => linear dst),
// if v != nullptr && v_out != nullptr && window > 0, copies v row to ring slot in the same launch.
template <int NT>
Q4_DEV void q4k_ik2_dspark_norm_rope(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_norm_rope: NT multiple of 64");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) {
        return;
    }
    const int     D    = a.D;
    const int     half = D >> 1;
    const int     pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int     pos  = pos0 + t;
    const int     row  = (a.window > 0) ? (pos % a.window) : t;
    const float * src  = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
    float *       dst  = a.out + ((size_t) row * (size_t) a.H + (size_t) h) * (size_t) D;
    float * const buf  = q4_lds_take<float>(lds, (size_t) D);
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float sq = 0.0f;
    for (int i = tid; i < D; i += NT) {
        const float v = src[i];
        buf[i]        = v;
        sq            = q4_fma(v, v, sq);
    }
    const float inv_rms = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) D + a.eps);
    for (int i = tid; i < D; i += NT) {
        const float nw = (a.w != nullptr) ? a.w[i] : 1.0f;
        buf[i]         = (buf[i] * inv_rms) * nw;
    }
    q4_sync(it);

    for (int i = tid; i < half; i += NT) {
        const float ang = (float) pos * a.w2[i];
        const float cs  = q4w34_cosf(ang);
        const float sn  = q4w34_sinf(ang);
        const float u0  = buf[i];
        const float u1  = buf[i + half];
        dst[i]          = u0 * cs - u1 * sn;
        dst[i + half]   = u1 * cs + u0 * sn;
    }
    if (a.v != nullptr && a.v_out != nullptr) {
        const float * vsrc = a.v + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) D;
        float *       vdst = a.v_out + ((size_t) row * (size_t) a.H + (size_t) h) * (size_t) D;
        for (int i = tid; i < D; i += NT) {
            vdst[i] = vsrc[i];
        }
    }
}

// DSpark block initializer: copies anchor_h into row 0, mask_embd into rows 1..T-1,
// sets sel_out[0] = anchor, and zeroes Markov state k_out[0..R-1].
// Grid: (ceil(E / NT), T, 1), NT = 256.
template <int NT>
Q4_DEV void q4k_ik2_dspark_init_block(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int e = it.bx() * NT + it.tid();
    const int t = it.by();
    if (t >= a.T) {
        return;
    }
    if (t == 0 && it.bx() == 0) {
        if (it.tid() == 0 && a.sel_out != nullptr) {
            a.sel_out[0] = (a.d_tok != nullptr) ? a.d_tok[0] : a.pos0;
        }
        if (a.k_out != nullptr) {
            for (int r = it.tid(); r < a.n_ff; r += NT) {
                a.k_out[r] = 0.0f;
            }
        }
    }
    if (e < a.E) {
        a.out[(size_t) t * (size_t) a.E + (size_t) e] = (t == 0) ? a.x[e] : a.w[e];
    }
}

// DSpark non-causal cross + self GQA attention over ring context [k_lo .. P-1] + block [0 .. T-1]:
// grid (H, T, 1), NT = 128.
// q = [T, H, D], k/v = ring cache [cap, KVH, D], r/rel_proj = block K/V [T, KVH, D], out = [T, H, D].
// window = span (e.g. 1023 for SWA or cap for full), extent = ring cap, pos0/d_pos = P.
Q4_HD size_t q4a_ik2_dspark_attn_lds(int32_t nt, int32_t head_dim) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) 4u * (size_t) head_dim * sizeof(float));
    b        = q4a_lds_step(b, (size_t) (Q4_RED_FLOATS(nt) + 8) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_dspark_attn(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_attn: NT multiple of 64");
    const int h   = it.bx();
    const int t   = it.by();
    const int tid = it.tid();
    if (h >= a.H || t >= a.T) {
        return;
    }
    const int D     = a.D;
    const int H     = a.H;
    const int KVH   = a.KVH;
    const int kvh   = h / (H / KVH);
    const int P     = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int cap   = a.extent;
    const int span  = (a.window > 0 && a.window < cap) ? a.window : cap;
    const int k_lo  = (P > span) ? (P - span) : 0;
    const int nc    = (P > k_lo) ? (P - k_lo) : 0;
    const int nk    = nc + a.T;
    const float sc  = 1.0f / q4_sqrtf((float) D);

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    if (NT == 128 && D == 128) {
        float * const w_acc = q4_lds_take<float>(lds, 4u * 128u);
        float * const w_md  = q4_lds_take<float>(lds, 8u);
        const int     w     = tid >> 5;
        const int     lane  = tid & 31;
        const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) lane * 4u;
        float         q0, q1, q2, q3;
        q4w34_ld4f(q_src, q0, q1, q2, q3);

        float mw   = q4_neg_inf();
        float dw   = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int j = w; j < nk; j += 4) {
            const float * kp = nullptr;
            const float * vp = nullptr;
            if (j < nc) {
                const int    slot = (k_lo + j) % cap;
                const size_t off  = ((size_t) slot * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
                kp                = a.k + off;
                vp                = a.v + off;
            } else {
                const int    b   = j - nc;
                const size_t off = ((size_t) b * (size_t) KVH + (size_t) kvh) * 128u + (size_t) lane * 4u;
                kp               = a.r + off;
                vp               = a.rel_proj + off;
            }
            float k0, k1, k2, k3;
            q4w34_ld4f(kp, k0, k1, k2, k3);
            const float dp  = q4_fma(q0, k0, q4_fma(q1, k1, q4_fma(q2, k2, q3 * k3)));
            float       dot = q4_sum16(it, dp);
            dot             = dot + q4_shfl_xor(it, dot, 16);
            const float score = dot * sc;

            float alpha = 1.0f;
            float wt    = 0.0f;
            if (dw == 0.0f) {
                mw    = score;
                dw    = 1.0f;
                alpha = 0.0f;
                wt    = 1.0f;
            } else if (score > mw) {
                alpha = q4x_expf(mw - score);
                mw    = score;
                dw    = dw * alpha + 1.0f;
                wt    = 1.0f;
            } else {
                wt = q4x_expf(score - mw);
                dw += wt;
            }
            float v0, v1, v2, v3;
            q4w34_ld4f(vp, v0, v1, v2, v3);
            acc0 = q4_fma(wt, v0, acc0 * alpha);
            acc1 = q4_fma(wt, v1, acc1 * alpha);
            acc2 = q4_fma(wt, v2, acc2 * alpha);
            acc3 = q4_fma(wt, v3, acc3 * alpha);
        }

        float * dst_w = w_acc + (size_t) w * 128u + (size_t) lane * 4u;
        dst_w[0]      = acc0;
        dst_w[1]      = acc1;
        dst_w[2]      = acc2;
        dst_w[3]      = acc3;
        if (lane == 0) {
            w_md[w]     = mw;
            w_md[4 + w] = dw;
        }
        q4_sync(it);

        float m_all = q4_neg_inf();
        Q4_UNROLL
        for (int ww = 0; ww < 4; ++ww) {
            if (w_md[4 + ww] > 0.0f && w_md[ww] > m_all) {
                m_all = w_md[ww];
            }
        }
        float d_all = 0.0f;
        float o_val = 0.0f;
        Q4_UNROLL
        for (int ww = 0; ww < 4; ++ww) {
            const float dww = w_md[4 + ww];
            if (dww > 0.0f) {
                const float scw = q4x_expf(w_md[ww] - m_all);
                d_all += dww * scw;
                o_val = q4_fma(w_acc[ww * 128 + tid], scw, o_val);
            }
        }
        a.out[((size_t) t * (size_t) H + (size_t) h) * 128u + (size_t) tid] = (d_all > 0.0f) ? (o_val / d_all) : 0.0f;
        return;
    }
#endif

    float * const q_buf = q4_lds_take<float>(lds, (size_t) D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) D);
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * q_src = a.q + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
    for (int i = tid; i < D; i += NT) {
        q_buf[i] = q_src[i];
        acc[i]   = 0.0f;
    }
    q4_sync(it);

    float m     = q4_neg_inf();
    float denom = 0.0f;
    for (int j = 0; j < nk; ++j) {
        const float * ks = nullptr;
        const float * vs = nullptr;
        if (j < nc) {
            const int    slot = (k_lo + j) % cap;
            const size_t off  = ((size_t) slot * (size_t) KVH + (size_t) kvh) * (size_t) D;
            ks                = a.k + off;
            vs                = a.v + off;
        } else {
            const int    b   = j - nc;
            const size_t off = ((size_t) b * (size_t) KVH + (size_t) kvh) * (size_t) D;
            ks               = a.r + off;
            vs               = a.rel_proj + off;
        }
        float dp = 0.0f;
        for (int i = tid; i < D; i += NT) {
            dp = q4_fma(q_buf[i], ks[i], dp);
        }
        const float score = q4_block_sum16<NT>(it, dp, red) * sc;
        float       alpha = 1.0f;
        float       wt    = 0.0f;
        if (denom == 0.0f) {
            m     = score;
            denom = 1.0f;
            alpha = 0.0f;
            wt    = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            wt    = 1.0f;
        } else {
            wt = q4x_expf(score - m);
            denom += wt;
        }
        for (int i = tid; i < D; i += NT) {
            acc[i] = acc[i] * alpha + wt * vs[i];
        }
        q4_sync(it);
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float *     o_row = a.out + ((size_t) t * (size_t) H + (size_t) h) * (size_t) D;
    for (int i = tid; i < D; i += NT) {
        o_row[i] = acc[i] * inv_d;
    }
}

// DSpark SwiGLU elementwise: out[i] = SiLU(x[i]) * y_in[i], grid (ceil(E / NT), 1, 1), NT = 256.
template <int NT>
Q4_DEV void q4k_ik2_dspark_silu_mul(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int i = it.bx() * NT + it.tid();
    if (i >= a.E) {
        return;
    }
    a.out[i] = q4x_silu(a.x[i]) * a.y_in[i];
}

// DSpark Markov RNN input packer: packs [state[R], bf16(markov_w1[*d_tok])[R], h_row[C], f_rnn[C]] into F32 out[2R+2C].
// Grid: (ceil((2*R + 2*C) / NT), 1, 1), NT = 256.
template <int NT>
Q4_DEV void q4k_ik2_dspark_rnn_in(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int R   = a.n_ff;
    const int C   = a.E;
    const int tot = 2 * R + 2 * C;
    const int i   = it.bx() * NT + it.tid();
    if (i >= tot) {
        return;
    }
    float v = 0.0f;
    if (i < R) {
        v = a.x[i];
    } else if (i < 2 * R) {
        const int tok = (a.d_tok != nullptr) ? a.d_tok[0] : a.pos0;
        const int r   = i - R;
        if (a.mode == 1) {
            // BF16 markov_w1[vocab, R]
            const uint8_t * p = reinterpret_cast<const uint8_t *>(a.aux_ptr) + ((size_t) tok * (size_t) R + (size_t) r) * 2u;
            uint16_t        b = 0;
            memcpy(&b, p, 2);
            v = q4_as_f32(((uint32_t) b) << 16);
        } else {
            const float * p = reinterpret_cast<const float *>(a.aux_ptr);
            v               = p[(size_t) tok * (size_t) R + (size_t) r];
        }
    } else if (i < 2 * R + C) {
        v = a.y_in[i - 2 * R];
    } else {
        v = a.w[i - 2 * R - C];
    }
    a.out[i] = v;
}

// DSpark Markov RNN gate update:
//   gate   = sigmoid(proj[i] + bias[i])
//   state  = gate * state + (1 - gate) * tanh(proj[R + i] + bias[R + i])
//   latent = tanh(proj[2R + i] + bias[2R + i])
//   out[i] = (w2 != nullptr) ? latent * w2[i] : latent
// Grid: (ceil(R / NT), 1, 1), NT = 64.
template <int NT>
Q4_DEV void q4k_ik2_dspark_rnn_gates(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    const int R = a.n_ff;
    const int i = it.bx() * NT + it.tid();
    if (i >= R) {
        return;
    }
    const float gr   = a.x[i] + a.w[i];
    const float cr   = a.x[R + i] + a.w[R + i];
    const float orw  = a.x[2 * R + i] + a.w[2 * R + i];
    const float gate = q4x_sigmoid(gr);
    a.k_out[i]       = gate * a.k_out[i] + (1.0f - gate) * q4w34_tanhf(cr);
    const float lat  = q4w34_tanhf(orw);
    a.out[i]         = (a.w2 != nullptr) ? (lat * a.w2[i]) : lat;
}

// DSpark per-row symmetric INT8 quantization for folded Markov head [T, V] -> int8[T, V_ld] + scale[T].
// Grid: (T, 1, 1), NT = 256.
template <int NT>
Q4_DEV void q4k_ik2_dspark_quant_rows(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_quant_rows: NT multiple of 64");
    const int r   = it.bx();
    const int tid = it.tid();
    if (r >= a.T) {
        return;
    }
    const int     V    = a.E;
    const int     V_ld = a.extent;
    const float * src  = a.x + (size_t) r * (size_t) V;
    int8_t *      dst  = reinterpret_cast<int8_t *>(a.aux_out) + (size_t) r * (size_t) V_ld;
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float mx = 0.0f;
    for (int v = tid; v < V; v += NT) {
        const float av = src[v] >= 0.0f ? src[v] : -src[v];
        if (av > mx) {
            mx = av;
        }
    }
    Q4_UNROLL
    for (int off = 8; off > 0; off >>= 1) {
        const float ov = q4_shfl_xor(it, mx, off);
        if (ov > mx) {
            mx = ov;
        }
    }
    constexpr int NG = NT / 16;
    if ((tid & 15) == 0) {
        red[tid >> 4] = mx;
    }
    q4_sync(it);
    float gmx = 0.0f;
    for (int g = 0; g < NG; ++g) {
        if (red[g] > gmx) {
            gmx = red[g];
        }
    }
    const float sc     = (gmx > 0.0f) ? (gmx / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) {
        a.wts_out[r] = sc;
    }
    for (int v = tid; v < V_ld; v += NT) {
        if (v < V) {
            float qv = src[v] * inv_sc;
            if (qv > 127.0f) qv = 127.0f;
            if (qv < -127.0f) qv = -127.0f;
            const int qi = (qv >= 0.0f) ? (int) (qv + 0.5f) : (int) (qv - 0.5f);
            dst[v]       = (int8_t) qi;
        } else {
            dst[v] = 0;
        }
    }
}

// DSpark folded Markov head GEMV + base + bias + 2-stage argmax:
// Stage 1: grid (nb, 1, 1), NT = 256, writes partial best (wts_out[bx], sel_out[bx]).
// Stage 2: grid (1, 1, 1), NT = 256, reduces nb partials -> writes winner to ((int32_t*)aux_out)[0].
Q4_HD size_t q4a_ik2_dspark_pick_lds(int32_t nt, int32_t R) {
    size_t b = 0;
    b        = q4a_lds_step(b, (size_t) R * sizeof(float));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));
    b        = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_ik2_dspark_markov_pick_p1(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_markov_pick_p1: NT multiple of 64");
    const int       R     = a.n_ff;
    const int       V     = a.E;
    const int       V_ld  = a.extent;
    const int       tid   = it.tid();
    const int       bx    = it.bx();
    const int       nb    = a.n_states;
    float * const   s_lat = q4_lds_take<float>(lds, (size_t) R);
    float * const   redf  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi  = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));
    float * const   reds  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const bool      want_sum = (a.k_out != nullptr);

    for (int r = tid; r < R; r += NT) {
        s_lat[r] = a.x[r];
    }
    q4_sync(it);

    float   bv = q4_neg_inf();
    int32_t bi = V;
    float   bs = 0.0f;

    auto upd = [&](float tot, int vk) {
        if (want_sum) {
            if (bs == 0.0f) {
                bv = tot;
                bi = vk;
                bs = 1.0f;
            } else if (tot > bv) {
                bs = bs * q4w34_fast_expf(bv - tot) + 1.0f;
                bv = tot;
                bi = vk;
            } else {
                bs += q4w34_fast_expf(tot - bv);
                if (tot == bv && vk < bi) bi = vk;
            }
        } else {
            if (tot > bv || (tot == bv && vk < bi)) {
                bv = tot;
                bi = vk;
            }
        }
    };

    if (a.mode == 1) {
        const int8_t * const fq    = reinterpret_cast<const int8_t *>(a.aux_ptr);
        const int            n_v4  = V_ld >> 2;
        const int            g_tid = bx * NT + tid;
        const int            g_str = nb * NT;
        for (int v4 = g_tid; v4 < n_v4; v4 += g_str) {
            const int v0 = v4 << 2;
            float     s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; ++r) {
                const uint32_t q4 = q4d_le32(reinterpret_cast<const uint8_t *>(fq) + (size_t) r * (size_t) V_ld + (size_t) v0);
                const float lr = s_lat[r];
                s0             = q4_fma((float) (int) (int8_t) (q4 & 0xffu), lr, s0);
                s1             = q4_fma((float) (int) (int8_t) ((q4 >> 8) & 0xffu), lr, s1);
                s2             = q4_fma((float) (int) (int8_t) ((q4 >> 16) & 0xffu), lr, s2);
                s3             = q4_fma((float) (int) (int8_t) (q4 >> 24), lr, s3);
            }
            const float ss[4] = {s0, s1, s2, s3};
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int vk = v0 + k;
                if (vk < V) {
                    upd(ss[k] + a.y_in[vk] + a.w2[vk], vk);
                }
            }
        }
    } else {
        const float * const fw    = a.w;
        const int           g_tid = bx * NT + tid;
        const int           g_str = nb * NT;
        for (int v = g_tid; v < V; v += g_str) {
            float s = 0.0f;
            for (int r = 0; r < R; ++r) {
                s = q4_fma(fw[(size_t) r * (size_t) V_ld + (size_t) v], s_lat[r], s);
            }
            upd(s + a.y_in[v] + a.w2[v], v);
        }
    }

    Q4_UNROLL
    for (int off = 8; off > 0; off >>= 1) {
        const float   ov = q4_shfl_xor(it, bv, off);
        const int32_t oi = q4_shfl_xor(it, bi, off);
        const float   os = q4_shfl_xor(it, bs, off);
        if (want_sum) {
            if (os > 0.0f) {
                if (bs == 0.0f) {
                    bv = ov; bi = oi; bs = os;
                } else if (ov > bv) {
                    bs = os + bs * q4w34_fast_expf(bv - ov);
                    bv = ov; bi = oi;
                } else {
                    bs += os * q4w34_fast_expf(ov - bv);
                    if (ov == bv && oi < bi) bi = oi;
                }
            }
        } else {
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
    }
    constexpr int NG = NT / 16;
    if ((tid & 15) == 0) {
        redf[tid >> 4] = bv;
        redi[tid >> 4] = bi;
        reds[tid >> 4] = bs;
    }
    q4_sync(it);
    if (tid == 0) {
        float   gv = q4_neg_inf();
        int32_t gi = V;
        float   gs = 0.0f;
        for (int g = 0; g < NG; ++g) {
            if (want_sum) {
                const float os = reds[g];
                const float ov = redf[g];
                const int32_t oi = redi[g];
                if (os > 0.0f) {
                    if (gs == 0.0f) {
                        gv = ov; gi = oi; gs = os;
                    } else if (ov > gv) {
                        gs = os + gs * q4w34_fast_expf(gv - ov);
                        gv = ov; gi = oi;
                    } else {
                        gs += os * q4w34_fast_expf(ov - gv);
                        if (ov == gv && oi < gi) gi = oi;
                    }
                }
            } else {
                if (redf[g] > gv || (redf[g] == gv && redi[g] < gi)) {
                    gv = redf[g];
                    gi = redi[g];
                }
            }
        }
        a.wts_out[bx] = gv;
        a.sel_out[bx] = gi;
        if (want_sum) a.k_out[bx] = gs;
    }
}

template <int NT>
Q4_DEV void q4k_ik2_dspark_markov_pick_p2(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ik2_dspark_markov_pick_p2: NT multiple of 64");
    const int       nb       = a.n_states;
    const int       tid      = it.tid();
    float * const   redf     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi     = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));
    float * const   reds     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const bool      want_sum = (a.k_out != nullptr && a.v_out != nullptr);

    float   bv = q4_neg_inf();
    int32_t bi = a.E;
    float   bs = 0.0f;
    for (int i = tid; i < nb; i += NT) {
        const float   v   = a.wts_out[i];
        const int32_t idx = a.sel_out[i];
        if (want_sum) {
            const float os = a.k_out[i];
            if (os > 0.0f) {
                if (bs == 0.0f) {
                    bv = v; bi = idx; bs = os;
                } else if (v > bv) {
                    bs = os + bs * q4w34_fast_expf(bv - v);
                    bv = v; bi = idx;
                } else {
                    bs += os * q4w34_fast_expf(v - bv);
                    if (v == bv && idx < bi) bi = idx;
                }
            }
        } else {
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
    }
    Q4_UNROLL
    for (int off = 8; off > 0; off >>= 1) {
        const float   ov = q4_shfl_xor(it, bv, off);
        const int32_t oi = q4_shfl_xor(it, bi, off);
        const float   os = q4_shfl_xor(it, bs, off);
        if (want_sum) {
            if (os > 0.0f) {
                if (bs == 0.0f) {
                    bv = ov; bi = oi; bs = os;
                } else if (ov > bv) {
                    bs = os + bs * q4w34_fast_expf(bv - ov);
                    bv = ov; bi = oi;
                } else {
                    bs += os * q4w34_fast_expf(ov - bv);
                    if (ov == bv && oi < bi) bi = oi;
                }
            }
        } else {
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
    }
    constexpr int NG = NT / 16;
    if ((tid & 15) == 0) {
        redf[tid >> 4] = bv;
        redi[tid >> 4] = bi;
        reds[tid >> 4] = bs;
    }
    q4_sync(it);
    if (tid == 0) {
        float   gv = q4_neg_inf();
        int32_t gi = 0;
        float   gs = 0.0f;
        for (int g = 0; g < NG; ++g) {
            if (want_sum) {
                const float os = reds[g];
                const float ov = redf[g];
                const int32_t oi = redi[g];
                if (os > 0.0f) {
                    if (gs == 0.0f) {
                        gv = ov; gi = oi; gs = os;
                    } else if (ov > gv) {
                        gs = os + gs * q4w34_fast_expf(gv - ov);
                        gv = ov; gi = oi;
                    } else {
                        gs += os * q4w34_fast_expf(ov - gv);
                        if (ov == gv && oi < gi) gi = oi;
                    }
                }
            } else {
                if (redf[g] > gv || (redf[g] == gv && redi[g] < gi)) {
                    gv = redf[g];
                    gi = redi[g];
                }
            }
        }
        reinterpret_cast<int32_t *>(a.aux_out)[0] = gi;
        if (want_sum) {
            a.v_out[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Expert-grouped batched MoE for T >= 2 (n_expert <= 256, n_slots = T * k_used <= 8192, MAX_GRP = 4 per group,
// 100% deterministic, zero scratch spill, sm_70+ warp-uniform, & graph-capturable).
// Metadata layout in int32_t grp_meta[1 + 6 * g_max] where g_max = (n_slots <= 64) ? 64 : n_slots
// (preserving exact legacy offsets 65 / 129 for n_slots <= 64 so SYCL Q8 grouped readers stay compatible):
//   [0]                        = n_grp (0 .. n_slots)
//   [1 .. g_max]               = expert ID per group
//   [1 + g_max .. 2*g_max]     = slot count per group (1 .. 4)
//   [1 + 2*g_max + u*4 + j]    = slot index (t * k_used + k) for group u, j = 0 .. cnt - 1.
Q4_HD size_t q4a_ik2_moe_group_lds() {
    return q4a_lds_step(0u, (size_t) (256u + 256u) * sizeof(int32_t));
}

template <int NT>
Q4_DEV void q4k_ik2_moe_group(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    static_assert(NT == 256, "q4k_ik2_moe_group: NT == 256");
    const int       tid     = it.tid();
    const int       n_slots = a.T * a.k_used;
    int32_t * const s_sel   = q4_lds_take<int32_t>(lds, 256u);
    int32_t * const s_flag  = q4_lds_take<int32_t>(lds, 256u);

    // Pass 1: tiled coalesced load of a.sel into s_sel[256]; count slots targeting expert == tid.
    // Thread 0 also counts out-of-range/invalid selections so every slot 0..n_slots-1 is emitted
    // (as ex = -1 groups) and explicitly zeroed before reduction (never leaving stale scratch).
    int cnt     = 0;
    int cnt_inv = 0;
    for (int s0 = 0; s0 < n_slots; s0 += 256) {
        const int chunk = (n_slots - s0 < 256) ? (n_slots - s0) : 256;
        if (tid < chunk) {
            s_sel[tid] = a.sel[s0 + tid];
        }
        q4_sync(it);
        if (tid < a.n_expert) {
            for (int k = 0; k < chunk; ++k) {
                const int v = s_sel[k];
                if (v == tid) {
                    ++cnt;
                }
                if (tid == 0 && (v < 0 || v >= a.n_expert)) {
                    ++cnt_inv;
                }
            }
        }
        q4_sync(it);
    }

    const int ng = (cnt + 3) >> 2;  // ceil(cnt / 4) groups (max 4 slots each)
    s_flag[tid]  = (tid < a.n_expert) ? ng : 0;
    q4_sync(it);

    int u0 = 0;
    if (tid < a.n_expert) {
        for (int e = 0; e < tid; ++e) {
            u0 += s_flag[e];
        }
    }
    int32_t * const meta = reinterpret_cast<int32_t *>(a.aux_out);
    int             inv_u = 0;
    if (tid == 0) {
        int tot = 0;
        for (int e = 0; e < a.n_expert && e < 256; ++e) {
            tot += s_flag[e];
        }
        inv_u   = tot;
        meta[0] = tot + ((cnt_inv + 3) >> 2);
    }

    // Pass 2: tiled coalesced reload of a.sel; emit groups directly into meta with zero local array spills.
    // Clamp g_max >= 64 so n_slots <= 64 uses exact legacy offsets 65 / 129 (SYCL Q8 grouped compatibility).
    const int g_max     = (n_slots <= 64) ? 64 : n_slots;
    const int slots_off = 1 + 2 * g_max;
    int       cur_u     = u0;
    int       cur_j     = 0;
    int       inv_j     = 0;
    for (int s0 = 0; s0 < n_slots; s0 += 256) {
        const int chunk = (n_slots - s0 < 256) ? (n_slots - s0) : 256;
        if (tid < chunk) {
            s_sel[tid] = a.sel[s0 + tid];
        }
        q4_sync(it);
        if (tid < a.n_expert && cnt > 0) {
            for (int k = 0; k < chunk; ++k) {
                if (s_sel[k] == tid) {
                    if (cur_j == 0 && cur_u < g_max) {
                        meta[1 + cur_u] = tid;
                    }
                    if (cur_u < g_max) {
                        meta[slots_off + cur_u * 4 + cur_j] = s0 + k;
                    }
                    ++cur_j;
                    if (cur_j == 4) {
                        if (cur_u < g_max) {
                            meta[1 + g_max + cur_u] = 4;
                        }
                        ++cur_u;
                        cur_j = 0;
                    }
                }
            }
        }
        if (tid == 0 && cnt_inv > 0) {
            for (int k = 0; k < chunk; ++k) {
                const int v = s_sel[k];
                if (v < 0 || v >= a.n_expert) {
                    if (inv_j == 0 && inv_u < g_max) {
                        meta[1 + inv_u] = -1;
                    }
                    if (inv_u < g_max) {
                        meta[slots_off + inv_u * 4 + inv_j] = s0 + k;
                    }
                    ++inv_j;
                    if (inv_j == 4) {
                        if (inv_u < g_max) {
                            meta[1 + g_max + inv_u] = 4;
                        }
                        ++inv_u;
                        inv_j = 0;
                    }
                }
            }
        }
        q4_sync(it);
    }
    if (tid < a.n_expert && cur_j > 0 && cur_u < g_max) {
        meta[1 + g_max + cur_u] = cur_j;
    }
    if (tid == 0 && inv_j > 0 && inv_u < g_max) {
        meta[1 + g_max + inv_u] = inv_j;
    }
}

template <int C>
Q4_DEV void q4k_ik2_moe_up_grp_nvfp4(const q4_item & it, const q4a_ik2 & a, const int32_t * slot_ptr, int ex) {
    const int n_slots = a.T * a.k_used;
    int       slots[C];
    int       ts[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const int sl = slot_ptr[j];
        slots[j]     = sl;
        ts[j]        = (sl >= 0 && sl < n_slots) ? (sl / a.k_used) : 0;
    }
    const int  tid    = it.tid();
    const int  g16    = tid >> 4;
    const int  l16    = tid & 15;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // 1 row per 16-lane group (16 rows/CTA, 2x grid occupancy, half register footprint -> 0 lmem spills,
    // single x load per quad shared across gate & up).
    const int  row    = it.bx() * 16 + g16;
    const bool valid  = (row < a.n_ff);
    const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
    const bool ex_ok  = (ex >= 0 && ex < a.n_expert);
    const uint8_t * g_base = (valid && ex_ok) ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
    const uint8_t * u_base = (valid && ex_ok) ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
    const bool w_ok   = valid && ex_ok && (g_base != nullptr) && (u_base != nullptr);

    float g_acc[C], u_acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        g_acc[j] = 0.0f;
        u_acc[j] = 0.0f;
    }
    if (w_ok) {
        const uint64_t  rb_g = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
        const uint64_t  rb_u = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
        const uint8_t * g_r  = g_base + (uint64_t) row * rb_g;
        const uint8_t * u_r  = u_base + (uint64_t) (merged ? (row + a.n_ff) : row) * rb_u;
        const int       nsub = a.E >> 4;
        for (int sb = l16; sb < nsub; sb += 16) {
            const uint64_t  bo  = (uint64_t) (sb >> 2) * 36u;
            const int       sub = sb & 3;
            const int       sh8 = sub << 3;
            const uint8_t * bg  = g_r + bo;
            const uint8_t * bu  = u_r + bo;

            const float dg = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bg) >> sh8));
            uint32_t    gq0, gq1, uq0, uq1;
            q4w34_ld_u32x2_g(bg + 4 + sub * 8, gq0, gq1);
            const float du = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bu) >> sh8));
            q4w34_ld_u32x2_g(bu + 4 + sub * 8, uq0, uq1);

            const size_t x_off = (size_t) sb * 16u;
            if constexpr (C == 1) {
                float gs0 = 0.0f, us0 = 0.0f;
                const float * xp = a.x + (size_t) ts[0] * (size_t) a.E + x_off;
                float         x0, x1, x2, x3;
                q4w34_ld4f_fast(xp + 0, x0, x1, x2, x3);
                gs0 = q4w34_nvfp4_quad_dot(gq0, false, x0, x1, x2, x3, gs0);
                us0 = q4w34_nvfp4_quad_dot(uq0, false, x0, x1, x2, x3, us0);
                q4w34_ld4f_fast(xp + 4, x0, x1, x2, x3);
                gs0 = q4w34_nvfp4_quad_dot(gq1, false, x0, x1, x2, x3, gs0);
                us0 = q4w34_nvfp4_quad_dot(uq1, false, x0, x1, x2, x3, us0);
                q4w34_ld4f_fast(xp + 8, x0, x1, x2, x3);
                gs0 = q4w34_nvfp4_quad_dot(gq0, true, x0, x1, x2, x3, gs0);
                us0 = q4w34_nvfp4_quad_dot(uq0, true, x0, x1, x2, x3, us0);
                q4w34_ld4f_fast(xp + 12, x0, x1, x2, x3);
                gs0 = q4w34_nvfp4_quad_dot(gq1, true, x0, x1, x2, x3, gs0);
                us0 = q4w34_nvfp4_quad_dot(uq1, true, x0, x1, x2, x3, us0);
                g_acc[0] = q4_fma(dg, gs0, g_acc[0]);
                u_acc[0] = q4_fma(du, us0, u_acc[0]);
            } else {
                float gs[C], us[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    gs[j] = 0.0f;
                    us[j] = 0.0f;
                }
                auto do_quad = [&](uint32_t gq, uint32_t uq, bool hi, size_t qoff) {
                    float a0, a1, a2, a3, b0, b1, b2, b3;
                    q4w34_nvfp4_unpack4(gq, hi, a0, a1, a2, a3);
                    q4w34_nvfp4_unpack4(uq, hi, b0, b1, b2, b3);
                    Q4_UNROLL
                    for (int j = 0; j < C; ++j) {
                        float x0, x1, x2, x3;
                        q4w34_ld4f_fast(a.x + (size_t) ts[j] * (size_t) a.E + x_off + qoff, x0, x1, x2, x3);
                        gs[j] = q4w34_quad_fma(a0, a1, a2, a3, x0, x1, x2, x3, gs[j]);
                        us[j] = q4w34_quad_fma(b0, b1, b2, b3, x0, x1, x2, x3, us[j]);
                    }
                };
                do_quad(gq0, uq0, false, 0u);
                do_quad(gq1, uq1, false, 4u);
                do_quad(gq0, uq0, true, 8u);
                do_quad(gq1, uq1, true, 12u);
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    g_acc[j] = q4_fma(dg, gs[j], g_acc[j]);
                    u_acc[j] = q4_fma(du, us[j], u_acc[j]);
                }
            }
        }
    }
    const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
    const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const float g_sum = q4_sum16(it, g_acc[j]);
        const float u_sum = q4_sum16(it, u_acc[j]);
        const int   sl    = slots[j];
        if (valid && l16 == 0 && sl >= 0 && sl < n_slots) {
            const float gv = g_sum * sg;
            const float uv = u_sum * su;
            a.out[(size_t) sl * (size_t) a.n_ff + (size_t) row] =
                w_ok ? ((a.gate_cap * q4w34_fast_tanhf(gv / a.gate_cap) * q4w34_fast_sigmoid(gv)) *
                        (a.up_cap * q4w34_fast_tanhf(uv / a.up_cap)))
                     : 0.0f;
        }
    }
#else
    const int  row0   = (it.bx() * 16 + g16) * 2;
    const int  row1   = row0 + 1;
    const bool v0     = (row0 < a.n_ff);
    const bool v1     = (row1 < a.n_ff);
    const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
    const bool ex_ok  = (ex >= 0 && ex < a.n_expert);
    const uint8_t * g_base = (v0 && ex_ok) ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
    const uint8_t * u_base = (v0 && ex_ok) ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
    const bool w_ok   = v0 && ex_ok && (g_base != nullptr) && (u_base != nullptr);

    float g0_acc[C], u0_acc[C], g1_acc[C], u1_acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        g0_acc[j] = 0.0f;
        u0_acc[j] = 0.0f;
        g1_acc[j] = 0.0f;
        u1_acc[j] = 0.0f;
    }
    if (w_ok) {
        const uint64_t  rb_g   = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
        const uint64_t  rb_u   = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
        const uint8_t * g_r0   = g_base + (uint64_t) row0 * rb_g;
        const uint8_t * u_r0   = u_base + (uint64_t) (merged ? (row0 + a.n_ff) : row0) * rb_u;
        const uint8_t * g_r1   = v1 ? (g_r0 + rb_g) : g_r0;
        const uint8_t * u_r1   = v1 ? (u_r0 + rb_u) : u_r0;
        const int       nsub   = a.E >> 4;
        for (int sb = l16; sb < nsub; sb += 16) {
            const uint64_t  bo  = (uint64_t) (sb >> 2) * 36u;
            const int       sub = sb & 3;
            const int       sh8 = sub << 3;
            const uint8_t * bg0 = g_r0 + bo;
            const uint8_t * bu0 = u_r0 + bo;

            const float dg0 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bg0) >> sh8));
            uint32_t    gq00, gq01, uq00, uq01;
            q4w34_ld_u32x2_g(bg0 + 4 + sub * 8, gq00, gq01);
            const float du0 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bu0) >> sh8));
            q4w34_ld_u32x2_g(bu0 + 4 + sub * 8, uq00, uq01);

            const size_t x_off = (size_t) sb * 16u;
            {
                float gs0[C], us0[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    gs0[j] = 0.0f;
                    us0[j] = 0.0f;
                }
                if constexpr (C == 1) {
                    const float * xp = a.x + (size_t) ts[0] * (size_t) a.E + x_off;
                    float         x0, x1, x2, x3;
                    q4w34_ld4f(xp + 0, x0, x1, x2, x3);
                    gs0[0] = q4w34_nvfp4_quad_dot(gq00, false, x0, x1, x2, x3, gs0[0]);
                    us0[0] = q4w34_nvfp4_quad_dot(uq00, false, x0, x1, x2, x3, us0[0]);
                    q4w34_ld4f(xp + 4, x0, x1, x2, x3);
                    gs0[0] = q4w34_nvfp4_quad_dot(gq01, false, x0, x1, x2, x3, gs0[0]);
                    us0[0] = q4w34_nvfp4_quad_dot(uq01, false, x0, x1, x2, x3, us0[0]);
                    q4w34_ld4f(xp + 8, x0, x1, x2, x3);
                    gs0[0] = q4w34_nvfp4_quad_dot(gq00, true, x0, x1, x2, x3, gs0[0]);
                    us0[0] = q4w34_nvfp4_quad_dot(uq00, true, x0, x1, x2, x3, us0[0]);
                    q4w34_ld4f(xp + 12, x0, x1, x2, x3);
                    gs0[0] = q4w34_nvfp4_quad_dot(gq01, true, x0, x1, x2, x3, gs0[0]);
                    us0[0] = q4w34_nvfp4_quad_dot(uq01, true, x0, x1, x2, x3, us0[0]);
                } else {
                    auto do_quad0 = [&](uint32_t gq, uint32_t uq, bool hi, size_t qoff) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
                        uint32_t gh01, gh23, uh01, uh23;
                        q4w34_nvfp4_pack_h2_hip(gq, hi, gh01, gh23);
                        q4w34_nvfp4_pack_h2_hip(uq, hi, uh01, uh23);
                        Q4_UNROLL
                        for (int j = 0; j < C; ++j) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f(a.x + (size_t) ts[j] * (size_t) a.E + x_off + qoff, x0, x1, x2, x3);
                            gs0[j] = q4w34_h2_quad_dot(gh01, gh23, x0, x1, x2, x3, gs0[j]);
                            us0[j] = q4w34_h2_quad_dot(uh01, uh23, x0, x1, x2, x3, us0[j]);
                        }
#else
                        float a0, a1, a2, a3, b0, b1, b2, b3;
                        q4w34_nvfp4_unpack4(gq, hi, a0, a1, a2, a3);
                        q4w34_nvfp4_unpack4(uq, hi, b0, b1, b2, b3);
                        Q4_UNROLL
                        for (int j = 0; j < C; ++j) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f(a.x + (size_t) ts[j] * (size_t) a.E + x_off + qoff, x0, x1, x2, x3);
                            gs0[j] = q4w34_quad_fma(a0, a1, a2, a3, x0, x1, x2, x3, gs0[j]);
                            us0[j] = q4w34_quad_fma(b0, b1, b2, b3, x0, x1, x2, x3, us0[j]);
                        }
#endif
                    };
                    do_quad0(gq00, uq00, false, 0u);
                    do_quad0(gq01, uq01, false, 4u);
                    do_quad0(gq00, uq00, true, 8u);
                    do_quad0(gq01, uq01, true, 12u);
                }
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    g0_acc[j] = q4_fma(dg0, gs0[j], g0_acc[j]);
                    u0_acc[j] = q4_fma(du0, us0[j], u0_acc[j]);
                }
            }
            {
                const uint8_t * bg1 = g_r1 + bo;
                const uint8_t * bu1 = u_r1 + bo;
                const float     dg1 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bg1) >> sh8));
                uint32_t        gq10, gq11, uq10, uq11;
                q4w34_ld_u32x2_g(bg1 + 4 + sub * 8, gq10, gq11);
                const float     du1 = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(bu1) >> sh8));
                q4w34_ld_u32x2_g(bu1 + 4 + sub * 8, uq10, uq11);
                float gs1[C], us1[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    gs1[j] = 0.0f;
                    us1[j] = 0.0f;
                }
                if constexpr (C == 1) {
                    const float * xp = a.x + (size_t) ts[0] * (size_t) a.E + x_off;
                    float         x0, x1, x2, x3;
                    q4w34_ld4f(xp + 0, x0, x1, x2, x3);
                    gs1[0] = q4w34_nvfp4_quad_dot(gq10, false, x0, x1, x2, x3, gs1[0]);
                    us1[0] = q4w34_nvfp4_quad_dot(uq10, false, x0, x1, x2, x3, us1[0]);
                    q4w34_ld4f(xp + 4, x0, x1, x2, x3);
                    gs1[0] = q4w34_nvfp4_quad_dot(gq11, false, x0, x1, x2, x3, gs1[0]);
                    us1[0] = q4w34_nvfp4_quad_dot(uq11, false, x0, x1, x2, x3, us1[0]);
                    q4w34_ld4f(xp + 8, x0, x1, x2, x3);
                    gs1[0] = q4w34_nvfp4_quad_dot(gq10, true, x0, x1, x2, x3, gs1[0]);
                    us1[0] = q4w34_nvfp4_quad_dot(uq10, true, x0, x1, x2, x3, us1[0]);
                    q4w34_ld4f(xp + 12, x0, x1, x2, x3);
                    gs1[0] = q4w34_nvfp4_quad_dot(gq11, true, x0, x1, x2, x3, gs1[0]);
                    us1[0] = q4w34_nvfp4_quad_dot(uq11, true, x0, x1, x2, x3, us1[0]);
                } else {
                    auto do_quad1 = [&](uint32_t gq, uint32_t uq, bool hi, size_t qoff) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
                        uint32_t gh01, gh23, uh01, uh23;
                        q4w34_nvfp4_pack_h2_hip(gq, hi, gh01, gh23);
                        q4w34_nvfp4_pack_h2_hip(uq, hi, uh01, uh23);
                        Q4_UNROLL
                        for (int j = 0; j < C; ++j) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f(a.x + (size_t) ts[j] * (size_t) a.E + x_off + qoff, x0, x1, x2, x3);
                            gs1[j] = q4w34_h2_quad_dot(gh01, gh23, x0, x1, x2, x3, gs1[j]);
                            us1[j] = q4w34_h2_quad_dot(uh01, uh23, x0, x1, x2, x3, us1[j]);
                        }
#else
                        float a0, a1, a2, a3, b0, b1, b2, b3;
                        q4w34_nvfp4_unpack4(gq, hi, a0, a1, a2, a3);
                        q4w34_nvfp4_unpack4(uq, hi, b0, b1, b2, b3);
                        Q4_UNROLL
                        for (int j = 0; j < C; ++j) {
                            float x0, x1, x2, x3;
                            q4w34_ld4f(a.x + (size_t) ts[j] * (size_t) a.E + x_off + qoff, x0, x1, x2, x3);
                            gs1[j] = q4w34_quad_fma(a0, a1, a2, a3, x0, x1, x2, x3, gs1[j]);
                            us1[j] = q4w34_quad_fma(b0, b1, b2, b3, x0, x1, x2, x3, us1[j]);
                        }
#endif
                    };
                    do_quad1(gq10, uq10, false, 0u);
                    do_quad1(gq11, uq11, false, 4u);
                    do_quad1(gq10, uq10, true, 8u);
                    do_quad1(gq11, uq11, true, 12u);
                }
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    g1_acc[j] = q4_fma(dg1, gs1[j], g1_acc[j]);
                    u1_acc[j] = q4_fma(du1, us1[j], u1_acc[j]);
                }
            }
        }
    }
    const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
    const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const float g0_sum = q4_sum16(it, g0_acc[j]);
        const float u0_sum = q4_sum16(it, u0_acc[j]);
        const float g1_sum = q4_sum16(it, g1_acc[j]);
        const float u1_sum = q4_sum16(it, u1_acc[j]);
        const int   sl     = slots[j];
        if (v0 && l16 == 0 && sl >= 0 && sl < n_slots) {
            const float gv0 = g0_sum * sg;
            const float uv0 = u0_sum * su;
            a.out[(size_t) sl * (size_t) a.n_ff + (size_t) row0] =
                w_ok ? ((a.gate_cap * q4w34_fast_tanhf(gv0 / a.gate_cap) * q4w34_fast_sigmoid(gv0)) *
                        (a.up_cap * q4w34_fast_tanhf(uv0 / a.up_cap)))
                     : 0.0f;
            if (v1) {
                const float gv1 = g1_sum * sg;
                const float uv1 = u1_sum * su;
                a.out[(size_t) sl * (size_t) a.n_ff + (size_t) row1] =
                    w_ok ? ((a.gate_cap * q4w34_fast_tanhf(gv1 / a.gate_cap) * q4w34_fast_sigmoid(gv1)) *
                            (a.up_cap * q4w34_fast_tanhf(uv1 / a.up_cap)))
                         : 0.0f;
            }
        }
    }
#endif
}

template <int C>
Q4_DEV void q4k_ik2_moe_up_grp_q8(const q4_item & it, const q4a_ik2 & a, const int32_t * slot_ptr, int ex) {
#if defined(Q4_GPU_EMU)
    (void) it;
    (void) a;
    (void) slot_ptr;
    (void) ex;
    return;
#else
    if constexpr (Q4_WARP < 32) {
        (void) it;
        (void) a;
        (void) slot_ptr;
        (void) ex;
        return;
    } else {
    const int n_slots = a.T * a.k_used;
    int       slots[C];
    int       ts[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        const int sl = slot_ptr[j];
        slots[j]     = sl;
        ts[j]        = (sl >= 0 && sl < n_slots) ? (sl / a.k_used) : 0;
    }
    const int  tid    = it.tid();
    const int  w32    = tid >> 5;
    const int  lane   = tid & 31;
    const int  row    = it.bx() * 8 + w32;
    const bool valid  = (row < a.n_ff);
    const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
    const bool ex_ok  = (ex >= 0 && ex < a.n_expert);
    const uint8_t * g_base = (valid && ex_ok) ? (merged ? q4d_expert(a.w_gu, ex) : q4d_expert(a.w_g, ex)) : nullptr;
    const uint8_t * u_base = (valid && ex_ok) ? (merged ? g_base : q4d_expert(a.w_u, ex)) : nullptr;
    const bool w_ok   = valid && ex_ok && (g_base != nullptr) && (u_base != nullptr);

    float g_acc[C], u_acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        g_acc[j] = 0.0f;
        u_acc[j] = 0.0f;
    }
    if (w_ok) {
        const uint64_t  rb_g   = merged ? a.w_gu.row_bytes : a.w_g.row_bytes;
        const uint64_t  rb_u   = merged ? a.w_gu.row_bytes : a.w_u.row_bytes;
        const uint8_t * g_row  = g_base + (uint64_t) row * rb_g;
        const uint8_t * u_row  = u_base + (uint64_t) (merged ? (row + a.n_ff) : row) * rb_u;
        const int       nb     = a.E >> 5;
        const int       b_in_w = lane >> 1;
        const int       half   = lane & 1;
        for (int bi = b_in_w; bi < nb; bi += 16) {
            const uint8_t * bg = g_row + (uint64_t) bi * 34u;
            const uint8_t * bu = u_row + (uint64_t) bi * 34u;
            uint16_t        dgh, duh;
            uint32_t        gqw[4], uqw[4];
            q4w34_ld_q8_half(bg, half, dgh, gqw[0], gqw[1], gqw[2], gqw[3]);
            q4w34_ld_q8_half(bu, half, duh, uqw[0], uqw[1], uqw[2], uqw[3]);
            const float dg = q4_f16_to_f32(dgh);
            const float du = q4_f16_to_f32(duh);

            float gs[C], us[C];
            Q4_UNROLL
            for (int j = 0; j < C; ++j) {
                gs[j] = 0.0f;
                us[j] = 0.0f;
            }
            const size_t x_off = (size_t) (bi * 32 + half * 16);
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t gq  = gqw[k];
                const float    gw0 = (float) (int) (int8_t) (gq & 0xffu);
                const float    gw1 = (float) (int) (int8_t) ((gq >> 8) & 0xffu);
                const float    gw2 = (float) (int) (int8_t) ((gq >> 16) & 0xffu);
                const float    gw3 = (float) (int) (int8_t) (gq >> 24);
                const uint32_t uq  = uqw[k];
                const float    uw0 = (float) (int) (int8_t) (uq & 0xffu);
                const float    uw1 = (float) (int) (int8_t) ((uq >> 8) & 0xffu);
                const float    uw2 = (float) (int) (int8_t) ((uq >> 16) & 0xffu);
                const float    uw3 = (float) (int) (int8_t) (uq >> 24);
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(a.x + (size_t) ts[j] * (size_t) a.E + x_off + (size_t) (4 * k), x0, x1, x2, x3);
                    gs[j] = q4_fma(gw0, x0, q4_fma(gw1, x1, q4_fma(gw2, x2, q4_fma(gw3, x3, gs[j]))));
                    us[j] = q4_fma(uw0, x0, q4_fma(uw1, x1, q4_fma(uw2, x2, q4_fma(uw3, x3, us[j]))));
                }
            }
            Q4_UNROLL
            for (int j = 0; j < C; ++j) {
                g_acc[j] = q4_fma(dg, gs[j], g_acc[j]);
                u_acc[j] = q4_fma(du, us[j], u_acc[j]);
            }
        }
    }
    const float sg = (w_ok && a.scale_g != nullptr) ? a.scale_g[ex] : 1.0f;
    const float su = (w_ok && a.scale_u != nullptr) ? a.scale_u[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        float g_sum = q4_sum16(it, g_acc[j]);
        g_sum       = g_sum + q4_shfl_xor(it, g_sum, 16);
        float u_sum = q4_sum16(it, u_acc[j]);
        u_sum       = u_sum + q4_shfl_xor(it, u_sum, 16);
        const int sl = slots[j];
        if (valid && lane == 0 && sl >= 0 && sl < n_slots) {
            const float gv = g_sum * sg;
            const float uv = u_sum * su;
            const float gt = a.gate_cap * q4w34_tanhf(gv / a.gate_cap) * q4x_sigmoid(gv);
            const float ut = a.up_cap * q4w34_tanhf(uv / a.up_cap);
            a.out[(size_t) sl * (size_t) a.n_ff + (size_t) row] = w_ok ? (gt * ut) : 0.0f;
        }
    }
    }
#endif
}

// Expert-grouped batched MoE up (gate + up + SiTU) for T >= 2: reads each unique expert weight ONCE per <=4-slot
// group, compile-time unrolled for C=1..4 (zero scratch spill). Grid: NVFP4 (ceil(n_ff/32), T*k_used), Q8_0
// (ceil(n_ff/8), T*k_used), NT = 256.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_up_grouped(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT == 256, "q4k_ik2_moe_up_grouped: NT == 256");
    const int32_t * const meta     = reinterpret_cast<const int32_t *>(a.aux_ptr);
    const int             n_slots  = a.T * a.k_used;
    const int             g_max    = (n_slots <= 64) ? 64 : n_slots;
    const int             u        = it.by();
    if (u >= meta[0] || u >= g_max) {
        return;
    }
    const int             ex       = meta[1 + u];
    const int             cnt      = meta[1 + g_max + u];
    const int32_t * const slot_ptr = meta + 1 + 2 * g_max + u * 4;
    if constexpr (TYPE == q4::T_NVFP4) {
        if (cnt == 1)      q4k_ik2_moe_up_grp_nvfp4<1>(it, a, slot_ptr, ex);
        else if (cnt == 2) q4k_ik2_moe_up_grp_nvfp4<2>(it, a, slot_ptr, ex);
        else if (cnt == 3) q4k_ik2_moe_up_grp_nvfp4<3>(it, a, slot_ptr, ex);
        else if (cnt == 4) q4k_ik2_moe_up_grp_nvfp4<4>(it, a, slot_ptr, ex);
    } else if constexpr (TYPE == q4::T_Q8_0) {
#if !defined(Q4_GPU_EMU)
        if constexpr (Q4_WARP >= 32) {
            if (cnt == 1)      q4k_ik2_moe_up_grp_q8<1>(it, a, slot_ptr, ex);
            else if (cnt == 2) q4k_ik2_moe_up_grp_q8<2>(it, a, slot_ptr, ex);
            else if (cnt == 3) q4k_ik2_moe_up_grp_q8<3>(it, a, slot_ptr, ex);
            else if (cnt == 4) q4k_ik2_moe_up_grp_q8<4>(it, a, slot_ptr, ex);
        }
#else
        (void) slot_ptr;
        (void) ex;
#endif
    }
}

template <int C>
Q4_DEV void q4k_ik2_moe_down_grp_nvfp4(const q4_item & it, const q4a_ik2 & a, const int32_t * slot_ptr, int ex) {
    const int n_slots = a.T * a.k_used;
    int       slots[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        slots[j] = slot_ptr[j];
    }
    const int  tid  = it.tid();
    const int  g8   = tid >> 3;
    const int  l8   = tid & 7;
    const int  row0 = (it.bx() * 32 + g8) * 2;
    const int  row1 = row0 + 1;
    const bool v0   = (row0 < a.E);
    const bool v1   = (row1 < a.E);
    const bool ex_ok = (ex >= 0 && ex < a.n_expert);
    const uint8_t * base = (v0 && ex_ok) ? q4d_expert(a.w_d, ex) : nullptr;
    const bool w_ok = v0 && ex_ok && (base != nullptr);

    float a0[C], a1[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
    }
    if (w_ok) {
        const uint64_t  rb   = a.w_d.row_bytes;
        const uint8_t * wr0  = base + (uint64_t) row0 * rb;
        const uint8_t * wr1  = v1 ? (wr0 + rb) : wr0;
        const int       nsub = a.n_ff >> 4;
        for (int sb = l8; sb < nsub; sb += 8) {
            const uint64_t  bo  = (uint64_t) (sb >> 2) * 36u;
            const int       sub = sb & 3;
            const int       sh8 = sub << 3;
            const uint8_t * b0  = wr0 + bo;
            const uint8_t * b1  = wr1 + bo;
            const float     d0  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b0) >> sh8));
            uint32_t        q00, q01, q10, q11;
            q4w34_ld_u32x2_g(b0 + 4 + sub * 8, q00, q01);
            const float     d1  = q4d_ue4m3_half((uint8_t) (q4w34_ld_u32_g(b1) >> sh8));
            q4w34_ld_u32x2_g(b1 + 4 + sub * 8, q10, q11);

            const size_t x_off = (size_t) sb * 16u;

            if constexpr (C == 1) {
                const int     sl0 = (slots[0] >= 0 && slots[0] < n_slots) ? slots[0] : 0;
                const float * xp  = a.x + (size_t) sl0 * (size_t) a.n_ff + x_off;
                float         x0, x1, x2, x3;
                float         s0_0 = 0.0f, s1_0 = 0.0f;
                q4w34_ld4f_fast(xp + 0, x0, x1, x2, x3);
                s0_0 = q4w34_nvfp4_quad_dot(q00, false, x0, x1, x2, x3, s0_0);
                s1_0 = q4w34_nvfp4_quad_dot(q10, false, x0, x1, x2, x3, s1_0);
                q4w34_ld4f_fast(xp + 4, x0, x1, x2, x3);
                s0_0 = q4w34_nvfp4_quad_dot(q01, false, x0, x1, x2, x3, s0_0);
                s1_0 = q4w34_nvfp4_quad_dot(q11, false, x0, x1, x2, x3, s1_0);
                q4w34_ld4f_fast(xp + 8, x0, x1, x2, x3);
                s0_0 = q4w34_nvfp4_quad_dot(q00, true, x0, x1, x2, x3, s0_0);
                s1_0 = q4w34_nvfp4_quad_dot(q10, true, x0, x1, x2, x3, s1_0);
                q4w34_ld4f_fast(xp + 12, x0, x1, x2, x3);
                s0_0 = q4w34_nvfp4_quad_dot(q01, true, x0, x1, x2, x3, s0_0);
                s1_0 = q4w34_nvfp4_quad_dot(q11, true, x0, x1, x2, x3, s1_0);
                a0[0] = q4_fma(d0, s0_0, a0[0]);
                a1[0] = q4_fma(d1, s1_0, a1[0]);
            } else {
                float s0[C], s1[C];
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    s0[j] = 0.0f;
                    s1[j] = 0.0f;
                }
                auto do_quad = [&](uint32_t q0, uint32_t q1, bool hi, size_t qoff) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
                    uint32_t h001, h023, h101, h123;
                    q4w34_nvfp4_pack_h2_hip(q0, hi, h001, h023);
                    q4w34_nvfp4_pack_h2_hip(q1, hi, h101, h123);
                    Q4_UNROLL
                    for (int j = 0; j < C; ++j) {
                        const int sl = (slots[j] >= 0 && slots[j] < n_slots) ? slots[j] : 0;
                        float     x0, x1, x2, x3;
                        q4w34_ld4f(a.x + (size_t) sl * (size_t) a.n_ff + x_off + qoff, x0, x1, x2, x3);
                        s0[j] = q4w34_h2_quad_dot(h001, h023, x0, x1, x2, x3, s0[j]);
                        s1[j] = q4w34_h2_quad_dot(h101, h123, x0, x1, x2, x3, s1[j]);
                    }
#else
                    float w00, w01, w02, w03, w10, w11, w12, w13;
                    q4w34_nvfp4_unpack4(q0, hi, w00, w01, w02, w03);
                    q4w34_nvfp4_unpack4(q1, hi, w10, w11, w12, w13);
                    Q4_UNROLL
                    for (int j = 0; j < C; ++j) {
                        const int sl = (slots[j] >= 0 && slots[j] < n_slots) ? slots[j] : 0;
                        float     x0, x1, x2, x3;
                        q4w34_ld4f_fast(a.x + (size_t) sl * (size_t) a.n_ff + x_off + qoff, x0, x1, x2, x3);
                        s0[j] = q4w34_quad_fma(w00, w01, w02, w03, x0, x1, x2, x3, s0[j]);
                        s1[j] = q4w34_quad_fma(w10, w11, w12, w13, x0, x1, x2, x3, s1[j]);
                    }
#endif
                };
                do_quad(q00, q10, false, 0u);
                do_quad(q01, q11, false, 4u);
                do_quad(q00, q10, true, 8u);
                do_quad(q01, q11, true, 12u);
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    a0[j] = q4_fma(d0, s0[j], a0[j]);
                    a1[j] = q4_fma(d1, s1[j], a1[j]);
                }
            }
        }
    }
    const float sd = (w_ok && a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        float v0s = a0[j];
        v0s       = v0s + q4_shfl_xor(it, v0s, 4);
        v0s       = v0s + q4_shfl_xor(it, v0s, 2);
        v0s       = v0s + q4_shfl_xor(it, v0s, 1);
        float v1s = a1[j];
        v1s       = v1s + q4_shfl_xor(it, v1s, 4);
        v1s       = v1s + q4_shfl_xor(it, v1s, 2);
        v1s       = v1s + q4_shfl_xor(it, v1s, 1);
        const int sl = slots[j];
        if (v0 && l8 == 0 && sl >= 0 && sl < n_slots) {
            const float sc                                    = w_ok ? (sd * a.wts[sl]) : 0.0f;
            a.out[(size_t) sl * (size_t) a.E + (size_t) row0] = w_ok ? (v0s * sc) : 0.0f;
            if (v1) {
                a.out[(size_t) sl * (size_t) a.E + (size_t) row1] = w_ok ? (v1s * sc) : 0.0f;
            }
        }
    }
}

template <int C>
Q4_DEV void q4k_ik2_moe_down_grp_q8(const q4_item & it, const q4a_ik2 & a, const int32_t * slot_ptr, int ex) {
#if defined(Q4_GPU_EMU)
    (void) it;
    (void) a;
    (void) slot_ptr;
    (void) ex;
    return;
#else
    if constexpr (Q4_WARP < 32) {
        (void) it;
        (void) a;
        (void) slot_ptr;
        (void) ex;
        return;
    } else {
    const int n_slots = a.T * a.k_used;
    int       slots[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        slots[j] = slot_ptr[j];
    }
    const int  tid   = it.tid();
    const int  w32   = tid >> 5;
    const int  lane  = tid & 31;
    const int  row   = it.bx() * 8 + w32;
    const bool valid = (row < a.E);
    const bool ex_ok = (ex >= 0 && ex < a.n_expert);
    const uint8_t * base = (valid && ex_ok) ? q4d_expert(a.w_d, ex) : nullptr;
    const bool w_ok  = valid && ex_ok && (base != nullptr);
    float      acc[C];
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        acc[j] = 0.0f;
    }
    if (w_ok) {
        const uint8_t * wrow   = base + (uint64_t) row * a.w_d.row_bytes;
        const int       nb     = a.n_ff >> 5;
        const int       b_in_w = lane >> 1;
        const int       half   = lane & 1;
        for (int bi = b_in_w; bi < nb; bi += 16) {
            const uint8_t * b = wrow + (uint64_t) bi * 34u;
            uint16_t        dh;
            uint32_t        qw[4];
            q4w34_ld_q8_half(b, half, dh, qw[0], qw[1], qw[2], qw[3]);
            const float d = q4_f16_to_f32(dh);

            float s[C];
            Q4_UNROLL
            for (int j = 0; j < C; ++j) {
                s[j] = 0.0f;
            }
            const size_t x_off = (size_t) (bi * 32 + half * 16);
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const uint32_t q  = qw[k];
                const float    w0 = (float) (int) (int8_t) (q & 0xffu);
                const float    w1 = (float) (int) (int8_t) ((q >> 8) & 0xffu);
                const float    w2 = (float) (int) (int8_t) ((q >> 16) & 0xffu);
                const float    w3 = (float) (int) (int8_t) (q >> 24);
                Q4_UNROLL
                for (int j = 0; j < C; ++j) {
                    const int sl = (slots[j] >= 0 && slots[j] < n_slots) ? slots[j] : 0;
                    float     x0, x1, x2, x3;
                    q4w34_ld4f(a.x + (size_t) sl * (size_t) a.n_ff + x_off + (size_t) (4 * k), x0, x1, x2, x3);
                    s[j] = q4_fma(w0, x0, q4_fma(w1, x1, q4_fma(w2, x2, q4_fma(w3, x3, s[j]))));
                }
            }
            Q4_UNROLL
            for (int j = 0; j < C; ++j) {
                acc[j] = q4_fma(d, s[j], acc[j]);
            }
        }
    }
    const float sd = (w_ok && a.scale_d != nullptr) ? a.scale_d[ex] : 1.0f;
    Q4_UNROLL
    for (int j = 0; j < C; ++j) {
        float v = q4_sum16(it, acc[j]);
        v       = v + q4_shfl_xor(it, v, 16);
        const int sl = slots[j];
        if (valid && lane == 0 && sl >= 0 && sl < n_slots) {
            a.out[(size_t) sl * (size_t) a.E + (size_t) row] = w_ok ? (v * (sd * a.wts[sl])) : 0.0f;
        }
    }
    }
#endif
}

// Expert-grouped batched MoE down for T >= 2: reads each unique expert weight ONCE per <=4-slot group,
// compile-time unrolled for C=1..4 (zero scratch spill). Grid: NVFP4 (ceil(E/64), T*k_used), Q8_0 (ceil(E/8), T*k_used).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ik2_moe_down_grouped(const q4_item & it, unsigned char * lds, const q4a_ik2 a) {
    (void) lds;
    static_assert(NT == 256, "q4k_ik2_moe_down_grouped: NT == 256");
    const int32_t * const meta     = reinterpret_cast<const int32_t *>(a.aux_ptr);
    const int             n_slots  = a.T * a.k_used;
    const int             g_max    = (n_slots <= 64) ? 64 : n_slots;
    const int             u        = it.by();
    if (u >= meta[0] || u >= g_max) {
        return;
    }
    const int             ex       = meta[1 + u];
    const int             cnt      = meta[1 + g_max + u];
    const int32_t * const slot_ptr = meta + 1 + 2 * g_max + u * 4;
    if constexpr (TYPE == q4::T_NVFP4) {
        if (cnt == 1)      q4k_ik2_moe_down_grp_nvfp4<1>(it, a, slot_ptr, ex);
        else if (cnt == 2) q4k_ik2_moe_down_grp_nvfp4<2>(it, a, slot_ptr, ex);
        else if (cnt == 3) q4k_ik2_moe_down_grp_nvfp4<3>(it, a, slot_ptr, ex);
        else if (cnt == 4) q4k_ik2_moe_down_grp_nvfp4<4>(it, a, slot_ptr, ex);
    } else if constexpr (TYPE == q4::T_Q8_0) {
#if !defined(Q4_GPU_EMU)
        if constexpr (Q4_WARP >= 32) {
            if (cnt == 1)      q4k_ik2_moe_down_grp_q8<1>(it, a, slot_ptr, ex);
            else if (cnt == 2) q4k_ik2_moe_down_grp_q8<2>(it, a, slot_ptr, ex);
            else if (cnt == 3) q4k_ik2_moe_down_grp_q8<3>(it, a, slot_ptr, ex);
            else if (cnt == 4) q4k_ik2_moe_down_grp_q8<4>(it, a, slot_ptr, ex);
        }
#else
        (void) slot_ptr;
        (void) ex;
#endif
    }
}

// Deterministic k=0..k_used-1 reduction of moe_down_grouped scratch + fused post-FFN shortconv + residual add +
// optional rollback recording. Grid: (ceil(E / NT), 1, 1), NT = 64.
template <int NT, bool TAPS4 = false>
Q4_DEV void q4k_ik2_moe_reduce_conv(const q4_item & it, unsigned char * lds, const q4a_ik2 & a) {
    (void) lds;
    const int c = it.bx() * NT + it.tid();
    const int C = a.E;
    if (c >= C) {
        return;
    }
    const bool has_conv = (a.w != nullptr && a.hist != nullptr && a.taps > 0);
    const int  taps     = has_conv ? ((a.taps > 8) ? 8 : a.taps) : 0;
    if (!has_conv) {
        for (int t = 0; t < a.T; ++t) {
            float cur = 0.0f;
            for (int k = 0; k < a.k_used; ++k) {
                cur += a.x[((size_t) t * (size_t) a.k_used + (size_t) k) * (size_t) C + (size_t) c];
            }
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            a.out[idx]       = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[idx] + cur) : cur;
        }
        return;
    }
    if constexpr (TAPS4) {
        float h0 = a.hist[(size_t) 0 * (size_t) C + (size_t) c];
        float h1 = a.hist[(size_t) 1 * (size_t) C + (size_t) c];
        float h2 = a.hist[(size_t) 2 * (size_t) C + (size_t) c];
        if (a.rec_out != nullptr) {
            a.rec_out[(size_t) 0 * (size_t) C + (size_t) c] = h0;
            a.rec_out[(size_t) 1 * (size_t) C + (size_t) c] = h1;
            a.rec_out[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        }
        float w0, w1, w2, w3;
        q4w34_ld4f(a.w + (size_t) c * 4u, w0, w1, w2, w3);
        for (int t = 0; t < a.T; ++t) {
            float cur = 0.0f;
            for (int k = 0; k < a.k_used; ++k) {
                cur += a.x[((size_t) t * (size_t) a.k_used + (size_t) k) * (size_t) C + (size_t) c];
            }
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            if (a.rec_out != nullptr) {
                a.rec_out[(size_t) (3 + t) * (size_t) C + (size_t) c] = cur;
            }
            const float acc = q4_fma(w3, cur, q4_fma(w0, h0, q4_fma(w1, h1, w2 * h2)));
            a.out[idx]      = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[idx] + acc) : acc;
            h0 = h1; h1 = h2; h2 = cur;
        }
        a.hist[(size_t) 0 * (size_t) C + (size_t) c] = h0;
        a.hist[(size_t) 1 * (size_t) C + (size_t) c] = h1;
        a.hist[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        return;
    } else {
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4 = 0.0f, h5 = 0.0f, h6 = 0.0f;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f, w5 = 0.0f, w6 = 0.0f, w7 = 0.0f;
        auto load_h = [&](int j, float & dst) {
            if (j < taps - 1) {
                dst = a.hist[(size_t) j * (size_t) C + (size_t) c];
                if (a.rec_out != nullptr) {
                    a.rec_out[(size_t) j * (size_t) C + (size_t) c] = dst;
                }
            }
        };
        load_h(0, h0); load_h(1, h1); load_h(2, h2); load_h(3, h3);
        load_h(4, h4); load_h(5, h5); load_h(6, h6);
        const float * const wrow = a.w + (size_t) c * (size_t) taps;
        if (0 < taps) w0 = wrow[0];
        if (1 < taps) w1 = wrow[1];
        if (2 < taps) w2 = wrow[2];
        if (3 < taps) w3 = wrow[3];
        if (4 < taps) w4 = wrow[4];
        if (5 < taps) w5 = wrow[5];
        if (6 < taps) w6 = wrow[6];
        if (7 < taps) w7 = wrow[7];
        const float w_cur = (taps == 1) ? w0 : (taps == 2) ? w1 : (taps == 3) ? w2 : (taps == 4) ? w3
                          : (taps == 5) ? w4 : (taps == 6) ? w5 : (taps == 7) ? w6 : w7;
        for (int t = 0; t < a.T; ++t) {
            float cur = 0.0f;
            for (int k = 0; k < a.k_used; ++k) {
                cur += a.x[((size_t) t * (size_t) a.k_used + (size_t) k) * (size_t) C + (size_t) c];
            }
            const size_t idx = (size_t) t * (size_t) C + (size_t) c;
            if (a.rec_out != nullptr) {
                a.rec_out[(size_t) (taps - 1 + t) * (size_t) C + (size_t) c] = cur;
            }
            float acc = w_cur * cur;
            if (0 < taps - 1) acc += w0 * h0;
            if (1 < taps - 1) acc += w1 * h1;
            if (2 < taps - 1) acc += w2 * h2;
            if (3 < taps - 1) acc += w3 * h3;
            if (4 < taps - 1) acc += w4 * h4;
            if (5 < taps - 1) acc += w5 * h5;
            if (6 < taps - 1) acc += w6 * h6;
            a.out[idx] = (a.add_mode != 0 && a.y_in != nullptr) ? (a.y_in[idx] + acc) : acc;
            if (taps == 2) {
                h0 = cur;
            } else if (taps == 3) {
                h0 = h1; h1 = cur;
            } else if (taps == 4) {
                h0 = h1; h1 = h2; h2 = cur;
            } else if (taps == 5) {
                h0 = h1; h1 = h2; h2 = h3; h3 = cur;
            } else if (taps == 6) {
                h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = cur;
            } else if (taps == 7) {
                h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = cur;
            } else if (taps == 8) {
                h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = cur;
            }
        }
        if (0 < taps - 1) a.hist[(size_t) 0 * (size_t) C + (size_t) c] = h0;
        if (1 < taps - 1) a.hist[(size_t) 1 * (size_t) C + (size_t) c] = h1;
        if (2 < taps - 1) a.hist[(size_t) 2 * (size_t) C + (size_t) c] = h2;
        if (3 < taps - 1) a.hist[(size_t) 3 * (size_t) C + (size_t) c] = h3;
        if (4 < taps - 1) a.hist[(size_t) 4 * (size_t) C + (size_t) c] = h4;
        if (5 < taps - 1) a.hist[(size_t) 5 * (size_t) C + (size_t) c] = h5;
        if (6 < taps - 1) a.hist[(size_t) 6 * (size_t) C + (size_t) c] = h6;
    }
}

#if !defined(Q4_GPU_SYCL)
void q4g_swa_ext(q4g_stream_t s, const maya_swa_desc & d);
void q4g_hc_stream_ext(q4g_stream_t s, const maya_hc_stream_desc & d);
void q4g_kv_step_ext(q4g_stream_t s, const maya_kv_step_desc & d);
void q4g_kv_ring_pack(q4g_stream_t s, const q4a_kv_ring_op & a);
void q4g_kv_ring_unpack(q4g_stream_t s, const q4a_kv_ring_op & a);
void q4g_kv_paged_attn(q4g_stream_t s, const q4a_kv_paged_attn & a);
void q4g_engram_dequant(q4g_stream_t s, const q4a_engram_dequant & a);
void q4g_nvfp4_iq_decode_rdna(q4g_stream_t s, const q4a_rdna_iq_decode & a);
void q4g_nvfp4_iq_gemv_rdna(q4g_stream_t s, const q4a_rdna_iq_gemv & a);
void q4g_dfly2_verify_score(q4g_stream_t s, const q4a_dfly2_verify & a);
void q4g_dspark_head_score(q4g_stream_t s, const q4a_dspark_head & a);
void q4g_ik2_ext(q4g_stream_t s, const q4a_ik2 & a, bool fast_mode = false);
void q4g_w34_check();
#endif
#endif  // !__METAL_VERSION__
