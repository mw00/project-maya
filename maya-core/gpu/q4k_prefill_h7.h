// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_prefill_h7.h - Shared Tensor-Core / FP16 / FP8 / MXFP4 prefill pipeline helpers (H7):
//   1. Volta sm_70 FP16 MLA prompt attention kernel + flash_on alignment predicate
//   2. RDNA3/4 +64-half stride padding on power-of-2 K/output strides (avoids L1/L2 bank conflicts)
//   3. Portable odd-tile MXFP4 prefill GEMM kernel (T = 1, 7, 31, 32, 33, 511, 2048, 4096)
//   4. 96 KB opt-in dynamic shared memory probe kernel helper
//
// Written strictly against q4_gpu.h (CUDA sm_70/80/86/120, HIP, SYCL, Metal, Q4_GPU_EMU).
#pragma once

#include "q4_gpu.h"
#include "q4k_decode.h"

#include <cstdint>

constexpr int q4k_h7_nt = 256;

// RDNA3/4 (+64-half stride padding on power-of-2 strides >= 256 to eliminate cache set conflicts).
Q4_HD uint32_t q4k_h7_rdna_pad_stride_f16(uint32_t stride_halves) {
    if (stride_halves >= 256u && (stride_halves & (stride_halves - 1u)) == 0u) {
        return stride_halves + 64u;
    }
    return stride_halves;
}

// Volta sm_70 FP16 MLA prompt pipeline flash_on alignment predicate.
Q4_HD bool q4k_h7_volta_flash_aligned(uint32_t T, uint32_t q_dim, uint32_t v_dim) {
    return T >= 16u && q_dim >= 16u && v_dim >= 16u && (q_dim & 15u) == 0u && (v_dim & 15u) == 0u;
}

// ------------------------------------------------------------------------------------------------
// 1. Causal FP16-Input MLA Prompt Attention Kernel (Volta sm_70 + Ampere/Blackwell/HIP/SYCL/EMU)
// ------------------------------------------------------------------------------------------------

struct q4a_h7_mla_prompt {
    const uint16_t * q_f16     = nullptr;  // [T, n_heads, q_dim] FP16
    const uint16_t * k_f16     = nullptr;  // [T, q_dim] FP16 shared latent key (or [T, n_heads, q_dim] if mqa=0)
    const uint16_t * v_f16     = nullptr;  // [T, v_dim] FP16 shared latent value
    float *          out_f32   = nullptr;  // [T, n_heads, v_dim] FP32
    float            scale     = 1.0f;
    uint32_t         T         = 0;
    uint32_t         n_heads   = 0;
    uint32_t         q_dim     = 0;
    uint32_t         v_dim     = 0;
    uint32_t         k_stride  = 0;        // padded half stride (>= q_dim)
    uint32_t         v_stride  = 0;        // padded half stride (>= v_dim)
};

// One work-group (256 threads) per (token t, head h), online-softmax over causal keys [0..t].
template <int NT>
Q4_DEV void q4k_h7_mla_prompt_f16(const q4_item & it, unsigned char * lds, const q4a_h7_mla_prompt a) {
    static_assert(NT == 256, "q4k_h7_mla_prompt_f16: NT must be 256");
    float * red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * q_s = q4_lds_take<float>(lds, (size_t) a.q_dim);
    float * o_s = q4_lds_take<float>(lds, (size_t) a.v_dim);

    const uint32_t t   = (uint32_t) it.bx();
    const uint32_t h   = (uint32_t) it.by();
    const uint32_t tid = (uint32_t) it.tid();
    if (t >= a.T || h >= a.n_heads) return;

    const uint16_t * q_row = a.q_f16 + ((size_t) t * (size_t) a.n_heads + (size_t) h) * (size_t) a.q_dim;
    for (uint32_t d = tid; d < a.q_dim; d += (uint32_t) NT) q_s[d] = q4_f16_to_f32(q_row[d]);
    for (uint32_t d = tid; d < a.v_dim; d += (uint32_t) NT) o_s[d] = 0.0f;
    q4_sync(it);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (uint32_t kt = 0; kt <= t; ++kt) {
        const uint16_t * k_row = a.k_f16 + (size_t) kt * (size_t) a.k_stride;
        float dot_part = 0.0f;
        for (uint32_t d = tid; d < a.q_dim; d += (uint32_t) NT) {
            dot_part = dot_part + q_s[d] * q4_f16_to_f32(k_row[d]);
        }
        const float score = q4_block_sum16<NT>(it, dot_part, red) * a.scale;
        q4_sync(it);

        const float m_new = score > m_max ? score : m_max;
        const float alpha = (kt == 0u) ? 0.0f : q4_expf(m_max - m_new);
        const float p     = q4_expf(score - m_new);
        const uint16_t * v_row = a.v_f16 + (size_t) kt * (size_t) a.v_stride;
        for (uint32_t d = tid; d < a.v_dim; d += (uint32_t) NT) {
            o_s[d] = o_s[d] * alpha + p * q4_f16_to_f32(v_row[d]);
        }
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        q4_sync(it);
    }

    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    float * out_row = a.out_f32 + ((size_t) t * (size_t) a.n_heads + (size_t) h) * (size_t) a.v_dim;
    for (uint32_t d = tid; d < a.v_dim; d += (uint32_t) NT) {
        out_row[d] = o_s[d] * inv_l;
    }
}

// ------------------------------------------------------------------------------------------------
// 2. Odd-Tile Safe Portable MXFP4 Prefill GEMM Kernel (handles any T >= 1 without bounds overruns)
// ------------------------------------------------------------------------------------------------

struct q4a_h7_mxfp4_pf {
    const uint8_t * w     = nullptr;  // [n_out, (n_in/32)*17] MXFP4
    const float *   x     = nullptr;  // [T, n_in] FP32
    float *         y     = nullptr;  // [T, n_out] FP32
    uint32_t        T     = 0;
    uint32_t        n_out = 0;
    uint32_t        n_in  = 0;        // multiple of 32
};

template <int NT>
Q4_DEV void q4k_h7_mxfp4_prefill(const q4_item & it, unsigned char * /*lds*/, const q4a_h7_mxfp4_pf a) {
    static_assert(NT == 256, "q4k_h7_mxfp4_prefill: NT must be 256");
    const uint32_t lane16 = (uint32_t) q4_lane16(it);
    const uint32_t grp16  = (uint32_t) q4_group16(it);
    const uint32_t row    = (uint32_t) it.bx() * 16u + grp16;
    const uint32_t t0     = (uint32_t) it.by() * 4u;
    const uint32_t nb     = a.n_in / 32u;
    const size_t   rb     = (size_t) nb * 17u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (row < a.n_out && t0 < a.T) {
        const uint8_t * const wrow = a.w + (size_t) row * rb;
        const uint32_t nt_here = (a.T - t0) < 4u ? (a.T - t0) : 4u;
        for (uint32_t bi = lane16; bi < nb; bi += 16u) {
            float vw[32];
            q4d<q4::T_MXFP4>::template run<32>(wrow + (size_t) bi * 17u, 0, vw);
            Q4_UNROLL
            for (uint32_t dt = 0; dt < 4u; ++dt) {
                if (dt < nt_here) {
                    const float * xb = a.x + (size_t) (t0 + dt) * (size_t) a.n_in + (size_t) bi * 32u;
                    float s = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 32; ++k) s = s + vw[k] * xb[k];
                    acc[dt] = acc[dt] + s;
                }
            }
        }
    }

    Q4_UNROLL
    for (uint32_t dt = 0; dt < 4u; ++dt) {
        const float tot = q4_sum16(it, acc[dt]);
        if (row < a.n_out && lane16 == 0u && (t0 + dt) < a.T) {
            a.y[(size_t) (t0 + dt) * (size_t) a.n_out + (size_t) row] = tot;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// 3. 96 KB Opt-In Dynamic SMEM Carveout Verification Kernel
// ------------------------------------------------------------------------------------------------

struct q4a_h7_smem_probe {
    float *  out        = nullptr;
    uint32_t smem_bytes = 0;
};

template <int NT>
Q4_DEV void q4k_h7_smem_carveout_probe(const q4_item & it, unsigned char * lds, const q4a_h7_smem_probe a) {
    static_assert(NT == 256, "q4k_h7_smem_carveout_probe: NT must be 256");
    const uint32_t n_floats = a.smem_bytes / 4u;
    float * buf = reinterpret_cast<float *>(lds);
    for (uint32_t i = (uint32_t) it.tid(); i < n_floats; i += (uint32_t) NT) {
        buf[i] = 1.0f;
    }
    q4_sync(it);
    if (it.tid() == 0 && a.out != nullptr && n_floats > 0u) {
        a.out[0] = buf[0] + buf[n_floats - 1u];
    }
}
