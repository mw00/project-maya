// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_moe_pf_epi.h - Portable CUDA / HIP / CPU-EMU epilogue and helper kernels for H39b grouped/bucketed
// T > 8 MoE prefill GEMMs across all plug-in model families (hy4, glm53, ds4, nc, ik2).

#pragma once

#include "q4_gpu.h"
#include "q4a_moe.h"
#include "../q4_exact.h"

#include <cstdint>

struct q4a_moe_pf_epi {
    const float *    x       = nullptr;
    const uint16_t * x_bf16  = nullptr;
    const float *    x2      = nullptr;
    const float *   wts     = nullptr;
    const float *   sh      = nullptr;
    const float *   scale_g = nullptr;
    const float *   scale_u = nullptr;
    const float *   scale_d = nullptr;
    const int32_t * sel     = nullptr;
    const uint8_t * const * experts = nullptr;
    float *         out     = nullptr;
    int32_t         T       = 0;
    int32_t         k0      = 0;
    int32_t         k_il    = 0;
    int32_t         n_in    = 0;
    int32_t         n_out   = 0;
    int32_t         ldx     = 0;
    int32_t         ldx2    = 0;
    int32_t         ldo     = 0;
    int32_t         lwt     = 0;
    int32_t         lsel    = 0;
    int32_t         ldsh    = 0;
    int32_t         n_expert = 0;
    float           limit   = 0.0f;
    float           cap2    = 0.0f;
};

Q4_DEV float q4k_moe_pf_tanhf(float x) {
    const float ax = x >= 0.0f ? x : -x;
    const float e2 = q4x_expf(-2.0f * ax);
    const float t  = (1.0f - e2) / (1.0f + e2);
    return x >= 0.0f ? t : -t;
}

// Gather per-token x[T, ldx] into per-slot out[T * k0, n_in]. Grid: (ceil(n_in / NT), T * k0).
template <int NT>
Q4_DEV void q4k_moe_pf_gather_x_body(const q4_item & it, const q4a_moe_pf_epi a) {
    const int c    = it.bx() * NT + it.tid();
    const int slot = it.by();
    if (c >= a.n_in || slot >= a.T * a.k0) return;
    const int t = slot / a.k0;
    a.out[(int64_t) slot * a.n_in + c] = a.x[(int64_t) t * a.ldx + c];
}

// Clamped SwiGLU epilogue (hy4, glm53, ds4): g = min(g, lim), u = clamp(u, -lim, +lim), out = silu(g) * u.
// Grid: (ceil(n_out / NT), rows).
template <int NT>
Q4_DEV void q4k_moe_pf_swiglu_clamp_body(const q4_item & it, const q4a_moe_pf_epi a) {
    const int c   = it.bx() * NT + it.tid();
    const int row = it.by();
    if (c >= a.n_out || row >= a.T) return;
    float g = a.x[(int64_t) row * a.ldx + c];
    float u = a.x2[(int64_t) row * a.ldx2 + c];
    if (a.limit > 0.0f) {
        if (g > a.limit) g = a.limit;
        if (u > a.limit) u = a.limit;
        if (u < -a.limit) u = -a.limit;
    }
    a.out[(int64_t) row * a.ldo + c] = q4x_silu(g) * u;
}

// In-place squared-ReLU with optional soft tanh clamp (nemochonk w1). Grid: (ceil(n_out / NT), rows).
template <int NT>
Q4_DEV void q4k_moe_pf_sqrelu_clamp_body(const q4_item & it, const q4a_moe_pf_epi a) {
    const int c   = it.bx() * NT + it.tid();
    const int row = it.by();
    if (c >= a.n_out || row >= a.T) return;
    const int64_t idx = (int64_t) row * a.ldo + c;
    const float   v   = a.out[idx];
    float         y   = 0.0f;
    if (v > 0.0f) {
        if (a.limit > 0.0f) {
            const float u = a.limit * q4k_moe_pf_tanhf(v / a.limit);
            y             = u * u;
        } else {
            y = v * v;
        }
    }
    a.out[idx] = y;
}

// Per-expert scaled SiTU epilogue (ik2 moe_up). Grid: (ceil(n_out / NT), rows).
template <int NT>
Q4_DEV void q4k_moe_pf_ik2_situ_body(const q4_item & it, const q4a_moe_pf_epi a) {
    const int c    = it.bx() * NT + it.tid();
    const int slot = it.by();
    if (c >= a.n_out || slot >= a.T) return;
    const int   ex = a.sel[slot];
    const float sg = (a.scale_g != nullptr && ex >= 0 && ex < a.n_expert) ? a.scale_g[ex] : 1.0f;
    const float su = (a.scale_u != nullptr && ex >= 0 && ex < a.n_expert) ? a.scale_u[ex] : 1.0f;
    const float gv = a.x[(int64_t) slot * a.ldx + c] * sg;
    const float uv = a.x2[(int64_t) slot * a.ldx2 + c] * su;
    const float gt = a.limit * q4k_moe_pf_tanhf(gv / a.limit) * q4x_sigmoid(gv);
    const float ut = a.cap2 * q4k_moe_pf_tanhf(uv / a.cap2);
    a.out[(int64_t) slot * a.ldo + c] = gt * ut;
}

// Weighted slot combine with optional per-expert scale_d and optional shared/residual tensor sh.
// Grid: (ceil(n_out / NT), T).
template <int NT>
Q4_DEV void q4k_moe_pf_combine_body(const q4_item & it, const q4a_moe_pf_epi a) {
    const int r = it.bx() * NT + it.tid();
    const int t = it.by();
    if (r >= a.n_out || t >= a.T) return;
    float acc = 0.0f;
    bool  any = false;
    for (int j = 0; j < a.k_il; ++j) {
        const int   ex   = (a.sel != nullptr) ? a.sel[(int64_t) t * a.lsel + j] : 0;
        if (a.sel != nullptr && (ex < 0 || ex >= a.n_expert)) continue;
        if (a.experts != nullptr && a.experts[ex] == nullptr) continue;
        const int   slot = t * a.k0 + j;
        float       v    = (a.x_bf16 != nullptr)
                               ? q4_as_f32((uint32_t) a.x_bf16[(int64_t) slot * a.ldx + r] << 16)
                               : a.x[(int64_t) slot * a.ldx + r];
        if (a.scale_d != nullptr && a.sel != nullptr) {
            v = v * a.scale_d[ex];
        }
        v   = v * a.wts[(int64_t) t * a.lwt + j];
        acc = any ? (acc + v) : v;
        any = true;
    }
    if (a.sh != nullptr) {
        acc = acc + a.sh[(int64_t) t * a.ldsh + r];
    }
    a.out[(int64_t) t * a.ldo + r] = acc;
}

#if !defined(Q4_GPU_SYCL)
void q4g_moe_pf_bucket(q4g_stream_t s, const int32_t * sel, int32_t lsel, int32_t T, int32_t k0, int32_t k_il,
                       int32_t n_expert, int32_t * counts, int32_t * tiles, int32_t * bucket, int32_t n_tiles);
void q4g_moe_pf_gather_x(q4g_stream_t s, const q4a_moe_pf_epi & a);
void q4g_moe_pf_swiglu_clamp(q4g_stream_t s, const q4a_moe_pf_epi & a);
void q4g_moe_pf_sqrelu_clamp(q4g_stream_t s, const q4a_moe_pf_epi & a);
void q4g_moe_pf_ik2_situ(q4g_stream_t s, const q4a_moe_pf_epi & a);
void q4g_moe_pf_combine(q4g_stream_t s, const q4a_moe_pf_epi & a);
#endif
