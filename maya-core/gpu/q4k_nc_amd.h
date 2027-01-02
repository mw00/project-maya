// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_nc_amd.h - Clean-room AMD RDNA 3 / 3.5 / 4 wave32 HIP device kernels for
// NemoChonk (Mistral 5 Nano):
//   1. Coherent host-visible atomic handshake kernel enabling HIP graph capture
//      across CPU-offloaded MoE segments with bounded timeout escape (F21)
//   2. Fused single-launch router top-K + Q8_1 P=1 activation quantization (F21)
//   3. Register-resident multi-token GDP recurrence (eliminates 5x/token global
//      state traffic during prefill)
//   4. Fast RDNA IQ2_S / IQ3_XXS / IQ3_S + MXFP4 MoE w1/w2 decode kernels
//
// All AMD-specific atomics and builtins are strictly guarded under
// Q4_GPU_HIP && !Q4_GPU_EMU && __HIP_DEVICE_COMPILE__.
#pragma once

#include "q4_gpu.h"
#include "q4a_nc.h"
#include "q4g_rdna_h41i.h"
#include "q4k_gemvf.h"
#include "q4k_w8.h"

#include <cstdint>

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

// -----------------------------------------------------------------------------
// 1. Coherent GPU-CPU MoE graph handshake kernel (F21)
// -----------------------------------------------------------------------------

struct q4a_nc_coherent_handshake {
    maya::rdna_h41i::CoherentHandshakeCtrl * ctrl        = nullptr;
    const float *                            d_x_in      = nullptr;
    const int32_t *                          d_sel_in    = nullptr;
    const float *                            d_wts_in    = nullptr;
    float *                                  d_x_shared  = nullptr;
    int32_t *                                d_sel_shared = nullptr;
    float *                                  d_wts_shared = nullptr;
    const float *                            d_cpu_out   = nullptr;
    float *                                  d_out_accum = nullptr;
    int32_t                                  T           = 0;
    int32_t                                  E           = 0;
    int32_t                                  top_k       = 0;
    uint32_t                                 max_spins   = 0;
};

template <int NT>
Q4_DEV void q4k_nc_coherent_handshake_body(const q4_item & it, const q4a_nc_coherent_handshake a) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_nc_coherent_handshake_body: NT is 256");
    if (a.ctrl == nullptr || a.T <= 0 || a.E <= 0) return;
    const int tid = it.tid();
    const int te  = a.T * a.E;
    const int tk  = a.T * a.top_k;

    // 1. Stage inputs into coherent host-visible shared buffers and drain every wave's
    //    system-memory writes before thread 0 publishes gpu_seq.
    if (a.d_x_in != nullptr && a.d_x_shared != nullptr) {
        for (int i = tid; i < te; i += NT) a.d_x_shared[i] = a.d_x_in[i];
    }
    if (a.d_sel_in != nullptr && a.d_sel_shared != nullptr) {
        for (int i = tid; i < tk; i += NT) a.d_sel_shared[i] = a.d_sel_in[i];
    }
    if (a.d_wts_in != nullptr && a.d_wts_shared != nullptr) {
        for (int i = tid; i < tk; i += NT) a.d_wts_shared[i] = a.d_wts_in[i];
    }
    __threadfence_system();
    q4_sync(it);

    // 2. Thread 0 publishes gpu_seq with SYSTEM-scope RELEASE store (avoids PCIe
    //    atomic-RMW dependency so discrete RDNA GPUs and unified APUs both work)
    //    and polls cpu_seq with SYSTEM-scope ACQUIRE up to a bounded spin limit.
    __shared__ uint32_t sm_ok;
    if (tid == 0) {
        a.ctrl->n_tokens  = (uint32_t) a.T;
        a.ctrl->n_dim     = (uint32_t) a.E;
        a.ctrl->top_k     = (uint32_t) a.top_k;
        a.ctrl->max_spins = a.max_spins;
        __threadfence_system();
        const uint32_t prev_seq =
            __hip_atomic_load(&a.ctrl->gpu_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint32_t target_seq = prev_seq + 1u;
        __hip_atomic_store(&a.ctrl->gpu_seq, target_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        bool completed = false;
        const uint32_t limit = (a.max_spins > 0u) ? a.max_spins : 2000000u;
        for (uint32_t spin = 0u; spin < limit; ++spin) {
            const uint32_t done_seq =
                __hip_atomic_load(&a.ctrl->cpu_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (done_seq >= target_seq) {
                completed = true;
                break;
            }
            const uint32_t st =
                __hip_atomic_load(&a.ctrl->status, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (st != 0u) {
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
        if (completed) {
            const uint32_t st =
                __hip_atomic_load(&a.ctrl->status, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            sm_ok = (st == 0u) ? 1u : 0u;
        } else {
            const uint32_t prev_hits =
                __hip_atomic_load(&a.ctrl->escape_hits, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&a.ctrl->escape_hits, prev_hits + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            __hip_atomic_store(&a.ctrl->status, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            sm_ok = 0u;
        }
    }
    q4_sync(it);

    // 3. On clean handshake completion, invalidate per-wave caches and fuse CPU
    //    partial accumulation into d_out_accum.
    if (sm_ok != 0u && a.d_cpu_out != nullptr && a.d_out_accum != nullptr) {
        __threadfence_system();
        for (int i = tid; i < te; i += NT) {
            a.d_out_accum[i] = a.d_out_accum[i] + a.d_cpu_out[i];
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// -----------------------------------------------------------------------------
// 2. Fused single-launch Nano router top-K + Q8_1 P=1 activation quantizer (F21)
// -----------------------------------------------------------------------------

struct q4a_nc_route_quant {
    const float * logits       = nullptr;  // [T, n_expert]
    const float * bias         = nullptr;  // [n_expert] optional
    const float * x_act        = nullptr;  // [T, n_in]
    int32_t *     sel_idx      = nullptr;  // [T, top_k]
    float *       sel_wt       = nullptr;  // [T, top_k]
    int32_t *     q_out        = nullptr;  // [T, (n_in/32)*8]
    float *       d_out        = nullptr;  // [T, n_in/32]
    float *       s_out        = nullptr;  // [T, n_in/32] optional
    int32_t       T            = 0;
    int32_t       n_expert     = 0;
    int32_t       top_k        = 0;
    int32_t       n_in         = 0;
    int32_t       bias_mode    = 0;  // 0 = score space, 1 = logit space
    float         routed_scale = 1.0f;
};

template <int NT>
Q4_DEV void q4k_nc_route_quant_rdna_body(const q4_item & it, const q4a_nc_route_quant a) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_nc_route_quant_rdna_body: NT is 256");
    const int32_t t = it.bx();
    if (t >= a.T) return;
    const int32_t tid = it.tid();

    // Part A: Exact NORMALIZED_SIGMOID top-K routing (matches q4k_nc_moe_route_body bit-for-bit).
    const int32_t NE = a.n_expert;
    const int32_t K  = (a.top_k < NE) ? a.top_k : NE;
    if (NE > 0 && K > 0 && K <= 256 && a.logits != nullptr && a.sel_idx != nullptr && a.sel_wt != nullptr) {
        const float * const lg = a.logits + (size_t) t * (size_t) NE;
        int32_t * const     oi = a.sel_idx + (size_t) t * (size_t) a.top_k;
        float * const       ow = a.sel_wt + (size_t) t * (size_t) a.top_k;

        __shared__ float   red_s[16];
        __shared__ float   red_p[16];
        __shared__ int32_t red_i[16];
        __shared__ int32_t picked[256];
        __shared__ float   picked_p[256];

        if (NE <= 2 * NT) {
            const int32_t e0 = tid;
            const int32_t e1 = tid + NT;
            bool          a0 = (e0 < NE);
            bool          a1 = (e1 < NE);
            float         p0 = 0.0f, s0 = -3.402823466e+38f;
            float         p1 = 0.0f, s1 = -3.402823466e+38f;
            if (a0) {
                p0 = q4x_sigmoid(lg[e0]);
                if (!(p0 == p0)) p0 = 0.0f;
                const float base = (a.bias_mode == 1) ? lg[e0] : p0;
                s0 = base + ((a.bias != nullptr) ? a.bias[e0] : 0.0f);
                if (!(s0 == s0)) s0 = -3.402823466e+38f;
            }
            if (a1) {
                p1 = q4x_sigmoid(lg[e1]);
                if (!(p1 == p1)) p1 = 0.0f;
                const float base = (a.bias_mode == 1) ? lg[e1] : p1;
                s1 = base + ((a.bias != nullptr) ? a.bias[e1] : 0.0f);
                if (!(s1 == s1)) s1 = -3.402823466e+38f;
            }
            const int32_t g16 = tid >> 4;
            const int32_t l16 = tid & 15;
            constexpr int NG  = NT / 16;

            for (int32_t k = 0; k < K; ++k) {
                float   bs = -3.402823466e+38f;
                float   bp = 0.0f;
                int32_t bi = -1;
                if (a0) { bs = s0; bp = p0; bi = e0; }
                if (a1 && (bi < 0 || s1 > bs || (s1 == bs && e1 < bi))) {
                    bs = s1; bp = p1; bi = e1;
                }
                Q4_UNROLL
                for (int off = 8; off > 0; off >>= 1) {
                    const float   os = q4_shfl_xor(it, bs, off);
                    const float   op = q4_shfl_xor(it, bp, off);
                    const int32_t oe = q4_shfl_xor(it, bi, off);
                    if (oe >= 0 && (bi < 0 || os > bs || (os == bs && oe < bi))) {
                        bs = os; bp = op; bi = oe;
                    }
                }
                if (l16 == 0) {
                    red_s[g16] = bs;
                    red_p[g16] = bp;
                    red_i[g16] = bi;
                }
                q4_sync(it);
                const int32_t idx = (l16 < NG) ? l16 : -1;
                float         gs  = (idx >= 0) ? red_s[idx] : -3.402823466e+38f;
                float         gp  = (idx >= 0) ? red_p[idx] : 0.0f;
                int32_t       gi  = (idx >= 0) ? red_i[idx] : -1;
                Q4_UNROLL
                for (int off = 8; off > 0; off >>= 1) {
                    const float   os = q4_shfl_xor(it, gs, off);
                    const float   op = q4_shfl_xor(it, gp, off);
                    const int32_t oe = q4_shfl_xor(it, gi, off);
                    if (oe >= 0 && (gi < 0 || os > gs || (os == gs && oe < gi))) {
                        gs = os; gp = op; gi = oe;
                    }
                }
                if (gi < 0 || gi >= NE) { gi = 0; gp = 0.0f; }
                if (tid == 0) {
                    picked[k]   = gi;
                    picked_p[k] = gp;
                }
                if (e0 == gi) a0 = false;
                if (e1 == gi) a1 = false;
                q4_sync(it);
            }
            if (tid == 0) {
                float wsum = 0.0f;
                for (int32_t k = 0; k < K; ++k) wsum += picked_p[k];
                const float inv = (wsum > 0.0f) ? (a.routed_scale / wsum) : 0.0f;
                for (int32_t k = 0; k < K; ++k) {
                    oi[k] = picked[k];
                    ow[k] = picked_p[k] * inv;
                }
                for (int32_t k = K; k < a.top_k; ++k) {
                    oi[k] = 0;
                    ow[k] = 0.0f;
                }
            }
        } else {
            for (int32_t k = 0; k < K; ++k) {
                float   bs = -3.402823466e+38f;
                float   bp = 0.0f;
                int32_t bi = -1;
                for (int32_t e = tid; e < NE; e += NT) {
                    bool used = false;
                    for (int32_t p = 0; p < k; ++p) {
                        if (picked[p] == e) used = true;
                    }
                    if (used) continue;
                    float prob = q4x_sigmoid(lg[e]);
                    if (!(prob == prob)) prob = 0.0f;
                    const float base = (a.bias_mode == 1) ? lg[e] : prob;
                    float sc = base + ((a.bias != nullptr) ? a.bias[e] : 0.0f);
                    if (!(sc == sc)) sc = -3.402823466e+38f;
                    if (bi < 0 || sc > bs || (sc == bs && e < bi)) {
                        bs = sc; bp = prob; bi = e;
                    }
                }
                const int32_t g16 = tid >> 4;
                const int32_t l16 = tid & 15;
                Q4_UNROLL
                for (int off = 8; off > 0; off >>= 1) {
                    const float   os = q4_shfl_xor(it, bs, off);
                    const float   op = q4_shfl_xor(it, bp, off);
                    const int32_t oe = q4_shfl_xor(it, bi, off);
                    if (oe >= 0 && (bi < 0 || os > bs || (os == bs && oe < bi))) {
                        bs = os; bp = op; bi = oe;
                    }
                }
                if (l16 == 0) {
                    red_s[g16] = bs; red_p[g16] = bp; red_i[g16] = bi;
                }
                q4_sync(it);
                if (tid == 0) {
                    float gs = red_s[0], gp = red_p[0];
                    int32_t gi = red_i[0];
                    for (int g = 1; g < 16; ++g) {
                        if (red_i[g] >= 0 && (gi < 0 || red_s[g] > gs || (red_s[g] == gs && red_i[g] < gi))) {
                            gs = red_s[g]; gp = red_p[g]; gi = red_i[g];
                        }
                    }
                    if (gi < 0 || gi >= NE) { gi = 0; gp = 0.0f; }
                    picked[k]   = gi;
                    picked_p[k] = gp;
                }
                q4_sync(it);
            }
            if (tid == 0) {
                float wsum = 0.0f;
                for (int32_t k = 0; k < K; ++k) wsum += picked_p[k];
                const float inv = (wsum > 0.0f) ? (a.routed_scale / wsum) : 0.0f;
                for (int32_t k = 0; k < K; ++k) {
                    oi[k] = picked[k];
                    ow[k] = picked_p[k] * inv;
                }
                for (int32_t k = K; k < a.top_k; ++k) {
                    oi[k] = 0;
                    ow[k] = 0.0f;
                }
            }
        }
    }

    // Part B: Fused P=1 Q8_1 quantization of x_act[t, 0..n_in-1] in the same launch.
    if (a.x_act != nullptr && a.q_out != nullptr && a.d_out != nullptr && a.n_in > 0 && (a.n_in & 31) == 0) {
        const int32_t nb = a.n_in >> 5;
        const float * const xrow = a.x_act + (size_t) t * (size_t) a.n_in;
        int32_t * const     qrow = a.q_out + (size_t) t * (size_t) nb * 8u;
        float * const       drow = a.d_out + (size_t) t * (size_t) nb;
        float * const       srow = (a.s_out != nullptr) ? (a.s_out + (size_t) t * (size_t) nb) : nullptr;

        const int u0 = tid >> 3;
        const int l8 = tid & 7;
        constexpr int USTEP = NT >> 3;
        for (int b0 = 0; b0 < nb; b0 += USTEP) {
            const int  u      = b0 + u0;
            const bool active = (u < nb);
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (active) {
                const float * const p = xrow + (size_t) (u * 32 + l8 * 4);
                x0 = p[0]; x1 = p[1]; x2 = p[2]; x3 = p[3];
            }
            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
            const float d   = amax / 127.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q0 = (int) q4_rintf(x0 * inv);
            int q1 = (int) q4_rintf(x1 * inv);
            int q2 = (int) q4_rintf(x2 * inv);
            int q3 = (int) q4_rintf(x3 * inv);
            q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
            q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
            q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
            q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
            const uint32_t wh = ((uint32_t) (q0 & 0xff)) |
                                (((uint32_t) (q1 & 0xff)) << 8) |
                                (((uint32_t) (q2 & 0xff)) << 16) |
                                (((uint32_t) (q3 & 0xff)) << 24);
            if (active) {
                qrow[8 * u + l8] = (int32_t) wh;
                if (l8 == 0) drow[u] = d;
            }
            if (srow != nullptr) {
                int sum_q = q0 + q1 + q2 + q3;
                sum_q += q4_shfl_xor(it, sum_q, 4);
                sum_q += q4_shfl_xor(it, sum_q, 2);
                sum_q += q4_shfl_xor(it, sum_q, 1);
                if (active && l8 == 0) srow[u] = (float) sum_q;
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// -----------------------------------------------------------------------------
// 3. Register-resident RDNA multi-token GDP recurrence (D=128, HH<=8, T>1)
// -----------------------------------------------------------------------------

// Keeps S_h[r][0..127] entirely in 8 FP32 registers per lane across ALL T tokens
// (1 read + 1 write of S_h total instead of 5*T global passes!), chunking 4 tokens
// at a time in LDS to cut workgroup barriers 32x while preserving exact FP32 FMA math.
template <int NT>
Q4_DEV void q4k_nc_gdp_step_rdna_body(const q4_item & it, const q4a_nc a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 128 || NT == 256, "q4k_nc_gdp_step_rdna_body: NT is 128 or 256");
    constexpr int NG = NT / 16;  // 8 or 16 rows per block
    constexpr int BT = 4;        // 4 tokens staged in LDS per barrier

    const int32_t h  = it.bx();
    const int32_t r0 = it.by() * NG;
    if (h >= a.H || a.D != 128 || a.HH <= 0 || a.HH > 8 || r0 >= a.VD) return;

    const int32_t VD     = a.VD;
    const int32_t HH     = a.HH;
    const int32_t qk_dim = a.H * 128;
    const int32_t v_dim  = a.H * VD;
    const int32_t grp    = it.tid() >> 4;  // 0..NG-1
    const int32_t lane   = it.tid() & 15;  // 0..15
    const int32_t r      = r0 + grp;
    const bool    live   = (r < VD);

    float * const S_h = a.state + (size_t) h * (size_t) VD * 128u;
    float * const sr  = live ? (S_h + (size_t) r * 128u) : S_h;

    const int32_t c0 = lane * 4;
    const int32_t c1 = 64 + lane * 4;
    float reg[8];
    if (live) {
        const q4f_w4 s0 = q4f_ld16(sr + c0);
        const q4f_w4 s1 = q4f_ld16(sr + c1);
        reg[0] = q4_as_f32(s0.v[0]); reg[1] = q4_as_f32(s0.v[1]);
        reg[2] = q4_as_f32(s0.v[2]); reg[3] = q4_as_f32(s0.v[3]);
        reg[4] = q4_as_f32(s1.v[0]); reg[5] = q4_as_f32(s1.v[1]);
        reg[6] = q4_as_f32(s1.v[2]); reg[7] = q4_as_f32(s1.v[3]);
    } else {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) reg[k] = 0.0f;
    }

    const float a_exp = q4x_expf(a.x6[h]);
    const float dt_b  = a.x7[h];

    __shared__ float sm_q[BT * 128];
    __shared__ float sm_k[BT * 8 * 128];
    __shared__ float sm_v[BT * 8 * NG];
    __shared__ float sm_dec[BT];
    __shared__ float sm_bet[BT * 8];

    const int tid = it.tid();
    for (int32_t t0 = 0; t0 < a.T; t0 += BT) {
        const int32_t bt = (a.T - t0 < BT) ? (a.T - t0) : BT;
        // Cooperative staging of Q, K, V, decay, beta across all NT threads (0 global reads in inner recurrence!)
        for (int32_t idx = tid; idx < bt * 128; idx += NT) {
            const int32_t bi = idx >> 7;
            const int32_t d  = idx & 127;
            sm_q[idx] = a.x[(size_t) (t0 + bi) * (size_t) qk_dim + (size_t) h * 128u + (size_t) d];
        }
        const int32_t nk_tot = bt * HH * 128;
        for (int32_t idx = tid; idx < nk_tot; idx += NT) {
            const int32_t d    = idx & 127;
            const int32_t pair = idx >> 7;
            const int32_t bi   = pair / HH;
            const int32_t hh   = pair - bi * HH;
            const size_t  th_h = ((size_t) (t0 + bi) * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
            sm_k[(bi * HH + hh) * 128 + d] = a.x2[th_h * 128u + (size_t) d];
        }
        const int32_t nv_tot = bt * HH * NG;
        for (int32_t idx = tid; idx < nv_tot; idx += NT) {
            const int32_t rg   = idx & (NG - 1);
            const int32_t pair = idx / NG;
            const int32_t bi   = pair / HH;
            const int32_t hh   = pair - bi * HH;
            const int32_t rr   = r0 + rg;
            float         vv   = 0.0f;
            if (rr < VD) {
                const size_t th_h = ((size_t) (t0 + bi) * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
                vv = a.x3[th_h * (size_t) VD + (size_t) rr];
            }
            sm_v[(bi * HH + hh) * NG + rg] = vv;
        }
        if (tid < bt) {
            const float raw_d = a.x4[(size_t) (t0 + tid) * (size_t) a.H + (size_t) h];
            const float sp    = q4x_softplus(raw_d + dt_b);
            const float g_dec = -a_exp * sp;
            sm_dec[tid]       = q4x_expf((g_dec > -80.0f) ? g_dec : -80.0f);
        }
        if (tid < bt * HH) {
            const int32_t bi   = tid / HH;
            const int32_t hh   = tid - bi * HH;
            const size_t  th_h = ((size_t) (t0 + bi) * (size_t) a.H + (size_t) h) * (size_t) HH + (size_t) hh;
            sm_bet[bi * 8 + hh] = q4x_sigmoid(a.x5[th_h]);
        }
        q4_sync(it);

        for (int32_t bi = 0; bi < bt; ++bi) {
            const int32_t t     = t0 + bi;
            const float   decay = sm_dec[bi];
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) reg[k] *= decay;

            for (int32_t hh = 0; hh < HH; ++hh) {
                const float * const kl = sm_k + (size_t) (bi * HH + hh) * 128u;
                const q4f_w4        k0 = q4f_ld16(kl + c0);
                const q4f_w4        k1 = q4f_ld16(kl + c1);
                float dot_p = q4_fma(reg[0], q4_as_f32(k0.v[0]), 0.0f);
                dot_p = q4_fma(reg[1], q4_as_f32(k0.v[1]), dot_p);
                dot_p = q4_fma(reg[2], q4_as_f32(k0.v[2]), dot_p);
                dot_p = q4_fma(reg[3], q4_as_f32(k0.v[3]), dot_p);
                dot_p = q4_fma(reg[4], q4_as_f32(k1.v[0]), dot_p);
                dot_p = q4_fma(reg[5], q4_as_f32(k1.v[1]), dot_p);
                dot_p = q4_fma(reg[6], q4_as_f32(k1.v[2]), dot_p);
                dot_p = q4_fma(reg[7], q4_as_f32(k1.v[3]), dot_p);
                const float dot = q4_sum16(it, dot_p);
                if (live) {
                    const float vr   = sm_v[(bi * HH + hh) * NG + grp];
                    const float diff = sm_bet[bi * 8 + hh] * (vr - dot);
                    reg[0] = q4_fma(diff, q4_as_f32(k0.v[0]), reg[0]);
                    reg[1] = q4_fma(diff, q4_as_f32(k0.v[1]), reg[1]);
                    reg[2] = q4_fma(diff, q4_as_f32(k0.v[2]), reg[2]);
                    reg[3] = q4_fma(diff, q4_as_f32(k0.v[3]), reg[3]);
                    reg[4] = q4_fma(diff, q4_as_f32(k1.v[0]), reg[4]);
                    reg[5] = q4_fma(diff, q4_as_f32(k1.v[1]), reg[5]);
                    reg[6] = q4_fma(diff, q4_as_f32(k1.v[2]), reg[6]);
                    reg[7] = q4_fma(diff, q4_as_f32(k1.v[3]), reg[7]);
                }
            }

            const float * const ql = sm_q + (size_t) bi * 128u;
            const q4f_w4        q0 = q4f_ld16(ql + c0);
            const q4f_w4        q1 = q4f_ld16(ql + c1);
            float qdot_p = q4_fma(reg[0], q4_as_f32(q0.v[0]), 0.0f);
            qdot_p = q4_fma(reg[1], q4_as_f32(q0.v[1]), qdot_p);
            qdot_p = q4_fma(reg[2], q4_as_f32(q0.v[2]), qdot_p);
            qdot_p = q4_fma(reg[3], q4_as_f32(q0.v[3]), qdot_p);
            qdot_p = q4_fma(reg[4], q4_as_f32(q1.v[0]), qdot_p);
            qdot_p = q4_fma(reg[5], q4_as_f32(q1.v[1]), qdot_p);
            qdot_p = q4_fma(reg[6], q4_as_f32(q1.v[2]), qdot_p);
            qdot_p = q4_fma(reg[7], q4_as_f32(q1.v[3]), qdot_p);
            const float qdot = q4_sum16(it, qdot_p);
            if (live && lane == 0) {
                a.out[(size_t) t * (size_t) v_dim + (size_t) h * (size_t) VD + (size_t) r] = qdot;
            }
        }
        if (t0 + BT < a.T) q4_sync(it);
    }

    if (live) {
        const q4f_w4 o0 = {{q4_as_u32(reg[0]), q4_as_u32(reg[1]), q4_as_u32(reg[2]), q4_as_u32(reg[3])}};
        const q4f_w4 o1 = {{q4_as_u32(reg[4]), q4_as_u32(reg[5]), q4_as_u32(reg[6]), q4_as_u32(reg[7])}};
        q4f_st16(sr + c0, o0);
        q4f_st16(sr + c1, o1);
    }
#else
    (void) it;
    (void) a;
#endif
}

// -----------------------------------------------------------------------------
// 4. RDNA fast IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S decode helper + wave32 w2 accum
// -----------------------------------------------------------------------------

template <uint32_t TYPE>
Q4_DEV void q4k_nc_rdna_decode(const uint8_t * b, int i0, int (&c)[8], float (&sc)[q4fq<TYPE>::NS], float & off) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    auto ld16 = [](const uint8_t * p) -> uint16_t {
        uint16_t v = 0u;
        __builtin_memcpy(&v, p, 2);
        return v;
    };
    auto ld32 = [](const uint8_t * p) -> uint32_t {
        uint32_t v = 0u;
        __builtin_memcpy(&v, p, 4);
        return v;
    };
    auto ld64 = [](const uint8_t * p) -> uint64_t {
        uint64_t v = 0u;
        __builtin_memcpy(&v, p, 8);
        return v;
    };
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        const float    d   = q4_f16_to_f32(ld16(b));
        const int      ib  = i0 >> 5;
        const uint64_t g64 = ld64(b + 2 + 8 * ib);
        const uint32_t idx = (uint32_t) g64;
        const uint32_t aux = (uint32_t) (g64 >> 32);
        sc[0]              = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = mq::grids.twoRows256[(idx >> (8 * l)) & 0xffu];
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
            c[2 * l]             = (int) q4f_signed4((uint32_t) grid, signs);
            c[2 * l + 1]         = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const float    d   = q4_f16_to_f32(ld16(b));
        const int      ib  = i0 >> 5;
        const uint32_t s   = b[66 + ib];
        sc[0]              = d * (0.5f + (float) (s & 15u)) * 0.25f;
        sc[1]              = d * (0.5f + (float) (s >> 4)) * 0.25f;
        const uint64_t q64 = ld64(b + 2 + 8 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t q     = (uint32_t) ((q64 >> (16 * l)) & 0xffffu);
            const uint64_t grid  = mq::grids.twoRows512[q & 511u];
            const uint32_t s7    = q >> 9;
            const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
            c[2 * l]             = (int) q4f_signed4((uint32_t) grid, signs);
            c[2 * l + 1]         = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const float    d   = q4_f16_to_f32(ld16(b));
        const int      ib  = i0 >> 5;
        const uint32_t s   = b[74 + ib];
        const uint32_t qh  = b[66 + ib];
        sc[0]              = d * (0.5f + (float) (s & 15u)) * 0.25f;
        sc[1]              = d * (0.5f + (float) (s >> 4)) * 0.25f;
        const uint32_t idx = ld32(b + 2 + 4 * ib);
        const uint32_t sg  = ld32(b + 34 + 4 * ib);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = mq::grids.twoRows1024[((idx >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u)];
            const uint32_t sgn  = (sg >> (8 * l)) & 0xffu;
            c[2 * l]            = (int) q4f_signed4((uint32_t) grid, sgn);
            c[2 * l + 1]        = (int) q4f_signed4((uint32_t) (grid >> 32), sgn >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const float    d   = q4_f16_to_f32(ld16(b));
        const int      ib  = i0 >> 5;
        const uint32_t aux = ld32(b + 66 + 4 * ib);
        sc[0]              = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint64_t q64 = ld64(b + 2 + 8 * ib);
        const uint32_t q0  = (uint32_t) q64;
        const uint32_t q1  = (uint32_t) (q64 >> 32);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t s7    = (aux >> (7 * l)) & 127u;
            const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
            const uint32_t q     = l < 2 ? q0 : q1;
            const int      sh    = 16 * (l & 1);
            c[2 * l]             = (int) q4f_signed4(mq::grids.threeRows256[(q >> sh) & 0xffu], signs);
            c[2 * l + 1]         = (int) q4f_signed4(mq::grids.threeRows256[(q >> (sh + 8)) & 0xffu], signs >> 4);
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const float    d   = q4_f16_to_f32(ld16(b));
        const int      p   = i0 >> 6;
        const int      t   = (i0 >> 5) & 1;
        const uint32_t s4  = (b[106 + p] >> (4 * t)) & 15u;
        sc[0]              = d * (float) (int) (1u + 2u * s4);
        const uint32_t hb  = b[66 + 2 * p + t];
        const uint64_t q64 = ld64(b + 2 + 16 * p + 8 * t);
        const uint32_t q0  = (uint32_t) q64;
        const uint32_t q1  = (uint32_t) (q64 >> 32);
        const uint32_t sg  = ld32(b + 74 + 8 * p + 4 * t);
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t q   = l < 2 ? q0 : q1;
            const int      sh  = 16 * (l & 1);
            const uint32_t sgn = (sg >> (8 * l)) & 0xffu;
            const uint32_t i0g = ((q >> sh) & 0xffu) | ((hb << (8 - 2 * l)) & 256u);
            const uint32_t i1g = ((q >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * l)) & 256u);
            c[2 * l]           = (int) q4f_signed4(mq::grids.threeRows512[i0g], sgn);
            c[2 * l + 1]       = (int) q4f_signed4(mq::grids.threeRows512[i1g], sgn >> 4);
        }
        return;
    }
#endif
    q4fq<TYPE>::run(b, i0, c, sc, off);
}

// RDNA wave32 Nano w2_accum: 8 rows/block (1 wave32 per row, zero inter-wave LDS reduction!),
// single-pass P=1 Q8_1 quant + fast RDNA IQ decode + zero-block skip.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_nc_moe_w2_accum_rdna_body(const q4_item & it, unsigned char * lds, const q4a_nc a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 256, "q4k_nc_moe_w2_accum_rdna_body: NT is 256");
    if constexpr (q4fq<TYPE>::ok) {
        using D = q4d<TYPE>;
        using Q = q4fq<TYPE>;
        const int r0 = it.bx() * 8;
        const int t  = it.by();
        if (r0 >= a.w_d.n_out || t >= a.T || a.top_k <= 0) return;

        const int      n_in  = a.w_d.n_in;
        const int      n_out = a.w_d.n_out;
        const int      nb    = n_in >> 5;
        const uint64_t rb    = a.w_d.row_bytes;

        constexpr bool need_s = Q::OFF;
        int * const   q_lds = q4_lds_take<int>(lds, (size_t) nb * 8u);
        float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
        float * const s_lds = need_s ? q4_lds_take<float>(lds, (size_t) nb) : nullptr;

        const int  wv   = it.tid() >> 5;  // 0..7 rows
        const int  lane = it.tid() & 31;  // 32 lanes/row
        const int  r    = r0 + wv;
        const bool live = (r < n_out);

        float total_lane = 0.0f;
        for (int k = 0; k < a.top_k; ++k) {
            const size_t          slot = (size_t) t * (size_t) a.top_k + (size_t) k;
            const int             e    = a.sel_idx[slot];
            const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
            if (base == nullptr) continue;

            const float * const xk = a.x + slot * (size_t) n_in;
            q4k_nc_quant_lds_q8p1<NT>(it, xk, n_in, q_lds, d_lds, s_lds, need_s, true);

            if (live) {
                const uint8_t * const row_ptr = base + (uint64_t) r * rb;
                float acc = 0.0f;
                for (int u = lane; u < nb; u += 32) {
                    const float du = d_lds[u];
                    if (du == 0.0f) continue;
                    const int * const qu = q_lds + 8 * u;
                    const int         e0 = u << 5;
                    int               c[8];
                    float             sc[Q::NS];
                    float             off = 0.0f;
                    q4k_nc_rdna_decode<TYPE>(row_ptr + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    acc = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), acc);
                }
                total_lane = q4_fma(a.scores[slot], acc, total_lane);
            }
            if (k + 1 < a.top_k) q4_sync(it);
        }
        float sum = q4_sum16(it, total_lane);
        sum       = sum + q4_shfl_xor(it, sum, 16);
        if (live && lane == 0) {
            a.out[(size_t) t * (size_t) n_out + (size_t) r] = sum * a.w_d.scale;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

#endif  // defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
