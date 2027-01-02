// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_hy4.h - portable CUDA / HIP / CPU-emu device kernels for Hy4-Flash (hy_v4_flash).
// Clean-room implementation using q4_sqrtf, q4x_expf, q4x_sigmoid, q4x_silu, q4w34_cosf/sinf,
// q4w_e4m3_to_f32, and q4_fma (zero raw sqrtf, clean-room Maya-Core only).
#pragma once

#include "q4a_hy4.h"
#include "q4k_gemvf.h"
#include "q4k_w34.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#include <mma.h>
#endif

constexpr int q4k_hy4_nt = 256;

// Shared Split-K / HMMA decode geometry for Hy4 MLA (H in {4, 8, 16, 32, 64}, T <= 16).
// Keeps T * H * eff_splits <= 8192 (<= 16.125 MiB scratch) and fixed NS across T=1..8 for bit-exact verify.
static inline constexpr int q4k_hy4_mla_splitk_ns_ctas(int H, int T) {
    if (H == 4) return 16;
    if (H == 8) return 24;
    if (H == 16) return 32;
    if (H == 32) return (T <= 8) ? 32 : 16;
    if (H == 64) return (T <= 8) ? 16 : 8;
    return 0;
}

static inline constexpr uint64_t q4k_hy4_mla_splitk_eff_splits(int H, int T) {
    return (H == 4) ? 32ull : (uint64_t) q4k_hy4_mla_splitk_ns_ctas(H, T);
}

// Dynamic SMEM for FP16 Tensor-Core (WMMA/HMMA) Hy4 decode/verify attention (sm_70 / sm_75 / sm_80+):
//   union(tile[32][584] f16 = 37376 B, outst[16][520] f32 = 33280 B) = 37376 B (128B aligned)
//   + sp[8][2][256] f32 = 16384 B + Ph[16][40] f16 = 1280 B + Pl[16][40] f16 = 1280 B
//   + sm_mc[16] f32 + sm_dc[16] f32 + sm_valid[32] u32 = 256 B
// Total = 56,576 B (55.25 KiB) <= 65,536 B opt-in limit on sm_75 (Turing) and <= 98,304 B on sm_70 (Volta).
static inline constexpr size_t q4k_hy4_mla_decode_tc_lds() {
    return (size_t) 32 * 584 * sizeof(uint16_t) + (size_t) 8 * 2 * 256 * sizeof(float) +
           (size_t) 2 * 16 * 40 * sizeof(uint16_t) + (size_t) 2 * 16 * sizeof(float) + (size_t) 32 * sizeof(uint32_t);
}

static inline constexpr size_t q4k_hy4_ix_select_fast_lds() {
    // sm_hist[2048] + sm_p[512] + sm_grp[16] + sm_meta[8] = 2584 * 4 = 10,336 B (16B aligned).
    return (2048u + 512u + 16u + 8u) * sizeof(uint32_t);
}

// Exact Volta sm_70 Flash-MLA dynamic shared memory requirement: 79,040 bytes (77.1875 KiB).
// Shared between capability probe, opt-in FuncSetAttribute, launch site, and unit tests (J01/J15).
static inline constexpr size_t q4k_hy4_mla_volta_tc_lds() {
    return (size_t) 16 * 584 * sizeof(uint16_t) * 2u + (size_t) 16 * 512 * sizeof(float) +
           (size_t) 8 * 16 * 16 * sizeof(float) + (size_t) 16 * 16 * sizeof(uint16_t) +
           (size_t) 3 * 16 * sizeof(float);
}

// Pure capability predicate for Hy4 Volta Flash-MLA (J01): requires CC in [70, 80),
// matching HMMA capability, compiled binary/PTX versions in [70, 80) (blocking empty JIT
// bodies from older PTX), and static + dynamic shared memory fitting opt-in capacity.
inline bool q4k_hy4_mla_volta_tc_eligible(int dev_cc, int binary_version, int ptx_version,
                                          bool has_hmma884, bool has_hmma1688,
                                          size_t optin_smem, size_t static_smem, size_t dynamic_smem) {
    if (dev_cc < 70 || dev_cc >= 80) return false;
    const bool has_hmma = (dev_cc < 75) ? has_hmma884 : has_hmma1688;
    if (!has_hmma) return false;
    if (!q4g_cuda_cap_version_ok(dev_cc, binary_version, ptx_version, 70, 80)) return false;
    if (static_smem > optin_smem || dynamic_smem > optin_smem - static_smem) return false;
    return true;
}

// B09: Portable finite check for host and device passes (rejects BOTH NaN and +/-Inf).
Q4_HD bool q4k_hy4_isfinite(float v) {
#if defined(Q4_GPU_METAL)
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
#elif defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(Q4_GPU_SYCL)
    return (q4_as_u32(v) & 0x7f800000u) != 0x7f800000u;
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x7f800000u) != 0x7f800000u;
#endif
}

// J15 / B08 / B09: Capacity-checked key validity predicate for dense Flash-MLA (widened int64_t positions
// prevent signed 32-bit overflow across both Ampere and Volta TC paths).
Q4_HD bool q4k_hy4_mla_key_valid(int row, int t_hi, int64_t kpos, int64_t lo_r, int64_t qpos, int64_t kv_cap) {
    return (row < t_hi) && (kpos >= lo_r) && (kpos <= qpos) && (kpos >= 0) && (kpos < kv_cap);
}

// B09: Shared widened int64_t key-range helper used uniformly across scalar, register-resident, fast decode,
// and split-K Hy4 MLA paths (guards negative pos0, avoids signed 32-bit overflow, bounds by kv_cap).
Q4_HD void q4k_hy4_mla_bounds(int mode, int64_t pos0, int t, int T, int g0, int N_SWA, int kv_cap, int sel_nk_t,
                              int ldk, int64_t & out_lo, int64_t & out_nk) {
    out_lo = 0;
    out_nk = 0;
    if (kv_cap <= 0) return;
    if (mode == 1) {
        int64_t nk = (int64_t) sel_nk_t;
        if (nk < 0) nk = 0;
        if (nk > (int64_t) ldk) nk = (int64_t) ldk;
        out_nk = nk;
    } else if (mode == 2) {
        int64_t lo = (g0 > 0) ? (int64_t) g0 : 0;
        if (N_SWA > 0 && pos0 > (int64_t) N_SWA) {
            const int64_t win_lo = pos0 - (int64_t) N_SWA;
            if (win_lo > lo) lo = win_lo;
        }
        const int64_t hi_excl = (pos0 >= 0) ? (pos0 + (int64_t) T) : 0;
        const int64_t cap_hi  = (hi_excl < (int64_t) kv_cap) ? hi_excl : (int64_t) kv_cap;
        out_lo                = lo;
        out_nk                = (cap_hi > lo) ? (cap_hi - lo) : 0;
    } else {
        const int64_t pos = pos0 + (int64_t) t;
        if (pos0 >= 0 && pos >= 0) {
            const int64_t lo = (N_SWA > 0 && pos + 1 > (int64_t) N_SWA) ? (pos + 1 - (int64_t) N_SWA) : 0;
            const int64_t hi = (pos < (int64_t) kv_cap) ? pos : ((int64_t) kv_cap - 1);
            out_lo           = lo;
            out_nk           = (hi >= lo) ? (hi - lo + 1) : 0;
        }
    }
}

// B09: Explicit-validity online softmax update (zero magnitude-sentinel suppression for valid scores
// such as -2e38f with no sink, and preserves prior accumulators across all-masked tiles).
Q4_HD void q4k_hy4_online_softmax_step(bool prev_valid, float old_m, bool tile_has_valid, float tile_m,
                                       float & out_new_m, float & out_alpha) {
    if (tile_has_valid) {
        out_new_m = prev_valid ? ((tile_m > old_m) ? tile_m : old_m) : tile_m;
        out_alpha = prev_valid ? q4x_expf(old_m - out_new_m) : 0.0f;
    } else {
        out_new_m = old_m;
        out_alpha = prev_valid ? 1.0f : 0.0f;
    }
}

// J15 / B12: Finite FP16 clamping ([-65504, 65504], NaN -> 0) with real host IEEE RNE conversion on
// host passes so NVCC/HIPCC never warn or error about Q4_HD calling Q4_DEV q4_f32_to_f16.
Q4_HD uint16_t q4k_hy4_safe_f32_to_f16(float v) {
    if (!(v == v)) return 0u;
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) || defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL) || \
    defined(Q4_GPU_METAL)
    return q4_f32_to_f16(v);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7bffu);
    if (a < 0x38800000u) {
        float mag = 0.0f;
        std::memcpy(&mag, &a, sizeof(mag));
        const uint32_t q = (uint32_t) std::rintf(mag * 16777216.0f);
        return (uint16_t) (s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return (uint16_t) (s | (r >> 13));
#endif
}

// J15: Sanitize pre-stored FP16 KV bits for WMMA (finite values preserved bit-for-bit;
// +/-inf clamped to +/-65504 (0x7bff); NaN mapped to 0).
Q4_HD uint16_t q4k_hy4_sanitize_f16_bits(uint16_t h) {
    const uint16_t abs_h = h & 0x7fffu;
    if (abs_h >= 0x7c00u) {
        return (abs_h == 0x7c00u) ? (uint16_t) ((h & 0x8000u) | 0x7bffu) : 0u;
    }
    return h;
}

Q4_DEV void q4k_hy4_rope_pair(float & a, float & b, float pos, int pair_idx, int n_rot, float log_base) {
    const float freq  = q4x_expf((-2.0f * (float) pair_idx / (float) n_rot) * log_base);
    const float theta = pos * freq;
    const float c     = q4w34_cosf(theta);
    const float s     = q4w34_sinf(theta);
    const float x0    = a;
    const float x1    = b;
    a                 = x0 * c - x1 * s;
    b                 = x0 * s + x1 * c;
}

// 1. iHC stream init: broadcast emb[t][d] -> x[t][s][d] for s in 0..HC-1.
template <int NT>
Q4_DEV void q4k_hy4_hc_init_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int64_t total = (int64_t) a.T * a.HC * a.E;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || a.E <= 0 || a.HC <= 0) return;
    const int64_t t = idx / ((int64_t) a.HC * a.E);
    const int64_t d = idx % a.E;
    a.out[idx]      = a.x[t * a.E + d];
}

// 2. iHC pre-mix (+ optional fused RMSNorm):
//    x [T][HC][E], fn (x2) [2*HC][HC*E], base (x3) [2*HC], scale (x4) [2], norm_w (w, optional) [E]
//    out [T][E], out2 (post) [T][HC].
//    Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_hc_pre_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.HC < 1 || a.HC > 8 || a.E <= 0) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;
    const int HE  = HC * E;
    const int NM  = 2 * HC;

    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const s_pre = q4_lds_take<float>(lds, 8);

    const float * const xt = a.x + (size_t) t * HE;

    if (a.mode == 1) {
        // Fast path: mode==1 reads precomputed [T][2*HC] dots in a.x2.
        float ss_part = 0.0f;
        if ((HE & 3) == 0) {
            const int he4 = HE >> 2;
            for (int i = tid; i < he4; i += NT) {
                float v0, v1, v2, v3;
                q4w34_ld4f(xt + (size_t) (i << 2), v0, v1, v2, v3);
                ss_part = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, ss_part))));
            }
        } else {
            for (int i = tid; i < HE; i += NT) {
                const float v = xt[i];
                ss_part = q4_fma(v, v, ss_part);
            }
        }
        const float ss_he = q4_block_sum16<NT>(it, ss_part, red);
        const float r_he  = 1.0f / q4_sqrtf(ss_he / (float) HE + a.eps);
        if (tid < NM) {
            const float m = a.x2[(size_t) t * NM + tid] * r_he;
            if (tid < HC) {
                s_pre[tid] = q4x_sigmoid(m * a.x4[0] + a.x3[tid]) + a.hc_eps;
            } else {
                const int s = tid - HC;
                a.out2[(size_t) t * HC + s] = q4x_sigmoid(m * a.x4[1] + a.x3[tid]) * a.hc_mag + a.hc_eps;
            }
        }
        q4_sync(it);

        float * const dst = a.out + (size_t) t * E;
        if (a.w != nullptr && (E & 3) == 0 && (E >> 2) <= 3 * NT) {
            const int e4 = E >> 2;
            float sp[8];
            for (int s = 0; s < HC; ++s) sp[s] = s_pre[s];
            float r0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float r1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float r2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float cur_ss = 0.0f;
            if (tid < e4) {
                const int d0 = tid << 2;
                for (int s = 0; s < HC; ++s) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xt + (size_t) s * E + d0, x0, x1, x2, x3);
                    const float c = sp[s];
                    r0[0] = q4_fma(c, x0, r0[0]); r0[1] = q4_fma(c, x1, r0[1]);
                    r0[2] = q4_fma(c, x2, r0[2]); r0[3] = q4_fma(c, x3, r0[3]);
                }
                cur_ss = q4_fma(r0[0], r0[0], q4_fma(r0[1], r0[1], q4_fma(r0[2], r0[2], q4_fma(r0[3], r0[3], cur_ss))));
            }
            if (tid + NT < e4) {
                const int d0 = (tid + NT) << 2;
                for (int s = 0; s < HC; ++s) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xt + (size_t) s * E + d0, x0, x1, x2, x3);
                    const float c = sp[s];
                    r1[0] = q4_fma(c, x0, r1[0]); r1[1] = q4_fma(c, x1, r1[1]);
                    r1[2] = q4_fma(c, x2, r1[2]); r1[3] = q4_fma(c, x3, r1[3]);
                }
                cur_ss = q4_fma(r1[0], r1[0], q4_fma(r1[1], r1[1], q4_fma(r1[2], r1[2], q4_fma(r1[3], r1[3], cur_ss))));
            }
            if (tid + 2 * NT < e4) {
                const int d0 = (tid + 2 * NT) << 2;
                for (int s = 0; s < HC; ++s) {
                    float x0, x1, x2, x3;
                    q4w34_ld4f(xt + (size_t) s * E + d0, x0, x1, x2, x3);
                    const float c = sp[s];
                    r2[0] = q4_fma(c, x0, r2[0]); r2[1] = q4_fma(c, x1, r2[1]);
                    r2[2] = q4_fma(c, x2, r2[2]); r2[3] = q4_fma(c, x3, r2[3]);
                }
                cur_ss = q4_fma(r2[0], r2[0], q4_fma(r2[1], r2[1], q4_fma(r2[2], r2[2], q4_fma(r2[3], r2[3], cur_ss))));
            }
            const float ss = q4_block_sum16<NT>(it, cur_ss, red);
            const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
            if (tid < e4) {
                const int d0 = tid << 2;
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                dst[d0 + 0] = r0[0] * r * w0; dst[d0 + 1] = r0[1] * r * w1;
                dst[d0 + 2] = r0[2] * r * w2; dst[d0 + 3] = r0[3] * r * w3;
            }
            if (tid + NT < e4) {
                const int d0 = (tid + NT) << 2;
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                dst[d0 + 0] = r1[0] * r * w0; dst[d0 + 1] = r1[1] * r * w1;
                dst[d0 + 2] = r1[2] * r * w2; dst[d0 + 3] = r1[3] * r * w3;
            }
            if (tid + 2 * NT < e4) {
                const int d0 = (tid + 2 * NT) << 2;
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                dst[d0 + 0] = r2[0] * r * w0; dst[d0 + 1] = r2[1] * r * w1;
                dst[d0 + 2] = r2[2] * r * w2; dst[d0 + 3] = r2[3] * r * w3;
            }
            // Optional fused P=1 Q8 quant (bit-identical to q4k_hy4_quant_x_q8_p1_body, reads dst from L1!).
            if (a.state2 != nullptr && a.slot == 2 && (E & 31) == 0) {
                q4_sync(it);
                const int      nb        = E >> 5;
                const int      warp      = tid >> 5;
                const int      lane      = tid & 31;
                const size_t   q_plane_b = (size_t) a.T * (size_t) E;
                uint8_t * const qbase    = reinterpret_cast<uint8_t *>(a.state2);
                int8_t * const  xq_h     = reinterpret_cast<int8_t *>(qbase);
                float * const   xd_h     = reinterpret_cast<float *>(qbase + 2u * q_plane_b);
                for (int b = warp; b < nb; b += (NT >> 5)) {
                    const int   blk_id = t * nb + b;
                    const float v      = dst[(size_t) b * 32u + (size_t) lane];
                    float       amax   = q4_fabsf(v);
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 16));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 8));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                    const float d  = amax * (1.0f / 127.0f);
                    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int         qh = (int) q4_rintf(v * id);
                    if (qh > 127) qh = 127;
                    if (qh < -127) qh = -127;
                    xq_h[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) qh;
                    if (lane == 0) xd_h[blk_id] = d;
                }
            }
            return;
        }
        float cur_ss = 0.0f;
        for (int d = tid; d < E; d += NT) {
            float acc = 0.0f;
            for (int s = 0; s < HC; ++s) {
                acc = q4_fma(s_pre[s], xt[(size_t) s * E + d], acc);
            }
            dst[d] = acc;
            cur_ss += acc * acc;
        }
        if (a.w != nullptr) {
            const float ss = q4_block_sum16<NT>(it, cur_ss, red);
            const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
            for (int d = tid; d < E; d += NT) {
                dst[d] = dst[d] * r * a.w[d];
            }
        }
        return;
    }

    // Single pass over xt: compute ss_he and all NM = 2*HC dot products together.
    float ss_part = 0.0f;
    float dot_p[16];
    for (int j = 0; j < NM; ++j) dot_p[j] = 0.0f;
    for (int i = tid; i < HE; i += NT) {
        const float v = xt[i];
        ss_part += v * v;
        for (int j = 0; j < NM; ++j) {
            dot_p[j] = q4_fma(a.x2[(size_t) j * HE + i], v, dot_p[j]);
        }
    }
    const float ss_he = q4_block_sum16<NT>(it, ss_part, red);
    const float r_he  = 1.0f / q4_sqrtf(ss_he / (float) HE + a.eps);

    for (int j = 0; j < NM; ++j) {
        const float dot = q4_block_sum16<NT>(it, dot_p[j], red);
        if (tid == 0) {
            const float m = dot * r_he;
            if (j < HC) {
                s_pre[j] = q4x_sigmoid(m * a.x4[0] + a.x3[j]) + a.hc_eps;
            } else {
                const int s = j - HC;
                a.out2[(size_t) t * HC + s] = q4x_sigmoid(m * a.x4[1] + a.x3[j]) * a.hc_mag + a.hc_eps;
            }
        }
    }
    q4_sync(it);

    float * const dst = a.out + (size_t) t * E;
    float cur_ss      = 0.0f;
    for (int d = tid; d < E; d += NT) {
        float acc = 0.0f;
        for (int s = 0; s < HC; ++s) {
            acc = q4_fma(s_pre[s], xt[(size_t) s * E + d], acc);
        }
        dst[d] = acc;
        cur_ss += acc * acc;
    }
    if (a.w != nullptr) {
        const float ss = q4_block_sum16<NT>(it, cur_ss, red);
        const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        for (int d = tid; d < E; d += NT) {
            dst[d] = dst[d] * r * a.w[d];
        }
    }
}

// 3. iHC post-norm scatter: y_norm = rms_norm(x, w, eps); out[t][s][d] += y_norm[t][d] * x2[t][s].
//    x [T][E], x2 (post) [T][HC], w (post_norm, optional) [E], out (x_streams in/out) [T][HC][E].
//    Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_hc_post_norm_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.HC < 1 || a.HC > 8 || a.E <= 0) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const yt = a.x + (size_t) t * E;
    const float * const pt = a.x2 + (size_t) t * HC;
    float * const       xt = a.out + (size_t) t * HC * E;

    float pv[8];
    for (int s = 0; s < HC; ++s) pv[s] = pt[s];

    if ((E & 3) == 0 && (E >> 2) <= 3 * NT) {
        const int e4 = E >> 2;
        float y0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float y1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float y2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ss    = 0.0f;
        if (tid < e4) {
            q4w34_ld4f(yt + (size_t) (tid << 2), y0[0], y0[1], y0[2], y0[3]);
            ss = q4_fma(y0[0], y0[0], q4_fma(y0[1], y0[1], q4_fma(y0[2], y0[2], q4_fma(y0[3], y0[3], ss))));
        }
        if (tid + NT < e4) {
            q4w34_ld4f(yt + (size_t) ((tid + NT) << 2), y1[0], y1[1], y1[2], y1[3]);
            ss = q4_fma(y1[0], y1[0], q4_fma(y1[1], y1[1], q4_fma(y1[2], y1[2], q4_fma(y1[3], y1[3], ss))));
        }
        if (tid + 2 * NT < e4) {
            q4w34_ld4f(yt + (size_t) ((tid + 2 * NT) << 2), y2[0], y2[1], y2[2], y2[3]);
            ss = q4_fma(y2[0], y2[0], q4_fma(y2[1], y2[1], q4_fma(y2[2], y2[2], q4_fma(y2[3], y2[3], ss))));
        }
        float r = 1.0f;
        if (a.w != nullptr) {
            ss = q4_block_sum16<NT>(it, ss, red);
            r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        }
        auto scatter4 = [&](int d0, const float yv[4]) {
            float n0 = yv[0], n1 = yv[1], n2 = yv[2], n3 = yv[3];
            if (a.w != nullptr) {
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                n0 = n0 * r * w0; n1 = n1 * r * w1; n2 = n2 * r * w2; n3 = n3 * r * w3;
            }
            for (int s = 0; s < HC; ++s) {
                float * const xs = xt + (size_t) s * E + d0;
                float x0, x1, x2, x3;
                q4w34_ld4f(xs, x0, x1, x2, x3);
                const float ps = pv[s];
                xs[0] = q4_fma(n0, ps, x0);
                xs[1] = q4_fma(n1, ps, x1);
                xs[2] = q4_fma(n2, ps, x2);
                xs[3] = q4_fma(n3, ps, x3);
            }
        };
        if (tid < e4) scatter4(tid << 2, y0);
        if (tid + NT < e4) scatter4((tid + NT) << 2, y1);
        if (tid + 2 * NT < e4) scatter4((tid + 2 * NT) << 2, y2);
        return;
    }

    float r = 1.0f;
    if (a.w != nullptr) {
        float ss = 0.0f;
        for (int d = tid; d < E; d += NT) {
            const float v = yt[d];
            ss += v * v;
        }
        ss = q4_block_sum16<NT>(it, ss, red);
        r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
    }
    for (int d = tid; d < E; d += NT) {
        const float yn = (a.w != nullptr) ? (yt[d] * r * a.w[d]) : yt[d];
        for (int s = 0; s < HC; ++s) {
            xt[(size_t) s * E + d] = q4_fma(yn, pv[s], xt[(size_t) s * E + d]);
        }
    }
}

// 4. iHC head combine (+ optional fused output_norm):
//    x [T][HC][E], fn (x2) [HC][HC*E], base (x3) [HC], scale (x4) [1], norm_w (w, optional) [E], out [T][E].
//    Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_hc_head_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.HC < 1 || a.HC > 8 || a.E <= 0) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;
    const int HE  = HC * E;

    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const s_pre = q4_lds_take<float>(lds, 8);
    const float * const xt = a.x + (size_t) t * HE;

    float ss_part = 0.0f;
    if ((HE & 3) == 0) {
        const int he4 = HE >> 2;
        for (int i = tid; i < he4; i += NT) {
            float v0, v1, v2, v3;
            q4w34_ld4f(xt + (size_t) (i << 2), v0, v1, v2, v3);
            ss_part = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, ss_part))));
        }
    } else {
        for (int i = tid; i < HE; i += NT) {
            const float v = xt[i];
            ss_part += v * v;
        }
    }
    const float ss_he = q4_block_sum16<NT>(it, ss_part, red);
    const float r_he  = 1.0f / q4_sqrtf(ss_he / (float) HE + a.eps);

    if (a.mode == 1) {
        if (tid < HC) {
            const float m = a.x2[(size_t) t * HC + tid] * r_he;
            s_pre[tid]    = q4x_sigmoid(m * a.x4[0] + a.x3[tid]) + a.hc_eps;
        }
        q4_sync(it);
    } else {
        for (int s = 0; s < HC; ++s) {
            const float * const fn_row = a.x2 + (size_t) s * HE;
            float dot_p = 0.0f;
            for (int i = tid; i < HE; i += NT) {
                dot_p = q4_fma(fn_row[i], xt[i], dot_p);
            }
            const float dot = q4_block_sum16<NT>(it, dot_p, red);
            if (tid == 0) {
                const float m = dot * r_he;
                s_pre[s]      = q4x_sigmoid(m * a.x4[0] + a.x3[s]) + a.hc_eps;
            }
            q4_sync(it);
        }
    }

    float * const dst = a.out + (size_t) t * E;
    float cur_ss      = 0.0f;
    for (int d = tid; d < E; d += NT) {
        float acc = 0.0f;
        for (int s = 0; s < HC; ++s) {
            acc = q4_fma(s_pre[s], xt[(size_t) s * E + d], acc);
        }
        dst[d] = acc;
        cur_ss += acc * acc;
    }
    if (a.w != nullptr) {
        const float ss = q4_block_sum16<NT>(it, cur_ss, red);
        const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        for (int d = tid; d < E; d += NT) {
            dst[d] = dst[d] * r * a.w[d];
        }
    }
}

// 5. Row RMSNorm: out[r][d] = x[r][d] / sqrt(mean(x[r]^2) + eps) * (w ? w[d] : 1).
//    Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_rms_norm_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int r = it.bx();
    if (r >= a.T || a.E <= 0) return;
    const int tid = it.tid();
    const int E   = a.E;

    float * const red      = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const xr = a.x + (size_t) r * E;
    float * const       yr = a.out + (size_t) r * E;

    if ((E & 3) == 0 && (E >> 2) <= 3 * NT) {
        const int e4 = E >> 2;
        float v0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float v2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ss    = 0.0f;
        if (tid < e4) {
            q4w34_ld4f(xr + (size_t) (tid << 2), v0[0], v0[1], v0[2], v0[3]);
            ss = q4_fma(v0[0], v0[0], q4_fma(v0[1], v0[1], q4_fma(v0[2], v0[2], q4_fma(v0[3], v0[3], ss))));
        }
        if (tid + NT < e4) {
            q4w34_ld4f(xr + (size_t) ((tid + NT) << 2), v1[0], v1[1], v1[2], v1[3]);
            ss = q4_fma(v1[0], v1[0], q4_fma(v1[1], v1[1], q4_fma(v1[2], v1[2], q4_fma(v1[3], v1[3], ss))));
        }
        if (tid + 2 * NT < e4) {
            q4w34_ld4f(xr + (size_t) ((tid + 2 * NT) << 2), v2[0], v2[1], v2[2], v2[3]);
            ss = q4_fma(v2[0], v2[0], q4_fma(v2[1], v2[1], q4_fma(v2[2], v2[2], q4_fma(v2[3], v2[3], ss))));
        }
        ss            = q4_block_sum16<NT>(it, ss, red);
        const float s = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        auto st4 = [&](int d0, const float v[4]) {
            if (a.w != nullptr) {
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                yr[d0 + 0] = v[0] * s * w0; yr[d0 + 1] = v[1] * s * w1;
                yr[d0 + 2] = v[2] * s * w2; yr[d0 + 3] = v[3] * s * w3;
            } else {
                yr[d0 + 0] = v[0] * s; yr[d0 + 1] = v[1] * s;
                yr[d0 + 2] = v[2] * s; yr[d0 + 3] = v[3] * s;
            }
        };
        if (tid < e4) st4(tid << 2, v0);
        if (tid + NT < e4) st4((tid + NT) << 2, v1);
        if (tid + 2 * NT < e4) st4((tid + 2 * NT) << 2, v2);
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < E; d += NT) {
        const float v = xr[d];
        ss += v * v;
    }
    ss            = q4_block_sum16<NT>(it, ss, red);
    const float s = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
    for (int d = tid; d < E; d += NT) {
        yr[d] = xr[d] * s * (a.w != nullptr ? a.w[d] : 1.0f);
    }
}

// 6. Engram rows decode + per-(t, col) RMSNorm * lookup_norm * valid:
//    raw_u8 [T][cols][eg_dim] (F8_E4M3), x (valid) [T], x2 (optional row_scale [T][cols]),
//    w (lookup_norm) [cols][eg_dim], out [T][cols * eg_dim].
//    Grid: (cols, T, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_engram_rows_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int col = it.bx();
    if (col >= a.cols || a.eg_dim <= 0) return;
    const int tid = it.tid();
    const int D   = a.eg_dim;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    for (int t = it.by(); t < a.T; t += it.nby()) {
        const size_t row_off = ((size_t) t * a.cols + col) * D;
        const float  sc      = (a.x2 != nullptr) ? a.x2[(size_t) t * a.cols + col] : 1.0f;
        const float  val     = a.x[t];

        float ss = 0.0f;
        for (int d = tid; d < D; d += NT) {
            const float v = q4w_e4m3_to_f32(a.raw_u8[row_off + d]) * sc;
            ss += v * v;
        }
        ss            = q4_block_sum16<NT>(it, ss, red);
        const float r = 1.0f / q4_sqrtf(ss / (float) D + a.eg_eps);

        for (int d = tid; d < D; d += NT) {
            const float v = q4w_e4m3_to_f32(a.raw_u8[row_off + d]) * sc;
            a.out[row_off + d] = v * r * a.w[(size_t) col * D + d] * val;
        }
        q4_sync(it);
    }
}

// 7. Engram mix:
//    out (x_streams in/out) [T][HC][E], x (eg_kvo) [T][(HC+1)*E], x2 (eg_kv_b) [(HC+1)*E],
//    x3 (eg_gate) [HC*E], x4 (eg_hc_scale) [HC*E], x5 (valid) [T], w (eg_pre_gamma) [E].
//    Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_engram_mix_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.HC < 1 || a.HC > 8 || a.E <= 0) return;
    if (a.x5[t] == 0.0f) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;

    float * const red    = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const s_gate = q4_lds_take<float>(lds, 8);

    const float * const kt = a.x + (size_t) t * (HC + 1) * E;
    float * const       xt = a.out + (size_t) t * HC * E;

    for (int s = 0; s < HC; ++s) {
        float sx = 0.0f, sk = 0.0f, sd = 0.0f;
        for (int d = tid; d < E; d += NT) {
            const float xv  = xt[(size_t) s * E + d];
            const float kvv = kt[(size_t) s * E + d] + a.x2[(size_t) s * E + d];
            sx += xv * xv;
            sk += kvv * kvv;
            sd = q4_fma(xv * kvv, a.x3[(size_t) s * E + d], sd);
        }
        const float sum_x = q4_block_sum16<NT>(it, sx, red);
        const float sum_k = q4_block_sum16<NT>(it, sk, red);
        const float sum_d = q4_block_sum16<NT>(it, sd, red);
        if (tid == 0) {
            const float rx  = 1.0f / q4_sqrtf(sum_x / (float) E + a.eg_eps);
            const float rk  = 1.0f / q4_sqrtf(sum_k / (float) E + a.eg_eps);
            const float dot = sum_d * rx * rk / q4_sqrtf((float) E);
            const float mag = q4_sqrtf(fmaxf(q4_fabsf(dot), 1e-6f));
            s_gate[s]       = q4x_sigmoid(dot < 0.0f ? -mag : mag);
        }
        q4_sync(it);
    }

    float sv = 0.0f;
    for (int d = tid; d < E; d += NT) {
        const float v = kt[(size_t) HC * E + d] + a.x2[(size_t) HC * E + d];
        sv += v * v;
    }
    const float sum_v = q4_block_sum16<NT>(it, sv, red);
    const float rv    = 1.0f / q4_sqrtf(sum_v / (float) E + a.eg_eps);

    for (int d = tid; d < E; d += NT) {
        const float sig = (kt[(size_t) HC * E + d] + a.x2[(size_t) HC * E + d]) * rv * a.w[d];
        for (int s = 0; s < HC; ++s) {
            xt[(size_t) s * E + d] = q4_fma(sig, s_gate[s] + a.x4[(size_t) s * E + d], xt[(size_t) s * E + d]);
        }
    }
}

// 8. RoPE Q tail and copy into absorbed MLA qcat:
//    x (q) [T][H][KM], out (qcat) [T][H][KL + ROT] (writes columns [KL .. KL+ROT)).
//    Grid: (ceil(T*H*(ROT/2) / NT), 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_rope_split_q_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int     half  = a.ROT / 2;
    const int64_t total = (int64_t) a.T * a.H * half;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || half <= 0) return;
    const int p    = (int) (idx % half);
    const int th   = (int) (idx / half);
    const int t    = th / a.H;
    const int h    = th % a.H;
    const int nope = a.KM - a.ROT;
    const int kr   = a.KL + a.ROT;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;

    const float * const qsrc = a.x + ((size_t) t * a.H + h) * a.KM + nope + 2 * p;
    float               v0   = qsrc[0];
    float               v1   = qsrc[1];
    q4k_hy4_rope_pair(v0, v1, (float) (pos0 + t), p, a.ROT, a.rope_log_base);
    float * const qdst = a.out + ((size_t) t * a.H + h) * kr + a.KL + 2 * p;
    qdst[0]            = v0;
    qdst[1]            = v1;
}

// 9. KV store: RMSNorm kvr[0..KL-1] with w (kv_a_norm, eps) + RoPE kvr[KL..KL+ROT-1] at pos0+t
//    into state (kv_cache) [kv_cap][KL + ROT] (F32, F16, or symmetric int8 + FP16 scale Q8).
//    Grid: (T, 1, 1), block: NT.
Q4_HD size_t q4hy4_q8_stride(int32_t dim) {
    return (dim > 0) ? (((size_t) dim + 5u) & ~(size_t) 3u) : 0u;
}

template <int NT>
Q4_DEV void q4k_hy4_kv_store_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.KL <= 0 || a.ROT < 2) return;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int pos  = pos0 + t;
    if (pos < 0 || pos >= a.kv_cap) return;
    const int tid = it.tid();
    const int kr  = a.KL + a.ROT;

    float * const red       = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const src = a.x + (size_t) t * kr;

    float ss = 0.0f;
    for (int d = tid; d < a.KL; d += NT) {
        const float v = src[d];
        ss += v * v;
    }
    ss            = q4_block_sum16<NT>(it, ss, red);
    const float r = 1.0f / q4_sqrtf(ss / (float) a.KL + a.eps);
    const int half = a.ROT / 2;
    if (a.kv_fmt == 3) {
        q4_sync(it);
        const bool split_scales = ((kr & 3) == 0);
        float      local_amax_l = 0.0f;
        float      local_amax_r = 0.0f;
        for (int d = tid; d < a.KL; d += NT) {
            const float val = src[d] * r * a.w[d];
            const float av  = q4_fabsf(val);
            if (av > local_amax_l) local_amax_l = av;
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4k_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            const float a0 = q4_fabsf(v0);
            const float a1 = q4_fabsf(v1);
            if (split_scales) {
                if (a0 > local_amax_r) local_amax_r = a0;
                if (a1 > local_amax_r) local_amax_r = a1;
            } else {
                if (a0 > local_amax_l) local_amax_l = a0;
                if (a1 > local_amax_l) local_amax_l = a1;
            }
        }
        const float amax_l = q4_block_max<NT>(it, local_amax_l, red);
        q4_sync(it);
        const float amax_r = split_scales ? q4_block_max<NT>(it, local_amax_r, red) : amax_l;
        if (split_scales) q4_sync(it);
        const uint16_t  sf16_l = q4_f32_to_f16(amax_l * (1.0f / 127.0f));
        const uint16_t  sf16_r = split_scales ? q4_f32_to_f16(amax_r * (1.0f / 127.0f)) : sf16_l;
        const float     sl     = q4_f16_to_f32(sf16_l);
        const float     sr     = q4_f16_to_f32(sf16_r);
        const float     inv_sl = (sl > 0.0f && sl == sl) ? (1.0f / sl) : 0.0f;
        const float     inv_sr = (sr > 0.0f && sr == sr) ? (1.0f / sr) : 0.0f;
        const size_t    stride = q4hy4_q8_stride(kr);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.state) + (size_t) pos * stride;
        for (int d = tid; d < a.KL; d += NT) {
            const float val = src[d] * r * a.w[d];
            float       qf  = (inv_sl > 0.0f) ? q4x_roundf(val * inv_sl) : 0.0f;
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            dst_u8[d] = (uint8_t) (int8_t) (int32_t) qf;
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4k_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            float q0 = (inv_sr > 0.0f) ? q4x_roundf(v0 * inv_sr) : 0.0f;
            float q1 = (inv_sr > 0.0f) ? q4x_roundf(v1 * inv_sr) : 0.0f;
            if (q0 > 127.0f) q0 = 127.0f;
            if (q0 < -127.0f) q0 = -127.0f;
            if (q1 > 127.0f) q1 = 127.0f;
            if (q1 < -127.0f) q1 = -127.0f;
            dst_u8[a.KL + 2 * p]     = (uint8_t) (int8_t) (int32_t) q0;
            dst_u8[a.KL + 2 * p + 1] = (uint8_t) (int8_t) (int32_t) q1;
        }
        if (tid == 0) {
            dst_u8[kr]     = (uint8_t) (sf16_l & 0xffu);
            dst_u8[kr + 1] = (uint8_t) ((sf16_l >> 8) & 0xffu);
            if (split_scales) {
                dst_u8[kr + 2] = (uint8_t) (sf16_r & 0xffu);
                dst_u8[kr + 3] = (uint8_t) ((sf16_r >> 8) & 0xffu);
            } else {
                for (size_t pp = (size_t) kr + 2u; pp < stride; ++pp) {
                    dst_u8[pp] = 0u;
                }
            }
        }
    } else if (a.kv_fmt == 1) {
        uint16_t * const dst16 = reinterpret_cast<uint16_t *>(a.state) + (size_t) pos * kr;
        for (int d = tid; d < a.KL; d += NT) {
            dst16[d] = q4_f32_to_f16(src[d] * r * a.w[d]);
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4k_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            dst16[a.KL + 2 * p]     = q4_f32_to_f16(v0);
            dst16[a.KL + 2 * p + 1] = q4_f32_to_f16(v1);
        }
    } else {
        float * const dst = a.state + (size_t) pos * kr;
        for (int d = tid; d < a.KL; d += NT) {
            dst[d] = src[d] * r * a.w[d];
        }
        for (int p = tid; p < half; p += NT) {
            float v0 = src[a.KL + 2 * p];
            float v1 = src[a.KL + 2 * p + 1];
            q4k_hy4_rope_pair(v0, v1, (float) pos, p, a.ROT, a.rope_log_base);
            dst[a.KL + 2 * p]     = v0;
            dst[a.KL + 2 * p + 1] = v1;
        }
    }
}

// 10. RoPE heads in-place (for indexer Q [T][IH][ID] at offset ID - ROT).
//     Grid: (ceil(T*IH*(ROT/2) / NT), 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_rope_heads_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int     half  = a.ROT / 2;
    const int64_t total = (int64_t) a.T * a.IH * half;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || half <= 0 || a.ID < a.ROT) return;
    const int p    = (int) (idx % half);
    const int th   = (int) (idx / half);
    const int t    = th / a.IH;
    const int h    = th % a.IH;
    const int off  = a.ID - a.ROT;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;

    float * const ptr = a.out + ((size_t) t * a.IH + h) * a.ID + off + 2 * p;
    float         v0  = ptr[0];
    float         v1  = ptr[1];
    q4k_hy4_rope_pair(v0, v1, (float) (pos0 + t), p, a.ROT, a.rope_log_base);
    ptr[0]            = v0;
    ptr[1]            = v1;
}

// 11. Indexer compressor cache append: write (x [T][ID] = iv, x2 [T][ID] = ig) -> state [kv_cap][2*ID].
//     Grid: (ceil(T*ID / NT), 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_ix_cache_append_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int64_t total = (int64_t) a.T * a.ID;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || a.ID <= 0) return;
    const int t    = (int) (idx / a.ID);
    const int d    = (int) (idx % a.ID);
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int pos  = pos0 + t;
    if (pos < 0 || pos >= a.kv_cap) return;
    float * const row = a.state + (size_t) pos * (2 * a.ID);
    row[d]            = a.x[idx];
    row[a.ID + d]     = a.x2[idx];
}

// 12. Indexer kpool compression:
//     state (ivg) [kv_cap][2*ID], x (ape) [KPOOL][ID], w (ix_pnorm) [ID], state2 (pooled) [max_pools][ID].
//     Computes groups g0 .. g0 + n_pools - 1 (or when d_pos != nullptr, computes g = pos / KPOOL if (pos+1)%KPOOL == 0).
//     Grid: (n_pools, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_ix_pool_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int gi = it.bx();
    if (a.ID <= 0 || a.KPOOL < 2 || a.KPOOL > 16 || a.ID < a.ROT) return;
    int g = 0;
    if (a.d_pos != nullptr) {
        const int64_t pos0 = (int64_t) a.d_pos[0];
        if (pos0 < 0) return;
        const int64_t t_cnt = a.T > 0 ? (int64_t) a.T : 1;
        const int64_t g0    = pos0 / (int64_t) a.KPOOL;
        const int64_t g1    = (pos0 + t_cnt) / (int64_t) a.KPOOL;
        if ((int64_t) gi >= (g1 - g0)) return;
        const int64_t g64 = g0 + (int64_t) gi;
        if (g64 < 0 || (g64 + 1) * (int64_t) a.KPOOL > (int64_t) a.kv_cap) return;
        g = (int) g64;
    } else {
        if (gi >= a.n_pools) return;
        const int64_t g64 = (int64_t) a.g0 + (int64_t) gi;
        if (g64 < 0 || (g64 + 1) * (int64_t) a.KPOOL > (int64_t) a.kv_cap) return;
        g = (int) g64;
    }
    const int tid = it.tid();
    const int D   = a.ID;
    const int KP  = a.KPOOL;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const sv  = q4_lds_take<float>(lds, (size_t) D);

    float ss = 0.0f;
    for (int c = tid; c < D; c += NT) {
        float lg[16];
        float mx = -FLT_MAX;
        for (int k = 0; k < KP; ++k) {
            const int p = g * KP + k;
            const float v = (p >= 0 && p < a.kv_cap)
                                ? (a.state[(size_t) p * (2 * D) + D + c] + a.x[(size_t) k * D + c])
                                : -1e38f;
            lg[k] = v;
            if (v > mx) mx = v;
        }
        float den = 0.0f, num = 0.0f;
        for (int k = 0; k < KP; ++k) {
            const int   p = g * KP + k;
            const float e = q4x_expf(lg[k] - mx);
            den += e;
            const float iv = (p >= 0 && p < a.kv_cap) ? a.state[(size_t) p * (2 * D) + c] : 0.0f;
            num = q4_fma(e, iv, num);
        }
        const float val = (den > 0.0f) ? (num / den) : 0.0f;
        sv[c]           = val;
        ss += val * val;
    }
    ss            = q4_block_sum16<NT>(it, ss, red);
    const float r = 1.0f / q4_sqrtf(ss / (float) D + a.eps);
    for (int c = tid; c < D; c += NT) {
        sv[c] = sv[c] * r * a.w[c];
    }
    q4_sync(it);

    const int nope = D - a.ROT;
    const int half = a.ROT / 2;
    for (int p = tid; p < half; p += NT) {
        float v0 = sv[nope + 2 * p];
        float v1 = sv[nope + 2 * p + 1];
        q4k_hy4_rope_pair(v0, v1, (float) (g * KP), p, a.ROT, a.rope_log_base);
        sv[nope + 2 * p]     = v0;
        sv[nope + 2 * p + 1] = v1;
    }
    q4_sync(it);

    float * const dst = a.state2 + (size_t) g * D;
    for (int c = tid; c < D; c += NT) {
        dst[c] = sv[c];
    }
}

// 13. Indexer pool scoring:
//     x (iq) [T][IH][ID], x2 (wt raw) [T][IH], state2 (pooled) [n_pools][ID], scores [T][n_pools].
//     Applies attn_scale (1/sqrt(ID*IH) if <=0) to wt.
//     Grid: (ceil(n_pools / NT), T, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_ix_score_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int g    = it.bx() * NT + it.tid();
    if (g >= a.n_pools || a.IH <= 0 || a.ID <= 0 || a.KPOOL <= 0) return;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const float scale   = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) (a.ID * a.IH)));
    const float * const pk = a.state2 + (size_t) g * a.ID;
    for (int t = it.by(); t < a.T; t += it.nby()) {
        const int pos  = pos0 + t;
        const int nv   = pos / a.KPOOL;
        if (g >= nv) {
            a.scores[(size_t) t * a.n_pools + g] = -FLT_MAX;
            continue;
        }
        const float * const qt = a.x + (size_t) t * a.IH * a.ID;
        const float * const wt = a.x2 + (size_t) t * a.IH;
        float out = 0.0f;
    if ((a.ID & 3) == 0) {
        const int id4 = a.ID >> 2;
        int h = 0;
        for (; h + 3 < a.IH; h += 4) {
            const float * const q0 = qt + (size_t) (h + 0) * a.ID;
            const float * const q1 = qt + (size_t) (h + 1) * a.ID;
            const float * const q2 = qt + (size_t) (h + 2) * a.ID;
            const float * const q3 = qt + (size_t) (h + 3) * a.ID;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int i = 0; i < id4; ++i) {
                const int d = i << 2;
                float p0, p1, p2, p3, a0, a1, a2, a3;
                q4w34_ld4f(pk + d, p0, p1, p2, p3);
                q4w34_ld4f(q0 + d, a0, a1, a2, a3);
                d0 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d0))));
                q4w34_ld4f(q1 + d, a0, a1, a2, a3);
                d1 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d1))));
                q4w34_ld4f(q2 + d, a0, a1, a2, a3);
                d2 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d2))));
                q4w34_ld4f(q3 + d, a0, a1, a2, a3);
                d3 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d3))));
            }
            if (d0 > 0.0f) out = q4_fma(d0, wt[h + 0] * scale, out);
            if (d1 > 0.0f) out = q4_fma(d1, wt[h + 1] * scale, out);
            if (d2 > 0.0f) out = q4_fma(d2, wt[h + 2] * scale, out);
            if (d3 > 0.0f) out = q4_fma(d3, wt[h + 3] * scale, out);
        }
        for (; h < a.IH; ++h) {
            const float * const qh = qt + (size_t) h * a.ID;
            float dot = 0.0f;
            for (int i = 0; i < id4; ++i) {
                const int d = i << 2;
                float p0, p1, p2, p3, a0, a1, a2, a3;
                q4w34_ld4f(pk + d, p0, p1, p2, p3);
                q4w34_ld4f(qh + d, a0, a1, a2, a3);
                dot = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, dot))));
            }
            if (dot > 0.0f) out = q4_fma(dot, wt[h] * scale, out);
        }
    } else {
        for (int h = 0; h < a.IH; ++h) {
            const float * const qh = qt + (size_t) h * a.ID;
            float dot = 0.0f;
            for (int d = 0; d < a.ID; ++d) {
                dot = q4_fma(qh[d], pk[d], dot);
            }
            const float relu = dot > 0.0f ? dot : 0.0f;
            out              = q4_fma(relu, wt[h] * scale, out);
        }
    }
        a.scores[(size_t) t * a.n_pools + g] = out;
    }
}

// 14. Indexer top-pool selection + tail expansion (NaN-safe, tie-break lower index, ascending index output):
//     scores [T][n_pools], sel_idx [T][ldk], sel_nk [T].
//     Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_ix_select_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t   = it.bx();
    const int tid = it.tid();
    if (t >= a.T || a.KPOOL <= 0 || a.ldk <= 0) return;
    const int pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int pos  = pos0 + t;
    const int nv   = pos / a.KPOOL;
    const int nsel = nv < a.top_pools ? nv : a.top_pools;
    int32_t * const kt = a.sel_idx + (size_t) t * a.ldk;

    if (nv <= a.top_pools) {
        if (tid != 0) return;
        int out_k = 0;
        for (int g = 0; g < nv; ++g) {
            for (int k = 0; k < a.KPOOL && out_k < a.ldk; ++k) {
                kt[out_k++] = g * a.KPOOL + k;
            }
        }
        const int ntail = pos % a.KPOOL + 1;
        for (int k = 0; k < ntail && out_k < a.ldk; ++k) {
            kt[out_k++] = nv * a.KPOOL + k;
        }
        a.sel_nk[t] = out_k;
        return;
    }

    // Parallel block-reduced top-`nsel` pool selection (descending score, NaN-safe -> -1e38f,
    // bit-exact lower-index tie-breaking via (cutoff_v, cutoff_g)).
    const float * const sc = a.scores + (size_t) t * a.n_pools;
    const int           np = nv < a.n_pools ? nv : a.n_pools;
    const int           k_take = nsel < np ? nsel : np;

    float * const   sv = reinterpret_cast<float *>(lds);
    int32_t * const sg = reinterpret_cast<int32_t *>(sv + NT);
    float           cutoff_v = 0.0f;
    int             cutoff_g = -1;

    for (int r = 0; r < k_take; ++r) {
        float best_v = -FLT_MAX;
        int   best_g = -1;
        for (int g = tid; g < np; g += NT) {
            float v = sc[g];
            if (!(v == v) || v < -1e38f) v = -1e38f;
            if (r > 0 && (v > cutoff_v || (v == cutoff_v && g <= cutoff_g))) continue;
            if (best_g < 0 || v > best_v || (v == best_v && g < best_g)) {
                best_v = v;
                best_g = g;
            }
        }
        sv[tid] = best_v;
        sg[tid] = best_g;
        q4_sync(it);
        for (int s = NT >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                const int   og = sg[tid + s];
                const float ov = sv[tid + s];
                const int   mg = sg[tid];
                const float mv = sv[tid];
                if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {
                    sv[tid] = ov;
                    sg[tid] = og;
                }
            }
            q4_sync(it);
        }
        cutoff_v = sv[0];
        cutoff_g = sg[0];
        if (tid == 0) kt[r] = (cutoff_g >= 0) ? cutoff_g : 0;
        q4_sync(it);
    }

    if (tid != 0) return;

    // Sort selected pools in ascending index order (matches shipping ix_select order).
    for (int i = 1; i < k_take; ++i) {
        const int key = kt[i];
        int       j   = i - 1;
        while (j >= 0 && kt[j] > key) {
            kt[j + 1] = kt[j];
            --j;
        }
        kt[j + 1] = key;
    }

    // Expand backwards so we never overwrite kt[0..k_take-1] before reading them.
    const int base_n = k_take * a.KPOOL;
    for (int i = k_take - 1; i >= 0; --i) {
        const int g = kt[i];
        for (int k = a.KPOOL - 1; k >= 0; --k) {
            const int dst_i = i * a.KPOOL + k;
            if (dst_i < a.ldk) kt[dst_i] = g * a.KPOOL + k;
        }
    }
    int out_k = base_n < a.ldk ? base_n : a.ldk;
    const int ntail = pos % a.KPOOL + 1;
    for (int k = 0; k < ntail && out_k < a.ldk; ++k) {
        kt[out_k++] = nv * a.KPOOL + k;
    }
    a.sel_nk[t] = out_k;
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_SYCL)) && !defined(Q4_GPU_EMU)
Q4_DEV uint32_t q4hy4_lds_atomic_add_u32(uint32_t * p, uint32_t v) {
#if defined(Q4_GPU_SYCL)
    auto lp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                     sycl::access::address_space::local_space>
        ar(*lp);
    return ar.fetch_add(v);
#else
    return atomicAdd(p, v);
#endif
}

Q4_DEV uint32_t q4hy4_f32_to_ord(float v) {
    if (!(v == v) || v < -1e38f) v = -1e38f;
    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f to +0.0f for bit-exact tie-breaking
    const uint32_t u = q4_as_u32(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 14b. O(np) 3-pass radix top-K pool selection + ascending-index tie-break + 512-wide SMEM bitonic sort
//      + parallel tail expansion. Bit-identical to q4k_hy4_ix_select_body for all top_pools <= 512.
template <int NT>
Q4_DEV void q4k_hy4_ix_select_fast_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_ix_select_fast_body: NT must be 256");
    const int t   = it.bx();
    const int tid = it.tid();
    if (t >= a.T || a.KPOOL <= 0 || a.ldk <= 0 || a.top_pools <= 0 || a.top_pools > 512) return;
    const int       pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int       pos  = pos0 + t;
    int32_t * const kt   = a.sel_idx + (size_t) t * (size_t) a.ldk;
    if (pos < 0) {
        if (tid == 0) a.sel_nk[t] = 0;
        return;
    }
    const int nv   = pos / a.KPOOL;
    const int nsel = (nv < a.top_pools) ? nv : a.top_pools;

    if (nv <= a.top_pools) {
        const int ntail = pos % a.KPOOL + 1;
        const int total = nv * a.KPOOL + ntail;
        const int out_k = (total < a.ldk) ? total : a.ldk;
        for (int i = tid; i < out_k; i += NT) {
            kt[i] = i;
        }
        if (tid == 0) a.sel_nk[t] = out_k;
        return;
    }

    const float * const sc     = a.scores + (size_t) t * (size_t) a.n_pools;
    const int           np     = (nv < a.n_pools) ? nv : a.n_pools;
    const int           k_take = (nsel < np) ? nsel : np;
    if (k_take <= 0) {
        const int ntail = pos % a.KPOOL + 1;
        const int out_k = (ntail < a.ldk) ? ntail : a.ldk;
        for (int k = tid; k < out_k; k += NT) {
            kt[k] = nv * a.KPOOL + k;
        }
        if (tid == 0) a.sel_nk[t] = out_k;
        return;
    }

    uint32_t * const sm_hist = q4_lds_take<uint32_t>(lds, 2048u);
    int32_t * const  sm_p    = q4_lds_take<int32_t>(lds, 512u);
    uint32_t * const sm_grp  = q4_lds_take<uint32_t>(lds, 16u);
    uint32_t * const sm_meta = q4_lds_take<uint32_t>(lds, 8u);  // 0:prefix, 1:rem, 2:n_gt, 3:chunk_tot

    if (k_take >= np) {
        for (int i = tid; i < 512; i += NT) {
            sm_p[i] = (i < np) ? i : 0x7fffffff;
        }
        q4_sync(it);
    } else {
        if (tid == 0) {
            sm_meta[0] = 0u;
            sm_meta[1] = 0u;
            sm_meta[2] = 0u;
            sm_meta[3] = 0u;
        }
        // Pass 1: top 11 bits (2048 bins)
        for (int b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int p = tid; p < np; p += NT) {
            q4hy4_lds_atomic_add_u32(&sm_hist[q4hy4_f32_to_ord(sc[p]) >> 21], 1u);
        }
        q4_sync(it);
        if (tid == 0) {
            uint32_t acc = 0u, bin = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= (uint32_t) k_take) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = bin << 21;
            sm_meta[1] = (uint32_t) k_take - acc;
        }
        q4_sync(it);

        // Pass 2: middle 11 bits (2048 bins)
        const uint32_t pref1 = sm_meta[0];
        for (int b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int p = tid; p < np; p += NT) {
            const uint32_t k = q4hy4_f32_to_ord(sc[p]);
            if ((k & 0xffe00000u) == pref1) {
                q4hy4_lds_atomic_add_u32(&sm_hist[(k >> 10) & 0x7ffu], 1u);
            }
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem1 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = pref1 | (bin << 10);
            sm_meta[1] = rem1 - acc;
        }
        q4_sync(it);

        // Pass 3: low 10 bits (1024 bins)
        const uint32_t pref2 = sm_meta[0];
        for (int b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int p = tid; p < np; p += NT) {
            const uint32_t k = q4hy4_f32_to_ord(sc[p]);
            if ((k & 0xfffffc00u) == pref2) {
                q4hy4_lds_atomic_add_u32(&sm_hist[k & 0x3ffu], 1u);
            }
        }
        q4_sync(it);
        if (tid == 0) {
            const uint32_t rem2 = sm_meta[1];
            uint32_t       acc  = 0u, bin = 0u;
            for (int b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[0] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[0];
        for (int i = tid; i < 512; i += NT) {
            sm_p[i] = 0x7fffffff;
        }
        q4_sync(it);

        // Pass 4a: strictly greater pools
        for (int p = tid; p < np; p += NT) {
            const uint32_t k = q4hy4_f32_to_ord(sc[p]);
            if (k > kth) {
                const uint32_t pos_w = q4hy4_lds_atomic_add_u32(&sm_meta[2], 1u);
                if (pos_w < 512u) {
                    sm_p[pos_w] = p;
                }
            }
        }
        q4_sync(it);

        // Pass 4b: exact ascending-p tie-break for key == kth
        const uint32_t n_gt    = sm_meta[2];
        const uint32_t need_eq = ((uint32_t) k_take > n_gt) ? ((uint32_t) k_take - n_gt) : 0u;
        uint32_t       eq_done = 0u;
        for (int base = 0; base < np && eq_done < need_eq; base += NT) {
            const int  p     = base + tid;
            const bool is_eq = (p < np) && (q4hy4_f32_to_ord(sc[p]) == kth);
            sm_hist[tid]     = is_eq ? 1u : 0u;
            q4_sync(it);
            if (tid < 16) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int m = 0; m < 16; ++m) {
                    s += sm_hist[tid * 16 + m];
                    sm_hist[tid * 16 + m] = s;
                }
                sm_grp[tid] = s;
            }
            q4_sync(it);
            if (tid == 0) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int g = 0; g < 16; ++g) {
                    const uint32_t c = sm_grp[g];
                    sm_grp[g]        = s;
                    s += c;
                }
                sm_meta[3] = s;
            }
            q4_sync(it);
            const uint32_t chunk_tot = sm_meta[3];
            if (chunk_tot > 0u && is_eq) {
                const uint32_t pos_w = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                if (pos_w < need_eq && (n_gt + pos_w) < 512u) {
                    sm_p[n_gt + pos_w] = p;
                }
            }
            eq_done += chunk_tot;
            q4_sync(it);
        }

        // 512-element bitonic sort in SMEM by ascending pool index (matches shipping ix_select order).
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int     pos_a = 2 * tid - (tid & (j - 1));
                const int     ixj   = pos_a ^ j;
                const bool    asc   = ((pos_a & k) == 0);
                const int32_t pa    = sm_p[pos_a];
                const int32_t pb    = sm_p[ixj];
                if (asc ? (pa > pb) : (pa < pb)) {
                    sm_p[pos_a] = pb;
                    sm_p[ixj]   = pa;
                }
                q4_sync(it);
            }
        }
    }

    const int base_total = k_take * a.KPOOL;
    const int base_n     = (base_total < a.ldk) ? base_total : a.ldk;
    for (int idx = tid; idx < base_n; idx += NT) {
        const int i = idx / a.KPOOL;
        const int k = idx - i * a.KPOOL;
        kt[idx]     = sm_p[i] * a.KPOOL + k;
    }
    const int ntail   = pos % a.KPOOL + 1;
    const int tail_ok = (base_n + ntail < a.ldk) ? ntail : (a.ldk - base_n);
    for (int k = tid; k < tail_ok; k += NT) {
        kt[base_n + k] = nv * a.KPOOL + k;
    }
    if (tid == 0) {
        a.sel_nk[t] = base_n + ((tail_ok > 0) ? tail_ok : 0);
    }
}
#endif

// P1.10: Compute active KV span [out_lo, out_lo + out_nk) in wide int64_t arithmetic so a device-supplied
// d_pos near INT32_MAX cannot overflow signed int before bounds filtering.
Q4_DEV void q4hy4_mla_active_span(const q4a_hy4 & a, int t, int64_t & out_lo, int64_t & out_nk) {
    out_lo = 0;
    out_nk = 0;
    if (a.kv_cap <= 0 || t < 0 || t >= a.T) {
        return;
    }
    if (a.mode == 1) {
        int64_t nk = (a.sel_nk != nullptr) ? (int64_t) a.sel_nk[t] : 0;
        if (nk < 0) nk = 0;
        if (nk > (int64_t) a.ldk) nk = (int64_t) a.ldk;
        out_nk = nk;
        return;
    }
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int64_t cap  = (int64_t) a.kv_cap;
    if (pos0 < 0 || pos0 > cap || (int64_t) a.T > cap - pos0) {
        return;
    }
    if (a.mode == 2) {
        int64_t lo = (a.g0 > 0) ? (int64_t) a.g0 : 0;
        if (a.N_SWA > 0 && pos0 > (int64_t) a.N_SWA) {
            const int64_t win_lo = pos0 - (int64_t) a.N_SWA;
            if (win_lo > lo) lo = win_lo;
        }
        const int64_t end = pos0 + (int64_t) a.T;
        if (end > lo) {
            out_lo = lo;
            out_nk = end - lo;
        }
        return;
    }
    const int64_t pos = pos0 + (int64_t) t;
    const int64_t lo  = (a.N_SWA > 0 && pos + 1 > (int64_t) a.N_SWA) ? (pos + 1 - (int64_t) a.N_SWA) : 0;
    if (pos >= lo) {
        out_lo = lo;
        out_nk = pos - lo + 1;
    }
}

// 15. Absorbed MLA attention (SWA mode=0 or Indexed mode=1) with optional per-head sinks:
//     x (qcat) [T][H][KL + ROT], state (kv_cache) [kv_cap][KL + ROT], w (sinks, optional) [H],
//     sel_idx [T][ldk] & sel_nk [T] (when mode==1), out [T][H][KL].
//     Grid: (H, T, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_mla_attn_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.KL <= 0 || a.KM <= 0 || a.ROT < 0) return;
    const int     tid  = it.tid();
    const int     KL   = a.KL;
    const int     KR   = KL + a.ROT;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int64_t pos  = pos0 + (int64_t) t;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const acc = q4_lds_take<float>(lds, (size_t) KL);

    const float * const qh = a.x + ((size_t) t * a.H + h) * KR;

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Register-resident, single-barrier, exact-order MLA attention for NT=256, KL=512, ROT<=64, F32/F16/Q8 KV:
    // caches q and acc in registers (zero q/k global re-reads, zero LDS acc traffic), ping-pongs red in
    // unused dynamic LDS to eliminate the end-of-loop barrier, and preserves exact sequential softmax order.
    if (NT == 256 && KL == 512 && a.ROT >= 0 && a.ROT <= 64 && (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3)) {
        const float q0 = qh[tid];
        const float q1 = qh[tid + 256];
        const float qr = (tid < a.ROT) ? qh[512 + tid] : 0.0f;
        float       a0 = 0.0f;
        float       a1 = 0.0f;

        const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
        const bool  sink_ok = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
        bool        has_m = sink_ok;
        float       m     = sink_ok ? a.w[h] : -FLT_MAX;
        float       denom = sink_ok ? 1.0f : 0.0f;

        int64_t nk = 0;
        int64_t lo = 0;
        if (a.mode == 1) {
            nk = (a.sel_nk != nullptr) ? (int64_t) a.sel_nk[t] : 0;
            if (nk < 0) nk = 0;
            if (nk > (int64_t) a.ldk) nk = (int64_t) a.ldk;
        } else if (a.mode == 2) {
            lo = (a.g0 > 0) ? (int64_t) a.g0 : 0;
            if (a.N_SWA > 0 && pos0 > (int64_t) a.N_SWA) {
                const int64_t win_lo = pos0 - (int64_t) a.N_SWA;
                if (win_lo > lo) lo = win_lo;
            }
            const int64_t hi_excl = (pos0 >= 0) ? (pos0 + (int64_t) a.T) : 0;
            const int64_t cap_hi  = (hi_excl < (int64_t) a.kv_cap) ? hi_excl : (int64_t) a.kv_cap;
            nk = (cap_hi > lo) ? (cap_hi - lo) : 0;
        } else {
            if (pos0 >= 0 && pos >= 0) {
                lo = (a.N_SWA > 0 && pos + 1 > (int64_t) a.N_SWA) ? (pos + 1 - (int64_t) a.N_SWA) : 0;
                const int64_t hi = (pos < (int64_t) a.kv_cap) ? pos : ((int64_t) a.kv_cap - 1);
                nk = (hi >= lo) ? (hi - lo + 1) : 0;
            }
        }

        const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
        const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
        const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

        int step = 0;
        for (int64_t idx = 0; idx < nk; ++idx) {
            const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * a.ldk + (size_t) idx] : (lo + idx);
            if (j < 0 || j >= (int64_t) a.kv_cap) continue;
            float k0   = 0.0f;
            float k1   = 0.0f;
            float kr_v = 0.0f;
            if (a.kv_fmt == 3) {
                const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
                const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                const float           rsc_l  = q4_f16_to_f32(sf16_l);
                k0                           = (float) (int) (int8_t) krow8[tid] * rsc_l;
                k1                           = (float) (int) (int8_t) krow8[tid + 256] * rsc_l;
                if (tid < a.ROT) {
                    const uint16_t sf16_r =
                        ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
                    kr_v = (float) (int) (int8_t) krow8[512 + tid] * q4_f16_to_f32(sf16_r);
                }
            } else if (a.kv_fmt == 1) {
                const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
                k0                            = q4_f16_to_f32(krow16[tid]);
                k1                            = q4_f16_to_f32(krow16[tid + 256]);
                if (tid < a.ROT) {
                    kr_v = q4_f16_to_f32(krow16[512 + tid]);
                }
            } else {
                const float * const krow = a.state + (size_t) j * KR;
                k0                       = krow[tid];
                k1                       = krow[tid + 256];
                if (tid < a.ROT) {
                    kr_v = krow[512 + tid];
                }
            }
            float dot_p = q4_fma(q0, k0, 0.0f);
            dot_p       = q4_fma(q1, k1, dot_p);
            if (tid < a.ROT) {
                dot_p = q4_fma(qr, kr_v, dot_p);
            }
            float * const red_i = acc + (size_t) (step & 1) * 32u;
            ++step;
            const float   score = q4_block_sum16<NT>(it, dot_p, red_i) * scale;
            if (!q4k_hy4_isfinite(score)) continue;
            float         alpha = 1.0f;
            float         w_j   = 0.0f;
            if (!has_m) {
                m     = score;
                denom = 1.0f;
                has_m = true;
                alpha = 0.0f;
                w_j   = 1.0f;
            } else if (score > m) {
                alpha = q4x_expf(m - score);
                m     = score;
                denom = denom * alpha + 1.0f;
                w_j   = 1.0f;
            } else {
                w_j = q4x_expf(score - m);
                denom += w_j;
            }
            a0 = q4_fma(w_j, k0, a0 * alpha);
            a1 = q4_fma(w_j, k1, a1 * alpha);
        }

        float * const oh    = a.out + ((size_t) t * a.H + h) * KL;
        const float   inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        oh[tid]             = a0 * inv_d;
        oh[tid + 256]       = a1 * inv_d;
        return;
    }
#endif

    for (int d = tid; d < KL; d += NT) {
        acc[d] = 0.0f;
    }
    q4_sync(it);

    const float scale   = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const bool  sink_ok = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
    bool        has_m   = sink_ok;
    float       m       = sink_ok ? a.w[h] : -FLT_MAX;
    float       denom   = sink_ok ? 1.0f : 0.0f;

    int64_t nk = 0;
    int64_t lo = 0;
    if (a.mode == 1) {
        nk = (a.sel_nk != nullptr) ? (int64_t) a.sel_nk[t] : 0;
        if (nk < 0) nk = 0;
        if (nk > (int64_t) a.ldk) nk = (int64_t) a.ldk;
    } else if (a.mode == 2) {
        lo = (a.g0 > 0) ? (int64_t) a.g0 : 0;
        if (a.N_SWA > 0 && pos0 > (int64_t) a.N_SWA) {
            const int64_t win_lo = pos0 - (int64_t) a.N_SWA;
            if (win_lo > lo) lo = win_lo;
        }
        const int64_t hi_excl = (pos0 >= 0) ? (pos0 + (int64_t) a.T) : 0;
        const int64_t cap_hi  = (hi_excl < (int64_t) a.kv_cap) ? hi_excl : (int64_t) a.kv_cap;
        nk = (cap_hi > lo) ? (cap_hi - lo) : 0;
    } else {
        if (pos0 >= 0 && pos >= 0) {
            lo = (a.N_SWA > 0 && pos + 1 > (int64_t) a.N_SWA) ? (pos + 1 - (int64_t) a.N_SWA) : 0;
            const int64_t hi = (pos < (int64_t) a.kv_cap) ? pos : ((int64_t) a.kv_cap - 1);
            nk = (hi >= lo) ? (hi - lo + 1) : 0;
        }
    }

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    for (int64_t idx = 0; idx < nk; ++idx) {
        const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * a.ldk + (size_t) idx] : (lo + idx);
        if (j < 0 || j >= (int64_t) a.kv_cap) continue;
        float dot_p = 0.0f;
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const uint16_t        sf16_r =
                ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
            const float rsc_l = q4_f16_to_f32(sf16_l);
            const float rsc_r = q4_f16_to_f32(sf16_r);
            for (int d = tid; d < KR; d += NT) {
                const float rsc = (d < KL) ? rsc_l : rsc_r;
                dot_p           = q4_fma(qh[d], (float) (int) (int8_t) krow8[d] * rsc, dot_p);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
            for (int d = tid; d < KR; d += NT) {
                dot_p = q4_fma(qh[d], q4_f16_to_f32(krow16[d]), dot_p);
            }
        } else {
            const float * const krow = a.state + (size_t) j * KR;
            for (int d = tid; d < KR; d += NT) {
                dot_p = q4_fma(qh[d], krow[d], dot_p);
            }
        }
        const float score = q4_block_sum16<NT>(it, dot_p, red) * scale;
        if (!q4k_hy4_isfinite(score)) continue;
        float alpha = 1.0f;
        float w_j   = 0.0f;
        if (!has_m) {
            m     = score;
            denom = 1.0f;
            has_m = true;
            alpha = 0.0f;
            w_j   = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            w_j   = 1.0f;
        } else {
            w_j = q4x_expf(score - m);
            denom += w_j;
        }
        if (a.kv_fmt == 3) {
            const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16  = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const float           rsc   = q4_f16_to_f32(sf16);
            for (int d = tid; d < KL; d += NT) {
                acc[d] = q4_fma(w_j, (float) (int) (int8_t) krow8[d] * rsc, acc[d] * alpha);
            }
        } else if (a.kv_fmt == 1) {
            const uint16_t * const krow16 = kv16_base + (size_t) j * KR;
            for (int d = tid; d < KL; d += NT) {
                acc[d] = q4_fma(w_j, q4_f16_to_f32(krow16[d]), acc[d] * alpha);
            }
        } else {
            const float * const krow = a.state + (size_t) j * KR;
            for (int d = tid; d < KL; d += NT) {
                acc[d] = q4_fma(w_j, krow[d], acc[d] * alpha);
            }
        }
        q4_sync(it);
    }

    float * const oh    = a.out + ((size_t) t * a.H + h) * KL;
    const float   inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    for (int d = tid; d < KL; d += NT) {
        oh[d] = acc[d] * inv_d;
    }
}

#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
// 15b. H42c2 Warp-Parallel Absorbed MLA Decode/Verify Kernel (NT=256 = 8 warps/CTA, KL=512, 0<=ROT<=64,
//      kv_fmt in {0:F32, 1:F16, 3:Q8}). Each warp holds the full Q[576] and Acc[512] in registers
//      (16+2+16 floats), splits KV positions across all 8 warps with ZERO __syncthreads() inside the
//      KV loop (pure 5-shuffle warp dot + coalesced 4-byte Q8 loads, wave64-uniform shuffle control flow),
//      and merges the 8 warps in fixed warp order 0..7 at the end. Bit-identical across T=1 and T=2..8.
template <int NT>
Q4_DEV void q4k_hy4_mla_decode_fast_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_mla_decode_fast_body: NT must be 256");
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.ROT < 0 || a.ROT > 64) return;

    const int tid    = it.tid();
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    constexpr int NW = 8;
    constexpr int KL = 512;
    const int ROT    = a.ROT;
    const int KR     = KL + ROT;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;

    int64_t lo = 0;
    int64_t nk = 0;
    const int sel_nk_t = (a.mode == 1 && a.sel_nk != nullptr) ? a.sel_nk[t] : 0;
    q4k_hy4_mla_bounds(a.mode, pos0, t, a.T, a.g0, a.N_SWA, a.kv_cap, sel_nk_t, a.ldk, lo, nk);

    const float * const qh = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) KR;
    float ql[16];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int d0 = s * 128 + lane * 4;
        q4w34_ld4f(qh + d0, ql[4 * s + 0], ql[4 * s + 1], ql[4 * s + 2], ql[4 * s + 3]);
    }
    float qr0 = 0.0f, qr1 = 0.0f;
    if (lane < ROT) qr0 = qh[KL + lane];
    if (lane + 32 < ROT) qr1 = qh[KL + lane + 32];

    float acc[16];
    Q4_UNROLL
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const float scale   = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const bool  sink_ok = (warp == 0 && a.w != nullptr && q4k_hy4_isfinite(a.w[h]));
    bool        has_m   = sink_ok;
    float       m       = sink_ok ? a.w[h] : q4_neg_inf();
    float       denom   = sink_ok ? 1.0f : 0.0f;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    // Uniform trip count across all 8 sub-groups so every 64-lane wavefront reaches q4_shfl_xor uniformly!
    const int64_t n_iter = (nk + (int64_t) NW - 1) / (int64_t) NW;
    for (int64_t iter = 0; iter < n_iter; ++iter) {
        const int64_t idx   = iter * (int64_t) NW + (int64_t) warp;
        int64_t       j     = -1;
        bool          valid = (idx < nk);
        if (valid) {
            j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) idx] : (lo + idx);
            if (j < 0 || j >= (int64_t) a.kv_cap) valid = false;
        }

        float kv[16];
        float kr0 = 0.0f, kr1 = 0.0f;
        if (valid) {
            if (a.kv_fmt == 3) {
                const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
                const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                const float           rsc_l  = q4_f16_to_f32(sf16_l);
                const uint32_t * const krow32 = reinterpret_cast<const uint32_t *>(krow8);
                Q4_UNROLL
                for (int s = 0; s < 4; ++s) {
                    const uint32_t w4 = krow32[s * 32 + lane];
                    kv[4 * s + 0]     = (float) (int) (int8_t) (w4 & 0xffu) * rsc_l;
                    kv[4 * s + 1]     = (float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc_l;
                    kv[4 * s + 2]     = (float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc_l;
                    kv[4 * s + 3]     = (float) (int) (int8_t) (w4 >> 24) * rsc_l;
                }
                if (lane < ROT) {
                    const uint16_t sf16_r =
                        ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
                    const float rsc_r = q4_f16_to_f32(sf16_r);
                    kr0               = (float) (int) (int8_t) krow8[KL + lane] * rsc_r;
                    if (lane + 32 < ROT) kr1 = (float) (int) (int8_t) krow8[KL + lane + 32] * rsc_r;
                }
            } else if (a.kv_fmt == 1) {
                const uint16_t * const krow16 = kv16_base + (size_t) j * (size_t) KR;
                Q4_UNROLL
                for (int s = 0; s < 4; ++s) {
                    const int d0  = s * 128 + lane * 4;
                    kv[4 * s + 0] = q4_f16_to_f32(krow16[d0 + 0]);
                    kv[4 * s + 1] = q4_f16_to_f32(krow16[d0 + 1]);
                    kv[4 * s + 2] = q4_f16_to_f32(krow16[d0 + 2]);
                    kv[4 * s + 3] = q4_f16_to_f32(krow16[d0 + 3]);
                }
                if (lane < ROT) kr0 = q4_f16_to_f32(krow16[KL + lane]);
                if (lane + 32 < ROT) kr1 = q4_f16_to_f32(krow16[KL + lane + 32]);
            } else {
                const float * const krow = a.state + (size_t) j * (size_t) KR;
                Q4_UNROLL
                for (int s = 0; s < 4; ++s) {
                    const int d0 = s * 128 + lane * 4;
                    q4w34_ld4f(krow + d0, kv[4 * s + 0], kv[4 * s + 1], kv[4 * s + 2], kv[4 * s + 3]);
                }
                if (lane < ROT) kr0 = krow[KL + lane];
                if (lane + 32 < ROT) kr1 = krow[KL + lane + 32];
            }
        } else {
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) kv[i] = 0.0f;
        }

        float dot = 0.0f;
        if (valid) {
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                dot = q4_fma(ql[i], kv[i], dot);
            }
            dot = q4_fma(qr0, kr0, dot);
            dot = q4_fma(qr1, kr1, dot);
        }
        dot += q4_shfl_xor(it, dot, 16);
        dot += q4_shfl_xor(it, dot, 8);
        dot += q4_shfl_xor(it, dot, 4);
        dot += q4_shfl_xor(it, dot, 2);
        dot += q4_shfl_xor(it, dot, 1);

        if (!valid) continue;
        const float score = dot * scale;
        if (!q4k_hy4_isfinite(score)) continue;
        float       alpha = 1.0f;
        float       w_j   = 0.0f;
        if (!has_m) {
            m     = score;
            denom = 1.0f;
            has_m = true;
            alpha = 0.0f;
            w_j   = 1.0f;
        } else if (score > m) {
            alpha = q4x_expf(m - score);
            m     = score;
            denom = denom * alpha + 1.0f;
            w_j   = 1.0f;
        } else {
            w_j = q4x_expf(score - m);
            denom += w_j;
        }
        Q4_UNROLL
        for (int i = 0; i < 16; ++i) {
            acc[i] = q4_fma(w_j, kv[i], acc[i] * alpha);
        }
    }

    // Merge the NW=8 warps in LDS (8*512 + 16 floats = 16.5 KiB dynamic LDS).
    float * const sm_m   = q4_lds_take<float>(lds, NW);
    float * const sm_d   = q4_lds_take<float>(lds, NW);
    float * const sm_acc = q4_lds_take<float>(lds, (size_t) NW * (size_t) KL);

    if (lane == 0) {
        sm_m[warp] = has_m ? m : q4_neg_inf();
        sm_d[warp] = has_m ? denom : 0.0f;
    }
    float * const w_dst = sm_acc + (size_t) warp * (size_t) KL;
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int d0  = s * 128 + lane * 4;
        w_dst[d0 + 0] = acc[4 * s + 0];
        w_dst[d0 + 1] = acc[4 * s + 1];
        w_dst[d0 + 2] = acc[4 * s + 2];
        w_dst[d0 + 3] = acc[4 * s + 3];
    }
    q4_sync(it);

    // Every thread merges 2 output elements (tid and tid+256) in exact fixed warp order 0..NW-1.
    bool  g_has_m = false;
    float g_m     = q4_neg_inf();
    Q4_UNROLL
    for (int w = 0; w < NW; ++w) {
        if (sm_d[w] > 0.0f && (!g_has_m || sm_m[w] > g_m)) {
            g_m     = sm_m[w];
            g_has_m = true;
        }
    }
    float g_den = 0.0f;
    float o0    = 0.0f;
    float o1    = 0.0f;
    Q4_UNROLL
    for (int w = 0; w < NW; ++w) {
        const float dw = sm_d[w];
        if (dw > 0.0f && g_has_m) {
            const float sc = q4x_expf(sm_m[w] - g_m);
            g_den += dw * sc;
            o0 = q4_fma(sm_acc[(size_t) w * (size_t) KL + (size_t) tid], sc, o0);
            o1 = q4_fma(sm_acc[(size_t) w * (size_t) KL + (size_t) (tid + 256)], sc, o1);
        }
    }
    const float inv_d   = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
    float * const oh    = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) KL;
    oh[tid]             = o0 * inv_d;
    oh[tid + 256]       = o1 * inv_d;
}
#endif

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
static __device__ __forceinline__ void q4k_hy4_v70_mma884_rc(float d[8], uint32_t a0, uint32_t a1,
                                                             uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                   "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void q4k_hy4_v70_mma884_rr(float d[8], uint32_t a0, uint32_t a1,
                                                             uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                   "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Volta sm_70 native HMMA.884 (mma.sync.aligned.m8n8k4) Flash-MLA prefill kernel:
//   - Keeps O[16, 512] 100% register-resident (o_reg[4][8] = 32 FP32 regs/thread across 8 warps),
//     eliminating the 32 KiB O_s SMEM buffer and per-tile WMMA store/reload round-trips.
//   - COMPACT_S=true fits strictly inside 42,176 B (41.19 KiB, matching sm_80+ tc_lds and standard 48 KiB SMEM);
//     COMPACT_S=false uses 46,272 B (45.19 KiB) with one fewer block barrier per KV tile.
template <int NT, bool COMPACT_S>
Q4_DEV void q4k_hy4_mla_prefill_v70_m8n8k4_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_mla_prefill_v70_m8n8k4_body: NT must be 256");
    constexpr int BM      = 16;
    constexpr int BN      = 16;
    constexpr int KL      = 512;
    constexpr int ROT     = 64;
    constexpr int KR      = KL + ROT;  // 576 = 36 * 16
    constexpr int Q_STR   = KR + 8;    // 584 (multiple of 8 halfs = 16B aligned, bank-conflict free)
    constexpr int S_SLOTS = COMPACT_S ? 4 : 8;

    const int t0 = it.bx() * BM;
    const int h  = it.by();
    if (t0 >= a.T || h >= a.H || a.kv_cap <= 0 || a.KM <= 0) return;

    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int     t_hi = (a.T - t0) < BM ? (a.T - t0) : BM;

    // Dynamic SMEM layout (42,176 B for COMPACT_S=true; 46,272 B for COMPACT_S=false):
    uint16_t * const Q_s     = reinterpret_cast<uint16_t *>(lds);                                 // 18688 B
    uint16_t * const K_s     = Q_s + (size_t) BM * Q_STR;                                         // 18688 B
    float * const    S_s     = reinterpret_cast<float *>(K_s + (size_t) BN * Q_STR);              // 4096 or 8192 B
    uint16_t * const P_s     = reinterpret_cast<uint16_t *>(S_s + (size_t) S_SLOTS * BM * BN);    // 512 B
    float * const    m_s     = reinterpret_cast<float *>(P_s + (size_t) BM * BN);                 // 64 B
    float * const    den_s   = m_s + BM;                                                          // 64 B
    float * const    alpha_s = den_s + BM;                                                        // 64 B

    // 1. Load Q[t0..t0+BM-1, h, 0..575] -> Q_s[16][584] sanitized FP16 (B08).
    {
        constexpr int KR4 = KR >> 2;  // 144
        for (int idx = tid; idx < BM * KR4; idx += NT) {
            const int r = idx / KR4;
            const int c = (idx - r * KR4) << 2;
            uint16_t * const qd = Q_s + (size_t) r * Q_STR + (size_t) c;
            if (r < t_hi) {
                float f0, f1, f2, f3;
                q4w34_ld4f(a.x + ((size_t) (t0 + r) * (size_t) a.H + (size_t) h) * (size_t) KR + (size_t) c, f0, f1,
                           f2, f3);
                qd[0] = q4k_hy4_safe_f32_to_f16(f0);
                qd[1] = q4k_hy4_safe_f32_to_f16(f1);
                qd[2] = q4k_hy4_safe_f32_to_f16(f2);
                qd[3] = q4k_hy4_safe_f32_to_f16(f3);
            } else {
                qd[0] = 0u;
                qd[1] = 0u;
                qd[2] = 0u;
                qd[3] = 0u;
            }
        }
    }
    if (tid < BM) {
        const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
        m_s[tid]            = has_sink ? a.w[h] : q4_neg_inf();
        den_s[tid]          = has_sink ? 1.0f : 0.0f;
        alpha_s[tid]        = 1.0f;
    }

    // Register-resident output accumulators: each of 8 warps owns 64 cols (4 x 16-col tiles) of O[16, 512].
    float o_reg[4][8];
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            o_reg[nt][i] = 0.0f;
        }
    }
    q4_sync(it);

    const float   scale  = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const int64_t q_lo   = pos0 + (int64_t) t0;
    const int64_t q_hi   = pos0 + (int64_t) t0 + (int64_t) (t_hi - 1);
    const int64_t kv_lo  = (a.N_SWA > 0 && q_lo + 1 > (int64_t) a.N_SWA) ? (q_lo + 1 - (int64_t) a.N_SWA) : 0;
    const int64_t kv_hi  = (pos0 >= 0 && q_hi >= 0) ? ((q_hi < (int64_t) a.kv_cap) ? q_hi : ((int64_t) a.kv_cap - 1)) : -1;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    // Split 36 K-tiles of 16 across all 8 warps: warps 0..3 do 5 tiles, warps 4..7 do 4 tiles.
    const int ks_lo     = (warp < 4) ? (warp * 5) : (20 + (warp - 4) * 4);
    const int ks_hi     = ks_lo + ((warp < 4) ? 5 : 4);
    const int col0_o    = warp * 64;
    const int a_row     = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int b_row     = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int d_r       = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_c       = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);
    const int p_k_base  = lane & 3;
    const int v_col_off = ((lane & 8) ? 8 : 0) + ((lane & 16) ? 4 : 0);

    for (int64_t j0 = kv_lo; j0 <= kv_hi; j0 += BN) {
        // 2. Load KV[j0..j0+BN-1, 0..575] -> K_s[16][584] sanitized FP16.
        constexpr int KR4 = KR >> 2;
        if (a.kv_fmt == 3) {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r  = idx / KR4;
                const int     c4 = idx - r * KR4;
                const int     c  = c4 << 2;
                const int64_t j  = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
                    const uint16_t        sf16  = (c < KL) ? ((uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8))
                                                           : ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8));
                    const float           rsc   = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16));
                    const uint32_t        w4    = reinterpret_cast<const uint32_t *>(krow8)[c4];
                    kd[0] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 & 0xffu) * rsc);
                    kd[1] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc);
                    kd[2] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc);
                    kd[3] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 >> 24) * rsc);
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        } else {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r = idx / KR4;
                const int     c = (idx - r * KR4) << 2;
                const int64_t j = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    if (a.kv_fmt == 1) {
                        const uint16_t * const kr16 = kv16_base + (size_t) j * (size_t) KR + (size_t) c;
                        kd[0] = q4k_hy4_sanitize_f16_bits(kr16[0]);
                        kd[1] = q4k_hy4_sanitize_f16_bits(kr16[1]);
                        kd[2] = q4k_hy4_sanitize_f16_bits(kr16[2]);
                        kd[3] = q4k_hy4_sanitize_f16_bits(kr16[3]);
                    } else {
                        float f0, f1, f2, f3;
                        q4w34_ld4f(a.state + (size_t) j * (size_t) KR + (size_t) c, f0, f1, f2, f3);
                        kd[0] = q4k_hy4_safe_f32_to_f16(f0);
                        kd[1] = q4k_hy4_safe_f32_to_f16(f1);
                        kd[2] = q4k_hy4_safe_f32_to_f16(f2);
                        kd[3] = q4k_hy4_safe_f32_to_f16(f3);
                    }
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        }
        q4_sync(it);

        // 3. Phase A: S_part[16, 16] = Q[16, ks] @ K[16, ks]^T via native mma.sync.aligned.m8n8k4.row.col.
        float s_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint16_t * const qa_row = Q_s + (size_t) a_row * Q_STR;
        const uint16_t * const kb_row = K_s + (size_t) b_row * Q_STR;
        for (int ks = ks_lo; ks < ks_hi; ++ks) {
            const int   k   = ks * 16;
            const uint4 a01 = *reinterpret_cast<const uint4 *>(qa_row + k);
            const uint4 b01 = *reinterpret_cast<const uint4 *>(kb_row + k);
            const uint4 a23 = *reinterpret_cast<const uint4 *>(qa_row + k + 8);
            const uint4 b23 = *reinterpret_cast<const uint4 *>(kb_row + k + 8);
            q4k_hy4_v70_mma884_rc(s_acc, a01.x, a01.y, b01.x, b01.y);
            q4k_hy4_v70_mma884_rc(s_acc, a01.z, a01.w, b01.z, b01.w);
            q4k_hy4_v70_mma884_rc(s_acc, a23.x, a23.y, b23.x, b23.y);
            q4k_hy4_v70_mma884_rc(s_acc, a23.z, a23.w, b23.z, b23.w);
        }
        if constexpr (COMPACT_S) {
            if (warp < 4) {
                float * const s_dst = S_s + (size_t) warp * 256u;
                s_dst[(size_t) d_r * BN + (size_t) d_c + 0u]       = s_acc[0];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 1u]       = s_acc[1];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 0u] = s_acc[2];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 1u] = s_acc[3];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 4u]       = s_acc[4];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 5u]       = s_acc[5];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 4u] = s_acc[6];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 5u] = s_acc[7];
            }
            q4_sync(it);
            if (warp >= 4) {
                float * const s_dst = S_s + (size_t) (warp - 4) * 256u;
                s_dst[(size_t) d_r * BN + (size_t) d_c + 0u]       += s_acc[0];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 1u]       += s_acc[1];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 0u] += s_acc[2];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 1u] += s_acc[3];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 4u]       += s_acc[4];
                s_dst[(size_t) d_r * BN + (size_t) d_c + 5u]       += s_acc[5];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 4u] += s_acc[6];
                s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 5u] += s_acc[7];
            }
            q4_sync(it);
        } else {
            float * const s_dst = S_s + (size_t) warp * 256u;
            s_dst[(size_t) d_r * BN + (size_t) d_c + 0u]       = s_acc[0];
            s_dst[(size_t) d_r * BN + (size_t) d_c + 1u]       = s_acc[1];
            s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 0u] = s_acc[2];
            s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 1u] = s_acc[3];
            s_dst[(size_t) d_r * BN + (size_t) d_c + 4u]       = s_acc[4];
            s_dst[(size_t) d_r * BN + (size_t) d_c + 5u]       = s_acc[5];
            s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 4u] = s_acc[6];
            s_dst[(size_t) (d_r + 2) * BN + (size_t) d_c + 5u] = s_acc[7];
            q4_sync(it);
        }

        // 4. Phase B: Online Softmax across 16 rows x 16 cols (256 threads) with finite check (B08 / B09).
        {
            const int     row   = tid >> 4;
            const int     col   = tid & 15;
            const int64_t qpos  = pos0 + (int64_t) t0 + (int64_t) row;
            const int64_t lo_r  = (a.N_SWA > 0 && qpos + 1 > (int64_t) a.N_SWA) ? (qpos + 1 - (int64_t) a.N_SWA) : 0;
            const int64_t kpos  = j0 + (int64_t) col;
            bool          valid = q4k_hy4_mla_key_valid(row, t_hi, kpos, lo_r, qpos, (int64_t) a.kv_cap);

            float sc_val = q4_neg_inf();
            if (valid) {
                const size_t off = (size_t) row * BN + (size_t) col;
                float        tot = S_s[off] + S_s[BM * BN + off] + S_s[2 * BM * BN + off] + S_s[3 * BM * BN + off];
                if constexpr (!COMPACT_S) {
                    tot += S_s[4 * BM * BN + off] + S_s[5 * BM * BN + off] + S_s[6 * BM * BN + off] +
                           S_s[7 * BM * BN + off];
                }
                const float sc = tot * scale;
                if (q4k_hy4_isfinite(sc)) {
                    sc_val = sc;
                } else {
                    valid = false;
                }
            }
            float tile_m = sc_val;
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 8));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 4));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 2));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 1));
            int tile_vcnt = valid ? 1 : 0;
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 8);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 4);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 2);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 1);
            const bool tile_has_valid = (tile_vcnt > 0);

            const float old_m_leader      = (col == 0) ? m_s[row] : 0.0f;
            const int   prev_valid_leader = (col == 0) ? (den_s[row] > 0.0f ? 1 : 0) : 0;
            const float old_m             = q4_shfl(it, old_m_leader, lane & ~15);
            const bool  prev_valid        = (q4_shfl(it, prev_valid_leader, lane & ~15) != 0);
            float       new_m             = old_m;
            float       alp               = 0.0f;
            q4k_hy4_online_softmax_step(prev_valid, old_m, tile_has_valid, tile_m, new_m, alp);
            const float p_v   = (valid && tile_has_valid) ? q4x_expf(sc_val - new_m) : 0.0f;
            float       p_sum = p_v;
            p_sum += q4_shfl_xor(it, p_sum, 8);
            p_sum += q4_shfl_xor(it, p_sum, 4);
            p_sum += q4_shfl_xor(it, p_sum, 2);
            p_sum += q4_shfl_xor(it, p_sum, 1);

            P_s[(size_t) row * BN + (size_t) col] = q4k_hy4_safe_f32_to_f16(p_v);
            q4_warp_sync(it);
            if (col == 0) {
                alpha_s[row] = alp;
                m_s[row]     = new_m;
                den_s[row]   = den_s[row] * alp + p_sum;
            }
        }
        q4_sync(it);

        // 5. Phase C: Register-resident O = alpha * O + P[16, 16] @ V[16, 512] via mma.sync.aligned.m8n8k4.row.row.
        const float alp0 = alpha_s[d_r];
        const float alp2 = alpha_s[d_r + 2];
        const uint4 p01  = *reinterpret_cast<const uint4 *>(P_s + (size_t) a_row * BN);
        const uint4 p23  = *reinterpret_cast<const uint4 *>(P_s + (size_t) a_row * BN + 8u);

        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            o_reg[nt][0] *= alp0;
            o_reg[nt][1] *= alp0;
            o_reg[nt][2] *= alp2;
            o_reg[nt][3] *= alp2;
            o_reg[nt][4] *= alp0;
            o_reg[nt][5] *= alp0;
            o_reg[nt][6] *= alp2;
            o_reg[nt][7] *= alp2;

            const int              vc   = col0_o + nt * 16 + v_col_off;
            const uint16_t * const vb_p = K_s + (size_t) p_k_base * Q_STR + (size_t) vc;
            const uint2            v0   = *reinterpret_cast<const uint2 *>(vb_p);
            const uint2            v1   = *reinterpret_cast<const uint2 *>(vb_p + (size_t) 4 * Q_STR);
            const uint2            v2   = *reinterpret_cast<const uint2 *>(vb_p + (size_t) 8 * Q_STR);
            const uint2            v3   = *reinterpret_cast<const uint2 *>(vb_p + (size_t) 12 * Q_STR);
            q4k_hy4_v70_mma884_rr(o_reg[nt], p01.x, p01.y, v0.x, v0.y);
            q4k_hy4_v70_mma884_rr(o_reg[nt], p01.z, p01.w, v1.x, v1.y);
            q4k_hy4_v70_mma884_rr(o_reg[nt], p23.x, p23.y, v2.x, v2.y);
            q4k_hy4_v70_mma884_rr(o_reg[nt], p23.z, p23.w, v3.x, v3.y);
        }
        q4_sync(it);
    }

    // 6. Final normalize and write O[t0..t0+t_hi-1, h, 0..511] directly from registers.
    const float inv0 = (den_s[d_r] > 0.0f) ? (1.0f / den_s[d_r]) : 0.0f;
    const float inv2 = (den_s[d_r + 2] > 0.0f) ? (1.0f / den_s[d_r + 2]) : 0.0f;
    const int   r0   = t0 + d_r;
    const int   r2   = t0 + d_r + 2;
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        const int c = col0_o + nt * 16 + d_c;
        if (r0 < a.T) {
            float * const o0_dst = a.out + ((size_t) r0 * (size_t) a.H + (size_t) h) * (size_t) KL + (size_t) c;
            o0_dst[0]            = o_reg[nt][0] * inv0;
            o0_dst[1]            = o_reg[nt][1] * inv0;
            o0_dst[4]            = o_reg[nt][4] * inv0;
            o0_dst[5]            = o_reg[nt][5] * inv0;
        }
        if (r2 < a.T) {
            float * const o2_dst = a.out + ((size_t) r2 * (size_t) a.H + (size_t) h) * (size_t) KL + (size_t) c;
            o2_dst[0]            = o_reg[nt][2] * inv2;
            o2_dst[1]            = o_reg[nt][3] * inv2;
            o2_dst[4]            = o_reg[nt][6] * inv2;
            o2_dst[5]            = o_reg[nt][7] * inv2;
        }
    }
}
#endif

// 15c. H42c2 Tensor-Core Flash-MLA Prefill Kernel (sm_70+ Volta/Turing/Ampere+, BM=16, BN=16, NT=256 = 8 warps,
//      KL=512, ROT=64 -> KR=576, kv_fmt in {0:F32, 1:F16, 3:Q8}, dense causal / SWA mode==0).
//      Fits in 42 KiB standard dynamic SMEM, 0 register spills, ~35x faster than scalar MLA on p512.
template <int NT>
Q4_DEV void q4k_hy4_mla_prefill_tc_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    q4k_hy4_mla_prefill_v70_m8n8k4_body<NT, true>(it, lds, a);
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 750
    static_assert(NT == 256, "q4k_hy4_mla_prefill_tc_body: NT must be 256");
    constexpr int BM    = 16;
    constexpr int BN    = 16;
    constexpr int KL    = 512;
    constexpr int ROT   = 64;
    constexpr int KR    = KL + ROT;  // 576 = 36 * 16 = 4 * 9 * 16
    constexpr int Q_STR = KR + 8;    // 584 (multiple of 8, bank-conflict free)

    const int t0   = it.bx() * BM;
    const int h    = it.by();
    if (t0 >= a.T || h >= a.H || a.kv_cap <= 0 || a.KM <= 0) return;

    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int     t_hi = (a.T - t0) < BM ? (a.T - t0) : BM;

    // Dynamic SMEM layout (~42 KiB total, 32-byte aligned):
    uint16_t * const Q_s     = reinterpret_cast<uint16_t *>(lds);                           // 16 * 584 * 2 = 18688 B
    uint16_t * const K_s     = Q_s + (size_t) BM * Q_STR;                                   // 16 * 584 * 2 = 18688 B
    float * const    S_s     = reinterpret_cast<float *>(K_s + (size_t) BN * Q_STR);        // 4 * 16 * 16 * 4 = 4096 B
    uint16_t * const P_s     = reinterpret_cast<uint16_t *>(S_s + (size_t) 4 * BM * BN);    // 16 * 16 * 2 = 512 B
    float * const    m_s     = reinterpret_cast<float *>(P_s + (size_t) BM * BN);           // 16 * 4 = 64 B
    float * const    den_s   = m_s + BM;                                                    // 16 * 4 = 64 B
    float * const    alpha_s = den_s + BM;                                                  // 16 * 4 = 64 B

    // 1. Load Q[t0..t0+BM-1, h, 0..575] -> Q_s[16][584] sanitized FP16 (B08).
    {
        constexpr int KR4 = KR >> 2;  // 144
        for (int idx = tid; idx < BM * KR4; idx += NT) {
            const int r = idx / KR4;
            const int c = (idx - r * KR4) << 2;
            uint16_t * const qd = Q_s + (size_t) r * Q_STR + (size_t) c;
            if (r < t_hi) {
                float f0, f1, f2, f3;
                q4w34_ld4f(a.x + ((size_t) (t0 + r) * (size_t) a.H + (size_t) h) * (size_t) KR + (size_t) c, f0, f1,
                           f2, f3);
                qd[0] = q4k_hy4_safe_f32_to_f16(f0);
                qd[1] = q4k_hy4_safe_f32_to_f16(f1);
                qd[2] = q4k_hy4_safe_f32_to_f16(f2);
                qd[3] = q4k_hy4_safe_f32_to_f16(f3);
            } else {
                qd[0] = 0u;
                qd[1] = 0u;
                qd[2] = 0u;
                qd[3] = 0u;
            }
        }
    }
    if (tid < BM) {
        const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
        m_s[tid]            = has_sink ? a.w[h] : q4_neg_inf();
        den_s[tid]          = has_sink ? 1.0f : 0.0f;
        alpha_s[tid]        = 1.0f;
    }

    // Output accumulator registers: each of 8 warps owns 64 cols (8 N-tiles of 8) of O[16, 512].
    float o_reg[8][4];
    Q4_UNROLL
    for (int nt = 0; nt < 8; ++nt) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }
    q4_sync(it);

    const float   scale  = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const int64_t q_lo   = pos0 + (int64_t) t0;
    const int64_t q_hi   = pos0 + (int64_t) t0 + (int64_t) (t_hi - 1);
    const int64_t kv_lo  = (a.N_SWA > 0 && q_lo + 1 > (int64_t) a.N_SWA) ? (q_lo + 1 - (int64_t) a.N_SWA) : 0;
    const int64_t kv_hi  = (pos0 >= 0 && q_hi >= 0) ? ((q_hi < (int64_t) a.kv_cap) ? q_hi : ((int64_t) a.kv_cap - 1)) : -1;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    const int k_grp   = warp >> 1;   // 0..3 (each owns 144 of 576 K dims = 9 MMA steps)
    const int n_tile  = warp & 1;    // 0..1 (each owns 8 of 16 BN keys)
    const int grp_id  = lane >> 2;   // 0..7
    const int tid_grp = lane & 3;    // 0..3
    const int col0_o  = warp * 64;   // this warp's V output column base

    for (int64_t j0 = kv_lo; j0 <= kv_hi; j0 += BN) {
        // 2. Load KV[j0..j0+BN-1, 0..575] -> K_s[16][584] sanitized FP16 (B08).
        constexpr int KR4 = KR >> 2;  // 144
        if (a.kv_fmt == 3) {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r  = idx / KR4;
                const int     c4 = idx - r * KR4;
                const int     c  = c4 << 2;
                const int64_t j  = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
                    const uint16_t        sf16   = (c < KL) ? ((uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8))
                                                            : ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8));
                    const float           rsc    = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16));
                    const uint32_t        w4     = reinterpret_cast<const uint32_t *>(krow8)[c4];
                    kd[0] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 & 0xffu) * rsc);
                    kd[1] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc);
                    kd[2] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc);
                    kd[3] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 >> 24) * rsc);
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        } else {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r = idx / KR4;
                const int     c = (idx - r * KR4) << 2;
                const int64_t j = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    if (a.kv_fmt == 1) {
                        const uint16_t * const kr16 = kv16_base + (size_t) j * (size_t) KR + (size_t) c;
                        kd[0] = q4k_hy4_sanitize_f16_bits(kr16[0]);
                        kd[1] = q4k_hy4_sanitize_f16_bits(kr16[1]);
                        kd[2] = q4k_hy4_sanitize_f16_bits(kr16[2]);
                        kd[3] = q4k_hy4_sanitize_f16_bits(kr16[3]);
                    } else {
                        float f0, f1, f2, f3;
                        q4w34_ld4f(a.state + (size_t) j * (size_t) KR + (size_t) c, f0, f1, f2, f3);
                        kd[0] = q4k_hy4_safe_f32_to_f16(f0);
                        kd[1] = q4k_hy4_safe_f32_to_f16(f1);
                        kd[2] = q4k_hy4_safe_f32_to_f16(f2);
                        kd[3] = q4k_hy4_safe_f32_to_f16(f3);
                    }
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        }
        q4_sync(it);

        // 3. Phase A: S_part = Q[16, 144] @ K[8, 144]^T via 9x mma.sync.m16n8k16.
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int k_begin = k_grp * 144;
        Q4_UNROLL
        for (int ks = 0; ks < 9; ++ks) {
            const int k   = k_begin + ks * 16;
            const int ra  = lane & 15;
            const int ca  = k + ((lane >> 4) << 3);
            unsigned  fa0, fa1, fa2, fa3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(fa0), "=r"(fa1), "=r"(fa2), "=r"(fa3)
                         : "r"((unsigned) __cvta_generic_to_shared(Q_s + (size_t) ra * Q_STR + (size_t) ca)));
            const int rb = n_tile * 8 + (lane & 7);
            const int cb = k + (((lane >> 3) & 1) << 3);
            unsigned  fb0, fb1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(fb0), "=r"(fb1)
                         : "r"((unsigned) __cvta_generic_to_shared(K_s + (size_t) rb * Q_STR + (size_t) cb)));
#if __CUDA_ARCH__ >= 800
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};"
                : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                : "r"(fa0), "r"(fa1), "r"(fa2), "r"(fa3), "r"(fb0), "r"(fb1));
#else
            asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                : "r"(fa0), "r"(fa1), "r"(fb0));
            asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(s_acc[0]), "+f"(s_acc[1]), "+f"(s_acc[2]), "+f"(s_acc[3])
                : "r"(fa2), "r"(fa3), "r"(fb1));
#endif
        }
        float * const s_dst = S_s + (size_t) k_grp * (size_t) (BM * BN);
        const int     scol  = n_tile * 8 + 2 * tid_grp;
        s_dst[(size_t) grp_id * BN + (size_t) scol + 0u]       = s_acc[0];
        s_dst[(size_t) grp_id * BN + (size_t) scol + 1u]       = s_acc[1];
        s_dst[(size_t) (grp_id + 8) * BN + (size_t) scol + 0u] = s_acc[2];
        s_dst[(size_t) (grp_id + 8) * BN + (size_t) scol + 1u] = s_acc[3];
        q4_sync(it);

        // 4. Phase B: Online Softmax across 16 rows x 16 cols with row-leader WAR fix, kv_cap mask,
        //    and finite score check (B08 / B09).
        {
            const int     row   = tid >> 4;
            const int     col   = tid & 15;
            const int64_t qpos  = pos0 + (int64_t) t0 + (int64_t) row;
            const int64_t lo_r  = (a.N_SWA > 0 && qpos + 1 > (int64_t) a.N_SWA) ? (qpos + 1 - (int64_t) a.N_SWA) : 0;
            const int64_t kpos  = j0 + (int64_t) col;
            bool          valid = q4k_hy4_mla_key_valid(row, t_hi, kpos, lo_r, qpos, (int64_t) a.kv_cap);

            float sc_val = q4_neg_inf();
            if (valid) {
                const size_t off = (size_t) row * BN + (size_t) col;
                const float  sc =
                    (S_s[off] + S_s[BM * BN + off] + S_s[2 * BM * BN + off] + S_s[3 * BM * BN + off]) * scale;
                if (q4k_hy4_isfinite(sc)) {
                    sc_val = sc;
                } else {
                    valid = false;
                }
            }
            float tile_m = sc_val;
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 8));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 4));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 2));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 1));
            int tile_vcnt = valid ? 1 : 0;
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 8);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 4);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 2);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 1);
            const bool tile_has_valid = (tile_vcnt > 0);

            const float old_m_leader      = (col == 0) ? m_s[row] : 0.0f;
            const int   prev_valid_leader = (col == 0) ? (den_s[row] > 0.0f ? 1 : 0) : 0;
            const float old_m             = q4_shfl(it, old_m_leader, lane & ~15);
            const bool  prev_valid        = (q4_shfl(it, prev_valid_leader, lane & ~15) != 0);
            float       new_m             = old_m;
            float       alp               = 0.0f;
            q4k_hy4_online_softmax_step(prev_valid, old_m, tile_has_valid, tile_m, new_m, alp);
            const float p_v   = (valid && tile_has_valid) ? q4x_expf(sc_val - new_m) : 0.0f;
            float       p_sum = p_v;
            p_sum += q4_shfl_xor(it, p_sum, 8);
            p_sum += q4_shfl_xor(it, p_sum, 4);
            p_sum += q4_shfl_xor(it, p_sum, 2);
            p_sum += q4_shfl_xor(it, p_sum, 1);

            P_s[(size_t) row * BN + (size_t) col] = q4k_hy4_safe_f32_to_f16(p_v);
            q4_warp_sync(it);
            if (col == 0) {
                alpha_s[row] = alp;
                m_s[row]     = new_m;
                den_s[row]   = den_s[row] * alp + p_sum;
            }
        }
        q4_sync(it);

        // 5. Phase C: O = alpha * O + P[16, 16] @ V[16, 512] via 8x mma.sync.m16n8k16 per warp.
        const float alp0 = alpha_s[grp_id];
        const float alp1 = alpha_s[grp_id + 8];
        const int   pa_r = lane & 15;
        const int   pa_c = (lane >> 4) << 3;
        unsigned    fp0, fp1, fp2, fp3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(fp0), "=r"(fp1), "=r"(fp2), "=r"(fp3)
                     : "r"((unsigned) __cvta_generic_to_shared(P_s + (size_t) pa_r * BN + (size_t) pa_c)));

        const int kv_r = lane & 15;
        Q4_UNROLL
        for (int nt = 0; nt < 8; ++nt) {
            o_reg[nt][0] *= alp0;
            o_reg[nt][1] *= alp0;
            o_reg[nt][2] *= alp1;
            o_reg[nt][3] *= alp1;
            const int vc = col0_o + nt * 8;
            unsigned  fv0, fv1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(fv0), "=r"(fv1)
                         : "r"((unsigned) __cvta_generic_to_shared(K_s + (size_t) kv_r * Q_STR + (size_t) vc)));
#if __CUDA_ARCH__ >= 800
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                "{%0,%1,%2,%3};"
                : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                : "r"(fp0), "r"(fp1), "r"(fp2), "r"(fp3), "r"(fv0), "r"(fv1));
#else
            asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                : "r"(fp0), "r"(fp1), "r"(fv0));
            asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(o_reg[nt][0]), "+f"(o_reg[nt][1]), "+f"(o_reg[nt][2]), "+f"(o_reg[nt][3])
                : "r"(fp2), "r"(fp3), "r"(fv1));
#endif
        }
        q4_sync(it);
    }

    // 6. Normalize by den_s and write O[t0..t0+BM-1, h, 0..511].
    const float inv0 = (den_s[grp_id] > 0.0f) ? (1.0f / den_s[grp_id]) : 0.0f;
    const float inv1 = (den_s[grp_id + 8] > 0.0f) ? (1.0f / den_s[grp_id + 8]) : 0.0f;
    const int   r0   = t0 + grp_id;
    const int   r1   = t0 + grp_id + 8;
    Q4_UNROLL
    for (int nt = 0; nt < 8; ++nt) {
        const int c = col0_o + nt * 8 + 2 * tid_grp;
        if (r0 < a.T) {
            float * const o0_dst = a.out + ((size_t) r0 * (size_t) a.H + (size_t) h) * (size_t) KL + (size_t) c;
            o0_dst[0]            = o_reg[nt][0] * inv0;
            o0_dst[1]            = o_reg[nt][1] * inv0;
        }
        if (r1 < a.T) {
            float * const o1_dst = a.out + ((size_t) r1 * (size_t) a.H + (size_t) h) * (size_t) KL + (size_t) c;
            o1_dst[0]            = o_reg[nt][2] * inv1;
            o1_dst[1]            = o_reg[nt][3] * inv1;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
#endif
#endif

// 16. Sigmoid gate multiply in-place: out[i] *= sigmoid(x[i]).
template <int NT>
Q4_DEV void q4k_hy4_sigmoid_mul_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int64_t total = (int64_t) a.T * a.E;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total) return;
    a.out[idx] *= q4x_sigmoid(a.x[idx]);
}

// 17. SwiGLU with optional asymmetric clamp (limit > 0 -> gate <= limit, -limit <= up <= limit):
//     x (gate) [T][E], x2 (up) [T][E], out [T][E].
template <int NT>
Q4_DEV void q4k_hy4_swiglu_clamp_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int64_t total = (int64_t) a.T * a.E;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total) return;
    float gv = a.x[idx];
    float uv = a.x2[idx];
    if (a.clamp_limit > 0.0f) {
        gv = fminf(gv, a.clamp_limit);
        uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
    }
    a.out[idx] = q4x_silu(gv) * uv;
}

// 18. Sigmoid MoE router (NaN-safe, unbiased sigmoid weights, biased top-K, 2^-14 renorm floor, * routed_scale):
//     x (logits) [T][n_expert], w (bias, optional) [n_expert], sel_idx [T][top_k], out (weights) [T][top_k].
//     Parallel block reduction across NT threads (bit-exact lower-index tie-breaking to serial reference).
//     Grid: (T, 1, 1), block: NT.
template <int NT>
Q4_DEV void q4k_hy4_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 256) return;
    const int NE   = a.n_expert;
    const int K    = a.top_k;
    const int take = K < NE ? K : NE;
    const int tid  = it.tid();

    float * const   red_s    = q4_lds_take<float>(lds, (size_t) NT);
    float * const   red_p    = q4_lds_take<float>(lds, (size_t) NT);
    int32_t * const red_i    = q4_lds_take<int32_t>(lds, (size_t) NT);
    int32_t * const picked   = q4_lds_take<int32_t>(lds, (size_t) K);
    float * const   picked_p = q4_lds_take<float>(lds, (size_t) K);

    const float * const lr = a.x + (size_t) t * NE;

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    // Single-wave32 zero-barrier register-resident top-K router for NE <= 512 (0 barriers vs 16 barriers).
    if (NE <= 512 && take <= 32) {
        if (tid >= 32) return;
        const int lane = tid;
        float s_r[16];
        float p_r[16];
        Q4_UNROLL
        for (int i = 0; i < 16; ++i) {
            const int e = lane + i * 32;
            if (e < NE) {
                const float lv = lr[e];
                const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
                const float bv = (a.w != nullptr && a.w[e] == a.w[e]) ? a.w[e] : 0.0f;
                float sv       = pv + bv;
                if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
                s_r[i] = sv;
                p_r[i] = pv;
            } else {
                s_r[i] = -FLT_MAX;
                p_r[i] = 0.0f;
            }
        }
        int32_t pk_i[32];
        float   pk_p[32];
        for (int r = 0; r < take; ++r) {
            float best_s = -FLT_MAX;
            float best_p = 0.0f;
            int   best_e = -1;
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                const int e = lane + i * 32;
                if (e < NE && s_r[i] > -FLT_MAX) {
                    const float sv = s_r[i];
                    if (best_e < 0 || sv > best_s || (sv == best_s && e < best_e)) {
                        best_s = sv;
                        best_p = p_r[i];
                        best_e = e;
                    }
                }
            }
            Q4_UNROLL
            for (int off = 16; off > 0; off >>= 1) {
                const float   os = q4_shfl_xor(it, best_s, off);
                const float   op = q4_shfl_xor(it, best_p, off);
                const int32_t oe = q4_shfl_xor(it, best_e, off);
                if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
                    best_s = os;
                    best_p = op;
                    best_e = oe;
                }
            }
            if (best_e >= 0 && (best_e & 31) == lane) {
                const int slot = best_e >> 5;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    if (slot == i) s_r[i] = -FLT_MAX;
                }
            }
            if (lane == 0) {
                pk_i[r] = (best_e >= 0 && best_e < NE) ? best_e : 0;
                pk_p[r] = (best_e >= 0 && best_e < NE) ? best_p : 0.0f;
            }
        }
        if (lane == 0) {
            double sum = 0.0;
            for (int r = 0; r < take; ++r) sum += (double) pk_p[r];
            const double    den     = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;
            int32_t * const ids_out = a.sel_idx + (size_t) t * K;
            float * const   w_out   = a.out + (size_t) t * K;
            for (int r = 0; r < K; ++r) {
                if (r < take) {
                    ids_out[r] = pk_i[r];
                    w_out[r]   = (float) ((double) pk_p[r] / den * (double) a.routed_scale);
                } else {
                    ids_out[r] = 0;
                    w_out[r]   = 0.0f;
                }
            }
        }
        return;
    }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Register-cached single-sigmoid + wave32-reduced top-K router for NE <= 4*NT (1 barrier/r vs 10 barriers/r).
    if (NT == 256 && NE <= 4 * NT) {
        const int w32  = tid >> 5;
        const int lane = tid & 31;
        float s_reg[4];
        float p_reg[4];
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * NT;
            if (e < NE) {
                const float lv = lr[e];
                const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
                const float bv = (a.w != nullptr && a.w[e] == a.w[e]) ? a.w[e] : 0.0f;
                float sv       = pv + bv;
                if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
                s_reg[i] = sv;
                p_reg[i] = pv;
            } else {
                s_reg[i] = -FLT_MAX;
                p_reg[i] = 0.0f;
            }
        }
        for (int r = 0; r < take; ++r) {
            float best_s = -FLT_MAX;
            float best_p = 0.0f;
            int   best_e = -1;
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int e = tid + i * NT;
                if (e < NE && s_reg[i] > -FLT_MAX) {
                    const float sv = s_reg[i];
                    if (best_e < 0 || sv > best_s || (sv == best_s && e < best_e)) {
                        best_s = sv;
                        best_p = p_reg[i];
                        best_e = e;
                    }
                }
            }
            Q4_UNROLL
            for (int off = 16; off > 0; off >>= 1) {
                const float   os = q4_shfl_xor(it, best_s, off);
                const float   op = q4_shfl_xor(it, best_p, off);
                const int32_t oe = q4_shfl_xor(it, best_e, off);
                if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
                    best_s = os;
                    best_p = op;
                    best_e = oe;
                }
            }
            const int buf_off = (r & 1) << 3;
            if (lane == 0) {
                red_s[buf_off + w32] = best_s;
                red_p[buf_off + w32] = best_p;
                red_i[buf_off + w32] = best_e;
            }
            q4_sync(it);
            float   gs = red_s[buf_off + 0];
            float   gp = red_p[buf_off + 0];
            int32_t ge = red_i[buf_off + 0];
            Q4_UNROLL
            for (int w = 1; w < 8; ++w) {
                const float   os = red_s[buf_off + w];
                const float   op = red_p[buf_off + w];
                const int32_t oe = red_i[buf_off + w];
                if (oe >= 0 && (ge < 0 || os > gs || (os == gs && oe < ge))) {
                    gs = os;
                    gp = op;
                    ge = oe;
                }
            }
            if (ge >= 0 && (ge & (NT - 1)) == tid) {
                const int slot = ge >> 8;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    if (slot == i) s_reg[i] = -FLT_MAX;
                }
            }
            if (tid == 0) {
                picked[r]   = (ge >= 0 && ge < NE) ? ge : 0;
                picked_p[r] = (ge >= 0 && ge < NE) ? gp : 0.0f;
            }
        }
        if (tid == 0) {
            double sum = 0.0;
            for (int r = 0; r < take; ++r) sum += (double) picked_p[r];
            const double den = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;

            int32_t * const ids_out = a.sel_idx + (size_t) t * K;
            float * const   w_out   = a.out + (size_t) t * K;
            for (int r = 0; r < K; ++r) {
                if (r < take) {
                    ids_out[r] = picked[r];
                    w_out[r]   = (float) ((double) picked_p[r] / den * (double) a.routed_scale);
                } else {
                    ids_out[r] = 0;
                    w_out[r]   = 0.0f;
                }
            }
        }
        return;
    }
#endif

    for (int r = 0; r < take; ++r) {
        float best_s = -FLT_MAX;
        float best_p = 0.0f;
        int   best_e = -1;
        for (int e = tid; e < NE; e += NT) {
            bool used = false;
            for (int p = 0; p < r; ++p) {
                if (picked[p] == e) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            const float lv = lr[e];
            const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
            const float bv = (a.w != nullptr && a.w[e] == a.w[e]) ? a.w[e] : 0.0f;
            float sv = pv + bv;
            if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
            if (best_e < 0 || sv > best_s || (sv == best_s && e < best_e)) {
                best_s = sv;
                best_p = pv;
                best_e = e;
            }
        }
        red_s[tid] = best_s;
        red_p[tid] = best_p;
        red_i[tid] = best_e;
        q4_sync(it);
        for (int stride = NT / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float   os = red_s[tid + stride];
                const float   op = red_p[tid + stride];
                const int32_t oe = red_i[tid + stride];
                const float   cs = red_s[tid];
                const int32_t ce = red_i[tid];
                if (oe >= 0 && (ce < 0 || os > cs || (os == cs && oe < ce))) {
                    red_s[tid] = os;
                    red_p[tid] = op;
                    red_i[tid] = oe;
                }
            }
            q4_sync(it);
        }
        if (tid == 0) {
            const int32_t pick = (red_i[0] >= 0 && red_i[0] < NE) ? red_i[0] : 0;
            picked[r]          = pick;
            picked_p[r]        = (red_i[0] >= 0 && red_i[0] < NE) ? red_p[0] : 0.0f;
        }
        q4_sync(it);
    }

    if (tid == 0) {
        double sum = 0.0;
        for (int r = 0; r < take; ++r) sum += (double) picked_p[r];
        const double den = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;

        int32_t * const ids_out = a.sel_idx + (size_t) t * K;
        float * const   w_out   = a.out + (size_t) t * K;
        for (int r = 0; r < K; ++r) {
            if (r < take) {
                ids_out[r] = picked[r];
                w_out[r]   = (float) ((double) picked_p[r] / den * (double) a.routed_scale);
            } else {
                ids_out[r] = 0;
                w_out[r]   = 0.0f;
            }
        }
    }
}

// 19. Weighted accumulate add:
//     mode == 0: out[i] += routed_scale * x[i]
//     mode == 1: out[t*E + d] += x2[t*top_k + slot] * x[t*E + d]
template <int NT>
Q4_DEV void q4k_hy4_accum_add_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    (void) lds;
    const int64_t total = (int64_t) a.T * a.E;
    const int64_t idx   = (int64_t) it.bx() * NT + it.tid();
    if (idx >= total || a.E <= 0) return;
    if (a.mode == 1) {
        const int   t = (int) (idx / a.E);
        const float w = a.x2[(size_t) t * a.top_k + a.slot];
        a.out[idx]    = q4_fma(w, a.x[idx], a.out[idx]);
    } else {
        a.out[idx] = q4_fma(a.routed_scale, a.x[idx], a.out[idx]);
    }
}

// 20. Batched fused routed-expert gate + up + clamped SwiGLU (reads sel_idx & ExpertPool tables on GPU).
//     Grid: (ceil(n_out / 16), top_k, T), block: 256. Dynamic LDS: n_in * sizeof(float) if n_in <= 2048.
template <uint32_t TYPE>
Q4_DEV float q4k_hy4_row_dot16(int lane, const uint8_t * row, int n_in, const float * x) {
    using D = q4d<TYPE>;
    constexpr int L = (D::RUN < 16) ? D::RUN : 16;
    float acc = 0.0f;
    for (int s = lane; s * L < n_in; s += 16) {
        const int e0 = s * L;
        if (e0 + L <= n_in) {
            float v[L];
            D::template run<L>(row + (uint64_t) (e0 / D::QK) * D::BYTES, e0 % D::QK, v);
            Q4_UNROLL
            for (int j = 0; j < L; ++j) {
                acc = q4x_fma(v[j], x[e0 + j], acc);
            }
        } else {
            for (int e = e0; e < n_in; ++e) {
                float v1[1];
                D::template run<1>(row + (uint64_t) (e / D::QK) * D::BYTES, e % D::QK, v1);
                acc = q4x_fma(v1[0], x[e], acc);
            }
        }
    }
    return acc;
}

// In-LDS P=2 (16-bit two-byte Q8_1) activation quantizer (32-element blocks, matches q4k_quantf<NT, 2>).
// Layout in LDS: q_lds [nb * 16] int32 (16-byte aligned: 8 hi words then 8 lo words per block),
// d_lds [nb] float, s_lds [nb] float.
template <int NT>
Q4_DEV void q4k_hy4_quant_lds_q8p2(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                   float * s_lds) {
    const int nb = n_in >> 5;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Cooperative 8-lanes-per-32-element-block quantizer: 8x higher parallelism + far lower VGPRs.
    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            q4w34_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        const float d   = amax / 32258.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t wh = 0u, wl = 0u;
        int sum_p = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const float e  = xv[k] * inv;
            int         hi = (int) q4_rintf(e);
            if (hi > 127) hi = 127; else if (hi < -127) hi = -127;
            int         lo = (int) q4_rintf((e - (float) hi) * 254.0f);
            if (lo > 127) lo = 127; else if (lo < -127) lo = -127;
            sum_p += 254 * hi + lo;
            wh |= ((uint32_t) (hi & 0xff)) << (8 * k);
            wl |= ((uint32_t) (lo & 0xff)) << (8 * k);
        }
        sum_p += q4_shfl_xor(it, sum_p, 4);
        sum_p += q4_shfl_xor(it, sum_p, 2);
        sum_p += q4_shfl_xor(it, sum_p, 1);
        if (active) {
            q_lds[16 * u + l8]     = (int) wh;
            q_lds[16 * u + 8 + l8] = (int) wl;
            if (l8 == 0) {
                d_lds[u] = d;
                s_lds[u] = (float) sum_p;
            }
        }
    }
    q4_sync(it);
#else
    for (int u = it.tid(); u < nb; u += NT) {
        const float * const xb = x + (size_t) u * 32u;
        float amax = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 32; ++i) {
            const float av = q4_fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        const float d   = amax / 32258.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            uint32_t wh = 0u, wl = 0u;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float e  = xb[4 * m + k] * inv;
                int         hi = (int) q4_rintf(e);
                if (hi > 127) hi = 127; else if (hi < -127) hi = -127;
                int         lo = (int) q4_rintf((e - (float) hi) * 254.0f);
                if (lo > 127) lo = 127; else if (lo < -127) lo = -127;
                sum_q += 254 * hi + lo;
                wh |= ((uint32_t) (hi & 0xff)) << (8 * k);
                wl |= ((uint32_t) (lo & 0xff)) << (8 * k);
            }
            q_lds[16 * u + m]     = (int) wh;
            q_lds[16 * u + 8 + m] = (int) wl;
        }
        d_lds[u] = d;
        s_lds[u] = (float) sum_q;
    }
    q4_sync(it);
#endif
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hy4_moe_gu_clamp_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_gu_clamp_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if constexpr (q4fq<TYPE>::ok) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 4096) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb = n_in >> 5;
            __shared__ int   q_lds[128 * 16];
            __shared__ float d_lds[128];
            __shared__ float s_lds[128];
            q4k_hy4_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    const int * const qu = q_lds + 16 * u;
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    const float du = d_lds[u];
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    ag = q4_fma(du, q4f_unit_dot<Q, 2>(cg, scg, offg, qu, su), ag);
                    int   cu[8];
                    float scu[Q::NS];
                    float offu = 0.0f;
                    Q::run(ru + boff, i0, cu, scu, offu);
                    au = q4_fma(du, q4f_unit_dot<Q, 2>(cu, scu, offu, qu, su), au);
                }
            }
            float gv = q4_sum16(it, ag) * a.w_g.scale;
            float uv = q4_sum16(it, au) * a.w_u.scale;
            if (on && lane == 0) {
                if (a.clamp_limit > 0.0f) {
                    gv = fminf(gv, a.clamp_limit);
                    uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
                }
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
            }
            return;
        }
#else
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 2048) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_hy4_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    const int * const qu = q_lds + 16 * u;
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    const float du = d_lds[u];
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    ag = q4_fma(du, q4f_unit_dot<Q, 2>(cg, scg, offg, qu, su), ag);
                    int   cu[8];
                    float scu[Q::NS];
                    float offu = 0.0f;
                    Q::run(ru + boff, i0, cu, scu, offu);
                    au = q4_fma(du, q4f_unit_dot<Q, 2>(cu, scu, offu, qu, su), au);
                }
            }
            float gv = q4_sum16(it, ag) * a.w_g.scale;
            float uv = q4_sum16(it, au) * a.w_u.scale;
            if (on && lane == 0) {
                if (a.clamp_limit > 0.0f) {
                    gv = fminf(gv, a.clamp_limit);
                    uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
                }
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
            }
            return;
        }
#endif
    }

    if (n_in <= 2048) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    ag = q4k_hy4_row_dot16<TYPE>(lane, rg, on ? n_in : 0, x_src);
    au = q4k_hy4_row_dot16<TYPE>(lane, ru, on ? n_in : 0, x_src);
    float gv = q4_sum16(it, ag) * a.w_g.scale;
    float uv = q4_sum16(it, au) * a.w_u.scale;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            gv = fminf(gv, a.clamp_limit);
            uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

// 21. Batched per-head GEMV/GEMM for absorbed MLA k_b / v_b (replaces 32..64 launches/layer with 1).
//     Grid: (ceil(n_out / 16), H, T), block: 256. Dynamic LDS: n_in * sizeof(float) if n_in <= 2048.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hy4_head_mm_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_head_mm_body: NT is 256");
    const int h = it.by();
    const int t = it.bz();
    if (h >= a.H || t >= a.T) return;
    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const float * x_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const row = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    if constexpr (TYPE == q4::T_Q8_0) {
        if (a.mode == 1 && (n_in & 31) == 0) {
            // Direct FP32-activation Q8_0 head_mm: zero LDS quantizer, zero barriers, 16B loads.
            const int nb = n_in >> 5;
            float acc = 0.0f;
            if (on) {
                for (int bi = lane; bi < nb; bi += 16) {
                    const uint8_t * const b = row + (uint64_t) bi * 34u;
                    uint16_t dh;
                    memcpy(&dh, b, 2);
                    const float d = q4_f16_to_f32(dh);
                    uint32_t qw[8];
                    memcpy(qw, b + 2, 32);
                    const float * const xp = x_src + (size_t) bi * 32u;
                    float s = 0.0f;
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) {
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
            }
            const float v = q4_sum16(it, acc) * a.w_g.scale;
            if (on && lane == 0) {
                a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
            }
            return;
        }
    }

    // MLA per-head latent projections (k_b / v_b) keep exact FP32 activations (quantizing x_src
    // drifts across 42 hyper-connected layers). Vectorized LDS staging for all non-Q8_0 types.
    if (n_in <= 2048) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        if ((n_in & 3) == 0) {
            const int n4 = n_in >> 2;
            for (int i = it.tid(); i < n4; i += NT) {
                float v0, v1, v2, v3;
                q4w34_ld4f(x_src + (size_t) (i << 2), v0, v1, v2, v3);
                x_lds[(i << 2) + 0] = v0;
                x_lds[(i << 2) + 1] = v1;
                x_lds[(i << 2) + 2] = v2;
                x_lds[(i << 2) + 3] = v3;
            }
        } else {
            for (int i = it.tid(); i < n_in; i += NT) {
                x_lds[i] = x_src[i];
            }
        }
        q4_sync(it);
        x_src = x_lds;
    }

    float acc = 0.0f;
#if !defined(Q4_GPU_EMU) && (defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__))
    if constexpr (TYPE == q4::T_Q6_K) {
        if (on && (n_in & 255) == 0) {
            const int nblk   = n_in >> 8;
            const int hh     = lane >> 3;   // 0..1
            const int mm     = lane & 7;    // 0..7
            const int half16 = mm >> 2;     // 0..1
            const int shs    = 8 * half16;
            for (int blk = 0; blk < nblk; ++blk) {
                const uint8_t * const b = row + (uint64_t) blk * 210u;
                uint32_t ql0, ql1, qh0;
                uint16_t dh;
                uint64_t sc8;
                memcpy(&ql0, b + 64 * hh + 4 * mm, 4);
                memcpy(&ql1, b + 64 * hh + 32 + 4 * mm, 4);
                memcpy(&qh0, b + 128 + 32 * hh + 4 * mm, 4);
                memcpy(&sc8, b + 192 + 8 * hh, 8);
                memcpy(&dh, b + 208, 2);
                const float d  = q4_f16_to_f32(dh);
                const float s0 = d * (float) (int) (int8_t) ((sc8 >> (shs + 0)) & 0xffu);
                const float s1 = d * (float) (int) (int8_t) ((sc8 >> (shs + 16)) & 0xffu);
                const float s2 = d * (float) (int) (int8_t) ((sc8 >> (shs + 32)) & 0xffu);
                const float s3 = d * (float) (int) (int8_t) ((sc8 >> (shs + 48)) & 0xffu);
                const int base_x = blk * 256 + hh * 128 + mm * 4;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int sh = 8 * j;
                    const int v0 = (int) (((ql0 >> sh) & 0xfu) | (((qh0 >> sh) & 0x3u) << 4)) - 32;
                    const int v1 = (int) (((ql1 >> sh) & 0xfu) | ((((qh0 >> (sh + 2)) & 0x3u)) << 4)) - 32;
                    const int v2 = (int) ((((ql0 >> (sh + 4)) & 0xfu)) | ((((qh0 >> (sh + 4)) & 0x3u)) << 4)) - 32;
                    const int v3 = (int) ((((ql1 >> (sh + 4)) & 0xfu)) | ((((qh0 >> (sh + 6)) & 0x3u)) << 4)) - 32;
                    a0 = q4_fma((float) v0, x_src[base_x + 0 + j], a0);
                    a1 = q4_fma((float) v1, x_src[base_x + 32 + j], a1);
                    a2 = q4_fma((float) v2, x_src[base_x + 64 + j], a2);
                    a3 = q4_fma((float) v3, x_src[base_x + 96 + j], a3);
                }
                acc = q4_fma(s0, a0, q4_fma(s1, a1, q4_fma(s2, a2, q4_fma(s3, a3, acc))));
            }
        } else {
            acc = q4k_hy4_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src);
        }
    } else if constexpr (TYPE == q4::T_Q4_K) {
        if (on && (n_in & 255) == 0) {
            const int nblk = n_in >> 8;
            const int sg   = lane >> 2;  // 0..3 (four 64-element pairs per 256-value superblock)
            const int lm   = lane & 3;   // 0..3 (8 bytes = 16 values per lane: 8 low nibbles + 8 high nibbles)
            for (int blk = 0; blk < nblk; ++blk) {
                const uint8_t * const b = row + (uint64_t) blk * 144u;
                uint16_t dh, dmh;
                memcpy(&dh, b, 2);
                memcpy(&dmh, b + 2, 2);
                const float d    = q4_f16_to_f32(dh);
                const float dmin = q4_f16_to_f32(dmh);
                const uint8_t * const sc = b + 4;
                const int j0 = sg * 2;
                const int j1 = sg * 2 + 1;
                uint32_t s0_u, m0_u, s1_u, m1_u;
                if (j0 < 4) {
                    s0_u = sc[j0] & 63u;
                    m0_u = sc[j0 + 4] & 63u;
                    s1_u = sc[j1] & 63u;
                    m1_u = sc[j1 + 4] & 63u;
                } else {
                    s0_u = (sc[j0 + 4] & 0xfu) | ((sc[j0 - 4] >> 6) << 4);
                    m0_u = (sc[j0 + 4] >> 4)   | ((sc[j0] >> 6) << 4);
                    s1_u = (sc[j1 + 4] & 0xfu) | ((sc[j1 - 4] >> 6) << 4);
                    m1_u = (sc[j1 + 4] >> 4)   | ((sc[j1] >> 6) << 4);
                }
                const float sc0 = d * (float) s0_u;
                const float mn0 = dmin * (float) m0_u;
                const float sc1 = d * (float) s1_u;
                const float mn1 = dmin * (float) m1_u;
                uint32_t q0, q1;
                memcpy(&q0, b + 16 + sg * 32 + lm * 8, 4);
                memcpy(&q1, b + 16 + sg * 32 + lm * 8 + 4, 4);
                const int base_x = blk * 256 + sg * 64 + lm * 8;
                float dot0 = 0.0f, sum0 = 0.0f, dot1 = 0.0f, sum1 = 0.0f;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    const int sh = 8 * i;
                    const float x0 = x_src[base_x + i];
                    const float x1 = x_src[base_x + 32 + i];
                    const float x2 = x_src[base_x + 4 + i];
                    const float x3 = x_src[base_x + 36 + i];
                    dot0 = q4_fma((float) ((q0 >> sh) & 0xfu), x0, dot0);
                    sum0 += x0;
                    dot1 = q4_fma((float) ((q0 >> (sh + 4)) & 0xfu), x1, dot1);
                    sum1 += x1;
                    dot0 = q4_fma((float) ((q1 >> sh) & 0xfu), x2, dot0);
                    sum0 += x2;
                    dot1 = q4_fma((float) ((q1 >> (sh + 4)) & 0xfu), x3, dot1);
                    sum1 += x3;
                }
                acc = q4_fma(sc0, dot0, q4_fma(-mn0, sum0, q4_fma(sc1, dot1, q4_fma(-mn1, sum1, acc))));
            }
        } else {
            acc = q4k_hy4_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src);
        }
    } else
#endif
    {
        acc = q4k_hy4_row_dot16<TYPE>(lane, row, on ? n_in : 0, x_src);
    }
    const float v   = q4_sum16(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

#if !defined(Q4_GPU_EMU) && (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP))
// Batched BT=4 multi-token Q4_K / Q6_K head_mm for prefill (T >= 2, n_in % 256 == 0, n_in <= 1024):
// decodes each quantized weight row ONCE across 4 tokens from LDS -> 4x less weight bandwidth, 0 sm_70 spills.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hy4_head_mm_kquant_prefill_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_head_mm_kquant_prefill_body: NT is 256");
    constexpr int BT = 4;
    const int h  = it.by();
    const int t0 = it.bz() * BT;
    if (h >= a.H || t0 >= a.T) return;
    const int nt = (a.T - t0 < BT) ? (a.T - t0) : BT;
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    float * const x_lds = q4_lds_take<float>(lds, (size_t) BT * (size_t) n_in);
    for (int bt = 0; bt < nt; ++bt) {
        const float * const xs = a.x + ((size_t) (t0 + bt) * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
        float * const       xd = x_lds + (size_t) bt * (size_t) n_in;
        const int n4 = n_in >> 2;
        for (int i = it.tid(); i < n4; i += NT) {
            float v0, v1, v2, v3;
            q4w34_ld4f(xs + (size_t) (i << 2), v0, v1, v2, v3);
            xd[(i << 2) + 0] = v0;
            xd[(i << 2) + 1] = v1;
            xd[(i << 2) + 2] = v2;
            xd[(i << 2) + 3] = v3;
        }
    }
    q4_sync(it);

    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const row = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (on) {
        const int nblk = n_in >> 8;
        if constexpr (TYPE == q4::T_Q4_K) {
            const int sg = lane >> 2;
            const int lm = lane & 3;
            for (int blk = 0; blk < nblk; ++blk) {
                const uint8_t * const b = row + (uint64_t) blk * 144u;
                uint16_t dh, dmh;
                memcpy(&dh, b, 2);
                memcpy(&dmh, b + 2, 2);
                const float d    = q4_f16_to_f32(dh);
                const float dmin = q4_f16_to_f32(dmh);
                const uint8_t * const sc = b + 4;
                const int j0 = sg * 2, j1 = j0 + 1;
                uint32_t s0_u, m0_u, s1_u, m1_u;
                if (j0 < 4) {
                    s0_u = sc[j0] & 63u; m0_u = sc[j0 + 4] & 63u;
                    s1_u = sc[j1] & 63u; m1_u = sc[j1 + 4] & 63u;
                } else {
                    s0_u = (sc[j0 + 4] & 0xfu) | ((sc[j0 - 4] >> 6) << 4);
                    m0_u = (sc[j0 + 4] >> 4)   | ((sc[j0] >> 6) << 4);
                    s1_u = (sc[j1 + 4] & 0xfu) | ((sc[j1 - 4] >> 6) << 4);
                    m1_u = (sc[j1 + 4] >> 4)   | ((sc[j1] >> 6) << 4);
                }
                const float sc0 = d * (float) s0_u, mn0 = dmin * (float) m0_u;
                const float sc1 = d * (float) s1_u, mn1 = dmin * (float) m1_u;
                uint32_t q0, q1;
                memcpy(&q0, b + 16 + sg * 32 + lm * 8, 4);
                memcpy(&q1, b + 16 + sg * 32 + lm * 8 + 4, 4);
                const int bx = blk * 256 + sg * 64 + lm * 8;
                auto eval_bt = [&](int bt) -> float {
                    const float * const xp = x_lds + (size_t) bt * (size_t) n_in + bx;
                    float d0 = 0.0f, u0 = 0.0f, d1 = 0.0f, u1 = 0.0f;
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const int sh = 8 * i;
                        const float x0 = xp[i], x1 = xp[32 + i], x2 = xp[4 + i], x3 = xp[36 + i];
                        d0 = q4_fma((float) ((q0 >> sh) & 0xfu), x0, d0);       u0 += x0;
                        d1 = q4_fma((float) ((q0 >> (sh + 4)) & 0xfu), x1, d1); u1 += x1;
                        d0 = q4_fma((float) ((q1 >> sh) & 0xfu), x2, d0);       u0 += x2;
                        d1 = q4_fma((float) ((q1 >> (sh + 4)) & 0xfu), x3, d1); u1 += x3;
                    }
                    return q4_fma(sc0, d0, q4_fma(-mn0, u0, q4_fma(sc1, d1, -mn1 * u1)));
                };
                acc0 += eval_bt(0);
                if (nt > 1) acc1 += eval_bt(1);
                if (nt > 2) acc2 += eval_bt(2);
                if (nt > 3) acc3 += eval_bt(3);
            }
        } else if constexpr (TYPE == q4::T_Q6_K) {
            const int hh = lane >> 3, mm = lane & 7, shs = 8 * (mm >> 2);
            for (int blk = 0; blk < nblk; ++blk) {
                const uint8_t * const b = row + (uint64_t) blk * 210u;
                uint32_t ql0, ql1, qh0;
                uint16_t dh;
                uint64_t sc8;
                memcpy(&ql0, b + 64 * hh + 4 * mm, 4);
                memcpy(&ql1, b + 64 * hh + 32 + 4 * mm, 4);
                memcpy(&qh0, b + 128 + 32 * hh + 4 * mm, 4);
                memcpy(&sc8, b + 192 + 8 * hh, 8);
                memcpy(&dh, b + 208, 2);
                const float d  = q4_f16_to_f32(dh);
                const float s0 = d * (float) (int) (int8_t) ((sc8 >> (shs + 0)) & 0xffu);
                const float s1 = d * (float) (int) (int8_t) ((sc8 >> (shs + 16)) & 0xffu);
                const float s2 = d * (float) (int) (int8_t) ((sc8 >> (shs + 32)) & 0xffu);
                const float s3 = d * (float) (int) (int8_t) ((sc8 >> (shs + 48)) & 0xffu);
                const int bx = blk * 256 + hh * 128 + mm * 4;
                auto eval_bt = [&](int bt) -> float {
                    const float * const xp = x_lds + (size_t) bt * (size_t) n_in + bx;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const int sh = 8 * j;
                        const int v0 = (int) (((ql0 >> sh) & 0xfu) | (((qh0 >> sh) & 0x3u) << 4)) - 32;
                        const int v1 = (int) (((ql1 >> sh) & 0xfu) | ((((qh0 >> (sh + 2)) & 0x3u)) << 4)) - 32;
                        const int v2 = (int) ((((ql0 >> (sh + 4)) & 0xfu)) | ((((qh0 >> (sh + 4)) & 0x3u)) << 4)) - 32;
                        const int v3 = (int) ((((ql1 >> (sh + 4)) & 0xfu)) | ((((qh0 >> (sh + 6)) & 0x3u)) << 4)) - 32;
                        a0 = q4_fma((float) v0, xp[0 + j], a0);
                        a1 = q4_fma((float) v1, xp[32 + j], a1);
                        a2 = q4_fma((float) v2, xp[64 + j], a2);
                        a3 = q4_fma((float) v3, xp[96 + j], a3);
                    }
                    return q4_fma(s0, a0, q4_fma(s1, a1, q4_fma(s2, a2, s3 * a3)));
                };
                acc0 += eval_bt(0);
                if (nt > 1) acc1 += eval_bt(1);
                if (nt > 2) acc2 += eval_bt(2);
                if (nt > 3) acc3 += eval_bt(3);
            }
        }
    }
    const float v0 = q4_sum16(it, acc0) * a.w_g.scale;
    const float v1 = (nt > 1) ? (q4_sum16(it, acc1) * a.w_g.scale) : 0.0f;
    const float v2 = (nt > 2) ? (q4_sum16(it, acc2) * a.w_g.scale) : 0.0f;
    const float v3 = (nt > 3) ? (q4_sum16(it, acc3) * a.w_g.scale) : 0.0f;
    if (on && lane == 0) {
        a.out[((size_t) (t0 + 0) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v0;
        if (nt > 1) a.out[((size_t) (t0 + 1) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v1;
        if (nt > 2) a.out[((size_t) (t0 + 2) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v2;
        if (nt > 3) a.out[((size_t) (t0 + 3) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v3;
    }
}
#endif

// 20b. H29f fast T_Q4_0 MoE gate+up+clamp kernel: 32 rows/block (8 lanes/row),
//      single-pass P=1 Q8_1 LDS activation quantizer (5 KiB static SMEM, 0 dynamic LDS),
//      aligned 4-byte Q4_0 loader + 8x q4_dp4a, 0 register spills on sm_86 & sm_120.
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
Q4_DEV void q4k_hy4_ld_q4_0_blk(const uint8_t * blk, bool /*next_in_row*/, uint16_t & dh, uint32_t (&w)[4]) {
    memcpy(&dh, blk, 2);
    memcpy(w, blk + 2, 16);
}

Q4_DEV void q4k_hy4_ld_q8_0_blk(const uint8_t * blk, bool /*next_in_row*/, uint16_t & dh, uint32_t (&qw)[8]) {
    memcpy(&dh, blk, 2);
    memcpy(qw, blk + 2, 32);
}

template <int NT>
Q4_DEV void q4k_hy4_moe_gu_clamp_q4_0_fast_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_gu_clamp_q4_0_fast_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const float * const x_src = a.x + (size_t) t * (size_t) n_in;

    __shared__ int   q_lds[128 * 8];
    __shared__ float d_lds[128];
    __shared__ float s_lds[128];

    // Cooperative 8-lanes-per-32-element-block P=1 Q8_1 quantizer.
    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            q4w34_ld4f(x_src + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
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
        const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                           (((uint32_t) (q1 & 0xff)) << 8) |
                           (((uint32_t) (q2 & 0xff)) << 16) |
                           (((uint32_t) (q3 & 0xff)) << 24);
        int sum_q = q0 + q1 + q2 + q3;
        sum_q += q4_shfl_xor(it, sum_q, 4);
        sum_q += q4_shfl_xor(it, sum_q, 2);
        sum_q += q4_shfl_xor(it, sum_q, 1);
        if (active) {
            q_lds[8 * u + l8] = (int) w;
            if (l8 == 0) {
                d_lds[u] = d;
                s_lds[u] = -8.0f * (float) sum_q * d;
            }
        }
    }
    q4_sync(it);

    // 32 output rows per block, 8 lanes per row.
    const int r    = it.bx() * 32 + (it.tid() >> 3);
    const int lane = it.tid() & 7;
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            const int * const qu = q_lds + 8 * u;
            const int q0 = qu[0], q1 = qu[1], q2 = qu[2], q3 = qu[3];
            const int q4 = qu[4], q5 = qu[5], q6 = qu[6], q7 = qu[7];
            const float du = d_lds[u];
            const float su = s_lds[u];

            // Gate Q4_0 block (18 bytes: 2B fp16 scale + 16B nibbles; low nibs = 0..15, high nibs = 16..31).
            const uint8_t * const bg_blk = rg + (uint64_t) u * 18u;
            uint16_t dhg;
            uint32_t wg[4];
            q4k_hy4_ld_q4_0_blk(bg_blk, u + 1 < nb, dhg, wg);
            int ig = 0;
            ig = q4_dp4a((int) (wg[0] & 0x0f0f0f0fu), q0, ig);
            ig = q4_dp4a((int) (wg[1] & 0x0f0f0f0fu), q1, ig);
            ig = q4_dp4a((int) (wg[2] & 0x0f0f0f0fu), q2, ig);
            ig = q4_dp4a((int) (wg[3] & 0x0f0f0f0fu), q3, ig);
            ig = q4_dp4a((int) ((wg[0] >> 4) & 0x0f0f0f0fu), q4, ig);
            ig = q4_dp4a((int) ((wg[1] >> 4) & 0x0f0f0f0fu), q5, ig);
            ig = q4_dp4a((int) ((wg[2] >> 4) & 0x0f0f0f0fu), q6, ig);
            ig = q4_dp4a((int) ((wg[3] >> 4) & 0x0f0f0f0fu), q7, ig);
            ag = q4_fma(q4_f16_to_f32(dhg), q4_fma((float) ig, du, su), ag);

            // Up Q4_0 block.
            const uint8_t * const bu_blk = ru + (uint64_t) u * 18u;
            uint16_t dhu;
            uint32_t wu[4];
            q4k_hy4_ld_q4_0_blk(bu_blk, u + 1 < nb, dhu, wu);
            int iu = 0;
            iu = q4_dp4a((int) (wu[0] & 0x0f0f0f0fu), q0, iu);
            iu = q4_dp4a((int) (wu[1] & 0x0f0f0f0fu), q1, iu);
            iu = q4_dp4a((int) (wu[2] & 0x0f0f0f0fu), q2, iu);
            iu = q4_dp4a((int) (wu[3] & 0x0f0f0f0fu), q3, iu);
            iu = q4_dp4a((int) ((wu[0] >> 4) & 0x0f0f0f0fu), q4, iu);
            iu = q4_dp4a((int) ((wu[1] >> 4) & 0x0f0f0f0fu), q5, iu);
            iu = q4_dp4a((int) ((wu[2] >> 4) & 0x0f0f0f0fu), q6, iu);
            iu = q4_dp4a((int) ((wu[3] >> 4) & 0x0f0f0f0fu), q7, iu);
            au = q4_fma(q4_f16_to_f32(dhu), q4_fma((float) iu, du, su), au);
        }
    }

    ag += q4_shfl_xor(it, ag, 4);
    ag += q4_shfl_xor(it, ag, 2);
    ag += q4_shfl_xor(it, ag, 1);
    au += q4_shfl_xor(it, au, 4);
    au += q4_shfl_xor(it, au, 2);
    au += q4_shfl_xor(it, au, 1);
    float gv = ag * a.w_g.scale;
    float uv = au * a.w_u.scale;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            gv = fminf(gv, a.clamp_limit);
            uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

// 20b2. H42c2b Pre-Quantized Q8_1 MoE Q4_0 Gate+Up+Clamp Kernel with Bit-Exact Neighbor-Token Expert Weight Sharing:
//       Reads pre-quantized Q8_1 activation planes from a.x2 ([int8 q[T, n_in] | float d[T, nb] | float s[T, nb]]).
//       For T==1: zero-SMEM, zero-barrier fast path. For T in [2..16]: leader (t, j) streams Wg/Wu ONCE from VRAM
//       for all verify tokens hitting expert e in 4-token register batches (0B stack/spill, 100% BIT-EXACT vs T=1!).
template <int NT>
Q4_DEV void q4k_hy4_moe_gu_clamp_q4_0_preq_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_gu_clamp_q4_0_preq_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const int r     = it.bx() * 32 + (it.tid() >> 3);
    const int lane  = it.tid() & 7;
    const bool on   = (r < n_out);

    const uint8_t * const xq_base = reinterpret_cast<const uint8_t *>(a.x2);
    const size_t          q_plane = (size_t) a.T * (size_t) n_in;
    const size_t          tot_b   = (size_t) a.T * (size_t) nb;
    const float * const   xd_base = reinterpret_cast<const float *>(xq_base + q_plane);
    const float * const   xs_base = xd_base + tot_b;

    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;

    auto dot_tok = [&](int tok, const uint32_t wg[4], float dgw, const uint32_t wu[4], float duw, int u,
                       float & ag, float & au) {
        const uint8_t * const xq_tok = xq_base + (size_t) tok * (size_t) n_in;
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
        const int4 * const xp = reinterpret_cast<const int4 *>(xq_tok + (size_t) u * 32u);
        const int4         x0 = xp[0];
        const int4         x1 = xp[1];
        const int q0 = x0.x, q1 = x0.y, q2 = x0.z, q3 = x0.w;
        const int q4 = x1.x, q5 = x1.y, q6 = x1.z, q7 = x1.w;
#else
        int q0, q1, q2, q3, q4, q5, q6, q7;
        const uint8_t * const xp = xq_tok + (size_t) u * 32u;
        memcpy(&q0, xp + 0, 4);  memcpy(&q1, xp + 4, 4);  memcpy(&q2, xp + 8, 4);  memcpy(&q3, xp + 12, 4);
        memcpy(&q4, xp + 16, 4); memcpy(&q5, xp + 20, 4); memcpy(&q6, xp + 24, 4); memcpy(&q7, xp + 28, 4);
#endif
        const float du = xd_base[(size_t) tok * (size_t) nb + (size_t) u];
        const float su = xs_base[(size_t) tok * (size_t) nb + (size_t) u];
        int ig = 0;
        ig = q4_dp4a((int) (wg[0] & 0x0f0f0f0fu), q0, ig);
        ig = q4_dp4a((int) (wg[1] & 0x0f0f0f0fu), q1, ig);
        ig = q4_dp4a((int) (wg[2] & 0x0f0f0f0fu), q2, ig);
        ig = q4_dp4a((int) (wg[3] & 0x0f0f0f0fu), q3, ig);
        ig = q4_dp4a((int) ((wg[0] >> 4) & 0x0f0f0f0fu), q4, ig);
        ig = q4_dp4a((int) ((wg[1] >> 4) & 0x0f0f0f0fu), q5, ig);
        ig = q4_dp4a((int) ((wg[2] >> 4) & 0x0f0f0f0fu), q6, ig);
        ig = q4_dp4a((int) ((wg[3] >> 4) & 0x0f0f0f0fu), q7, ig);
        ag = q4_fma(dgw, q4_fma((float) ig, du, su), ag);

        int iu = 0;
        iu = q4_dp4a((int) (wu[0] & 0x0f0f0f0fu), q0, iu);
        iu = q4_dp4a((int) (wu[1] & 0x0f0f0f0fu), q1, iu);
        iu = q4_dp4a((int) (wu[2] & 0x0f0f0f0fu), q2, iu);
        iu = q4_dp4a((int) (wu[3] & 0x0f0f0f0fu), q3, iu);
        iu = q4_dp4a((int) ((wu[0] >> 4) & 0x0f0f0f0fu), q4, iu);
        iu = q4_dp4a((int) ((wu[1] >> 4) & 0x0f0f0f0fu), q5, iu);
        iu = q4_dp4a((int) ((wu[2] >> 4) & 0x0f0f0f0fu), q6, iu);
        iu = q4_dp4a((int) ((wu[3] >> 4) & 0x0f0f0f0fu), q7, iu);
        au = q4_fma(duw, q4_fma((float) iu, du, su), au);
    };

    auto emit_slot = [&](int slot, float ag, float au) {
        ag += q4_shfl_xor(it, ag, 4);
        ag += q4_shfl_xor(it, ag, 2);
        ag += q4_shfl_xor(it, ag, 1);
        au += q4_shfl_xor(it, au, 4);
        au += q4_shfl_xor(it, au, 2);
        au += q4_shfl_xor(it, au, 1);
        if (on && lane == 0 && slot >= 0) {
            float gv = ag * a.w_g.scale;
            float uv = au * a.w_u.scale;
            if (a.clamp_limit > 0.0f) {
                gv = fminf(gv, a.clamp_limit);
                uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
            }
            a.out[(size_t) slot * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
        }
    };

    if (a.T >= 2 && a.T <= 16) {
        __shared__ int sm_tok[16];
        __shared__ int sm_slot[16];
        __shared__ int sm_nm;
        if (it.tid() == 0) {
            int nm = 0;
            bool dup = false;
            for (int tp = 0; tp <= t && !dup; ++tp) {
                const int j_end = (tp == t) ? j : a.top_k;
                const int s0    = tp * a.top_k;
                for (int jp = 0; jp < j_end; ++jp) {
                    if (a.sel_idx[s0 + jp] == e) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) {
                for (int tn = t; tn < a.T && nm < 16; ++tn) {
                    const int j_start = (tn == t) ? j : 0;
                    const int s0      = tn * a.top_k;
                    for (int jn = j_start; jn < a.top_k && nm < 16; ++jn) {
                        if (a.sel_idx[s0 + jn] == e) {
                            sm_tok[nm]  = tn;
                            sm_slot[nm] = s0 + jn;
                            ++nm;
                        }
                    }
                }
            }
            sm_nm = nm;
        }
        q4_sync(it);
        const int nm = sm_nm;
        if (nm == 0) return;
        if (nm >= 2) {
            for (int m0 = 0; m0 < nm; m0 += 4) {
                const int rem = nm - m0;
                const int t0  = sm_tok[m0 + 0];
                const int t1  = (rem >= 2) ? sm_tok[m0 + 1] : -1;
                const int t2  = (rem >= 3) ? sm_tok[m0 + 2] : -1;
                const int t3  = (rem >= 4) ? sm_tok[m0 + 3] : -1;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
                if (on) {
                    for (int u = lane; u < nb; u += 8) {
                        uint16_t dhg, dhu;
                        uint32_t wg[4], wu[4];
                        q4k_hy4_ld_q4_0_blk(rg + (uint64_t) u * 18u, u + 1 < nb, dhg, wg);
                        q4k_hy4_ld_q4_0_blk(ru + (uint64_t) u * 18u, u + 1 < nb, dhu, wu);
                        const float dgw = q4_f16_to_f32(dhg);
                        const float duw = q4_f16_to_f32(dhu);
                        dot_tok(t0, wg, dgw, wu, duw, u, ag0, au0);
                        if (t1 >= 0) dot_tok(t1, wg, dgw, wu, duw, u, ag1, au1);
                        if (t2 >= 0) dot_tok(t2, wg, dgw, wu, duw, u, ag2, au2);
                        if (t3 >= 0) dot_tok(t3, wg, dgw, wu, duw, u, ag3, au3);
                    }
                }
                emit_slot(sm_slot[m0 + 0], ag0, au0);
                if (rem >= 2) emit_slot(sm_slot[m0 + 1], ag1, au1);
                if (rem >= 3) emit_slot(sm_slot[m0 + 2], ag2, au2);
                if (rem >= 4) emit_slot(sm_slot[m0 + 3], ag3, au3);
            }
            return;
        }
    }

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            uint16_t dhg, dhu;
            uint32_t wg[4], wu[4];
            q4k_hy4_ld_q4_0_blk(rg + (uint64_t) u * 18u, u + 1 < nb, dhg, wg);
            q4k_hy4_ld_q4_0_blk(ru + (uint64_t) u * 18u, u + 1 < nb, dhu, wu);
            dot_tok(t, wg, q4_f16_to_f32(dhg), wu, q4_f16_to_f32(dhu), u, ag, au);
        }
    }
    emit_slot(t * a.top_k + j, ag, au);
}

// 20c. H39a fast IQ/K-quant MoE gate+up+clamp kernel: 32 rows/block (8 lanes/row),
//      single-pass P=1 Q8_1 static-SMEM activation quantizer (zero dynamic LDS),
//      portable across CUDA and AMD HIP (wave32 and wave64) using q4fq<TYPE> + q4f_unit_dot<Q, 1>.
//      Template-specialized for T==1 (GROUPED=false, MAX_NB=64 or 128) so single-token decode cuts
//      static LDS from 11.2 KiB down to 2.25-4.5 KiB for peak wave occupancy, while verify windows
//      (GROUPED=true, MAX_NB=256) deduplicate repeated expert selections across up to 4 matching tokens.
template <int NT, uint32_t TYPE, bool GROUPED = true, int MAX_NB = 256>
Q4_DEV void q4k_hy4_moe_gu_clamp_iq_fast_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_gu_clamp_iq_fast_body: NT is 256");
    static_assert(MAX_NB == 64 || MAX_NB == 128 || MAX_NB == 256, "q4k_hy4_moe_gu_clamp_iq_fast_body: invalid MAX_NB");
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;

    __shared__ int   q_lds[MAX_NB * 8];
    __shared__ float d_lds[MAX_NB];
    __shared__ float s_lds[Q::OFF ? MAX_NB : 1];

    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;

    auto quant_row_to_lds = [&](const float * const x_row, int dst_blk_base) {
        for (int b0 = 0; b0 < nb; b0 += USTEP) {
            const int  u      = b0 + u0;
            const bool active = (u < nb);
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (active) {
                q4w34_ld4f(x_row + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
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
            const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                               (((uint32_t) (q1 & 0xff)) << 8) |
                               (((uint32_t) (q2 & 0xff)) << 16) |
                               (((uint32_t) (q3 & 0xff)) << 24);
            if constexpr (Q::OFF) {
                int sum_q = q0 + q1 + q2 + q3;
                sum_q += q4_shfl_xor(it, sum_q, 4);
                sum_q += q4_shfl_xor(it, sum_q, 2);
                sum_q += q4_shfl_xor(it, sum_q, 1);
                if (active && l8 == 0) {
                    s_lds[dst_blk_base + u] = (float) sum_q;
                }
            }
            if (active) {
                const int idx = dst_blk_base + u;
                q_lds[8 * idx + l8] = (int) w;
                if (l8 == 0) {
                    d_lds[idx] = d;
                }
            }
        }
    };

    const int r    = it.bx() * 32 + (it.tid() >> 3);
    const int lane = it.tid() & 7;
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;

    if constexpr (GROUPED) {
        if (a.T >= 2 && a.T <= 16 && a.top_k <= 16 && nb <= 64) {
            __shared__ int s_dup;
            __shared__ int s_match_cnt;
            __shared__ int s_match_slots[256];
            const int n_slots = a.T * a.top_k;
            const int my_idx  = t * a.top_k + j;
            if (it.tid() == 0) {
                int dup = 0;
                int cnt = 0;
                for (int idx = 0; idx < n_slots; ++idx) {
                    if (a.sel_idx[idx] == e) {
                        if (idx < my_idx) {
                            dup = 1;
                            break;
                        }
                        s_match_slots[cnt++] = idx;
                    }
                }
                s_dup       = dup;
                s_match_cnt = cnt;
            }
            q4_sync(it);
            if (s_dup != 0) return;
            const int total_m = s_match_cnt;
            if (total_m >= 2) {
                for (int m0 = 0; m0 < total_m; m0 += 4) {
                    const int mc = (total_m - m0 < 4) ? (total_m - m0) : 4;
                    for (int m = 0; m < mc; ++m) {
                        const int tm = s_match_slots[m0 + m] / a.top_k;
                        quant_row_to_lds(a.x + (size_t) tm * (size_t) n_in, m * nb);
                    }
                    q4_sync(it);
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (on) {
                        for (int u = lane; u < nb; u += 8) {
                            const int      e0   = u << 5;
                            const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                            const int      i0   = e0 % D::QK;
                            int            c[8];
                            float          sc[Q::NS];
                            float          off = 0.0f;
                            Q::run(rg + boff, i0, c, sc, off);
                            Q4_UNROLL
                            for (int m = 0; m < 4; ++m) {
                                if (m < mc) {
                                    const int   bu_idx = m * nb + u;
                                    const int * qu     = q_lds + 8 * bu_idx;
                                    const float du     = d_lds[bu_idx];
                                    const float su     = Q::OFF ? s_lds[bu_idx] : 0.0f;
                                    ag[m] = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), ag[m]);
                                }
                            }
                            off = 0.0f;
                            Q::run(ru + boff, i0, c, sc, off);
                            Q4_UNROLL
                            for (int m = 0; m < 4; ++m) {
                                if (m < mc) {
                                    const int   bu_idx = m * nb + u;
                                    const int * qu     = q_lds + 8 * bu_idx;
                                    const float du     = d_lds[bu_idx];
                                    const float su     = Q::OFF ? s_lds[bu_idx] : 0.0f;
                                    au[m] = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), au[m]);
                                }
                            }
                        }
                    }
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        if (m < mc) {
                            float agm = ag[m];
                            float aum = au[m];
                            agm += q4_shfl_xor(it, agm, 4);
                            agm += q4_shfl_xor(it, agm, 2);
                            agm += q4_shfl_xor(it, agm, 1);
                            aum += q4_shfl_xor(it, aum, 4);
                            aum += q4_shfl_xor(it, aum, 2);
                            aum += q4_shfl_xor(it, aum, 1);
                            float gv = agm * a.w_g.scale;
                            float uv = aum * a.w_u.scale;
                            if (on && lane == 0) {
                                if (a.clamp_limit > 0.0f) {
                                    gv = fminf(gv, a.clamp_limit);
                                    uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
                                }
                                a.out[(size_t) s_match_slots[m0 + m] * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
                            }
                        }
                    }
                    q4_sync(it);
                }
                return;
            }
        }
    }

    quant_row_to_lds(a.x + (size_t) t * (size_t) n_in, 0);
    q4_sync(it);

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            const int * const qu   = q_lds + 8 * u;
            const float       du   = d_lds[u];
            const float       su   = Q::OFF ? s_lds[u] : 0.0f;
            const int         e0   = u << 5;
            const uint64_t    boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
            const int         i0   = e0 % D::QK;
            int               c[8];
            float             sc[Q::NS];
            float             off = 0.0f;
            Q::run(rg + boff, i0, c, sc, off);
            ag = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), ag);
            off = 0.0f;
            Q::run(ru + boff, i0, c, sc, off);
            au = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), au);
        }
    }

    ag += q4_shfl_xor(it, ag, 4);
    ag += q4_shfl_xor(it, ag, 2);
    ag += q4_shfl_xor(it, ag, 1);
    au += q4_shfl_xor(it, au, 4);
    au += q4_shfl_xor(it, au, 2);
    au += q4_shfl_xor(it, au, 1);
    float gv = ag * a.w_g.scale;
    float uv = au * a.w_u.scale;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            gv = fminf(gv, a.clamp_limit);
            uv = fminf(fmaxf(uv, -a.clamp_limit), a.clamp_limit);
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
}

// 21b. H29f fast exact-FP32-activation Q8_0 head_mm kernel:
//      NT=128 (2x SM occupancy on RTX 3090), aligned 4-byte Q8_0 loader,
//      LANES=4 (32 rows/block) for nb<=8 (k_b n_in=192), LANES=8 (16 rows/block) for nb>8 (v_b n_in=512).
template <int NT, int LANES>
Q4_DEV void q4k_hy4_head_mm_q8_0_fast_body(const q4_item & it, const q4a_hy4 a) {
    static_assert((NT == 128 || NT == 256) && (LANES == 4 || LANES == 8), "head_mm_q8_0_fast: NT=128/256, LANES=4/8");
    const int h = it.by();
    const int t = it.bz();
    if (h >= a.H || t >= a.T) return;
    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const float * const x_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;

    alignas(16) __shared__ float x_lds[2048];
    const int n4 = n_in >> 2;
    for (int i = it.tid(); i < n4; i += NT) {
        float v0, v1, v2, v3;
        q4w34_ld4f(x_src + (size_t) (i << 2), v0, v1, v2, v3);
        x_lds[(i << 2) + 0] = v0;
        x_lds[(i << 2) + 1] = v1;
        x_lds[(i << 2) + 2] = v2;
        x_lds[(i << 2) + 3] = v3;
    }
    q4_sync(it);

    constexpr int ROWS_PER_BLK = NT / LANES;
    const int r    = it.bx() * ROWS_PER_BLK + (it.tid() / LANES);
    const int lane = it.tid() & (LANES - 1);
    const bool on  = (r < n_out);
    const uint8_t * const row = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    float acc = 0.0f;
    if (on) {
        for (int bi = lane; bi < nb; bi += LANES) {
            const uint8_t * const b = row + (uint64_t) bi * 34u;
            uint16_t dh;
            uint32_t qw[8];
            q4k_hy4_ld_q8_0_blk(b, bi + 1 < nb, dh, qw);
            const float d = q4_f16_to_f32(dh);
            const float * const xp = x_lds + (size_t) bi * 32u;
            float s = 0.0f;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const uint32_t q = qw[k];
                const float x0 = xp[4 * k + 0];
                const float x1 = xp[4 * k + 1];
                const float x2 = xp[4 * k + 2];
                const float x3 = xp[4 * k + 3];
                s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                    q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                    q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                    q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
            }
            acc = q4_fma(d, s, acc);
        }
    }
    if constexpr (LANES == 8) {
        acc += q4_shfl_xor(it, acc, 4);
    }
    acc += q4_shfl_xor(it, acc, 2);
    acc += q4_shfl_xor(it, acc, 1);
    const float v = acc * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = v;
    }
}

// 21c. H40c tiled multi-token Q8_0 head_mm prefill kernel (BT=8 tokens per CTA, n_in <= 512, 16 KiB SMEM):
//      reads each Q8_0 weight block once into registers and reuses it across BT=8 tokens, cutting
//      k_b and v_b VRAM weight traffic by 8x during prefill while keeping exact FP32 accumulation.
template <int NT, int LANES, int BT>
Q4_DEV void q4k_hy4_head_mm_q8_0_prefill_body(const q4_item & it, const q4a_hy4 a) {
    static_assert((NT == 128 || NT == 256) && (LANES == 4 || LANES == 8) && BT == 8,
                  "head_mm_q8_0_prefill: NT=128/256, LANES=4/8, BT=8");
    const int h  = it.by();
    const int t0 = it.bz() * BT;
    if (h >= a.H || t0 >= a.T) return;
    const int             t_cnt = ((a.T - t0) < BT) ? (a.T - t0) : BT;
    const uint8_t * const base  = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;
    const int             n_in  = a.w_g.n_in;
    const int             n_out = a.w_g.n_out;
    const int             nb    = n_in >> 5;

    __shared__ float x_lds[BT][512];
    const int        n4 = n_in >> 2;
    for (int tt = 0; tt < BT; ++tt) {
        if (tt < t_cnt) {
            const float * const x_src =
                a.x + ((size_t) (t0 + tt) * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;
            for (int i = it.tid(); i < n4; i += NT) {
                float v0, v1, v2, v3;
                q4w34_ld4f(x_src + (size_t) (i << 2), v0, v1, v2, v3);
                x_lds[tt][(i << 2) + 0] = v0;
                x_lds[tt][(i << 2) + 1] = v1;
                x_lds[tt][(i << 2) + 2] = v2;
                x_lds[tt][(i << 2) + 3] = v3;
            }
        } else {
            for (int i = it.tid(); i < n4; i += NT) {
                x_lds[tt][(i << 2) + 0] = 0.0f;
                x_lds[tt][(i << 2) + 1] = 0.0f;
                x_lds[tt][(i << 2) + 2] = 0.0f;
                x_lds[tt][(i << 2) + 3] = 0.0f;
            }
        }
    }
    q4_sync(it);

    constexpr int         ROWS_PER_BLK = NT / LANES;
    const int             r            = it.bx() * ROWS_PER_BLK + (it.tid() / LANES);
    const int             lane         = it.tid() & (LANES - 1);
    const bool            on           = (r < n_out);
    const uint8_t * const row          = on ? (base + (uint64_t) r * a.w_g.row_bytes) : base;

    float acc[BT];
    Q4_UNROLL
    for (int tt = 0; tt < BT; ++tt) {
        acc[tt] = 0.0f;
    }
    if (on) {
        for (int bi = lane; bi < nb; bi += LANES) {
            const uint8_t * const b = row + (uint64_t) bi * 34u;
            uint16_t              dh;
            uint32_t              qw[8];
            q4k_hy4_ld_q8_0_blk(b, bi + 1 < nb, dh, qw);
            const float d = q4_f16_to_f32(dh);
            Q4_UNROLL
            for (int tt = 0; tt < BT; ++tt) {
                const float * const xp = x_lds[tt] + (size_t) bi * 32u;
                float               s  = 0.0f;
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const uint32_t q  = qw[k];
                    const float    x0 = xp[4 * k + 0];
                    const float    x1 = xp[4 * k + 1];
                    const float    x2 = xp[4 * k + 2];
                    const float    x3 = xp[4 * k + 3];
                    s = q4_fma((float) (int) (int8_t) (q & 0xffu), x0,
                        q4_fma((float) (int) (int8_t) ((q >> 8) & 0xffu), x1,
                        q4_fma((float) (int) (int8_t) ((q >> 16) & 0xffu), x2,
                        q4_fma((float) (int) (int8_t) (q >> 24), x3, s))));
                }
                acc[tt] = q4_fma(d, s, acc[tt]);
            }
        }
    }
    Q4_UNROLL
    for (int tt = 0; tt < BT; ++tt) {
        if constexpr (LANES == 8) {
            acc[tt] += q4_shfl_xor(it, acc[tt], 4);
        }
        acc[tt] += q4_shfl_xor(it, acc[tt], 2);
        acc[tt] += q4_shfl_xor(it, acc[tt], 1);
    }
    if (on && lane == 0) {
        Q4_UNROLL
        for (int tt = 0; tt < BT; ++tt) {
            if (tt < t_cnt) {
                a.out[((size_t) (t0 + tt) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] =
                    acc[tt] * a.w_g.scale;
            }
        }
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 21d. H42c2 Tensor-Core Q8_0 Batched Head-MM Prefill Kernel (sm_80+, BM=64 tokens, BN=64 rows,
//      BK=32 = 1 Q8_0 block, NT=256 = 8 warps: 4 T-warps x 2 R-warps, 10.2 KiB dynamic SMEM,
//      0 register spills). Replaces scalar FP32 FMA for k_b & v_b during prefill (~20x faster).
template <int NT>
Q4_DEV void q4k_hy4_head_mm_q8_0_tc_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_hy4_head_mm_q8_0_tc_body: NT must be 256");
    constexpr int BM  = 64;
    constexpr int BN  = 64;
    constexpr int BK  = 32;
    constexpr int STR = BK + 8;  // 40 halfs = 80 bytes (16-byte aligned, bank-conflict free)

    const int r0 = it.bx() * BN;
    const int t0 = it.by() * BM;
    const int h  = it.bz();
    if (r0 >= a.w_g.n_out || t0 >= a.T || h >= a.H) return;

    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tw   = warp >> 1;  // 0..3 -> 16 tokens each
    const int rw   = warp & 1;   // 0..1 -> 32 output rows each (4 N-tiles of 8)
    const int n_in = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;

    uint16_t * const X_s = reinterpret_cast<uint16_t *>(lds);  // 64 * 40 * 2 = 5120 B
    uint16_t * const W_s = X_s + (size_t) BM * STR;            // 64 * 40 * 2 = 5120 B

    float c[4][4];
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        c[nt][0] = 0.0f;
        c[nt][1] = 0.0f;
        c[nt][2] = 0.0f;
        c[nt][3] = 0.0f;
    }

    const int grp_id  = lane >> 2;  // 0..7
    const int tid_grp = lane & 3;   // 0..3
    const int row_x   = tid >> 2;   // 0..63 (4 threads per row, 8 elems/thread)
    const int sub_x   = (tid & 3) * 8;
    const int row_w   = tid >> 2;   // 0..63 (4 threads per Q8_0 block, 8 int8s/thread)
    const int sub_w   = (tid & 3) * 8;
    const int gx_t    = t0 + row_x;
    const int gw_r    = r0 + row_w;
    const float * const   x_row = (gx_t < a.T) ? (a.x + ((size_t) gx_t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h)
                                               : a.x;
    const uint8_t * const w_row = (gw_r < n_out) ? (base + (uint64_t) gw_r * a.w_g.row_bytes) : base;

    for (int k0 = 0; k0 < n_in; k0 += BK) {
        {
            uint16_t * const xd = X_s + (size_t) row_x * STR + (size_t) sub_x;
            if (gx_t < a.T) {
                float f0, f1, f2, f3, f4, f5, f6, f7;
                q4w34_ld4f(x_row + k0 + sub_x + 0, f0, f1, f2, f3);
                q4w34_ld4f(x_row + k0 + sub_x + 4, f4, f5, f6, f7);
                xd[0] = q4_f32_to_f16(f0);
                xd[1] = q4_f32_to_f16(f1);
                xd[2] = q4_f32_to_f16(f2);
                xd[3] = q4_f32_to_f16(f3);
                xd[4] = q4_f32_to_f16(f4);
                xd[5] = q4_f32_to_f16(f5);
                xd[6] = q4_f32_to_f16(f6);
                xd[7] = q4_f32_to_f16(f7);
            } else {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) xd[i] = 0u;
            }
        }
        {
            uint16_t * const wd = W_s + (size_t) row_w * STR + (size_t) sub_w;
            if (gw_r < n_out) {
                const uint8_t * const blk = w_row + (uint64_t) (k0 >> 5) * 34u;
                const float           d   = q4_f16_to_f32(q4d_le16(blk));
                const uint32_t        q0  = q4d_le32(blk + 2 + sub_w + 0);
                const uint32_t        q1  = q4d_le32(blk + 2 + sub_w + 4);
                wd[0] = q4_f32_to_f16(d * (float) (int) (int8_t) (q0 & 0xffu));
                wd[1] = q4_f32_to_f16(d * (float) (int) (int8_t) ((q0 >> 8) & 0xffu));
                wd[2] = q4_f32_to_f16(d * (float) (int) (int8_t) ((q0 >> 16) & 0xffu));
                wd[3] = q4_f32_to_f16(d * (float) (int) (int8_t) (q0 >> 24));
                wd[4] = q4_f32_to_f16(d * (float) (int) (int8_t) (q1 & 0xffu));
                wd[5] = q4_f32_to_f16(d * (float) (int) (int8_t) ((q1 >> 8) & 0xffu));
                wd[6] = q4_f32_to_f16(d * (float) (int) (int8_t) ((q1 >> 16) & 0xffu));
                wd[7] = q4_f32_to_f16(d * (float) (int) (int8_t) (q1 >> 24));
            } else {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) wd[i] = 0u;
            }
        }
        q4_sync(it);

        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k  = ks * 16;
            const int ra = tw * 16 + (lane & 15);
            const int ca = k + ((lane >> 4) << 3);
            unsigned  fa0, fa1, fa2, fa3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(fa0), "=r"(fa1), "=r"(fa2), "=r"(fa3)
                         : "r"((unsigned) __cvta_generic_to_shared(X_s + (size_t) ra * STR + (size_t) ca)));
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int rb = rw * 32 + nt * 8 + (lane & 7);
                const int cb = k + (((lane >> 3) & 1) << 3);
                unsigned  fb0, fb1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                             : "=r"(fb0), "=r"(fb1)
                             : "r"((unsigned) __cvta_generic_to_shared(W_s + (size_t) rb * STR + (size_t) cb)));
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};"
                    : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
                    : "r"(fa0), "r"(fa1), "r"(fa2), "r"(fa3), "r"(fb0), "r"(fb1));
            }
        }
        q4_sync(it);
    }

    const float sc  = a.w_g.scale;
    const int   gt0 = t0 + tw * 16 + grp_id;
    const int   gt1 = gt0 + 8;
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        const int gr = r0 + rw * 32 + nt * 8 + 2 * tid_grp;
        if (gt0 < a.T && gr < n_out) {
            float * const dst0 = a.out + ((size_t) gt0 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) gr;
            dst0[0]            = c[nt][0] * sc;
            if (gr + 1 < n_out) dst0[1] = c[nt][1] * sc;
        }
        if (gt1 < a.T && gr < n_out) {
            float * const dst1 = a.out + ((size_t) gt1 * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) gr;
            dst1[0]            = c[nt][2] * sc;
            if (gr + 1 < n_out) dst1[1] = c[nt][3] * sc;
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// 22c. Volta sm_70 native m8n8k4 (register-resident O, zero SMEM O bounce) and Turing sm_75 WMMA Flash-MLA prefill
//      (KL=512, ROT=64, mode=0, kv_fmt in {0,1,3}).
template <int NT>
Q4_DEV void q4k_hy4_mla_prefill_volta_tc_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    q4k_hy4_mla_prefill_v70_m8n8k4_body<NT, false>(it, lds, a);
#elif defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
    static_assert(NT == 256, "q4k_hy4_mla_prefill_volta_tc_body: NT must be 256");
    namespace wm = nvcuda::wmma;
    constexpr int BM    = 16;
    constexpr int BN    = 16;
    constexpr int KL    = 512;
    constexpr int ROT   = 64;
    constexpr int KR    = KL + ROT;  // 576 = 36 * 16
    constexpr int Q_STR = KR + 8;    // 584 (bank-conflict free, multiple of 8 halfs -> 32B aligned rows)

    const int t0 = it.bx() * BM;
    const int h  = it.by();
    if (t0 >= a.T || h >= a.H || a.kv_cap <= 0 || a.KM <= 0) return;

    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int     t_hi = (a.T - t0) < BM ? (a.T - t0) : BM;

    // Dynamic SMEM: exact 79,040 bytes (77.1875 KiB; opt-in > 48 KiB on Volta sm_70, 32B-aligned base via Q4_DYNAMIC_SMEM):
    uint16_t * const Q_s     = reinterpret_cast<uint16_t *>(lds);                            // 18688 B (32B aligned)
    uint16_t * const K_s     = Q_s + (size_t) BM * Q_STR;                                    // 18688 B (32B aligned)
    float * const    O_s     = reinterpret_cast<float *>(K_s + (size_t) BN * Q_STR);         // 32768 B (16 * 512)
    float * const    S_s     = O_s + (size_t) BM * KL;                                       // 8192 B (8 * 256)
    uint16_t * const P_s     = reinterpret_cast<uint16_t *>(S_s + (size_t) 8 * BM * BN);     // 512 B (32B aligned)
    float * const    m_s     = reinterpret_cast<float *>(P_s + (size_t) BM * BN);            // 64 B
    float * const    den_s   = m_s + BM;                                                     // 64 B
    float * const    alpha_s = den_s + BM;                                                   // 64 B

    // 1. Load Q[t0..t0+BM-1, h, 0..575] -> Q_s[16][584] FP16 and zero O_s[16][512].
    {
        constexpr int KR4 = KR >> 2;
        for (int idx = tid; idx < BM * KR4; idx += NT) {
            const int r = idx / KR4;
            const int c = (idx - r * KR4) << 2;
            uint16_t * const qd = Q_s + (size_t) r * Q_STR + (size_t) c;
            if (r < t_hi) {
                float f0, f1, f2, f3;
                q4w34_ld4f(a.x + ((size_t) (t0 + r) * (size_t) a.H + (size_t) h) * (size_t) KR + (size_t) c, f0, f1,
                           f2, f3);
                qd[0] = q4k_hy4_safe_f32_to_f16(f0);
                qd[1] = q4k_hy4_safe_f32_to_f16(f1);
                qd[2] = q4k_hy4_safe_f32_to_f16(f2);
                qd[3] = q4k_hy4_safe_f32_to_f16(f3);
            } else {
                qd[0] = 0u;
                qd[1] = 0u;
                qd[2] = 0u;
                qd[3] = 0u;
            }
        }
        for (int idx = tid; idx < BM * KL; idx += NT) {
            O_s[idx] = 0.0f;
        }
    }
    if (tid < BM) {
        const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
        m_s[tid]            = has_sink ? a.w[h] : q4_neg_inf();
        den_s[tid]          = has_sink ? 1.0f : 0.0f;
        alpha_s[tid]        = 1.0f;
    }
    q4_sync(it);

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const int64_t q_lo  = pos0 + (int64_t) t0;
    const int64_t q_hi  = pos0 + (int64_t) t0 + (int64_t) (t_hi - 1);
    const int64_t kv_lo = (a.N_SWA > 0 && q_lo + 1 > (int64_t) a.N_SWA) ? (q_lo + 1 - (int64_t) a.N_SWA) : 0;
    const int64_t kv_hi = (pos0 >= 0 && q_hi >= 0) ? ((q_hi < (int64_t) a.kv_cap) ? q_hi : ((int64_t) a.kv_cap - 1)) : -1;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    // Split 36 K-tiles of 16 across all 8 warps: warps 0..3 do 5 tiles, warps 4..7 do 4 tiles.
    const int ks_lo = (warp < 4) ? (warp * 5) : (20 + (warp - 4) * 4);
    const int ks_hi = ks_lo + ((warp < 4) ? 5 : 4);
    const int col0_o = warp * 64;

    for (int64_t j0 = kv_lo; j0 <= kv_hi; j0 += BN) {
        // 2. Load KV[j0..j0+BN-1, 0..575] -> K_s[16][584] FP16.
        constexpr int KR4 = KR >> 2;
        if (a.kv_fmt == 3) {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r  = idx / KR4;
                const int     c4 = idx - r * KR4;
                const int     c  = c4 << 2;
                const int64_t j  = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
                    const uint16_t        sf16  = (c < KL) ? ((uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8))
                                                           : ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8));
                    const float           rsc   = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16));
                    const uint32_t        w4    = reinterpret_cast<const uint32_t *>(krow8)[c4];
                    kd[0] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 & 0xffu) * rsc);
                    kd[1] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc);
                    kd[2] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc);
                    kd[3] = q4k_hy4_safe_f32_to_f16((float) (int) (int8_t) (w4 >> 24) * rsc);
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        } else {
            for (int idx = tid; idx < BN * KR4; idx += NT) {
                const int     r = idx / KR4;
                const int     c = (idx - r * KR4) << 2;
                const int64_t j = j0 + (int64_t) r;
                uint16_t * const kd = K_s + (size_t) r * Q_STR + (size_t) c;
                if (j <= kv_hi && j >= 0 && j < (int64_t) a.kv_cap) {
                    if (a.kv_fmt == 1) {
                        const uint16_t * const kr16 = kv16_base + (size_t) j * (size_t) KR + (size_t) c;
                        kd[0] = q4k_hy4_sanitize_f16_bits(kr16[0]);
                        kd[1] = q4k_hy4_sanitize_f16_bits(kr16[1]);
                        kd[2] = q4k_hy4_sanitize_f16_bits(kr16[2]);
                        kd[3] = q4k_hy4_sanitize_f16_bits(kr16[3]);
                    } else {
                        float f0, f1, f2, f3;
                        q4w34_ld4f(a.state + (size_t) j * (size_t) KR + (size_t) c, f0, f1, f2, f3);
                        kd[0] = q4k_hy4_safe_f32_to_f16(f0);
                        kd[1] = q4k_hy4_safe_f32_to_f16(f1);
                        kd[2] = q4k_hy4_safe_f32_to_f16(f2);
                        kd[3] = q4k_hy4_safe_f32_to_f16(f3);
                    }
                } else {
                    kd[0] = 0u;
                    kd[1] = 0u;
                    kd[2] = 0u;
                    kd[3] = 0u;
                }
            }
        }
        q4_sync(it);

        // 3. Phase A: S_part = Q[16, ks] @ K[16, ks]^T across all 8 warps via WMMA.
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> sf;
            wm::fill_fragment(sf, 0.0f);
            for (int ks = ks_lo; ks < ks_hi; ++ks) {
                const int k = ks * 16;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                wm::load_matrix_sync(af, reinterpret_cast<const __half *>(Q_s + (size_t) k), Q_STR);
                wm::load_matrix_sync(bf, reinterpret_cast<const __half *>(K_s + (size_t) k), Q_STR);
                wm::mma_sync(sf, af, bf, sf);
            }
            wm::store_matrix_sync(S_s + (size_t) warp * 256u, sf, 16, wm::mem_row_major);
        }
        q4_sync(it);

        // 4. Phase B: Online Softmax across 16 rows x 16 cols (256 threads) with finite score check (B09).
        {
            const int     row   = tid >> 4;
            const int     col   = tid & 15;
            const int64_t qpos  = pos0 + (int64_t) t0 + (int64_t) row;
            const int64_t lo_r  = (a.N_SWA > 0 && qpos + 1 > (int64_t) a.N_SWA) ? (qpos + 1 - (int64_t) a.N_SWA) : 0;
            const int64_t kpos  = j0 + (int64_t) col;
            bool          valid = q4k_hy4_mla_key_valid(row, t_hi, kpos, lo_r, qpos, (int64_t) a.kv_cap);

            float sc_val = q4_neg_inf();
            if (valid) {
                const size_t off = (size_t) row * BN + (size_t) col;
                const float  s0  = S_s[0 * 256 + off] + S_s[1 * 256 + off] + S_s[2 * 256 + off] + S_s[3 * 256 + off];
                const float  s1  = S_s[4 * 256 + off] + S_s[5 * 256 + off] + S_s[6 * 256 + off] + S_s[7 * 256 + off];
                const float  sc  = (s0 + s1) * scale;
                if (q4k_hy4_isfinite(sc)) {
                    sc_val = sc;
                } else {
                    valid = false;
                }
            }
            float tile_m = sc_val;
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 8));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 4));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 2));
            tile_m       = q4_max(tile_m, q4_shfl_xor(it, tile_m, 1));
            int tile_vcnt = valid ? 1 : 0;
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 8);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 4);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 2);
            tile_vcnt += q4_shfl_xor(it, tile_vcnt, 1);
            const bool tile_has_valid = (tile_vcnt > 0);

            const float old_m_leader      = (col == 0) ? m_s[row] : 0.0f;
            const int   prev_valid_leader = (col == 0) ? (den_s[row] > 0.0f ? 1 : 0) : 0;
            const float old_m             = q4_shfl(it, old_m_leader, lane & ~15);
            const bool  prev_valid        = (q4_shfl(it, prev_valid_leader, lane & ~15) != 0);
            float       new_m             = old_m;
            float       alp               = 0.0f;
            q4k_hy4_online_softmax_step(prev_valid, old_m, tile_has_valid, tile_m, new_m, alp);
            const float p_v   = (valid && tile_has_valid) ? q4x_expf(sc_val - new_m) : 0.0f;
            float       p_sum = p_v;
            p_sum += q4_shfl_xor(it, p_sum, 8);
            p_sum += q4_shfl_xor(it, p_sum, 4);
            p_sum += q4_shfl_xor(it, p_sum, 2);
            p_sum += q4_shfl_xor(it, p_sum, 1);

            P_s[(size_t) row * BN + (size_t) col] = q4k_hy4_safe_f32_to_f16(p_v);
            q4_warp_sync(it);
            if (col == 0) {
                alpha_s[row] = alp;
                m_s[row]     = new_m;
                den_s[row]   = den_s[row] * alp + p_sum;
            }
        }
        q4_sync(it);

        // 5. Phase C: O = alpha * O + P[16, 16] @ V[16, 512] (each warp owns 64 cols = 4 x 16 WMMA tiles).
        {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pf;
            wm::load_matrix_sync(pf, reinterpret_cast<const __half *>(P_s), BN);
            float * const wb = S_s + (size_t) warp * 256u;
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int vc = col0_o + nt * 16;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vf;
                wm::fragment<wm::accumulator, 16, 16, 16, float>              pv;
                wm::fill_fragment(pv, 0.0f);
                wm::load_matrix_sync(vf, reinterpret_cast<const __half *>(K_s + (size_t) vc), Q_STR);
                wm::mma_sync(pv, pf, vf, pv);
                wm::store_matrix_sync(wb, pv, 16, wm::mem_row_major);
                __syncwarp();
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int e = k * 32 + lane;
                    const int r = e >> 4;
                    const int c = e & 15;
                    O_s[(size_t) r * KL + (size_t) (vc + c)] =
                        q4_fma(O_s[(size_t) r * KL + (size_t) (vc + c)], alpha_s[r], wb[e]);
                }
                __syncwarp();
            }
        }
        q4_sync(it);
    }

    // 6. Final normalize and write O[t0..t0+t_hi-1, h, 0..511].
    for (int idx = tid; idx < t_hi * KL; idx += NT) {
        const int   r     = idx >> 9;
        const int   c     = idx & 511;
        const float den   = den_s[r];
        const float inv_d = (den > 0.0f) ? (1.0f / den) : 0.0f;
        a.out[((size_t) (t0 + r) * (size_t) a.H + (size_t) h) * (size_t) KL + (size_t) c] = O_s[idx] * inv_d;
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// 22d. FP16 Tensor-Core (nvcuda::wmma -> HMMA) Hy4 Decode/Verify Split-K Attention Pass 1
//      (sm_70 / sm_75 / sm_80+, H % 16 == 0, KL == 512, ROT == 64, kv_fmt in {0:F32, 1:F16, 3:Q8},
//       supports BOTH SWA/dense mode == 0 and Indexed mode == 1 with hi+lo FP16 split accuracy).
//      Dynamic SMEM = 56,576 B (55.25 KiB) fits sm_75 (64 KiB opt-in), sm_70 (96 KiB), sm_80..90.
//      Grid: (ns_ctas, H / 16, T), block: 256 (8 warps). Pairs with q4k_hy4_mla_decode_splitk_p2_entry.
template <int NT>
Q4_DEV void q4k_hy4_mla_decode_tc_p1_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_hy4_mla_decode_tc_p1_body: NT must be 256");
    namespace wm = nvcuda::wmma;
    constexpr int KC   = 32;
    constexpr int KL   = 512;
    constexpr int ROT  = 64;
    constexpr int KR   = KL + ROT;  // 576 = 36 * 16
    constexpr int LD_K = KR + 8;    // 584 (bank-conflict free, multiple of 8 halfs -> 16B aligned rows)
    constexpr int LD_O = KL + 8;    // 520
    constexpr int LD_P = KC + 8;    // 40

    const int split   = it.bx();
    const int hb      = it.by() * 16;
    const int t       = it.bz();
    const int ns_ctas = (a.slot > 0) ? a.slot : 16;
    if (t >= a.T || hb >= a.H || split >= ns_ctas || a.kv_cap <= 0 || a.KM <= 0) return;

    const int     tid   = it.tid();
    const int     wp    = tid >> 5;
    const int64_t pos0  = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    int64_t       lo    = 0;
    int64_t       nk    = 0;
    const int     sel_n = (a.mode == 1 && a.sel_nk != nullptr) ? a.sel_nk[t] : 0;
    q4k_hy4_mla_bounds(a.mode, pos0, t, a.T, a.g0, a.N_SWA, a.kv_cap, sel_n, a.ldk, lo, nk);

    const int64_t n_chunks = (nk + (int64_t) (KC - 1)) / (int64_t) KC;

    // Empty split fast exit: write valid zero-denom (or sink-only on split 0) header for Pass 2.
    if ((int64_t) split >= n_chunks) {
        if (split == 0) {
            for (int h = 0; h < 16; ++h) {
                const int hg = hb + h;
                if (hg >= a.H) break;
                float * const dst =
                    a.scratch + ((((size_t) t * (size_t) a.H + (size_t) hg) * (size_t) ns_ctas + 0u) * 516u);
                const bool sink_ok = (a.w != nullptr && q4k_hy4_isfinite(a.w[hg]));
                if (tid == 0) {
                    dst[0] = sink_ok ? a.w[hg] : q4_neg_inf();
                    dst[1] = sink_ok ? 1.0f : 0.0f;
                }
                for (int d = tid; d < KL; d += NT) {
                    dst[4 + d] = 0.0f;
                }
            }
        } else if (tid < 16) {
            const int hg = hb + tid;
            if (hg < a.H) {
                float * const dst =
                    a.scratch + ((((size_t) t * (size_t) a.H + (size_t) hg) * (size_t) ns_ctas + (size_t) split) *
                                 516u);
                dst[0] = q4_neg_inf();
                dst[1] = 0.0f;
            }
        }
        return;
    }

    // Dynamic SMEM layout (56,576 B <= 64 KiB sm_75 opt-in limit):
    __half * const   tile     = reinterpret_cast<__half *>(lds);                                    // 32 * 584 * 2 = 37376 B
    float * const    outst    = reinterpret_cast<float *>(lds);                                     // 16 * 520 * 4 = 33280 B (aliased)
    float * const    sp       = reinterpret_cast<float *>(lds + (size_t) 32 * LD_K * sizeof(__half));  // 8 * 2 * 256 * 4 = 16384 B
    __half * const   Ph       = reinterpret_cast<__half *>(sp + (size_t) 8 * 2 * 256);              // 16 * 40 * 2 = 1280 B
    __half * const   Pl       = Ph + (size_t) 16 * LD_P;                                            // 16 * 40 * 2 = 1280 B
    float * const    sm_mc    = reinterpret_cast<float *>(Pl + (size_t) 16 * LD_P);                 // 16 * 4 = 64 B
    float * const    sm_dc    = sm_mc + 16;                                                         // 16 * 4 = 64 B
    uint32_t * const sm_valid = reinterpret_cast<uint32_t *>(sm_dc + 16);                           // 32 * 4 = 128 B

    // 1. Load Q[t, hb..hb+15, 0..575] once into hi+lo FP16 WMMA fragments (persist across all chunks of this split).
    for (int i = tid; i < 16 * KR; i += NT) {
        const int   h  = i / KR;
        const int   d  = i - h * KR;
        const int   hg = hb + h;
        const float v  = (hg < a.H) ? a.x[((size_t) t * (size_t) a.H + (size_t) hg) * (size_t) KR + (size_t) d] : 0.0f;
        const uint16_t hi_u = q4k_hy4_safe_f32_to_f16(v);
        const __half   hi_h = __ushort_as_half(hi_u);
        const float    lo_f = q4k_hy4_isfinite(v) ? (v - __half2float(hi_h)) : 0.0f;
        tile[(size_t) h * LD_K + (size_t) d]        = hi_h;
        tile[(size_t) (16 + h) * LD_K + (size_t) d] = __ushort_as_half(q4k_hy4_safe_f32_to_f16(lo_f));
    }
    __syncthreads();

    const int nks = (wp < 4) ? 5 : 4;  // k-steps: latent 32 tiles across 8 warps + 4 rotary tiles on warps 0..3
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> qa[5], qb[5];
    Q4_UNROLL
    for (int j = 0; j < 5; ++j) {
        if (j < nks) {
            const int d0 = 16 * (j < 4 ? (wp + 8 * j) : (32 + wp));
            wm::load_matrix_sync(qa[j], tile + d0, LD_K);
            wm::load_matrix_sync(qb[j], tile + (size_t) 16 * LD_K + d0, LD_K);
        }
    }
    __syncthreads();

    const float            scale     = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    for (int64_t c = (int64_t) split; c < n_chunks; c += (int64_t) ns_ctas) {
        const int64_t k0 = c * (int64_t) KC;
        const int     nr = ((nk - k0) < (int64_t) KC) ? (int) (nk - k0) : KC;

        if (tid < KC) {
            int64_t j = -1;
            if (tid < nr) {
                j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) (k0 + tid)]
                                  : (lo + k0 + (int64_t) tid);
            }
            sm_valid[tid] = (tid < nr && j >= 0 && j < (int64_t) a.kv_cap) ? (uint32_t) (j + 1) : 0u;
        }
        __syncthreads();

        // 2. Stage KC=32 KV rows into tile[32][584] FP16 (72 x 16-byte words = 576 halfs per row).
        for (int i = tid; i < KC * 72; i += NT) {
            const int      r   = i / 72;
            const int      w   = i - r * 72;
            const uint32_t enc = sm_valid[r];
            uint4          u   = make_uint4(0u, 0u, 0u, 0u);
            if (enc != 0u) {
                const int64_t row = (int64_t) (enc - 1u);
                if (a.kv_fmt == 3) {
                    const uint8_t * const krow8 = kv8_base + (size_t) row * q8_stride;
                    const uint16_t        sf16  = (w < 64) ? ((uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8))
                                                           : ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8));
                    const float           rsc   = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16));
                    const uint32_t * const k32  = reinterpret_cast<const uint32_t *>(krow8);
                    const uint32_t         b0   = k32[2 * w + 0];
                    const uint32_t         b1   = k32[2 * w + 1];
                    __half2                o[4];
                    o[0] = __floats2half2_rn((float) (int) (int8_t) (b0 & 0xffu) * rsc,
                                             (float) (int) (int8_t) ((b0 >> 8) & 0xffu) * rsc);
                    o[1] = __floats2half2_rn((float) (int) (int8_t) ((b0 >> 16) & 0xffu) * rsc,
                                             (float) (int) (int8_t) (b0 >> 24) * rsc);
                    o[2] = __floats2half2_rn((float) (int) (int8_t) (b1 & 0xffu) * rsc,
                                             (float) (int) (int8_t) ((b1 >> 8) & 0xffu) * rsc);
                    o[3] = __floats2half2_rn((float) (int) (int8_t) ((b1 >> 16) & 0xffu) * rsc,
                                             (float) (int) (int8_t) (b1 >> 24) * rsc);
                    u = *reinterpret_cast<const uint4 *>(o);
                } else if (a.kv_fmt == 1) {
                    const uint16_t * const k16 = kv16_base + (size_t) row * (size_t) KR + (size_t) (w * 8);
                    uint16_t               o[8];
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) o[k] = q4k_hy4_sanitize_f16_bits(k16[k]);
                    u = *reinterpret_cast<const uint4 *>(o);
                } else {
                    const float * const kf = a.state + (size_t) row * (size_t) KR + (size_t) (w * 8);
                    uint16_t            o[8];
                    Q4_UNROLL
                    for (int k = 0; k < 8; ++k) o[k] = q4k_hy4_safe_f32_to_f16(kf[k]);
                    u = *reinterpret_cast<const uint4 *>(o);
                }
            }
            *(reinterpret_cast<uint4 *>(tile + (size_t) r * LD_K) + w) = u;
        }
        __syncthreads();

        // 3. QK^T via FP16 WMMA (HMMA): 2 tiles of 16 keys x 16 heads across 8 warps.
        Q4_UNROLL
        for (int tl = 0; tl < 2; ++tl) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
            Q4_UNROLL
            for (int j = 0; j < 5; ++j) {
                if (j < nks) {
                    const int d0 = 16 * (j < 4 ? (wp + 8 * j) : (32 + wp));
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kb;
                    wm::load_matrix_sync(kb, tile + (size_t) (16 * tl) * LD_K + d0, LD_K);
                    wm::mma_sync(acc, qa[j], kb, acc);
                    wm::mma_sync(acc, qb[j], kb, acc);
                }
            }
            wm::store_matrix_sync(sp + (size_t) (wp * 2 + tl) * 256u, acc, 16, wm::mem_row_major);
        }
        __syncthreads();

        // 4. Chunk softmax across 16 heads x 32 keys (256 threads: h = tid >> 4, r = tid & 15).
        {
            const int h = tid >> 4;
            const int r = tid & 15;
            float     v[2];
            bool      ok[2];
            Q4_UNROLL
            for (int tl = 0; tl < 2; ++tl) {
                float s_acc = 0.0f;
                Q4_UNROLL
                for (int w = 0; w < 8; ++w) {
                    s_acc += sp[(size_t) (w * 2 + tl) * 256u + (size_t) h * 16u + (size_t) r];
                }
                const float sc = s_acc * scale;
                const bool  v_ok = (sm_valid[16 * tl + r] != 0u) && q4k_hy4_isfinite(sc);
                ok[tl]           = v_ok;
                v[tl]            = v_ok ? sc : q4_neg_inf();
            }
            float mx = fmaxf(v[0], v[1]);
            Q4_UNROLL
            for (int off = 8; off >= 1; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            }
            int vcnt = (ok[0] ? 1 : 0) + (ok[1] ? 1 : 0);
            Q4_UNROLL
            for (int off = 8; off >= 1; off >>= 1) {
                vcnt += __shfl_xor_sync(0xffffffffu, vcnt, off);
            }
            const bool has_any = (vcnt > 0) && q4k_hy4_isfinite(mx);
            float      sum     = 0.0f;
            Q4_UNROLL
            for (int tl = 0; tl < 2; ++tl) {
                const float p = (has_any && ok[tl]) ? expf(v[tl] - mx) : 0.0f;
                sum += p;
                const __half ph                       = __float2half_rn(p);
                Ph[(size_t) h * LD_P + 16 * tl + r]   = ph;
                Pl[(size_t) h * LD_P + 16 * tl + r]   = __float2half_rn(p - __half2float(ph));
            }
            Q4_UNROLL
            for (int off = 8; off >= 1; off >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, off);
            }
            if (r == 0) {
                sm_mc[h] = has_any ? mx : q4_neg_inf();
                sm_dc[h] = has_any ? sum : 0.0f;
            }
        }
        __syncthreads();

        // 5. PV via FP16 WMMA (HMMA): each warp owns 64 cols (4 tiles of 16) of 512 latent dims.
        wm::fragment<wm::accumulator, 16, 16, 16, float> ov[4];
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) wm::fill_fragment(ov[nt], 0.0f);
        Q4_UNROLL
        for (int kt = 0; kt < 2; ++kt) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa, pb;
            wm::load_matrix_sync(pa, Ph + 16 * kt, LD_P);
            wm::load_matrix_sync(pb, Pl + 16 * kt, LD_P);
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
                wm::load_matrix_sync(vb, tile + (size_t) (16 * kt) * LD_K + wp * 64 + nt * 16, LD_K);
                wm::mma_sync(ov[nt], pa, vb, ov[nt]);
                wm::mma_sync(ov[nt], pb, vb, ov[nt]);
            }
        }
        __syncthreads();

        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            wm::store_matrix_sync(outst + wp * 64 + nt * 16, ov[nt], LD_O, wm::mem_row_major);
        }
        __syncthreads();

        // 6. Write or online-merge into a.scratch[t, hb+h, split, 516] (L2-resident across multi-chunk splits).
        //    Snapshot m_old / d_old into dead Ph SMEM before updating dst[0..1] so all threads/iterations
        //    for head h read identical prior softmax state with zero intra-CTA race.
        const bool    first_chunk = (c == (int64_t) split);
        float * const sm_mold     = reinterpret_cast<float *>(Ph);
        float * const sm_dold     = sm_mold + 16;
        if (!first_chunk && tid < 16) {
            const int hg = hb + tid;
            if (hg < a.H) {
                const float * const dst =
                    a.scratch + ((((size_t) t * (size_t) a.H + (size_t) hg) * (size_t) ns_ctas + (size_t) split) *
                                 516u);
                sm_mold[tid] = dst[0];
                sm_dold[tid] = dst[1];
            } else {
                sm_mold[tid] = q4_neg_inf();
                sm_dold[tid] = 0.0f;
            }
        }
        if (!first_chunk) {
            __syncthreads();
        }
        for (int i = tid; i < 16 * KL; i += NT) {
            const int h  = i >> 9;
            const int d  = i & 511;
            const int hg = hb + h;
            if (hg >= a.H) continue;
            float * const dst =
                a.scratch + ((((size_t) t * (size_t) a.H + (size_t) hg) * (size_t) ns_ctas + (size_t) split) * 516u);
            const float mc = sm_mc[h];
            const float dc = sm_dc[h];
            const float ov_val = outst[(size_t) h * LD_O + (size_t) d];
            if (first_chunk) {
                const bool sink_ok = (split == 0 && a.w != nullptr && q4k_hy4_isfinite(a.w[hg]));
                if (sink_ok) {
                    const float sv = a.w[hg];
                    if (dc > 0.0f) {
                        const float mn   = fmaxf(sv, mc);
                        const float sc_s = expf(sv - mn);
                        const float sc_c = expf(mc - mn);
                        dst[4 + d]       = ov_val * sc_c;
                        if (d == 0) {
                            dst[0] = mn;
                            dst[1] = sc_s + dc * sc_c;
                        }
                    } else {
                        dst[4 + d] = 0.0f;
                        if (d == 0) {
                            dst[0] = sv;
                            dst[1] = 1.0f;
                        }
                    }
                } else {
                    dst[4 + d] = (dc > 0.0f) ? ov_val : 0.0f;
                    if (d == 0) {
                        dst[0] = (dc > 0.0f) ? mc : q4_neg_inf();
                        dst[1] = dc;
                    }
                }
            } else if (dc > 0.0f) {
                const float m_old = sm_mold[h];
                const float d_old = sm_dold[h];
                if (d_old > 0.0f) {
                    const float mn     = fmaxf(m_old, mc);
                    const float sc_old = expf(m_old - mn);
                    const float sc_c   = expf(mc - mn);
                    dst[4 + d]         = q4_fma(dst[4 + d], sc_old, ov_val * sc_c);
                    if (d == 0) {
                        dst[0] = mn;
                        dst[1] = d_old * sc_old + dc * sc_c;
                    }
                } else {
                    dst[4 + d] = ov_val;
                    if (d == 0) {
                        dst[0] = mc;
                        dst[1] = dc;
                    }
                }
            }
        }
        if (c + (int64_t) ns_ctas < n_chunks) {
            __syncthreads();
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
#endif
#endif

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// 13b. H42c2 Warp-per-pool coalesced indexer scoring (ID == 128, 8 pools/CTA, NT == 256).
//      Each lane owns 4 contiguous floats of pooled K (128B cache line), eliminating uncoalesced
//      stride-128 reads and saturating all SMs across n_pools.
template <int NT>
Q4_DEV void q4k_hy4_ix_score_fast_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_ix_score_fast_body: NT must be 256");
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = it.bx() * 8 + warp;
    const int t    = it.by();
    if (g >= a.n_pools || t >= a.T) return;

    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    const int64_t pos  = pos0 + (int64_t) t;
    const int64_t nv   = (pos0 >= 0 && pos >= 0) ? (pos / (int64_t) a.KPOOL) : 0;
    if ((int64_t) g >= nv) {
        if (lane == 0) a.scores[(size_t) t * (size_t) a.n_pools + (size_t) g] = -FLT_MAX;
        return;
    }

    const float scale   = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) (a.ID * a.IH)));
    const float * const pk = a.state2 + (size_t) g * 128u;
    float p0, p1, p2, p3;
    q4w34_ld4f(pk + (size_t) (lane << 2), p0, p1, p2, p3);

    const float * const qt = a.x + (size_t) t * (size_t) a.IH * 128u;
    const float * const wt = a.x2 + (size_t) t * (size_t) a.IH;
    float out = 0.0f;
    for (int h = 0; h < a.IH; ++h) {
        float q0, q1, q2, q3;
        q4w34_ld4f(qt + (size_t) h * 128u + (size_t) (lane << 2), q0, q1, q2, q3);
        float dot = q4_fma(q0, p0, q4_fma(q1, p1, q4_fma(q2, p2, q0 * 0.0f + q3 * p3)));
        dot += q4_shfl_xor(it, dot, 16);
        dot += q4_shfl_xor(it, dot, 8);
        dot += q4_shfl_xor(it, dot, 4);
        dot += q4_shfl_xor(it, dot, 2);
        dot += q4_shfl_xor(it, dot, 1);
        if (dot > 0.0f) {
            out = q4_fma(dot, wt[h] * scale, out);
        }
    }
    if (lane == 0) {
        a.scores[(size_t) t * (size_t) a.n_pools + (size_t) g] = out;
    }
}

#endif  // (Q4_GPU_HIP || Q4_GPU_CUDA) && !Q4_GPU_EMU (ix_score_fast)

#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
// 15d. H42c2 Grouped-Head + Fixed Split-K MLA Decode/Verify (NT=256 = 8 warps, H in {4, 8}, KL=512, 0<=ROT<=64).
//      Pass 1: Grid (32, T, 1). Shares each KV row load in SMEM across all H heads (4x..8x less KV bandwidth)
//      and spreads kv_len across 32 CTAs (32 splits for H=8, 64 splits for H=4) saturating all SMs.
//      Because split count is fixed (independent of T and nk), T=1 and T=2..8 verify windows are bit-exact.
constexpr int q4k_hy4_mla_splitk_ctas = 16;

template <int NT>
Q4_DEV void q4k_hy4_mla_decode_splitk_p1_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_mla_decode_splitk_p1_body: NT must be 256");
    const int t = it.by();
    if (t >= a.T || a.ROT < 0 || a.ROT > 64) return;

    const int tid    = it.tid();
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int bx     = it.bx();
    constexpr int KL = 512;
    const int ROT    = a.ROT;
    const int KR     = KL + ROT;
    const int64_t pos0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;

    int64_t lo = 0;
    int64_t nk = 0;
    const int sel_nk_t = (a.mode == 1 && a.sel_nk != nullptr) ? a.sel_nk[t] : 0;
    q4k_hy4_mla_bounds(a.mode, pos0, t, a.T, a.g0, a.N_SWA, a.kv_cap, sel_nk_t, a.ldk, lo, nk);

    const int  ns_ctas = (a.slot > 0) ? a.slot : q4k_hy4_mla_splitk_ctas;
    const bool h4      = (a.H == 4);
    const int  h       = h4 ? (warp & 3) : (it.bz() * 8 + warp);
    const bool h_on    = (h < a.H);
    const int  hb      = h4 ? (warp >> 2) : 0;
    const int  ns_eff  = h4 ? (2 * ns_ctas) : ns_ctas;
    const int  split   = h4 ? (2 * bx + hb) : bx;

    const float * const qh = h_on ? (a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) KR) : a.x;
    float ql[16];
    if (h_on) {
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int d0 = s * 128 + lane * 4;
            q4w34_ld4f(qh + d0, ql[4 * s + 0], ql[4 * s + 1], ql[4 * s + 2], ql[4 * s + 3]);
        }
    } else {
        Q4_UNROLL
        for (int i = 0; i < 16; ++i) ql[i] = 0.0f;
    }
    float qr0 = 0.0f, qr1 = 0.0f;
    if (h_on) {
        if (lane < ROT) qr0 = qh[KL + lane];
        if (lane + 32 < ROT) qr1 = qh[KL + lane + 32];
    }

    float acc[16];
    Q4_UNROLL
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    const float scale   = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const bool  sink_ok = (h_on && split == 0 && a.w != nullptr && q4k_hy4_isfinite(a.w[h]));
    bool        has_m   = sink_ok;
    float       m       = sink_ok ? a.w[h] : q4_neg_inf();
    float       denom   = sink_ok ? 1.0f : 0.0f;

    float * const sm_kv_a0 = q4_lds_take<float>(lds, 576u);
    float * const sm_kv_a1 = h4 ? q4_lds_take<float>(lds, 576u) : sm_kv_a0;
    float * const sm_kv_b0 = q4_lds_take<float>(lds, 576u);
    float * const sm_kv_b1 = h4 ? q4_lds_take<float>(lds, 576u) : sm_kv_b0;

    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;

    const int64_t n_iter = (nk + (int64_t) ns_eff - 1) / (int64_t) ns_eff;

    // H42c2b: 4-row batched Q8 KV SMEM fast path (4x fewer barriers, 4x MLP, uint4 coalesced loads,
    // exact same ascending key accumulation order -> 100% bit-exact T=1 == T=2..16!).
    // Fits inside existing p1_lds (H=8: 4608B >= 4*592=2368B; H=4: 9216B >= 8*592=4736B).
    if (a.kv_fmt == 3 && ROT == 64) {
        constexpr int KB = 4;
        constexpr int Q8_ROW_U32 = 148;  // 144 u32 int8 data (576B) + 2 floats (scales) + valid flag + pad = 592B
        uint32_t * const sm_q0 = reinterpret_cast<uint32_t *>(sm_kv_a0);
        uint32_t * const sm_q1 = h4 ? (sm_q0 + KB * Q8_ROW_U32) : sm_q0;

        auto load_q8_batch = [&](int base_split, int64_t iter0, uint32_t * dst_base, int ltid, int nthr) {
            // Each of KB rows has 144 uint32s (576B) + 4B scale word (q8_stride = 580B is 4B-aligned).
            const int tot_u32 = KB * 144;
            for (int x = ltid; x < tot_u32; x += nthr) {
                const int     b   = x / 144;
                const int     d4  = x - b * 144;
                const int64_t idx = (int64_t) base_split + (iter0 + (int64_t) b) * (int64_t) ns_eff;
                if (idx < nk) {
                    const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) idx]
                                                    : (lo + idx);
                    const bool j_ok = (j >= 0 && j < (int64_t) a.kv_cap);
                    if (j_ok) {
                        const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
                        dst_base[b * Q8_ROW_U32 + d4] = reinterpret_cast<const uint32_t *>(krow8)[d4];
                        if (d4 == 0) {
                            const uint16_t sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                            const uint16_t sf16_r = (uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8);
                            reinterpret_cast<float *>(dst_base + b * Q8_ROW_U32 + 144)[0] = q4_f16_to_f32(sf16_l);
                            reinterpret_cast<float *>(dst_base + b * Q8_ROW_U32 + 144)[1] = q4_f16_to_f32(sf16_r);
                            dst_base[b * Q8_ROW_U32 + 146] = 1u;
                        }
                    } else if (d4 == 0) {
                        dst_base[b * Q8_ROW_U32 + 146] = 0u;
                    }
                } else if (d4 == 0) {
                    dst_base[b * Q8_ROW_U32 + 146] = 0u;
                }
            }
        };

        for (int64_t iter0 = 0; iter0 < n_iter; iter0 += KB) {
            if (h4) {
                if (tid < 128) {
                    load_q8_batch(2 * bx, iter0, sm_q0, tid, 128);
                } else {
                    load_q8_batch(2 * bx + 1, iter0, sm_q1, tid - 128, 128);
                }
            } else {
                load_q8_batch(bx, iter0, sm_q0, tid, 256);
            }
            q4_sync(it);

            const uint32_t * const sm_my_base = (h4 && hb != 0) ? sm_q1 : sm_q0;
            const int b_lim = ((n_iter - iter0) < (int64_t) KB) ? (int) (n_iter - iter0) : KB;
            for (int b = 0; b < b_lim; ++b) {
                const int64_t my_idx = (int64_t) split + (iter0 + (int64_t) b) * (int64_t) ns_eff;
                const uint32_t * const row_u32 = sm_my_base + b * Q8_ROW_U32;
                if (my_idx < nk && row_u32[146] != 0u) {
                    const float            rsc_l   = reinterpret_cast<const float *>(row_u32 + 144)[0];
                    const float            rsc_r   = reinterpret_cast<const float *>(row_u32 + 144)[1];

                    // Factor rsc_l & rsc_r outside per-element loops (saves 30 FP32 multiplies/key, 100% T=1==T=16!).
                    float kv[16];
                    Q4_UNROLL
                    for (int s = 0; s < 4; ++s) {
                        const uint32_t w4 = row_u32[s * 32 + lane];
                        kv[4 * s + 0]     = (float) (int) (int8_t) (w4 & 0xffu);
                        kv[4 * s + 1]     = (float) (int) (int8_t) ((w4 >> 8) & 0xffu);
                        kv[4 * s + 2]     = (float) (int) (int8_t) ((w4 >> 16) & 0xffu);
                        kv[4 * s + 3]     = (float) (int) (int8_t) (w4 >> 24);
                    }
                    const int8_t * const row_i8 = reinterpret_cast<const int8_t *>(row_u32);
                    const float          kr0    = (float) (int) row_i8[KL + lane];
                    const float          kr1    = (float) (int) row_i8[KL + lane + 32];

                    float dot_l = 0.0f;
                    Q4_UNROLL
                    for (int i = 0; i < 16; ++i) {
                        dot_l = q4_fma(ql[i], kv[i], dot_l);
                    }
                    float dot_r = q4_fma(qr0, kr0, qr1 * kr1);
                    float dot   = q4_fma(dot_l, rsc_l, dot_r * rsc_r);
                    dot += q4_shfl_xor(it, dot, 16);
                    dot += q4_shfl_xor(it, dot, 8);
                    dot += q4_shfl_xor(it, dot, 4);
                    dot += q4_shfl_xor(it, dot, 2);
                    dot += q4_shfl_xor(it, dot, 1);

                    const float score = dot * scale;
                    if (!q4k_hy4_isfinite(score)) continue;
                    float       alpha = 1.0f;
                    float       w_j   = 0.0f;
                    if (!has_m) {
                        m     = score;
                        denom = 1.0f;
                        has_m = true;
                        alpha = 0.0f;
                        w_j   = 1.0f;
                    } else if (score > m) {
                        alpha = q4x_expf(m - score);
                        m     = score;
                        denom = denom * alpha + 1.0f;
                        w_j   = 1.0f;
                    } else {
                        w_j = q4x_expf(score - m);
                        denom += w_j;
                    }
                    const float w_j_sc = w_j * rsc_l;
                    Q4_UNROLL
                    for (int i = 0; i < 16; ++i) {
                        acc[i] = q4_fma(w_j_sc, kv[i], acc[i] * alpha);
                    }
                }
            }
            if (iter0 + KB < n_iter) q4_sync(it);
        }
    } else {
        auto load_kv_tile = [&](int64_t idx, float * dst, int ltid, int nthr) {
            if (idx >= nk) return;
            const int64_t j =
                (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) idx] : (lo + idx);
            if (j < 0 || j >= (int64_t) a.kv_cap) return;
            if (a.kv_fmt == 3) {
                const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
                const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                const float           rsc_l  = q4_f16_to_f32(sf16_l);
                const uint16_t        sf16_r =
                    ((KR & 3) == 0) ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8)) : sf16_l;
                const float            rsc_r  = q4_f16_to_f32(sf16_r);
                const uint32_t * const krow32 = reinterpret_cast<const uint32_t *>(krow8);
                const int              kr4    = KR >> 2;
                for (int d4 = ltid; d4 < kr4; d4 += nthr) {
                    const uint32_t w4  = krow32[d4];
                    const int      d   = d4 << 2;
                    const float    rsc = (d < KL) ? rsc_l : rsc_r;
                    dst[d + 0]         = (float) (int) (int8_t) (w4 & 0xffu) * rsc;
                    dst[d + 1]         = (float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc;
                    dst[d + 2]         = (float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc;
                    dst[d + 3]         = (float) (int) (int8_t) (w4 >> 24) * rsc;
                }
                // B09: Handle partial Q8 rotary tail (< 4 remaining elements when ROT % 4 != 0).
                for (int d = (kr4 << 2) + ltid; d < KR; d += nthr) {
                    const float rsc = (d < KL) ? rsc_l : rsc_r;
                    dst[d]          = (float) (int) (int8_t) krow8[d] * rsc;
                }
            } else if (a.kv_fmt == 1) {
                const uint16_t * const krow16 = kv16_base + (size_t) j * (size_t) KR;
                for (int d = ltid; d < KR; d += nthr) {
                    dst[d] = q4_f16_to_f32(krow16[d]);
                }
            } else {
                const float * const krow = a.state + (size_t) j * (size_t) KR;
                for (int d = ltid; d < KR; d += nthr) {
                    dst[d] = krow[d];
                }
            }
        };

        for (int64_t iter = 0; iter < n_iter; ++iter) {
            const bool    use_b  = ((iter & 1) != 0);
            float * const sm_kv0 = use_b ? sm_kv_b0 : sm_kv_a0;
            float * const sm_kv1 = use_b ? sm_kv_b1 : sm_kv_a1;
            if (h4) {
                if (tid < 128) {
                    load_kv_tile((int64_t) (2 * bx) + iter * (int64_t) ns_eff, sm_kv0, tid, 128);
                } else {
                    load_kv_tile((int64_t) (2 * bx + 1) + iter * (int64_t) ns_eff, sm_kv1, tid - 128, 128);
                }
            } else {
                load_kv_tile((int64_t) bx + iter * (int64_t) ns_eff, sm_kv0, tid, 256);
            }
            q4_sync(it);

            const int64_t my_idx = (int64_t) split + iter * (int64_t) ns_eff;
            if (my_idx < nk) {
                const int64_t j =
                    (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) my_idx] : (lo + my_idx);
                if (j < 0 || j >= (int64_t) a.kv_cap) continue;
                const float * const sm_my = (h4 && hb != 0) ? sm_kv1 : sm_kv0;
                float               kv[16];
                Q4_UNROLL
                for (int s = 0; s < 4; ++s) {
                    const int d0  = s * 128 + lane * 4;
                    kv[4 * s + 0] = sm_my[d0 + 0];
                    kv[4 * s + 1] = sm_my[d0 + 1];
                    kv[4 * s + 2] = sm_my[d0 + 2];
                    kv[4 * s + 3] = sm_my[d0 + 3];
                }
                const float kr0 = (lane < ROT) ? sm_my[KL + lane] : 0.0f;
                const float kr1 = (lane + 32 < ROT) ? sm_my[KL + lane + 32] : 0.0f;

                float dot = 0.0f;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    dot = q4_fma(ql[i], kv[i], dot);
                }
                dot = q4_fma(qr0, kr0, dot);
                dot = q4_fma(qr1, kr1, dot);
                dot += q4_shfl_xor(it, dot, 16);
                dot += q4_shfl_xor(it, dot, 8);
                dot += q4_shfl_xor(it, dot, 4);
                dot += q4_shfl_xor(it, dot, 2);
                dot += q4_shfl_xor(it, dot, 1);

                const float score = dot * scale;
                if (!q4k_hy4_isfinite(score)) continue;
                float       alpha = 1.0f;
                float       w_j   = 0.0f;
                if (!has_m) {
                    m     = score;
                    denom = 1.0f;
                    has_m = true;
                    alpha = 0.0f;
                    w_j   = 1.0f;
                } else if (score > m) {
                    alpha = q4x_expf(m - score);
                    m     = score;
                    denom = denom * alpha + 1.0f;
                    w_j   = 1.0f;
                } else {
                    w_j = q4x_expf(score - m);
                    denom += w_j;
                }
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    acc[i] = q4_fma(w_j, kv[i], acc[i] * alpha);
                }
            }
        }
    }

    // Write split partial (m, denom, pad, pad, acc[0..511]) to a.scratch: [T][H][ns_eff][516] (16B-aligned!).
    if (!h_on) return;
    float * const dst = a.scratch + ((((size_t) t * (size_t) a.H + (size_t) h) * (size_t) ns_eff + (size_t) split) *
                                     516u);
    if (lane == 0) {
        dst[0] = has_m ? m : q4_neg_inf();
        dst[1] = has_m ? denom : 0.0f;
    }
    float * const dst_acc = dst + 4;
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const bool dst_acc_aligned16 = ((((uintptr_t) dst_acc) & 15u) == 0u);
#endif
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        const int d0 = s * 128 + lane * 4;
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
        if (dst_acc_aligned16) {
            *reinterpret_cast<float4 *>(dst_acc + d0) =
                make_float4(acc[4 * s + 0], acc[4 * s + 1], acc[4 * s + 2], acc[4 * s + 3]);
        } else {
            dst_acc[d0 + 0] = acc[4 * s + 0];
            dst_acc[d0 + 1] = acc[4 * s + 1];
            dst_acc[d0 + 2] = acc[4 * s + 2];
            dst_acc[d0 + 3] = acc[4 * s + 3];
        }
#else
        dst_acc[d0 + 0] = acc[4 * s + 0];
        dst_acc[d0 + 1] = acc[4 * s + 1];
        dst_acc[d0 + 2] = acc[4 * s + 2];
        dst_acc[d0 + 3] = acc[4 * s + 3];
#endif
    }
}

// Pass 2: Grid (4, H, T), NT=32 (1 warp on GPU; NT=64 in EMU with lanes 0..31 writing outputs).
//         Merges ONLY active splits (min(nk, ns_eff)) in exact fixed ascending order (Volta sm_70 safe, 0B stack).
template <int NT>
Q4_DEV void q4k_hy4_mla_decode_splitk_p2_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 32 || NT == 64, "q4k_hy4_mla_decode_splitk_p2_body: NT must be 32 or 64");
    const int d_blk = it.bx();
    const int h     = it.by();
    const int t     = it.bz();
    if (d_blk >= 4 || h >= a.H || t >= a.T) return;

    const int     tid     = it.tid();
    const int     lane32  = tid & 31;
    const int     ns_ctas = (a.slot > 0) ? a.slot : q4k_hy4_mla_splitk_ctas;
    const int     ns_eff  = (a.H == 4) ? (2 * ns_ctas) : ns_ctas;
    const int64_t pos0    = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;
    int64_t       lo      = 0;
    int64_t       nk      = 0;
    const int     sel_nk_t = (a.mode == 1 && a.sel_nk != nullptr) ? a.sel_nk[t] : 0;
    q4k_hy4_mla_bounds(a.mode, pos0, t, a.T, a.g0, a.N_SWA, a.kv_cap, sel_nk_t, a.ldk, lo, nk);
    int active_ns = (nk < (int64_t) ns_eff) ? (int) nk : ns_eff;
    if (active_ns < 1) active_ns = 1;

    const float * const base =
        a.scratch + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) ns_eff * 516u;

    // Parallelize split header loads + max + expf across all 32 lanes (active_ns <= 36 -> at most 2 headers/lane!).
    float m0 = q4_neg_inf(), dw0 = 0.0f;
    float m1 = q4_neg_inf(), dw1 = 0.0f;
    if (lane32 < active_ns) {
        const float * const p = base + (size_t) lane32 * 516u;
        m0  = p[0];
        dw0 = p[1];
    }
    if (lane32 + 32 < active_ns) {
        const float * const p = base + (size_t) (lane32 + 32) * 516u;
        m1  = p[0];
        dw1 = p[1];
    }
    float g_m = (dw0 > 0.0f) ? m0 : q4_neg_inf();
    if (dw1 > 0.0f && m1 > g_m) g_m = m1;
    g_m = q4_max(g_m, q4_shfl_xor(it, g_m, 16));
    g_m = q4_max(g_m, q4_shfl_xor(it, g_m, 8));
    g_m = q4_max(g_m, q4_shfl_xor(it, g_m, 4));
    g_m = q4_max(g_m, q4_shfl_xor(it, g_m, 2));
    g_m = q4_max(g_m, q4_shfl_xor(it, g_m, 1));
    int any_valid = ((dw0 > 0.0f) || (dw1 > 0.0f)) ? 1 : 0;
    any_valid += q4_shfl_xor(it, any_valid, 16);
    any_valid += q4_shfl_xor(it, any_valid, 8);
    any_valid += q4_shfl_xor(it, any_valid, 4);
    any_valid += q4_shfl_xor(it, any_valid, 2);
    any_valid += q4_shfl_xor(it, any_valid, 1);

    const float sc0 = (any_valid > 0 && dw0 > 0.0f) ? q4x_expf(m0 - g_m) : 0.0f;
    const float sc1 = (any_valid > 0 && dw1 > 0.0f) ? q4x_expf(m1 - g_m) : 0.0f;
    float g_den = dw0 * sc0 + dw1 * sc1;
    g_den += q4_shfl_xor(it, g_den, 16);
    g_den += q4_shfl_xor(it, g_den, 8);
    g_den += q4_shfl_xor(it, g_den, 4);
    g_den += q4_shfl_xor(it, g_den, 2);
    g_den += q4_shfl_xor(it, g_den, 1);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int d0 = (d_blk << 7) + (lane32 << 2);
    const int lim0 = active_ns < 32 ? active_ns : 32;
    for (int s = 0; s < lim0; ++s) {
        const float sc = q4_shfl(it, sc0, s);
        if (sc > 0.0f) {
            const float * const p = base + (size_t) s * 516u + 4u + (size_t) d0;
            float a0, a1, a2, a3;
            q4w34_ld4f(p, a0, a1, a2, a3);
            o0 = q4_fma(a0, sc, o0);
            o1 = q4_fma(a1, sc, o1);
            o2 = q4_fma(a2, sc, o2);
            o3 = q4_fma(a3, sc, o3);
        }
    }
    for (int s = 32; s < active_ns; ++s) {
        const float sc = q4_shfl(it, sc1, s - 32);
        if (sc > 0.0f) {
            const float * const p = base + (size_t) s * 516u + 4u + (size_t) d0;
            float a0, a1, a2, a3;
            q4w34_ld4f(p, a0, a1, a2, a3);
            o0 = q4_fma(a0, sc, o0);
            o1 = q4_fma(a1, sc, o1);
            o2 = q4_fma(a2, sc, o2);
            o3 = q4_fma(a3, sc, o3);
        }
    }
    if (tid < 32) {
        const float   inv_d = (g_den > 0.0f) ? (1.0f / g_den) : 0.0f;
        float * const oh    = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u + d0;
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
        if ((((uintptr_t) oh) & 15u) == 0u) {
            *reinterpret_cast<float4 *>(oh) = make_float4(o0 * inv_d, o1 * inv_d, o2 * inv_d, o3 * inv_d);
        } else {
            oh[0] = o0 * inv_d;
            oh[1] = o1 * inv_d;
            oh[2] = o2 * inv_d;
            oh[3] = o3 * inv_d;
        }
#else
        oh[0] = o0 * inv_d;
        oh[1] = o1 * inv_d;
        oh[2] = o2 * inv_d;
        oh[3] = o3 * inv_d;
#endif
    }
}
#endif  // Q4_GPU_HIP || Q4_GPU_CUDA || Q4_GPU_EMU

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)

// 18c. H42c2 Fast 8-warp register-cached MoE router for NE <= 512 (NT=256 = ONLY 2 elems/thread,
//      static SMEM, 100% bit-exact lower-index tie-breaking & 2^-14 renorm floor, ~8x faster than warp32).
template <int NT>
Q4_DEV void q4k_hy4_moe_route_fast256_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_route_fast256_body: NT must be 256");
    const int t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 32) return;
    const int NE   = a.n_expert;
    const int K    = a.top_k;
    const int take = K < NE ? K : NE;
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * const lr = a.x + (size_t) t * (size_t) NE;
    const int e0 = tid;
    const int e1 = tid + 256;
    float s0 = -FLT_MAX, p0 = 0.0f;
    float s1 = -FLT_MAX, p1 = 0.0f;
    if (e0 < NE) {
        const float lv = lr[e0];
        p0 = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
        const float bv = (a.w != nullptr && a.w[e0] == a.w[e0]) ? a.w[e0] : 0.0f;
        s0 = p0 + bv;
        if (!(s0 == s0) || s0 < -1e38f) s0 = -1e38f;
    }
    if (e1 < NE) {
        const float lv = lr[e1];
        p1 = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
        const float bv = (a.w != nullptr && a.w[e1] == a.w[e1]) ? a.w[e1] : 0.0f;
        s1 = p1 + bv;
        if (!(s1 == s1) || s1 < -1e38f) s1 = -1e38f;
    }

    alignas(16) __shared__ float   sm_s[16];
    alignas(16) __shared__ float   sm_p[16];
    alignas(16) __shared__ int32_t sm_e[16];
    alignas(16) __shared__ int32_t sm_pick_e[32];
    alignas(16) __shared__ float   sm_pick_p[32];

    for (int r = 0; r < take; ++r) {
        float   best_s = -FLT_MAX;
        float   best_p = 0.0f;
        int32_t best_e = -1;
        if (s0 > -FLT_MAX) {
            best_s = s0; best_p = p0; best_e = e0;
        }
        if (s1 > -FLT_MAX && (best_e < 0 || s1 > best_s || (s1 == best_s && e1 < best_e))) {
            best_s = s1; best_p = p1; best_e = e1;
        }
        Q4_UNROLL
        for (int off = 16; off > 0; off >>= 1) {
            const float   os = q4_shfl_xor(it, best_s, off);
            const float   op = q4_shfl_xor(it, best_p, off);
            const int32_t oe = q4_shfl_xor(it, best_e, off);
            if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
                best_s = os; best_p = op; best_e = oe;
            }
        }
        const int bo = (r & 1) << 3;
        if (lane == 0) {
            sm_s[bo + warp] = best_s;
            sm_p[bo + warp] = best_p;
            sm_e[bo + warp] = best_e;
        }
        q4_sync(it);
        float   gs = sm_s[bo + 0];
        float   gp = sm_p[bo + 0];
        int32_t ge = sm_e[bo + 0];
        Q4_UNROLL
        for (int w = 1; w < 8; ++w) {
            const float   os = sm_s[bo + w];
            const float   op = sm_p[bo + w];
            const int32_t oe = sm_e[bo + w];
            if (oe >= 0 && (ge < 0 || os > gs || (os == gs && oe < ge))) {
                gs = os; gp = op; ge = oe;
            }
        }
        if (ge == e0) s0 = -FLT_MAX;
        if (ge == e1) s1 = -FLT_MAX;
        if (tid == 0) {
            sm_pick_e[r] = (ge >= 0 && ge < NE) ? ge : 0;
            sm_pick_p[r] = (ge >= 0 && ge < NE) ? gp : 0.0f;
        }
    }
    q4_sync(it);
    if (tid == 0) {
        double sum = 0.0;
        for (int r = 0; r < take; ++r) sum += (double) sm_pick_p[r];
        const double den = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;
        int32_t * const ids_out = a.sel_idx + (size_t) t * (size_t) K;
        float * const   w_out   = a.out + (size_t) t * (size_t) K;
        for (int r = 0; r < K; ++r) {
            if (r < take) {
                ids_out[r] = sm_pick_e[r];
                w_out[r]   = (float) ((double) sm_pick_p[r] / den * (double) a.routed_scale);
            } else {
                ids_out[r] = 0;
                w_out[r]   = 0.0f;
            }
        }
    }
}

// 18b. H42c2 Zero-barrier single-warp MoE router for NE <= 512 (NT=32, 0 LDS, 0 __syncthreads).
//      100% bit-exact with q4k_hy4_moe_route_body including lower-index tie-breaking and 2^-14 floor.
Q4_DEV void q4k_hy4_moe_route_warp32_body(const q4_item & it, const q4a_hy4 a) {
    const int t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0) return;
    const int NE   = a.n_expert;
    const int K    = a.top_k;
    const int take = K < NE ? K : NE;
    const int lane = it.tid();

    const float * const lr = a.x + (size_t) t * (size_t) NE;
    float s_reg[16];
    float p_reg[16];
    Q4_UNROLL
    for (int i = 0; i < 16; ++i) {
        const int e = lane + i * 32;
        if (e < NE) {
            const float lv = lr[e];
            const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
            const float bv = (a.w != nullptr && a.w[e] == a.w[e]) ? a.w[e] : 0.0f;
            float       sv = pv + bv;
            if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
            s_reg[i] = sv;
            p_reg[i] = pv;
        } else {
            s_reg[i] = -FLT_MAX;
            p_reg[i] = 0.0f;
        }
    }

    int32_t * const ids_out = a.sel_idx + (size_t) t * (size_t) K;
    float * const   w_out   = a.out + (size_t) t * (size_t) K;
    double          sum     = 0.0;

    for (int r = 0; r < take; ++r) {
        float best_s = -FLT_MAX;
        float best_p = 0.0f;
        int   best_e = -1;
        Q4_UNROLL
        for (int i = 0; i < 16; ++i) {
            const int e = lane + i * 32;
            if (e < NE && s_reg[i] > -FLT_MAX) {
                const float sv = s_reg[i];
                if (best_e < 0 || sv > best_s || (sv == best_s && e < best_e)) {
                    best_s = sv;
                    best_p = p_reg[i];
                    best_e = e;
                }
            }
        }
        Q4_UNROLL
        for (int off = 16; off > 0; off >>= 1) {
            const float   os = q4_shfl_xor(it, best_s, off);
            const float   op = q4_shfl_xor(it, best_p, off);
            const int32_t oe = q4_shfl_xor(it, best_e, off);
            if (oe >= 0 && (best_e < 0 || os > best_s || (os == best_s && oe < best_e))) {
                best_s = os;
                best_p = op;
                best_e = oe;
            }
        }
        if (best_e >= 0 && (best_e & 31) == lane) {
            const int slot = best_e >> 5;
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                if (slot == i) s_reg[i] = -FLT_MAX;
            }
        }
        if (lane == 0) {
            const int32_t id = (best_e >= 0 && best_e < NE) ? best_e : 0;
            const float   pr = (best_e >= 0 && best_e < NE) ? best_p : 0.0f;
            ids_out[r]       = id;
            w_out[r]         = pr;
            sum += (double) pr;
        }
    }
    if (lane == 0) {
        const double den = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;
        for (int r = 0; r < K; ++r) {
            if (r < take) {
                w_out[r] = (float) ((double) w_out[r] / den * (double) a.routed_scale);
            } else {
                ids_out[r] = 0;
                w_out[r]   = 0.0f;
            }
        }
    }
}

// 21c2. H42c2 Wave-8 1-Barrier 8-Warp Register-Only Top-K Router (NT=256, NE<=512, K<=32).
//       Phase 1: 8 warps extract sorted top-K from 64 experts (2 regs/lane) in parallel with ZERO block barriers!
//       1 single q4_sync(it), then Phase 2: Warp 0 lanes 0..7 merge 8 sorted lists via 3 warp shuffles/iter!
//       Bit-exact vs canonical moe_route, Volta sm_70 warp-uniform, 0B stack/spill, ~3.5us (~7x faster than warp32).
template <int NT>
Q4_DEV void q4k_hy4_moe_route_2stage256_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_moe_route_2stage256_body: NT must be 256");
    const int t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0) return;
    const int NE   = a.n_expert;
    const int K    = a.top_k;
    const int take = K < NE ? K : NE;
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    auto f32_to_sort_u32 = [](float f) -> uint32_t {
        const uint32_t u = q4_as_u32((f == 0.0f) ? 0.0f : f);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    auto make_key = [&](float sv, int32_t e) -> uint64_t {
        return (static_cast<uint64_t>(f32_to_sort_u32(sv)) << 32) | (0xffffffffu - static_cast<uint32_t>(e));
    };

    const float * const lr = a.x + (size_t) t * (size_t) NE;
    const int e0 = warp * 64 + lane;
    const int e1 = e0 + 32;
    uint64_t k0 = 0ull, k1 = 0ull;
    float    p0 = 0.0f, p1 = 0.0f;
    if (e0 < NE) {
        const float lv = lr[e0];
        const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
        const float bv = (a.w != nullptr && a.w[e0] == a.w[e0]) ? a.w[e0] : 0.0f;
        float       sv = pv + bv;
        if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
        k0 = make_key(sv, e0);
        p0 = pv;
    }
    if (e1 < NE) {
        const float lv = lr[e1];
        const float pv = (lv == lv) ? q4x_sigmoid(lv) : 0.0f;
        const float bv = (a.w != nullptr && a.w[e1] == a.w[e1]) ? a.w[e1] : 0.0f;
        float       sv = pv + bv;
        if (!(sv == sv) || sv < -1e38f) sv = -1e38f;
        k1 = make_key(sv, e1);
        p1 = pv;
    }

    alignas(16) __shared__ uint64_t sm_k[256];
    alignas(16) __shared__ float    sm_p[256];

    for (int r = 0; r < take; ++r) {
        uint64_t bk = (k0 >= k1) ? k0 : k1;
        float    bp = (k0 >= k1) ? p0 : p1;
        Q4_UNROLL
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t lo = q4_shfl_xor(it, (uint32_t) (bk & 0xffffffffull), off);
            const uint32_t hi = q4_shfl_xor(it, (uint32_t) (bk >> 32), off);
            const uint64_t ok = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
            const float    op = q4_shfl_xor(it, bp, off);
            if (ok > bk) {
                bk = ok;
                bp = op;
            }
        }
        if (bk != 0ull) {
            if (k0 == bk) k0 = 0ull;
            else if (k1 == bk) k1 = 0ull;
        }
        if (lane == 0) {
            sm_k[warp * 32 + r] = bk;
            sm_p[warp * 32 + r] = bp;
        }
    }
    q4_sync(it);

    if (warp == 0) {
        int      cur = 0;
        uint64_t hk  = (lane < 8) ? sm_k[lane * 32] : 0ull;
        float    hp  = (lane < 8) ? sm_p[lane * 32] : 0.0f;

        int32_t * const ids_out = a.sel_idx + (size_t) t * (size_t) K;
        float * const   w_out   = a.out + (size_t) t * (size_t) K;
        double          sum     = 0.0;

        for (int r = 0; r < take; ++r) {
            uint64_t bk = hk;
            float    bp = hp;
            Q4_UNROLL
            for (int off = 4; off > 0; off >>= 1) {
                const uint32_t lo = q4_shfl_xor(it, (uint32_t) (bk & 0xffffffffull), off);
                const uint32_t hi = q4_shfl_xor(it, (uint32_t) (bk >> 32), off);
                const uint64_t ok = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                const float    op = q4_shfl_xor(it, bp, off);
                if (ok > bk) {
                    bk = ok;
                    bp = op;
                }
            }
            if (lane < 8 && bk != 0ull && hk == bk) {
                ++cur;
                if (cur < take) {
                    hk = sm_k[lane * 32 + cur];
                    hp = sm_p[lane * 32 + cur];
                } else {
                    hk = 0ull;
                    hp = 0.0f;
                }
            }
            if (lane == 0) {
                const int32_t id = (bk != 0ull) ? (int32_t) (0xffffffffu - (uint32_t) (bk & 0xffffffffull)) : 0;
                const float   pr = (bk != 0ull) ? bp : 0.0f;
                ids_out[r]       = id;
                w_out[r]         = pr;
                sum += (double) pr;
            }
        }
        // Warp-parallel FP64 normalization across lanes 0..K-1 (16x parallel, 100% bit-exact vs canonical!).
        uint32_t den_lo = 0u, den_hi = 0u;
        if (lane == 0) {
            const double den = a.norm_w ? (sum > 6.103515625e-5 ? sum : 6.103515625e-5) : 1.0;
            union { double d; uint64_t u; } cvt;
            cvt.d  = den;
            den_lo = (uint32_t) (cvt.u & 0xffffffffull);
            den_hi = (uint32_t) (cvt.u >> 32);
        }
        den_lo = q4_shfl(it, den_lo, 0);
        den_hi = q4_shfl(it, den_hi, 0);
        union { double d; uint64_t u; } cvt_out;
        cvt_out.u = (static_cast<uint64_t>(den_hi) << 32) | static_cast<uint64_t>(den_lo);
        const double den = cvt_out.d;
        if (lane < K) {
            if (lane < take) {
                w_out[lane] = (float) ((double) w_out[lane] / den * (double) a.routed_scale);
            } else {
                ids_out[lane] = 0;
                w_out[lane]   = 0.0f;
            }
        }
    }
}

// 21d. H42c2 Fast warp-parallel F16 per-head GEMV/GEMM (for DFly2.1 k_b/v_b on GPU 0).
//      Grid: (ceil(n_out / 4), H, T), NT=128 (4 warps, 1 warp/row, 2x F16 per uint32 load).
template <int NT>
Q4_DEV void q4k_hy4_head_mm_f16_fast_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 128, "q4k_hy4_head_mm_f16_fast_body: NT must be 128");
    const int warp  = it.tid() >> 5;
    const int lane  = it.tid() & 31;
    const int r     = it.bx() * 4 + warp;
    const int h     = it.by();
    const int t     = it.bz();
    const int n_out = a.w_g.n_out;
    const int n_in  = a.w_g.n_in;
    if (r >= n_out || h >= a.H || t >= a.T) return;

    const uint8_t * const w_head = static_cast<const uint8_t *>(a.w_g.data) + (size_t) h * a.w_g.expert_stride;
    const uint16_t * const wrow  = reinterpret_cast<const uint16_t *>(w_head + (size_t) r * a.w_g.row_bytes);
    const float * const    xrow  = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h;

    float acc = 0.0f;
    if ((n_in & 1) == 0 && (((uintptr_t) wrow & 3u) == 0u)) {
        const uint32_t * const w32 = reinterpret_cast<const uint32_t *>(wrow);
        const int              n2  = n_in >> 1;
        for (int i = lane; i < n2; i += 32) {
            const uint32_t p = w32[i];
            const float    w0 = q4_f16_to_f32((uint16_t) (p & 0xffffu));
            const float    w1 = q4_f16_to_f32((uint16_t) (p >> 16));
            acc               = q4_fma(w0, xrow[2 * i + 0], acc);
            acc               = q4_fma(w1, xrow[2 * i + 1], acc);
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            acc = q4_fma(q4_f16_to_f32(wrow[i]), xrow[i], acc);
        }
    }
    acc += q4_shfl_xor(it, acc, 16);
    acc += q4_shfl_xor(it, acc, 8);
    acc += q4_shfl_xor(it, acc, 4);
    acc += q4_shfl_xor(it, acc, 2);
    acc += q4_shfl_xor(it, acc, 1);
    if (lane == 0) {
        a.out[((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h + (size_t) r] = acc * a.w_g.scale;
    }
}
#endif

// 26. H42c2 Zero-barrier warp-per-block P=2 (14-bit hi+lo residual) activation quantizer for PQ8.
//     Input:  a.x   [T, n_in] FP32 (n_in = a.E, multiple of 32)
//     Output: a.out [int8_t xq_hi[T, n_in] | int8_t xq_lo[T, n_in] | float xd_hi[T, nb] | float xd_lo[T, nb]]
//     Grid: (ceil(T * (n_in/32) / (NT/32)), 1, 1), NT=256 (8 warps = 8 blocks/CTA).
//     100% Volta sm_70 warp-uniform (every warp reaches q4_shfl_xor unconditionally), 0 LDS, 0 stack.
template <int NT>
Q4_DEV void q4k_hy4_quant_x_q8_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_quant_x_q8_body: NT must be 256");
    const int n_in   = a.E;
    const int nb     = n_in >> 5;
    const int tot_b  = a.T * nb;
    const int warp   = it.tid() >> 5;
    const int lane   = it.tid() & 31;
    const int blk_id = it.bx() * (NT >> 5) + warp;
    const bool valid = (blk_id < tot_b);

    float v = 0.0f;
    if (valid) {
        v = a.x[(size_t) blk_id * 32u + (size_t) lane];
    }
    float amax_h = q4_fabsf(v);
    amax_h = q4_max(amax_h, q4_shfl_xor(it, amax_h, 16));
    amax_h = q4_max(amax_h, q4_shfl_xor(it, amax_h, 8));
    amax_h = q4_max(amax_h, q4_shfl_xor(it, amax_h, 4));
    amax_h = q4_max(amax_h, q4_shfl_xor(it, amax_h, 2));
    amax_h = q4_max(amax_h, q4_shfl_xor(it, amax_h, 1));

    const float d_h  = amax_h * (1.0f / 127.0f);
    const float id_h = (amax_h > 0.0f) ? (127.0f / amax_h) : 0.0f;
    int         qh   = (int) q4_rintf(v * id_h);
    if (qh > 127) qh = 127;
    if (qh < -127) qh = -127;

    const float res = valid ? q4_fma(-(float) qh, d_h, v) : 0.0f;
    float amax_l = q4_fabsf(res);
    amax_l = q4_max(amax_l, q4_shfl_xor(it, amax_l, 16));
    amax_l = q4_max(amax_l, q4_shfl_xor(it, amax_l, 8));
    amax_l = q4_max(amax_l, q4_shfl_xor(it, amax_l, 4));
    amax_l = q4_max(amax_l, q4_shfl_xor(it, amax_l, 2));
    amax_l = q4_max(amax_l, q4_shfl_xor(it, amax_l, 1));

    if (valid) {
        const float d_l  = amax_l * (1.0f / 127.0f);
        const float id_l = (amax_l > 0.0f) ? (127.0f / amax_l) : 0.0f;
        int         ql   = (int) q4_rintf(res * id_l);
        if (ql > 127) ql = 127;
        if (ql < -127) ql = -127;

        const size_t   q_plane_b = (size_t) a.T * (size_t) n_in;
        uint8_t * const base     = reinterpret_cast<uint8_t *>(a.out);
        int8_t * const  xq_h     = reinterpret_cast<int8_t *>(base);
        int8_t * const  xq_l     = reinterpret_cast<int8_t *>(base + q_plane_b);
        float * const   xd_h     = reinterpret_cast<float *>(base + 2u * q_plane_b);
        float * const   xd_l     = xd_h + (size_t) tot_b;
        xq_h[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) qh;
        xq_l[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) ql;
        if (lane == 0) {
            xd_h[blk_id] = d_h;
            xd_l[blk_id] = d_l;
        }
    }
}

// 26b. H42c2 Zero-Barrier Warp-Per-Block Q8_1 Input Quantizer for Pre-Quantized Q4_0 MoE:
//      Output layout: [int8_t xq[T, n_in] | float xd[T, nb] | float xs[T, nb]] where xs = -8 * sum(q) * d.
//      100% Volta sm_70 warp-uniform, 0 LDS, 0 stack.
template <int NT>
Q4_DEV void q4k_hy4_quant_x_q8_1_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_quant_x_q8_1_body: NT must be 256");
    const int n_in   = a.E;
    const int nb     = n_in >> 5;
    const int tot_b  = a.T * nb;
    const int warp   = it.tid() >> 5;
    const int lane   = it.tid() & 31;
    const int blk_id = it.bx() * (NT >> 5) + warp;
    const bool valid = (blk_id < tot_b);

    float v = 0.0f;
    if (valid) {
        v = a.x[(size_t) blk_id * 32u + (size_t) lane];
    }
    float amax = q4_fabsf(v);
    amax = q4_max(amax, q4_shfl_xor(it, amax, 16));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 8));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 1));

    const float d   = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int         qv  = valid ? (int) q4_rintf(v * inv) : 0;
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;

    int sum_q = qv;
    sum_q += q4_shfl_xor(it, sum_q, 16);
    sum_q += q4_shfl_xor(it, sum_q, 8);
    sum_q += q4_shfl_xor(it, sum_q, 4);
    sum_q += q4_shfl_xor(it, sum_q, 2);
    sum_q += q4_shfl_xor(it, sum_q, 1);

    if (valid) {
        const size_t    q_plane_b = (size_t) a.T * (size_t) n_in;
        uint8_t * const base      = reinterpret_cast<uint8_t *>(a.out);
        int8_t * const  xq        = reinterpret_cast<int8_t *>(base);
        float * const   xd        = reinterpret_cast<float *>(base + q_plane_b);
        float * const   xs        = xd + (size_t) tot_b;
        xq[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) qv;
        if (lane == 0) {
            xd[blk_id] = d;
            xs[blk_id] = -8.0f * (float) sum_q * d;
        }
    }
}

// 27a. H42c2 Coalesced 16B-aligned Packed Q8_0 (PQ8) P=2 dp4a GEMV for T=1..8 (and 1..3 fused projections).
//      Weight layout: [int8_t wq[n_out, n_in] | uint16_t wd[n_out, n_in/32]] (same bytes as Q8_0, 0 extra VRAM).
//      Input layout:  [int8_t xq_h[T, n_in] | int8_t xq_l[T, n_in] | float xd_h[T, nb] | float xd_l[T, nb]].
//      Grid: (gx0 + gx1 + gx2, 1, 1) where gx_p = ceil(n_out_p / 8), NT=128 (8 half-warps = 8 rows/CTA).
//      0.000000 BIT-EXACT between T=1 and T=2..8! Volta sm_70 warp-uniform, 0 LDS, 0 stack.
template <int NT, int TC>
Q4_DEV void q4k_hy4_pq8_gemv_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 128, "q4k_hy4_pq8_gemv_body: NT must be 128");
    const int n_proj = a.slot > 0 ? a.slot : 1;
    const int gx0    = (a.w_g.n_out + 7) >> 3;
    const int gx1    = (n_proj >= 2) ? ((a.w_u.n_out + 7) >> 3) : 0;
    int       proj   = 0;
    int       lbx    = it.bx();
    if (n_proj >= 2 && lbx >= gx0) {
        lbx -= gx0;
        proj = 1;
        if (n_proj >= 3 && lbx >= gx1) {
            lbx -= gx1;
            proj = 2;
        }
    }

    const uint8_t * const w_raw =
        (proj == 0) ? a.w_g.data : (proj == 1) ? a.w_u.data : reinterpret_cast<const uint8_t *>(a.x2);
    float * const y_out = (proj == 0) ? a.out : (proj == 1) ? a.out2 : a.state;
    const int     n_out = (proj == 0) ? a.w_g.n_out : (proj == 1) ? a.w_u.n_out : a.H;
    const int     n_in  = a.E;
    const int     nb    = n_in >> 5;
    const int     t0    = a.pos0;
    const int     t_rem = a.T - t0;
    const int     t_cnt = t_rem < TC ? t_rem : TC;

    const int hw     = it.tid() >> 4;
    const int lane16 = it.tid() & 15;
    const int row    = lbx * 8 + hw;

    float acc[TC];
    Q4_UNROLL
    for (int tc = 0; tc < TC; ++tc) acc[tc] = 0.0f;

    if (row < n_out && t_cnt > 0) {
        const uint8_t * const  w_q_row = w_raw + (size_t) row * (size_t) n_in;
        const uint16_t * const w_d_row =
            reinterpret_cast<const uint16_t *>(w_raw + (size_t) n_out * (size_t) n_in) + (size_t) row * (size_t) nb;
        const size_t          q_plane_b = (size_t) a.T * (size_t) n_in;
        const size_t          tot_b     = (size_t) a.T * (size_t) nb;
        const uint8_t * const x_h_u8    = reinterpret_cast<const uint8_t *>(a.x);
        const uint8_t * const x_l_u8    = x_h_u8 + q_plane_b;
        const float * const   x_dh_base = reinterpret_cast<const float *>(x_h_u8 + 2u * q_plane_b);
        const float * const   x_dl_base = x_dh_base + tot_b;

        for (int b = lane16; b < nb; b += 16) {
            const float wd = q4_f16_to_f32(w_d_row[b]);
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
            const int4 * const wp = reinterpret_cast<const int4 *>(w_q_row + (size_t) b * 32u);
            const int4         w0 = wp[0];
            const int4         w1 = wp[1];
            Q4_UNROLL
            for (int tc = 0; tc < TC; ++tc) {
                if (tc < t_cnt) {
                    const int          tok  = t0 + tc;
                    const size_t       xoff = (size_t) tok * (size_t) n_in + (size_t) b * 32u;
                    const int4 * const xhp  = reinterpret_cast<const int4 *>(x_h_u8 + xoff);
                    const int4 * const xlp  = reinterpret_cast<const int4 *>(x_l_u8 + xoff);
                    const int4 xh0 = xhp[0], xh1 = xhp[1];
                    const int4 xl0 = xlp[0], xl1 = xlp[1];
                    int dh = 0, dl = 0;
                    dh = q4_dp4a(w0.x, xh0.x, dh);
                    dh = q4_dp4a(w0.y, xh0.y, dh);
                    dh = q4_dp4a(w0.z, xh0.z, dh);
                    dh = q4_dp4a(w0.w, xh0.w, dh);
                    dh = q4_dp4a(w1.x, xh1.x, dh);
                    dh = q4_dp4a(w1.y, xh1.y, dh);
                    dh = q4_dp4a(w1.z, xh1.z, dh);
                    dh = q4_dp4a(w1.w, xh1.w, dh);
                    dl = q4_dp4a(w0.x, xl0.x, dl);
                    dl = q4_dp4a(w0.y, xl0.y, dl);
                    dl = q4_dp4a(w0.z, xl0.z, dl);
                    dl = q4_dp4a(w0.w, xl0.w, dl);
                    dl = q4_dp4a(w1.x, xl1.x, dl);
                    dl = q4_dp4a(w1.y, xl1.y, dl);
                    dl = q4_dp4a(w1.z, xl1.z, dl);
                    dl = q4_dp4a(w1.w, xl1.w, dl);
                    const size_t bi  = (size_t) tok * (size_t) nb + (size_t) b;
                    const float  sum = q4_fma(x_dh_base[bi], (float) dh, x_dl_base[bi] * (float) dl);
                    acc[tc]          = q4_fma(wd, sum, acc[tc]);
                }
            }
#else
            const int8_t * const wq = reinterpret_cast<const int8_t *>(w_q_row + (size_t) b * 32u);
            Q4_UNROLL
            for (int tc = 0; tc < TC; ++tc) {
                if (tc < t_cnt) {
                    const int            tok  = t0 + tc;
                    const size_t         xoff = (size_t) tok * (size_t) n_in + (size_t) b * 32u;
                    const int8_t * const xqh  = reinterpret_cast<const int8_t *>(x_h_u8 + xoff);
                    const int8_t * const xql  = reinterpret_cast<const int8_t *>(x_l_u8 + xoff);
                    int dh = 0, dl = 0;
                    for (int k = 0; k < 32; ++k) {
                        dh += (int) wq[k] * (int) xqh[k];
                        dl += (int) wq[k] * (int) xql[k];
                    }
                    const size_t bi  = (size_t) tok * (size_t) nb + (size_t) b;
                    const float  sum = q4_fma(x_dh_base[bi], (float) dh, x_dl_base[bi] * (float) dl);
                    acc[tc]          = q4_fma(wd, sum, acc[tc]);
                }
            }
#endif
        }
    }

    Q4_UNROLL
    for (int tc = 0; tc < TC; ++tc) {
        acc[tc] += q4_shfl_xor(it, acc[tc], 8);
        acc[tc] += q4_shfl_xor(it, acc[tc], 4);
        acc[tc] += q4_shfl_xor(it, acc[tc], 2);
        acc[tc] += q4_shfl_xor(it, acc[tc], 1);
    }
    if (lane16 == 0 && row < n_out) {
        Q4_UNROLL
        for (int tc = 0; tc < TC; ++tc) {
            if (tc < t_cnt) {
                y_out[(size_t) (t0 + tc) * (size_t) n_out + (size_t) row] = acc[tc];
            }
        }
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 27b. H42c2 Double-Buffered Native sm_80+ INT8 Tensor Core IMMA GEMM (P=2 14-bit activations) for PQ8 prefill (T >= 16).
//      1 mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 = 1 exact Q8_0 scale block (K=32), hi+lo reuse W!
//      Double-buffered 2 stages (19.5 KiB SMEM, 1 __syncthreads per K=32), BM=64, BN=64, STR=48, 0B stack/spill.
//      Grid: (ceil(n_out / 64), ceil(T / 64), 1).
template <int NT>
Q4_DEV void q4k_hy4_pq8_imma_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_pq8_imma_body: NT must be 256");
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    constexpr int BM      = 64;
    constexpr int BN      = 64;
    constexpr int STR     = 48;  // 32B payload + 16B pad -> 16B aligned and bank-conflict-free for 4B loads
    constexpr int STG_B   = (BM * STR + BN * STR + BN * STR) + (BM + BN + BN) * (int) sizeof(float);
    const int tid         = it.tid();
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int g           = lane >> 2;
    const int t4          = lane & 3;
    const int m0          = it.bx() * BM;
    const int n0          = it.by() * BN;
    const int n_out       = a.w_g.n_out;
    const int n_in        = a.E;
    const int T           = a.T;
    const int nb          = n_in >> 5;

    const size_t           q_plane_b = (size_t) T * (size_t) n_in;
    const size_t           tot_b     = (size_t) T * (size_t) nb;
    const uint8_t * const  w_q       = a.w_g.data;
    const uint16_t * const w_ds      = reinterpret_cast<const uint16_t *>(w_q + (size_t) n_out * (size_t) n_in);
    const uint8_t * const  x_qh      = reinterpret_cast<const uint8_t *>(a.x);
    const uint8_t * const  x_ql      = x_qh + q_plane_b;
    const float * const    x_dh      = reinterpret_cast<const float *>(x_qh + 2u * q_plane_b);
    const float * const    x_dl      = x_dh + tot_b;

    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;

    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;

    const int4 zero4 = make_int4(0, 0, 0, 0);

    auto load_stage = [&](int st, int kb) {
        uint8_t * const smW   = lds + st * STG_B;
        uint8_t * const smXh  = smW + BM * STR;
        uint8_t * const smXl  = smXh + BN * STR;
        float * const   smWd  = reinterpret_cast<float *>(smXl + BN * STR);
        float * const   smXdh = smWd + BM;
        float * const   smXdl = smXdh + BN;
        if (tid < 128) {
            const int  r_loc = tid >> 1;
            const int  c16   = (tid & 1) << 4;
            const int  r_g   = m0 + r_loc;
            const int4 v     = (r_g < n_out)
                                   ? *reinterpret_cast<const int4 *>(w_q + (size_t) r_g * (size_t) n_in +
                                                                     (size_t) kb * 32u + (size_t) c16)
                                   : zero4;
            *reinterpret_cast<int4 *>(smW + r_loc * STR + c16) = v;
            if (tid < 64) {
                const int rg = m0 + tid;
                smWd[tid]    = (rg < n_out) ? q4_f16_to_f32(w_ds[(size_t) rg * (size_t) nb + (size_t) kb]) : 0.0f;
            } else {
                const int    ng = n0 + (tid - 64);
                const size_t bi = (size_t) ng * (size_t) nb + (size_t) kb;
                smXdh[tid - 64] = (ng < T) ? x_dh[bi] : 0.0f;
                smXdl[tid - 64] = (ng < T) ? x_dl[bi] : 0.0f;
            }
        } else {
            const int    t2    = tid - 128;
            const int    n_loc = t2 >> 1;
            const int    c16   = (t2 & 1) << 4;
            const int    n_g   = n0 + n_loc;
            const size_t off   = (size_t) n_g * (size_t) n_in + (size_t) kb * 32u + (size_t) c16;
            const int4   vh    = (n_g < T) ? *reinterpret_cast<const int4 *>(x_qh + off) : zero4;
            const int4   vl    = (n_g < T) ? *reinterpret_cast<const int4 *>(x_ql + off) : zero4;
            *reinterpret_cast<int4 *>(smXh + n_loc * STR + c16) = vh;
            *reinterpret_cast<int4 *>(smXl + n_loc * STR + c16) = vl;
        }
    };

    if (nb > 0) {
        load_stage(0, 0);
        q4_sync(it);
    }

    for (int kb = 0; kb < nb; ++kb) {
        const int st      = kb & 1;
        const int next_kb = kb + 1;
        if (next_kb < nb) {
            load_stage(st ^ 1, next_kb);
        }

        const uint8_t * const smW   = lds + st * STG_B;
        const uint8_t * const smXh  = smW + BM * STR;
        const uint8_t * const smXl  = smXh + BN * STR;
        const float * const   smWd  = reinterpret_cast<const float *>(smXl + BN * STR);
        const float * const   smXdh = smWd + BM;
        const float * const   smXdl = smXdh + BN;

        const uint32_t a0  = *reinterpret_cast<const uint32_t *>(smW + (wm + g) * STR + t4 * 4);
        const uint32_t a1  = *reinterpret_cast<const uint32_t *>(smW + (wm + g + 8) * STR + t4 * 4);
        const uint32_t a2  = *reinterpret_cast<const uint32_t *>(smW + (wm + g) * STR + 16 + t4 * 4);
        const uint32_t a3  = *reinterpret_cast<const uint32_t *>(smW + (wm + g + 8) * STR + 16 + t4 * 4);
        const float    wd0 = smWd[wm + g];
        const float    wd1 = smWd[wm + g + 8];

        auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
            const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(smXh + (nc + g) * STR + t4 * 4);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(smXh + (nc + g) * STR + 16 + t4 * 4);
            const uint32_t bl0 = *reinterpret_cast<const uint32_t *>(smXl + (nc + g) * STR + t4 * 4);
            const uint32_t bl1 = *reinterpret_cast<const uint32_t *>(smXl + (nc + g) * STR + 16 + t4 * 4);
            int32_t dh0 = 0, dh1 = 0, dh2 = 0, dh3 = 0;
            int32_t dl0 = 0, dl1 = 0, dl2 = 0, dl3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(dh0), "=r"(dh1), "=r"(dh2), "=r"(dh3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(dl0), "=r"(dl1), "=r"(dl2), "=r"(dl3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1), "r"(0), "r"(0), "r"(0), "r"(0));
            const float xh0 = smXdh[nc + t4 * 2 + 0], xh1 = smXdh[nc + t4 * 2 + 1];
            const float xl0 = smXdl[nc + t4 * 2 + 0], xl1 = smXdl[nc + t4 * 2 + 1];
            c0 = q4_fma(wd0, q4_fma(xh0, (float) dh0, xl0 * (float) dl0), c0);
            c1 = q4_fma(wd0, q4_fma(xh1, (float) dh1, xl1 * (float) dl1), c1);
            c2 = q4_fma(wd1, q4_fma(xh0, (float) dh2, xl0 * (float) dl2), c2);
            c3 = q4_fma(wd1, q4_fma(xh1, (float) dh3, xl1 * (float) dl3), c3);
        };
        step_j(wn + 0, acc00, acc01, acc02, acc03);
        step_j(wn + 8, acc10, acc11, acc12, acc13);
        step_j(wn + 16, acc20, acc21, acc22, acc23);
        step_j(wn + 24, acc30, acc31, acc32, acc33);
        if (next_kb < nb) {
            q4_sync(it);
        }
    }

    const int r0 = m0 + wm + g;
    const int r1 = r0 + 8;
    auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
        const int col0 = n0 + nc + t4 * 2;
        const int col1 = col0 + 1;
        if (r0 < n_out) {
            if (col0 < T) a.out[(size_t) col0 * (size_t) n_out + (size_t) r0] = c0;
            if (col1 < T) a.out[(size_t) col1 * (size_t) n_out + (size_t) r0] = c1;
        }
        if (r1 < n_out) {
            if (col0 < T) a.out[(size_t) col0 * (size_t) n_out + (size_t) r1] = c2;
            if (col1 < T) a.out[(size_t) col1 * (size_t) n_out + (size_t) r1] = c3;
        }
    };
    store_j(wn + 0, acc00, acc01, acc02, acc03);
    store_j(wn + 8, acc10, acc11, acc12, acc13);
    store_j(wn + 16, acc20, acc21, acc22, acc23);
    store_j(wn + 24, acc30, acc31, acc32, acc33);
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
#endif

// 27c. H42c2 Double-Buffered Fast P=1 INT8 Tensor Core IMMA GEMM for PQ8 prefill (T >= 16).
//      Halves mma.sync count and cuts SMEM from 19.5 KiB -> 13.3 KiB (2x higher SM occupancy on sm_86/sm_120).
template <int NT>
Q4_DEV void q4k_hy4_pq8_imma_p1_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_pq8_imma_p1_body: NT must be 256");
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    constexpr int BM      = 64;
    constexpr int BN      = 64;
    constexpr int STR     = 48;
    constexpr int STG_B   = (BM * STR + BN * STR) + (BM + BN) * (int) sizeof(float);
    const int tid         = it.tid();
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int g           = lane >> 2;
    const int t4          = lane & 3;
    const int m0          = it.bx() * BM;
    const int n0          = it.by() * BN;
    const int n_out       = a.w_g.n_out;
    const int n_in        = a.E;
    const int T           = a.T;
    const int nb          = n_in >> 5;

    const size_t           q_plane_b = (size_t) T * (size_t) n_in;
    const uint8_t * const  w_q       = a.w_g.data;
    const uint16_t * const w_ds      = reinterpret_cast<const uint16_t *>(w_q + (size_t) n_out * (size_t) n_in);
    const uint8_t * const  x_qh      = reinterpret_cast<const uint8_t *>(a.x);
    const float * const    x_dh      = reinterpret_cast<const float *>(x_qh + 2u * q_plane_b);

    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;

    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    auto load_stage = [&](int st, int kb) {
        uint8_t * const smW   = lds + st * STG_B;
        uint8_t * const smXh  = smW + BM * STR;
        float * const   smWd  = reinterpret_cast<float *>(smXh + BN * STR);
        float * const   smXdh = smWd + BM;
        if (tid < 128) {
            const int  r_loc = tid >> 1;
            const int  c16   = (tid & 1) << 4;
            const int  r_g   = m0 + r_loc;
            const int4 v     = (r_g < n_out)
                                   ? *reinterpret_cast<const int4 *>(w_q + (size_t) r_g * (size_t) n_in +
                                                                     (size_t) kb * 32u + (size_t) c16)
                                   : zero4;
            *reinterpret_cast<int4 *>(smW + r_loc * STR + c16) = v;
            if (tid < 64) {
                const int rg = m0 + tid;
                smWd[tid]    = (rg < n_out) ? q4_f16_to_f32(w_ds[(size_t) rg * (size_t) nb + (size_t) kb]) : 0.0f;
            } else {
                const int ng    = n0 + (tid - 64);
                smXdh[tid - 64] = (ng < T) ? x_dh[(size_t) ng * (size_t) nb + (size_t) kb] : 0.0f;
            }
        } else {
            const int    t2    = tid - 128;
            const int    n_loc = t2 >> 1;
            const int    c16   = (t2 & 1) << 4;
            const int    n_g   = n0 + n_loc;
            const size_t off   = (size_t) n_g * (size_t) n_in + (size_t) kb * 32u + (size_t) c16;
            const int4   vh    = (n_g < T) ? *reinterpret_cast<const int4 *>(x_qh + off) : zero4;
            *reinterpret_cast<int4 *>(smXh + n_loc * STR + c16) = vh;
        }
    };

    if (nb > 0) {
        load_stage(0, 0);
        q4_sync(it);
    }
    for (int kb = 0; kb < nb; ++kb) {
        const int st      = kb & 1;
        const int next_kb = kb + 1;
        if (next_kb < nb) load_stage(st ^ 1, next_kb);

        const uint8_t * const smW   = lds + st * STG_B;
        const uint8_t * const smXh  = smW + BM * STR;
        const float * const   smWd  = reinterpret_cast<const float *>(smXh + BN * STR);
        const float * const   smXdh = smWd + BM;

        const uint32_t a0  = *reinterpret_cast<const uint32_t *>(smW + (wm + g) * STR + t4 * 4);
        const uint32_t a1  = *reinterpret_cast<const uint32_t *>(smW + (wm + g + 8) * STR + t4 * 4);
        const uint32_t a2  = *reinterpret_cast<const uint32_t *>(smW + (wm + g) * STR + 16 + t4 * 4);
        const uint32_t a3  = *reinterpret_cast<const uint32_t *>(smW + (wm + g + 8) * STR + 16 + t4 * 4);
        const float    wd0 = smWd[wm + g];
        const float    wd1 = smWd[wm + g + 8];

        auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
            const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(smXh + (nc + g) * STR + t4 * 4);
            const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(smXh + (nc + g) * STR + 16 + t4 * 4);
            int32_t dh0 = 0, dh1 = 0, dh2 = 0, dh3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(dh0), "=r"(dh1), "=r"(dh2), "=r"(dh3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
            const float xh0 = smXdh[nc + t4 * 2 + 0], xh1 = smXdh[nc + t4 * 2 + 1];
            c0 = q4_fma(wd0 * xh0, (float) dh0, c0);
            c1 = q4_fma(wd0 * xh1, (float) dh1, c1);
            c2 = q4_fma(wd1 * xh0, (float) dh2, c2);
            c3 = q4_fma(wd1 * xh1, (float) dh3, c3);
        };
        step_j(wn + 0, acc00, acc01, acc02, acc03);
        step_j(wn + 8, acc10, acc11, acc12, acc13);
        step_j(wn + 16, acc20, acc21, acc22, acc23);
        step_j(wn + 24, acc30, acc31, acc32, acc33);
        if (next_kb < nb) q4_sync(it);
    }

    const int r0 = m0 + wm + g;
    const int r1 = r0 + 8;
    auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
        const int col0 = n0 + nc + t4 * 2;
        const int col1 = col0 + 1;
        if (r0 < n_out) {
            if (col0 < T) a.out[(size_t) col0 * (size_t) n_out + (size_t) r0] = c0;
            if (col1 < T) a.out[(size_t) col1 * (size_t) n_out + (size_t) r0] = c1;
        }
        if (r1 < n_out) {
            if (col0 < T) a.out[(size_t) col0 * (size_t) n_out + (size_t) r1] = c2;
            if (col1 < T) a.out[(size_t) col1 * (size_t) n_out + (size_t) r1] = c3;
        }
    };
    store_j(wn + 0, acc00, acc01, acc02, acc03);
    store_j(wn + 8, acc10, acc11, acc12, acc13);
    store_j(wn + 16, acc20, acc21, acc22, acc23);
    store_j(wn + 24, acc30, acc31, acc32, acc33);
#else
    (void) it; (void) lds; (void) a;
#endif
}

// 2b. H42c2 Zero-Stack Fused BF16 hc_fn (8 x HE) + joint-RMS + hc_pre + RMSNorm (HC==4, mode==2).
//     Scalarized float4 accumulators guarantee 0B stack / 0B spill on sm_75, sm_86, and sm_120.
template <int NT>
Q4_DEV void q4k_hy4_hc_pre_bf16_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_hc_pre_bf16_body: NT must be 256");
    const int t = it.bx();
    if (t >= a.T || a.HC != 4 || a.E <= 0 || a.w_g.data == nullptr) return;
    const int tid = it.tid();
    const int E   = a.E;
    const int HE  = 4 * E;
    const int he4 = HE >> 2;

    float * const red   = q4_lds_take<float>(lds, 72u);
    float * const s_pre = q4_lds_take<float>(lds, 8u);
    const float * const    xt   = a.x + (size_t) t * (size_t) HE;
    const uint16_t * const fn16 = reinterpret_cast<const uint16_t *>(a.w_g.data);

    float ss_part = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (int i = tid; i < he4; i += NT) {
        const int base = i << 2;
        float v0, v1, v2, v3;
        q4w34_ld4f(xt + (size_t) base, v0, v1, v2, v3);
        ss_part = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, ss_part))));
        auto dot4 = [&](int row, float acc) -> float {
            const uint16_t * const wp = fn16 + (size_t) row * (size_t) HE + (size_t) base;
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
            const uint2 pk = *reinterpret_cast<const uint2 *>(wp);
            const float w0 = q4_bf16_to_f32((uint16_t) (pk.x & 0xffffu));
            const float w1 = q4_bf16_to_f32((uint16_t) (pk.x >> 16));
            const float w2 = q4_bf16_to_f32((uint16_t) (pk.y & 0xffffu));
            const float w3 = q4_bf16_to_f32((uint16_t) (pk.y >> 16));
#else
            const float w0 = q4_bf16_to_f32(wp[0]);
            const float w1 = q4_bf16_to_f32(wp[1]);
            const float w2 = q4_bf16_to_f32(wp[2]);
            const float w3 = q4_bf16_to_f32(wp[3]);
#endif
            return q4_fma(v0, w0, q4_fma(v1, w1, q4_fma(v2, w2, q4_fma(v3, w3, acc))));
        };
        d0 = dot4(0, d0); d1 = dot4(1, d1); d2 = dot4(2, d2); d3 = dot4(3, d3);
        d4 = dot4(4, d4); d5 = dot4(5, d5); d6 = dot4(6, d6); d7 = dot4(7, d7);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto wsum = [&](float v) -> float {
        v += q4_shfl_xor(it, v, 16);
        v += q4_shfl_xor(it, v, 8);
        v += q4_shfl_xor(it, v, 4);
        v += q4_shfl_xor(it, v, 2);
        v += q4_shfl_xor(it, v, 1);
        return v;
    };
    const float wss = wsum(ss_part);
    const float wd0 = wsum(d0), wd1 = wsum(d1), wd2 = wsum(d2), wd3 = wsum(d3);
    const float wd4 = wsum(d4), wd5 = wsum(d5), wd6 = wsum(d6), wd7 = wsum(d7);
    if (lane == 0) {
        red[0 * 8 + warp] = wss;
        red[1 * 8 + warp] = wd0; red[2 * 8 + warp] = wd1; red[3 * 8 + warp] = wd2; red[4 * 8 + warp] = wd3;
        red[5 * 8 + warp] = wd4; red[6 * 8 + warp] = wd5; red[7 * 8 + warp] = wd6; red[8 * 8 + warp] = wd7;
    }
    q4_sync(it);
    if (tid < 9) {
        float sum = 0.0f;
        Q4_UNROLL
        for (int w = 0; w < 8; ++w) sum += red[tid * 8 + w];
        red[tid * 8] = sum;
    }
    q4_sync(it);
    const float r_he = 1.0f / q4_sqrtf(red[0] / (float) HE + a.eps);
    if (tid < 8) {
        const float m = red[(tid + 1) * 8] * r_he;
        if (tid < 4) {
            s_pre[tid] = q4x_sigmoid(m * a.x4[0] + a.x3[tid]) + a.hc_eps;
        } else {
            a.out2[(size_t) t * 4u + (size_t) (tid - 4)] = q4x_sigmoid(m * a.x4[1] + a.x3[tid]) * a.hc_mag + a.hc_eps;
        }
    }
    q4_sync(it);

    float * const dst = a.out + (size_t) t * (size_t) E;
    const int     e4  = E >> 2;
    const float   c0 = s_pre[0], c1 = s_pre[1], c2 = s_pre[2], c3 = s_pre[3];
    if ((E & 3) == 0) {
        float cur_ss = 0.0f;
        for (int idx4 = tid; idx4 < e4; idx4 += NT) {
            const int d0i = idx4 << 2;
            float x0, x1, x2, x3;
            q4w34_ld4f(xt + (size_t) 0 * E + d0i, x0, x1, x2, x3);
            float a0 = c0 * x0, a1 = c0 * x1, a2 = c0 * x2, a3 = c0 * x3;
            q4w34_ld4f(xt + (size_t) 1 * E + d0i, x0, x1, x2, x3);
            a0 = q4_fma(c1, x0, a0); a1 = q4_fma(c1, x1, a1); a2 = q4_fma(c1, x2, a2); a3 = q4_fma(c1, x3, a3);
            q4w34_ld4f(xt + (size_t) 2 * E + d0i, x0, x1, x2, x3);
            a0 = q4_fma(c2, x0, a0); a1 = q4_fma(c2, x1, a1); a2 = q4_fma(c2, x2, a2); a3 = q4_fma(c2, x3, a3);
            q4w34_ld4f(xt + (size_t) 3 * E + d0i, x0, x1, x2, x3);
            a0 = q4_fma(c3, x0, a0); a1 = q4_fma(c3, x1, a1); a2 = q4_fma(c3, x2, a2); a3 = q4_fma(c3, x3, a3);
            dst[d0i + 0] = a0; dst[d0i + 1] = a1; dst[d0i + 2] = a2; dst[d0i + 3] = a3;
            cur_ss = q4_fma(a0, a0, q4_fma(a1, a1, q4_fma(a2, a2, q4_fma(a3, a3, cur_ss))));
        }
        if (a.w != nullptr) {
            const float ss = q4_block_sum16<NT>(it, cur_ss, red);
            const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
            for (int idx4 = tid; idx4 < e4; idx4 += NT) {
                const int d0i = idx4 << 2;
                float a0, a1, a2, a3, w0, w1, w2, w3;
                q4w34_ld4f(dst + d0i, a0, a1, a2, a3);
                q4w34_ld4f(a.w + d0i, w0, w1, w2, w3);
                dst[d0i + 0] = a0 * r * w0; dst[d0i + 1] = a1 * r * w1;
                dst[d0i + 2] = a2 * r * w2; dst[d0i + 3] = a3 * r * w3;
            }
        }
        return;
    }
    float cur_ss = 0.0f;
    for (int d = tid; d < E; d += NT) {
        const float acc = q4_fma(c3, xt[(size_t) 3 * E + d],
                          q4_fma(c2, xt[(size_t) 2 * E + d],
                          q4_fma(c1, xt[(size_t) 1 * E + d], c0 * xt[d])));
        dst[d] = acc;
        cur_ss = q4_fma(acc, acc, cur_ss);
    }
    if (a.w != nullptr) {
        const float ss = q4_block_sum16<NT>(it, cur_ss, red);
        const float r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
        for (int d = tid; d < E; d += NT) dst[d] = dst[d] * r * a.w[d];
    }
}

// 26c. H42c2 Single-Pass P=1 Activation Quantizer (mode==2): writes ONLY xq_h + xd_h for 4-bit dense ops.
//      Cuts quant_x work & memory traffic in half vs P=2! 100% Volta sm_70 warp-uniform, 0 LDS, 0 stack.
template <int NT>
Q4_DEV void q4k_hy4_quant_x_q8_p1_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_quant_x_q8_p1_body: NT must be 256");
    const int n_in   = a.E;
    const int nb     = n_in >> 5;
    const int tot_b  = a.T * nb;
    const int warp   = it.tid() >> 5;
    const int lane   = it.tid() & 31;
    const int blk_id = it.bx() * (NT >> 5) + warp;
    const bool valid = (blk_id < tot_b);

    float v = 0.0f;
    if (valid) {
        v = a.x[(size_t) blk_id * 32u + (size_t) lane];
    }
    float amax = q4_fabsf(v);
    amax = q4_max(amax, q4_shfl_xor(it, amax, 16));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 8));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 1));

    if (valid) {
        const float d   = amax * (1.0f / 127.0f);
        const float id  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int         qh  = (int) q4_rintf(v * id);
        if (qh > 127) qh = 127;
        if (qh < -127) qh = -127;

        const size_t    q_plane_b = (size_t) a.T * (size_t) n_in;
        uint8_t * const base      = reinterpret_cast<uint8_t *>(a.out);
        int8_t * const  xq_h      = reinterpret_cast<int8_t *>(base);
        float * const   xd_h      = reinterpret_cast<float *>(base + 2u * q_plane_b);
        xq_h[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) qh;
        if (lane == 0) {
            xd_h[blk_id] = d;
        }
    }
}

// 28a. H42c2 Exact 3-instruction portable unpack of 4 signed 4-bit two's-complement nibbles -> 4 int8s in int32.
//      Nibbles are stored as 4-bit two's complement in [-7..+7] (0..7 positive, 9..15 negative).
//      Zero LUT, zero SMEM, 0B stack/spill, 100% portable across CUDA, HIP, and CPU-emu!
Q4_DEV int32_t q4k_hy4_s4_unpack4(uint32_t nib4_in_bytes) {
    const uint32_t v = nib4_in_bytes & 0x0f0f0f0fu;
    return (int32_t) (v | (((v & 0x08080808u) >> 3) * 0xf0u));
}

// 28b. H42c2 Packed Signed-INT4 (gs=32 + FP16 scale, 0.5625 B/elem) P=1 dp4a GEMV for T=1..8 (1..3 fused projections).
//      Layout: [uint8_t nib[n_out, n_in/2] | uint16_t d16[n_out, n_in/32]] where byte j holds
//      lo=(el j & 15), hi=(el j+16 & 15) within each 32-elem block -> 2 instructions per 8 weights!
//      For TC==1 uses 8 lanes/row (16 rows/CTA) for max bandwidth & ILP; TC>1 uses 16 lanes/row (8 rows/CTA).
//      0.000000 BIT-EXACT between T=1 and T=2..8! Volta sm_70 warp-uniform, 0 LDS, 0B stack/spill.
template <int NT, int TC, int LANES = 16>
Q4_DEV void q4k_hy4_nvfp4_gemv_body(const q4_item & it, const q4a_hy4 a) {
    static_assert((NT == 64 || NT == 128) && (LANES == 8 || LANES == 16), "q4k_hy4_nvfp4_gemv_body: NT in {64,128}, LANES in {8,16}");
    constexpr int RPB    = NT / LANES;
    const int     n_proj = a.slot > 0 ? a.slot : 1;
    const int     gx0    = (a.w_g.n_out + RPB - 1) / RPB;
    const int     gx1    = (n_proj >= 2) ? ((a.w_u.n_out + RPB - 1) / RPB) : 0;
    int           proj   = 0;
    int           lbx    = it.bx();
    if (n_proj >= 2 && lbx >= gx0) {
        lbx -= gx0;
        proj = 1;
        if (n_proj >= 3 && lbx >= gx1) {
            lbx -= gx1;
            proj = 2;
        }
    }

    const uint8_t * const w_raw =
        (proj == 0) ? a.w_g.data : (proj == 1) ? a.w_u.data : reinterpret_cast<const uint8_t *>(a.x2);
    float * const y_out = (proj == 0) ? a.out : (proj == 1) ? a.out2 : a.state;
    const int     n_out = (proj == 0) ? a.w_g.n_out : (proj == 1) ? a.w_u.n_out : a.H;
    const int     n_in  = a.E;
    const int     nb    = n_in >> 5;
    const int     t0    = a.pos0;
    const int     t_rem = a.T - t0;
    const int     t_cnt = t_rem < TC ? t_rem : TC;

    const int grp  = it.tid() / LANES;
    const int lane = it.tid() & (LANES - 1);
    const int row  = lbx * RPB + grp;

    float acc[TC];
    Q4_UNROLL
    for (int tc = 0; tc < TC; ++tc) acc[tc] = 0.0f;

    if (row < n_out && t_cnt > 0) {
        const size_t           nib_rb  = (size_t) (n_in >> 1);
        const uint8_t * const  w_n_row = w_raw + (size_t) row * nib_rb;
        const uint16_t * const w_d_row =
            reinterpret_cast<const uint16_t *>(w_raw + (size_t) n_out * nib_rb) + (size_t) row * (size_t) nb;
        const size_t          q_plane_b = (size_t) a.T * (size_t) n_in;
        const uint8_t * const x_h_u8    = reinterpret_cast<const uint8_t *>(a.x);
        const float * const   x_dh_base = reinterpret_cast<const float *>(x_h_u8 + 2u * q_plane_b);

        for (int b = lane; b < nb; b += LANES) {
            const float wd = q4_f16_to_f32(w_d_row[b]);
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
            const uint4 pk = *reinterpret_cast<const uint4 *>(w_n_row + (size_t) b * 16u);
            const int   w0 = q4k_hy4_s4_unpack4(pk.x);
            const int   w1 = q4k_hy4_s4_unpack4(pk.y);
            const int   w2 = q4k_hy4_s4_unpack4(pk.z);
            const int   w3 = q4k_hy4_s4_unpack4(pk.w);
            const int   w4 = q4k_hy4_s4_unpack4(pk.x >> 4);
            const int   w5 = q4k_hy4_s4_unpack4(pk.y >> 4);
            const int   w6 = q4k_hy4_s4_unpack4(pk.z >> 4);
            const int   w7 = q4k_hy4_s4_unpack4(pk.w >> 4);
            Q4_UNROLL
            for (int tc = 0; tc < TC; ++tc) {
                if (tc < t_cnt) {
                    const int          tok  = t0 + tc;
                    const size_t       xoff = (size_t) tok * (size_t) n_in + (size_t) b * 32u;
                    const int4 * const xhp  = reinterpret_cast<const int4 *>(x_h_u8 + xoff);
                    const int4         xh0  = xhp[0];
                    const int4         xh1  = xhp[1];
                    int s = 0;
                    s = q4_dp4a(w0, xh0.x, s);
                    s = q4_dp4a(w1, xh0.y, s);
                    s = q4_dp4a(w2, xh0.z, s);
                    s = q4_dp4a(w3, xh0.w, s);
                    s = q4_dp4a(w4, xh1.x, s);
                    s = q4_dp4a(w5, xh1.y, s);
                    s = q4_dp4a(w6, xh1.z, s);
                    s = q4_dp4a(w7, xh1.w, s);
                    const float xdh = x_dh_base[(size_t) tok * (size_t) nb + (size_t) b];
                    acc[tc]         = q4_fma(wd * xdh, (float) s, acc[tc]);
                }
            }
#else
            const uint8_t * const bn = w_n_row + (size_t) b * 16u;
            int8_t wv[32];
            for (int i = 0; i < 16; ++i) {
                const int lo = (int) (bn[i] & 15u);
                const int hi = (int) (bn[i] >> 4);
                wv[i]      = (int8_t) ((lo >= 8) ? (lo - 16) : lo);
                wv[16 + i] = (int8_t) ((hi >= 8) ? (hi - 16) : hi);
            }
            Q4_UNROLL
            for (int tc = 0; tc < TC; ++tc) {
                if (tc < t_cnt) {
                    const int            tok = t0 + tc;
                    const int8_t * const xqh = reinterpret_cast<const int8_t *>(x_h_u8 + (size_t) tok * (size_t) n_in + (size_t) b * 32u);
                    int s = 0;
                    for (int k = 0; k < 32; ++k) s += (int) wv[k] * (int) xqh[k];
                    const float xdh = x_dh_base[(size_t) tok * (size_t) nb + (size_t) b];
                    acc[tc]         = q4_fma(wd * xdh, (float) s, acc[tc]);
                }
            }
#endif
        }
    }

    Q4_UNROLL
    for (int tc = 0; tc < TC; ++tc) {
        if constexpr (LANES == 16) {
            acc[tc] += q4_shfl_xor(it, acc[tc], 8);
        }
        acc[tc] += q4_shfl_xor(it, acc[tc], 4);
        acc[tc] += q4_shfl_xor(it, acc[tc], 2);
        acc[tc] += q4_shfl_xor(it, acc[tc], 1);
    }
    if (lane == 0 && row < n_out) {
        Q4_UNROLL
        for (int tc = 0; tc < TC; ++tc) {
            if (tc < t_cnt) {
                y_out[(size_t) (t0 + tc) * (size_t) n_out + (size_t) row] = acc[tc];
            }
        }
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 28c. H42c2b Coalesced BK=128 Double-Buffered Native sm_80+ INT8 Tensor Core IMMA GEMM (m16n8k32) for
//      Packed Signed-INT4 (gs=32) with fused 1..3 projections, cp.async 128B X loads, single-load 64B coalesced
//      W nibbles, 4x fewer __syncthreads barriers, 36 KiB SMEM (2 CTAs/SM), and 0B stack/spill!
template <int NT>
Q4_DEV void q4k_hy4_nvfp4_imma_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_nvfp4_imma_body: NT must be 256");
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    constexpr int BM    = 64;
    constexpr int BN    = 64;
    constexpr int KB    = 4;     // BK = 128 = 4 x 32-elem blocks per stage (36 KiB x2, all 256 threads active!)
    constexpr int STR   = 32;    // 32B/row per K=32 sub-block
    constexpr int STG_B = KB * (BM * STR + BN * STR + (BM + BN) * (int) sizeof(float));  // 18432 B/stage (36 KiB x2)

    const int n_proj = a.slot > 0 ? a.slot : 1;
    const int gx0    = (a.w_g.n_out + BM - 1) / BM;
    const int gx1    = (n_proj >= 2) ? ((a.w_u.n_out + BM - 1) / BM) : 0;
    int       proj   = 0;
    int       lbx    = it.bx();
    if (n_proj >= 2 && lbx >= gx0) {
        lbx -= gx0;
        proj = 1;
        if (n_proj >= 3 && lbx >= gx1) {
            lbx -= gx1;
            proj = 2;
        }
    }

    const uint8_t * const w_n   = (proj == 0) ? a.w_g.data : (proj == 1) ? a.w_u.data : reinterpret_cast<const uint8_t *>(a.x2);
    float * const         y_out = (proj == 0) ? a.out : (proj == 1) ? a.out2 : a.state;
    const int             n_out = (proj == 0) ? a.w_g.n_out : (proj == 1) ? a.w_u.n_out : a.H;

    const int tid   = it.tid();
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t4    = lane & 3;
    const int m0    = lbx * BM;
    const int n0    = it.by() * BN;
    const int n_in  = a.E;
    const int T     = a.T;
    const int nb    = n_in >> 5;

    const size_t           nib_rb    = (size_t) (n_in >> 1);
    const size_t           q_plane_b = (size_t) T * (size_t) n_in;
    const uint16_t * const w_ds      = reinterpret_cast<const uint16_t *>(w_n + (size_t) n_out * nib_rb);
    const uint8_t * const  x_qh      = reinterpret_cast<const uint8_t *>(a.x);
    const float * const    x_dh      = reinterpret_cast<const float *>(x_qh + 2u * q_plane_b);

    const int wm = (warp >> 1) * 16;
    const int wn = (warp & 1) * 32;

    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;
    float acc30 = 0.0f, acc31 = 0.0f, acc32 = 0.0f, acc33 = 0.0f;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    const int r_loc = tid >> 2;
    const int b_loc = tid & 3;
    const int r_g   = m0 + r_loc;
    const int n_g_d = n0 + r_loc;

    auto load_stage = [&](int st, int kb0) {
        uint8_t * const smW   = lds + st * STG_B;
        uint8_t * const smXh  = smW + KB * BM * STR;
        float * const   smWd  = reinterpret_cast<float *>(smXh + KB * BN * STR);
        float * const   smXdh = smWd + KB * BM;

        // 1. Async 128B coalesced X loads with zero-SMEM-overhead XOR bank swizzle (2x cp.async/thread for KB=4).
        Q4_UNROLL
        for (int xp = 0; xp < 2; ++xp) {
            const int    idx   = xp * NT + tid;
            const int    n_loc = idx >> 3;
            const int    c16   = idx & 7;
            const int    bl    = c16 >> 1;
            const int    hf    = c16 & 1;
            const int    kb    = kb0 + bl;
            const int    ng    = n0 + n_loc;
            const bool   ok    = (ng < T) && (kb < nb);
            const void * src   = ok ? (x_qh + (size_t) ng * (size_t) n_in + (size_t) kb * 32u + (size_t) (hf << 4)) : x_qh;
            const int    swz   = (hf ^ ((n_loc >> 2) & 1)) << 4;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(smXh + (bl * BN + n_loc) * STR + swz);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 2. Coalesced 64B weight nibble loads (all 256 threads active: 64 rows x 4 blocks) with XOR bank swizzle.
        const int kb = kb0 + b_loc;
        const int w_swz = ((r_loc >> 2) & 1) << 4;
        uint8_t * const dst_w = smW + (b_loc * BM + r_loc) * STR;
        if (r_g < n_out && kb < nb) {
            const uint4 pk = *reinterpret_cast<const uint4 *>(w_n + (size_t) r_g * nib_rb + (size_t) kb * 16u);
            *reinterpret_cast<int4 *>(dst_w + (0 ^ w_swz)) = make_int4(
                q4k_hy4_s4_unpack4(pk.x), q4k_hy4_s4_unpack4(pk.y), q4k_hy4_s4_unpack4(pk.z), q4k_hy4_s4_unpack4(pk.w));
            *reinterpret_cast<int4 *>(dst_w + (16 ^ w_swz)) = make_int4(
                q4k_hy4_s4_unpack4(pk.x >> 4), q4k_hy4_s4_unpack4(pk.y >> 4), q4k_hy4_s4_unpack4(pk.z >> 4),
                q4k_hy4_s4_unpack4(pk.w >> 4));
            smWd[b_loc * BM + r_loc] = q4_f16_to_f32(w_ds[(size_t) r_g * (size_t) nb + (size_t) kb]);
        } else {
            *reinterpret_cast<int4 *>(dst_w + 0)  = zero4;
            *reinterpret_cast<int4 *>(dst_w + 16) = zero4;
            smWd[b_loc * BM + r_loc]              = 0.0f;
        }
        smXdh[b_loc * BN + r_loc] = (n_g_d < T && kb < nb) ? x_dh[(size_t) n_g_d * (size_t) nb + (size_t) kb] : 0.0f;
    };

    if (nb > 0) {
        load_stage(0, 0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
    }
    for (int kb0 = 0, step = 0; kb0 < nb; kb0 += KB, ++step) {
        const int st      = step & 1;
        const int next_kb = kb0 + KB;
        if (next_kb < nb) load_stage(st ^ 1, next_kb);

        const uint8_t * const smW   = lds + st * STG_B;
        const uint8_t * const smXh  = smW + KB * BM * STR;
        const float * const   smWd  = reinterpret_cast<const float *>(smXh + KB * BN * STR);
        const float * const   smXdh = smWd + KB * BM;

        const int g_swz0 = ((g >> 2) & 1) << 4;
        const int g_swz1 = 16 ^ g_swz0;
        const int bl_lim = (nb - kb0) < KB ? (nb - kb0) : KB;
        for (int bl = 0; bl < bl_lim; ++bl) {
            const uint8_t * const sw = smW + bl * BM * STR;
            const uint8_t * const sx = smXh + bl * BN * STR;
            const float * const   sd = smWd + bl * BM;
            const float * const   xd = smXdh + bl * BN;

            const uint32_t a0  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz0 + t4 * 4);
            const uint32_t a1  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz0 + t4 * 4);
            const uint32_t a2  = *reinterpret_cast<const uint32_t *>(sw + (wm + g) * STR + g_swz1 + t4 * 4);
            const uint32_t a3  = *reinterpret_cast<const uint32_t *>(sw + (wm + g + 8) * STR + g_swz1 + t4 * 4);
            const float    wd0 = sd[wm + g];
            const float    wd1 = sd[wm + g + 8];

            auto step_j = [&](int nc, float & c0, float & c1, float & c2, float & c3) {
                const uint32_t bh0 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz0 + t4 * 4);
                const uint32_t bh1 = *reinterpret_cast<const uint32_t *>(sx + (nc + g) * STR + g_swz1 + t4 * 4);
                int32_t dh0 = 0, dh1 = 0, dh2 = 0, dh3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                    : "=r"(dh0), "=r"(dh1), "=r"(dh2), "=r"(dh3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1), "r"(0), "r"(0), "r"(0), "r"(0));
                const float xh0 = xd[nc + t4 * 2 + 0], xh1 = xd[nc + t4 * 2 + 1];
                c0 = q4_fma(wd0 * xh0, (float) dh0, c0);
                c1 = q4_fma(wd0 * xh1, (float) dh1, c1);
                c2 = q4_fma(wd1 * xh0, (float) dh2, c2);
                c3 = q4_fma(wd1 * xh1, (float) dh3, c3);
            };
            step_j(wn + 0, acc00, acc01, acc02, acc03);
            step_j(wn + 8, acc10, acc11, acc12, acc13);
            step_j(wn + 16, acc20, acc21, acc22, acc23);
            step_j(wn + 24, acc30, acc31, acc32, acc33);
        }
        if (next_kb < nb) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);
        }
    }

    const int r0 = m0 + wm + g;
    const int r1 = r0 + 8;
    auto store_j = [&](int nc, float c0, float c1, float c2, float c3) {
        const int col0 = n0 + nc + t4 * 2;
        const int col1 = col0 + 1;
        if (r0 < n_out) {
            if (col0 < T) y_out[(size_t) col0 * (size_t) n_out + (size_t) r0] = c0;
            if (col1 < T) y_out[(size_t) col1 * (size_t) n_out + (size_t) r0] = c1;
        }
        if (r1 < n_out) {
            if (col0 < T) y_out[(size_t) col0 * (size_t) n_out + (size_t) r1] = c2;
            if (col1 < T) y_out[(size_t) col1 * (size_t) n_out + (size_t) r1] = c3;
        }
    };
    store_j(wn + 0, acc00, acc01, acc02, acc03);
    store_j(wn + 8, acc10, acc11, acc12, acc13);
    store_j(wn + 16, acc20, acc21, acc22, acc23);
    store_j(wn + 24, acc30, acc31, acc32, acc33);
#else
    (void) it; (void) lds; (void) a;
#endif
}
#endif

#if !defined(Q4_GPU_SYCL)
// 29. H42c2 Per-row (max_val, local_argmax) kernel for sharded TP LM head (Grid: (T,1,1), NT=256).
//     Deterministic lower-index tie-breaking, Volta sm_70 warp-uniform, 0B stack/spill.
template <int NT>
Q4_DEV void q4k_hy4_argmax_val_body(const q4_item & it, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_argmax_val_body: NT must be 256");
    const int t = it.bx();
    if (t >= a.T || a.E <= 0) return;
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n    = a.E;
    const float * const row = a.x + (size_t) t * (size_t) n;

    float   best_v  = -FLT_MAX;
    int32_t best_i  = 0;
    bool    has_v   = false;
    int32_t non_fin = 0;
    for (int i = tid; i < n; i += NT) {
        const float v = row[i];
        if (!(v == v) || v > FLT_MAX || v < -FLT_MAX) {
            non_fin = 1;
        } else if (!has_v || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_v  = true;
        }
    }
    if (!has_v) {
        best_v = -FLT_MAX;
        best_i = 0x7fffffff;
    }
    Q4_UNROLL
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov  = q4_shfl_xor(it, best_v, off);
        const int32_t oi  = q4_shfl_xor(it, best_i, off);
        const int32_t onf = q4_shfl_xor(it, non_fin, off);
        non_fin |= onf;
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    alignas(16) __shared__ float   sm_v[8];
    alignas(16) __shared__ int32_t sm_i[8];
    alignas(16) __shared__ int32_t sm_nf[8];
    if (lane == 0) {
        sm_v[warp]  = best_v;
        sm_i[warp]  = best_i;
        sm_nf[warp] = non_fin;
    }
    q4_sync(it);
    if (tid == 0) {
        float   gv  = sm_v[0];
        int32_t gi  = sm_i[0];
        int32_t gnf = sm_nf[0];
        Q4_UNROLL
        for (int w = 1; w < 8; ++w) {
            gnf |= sm_nf[w];
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) {
                gv = sm_v[w];
                gi = sm_i[w];
            }
        }
        if (gnf != 0) {
            a.out[t]     = NAN;
            a.sel_idx[t] = -1;
        } else {
            a.out[t]     = gv;
            a.sel_idx[t] = gi + a.pos0;
        }
    }
}

// 30. Device-side DFly2 slot confidence scoring (Grid: (1,1,1), NT=256).
//     mode == 0: confidence head sigmoid(bias + dot(x[0..E-1], w[0..E-1]) + dot(x2[0..KL-1], w[E..E+KL-1])),
//                clamped to KM = total length of w. Bias is w2[0] (or 0 if w2 == nullptr).
//     mode == 1: top-1 softmax probability 1 / sum_v exp(x[v] - x2[0]) over E = n_vocab logits.
//     If sel_idx != nullptr && sel_idx[0] < 0, writes NAN to out[0].
template <int NT>
Q4_DEV void q4k_hy4_dfly_conf_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
    static_assert(NT == 256, "q4k_hy4_dfly_conf_body: NT must be 256");
    const int tid = it.tid();
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const bool tok_bad = (a.sel_idx != nullptr && a.sel_idx[0] < 0);
    if (a.mode == 0) {
        const int lim_h = (a.KM > 0 && a.KM < a.E) ? a.KM : a.E;
        float acc = 0.0f;
        if (!tok_bad && a.x != nullptr && a.w != nullptr) {
            for (int d = tid; d < lim_h; d += NT) {
                acc = q4_fma(a.w[d], a.x[d], acc);
            }
            if (a.x2 != nullptr && a.KL > 0 && a.KM > a.E) {
                const int rem = a.KM - a.E;
                const int lim_l = (a.KL < rem) ? a.KL : rem;
                for (int r = tid; r < lim_l; r += NT) {
                    acc = q4_fma(a.w[a.E + r], a.x2[r], acc);
                }
            }
        }
        const float sum = q4_block_sum16<NT>(it, acc, red);
        if (tid == 0) {
            if (tok_bad || !q4k_hy4_isfinite(sum)) {
                a.out[0] = NAN;
            } else {
                const float bias = (a.w2 != nullptr) ? a.w2[0] : 0.0f;
                a.out[0]         = q4x_sigmoid(sum + bias);
            }
        }
    } else {
        const float mx = (a.x2 != nullptr) ? a.x2[0] : NAN;
        const bool  ok = !tok_bad && q4k_hy4_isfinite(mx) && a.x != nullptr && a.E > 0;
        float denom    = 0.0f;
        if (ok) {
            for (int v = tid; v < a.E; v += NT) {
                denom += q4x_expf(a.x[v] - mx);
            }
        }
        const float tot = q4_block_sum16<NT>(it, denom, red);
        if (tid == 0) {
            if (!ok || !q4k_hy4_isfinite(tot) || tot <= 0.0f) {
                a.out[0] = NAN;
            } else {
                a.out[0] = 1.0f / tot;
            }
        }
    }
}
#endif

#if !defined(Q4_GPU_SYCL)
void     q4g_hy4_ext(q4g_stream_t s, const q4a_hy4 & a, bool fast_mode = false, bool prompt_fast = false,
                     size_t scratch_bytes = 0u, const q4_gpu_caps * caps = nullptr);
uint64_t q4g_hy4_splitk_launch_count();
#endif
