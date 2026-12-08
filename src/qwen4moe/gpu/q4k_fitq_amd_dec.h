// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_amd_dec.h - AMD HIP fast integer-exact decode and verify-window kernels for FITQ 1.0:
//   - Coalesced uint4-along-K plain8 decode (eliminates 4096-byte cross-lane stride on out_proj / lm_head)
//   - Code-specialized packed trellis decode (t2..t6) with wave-per-strip 128-row slabs
//   - Direct register-operand RDNA 3/3.5 INT8 WMMA (16x16x16) for T = 2..16 (zero weight/activation LDS in K-loop)
//   - Shared deterministic in-wave 128-pt output FWHT epilogue + scoped-atomic integer split-K (no finalize launch)
// Bit-identical integer dot products across T=1 dp4a, T=2..16 WMMA, and any split-K factor (off == mtp == on,
// MAYA_Q4_GPU_N_SM_OVERRIDE=36 == 170). Zero host-side arch-name checks, zero FP64, zero fixed GPU grids.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_amd_dec {
    q4a_mm          mm{};
    q4_wdesc        w{};
    const int32_t * xq        = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *   x_scale   = nullptr;  // per-row activation scale [rows]
    const int32_t * x_sum     = nullptr;  // per-row exact sum of int8 xq [rows]
    int32_t *       acc_i32   = nullptr;  // self-zeroing atomic split-K buffer [n_slabs * tc_cap * 128]
    uint32_t *      done_cnt  = nullptr;  // self-zeroing atomic slab arrival counter [n_slabs]
    const int32_t * sel       = nullptr;  // MoE expert ids [T][lsel] (mode == 1)
    float *         y_moe     = nullptr;  // MoE output buffer (mode == 1)
    int32_t         ldy_moe   = 0;
    int32_t         t_off     = 0;
    int32_t         t_count   = 0;
    int32_t         k_il      = 1;
    int32_t         lsel      = 0;
    int32_t         ks        = 1;
    int32_t         tc_cap    = 1;        // stride in rows per slab inside acc_i32
    int32_t         mode      = 0;        // 0 = 2-D dense, 1 = per-slot MoE
    int32_t         shared_x  = 0;        // mode 1: 1 when experts share rotated input per token
};

constexpr int q4k_fitq_amd_dec_nt = 256;

// LDS for slab128: up to 16 tokens * 128 int32_t (8192 B) + 16 B flag = 8208 B.
// For TC == 1 only 128 int32_t (512 B) + 16 B = 528 B.
Q4_HD size_t q4k_fitq_amd_dec_lds(int32_t tc) {
    return q4k_fitq_align16((size_t) (tc == 1 ? 256u : (size_t) tc * 128u) * sizeof(int32_t)) + 16u;
}

// Caps-driven split-K planner for 128-row slabs on AMD HIP.
// Exact int32 atomic accumulation makes outputs bit-identical for every ks >= 1.
// Picks power-of-two ks so n_kt divides evenly with zero remainder and balances across WGPs.
inline int32_t q4k_fitq_amd_plan_ks(int32_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps,
                                    int32_t max_slabs) {
    const int32_t n_slabs = (N / 128) * n_slots;
    const int32_t n_kt    = K / 16;
    if (n_slabs <= 0 || n_slabs > max_slabs || n_kt < 32) {
        return 1;
    }
    const int     eff_cu      = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 20;
    const int32_t target_ctas = eff_cu * 6 > 120 ? eff_cu * 6 : 120;
    if (n_slabs >= target_ctas) {
        return 1;
    }
    int32_t max_ks = n_kt / 16;
    if (max_ks > 8) {
        max_ks = 8;
    }
    int32_t ks = 1;
    while (ks * 2 <= max_ks && n_slabs * ks < target_ctas) {
        ks *= 2;
    }
    return ks;
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

#    if defined(__HIP_DEVICE_COMPILE__)
#        if defined(__GFX11__)
#            define Q4_FITQ_AMD_DEC_WMMA 11
#        elif defined(__GFX12__)
#            define Q4_FITQ_AMD_DEC_WMMA 12
#        endif
#    endif

typedef int32_t q4_fitq_dec_i2 __attribute__((ext_vector_type(2)));
typedef int32_t q4_fitq_dec_i4 __attribute__((ext_vector_type(4)));
typedef int32_t q4_fitq_dec_i8 __attribute__((ext_vector_type(8)));

// Deterministic shared in-wave 128-pt output FWHT epilogue (valid for wave32 and wave64).
// For wave32: each lane owns 4 contiguous rows r = 4*lane + {0,1,2,3} of the 128-row slab.
// For wave64: each lane owns 2 contiguous rows r = 2*lane + {0,1} of the 128-row slab.
// Identical float arithmetic order for every kernel (dp4a, WMMA, split-K, prompt GEMM).
Q4_DEV void q4k_fitq_amd_epi_128_wave(int lane, const int32_t * dot_in, const uint16_t * s_row_ptr,
                                      const uint32_t * out_signs, int32_t raw_r0, int32_t log_r0, float centre_s8,
                                      float unit, float xs, float xsum_f, int32_t out_col, bool use_epi,
                                      const q4a_mm & mm, float * y_moe, int32_t ldy_moe) {
    const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(128);
    const float us       = unit * xs;
#    if Q4_WARP == 32
    float v0 = ((float) dot_in[0] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 4 * lane + 0]));
    float v1 = ((float) dot_in[1] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 4 * lane + 1]));
    float v2 = ((float) dot_in[2] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 4 * lane + 2]));
    float v3 = ((float) dot_in[3] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 4 * lane + 3]));

    // Stage h = 1 (bit 0)
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    // Stage h = 2 (bit 1)
    {
        const float a0 = v0 + v2, b0 = v0 - v2;
        const float a1 = v1 + v3, b1 = v1 - v3;
        v0 = a0; v2 = b0; v1 = a1; v3 = b1;
    }
    // Stages h = 4, 8, 16, 32, 64 via wave32 shuffles (masks 1, 2, 4, 8, 16)
    Q4_UNROLL for (int m = 1; m < 32; m <<= 1) {
        const bool  hi = (lane & m) != 0;
        const float o0 = __shfl_xor(v0, m, 32);
        const float o1 = __shfl_xor(v1, m, 32);
        const float o2 = __shfl_xor(v2, m, 32);
        const float o3 = __shfl_xor(v3, m, 32);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    float vals[4] = {v0 * inv_sqrt, v1 * inv_sqrt, v2 * inv_sqrt, v3 * inv_sqrt};
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        const int r = 4 * lane + i;
        float     o = vals[i];
        if (out_signs != nullptr) {
            const int32_t  b  = raw_r0 + r;
            const uint32_t sw = out_signs[b >> 5];
            if ((sw >> (b & 31)) & 1u) {
                o = -o;
            }
        }
        if (use_epi) {
            q4k_fitq_store_epi(mm, log_r0 + r, out_col, o);
        } else {
            y_moe[(int64_t) out_col * ldy_moe + log_r0 + r] = o;
        }
    }
#    else
    float v0 = ((float) dot_in[0] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 2 * lane + 0]));
    float v1 = ((float) dot_in[1] - centre_s8 * xsum_f) * (us * q4_f16_to_f32(s_row_ptr[raw_r0 + 2 * lane + 1]));
    {
        const float a = v0 + v1, b = v0 - v1;
        v0 = a; v1 = b;
    }
    Q4_UNROLL for (int m = 1; m < 64; m <<= 1) {
        const bool  hi = (lane & m) != 0;
        const float o0 = __shfl_xor(v0, m, 64);
        const float o1 = __shfl_xor(v1, m, 64);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    float vals[2] = {v0 * inv_sqrt, v1 * inv_sqrt};
    Q4_UNROLL for (int i = 0; i < 2; ++i) {
        const int r = 2 * lane + i;
        float     o = vals[i];
        if (out_signs != nullptr) {
            const int32_t  b  = raw_r0 + r;
            const uint32_t sw = out_signs[b >> 5];
            if ((sw >> (b & 31)) & 1u) {
                o = -o;
            }
        }
        if (use_epi) {
            q4k_fitq_store_epi(mm, log_r0 + r, out_col, o);
        } else {
            y_moe[(int64_t) out_col * ldy_moe + log_r0 + r] = o;
        }
    }
#    endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: Coalesced plain8 decode for rot_out == 1 (e.g. lm_head [248320, 2048]).
// 8 lanes per output row reading uint4 (16 bytes) contiguous along K -> 128 B contiguous cache line per step.
// NT = 256 -> 32 rows per work-group. Grid = (ceil(N / 32), ceil(t_count / TC), 1).

template <int TC>
__attribute__((noinline)) Q4_DEV void q4k_fitq_amd_rot1_packed_cold(const uint8_t * base,
                                                                     const q4_fitq_slice_desc & d, int32_t raw_r,
                                                                     int32_t K, int32_t kl, const int32_t * xq_base,
                                                                     int32_t tc_n, int32_t (&acc)[TC]) {
    const int32_t         k4_n    = K >> 2;
    const int32_t         n_kt    = K >> 4;
    const int32_t         tb      = q4k_fitq_tile_words(d.code) * 4;
    const int32_t         raw_rt  = raw_r >> 4;
    const int32_t         rr      = raw_r & 15;
    const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
    for (int32_t kt = kl; kt < n_kt; kt += 8) {
        const uint32_t * tw  = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        const int32_t    qs0 = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 0) ^ 0x80808080u);
        const int32_t    qs1 = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 1) ^ 0x80808080u);
        const int32_t    qs2 = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 2) ^ 0x80808080u);
        const int32_t    qs3 = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + 3) ^ 0x80808080u);
        const int32_t    k4  = kt << 2;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    s  = acc[ti];
                s             = q4_dp4a(qs0, xv.x, s);
                s             = q4_dp4a(qs1, xv.y, s);
                s             = q4_dp4a(qs2, xv.z, s);
                s             = q4_dp4a(qs3, xv.w, s);
                acc[ti]       = s;
            }
        }
    }
}

template <int NT, int TC>
Q4_DEV void q4k_fitq_amd_plain8_rot1(const q4_item & it, const q4a_fitq_amd_dec & a) {
    static_assert(NT == 256, "q4k_fitq_amd_plain8_rot1: NT must be 256");
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t log_r    = it.bx() * 32 + (tid >> 3);
    const int32_t kl       = tid & 7;  // 0..7 along K
    if (log_r >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const uint8_t * const     base = a.mm.w.data;
    const q4_fitq_slice_desc  d    = a.mm.w.fitq[0];
    const int32_t             tc_n = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    const int32_t             log_blk = (d.row_block > 0) ? (log_r / d.row_block) : 0;
    const int32_t             raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t             raw_r   = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r - log_blk * d.row_block)) : log_r;
    const int32_t             k4_n    = K >> 2;
    const int32_t * const     xq_base = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc[ti] = 0;
    }

    if (d.code < 0) {
        const uint32_t * const row_u32 =
            reinterpret_cast<const uint32_t *>(base + d.off_streams + (uint64_t) raw_r * (uint64_t) K);
        for (int32_t k4 = kl << 2; k4 < k4_n; k4 += 32) {
            const uint4   wv  = *reinterpret_cast<const uint4 *>(row_u32 + k4);
            const int32_t qs0 = (int32_t) (wv.x ^ 0x80808080u);
            const int32_t qs1 = (int32_t) (wv.y ^ 0x80808080u);
            const int32_t qs2 = (int32_t) (wv.z ^ 0x80808080u);
            const int32_t qs3 = (int32_t) (wv.w ^ 0x80808080u);
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                    int32_t    s  = acc[ti];
                    s             = q4_dp4a(qs0, xv.x, s);
                    s             = q4_dp4a(qs1, xv.y, s);
                    s             = q4_dp4a(qs2, xv.z, s);
                    s             = q4_dp4a(qs3, xv.w, s);
                    acc[ti]       = s;
                }
            }
        }
    } else {
        q4k_fitq_amd_rot1_packed_cold<TC>(base, d, raw_r, K, kl, xq_base, tc_n, acc);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[raw_r]);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sum = acc[ti];
            sum += __shfl_xor(sum, 4, Q4_WARP);
            sum += __shfl_xor(sum, 2, Q4_WARP);
            sum += __shfl_xor(sum, 1, Q4_WARP);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const float   val = ((float) sum - centre_s8 * (float) a.x_sum[rid]) * (unit * a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: Fast 128-row slab decode & verify-window kernel (rot_out == 128) for both packed trellis (t2..t6)
// and plain8, with scoped-atomic integer split-K and in-wave 128-pt FWHT epilogue.
//
// Packed TC == 1: wave w (0..7) owns strip w (16 rows); hi=0/1 alternate K-tiles, int4 xq loads, dp4a.
// Packed TC == 16 (2..16 rows) on RDNA3/3.5 (__GFX11__): wave w owns strip w; hi=0/1 decode 2 K-tiles into
//   registers, __shfl_xor(16) exchange, direct register-operand WMMA (0 weight LDS, 0 activation LDS in K-loop).
// Plain8: wave w owns 16 rows; all 32 lanes read uint4 contiguous along K (512 B/wave coalesced!).
//
// Grid:
//   mode 0 (dense): (N / 128, ks, ceil(t_count / TC))
//   mode 1 (MoE):   (N / 128, ks, t_count * k_il)     [TC == 1]

template <int CODE>
Q4_DEV int32_t q4k_fitq_amd_packed_t1_loop(const uint8_t * streams, int32_t tb, int32_t hi, int32_t rr, int32_t kt0,
                                           int32_t kt1, const int32_t * xq_base) {
    int32_t acc = 0;
    for (int32_t kt = kt0 + hi; kt < kt1; kt += 2) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (kt << 2));
        acc           = q4_dp4a((int32_t) (q0 ^ 0x80808080u), xv.x, acc);
        acc           = q4_dp4a((int32_t) (q1 ^ 0x80808080u), xv.y, acc);
        acc           = q4_dp4a((int32_t) (q2 ^ 0x80808080u), xv.z, acc);
        acc           = q4_dp4a((int32_t) (q3 ^ 0x80808080u), xv.w, acc);
    }
    return acc;
}

#    if defined(Q4_FITQ_AMD_DEC_WMMA) && Q4_FITQ_AMD_DEC_WMMA == 11
template <int CODE>
Q4_DEV q4_fitq_dec_i8 q4k_fitq_amd_packed_wmma11_loop(const uint8_t * streams, int32_t tb, int32_t hi, int32_t row,
                                                      int32_t kt0, int32_t kt1, const int32_t * xq_base,
                                                      int32_t k4_stride, int32_t tc_n) {
    q4_fitq_dec_i8 acc   = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool     x_ok  = (row < tc_n);
    const int32_t * xrow = x_ok ? (xq_base + (int64_t) row * k4_stride) : nullptr;
    for (int32_t kt = kt0; kt < kt1; kt += 2) {
        const int32_t my_kt = kt + hi;
        uint32_t      q0 = 0, q1 = 0, q2 = 0, q3 = 0;
        if (my_kt < kt1) {
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) my_kt * (uint64_t) tb);
            q4k_fitq_decode_row4<CODE>(tw, row, q0, q1, q2, q3);
            q0 ^= 0x80808080u;
            q1 ^= 0x80808080u;
            q2 ^= 0x80808080u;
            q3 ^= 0x80808080u;
        }
        const int32_t o0 = __shfl_xor((int32_t) q0, 16, 32);
        const int32_t o1 = __shfl_xor((int32_t) q1, 16, 32);
        const int32_t o2 = __shfl_xor((int32_t) q2, 16, 32);
        const int32_t o3 = __shfl_xor((int32_t) q3, 16, 32);

        const q4_fitq_dec_i4 af0 = hi ? q4_fitq_dec_i4{o0, o1, o2, o3}
                                      : q4_fitq_dec_i4{(int32_t) q0, (int32_t) q1, (int32_t) q2, (int32_t) q3};
        q4_fitq_dec_i4       bf0 = {0, 0, 0, 0};
        if (x_ok) {
            const int4 xv = *reinterpret_cast<const int4 *>(xrow + (kt << 2));
            bf0           = {xv.x, xv.y, xv.z, xv.w};
        }
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, acc, false);

        if (kt + 1 < kt1) {
            const q4_fitq_dec_i4 af1 = hi ? q4_fitq_dec_i4{(int32_t) q0, (int32_t) q1, (int32_t) q2, (int32_t) q3}
                                          : q4_fitq_dec_i4{o0, o1, o2, o3};
            q4_fitq_dec_i4       bf1 = {0, 0, 0, 0};
            if (x_ok) {
                const int4 xv = *reinterpret_cast<const int4 *>(xrow + ((kt + 1) << 2));
                bf1           = {xv.x, xv.y, xv.z, xv.w};
            }
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, acc, false);
        }
    }
    return acc;
}
#    endif

// Helper: dispatch packed T==1 loop by code (keeps hot codes specialized and VGPR count low)
Q4_DEV int32_t q4k_fitq_amd_packed_t1_dispatch(int8_t code, const uint8_t * streams, int32_t tb, int32_t hi, int32_t rr,
                                               int32_t kt0, int32_t kt1, const int32_t * xq_base) {
    switch (code) {
        case 4: return q4k_fitq_amd_packed_t1_loop<4>(streams, tb, hi, rr, kt0, kt1, xq_base);
        case 5: return q4k_fitq_amd_packed_t1_loop<5>(streams, tb, hi, rr, kt0, kt1, xq_base);
        case 6: return q4k_fitq_amd_packed_t1_loop<6>(streams, tb, hi, rr, kt0, kt1, xq_base);
        case 2: return q4k_fitq_amd_packed_t1_loop<2>(streams, tb, hi, rr, kt0, kt1, xq_base);
        case 3: return q4k_fitq_amd_packed_t1_loop<3>(streams, tb, hi, rr, kt0, kt1, xq_base);
        case 1: return q4k_fitq_amd_packed_t1_loop<1>(streams, tb, hi, rr, kt0, kt1, xq_base);
        default: return q4k_fitq_amd_packed_t1_loop<0>(streams, tb, hi, rr, kt0, kt1, xq_base);
    }
}

#    if defined(Q4_FITQ_AMD_DEC_WMMA) && Q4_FITQ_AMD_DEC_WMMA == 11
Q4_DEV q4_fitq_dec_i8 q4k_fitq_amd_packed_wmma11_dispatch(int8_t code, const uint8_t * streams, int32_t tb, int32_t hi,
                                                          int32_t row, int32_t kt0, int32_t kt1,
                                                          const int32_t * xq_base, int32_t k4_stride, int32_t tc_n) {
    switch (code) {
        case 4: return q4k_fitq_amd_packed_wmma11_loop<4>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        case 5: return q4k_fitq_amd_packed_wmma11_loop<5>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        case 6: return q4k_fitq_amd_packed_wmma11_loop<6>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        case 2: return q4k_fitq_amd_packed_wmma11_loop<2>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        case 3: return q4k_fitq_amd_packed_wmma11_loop<3>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        case 1: return q4k_fitq_amd_packed_wmma11_loop<1>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
        default: return q4k_fitq_amd_packed_wmma11_loop<0>(streams, tb, hi, row, kt0, kt1, xq_base, k4_stride, tc_n);
    }
}
#    endif

// Fallback packed multi-token dp4a loop for non-gfx11 AMD targets (RDNA2/RDNA4/CDNA)
template <int CODE, int TC>
Q4_DEV void q4k_fitq_amd_packed_dp4a_tc_loop(const uint8_t * streams, int32_t tb, int32_t hi, int32_t rr, int32_t kt0,
                                             int32_t kt1, const int32_t * xq_base, int32_t k4_stride, int32_t tc_n,
                                             int32_t (&acc)[TC]) {
    for (int32_t kt = kt0 + hi; kt < kt1; kt += 2) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
        const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
        const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
        const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
        const int32_t k4  = kt << 2;
        for (int ti = 0; ti < tc_n; ++ti) {
            const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_stride + k4);
            int32_t    s  = acc[ti];
            s             = q4_dp4a(qs0, xv.x, s);
            s             = q4_dp4a(qs1, xv.y, s);
            s             = q4_dp4a(qs2, xv.z, s);
            s             = q4_dp4a(qs3, xv.w, s);
            acc[ti]       = s;
        }
    }
}

// Noinline plain8 slab helper so packed trellis kernels keep low VGPR count (<=40) and max occupancy.
template <int TC>
__attribute__((noinline)) Q4_DEV void q4k_fitq_amd_plain8_slab(const uint8_t * base, uint64_t off_streams,
                                                               int32_t raw_r0, int32_t K, int32_t kt0, int32_t kt1,
                                                               const int32_t * xq_base, int32_t k4_str, int32_t tc_n,
                                                               int wid, int lane, bool split_k, int32_t * acc_slab,
                                                               int32_t * s_dot) {
    const int32_t k4_0 = kt0 << 2;
    const int32_t k4_1 = kt1 << 2;
#    if Q4_WARP == 32
    const int r_base = wid * 16;
    if constexpr (TC == 1) {
        for (int rb = 0; rb < 16; rb += 2) {
            const uint32_t * p0 =
                reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + r_base + rb + 0) * K);
            const uint32_t * p1 =
                reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + r_base + rb + 1) * K);
            int32_t s0 = 0, s1 = 0;
            for (int32_t k4 = k4_0 + (lane << 2); k4 < k4_1; k4 += 128) {
                const int4  xv = *reinterpret_cast<const int4 *>(xq_base + k4);
                const uint4 w0 = *reinterpret_cast<const uint4 *>(p0 + k4);
                const uint4 w1 = *reinterpret_cast<const uint4 *>(p1 + k4);
                s0 = q4_dp4a((int32_t) (w0.x ^ 0x80808080u), xv.x, s0);
                s0 = q4_dp4a((int32_t) (w0.y ^ 0x80808080u), xv.y, s0);
                s0 = q4_dp4a((int32_t) (w0.z ^ 0x80808080u), xv.z, s0);
                s0 = q4_dp4a((int32_t) (w0.w ^ 0x80808080u), xv.w, s0);
                s1 = q4_dp4a((int32_t) (w1.x ^ 0x80808080u), xv.x, s1);
                s1 = q4_dp4a((int32_t) (w1.y ^ 0x80808080u), xv.y, s1);
                s1 = q4_dp4a((int32_t) (w1.z ^ 0x80808080u), xv.z, s1);
                s1 = q4_dp4a((int32_t) (w1.w ^ 0x80808080u), xv.w, s1);
            }
            Q4_UNROLL for (int m = 16; m > 0; m >>= 1) {
                s0 += __shfl_xor(s0, m, 32);
                s1 += __shfl_xor(s1, m, 32);
            }
            if (lane == 0) {
                if (split_k) {
                    __hip_atomic_fetch_add(acc_slab + r_base + rb + 0, s0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    __hip_atomic_fetch_add(acc_slab + r_base + rb + 1, s1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    s_dot[r_base + rb + 0] = s0;
                    s_dot[r_base + rb + 1] = s1;
                }
            }
        }
    } else {
        for (int rb = 0; rb < 16; ++rb) {
            const uint32_t * p0 =
                reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + r_base + rb) * K);
            int32_t sv[16];
            Q4_UNROLL for (int ti = 0; ti < 16; ++ti) {
                sv[ti] = 0;
            }
            for (int32_t k4 = k4_0 + (lane << 2); k4 < k4_1; k4 += 128) {
                const uint4   w0  = *reinterpret_cast<const uint4 *>(p0 + k4);
                const int32_t qs0 = (int32_t) (w0.x ^ 0x80808080u);
                const int32_t qs1 = (int32_t) (w0.y ^ 0x80808080u);
                const int32_t qs2 = (int32_t) (w0.z ^ 0x80808080u);
                const int32_t qs3 = (int32_t) (w0.w ^ 0x80808080u);
                for (int ti = 0; ti < tc_n; ++ti) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_str + k4);
                    int32_t    s  = sv[ti];
                    s             = q4_dp4a(qs0, xv.x, s);
                    s             = q4_dp4a(qs1, xv.y, s);
                    s             = q4_dp4a(qs2, xv.z, s);
                    s             = q4_dp4a(qs3, xv.w, s);
                    sv[ti]        = s;
                }
            }
            for (int ti = 0; ti < tc_n; ++ti) {
                int32_t s = sv[ti];
                Q4_UNROLL for (int m = 16; m > 0; m >>= 1) {
                    s += __shfl_xor(s, m, 32);
                }
                if (lane == 0) {
                    if (split_k) {
                        __hip_atomic_fetch_add(acc_slab + ti * 128 + r_base + rb, s, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        s_dot[ti * 128 + r_base + rb] = s;
                    }
                }
            }
        }
    }
#    else
    const int r_base = wid * 32;
    for (int rb = 0; rb < 32; ++rb) {
        const uint32_t * p0 =
            reinterpret_cast<const uint32_t *>(base + off_streams + (uint64_t) (raw_r0 + r_base + rb) * K);
        int32_t sv[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            sv[ti] = 0;
        }
        for (int32_t k4 = k4_0 + (lane << 2); k4 < k4_1; k4 += 256) {
            const uint4   w0  = *reinterpret_cast<const uint4 *>(p0 + k4);
            const int32_t qs0 = (int32_t) (w0.x ^ 0x80808080u);
            const int32_t qs1 = (int32_t) (w0.y ^ 0x80808080u);
            const int32_t qs2 = (int32_t) (w0.z ^ 0x80808080u);
            const int32_t qs3 = (int32_t) (w0.w ^ 0x80808080u);
            for (int ti = 0; ti < tc_n; ++ti) {
                const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_str + k4);
                int32_t    s  = sv[ti];
                s             = q4_dp4a(qs0, xv.x, s);
                s             = q4_dp4a(qs1, xv.y, s);
                s             = q4_dp4a(qs2, xv.z, s);
                s             = q4_dp4a(qs3, xv.w, s);
                sv[ti]        = s;
            }
        }
        for (int ti = 0; ti < tc_n; ++ti) {
            int32_t s = sv[ti];
            Q4_UNROLL for (int m = 32; m > 0; m >>= 1) {
                s += __shfl_xor(s, m, 64);
            }
            if (lane == 0) {
                if (split_k) {
                    __hip_atomic_fetch_add(acc_slab + ti * 128 + r_base + rb, s, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    s_dot[ti * 128 + r_base + rb] = s;
                }
            }
        }
    }
#    endif
}

// Kernel body for 128-row slab decode & verify (TC == 1 or TC == 16).
template <int NT, int TC>
Q4_DEV void q4k_fitq_amd_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_dec & a) {
    static_assert(NT == 256, "q4k_fitq_amd_slab128: NT must be 256");
    static_assert(TC == 1 || TC == 16, "q4k_fitq_amd_slab128: TC must be 1 or 16");

    int32_t * const  s_dot   = q4_lds_take<int32_t>(lds, (size_t) (TC == 1 ? 256u : (size_t) TC * 128u));
    uint32_t * const s_flag  = q4_lds_take<uint32_t>(lds, 4u);
    const int        tid     = it.tid();
    const int32_t    slab_bx = it.bx();
    const int32_t    ks_idx  = it.by();
    const int32_t    log_r0  = slab_bx * 128;

    int32_t            N        = 0;
    int32_t            K        = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};
    const int32_t *    xq_base  = nullptr;
    int32_t            tc_n     = 1;
    int32_t            x_rid0   = 0;
    int32_t            out_col0 = 0;
    int32_t            slab_id  = 0;
    bool               use_epi  = true;

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        const int32_t bz       = it.bz();
        const int32_t local_t0 = bz * TC;
        if (log_r0 >= N || ks_idx >= a.ks || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base     = a.mm.w.data;
        d        = a.mm.w.fitq[0];
        tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        xq_base  = a.xq + (int64_t) local_t0 * (K >> 2);
        x_rid0   = local_t0;
        out_col0 = a.t_off + local_t0;
        slab_id  = bz * (N / 128) + slab_bx;
        use_epi  = true;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t slot = it.bz();
        if (log_r0 >= N || ks_idx >= a.ks || slot >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = slot / a.k_il;
        const int32_t j  = slot - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        base             = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        d        = a.w.fitq[e];
        tc_n     = 1;
        x_rid0   = a.shared_x != 0 ? lt : slot;
        xq_base  = a.xq + (int64_t) x_rid0 * (K >> 2);
        out_col0 = slot;
        slab_id  = slot * (N / 128) + slab_bx;
        use_epi  = false;
    }

    const int32_t log_blk = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0  = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const int32_t n_kt    = K >> 4;
    const int32_t kt0     = (ks_idx * n_kt) / a.ks;
    const int32_t kt1     = ((ks_idx + 1) * n_kt) / a.ks;
    const int32_t k4_str  = K >> 2;
    const int     wid     = q4_warp_id(it);
    const int     lane    = (int) q4_lane(it);
    const bool    split_k = (a.ks > 1);
    int32_t * const acc_slab =
        split_k ? (a.acc_i32 + (int64_t) slab_id * (int64_t) a.tc_cap * 128) : nullptr;

    if (d.code < 0) {
        q4k_fitq_amd_plain8_slab<TC>(base, d.off_streams, raw_r0, K, kt0, kt1, xq_base, k4_str, tc_n, wid, lane,
                                     split_k, acc_slab, s_dot);
    } else if constexpr (TC == 1) {
        // Wave-uniform kt layout (kg = tid >> 7, r = tid & 127): all 32 lanes in a wave share the same kt,
        // enabling scalar s_load_dwordx4 broadcast of xq!
        const int32_t         nw      = q4k_fitq_tile_words(d.code);
        const int32_t         tb      = nw * 4;
        const int             kg      = tid >> 7;
        const int             r       = tid & 127;
        const int             strip   = r >> 4;
        const int             rr      = r & 15;
        const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        const int32_t         part    = q4k_fitq_amd_packed_t1_dispatch(d.code, streams, tb, kg, rr, kt0, kt1, xq_base);
        s_dot[tid]                    = part;
        q4_sync(it);
        if (tid < 128) {
            const int32_t sum = s_dot[tid] + s_dot[tid + 128];
            if (split_k) {
                __hip_atomic_fetch_add(acc_slab + tid, sum, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                s_dot[tid] = sum;
            }
        }
    } else {
        // Packed trellis TC == 16: wave w (0..7) owns 16-row strip w
        const int32_t         nw      = q4k_fitq_tile_words(d.code);
        const int32_t         tb      = nw * 4;
        const int             strip   = tid >> 5;
        const int             l32     = tid & 31;
        const int             hi      = l32 >> 4;
        const int             rr      = l32 & 15;
        const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
#    if defined(Q4_FITQ_AMD_DEC_WMMA) && Q4_FITQ_AMD_DEC_WMMA == 11
        // Direct register-operand RDNA3/3.5 INT8 WMMA: 0 weight LDS, 0 activation LDS in K-loop!
        const q4_fitq_dec_i8 acc =
            q4k_fitq_amd_packed_wmma11_dispatch(d.code, streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n);
        if (rr < tc_n) {
            const int32_t c = rr;
            Q4_UNROLL for (int i = 0; i < 8; ++i) {
                const int32_t r = strip * 16 + 2 * i + hi;
                if (split_k) {
                    __hip_atomic_fetch_add(acc_slab + c * 128 + r, acc[i], __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    s_dot[c * 128 + r] = acc[i];
                }
            }
        }
#    else
        int32_t acc[16];
        Q4_UNROLL for (int ti = 0; ti < 16; ++ti) {
            acc[ti] = 0;
        }
        switch (d.code) {
            case 4: q4k_fitq_amd_packed_dp4a_tc_loop<4, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            case 5: q4k_fitq_amd_packed_dp4a_tc_loop<5, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            case 6: q4k_fitq_amd_packed_dp4a_tc_loop<6, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            case 2: q4k_fitq_amd_packed_dp4a_tc_loop<2, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            case 3: q4k_fitq_amd_packed_dp4a_tc_loop<3, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            case 1: q4k_fitq_amd_packed_dp4a_tc_loop<1, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
            default: q4k_fitq_amd_packed_dp4a_tc_loop<0, 16>(streams, tb, hi, rr, kt0, kt1, xq_base, k4_str, tc_n, acc); break;
        }
        for (int ti = 0; ti < tc_n; ++ti) {
            const int32_t sum = acc[ti] + __shfl_xor(acc[ti], 16, Q4_WARP);
            if (hi == 0) {
                if (split_k) {
                    __hip_atomic_fetch_add(acc_slab + ti * 128 + strip * 16 + rr, sum, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    s_dot[ti * 128 + strip * 16 + rr] = sum;
                }
            }
        }
#    endif
    }

    if (split_k) {
        // Ensure all global atomic adds from every thread in this work-group land in L2 before incrementing done_cnt.
        __threadfence();
    }
    q4_sync(it);

    bool run_epi = true;
    if (split_k) {
        if (tid == 0) {
            const uint32_t prev =
                __hip_atomic_fetch_add(a.done_cnt + slab_id, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_flag[0] = (prev + 1u == (uint32_t) a.ks) ? 1u : 0u;
        }
        q4_sync(it);
        run_epi = (s_flag[0] != 0u);
    }
    if (!run_epi) {
        return;
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const bool  is_plain  = (d.code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;
    constexpr int nw      = NT / Q4_WARP;
    constexpr int rpl     = 128 / Q4_WARP;

    for (int ti = wid; ti < tc_n; ti += nw) {
        int32_t dv[rpl];
        if (split_k) {
            int32_t * const src = acc_slab + ti * 128 + lane * rpl;
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                dv[i] = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(src + i, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        } else {
            const int32_t * const src = s_dot + ti * 128 + lane * rpl;
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                dv[i] = src[i];
            }
        }
        const int32_t xrid = x_rid0 + ti;
        q4k_fitq_amd_epi_128_wave(lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit, a.x_scale[xrid],
                                  (float) a.x_sum[xrid], out_col0 + ti, use_epi, a.mm, a.y_moe, a.ldy_moe);
    }

    if (split_k) {
        q4_sync(it);
        if (tid == 0) {
            __hip_atomic_store(a.done_cnt + slab_id, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

#endif  // Q4_GPU_HIP && !Q4_GPU_EMU
