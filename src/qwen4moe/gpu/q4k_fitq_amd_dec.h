// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_amd_dec.h - AMD HIP fast integer-exact decode and verify-window kernels for FITQ 1.0:
//   - Coalesced uint4-along-K plain8 decode for rot_out == 1 (8 lanes/row, 128 B cache lines)
//   - High-occupancy NT=512 4-K-group fused slab128 decode/verify (zero atomics, zero finalize launch)
//     when total slabs >= device compute units
//   - NT=256 coalesced 32/64-lane-per-row plain8 + scoped-atomic integer split-K slab128 decode/verify
//     when total slabs < device compute units
//   - Shared deterministic in-wave 128-pt output FWHT epilogue (wave32 and wave64)
// Bit-identical integer dot products across TC=1/2/4/8, NT=256/512, and any split-K factor (off == mtp == on,
// MAYA_Q4_GPU_N_SM_OVERRIDE=36 == 170). Zero host-side arch-name checks, zero FP64, zero fixed GPU grids.

#pragma once

#include "q4_gpu.h"
#include "q4a_head.h"  // q4a_top, Q4A_ROW_K, Q4A_ROW_NB: the bit-plane head's top-k lists (Path C)
#include "q4k_fitq_amd_rot.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_moe_grp.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_amd_dec {
    q4a_mm          mm{};
    q4_wdesc        w{};
    const int32_t * xq        = nullptr;  // packed int8 rotated activations [rows][K / 4] (when ROT_K == 0)
    const float *   x_scale   = nullptr;  // per-row activation scale [rows] (when ROT_K == 0)
    const int32_t * x_sum     = nullptr;  // per-row exact sum of int8 xq [rows] (when ROT_K == 0)
    const float *   x_in      = nullptr;  // unrotated FP32 input activations (when ROT_K > 0)
    int32_t         ldx_in    = 0;        // stride of x_in (when ROT_K > 0)
    int32_t         k0_in     = 0;        // mode 1: 0 for moe_up (indexed by token), a.k0 for moe_down (indexed by slot)
    int32_t *       acc_i32   = nullptr;  // self-zeroing atomic split-K buffer [n_slabs * tc_cap * 128]
    uint32_t *      done_cnt  = nullptr;  // self-zeroing atomic slab arrival counter [n_slabs]
    const int32_t *          sel        = nullptr;  // MoE expert ids [T][lsel] (mode == 1)
    const q4k_fitq_moe_grp * groups     = nullptr;  // mode 1 device-grouped verify window (optional)
    const int32_t *          groups_cnt = nullptr;  // [1] active group count
    float *                  y_moe      = nullptr;  // MoE output buffer (mode == 1)
    int32_t         ldy_moe   = 0;
    int32_t         t_off     = 0;
    int32_t         t_count   = 0;
    int32_t         k_il      = 1;
    int32_t         lsel      = 0;
    int32_t         ks        = 1;
    int32_t         tc_cap    = 1;        // stride in rows per slab inside acc_i32
    int32_t         mode        = 0;        // 0 = 2-D dense, 1 = per-slot MoE
    int32_t         shared_x    = 0;        // mode 1: 1 when experts share rotated input per token
    const float *   comb_lane   = nullptr;  // optional fused moe_down_comb (mode == 1, ks == 1)
    const float *   comb_sh     = nullptr;
    const float *   comb_wts    = nullptr;
    float *         comb_dst    = nullptr;
    int32_t         comb_lwt    = 0;
    int32_t         comb_ldlane = 0;
    int32_t         comb_ldh    = 0;
    int32_t         comb_lddst  = 0;
    const float *   comb_inj    = nullptr;  // optional fused HC combine into res[T][4*E] (comb_dst=res, comb_lddst=4*E)
};

constexpr int q4k_fitq_amd_dec_nt    = 256;
constexpr int q4k_fitq_amd_dec512_nt = 512;

// LDS for NT=256 slab128: 2 K-groups * tc * 128 int32_t + 16 B arrival flag.
Q4_HD size_t q4k_fitq_amd_dec_lds(int32_t tc) {
    return q4k_fitq_align16((size_t) tc * 256u * sizeof(int32_t)) + 16u;
}

// LDS for NT=512 dec512: 4 K-groups * tc * 128 int32_t.
Q4_HD size_t q4k_fitq_amd_dec512_lds(int32_t tc) {
    return q4k_fitq_align16((size_t) tc * 512u * sizeof(int32_t));
}

// LDS for fused input-rotation + dec512 (reuses rotation scratch for s_dot after K-loop).
Q4_HD size_t q4k_fitq_amd_dec512_fused_lds(int32_t tc, int32_t K) {
    const size_t xq_b   = q4k_fitq_align16((size_t) tc * (size_t) (K >> 2) * sizeof(int32_t));
    const size_t rot_b  = q4k_fitq_amd_rot_lds(K);
    const size_t dot_b  = q4k_fitq_amd_dec512_lds(tc);
    const size_t work_b = rot_b > dot_b ? rot_b : dot_b;
    return xq_b + 64u + work_b;
}

// LDS for fused input-rotation + slab128 (stores only this split-K slice of xq in LDS).
Q4_HD size_t q4k_fitq_amd_slab128_fused_lds(int32_t tc, int32_t K, int32_t ks) {
    const int32_t eff_ks = ks > 0 ? ks : 1;
    const size_t  max_kt = (size_t) (((K >> 4) + eff_ks - 1) / eff_ks);
    const size_t  xq_b   = q4k_fitq_align16((size_t) tc * max_kt * 4u * sizeof(int32_t));
    const size_t  rot_b  = q4k_fitq_amd_rot_lds(K);
    const size_t  dot_b  = q4k_fitq_amd_dec_lds(tc);
    const size_t  work_b = rot_b > dot_b ? rot_b : dot_b;
    return xq_b + 64u + work_b;
}

// Caps-driven wave-aligned split-K planner for 128-row slabs on AMD HIP.
// Exact int32 atomic accumulation makes outputs bit-identical for every ks >= 1.
// Searches non-power-of-two ks in [2..8] to eliminate tail-wave underfill on arbitrary WGP/CU counts
// (e.g. 64 slabs on 48 WGPs -> ks=3 gives 192 WGs = 100% fill; 16 slabs on 48 WGPs -> ks=6 gives 96 WGs).
inline int32_t q4k_fitq_amd_plan_ks(int32_t N, int32_t n_slots, int32_t K, int32_t tc, const q4_gpu_caps * caps,
                                    int32_t max_slabs) {
    const int32_t n_slabs = (N / 128) * n_slots;
    const int32_t n_kt    = K / 16;
    if (n_slabs <= 0 || n_slabs > max_slabs || n_kt < 48) {
        return 1;
    }
    const int eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 1;
    const int sched  = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : eff_cu;
    // Once we have >= 1 slab per scheduling unit, fused wave32 dec512 fills the chip with zero split-K
    // atomics and zero separate input-rotation launch; only split K when n_slabs < sched.
    if (n_slabs >= sched) {
        return 1;
    }
    const size_t  lds       = q4k_fitq_amd_dec_lds(tc);
    const size_t  sm_lds    = (caps != nullptr && caps->smem_per_sm > 0) ? caps->smem_per_sm : 0u;
    const int32_t max_wg_cu = (caps != nullptr && caps->warp == 64) ? 4 : 2;
    int32_t       wg_cu     = (sm_lds >= lds && lds > 0u) ? (int32_t) (sm_lds / lds) : max_wg_cu;
    if (wg_cu > max_wg_cu) {
        wg_cu = max_wg_cu;
    }
    if (wg_cu < 1) {
        wg_cu = 1;
    }
    int32_t target_ctas = eff_cu * wg_cu;
    if (target_ctas > 4 * sched) {
        target_ctas = 4 * sched;
    }
    int32_t max_ks = n_kt / 24;
    if (max_ks > 8) {
        max_ks = 8;
    }
    if (n_slabs >= sched && max_ks > 4) {
        max_ks = 4;
    }
    if (max_ks < 2) {
        return 1;
    }

    auto wave_cap = [&](int32_t g) -> int64_t {
        const int64_t waves = ((int64_t) g + (int64_t) sched - 1) / (int64_t) sched;
        return waves * (int64_t) sched;
    };

    const int64_t base_cap = wave_cap(n_slabs);
    int32_t       best_ks  = 1;
    int64_t       best_g   = n_slabs;
    int64_t       best_cap = base_cap;
    bool          best_2x  = (n_slabs >= 2 * sched);

    for (int32_t ks = 2; ks <= max_ks; ++ks) {
        const int32_t g = n_slabs * ks;
        if (g > target_ctas && best_ks > 1) {
            break;
        }
        if (g > target_ctas && n_slabs >= sched) {
            continue;
        }
        const int64_t cap   = wave_cap(g);
        const bool    is_2x = (g >= 2 * sched);
        if (n_slabs >= sched) {
            // Only pay split-K atomics when n_slabs >= sched if wave-fill jumps by at least +15 percentage points.
            const bool big_jump =
                (int64_t) 100 * (int64_t) g * base_cap >= ((int64_t) 100 * (int64_t) n_slabs + (int64_t) 15 * base_cap) * cap;
            if (big_jump && (best_ks == 1 || (int64_t) g * best_cap > best_g * cap)) {
                best_ks  = ks;
                best_g   = g;
                best_cap = cap;
                best_2x  = is_2x;
            }
        } else {
            // When n_slabs < sched, strongly prefer filling >= 2*sched with highest wave-fill and smallest ks.
            const bool better =
                (best_ks == 1) ||
                (is_2x && !best_2x) ||
                (is_2x == best_2x && (int64_t) g * best_cap > best_g * cap);
            if (better) {
                best_ks  = ks;
                best_g   = g;
                best_cap = cap;
                best_2x  = is_2x;
            }
        }
    }
    return best_ks;
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

// Deterministic shared in-wave 128-pt output FWHT epilogue (valid for wave32 and wave64).
// For wave32: each lane owns 4 contiguous rows r = 4*lane + {0,1,2,3} of the 128-row slab.
// For wave64: each lane owns 2 contiguous rows r = 2*lane + {0,1} of the 128-row slab.
// Identical float arithmetic order for every kernel (dp4a, WMMA, split-K, prompt GEMM).
Q4_DEV void q4k_fitq_amd_epi_128_wave(const q4_item & it, int lane, const int32_t * dot_in, const uint16_t * s_row_ptr,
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
        const float o0 = q4_shfl_xor(it, v0, m);
        const float o1 = q4_shfl_xor(it, v1, m);
        const float o2 = q4_shfl_xor(it, v2, m);
        const float o3 = q4_shfl_xor(it, v3, m);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    float vals[4] = {v0 * inv_sqrt, v1 * inv_sqrt, v2 * inv_sqrt, v3 * inv_sqrt};
    if (out_signs != nullptr) {
        const int32_t  b0 = raw_r0 + 4 * lane;
        const uint32_t sw = out_signs[b0 >> 5];
        const int32_t  sh = b0 & 31;
        Q4_UNROLL for (int i = 0; i < 4; ++i) {
            if ((sw >> (sh + i)) & 1u) {
                vals[i] = -vals[i];
            }
        }
    }
    if (use_epi && mm.epi == q4_epi_bf16) {
        q4k_fitq_store_epi4_bf16(mm, log_r0 + 4 * lane, out_col, vals[0], vals[1], vals[2], vals[3]);
    } else if (use_epi && mm.epi == q4_epi_hc_combine) {
        const int32_t ct    = mm.cols != nullptr ? mm.cols[out_col] : out_col;
        const int32_t E     = mm.n_lo;
        const float * inj   = mm.col_scale + (int64_t) ct * 4;
        float *       res_t = mm.y + (int64_t) ct * mm.ldy + log_r0 + 4 * lane;
        Q4_UNROLL for (int s = 0; s < 4; ++s) {
            const float winj = 2.0f * q4x_sigmoid(inj[s]);
            float *     rs   = res_t + (int64_t) s * E;
            Q4_UNROLL for (int i = 0; i < 4; ++i) {
                rs[i] = vals[i] * winj + rs[i];
            }
        }
    } else {
        Q4_UNROLL for (int i = 0; i < 4; ++i) {
            const int r = 4 * lane + i;
            if (use_epi) {
                q4k_fitq_store_epi(mm, log_r0 + r, out_col, vals[i]);
            } else {
                y_moe[(int64_t) out_col * ldy_moe + log_r0 + r] = vals[i];
            }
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
        const float o0 = q4_shfl_xor(it, v0, m);
        const float o1 = q4_shfl_xor(it, v1, m);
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

#if defined(__HIP_DEVICE_COMPILE__)
using q4_amd_gptr_u32 = const uint32_t __attribute__((address_space(1))) *;
using q4_amd_gptr_u2  = const uint2 __attribute__((address_space(1))) *;
using q4_amd_gptr_u4  = const uint4 __attribute__((address_space(1))) *;
Q4_DEV q4_amd_gptr_u32 q4_amd_as_global_u32(const void * p) {
    return reinterpret_cast<q4_amd_gptr_u32>(reinterpret_cast<uintptr_t>(p));
}
Q4_DEV q4_amd_gptr_u2 q4_amd_as_global_u2(const void * p) {
    return reinterpret_cast<q4_amd_gptr_u2>(reinterpret_cast<uintptr_t>(p));
}
Q4_DEV q4_amd_gptr_u4 q4_amd_as_global_u4(const void * p) {
    return reinterpret_cast<q4_amd_gptr_u4>(reinterpret_cast<uintptr_t>(p));
}
#else
using q4_amd_gptr_u32 = const uint32_t *;
using q4_amd_gptr_u2  = const uint2 *;
using q4_amd_gptr_u4  = const uint4 *;
Q4_DEV q4_amd_gptr_u32 q4_amd_as_global_u32(const void * p) {
    return reinterpret_cast<const uint32_t *>(p);
}
Q4_DEV q4_amd_gptr_u2 q4_amd_as_global_u2(const void * p) {
    return reinterpret_cast<const uint2 *>(p);
}
Q4_DEV q4_amd_gptr_u4 q4_amd_as_global_u4(const void * p) {
    return reinterpret_cast<const uint4 *>(p);
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: Coalesced plain8 decode for rot_out == 1 (e.g. lm_head).
// 8 lanes per output row reading uint4 (16 bytes) contiguous along K -> 128 B contiguous cache line per step.
// NT = 256 -> 32 rows per work-group. Grid = (ceil(N / 32), ceil(t_count / TC), 1).
// Inlined packed fallback (no __attribute__((noinline)) so AMDGPU avoids ABI call-stack spills).

template <int TC>
Q4_DEV void q4k_fitq_amd_rot1_packed(const uint8_t * base, const q4_fitq_slice_desc & d, int32_t raw_r, int32_t K,
                                     int32_t kl, const int32_t * xq_base, int32_t tc_n, int32_t (&acc)[TC]) {
    const int32_t         k4_n    = K >> 2;
    const int32_t         n_kt    = K >> 4;
    const int32_t         tb      = q4k_fitq_tile_words(d.code) * 4;
    const int32_t         raw_rt  = raw_r >> 4;
    const int32_t         rr      = raw_r & 15;
    const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
    for (int32_t kt = kl; kt < n_kt; kt += 8) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        int32_t          qs[4];
#    if defined(__clang__)
#        pragma nounroll
#    endif
        for (int j = 0; j < 4; ++j) {
            qs[j] = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + j) ^ 0x80808080u);
        }
        const int32_t k4 = kt << 2;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    s  = acc[ti];
                s             = q4_dp4a(qs[0], xv.x, s);
                s             = q4_dp4a(qs[1], xv.y, s);
                s             = q4_dp4a(qs[2], xv.z, s);
                s             = q4_dp4a(qs[3], xv.w, s);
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
    const uint8_t * const    base    = a.mm.w.data;
    const q4_fitq_slice_desc d       = a.mm.w.fitq[0];
    const int32_t            tc_n    = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    const int32_t            log_blk = (d.row_block > 0) ? (log_r / d.row_block) : 0;
    const int32_t            raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t            raw_r =
        (d.row_block > 0) ? (raw_blk * d.row_block + (log_r - log_blk * d.row_block)) : log_r;
    const int32_t         k4_n    = K >> 2;
    const int32_t * const xq_base = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc[ti] = 0;
    }

    if (d.code < 0) {
        const uint8_t * const row_b = base + d.off_streams + (uint64_t) raw_r * (uint64_t) K;
        if constexpr (TC == 1) {
            int32_t s = 0;
            int32_t k4 = kl << 2;
            for (; k4 + 32 < k4_n; k4 += 64) {
                const uint4 w0 = *q4_amd_as_global_u4(row_b + (uint64_t) k4 * 4ull);
                const uint4 w1 = *q4_amd_as_global_u4(row_b + (uint64_t) (k4 + 32) * 4ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_base + k4);
                const int4  x1 = *reinterpret_cast<const int4 *>(xq_base + k4 + 32);
                s              = q4_dp4a((int32_t) (w0.x ^ 0x80808080u), x0.x, s);
                s              = q4_dp4a((int32_t) (w0.y ^ 0x80808080u), x0.y, s);
                s              = q4_dp4a((int32_t) (w0.z ^ 0x80808080u), x0.z, s);
                s              = q4_dp4a((int32_t) (w0.w ^ 0x80808080u), x0.w, s);
                s              = q4_dp4a((int32_t) (w1.x ^ 0x80808080u), x1.x, s);
                s              = q4_dp4a((int32_t) (w1.y ^ 0x80808080u), x1.y, s);
                s              = q4_dp4a((int32_t) (w1.z ^ 0x80808080u), x1.z, s);
                s              = q4_dp4a((int32_t) (w1.w ^ 0x80808080u), x1.w, s);
            }
            for (; k4 < k4_n; k4 += 32) {
                const uint4 w0 = *q4_amd_as_global_u4(row_b + (uint64_t) k4 * 4ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_base + k4);
                s              = q4_dp4a((int32_t) (w0.x ^ 0x80808080u), x0.x, s);
                s              = q4_dp4a((int32_t) (w0.y ^ 0x80808080u), x0.y, s);
                s              = q4_dp4a((int32_t) (w0.z ^ 0x80808080u), x0.z, s);
                s              = q4_dp4a((int32_t) (w0.w ^ 0x80808080u), x0.w, s);
            }
            acc[0] = s;
        } else {
            for (int32_t k4 = kl << 2; k4 < k4_n; k4 += 32) {
                const uint4   wv  = *q4_amd_as_global_u4(row_b + (uint64_t) k4 * 4ull);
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
        }
    } else {
        q4k_fitq_amd_rot1_packed<TC>(base, d, raw_r, K, kl, xq_base, tc_n, acc);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[raw_r]);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sum = acc[ti];
            sum += q4_shfl_xor(it, sum, 4);
            sum += q4_shfl_xor(it, sum, 2);
            sum += q4_shfl_xor(it, sum, 1);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const float   val = ((float) sum - centre_s8 * (float) a.x_sum[rid]) * (unit * a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Shared packed trellis dp4a inner loop parameterized by code, TC, and K-group stride (KG_STEP = 2 or 4).
// Wave-uniform kt layout: all lanes in a wave share the same kt, enabling scalar broadcast of xq!

#if Q4_WARP == 32
// Wave32 1-strip coalesced pair-tile packed trellis dp4a loop.
// Every wave32 owns a single 16-row strip (wave-uniform streams pointer!):
//   kh = lane >> 4 (0 or 1: adjacent tiles kt_a and kt_a + 1)
//   rr = lane & 15 (0..15: the 16 rows of the strip)
// Eliminates redundant global loads for c0 via in-wave ds_bpermute, coalesces t4/t6/t3p5/t3 loads
// into 256B/128B/64B transactions, and handles odd tile spans (e.g. ks=3, 6) via a 1-tile tail.
template <int CODE, int TC, int PAIR_STEP, bool XQ_LDS>
Q4_DEV void q4k_fitq_amd_packed_dp4a_w32(const q4_item & it, const uint8_t * streams, int32_t tb, int32_t kg2_in,
                                         int32_t kh, int32_t rr, int32_t kt0_in, int32_t kt1_in, int32_t stag_in,
                                         const int32_t * xq_base, int32_t xq_k4_off_in, int32_t k4_str_in,
                                         const int32_t (&x_rids)[TC], int32_t tc_n_in, int32_t (&acc)[TC]) {
    const int32_t kg2       = __builtin_amdgcn_readfirstlane(kg2_in);
    const int32_t kt0       = __builtin_amdgcn_readfirstlane(kt0_in);
    const int32_t kt1       = __builtin_amdgcn_readfirstlane(kt1_in);
    const int32_t stag      = __builtin_amdgcn_readfirstlane(stag_in);
    const int32_t xq_k4_off = XQ_LDS ? __builtin_amdgcn_readfirstlane(xq_k4_off_in) : 0;
    const int32_t k4_str    = __builtin_amdgcn_readfirstlane(k4_str_in);
    const int32_t tc_n      = __builtin_amdgcn_readfirstlane(tc_n_in);
    const int32_t span      = kt1 - kt0;
    if (span <= 0) {
        return;
    }
    const int32_t pair_span = span & ~1;
    const int32_t n_pairs   = pair_span >> 1;
    const int32_t kst       = (n_pairs >= 4) ? ((int32_t) (((uint32_t) stag * 3u) % (uint32_t) n_pairs) << 1) : 0;
    const int32_t start_off = kg2 << 1;

    auto wrap_kt_pair = [&](int32_t s_off) -> int32_t {
        int32_t o = s_off + kst;
        if (o >= pair_span) {
            o -= pair_span;
        }
        return kt0 + o;
    };

    if constexpr (CODE == 2 || CODE == 3 || CODE == 4 || CODE == 5 || CODE == 6) {
        const int lane = (kh << 4) | rr;
        auto load_pair = [&](const uint8_t * p_a, uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3) {
            if constexpr (CODE == 4) {
                const uint2 v = *q4_amd_as_global_u2(p_a + (uint64_t) lane * 8ull);
                r0            = v.x;
                r1            = v.y;
                r2            = 0u;
                r3            = 0u;
            } else if constexpr (CODE == 6) {
                q4_amd_gptr_u32 w  = q4_amd_as_global_u32(p_a) + kh * 48;
                r0                 = w[rr];
                const uint2     fv = *q4_amd_as_global_u2(w + 16 + (rr << 1));
                r1                 = fv.x;
                r2                 = fv.y;
                r3                 = 0u;
            } else if constexpr (CODE == 5) {
                q4_amd_gptr_u32 w  = q4_amd_as_global_u32(p_a) + kh * 40;
                r0                 = w[rr];
                q4_amd_gptr_u32 wf = w + 16 + 3 * (rr >> 1);
                r1                 = wf[0];
                r2                 = wf[1];
                r3                 = (rr & 1) ? wf[2] : 0u;
            } else if constexpr (CODE == 3) {
                q4_amd_gptr_u32 w = q4_amd_as_global_u32(p_a) + kh * 28;
                r0                = (rr < 12) ? w[rr] : 0u;
                r1                = w[12 + rr];
                r2                = 0u;
                r3                = 0u;
            } else {
                q4_amd_gptr_u32 w = q4_amd_as_global_u32(p_a) + kh * 24;
                r0                = w[rr];
                r1                = (rr < 8) ? w[16 + rr] : 0u;
                r2                = 0u;
                r3                = 0u;
            }
        };

        auto decode_pair = [&](uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, uint32_t & q0, uint32_t & q1,
                               uint32_t & q2, uint32_t & q3) {
            if constexpr (CODE == 2) {
                const int32_t  s0  = rr == 0 ? 748 : (48 * rr - 20);
                const int32_t  wi  = s0 >> 5;
                const int32_t  w1i = wi + 1 < 24 ? wi + 1 : 0;
                const int32_t  w2i = wi + 2 < 24 ? wi + 2 : wi - 22;
                auto           p24 = [&](int32_t idx) -> uint32_t {
                    const uint32_t a = q4_shfl(it, r0, (kh << 4) | (idx & 15));
                    const uint32_t b = q4_shfl(it, r1, (kh << 4) | (idx & 7));
                    return idx < 16 ? a : b;
                };
                const uint32_t c0 = p24(wi);
                const uint32_t c1 = p24(w1i);
                const uint32_t f0 = p24(w2i);
                const int32_t  bo = s0 & 31;
                const uint32_t p0 = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
                const uint32_t p1 = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
                const uint32_t p2 = f0 << bo;
                const uint32_t x0 = p0;
                const uint32_t x1 = (p0 << 12) | (p1 >> 20);
                const uint32_t x2 = (p0 << 24) | (p1 >> 8);
                const uint32_t x3 = (p1 << 4) | (p2 >> 28);
                const uint32_t m0 = x0 * 0x229C08B7u;
                const uint32_t m1 = x1 * 0x1721C301u;
                const uint32_t m2 = x2 * 0x1CBE79B1u;
                const uint32_t m3 = x3 * 0xEF93FDEDu;
                q0                = (m0 & 0x87878787u) * 0x11u + m0;
                q1                = (m1 & 0x87878787u) * 0x11u + m1;
                q2                = (m2 & 0x87878787u) * 0x11u + m2;
                q3                = (m3 & 0x87878787u) * 0x11u + m3;
            } else if constexpr (CODE == 3) {
                const int32_t  s0  = rr == 0 ? 366 : (24 * rr - 18);
                const int32_t  wi  = s0 >> 5;
                const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
                const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
                const uint32_t c0  = q4_shfl(it, r0, (kh << 4) | wi);
                const uint32_t c1  = q4_shfl(it, r0, (kh << 4) | w1i);
                const uint32_t f0  = q4_shfl(it, r0, (kh << 4) | w2i);
                const uint32_t f1  = r1;
                const int32_t  bo  = s0 & 31;
                const uint32_t p0  = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
                const uint32_t p1  = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
                const uint32_t x0  = p0 >> 8;
                const uint32_t x1  = ((p0 << 6) | (p1 >> 26)) >> 8;
                const uint32_t x2  = ((p0 << 12) | (p1 >> 20)) >> 8;
                const uint32_t x3  = ((p0 << 18) | (p1 >> 14)) >> 8;
                const uint32_t a0  = x0 * 0xA4B0A0D3u;
                const uint32_t a1  = x1 * 0x56A38BFBu;
                const uint32_t a2  = x2 * 0x67BC822Du;
                const uint32_t a3  = x3 * 0xED744423u;
                q0                 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (f1 & 0x03030303u);
                q1                 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 2) & 0x03030303u);
                q2                 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 4) & 0x03030303u);
                q3                 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 6) & 0x03030303u);
            } else {
                uint32_t c1, f0, f1, f2;
                if constexpr (CODE == 4) {
                    const int      src_c1 = (kh << 4) | (rr >> 1);
                    const int      src_f0 = (kh << 4) | 8 | (rr >> 1);
                    const uint32_t cx     = q4_shfl(it, r0, src_c1);
                    const uint32_t cy     = q4_shfl(it, r1, src_c1);
                    c1                    = (rr & 1) ? cy : cx;
                    const uint32_t fx     = q4_shfl(it, r0, src_f0);
                    const uint32_t fy     = q4_shfl(it, r1, src_f0);
                    f0                    = (rr & 1) ? fy : fx;
                    f1                    = 0u;
                    f2                    = 0u;
                } else {
                    c1 = r0;
                    f0 = r1;
                    f1 = r2;
                    f2 = r3;
                }
                const uint32_t c0  = q4_shfl(it, c1, (kh << 4) | ((rr - 1) & 15));
                const uint32_t x0  = (c0 << 8) | (c1 >> 24);
                const uint32_t x1  = (c0 << 16) | (c1 >> 16);
                const uint32_t x2  = (c0 << 24) | (c1 >> 8);
                const uint32_t x3  = c1;
                const uint32_t a0  = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
                const uint32_t a1  = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
                const uint32_t a2  = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
                const uint32_t a3  = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;
                const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
                const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
                const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
                const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
                if constexpr (CODE == 4) {
                    q0 = cv0 + 4u * (f0 & 0x03030303u);
                    q1 = cv1 + 4u * ((f0 >> 2) & 0x03030303u);
                    q2 = cv2 + 4u * ((f0 >> 4) & 0x03030303u);
                    q3 = cv3 + 4u * ((f0 >> 6) & 0x03030303u);
                } else if constexpr (CODE == 5) {
                    uint32_t g0, g1, g2, g3;
                    if ((rr & 1) == 0) {
                        g0 = f0 & 0x07070707u;
                        g1 = (f0 >> 3) & 0x07070707u;
                        g2 = f1 & 0x07070707u;
                        g3 = (f1 >> 3) & 0x07070707u;
                    } else {
                        g0 = f2 & 0x07070707u;
                        g1 = (f2 >> 3) & 0x07070707u;
                        g2 = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
                        g3 = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
                    }
                    q0 = 4u * cv0 + 7u * g0;
                    q1 = 4u * cv1 + 7u * g1;
                    q2 = 4u * cv2 + 7u * g2;
                    q3 = 4u * cv3 + 7u * g3;
                } else {
                    q0 = 4u * cv0 + 3u * (f0 & 0x0F0F0F0Fu);
                    q1 = 4u * cv1 + 3u * ((f0 >> 4) & 0x0F0F0F0Fu);
                    q2 = 4u * cv2 + 3u * (f1 & 0x0F0F0F0Fu);
                    q3 = 4u * cv3 + 3u * ((f1 >> 4) & 0x0F0F0F0Fu);
                }
            }
        };

        if (start_off < pair_span) {
            int32_t  kt_a = wrap_kt_pair(start_off);
            uint32_t r0, r1, r2, r3;
            load_pair(streams + (uint64_t) kt_a * (uint64_t) tb, r0, r1, r2, r3);
            for (int32_t s_off = start_off; s_off < pair_span; s_off += PAIR_STEP) {
                const int32_t sn  = s_off + PAIR_STEP;
                int32_t       kn  = 0;
                uint32_t      nr0 = 0u, nr1 = 0u, nr2 = 0u, nr3 = 0u;
                if (sn < pair_span) {
                    kn = wrap_kt_pair(sn);
                    load_pair(streams + (uint64_t) kn * (uint64_t) tb, nr0, nr1, nr2, nr3);
                }
                const int32_t k4_a = (kt_a << 2) - xq_k4_off;
                if constexpr (TC == 1) {
                    int4 xv;
                    if constexpr (XQ_LDS) {
                        xv = *reinterpret_cast<const int4 *>(xq_base + k4_a + (kh << 2));
                    } else {
                        const int4 xva = *reinterpret_cast<const int4 *>(xq_base + k4_a);
                        const int4 xvb = *reinterpret_cast<const int4 *>(xq_base + k4_a + 4);
                        xv             = kh ? xvb : xva;
                    }
                    uint32_t q0, q1, q2, q3;
                    decode_pair(r0, r1, r2, r3, q0, q1, q2, q3);
                    int32_t s = acc[0];
                    s         = q4_dp4a((int32_t) (q0 ^ 0x80808080u), xv.x, s);
                    s         = q4_dp4a((int32_t) (q1 ^ 0x80808080u), xv.y, s);
                    s         = q4_dp4a((int32_t) (q2 ^ 0x80808080u), xv.z, s);
                    s         = q4_dp4a((int32_t) (q3 ^ 0x80808080u), xv.w, s);
                    acc[0]    = s;
                } else {
                    uint32_t q0, q1, q2, q3;
                    decode_pair(r0, r1, r2, r3, q0, q1, q2, q3);
                    const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
                    const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
                    const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
                    const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
                    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                        if (ti < tc_n) {
                            int4 xv;
                            if constexpr (XQ_LDS) {
                                xv = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_str + k4_a + (kh << 2));
                            } else {
                                const int32_t * xp  = xq_base + (int64_t) x_rids[ti] * k4_str + k4_a;
                                const int4      xva = *reinterpret_cast<const int4 *>(xp);
                                const int4      xvb = *reinterpret_cast<const int4 *>(xp + 4);
                                xv                  = kh ? xvb : xva;
                            }
                            int32_t s = acc[ti];
                            s         = q4_dp4a(qs0, xv.x, s);
                            s         = q4_dp4a(qs1, xv.y, s);
                            s         = q4_dp4a(qs2, xv.z, s);
                            s         = q4_dp4a(qs3, xv.w, s);
                            acc[ti]   = s;
                        }
                    }
                }
                kt_a = kn;
                r0   = nr0;
                r1   = nr1;
                r2   = nr2;
                r3   = nr3;
            }
        }
    } else {
        for (int32_t s_off = start_off; s_off < pair_span; s_off += PAIR_STEP) {
            const int32_t    kt = wrap_kt_pair(s_off) + kh;
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
            uint32_t         q0, q1, q2, q3;
            q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
            const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
            const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
            const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
            const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
            const int32_t k4  = (kt << 2) - xq_k4_off;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int64_t roff = (TC == 1) ? 0ll : (int64_t) (XQ_LDS ? ti : x_rids[ti]) * (int64_t) k4_str;
                    const int4    xv   = *reinterpret_cast<const int4 *>(xq_base + roff + k4);
                    int32_t       s    = acc[ti];
                    s                  = q4_dp4a(qs0, xv.x, s);
                    s                  = q4_dp4a(qs1, xv.y, s);
                    s                  = q4_dp4a(qs2, xv.z, s);
                    s                  = q4_dp4a(qs3, xv.w, s);
                    acc[ti]            = s;
                }
            }
        }
    }

    // Optional odd-tile tail (e.g. ks=3, 6 splitting n_kt=128 into 42/43/43 tiles).
    if ((span & 1) != 0 && kg2 == 0 && kh == 0) {
        const int32_t    kt_last = kt1 - 1;
        const uint32_t * tw      = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt_last * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
        const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
        const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
        const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
        const int32_t k4  = (kt_last << 2) - xq_k4_off;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int64_t roff = (TC == 1) ? 0ll : (int64_t) (XQ_LDS ? ti : x_rids[ti]) * (int64_t) k4_str;
                const int4    xv   = *reinterpret_cast<const int4 *>(xq_base + roff + k4);
                int32_t       s    = acc[ti];
                s                  = q4_dp4a(qs0, xv.x, s);
                s                  = q4_dp4a(qs1, xv.y, s);
                s                  = q4_dp4a(qs2, xv.z, s);
                s                  = q4_dp4a(qs3, xv.w, s);
                acc[ti]            = s;
            }
        }
    }
}

template <int TC, int PAIR_STEP, bool XQ_LDS>
Q4_DEV void q4k_fitq_amd_packed_dp4a_w32_dispatch(const q4_item & it, int8_t code, const uint8_t * streams, int32_t tb,
                                                  int32_t kg2, int32_t kh, int32_t rr, int32_t kt0, int32_t kt1,
                                                  int32_t stag, const int32_t * xq_base, int32_t xq_k4_off,
                                                  int32_t k4_str, const int32_t (&x_rids)[TC], int32_t tc_n,
                                                  int32_t (&acc)[TC]) {
    switch (code) {
        case 4: q4k_fitq_amd_packed_dp4a_w32<4, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 5: q4k_fitq_amd_packed_dp4a_w32<5, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 6: q4k_fitq_amd_packed_dp4a_w32<6, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 2: q4k_fitq_amd_packed_dp4a_w32<2, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 3: q4k_fitq_amd_packed_dp4a_w32<3, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 1: q4k_fitq_amd_packed_dp4a_w32<1, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        default: q4k_fitq_amd_packed_dp4a_w32<0, TC, PAIR_STEP, XQ_LDS>(it, streams, tb, kg2, kh, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
    }
}
#endif

// Single-loop wave-staggered packed trellis dp4a inner loop (keeps VGPRs compact, zero code duplication).
// Wave-uniform scalars promote xq loads to s_load_b128 (when global) or broadcast ds_load_b128 (when LDS),
// while address_space(1) keeps weight prefetches strictly on global_load (vmcnt only).
template <int CODE, int TC, int KG_STEP, bool XQ_LDS>
Q4_DEV void q4k_fitq_amd_packed_dp4a_loop(const uint8_t * streams, int32_t tb, int32_t kg_in, int32_t rr, int32_t kt0_in,
                                          int32_t kt1_in, int32_t stag_in, const int32_t * xq_base, int32_t xq_k4_off_in,
                                          int32_t k4_str_in, const int32_t (&x_rids)[TC], int32_t tc_n_in,
                                          int32_t (&acc)[TC]) {
    const int32_t kg        = __builtin_amdgcn_readfirstlane(kg_in);
    const int32_t kt0       = __builtin_amdgcn_readfirstlane(kt0_in);
    const int32_t kt1       = __builtin_amdgcn_readfirstlane(kt1_in);
    const int32_t stag      = __builtin_amdgcn_readfirstlane(stag_in);
    const int32_t xq_k4_off = XQ_LDS ? __builtin_amdgcn_readfirstlane(xq_k4_off_in) : 0;
    const int32_t k4_str    = __builtin_amdgcn_readfirstlane(k4_str_in);
    const int32_t tc_n      = __builtin_amdgcn_readfirstlane(tc_n_in);
    const int32_t span      = kt1 - kt0;
    if (kg >= span) {
        return;
    }
    const int32_t n_stp = span / KG_STEP;
    const int32_t kst   = (n_stp >= 4) ? ((int32_t) (((uint32_t) stag * 3u) % (uint32_t) n_stp) * KG_STEP) : 0;

    auto wrap_kt = [&](int32_t s_off) -> int32_t {
        int32_t o = s_off + kst;
        if (o >= span) {
            o -= span;
        }
        return kt0 + o;
    };

    if constexpr (TC <= 8 && (CODE == 2 || CODE == 3 || CODE == 4 || CODE == 5 || CODE == 6)) {
        auto load_raw = [&](q4_amd_gptr_u32 w, uint32_t & c0, uint32_t & c1, uint32_t & f0, uint32_t & f1,
                            uint32_t & f2) {
            if constexpr (CODE == 2) {
                const int32_t s0  = rr == 0 ? 748 : (48 * rr - 20);
                const int32_t wi  = s0 >> 5;
                const int32_t w1i = wi + 1 < 24 ? wi + 1 : 0;
                const int32_t w2i = wi + 2 < 24 ? wi + 2 : wi - 22;
                c0                = w[wi];
                c1                = w[w1i];
                f0                = w[w2i];
                f1                = 0u;
                f2                = 0u;
            } else if constexpr (CODE == 3) {
                const int32_t s0  = rr == 0 ? 366 : (24 * rr - 18);
                const int32_t wi  = s0 >> 5;
                const int32_t w1i = wi + 1 < 12 ? wi + 1 : 0;
                const int32_t w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
                c0                = w[wi];
                c1                = w[w1i];
                f0                = w[w2i];
                f1                = w[12 + rr];
                f2                = 0u;
            } else {
                c0 = w[(rr - 1) & 15];
                c1 = w[rr];
                if constexpr (CODE == 4) {
                    f0 = w[16 + rr];
                    f1 = 0u;
                    f2 = 0u;
                } else if constexpr (CODE == 5) {
                    q4_amd_gptr_u32 wf = w + 16 + 3 * (rr >> 1);
                    f0                 = wf[0];
                    f1                 = wf[1];
                    f2                 = (rr & 1) ? wf[2] : 0u;
                } else {
                    f0 = w[16 + (rr << 1)];
                    f1 = w[16 + (rr << 1) + 1];
                    f2 = 0u;
                }
            }
        };
        auto decode_raw = [&](uint32_t c0, uint32_t c1, uint32_t f0, uint32_t f1, uint32_t f2, uint32_t & q0,
                              uint32_t & q1, uint32_t & q2, uint32_t & q3) {
            if constexpr (CODE == 2) {
                const int32_t  s0 = rr == 0 ? 748 : (48 * rr - 20);
                const int32_t  bo = s0 & 31;
                const uint32_t p0 = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
                const uint32_t p1 = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
                const uint32_t p2 = f0 << bo;
                const uint32_t x0 = p0;
                const uint32_t x1 = (p0 << 12) | (p1 >> 20);
                const uint32_t x2 = (p0 << 24) | (p1 >> 8);
                const uint32_t x3 = (p1 << 4) | (p2 >> 28);
                const uint32_t m0 = x0 * 0x229C08B7u;
                const uint32_t m1 = x1 * 0x1721C301u;
                const uint32_t m2 = x2 * 0x1CBE79B1u;
                const uint32_t m3 = x3 * 0xEF93FDEDu;
                q0                = (m0 & 0x87878787u) * 0x11u + m0;
                q1                = (m1 & 0x87878787u) * 0x11u + m1;
                q2                = (m2 & 0x87878787u) * 0x11u + m2;
                q3                = (m3 & 0x87878787u) * 0x11u + m3;
            } else if constexpr (CODE == 3) {
                const int32_t  s0 = rr == 0 ? 366 : (24 * rr - 18);
                const int32_t  bo = s0 & 31;
                const uint32_t p0 = bo ? ((c0 << bo) | (c1 >> (32 - bo))) : c0;
                const uint32_t p1 = bo ? ((c1 << bo) | (f0 >> (32 - bo))) : c1;
                const uint32_t x0 = p0 >> 8;
                const uint32_t x1 = ((p0 << 6) | (p1 >> 26)) >> 8;
                const uint32_t x2 = ((p0 << 12) | (p1 >> 20)) >> 8;
                const uint32_t x3 = ((p0 << 18) | (p1 >> 14)) >> 8;
                const uint32_t a0 = x0 * 0xA4B0A0D3u;
                const uint32_t a1 = x1 * 0x56A38BFBu;
                const uint32_t a2 = x2 * 0x67BC822Du;
                const uint32_t a3 = x3 * 0xED744423u;
                q0                = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (f1 & 0x03030303u);
                q1                = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 2) & 0x03030303u);
                q2                = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 4) & 0x03030303u);
                q3                = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((f1 >> 6) & 0x03030303u);
            } else {
                const uint32_t x0  = (c0 << 8) | (c1 >> 24);
                const uint32_t x1  = (c0 << 16) | (c1 >> 16);
                const uint32_t x2  = (c0 << 24) | (c1 >> 8);
                const uint32_t x3  = c1;
                const uint32_t a0  = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
                const uint32_t a1  = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
                const uint32_t a2  = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
                const uint32_t a3  = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;
                const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
                const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
                const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
                const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
                if constexpr (CODE == 4) {
                    q0 = cv0 + 4u * (f0 & 0x03030303u);
                    q1 = cv1 + 4u * ((f0 >> 2) & 0x03030303u);
                    q2 = cv2 + 4u * ((f0 >> 4) & 0x03030303u);
                    q3 = cv3 + 4u * ((f0 >> 6) & 0x03030303u);
                } else if constexpr (CODE == 5) {
                    uint32_t g0, g1, g2, g3;
                    if ((rr & 1) == 0) {
                        g0 = f0 & 0x07070707u;
                        g1 = (f0 >> 3) & 0x07070707u;
                        g2 = f1 & 0x07070707u;
                        g3 = (f1 >> 3) & 0x07070707u;
                    } else {
                        g0 = f2 & 0x07070707u;
                        g1 = (f2 >> 3) & 0x07070707u;
                        g2 = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
                        g3 = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
                    }
                    q0 = 4u * cv0 + 7u * g0;
                    q1 = 4u * cv1 + 7u * g1;
                    q2 = 4u * cv2 + 7u * g2;
                    q3 = 4u * cv3 + 7u * g3;
                } else {
                    q0 = 4u * cv0 + 3u * (f0 & 0x0F0F0F0Fu);
                    q1 = 4u * cv1 + 3u * ((f0 >> 4) & 0x0F0F0F0Fu);
                    q2 = 4u * cv2 + 3u * (f1 & 0x0F0F0F0Fu);
                    q3 = 4u * cv3 + 3u * ((f1 >> 4) & 0x0F0F0F0Fu);
                }
            }
        };

        int32_t  kt = wrap_kt(kg);
        uint32_t c0, c1, f0, f1, f2;
        load_raw(q4_amd_as_global_u32(streams + (uint64_t) kt * (uint64_t) tb), c0, c1, f0, f1, f2);
        for (int32_t s_off = kg; s_off < span; s_off += KG_STEP) {
            const int32_t sn  = s_off + KG_STEP;
            int32_t       kn  = 0;
            uint32_t      nc0 = 0u, nc1 = 0u, nf0 = 0u, nf1 = 0u, nf2 = 0u;
            if (sn < span) {
                kn = wrap_kt(sn);
                load_raw(q4_amd_as_global_u32(streams + (uint64_t) kn * (uint64_t) tb), nc0, nc1, nf0, nf1, nf2);
            }
            const int32_t k4 = (kt << 2) - xq_k4_off;
            if constexpr (TC <= 4) {
                int4 xv_buf[TC];
                if constexpr (TC == 1) {
                    xv_buf[0] = *reinterpret_cast<const int4 *>(xq_base + k4);
                } else {
                    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                        if (ti < tc_n) {
                            const int32_t xrid = XQ_LDS ? ti : __builtin_amdgcn_readfirstlane(x_rids[ti]);
                            xv_buf[ti] = *reinterpret_cast<const int4 *>(xq_base + (int64_t) xrid * k4_str + k4);
                        }
                    }
                }
                uint32_t q0, q1, q2, q3;
                decode_raw(c0, c1, f0, f1, f2, q0, q1, q2, q3);
                const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
                const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
                const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
                const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int4 xv = xv_buf[ti];
                        int32_t    s  = acc[ti];
                        s             = q4_dp4a(qs0, xv.x, s);
                        s             = q4_dp4a(qs1, xv.y, s);
                        s             = q4_dp4a(qs2, xv.z, s);
                        s             = q4_dp4a(qs3, xv.w, s);
                        acc[ti]       = s;
                    }
                }
            } else {
                uint32_t q0, q1, q2, q3;
                decode_raw(c0, c1, f0, f1, f2, q0, q1, q2, q3);
                const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
                const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
                const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
                const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int32_t xrid = XQ_LDS ? ti : __builtin_amdgcn_readfirstlane(x_rids[ti]);
                        const int4    xv   = *reinterpret_cast<const int4 *>(xq_base + (int64_t) xrid * k4_str + k4);
                        int32_t       s    = acc[ti];
                        s                  = q4_dp4a(qs0, xv.x, s);
                        s                  = q4_dp4a(qs1, xv.y, s);
                        s                  = q4_dp4a(qs2, xv.z, s);
                        s                  = q4_dp4a(qs3, xv.w, s);
                        acc[ti]            = s;
                    }
                }
            }
            kt = kn;
            c0 = nc0; c1 = nc1; f0 = nf0; f1 = nf1; f2 = nf2;
        }
        return;
    }
    for (int32_t s_off = kg; s_off < span; s_off += KG_STEP) {
        const int32_t    kt = wrap_kt(s_off);
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int32_t qs0 = (int32_t) (q0 ^ 0x80808080u);
        const int32_t qs1 = (int32_t) (q1 ^ 0x80808080u);
        const int32_t qs2 = (int32_t) (q2 ^ 0x80808080u);
        const int32_t qs3 = (int32_t) (q3 ^ 0x80808080u);
        const int32_t k4  = (kt << 2) - xq_k4_off;
        if constexpr (TC == 1) {
            const int4 xv = *reinterpret_cast<const int4 *>(xq_base + k4);
            int32_t    s  = acc[0];
            s             = q4_dp4a(qs0, xv.x, s);
            s             = q4_dp4a(qs1, xv.y, s);
            s             = q4_dp4a(qs2, xv.z, s);
            s             = q4_dp4a(qs3, xv.w, s);
            acc[0]        = s;
        } else {
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int32_t xrid = XQ_LDS ? ti : __builtin_amdgcn_readfirstlane(x_rids[ti]);
                    const int4    xv   = *reinterpret_cast<const int4 *>(xq_base + (int64_t) xrid * k4_str + k4);
                    int32_t       s    = acc[ti];
                    s                  = q4_dp4a(qs0, xv.x, s);
                    s                  = q4_dp4a(qs1, xv.y, s);
                    s                  = q4_dp4a(qs2, xv.z, s);
                    s                  = q4_dp4a(qs3, xv.w, s);
                    acc[ti]            = s;
                }
            }
        }
    }
}

template <int TC, int KG_STEP, bool XQ_LDS>
Q4_DEV void q4k_fitq_amd_packed_dp4a_dispatch(int8_t code, const uint8_t * streams, int32_t tb, int32_t kg, int32_t rr,
                                              int32_t kt0, int32_t kt1, int32_t stag, const int32_t * xq_base,
                                              int32_t xq_k4_off, int32_t k4_str, const int32_t (&x_rids)[TC],
                                              int32_t tc_n, int32_t (&acc)[TC]) {
    switch (code) {
        case 4: q4k_fitq_amd_packed_dp4a_loop<4, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 5: q4k_fitq_amd_packed_dp4a_loop<5, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 6: q4k_fitq_amd_packed_dp4a_loop<6, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 2: q4k_fitq_amd_packed_dp4a_loop<2, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 3: q4k_fitq_amd_packed_dp4a_loop<3, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        case 1: q4k_fitq_amd_packed_dp4a_loop<1, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
        default: q4k_fitq_amd_packed_dp4a_loop<0, TC, KG_STEP, XQ_LDS>(streams, tb, kg, rr, kt0, kt1, stag, xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc); break;
    }
}

// Coalesced wave-per-row plain8 helper for 128-row slabs (wave32 = 512 B/wave, wave64 = 1024 B/wave).
// Single-loop wave-staggered k4 traversal breaks power-of-2 row-stride memory channel camping (bit-identical int32 sum).
template <int NT, int TC, bool XQ_LDS>
Q4_DEV void q4k_fitq_amd_plain8_slab(const q4_item & it, const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t K,
                                     int32_t kt0, int32_t kt1, int32_t stag, const int32_t * xq_base, int32_t xq_k4_off,
                                     int32_t k4_str, const int32_t (&x_rids)[TC], int32_t tc_n, int wid, int lane,
                                     bool split_k, int32_t * acc_slab, int32_t * s_dot) {
    constexpr int nw     = NT / Q4_WARP;
    constexpr int rpw    = 128 / nw;
    constexpr int k4_stp = Q4_WARP * 4;
    const int32_t k4_0   = kt0 << 2;
    const int32_t k4_1   = kt1 << 2;
    const int32_t span   = k4_1 - k4_0;
    const int32_t xq_off = XQ_LDS ? xq_k4_off : 0;
    const int     r_base = wid * rpw;
    const int32_t n_stp  = span / k4_stp;
    const int32_t k4_st  = (n_stp >= 2) ? ((int32_t) (((uint32_t) stag * 3u) % (uint32_t) n_stp) * k4_stp) : 0;

    if constexpr (TC == 1 && (rpw & 1) == 0) {
        for (int rb = 0; rb < rpw; rb += 2) {
            const uint8_t * p0_b = base + off_streams + (uint64_t) (raw_r0 + r_base + rb + 0) * K;
            const uint8_t * p1_b = base + off_streams + (uint64_t) (raw_r0 + r_base + rb + 1) * K;
            int32_t         s0 = 0, s1 = 0;
            for (int32_t s_off = (lane << 2); s_off < span; s_off += k4_stp) {
                int32_t o = s_off + k4_st;
                if (o >= span) {
                    o -= span;
                }
                const int32_t k4 = k4_0 + o;
                const int4    xv = *reinterpret_cast<const int4 *>(xq_base + (k4 - xq_off));
                const uint4   w0 = *q4_amd_as_global_u4(p0_b + (uint64_t) k4 * 4ull);
                const uint4   w1 = *q4_amd_as_global_u4(p1_b + (uint64_t) k4 * 4ull);
                s0               = q4_dp4a((int32_t) (w0.x ^ 0x80808080u), xv.x, s0);
                s0               = q4_dp4a((int32_t) (w0.y ^ 0x80808080u), xv.y, s0);
                s0               = q4_dp4a((int32_t) (w0.z ^ 0x80808080u), xv.z, s0);
                s0               = q4_dp4a((int32_t) (w0.w ^ 0x80808080u), xv.w, s0);
                s1               = q4_dp4a((int32_t) (w1.x ^ 0x80808080u), xv.x, s1);
                s1               = q4_dp4a((int32_t) (w1.y ^ 0x80808080u), xv.y, s1);
                s1               = q4_dp4a((int32_t) (w1.z ^ 0x80808080u), xv.z, s1);
                s1               = q4_dp4a((int32_t) (w1.w ^ 0x80808080u), xv.w, s1);
            }
            Q4_UNROLL for (int m = Q4_WARP >> 1; m > 0; m >>= 1) {
                s0 += q4_shfl_xor(it, s0, m);
                s1 += q4_shfl_xor(it, s1, m);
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
        for (int rb = 0; rb < rpw; ++rb) {
            const uint8_t * p0_b = base + off_streams + (uint64_t) (raw_r0 + r_base + rb) * K;
            int32_t         sv[TC];
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                sv[ti] = 0;
            }
            for (int32_t s_off = (lane << 2); s_off < span; s_off += k4_stp) {
                int32_t o = s_off + k4_st;
                if (o >= span) {
                    o -= span;
                }
                const int32_t k4  = k4_0 + o;
                const uint4   w0  = *q4_amd_as_global_u4(p0_b + (uint64_t) k4 * 4ull);
                const int32_t qs0 = (int32_t) (w0.x ^ 0x80808080u);
                const int32_t qs1 = (int32_t) (w0.y ^ 0x80808080u);
                const int32_t qs2 = (int32_t) (w0.z ^ 0x80808080u);
                const int32_t qs3 = (int32_t) (w0.w ^ 0x80808080u);
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int32_t xrid = (XQ_LDS || TC == 1) ? ti : x_rids[ti];
                        const int4    xv =
                            *reinterpret_cast<const int4 *>(xq_base + (int64_t) xrid * k4_str + (k4 - xq_off));
                        int32_t s = sv[ti];
                        s         = q4_dp4a(qs0, xv.x, s);
                        s         = q4_dp4a(qs1, xv.y, s);
                        s         = q4_dp4a(qs2, xv.z, s);
                        s         = q4_dp4a(qs3, xv.w, s);
                        sv[ti]    = s;
                    }
                }
            }
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    int32_t s = sv[ti];
                    Q4_UNROLL for (int m = Q4_WARP >> 1; m > 0; m >>= 1) {
                        s += q4_shfl_xor(it, s, m);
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
    }
}

// Fused input-rotation prologue shared by dec512 and slab128 when ROT_K > 0.
// Computes bit-identical rotated A8 xq slice [k4_lo, k4_hi), scale, and x_sum into LDS (zero DRAM round-trip).
template <int ROT_K, bool SWIGLU_F32 = false>
Q4_DEV void q4k_fitq_amd_fused_rot_prologue(const q4_item & it, int tid, int wid, int lane, const q4a_fitq_amd_dec & a,
                                            const q4_fitq_slice_desc & d, int32_t local_t0, int32_t tc_n, int32_t lt_m1,
                                            int32_t j_m1, int32_t k4_lo, int32_t k4_hi, int32_t xq_str, int32_t * s_xq,
                                            float * s_xs, int32_t * s_xsum, unsigned char * s_work) {
    if constexpr (ROT_K == 512) {
        (void) tid;
        (void) s_work;
        if (wid == 0) {
            for (int32_t ti = 0; ti < tc_n; ++ti) {
                const float * x_row = nullptr;
                if (a.mode == 0) {
                    const int32_t src_idx =
                        a.mm.cols != nullptr ? a.mm.cols[a.t_off + local_t0 + ti] : (a.t_off + local_t0 + ti);
                    x_row = a.x_in + (int64_t) src_idx * a.ldx_in;
                } else {
                    const int32_t t  = a.t_off + lt_m1;
                    const int32_t xr = a.k0_in > 0 ? (t * a.k0_in + j_m1) : t;
                    x_row            = a.x_in + (int64_t) xr * a.ldx_in;
                }
                q4k_fitq_amd_rot512_row<false, SWIGLU_F32>(it, lane, x_row, d, s_xq + (int64_t) ti * xq_str, k4_lo,
                                                           k4_hi, s_xs + ti, s_xsum + ti);
            }
        }
        q4_sync(it);
    } else {
        unsigned char * wp      = s_work;
        constexpr int   s_elems = ROT_K + (ROT_K >> 5);
        float * const   s_rot   = q4_lds_take<float>(wp, (size_t) s_elems);
        float * const   red_f   = q4_lds_take<float>(wp, 16u);
        for (int32_t ti = 0; ti < tc_n; ++ti) {
            const float * x_row = nullptr;
            if (a.mode == 0) {
                const int32_t src_idx =
                    a.mm.cols != nullptr ? a.mm.cols[a.t_off + local_t0 + ti] : (a.t_off + local_t0 + ti);
                x_row = a.x_in + (int64_t) src_idx * a.ldx_in;
            } else {
                const int32_t t  = a.t_off + lt_m1;
                const int32_t xr = a.k0_in > 0 ? (t * a.k0_in + j_m1) : t;
                x_row            = a.x_in + (int64_t) xr * a.ldx_in;
            }
            q4k_fitq_amd_rot_wide_row<ROT_K>(it, tid, wid, lane, s_rot, red_f, x_row, d, s_xq + (int64_t) ti * xq_str,
                                             k4_lo, k4_hi, s_xs + ti, s_xsum + ti);
        }
        q4_sync(it);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: High-occupancy NT=512 4-K-group fused 128-row slab decode & verify (ks == 1, zero atomics,
// single work-group barrier, direct in-wave 128-pt FWHT epilogue, optional fused input rotation when ROT_K > 0).
// Grid:
//   mode 0 (dense): (N / 128, ceil(t_count / TC), 1)
//   mode 1 (MoE):   (N / 128, t_count * k_il, 1)      [TC == 1]

template <int NT, int TC, int ROT_K = 0>
Q4_DEV void q4k_fitq_amd_dec512(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_dec & a,
                                int32_t bx0 = 0) {
    static_assert(NT == 512, "q4k_fitq_amd_dec512: NT must be 512");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_fitq_amd_dec512: TC must be 1, 2, 4, or 8");

    const int     tid     = it.tid();
    const int32_t slab_bx = it.bx() - bx0;
    const int32_t log_r0  = slab_bx * 128;

    int32_t            N        = 0;
    int32_t            K        = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};
    const int32_t *    xq_base  = nullptr;
    int32_t            tc_n     = 1;
    int32_t            local_t0 = 0;
    int32_t            lt_m1    = 0;
    int32_t            j_m1     = 0;
    int32_t            x_rid0   = 0;
    int32_t            out_col0 = 0;
    bool               use_epi  = true;
    int32_t            x_rids[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        x_rids[ti] = 0;
    }

    if (a.mode == 0) {
        N        = a.mm.w.n_out;
        K        = a.mm.w.n_in;
        local_t0 = it.by() * TC;
        if (log_r0 >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base     = a.mm.w.data;
        d        = a.mm.w.fitq[0];
        tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        xq_base  = (TC == 1) ? (a.xq + (int64_t) local_t0 * (K >> 2)) : a.xq;
        x_rid0   = local_t0;
        out_col0 = a.t_off + local_t0;
        use_epi  = true;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                x_rids[ti] = local_t0 + ti;
            }
        }
    } else if (a.groups != nullptr) {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t grp_idx = it.by();
        if (log_r0 >= N || a.groups_cnt == nullptr || grp_idx >= a.groups_cnt[0]) {
            return;
        }
        const q4k_fitq_moe_grp grp = a.groups[grp_idx];
        if (grp.expert < 0 || grp.count <= 0 || a.w.experts == nullptr) {
            return;
        }
        base = a.w.experts[grp.expert];
        if (base == nullptr) {
            return;
        }
        d       = a.w.fitq[grp.expert];
        tc_n    = grp.count < TC ? grp.count : TC;
        xq_base = a.xq;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t sl = grp.slots[ti];
                x_rids[ti]       = (a.shared_x != 0) ? (sl / a.k_il) : sl;
            }
        }
        if constexpr (TC == 1) {
            x_rid0   = x_rids[0];
            xq_base  = a.xq + (int64_t) x_rid0 * (K >> 2);
            out_col0 = grp.slots[0];
        }
        use_epi = false;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t slot = it.by();
        if (log_r0 >= N || slot >= a.t_count * a.k_il) {
            return;
        }
        lt_m1           = slot / a.k_il;
        j_m1            = slot - lt_m1 * a.k_il;
        const int32_t e = a.sel[(int64_t) (a.t_off + lt_m1) * a.lsel + j_m1];
        base            = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        d         = a.w.fitq[e];
        tc_n      = 1;
        x_rid0    = a.shared_x != 0 ? lt_m1 : slot;
        x_rids[0] = x_rid0;
        xq_base   = a.xq + (int64_t) x_rid0 * (K >> 2);
        out_col0  = slot;
        use_epi   = false;
    }

    const int     wid  = q4_warp_id(it);
    const int     lane = (int) q4_lane(it);
    int32_t *     s_dot  = nullptr;
    float *       s_xs   = nullptr;
    int32_t *     s_xsum = nullptr;
    const int32_t n_kt   = K >> 4;
    const int32_t k4_str = K >> 2;

    if constexpr (ROT_K > 0) {
        int32_t * const s_xq = q4_lds_take<int32_t>(lds, (size_t) TC * (size_t) (ROT_K >> 2));
        s_xs                 = q4_lds_take<float>(lds, 8u);
        s_xsum               = q4_lds_take<int32_t>(lds, 8u);
        unsigned char * s_wp = lds;
        q4k_fitq_amd_fused_rot_prologue<ROT_K>(it, tid, wid, lane, a, d, local_t0, tc_n, lt_m1, j_m1, 0, ROT_K >> 2,
                                               ROT_K >> 2, s_xq, s_xs, s_xsum, s_wp);
        xq_base = s_xq;
        s_dot   = reinterpret_cast<int32_t *>(s_wp);
    } else {
        s_dot = q4_lds_take<int32_t>(lds, (size_t) TC * 512u);
    }

    const int32_t log_blk   = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk   = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0    = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const bool    is_plain  = (d.code < 0);
    const int32_t stag_base = (slab_bx + it.by() * 7) * 4 + wid;

    if (is_plain) {
        q4k_fitq_amd_plain8_slab<NT, TC, (ROT_K > 0)>(it, base, d.off_streams, raw_r0, K, 0, n_kt, stag_base, xq_base, 0,
                                                      k4_str, x_rids, tc_n, wid, lane, false, nullptr, s_dot);
    } else {
        const int32_t nw_t = q4k_fitq_tile_words(d.code);
        const int32_t tb   = nw_t * 4;
#    if Q4_WARP == 32
        const int             strip   = wid & 7;
        const int             kg2     = wid >> 3;
        const int             kh      = lane >> 4;
        const int             rr      = lane & 15;
        const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        const int32_t         stag_s  = (slab_bx + it.by() * 7) * 8 + strip;

        int32_t acc[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0;
        }
        q4k_fitq_amd_packed_dp4a_w32_dispatch<TC, 4, (ROT_K > 0)>(it, d.code, streams, tb, kg2, kh, rr, 0, n_kt,
                                                                  stag_s, xq_base, 0, k4_str, x_rids, tc_n, acc);
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t sum = acc[ti] + q4_shfl_xor(it, acc[ti], 16);
                if (kh == 0) {
                    s_dot[(ti * 2 + kg2) * 128 + strip * 16 + rr] = sum;
                }
            }
        }
#    else
        const int             kg      = tid >> 7;
        const int             r       = tid & 127;
        const int             strip   = r >> 4;
        const int             rr      = r & 15;
        const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;

        int32_t acc[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0;
        }
        q4k_fitq_amd_packed_dp4a_dispatch<TC, 4, (ROT_K > 0)>(d.code, streams, tb, kg, rr, 0, n_kt, stag_base, xq_base,
                                                              0, k4_str, x_rids, tc_n, acc);
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                s_dot[(ti * 4 + kg) * 128 + r] = acc[ti];
            }
        }
#    endif
    }

    q4_sync(it);

    constexpr int nw  = NT / Q4_WARP;
    constexpr int rpl = 128 / Q4_WARP;
    if (wid >= tc_n) {
        return;
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;

    for (int ti = wid; ti < tc_n; ti += nw) {
        int32_t dv[rpl];
        if (is_plain) {
            const int32_t * const src = s_dot + ti * 128 + lane * rpl;
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                dv[i] = src[i];
            }
        } else {
#    if Q4_WARP == 32
            const int32_t * const b0 = s_dot + ti * 256 + lane * rpl;
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                dv[i] = b0[i] + b0[128 + i];
            }
#    else
            const int32_t * const b0 = s_dot + ti * 512 + lane * rpl;
            Q4_UNROLL for (int i = 0; i < rpl; ++i) {
                dv[i] = b0[i] + b0[128 + i] + b0[256 + i] + b0[384 + i];
            }
#    endif
        }
        int32_t xrid = 0;
        int32_t oc   = 0;
        if constexpr (ROT_K > 0) {
            xrid = ti;
            oc   = out_col0 + ti;
        } else if (a.mode == 1 && a.groups != nullptr) {
            const int32_t sl = a.groups[it.by()].slots[ti];
            xrid             = (a.shared_x != 0) ? (sl / a.k_il) : sl;
            oc               = sl;
        } else {
            xrid = x_rid0 + ti;
            oc   = out_col0 + ti;
        }
        const float xs_v   = (ROT_K > 0) ? s_xs[ti] : a.x_scale[xrid];
        const float xsum_v = (ROT_K > 0) ? (float) s_xsum[ti] : (float) a.x_sum[xrid];
        q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit, xs_v, xsum_v,
                                  oc, use_epi, a.mm, a.y_moe, a.ldy_moe);
    }
}

// Fused 2-matrix dec512 launch (e.g. GDN qkv 64 slabs + in_proj_z 32 slabs = 96 slabs = 2.0 WGs/WGP on 48 WGPs):
// each WG rotates x_in with its own matrix's slice descriptor and runs one zero-atomic dec512 pass (0-bit identical).
template <int NT, int TC, int ROT_K = 0>
Q4_DEV void q4k_fitq_amd_dec512_pair(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_dec & a0,
                                     const q4a_fitq_amd_dec & a1, int32_t s0) {
    const bool               use1 = (it.bx() >= s0);
    const q4a_fitq_amd_dec & cur  = use1 ? a1 : a0;
    q4k_fitq_amd_dec512<NT, TC, ROT_K>(it, lds, cur, use1 ? s0 : 0);
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 3: NT=256 128-row slab decode & verify with scoped-atomic integer split-K (for n_slabs < eff_cu),
// optional fused input rotation when ROT_K > 0.
// Grid:
//   mode 0 (dense): (N / 128, ks, ceil(t_count / TC))
//   mode 1 (MoE):   (N / 128, ks, t_count * k_il)     [per-slot TC == 1, or device-grouped TC <= 8]

template <int NT, int TC, int ROT_K = 0, bool SWIGLU_F32 = false>
Q4_DEV void q4k_fitq_amd_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_dec & a) {
    static_assert(NT == 256, "q4k_fitq_amd_slab128: NT must be 256");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_fitq_amd_slab128: TC must be 1, 2, 4, or 8");

    const int     tid     = it.tid();
    const int32_t slab_bx = it.bx();
    const int32_t ks_idx  = it.by();
    const int32_t log_r0  = slab_bx * 128;

    int32_t            N        = 0;
    int32_t            K        = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};
    const int32_t *    xq_base  = nullptr;
    int32_t            tc_n     = 1;
    int32_t            local_t0 = 0;
    int32_t            lt_m1    = 0;
    int32_t            j_m1     = 0;
    int32_t            x_rid0   = 0;
    int32_t            out_col0 = 0;
    int32_t            slab_id    = 0;
    bool               use_epi    = true;
    bool               has_expert = true;
    int32_t            x_rids[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        x_rids[ti] = 0;
    }

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        const int32_t bz = it.bz();
        local_t0         = bz * TC;
        if (log_r0 >= N || ks_idx >= a.ks || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base     = a.mm.w.data;
        d        = a.mm.w.fitq[0];
        tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        xq_base  = (TC == 1) ? (a.xq + (int64_t) local_t0 * (K >> 2)) : a.xq;
        x_rid0   = local_t0;
        out_col0 = a.t_off + local_t0;
        slab_id  = bz * (N / 128) + slab_bx;
        use_epi  = true;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                x_rids[ti] = local_t0 + ti;
            }
        }
    } else if (a.groups != nullptr) {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t grp_idx = it.bz();
        if (log_r0 >= N || ks_idx >= a.ks || a.groups_cnt == nullptr || grp_idx >= a.groups_cnt[0]) {
            return;
        }
        const q4k_fitq_moe_grp grp = a.groups[grp_idx];
        if (grp.expert < 0 || grp.count <= 0 || a.w.experts == nullptr) {
            return;
        }
        base = a.w.experts[grp.expert];
        if (base == nullptr) {
            return;
        }
        d       = a.w.fitq[grp.expert];
        tc_n    = grp.count < TC ? grp.count : TC;
        xq_base = a.xq;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t sl = grp.slots[ti];
                x_rids[ti]       = (a.shared_x != 0) ? (sl / a.k_il) : sl;
            }
        }
        if constexpr (TC == 1) {
            x_rid0   = x_rids[0];
            xq_base  = a.xq + (int64_t) x_rid0 * (K >> 2);
            out_col0 = grp.slots[0];
        }
        slab_id = grp_idx * (N / 128) + slab_bx;
        use_epi = false;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t slot = it.bz();
        if (log_r0 >= N || ks_idx >= a.ks || slot >= a.t_count * a.k_il) {
            return;
        }
        lt_m1           = slot / a.k_il;
        j_m1            = slot - lt_m1 * a.k_il;
        const int32_t e = a.sel[(int64_t) (a.t_off + lt_m1) * a.lsel + j_m1];
        base            = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            if (a.comb_dst == nullptr || a.ks != 1) {
                return;
            }
            has_expert = false;
        } else {
            d = a.w.fitq[e];
        }
        tc_n      = 1;
        x_rid0    = a.shared_x != 0 ? lt_m1 : slot;
        x_rids[0] = x_rid0;
        xq_base   = a.xq + (int64_t) x_rid0 * (K >> 2);
        out_col0  = slot;
        slab_id   = slot * (N / 128) + slab_bx;
        use_epi   = false;
    }

    const int32_t n_kt      = K >> 4;
    const int32_t kt0       = (ks_idx * n_kt) / a.ks;
    const int32_t kt1       = ((ks_idx + 1) * n_kt) / a.ks;
    const int     wid       = q4_warp_id(it);
    const int     lane      = (int) q4_lane(it);
    int32_t *     s_dot     = nullptr;
    uint32_t *    s_flag    = nullptr;
    float *       s_xs      = nullptr;
    int32_t *     s_xsum    = nullptr;
    int32_t       k4_str    = K >> 2;
    int32_t       xq_k4_off = 0;

    if constexpr (ROT_K > 0) {
        const int32_t   max_k4_slice = (((ROT_K >> 4) + a.ks - 1) / a.ks) << 2;
        int32_t * const s_xq         = q4_lds_take<int32_t>(lds, (size_t) TC * (size_t) max_k4_slice);
        s_xs                         = q4_lds_take<float>(lds, 8u);
        s_xsum                       = q4_lds_take<int32_t>(lds, 8u);
        unsigned char * s_wp         = lds;
        if (has_expert) {
            q4k_fitq_amd_fused_rot_prologue<ROT_K, SWIGLU_F32>(it, tid, wid, lane, a, d, local_t0, tc_n, lt_m1, j_m1,
                                                               kt0 << 2, kt1 << 2, max_k4_slice, s_xq, s_xs, s_xsum,
                                                               s_wp);
        }
        xq_base   = s_xq;
        xq_k4_off = kt0 << 2;
        k4_str    = max_k4_slice;
        s_dot     = q4_lds_take<int32_t>(s_wp, (size_t) TC * 256u);
        s_flag    = q4_lds_take<uint32_t>(s_wp, 4u);
    } else {
        s_dot  = q4_lds_take<int32_t>(lds, (size_t) TC * 256u);
        s_flag = q4_lds_take<uint32_t>(lds, 4u);
    }

    const bool split_k = (a.ks > 1);
    if (has_expert) {
        const int32_t   log_blk  = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
        const int32_t   raw_blk  = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
        const int32_t   raw_r0   = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
        const bool      is_plain = (d.code < 0);
        int32_t * const acc_slab =
            split_k ? (a.acc_i32 + (int64_t) slab_id * (int64_t) a.tc_cap * 128) : nullptr;

        const int32_t stag_base = (slab_id * a.ks + ks_idx) * 4 + wid;
        if (is_plain) {
            q4k_fitq_amd_plain8_slab<NT, TC, (ROT_K > 0)>(it, base, d.off_streams, raw_r0, K, kt0, kt1, stag_base,
                                                          xq_base, xq_k4_off, k4_str, x_rids, tc_n, wid, lane, split_k,
                                                          acc_slab, s_dot);
        } else {
            const int32_t nw_t = q4k_fitq_tile_words(d.code);
            const int32_t tb   = nw_t * 4;
#    if Q4_WARP == 32
            const int             strip   = wid;
            const int             kh      = lane >> 4;
            const int             rr      = lane & 15;
            const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
            const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
            const int32_t         stag_s  = (slab_id * a.ks + ks_idx) * 8 + strip;

            int32_t acc[TC];
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                acc[ti] = 0;
            }
            q4k_fitq_amd_packed_dp4a_w32_dispatch<TC, 2, (ROT_K > 0)>(it, d.code, streams, tb, 0, kh, rr, kt0, kt1,
                                                                      stag_s, xq_base, xq_k4_off, k4_str, x_rids, tc_n,
                                                                      acc);
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int32_t sum = acc[ti] + q4_shfl_xor(it, acc[ti], 16);
                    if (kh == 0) {
                        const int r = strip * 16 + rr;
                        if (split_k) {
                            __hip_atomic_fetch_add(acc_slab + ti * 128 + r, sum, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT);
                        } else {
                            s_dot[ti * 128 + r] = sum;
                        }
                    }
                }
            }
#    else
            const int             kg      = tid >> 7;
            const int             r       = tid & 127;
            const int             strip   = r >> 4;
            const int             rr      = r & 15;
            const int32_t         raw_rt  = (raw_r0 >> 4) + strip;
            const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;

            int32_t acc[TC];
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                acc[ti] = 0;
            }
            q4k_fitq_amd_packed_dp4a_dispatch<TC, 2, (ROT_K > 0)>(d.code, streams, tb, kg, rr, kt0, kt1, stag_base,
                                                                  xq_base, xq_k4_off, k4_str, x_rids, tc_n, acc);
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    s_dot[(ti * 2 + kg) * 128 + r] = acc[ti];
                }
            }
            q4_sync(it);
            if (tid < 128) {
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int32_t sum = s_dot[(ti * 2 + 0) * 128 + tid] + s_dot[(ti * 2 + 1) * 128 + tid];
                        if (split_k) {
                            __hip_atomic_fetch_add(acc_slab + ti * 128 + tid, sum, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT);
                        } else {
                            s_dot[ti * 128 + tid] = sum;
                        }
                    }
                }
            }
#    endif
        }

        if (split_k) {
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
        const float   centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
        const float   unit      = is_plain ? 1.0f : d.unit;
        constexpr int nw        = NT / Q4_WARP;
        constexpr int rpl       = 128 / Q4_WARP;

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
            int32_t xrid = 0;
            int32_t oc   = 0;
            if constexpr (ROT_K > 0) {
                xrid = ti;
                oc   = out_col0 + ti;
            } else if (a.mode == 1 && a.groups != nullptr) {
                const int32_t sl = a.groups[it.bz()].slots[ti];
                xrid             = (a.shared_x != 0) ? (sl / a.k_il) : sl;
                oc               = sl;
            } else {
                xrid = x_rid0 + ti;
                oc   = out_col0 + ti;
            }
            const float xs_v   = (ROT_K > 0) ? s_xs[ti] : a.x_scale[xrid];
            const float xsum_v = (ROT_K > 0) ? (float) s_xsum[ti] : (float) a.x_sum[xrid];
            q4k_fitq_amd_epi_128_wave(it, lane, dv, s_row_ptr, out_signs, raw_r0, log_r0, centre_s8, unit, xs_v, xsum_v,
                                      oc, use_epi, a.mm, a.y_moe, a.ldy_moe);
        }

        if (split_k) {
            q4_sync(it);
            if (tid == 0) {
                __hip_atomic_store(a.done_cnt + slab_id, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    if (a.mode == 1 && !split_k && a.comb_dst != nullptr) {
        if (has_expert && wid == 0) {
            __threadfence();
        }
        q4_sync(it);
        const int32_t comb_id = lt_m1 * (N / 128) + slab_bx;
        if (tid == 0) {
            const uint32_t prev =
                __hip_atomic_fetch_add(a.done_cnt + comb_id, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            const bool last = (prev + 1u == (uint32_t) a.k_il);
            s_flag[0]       = last ? 1u : 0u;
            if (last) {
                __hip_atomic_store(a.done_cnt + comb_id, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        q4_sync(it);
        if (s_flag[0] != 0u && tid < 128) {
            const int32_t i   = log_r0 + tid;
            const int32_t t   = a.t_off + lt_m1;
            float         acc = 0.0f;
            for (int32_t j = 0; j < a.k_il; ++j) {
                const int32_t e   = a.sel[(int64_t) t * a.lsel + j];
                const float   wt  = a.comb_wts[(int64_t) t * a.comb_lwt + j];
                const bool    res = (a.w.experts == nullptr || a.w.experts[e] != nullptr);
                float         val;
                if (res) {
                    const uint32_t * const yp = reinterpret_cast<const uint32_t *>(
                        a.y_moe + (int64_t) (lt_m1 * a.k_il + j) * a.ldy_moe + i);
                    val = __builtin_bit_cast(float,
                                             __hip_atomic_load(yp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
                } else {
                    val = a.comb_lane[(int64_t) (t * a.k0_in + j) * a.comb_ldlane + i];
                }
                const float p = val * wt;
                acc           = (j == 0) ? p : (acc + p);
            }
            const float out_v = acc + a.comb_sh[(int64_t) t * a.comb_ldh + i];
            if (a.comb_inj != nullptr) {
                const float * inj   = a.comb_inj + (int64_t) t * 4;
                float *       res_t = a.comb_dst + (int64_t) t * a.comb_lddst + i;
                Q4_UNROLL for (int s = 0; s < 4; ++s) {
                    const float winj       = 2.0f * q4x_sigmoid(inj[s]);
                    res_t[(int64_t) s * N] = out_v * winj + res_t[(int64_t) s * N];
                }
            } else {
                a.comb_dst[(int64_t) t * a.comb_lddst + i] = out_v;
            }
        }
    }
}

// ============================================================================================================
// In-place 4-bit bit-plane plain8 output head (rot_out == 1) + 2-stage Cauchy-Schwarz greedy argmax (gfx1151).
// Weight stream bytes are split in place on upload into [hi_plane (N*K/2) | lo_plane (N*K/2)], zero extra VRAM.
// Path A (plain8_bp4_full): exact full logits, 0-ULP bit-identical to plain8_rot1 (KLD/PPL/sampled/MTP draft).
// Path B (bp4_prep -> bp4_stage1 -> bp4_seed -> bp4_stage2 -> bp4_fin): reads only hi_plane (half DRAM) + exact
// lo_plane for Cauchy-Schwarz survivors (~0.01-0.08% of vocab), 100% exact greedy argmax, static grids for graphs.
// ============================================================================================================

constexpr int32_t q4_bp4_max_t = 16;

struct q4_bp4_ctrl {
    int32_t  out_argmax[q4_bp4_max_t];  // offset 0: final argmax token id per output row (-2: non-finite)
    float    x_norm2[q4_bp4_max_t];
    float    thresh[q4_bp4_max_t];
    uint32_t non_finite[q4_bp4_max_t];
    uint64_t best_seed[q4_bp4_max_t];
    uint64_t best_exact[q4_bp4_max_t];
};

static_assert(sizeof(q4_bp4_ctrl) <= 512, "q4_bp4_ctrl must fit in 512 bytes");
static_assert(offsetof(q4_bp4_ctrl, out_argmax) == 0, "q4_bp4_ctrl::out_argmax must be at offset 0");

struct q4a_fitq_amd_bp4 {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;
    const float *   x_scale    = nullptr;
    const int32_t * x_sum      = nullptr;
    int32_t *       dot_hi_buf = nullptr;  // aliases mm.y (f.logits) in argmax mode
    q4_bp4_ctrl *   ctrl       = nullptr;
    int32_t         t_off      = 0;
    int32_t         t_count    = 0;
    int32_t         full_n_out = 0;        // full matrix N (used for lo_plane offset even when mm.w.n_out < N)
    float           max_lo_n2  = 0.0f;     // max_r ||lo_r - 7.5||_2 + 0.5
    // Path C (exact top-k, below): ctrl->out_argmax[t] counts row t's candidates there
    q4a_top *       top_lists  = nullptr;  // [t][Q4A_ROW_NB][Q4A_ROW_K + 1] per-share lists (row_top's stage-1 layout)
    q4a_top *       top_cand   = nullptr;  // [t][top_cap] the candidates' exact (value, row)
    int32_t         top_k      = 0;
    int32_t         top_cap    = 0;
};

Q4_DEV int32_t q4k_bp4_dp32(uint4 pv, int4 x0, int4 x1, int32_t acc) {
    acc = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, acc);
    acc = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, acc);
    acc = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, acc);
    acc = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, acc);
    acc = q4_dp4a((int32_t) (pv.z & 0x0f0f0f0fu), x1.x, acc);
    acc = q4_dp4a((int32_t) ((pv.z >> 4) & 0x0f0f0f0fu), x1.y, acc);
    acc = q4_dp4a((int32_t) (pv.w & 0x0f0f0f0fu), x1.z, acc);
    acc = q4_dp4a((int32_t) ((pv.w >> 4) & 0x0f0f0f0fu), x1.w, acc);
    return acc;
}

Q4_DEV uint64_t q4k_bp4_pack(float v, int32_t r) {
    if (v == 0.0f) {
        v = 0.0f;  // canonicalize -0.0f to +0.0f so ties follow lowest row id
    }
    const uint32_t u   = __float_as_uint(v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) ord << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) r);
}

// Path A: Exact full logits from [hi_plane | lo_plane] (0-ULP bit-identical to plain8_rot1).
template <int NT, int TC>
Q4_DEV void q4k_fitq_amd_plain8_bp4_full(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_amd_plain8_bp4_full: NT must be 256");
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t log_r    = it.bx() * 32 + (tid >> 3);
    const int32_t kl       = tid & 7;
    if (log_r >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    const int32_t            k4_n     = K >> 2;
    const int32_t            u4_n     = K >> 5;
    const uint64_t           row_half = (uint64_t) (K >> 1);
    const uint8_t * const    hi_row   = base + d.off_streams + (uint64_t) log_r * row_half;
    const uint8_t * const    lo_row   =
        base + d.off_streams + (uint64_t) a.full_n_out * row_half + (uint64_t) log_r * row_half;
    const int32_t * const    xq_base  = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc_hi[TC];
    int32_t acc_lo[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc_hi[ti] = 0;
        acc_lo[ti] = 0;
    }
    for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
        const uint4 hv = *q4_amd_as_global_u4(hi_row + (uint64_t) u4 * 16ull);
        const uint4 lv = *q4_amd_as_global_u4(lo_row + (uint64_t) u4 * 16ull);
        const int32_t k4 = u4 << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                acc_hi[ti]    = q4k_bp4_dp32(hv, x0, x1, acc_hi[ti]);
                acc_lo[ti]    = q4k_bp4_dp32(lv, x0, x1, acc_lo[ti]);
            }
        }
    }
    if ((K & 16) != 0 && kl == 0) {
        const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
        const uint2   lv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int32_t k4 = u4_n << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    sh = acc_hi[ti];
                int32_t    sl = acc_lo[ti];
                sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                sl            = q4_dp4a((int32_t) (lv.x & 0x0f0f0f0fu), x0.x, sl);
                sl            = q4_dp4a((int32_t) ((lv.x >> 4) & 0x0f0f0f0fu), x0.y, sl);
                sl            = q4_dp4a((int32_t) (lv.y & 0x0f0f0f0fu), x0.z, sl);
                sl            = q4_dp4a((int32_t) ((lv.y >> 4) & 0x0f0f0f0fu), x0.w, sl);
                acc_hi[ti]    = sh;
                acc_lo[ti]    = sl;
            }
        }
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sh = acc_hi[ti];
            int32_t sl = acc_lo[ti];
            sh += q4_shfl_xor(it, sh, 4);
            sh += q4_shfl_xor(it, sh, 2);
            sh += q4_shfl_xor(it, sh, 1);
            sl += q4_shfl_xor(it, sl, 4);
            sl += q4_shfl_xor(it, sl, 2);
            sl += q4_shfl_xor(it, sl, 1);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const int32_t sum = (sh << 4) + sl - (a.x_sum[rid] << 7);
                const float   val = (float) sum * (a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
}

// Path A-hi4: Compact 4-bit hi_plane-only draft logits for built-in MTP drafting (halves head bandwidth).
template <int NT, int TC>
Q4_DEV void q4k_fitq_amd_plain8_bp4_hi4(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_amd_plain8_bp4_hi4: NT must be 256");
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t log_r    = it.bx() * 32 + (tid >> 3);
    const int32_t kl       = tid & 7;
    if (log_r >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    const int32_t            k4_n     = K >> 2;
    const int32_t            u4_n     = K >> 5;
    const uint64_t           row_half = (uint64_t) (K >> 1);
    const uint8_t * const    hi_row   = base + d.off_streams + (uint64_t) log_r * row_half;
    const int32_t * const    xq_base  = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc_hi[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc_hi[ti] = 0;
    }
    for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
        const uint4   hv = *q4_amd_as_global_u4(hi_row + (uint64_t) u4 * 16ull);
        const int32_t k4 = u4 << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                acc_hi[ti]    = q4k_bp4_dp32(hv, x0, x1, acc_hi[ti]);
            }
        }
    }
    if ((K & 16) != 0 && kl == 0) {
        const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
        const int32_t k4 = u4_n << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    sh = acc_hi[ti];
                sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                acc_hi[ti]    = sh;
            }
        }
    }
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sh = acc_hi[ti];
            sh += q4_shfl_xor(it, sh, 4);
            sh += q4_shfl_xor(it, sh, 2);
            sh += q4_shfl_xor(it, sh, 1);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const float   val = (16.0f * (float) sh - 120.5f * (float) a.x_sum[rid]) * (a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
}

// Path B, Kernel 0: Compute ||xq[t]||_2 and initialize q4_bp4_ctrl per output token.
Q4_DEV void q4k_fitq_amd_bp4_prep(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count) {
        return;
    }
    const int32_t         k4_n   = a.mm.w.n_in >> 2;
    const int32_t * const xq_row = a.xq + (int64_t) rid * k4_n;
    int32_t               sq     = 0;
    for (int32_t k4 = tid; k4 < k4_n; k4 += 256) {
        const int32_t v = xq_row[k4];
        sq              = q4_dp4a(v, v, sq);
    }
    sq = q4_warp_sum_i32(it, sq);
    int32_t * const   s_sq = reinterpret_cast<int32_t *>(lds);
    const int32_t     wid  = tid / Q4_WARP;
    const int32_t     lane = q4_lane(it);
    constexpr int32_t nw   = 256 / Q4_WARP;
    if (lane == 0) {
        s_sq[wid] = sq;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t tot = 0;
        for (int32_t w = 0; w < nw; ++w) {
            tot += s_sq[w];
        }
        a.ctrl->x_norm2[rid]    = sqrtf((float) tot);
        a.ctrl->thresh[rid]     = -3.402823466e+38f;
        a.ctrl->best_seed[rid]  = 0ull;
        a.ctrl->best_exact[rid] = 0ull;
        a.ctrl->non_finite[rid] = isfinite(a.x_scale[rid]) ? 0u : 1u;
    }
}

// Path B, Kernel 1: Read ONLY hi_plane (half DRAM), store dot_hi, track best midpoint seed row.
template <int NT, int TC>
Q4_DEV void q4k_fitq_amd_bp4_stage1(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_amd_bp4_stage1: NT must be 256");
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t row_in_b = tid >> 3;
    const int32_t log_r    = it.bx() * 32 + row_in_b;
    const int32_t kl       = tid & 7;
    if (local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t     tc_n   = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    uint64_t * const  s_best = reinterpret_cast<uint64_t *>(lds);
    if (kl == 0) {
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            s_best[ti * 32 + row_in_b] = 0ull;
        }
    }
    if (log_r < N) {
        const uint8_t * const    base     = a.mm.w.data;
        const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
        const int32_t            k4_n     = K >> 2;
        const int32_t            u4_n     = K >> 5;
        const uint64_t           row_half = (uint64_t) (K >> 1);
        const uint8_t * const    hi_row   = base + d.off_streams + (uint64_t) log_r * row_half;
        const int32_t * const    xq_base  = a.xq + (int64_t) local_t0 * k4_n;

        int32_t acc[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0;
        }
        if constexpr (TC == 1) {
            int32_t s  = 0;
            int32_t u4 = kl;
            for (; u4 + 8 < u4_n; u4 += 16) {
                const uint4   h0  = *q4_amd_as_global_u4(hi_row + (uint64_t) u4 * 16ull);
                const uint4   h1  = *q4_amd_as_global_u4(hi_row + (uint64_t) (u4 + 8) * 16ull);
                const int32_t k4a = u4 << 3;
                const int32_t k4b = (u4 + 8) << 3;
                const int4    xa0 = *reinterpret_cast<const int4 *>(xq_base + k4a);
                const int4    xa1 = *reinterpret_cast<const int4 *>(xq_base + k4a + 4);
                const int4    xb0 = *reinterpret_cast<const int4 *>(xq_base + k4b);
                const int4    xb1 = *reinterpret_cast<const int4 *>(xq_base + k4b + 4);
                s                 = q4k_bp4_dp32(h0, xa0, xa1, s);
                s                 = q4k_bp4_dp32(h1, xb0, xb1, s);
            }
            for (; u4 < u4_n; u4 += 8) {
                const uint4   h0  = *q4_amd_as_global_u4(hi_row + (uint64_t) u4 * 16ull);
                const int32_t k4a = u4 << 3;
                const int4    xa0 = *reinterpret_cast<const int4 *>(xq_base + k4a);
                const int4    xa1 = *reinterpret_cast<const int4 *>(xq_base + k4a + 4);
                s                 = q4k_bp4_dp32(h0, xa0, xa1, s);
            }
            acc[0] = s;
        } else {
            for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
                const uint4   hv = *q4_amd_as_global_u4(hi_row + (uint64_t) u4 * 16ull);
                const int32_t k4 = u4 << 3;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                        const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                        acc[ti]       = q4k_bp4_dp32(hv, x0, x1, acc[ti]);
                    }
                }
            }
        }
        if ((K & 16) != 0 && kl == 0) {
            const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
            const int32_t k4 = u4_n << 3;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                    int32_t    sh = acc[ti];
                    sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                    sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                    sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                    sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                    acc[ti]       = sh;
                }
            }
        }

        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                int32_t sh = acc[ti];
                sh += q4_shfl_xor(it, sh, 4);
                sh += q4_shfl_xor(it, sh, 2);
                sh += q4_shfl_xor(it, sh, 1);
                if (kl == 0) {
                    const int32_t rid = local_t0 + ti;
                    a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + log_r] = sh;
                    const float mid = (16.0f * (float) sh - 120.5f * (float) a.x_sum[rid]) * (a.x_scale[rid] * sr);
                    if (!isfinite(mid)) {
                        __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    } else {
                        s_best[ti * 32 + row_in_b] = q4k_bp4_pack(mid, log_r);
                    }
                }
            }
        }
    }
    q4_sync(it);
    if (tid < tc_n) {
        uint64_t wg_best = 0ull;
        for (int i = 0; i < 32; ++i) {
            const uint64_t v = s_best[tid * 32 + i];
            if (v > wg_best) {
                wg_best = v;
            }
        }
        const int32_t rid = local_t0 + tid;
        if (wg_best > a.ctrl->best_seed[rid]) {
            __hip_atomic_fetch_max(&a.ctrl->best_seed[rid], wg_best, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// Path B, Kernel 2: Exact lo_plane evaluation of the best midpoint seed row to establish a tight threshold.
Q4_DEV void q4k_fitq_amd_bp4_seed(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t N       = a.mm.w.n_out;
    const int32_t K       = a.mm.w.n_in;
    const uint64_t pk_s   = a.ctrl->best_seed[rid];
    int32_t        r_seed = (pk_s != 0ull) ? (int32_t) (0xFFFFFFFFu - (uint32_t) pk_s) : 0;
    if (r_seed < 0 || r_seed >= N) {
        r_seed = 0;
    }
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            k4_n     = K >> 2;
    const int32_t            u4_n     = K >> 5;
    const uint64_t           row_half = (uint64_t) (K >> 1);
    const uint8_t * const    lo_row   =
        base + d.off_streams + (uint64_t) a.full_n_out * row_half + (uint64_t) r_seed * row_half;
    const int32_t * const    xq_row   = a.xq + (int64_t) rid * k4_n;

    int32_t dlo = 0;
    for (int32_t u4 = tid; u4 < u4_n; u4 += 64) {
        const uint4 pv = *q4_amd_as_global_u4(lo_row + (uint64_t) u4 * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3));
        const int4  x1 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3) + 4);
        dlo            = q4k_bp4_dp32(pv, x0, x1, dlo);
    }
    if ((K & 16) != 0 && tid == 0) {
        const uint2 pv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4_n << 3));
        dlo            = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, dlo);
        dlo            = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, dlo);
    }
    dlo = q4_warp_sum_i32(it, dlo);
    int32_t * const   s_dlo = reinterpret_cast<int32_t *>(lds);
    constexpr int32_t nw    = 64 / Q4_WARP;
    if (q4_lane(it) == 0) {
        s_dlo[tid / Q4_WARP] = dlo;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t tot = 0;
        for (int32_t w = 0; w < nw; ++w) {
            tot += s_dlo[w];
        }
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[r_seed]);
        const int32_t          dh        = a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + r_seed];
        const int32_t          exact_sum = (dh << 4) + tot - (a.x_sum[rid] << 7);
        const float            val       = (float) exact_sum * (a.x_scale[rid] * sr);
        if (!isfinite(val)) {
            __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            a.ctrl->thresh[rid]     = -3.402823466e+38f;
            a.ctrl->best_exact[rid] = 0ull;
        } else {
            a.ctrl->thresh[rid]     = val;
            a.ctrl->best_exact[rid] = q4k_bp4_pack(val, r_seed);
        }
    }
}

// Path B, Kernel 3: Static-grid Cauchy-Schwarz filter + wave-cooperative exact lo_plane evaluation on survivors.
Q4_DEV void q4k_fitq_amd_bp4_stage2(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.by();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t            N         = a.mm.w.n_out;
    const int32_t            K         = a.mm.w.n_in;
    const uint8_t * const    base      = a.mm.w.data;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[0];
    const uint16_t * const   s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t * const    dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const int32_t            k4_n      = K >> 2;
    const int32_t            u4_n      = K >> 5;
    const uint64_t           row_half  = (uint64_t) (K >> 1);
    const uint8_t * const    lo_base   = base + d.off_streams + (uint64_t) a.full_n_out * row_half;
    const int32_t * const    xq_row    = a.xq + (int64_t) rid * k4_n;
    const int32_t            lane      = q4_lane(it);
    const float              xs        = a.x_scale[rid];
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xsum_f    = (float) xsum_i;
    const float              rad_k     = a.max_lo_n2 * a.ctrl->x_norm2[rid];
    float                    thresh    = a.ctrl->thresh[rid];
    uint64_t                 best_loc  = 0ull;

    const int32_t stride = 64 * 256;
    for (int32_t r0 = it.bx() * 256; r0 < N; r0 += stride) {
        const int32_t r    = r0 + tid;
        const bool    in_b = (r < N);
        int32_t       dh   = 0;
        float         sc   = 0.0f;
        bool          hit  = false;
        if (in_b) {
            dh              = dh_row[r];
            const float sr  = q4_f16_to_f32(s_row_ptr[r]);
            sc              = xs * sr;
            const float mid = (16.0f * (float) dh - 120.5f * xsum_f) * sc;
            const float rad = rad_k * fabsf(sc);
            const float ub  = mid + rad + 1e-3f * fabsf(mid) + 1e-3f * rad + 1e-4f;
            if (!isfinite(mid) || !isfinite(ub)) {
                __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                hit = (ub >= thresh);
            }
        }
        q4_mask_t mask = q4_ballot(it, hit);
        while (mask != 0) {
            const int     src  = __builtin_ctzll((uint64_t) mask);
            mask &= (mask - (q4_mask_t) 1);
            const int32_t r_s  = q4_shfl(it, r, src);
            const int32_t dh_s = q4_shfl(it, dh, src);
            const float   sc_s = q4_shfl(it, sc, src);
            const uint8_t * const lo_row = lo_base + (uint64_t) r_s * row_half;
            int32_t dlo = 0;
            for (int32_t u4 = lane; u4 < u4_n; u4 += Q4_WARP) {
                const uint4 pv = *q4_amd_as_global_u4(lo_row + (uint64_t) u4 * 16ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3));
                const int4  x1 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3) + 4);
                dlo            = q4k_bp4_dp32(pv, x0, x1, dlo);
            }
            if ((K & 16) != 0 && lane == 0) {
                const uint2 pv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4_n << 3));
                dlo            = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, dlo);
                dlo            = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, dlo);
                dlo            = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, dlo);
                dlo            = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, dlo);
            }
            dlo = q4_warp_sum_i32(it, dlo);
            if (lane == 0) {
                const int32_t exact_sum = (dh_s << 4) + dlo - (xsum_i << 7);
                const float   val       = (float) exact_sum * sc_s;
                if (!isfinite(val)) {
                    __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else {
                    const uint64_t pk = q4k_bp4_pack(val, r_s);
                    if (pk > best_loc) {
                        best_loc = pk;
                    }
                    if (val > thresh) {
                        thresh = val;
                    }
                }
            }
            thresh = q4_shfl(it, thresh, 0);
        }
    }
    if (lane == 0 && best_loc > a.ctrl->best_exact[rid]) {
        __hip_atomic_fetch_max(&a.ctrl->best_exact[rid], best_loc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// Path B, Kernel 4: Unpack final argmax token IDs into ctrl->out_argmax[0..t_count-1].
Q4_DEV void q4k_fitq_amd_bp4_fin(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.tid();
    if (rid >= a.t_count) {
        return;
    }
    const uint64_t pk = a.ctrl->best_exact[rid];
    if (a.ctrl->non_finite[rid] != 0u || pk == 0ull) {
        a.ctrl->out_argmax[rid] = -1;
    } else {
        a.ctrl->out_argmax[rid] = (int32_t) (0xFFFFFFFFu - (uint32_t) pk);
    }
}

// ============================================================================================================
// Path C (bp4_prep -> bp4_stage1 -> top_seed1 -> top_seed2 -> top_stage2 -> top_fix -> top_pick, then row_top's
// merge): the verify step's exact top-k lists (k <= Q4A_ROW_K) without the full logits. Stage 1 reads only the
// hi_plane as in Path B; k rows chosen by midpoint are evaluated exactly, and the smallest of their k values is a
// threshold no higher than the row's k-th best value. Every row whose Cauchy-Schwarz upper bound reaches it is
// evaluated exactly and kept as a candidate when its value does, so the candidates hold the row's top k.
// The values are Path A's own (the same integer sum times x_scale * s_row), so the lists are the ones row_top
// takes from Path A's logits. A row whose candidates overflow top_cap, and every row of a step with a value that
// is not finite, gets its whole logits row (exact, in place over dot_hi) instead: top_pick then picks from that,
// and a non-finite step's flag sends the host to the rows.
// ============================================================================================================

Q4_DEV uint64_t q4k_bp4_shfl_xor_u64(const q4_item & it, uint64_t v, int m) {
    const uint32_t lo = q4_shfl_xor(it, (uint32_t) v, m);
    const uint32_t hi = q4_shfl_xor(it, (uint32_t) (v >> 32), m);
    return ((uint64_t) hi << 32) | (uint64_t) lo;
}

// the largest of the work-group's packs (red: NT / 16 uint64 of group-local memory; ends past a barrier, so red
// may be written again right away)
template <int NT>
Q4_DEV uint64_t q4k_bp4_block_max_u64(const q4_item & it, uint64_t * red, uint64_t v) {
    for (int m = Q4_WARP / 2; m > 0; m >>= 1) {
        const uint64_t o = q4k_bp4_shfl_xor_u64(it, v, m);
        v                = o > v ? o : v;
    }
    if (q4_lane(it) == 0) {
        red[it.tid() / Q4_WARP] = v;
    }
    q4_sync(it);
    uint64_t r = 0ull;
    for (int w = 0; w < NT / Q4_WARP; ++w) {
        r = red[w] > r ? red[w] : r;
    }
    q4_sync(it);
    return r;
}

Q4_DEV int32_t q4k_bp4_row_of(uint64_t pk) { return (int32_t) (0xFFFFFFFFu - (uint32_t) pk); }

// the exact lo_plane dot of row r (the whole wave; every lane returns the sum)
Q4_DEV int32_t q4k_bp4_lo_dot(const q4_item & it, const uint8_t * lo_row, const int32_t * xq_row, int32_t K) {
    const int32_t lane = q4_lane(it);
    const int32_t u4_n = K >> 5;
    int32_t       dlo  = 0;
    for (int32_t u4 = lane; u4 < u4_n; u4 += Q4_WARP) {
        const uint4 pv = *q4_amd_as_global_u4(lo_row + (uint64_t) u4 * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3));
        const int4  x1 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3) + 4);
        dlo            = q4k_bp4_dp32(pv, x0, x1, dlo);
    }
    if ((K & 16) != 0 && lane == 0) {
        const uint2 pv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4_n << 3));
        dlo            = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, dlo);
        dlo            = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, dlo);
    }
    return q4_warp_sum_i32(it, dlo);
}

// Path C, Kernel 1: grid (Q4A_ROW_NB, t); work-group (b, t) lists the k rows of its share with the best midpoints.
template <int NT>
Q4_DEV void q4k_fitq_amd_bp4_top_seed1(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_amd_bp4_top_seed1: NT a multiple of 64");
    const int32_t rid = it.by();
    if (rid >= a.t_count || a.mm.w.data == nullptr || a.top_k < 1 || a.top_k > Q4A_ROW_K) {
        return;
    }
    const int32_t          N         = a.mm.w.n_out;
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(a.mm.w.data + a.mm.w.fitq[0].off_s_row);
    const int32_t * const  dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const float            xs        = a.x_scale[rid];
    const float            xsum_f    = (float) a.x_sum[rid];
    const int32_t          stride    = it.nbx() * NT;
    const int32_t          base      = it.bx() * NT + it.tid();
    uint64_t * const       red       = reinterpret_cast<uint64_t *>(lds);
    q4a_top * const        out       = a.top_lists + ((int64_t) rid * it.nbx() + it.bx()) * (Q4A_ROW_K + 1);
    uint64_t               p[8];
    Q4_UNROLL for (int j = 0; j < 8; ++j) {
        const int32_t i = base + j * stride;
        p[j]            = 0ull;
        if (i < N) {
            const float mid = (16.0f * (float) dh_row[i] - 120.5f * xsum_f) * (xs * q4_f16_to_f32(s_row_ptr[i]));
            if (isfinite(mid)) {
                p[j] = q4k_bp4_pack(mid, i);
            }
        }
    }
    for (int32_t r = 0; r < a.top_k; ++r) {
        uint64_t m = p[0];
        Q4_UNROLL for (int j = 1; j < 8; ++j) {
            m = p[j] > m ? p[j] : m;
        }
        const uint64_t best = q4k_bp4_block_max_u64<NT>(it, red, m);
        if (it.tid() == 0) {
            out[r].v  = 0.0f;
            out[r].id = best != 0ull ? q4k_bp4_row_of(best) : -1;
        }
        Q4_UNROLL for (int j = 0; j < 8; ++j) {
            if (best != 0ull && p[j] == best) {
                p[j] = 0ull;
            }
        }
    }
}

// Path C, Kernel 2: grid (t); the k best midpoints of the Q4A_ROW_NB lists are evaluated exactly, and the smallest
// of the k values is the row's threshold. Also zeroes the candidate count (ctrl->out_argmax), or sets it past
// top_cap when the row has fewer than k finite midpoints or a value that is not finite (top_fix: the whole row).
template <int NT>
Q4_DEV void q4k_fitq_amd_bp4_top_seed2(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT % 64 == 0 && NT * 8 >= Q4A_ROW_NB * Q4A_ROW_K, "q4k_fitq_amd_bp4_top_seed2: 8 entries a thread");
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr || a.top_k < 1 || a.top_k > Q4A_ROW_K) {
        return;
    }
    const int32_t            k         = a.top_k;
    const int32_t            K         = a.mm.w.n_in;
    const uint8_t * const    wbase     = a.mm.w.data;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[0];
    const uint16_t * const   s_row_ptr = reinterpret_cast<const uint16_t *>(wbase + d.off_s_row);
    const int32_t * const    dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const uint64_t           row_half  = (uint64_t) (K >> 1);
    const uint8_t * const    lo_base   = wbase + d.off_streams + (uint64_t) a.full_n_out * row_half;
    const int32_t * const    xq_row    = a.xq + (int64_t) rid * (K >> 2);
    const float              xs        = a.x_scale[rid];
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xsum_f    = (float) xsum_i;
    unsigned char *          lp        = lds;
    uint64_t * const         red       = q4_lds_take<uint64_t>(lp, (size_t) (NT / 16));
    int32_t * const          s_row     = q4_lds_take<int32_t>(lp, (size_t) Q4A_ROW_K);
    float * const            s_val     = q4_lds_take<float>(lp, (size_t) Q4A_ROW_K);
    const q4a_top * const    src       = a.top_lists + (int64_t) rid * Q4A_ROW_NB * (Q4A_ROW_K + 1);
    const int32_t            tot       = Q4A_ROW_NB * k;
    uint64_t                 p[8];
    Q4_UNROLL for (int j = 0; j < 8; ++j) {
        const int32_t idx = tid + j * NT;
        p[j]              = 0ull;
        if (idx < tot) {
            const int32_t b = idx / k;
            const int32_t r = src[(int64_t) b * (Q4A_ROW_K + 1) + (idx - b * k)].id;
            if (r >= 0) {
                const float mid = (16.0f * (float) dh_row[r] - 120.5f * xsum_f) * (xs * q4_f16_to_f32(s_row_ptr[r]));
                if (isfinite(mid)) {
                    p[j] = q4k_bp4_pack(mid, r);
                }
            }
        }
    }
    for (int32_t r = 0; r < k; ++r) {
        uint64_t m = p[0];
        Q4_UNROLL for (int j = 1; j < 8; ++j) {
            m = p[j] > m ? p[j] : m;
        }
        const uint64_t best = q4k_bp4_block_max_u64<NT>(it, red, m);
        if (tid == 0) {
            s_row[r] = best != 0ull ? q4k_bp4_row_of(best) : -1;
        }
        Q4_UNROLL for (int j = 0; j < 8; ++j) {
            if (best != 0ull && p[j] == best) {
                p[j] = 0ull;
            }
        }
    }
    q4_sync(it);
    constexpr int32_t nw  = NT / Q4_WARP;
    const int32_t     wid = tid / Q4_WARP;
    for (int32_t r = wid; r < k; r += nw) {
        const int32_t row = s_row[r];
        if (row < 0) {
            if (q4_lane(it) == 0) {
                s_val[r] = 0.0f;
            }
            continue;
        }
        const int32_t dlo = q4k_bp4_lo_dot(it, lo_base + (uint64_t) row * row_half, xq_row, K);
        if (q4_lane(it) == 0) {
            const int32_t exact_sum = (dh_row[row] << 4) + dlo - (xsum_i << 7);
            s_val[r]                = (float) exact_sum * (xs * q4_f16_to_f32(s_row_ptr[row]));
        }
    }
    q4_sync(it);
    if (tid == 0) {
        bool  whole  = false;
        float thresh = 3.402823466e+38f;
        for (int32_t r = 0; r < k; ++r) {
            if (s_row[r] < 0) {
                whole = true;
            } else if (!isfinite(s_val[r])) {
                whole = true;
                __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else if (s_val[r] < thresh) {
                thresh = s_val[r];
            }
        }
        a.ctrl->thresh[rid]     = thresh;
        a.ctrl->out_argmax[rid] = whole ? a.top_cap + 1 : 0;
    }
}

// Path C, Kernel 3: static grid (64, t) of 256 as Path B's stage 2, at the fixed threshold: every row whose upper
// bound reaches it is evaluated exactly, and kept (ctrl->out_argmax[t] counts them) when its value does.
Q4_DEV void q4k_fitq_amd_bp4_top_stage2(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.by();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr || a.ctrl->out_argmax[rid] > a.top_cap) {
        return;
    }
    const int32_t            N         = a.mm.w.n_out;
    const int32_t            K         = a.mm.w.n_in;
    const uint8_t * const    base      = a.mm.w.data;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[0];
    const uint16_t * const   s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t * const    dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const uint64_t           row_half  = (uint64_t) (K >> 1);
    const uint8_t * const    lo_base   = base + d.off_streams + (uint64_t) a.full_n_out * row_half;
    const int32_t * const    xq_row    = a.xq + (int64_t) rid * (K >> 2);
    const float              xs        = a.x_scale[rid];
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xsum_f    = (float) xsum_i;
    const float              rad_k     = a.max_lo_n2 * a.ctrl->x_norm2[rid];
    const float              thresh    = a.ctrl->thresh[rid];
    q4a_top * const          cand      = a.top_cand + (int64_t) rid * a.top_cap;

    const int32_t stride = 64 * 256;
    for (int32_t r0 = it.bx() * 256; r0 < N; r0 += stride) {
        const int32_t r    = r0 + tid;
        const bool    in_b = (r < N);
        int32_t       dh   = 0;
        float         sc   = 0.0f;
        bool          hit  = false;
        if (in_b) {
            dh              = dh_row[r];
            const float sr  = q4_f16_to_f32(s_row_ptr[r]);
            sc              = xs * sr;
            const float mid = (16.0f * (float) dh - 120.5f * xsum_f) * sc;
            const float rad = rad_k * fabsf(sc);
            const float ub  = mid + rad + 1e-3f * fabsf(mid) + 1e-3f * rad + 1e-4f;
            if (!isfinite(mid) || !isfinite(ub)) {
                __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                hit = (ub >= thresh);
            }
        }
        q4_mask_t mask = q4_ballot(it, hit);
        while (mask != 0) {
            const int src = __builtin_ctzll((uint64_t) mask);
            mask &= (mask - (q4_mask_t) 1);
            const int32_t r_s  = q4_shfl(it, r, src);
            const int32_t dh_s = q4_shfl(it, dh, src);
            const float   sc_s = q4_shfl(it, sc, src);
            const int32_t dlo  = q4k_bp4_lo_dot(it, lo_base + (uint64_t) r_s * row_half, xq_row, K);
            if (q4_lane(it) == 0) {
                const int32_t exact_sum = (dh_s << 4) + dlo - (xsum_i << 7);
                const float   val       = (float) exact_sum * sc_s;
                if (!isfinite(val)) {
                    __hip_atomic_fetch_or(&a.ctrl->non_finite[rid], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                } else if (val >= thresh) {
                    const int32_t at =
                        __hip_atomic_fetch_add(&a.ctrl->out_argmax[rid], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    if (at < a.top_cap) {
                        cand[at].v  = val;
                        cand[at].id = r_s;
                    }
                }
            }
        }
    }
}

// Path C, Kernel 4: static grid (64, t) of 256. When any row of the step holds a value that is not finite, every row
// gets its whole exact logits row (the host reads the rows then); else a row whose candidates overflowed does. The
// values are written over dot_hi in place: each row's dot_hi is read by its own lane before its value is written.
Q4_DEV void q4k_fitq_amd_bp4_top_fix(const q4_item & it, const q4a_fitq_amd_bp4 & a) {
    const int32_t rid = it.by();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    bool any_nf = false;
    for (int32_t t = 0; t < a.t_count; ++t) {
        any_nf = any_nf || a.ctrl->non_finite[t] != 0u;
    }
    if (!any_nf && a.ctrl->out_argmax[rid] <= a.top_cap) {
        return;
    }
    const int32_t            N         = a.mm.w.n_out;
    const int32_t            K         = a.mm.w.n_in;
    const uint8_t * const    base      = a.mm.w.data;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[0];
    const uint16_t * const   s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t * const    dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const uint64_t           row_half  = (uint64_t) (K >> 1);
    const uint8_t * const    lo_base   = base + d.off_streams + (uint64_t) a.full_n_out * row_half;
    const int32_t * const    xq_row    = a.xq + (int64_t) rid * (K >> 2);
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xs        = a.x_scale[rid];

    const int32_t stride = 64 * 256;
    for (int32_t r0 = it.bx() * 256; r0 < N; r0 += stride) {
        const int32_t r    = r0 + tid;
        const bool    in_b = (r < N);
        const int32_t dh   = in_b ? dh_row[r] : 0;
        const float   sr   = in_b ? q4_f16_to_f32(s_row_ptr[r]) : 0.0f;
        q4_mask_t     mask = q4_ballot(it, in_b);
        while (mask != 0) {
            const int src = __builtin_ctzll((uint64_t) mask);
            mask &= (mask - (q4_mask_t) 1);
            const int32_t r_s  = q4_shfl(it, r, src);
            const int32_t dh_s = q4_shfl(it, dh, src);
            const float   sr_s = q4_shfl(it, sr, src);
            const int32_t dlo  = q4k_bp4_lo_dot(it, lo_base + (uint64_t) r_s * row_half, xq_row, K);
            if (q4_lane(it) == 0) {
                const int32_t sum = (dh_s << 4) + dlo - (xsum_i << 7);
                const float   val = (float) sum * (xs * sr_s);
                q4k_fitq_store_epi(a.mm, r_s, a.t_off + rid, val);
            }
        }
    }
}

// Path C, Kernel 5: grid (Q4A_ROW_NB, t); work-group (b, t) writes the top k of its share of row t's candidates (or
// of its whole logits row, after top_fix) in row_top's stage-1 layout, then row_top's stage 2 merges the lists. The
// pick follows (value descending, row ascending) with -0 equal to +0, the order of row_top (q4k_top_before).
template <int NT>
Q4_DEV void q4k_fitq_amd_bp4_top_pick(const q4_item & it, unsigned char * lds, const q4a_fitq_amd_bp4 & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_amd_bp4_top_pick: NT a multiple of 64");
    const int32_t rid = it.by();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.top_k < 1 || a.top_k > Q4A_ROW_K) {
        return;
    }
    const bool            nf     = a.ctrl->non_finite[rid] != 0u;
    const int32_t         cnt    = a.ctrl->out_argmax[rid];
    const bool            whole  = cnt > a.top_cap;
    const int32_t         n      = nf ? 0 : (whole ? a.mm.w.n_out : cnt);
    const float * const   y_row  = a.mm.y + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const q4a_top * const cand   = a.top_cand + (int64_t) rid * a.top_cap;
    const int32_t         stride = it.nbx() * NT;
    const int32_t         base   = it.bx() * NT + tid;
    uint64_t * const      red    = reinterpret_cast<uint64_t *>(lds);
    q4a_top * const       out    = a.top_lists + ((int64_t) rid * it.nbx() + it.bx()) * (Q4A_ROW_K + 1);
    uint64_t              p[8];
    float                 v[8];
    int32_t               id[8];
    Q4_UNROLL for (int j = 0; j < 8; ++j) {
        const int32_t i = base + j * stride;
        p[j]            = 0ull;
        v[j]            = 0.0f;
        id[j]           = -1;
        if (i < n) {
            if (whole) {
                v[j]  = y_row[i];
                id[j] = i;
            } else {
                v[j]  = cand[i].v;
                id[j] = cand[i].id;
            }
            p[j] = q4k_bp4_pack(v[j], id[j]);
        }
    }
    for (int32_t r = 0; r < a.top_k; ++r) {
        uint64_t m = p[0];
        Q4_UNROLL for (int j = 1; j < 8; ++j) {
            m = p[j] > m ? p[j] : m;
        }
        const uint64_t best = q4k_bp4_block_max_u64<NT>(it, red, m);
        if (best == 0ull) {
            if (tid == 0) {
                out[r].v  = 0.0f;
                out[r].id = -1;
            }
        } else {
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                if (p[j] == best) {
                    out[r].v  = v[j];
                    out[r].id = id[j];
                    p[j]      = 0ull;
                }
            }
        }
    }
    if (tid == 0) {
        out[Q4A_ROW_K].v  = nf ? 1.0f : 0.0f;
        out[Q4A_ROW_K].id = 0;
    }
}

#endif  // Q4_GPU_HIP && !Q4_GPU_EMU
