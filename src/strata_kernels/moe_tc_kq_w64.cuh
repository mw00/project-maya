// moe_tc_kq_w64.cuh - Spec K7-2: Blackwell sm_120 (sm_80+) O(1) tile-split Swap-AB INT8 Tensor Core
// grouped MoE for K-quant experts (Q4_K=12, Q5_K=13, Q6_K=14) at wide verify / batch windows (T=16..64).
//
// Design:
//   1. `moe_tc_kq_build_tiles_kernel`: 1-CTA deterministic prefix sum over active groups [0..n_groups),
//      splitting each group into BN=16 token tiles into scratch-resident `tile_desc[]` (and optional
//      compact `cold_grp_idx[]` for hot/cold modes; 0 extra VRAM, 0 global atomics, 100% CUDA-Graph safe).
//   2. `moe_tc_kq_gu_kernel<TG>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      32 gate + 32 up rows x <=16 tokens per tile (mma.m16n8k32 for Q4_K/Q5_K, m16n8k16 for Q6_K),
//      using 128-bit L2-coherent cp.async.cg weight staging (double-buffered for Q4_K/Q5_K),
//      0-bank-conflict XOR-swizzled s_xq4 + half2 s_dx, skipping the 2nd N-tile when r_cnt <= 8,
//      followed by union-shared SMEM SwiGLU + Q8_1 quantization written directly to `hq`.
//   3. `moe_tc_kq_down_kernel<TD>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      64 output rows x <=16 tokens per tile with 128-bit cp.async.cg staging (aligned 224 B slabs
//      for Q6_K with exact blob-edge fixup), XOR-swizzled s_xq4 + half2 s_dx, and coalesced float4
//      union-SMEM epilogue (lock-free, 0 atomicAdd, <=19 KiB SMEM, 0-ULP bitwise exact to base spec).
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)

#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/kqp_parallel.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kW64TcBN = 16;
constexpr int kW64TcExactBN = 8;
constexpr int kW64TcQ2K = 10;
constexpr int kW64TcQ3K = 11;
constexpr int kW64TcQ4K = 12;
constexpr int kW64TcQ5K = 13;
constexpr int kW64TcQ6K = 14;
constexpr int kW64TcIQ4XS = 23;
constexpr int kW64TcQ2_0 = 42;

__device__ __forceinline__ uint32_t w64_tc_fold3(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t w64_tc_fold2(uint32_t lo4, uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

__device__ __forceinline__ uint32_t w64_tc_q2_0_byte(uint32_t byte_val) {
    const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, byte_val);
    const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, byte_val >> 2);
    return __byte_perm(qe, qo, 0x5140u);
}

__device__ __forceinline__ float w64_tc_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t w64_tc_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ void w64_tc_decode_k4_sc(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void w64_tc_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void w64_tc_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_bytes() {
    if constexpr (GTYPE == kW64TcQ2K) return 84;
    else if constexpr (GTYPE == kW64TcQ3K) return 110;
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else if constexpr (GTYPE == kW64TcIQ4XS) return 136;
    else if constexpr (GTYPE == kW64TcQ2_0) return 72;   // 4 x 18 B Q2_0 blocks = 256 weights
    else return 210;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_stride() {
    if constexpr (GTYPE == kW64TcQ2K) return 96;        // 6 x 16 B aligned slab covering 4-byte-aligned 84 B Q2_K
    else if constexpr (GTYPE == kW64TcQ3K) return 128;  // 8 x 16 B aligned slab covering 2-byte-aligned 110 B Q3_K
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else if constexpr (GTYPE == kW64TcIQ4XS) return 144; // 9 x 16 B aligned slab covering 8-byte-aligned 136 B IQ4_XS
    else if constexpr (GTYPE == kW64TcQ2_0) return 80;   // 5 x 16 B aligned slab covering 8-byte-aligned 72 B (4xQ2_0)
    else return 224;   // 14 x 16 B aligned cp.async.cg slab covering any 2-byte-aligned 210 B Q6_K superblock
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool w64_tc_is_unaligned() {
    return (w64_tc_sb_bytes<GTYPE>() & 15) != 0;
}

// Stage 0: 1-CTA O(1) deterministic tile & compact cold-group descriptor builder (0 atomics, 0 extra VRAM).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
// Safety contract (Phase 2C):
//   - max_tiles is always sized to cap_entries so lowering min_cnt (e.g., 256 groups of 2 at T=64) never overflows.
//   - Every packed field (r_start < 4096, g < 4096, r_cnt in 1..16) and tot <= max_tiles is checked.
//   - On any overflow, overflow_flag_[0] is set and total_ntiles_[0] is zeroed (never silently truncated).
// When `total_ncold_` and `cold_grp_idx_` are non-null (hot/cold modes), also emits compact cold group
// indices [0..total_ncold_[0]) for groups with 0 < cnt < min_cnt.
__global__ void __launch_bounds__(512) moe_tc_kq_build_tiles_kernel(
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    int32_t* total_ntiles_,
    uint32_t* tile_desc_,
    int32_t* total_ncold_,
    int32_t* cold_grp_idx_,
    int32_t* overflow_flag_,
    int max_groups,
    int max_tiles,
    int min_cnt,
    int tile_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    int32_t* STRATA_PDL_RESTRICT total_ntiles = total_ntiles_;
    uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    int32_t* STRATA_PDL_RESTRICT total_ncold = total_ncold_;
    int32_t* STRATA_PDL_RESTRICT cold_grp_idx = cold_grp_idx_;
    int32_t* STRATA_PDL_RESTRICT overflow_flag = overflow_flag_;

    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_cold_sum[16];
    __shared__ int32_t s_ovf;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_ovf = 0;

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    const bool ng_ovf = (ng > max_groups) || (ng > 1024);
    if (ng > max_groups) ng = max_groups;
    if (ng > 1024) ng = 1024;

    const int ng0 = (ng > 512) ? 512 : ng;
    int r0 = 0, cnt = 0, nt = 0, is_cold = 0;
    int field_ovf = (tid == 0 && ng_ovf) ? 1 : 0;
    if (tid < ng0) {
        r0 = grp_start[tid];
        const int r1 = grp_start[tid + 1];
        cnt = (r1 > r0) ? (r1 - r0) : 0;
        if (cnt >= min_cnt) {
            nt = (cnt + tile_n - 1) / tile_n;
            if (r0 < 0 || r1 > 4096 || tid >= 4096) field_ovf = 1;
        } else if (cnt > 0) {
            is_cold = 1;
        }
    }
    int r0_hi = 0, cnt_hi = 0, nt_hi = 0, is_cold_hi = 0;
    const int gid_hi = tid + 512;
    if (gid_hi < ng) {
        r0_hi = grp_start[gid_hi];
        const int r1_hi = grp_start[gid_hi + 1];
        cnt_hi = (r1_hi > r0_hi) ? (r1_hi - r0_hi) : 0;
        if (cnt_hi >= min_cnt) {
            nt_hi = (cnt_hi + tile_n - 1) / tile_n;
            if (r0_hi < 0 || r1_hi > 4096 || gid_hi >= 4096) field_ovf = 1;
        } else if (cnt_hi > 0) {
            is_cold_hi = 1;
        }
    }
    if (field_ovf) atomicExch(&s_ovf, 1);

    // Pass 0: groups [0..min(ng, 512))
    int val = nt;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        if (lane >= s) val += y;
    }
    if (lane == 31) s_warp_sum[warp] = val;

    int cval = is_cold;
    if (cold_grp_idx != nullptr) {
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, cval, s);
            if (lane >= s) cval += y;
        }
        if (lane == 31) s_cold_sum[warp] = cval;
    }
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            if (lane >= s) wv += y;
        }
        if (lane < 16) s_warp_sum[lane] = wv;

        if (cold_grp_idx != nullptr) {
            int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                if (lane >= s) cw += y;
            }
            if (lane < 16) s_cold_sum[lane] = cw;
        }
    }
    __syncthreads();

    const int base0 = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl0 = base0 + val - nt;
    const int tot0 = s_warp_sum[15];
    const int cbase0 = (cold_grp_idx != nullptr && warp > 0) ? s_cold_sum[warp - 1] : 0;
    const int ctot0 = (cold_grp_idx != nullptr) ? s_cold_sum[15] : 0;

    // Pass 1 (only when ng > 512, e.g. synthetic W=128 >512 groups)
    int excl1 = tot0;
    int cbase1 = ctot0;
    int cval_hi = 0;
    int tot_all = tot0;
    int ctot_all = ctot0;
    if (ng > 512) {
        __syncthreads();
        int val1 = nt_hi;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, val1, s);
            if (lane >= s) val1 += y;
        }
        if (lane == 31) s_warp_sum[warp] = val1;
        cval_hi = is_cold_hi;
        if (cold_grp_idx != nullptr) {
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cval_hi, s);
                if (lane >= s) cval_hi += y;
            }
            if (lane == 31) s_cold_sum[warp] = cval_hi;
        }
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
                if (lane >= s) wv += y;
            }
            if (lane < 16) s_warp_sum[lane] = wv;
            if (cold_grp_idx != nullptr) {
                int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                    if (lane >= s) cw += y;
                }
                if (lane < 16) s_cold_sum[lane] = cw;
            }
        }
        __syncthreads();
        const int base1 = (warp > 0) ? s_warp_sum[warp - 1] : 0;
        excl1 = tot0 + base1 + val1 - nt_hi;
        tot_all = tot0 + s_warp_sum[15];
        cbase1 = ctot0 + ((cold_grp_idx != nullptr && warp > 0) ? s_cold_sum[warp - 1] : 0);
        ctot_all = ctot0 + ((cold_grp_idx != nullptr) ? s_cold_sum[15] : 0);
    }

    const int ovf = s_ovf | ((tot_all > max_tiles) ? 1 : 0);
    if (tid == 511) {
        if (overflow_flag != nullptr) overflow_flag[0] = ovf;
        total_ntiles[0] = ovf ? 0 : tot_all;
        if (total_ncold != nullptr) {
            total_ncold[0] = ovf ? 0 : ctot_all;
        }
    }
    if (!ovf && tid < ng0) {
        for (int lt = 0; lt < nt; ++lt) {
            const int dst_t = excl0 + lt;
            const int rs = r0 + lt * tile_n;
            const int rc = min(tile_n, cnt - lt * tile_n);
            if (dst_t < max_tiles && rs >= 0 && rs < 4096 && rc >= 1 && rc <= tile_n) {
                tile_desc[dst_t] = ((uint32_t) tid << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold != 0) {
            const int dst_c = cbase0 + cval - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = tid;
        }
    }
    if (!ovf && gid_hi < ng) {
        for (int lt = 0; lt < nt_hi; ++lt) {
            const int dst_t = excl1 + lt;
            const int rs = r0_hi + lt * tile_n;
            const int rc = min(tile_n, cnt_hi - lt * tile_n);
            if (dst_t < max_tiles && rs >= 0 && rs < 4096 && rc >= 1 && rc <= tile_n) {
                tile_desc[dst_t] = ((uint32_t) gid_hi << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold_hi != 0) {
            const int dst_c = cbase1 + cval_hi - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = gid_hi;
        }
    }
#else
    (void) grp_start_; (void) n_groups_; (void) total_ntiles_; (void) tile_desc_;
    (void) total_ncold_; (void) cold_grp_idx_; (void) overflow_flag_;
    (void) max_groups; (void) max_tiles; (void) min_cnt; (void) tile_n;
    __trap();
#endif
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// Uses 0-bank-conflict XOR-swizzled s_xq32 + transposed half2 s_dx[8][16] + transposed float2 s_xs[8*16].
// Exact 0-ULP FMA accumulation order vs base Swap-AB INT8 TC spec.
template <int GTYPE>
__device__ __forceinline__ void w64_tc_mma_sb(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (*s_dx)[kW64TcBN], const float* s_xs,
    const int32_t* s_xhalf,
    int g, int tig, int r_cnt,
    float (&acc)[2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const bool has_nt1 = (r_cnt > 8);
    if constexpr (GTYPE == kW64TcQ2K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 80);
        const float m0_all = w64_tc_smem_fp16_b2(blk0 + 82);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 80);
        const float m1_all = w64_tc_smem_fp16_b2(blk1 + 82);
        const uint8_t* sc0_p = blk0;
        const uint8_t* sc1_p = blk1;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t c0_lo = sc0_p[2 * b + 0], c0_hi = sc0_p[2 * b + 1];
                const uint8_t c1_lo = sc1_p[2 * b + 0], c1_hi = sc1_p[2 * b + 1];
                const uint32_t a0 = w64_tc_fold2(raw0_lo >> shift, c0_lo);
                const uint32_t a2 = w64_tc_fold2(raw0_hi >> shift, c0_hi);
                const uint32_t a1 = w64_tc_fold2(raw1_lo >> shift, c1_lo);
                const uint32_t a3 = w64_tc_fold2(raw1_hi >> shift, c1_hi);
                const int m0_lo = (int) (c0_lo >> 4), m0_hi = (int) (c0_hi >> 4);
                const int m1_lo = (int) (c1_lo >> 4), m1_hi = (int) (c1_hi >> 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const int u0_x = s_xhalf[(b * 2 + 0) * kW64TcBN + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * kW64TcBN + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * kW64TcBN + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * kW64TcBN + t0 + 1];
                    acc[0][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[0][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[0][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[0][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const int u0_x = s_xhalf[(b * 2 + 0) * kW64TcBN + t0];
                    const int u1_x = s_xhalf[(b * 2 + 1) * kW64TcBN + t0];
                    const int u0_y = s_xhalf[(b * 2 + 0) * kW64TcBN + t0 + 1];
                    const int u1_y = s_xhalf[(b * 2 + 1) * kW64TcBN + t0 + 1];
                    acc[1][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (m0_lo * u0_x + m0_hi * u1_x));
                    acc[1][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (m0_lo * u0_y + m0_hi * u1_y));
                    acc[1][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (m1_lo * u0_x + m1_hi * u1_x));
                    acc[1][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (m1_lo * u0_y + m1_hi * u1_y));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ3K) {
        const float d0_all = -w64_tc_smem_fp16_b2(blk0 + 108);
        const float d1_all = -w64_tc_smem_fp16_b2(blk1 + 108);
        const uint8_t* sc0_p = blk0 + 96;
        const uint8_t* sc1_p = blk1 + 96;
        const uint32_t hm0_lo = w64_tc_smem_ld32_b2(blk0 + tig * 4);
        const uint32_t hm0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + tig * 4);
        const uint32_t hm1_lo = w64_tc_smem_ld32_b2(blk1 + tig * 4);
        const uint32_t hm1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + tig * 4);
        const uint8_t* qs0_p = blk0 + 32;
        const uint8_t* qs1_p = blk1 + 32;
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(qs0_p + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(qs0_p + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(qs1_p + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(qs1_p + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s0_lo = q3_k_scale_at(sc0_p, 2 * b + 0);
                const int s0_hi = q3_k_scale_at(sc0_p, 2 * b + 1);
                const int s1_lo = q3_k_scale_at(sc1_p, 2 * b + 0);
                const int s1_hi = q3_k_scale_at(sc1_p, 2 * b + 1);
                const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                const uint32_t a0 = w64_tc_fold3(r0_lo, s0_lo);
                const uint32_t a2 = w64_tc_fold3(r0_hi, s0_hi);
                const uint32_t a1 = w64_tc_fold3(r1_lo, s1_lo);
                const uint32_t a3 = w64_tc_fold3(r1_hi, s1_hi);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcIQ4XS) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0);
        const float d1_all = w64_tc_smem_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 8;
        const uint8_t* qs1_p = blk1 + 8;
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const int ls0 = ((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4);
            const int ls1 = ((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4);
            const float dl0 = d0_all * (float) (ls0 - 32);
            const float dl1 = d1_all * (float) (ls1 - 32);
            const uint32_t raw0 = w64_tc_smem_ld32_b2(qs0_p + 16 * b + tig * 4);
            const uint32_t raw1 = w64_tc_smem_ld32_b2(qs1_p + 16 * b + tig * 4);
            const int2 v0 = get_int_from_table_16((int) raw0, kvalues_iq4nl);
            const int2 v1 = get_int_from_table_16((int) raw1, kvalues_iq4nl);
            const uint32_t a0 = (uint32_t) v0.x, a2 = (uint32_t) v0.y;
            const uint32_t a1 = (uint32_t) v1.x, a3 = (uint32_t) v1.y;
            const int bs = b ^ g;

            {
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = 2 * tig;
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                acc[0][0] = fmaf(dl0 * dx01.x, (float) d[0], acc[0][0]);
                acc[0][1] = fmaf(dl0 * dx01.y, (float) d[1], acc[0][1]);
                acc[0][2] = fmaf(dl1 * dx01.x, (float) d[2], acc[0][2]);
                acc[0][3] = fmaf(dl1 * dx01.y, (float) d[3], acc[0][3]);
            }
            if (has_nt1) {
                const int tg = 8 + g;
                const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = 8 + 2 * tig;
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                acc[1][0] = fmaf(dl0 * dx01.x, (float) d[0], acc[1][0]);
                acc[1][1] = fmaf(dl0 * dx01.y, (float) d[1], acc[1][1]);
                acc[1][2] = fmaf(dl1 * dx01.x, (float) d[2], acc[1][2]);
                acc[1][3] = fmaf(dl1 * dx01.y, (float) d[3], acc[1][3]);
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2_0) {
#pragma unroll 1
        for (int q2b = 0; q2b < 4; ++q2b) {
            const uint8_t* p0 = blk0 + 18 * q2b;
            const uint8_t* p1 = blk1 + 18 * q2b;
            const float d0_all = w64_tc_smem_fp16_b2(p0);
            const float d1_all = w64_tc_smem_fp16_b2(p1);
#pragma unroll
            for (int half32 = 0; half32 < 2; ++half32) {
                const int b = 2 * q2b + half32;
                const uint8_t* qs0_p = p0 + 2 + 8 * half32;
                const uint8_t* qs1_p = p1 + 2 + 8 * half32;
                const uint32_t a0 = w64_tc_q2_0_byte((uint32_t) qs0_p[tig]);
                const uint32_t a2 = w64_tc_q2_0_byte((uint32_t) qs0_p[4 + tig]);
                const uint32_t a1 = w64_tc_q2_0_byte((uint32_t) qs1_p[tig]);
                const uint32_t a3 = w64_tc_q2_0_byte((uint32_t) qs1_p[4 + tig]);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[0][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[0][0]);
                    acc[0][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[0][1]);
                    acc[0][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[0][2]);
                    acc[0][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[0][3]);
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    acc[1][0] = fmaf(d0_all * dx01.x, (float) d[0], acc[1][0]);
                    acc[1][1] = fmaf(d0_all * dx01.y, (float) d[1], acc[1][1]);
                    acc[1][2] = fmaf(d1_all * dx01.x, (float) d[2], acc[1][2]);
                    acc[1][3] = fmaf(d1_all * dx01.y, (float) d[3], acc[1][3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ4K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint8_t* qs0_p = blk0 + 16;
        const uint8_t* qs1_p = blk1 + 16;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t a0 = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a2 = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t a1 = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t a3 = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ5K) {
        const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
        const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
        const float d0_all = __low2float(dm0), m0_all = __high2float(dm0);
        const float d1_all = __low2float(dm1), m1_all = __high2float(dm1);
        const uint8_t* sc0_p = blk0 + 4;
        const uint8_t* sc1_p = blk1 + 4;
        const uint32_t qh0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4);
        const uint32_t qh0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 32 + tig * 4);
        const uint32_t qh1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4);
        const uint32_t qh1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 32 + tig * 4);
        const uint8_t* qs0_p = blk0 + 48;
        const uint8_t* qs1_p = blk1 + 48;
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + tig * 4);
            const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(qs0_p + 32 * j + 16 + tig * 4);
            const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + tig * 4);
            const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(qs1_p + 32 * j + 16 + tig * 4);
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const int b = 2 * j + hi;
                float s0, mn0, s1, mn1;
                w64_tc_decode_k4_sc(sc0_p, b, s0, mn0);
                w64_tc_decode_k4_sc(sc1_p, b, s1, mn1);
                const float ds0 = d0_all * s0, ms0 = m0_all * mn0;
                const float ds1 = d1_all * s1, ms1 = m1_all * mn1;

                const uint32_t q4_0l = (hi == 0) ? (raw0_lo & 0x0F0F0F0Fu) : ((raw0_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_0h = (hi == 0) ? (raw0_hi & 0x0F0F0F0Fu) : ((raw0_hi >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1l = (hi == 0) ? (raw1_lo & 0x0F0F0F0Fu) : ((raw1_lo >> 4) & 0x0F0F0F0Fu);
                const uint32_t q4_1h = (hi == 0) ? (raw1_hi & 0x0F0F0F0Fu) : ((raw1_hi >> 4) & 0x0F0F0F0Fu);

                const uint32_t a0 = q4_0l | (((qh0_lo >> b) & 0x01010101u) << 4);
                const uint32_t a2 = q4_0h | (((qh0_hi >> b) & 0x01010101u) << 4);
                const uint32_t a1 = q4_1l | (((qh1_lo >> b) & 0x01010101u) << 4);
                const uint32_t a3 = q4_1h | (((qh1_hi >> b) & 0x01010101u) << 4);
                const int bs = b ^ g;

                {
                    const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[0][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[0][0]));
                    acc[0][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[0][1]));
                    acc[0][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[0][2]));
                    acc[0][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[0][3]));
                }
                if (has_nt1) {
                    const int tg = 8 + g;
                    const uint32_t b0 = s_xq32[(tg * 16 + bs) * 4 + tig];
                    const uint32_t b1 = s_xq32[(tg * 16 + 8 + bs) * 4 + tig];
                    int32_t d[4] = {0, 0, 0, 0};
                    w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                    const int t0 = 8 + 2 * tig;
                    const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                    const float2 xs01 = *reinterpret_cast<const float2*>(&s_xs[b * kW64TcBN + t0]);
                    acc[1][0] = fmaf(ds0 * dx01.x, (float) d[0], fmaf(-ms0, xs01.x, acc[1][0]));
                    acc[1][1] = fmaf(ds0 * dx01.y, (float) d[1], fmaf(-ms0, xs01.y, acc[1][1]));
                    acc[1][2] = fmaf(ds1 * dx01.x, (float) d[2], fmaf(-ms1, xs01.x, acc[1][2]));
                    acc[1][3] = fmaf(ds1 * dx01.y, (float) d[3], fmaf(-ms1, xs01.y, acc[1][3]));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ6K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
        const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
        const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
#pragma unroll 1
            for (int half16 = 0; half16 < 2; ++half16) {
                const int l0 = half16 * 16;
                const uint32_t qh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t qh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4);
                const uint32_t ql0_a = w64_tc_smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4);
                const uint32_t ql0_b = w64_tc_smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4);
                const uint32_t ql1_a = w64_tc_smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4);
                const uint32_t ql1_b = w64_tc_smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4);
#pragma unroll
                for (int qid = 0; qid < 4; ++qid) {
                    const int b32 = 4 * n + qid;
                    const int sub = 2 * b32 + half16;
                    const float dw0 = d0_all * (float) sc0_p[sub];
                    const float dw1 = d1_all * (float) sc1_p[sub];

                    const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                    const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                    const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                    const int col = (half16 << 3) | (b32 ^ g);

                    {
                        const uint32_t b0 = s_xq32[(g * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[0][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[0][0]);
                        acc[0][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[0][1]);
                        acc[0][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[0][2]);
                        acc[0][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[0][3]);
                    }
                    if (has_nt1) {
                        const int tg = 8 + g;
                        const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                        int32_t d[4] = {0, 0, 0, 0};
                        w64_tc_mma_m16n8k16(d, a0, a1, b0);
                        const int t0 = 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b32][t0]));
                        acc[1][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[1][0]);
                        acc[1][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[1][1]);
                        acc[1][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[1][2]);
                        acc[1][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[1][3]);
                    }
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xs; (void) s_xhalf;
    (void) g; (void) tig; (void) r_cnt; (void) acc;
#endif
}

// 128-bit L2-coherent cp.async.cg weight stager for 64 rows (32 rows each from base0/base1 when split, or 64 from base0)
// x 1 K-quant super-block into SMEM `s_w[64][SB_STRIDE]`.
template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_cpasync_w64(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    constexpr bool kUnaligned = w64_tc_is_unaligned<GTYPE>();
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;          // 0..7
    const int hl = tid & 15;          // 0..15
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            if constexpr (kUnaligned) {
                const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(s_w + (size_t) sr * SB_S + (size_t) hl * 16u);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base0; (void) w_base1; (void) row_bytes; (void) kb; (void) tid;
    (void) blob_lo; (void) blob_hi;
#endif
}

template <int GTYPE, bool SPLIT_HALF>
__device__ __forceinline__ void w64_tc_edge_fixup(
    uint8_t* s_w, const uint8_t* w_base0, const uint8_t* w_base1, size_t row_bytes, int kb, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const size_t k_off = (size_t) kb * (size_t) SB_B;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
        const uint8_t* base = (!SPLIT_HALF || hw < 4) ? w_base0 : w_base1;
        const int r0 = (!SPLIT_HALF || hw < 4) ? (hw * 8) : ((hw - 4) * 8);
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const int sr = hw * 8 + i;
            const uintptr_t raw = reinterpret_cast<uintptr_t>(base) + (size_t) (r0 + i) * row_bytes + k_off;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) sr * SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Stage 1: Fused GU + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens per tile, 128 threads/CTA).
// Double-buffers weights via cp.async.cg for Q4_K/Q5_K (23.4/27.5 KiB SMEM); single-buffers Q6_K (18.8 KiB SMEM).
template <int TG>
__global__ void __launch_bounds__(128, (TG == kW64TcQ6K) ? 4 : 3) moe_tc_kq_gu_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TG>();
    constexpr int WBUFS = (TG == kW64TcQ6K) ? 1 : 2;
    constexpr bool kNeedXs = (TG == kW64TcQ4K || TG == kW64TcQ5K);
    constexpr bool kNeedHalfXs = (TG == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[WBUFS][64 * SB_S];
        struct {
            float gate[kW64TcBN][32];
            float up[kW64TcBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcBN) : 1];
    __shared__ int32_t s_tok[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);   // n_ff / 32
    const int n_sb = (int) (L.n_embd >> 8);    // n_embd / 256
    const int nb_x = (int) (L.n_embd >> 5);    // n_embd / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        if constexpr (WBUFS == 2) {
            w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, 0, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
                                   ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_gate) + (size_t) 32 * row_bytes + 16u > blob_hi) ||
                                    (reinterpret_cast<uintptr_t>(w_up) + (size_t) 32 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            const int cur = (WBUFS == 2) ? (kb & 1) : 0;
            if constexpr (WBUFS == 1) {
                w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load <=16 tokens x 8 Q8_1 blocks into XOR-swizzled s_xq4 + half2 s_dx + s_xs / s_xhalf (1 thread = 1 Q8_1 block!)
            const int tk = tid >> 3;    // 0..15
            const int b8 = tid & 7;     // 0..7
            const int bs = b8 ^ (tk & 7);
            const int tok = s_tok[tk];
            if (tok >= 0) {
                const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                const __half dh = __low2half(xb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(xb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if constexpr (WBUFS == 2) {
                if (kb + 1 < n_sb) {
                    w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kb + 1, tid, blob_lo, blob_hi);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            w64_tc_mma_sb<TG>(u.sw[cur] + (size_t) wr0 * SB_S + o0, u.sw[cur] + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Write 32 gate + 32 up rows into union-shared u.epi (u.sw is dead after K loop)
        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0][0]; dst_mat[t0][lr1] = acc[0][2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[0][1]; dst_mat[t1][lr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { dst_mat[8 + t0][lr0] = acc[1][0]; dst_mat[8 + t0][lr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { dst_mat[8 + t1][lr0] = acc[1][1]; dst_mat[8 + t1][lr1] = acc[1][3]; }
        }
        __syncthreads();

        // Fused SwiGLU + Q8_1 quantization via shared q8_1_store (#606 finite guard, exact ds.y = sum(hv)):
        // 1 warp = 32 lanes = 1 exact block_q8_1!
        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Stage 2: Lock-free Swap-AB INT8 TC Down projection (64 output rows x <=16 tokens per tile, 128 threads/CTA).
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TD>();
    constexpr bool kNeedXs = (TD == kW64TcQ4K || TD == kW64TcQ5K);
    constexpr bool kNeedHalfXs = (TD == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[64 * SB_S];
        alignas(16) float sout[kW64TcBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcBN];
    __shared__ alignas(16) float s_xs[kNeedXs ? (8 * kW64TcBN) : 1];
    __shared__ alignas(16) int32_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcBN) : 1];
    __shared__ int32_t s_dst[kW64TcBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int n_sb = (int) (L.n_ff >> 8);        // n_ff / 256
    const int nb_h = (int) (L.n_ff >> 5);        // n_ff / 32
    const size_t row_bytes = (size_t) n_sb * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
                                   ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
                                    (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int kb = 0; kb < n_sb; ++kb) {
            w64_tc_cpasync_w64<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            const int tk = tid >> 3;
            const int b8 = tid & 7;
            const int bs = b8 ^ (tk & 7);
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                const __half dh = __low2half(hb->ds);
                s_dx[b8][tk] = dh;
                const uint32_t* src_q = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = src_q[0], w1 = src_q[1], w2 = src_q[2], w3 = src_q[3];
                const uint32_t w4 = src_q[4], w5 = src_q[5], w6 = src_q[6], w7 = src_q[7];
                s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                if constexpr (kNeedXs) {
                    int qsum = __dp4a(0x01010101, (int) w0, 0);
                    qsum = __dp4a(0x01010101, (int) w1, qsum);
                    qsum = __dp4a(0x01010101, (int) w2, qsum);
                    qsum = __dp4a(0x01010101, (int) w3, qsum);
                    qsum = __dp4a(0x01010101, (int) w4, qsum);
                    qsum = __dp4a(0x01010101, (int) w5, qsum);
                    qsum = __dp4a(0x01010101, (int) w6, qsum);
                    qsum = __dp4a(0x01010101, (int) w7, qsum);
                    s_xs[b8 * kW64TcBN + tk] = __half2float(dh) * (float) qsum;
                } else if constexpr (kNeedHalfXs) {
                    int u0 = __dp4a(0x01010101, (int) w0, 0);
                    u0 = __dp4a(0x01010101, (int) w1, u0);
                    u0 = __dp4a(0x01010101, (int) w2, u0);
                    u0 = __dp4a(0x01010101, (int) w3, u0);
                    int u1 = __dp4a(0x01010101, (int) w4, 0);
                    u1 = __dp4a(0x01010101, (int) w5, u1);
                    u1 = __dp4a(0x01010101, (int) w6, u1);
                    u1 = __dp4a(0x01010101, (int) w7, u1);
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = u0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = u1;
                }
            } else {
                s_dx[b8][tk] = __ushort_as_half(0u);
                if constexpr (kNeedXs) s_xs[b8 * kW64TcBN + tk] = 0.0f;
                if constexpr (kNeedHalfXs) {
                    s_xhalf[(b8 * 2 + 0) * kW64TcBN + tk] = 0;
                    s_xhalf[(b8 * 2 + 1) * kW64TcBN + tk] = 0;
                }
                s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == n_sb - 1), 0)) {
                    w64_tc_edge_fixup<TD, false>(u.sw, w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            w64_tc_mma_sb<TD>(u.sw + (size_t) wr0 * SB_S + o0, u.sw + (size_t) wr1 * SB_S + o1,
                              s_xq32, s_dx, s_xs, s_xhalf, g, tig, r_cnt, acc);
            __syncthreads();
        }

        // Union-shared coalesced float4 epilogue (lock-free, 0 atomicAdd)
        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0][0]; u.sout[t0][wr1] = acc[0][2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[0][1]; u.sout[t1][wr1] = acc[0][3]; }
        if (r_cnt > 8) {
            if (8 + t0 < r_cnt) { u.sout[8 + t0][wr0] = acc[1][0]; u.sout[8 + t0][wr1] = acc[1][2]; }
            if (8 + t1 < r_cnt) { u.sout[8 + t1][wr0] = acc[1][1]; u.sout[8 + t1][wr1] = acc[1][3]; }
        }
        __syncthreads();

        // 16 float4s per row (64 floats), 128 threads write 8 rows per pass
        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

// ============================================================================
// EXACT 0.000000-ULP INT8 Tensor Core Grouped MoE (STRATA_KQP_PARALLEL=1 / _EXACT=1)
//
// Computes exact int32 subblock dots via mma.sync.aligned.m16n8k32 / m16n8k16,
// applies the exact Split<TY> / S27<TY> per-item float formula, and reduces across
// K in the exact warp_sum / subwarp_sum binary-tree lane order of native_gu_fused_kernel
// and native_down_lds_kernel -> max_ulp_diff == 0 (memcmp == 0) across all 7 formats
// (Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23, Q2_0=42).
// ============================================================================

__device__ __forceinline__ void w64_tc_decode_k4_sc_u8(const uint8_t* scales, int sb, uint8_t& sc, uint8_t& mn) {
    if (sb < 4) {
        sc = scales[sb] & 63u;
        mn = scales[sb + 4] & 63u;
    } else {
        sc = (uint8_t) ((scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4));
        mn = (uint8_t) ((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4));
    }
}

template <int GTYPE>
__device__ __forceinline__ void w64_tc_cpasync_w16_8sb(
    uint8_t* s_w, const uint8_t* w_base, size_t row_bytes, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    constexpr bool kUnaligned = w64_tc_is_unaligned<GTYPE>();
    const int kb = tid >> 4;   // 0..7
    const int hl = tid & 15;   // 0..15
    if (hl < SEGS) {
        const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
#pragma unroll
        for (int sr = 0; sr < 16; ++sr) {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + (size_t) sr * row_bytes + (size_t) kb * (size_t) SB_B;
            uint8_t* dst_sb = s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S + (size_t) hl * 16u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(dst_sb);
            if constexpr (kUnaligned) {
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) hl * 16u;
                const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            } else {
                const uintptr_t addr = raw + (size_t) hl * 16u;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
#else
    (void) s_w; (void) w_base; (void) row_bytes; (void) tid; (void) blob_lo; (void) blob_hi;
#endif
}

template <int GTYPE>
__device__ __forceinline__ void w64_tc_edge_fixup_w16_8sb(
    uint8_t* s_w, const uint8_t* w_base, size_t row_bytes, int tid,
    uintptr_t blob_lo, uintptr_t blob_hi) {
    constexpr int SB_B = w64_tc_sb_bytes<GTYPE>();
    constexpr int SB_S = w64_tc_sb_stride<GTYPE>();
    constexpr int SEGS = SB_S / 16;
    const int kb = tid >> 4;
    const int hl = tid & 15;
    if (hl < SEGS) {
#pragma unroll 1
        for (int sr = 0; sr < 16; ++sr) {
            const uintptr_t raw = reinterpret_cast<uintptr_t>(w_base) + (size_t) sr * row_bytes + (size_t) kb * (size_t) SB_B;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) hl * 16u;
            if ((addr < blob_lo) || (addr + 16u > blob_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + (size_t) SB_B) ? (addr + 16u) : (raw + (size_t) SB_B);
                uint8_t* dst = s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S;
                for (uintptr_t p = lo; p < hi; ++p) {
                    dst[(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
    }
}

// Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42): fast full-superblock 0-ULP exact INT8 TC evaluator for BN=8.
// Matches w64_tc_mma_sb's exact 1x header/decompression reuse and XOR-swizzled SMEM reads (zero redundant loads),
// outputting all 8 per-subblock partials into dst[0..7][0..3] in exact Split<GTYPE> arithmetic.
template <int GTYPE, bool ACCUM, bool FADD_RN>
__device__ __forceinline__ void w64_tc_mma_sb_exact_g8(
    const uint8_t* blk0, const uint8_t* blk1,
    const uint32_t* s_xq32, const __half (&s_dx)[8][kW64TcExactBN], const int16_t* s_xhalf,
    int g, int tig, float (&dst)[8][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int t0 = 2 * tig;
    if constexpr (GTYPE == kW64TcIQ4XS) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0);
        const float d1_all = w64_tc_smem_fp16_b2(blk1);
        const uint16_t sh0 = *reinterpret_cast<const uint16_t*>(blk0 + 2);
        const uint16_t sh1 = *reinterpret_cast<const uint16_t*>(blk1 + 2);
        const uint8_t* sl0 = blk0 + 4;
        const uint8_t* sl1 = blk1 + 4;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ls0 = (((sl0[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh0 >> (2 * b)) & 0x03) << 4)) - 32;
            const int ls1 = (((sl1[b >> 1] >> ((b & 1) * 4)) & 0x0F) | (((sh1 >> (2 * b)) & 0x03) << 4)) - 32;
            const uint32_t raw0 = w64_tc_smem_ld32_b2(blk0 + 8 + 16 * b + tig * 4);
            const uint32_t raw1 = w64_tc_smem_ld32_b2(blk1 + 8 + 16 * b + tig * 4);
            const int2 v0 = get_int_from_table_16((int) raw0, kvalues_iq4nl);
            const int2 v1 = get_int_from_table_16((int) raw1, kvalues_iq4nl);
            const int bs = b ^ g;
            const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
            const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
            int32_t d[4] = {0, 0, 0, 0};
            w64_tc_mma_m16n8k32(d, (uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v0.y, (uint32_t) v1.y, b0, b1);
            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
            if constexpr (!ACCUM) {
                dst[b][0] = (d0_all * dx01.x) * (float) (d[0] * ls0);
                dst[b][1] = (d0_all * dx01.y) * (float) (d[1] * ls0);
                dst[b][2] = (d1_all * dx01.x) * (float) (d[2] * ls1);
                dst[b][3] = (d1_all * dx01.y) * (float) (d[3] * ls1);
            } else if constexpr (FADD_RN) {
                dst[b][0] = __fadd_rn(dst[b][0], (d0_all * dx01.x) * (float) (d[0] * ls0));
                dst[b][1] = __fadd_rn(dst[b][1], (d0_all * dx01.y) * (float) (d[1] * ls0));
                dst[b][2] = __fadd_rn(dst[b][2], (d1_all * dx01.x) * (float) (d[2] * ls1));
                dst[b][3] = __fadd_rn(dst[b][3], (d1_all * dx01.y) * (float) (d[3] * ls1));
            } else {
                dst[b][0] += (d0_all * dx01.x) * (float) (d[0] * ls0);
                dst[b][1] += (d0_all * dx01.y) * (float) (d[1] * ls0);
                dst[b][2] += (d1_all * dx01.x) * (float) (d[2] * ls1);
                dst[b][3] += (d1_all * dx01.y) * (float) (d[3] * ls1);
            }
        }
    } else if constexpr (GTYPE == kW64TcQ3K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 108);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 108);
        const uint32_t hm0_lo = w64_tc_smem_ld32_b2(blk0 + tig * 4);
        const uint32_t hm0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + tig * 4);
        const uint32_t hm1_lo = w64_tc_smem_ld32_b2(blk1 + tig * 4);
        const uint32_t hm1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + tig * 4);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(blk0 + 32 + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(blk0 + 32 + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(blk1 + 32 + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(blk1 + 32 + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const int s0_lo = q3_k_scale_at(blk0 + 96, 2 * b + 0);
                const int s0_hi = q3_k_scale_at(blk0 + 96, 2 * b + 1);
                const int s1_lo = q3_k_scale_at(blk1 + 96, 2 * b + 0);
                const int s1_hi = q3_k_scale_at(blk1 + 96, 2 * b + 1);
                const uint32_t r0_lo = ((raw0_lo >> shift) & 0x03030303u) | (((hm0_lo >> b) & 0x01010101u) << 2);
                const uint32_t r0_hi = ((raw0_hi >> shift) & 0x03030303u) | (((hm0_hi >> b) & 0x01010101u) << 2);
                const uint32_t r1_lo = ((raw1_lo >> shift) & 0x03030303u) | (((hm1_lo >> b) & 0x01010101u) << 2);
                const uint32_t r1_hi = ((raw1_hi >> shift) & 0x03030303u) | (((hm1_hi >> b) & 0x01010101u) << 2);
                const uint32_t a0 = w64_tc_fold3(r0_lo, s0_lo);
                const uint32_t a2 = w64_tc_fold3(r0_hi, s0_hi);
                const uint32_t a1 = w64_tc_fold3(r1_lo, s1_lo);
                const uint32_t a3 = w64_tc_fold3(r1_hi, s1_hi);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                if constexpr (!ACCUM) {
                    dst[b][0] = d0_all * dx01.x * (float) (-d[0]);
                    dst[b][1] = d0_all * dx01.y * (float) (-d[1]);
                    dst[b][2] = d1_all * dx01.x * (float) (-d[2]);
                    dst[b][3] = d1_all * dx01.y * (float) (-d[3]);
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], d0_all * dx01.x * (float) (-d[0]));
                    dst[b][1] = __fadd_rn(dst[b][1], d0_all * dx01.y * (float) (-d[1]));
                    dst[b][2] = __fadd_rn(dst[b][2], d1_all * dx01.x * (float) (-d[2]));
                    dst[b][3] = __fadd_rn(dst[b][3], d1_all * dx01.y * (float) (-d[3]));
                } else {
                    dst[b][0] += d0_all * dx01.x * (float) (-d[0]);
                    dst[b][1] += d0_all * dx01.y * (float) (-d[1]);
                    dst[b][2] += d1_all * dx01.x * (float) (-d[2]);
                    dst[b][3] += d1_all * dx01.y * (float) (-d[3]);
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2K) {
        const float d0_all = w64_tc_smem_fp16_b2(blk0 + 80);
        const float m0_all = w64_tc_smem_fp16_b2(blk0 + 82);
        const float d1_all = w64_tc_smem_fp16_b2(blk1 + 80);
        const float m1_all = w64_tc_smem_fp16_b2(blk1 + 82);
#pragma unroll 1
        for (int n = 0; n < 2; ++n) {
            const uint32_t raw0_lo = w64_tc_smem_ld32_b2(blk0 + 16 + 32 * n + tig * 4);
            const uint32_t raw0_hi = w64_tc_smem_ld32_b2(blk0 + 16 + 32 * n + 16 + tig * 4);
            const uint32_t raw1_lo = w64_tc_smem_ld32_b2(blk1 + 16 + 32 * n + tig * 4);
            const uint32_t raw1_hi = w64_tc_smem_ld32_b2(blk1 + 16 + 32 * n + 16 + tig * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = 4 * n + j;
                const int shift = 2 * j;
                const uint8_t c0_lo = blk0[2 * b + 0], c0_hi = blk0[2 * b + 1];
                const uint8_t c1_lo = blk1[2 * b + 0], c1_hi = blk1[2 * b + 1];
                const uint32_t a0 = w64_tc_fold2(raw0_lo >> shift, c0_lo);
                const uint32_t a2 = w64_tc_fold2(raw0_hi >> shift, c0_hi);
                const uint32_t a1 = w64_tc_fold2(raw1_lo >> shift, c1_lo);
                const uint32_t a3 = w64_tc_fold2(raw1_hi >> shift, c1_hi);
                const int m0_lo = (int) (c0_lo >> 4), m0_hi = (int) (c0_hi >> 4);
                const int m1_lo = (int) (c1_lo >> 4), m1_hi = (int) (c1_hi >> 4);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                const int u0_x = (int) s_xhalf[(b * 2 + 0) * kW64TcExactBN + t0];
                const int u0_y = (int) s_xhalf[(b * 2 + 0) * kW64TcExactBN + t0 + 1];
                const int u1_x = (int) s_xhalf[(b * 2 + 1) * kW64TcExactBN + t0];
                const int u1_y = (int) s_xhalf[(b * 2 + 1) * kW64TcExactBN + t0 + 1];
                if constexpr (!ACCUM) {
                    dst[b][0] = dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi));
                    dst[b][1] = dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi));
                    dst[b][2] = dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi));
                    dst[b][3] = dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi));
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi)));
                    dst[b][1] = __fadd_rn(dst[b][1], dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi)));
                    dst[b][2] = __fadd_rn(dst[b][2], dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi)));
                    dst[b][3] = __fadd_rn(dst[b][3], dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi)));
                } else {
                    dst[b][0] += dx01.x * (d0_all * (float) d[0] - m0_all * (float) (u0_x * m0_lo + u1_x * m0_hi));
                    dst[b][1] += dx01.y * (d0_all * (float) d[1] - m0_all * (float) (u0_y * m0_lo + u1_y * m0_hi));
                    dst[b][2] += dx01.x * (d1_all * (float) d[2] - m1_all * (float) (u0_x * m1_lo + u1_x * m1_hi));
                    dst[b][3] += dx01.y * (d1_all * (float) d[3] - m1_all * (float) (u0_y * m1_lo + u1_y * m1_hi));
                }
            }
        }
    } else if constexpr (GTYPE == kW64TcQ2_0) {
#pragma unroll
        for (int q2b = 0; q2b < 4; ++q2b) {
            const uint8_t* p0 = blk0 + 18 * q2b;
            const uint8_t* p1 = blk1 + 18 * q2b;
            const float d0_all = w64_tc_smem_fp16_b2(p0);
            const float d1_all = w64_tc_smem_fp16_b2(p1);
#pragma unroll
            for (int half32 = 0; half32 < 2; ++half32) {
                const int b = 2 * q2b + half32;
                const uint8_t* qs0_p = p0 + 2 + 8 * half32;
                const uint8_t* qs1_p = p1 + 2 + 8 * half32;
                const uint32_t a0 = w64_tc_q2_0_byte((uint32_t) qs0_p[tig]);
                const uint32_t a2 = w64_tc_q2_0_byte((uint32_t) qs0_p[4 + tig]);
                const uint32_t a1 = w64_tc_q2_0_byte((uint32_t) qs1_p[tig]);
                const uint32_t a3 = w64_tc_q2_0_byte((uint32_t) qs1_p[4 + tig]);
                const int bs = b ^ g;
                const uint32_t b0 = s_xq32[(g * 16 + bs) * 4 + tig];
                const uint32_t b1 = s_xq32[(g * 16 + 8 + bs) * 4 + tig];
                int32_t d[4] = {0, 0, 0, 0};
                w64_tc_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                if constexpr (!ACCUM) {
                    dst[b][0] = d0_all * dx01.x * (float) d[0];
                    dst[b][1] = d0_all * dx01.y * (float) d[1];
                    dst[b][2] = d1_all * dx01.x * (float) d[2];
                    dst[b][3] = d1_all * dx01.y * (float) d[3];
                } else if constexpr (FADD_RN) {
                    dst[b][0] = __fadd_rn(dst[b][0], d0_all * dx01.x * (float) d[0]);
                    dst[b][1] = __fadd_rn(dst[b][1], d0_all * dx01.y * (float) d[1]);
                    dst[b][2] = __fadd_rn(dst[b][2], d1_all * dx01.x * (float) d[2]);
                    dst[b][3] = __fadd_rn(dst[b][3], d1_all * dx01.y * (float) d[3]);
                } else {
                    dst[b][0] += d0_all * dx01.x * (float) d[0];
                    dst[b][1] += d0_all * dx01.y * (float) d[1];
                    dst[b][2] += d1_all * dx01.x * (float) d[2];
                    dst[b][3] += d1_all * dx01.y * (float) d[3];
                }
            }
        }
    }
#else
    (void) blk0; (void) blk1; (void) s_xq32; (void) s_dx; (void) s_xhalf; (void) g; (void) tig; (void) dst;
#endif
}

// Fast 4-warp = 64-row parallel EXACT 0-ULP GU kernel for Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42).
// Identical double-buffered cp.async.cg + 4-warp parallel architecture to m8_fast (12.5-20.5 KiB SMEM -> 4-6 CTAs/SM!),
// traversing kb in exact tree order {0,4,2,6,1,5,3,7} to reproduce native_gu_fused_kernel to 0.000000 ULP!
template <int TG>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_gu_exact_g8_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TG>();
    constexpr bool kNeedHalfXs = (TG == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        struct {
            float gate[kW64TcExactBN][32];
            float up[kW64TcExactBN][32];
        } epi;
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcExactBN) : 1];
    __shared__ int32_t s_tok[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1: gate [0..31], 2..3: up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);
    const int nb_x = 64;
    const size_t row_bytes = (size_t) 8 * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);
    constexpr int kKbOrd[8] = {0, 4, 2, 6, 1, 5, 3, 7};

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;
        const uint8_t* const w_gate = blob + (size_t) m0 * row_bytes;
        const uint8_t* const w_up = blob + L.up_off + (size_t) m0 * row_bytes;

        w64_tc_cpasync_w64<TG, true>(u.sw[0], w_gate, w_up, row_bytes, kKbOrd[0], tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        const uint8_t* const w_my = (warp < 2) ? w_gate : w_up;
        const int my_r0 = (warp & 1) * 16 + g;
        const int my_r1 = my_r0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_my + (size_t) my_r1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
            ((reinterpret_cast<uintptr_t>(w_gate) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_up) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_gate) + (size_t) 32 * row_bytes + 16u > blob_hi) ||
             (reinterpret_cast<uintptr_t>(w_up) + (size_t) 32 * row_bytes + 16u > blob_hi));

        float p0[8][4], p1[8][4], tmp[8][4];

        for (int step = 0; step < 8; ++step) {
            const int kb = kKbOrd[step];
            const int cur = step & 1;

            if (tid < 64) {
                const int tk = tid >> 3;   // 0..7
                const int b8 = tid & 7;    // 0..7
                const int bs = b8 ^ (tk & 7);
                const int tok = s_tok[tk];
                if (tok >= 0) {
                    const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(xb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                    const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                    const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                    s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                    if constexpr (kNeedHalfXs) {
                        int u0 = __dp4a(0x01010101, (int) w0, 0);
                        u0 = __dp4a(0x01010101, (int) w1, u0);
                        u0 = __dp4a(0x01010101, (int) w2, u0);
                        u0 = __dp4a(0x01010101, (int) w3, u0);
                        int u1 = __dp4a(0x01010101, (int) w4, 0);
                        u1 = __dp4a(0x01010101, (int) w5, u1);
                        u1 = __dp4a(0x01010101, (int) w6, u1);
                        u1 = __dp4a(0x01010101, (int) w7, u1);
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = (int16_t) u0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = (int16_t) u1;
                    }
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kNeedHalfXs) {
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = 0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = 0;
                    }
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge && (kb == 0 || kb == 7), 0)) {
                    w64_tc_edge_fixup<TG, true>(u.sw[cur], w_gate, w_up, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if (step + 1 < 8) {
                w64_tc_cpasync_w64<TG, true>(u.sw[cur ^ 1], w_gate, w_up, row_bytes, kKbOrd[step + 1], tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int wr0 = warp * 16 + g;
            const int wr1 = wr0 + 8;
            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            const uint8_t* blk0 = u.sw[cur] + (size_t) wr0 * SB_S + o0;
            const uint8_t* blk1 = u.sw[cur] + (size_t) wr1 * SB_S + o1;
            const int16_t* xh_p = kNeedHalfXs ? s_xhalf : nullptr;

            if (step == 0) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p0);
            } else if (step == 1) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p0);
            } else if (step == 2) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
            } else if (step == 3) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
#pragma unroll
                for (int b = 0; b < 8; ++b)
#pragma unroll
                    for (int k = 0; k < 4; ++k) p0[b][k] = __fadd_rn(p0[b][k], tmp[b][k]);
            } else if (step == 4) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p1);
            } else if (step == 5) {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, p1);
            } else if (step == 6) {
                w64_tc_mma_sb_exact_g8<TG, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
            } else {
                w64_tc_mma_sb_exact_g8<TG, true, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, tmp);
#pragma unroll
                for (int b = 0; b < 8; ++b)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        p0[b][k] = __fadd_rn(p0[b][k], __fadd_rn(p1[b][k], tmp[b][k]));
            }
            __syncthreads();
        }

        // Exact xor 4, 2, 1 reduction over b = 0..7 in registers -> u.epi
        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(p0[0][k], p0[4][k]);
            const float s15 = __fadd_rn(p0[1][k], p0[5][k]);
            const float s26 = __fadd_rn(p0[2][k], p0[6][k]);
            const float s37 = __fadd_rn(p0[3][k], p0[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const bool is_up = (warp >= 2);
        const int lr0 = (warp & 1) * 16 + g;
        const int lr1 = lr0 + 8;
        const int t0 = 2 * tig, t1 = t0 + 1;
        float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
        if (t0 < r_cnt) { dst_mat[t0][lr0] = res[0]; dst_mat[t0][lr1] = res[2]; }
        if (t1 < r_cnt) { dst_mat[t1][lr0] = res[1]; dst_mat[t1][lr1] = res[3]; }
        __syncthreads();

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = u.epi.gate[t][lane];
            const float uu = u.epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Fast 4-warp = 64-row parallel EXACT 0-ULP Down kernel for Group A (IQ4_XS=23, Q2_K=10, Q3_K=11, Q2_0=42).
// Double-buffered cp.async.cg (12.5-20.5 KiB SMEM -> 4-6 CTAs/SM!), 32-float register accumulators, 0.000000 ULP!
template <int TD>
__global__ void __launch_bounds__(128, 4) moe_tc_kq_down_exact_g8_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TD>();
    constexpr bool kNeedHalfXs = (TD == kW64TcQ2K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        alignas(16) float sout[kW64TcExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[kW64TcExactBN * 16];
    __shared__ alignas(16) __half s_dx[8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xhalf[kNeedHalfXs ? (8 * 2 * kW64TcExactBN) : 1];
    __shared__ int32_t s_dst[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int nb_h = 16;
    const size_t row_bytes = (size_t) 2 * (size_t) SB_B;
    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
            ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        w64_tc_cpasync_w64<TD, false>(u.sw[0], w_down, nullptr, row_bytes, 0, tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        float acc_b[8][4];

        for (int kb = 0; kb < 2; ++kb) {
            if (tid < 64) {
                const int tk = tid >> 3;
                const int b8 = tid & 7;
                const int bs = b8 ^ (tk & 7);
                if (tk < r_cnt) {
                    const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b8;
                    s_dx[b8][tk] = __low2half(hb->ds);
                    const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                    const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                    const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                    s_xq4[tk * 16 + bs] = make_uint4(w0, w1, w2, w3);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(w4, w5, w6, w7);
                    if constexpr (kNeedHalfXs) {
                        int u0 = __dp4a(0x01010101, (int) w0, 0);
                        u0 = __dp4a(0x01010101, (int) w1, u0);
                        u0 = __dp4a(0x01010101, (int) w2, u0);
                        u0 = __dp4a(0x01010101, (int) w3, u0);
                        int u1 = __dp4a(0x01010101, (int) w4, 0);
                        u1 = __dp4a(0x01010101, (int) w5, u1);
                        u1 = __dp4a(0x01010101, (int) w6, u1);
                        u1 = __dp4a(0x01010101, (int) w7, u1);
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = (int16_t) u0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = (int16_t) u1;
                    }
                } else {
                    s_dx[b8][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (kNeedHalfXs) {
                        s_xhalf[(b8 * 2 + 0) * kW64TcExactBN + tk] = 0;
                        s_xhalf[(b8 * 2 + 1) * kW64TcExactBN + tk] = 0;
                    }
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if constexpr (kUnaligned) {
                if (__builtin_expect(tile_has_edge, 0)) {
                    w64_tc_edge_fixup<TD, false>(u.sw[kb], w_down, nullptr, row_bytes, kb, tid, blob_lo, blob_hi);
                }
            }
            __syncthreads();

            if (kb == 0) {
                w64_tc_cpasync_w64<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            const int o0 = kUnaligned ? ((off0_base + kb * (SB_B & 15)) & 15) : 0;
            const int o1 = kUnaligned ? ((off1_base + kb * (SB_B & 15)) & 15) : 0;
            const uint8_t* blk0 = u.sw[kb] + (size_t) wr0 * SB_S + o0;
            const uint8_t* blk1 = u.sw[kb] + (size_t) wr1 * SB_S + o1;
            const int16_t* xh_p = kNeedHalfXs ? s_xhalf : nullptr;
            if (kb == 0) {
                w64_tc_mma_sb_exact_g8<TD, false, false>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, acc_b);
            } else {
                w64_tc_mma_sb_exact_g8<TD, true, true>(blk0, blk1, s_xq32, s_dx, xh_p, g, tig, acc_b);
            }
            __syncthreads();
        }

        float res[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float s04 = __fadd_rn(acc_b[0][k], acc_b[4][k]);
            const float s15 = __fadd_rn(acc_b[1][k], acc_b[5][k]);
            const float s26 = __fadd_rn(acc_b[2][k], acc_b[6][k]);
            const float s37 = __fadd_rn(acc_b[3][k], acc_b[7][k]);
            res[k] = __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
        }

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = res[0]; u.sout[t0][wr1] = res[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = res[1]; u.sout[t1][wr1] = res[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int r = idx >> 4;
            const int c = (idx & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

// Group B (Q4_K=12, Q5_K=13): exact 1-item (j in 0..3, q4 in 0..3) S27<12/13>::apply via two mma.m16n8k16 calls (BN=8).
template <int GTYPE>
__device__ __forceinline__ void w64_tc_exact_q45k_accum(
    const uint8_t* blk0, const uint8_t* blk1, int j, int q4,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    const __half* dx0_p, const __half* dx1_p,
    const int16_t* xs0_p, const int16_t* xs1_p,
    int g, int tig,
    float (&dst)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const float2 dm0 = __half22float2(*reinterpret_cast<const half2*>(blk0));
    const float2 dm1 = __half22float2(*reinterpret_cast<const half2*>(blk1));
    uint8_t s0a, m0a, s0b, m0b, s1a, m1a, s1b, m1b;
    w64_tc_decode_k4_sc_u8(blk0 + 4, 2 * j + 0, s0a, m0a);
    w64_tc_decode_k4_sc_u8(blk0 + 4, 2 * j + 1, s0b, m0b);
    w64_tc_decode_k4_sc_u8(blk1 + 4, 2 * j + 0, s1a, m1a);
    w64_tc_decode_k4_sc_u8(blk1 + 4, 2 * j + 1, s1b, m1b);

    constexpr int kQsOff = (GTYPE == kW64TcQ5K) ? 48 : 16;
    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig < 2) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk0 + kQsOff + 32 * j + tig * 16 + q4 * 4);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk1 + kQsOff + 32 * j + tig * 16 + q4 * 4);
        a0_0 = raw0 & 0x0F0F0F0Fu;
        a1_0 = raw1 & 0x0F0F0F0Fu;
        a0_1 = (raw0 >> 4) & 0x0F0F0F0Fu;
        a1_1 = (raw1 >> 4) & 0x0F0F0F0Fu;
        if constexpr (GTYPE == kW64TcQ5K) {
            const uint32_t qh0 = (*reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 16 + q4 * 4)) >> (2 * j);
            const uint32_t qh1 = (*reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 16 + q4 * 4)) >> (2 * j);
            a0_0 |= (qh0 << 4) & 0x10101010u;
            a1_0 |= (qh1 << 4) & 0x10101010u;
            a0_1 |= ((qh0 >> 1) << 4) & 0x10101010u;
            a1_1 |= ((qh1 >> 1) << 4) & 0x10101010u;
        }
    }

    const uint32_t b0_0 = (tig == 0) ? xq0_lo[g * 4 + q4] : ((tig == 1) ? xq0_hi[g * 4 + q4] : 0u);
    const uint32_t b0_1 = (tig == 0) ? xq1_lo[g * 4 + q4] : ((tig == 1) ? xq1_hi[g * 4 + q4] : 0u);
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    w64_tc_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
    w64_tc_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    const int u0x = (int) xs0_p[t0], u0y = (int) xs0_p[t0 + 1];
    const int u1x = (int) xs1_p[t0], u1y = (int) xs1_p[t0 + 1];
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * (float) (d0[0] * (int) s0a);
        sm += dx0.x * (float) (u0x * (int) m0a);
        sd += dx1.x * (float) (d1[0] * (int) s0b);
        sm += dx1.x * (float) (u1x * (int) m0b);
        dst[0] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * (float) (d0[1] * (int) s0a);
        sm += dx0.y * (float) (u0y * (int) m0a);
        sd += dx1.y * (float) (d1[1] * (int) s0b);
        sm += dx1.y * (float) (u1y * (int) m0b);
        dst[1] += dm0.x * sd - dm0.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.x * (float) (d0[2] * (int) s1a);
        sm += dx0.x * (float) (u0x * (int) m1a);
        sd += dx1.x * (float) (d1[2] * (int) s1b);
        sm += dx1.x * (float) (u1x * (int) m1b);
        dst[2] += dm1.x * sd - dm1.y * sm;
    }
    {
        float sd = 0.0f, sm = 0.0f;
        sd += dx0.y * (float) (d0[3] * (int) s1a);
        sm += dx0.y * (float) (u0y * (int) m1a);
        sd += dx1.y * (float) (d1[3] * (int) s1b);
        sm += dx1.y * (float) (u1y * (int) m1b);
        dst[3] += dm1.x * sd - dm1.y * sm;
    }
#else
    (void) blk0; (void) blk1; (void) j; (void) q4;
    (void) xq0_lo; (void) xq0_hi; (void) xq1_lo; (void) xq1_hi;
    (void) dx0_p; (void) dx1_p; (void) xs0_p; (void) xs1_p;
    (void) g; (void) tig; (void) dst;
#endif
}

// Group C (Q6_K=14): exact 1-item (iqs in 0..31) Split<14>::apply via two mma.m16n8k16 calls (BN=8).
__device__ __forceinline__ void w64_tc_exact_q6k_accum(
    const uint8_t* blk0, const uint8_t* blk1, int iqs,
    const uint32_t* xq0_lo, const uint32_t* xq0_hi,
    const uint32_t* xq1_lo, const uint32_t* xq1_hi,
    const __half* dx0_p, const __half* dx1_p,
    int g, int tig,
    float (&dst)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    const float d0_all = w64_tc_smem_fp16_b2(blk0 + 208);
    const float d1_all = w64_tc_smem_fp16_b2(blk1 + 208);
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
    const int sc0a = (int) sc0_p[0], sc0b = (int) sc0_p[4];
    const int sc1a = (int) sc1_p[0], sc1b = (int) sc1_p[4];

    uint32_t a0_0 = 0u, a1_0 = 0u, a0_1 = 0u, a1_1 = 0u;
    if (tig == 0) {
        const uint32_t vl0 = w64_tc_smem_ld32_b2(blk0 + 4 * iqs);
        const uint32_t vh0 = w64_tc_smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
        const uint32_t vl1 = w64_tc_smem_ld32_b2(blk1 + 4 * iqs);
        const uint32_t vh1 = w64_tc_smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
        a0_0 = (uint32_t) __vsubss4((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)), 0x20202020);
        a0_1 = (uint32_t) __vsubss4((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)), 0x20202020);
        a1_0 = (uint32_t) __vsubss4((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)), 0x20202020);
        a1_1 = (uint32_t) __vsubss4((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)), 0x20202020);
    }
    const uint32_t* x0_src = (w8 < 4) ? xq0_lo : xq0_hi;
    const uint32_t* x1_src = (w8 < 4) ? xq1_lo : xq1_hi;
    const int w4 = w8 & 3;

    const uint32_t b0_0 = (tig == 0) ? x0_src[g * 4 + w4] : 0u;
    const uint32_t b0_1 = (tig == 0) ? x1_src[g * 4 + w4] : 0u;
    int32_t d0[4] = {0, 0, 0, 0};
    int32_t d1[4] = {0, 0, 0, 0};
    w64_tc_mma_m16n8k16(d0, a0_0, a1_0, b0_0);
    w64_tc_mma_m16n8k16(d1, a0_1, a1_1, b0_1);
    const int t0 = 2 * tig;
    const float2 dx0 = __half22float2(*reinterpret_cast<const __half2*>(dx0_p + t0));
    const float2 dx1 = __half22float2(*reinterpret_cast<const __half2*>(dx1_p + t0));
    {
        float sf = 0.0f;
        sf += dx0.x * (float) (d0[0] * sc0a);
        sf += dx1.x * (float) (d1[0] * sc0b);
        dst[0] += d0_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.y * (float) (d0[1] * sc0a);
        sf += dx1.y * (float) (d1[1] * sc0b);
        dst[1] += d0_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.x * (float) (d0[2] * sc1a);
        sf += dx1.x * (float) (d1[2] * sc1b);
        dst[2] += d1_all * sf;
    }
    {
        float sf = 0.0f;
        sf += dx0.y * (float) (d0[3] * sc1a);
        sf += dx1.y * (float) (d1[3] * sc1b);
        dst[3] += d1_all * sf;
    }
#else
    (void) blk0; (void) blk1; (void) iqs;
    (void) xq0_lo; (void) xq0_hi; (void) xq1_lo; (void) xq1_hi;
    (void) dx0_p; (void) dx1_p; (void) g; (void) tig; (void) dst;
#endif
}

// Stage 1 (EXACT 0-ULP, Group B/C: Q4_K=12, Q5_K=13, Q6_K=14): Fused GU + SwiGLU + Q8_1 (K=2048, BN=8).
template <int TG>
__global__ void __launch_bounds__(128, 3) moe_tc_kq_gu_exact_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_tok_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* X_,
    NativeExpertLayout L,
    block_q8_1* hq_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int SB_B = w64_tc_sb_bytes<TG>();
    constexpr int SB_S = w64_tc_sb_stride<TG>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TG>();
    constexpr bool kGroupB = (TG == kW64TcQ4K || TG == kW64TcQ5K);
    constexpr bool kGroupC = !kGroupB;

    __shared__ alignas(16) uint8_t s_w[16 * 8 * SB_S];
    __shared__ struct {
        float gate[kW64TcExactBN][32];
        float up[kW64TcExactBN][32];
    } s_epi;
    __shared__ union {
        struct {
            alignas(16) uint4 xq4[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? 2 : 1][kGroupB ? kW64TcExactBN : 1];
            alignas(16) __half dx[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? kW64TcExactBN : 1];
            alignas(16) int16_t xsum8[kGroupB ? 8 : 1][kGroupB ? 2 : 1][kGroupB ? 4 : 1][kGroupB ? kW64TcExactBN : 1];
        } g16;
        struct {
            alignas(16) uint4 xq4[kGroupC ? 4 : 1][kGroupC ? 4 : 1][kGroupC ? 2 : 1][kGroupC ? kW64TcExactBN : 1];
            alignas(16) __half dx[kGroupC ? 4 : 1][kGroupC ? 4 : 1][kGroupC ? kW64TcExactBN : 1];
        } g64;
        float red[4][kW64TcExactBN][16];
    } u_x;
    __shared__ int32_t s_tok[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int m_tiles = (int) (L.n_ff >> 5);
    const int nb_x = 64;
    const size_t row_bytes = (size_t) 8 * (size_t) SB_B;
    constexpr int kTree4[4] = {0, 2, 1, 3};

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_tok[tid] = (tid < r_cnt) ? ent_tok[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 32;

        for (int pass = 0; pass < 4; ++pass) {
            const bool is_up = (pass >= 2);
            const int r_sub = (pass & 1) * 16;
            const uint8_t* const w_base = blob + (is_up ? L.up_off : (size_t) 0) + (size_t) (m0 + r_sub) * row_bytes;
            const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_base + (size_t) g * row_bytes) & 15u) : 0;
            const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_base + (size_t) (g + 8) * row_bytes) & 15u) : 0;
            [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
                ((reinterpret_cast<uintptr_t>(w_base) < blob_lo + 16u) ||
                 (reinterpret_cast<uintptr_t>(w_base) + (size_t) 16 * row_bytes + 16u > blob_hi));

            w64_tc_cpasync_w16_8sb<TG>(s_w, w_base, row_bytes, tid, blob_lo, blob_hi);
            asm volatile("cp.async.commit_group;" ::: "memory");

            auto blk_ptr = [&](int sr, int kb, int off_b) -> const uint8_t* {
                const int o = kUnaligned ? ((off_b + kb * (SB_B & 15)) & 15) : 0;
                return s_w + (size_t) (sr * 8 + kb) * (size_t) SB_S + o;
            };

            float w_res[4] = {0.f, 0.f, 0.f, 0.f};

            if constexpr (kGroupB) {
                const int my_q4 = kTree4[warp];
                float v_tmp[4], v_p0[4];
                for (int ji = 0; ji < 4; ++ji) {
                    const int j = kTree4[ji];
                    // 8 tokens x 8 kb x 2 bl = 128 blocks -> 1 block per thread!
                    const int tk = tid >> 4;
                    const int kb = (tid >> 1) & 7;
                    const int bl = tid & 1;
                    const int tok = s_tok[tk];
                    if (tok >= 0) {
                        const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + kb * 8 + (2 * j + bl);
                        u_x.g16.dx[kb][bl][tk] = __low2half(xb->ds);
                        const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                        const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                        const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                        u_x.g16.xq4[kb][bl][0][tk] = make_uint4(w0, w1, w2, w3);
                        u_x.g16.xq4[kb][bl][1][tk] = make_uint4(w4, w5, w6, w7);
                        u_x.g16.xsum8[kb][bl][0][tk] = (int16_t) __dp4a(0x01010101, (int) w4, __dp4a(0x01010101, (int) w0, 0));
                        u_x.g16.xsum8[kb][bl][1][tk] = (int16_t) __dp4a(0x01010101, (int) w5, __dp4a(0x01010101, (int) w1, 0));
                        u_x.g16.xsum8[kb][bl][2][tk] = (int16_t) __dp4a(0x01010101, (int) w6, __dp4a(0x01010101, (int) w2, 0));
                        u_x.g16.xsum8[kb][bl][3][tk] = (int16_t) __dp4a(0x01010101, (int) w7, __dp4a(0x01010101, (int) w3, 0));
                    } else {
                        u_x.g16.dx[kb][bl][tk] = __ushort_as_half(0u);
                        u_x.g16.xq4[kb][bl][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xq4[kb][bl][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                        u_x.g16.xsum8[kb][bl][0][tk] = 0; u_x.g16.xsum8[kb][bl][1][tk] = 0;
                        u_x.g16.xsum8[kb][bl][2][tk] = 0; u_x.g16.xsum8[kb][bl][3][tk] = 0;
                    }
                    if (ji == 0) {
                        asm volatile("cp.async.wait_group 0;" ::: "memory");
                    }
                    __syncthreads();

                    float ev[4] = {0.f, 0.f, 0.f, 0.f};
                    float od[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int kb_i = 0; kb_i < 8; kb_i += 2) {
                        w64_tc_exact_q45k_accum<TG>(
                            blk_ptr(g, kb_i, 0), blk_ptr(g + 8, kb_i, 0), j, my_q4,
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][0][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][0][1]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][1][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i][1][1]),
                            u_x.g16.dx[kb_i][0], u_x.g16.dx[kb_i][1],
                            u_x.g16.xsum8[kb_i][0][my_q4], u_x.g16.xsum8[kb_i][1][my_q4],
                            g, tig, ev);
                        w64_tc_exact_q45k_accum<TG>(
                            blk_ptr(g, kb_i + 1, 0), blk_ptr(g + 8, kb_i + 1, 0), j, my_q4,
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][0][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][0][1]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][1][0]),
                            reinterpret_cast<const uint32_t*>(u_x.g16.xq4[kb_i + 1][1][1]),
                            u_x.g16.dx[kb_i + 1][0], u_x.g16.dx[kb_i + 1][1],
                            u_x.g16.xsum8[kb_i + 1][0][my_q4], u_x.g16.xsum8[kb_i + 1][1][my_q4],
                            g, tig, od);
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float vj = __fadd_rn(ev[k], od[k]);
                        if (ji == 0 || ji == 2) v_tmp[k] = vj;
                        else if (ji == 1) v_p0[k] = __fadd_rn(v_tmp[k], vj);
                        else w_res[k] = __fadd_rn(v_p0[k], __fadd_rn(v_tmp[k], vj));
                    }
                    __syncthreads();
                }
            } else {
                const int w8_lo = kTree4[warp];
                const int w8_hi = w8_lo + 4;
                float va0[4], vb0[4];
                for (int qhalf = 0; qhalf < 2; ++qhalf) {
                    float sal[4] = {0.f, 0.f, 0.f, 0.f};
                    float sah[4] = {0.f, 0.f, 0.f, 0.f};
                    float sbl[4] = {0.f, 0.f, 0.f, 0.f};
                    float sbh[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int kb_h = 0; kb_h < 2; ++kb_h) {
                        const int kb_base = kb_h * 4;
                        // 8 tokens x 4 kbl x 4 s4 = 128 blocks -> 1 block per thread!
                        const int tk = tid >> 4;
                        const int kbl = (tid >> 2) & 3;
                        const int s4 = tid & 3;
                        const int tok = s_tok[tk];
                        if (tok >= 0) {
                            const block_q8_1* xb = X + (size_t) tok * (size_t) nb_x + (kb_base + kbl) * 8 + (s4 * 2 + qhalf);
                            u_x.g64.dx[kbl][s4][tk] = __low2half(xb->ds);
                            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
                            u_x.g64.xq4[kbl][s4][0][tk] = make_uint4(sq[0], sq[1], sq[2], sq[3]);
                            u_x.g64.xq4[kbl][s4][1][tk] = make_uint4(sq[4], sq[5], sq[6], sq[7]);
                        } else {
                            u_x.g64.dx[kbl][s4][tk] = __ushort_as_half(0u);
                            u_x.g64.xq4[kbl][s4][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                            u_x.g64.xq4[kbl][s4][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                        if (qhalf == 0 && kb_h == 0) {
                            asm volatile("cp.async.wait_group 0;" ::: "memory");
                            if (__builtin_expect(tile_has_edge, 0)) {
                                w64_tc_edge_fixup_w16_8sb<TG>(s_w, w_base, row_bytes, tid, blob_lo, blob_hi);
                            }
                        }
                        __syncthreads();
                        for (int kbl_i = 0; kbl_i < 4; ++kbl_i) {
                            const int kb = kb_base + kbl_i;
                            const uint8_t* p0 = blk_ptr(g, kb, off0_base);
                            const uint8_t* p1 = blk_ptr(g + 8, kb, off1_base);
                            const uint32_t* x0l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][0][0]);
                            const uint32_t* x0h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][0][1]);
                            const uint32_t* x1l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][1][0]);
                            const uint32_t* x1h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][1][1]);
                            const uint32_t* x2l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][2][0]);
                            const uint32_t* x2h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][2][1]);
                            const uint32_t* x3l = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][3][0]);
                            const uint32_t* x3h = reinterpret_cast<const uint32_t*>(u_x.g64.xq4[kbl_i][3][1]);
                            w64_tc_exact_q6k_accum(p0, p1, qhalf * 8 + w8_lo,      x0l, x0h, x1l, x1h, u_x.g64.dx[kbl_i][0], u_x.g64.dx[kbl_i][1], g, tig, sal);
                            w64_tc_exact_q6k_accum(p0, p1, 16 + qhalf * 8 + w8_lo, x2l, x2h, x3l, x3h, u_x.g64.dx[kbl_i][2], u_x.g64.dx[kbl_i][3], g, tig, sah);
                            w64_tc_exact_q6k_accum(p0, p1, qhalf * 8 + w8_hi,      x0l, x0h, x1l, x1h, u_x.g64.dx[kbl_i][0], u_x.g64.dx[kbl_i][1], g, tig, sbl);
                            w64_tc_exact_q6k_accum(p0, p1, 16 + qhalf * 8 + w8_hi, x2l, x2h, x3l, x3h, u_x.g64.dx[kbl_i][2], u_x.g64.dx[kbl_i][3], g, tig, sbh);
                        }
                        __syncthreads();
                    }
                    if (qhalf == 0) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            va0[k] = __fadd_rn(sal[k], sah[k]);
                            vb0[k] = __fadd_rn(sbl[k], sbh[k]);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float ua = __fadd_rn(va0[k], __fadd_rn(sal[k], sah[k]));
                            const float ub = __fadd_rn(vb0[k], __fadd_rn(sbl[k], sbh[k]));
                            w_res[k] = __fadd_rn(ua, ub);
                        }
                    }
                }
            }

            const int t0 = 2 * tig, t1 = t0 + 1;
            if (t0 < r_cnt) { u_x.red[warp][t0][g] = w_res[0]; u_x.red[warp][t0][g + 8] = w_res[2]; }
            if (t1 < r_cnt) { u_x.red[warp][t1][g] = w_res[1]; u_x.red[warp][t1][g + 8] = w_res[3]; }
            __syncthreads();

            float (*dst_mat)[32] = is_up ? s_epi.up : s_epi.gate;
            const int tot_el = r_cnt * 16;
            if (tid < tot_el) {
                const int tk = tid >> 4;
                const int lr = tid & 15;
                const float p01 = __fadd_rn(u_x.red[0][tk][lr], u_x.red[1][tk][lr]);
                const float p23 = __fadd_rn(u_x.red[2][tk][lr], u_x.red[3][tk][lr]);
                dst_mat[tk][r_sub + lr] = __fadd_rn(p01, p23);
            }
            __syncthreads();
        }

        for (int t = warp; t < r_cnt; t += 4) {
            const float gg = s_epi.gate[t][lane];
            const float uu = s_epi.up[t][lane];
            const float hv = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
            const long long q_idx = ((long long) (r_start + t) * (long long) m_tiles + (long long) m_tile) * 32LL + (long long) lane;
            q8_1_store(hv, hq, q_idx);
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_tok_; (void) total_ntiles_; (void) tile_desc_;
    (void) X_; (void) L; (void) hq_;
    __trap();
#endif
}

// Stage 2 (EXACT 0-ULP, Group B/C: Q4_K=12, Q5_K=13, Q6_K=14): Lock-free Down projection (K=512, BN=8, 4-warp = 64 rows).
template <int TD>
__global__ void __launch_bounds__(128, (TD == kW64TcQ6K) ? 3 : 4) moe_tc_kq_down_exact_kernel(
    const unsigned long long* grp_ptr_,
    const int32_t* ent_dst_,
    const int32_t* total_ntiles_,
    const uint32_t* tile_desc_,
    const block_q8_1* hq_,
    NativeExpertLayout L,
    float* out_) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const int32_t* STRATA_PDL_RESTRICT total_ntiles_p = total_ntiles_;
    const uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* STRATA_PDL_RESTRICT out = out_;

    constexpr int SB_B = w64_tc_sb_bytes<TD>();
    constexpr int SB_S = w64_tc_sb_stride<TD>();
    constexpr bool kUnaligned = w64_tc_is_unaligned<TD>();
    constexpr bool kGroupB = (TD == kW64TcQ4K || TD == kW64TcQ5K);

    __shared__ union {
        alignas(16) uint8_t sw[2][64 * SB_S];
        alignas(16) float sout[kW64TcExactBN][64];
    } u;
    __shared__ alignas(16) uint4 s_xq4[2][8][2][kW64TcExactBN];
    __shared__ alignas(16) __half s_dx[2][8][kW64TcExactBN];
    __shared__ alignas(16) int16_t s_xsum8[kGroupB ? (2 * 8 * 4 * kW64TcExactBN) : 1];
    __shared__ int32_t s_dst[kW64TcExactBN];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int ntot = total_ntiles_p[0];
    const int m_tile = (int) blockIdx.x;
    const int nb_h = 16;
    const size_t row_bytes = (size_t) 2 * (size_t) SB_B;

    for (int ntile = (int) blockIdx.y; ntile < ntot; ntile += (int) gridDim.y) {
        const uint32_t desc = tile_desc[ntile];
        const int r_cnt = (int) (desc & 0x1Fu);
        const int r_start = (int) ((desc >> 5) & 0xFFFu);
        const int grp = (int) ((desc >> 17) & 0xFFFu);

        if (tid < kW64TcExactBN) {
            s_dst[tid] = (tid < r_cnt) ? ent_dst[r_start + tid] : -1;
        }
        __syncthreads();

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>((uintptr_t) grp_ptr[grp]);
        const uintptr_t blob_lo = reinterpret_cast<uintptr_t>(blob);
        const uintptr_t blob_hi = blob_lo + L.bytes;
        const int m0 = m_tile * 64;
        const uint8_t* const w_down = blob + L.down_off + (size_t) m0 * row_bytes;
        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        const int off0_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr0 * row_bytes) & 15u) : 0;
        const int off1_base = kUnaligned ? (int) (reinterpret_cast<uintptr_t>(w_down + (size_t) wr1 * row_bytes) & 15u) : 0;
        [[maybe_unused]] const bool tile_has_edge = kUnaligned &&
            ((reinterpret_cast<uintptr_t>(w_down) < blob_lo + 16u) ||
             (reinterpret_cast<uintptr_t>(w_down) + (size_t) 64 * row_bytes + 16u > blob_hi));

        w64_tc_cpasync_w64<TD, false>(u.sw[0], w_down, nullptr, row_bytes, 0, tid, blob_lo, blob_hi);
        w64_tc_cpasync_w64<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 8 tokens x 2 sb x 8 b = 128 blocks -> 1 block per thread!
        {
            const int tk = tid >> 4;
            const int kb = (tid >> 3) & 1;
            const int b = tid & 7;
            if (tk < r_cnt) {
                const block_q8_1* hb = hq + (size_t) (r_start + tk) * (size_t) nb_h + kb * 8 + b;
                s_dx[kb][b][tk] = __low2half(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
                const uint32_t w0 = sq[0], w1 = sq[1], w2 = sq[2], w3 = sq[3];
                const uint32_t w4 = sq[4], w5 = sq[5], w6 = sq[6], w7 = sq[7];
                s_xq4[kb][b][0][tk] = make_uint4(w0, w1, w2, w3);
                s_xq4[kb][b][1][tk] = make_uint4(w4, w5, w6, w7);
                if constexpr (kGroupB) {
                    s_xsum8[((kb * 8 + b) * 4 + 0) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w4, __dp4a(0x01010101, (int) w0, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 1) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w5, __dp4a(0x01010101, (int) w1, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 2) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w6, __dp4a(0x01010101, (int) w2, 0));
                    s_xsum8[((kb * 8 + b) * 4 + 3) * kW64TcExactBN + tk] = (int16_t) __dp4a(0x01010101, (int) w7, __dp4a(0x01010101, (int) w3, 0));
                }
            } else {
                s_dx[kb][b][tk] = __ushort_as_half(0u);
                s_xq4[kb][b][0][tk] = make_uint4(0u, 0u, 0u, 0u);
                s_xq4[kb][b][1][tk] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (kGroupB) {
                    s_xsum8[((kb * 8 + b) * 4 + 0) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 1) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 2) * kW64TcExactBN + tk] = 0;
                    s_xsum8[((kb * 8 + b) * 4 + 3) * kW64TcExactBN + tk] = 0;
                }
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if constexpr (kUnaligned) {
            if (__builtin_expect(tile_has_edge, 0)) {
                w64_tc_edge_fixup<TD, false>(u.sw[0], w_down, nullptr, row_bytes, 0, tid, blob_lo, blob_hi);
                w64_tc_edge_fixup<TD, false>(u.sw[1], w_down, nullptr, row_bytes, 1, tid, blob_lo, blob_hi);
            }
        }
        __syncthreads();

        const int o0_0 = kUnaligned ? (off0_base & 15) : 0;
        const int o1_0 = kUnaligned ? (off1_base & 15) : 0;
        const int o0_1 = kUnaligned ? ((off0_base + (SB_B & 15)) & 15) : 0;
        const int o1_1 = kUnaligned ? ((off1_base + (SB_B & 15)) & 15) : 0;
        const uint8_t* p0_0 = u.sw[0] + (size_t) wr0 * SB_S + o0_0;
        const uint8_t* p1_0 = u.sw[0] + (size_t) wr1 * SB_S + o1_0;
        const uint8_t* p0_1 = u.sw[1] + (size_t) wr0 * SB_S + o0_1;
        const uint8_t* p1_1 = u.sw[1] + (size_t) wr1 * SB_S + o1_1;

        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        if constexpr (kGroupB) {
            constexpr int kTree4[4] = {0, 2, 1, 3};
            float q_tmp[4], q_p0[4];
#pragma unroll 1
            for (int qi = 0; qi < 4; ++qi) {
                const int q4 = kTree4[qi];
                float j_tmp[4], j_p0[4], wq[4];
#pragma unroll 1
                for (int ji = 0; ji < 4; ++ji) {
                    const int j = kTree4[ji];
                    const int b0 = 2 * j, b1 = 2 * j + 1;
                    float t0[4] = {0.f, 0.f, 0.f, 0.f};
                    float t1[4] = {0.f, 0.f, 0.f, 0.f};
                    w64_tc_exact_q45k_accum<TD>(
                        p0_0, p1_0, j, q4,
                        reinterpret_cast<const uint32_t*>(s_xq4[0][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[0][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b1][1]),
                        s_dx[0][b0], s_dx[0][b1],
                        &s_xsum8[((0 * 8 + b0) * 4 + q4) * kW64TcExactBN], &s_xsum8[((0 * 8 + b1) * 4 + q4) * kW64TcExactBN],
                        g, tig, t0);
                    w64_tc_exact_q45k_accum<TD>(
                        p0_1, p1_1, j, q4,
                        reinterpret_cast<const uint32_t*>(s_xq4[1][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0][1]),
                        reinterpret_cast<const uint32_t*>(s_xq4[1][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1][1]),
                        s_dx[1][b0], s_dx[1][b1],
                        &s_xsum8[((1 * 8 + b0) * 4 + q4) * kW64TcExactBN], &s_xsum8[((1 * 8 + b1) * 4 + q4) * kW64TcExactBN],
                        g, tig, t1);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float vj = __fadd_rn(t0[k], t1[k]);
                        if (ji == 0 || ji == 2) j_tmp[k] = vj;
                        else if (ji == 1) j_p0[k] = __fadd_rn(j_tmp[k], vj);
                        else wq[k] = __fadd_rn(j_p0[k], __fadd_rn(j_tmp[k], vj));
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (qi == 0 || qi == 2) q_tmp[k] = wq[k];
                    else if (qi == 1) q_p0[k] = __fadd_rn(q_tmp[k], wq[k]);
                    else acc[k] = __fadd_rn(q_p0[k], __fadd_rn(q_tmp[k], wq[k]));
                }
            }
        } else {
            float st[5][4];
#pragma unroll 1
            for (int step = 0; step < 32; ++step) {
                const int iqs = (int) (__brev((unsigned) step) >> 27);
                const int n = iqs >> 4;
                const int qhalf = (iqs & 15) >> 3;
                const int b0 = 4 * n + qhalf;
                const int b1 = b0 + 2;
                float v[4] = {0.f, 0.f, 0.f, 0.f};
                w64_tc_exact_q6k_accum(p0_0, p1_0, iqs,
                                       reinterpret_cast<const uint32_t*>(s_xq4[0][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b0][1]),
                                       reinterpret_cast<const uint32_t*>(s_xq4[0][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[0][b1][1]),
                                       s_dx[0][b0], s_dx[0][b1], g, tig, v);
                w64_tc_exact_q6k_accum(p0_1, p1_1, iqs,
                                       reinterpret_cast<const uint32_t*>(s_xq4[1][b0][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b0][1]),
                                       reinterpret_cast<const uint32_t*>(s_xq4[1][b1][0]), reinterpret_cast<const uint32_t*>(s_xq4[1][b1][1]),
                                       s_dx[1][b0], s_dx[1][b1], g, tig, v);
                int lvl = 0;
                int m = step;
                while (m & 1) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] = __fadd_rn(st[lvl][k], v[k]);
                    ++lvl;
                    m >>= 1;
                }
                if (lvl < 5) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) st[lvl][k] = v[k];
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[k] = v[k];
                }
            }
        }
        __syncthreads();

        const int t0 = 2 * tig, t1 = t0 + 1;
        if (t0 < r_cnt) { u.sout[t0][wr0] = acc[0]; u.sout[t0][wr1] = acc[2]; }
        if (t1 < r_cnt) { u.sout[t1][wr0] = acc[1]; u.sout[t1][wr1] = acc[3]; }
        __syncthreads();

        const int total_f4 = r_cnt * 16;
        if (tid < total_f4) {
            const int r = tid >> 4;
            const int c = (tid & 15) << 2;
            const int dst_row = s_dst[r];
            if (dst_row >= 0) {
                *reinterpret_cast<float4*>(out + (size_t) dst_row * (size_t) L.n_embd + m0 + c) =
                    *reinterpret_cast<const float4*>(&u.sout[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void) grp_ptr_; (void) ent_dst_; (void) total_ntiles_; (void) tile_desc_;
    (void) hq_; (void) L; (void) out_;
    __trap();
#endif
}

static bool moe_w64_tc_type_ok(int t, bool kqp_ext = false) noexcept {
    if (t == kW64TcQ4K || t == kW64TcQ5K
#ifdef STRATA_Q6K_EXPERTS
        || t == kW64TcQ6K
#endif
    ) return true;
    if (kqp_ext && (t == kW64TcQ2K || t == kW64TcQ3K || t == kW64TcIQ4XS || t == kW64TcQ2_0)) return true;
    return false;
}

static int moe_w64_tc_mode(int& sm_cnt_out, bool exp_mode_default_ok) {
    const char* e = std::getenv("STRATA_MOE_W64_TC");
    int want = -1;
    if (e != nullptr && e[0] != 0) {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (strata::core::kqp_parallel_moe_mode() > 0 && exp_mode_default_ok) {
        // STRATA_KQP_PARALLEL=1 opt-in:
        //   EXACT mode (default): mode 10 = 0-ULP exact multiplicity-bucketed (tc_min=4 default), mode 11 = 0-ULP all-TC.
        //   FAST mode:            mode 8  = fast multiplicity-bucketed, mode 9 = fast all-TC.
        if (strata::core::kqp_parallel_fast()) {
            want = (strata::core::kqp_parallel_moe_mode() == 2) ? 9 : 8;
        } else {
            want = (strata::core::kqp_parallel_moe_mode() == 2) ? 11 : 10;
        }
    } else if (!exp_mode_default_ok) {
        return 0;   // Non-default explicit STRATA_EXP_MODE (!= 8) disables auto-dispatch
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64];   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    static std::atomic<int> sm_cache[64];
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, mnr = 0, sms = 0;
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok_bin = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                            strata::cc_major_of(maj) >= 8 && sms > 0 &&
                            cudaFuncGetAttributes(&fa0, moe_tc_kq_gu_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                            cudaFuncGetAttributes(&fa1, moe_tc_kq_down_kernel<kW64TcQ4K>) == cudaSuccess &&
                            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok_bin) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            sm_cache[dev].store(sms, std::memory_order_relaxed);
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    sm_cnt_out = sm_cache[dev].load(std::memory_order_relaxed);
    if (sm_cnt_out <= 0) sm_cnt_out = 1;
    if (want > 0) return want;
#ifdef STRATA_RTX30_CUDA
    // Default mode 1 on desktop sm_120 (#8211 opt-in) or sm_86 under STRATA_RTX30_Q4=1 fast mode
    // (measured -17.1% at T=64 on RTX 3090 vs base, rel_rms <= 1e-4; never enabled in _EXACT=1):
    // 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid).
    if (c == 2) return 1;
    if (c == 1 && strata::core::rtx30_q4_fast(dev) &&
        strata::core::rtx30_q4_feature_fast("STRATA_RTX30_Q4_MOE_W64_TC", true)) {
        return 1;
    }
    return 0;
#else  // not STRATA_RTX30_CUDA: the base text
    // Default mode 1 on desktop sm_120 (#8211 opt-in): 1-launch All-TC (cp.async.cg + swizzled SMEM + persistent grid),
    // eliminating all cold DP4A launches and 8,192-16,384 mostly-empty cold CTAs at T>=32!
    return c == 2 ? 1 : 0;
#endif  // STRATA_RTX30_CUDA
}

// Returns:
//   0 = skipped (caller runs standard mode-8 for all experts)
//   1 = ALL experts GU+Down complete in TC (caller returns immediately)
//   2 = ALL experts GU complete in TC, Down delegated to mode-8 (mode=3/4 Q6_K Down)
//   3 = HOT experts (cnt >= min_cnt) GU+Down complete in TC; caller runs compact cold-only (cnt < min_cnt) mode-8 GU+Down (mode=5/6/7/8/10)
//   4 = HOT experts (cnt >= min_cnt) GU complete in TC; caller runs compact cold-only mode-8 GU + full mode-8 Q6_K Down (mode=7 Q6_K)
static int launch_moe_w64_tc_kq(
    const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch, float* out,
    bool hot_cold_ok, cudaStream_t s,
    const int32_t** cold_count_out = nullptr, const int32_t** cold_idx_out = nullptr,
    bool* kqp_bucketed_out = nullptr) {
    if (kqp_bucketed_out != nullptr) *kqp_bucketed_out = false;
    if (cap_entries < 32 || cap_entries > 4095 || cap_groups <= 0 || cap_groups > 1024) return 0;   // KQP-TAKE: the tile builder keeps at most 1024 groups (ng_ovf); more would leave experts uncomputed while this returns 1
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_embd % 256) != 0 || (L.n_ff % 256) != 0) return 0;
    if ((L.up_off & 15u) != 0 || (L.down_off & 15u) != 0) return 0;
    int sm_cnt = 1;
    // STRATA_SM120_PERF=1 sets STRATA_EXP_MODE=8 at startup; allow default auto-dispatch when exp_mode() == 8!
    const int mode = moe_w64_tc_mode(sm_cnt, exp_mode() == 8);
    (void) sm_cnt;
    if (mode <= 0) return 0;
    const bool exact_0ulp = (mode == 10 || mode == 11);
    const bool kqp_ext = (mode == 8 || mode == 9 || exact_0ulp);
    if (!moe_w64_tc_type_ok(L.gu_type, kqp_ext) || !moe_w64_tc_type_ok(L.d_type, kqp_ext)) return 0;
    if (exact_0ulp && (L.n_embd != 2048 || L.n_ff != 512)) return 0;
    // mode=1/2: 1-launch All-TC (Q4_K/Q5_K/Q6_K) at T>=32/48;
    // mode=3/4: all-TC GU + hybQ6 Down at T>=32/48;
    // mode=5/6: Hot/Cold cnt>=9 disjoint split (hot TC + compact cold-group descriptor DP4A) at T>=32/48;
    // mode=7:   Hot/Cold cnt>=9 disjoint split at T>=32 with hybQ6;
    // mode=8:   KQP fast multiplicity-bucketed (m=1..tc_min-1 DP4A / m>=tc_min TC) for T>=8 across 10,11,12,13,14,23,42;
    // mode=9:   KQP fast All-TC (m>=1 TC) for T>=8 across 10,11,12,13,14,23,42;
    // mode=10:  KQP EXACT 0-ULP multiplicity-bucketed (tc_min=4 default) for T>=4..128 across 10,11,12,13,14,23,42;
    // mode=11:  KQP EXACT 0-ULP All-TC (m>=1 TC) for T>=4..128 across 10,11,12,13,14,23,42.
    const char* tc_min_env = std::getenv("STRATA_KQP_PARALLEL_MOE_TC_MIN");
    const bool tc_min_set = (tc_min_env != nullptr && tc_min_env[0] != '\0');
    // In fast auto mode, Q3_K (type 11) stays on compact DP4A (measured -2.2% faster than Q3_K TC at U=211, T=64),
    // while Q2_K/Q2_0/IQ4_XS/Q4_K/Q5_K/Q6_K take Swap-AB INT8 TC (-4.5% to -20.0%).
    const bool q3k_auto_dp4a = (mode == 8) && (L.gu_type == 11 || L.d_type == 11) && !tc_min_set;
    const auto is_fast_g8 = [](int t) { return t == kW64TcIQ4XS || t == kW64TcQ2K || t == kW64TcQ2_0; };
    const bool exact_all_tc = (mode == 10) && !tc_min_set && is_fast_g8(L.gu_type) && is_fast_g8(L.d_type);
    const bool exact_gu_dp4a = (mode == 10) && !tc_min_set &&
                               (L.gu_type == kW64TcQ4K || L.gu_type == kW64TcQ5K || L.gu_type == kW64TcQ6K);
    const bool hot_only = (mode >= 5 && mode != 9 && mode != 11) && !exact_all_tc;
    if (hot_only && !hot_cold_ok) return 0;
    const int min_ent = exact_0ulp ? 32 : (kqp_ext ? 64 : ((mode == 2 || mode == 4 || mode == 6) ? 384 : 256));
    if (cap_entries < min_ent) return 0;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    int min_cnt = 1;
    if (mode == 10) {
        if (tc_min_set) {
            min_cnt = std::atoi(tc_min_env) < 1 ? 1 : std::atoi(tc_min_env);
        } else if (exact_all_tc) {
            min_cnt = 1;      // IQ4_XS/Q2_K/Q2_0 pairs (23/40 GSQ-RCO-Q4_K_S layers): single-launch 0-ULP All-TC (-12%..-14%)
        } else if (exact_gu_dp4a) {
            min_cnt = 9999;   // Q4_K/Q5_K/Q6_K GU (3/40 layers): compact DP4A stays faster than 32-MMA m16n8k16 GU
        } else {
            min_cnt = 4;      // (IQ4_XS, Q4_K) 10/40 & (Q3_K, IQ4_XS) 4/40: bucketed 0-ULP TC at cnt>=4 (-7%..-12%)
        }
    } else if (mode == 8) {
        min_cnt = q3k_auto_dp4a ? 9999 : strata::core::kqp_parallel_moe_tc_min();
    } else {
        min_cnt = hot_only ? 9 : 1;
    }
    // Phase 2C safety fix: always size max_tiles = cap_entries so lowering min_cnt (e.g., 256 groups of 2 at T=64)
    // can NEVER overflow tile_desc[].
    const int max_tiles = (int) cap_entries;
    const size_t desc_bytes = ((size_t) max_tiles * sizeof(uint32_t) + 15u) & ~(size_t) 15u;
    const size_t cold_bytes = hot_only ? ((size_t) cap_groups * sizeof(int32_t)) : 0u;
    if (16u + desc_bytes + cold_bytes > 3u * fa) return 0;

    int32_t* total_ntiles = reinterpret_cast<int32_t*>(scratch);
    int32_t* total_ncold = hot_only ? (total_ntiles + 1) : nullptr;
    int32_t* overflow_flag = total_ntiles + 2;
    uint32_t* tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 16u);
    int32_t* cold_grp_idx = hot_only ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + 16u + desc_bytes) : nullptr;
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3u * fa);

    if (cold_count_out != nullptr) *cold_count_out = total_ncold;
    if (cold_idx_out != nullptr) *cold_idx_out = cold_grp_idx;
    if (kqp_bucketed_out != nullptr) *kqp_bucketed_out = (mode == 8 || mode == 10);

    // CUDA-Graph-safe compact persistent grid.y (bounded <= 256 for All-TC, <= 128 for bucketed/hot):
    // handles any total_ntiles up to max_tiles via grid-strided loop while slashing empty CTAs!
    const int grid_y = hot_only ? (max_tiles < 128 ? max_tiles : 128)
                                : (max_tiles < 256 ? max_tiles : 256);
    const dim3 grid_gu((unsigned) (L.n_ff >> 5), (unsigned) grid_y);
    const dim3 grid_dn((unsigned) (L.n_embd >> 6), (unsigned) grid_y);

    const int tile_n = exact_0ulp ? kW64TcExactBN : kW64TcBN;
    launch_pdl(moe_tc_kq_build_tiles_kernel, dim3(1), dim3(512), 0, s,
               grp_start, n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx, overflow_flag,
               (int) cap_groups, max_tiles, min_cnt, tile_n);

    // If min_cnt > cap_entries (e.g. STRATA_KQP_PARALLEL_MOE_TC_MIN=9999 for DP4A-only exact), skip launching empty TC grids!
    const bool skip_tc = (hot_only && min_cnt > (int) cap_entries);
    if (!skip_tc) {
        if (exact_0ulp) {
            switch (L.gu_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ2K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ3K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcIQ4XS>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ2_0>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                default: return 0;
            }
        } else {
            switch (L.gu_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ3K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcIQ4XS>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2_0>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                default: return 0;
            }
        }
    }

    if ((mode == 3 || mode == 4 || mode == 7) && L.d_type == kW64TcQ6K) return hot_only ? 4 : 2;

    if (!skip_tc) {
        if (exact_0ulp) {
            switch (L.d_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ2K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ3K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcIQ4XS>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ2_0>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                default: return 0;
            }
        } else {
            switch (L.d_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ3K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcIQ4XS>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2_0>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                default: return 0;
            }
        }
    }
    return hot_only ? 3 : 1;
}

}  // namespace
#endif
