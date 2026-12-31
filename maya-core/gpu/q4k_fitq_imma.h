// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_imma.h - NVIDIA cc >= 8.0 (Ampere / Ada / Hopper / Blackwell) INT8 Tensor Core IMMA fast path for
// FITQ 1.0 matrices (packed t2..t6 and plain8):
//   - Hardware PTX mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 and cp.async.cg.shared.global behind a small
//     abstraction whose emulated form executes the exact same tile indexing, layout order, split-K, and fused epilogue
//     under CPU emulation (-DQ4_GPU_EMU -DQ4_EMU_WARP=32).
//   - Integer-exact: recovers exact signed int32 dot products bit-identical to q4k_fitq_dp4a_mm + q4k_fitq_a8_finalize
//     and the CPU integer reference across all codes, shapes, split-K values, and unit counts.
//   - Decode & verify window (T <= 16, dense, per-slot MoE, and device-grouped verify MoE): q4k_fitq_imma_mv<128, 1|2>
//     with register-to-MMA tile decode, self-zeroing atomic int32 split-K, and zero-barrier in-warp FWHT epilogue.
//   - Prompt reading (dense T > 16 and grouped MoE prefill): q4k_fitq_imma_gemm<128, 64> and <256, 128> with BK = 64,
//     double-buffered cp.async staging, 1 barrier per K-chunk, bank-conflict-free SMEM, L2-scaled swizzle, and fused
//     in-warp FWHT epilogue (handles all power-of-2 rot_out in 1..128 and arbitrary multiples of 16 for N and K).
//   - Sized exclusively from q4_gpu_caps and tensor shape (no architecture-name checks, no fixed-card constants).
//   - 64-bit pointer arithmetic everywhere (clean under Blackwell SASS pointer scans).
//   - Compiles cleanly as a no-op stub under HIP, SYCL, CUDA < sm_80, and CPU emulation w16/w64.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_imma_plan.h"

#include <cstddef>
#include <cstdint>

// Compile the active IMMA device body on CUDA sm_80+ (real PTX) and CPU emulation w32 (emulated MMA).
#ifndef Q4K_FITQ_IMMA_HOST_ENABLED
#    if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)) || (defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32))
#        define Q4K_FITQ_IMMA_HOST_ENABLED 1
#    else
#        define Q4K_FITQ_IMMA_HOST_ENABLED 0
#    endif
#endif

#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
#    define Q4K_FITQ_IMMA_HW 1
#    define Q4K_FITQ_IMMA_ACTIVE 1
#elif defined(Q4_GPU_EMU) && (Q4_WARP == 32)
#    define Q4K_FITQ_IMMA_EMU 1
#    define Q4K_FITQ_IMMA_ACTIVE 1
#else
#    define Q4K_FITQ_IMMA_ACTIVE 0
#endif

// Device-grouped verify-window MoE tile (up to 8 slots sharing one expert).
struct q4k_imma_gtile {
    int32_t expert;
    int32_t count;       // 1..8
    int32_t x_row[8];    // row index in xq / x_scale / x_sum
    int32_t y_row[8];    // output slot index in y_moe
};

// The grouper, per-warp reductions and split-K partials share this bound.
// A supplied selection may contain the same expert more than once per token.
Q4_HD int32_t q4k_fitq_imma_tile_capacity(int32_t t_count) {
    return t_count <= 4 ? 4 : 8;
}

struct q4a_fitq_imma_group {
    const int32_t * sel     = nullptr;  // [T][lsel]
    q4k_imma_gtile * tiles  = nullptr;  // [max_tiles]
    int32_t *       n_tiles = nullptr;  // [1] output tile count
    int32_t         t_off   = 0;
    int32_t         t_count = 0;
    int32_t         k_il    = 1;
    int32_t         lsel    = 0;
    int32_t         shared_x = 0;
};

struct q4a_fitq_imma_mv {
    q4a_mm                 mm{};               // mode 0 (dense)
    q4_wdesc               w{};                // modes 1 & 3 (MoE)
    const int32_t *        xq        = nullptr;
    const float *          x_scale   = nullptr;
    const int32_t *        x_sum     = nullptr;
    const int32_t *        sel       = nullptr;  // mode 1: expert ids [T][lsel]
    const q4k_imma_gtile * gtiles    = nullptr;  // mode 3: device-grouped verify tiles
    const int32_t *        gn_tiles  = nullptr;  // mode 3: device tile count [1]
    float *                y_moe     = nullptr;  // modes 1 & 3 output
    int32_t *              acc_i32   = nullptr;  // persistent zero-initialized atomic split-K buffer
    uint32_t *             done_cnt  = nullptr;  // persistent zero-initialized per-slab completion counters
    int32_t                ldy_moe   = 0;
    int32_t                t_off     = 0;
    int32_t                t_count   = 0;
    int32_t                k_il      = 1;
    int32_t                lsel      = 0;
    int32_t                ks        = 1;
    int32_t                mode      = 0;        // 0 = dense, 1 = per-slot MoE, 3 = grouped-verify MoE
    int32_t                shared_x  = 0;
};

struct q4a_fitq_imma_gemm {
    q4a_mm          mm{};
    const int32_t * xq      = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *   x_scale = nullptr;  // per-row activation scale [rows]
    const int32_t * x_sum   = nullptr;  // per-row exact int32 sum of int8 xq [rows]
    int32_t         t_off   = 0;        // starting token (grouped == 0) or tile offset (grouped == 1)
    int32_t         t_count = 0;        // tokens in chunk (grouped == 0) or tiles in batch (grouped == 1)
    int32_t         gm      = 4;        // L2-scaled M-swizzle group height (grouped == 0)
    int32_t         grouped  = 0;        // 0 = dense 2-D, 1 = grouped MoE prefill tiles (nc <= 64)
    int32_t         k0_div   = 0;        // grouped == 1 shared-input divisor (k0): xrow = cols[out_col0 + tok] / k0_div
    uint8_t         contig_y = 0;        // 1 = write outputs to out_col directly (bypass mm.cols scatter)
};

constexpr int q4k_fitq_imma_group_nt  = 64;
constexpr int q4k_fitq_imma_mv_nt     = 128;  // 4 warps per 128-row slab
constexpr int q4k_fitq_imma_gemm64_nt = 128;  // 4 warps (2x2) covering 128 x 64
constexpr int q4k_fitq_imma_gemm128_nt = 256; // 8 warps (2x4) covering 128 x 128
constexpr int q4k_fitq_imma_gemm_rep_str = 16;  // repacked XOR-swizzled stride (64 B/row, 0 bank conflicts, 32 KiB SMEM)

Q4_HD size_t q4k_fitq_imma_gemm_rep_lds(int32_t bn) {
    // Double-buffered K-loop: 2 * (128 + bn) * 64 B (bn=64: 24,576 B; bn=128: 32,768 B); epilogue c_lds = 32,768 B.
    // +32 B tail holds CTA-uniform tile metadata across the K-loop so zero epilogue regs stay live (STACK:0).
    const size_t kloop = 2u * (size_t) (128 + bn) * (size_t) q4k_fitq_imma_gemm_rep_str * sizeof(uint32_t);
    const size_t epi   = 64u * 128u * sizeof(int32_t);
    return (kloop > epi ? kloop : epi) + 32u;
}

Q4_HD size_t q4k_fitq_imma_mv_lds(int32_t tn_tiles) {
    // s_acc[4 warps][tn_tiles * 8 tokens][128 rows] int32 + 16 B last-arriver flag
    // TN=1: 16,400 B; TN=2: 32,784 B (both <= 48 KiB default SMEM).
    return q4k_fitq_align16(4u * (size_t) (tn_tiles * 8) * 128u * sizeof(int32_t)) + 16u;
}

// Planner bounds derived from instruction, file format, and SM register-file geometry:
//   - mv_max_t = 16:      2 * 8-col MMA N-tiles (TN <= 2); largest token batch imma_mv accepts.
//   - min_kc_split = 4:   4 K-chunks = 1 full 4-warp pass (256 cols) so every warp executes >= 1 K-chunk per split.
//   - max_wg_per_sm = 4:  512 threads/SM (4 CTAs * 128 threads, matching ~80-reg/thread SM register-file concurrency).
//   - max_splits = 16:    upper bound on atomic split-K reduction contention per 128-row slab.
//   - default_cu = 32:    fallback unit count when caps->n_cu is unset (matches q4_fitq_eff_cu).
constexpr int32_t q4k_fitq_imma_mv_max_t      = 16;
constexpr int32_t q4k_fitq_imma_min_kc_split  = 4;
constexpr int32_t q4k_fitq_imma_max_wg_per_sm = 4;
constexpr int32_t q4k_fitq_imma_max_splits    = 16;

// ----------------------------------------------------------------------------------------------------------------
// Capability-driven planners (all parameters derived from q4_gpu_caps and tensor shape; zero hardware constants)

inline int32_t q4k_fitq_imma_plan_ks(int32_t N, int32_t n_slots, int32_t K, int32_t tn_tiles, const q4_gpu_caps * caps,
                                     int32_t max_slabs) {
    const int64_t n_slabs = q4_fitq_cdiv_i64(N, 128);
    const int64_t n_kc    = q4_fitq_cdiv_i64(K, 64);
    if (n_slabs <= 0 || n_kc <= 0 || n_slots <= 0 || max_slabs <= 0) {
        return 1;
    }
    if (n_slabs > static_cast<int64_t>(max_slabs) / static_cast<int64_t>(n_slots)) {
        return 1;
    }
    const int64_t active  = n_slabs * static_cast<int64_t>(n_slots);
    const int32_t reg_wgs = (caps != nullptr && caps->smem_per_sm > 0u) ? q4k_fitq_imma_max_wg_per_sm : 2;
    return q4k_fitq_plan_ks_core(active, static_cast<int32_t>(n_kc), q4k_fitq_imma_min_kc_split,
                                 q4k_fitq_imma_max_splits, reg_wgs, q4k_fitq_imma_mv_lds(tn_tiles), caps);
}

// Decide whether dense CUDA FITQ should prefer coalesced cu_slab128 (zero-memset pre-zeroed sk_view + split-K)
// over imma_mv or under-occupied imma_gemm, derived purely from q4_gpu_caps and tensor shape:
//   1. Always prefer cu_slab128 for tn <= imma_gemm_min_t (default 16, matching the non-IMMA path): covers both
//      T = 1..8 decode/verify and multi-stream MTP eh_proj_hidden at verify T = 3..4 (a.T = 4*T = 12..16),
//      eliminating imma_mv<2> + transient MemsetAsync nodes from captured verify-window CUDA graphs.
//   2. When MAYA_Q4_FITQ_TC_MIN_T is not overridden and tn <= 32 (up to verify T = 8 * hc = 4), also prefer
//      cu_slab128 when imma_gemm cannot place 1 CTA per SM (n_slabs * ceil(tn / bn) < eff_cu) and cu_slab128's
//      active slabs fit the pre-zeroed split-K table (n_slabs * gz <= sk_cap_slabs), so split-K fills all SMs.
inline bool q4k_fitq_imma_prefer_cu_slab128(int32_t N, int32_t K, int32_t tn, int32_t rot_out, int32_t imma_gemm_min_t,
                                            bool tc_min_t_overridden, int32_t sk_cap_slabs, const q4_gpu_caps * caps) {
    if (tn <= 0 || (rot_out > 1 && rot_out != 128) || (N & 127) != 0 || (K & 15) != 0) {
        return false;
    }
    if (tn <= imma_gemm_min_t) {
        return true;
    }
    if (tc_min_t_overridden || tn > 32) {
        return false;
    }
    const int32_t eff_cu  = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : q4k_fitq_imma_default_cu;
    const int32_t n_slabs = N >> 7;
    const int32_t bn      = q4k_fitq_imma_plan_bn(N, tn, caps);
    const int64_t n_n     = q4_fitq_cdiv_i64(tn, bn);
    const int32_t tc      = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
    const int64_t gz      = q4_fitq_cdiv_i64(tn, tc);
    return ((int64_t) n_slabs * n_n < (int64_t) eff_cu) && (sk_cap_slabs > 0) &&
           ((int64_t) n_slabs * gz <= (int64_t) sk_cap_slabs);
}

// LLC/L2-scaled M-slab swizzle height (clamped to [2, 16]), sized from caps->cache_bytes() (1 = no swizzle when unknown).
inline int32_t q4k_fitq_imma_plan_swizzle(int32_t K, const q4_gpu_caps * caps, int32_t code = 4) {
    const size_t cache = caps != nullptr ? caps->cache_bytes() : 0u;
    if (cache == 0u) {
        return 1;
    }
    const size_t bpe_x128 = (code < 0) ? 128u : 64u;
    const size_t strip    = (size_t) (K > 0 ? K : 2048) * bpe_x128;
    int32_t      gm       = (int32_t) ((cache / 2u) / (strip > 0u ? strip : 1u));
    if (gm < 2) {
        gm = 2;
    } else if (gm > 16) {
        gm = 16;
    }
    return gm;
}

// ----------------------------------------------------------------------------------------------------------------
// Matrix-unit & async-copy abstraction (hardware PTX on sm_80+; exact warp-32 emulation under Q4_GPU_EMU)

#if Q4K_FITQ_IMMA_ACTIVE

#if defined(Q4K_FITQ_IMMA_EMU)
Q4_DEV int32_t q4k_imma_dot4_u8s8(uint32_t u, uint32_t s) {
    int32_t acc = 0;
    Q4_UNROLL for (int b = 0; b < 4; ++b) {
        const int32_t wu = (int32_t) ((u >> (b * 8)) & 0xFFu);
        const int32_t xs = (int32_t) (int8_t) ((s >> (b * 8)) & 0xFFu);
        acc += wu * xs;
    }
    return acc;
}
#endif

// Warp-synchronous INT8 Tensor Core instruction:
//   D[16x8 s32] = A[16x32 u8, row-major] * B[32x8 s8, col-major] + C[16x8 s32]
// Fragment layout (PTX ISA mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32, lane = 4*g + t, g=0..7, t=0..3):
//   a0: A[g,   4t..4t+3],  a1: A[g+8, 4t..4t+3],  a2: A[g,   16+4t..19+4t],  a3: A[g+8, 16+4t..19+4t]
//   b0: B[4t..4t+3,   g],  b1: B[16+4t..19+4t, g]
//   d0: D[g,   2t],  d1: D[g,   2t+1],  d2: D[g+8, 2t],  d3: D[g+8, 2t+1]
Q4_DEV void q4k_imma_m16n8k32_u8s8(const q4_item & it, int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
                                   uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                   int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(Q4K_FITQ_IMMA_HW)
    (void) it;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    // Emulated warp-synchronous m16n8k32.u8.s8 (CPU-emu executes one block at a time; 2 warp barriers make this
    // both 16x faster than 32 shuffles and safe under fibers and Q4_EMU_THREADS=1 / ASan / TSan).
    static uint32_t emu_frag[Q4_NT_MAX][6];
    const int32_t   tid  = it.tid();
    const int32_t   w0   = tid & ~31;
    const int32_t   lane = tid & 31;
    const int32_t   g    = lane >> 2;
    const int32_t   t    = lane & 3;
    emu_frag[tid][0]     = a0;
    emu_frag[tid][1]     = a1;
    emu_frag[tid][2]     = a2;
    emu_frag[tid][3]     = a3;
    emu_frag[tid][4]     = b0;
    emu_frag[tid][5]     = b1;
    (void) q4_shfl(it, 0, 0);
    int32_t       s0 = c0, s1 = c1, s2 = c2, s3 = c3;
    const int32_t n0 = t << 1;
    const int32_t n1 = n0 + 1;
    Q4_UNROLL for (int32_t k = 0; k < 4; ++k) {
        const int32_t  src_a  = w0 + ((g << 2) | k);
        const int32_t  src_b0 = w0 + ((n0 << 2) | k);
        const int32_t  src_b1 = w0 + ((n1 << 2) | k);
        const uint32_t aa0    = emu_frag[src_a][0];
        const uint32_t aa1    = emu_frag[src_a][1];
        const uint32_t aa2    = emu_frag[src_a][2];
        const uint32_t aa3    = emu_frag[src_a][3];
        const uint32_t bb00   = emu_frag[src_b0][4];
        const uint32_t bb01   = emu_frag[src_b0][5];
        const uint32_t bb10   = emu_frag[src_b1][4];
        const uint32_t bb11   = emu_frag[src_b1][5];
        s0 += q4k_imma_dot4_u8s8(aa0, bb00) + q4k_imma_dot4_u8s8(aa2, bb01);
        s1 += q4k_imma_dot4_u8s8(aa0, bb10) + q4k_imma_dot4_u8s8(aa2, bb11);
        s2 += q4k_imma_dot4_u8s8(aa1, bb00) + q4k_imma_dot4_u8s8(aa3, bb01);
        s3 += q4k_imma_dot4_u8s8(aa1, bb10) + q4k_imma_dot4_u8s8(aa3, bb11);
    }
    (void) q4_shfl(it, 0, 0);
    d0 = s0;
    d1 = s1;
    d2 = s2;
    d3 = s3;
#endif
}

Q4_DEV void q4k_imma_cp_async16(void * dst_smem, const void * src_gmem, bool valid) {
#if defined(Q4K_FITQ_IMMA_HW)
    const uint32_t addr = (uint32_t) __cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src_gmem), "r"(valid ? 16 : 0)
                 : "memory");
#else
    uint4 * dst = reinterpret_cast<uint4 *>(dst_smem);
    if (valid) {
        *dst = *reinterpret_cast<const uint4 *>(src_gmem);
    } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

Q4_DEV void q4k_imma_cp_commit() {
#if defined(Q4K_FITQ_IMMA_HW)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N_WAIT>
Q4_DEV void q4k_imma_cp_wait() {
#if defined(Q4K_FITQ_IMMA_HW)
    if constexpr (N_WAIT == 0) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    }
#endif
}

Q4_DEV void q4k_imma_threadfence() {
    __threadfence();
}

Q4_DEV int32_t q4k_imma_atomic_add_i32(int32_t * p, int32_t v) {
    return (int32_t) atomicAdd(p, v);
}

Q4_DEV uint32_t q4k_imma_atomic_add_u32(uint32_t * p, uint32_t v) {
    return (uint32_t) atomicAdd(p, v);
}

Q4_DEV int32_t q4k_imma_atomic_exch_i32(int32_t * p, int32_t v) {
    return (int32_t) atomicExch(p, v);
}

// ----------------------------------------------------------------------------------------------------------------
// Shared row-map lookup & zero-barrier in-warp FWHT epilogue (handles all power-of-2 rot_out in 1..128)

Q4_DEV int32_t q4k_imma_strip_raw_r0(const q4_fitq_slice_desc & d, int32_t N, int32_t log_m0, int32_t st) {
    const int32_t lr = log_m0 + (st << 4);
    if (lr >= N) {
        return -1;
    }
    const int32_t lb = (d.row_block > 0) ? (lr / d.row_block) : 0;
    const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
    return (d.row_block > 0) ? (rb * d.row_block + (lr - lb * d.row_block)) : lr;
}

// Single shared epilogue used by both imma_mv and imma_gemm so operation order is 100% identical across all T.
// Input dv holds four unsigned-weight dot products sum(q * xq) for rows r_base + {0,1,2,3} (lane * 4 + {0..3}).
// Recovers exact signed int32 dot_s8 = (int32_t)((uint32_t)dot_u8 - ((uint32_t)x_sum << 7)) before float conversion,
// matching q4k_fitq_dp4a_mm + q4k_fitq_a8_finalize bit-for-bit.
Q4_DEV void q4k_fitq_imma_epilogue_warp(const q4_item & it, int32_t lane, int32_t log_m0, int32_t m_valid,
                                        const float sr[4], uint32_t sign_mask, const q4_fitq_slice_desc & d, int4 dv,
                                        float xs, int32_t xsum_i, const q4a_mm & mm, int32_t out_col, bool use_mm,
                                        float * y_moe, int32_t ldy_moe, bool contig_y = false) {
    const uint32_t shift_u = (uint32_t) xsum_i << 7;
    const int32_t  d0      = (int32_t) ((uint32_t) dv.x - shift_u);
    const int32_t  d1      = (int32_t) ((uint32_t) dv.y - shift_u);
    const int32_t  d2      = (int32_t) ((uint32_t) dv.z - shift_u);
    const int32_t  d3      = (int32_t) ((uint32_t) dv.w - shift_u);

    const bool  is_plain  = (d.code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;
    const float xsum_f    = (float) xsum_i;
    const float us        = unit * xs;
    const float bias      = centre_s8 * xsum_f;

    float v0 = ((float) d0 - bias) * (us * sr[0]);
    float v1 = ((float) d1 - bias) * (us * sr[1]);
    float v2 = ((float) d2 - bias) * (us * sr[2]);
    float v3 = ((float) d3 - bias) * (us * sr[3]);

    if (d.rot_out > 1) {
        if (d.rot_out >= 2) {
            const float a0 = v0 + v1, a1 = v0 - v1;
            const float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0;
            v1 = a1;
            v2 = a2;
            v3 = a3;
        }
        if (d.rot_out >= 4) {
            const float b0 = v0 + v2, b2 = v0 - v2;
            const float b1 = v1 + v3, b3 = v1 - v3;
            v0 = b0;
            v1 = b1;
            v2 = b2;
            v3 = b3;
        }
        if (d.rot_out >= 8) {
            const int32_t max_s = d.rot_out >> 3;  // 1 (rot=8), 2 (16), 4 (32), 8 (64), 16 (128)
            Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
                if (s <= max_s) {
                    const bool  hi = (lane & s) != 0;
                    const float o0 = q4_shfl_xor(it, v0, s);
                    const float o1 = q4_shfl_xor(it, v1, s);
                    const float o2 = q4_shfl_xor(it, v2, s);
                    const float o3 = q4_shfl_xor(it, v3, s);
                    v0             = hi ? (o0 - v0) : (v0 + o0);
                    v1             = hi ? (o1 - v1) : (v1 + o1);
                    v2             = hi ? (o2 - v2) : (v2 + o2);
                    v3             = hi ? (o3 - v3) : (v3 + o3);
                }
            }
        }
        const float inv_s = q4k_fitq_inv_sqrt_pow2(d.rot_out);
        v0 *= inv_s;
        v1 *= inv_s;
        v2 *= inv_s;
        v3 *= inv_s;
        if (sign_mask & 1u) v0 = -v0;
        if (sign_mask & 2u) v1 = -v1;
        if (sign_mask & 4u) v2 = -v2;
        if (sign_mask & 8u) v3 = -v3;
    }

    const int32_t r_base = lane << 2;
    if (use_mm) {
        if (mm.epi == q4_epi_bf16 && r_base + 3 < m_valid) {
            q4k_fitq_store_epi4_bf16(mm, log_m0 + r_base, out_col, v0, v1, v2, v3, contig_y);
        } else if ((mm.epi == q4_epi_none || mm.epi == q4_epi_scale || mm.epi == q4_epi_col) &&
                   r_base + 3 < m_valid) {
            q4k_fitq_store_epi4_f32(mm, log_m0 + r_base, out_col, v0, v1, v2, v3, contig_y);
        } else {
            if (r_base + 0 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 0, out_col, v0, contig_y);
            if (r_base + 1 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 1, out_col, v1, contig_y);
            if (r_base + 2 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 2, out_col, v2, contig_y);
            if (r_base + 3 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 3, out_col, v3, contig_y);
        }
    } else {
        float * dst = y_moe + (int64_t) out_col * (int64_t) ldy_moe + (int64_t) (log_m0 + r_base);
#if defined(Q4K_FITQ_IMMA_HW)
        if (r_base + 3 < m_valid && (((uintptr_t) dst) & 15u) == 0u) {
            *reinterpret_cast<float4 *>(dst) = make_float4(v0, v1, v2, v3);
        } else
#endif
        {
            if (r_base + 0 < m_valid) dst[0] = v0;
            if (r_base + 1 < m_valid) dst[1] = v1;
            if (r_base + 2 < m_valid) dst[2] = v2;
            if (r_base + 3 < m_valid) dst[3] = v3;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Register-to-MMA streaming tile decoder for imma_mv (lane (g, t) owns 16x16 file tile (band g, k-tile t))

Q4_DEV void q4k_imma_q3_coarse_row(uint32_t c0, uint32_t c1, uint32_t & cv0, uint32_t & cv1, uint32_t & cv2,
                                   uint32_t & cv3) {
    const uint32_t x0 = (c0 << 8) | (c1 >> 24);
    const uint32_t x1 = (c0 << 16) | (c1 >> 16);
    const uint32_t x2 = (c0 << 24) | (c1 >> 8);
    const uint32_t x3 = c1;
    const uint32_t a0 = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
    const uint32_t a1 = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
    const uint32_t a2 = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
    const uint32_t a3 = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;
    cv0               = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
    cv1               = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
    cv2               = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
    cv3               = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);
}

// Feed one decoded row-pair (even row q0..q3, odd row r0..r3) into TN token-tiles (2*TN mma.m16n8k32 ops).
template <int TN>
Q4_DEV void q4k_imma_feed_pair(const q4_item & it, int32_t j, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3,
                               uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3, const uint4 xv[TN],
                               int32_t acc[TN][8][4]) {
    Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
        q4k_imma_m16n8k32_u8s8(it, acc[ti][j][0], acc[ti][j][1], acc[ti][j][2], acc[ti][j][3], q0, r0, q1, r1,
                               xv[ti].x, xv[ti].y, acc[ti][j][0], acc[ti][j][1], acc[ti][j][2], acc[ti][j][3]);
        q4k_imma_m16n8k32_u8s8(it, acc[ti][j][0], acc[ti][j][1], acc[ti][j][2], acc[ti][j][3], q2, r2, q3, r3,
                               xv[ti].z, xv[ti].w, acc[ti][j][0], acc[ti][j][1], acc[ti][j][2], acc[ti][j][3]);
    }
}

template <int TN, int CODE>
Q4_DEV void q4k_fitq_imma_mv_kloop(const q4_item & it, const uint8_t * base, uint64_t off_streams, int32_t raw_r0_g,
                                   int32_t t_lane, int32_t K, int32_t n_kt, int32_t kc_b, int32_t kc_e, int32_t wid,
                                   const int32_t * xq, const int32_t x_row_g[TN], int32_t acc[TN][8][4]) {
    const int64_t k4     = (int64_t) (K >> 2);
    const bool    band_ok = (raw_r0_g >= 0);

    for (int32_t kc = kc_b + wid; kc < kc_e; kc += 4) {
        const int32_t kt    = (kc << 2) + t_lane;
        const bool    kt_ok = (kt < n_kt);
        const bool    w_ok  = band_ok && kt_ok;

        uint4 xv[TN];
        Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
            if (x_row_g[ti] >= 0 && kt_ok) {
                xv[ti] = *reinterpret_cast<const uint4 *>(xq + (int64_t) x_row_g[ti] * k4 + (int64_t) kt * 4LL);
            } else {
                xv[ti] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        if constexpr (CODE < 0) {
            // plain8: stream 2 rows (2 x uint4) per row-pair j -> minimal live registers.
            const uint8_t * const rbase =
                w_ok ? (base + off_streams + (uint64_t) raw_r0_g * (uint64_t) K + (uint64_t) kt * 16ull) : nullptr;
            Q4_UNROLL for (int32_t j = 0; j < 8; ++j) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
                if (w_ok) {
                    const uint4 ev = *reinterpret_cast<const uint4 *>(rbase + (uint64_t) (j * 2) * (uint64_t) K);
                    const uint4 od = *reinterpret_cast<const uint4 *>(rbase + (uint64_t) (j * 2 + 1) * (uint64_t) K);
                    q0 = ev.x;
                    q1 = ev.y;
                    q2 = ev.z;
                    q3 = ev.w;
                    r0 = od.x;
                    r1 = od.y;
                    r2 = od.z;
                    r3 = od.w;
                }
                q4k_imma_feed_pair<TN>(it, j, q0, q1, q2, q3, r0, r1, r2, r3, xv, acc);
            }
        } else if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
            // Q3 coarse streamed 2 words/row-pair (3 live coarse regs -> 0 spills!) + fine words streamed per row-pair.
            constexpr uint64_t tb = (CODE == 4) ? 128ull : (CODE == 5) ? 160ull : 192ull;
            const uint32_t * const tw =
                w_ok ? reinterpret_cast<const uint32_t *>(
                           base + off_streams +
                           ((uint64_t) (raw_r0_g >> 4) * (uint64_t) n_kt + (uint64_t) kt) * tb)
                     : nullptr;
            uint32_t c_prev = w_ok ? tw[15] : 0u;
            Q4_UNROLL for (int32_t j = 0; j < 8; ++j) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
                if (w_ok) {
                    const uint2    ce = *reinterpret_cast<const uint2 *>(tw + (j << 1));
                    uint32_t       cv0, cv1, cv2, cv3, dv0, dv1, dv2, dv3;
                    q4k_imma_q3_coarse_row(c_prev, ce.x, cv0, cv1, cv2, cv3);
                    q4k_imma_q3_coarse_row(ce.x, ce.y, dv0, dv1, dv2, dv3);
                    c_prev = ce.y;
                    if constexpr (CODE == 4) {
                        const uint2 fp = *reinterpret_cast<const uint2 *>(tw + 16 + (j << 1));
                        q0             = cv0 + 4u * (fp.x & 0x03030303u);
                        q1             = cv1 + 4u * ((fp.x >> 2) & 0x03030303u);
                        q2             = cv2 + 4u * ((fp.x >> 4) & 0x03030303u);
                        q3             = cv3 + 4u * ((fp.x >> 6) & 0x03030303u);
                        r0             = dv0 + 4u * (fp.y & 0x03030303u);
                        r1             = dv1 + 4u * ((fp.y >> 2) & 0x03030303u);
                        r2             = dv2 + 4u * ((fp.y >> 4) & 0x03030303u);
                        r3             = dv3 + 4u * ((fp.y >> 6) & 0x03030303u);
                    } else if constexpr (CODE == 5) {
                        const uint32_t u0 = tw[16 + j * 3 + 0];
                        const uint32_t u1 = tw[16 + j * 3 + 1];
                        const uint32_t u2 = tw[16 + j * 3 + 2];
                        q0                = 4u * cv0 + 7u * (u0 & 0x07070707u);
                        q1                = 4u * cv1 + 7u * ((u0 >> 3) & 0x07070707u);
                        q2                = 4u * cv2 + 7u * (u1 & 0x07070707u);
                        q3                = 4u * cv3 + 7u * ((u1 >> 3) & 0x07070707u);
                        const uint32_t f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                        const uint32_t f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                        r0                = 4u * dv0 + 7u * (u2 & 0x07070707u);
                        r1                = 4u * dv1 + 7u * ((u2 >> 3) & 0x07070707u);
                        r2                = 4u * dv2 + 7u * f2;
                        r3                = 4u * dv3 + 7u * f3;
                    } else {
                        const uint4 fv = *reinterpret_cast<const uint4 *>(tw + 16 + j * 4);
                        q0             = 4u * cv0 + 3u * (fv.x & 0x0F0F0F0Fu);
                        q1             = 4u * cv1 + 3u * ((fv.x >> 4) & 0x0F0F0F0Fu);
                        q2             = 4u * cv2 + 3u * (fv.y & 0x0F0F0F0Fu);
                        q3             = 4u * cv3 + 3u * ((fv.y >> 4) & 0x0F0F0F0Fu);
                        r0             = 4u * dv0 + 3u * (fv.z & 0x0F0F0F0Fu);
                        r1             = 4u * dv1 + 3u * ((fv.z >> 4) & 0x0F0F0F0Fu);
                        r2             = 4u * dv2 + 3u * (fv.w & 0x0F0F0F0Fu);
                        r3             = 4u * dv3 + 3u * ((fv.w >> 4) & 0x0F0F0F0Fu);
                    }
                }
                q4k_imma_feed_pair<TN>(it, j, q0, q1, q2, q3, r0, r1, r2, r3, xv, acc);
            }
        } else {
            // t2 (0), t2p5 (1), t3 (2), t3p5 (3): decode row-pair from L1-cached file tile.
            constexpr uint64_t tb = (CODE == 0) ? 64ull : (CODE == 1) ? 80ull : (CODE == 2) ? 96ull : 112ull;
            const uint32_t * const tw =
                w_ok ? reinterpret_cast<const uint32_t *>(
                           base + off_streams +
                           ((uint64_t) (raw_r0_g >> 4) * (uint64_t) n_kt + (uint64_t) kt) * tb)
                     : nullptr;
            Q4_UNROLL for (int32_t j = 0; j < 8; ++j) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
                if (w_ok) {
                    q4k_fitq_decode_row4<CODE>(tw, j * 2 + 0, q0, q1, q2, q3);
                    q4k_fitq_decode_row4<CODE>(tw, j * 2 + 1, r0, r1, r2, r3);
                }
                q4k_imma_feed_pair<TN>(it, j, q0, q1, q2, q3, r0, r1, r2, r3, xv, acc);
            }
        }
    }
}

#endif  // Q4K_FITQ_IMMA_ACTIVE

// ----------------------------------------------------------------------------------------------------------------
// Kernel 0: Device-side slot grouper for MoE verify windows (T = 2..8, arbitrary n_expert / k_il)
// Grid: (1, 1, 1), NT = 64. Zero host sync, 100% CUDA-Graph capturable.

constexpr size_t q4k_fitq_imma_group_lds() {
    return (64u * 4u + 4u) * sizeof(int32_t);
}

template <int NT>
Q4_DEV void q4k_fitq_imma_group_slots(const q4_item & it, unsigned char * lds, const q4a_fitq_imma_group & a) {
    static_assert(NT == 64, "q4k_fitq_imma_group_slots: requires NT == 64");
#if Q4K_FITQ_IMMA_ACTIVE
    const int32_t slots = a.t_count * a.k_il;
    const int32_t cap   = q4k_fitq_imma_tile_capacity(a.t_count);
    if (slots <= 64 && lds != nullptr) {
#if defined(Q4K_FITQ_IMMA_HW)
        int32_t * const s_e        = reinterpret_cast<int32_t *>(lds);
        int32_t * const s_head_pos = s_e + 64;
        int32_t * const s_rank     = s_head_pos + 64;
        int32_t * const s_tile_id  = s_rank + 64;
        int32_t * const s_wsum     = s_tile_id + 64;
        const int32_t   tid        = it.tid();
        int32_t         my_e       = -1;
        if (tid < slots) {
            const int32_t lt = tid / a.k_il;
            const int32_t j  = tid - lt * a.k_il;
            my_e             = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + (int64_t) j];
            s_e[tid]         = my_e;
        }
        q4_sync(it);
        int32_t rank    = 0;
        int32_t is_head = 0;
        if (tid < slots) {
            int32_t head_p = tid;
            for (int32_t p = 0; p < tid; ++p) {
                if (s_e[p] == my_e) {
                    if ((rank & (cap - 1)) == 0) {
                        head_p = p;
                    }
                    ++rank;
                }
            }
            if ((rank & (cap - 1)) == 0) {
                head_p  = tid;
                is_head = 1;
            }
            s_head_pos[tid] = head_p;
            s_rank[tid]     = rank;
        }
        // Inclusive prefix sum of is_head across 64 threads (2 warps of 32)
        const int32_t lane = tid & 31;
        const int32_t wid  = tid >> 5;
        int32_t       val  = is_head;
        Q4_UNROLL for (int off = 1; off < 32; off <<= 1) {
            const int32_t n = q4_shfl(it, val, lane >= off ? (lane - off) : 0);
            if (lane >= off) {
                val += n;
            }
        }
        if (lane == 31) {
            s_wsum[wid] = val;
        }
        q4_sync(it);
        const int32_t excl = (val - is_head) + (wid == 1 ? s_wsum[0] : 0);
        if (is_head != 0) {
            s_tile_id[tid] = excl;
        }
        if (tid == 63) {
            a.n_tiles[0] = s_wsum[0] + s_wsum[1];
        }
        q4_sync(it);
        if (tid < slots) {
            const int32_t ti   = s_tile_id[s_head_pos[tid]];
            const int32_t pos  = s_rank[tid] & (cap - 1);
            const int32_t lt   = tid / a.k_il;
            const int32_t xrow = (a.shared_x != 0) ? lt : tid;
            a.tiles[ti].x_row[pos] = xrow;
            a.tiles[ti].y_row[pos] = tid;
            if (is_head != 0) {
                int32_t cnt = 1;
                for (int32_t p = tid + 1; p < slots && cnt < cap; ++p) {
                    if (s_e[p] == my_e && s_head_pos[p] == tid) {
                        ++cnt;
                    }
                }
                a.tiles[ti].expert = my_e;
                a.tiles[ti].count  = cnt;
            }
        }
        return;
#endif
    }
    if (it.tid() != 0) {
        return;
    }
    int32_t nt = 0;
    for (int32_t s = 0; s < slots; ++s) {
        const int32_t lt   = s / a.k_il;
        const int32_t j    = s - lt * a.k_il;
        const int32_t e    = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + (int64_t) j];
        const int32_t xrow = (a.shared_x != 0) ? lt : s;
        int32_t       hit  = -1;
        for (int32_t ti = 0; ti < nt; ++ti) {
            if (a.tiles[ti].expert == e && a.tiles[ti].count < cap) {
                hit = ti;
                break;
            }
        }
        if (hit >= 0) {
            const int32_t c       = a.tiles[hit].count;
            a.tiles[hit].x_row[c] = xrow;
            a.tiles[hit].y_row[c] = s;
            a.tiles[hit].count    = c + 1;
        } else {
            a.tiles[nt].expert   = e;
            a.tiles[nt].count    = 1;
            a.tiles[nt].x_row[0] = xrow;
            a.tiles[nt].y_row[0] = s;
            ++nt;
        }
    }
    a.n_tiles[0] = nt;
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: IMMA decode / verify-window kernel (T <= 16, dense + per-slot MoE + grouped-verify MoE)
// Grid:
//   mode 0 (dense):            (ceil(N/128), ks, ceil(t_count / (8*TN)))
//   mode 1 (per-slot MoE):     (ceil(N/128), ks, t_count * k_il)   [TN == 1]
//   mode 3 (grouped-verify):   (ceil(N/128), ks, t_count * k_il)   [TN == 1, early exit when bz >= gn_tiles[0]]

template <int NT, int TN>
Q4_DEV void q4k_fitq_imma_mv(const q4_item & it, unsigned char * lds, const q4a_fitq_imma_mv & a) {
    static_assert(NT == 128, "q4k_fitq_imma_mv: requires NT == 128 (4 warps)");
    static_assert(TN == 1 || TN == 2, "q4k_fitq_imma_mv: requires TN == 1 or 2");
#if Q4K_FITQ_IMMA_ACTIVE
    const int32_t slab   = it.bx();
    const int32_t ks_i   = it.by();
    const int32_t z_i    = it.bz();
    const int32_t tid    = it.tid();
    const int32_t wid    = tid >> 5;   // 0..3
    const int32_t lane   = tid & 31;   // 0..31
    const int32_t g      = lane >> 2;  // 0..7 (band in 128-row slab; token in 8-token tile)
    const int32_t t_lane = lane & 3;   // 0..3 (K-tile in 64-col K-chunk)

    constexpr int32_t TC_MAX = TN * 8;

    int32_t                N      = 0;
    int32_t                K      = 0;
    const uint8_t *        base   = nullptr;
    q4_fitq_slice_desc     d{};
    int32_t                tn     = 0;
    int32_t                x_row_g[TN];
    bool                   use_mm = true;
    const q4k_imma_gtile * gtp    = nullptr;

    Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
        x_row_g[ti] = -1;
    }

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        if (slab * 128 >= N || ks_i >= a.ks) {
            return;
        }
        const int32_t x_row0 = z_i * TC_MAX;
        if (x_row0 >= a.t_count) {
            return;
        }
        tn = (a.t_count - x_row0) < TC_MAX ? (a.t_count - x_row0) : TC_MAX;
        Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
            const int32_t tok = ti * 8 + g;
            x_row_g[ti]       = (tok < tn) ? (x_row0 + tok) : -1;
        }
        base   = a.mm.w.data;
        d      = a.mm.w.fitq[0];
        use_mm = true;
    } else if (a.mode == 1) {
        N = a.w.n_out;
        K = a.w.n_in;
        if (slab * 128 >= N || ks_i >= a.ks || z_i >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = z_i / a.k_il;
        const int32_t j  = z_i - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + (int64_t) j];
        base             = (a.w.experts != nullptr) ? a.w.experts[e] : nullptr;
        d                = a.w.fitq[e];
        tn               = 1;
        x_row_g[0]       = (g == 0) ? ((a.shared_x != 0) ? lt : z_i) : -1;
        use_mm           = false;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        if (slab * 128 >= N || ks_i >= a.ks || z_i >= a.gn_tiles[0]) {
            return;
        }
        gtp                = a.gtiles + z_i;
        const int32_t gexp = gtp->expert;
        const int32_t gcnt = gtp->count;
        base               = (a.w.experts != nullptr && gexp >= 0) ? a.w.experts[gexp] : nullptr;
        if (base == nullptr || gcnt <= 0) {
            return;
        }
        d          = a.w.fitq[gexp];
        tn         = gcnt;
        x_row_g[0] = (g < tn) ? gtp->x_row[g] : -1;
        use_mm     = false;
    }

    if (base == nullptr) {
        return;
    }

    const int32_t log_m0   = slab * 128;
    const int32_t m_valid  = (N - log_m0) < 128 ? (N - log_m0) : 128;
    const int32_t raw_r0_g = q4k_imma_strip_raw_r0(d, N, log_m0, g);

    const int32_t n_kt = K >> 4;
    const int32_t n_kc = (n_kt + 3) >> 2;
    const int32_t kc_b = (ks_i * n_kc) / a.ks;
    const int32_t kc_e = ((ks_i + 1) * n_kc) / a.ks;

    int32_t acc[TN][8][4];
    Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
        Q4_UNROLL for (int j = 0; j < 8; ++j) {
            acc[ti][j][0] = 0;
            acc[ti][j][1] = 0;
            acc[ti][j][2] = 0;
            acc[ti][j][3] = 0;
        }
    }

    switch (d.code) {
        case -1: q4k_fitq_imma_mv_kloop<TN, -1>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 0:  q4k_fitq_imma_mv_kloop<TN, 0>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 1:  q4k_fitq_imma_mv_kloop<TN, 1>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 2:  q4k_fitq_imma_mv_kloop<TN, 2>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 3:  q4k_fitq_imma_mv_kloop<TN, 3>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 4:  q4k_fitq_imma_mv_kloop<TN, 4>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        case 5:  q4k_fitq_imma_mv_kloop<TN, 5>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
        default: q4k_fitq_imma_mv_kloop<TN, 6>(it, base, d.off_streams, raw_r0_g, t_lane, K, n_kt, kc_b, kc_e, wid, a.xq, x_row_g, acc); break;
    }

    // Scatter each warp's exact int32 sums into s_acc[wid][tok][row] (zero contention).
    int32_t * const  s_acc  = reinterpret_cast<int32_t *>(lds);
    uint32_t * const s_last = reinterpret_cast<uint32_t *>(lds + q4k_fitq_align16(4u * (size_t) TC_MAX * 128u * sizeof(int32_t)));
    int32_t * const  w_acc  = s_acc + wid * TC_MAX * 128;

    Q4_UNROLL for (int ti = 0; ti < TN; ++ti) {
        const int32_t tok0 = ti * 8 + (t_lane << 1);
        const int32_t tok1 = tok0 + 1;
        if (tok0 < tn) {
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                w_acc[tok0 * 128 + g * 16 + j * 2 + 0] = acc[ti][j][0];
                w_acc[tok0 * 128 + g * 16 + j * 2 + 1] = acc[ti][j][2];
            }
        }
        if (tok1 < tn) {
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                w_acc[tok1 * 128 + g * 16 + j * 2 + 0] = acc[ti][j][1];
                w_acc[tok1 * 128 + g * 16 + j * 2 + 1] = acc[ti][j][3];
            }
        }
    }
    q4_sync(it);

    const int32_t n_slabs   = (N + 127) >> 7;
    const int32_t slab_slot = z_i * n_slabs + slab;
    int32_t *     g_acc     = nullptr;

    if (a.ks > 1) {
        g_acc = a.acc_i32 + (int64_t) slab_slot * (int64_t) TC_MAX * 128LL;
        for (int32_t tok = 0; tok < tn; ++tok) {
            const int32_t sum = s_acc[(0 * TC_MAX + tok) * 128 + tid] + s_acc[(1 * TC_MAX + tok) * 128 + tid] +
                                s_acc[(2 * TC_MAX + tok) * 128 + tid] + s_acc[(3 * TC_MAX + tok) * 128 + tid];
            q4k_imma_atomic_add_i32(g_acc + tok * 128 + tid, sum);
        }
        q4k_imma_threadfence();
        q4_sync(it);
        if (tid == 0) {
            const uint32_t done = q4k_imma_atomic_add_u32(a.done_cnt + slab_slot, 1u) + 1u;
            const uint32_t last = (done == (uint32_t) a.ks) ? 1u : 0u;
            if (last != 0u) {
                a.done_cnt[slab_slot] = 0u;
            }
            s_last[0] = last;
        }
        q4_sync(it);
        if (s_last[0] == 0u) {
            return;
        }
    }

    // Fused epilogue: 4 warps process tokens in parallel (1 warp = 128 rows = 4 rows/lane, 0-barrier FWHT).
    const int32_t ep_raw_st = q4k_imma_strip_raw_r0(d, N, log_m0, lane >> 2);
    const int32_t raw_ep    = (ep_raw_st >= 0) ? (ep_raw_st + ((lane & 3) << 2)) : -1;
    const int32_t r_base    = lane << 2;
    float         sr[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    if (raw_ep >= 0) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[raw_ep + k]);
            }
        }
    }
    uint32_t sign_mask = 0u;
    if (d.rot_out > 1 && d.off_out_signs != UINT64_MAX && raw_ep >= 0) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + d.off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }

    for (int32_t tok = wid; tok < tn; tok += 4) {
        int4 dv;
        if (a.ks == 1) {
            const int4 v0 = *reinterpret_cast<const int4 *>(s_acc + (0 * TC_MAX + tok) * 128 + r_base);
            const int4 v1 = *reinterpret_cast<const int4 *>(s_acc + (1 * TC_MAX + tok) * 128 + r_base);
            const int4 v2 = *reinterpret_cast<const int4 *>(s_acc + (2 * TC_MAX + tok) * 128 + r_base);
            const int4 v3 = *reinterpret_cast<const int4 *>(s_acc + (3 * TC_MAX + tok) * 128 + r_base);
            dv.x          = v0.x + v1.x + v2.x + v3.x;
            dv.y          = v0.y + v1.y + v2.y + v3.y;
            dv.z          = v0.z + v1.z + v2.z + v3.z;
            dv.w          = v0.w + v1.w + v2.w + v3.w;
        } else {
            int32_t * const gp = g_acc + tok * 128 + r_base;
            dv.x               = q4k_imma_atomic_exch_i32(gp + 0, 0);
            dv.y               = q4k_imma_atomic_exch_i32(gp + 1, 0);
            dv.z               = q4k_imma_atomic_exch_i32(gp + 2, 0);
            dv.w               = q4k_imma_atomic_exch_i32(gp + 3, 0);
        }

        int32_t xr = 0;
        int32_t oc = 0;
        if (a.mode == 0) {
            xr = z_i * TC_MAX + tok;
            oc = a.t_off + xr;
        } else if (a.mode == 1) {
            xr = (a.shared_x != 0) ? (z_i / a.k_il) : z_i;
            oc = z_i;
        } else {
            xr = gtp->x_row[tok];
            oc = gtp->y_row[tok];
        }

        q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, dv, a.x_scale[xr], a.x_sum[xr], a.mm,
                                    oc, use_mm, a.y_moe, a.ldy_moe);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: IMMA Prompt GEMM (BM = 128, BN = 64 with NT = 128, or BN = 128 with NT = 256; BK = 64)
// Double-buffered cp.async staging, 1 barrier per K-chunk, 0-way bank conflicts, fused zero-barrier in-warp FWHT.
// Grid:
//   grouped == 0: (ceil(N/128) * ceil(t_count/BN), 1, 1)  [L2-swizzled by gm]
//   grouped == 1: (ceil(N/128), t_count, 1)               [BN == 64; each tile has nc <= 64]

#if Q4K_FITQ_IMMA_ACTIVE

template <int NT, int BN, bool SHARED_X = false>
Q4_DEV void q4k_fitq_imma_stage_b(int32_t tid, int32_t k0, int32_t K, int32_t col_base, int32_t col_n,
                                  const int32_t * xq, uint32_t * b_buf, int32_t k0_div, const int32_t * cols,
                                  int32_t out_col0, int32_t total_cols) {
    // BN rows x 4 16B chunks = 4*BN copies. NT = 2*BN -> exactly 2 cp.async16 per thread!
    constexpr int32_t STR = q4k_fitq_imma_gemm_str;
    const int64_t     k4  = (int64_t) (K >> 2);
    if constexpr (!SHARED_X) {
        (void) k0_div;
        (void) cols;
        (void) out_col0;
        (void) total_cols;
    }
    Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
        const int32_t idx   = p * NT + tid;
        const int32_t tok   = idx >> 2;
        const int32_t c16   = (idx & 3) << 4;
        bool          valid = (tok < col_n) && (k0 + c16 < K);
        int32_t       xrow  = 0;
        if constexpr (SHARED_X) {
            if (valid) {
                const int32_t raw_c = (cols != nullptr) ? cols[out_col0 + tok] : -1;
                if (raw_c >= 0 && raw_c < total_cols) {
                    xrow = raw_c / k0_div;
                } else {
                    valid = false;
                }
            }
        } else {
            xrow = valid ? (col_base + tok) : 0;
        }
        const int32_t * src = valid ? (xq + (int64_t) xrow * k4 + (int64_t) ((k0 + c16) >> 2)) : xq;
        q4k_imma_cp_async16(b_buf + tok * STR + (c16 >> 2), src, valid);
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_stage_a_plain8(int32_t tid, int32_t k0, int32_t K, int32_t N, int32_t log_m0,
                                         const q4_fitq_slice_desc & d, const uint8_t * base, uint32_t * a_buf) {
    // 128 rows x 4 16B chunks = 512 copies. NT=128 -> 4/thread; NT=256 -> 2/thread.
    constexpr int32_t STR = q4k_fitq_imma_gemm_str;
    constexpr int32_t N_P = 512 / NT;
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t idx    = p * NT + tid;
        const int32_t row    = idx >> 2;  // 0..127
        const int32_t c16    = (idx & 3) << 4;
        const int32_t raw_r0 = q4k_imma_strip_raw_r0(d, N, log_m0, row >> 4);
        const bool    valid  = (raw_r0 >= 0) && (k0 + c16 < K);
        const uint8_t * src =
            valid ? (base + d.off_streams + (uint64_t) (raw_r0 + (row & 15)) * (uint64_t) K + (uint64_t) (k0 + c16))
                  : (base + d.off_streams);
        q4k_imma_cp_async16(a_buf + row * STR + (c16 >> 2), src, valid);
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_stage_a_packed(int32_t tid, int32_t k0, int32_t n_kt, int32_t code, uint64_t tb,
                                         const uint8_t * base, uint64_t off_streams, int32_t my_raw_r0,
                                         uint32_t * a_buf) {
    // 32 file tiles (8 strips x 4 K-tiles) x 16 rows = 512 rows of 16 bytes.
    // NT=128 -> 4 threads/tile (4 rows/thread); NT=256 -> 8 threads/tile (2 rows/thread).
    // One tw address and one code switch per thread; compile-time constant (rr & 1) avoids t5 warp divergence.
    constexpr int32_t STR    = q4k_fitq_imma_gemm_str;
    constexpr int32_t TPT    = NT / 32;     // threads per tile (4 or 8)
    constexpr int32_t RPT    = 16 / TPT;    // rows per thread (4 or 2)
    const int32_t     tile   = tid / TPT;   // 0..31
    const int32_t     sub    = tid % TPT;   // 0..TPT-1
    const int32_t     st     = tile >> 2;   // 0..7
    const int32_t     kt_sub = tile & 3;    // 0..3
    const int32_t     kt     = (k0 >> 4) + kt_sub;
    const bool        ok     = (my_raw_r0 >= 0) && (kt < n_kt);

    if (ok) {
        const uint32_t * const tw = reinterpret_cast<const uint32_t *>(
            base + off_streams + ((uint64_t) (my_raw_r0 >> 4) * (uint64_t) n_kt + (uint64_t) kt) * tb);
        Q4_UNROLL for (int32_t p = 0; p < RPT; ++p) {
            const int32_t rr = sub * RPT + p;
            uint32_t      q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            // Uniform across CTA: zero warp divergence.
            switch (code) {
                case 4: q4k_fitq_decode_row4<4>(tw, rr, q0, q1, q2, q3); break;
                case 5: q4k_fitq_decode_row4<5>(tw, rr, q0, q1, q2, q3); break;
                case 3: q4k_fitq_decode_row4<3>(tw, rr, q0, q1, q2, q3); break;
                case 2: q4k_fitq_decode_row4<2>(tw, rr, q0, q1, q2, q3); break;
                case 6: q4k_fitq_decode_row4<6>(tw, rr, q0, q1, q2, q3); break;
                case 1: q4k_fitq_decode_row4<1>(tw, rr, q0, q1, q2, q3); break;
                default: q4k_fitq_decode_row4<0>(tw, rr, q0, q1, q2, q3); break;
            }
            *reinterpret_cast<uint4 *>(a_buf + (st * 16 + rr) * STR + kt_sub * 4) = make_uint4(q0, q1, q2, q3);
        }
    } else {
        Q4_UNROLL for (int32_t p = 0; p < RPT; ++p) {
            const int32_t rr                                                     = sub * RPT + p;
            *reinterpret_cast<uint4 *>(a_buf + (st * 16 + rr) * STR + kt_sub * 4) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_stage_a_plain8_repacked(int32_t tid, int32_t k0, int32_t K, int32_t raw_sb,
                                                  const q4_fitq_slice_desc & d, const uint8_t * base,
                                                  uint32_t * a_buf) {
    // Repacked plain8 warp-tile [raw_sb][k0/64]: 16 rows x 32 lanes x 16B = 512 16B chunks.
    constexpr int32_t STR   = q4k_fitq_imma_gemm_str;
    constexpr int32_t N_P   = 512 / NT;
    const int32_t     n_k64 = K >> 6;
    const int32_t     ks64  = k0 >> 6;
    const bool        ok    = (raw_sb >= 0) && (ks64 < n_k64);
    const uint8_t * const wtp =
        ok ? (base + d.off_streams + ((uint64_t) raw_sb * (uint64_t) n_k64 + (uint64_t) ks64) * 16ull * 512ull)
           : (base + d.off_streams);
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t idx  = p * NT + tid;
        const int32_t c    = idx >> 5;   // 0..15 row inside 16-row strip
        const int32_t lane = idx & 31;
        const int32_t g    = lane >> 2;  // 0..7 strip
        const int32_t t    = lane & 3;   // 0..3 K-subtile
        q4k_imma_cp_async16(a_buf + (g * 16 + c) * STR + t * 4, wtp + (uint64_t) idx * 16ull, ok);
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_stage_a_packed_repacked(int32_t tid, int32_t k0, int32_t K, int32_t code, int32_t raw_sb,
                                                  const uint8_t * base, uint64_t off_streams, uint32_t * a_buf) {
    // Repacked packed warp-tile [raw_sb][k0/64]: [WCH][32 lanes][4 u32 words].
    constexpr int32_t STR    = q4k_fitq_imma_gemm_str;
    constexpr int32_t TPT    = NT / 32;
    constexpr int32_t RPT    = 16 / TPT;
    const int32_t     tile   = tid / TPT;  // 0..31 (matches lane = 4*st + kt_sub)
    const int32_t     sub    = tid % TPT;
    const int32_t     st     = tile >> 2;
    const int32_t     kt_sub = tile & 3;
    const int32_t     n_k64  = K >> 6;
    const int32_t     ks64   = k0 >> 6;
    const bool        ok     = (raw_sb >= 0) && (ks64 < n_k64);
    if (!ok) {
        Q4_UNROLL for (int32_t p = 0; p < RPT; ++p) {
            const int32_t rr                                                     = sub * RPT + p;
            *reinterpret_cast<uint4 *>(a_buf + (st * 16 + rr) * STR + kt_sub * 4) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const int32_t          nw   = q4k_fitq_tile_words((int8_t) code);
    const int32_t          wch  = nw >> 2;
    const uint32_t * const wtp  = reinterpret_cast<const uint32_t *>(
        base + off_streams + ((uint64_t) raw_sb * (uint64_t) n_k64 + (uint64_t) ks64) * (uint64_t) wch * 512ull);
    uint32_t tw[48];
    for (int32_t c = 0; c < wch; ++c) {
        const uint4 v = *reinterpret_cast<const uint4 *>(wtp + ((uint64_t) c * 32ull + (uint64_t) tile) * 4ull);
        tw[c * 4 + 0] = v.x;
        tw[c * 4 + 1] = v.y;
        tw[c * 4 + 2] = v.z;
        tw[c * 4 + 3] = v.w;
    }
    Q4_UNROLL for (int32_t p = 0; p < RPT; ++p) {
        const int32_t rr = sub * RPT + p;
        uint32_t      q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
        switch (code) {
            case 4: q4k_fitq_decode_row4<4>(tw, rr, q0, q1, q2, q3); break;
            case 5: q4k_fitq_decode_row4<5>(tw, rr, q0, q1, q2, q3); break;
            case 3: q4k_fitq_decode_row4<3>(tw, rr, q0, q1, q2, q3); break;
            case 2: q4k_fitq_decode_row4<2>(tw, rr, q0, q1, q2, q3); break;
            case 6: q4k_fitq_decode_row4<6>(tw, rr, q0, q1, q2, q3); break;
            case 1: q4k_fitq_decode_row4<1>(tw, rr, q0, q1, q2, q3); break;
            default: q4k_fitq_decode_row4<0>(tw, rr, q0, q1, q2, q3); break;
        }
        *reinterpret_cast<uint4 *>(a_buf + (st * 16 + rr) * STR + kt_sub * 4) = make_uint4(q0, q1, q2, q3);
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_gemm_mma_half(const q4_item & it, int32_t wm, int32_t wn, int32_t g, int32_t t_lane,
                                        int32_t col_n, int32_t kw, const uint32_t * a_cur, const uint32_t * b_cur,
                                        int32_t acc[4][4][4]) {
    constexpr int32_t STR = q4k_fitq_imma_gemm_str;
    uint32_t          b0[4], b1[4];
#if defined(Q4K_FITQ_IMMA_HW)
    (void) g;
    (void) t_lane;
    (void) col_n;
    const int32_t lane = it.tid() & 31;
    // b_cur is zero-padded for tok >= col_n by q4k_fitq_imma_stage_b, so branchless ldmatrix.x4 is 0-ULP bit-exact.
    Q4_UNROLL for (int p = 0; p < 2; ++p) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            b_cur + (wn + (2 * p + (lane >> 4)) * 8 + (lane & 7)) * STR + kw + (((lane >> 3) & 1) << 2)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                     : "r"(addr));
    }
    uint32_t a_p[2][4];
    {
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(a_cur + (wm + (lane & 15)) * STR + kw + ((lane >> 4) << 2)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_p[0][0]), "=r"(a_p[0][1]), "=r"(a_p[0][2]), "=r"(a_p[0][3])
                     : "r"(addr));
    }
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        const int cur = mi & 1;
        const int nxt = cur ^ 1;
        if (mi + 1 < 4) {
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(a_cur + (wm + (mi + 1) * 16 + (lane & 15)) * STR + kw + ((lane >> 4) << 2)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a_p[nxt][0]), "=r"(a_p[nxt][1]), "=r"(a_p[nxt][2]), "=r"(a_p[nxt][3])
                         : "r"(addr));
        }
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            q4k_imma_m16n8k32_u8s8(it, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a_p[cur][0],
                                   a_p[cur][1], a_p[cur][2], a_p[cur][3], b0[ni], b1[ni], acc[mi][ni][0],
                                   acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
#else
    Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
        if (wn + ni * 8 < col_n) {
            const uint32_t * bp = b_cur + (wn + ni * 8 + g) * STR + kw;
            b0[ni]              = bp[t_lane];
            b1[ni]              = bp[t_lane + 4];
        } else {
            b0[ni] = 0u;
            b1[ni] = 0u;
        }
    }
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        const uint32_t * ap0 = a_cur + (wm + mi * 16 + g) * STR + kw;
        const uint32_t * ap1 = a_cur + (wm + mi * 16 + g + 8) * STR + kw;
        const uint32_t   a0  = ap0[t_lane];
        const uint32_t   a1  = ap1[t_lane];
        const uint32_t   a2  = ap0[t_lane + 4];
        const uint32_t   a3  = ap1[t_lane + 4];
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            if (wn + ni * 8 < col_n) {
                q4k_imma_m16n8k32_u8s8(it, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a0, a1, a2,
                                       a3, b0[ni], b1[ni], acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                       acc[mi][ni][3]);
            }
        }
    }
#endif
}

#endif  // Q4K_FITQ_IMMA_ACTIVE

template <int NT, int BN, bool SHARED_X = false>
Q4_DEV void q4k_fitq_imma_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_imma_gemm & a) {
    static_assert((NT == 128 && BN == 64) || (NT == 256 && BN == 128),
                  "q4k_fitq_imma_gemm: requires (NT=128, BN=64) or (NT=256, BN=128)");
#if Q4K_FITQ_IMMA_ACTIVE
    constexpr int32_t STR      = q4k_fitq_imma_gemm_str;
    constexpr int32_t NW       = NT / 32;  // 4 or 8
    constexpr int32_t WN_WARPS = BN / 32;  // 2 or 4

    const int32_t N      = a.mm.w.n_out;
    const int32_t K      = a.mm.w.n_in;
    const int32_t n_m    = (N + 127) >> 7;
    const int32_t tid    = it.tid();
    const int32_t wid    = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t g      = lane >> 2;  // 0..7
    const int32_t t_lane = lane & 3;   // 0..3
    const int32_t wm     = (wid / WN_WARPS) * 64;
    const int32_t wn     = (wid % WN_WARPS) * 32;

    int32_t            mb       = 0;
    int32_t            col_base = 0;
    int32_t            col_n    = 0;
    int32_t            out_col0 = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_n = (a.t_count + BN - 1) / BN;
        const int32_t bid = it.bx();
        if (bid >= n_m * n_n) {
            return;
        }
        const int32_t gm        = a.gm > 0 ? a.gm : 4;
        const int32_t grp_tiles = gm * n_n;
        const int32_t grp       = bid / grp_tiles;
        const int32_t first_m   = grp * gm;
        const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
        const int32_t rem       = bid - grp * grp_tiles;
        mb                      = first_m + (rem % gm_cur);
        const int32_t nb        = rem / gm_cur;
        col_base                = nb * BN;
        col_n                   = (a.t_count - col_base) < BN ? (a.t_count - col_base) : BN;
        out_col0                = a.t_off + col_base;
        base                    = a.mm.w.data;
        d                       = a.mm.w.fitq[0];
    } else {
        mb                = it.bx();
        const int32_t lti = it.by();
        if (mb >= n_m || lti >= a.t_count) {
            return;
        }
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        const int32_t nc = a.mm.tiles[3 * ti + 2];
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, BN)) {
            return;
        }
        base     = (a.mm.w.experts != nullptr) ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        col_base = lti * BN;
        col_n    = nc;
        out_col0 = c0;
    }

    const int32_t log_m0 = mb * 128;
    if (base == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    const int32_t m_valid   = (N - log_m0) < 128 ? (N - log_m0) : 128;
    const int32_t my_st     = (tid / (NT / 32)) >> 2;
    const int32_t my_raw_r0 = q4k_imma_strip_raw_r0(d, N, log_m0, my_st);

    // Double-buffered SMEM layout: a_lds[2][128 * STR] + b_lds[2][BN * STR]
    uint32_t * const a_lds = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds = a_lds + 2 * (128 * STR);

    int32_t acc[4][4][4];
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    const int32_t  n_kt    = K >> 4;
    const int32_t  n_k64   = (K + 63) >> 6;
    const int32_t  code    = d.code;
    const uint64_t tb      = (code >= 0) ? ((uint64_t) q4k_fitq_tile_words((int8_t) code) * 4ull) : 0ull;
    const bool     warp_on = (wn < col_n);
    const int32_t  k0_div  = (SHARED_X && a.k0_div > 0) ? a.k0_div : 1;
    const bool     is_rep  = (d.repacked != 0u);
    const int32_t  raw_sb  = is_rep ? (q4k_imma_strip_raw_r0(d, N, log_m0, 0) >> 7) : -1;

    // Stage K-chunk 0
    q4k_fitq_imma_stage_b<NT, BN, SHARED_X>(tid, 0, K, col_base, col_n, a.xq, b_lds, k0_div, a.mm.cols, out_col0, a.mm.T);
    if (code < 0) {
        if (is_rep) {
            q4k_fitq_imma_stage_a_plain8_repacked<NT>(tid, 0, K, raw_sb, d, base, a_lds);
        } else {
            q4k_fitq_imma_stage_a_plain8<NT>(tid, 0, K, N, log_m0, d, base, a_lds);
        }
        q4k_imma_cp_commit();
    } else {
        q4k_imma_cp_commit();
        if (is_rep) {
            q4k_fitq_imma_stage_a_packed_repacked<NT>(tid, 0, K, code, raw_sb, base, d.off_streams, a_lds);
        } else {
            q4k_fitq_imma_stage_a_packed<NT>(tid, 0, n_kt, code, tb, base, d.off_streams, my_raw_r0, a_lds);
        }
    }
    q4k_imma_cp_wait<0>();
    q4_sync(it);

    // Main K-loop: 1 barrier per 64 K-columns, overlapping cp.async and decode with MMA.
    for (int32_t ks64 = 0; ks64 < n_k64; ++ks64) {
        const int        cur   = ks64 & 1;
        const int        nxt   = cur ^ 1;
        const uint32_t * a_cur = a_lds + cur * (128 * STR);
        const uint32_t * b_cur = b_lds + cur * (BN * STR);
        const bool       has_n = (ks64 + 1 < n_k64);

        if (has_n) {
            const int32_t k_nxt = (ks64 + 1) * 64;
            q4k_fitq_imma_stage_b<NT, BN, SHARED_X>(tid, k_nxt, K, col_base, col_n, a.xq, b_lds + nxt * (BN * STR),
                                                    k0_div, a.mm.cols, out_col0, a.mm.T);
            if (code < 0) {
                if (is_rep) {
                    q4k_fitq_imma_stage_a_plain8_repacked<NT>(tid, k_nxt, K, raw_sb, d, base, a_lds + nxt * (128 * STR));
                } else {
                    q4k_fitq_imma_stage_a_plain8<NT>(tid, k_nxt, K, N, log_m0, d, base, a_lds + nxt * (128 * STR));
                }
            }
            q4k_imma_cp_commit();
        }

        if (warp_on) {
            q4k_fitq_imma_gemm_mma_half<NT>(it, wm, wn, g, t_lane, col_n, 0, a_cur, b_cur, acc);
        }

        if (has_n && code >= 0) {
            if (is_rep) {
                q4k_fitq_imma_stage_a_packed_repacked<NT>(tid, (ks64 + 1) * 64, K, code, raw_sb, base, d.off_streams,
                                                          a_lds + nxt * (128 * STR));
            } else {
                q4k_fitq_imma_stage_a_packed<NT>(tid, (ks64 + 1) * 64, n_kt, code, tb, base, d.off_streams, my_raw_r0,
                                                 a_lds + nxt * (128 * STR));
            }
        }

        if (warp_on) {
            q4k_fitq_imma_gemm_mma_half<NT>(it, wm, wn, g, t_lane, col_n, 8, a_cur, b_cur, acc);
        }

        if (has_n) {
            q4k_imma_cp_wait<0>();
            q4_sync(it);
        }
    }
    q4_sync(it);

    // Epilogue: reuse SMEM as XOR-swizzled int32 c_lds[64][128] (32 KiB, 0-way bank conflicts, 16B-aligned int4 reads).
    // BN=128 runs in up to 2 passes of 64 tokens.
    int32_t * const c_lds     = reinterpret_cast<int32_t *>(lds);
    const int32_t   ep_raw_st = q4k_imma_strip_raw_r0(d, N, log_m0, lane >> 2);
    const int32_t   raw_ep    = (ep_raw_st >= 0) ? (ep_raw_st + ((lane & 3) << 2)) : -1;
    const int32_t   r_base    = lane << 2;
    float           sr[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    if (raw_ep >= 0) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[raw_ep + k]);
            }
        }
    }
    uint32_t sign_mask = 0u;
    if (d.rot_out > 1 && d.off_out_signs != UINT64_MAX && raw_ep >= 0) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + d.off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }

    const int32_t n_passes = (BN == 128 && col_n > 64) ? 2 : 1;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t tok_off   = pass * 64;
        const int32_t pass_cols = (col_n - tok_off) < 64 ? (col_n - tok_off) : 64;
        if (pass > 0) {
            q4_sync(it);
        }
        if ((wn >> 6) == pass) {
            const int32_t wn_loc = wn - tok_off;
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int32_t r0 = wm + mi * 16 + g;
                const int32_t r1 = r0 + 8;
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t c0   = wn_loc + ni * 8 + (t_lane << 1);
                    const int32_t c1   = c0 + 1;
                    const int32_t swz0 = (c0 & 7) << 2;
                    const int32_t swz1 = (c1 & 7) << 2;
                    if (c0 < pass_cols) {
                        c_lds[c0 * 128 + (r0 ^ swz0)] = acc[mi][ni][0];
                        c_lds[c0 * 128 + (r1 ^ swz0)] = acc[mi][ni][2];
                    }
                    if (c1 < pass_cols) {
                        c_lds[c1 * 128 + (r0 ^ swz1)] = acc[mi][ni][1];
                        c_lds[c1 * 128 + (r1 ^ swz1)] = acc[mi][ni][3];
                    }
                }
            }
        }
        q4_sync(it);

        for (int32_t lt = wid; lt < pass_cols; lt += NW) {
            const int32_t tok   = tok_off + lt;
            const int32_t r_swz = r_base ^ ((lt & 7) << 2);
            const int4    dv    = *reinterpret_cast<const int4 *>(c_lds + lt * 128 + r_swz);
            int32_t       xr    = col_base + tok;
            if constexpr (SHARED_X) {
                const int32_t raw_c = (a.mm.cols != nullptr) ? a.mm.cols[out_col0 + tok] : -1;
                if (raw_c < 0 || raw_c >= a.mm.T) {
                    continue;
                }
                xr = raw_c / k0_div;
            }
            q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, dv, a.x_scale[xr], a.x_sum[xr],
                                        a.mm, out_col0 + tok, true, nullptr, 0, a.contig_y != 0);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ============================================================================================================
// Kernel 3: Repacked Warp-Tile Streaming IMMA Decode/Verify MV (CUDA cc >= 80, T <= 8, 0-ULP bit-identical)
// Reads warp-tile repacked weights [N/128][K/64][W/4][32 lanes of uint4] via non-allocating L1 streaming loads
// with next-K-tile L2 prefetch and streaming per-code pipelines, computing all 1..8 tokens in one m16n8k32.u8.s8.
// ============================================================================================================

constexpr size_t q4k_fitq_imma_rmv_lds(int32_t max_tn = 8, int32_t nw = 4) {
    // nw warps x max_tn tokens x 128 int32 rows + 16B split-K last-arriver flag (<= 16,400 B).
    const size_t t_eff = (max_tn <= 1) ? 1u : (max_tn <= 4) ? 4u : 8u;
    return (size_t) nw * t_eff * 128u * sizeof(int32_t) + 16u;
}

inline int32_t q4k_fitq_imma_rmv_plan_ks(int64_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps,
                                         int32_t max_slabs, int32_t nw = 4) {
    const int64_t n_slabs = (N > 0) ? (N >> 7) : 0;
    const int32_t n_kt64  = K >> 6;
    if (caps == nullptr || caps->n_cu <= 0 || n_slabs <= 0 || n_slots <= 0 || max_slabs <= 0 ||
        n_kt64 < nw * 2 || n_slabs > static_cast<int64_t>(max_slabs) / static_cast<int64_t>(n_slots)) {
        return 1;
    }
    const int64_t active = n_slabs * static_cast<int64_t>(n_slots);
    const int32_t eff_cu      = caps->n_cu;
    const int64_t target_ctas = (nw >= 8) ? ((int64_t) eff_cu * 3 / 2) : ((int64_t) eff_cu * 3);
    if (active >= target_ctas) {
        return 1;
    }
    int32_t ks     = (int32_t) ((target_ctas + active - 1) / active);
    // NW=8 needs >= 2 K-tiles/warp so next-tile L2 prefetch hides DRAM latency; NW=4 can split finer.
    int32_t max_ks = (nw >= 8) ? (n_kt64 / (nw * 2)) : (n_kt64 / nw);
    if (max_ks > 16) {
        max_ks = 16;
    }
    if (max_ks < 1) {
        max_ks = 1;
    }
    if (ks > max_ks) {
        ks = max_ks;
    }
    if (ks < 1) {
        ks = 1;
    }
    // Prefer a clean divisor of n_kt64 when it still fills all SMs (or >= 2 CTAs/SM for NW=4).
    if (ks > 1 && (n_kt64 % ks) != 0) {
        int32_t d = ks;
        while (d > 1 && (n_kt64 % d) != 0) {
            --d;
        }
        const int64_t min_ctas = (nw >= 8) ? (int64_t) eff_cu : ((int64_t) eff_cu * 2);
        if (d >= 2 && active * d >= min_ctas) {
            ks = d;
        } else {
            // Try stepping up to the next divisor of n_kt64 within max_ks for uniform K-tile work.
            int32_t u = ks + 1;
            while (u <= max_ks && (n_kt64 % u) != 0) {
                ++u;
            }
            if (u <= max_ks) {
                ks = u;
            }
        }
    }
    return ks;
}

#if defined(Q4K_FITQ_IMMA_HW)

static __device__ __forceinline__ uint4 q4k_rmv_ldg_stream_u4(const void * p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ int4 q4k_rmv_ld_cg_i4(const void * p) {
    int4 r;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

static __device__ __forceinline__ void q4k_rmv_prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

static __device__ __forceinline__ constexpr uint32_t q4k_rmv_k0(int p) {
    return p == 0 ? 0xA4B0A0D3u : p == 1 ? 0x56A38BFBu : p == 2 ? 0x67BC822Du : 0xED744423u;
}
static __device__ __forceinline__ constexpr uint32_t q4k_rmv_k1(int p) {
    return p == 0 ? 0xCA260199u : p == 1 ? 0xE0A3BAE7u : p == 2 ? 0x30541CA5u : 0x6764AA37u;
}
static __device__ __forceinline__ constexpr uint32_t q4k_rmv_ksy(int p) {
    return p == 0 ? 0x229C08B7u : p == 1 ? 0x1721C301u : p == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}
static __device__ __forceinline__ constexpr int q4k_rmv_rsw(int col) {
    return 4 * ((col >> 1) & 3);
}

template <int CODE>
static __device__ __forceinline__ uint32_t q4k_rmv_sreg_c456(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0,
                                                             uint32_t f1, uint32_t f2, uint32_t f3, int s) {
    uint32_t x;
    if (s == 0)      x = __byte_perm(c1, c0, 0x6543u);
    else if (s == 1) x = __byte_perm(c1, c0, 0x5432u);
    else if (s == 2) x = __byte_perm(c1, c0, 0x4321u);
    else if (s == 3) x = c1;
    else if (s == 4) x = __byte_perm(c2, c1, 0x6543u);
    else if (s == 5) x = __byte_perm(c2, c1, 0x5432u);
    else if (s == 6) x = __byte_perm(c2, c1, 0x4321u);
    else             x = c2;
    const uint32_t A  = x * q4k_rmv_k0(s & 3);
    const uint32_t B  = x * q4k_rmv_k1(s & 3);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    if constexpr (CODE == 4) {
        const uint32_t wf = (s < 4) ? f0 : f1;
        const int      ss = s & 3;
        const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
        return cv + 4u * fv;
    } else if constexpr (CODE == 5) {
        const uint32_t fv = s == 0 ? (f0 & 0x07070707u)
                          : s == 1 ? ((f0 >> 3) & 0x07070707u)
                          : s == 2 ? (f1 & 0x07070707u)
                          : s == 3 ? ((f1 >> 3) & 0x07070707u)
                          : s == 4 ? (f2 & 0x07070707u)
                          : s == 5 ? ((f2 >> 3) & 0x07070707u)
                          : s == 6 ? (((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u))
                                   : (((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u));
        return 4u * cv + 7u * fv;
    } else {
        const uint32_t wf = (s < 2) ? f0 : (s < 4) ? f1 : (s < 6) ? f2 : f3;
        const uint32_t fv = (s & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
        return 4u * cv + 3u * fv;
    }
}

template <int CODE>
static __device__ __forceinline__ void q4k_rmv_tile_c456(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t f0,
                                                         uint32_t f1, uint32_t f2, uint32_t f3, uint32_t (&av0)[4],
                                                         uint32_t (&av1)[4]) {
    av0[0] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 0);
    av0[1] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 4);
    av0[2] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 1);
    av0[3] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 5);
    av1[0] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 2);
    av1[1] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 6);
    av1[2] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 3);
    av1[3] = q4k_rmv_sreg_c456<CODE>(c0, c1, c2, f0, f1, f2, f3, 7);
}

static __device__ __forceinline__ uint32_t q4k_rmv_sreg_c3(const uint32_t * wc, uint32_t f0, uint32_t f1, int t) {
    const int      e  = (t + 1) * 6;
    const int      b  = ((e - 32) % 384 + 384) % 384;
    const int      i0 = b >> 5;
    const int      r  = b & 31;
    const uint32_t x  = (r == 0 ? wc[i0] : __funnelshift_l(wc[(i0 + 1) % 12], wc[i0], (unsigned) r)) & 0x00FFFFFFu;
    const uint32_t A  = x * q4k_rmv_k0(t & 3);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t wf = (t & 4) ? f1 : f0;
    const int      ss = t & 3;
    const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
    return cv + 4u * fv;
}

static __device__ __forceinline__ void q4k_rmv_tile_c3(const uint32_t * wc, uint32_t f0, uint32_t f1, int j,
                                                       uint32_t (&av0)[4], uint32_t (&av1)[4]) {
    av0[0] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 0);
    av0[1] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 4);
    av0[2] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 1);
    av0[3] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 5);
    av1[0] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 2);
    av1[1] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 6);
    av1[2] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 3);
    av1[3] = q4k_rmv_sreg_c3(wc, f0, f1, 8 * j + 7);
}

static __device__ __forceinline__ uint32_t q4k_rmv_sreg_c2(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int s) {
    uint32_t x;
    if (s == 0)      x = __funnelshift_l(v1, v0, 12u);
    else if (s == 1) x = __funnelshift_l(v1, v0, 24u);
    else if (s == 2) x = __funnelshift_l(v2, v1, 4u);
    else if (s == 3) x = __funnelshift_l(v2, v1, 16u);
    else if (s == 4) x = __funnelshift_l(v2, v1, 28u);
    else if (s == 5) x = __funnelshift_l(v3, v2, 8u);
    else if (s == 6) x = __funnelshift_l(v3, v2, 20u);
    else             x = v3;
    const uint32_t r1 = x * q4k_rmv_ksy(s & 3);
    return (r1 & 0x87878787u) * 0x11u + r1;
}

static __device__ __forceinline__ void q4k_rmv_tile_c2(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
                                                       uint32_t (&av0)[4], uint32_t (&av1)[4]) {
    av0[0] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 0);
    av0[1] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 4);
    av0[2] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 1);
    av0[3] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 5);
    av1[0] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 2);
    av1[1] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 6);
    av1[2] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 3);
    av1[3] = q4k_rmv_sreg_c2(v0, v1, v2, v3, 7);
}

template <int CODE>
static __device__ __forceinline__ uint32_t q4k_rmv_sreg_c01(const uint32_t * w, int t) {
    constexpr int W  = (CODE == 0) ? 16 : 20;
    constexpr int KS = (CODE == 0) ? 8 : 10;
    const int     e  = (t + 1) * KS;
    const int     b  = ((e - 32) % (32 * W) + (32 * W)) % (32 * W);
    const int     i0 = b >> 5;
    const int     r  = b & 31;
    const uint32_t x = (r == 0) ? w[i0] : __funnelshift_l(w[(i0 + 1) % W], w[i0], (unsigned) r);
    const uint32_t r1 = x * q4k_rmv_ksy(t & 3);
    return (r1 & 0x87878787u) * 0x11u + r1;
}

template <int CODE, int NW = 4>
static __device__ __forceinline__ void q4k_rmv_warp_loop(
    const q4_item & it, const uint8_t * base, uint64_t off_streams, int32_t raw_sb, int32_t K, int32_t kt0, int32_t kt1,
    int32_t lane, int32_t tn, const int32_t * xp, int32_t * red) {
    constexpr int W      = (CODE < 0) ? 64 : (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24
                         : (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
    constexpr int WCH    = W / 4;
    constexpr int NLINES = WCH * 4;
    const int32_t g      = lane >> 2;
    const int32_t t      = lane & 3;
    const int32_t kt_tot = K >> 6;

    int32_t acc[8][4];
    Q4_UNROLL for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0;
        acc[j][1] = 0;
        acc[j][2] = 0;
        acc[j][3] = 0;
    }

    const uint32_t * const wbase0 =
        reinterpret_cast<const uint32_t *>(base + off_streams) +
        (uint64_t) raw_sb * (uint64_t) kt_tot * (uint64_t) WCH * 32ull * 4ull;
    const uint32_t * const wbase = wbase0 + (uint64_t) lane * 4ull;

    auto prefetch_kt = [&](int32_t kt_next) {
        if (kt_next < kt1) {
            const uint32_t * pn = wbase0 + (uint64_t) kt_next * (uint64_t) WCH * 32ull * 4ull;
            if constexpr (NLINES <= 32) {
                if (lane < NLINES) {
                    q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
                }
            } else {
                q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
            }
        }
    };
    auto load_bq = [&](int32_t kt) -> uint4 {
        return (xp != nullptr) ? __ldg(reinterpret_cast<const uint4 *>(xp + kt * 16)) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto mma_pair = [&](int j, const uint32_t av0[4], const uint32_t av1[4], uint4 bq) {
        q4k_imma_m16n8k32_u8s8(it, acc[j][0], acc[j][1], acc[j][2], acc[j][3], av0[0], av0[1], av0[2], av0[3], bq.x,
                               bq.y, acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        q4k_imma_m16n8k32_u8s8(it, acc[j][0], acc[j][1], acc[j][2], acc[j][3], av1[0], av1[1], av1[2], av1[3], bq.z,
                               bq.w, acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    };

    if constexpr (CODE < 0) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p  = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            const uint4      bq = load_bq(kt);
            uint4            u0[2], u1[2];
            u0[0] = q4k_rmv_ldg_stream_u4(p + 0ull * 32ull * 4ull);
            u1[0] = q4k_rmv_ldg_stream_u4(p + 1ull * 32ull * 4ull);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                const int cur = j & 1;
                const int nxt = cur ^ 1;
                if (j + 1 < 8) {
                    u0[nxt] = q4k_rmv_ldg_stream_u4(p + (uint64_t) (2 * (j + 1)) * 32ull * 4ull);
                    u1[nxt] = q4k_rmv_ldg_stream_u4(p + (uint64_t) (2 * (j + 1) + 1) * 32ull * 4ull);
                }
                const uint32_t av0[4] = {u0[cur].x, u1[cur].x, u0[cur].y, u1[cur].y};
                const uint32_t av1[4] = {u0[cur].z, u1[cur].z, u0[cur].w, u1[cur].w};
                mma_pair(j, av0, av1, bq);
            }
        }
    } else if constexpr (CODE == 6) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            uint32_t         wc[16];
            Q4_UNROLL for (int c = 0; c < 4; ++c) {
                const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) c * 32ull * 4ull);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            uint4 fv[2];
            fv[0]          = q4k_rmv_ldg_stream_u4(p + 4ull * 32ull * 4ull);
            const uint4 bq = load_bq(kt);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                const int cur = j & 1;
                const int nxt = cur ^ 1;
                if (j + 1 < 8) {
                    fv[nxt] = q4k_rmv_ldg_stream_u4(p + (uint64_t) (4 + j + 1) * 32ull * 4ull);
                }
                uint32_t av0[4], av1[4];
                q4k_rmv_tile_c456<6>(wc[(2 * j - 1) & 15], wc[2 * j], wc[2 * j + 1], fv[cur].x, fv[cur].y, fv[cur].z,
                                     fv[cur].w, av0, av1);
                mma_pair(j, av0, av1, bq);
            }
        }
    } else if constexpr (CODE == 5) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            uint32_t         wc[16];
            Q4_UNROLL for (int c = 0; c < 4; ++c) {
                const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) c * 32ull * 4ull);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            const uint4 bq = load_bq(kt);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int h = 0; h < 2; ++h) {
                uint32_t fw[12];
                Q4_UNROLL for (int c = 0; c < 3; ++c) {
                    const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) (4 + 3 * h + c) * 32ull * 4ull);
                    fw[4 * c] = x.x; fw[4 * c + 1] = x.y; fw[4 * c + 2] = x.z; fw[4 * c + 3] = x.w;
                }
                Q4_UNROLL for (int jj = 0; jj < 4; ++jj) {
                    const int j = 4 * h + jj;
                    uint32_t  av0[4], av1[4];
                    q4k_rmv_tile_c456<5>(wc[(2 * j - 1) & 15], wc[2 * j], wc[2 * j + 1], fw[3 * jj], fw[3 * jj + 1],
                                         fw[3 * jj + 2], 0u, av0, av1);
                    mma_pair(j, av0, av1, bq);
                }
            }
        }
    } else if constexpr (CODE == 4) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            uint32_t         wc[16];
            Q4_UNROLL for (int c = 0; c < 4; ++c) {
                const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) c * 32ull * 4ull);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            uint4 fv[2];
            fv[0]          = q4k_rmv_ldg_stream_u4(p + 4ull * 32ull * 4ull);
            const uint4 bq = load_bq(kt);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;
                if (k + 1 < 4) {
                    fv[nxt] = q4k_rmv_ldg_stream_u4(p + (uint64_t) (4 + k + 1) * 32ull * 4ull);
                }
                uint32_t av0[4], av1[4];
                q4k_rmv_tile_c456<4>(wc[(4 * k - 1) & 15], wc[4 * k], wc[4 * k + 1], fv[cur].x, fv[cur].y, 0u, 0u, av0,
                                     av1);
                mma_pair(2 * k, av0, av1, bq);
                q4k_rmv_tile_c456<4>(wc[(4 * k + 1) & 15], wc[4 * k + 2], wc[4 * k + 3], fv[cur].z, fv[cur].w, 0u, 0u,
                                     av0, av1);
                mma_pair(2 * k + 1, av0, av1, bq);
            }
        }
    } else if constexpr (CODE == 3) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            uint32_t         wc[12];
            Q4_UNROLL for (int c = 0; c < 3; ++c) {
                const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) c * 32ull * 4ull);
                wc[4 * c] = x.x; wc[4 * c + 1] = x.y; wc[4 * c + 2] = x.z; wc[4 * c + 3] = x.w;
            }
            uint4 fv[2];
            fv[0]          = q4k_rmv_ldg_stream_u4(p + 3ull * 32ull * 4ull);
            const uint4 bq = load_bq(kt);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int k = 0; k < 4; ++k) {
                const int cur = k & 1;
                const int nxt = cur ^ 1;
                if (k + 1 < 4) {
                    fv[nxt] = q4k_rmv_ldg_stream_u4(p + (uint64_t) (3 + k + 1) * 32ull * 4ull);
                }
                uint32_t av0[4], av1[4];
                q4k_rmv_tile_c3(wc, fv[cur].x, fv[cur].y, 2 * k, av0, av1);
                mma_pair(2 * k, av0, av1, bq);
                q4k_rmv_tile_c3(wc, fv[cur].z, fv[cur].w, 2 * k + 1, av0, av1);
                mma_pair(2 * k + 1, av0, av1, bq);
            }
        }
    } else if constexpr (CODE == 2) {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p  = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            const uint4      u5 = q4k_rmv_ldg_stream_u4(p + 5ull * 32ull * 4ull);
            const uint4      u0 = q4k_rmv_ldg_stream_u4(p + 0ull * 32ull * 4ull);
            const uint4      u1 = q4k_rmv_ldg_stream_u4(p + 1ull * 32ull * 4ull);
            const uint4      bq = load_bq(kt);
            prefetch_kt(kt + NW);
            auto emit_c2 = [&](int j, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
                uint32_t av0[4], av1[4];
                q4k_rmv_tile_c2(v0, v1, v2, v3, av0, av1);
                mma_pair(j, av0, av1, bq);
            };
            const uint4 u2 = q4k_rmv_ldg_stream_u4(p + 2ull * 32ull * 4ull);
            emit_c2(0, u5.w, u0.x, u0.y, u0.z);
            emit_c2(1, u0.z, u0.w, u1.x, u1.y);
            const uint4 u3 = q4k_rmv_ldg_stream_u4(p + 3ull * 32ull * 4ull);
            emit_c2(2, u1.y, u1.z, u1.w, u2.x);
            emit_c2(3, u2.x, u2.y, u2.z, u2.w);
            const uint4 u4 = q4k_rmv_ldg_stream_u4(p + 4ull * 32ull * 4ull);
            emit_c2(4, u2.w, u3.x, u3.y, u3.z);
            emit_c2(5, u3.z, u3.w, u4.x, u4.y);
            emit_c2(6, u4.y, u4.z, u4.w, u5.x);
            emit_c2(7, u5.x, u5.y, u5.z, u5.w);
        }
    } else {
        for (int32_t kt = kt0; kt < kt1; kt += NW) {
            const uint32_t * p = wbase + (uint64_t) kt * (uint64_t) WCH * 32ull * 4ull;
            uint32_t         wd[W];
            Q4_UNROLL for (int c = 0; c < WCH; ++c) {
                const uint4 x = q4k_rmv_ldg_stream_u4(p + (uint64_t) c * 32ull * 4ull);
                wd[4 * c] = x.x; wd[4 * c + 1] = x.y; wd[4 * c + 2] = x.z; wd[4 * c + 3] = x.w;
            }
            const uint4 bq = load_bq(kt);
            prefetch_kt(kt + NW);
            Q4_UNROLL for (int j = 0; j < 8; ++j) {
                uint32_t av0[4] = {q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 0), q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 4),
                                   q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 1), q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 5)};
                uint32_t av1[4] = {q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 2), q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 6),
                                   q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 3), q4k_rmv_sreg_c01<CODE>(wd, 8 * j + 7)};
                mma_pair(j, av0, av1, bq);
            }
        }
    }

    Q4_UNROLL for (int c = 0; c < 2; ++c) {
        const int col = 2 * t + c;
        if (col < tn) {
            const int rsw = q4k_rmv_rsw(col);
            Q4_UNROLL for (int q = 0; q < 4; ++q) {
                *reinterpret_cast<int4 *>(red + col * 128 + ((16 * g + 4 * q) ^ rsw)) =
                    make_int4(acc[2 * q][c], acc[2 * q][2 + c], acc[2 * q + 1][c], acc[2 * q + 1][2 + c]);
            }
        }
    }
}

#endif  // Q4K_FITQ_IMMA_HW

#if defined(Q4K_FITQ_IMMA_HW)
Q4_DEV int32_t q4k_fitq_swz16(int32_t row, int32_t c) {
    return (row << 4) + ((c ^ ((row >> 1) & 3)) << 2);
}

Q4_DEV void q4k_imma_cp_async16_sm(uint32_t sm_dst, const void * src_gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm_dst), "l"(src_gmem), "r"(valid ? 16 : 0)
                 : "memory");
}

Q4_DEV void q4k_fitq_st4_sm(uint32_t sm_dst, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(sm_dst), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

// Zero-stack, 1x-load, warp-partitioned repacked A-tile stager for IMMA Prompt GEMM (0-ULP bit-exact):
// Each warp wid unpacks 8/NW row-pairs j of the 128x64 slab directly from [WCH][32 tiles][4 u32] into XOR-swizzled
// STR=16 a_buf using only registers (0 bank conflicts on ldmatrix.x4 and cp.async, 32 KiB total SMEM).
template <int NT, int CODE>
Q4_DEV void q4k_fitq_imma_stage_a_rep_code(int32_t tid, int32_t k0, int32_t K, int32_t raw_sb,
                                           const uint8_t * base, uint64_t off_streams, uint32_t * a_buf) {
    constexpr int32_t NW    = NT / 32;  // 4 or 8
    const int32_t     wid   = tid >> 5;
    const int32_t     lane  = tid & 31;
    const int32_t     g     = lane >> 2;  // 0..7 strip
    const int32_t     t     = lane & 3;   // 0..3 K-subtile
    const int32_t     n_k64 = K >> 6;
    const int32_t     ks64  = k0 >> 6;
    const bool        ok    = (raw_sb >= 0) && (ks64 < n_k64);

    auto store_pair = [&](int j, const uint32_t av0[4], const uint32_t av1[4]) {
        const int32_t r0 = g * 16 + 2 * j;
        *reinterpret_cast<uint4 *>(a_buf + q4k_fitq_swz16(r0 + 0, t)) =
            make_uint4(av0[0], av0[2], av1[0], av1[2]);
        *reinterpret_cast<uint4 *>(a_buf + q4k_fitq_swz16(r0 + 1, t)) =
            make_uint4(av0[1], av0[3], av1[1], av1[3]);
    };
    if (!ok) {
        constexpr int NP = 8 / NW;
        const uint32_t z[4] = {0u, 0u, 0u, 0u};
        Q4_UNROLL for (int p = 0; p < NP; ++p) {
            store_pair(wid * NP + p, z, z);
        }
        return;
    }

    constexpr int W   = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24
                      : (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
    constexpr int WCH = W / 4;
    const uint32_t * const wtp =
        reinterpret_cast<const uint32_t *>(base + off_streams) +
        ((uint64_t) raw_sb * (uint64_t) n_k64 + (uint64_t) ks64) * (uint64_t) WCH * 32ull * 4ull;
    // Prefetch next K-tile into L2 on warp 0 so DRAM latency overlaps MMA.
    if (wid == 0 && ks64 + 1 < n_k64) {
        const uint32_t * const pn = wtp + (uint64_t) WCH * 32ull * 4ull;
        constexpr int          NL = WCH * 4;
        if constexpr (NL <= 32) {
            if (lane < NL) {
                q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
            }
        } else {
            q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
        }
    }
    const uint32_t * const p = wtp + (uint64_t) lane * 4ull;
    // Prefill reuses every weight slab across all N-tiles (up to 32x) and across warps within a CTA:
    // use L1+L2-cached __ldg instead of streaming evict-first __ldcs!
    auto ld_c = [&](int c) -> uint4 {
        return __ldg(reinterpret_cast<const uint4 *>(p + (uint64_t) c * 128ull));
    };
    auto ld_w = [&](int idx) -> uint32_t {
        return __ldg(p + (uint64_t) (idx >> 2) * 128ull + (idx & 3));
    };

    if constexpr (CODE == 6) {
        if constexpr (NW == 4) {
            const uint4    uc  = ld_c(wid);
            const uint32_t cp  = ld_w((4 * wid - 1) & 15);
            const uint4    fv0 = ld_c(4 + 2 * wid);
            const uint4    fv1 = ld_c(4 + 2 * wid + 1);
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<6>(cp, uc.x, uc.y, fv0.x, fv0.y, fv0.z, fv0.w, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<6>(uc.y, uc.z, uc.w, fv1.x, fv1.y, fv1.z, fv1.w, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint4    uc = ld_c(wid >> 1);
            const uint32_t c0 = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : uc.y;
            const uint32_t c1 = ((wid & 1) == 0) ? uc.x : uc.z;
            const uint32_t c2 = ((wid & 1) == 0) ? uc.y : uc.w;
            const uint4    fv = ld_c(4 + wid);
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<6>(c0, c1, c2, fv.x, fv.y, fv.z, fv.w, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 5) {
        if constexpr (NW == 4) {
            const uint4    uc  = ld_c(wid);
            const uint32_t cp  = ld_w((4 * wid - 1) & 15);
            const int      fc  = 4 + ((6 * wid) >> 2);
            const uint4    u0  = ld_c(fc);
            const uint4    u1  = ld_c(fc + 1);
            const bool     odd = (wid & 1) != 0;
            const uint32_t f0a = odd ? u0.z : u0.x;
            const uint32_t f1a = odd ? u0.w : u0.y;
            const uint32_t f2a = odd ? u1.x : u0.z;
            const uint32_t f0b = odd ? u1.y : u0.w;
            const uint32_t f1b = odd ? u1.z : u1.x;
            const uint32_t f2b = odd ? u1.w : u1.y;
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<5>(cp, uc.x, uc.y, f0a, f1a, f2a, 0u, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<5>(uc.y, uc.z, uc.w, f0b, f1b, f2b, 0u, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint4    uc  = ld_c(wid >> 1);
            const uint32_t c0  = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : uc.y;
            const uint32_t c1  = ((wid & 1) == 0) ? uc.x : uc.z;
            const uint32_t c2  = ((wid & 1) == 0) ? uc.y : uc.w;
            const int      fw0 = 16 + 3 * wid;
            const uint32_t f0  = ld_w(fw0 + 0);
            const uint32_t f1  = ld_w(fw0 + 1);
            const uint32_t f2  = ld_w(fw0 + 2);
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<5>(c0, c1, c2, f0, f1, f2, 0u, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 4) {
        if constexpr (NW == 4) {
            const uint4    uc = ld_c(wid);
            const uint32_t cp = ld_w((4 * wid - 1) & 15);
            const uint4    fv = ld_c(4 + wid);
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<4>(cp, uc.x, uc.y, fv.x, fv.y, 0u, 0u, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<4>(uc.y, uc.z, uc.w, fv.z, fv.w, 0u, 0u, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint4    uc = ld_c(wid >> 1);
            const uint32_t c0 = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : uc.y;
            const uint32_t c1 = ((wid & 1) == 0) ? uc.x : uc.z;
            const uint32_t c2 = ((wid & 1) == 0) ? uc.y : uc.w;
            const uint4    fv = ld_c(4 + (wid >> 1));
            const uint32_t f0 = ((wid & 1) == 0) ? fv.x : fv.z;
            const uint32_t f1 = ((wid & 1) == 0) ? fv.y : fv.w;
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c456<4>(c0, c1, c2, f0, f1, 0u, 0u, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 3) {
        auto emit_c3 = [&](int j, uint32_t f0, uint32_t f1) {
            const int      b_min = (48 * j + 358) % 384;
            const int      w0    = b_min >> 5;
            const uint32_t v0    = ld_w(w0);
            const uint32_t v1    = ld_w((w0 + 1) % 12);
            const uint32_t v2    = ld_w((w0 + 2) % 12);
            auto sreg3 = [&](int s) -> uint32_t {
                const int      t   = 8 * j + s;
                const int      b   = ((t + 1) * 6 - 32 + 384) % 384;
                const int      i0  = b >> 5;
                const int      r   = b & 31;
                const int      rel = (i0 - w0 + 12) % 12;
                const uint32_t wa  = (rel == 0) ? v0 : ((rel == 1) ? v1 : v2);
                const uint32_t wb  = (rel == 0) ? v1 : ((rel == 1) ? v2 : 0u);
                const uint32_t x   = (r == 0 ? wa : __funnelshift_l(wb, wa, (unsigned) r)) & 0x00FFFFFFu;
                const uint32_t A   = x * q4k_rmv_k0(s & 3);
                const uint32_t cv  = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                const uint32_t wf  = (s & 4) ? f1 : f0;
                const int      ss  = s & 3;
                const uint32_t fv  = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
                return cv + 4u * fv;
            };
            const uint32_t av0[4] = {sreg3(0), sreg3(4), sreg3(1), sreg3(5)};
            const uint32_t av1[4] = {sreg3(2), sreg3(6), sreg3(3), sreg3(7)};
            store_pair(j, av0, av1);
        };
        if constexpr (NW == 4) {
            const uint4 fv = ld_c(3 + wid);
            emit_c3(2 * wid, fv.x, fv.y);
            emit_c3(2 * wid + 1, fv.z, fv.w);
        } else {
            const uint4    fv = ld_c(3 + (wid >> 1));
            const uint32_t f0 = ((wid & 1) == 0) ? fv.x : fv.z;
            const uint32_t f1 = ((wid & 1) == 0) ? fv.y : fv.w;
            emit_c3(wid, f0, f1);
        }
    } else if constexpr (CODE == 2) {
        constexpr int NP = 8 / NW;
        Q4_UNROLL for (int pp = 0; pp < NP; ++pp) {
            const int      j  = wid * NP + pp;
            const int      b0 = (3 * j + 23) % 24;
            const uint32_t v0 = ld_w(b0);
            const uint32_t v1 = ld_w(3 * j + 0);
            const uint32_t v2 = ld_w(3 * j + 1);
            const uint32_t v3 = ld_w(3 * j + 2);
            uint32_t       av0[4], av1[4];
            q4k_rmv_tile_c2(v0, v1, v2, v3, av0, av1);
            store_pair(j, av0, av1);
        }
    } else {
        constexpr int KS  = (CODE == 0) ? 8 : 10;
        constexpr int TOT = 32 * W;
        constexpr int NP  = 8 / NW;
        Q4_UNROLL for (int pp = 0; pp < NP; ++pp) {
            const int      j     = wid * NP + pp;
            const int      b_min = (((8 * j + 1) * KS - 32) % TOT + TOT) % TOT;
            const int      w0    = b_min >> 5;
            const uint32_t v0    = ld_w(w0);
            const uint32_t v1    = ld_w((w0 + 1) % W);
            const uint32_t v2    = ld_w((w0 + 2) % W);
            const uint32_t v3    = ld_w((w0 + 3) % W);
            auto sreg01 = [&](int s) -> uint32_t {
                const int      t   = 8 * j + s;
                const int      b   = (((t + 1) * KS - 32) % TOT + TOT) % TOT;
                const int      i0  = b >> 5;
                const int      r   = b & 31;
                const int      rel = (i0 - w0 + W) % W;
                const uint32_t wa  = (rel == 0) ? v0 : ((rel == 1) ? v1 : ((rel == 2) ? v2 : v3));
                const uint32_t wb  = (rel == 0) ? v1 : ((rel == 1) ? v2 : ((rel == 2) ? v3 : 0u));
                const uint32_t x   = (r == 0) ? wa : __funnelshift_l(wb, wa, (unsigned) r);
                const uint32_t r1  = x * q4k_rmv_ksy(s & 3);
                return (r1 & 0x87878787u) * 0x11u + r1;
            };
            const uint32_t av0[4] = {sreg01(0), sreg01(4), sreg01(1), sreg01(5)};
            const uint32_t av1[4] = {sreg01(2), sreg01(6), sreg01(3), sreg01(7)};
            store_pair(j, av0, av1);
        }
    }
}

template <int NT, int CODE>
__noinline__ Q4_DEV void q4k_fitq_imma_stage_a_rep_c01(int32_t tid, int32_t k0, int32_t K, int32_t raw_sb,
                                                       const uint8_t * base, uint64_t off_streams, uint32_t sm_a_buf) {
    constexpr int32_t NW    = NT / 32;
    const int32_t     wid   = tid >> 5;
    const int32_t     lane  = tid & 31;
    const int32_t     g     = lane >> 2;
    const int32_t     t     = lane & 3;
    const int32_t     n_k64 = K >> 6;
    const int32_t     ks64  = k0 >> 6;
    const bool        ok    = (raw_sb >= 0) && (ks64 < n_k64);

    auto store_pair = [&](int j, const uint32_t av0[4], const uint32_t av1[4]) {
        const int32_t  r0  = g * 16 + 2 * j;
        const uint32_t a0  = sm_a_buf + (uint32_t) q4k_fitq_swz16(r0 + 0, t) * 4u;
        const uint32_t a1  = sm_a_buf + (uint32_t) q4k_fitq_swz16(r0 + 1, t) * 4u;
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "r"(a0), "r"(av0[0]), "r"(av0[2]), "r"(av1[0]), "r"(av1[2]));
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "r"(a1), "r"(av0[1]), "r"(av0[3]), "r"(av1[1]), "r"(av1[3]));
    };
    if (!ok) {
        constexpr int  NP   = 8 / NW;
        const uint32_t z[4] = {0u, 0u, 0u, 0u};
        Q4_UNROLL for (int p = 0; p < NP; ++p) {
            store_pair(wid * NP + p, z, z);
        }
        return;
    }

    constexpr int          W   = (CODE == 0) ? 16 : 20;
    constexpr int          WCH = W / 4;
    const uint32_t * const wtp =
        reinterpret_cast<const uint32_t *>(base + off_streams) +
        ((uint64_t) raw_sb * (uint64_t) n_k64 + (uint64_t) ks64) * (uint64_t) WCH * 32ull * 4ull;
    if (wid == 0 && ks64 + 1 < n_k64) {
        const uint32_t * const pn = wtp + (uint64_t) WCH * 32ull * 4ull;
        constexpr int          NL = WCH * 4;
        if (lane < NL) {
            q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
        }
    }
    const uint32_t * const p = wtp + (uint64_t) lane * 4ull;
    auto ld_w = [&](int idx) -> uint32_t {
        return __ldg(p + (uint64_t) (idx >> 2) * 128ull + (idx & 3));
    };
    constexpr int KS  = (CODE == 0) ? 8 : 10;
    constexpr int TOT = 32 * W;
    constexpr int NP  = 8 / NW;
    Q4_UNROLL for (int pp = 0; pp < NP; ++pp) {
        const int      j     = wid * NP + pp;
        const int      b_min = (((8 * j + 1) * KS - 32) % TOT + TOT) % TOT;
        const int      w0    = b_min >> 5;
        const uint32_t v0    = ld_w(w0);
        const uint32_t v1    = ld_w((w0 + 1) % W);
        const uint32_t v2    = ld_w((w0 + 2) % W);
        const uint32_t v3    = ld_w((w0 + 3) % W);
        auto sreg01 = [&](int s) -> uint32_t {
            const int      t_idx = 8 * j + s;
            const int      b     = (((t_idx + 1) * KS - 32) % TOT + TOT) % TOT;
            const int      i0    = b >> 5;
            const int      r     = b & 31;
            const int      rel   = (i0 - w0 + W) % W;
            const uint32_t wa    = (rel == 0) ? v0 : ((rel == 1) ? v1 : ((rel == 2) ? v2 : v3));
            const uint32_t wb    = (rel == 0) ? v1 : ((rel == 1) ? v2 : ((rel == 2) ? v3 : 0u));
            const uint32_t x     = (r == 0) ? wa : __funnelshift_l(wb, wa, (unsigned) r);
            const uint32_t r1    = x * q4k_rmv_ksy(s & 3);
            return (r1 & 0x87878787u) * 0x11u + r1;
        };
        const uint32_t av0[4] = {sreg01(0), sreg01(4), sreg01(1), sreg01(5)};
        const uint32_t av1[4] = {sreg01(2), sreg01(6), sreg01(3), sreg01(7)};
        store_pair(j, av0, av1);
    }
}

// Fast B-tile stager using precomputed per-thread xrow0, xrow1 (eliminates 2*n_k64 cols[] reads & runtime divides!).
template <int NT, int BN>
Q4_DEV void q4k_fitq_imma_stage_b_pre(int32_t tid, int32_t k0, int32_t K, int32_t col_n, int32_t xrow0, int32_t xrow1,
                                      const int32_t * xq, uint32_t * b_buf) {
    constexpr int32_t STR  = q4k_fitq_imma_gemm_str;
    const int64_t     k4   = (int64_t) (K >> 2);
    const int32_t     c16  = (tid & 3) << 4;
    const bool        k_ok = (k0 + c16 < K);
    const int32_t     tok0 = tid >> 2;
    const int32_t     tok1 = (NT + tid) >> 2;
    const bool        v0   = (tok0 < col_n) && k_ok;
    const bool        v1   = (tok1 < col_n) && k_ok;
    const int32_t *   src0 = v0 ? (xq + (int64_t) xrow0 * k4 + (int64_t) ((k0 + c16) >> 2)) : xq;
    const int32_t *   src1 = v1 ? (xq + (int64_t) xrow1 * k4 + (int64_t) ((k0 + c16) >> 2)) : xq;
    q4k_imma_cp_async16(b_buf + tok0 * STR + (c16 >> 2), src0, v0);
    q4k_imma_cp_async16(b_buf + tok1 * STR + (c16 >> 2), src1, v1);
}

// Split raw-weight loader + interleaved ALU unpacker for codes 3, 4, 5, 6:
// - Precomputed streaming pointer wtp eliminates 64-bit IMAD/LEA address math inside the K-loop.
// - load_a_raw issues non-blocking __ldg before mma_half(0) so DRAM/L2 latency is hidden behind 16 IMMAs.
// - mma_half_unpack interleaves 4 pairs of sreg() ALU unpacks + 2 STS.128 stores inside mma_half(1)
//   so INT32 decompression runs concurrently on EXU behind the 16 IMMAs on Tensor Cores!
template <int NT, int CODE>
struct q4k_imma_rep_raw {
    uint4    uc;
    uint32_t cp;
    uint4    fv0;
    uint4    fv1;
    uint32_t f0, f1, f2;
};

template <int NT, int CODE>
Q4_DEV void q4k_fitq_imma_load_a_raw_ptr(int32_t wid, int32_t lane, const uint32_t * wtp, bool prefetch_next,
                                         q4k_imma_rep_raw<NT, CODE> & r) {
    constexpr int32_t NW  = NT / 32;
    constexpr int     W   = (CODE == 2) ? 24 : (CODE == 3) ? 28 : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
    constexpr int     WCH = W / 4;
    if (wid == 0 && prefetch_next) {
        const uint32_t * const pn = wtp + (uint64_t) WCH * 32ull * 4ull;
        constexpr int          NL = WCH * 4;
        if constexpr (NL <= 32) {
            if (lane < NL) {
                q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
            }
        } else {
            q4k_rmv_prefetch_l2(pn + (uint64_t) lane * 32ull);
        }
    }
    const uint32_t * const p = wtp + (uint64_t) lane * 4ull;
    auto ld_c = [&](int c) -> uint4 { return __ldg(reinterpret_cast<const uint4 *>(p + (uint64_t) c * 128ull)); };
    auto ld_w = [&](int idx) -> uint32_t { return __ldg(p + (uint64_t) (idx >> 2) * 128ull + (idx & 3)); };

    if constexpr (CODE == 6) {
        if constexpr (NW == 4) {
            r.uc  = ld_c(wid);
            r.cp  = ld_w((4 * wid - 1) & 15);
            r.fv0 = ld_c(4 + 2 * wid);
            r.fv1 = ld_c(4 + 2 * wid + 1);
        } else {
            r.uc  = ld_c(wid >> 1);
            r.cp  = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : r.uc.y;
            r.fv0 = ld_c(4 + wid);
        }
    } else if constexpr (CODE == 5) {
        if constexpr (NW == 4) {
            r.uc         = ld_c(wid);
            r.cp         = ld_w((4 * wid - 1) & 15);
            const int fc = 4 + ((6 * wid) >> 2);
            r.fv0        = ld_c(fc);
            r.fv1        = ld_c(fc + 1);
        } else {
            r.uc          = ld_c(wid >> 1);
            r.cp          = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : r.uc.y;
            const int fw0 = 16 + 3 * wid;
            r.f0          = ld_w(fw0 + 0);
            r.f1          = ld_w(fw0 + 1);
            r.f2          = ld_w(fw0 + 2);
        }
    } else if constexpr (CODE == 4) {
        if constexpr (NW == 4) {
            r.uc  = ld_c(wid);
            r.cp  = ld_w((4 * wid - 1) & 15);
            r.fv0 = ld_c(4 + wid);
        } else {
            r.uc  = ld_c(wid >> 1);
            r.cp  = ((wid & 1) == 0) ? ld_w((2 * wid - 1) & 15) : r.uc.y;
            r.fv0 = ld_c(4 + (wid >> 1));
        }
    } else if constexpr (CODE == 2) {
        // CODE == 2 (NW == 8, W = 24): 4 exact words [(wid==0 ? 23 : 3*wid-1), 3*wid+0..2], zero branch/modulo overhead.
        const int b0 = (wid == 0) ? 23 : (3 * wid - 1);
        r.uc.x       = ld_w(b0);
        r.uc.y       = ld_w(3 * wid + 0);
        r.uc.z       = ld_w(3 * wid + 1);
        r.uc.w       = ld_w(3 * wid + 2);
    } else {
        // CODE == 3 (NW == 8): 1 tile j = wid -> 3 coarse words (f0, f1, f2) + 2 fine words (uc.x, uc.y).
        const int b_min = (wid == 0) ? 358 : (48 * wid - 26);
        const int w0    = b_min >> 5;
        const int w1    = (w0 == 11) ? 0 : (w0 + 1);
        const int w2    = (w1 == 11) ? 0 : (w1 + 1);
        r.f0            = ld_w(w0);
        r.f1            = ld_w(w1);
        r.f2            = ld_w(w2);
        const uint4 fv  = ld_c(3 + (wid >> 1));
        r.uc.x          = ((wid & 1) == 0) ? fv.x : fv.z;
        r.uc.y          = ((wid & 1) == 0) ? fv.y : fv.w;
    }
}

template <int NT, int CODE>
Q4_DEV void q4k_fitq_imma_unpack_a_raw(int32_t tid, const q4k_imma_rep_raw<NT, CODE> & r, uint32_t * a_buf) {
    constexpr int32_t NW   = NT / 32;
    const int32_t     wid  = tid >> 5;
    const int32_t     lane = tid & 31;
    const int32_t     g    = lane >> 2;
    const int32_t     t    = lane & 3;
    auto store_pair = [&](int j, const uint32_t av0[4], const uint32_t av1[4]) {
        const int32_t r0 = g * 16 + 2 * j;
        *reinterpret_cast<uint4 *>(a_buf + q4k_fitq_swz16(r0 + 0, t)) =
            make_uint4(av0[0], av0[2], av1[0], av1[2]);
        *reinterpret_cast<uint4 *>(a_buf + q4k_fitq_swz16(r0 + 1, t)) =
            make_uint4(av0[1], av0[3], av1[1], av1[3]);
    };
    uint32_t av0[4], av1[4];
    if constexpr (CODE == 6) {
        if constexpr (NW == 4) {
            q4k_rmv_tile_c456<6>(r.cp, r.uc.x, r.uc.y, r.fv0.x, r.fv0.y, r.fv0.z, r.fv0.w, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<6>(r.uc.y, r.uc.z, r.uc.w, r.fv1.x, r.fv1.y, r.fv1.z, r.fv1.w, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint32_t c1 = ((wid & 1) == 0) ? r.uc.x : r.uc.z;
            const uint32_t c2 = ((wid & 1) == 0) ? r.uc.y : r.uc.w;
            q4k_rmv_tile_c456<6>(r.cp, c1, c2, r.fv0.x, r.fv0.y, r.fv0.z, r.fv0.w, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 5) {
        if constexpr (NW == 4) {
            const bool     odd = (wid & 1) != 0;
            const uint32_t f0a = odd ? r.fv0.z : r.fv0.x;
            const uint32_t f1a = odd ? r.fv0.w : r.fv0.y;
            const uint32_t f2a = odd ? r.fv1.x : r.fv0.z;
            const uint32_t f0b = odd ? r.fv1.y : r.fv0.w;
            const uint32_t f1b = odd ? r.fv1.z : r.fv1.x;
            const uint32_t f2b = odd ? r.fv1.w : r.fv1.y;
            q4k_rmv_tile_c456<5>(r.cp, r.uc.x, r.uc.y, f0a, f1a, f2a, 0u, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<5>(r.uc.y, r.uc.z, r.uc.w, f0b, f1b, f2b, 0u, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint32_t c1 = ((wid & 1) == 0) ? r.uc.x : r.uc.z;
            const uint32_t c2 = ((wid & 1) == 0) ? r.uc.y : r.uc.w;
            q4k_rmv_tile_c456<5>(r.cp, c1, c2, r.f0, r.f1, r.f2, 0u, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 4) {
        if constexpr (NW == 4) {
            q4k_rmv_tile_c456<4>(r.cp, r.uc.x, r.uc.y, r.fv0.x, r.fv0.y, 0u, 0u, av0, av1);
            store_pair(2 * wid, av0, av1);
            q4k_rmv_tile_c456<4>(r.uc.y, r.uc.z, r.uc.w, r.fv0.z, r.fv0.w, 0u, 0u, av0, av1);
            store_pair(2 * wid + 1, av0, av1);
        } else {
            const uint32_t c1 = ((wid & 1) == 0) ? r.uc.x : r.uc.z;
            const uint32_t c2 = ((wid & 1) == 0) ? r.uc.y : r.uc.w;
            const uint32_t f0 = ((wid & 1) == 0) ? r.fv0.x : r.fv0.z;
            const uint32_t f1 = ((wid & 1) == 0) ? r.fv0.y : r.fv0.w;
            q4k_rmv_tile_c456<4>(r.cp, c1, c2, f0, f1, 0u, 0u, av0, av1);
            store_pair(wid, av0, av1);
        }
    } else if constexpr (CODE == 2) {
        // CODE == 2 (NW == 8)
        q4k_rmv_tile_c2(r.uc.x, r.uc.y, r.uc.z, r.uc.w, av0, av1);
        store_pair(wid, av0, av1);
    } else {
        // CODE == 3 (NW == 8): pre-shift 3 coarse words by r0 = (wid & 1) ? 22 : 6 once, then 8 constant-shift extracts.
        const uint32_t r0  = (wid & 1) ? 22u : 6u;
        const uint32_t u0  = __funnelshift_l(r.f1, r.f0, r0);
        const uint32_t u1  = __funnelshift_l(r.f2, r.f1, r0);
        const uint32_t u2  = r.f2 << r0;
        auto sreg3 = [&](int s) -> uint32_t {
            uint32_t x;
            switch (s) {
                case 0:  x = u0; break;
                case 1:  x = __funnelshift_l(u1, u0, 6u); break;
                case 2:  x = __funnelshift_l(u1, u0, 12u); break;
                case 3:  x = __funnelshift_l(u1, u0, 18u); break;
                case 4:  x = __funnelshift_l(u1, u0, 24u); break;
                case 5:  x = __funnelshift_l(u1, u0, 30u); break;
                case 6:  x = __funnelshift_l(u2, u1, 4u); break;
                default: x = __funnelshift_l(u2, u1, 10u); break;
            }
            const uint32_t A  = (x & 0x00FFFFFFu) * q4k_rmv_k0(s & 3);
            const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            const uint32_t wf = (s & 4) ? r.uc.y : r.uc.x;
            const int      ss = s & 3;
            const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
            return cv + 4u * fv;
        };
        const uint32_t a0v[4] = {sreg3(0), sreg3(4), sreg3(1), sreg3(5)};
        const uint32_t a1v[4] = {sreg3(2), sreg3(6), sreg3(3), sreg3(7)};
        store_pair(wid, a0v, a1v);
    }
}

// Zero-bank-conflict XOR-swizzled STR=16 MMA half with precomputed 32-bit SMEM addresses (0 address ALU, 0 stack spills).
Q4_DEV void q4k_fitq_imma_gemm_mma_half_sm(const q4_item & it, uint32_t sm_a, uint32_t sm_b, int32_t acc[4][4][4]) {
    uint32_t b0[4], b1[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0[0]), "=r"(b1[0]), "=r"(b0[1]), "=r"(b1[1])
                 : "r"(sm_b));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0[2]), "=r"(b1[2]), "=r"(b0[3]), "=r"(b1[3])
                 : "r"(sm_b + 1024u));
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(sm_a + (uint32_t) (mi * 1024)));
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            q4k_imma_m16n8k32_u8s8(it, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a0, a1, a2, a3,
                                   b0[ni], b1[ni], acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

// Interleaved mma_half(kw=8) + unpack_a for NT=256 (NW=8), CODE in {3, 4, 5, 6} with precomputed 32-bit SMEM addresses:
// Overlaps the 4 pairs of sreg() INT32 ALU decompression + 2 STS.128 stores directly with the 4 mi iterations.
template <int CODE>
Q4_DEV void q4k_fitq_imma_mma_half_unpack_256(const q4_item & it, int32_t wid, uint32_t sm_a, uint32_t sm_b,
                                              uint32_t sm_a_st, const q4k_imma_rep_raw<256, CODE> & raw, bool warp_on,
                                              int32_t acc[4][4][4]) {
    uint32_t b0[4], b1[4];
    if (warp_on) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0[0]), "=r"(b1[0]), "=r"(b0[1]), "=r"(b1[1])
                     : "r"(sm_b));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0[2]), "=r"(b1[2]), "=r"(b0[3]), "=r"(b1[3])
                     : "r"(sm_b + 1024u));
    }

    auto mma_mi = [&](int mi) {
        if (warp_on) {
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(sm_a + (uint32_t) (mi * 1024)));
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                q4k_imma_m16n8k32_u8s8(it, acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], a0, a1, a2,
                                       a3, b0[ni], b1[ni], acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2],
                                       acc[mi][ni][3]);
            }
        }
    };

    const uint32_t c1  = ((wid & 1) == 0) ? raw.uc.x : raw.uc.z;
    const uint32_t c2  = ((wid & 1) == 0) ? raw.uc.y : raw.uc.w;
    const uint32_t f40 = ((wid & 1) == 0) ? raw.fv0.x : raw.fv0.z;
    const uint32_t f41 = ((wid & 1) == 0) ? raw.fv0.y : raw.fv0.w;
    uint32_t       u03 = 0u, u13 = 0u, u23 = 0u;
    if constexpr (CODE == 3) {
        const uint32_t r03 = (wid & 1) ? 22u : 6u;
        u03                = __funnelshift_l(raw.f1, raw.f0, r03);
        u13                = __funnelshift_l(raw.f2, raw.f1, r03);
        u23                = raw.f2 << r03;
    }

    auto sreg = [&](int s) -> uint32_t {
        if constexpr (CODE == 6) {
            return q4k_rmv_sreg_c456<6>(raw.cp, c1, c2, raw.fv0.x, raw.fv0.y, raw.fv0.z, raw.fv0.w, s);
        } else if constexpr (CODE == 5) {
            return q4k_rmv_sreg_c456<5>(raw.cp, c1, c2, raw.f0, raw.f1, raw.f2, 0u, s);
        } else if constexpr (CODE == 4) {
            return q4k_rmv_sreg_c456<4>(raw.cp, c1, c2, f40, f41, 0u, 0u, s);
        } else if constexpr (CODE == 2) {
            return q4k_rmv_sreg_c2(raw.uc.x, raw.uc.y, raw.uc.z, raw.uc.w, s);
        } else {
            uint32_t x;
            switch (s) {
                case 0:  x = u03; break;
                case 1:  x = __funnelshift_l(u13, u03, 6u); break;
                case 2:  x = __funnelshift_l(u13, u03, 12u); break;
                case 3:  x = __funnelshift_l(u13, u03, 18u); break;
                case 4:  x = __funnelshift_l(u13, u03, 24u); break;
                case 5:  x = __funnelshift_l(u13, u03, 30u); break;
                case 6:  x = __funnelshift_l(u23, u13, 4u); break;
                default: x = __funnelshift_l(u23, u13, 10u); break;
            }
            const uint32_t A  = (x & 0x00FFFFFFu) * q4k_rmv_k0(s & 3);
            const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            const uint32_t wf = (s & 4) ? raw.uc.y : raw.uc.x;
            const int      ss = s & 3;
            const uint32_t fv = ss == 0 ? (wf & 0x03030303u) : ((wf >> (2 * ss)) & 0x03030303u);
            return cv + 4u * fv;
        }
    };

    mma_mi(0);
    const uint32_t r00 = sreg(0);
    const uint32_t r01 = sreg(1);
    mma_mi(1);
    const uint32_t r02 = sreg(2);
    const uint32_t r03 = sreg(3);
    q4k_fitq_st4_sm(sm_a_st, r00, r01, r02, r03);
    mma_mi(2);
    const uint32_t r10 = sreg(4);
    const uint32_t r11 = sreg(5);
    mma_mi(3);
    const uint32_t r12 = sreg(6);
    const uint32_t r13 = sreg(7);
    q4k_fitq_st4_sm(sm_a_st + 64u, r10, r11, r12, r13);
}

// Single-code K-loop hoisted outside switch(code) with precomputed 32-bit XOR-swizzled STR=16 SMEM addresses,
// peeled final K-tile, streaming pointer increments, and overlapped INT32 decompression inside mma_half(1).
template <int NT, int BN, int C>
Q4_DEV void q4k_fitq_imma_gemm_rep_kloop(const q4_item & it, int32_t tid, int32_t wm, int32_t wn, int32_t K,
                                         int32_t col_n, int32_t xrow0, int32_t xrow1, int32_t raw_sb,
                                         const uint8_t * base, uint64_t off_streams, const int32_t * xq,
                                         uint32_t * a_lds, uint32_t * b_lds, bool warp_on, int32_t acc[4][4][4]) {
    constexpr int32_t  STR     = q4k_fitq_imma_gemm_rep_str;
    constexpr uint32_t A_BUF_B = 128u * (uint32_t) STR * 4u;  // 8192 bytes
    constexpr uint32_t B_BUF_B = (uint32_t) BN * (uint32_t) STR * 4u;
    const int32_t      n_k64   = (K + 63) >> 6;
    if (n_k64 <= 0 || raw_sb < 0) {
        return;
    }

    const int64_t   k4   = (int64_t) (K >> 2);
    const int32_t   c    = tid & 3;
    const int32_t   tok0 = tid >> 2;
    const int32_t   tok1 = (NT + tid) >> 2;
    const bool      v0   = (tok0 < col_n);
    const bool      v1   = (tok1 < col_n);
    const int32_t * bp0  = v0 ? (xq + (int64_t) xrow0 * k4 + (int64_t) (c << 2)) : xq;
    const int32_t * bp1  = v1 ? (xq + (int64_t) xrow1 * k4 + (int64_t) (c << 2)) : xq;
    const int32_t   wid  = tid >> 5;
    const int32_t   lane = tid & 31;

    // Precompute 32-bit SMEM byte addresses ONCE before K-loop (0 swizzle ALU inside K-loop).
    const uint32_t sm_a_base = static_cast<uint32_t>(__cvta_generic_to_shared(a_lds));
    const uint32_t sm_a_ld0  = static_cast<uint32_t>(
        __cvta_generic_to_shared(a_lds + q4k_fitq_swz16(wm + (lane & 15), lane >> 4)));
    const uint32_t sm_b_ld0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(b_lds + q4k_fitq_swz16(wn + (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1)));
    const uint32_t sm_b_st0 = static_cast<uint32_t>(__cvta_generic_to_shared(b_lds + q4k_fitq_swz16(tok0, c)));
    const uint32_t sm_b_st1 = static_cast<uint32_t>(__cvta_generic_to_shared(b_lds + q4k_fitq_swz16(tok1, c)));
    const uint32_t sm_a_st0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(a_lds + q4k_fitq_swz16((lane >> 2) * 16 + 2 * wid, lane & 3)));

    constexpr bool     USE_SPLIT_A = (C == 4 || C == 5 || C == 6 || (NT == 256 && (C == 2 || C == 3)));
    constexpr int      W_A         = (C == 2) ? 24 : (C == 3) ? 28 : (C == 4) ? 32 : (C == 5) ? 40 : (C == 6) ? 48 : 0;
    constexpr uint64_t STRIDE_W    = (uint64_t) (W_A / 4) * 32ull * 4ull;
    const uint32_t *   wtp         = USE_SPLIT_A
                                         ? (reinterpret_cast<const uint32_t *>(base + off_streams) +
                                            (uint64_t) raw_sb * (uint64_t) n_k64 * STRIDE_W)
                                         : nullptr;

    // Stage K-chunk 0
    q4k_imma_cp_async16_sm(sm_b_st0, bp0, v0);
    q4k_imma_cp_async16_sm(sm_b_st1, bp1, v1);
    bp0 += 16;
    bp1 += 16;
    constexpr int32_t N_P_M1 = 512 / NT;
    uint32_t          sm_a_cp[N_P_M1];
    if constexpr (C == -1) {
        const uint8_t * const wp0 = base + off_streams + (uint64_t) raw_sb * (uint64_t) n_k64 * 16ull * 512ull;
        Q4_UNROLL for (int32_t p = 0; p < N_P_M1; ++p) {
            const int32_t idx = p * NT + tid;
            const int32_t cc  = idx >> 5;
            const int32_t ln  = idx & 31;
            sm_a_cp[p]        = static_cast<uint32_t>(
                __cvta_generic_to_shared(a_lds + q4k_fitq_swz16((ln >> 2) * 16 + cc, ln & 3)));
            q4k_imma_cp_async16_sm(sm_a_cp[p], wp0 + (uint64_t) idx * 16ull, true);
        }
        q4k_imma_cp_commit();
    } else if constexpr (USE_SPLIT_A) {
        q4k_imma_cp_commit();
        q4k_imma_rep_raw<NT, C> raw;
        q4k_fitq_imma_load_a_raw_ptr<NT, C>(wid, lane, wtp, n_k64 > 1, raw);
        wtp += STRIDE_W;
        q4k_fitq_imma_unpack_a_raw<NT, C>(tid, raw, a_lds);
    } else if constexpr (C == 0 || C == 1) {
        q4k_imma_cp_commit();
        q4k_fitq_imma_stage_a_rep_c01<NT, C>(tid, 0, K, raw_sb, base, off_streams, sm_a_base);
    } else {
        q4k_imma_cp_commit();
        q4k_fitq_imma_stage_a_rep_code<NT, C>(tid, 0, K, raw_sb, base, off_streams, a_lds);
    }
    q4k_imma_cp_wait<0>();
    q4_sync(it);

    // Steady-state K-loop (ks64 = 0 .. n_k64 - 2): zero has_n/r.ok branches, zero swizzle ALU!
    const uint8_t * wp_m1 = (C == -1)
                                ? (base + off_streams + ((uint64_t) raw_sb * (uint64_t) n_k64 + 1ull) * 16ull * 512ull)
                                : nullptr;
    for (int32_t ks64 = 0; ks64 < n_k64 - 1; ++ks64) {
        const uint32_t a_cur_o = (ks64 & 1) ? A_BUF_B : 0u;
        const uint32_t b_cur_o = (ks64 & 1) ? B_BUF_B : 0u;
        const uint32_t a_nxt_o = a_cur_o ^ A_BUF_B;
        const uint32_t b_nxt_o = b_cur_o ^ B_BUF_B;

        q4k_imma_cp_async16_sm(sm_b_st0 + b_nxt_o, bp0, v0);
        q4k_imma_cp_async16_sm(sm_b_st1 + b_nxt_o, bp1, v1);
        bp0 += 16;
        bp1 += 16;
        if constexpr (C == -1) {
            Q4_UNROLL for (int32_t p = 0; p < N_P_M1; ++p) {
                const int32_t idx = p * NT + tid;
                q4k_imma_cp_async16_sm(sm_a_cp[p] + a_nxt_o, wp_m1 + (uint64_t) idx * 16ull, true);
            }
            wp_m1 += 16ull * 512ull;
        }
        q4k_imma_cp_commit();

        const uint32_t sm_a0 = sm_a_ld0 + a_cur_o;
        const uint32_t sm_b0 = sm_b_ld0 + b_cur_o;
        const uint32_t sm_a1 = sm_a0 ^ 32u;
        const uint32_t sm_b1 = sm_b0 ^ 32u;

        if constexpr (USE_SPLIT_A && NT == 256) {
            q4k_imma_rep_raw<256, C> raw;
            q4k_fitq_imma_load_a_raw_ptr<256, C>(wid, lane, wtp, ks64 + 2 < n_k64, raw);
            wtp += STRIDE_W;
            if (warp_on) {
                q4k_fitq_imma_gemm_mma_half_sm(it, sm_a0, sm_b0, acc);
            }
            q4k_fitq_imma_mma_half_unpack_256<C>(it, wid, sm_a1, sm_b1, sm_a_st0 + a_nxt_o, raw, warp_on, acc);
        } else if constexpr (USE_SPLIT_A) {
            q4k_imma_rep_raw<NT, C> raw;
            q4k_fitq_imma_load_a_raw_ptr<NT, C>(wid, lane, wtp, ks64 + 2 < n_k64, raw);
            wtp += STRIDE_W;
            if (warp_on) {
                q4k_fitq_imma_gemm_mma_half_sm(it, sm_a0, sm_b0, acc);
            }
            q4k_fitq_imma_unpack_a_raw<NT, C>(tid, raw, a_lds + ((ks64 & 1) ? 0 : 128 * STR));
            if (warp_on) {
                q4k_fitq_imma_gemm_mma_half_sm(it, sm_a1, sm_b1, acc);
            }
        } else {
            if (warp_on) {
                q4k_fitq_imma_gemm_mma_half_sm(it, sm_a0, sm_b0, acc);
            }
            if constexpr (C >= 0) {
                const int32_t k_nxt = (ks64 + 1) * 64;
                uint32_t *    a_nxt = a_lds + ((ks64 & 1) ? 0 : 128 * STR);
                if constexpr (C == 0 || C == 1) {
                    q4k_fitq_imma_stage_a_rep_c01<NT, C>(tid, k_nxt, K, raw_sb, base, off_streams,
                                                         sm_a_base + a_nxt_o);
                } else {
                    q4k_fitq_imma_stage_a_rep_code<NT, C>(tid, k_nxt, K, raw_sb, base, off_streams, a_nxt);
                }
            }
            if (warp_on) {
                q4k_fitq_imma_gemm_mma_half_sm(it, sm_a1, sm_b1, acc);
            }
        }

        q4k_imma_cp_wait<0>();
        q4_sync(it);
    }

    // Peeled final K-chunk (ks64 = n_k64 - 1)
    if (warp_on) {
        const uint32_t sm_a0 = sm_a_ld0 + (((n_k64 - 1) & 1) ? A_BUF_B : 0u);
        const uint32_t sm_b0 = sm_b_ld0 + (((n_k64 - 1) & 1) ? B_BUF_B : 0u);
        q4k_fitq_imma_gemm_mma_half_sm(it, sm_a0, sm_b0, acc);
        q4k_fitq_imma_gemm_mma_half_sm(it, sm_a0 ^ 32u, sm_b0 ^ 32u, acc);
    }
}

// Specialized zero-stack repacked IMMA Prompt GEMM (CUDA cc >= 80, 0-ULP bit-identical to q4k_fitq_imma_gemm).
// CODE >= -1: uniform code; -4: {3,4}; -5: {4,5}; -2: MoE {2..6}; -7: plain8+{2..6}; -3: all codes.
template <int NT, int BN, bool SHARED_X, int CODE>
Q4_DEV void q4k_fitq_imma_gemm_rep(const q4_item & it, unsigned char * lds, const q4a_fitq_imma_gemm & a) {
    static_assert((NT == 128 && BN == 64) || (NT == 256 && BN == 128),
                  "q4k_fitq_imma_gemm_rep: requires (NT=128, BN=64) or (NT=256, BN=128)");
    constexpr int32_t STR      = q4k_fitq_imma_gemm_rep_str;
    constexpr int32_t NW       = NT / 32;
    constexpr int32_t WN_WARPS = BN / 32;

    auto decode_tile = [&](int32_t & mb, int32_t & col_base, int32_t & col_n, int32_t & out_col0, int32_t & exp_id,
                           const uint8_t *& base) -> bool {
        const int32_t N   = a.mm.w.n_out;
        const int32_t n_m = (N + 127) >> 7;
        if (a.grouped == 0) {
            const int32_t n_n = (a.t_count + BN - 1) / BN;
            const int32_t bid = it.bx();
            if (bid >= n_m * n_n) {
                return false;
            }
            const int32_t gm        = a.gm > 0 ? a.gm : 4;
            const int32_t grp_tiles = gm * n_n;
            const int32_t grp       = bid / grp_tiles;
            const int32_t first_m   = grp * gm;
            const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
            const int32_t rem       = bid - grp * grp_tiles;
            mb                      = first_m + (rem % gm_cur);
            const int32_t nb        = rem / gm_cur;
            col_base                = nb * BN;
            col_n                   = (a.t_count - col_base) < BN ? (a.t_count - col_base) : BN;
            out_col0                = a.t_off + col_base;
            base                    = a.mm.w.data;
            exp_id                  = 0;
        } else {
            mb                = it.bx();
            const int32_t lti = it.by();
            if (mb >= n_m || lti >= a.t_count) {
                return false;
            }
            const int32_t ti = a.t_off + lti;
            const int32_t e  = a.mm.tiles[3 * ti + 0];
            const int32_t c0 = a.mm.tiles[3 * ti + 1];
            const int32_t nc = a.mm.tiles[3 * ti + 2];
            if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, BN)) {
                return false;
            }
            base     = (a.mm.w.experts != nullptr) ? a.mm.w.experts[e] : nullptr;
            exp_id   = e;
            col_base = lti * BN;
            col_n    = nc;
            out_col0 = c0;
        }
        return (base != nullptr && mb * 128 < N && col_n > 0);
    };

    const int32_t tid = it.tid();
    const int32_t wid = tid >> 5;
    const int32_t wm  = (wid / WN_WARPS) * 64;
    const int32_t wn  = (wid % WN_WARPS) * 32;

    int32_t acc[4][4][4];
    Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0;
            acc[mi][ni][3] = 0;
        }
    }

    // Scope all K-loop setup variables so zero epilogue metadata stays live across the K-loop (saves ~14 regs!).
    // Stash CTA-uniform tile metadata in the 32 B SMEM tail so the compiler cannot CSE it across the K-loop.
    constexpr size_t META_OFF = 64u * 128u * sizeof(int32_t);
    int32_t * const  meta_lds = reinterpret_cast<int32_t *>(lds + META_OFF);
    {
        int32_t         mb = 0, col_base = 0, col_n = 0, out_col0 = 0, exp_id = 0;
        const uint8_t * base = nullptr;
        if (!decode_tile(mb, col_base, col_n, out_col0, exp_id, base)) {
            return;
        }
        if (tid == 0) {
            meta_lds[0] = mb;
            meta_lds[1] = col_base;
            meta_lds[2] = col_n;
            meta_lds[3] = out_col0;
            meta_lds[4] = exp_id;
        }
        const int32_t  N           = a.mm.w.n_out;
        const int32_t  K           = a.mm.w.n_in;
        const int32_t  code        = a.mm.w.fitq[exp_id].code;
        const uint64_t off_streams = a.mm.w.fitq[exp_id].off_streams;
        const int32_t  raw_sb      = q4k_imma_strip_raw_r0(a.mm.w.fitq[exp_id], N, mb * 128, 0) >> 7;
        const int32_t  k0_div      = (SHARED_X && a.k0_div > 0) ? a.k0_div : 1;

        const int32_t tok0 = tid >> 2;
        const int32_t tok1 = (NT + tid) >> 2;
        int32_t       xrow0, xrow1;
        if constexpr (SHARED_X) {
            const bool k0_p8 = (k0_div == 8);
            const int32_t rc0 = (tok0 < col_n && a.mm.cols != nullptr) ? a.mm.cols[out_col0 + tok0] : -1;
            const int32_t rc1 = (tok1 < col_n && a.mm.cols != nullptr) ? a.mm.cols[out_col0 + tok1] : -1;
            xrow0 = (rc0 >= 0 && rc0 < a.mm.T) ? (k0_p8 ? (rc0 >> 3) : (rc0 / k0_div)) : 0;
            xrow1 = (rc1 >= 0 && rc1 < a.mm.T) ? (k0_p8 ? (rc1 >> 3) : (rc1 / k0_div)) : 0;
        } else {
            xrow0 = (tok0 < col_n) ? (col_base + tok0) : 0;
            xrow1 = (tok1 < col_n) ? (col_base + tok1) : 0;
        }

        uint32_t * const a_lds   = reinterpret_cast<uint32_t *>(lds);
        uint32_t * const b_lds   = a_lds + 2 * (128 * STR);
        const bool       warp_on = (wn < col_n);
#define Q4K_IMMA_RUN_K(C_VAL)                                                                                     \
    q4k_fitq_imma_gemm_rep_kloop<NT, BN, (C_VAL)>(it, tid, wm, wn, K, col_n, xrow0, xrow1, raw_sb, base,          \
                                                  off_streams, a.xq, a_lds, b_lds, warp_on, acc)
        if constexpr (CODE >= -1) {
            Q4K_IMMA_RUN_K(CODE);
        } else if constexpr (CODE == -4) {
            if (code == 3) {
                Q4K_IMMA_RUN_K(3);
            } else {
                Q4K_IMMA_RUN_K(4);
            }
        } else if constexpr (CODE == -5) {
            if (code == 4) {
                Q4K_IMMA_RUN_K(4);
            } else {
                Q4K_IMMA_RUN_K(5);
            }
        } else if constexpr (CODE == -6) {
            if (code == 4) {
                Q4K_IMMA_RUN_K(4);
            } else if (code == 5) {
                Q4K_IMMA_RUN_K(5);
            } else {
                Q4K_IMMA_RUN_K(6);
            }
        } else if constexpr (CODE == -8) {
            if (code == 3) {
                Q4K_IMMA_RUN_K(3);
            } else if (code == 4) {
                Q4K_IMMA_RUN_K(4);
            } else {
                Q4K_IMMA_RUN_K(5);
            }
        } else if constexpr (CODE == -9) {
            if (code == 2) {
                Q4K_IMMA_RUN_K(2);
            } else if (code == 3) {
                Q4K_IMMA_RUN_K(3);
            } else {
                Q4K_IMMA_RUN_K(4);
            }
        } else if constexpr (CODE == -2) {
            switch (code) {
                case 2: Q4K_IMMA_RUN_K(2); break;
                case 3: Q4K_IMMA_RUN_K(3); break;
                case 4: Q4K_IMMA_RUN_K(4); break;
                case 5: Q4K_IMMA_RUN_K(5); break;
                default: Q4K_IMMA_RUN_K(6); break;
            }
        } else if constexpr (CODE == -7) {
            switch (code) {
                case -1: Q4K_IMMA_RUN_K(-1); break;
                case 2: Q4K_IMMA_RUN_K(2); break;
                case 3: Q4K_IMMA_RUN_K(3); break;
                case 4: Q4K_IMMA_RUN_K(4); break;
                case 5: Q4K_IMMA_RUN_K(5); break;
                default: Q4K_IMMA_RUN_K(6); break;
            }
        } else {
            switch (code) {
                case -1: Q4K_IMMA_RUN_K(-1); break;
                case 0: Q4K_IMMA_RUN_K(0); break;
                case 1: Q4K_IMMA_RUN_K(1); break;
                case 2: Q4K_IMMA_RUN_K(2); break;
                case 3: Q4K_IMMA_RUN_K(3); break;
                case 4: Q4K_IMMA_RUN_K(4); break;
                case 5: Q4K_IMMA_RUN_K(5); break;
                default: Q4K_IMMA_RUN_K(6); break;
            }
        }
#undef Q4K_IMMA_RUN_K
    }
    q4_sync(it);

    const int32_t            mb        = meta_lds[0];
    const int32_t            col_base  = meta_lds[1];
    const int32_t            col_n     = meta_lds[2];
    const int32_t            out_col0  = meta_lds[3];
    const int32_t            exp_id    = meta_lds[4];
    const uint8_t * const    base      = (a.grouped == 0) ? a.mm.w.data : a.mm.w.experts[exp_id];
    const int32_t            N         = a.mm.w.n_out;
    const int32_t            log_m0    = mb * 128;
    const int32_t            k0_div    = (SHARED_X && a.k0_div > 0) ? a.k0_div : 1;
    const int32_t            lane      = tid & 31;
    const int32_t            g         = lane >> 2;
    const int32_t            t_lane    = lane & 3;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[exp_id];
    const int32_t            m_valid   = (N - log_m0) < 128 ? (N - log_m0) : 128;
    int32_t * const          c_lds     = reinterpret_cast<int32_t *>(lds);
    const int32_t            ep_raw_st = q4k_imma_strip_raw_r0(d, N, log_m0, lane >> 2);
    const int32_t            raw_ep    = (ep_raw_st >= 0) ? (ep_raw_st + ((lane & 3) << 2)) : -1;
    const int32_t            r_base    = lane << 2;
    float                    sr[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
    if (raw_ep >= 0) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            if (r_base + k < m_valid) {
                sr[k] = q4_f16_to_f32(s_row_ptr[raw_ep + k]);
            }
        }
    }
    uint32_t sign_mask = 0u;
    if (d.rot_out > 1 && d.off_out_signs != UINT64_MAX && raw_ep >= 0) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + d.off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }

    const int32_t n_passes = (BN == 128 && col_n > 64) ? 2 : 1;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t tok_off   = pass * 64;
        const int32_t pass_cols = (col_n - tok_off) < 64 ? (col_n - tok_off) : 64;
        if (pass > 0) {
            q4_sync(it);
        }
        const int32_t wn_p = wn - tok_off;
        if (wn_p >= 0 && wn_p < 64) {
            Q4_UNROLL for (int mi = 0; mi < 4; ++mi) {
                const int32_t r_lo = wm + mi * 16 + g;
                const int32_t r_hi = r_lo + 8;
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t c0   = wn_p + ni * 8 + t_lane * 2;
                    const int32_t swz0 = (c0 & 7) << 2;
                    const int32_t swz1 = ((c0 + 1) & 7) << 2;
                    if (c0 < pass_cols) {
                        c_lds[c0 * 128 + (r_lo ^ swz0)] = acc[mi][ni][0];
                        c_lds[c0 * 128 + (r_hi ^ swz0)] = acc[mi][ni][2];
                    }
                    if (c0 + 1 < pass_cols) {
                        c_lds[(c0 + 1) * 128 + (r_lo ^ swz1)] = acc[mi][ni][1];
                        c_lds[(c0 + 1) * 128 + (r_hi ^ swz1)] = acc[mi][ni][3];
                    }
                }
            }
        }
        q4_sync(it);
        for (int32_t col_p = wid; col_p < pass_cols; col_p += NW) {
            const int32_t col   = tok_off + col_p;
            const int32_t r_swz = r_base ^ ((col_p & 7) << 2);
            const int4    dv    = *reinterpret_cast<const int4 *>(c_lds + col_p * 128 + r_swz);
            const int32_t oc    = out_col0 + col;
            int32_t       xr    = col_base + col;
            if constexpr (SHARED_X) {
                const int32_t raw_c = (a.mm.cols != nullptr) ? a.mm.cols[oc] : -1;
                if (raw_c < 0 || raw_c >= a.mm.T) {
                    continue;
                }
                xr = raw_c / k0_div;
            }
            q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, dv, a.x_scale[xr], a.x_sum[xr],
                                        a.mm, oc, true, nullptr, 0, a.contig_y != 0);
        }
    }
}
#endif

// Repacked IMMA MV entry body: NT = NW * 32 (4 or 8 warps), T <= 8, CODE in [-1..6] or -2 (MoE 2..6) or -3 (all codes).
template <int CODE, bool KS1, int NW = 4>
Q4_DEV void q4k_fitq_imma_rmv(const q4_item & it, unsigned char * lds, const q4a_fitq_imma_mv & a,
                              int32_t slab_off = 0) {
#if defined(Q4K_FITQ_IMMA_HW)
    const int32_t slab   = it.bx() - slab_off;
    const int32_t ks_i   = KS1 ? 0 : it.by();
    const int32_t z_i    = it.bz();
    const int32_t tid    = it.tid();
    const int32_t wid    = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t g      = lane >> 2;
    const int32_t t_lane = lane & 3;

    int32_t                N      = 0;
    int32_t                K      = 0;
    const uint8_t *        base   = nullptr;
    q4_fitq_slice_desc     d{};
    int32_t                tn     = 0;
    int32_t                x_row  = -1;
    bool                   use_mm = true;
    const q4k_imma_gtile * gtp    = nullptr;

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        if (slab * 128 >= N || (!KS1 && ks_i >= a.ks)) {
            return;
        }
        const int32_t x_row0 = z_i * 8;
        if (x_row0 >= a.t_count) {
            return;
        }
        tn     = (a.t_count - x_row0) < 8 ? (a.t_count - x_row0) : 8;
        base   = a.mm.w.data;
        d      = a.mm.w.fitq[0];
        x_row  = (g < tn) ? (x_row0 + g) : -1;
        use_mm = true;
    } else if (a.mode == 1) {
        N = a.w.n_out;
        K = a.w.n_in;
        if (slab * 128 >= N || (!KS1 && ks_i >= a.ks) || z_i >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = z_i / a.k_il;
        const int32_t j  = z_i - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + j];
        base             = (a.w.experts != nullptr) ? a.w.experts[e] : nullptr;
        d                = a.w.fitq[e];
        tn               = 1;
        x_row            = (g == 0) ? ((a.shared_x != 0) ? lt : z_i) : -1;
        use_mm           = false;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        if (slab * 128 >= N || (!KS1 && ks_i >= a.ks) || a.gn_tiles == nullptr || z_i >= a.gn_tiles[0]) {
            return;
        }
        gtp             = a.gtiles + z_i;
        const int32_t e = gtp->expert;
        base            = (a.w.experts != nullptr) ? a.w.experts[e] : nullptr;
        d               = a.w.fitq[e];
        tn              = gtp->count;
        x_row           = (g < tn) ? ((a.shared_x != 0) ? gtp->x_row[g] : gtp->y_row[g]) : -1;
        use_mm          = false;
    }
    if (base == nullptr || tn <= 0) {
        return;
    }

    const int32_t log_m0  = slab * 128;
    const int32_t m_valid = (N - log_m0) < 128 ? (N - log_m0) : 128;
    const int32_t raw_r0  = q4k_imma_strip_raw_r0(d, N, log_m0, 0);
    if (raw_r0 < 0) {
        return;
    }
    const int32_t raw_sb = raw_r0 >> 7;
    const int32_t kt_tot = K >> 6;
    int32_t       kt0, kt1;
    if constexpr (KS1) {
        kt0 = 0;
        kt1 = kt_tot;
    } else {
        const int32_t base_k = kt_tot / a.ks;
        const int32_t rem_k  = kt_tot % a.ks;
        kt0                  = ks_i * base_k + (ks_i < rem_k ? ks_i : rem_k);
        kt1                  = kt0 + base_k + (ks_i < rem_k ? 1 : 0);
        if (kt0 >= kt1) {
            return;
        }
    }

    const int32_t    max_tn = a.mode == 1 ? 1 : q4k_fitq_imma_tile_capacity(a.t_count);
    const int32_t    PL     = max_tn * 128;
    int32_t * const  red    = reinterpret_cast<int32_t *>(lds);
    uint32_t * const flag   = reinterpret_cast<uint32_t *>(red + NW * PL);
    const int64_t    k4     = (int64_t) (K >> 2);
    const int32_t *  xp     = (x_row >= 0) ? (a.xq + (int64_t) x_row * k4 + (int64_t) (t_lane * 4)) : nullptr;

    if constexpr (CODE >= -1) {
        q4k_rmv_warp_loop<CODE, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
    } else if constexpr (CODE == -4) {
        // 2-code mixed specialization {3, 4}: cuts live register footprint from ~126 -> ~96 (extra CTA/SM).
        if (d.code == 3) {
            q4k_rmv_warp_loop<3, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        } else {
            q4k_rmv_warp_loop<4, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        }
    } else if constexpr (CODE == -5) {
        // 2-code mixed specialization {4, 5}: cuts live register footprint from ~126 -> ~96 (extra CTA/SM).
        if (d.code == 4) {
            q4k_rmv_warp_loop<4, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        } else {
            q4k_rmv_warp_loop<5, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        }
    } else if constexpr (CODE == -6) {
        // 3-code dense-pair specialization {4, 5, 6} (e.g. fused in_proj_qkv + in_proj_z with differing bit-widths).
        if (d.code == 6) {
            q4k_rmv_warp_loop<6, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        } else if (d.code == 5) {
            q4k_rmv_warp_loop<5, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        } else {
            q4k_rmv_warp_loop<4, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL);
        }
    } else if constexpr (CODE == -2) {
        switch (d.code) {
            case 2: q4k_rmv_warp_loop<2, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 3: q4k_rmv_warp_loop<3, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 4: q4k_rmv_warp_loop<4, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 5: q4k_rmv_warp_loop<5, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            default: q4k_rmv_warp_loop<6, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
        }
    } else {
        switch (d.code) {
            case -1: q4k_rmv_warp_loop<-1, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 0:  q4k_rmv_warp_loop<0, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 1:  q4k_rmv_warp_loop<1, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 2:  q4k_rmv_warp_loop<2, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 3:  q4k_rmv_warp_loop<3, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 4:  q4k_rmv_warp_loop<4, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            case 5:  q4k_rmv_warp_loop<5, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
            default: q4k_rmv_warp_loop<6, NW>(it, base, d.off_streams, raw_sb, K, kt0 + wid, kt1, lane, tn, xp, red + wid * PL); break;
        }
    }
    q4_sync(it);

    const int32_t r_base = lane << 2;
    const int32_t raw_ep = raw_r0 + r_base;

    auto resolve_tok = [&](int32_t tok, int32_t & xr, int32_t & oc) {
        if (a.mode == 0) {
            xr = z_i * 8 + tok;
            oc = a.t_off + xr;
        } else if (a.mode == 1) {
            xr = (a.shared_x != 0) ? (z_i / a.k_il) : z_i;
            oc = z_i;
        } else {
            xr = (a.shared_x != 0) ? gtp->x_row[tok] : gtp->y_row[tok];
            oc = gtp->y_row[tok];
        }
    };
    auto load_ep_meta = [&](float (&sr)[4], uint32_t & sign_mask) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            sr[k] = (r_base + k < m_valid) ? q4_f16_to_f32(s_row_ptr[raw_ep + k]) : 0.0f;
        }
        sign_mask = 0u;
        if (d.rot_out > 1 && d.off_out_signs != UINT64_MAX) {
            const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + d.off_out_signs);
            sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
        }
    };

    if constexpr (KS1) {
        if (wid < tn) {
            float    sr[4];
            uint32_t sign_mask;
            load_ep_meta(sr, sign_mask);
            for (int32_t tok = wid; tok < tn; tok += NW) {
                const int32_t r_swz = r_base ^ q4k_rmv_rsw(tok);
                int4          vsum  = make_int4(0, 0, 0, 0);
                Q4_UNROLL for (int k = 0; k < NW; ++k) {
                    const int4 p = *reinterpret_cast<const int4 *>(red + k * PL + tok * 128 + r_swz);
                    vsum.x += p.x;
                    vsum.y += p.y;
                    vsum.z += p.z;
                    vsum.w += p.w;
                }
                int32_t xr = 0, oc = 0;
                resolve_tok(tok, xr, oc);
                q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, vsum, a.x_scale[xr],
                                            a.x_sum[xr], a.mm, oc, use_mm, a.y_moe, a.ldy_moe);
            }
        }
        return;
    }

    const int32_t   n_slabs   = (N + 127) >> 7;
    const int32_t   slab_slot = z_i * n_slabs + slab;
    // Contention-free non-atomic int4 partial store: each split-K CTA writes its own slot (slab_slot * ks + ks_i),
    // eliminating 512 contending global atomicAdds per CTA and zero-store epilogue traffic.
    int32_t * const g_part    = a.acc_i32 + (int64_t) (slab_slot * a.ks + ks_i) * (int64_t) PL;

    for (int32_t tok = wid; tok < tn; tok += NW) {
        const int32_t r_swz = r_base ^ q4k_rmv_rsw(tok);
        int4          vsum  = make_int4(0, 0, 0, 0);
        Q4_UNROLL for (int k = 0; k < NW; ++k) {
            const int4 p = *reinterpret_cast<const int4 *>(red + k * PL + tok * 128 + r_swz);
            vsum.x += p.x;
            vsum.y += p.y;
            vsum.z += p.z;
            vsum.w += p.w;
        }
        *reinterpret_cast<int4 *>(g_part + tok * 128 + r_base) = vsum;
    }
    __threadfence();
    q4_sync(it);
    if (tid == 0) {
        const uint32_t done = atomicAdd(a.done_cnt + slab_slot, 1u) + 1u;
        const uint32_t last = (done == (uint32_t) a.ks) ? 1u : 0u;
        if (last != 0u) {
            a.done_cnt[slab_slot] = 0u;
        }
        flag[0] = last;
    }
    q4_sync(it);
    if (flag[0] == 0u || wid >= tn) {
        return;
    }

    float    sr[4];
    uint32_t sign_mask;
    load_ep_meta(sr, sign_mask);
    const int32_t * const g_base = a.acc_i32 + (int64_t) (slab_slot * a.ks) * (int64_t) PL;
    for (int32_t tok = wid; tok < tn; tok += NW) {
        int4 dv = make_int4(0, 0, 0, 0);
        for (int32_t ki = 0; ki < a.ks; ++ki) {
            const int4 p = q4k_rmv_ld_cg_i4(g_base + (int64_t) ki * (int64_t) PL + tok * 128 + r_base);
            dv.x += p.x;
            dv.y += p.y;
            dv.z += p.z;
            dv.w += p.w;
        }
        int32_t xr = 0, oc = 0;
        resolve_tok(tok, xr, oc);
        q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, dv, a.x_scale[xr], a.x_sum[xr], a.mm,
                                    oc, use_mm, a.y_moe, a.ldy_moe);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) slab_off;
#endif
}
