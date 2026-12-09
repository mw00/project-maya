// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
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

#include <cstddef>
#include <cstdint>

// Compile the active IMMA device body on CUDA sm_80+ (real PTX) and CPU emulation w32 (emulated MMA).
#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)) || (defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32))
#    define Q4K_FITQ_IMMA_HOST_ENABLED 1
#else
#    define Q4K_FITQ_IMMA_HOST_ENABLED 0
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
    int32_t         grouped = 0;        // 0 = dense 2-D, 1 = grouped MoE prefill tiles (nc <= 64)
    int32_t         k0_div  = 0;        // grouped == 1 shared-input divisor (k0): xrow = cols[out_col0 + tok] / k0_div
};

constexpr int q4k_fitq_imma_group_nt  = 64;
constexpr int q4k_fitq_imma_mv_nt     = 128;  // 4 warps per 128-row slab
constexpr int q4k_fitq_imma_gemm64_nt = 128;  // 4 warps (2x2) covering 128 x 64
constexpr int q4k_fitq_imma_gemm128_nt = 256; // 8 warps (2x4) covering 128 x 128
constexpr int q4k_fitq_imma_gemm_str  = 20;   // 20 uint32 words = 80 bytes/row (16B aligned, 0-way bank conflicts)

Q4_HD size_t q4k_fitq_imma_mv_lds(int32_t tn_tiles) {
    // s_acc[4 warps][tn_tiles * 8 tokens][128 rows] int32 + 16 B last-arriver flag
    // TN=1: 16,400 B; TN=2: 32,784 B (both <= 48 KiB default SMEM).
    return q4k_fitq_align16(4u * (size_t) (tn_tiles * 8) * 128u * sizeof(int32_t)) + 16u;
}

Q4_HD size_t q4k_fitq_imma_gemm_lds(int32_t bn) {
    // Double-buffered K-loop: 2 * (128 + bn) * 80 B:
    //   bn=64:  30,720 B; epilogue c_lds[64][128] int32 = 32,768 B -> 32,768 B (32 KiB)
    //   bn=128: 40,960 B; epilogue reuses 2 passes of c_lds[64][128] (32 KiB) -> 40,960 B (40 KiB)
    // Both fit within 48 KiB default SMEM (and CPU-emu 48 KiB limit).
    const size_t kloop = 2u * (size_t) (128 + bn) * (size_t) q4k_fitq_imma_gemm_str * sizeof(uint32_t);
    const size_t epi   = 64u * 128u * sizeof(int32_t);
    return kloop > epi ? kloop : epi;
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
constexpr int32_t q4k_fitq_imma_default_cu    = 32;

// ----------------------------------------------------------------------------------------------------------------
// Capability-driven planners (all parameters derived from q4_gpu_caps and tensor shape; zero hardware constants)

inline int32_t q4k_fitq_imma_plan_ks(int32_t N, int32_t n_slots, int32_t K, int32_t tn_tiles, const q4_gpu_caps * caps,
                                     int32_t max_slabs) {
    const int32_t n_slabs = (N + 127) >> 7;
    const int32_t n_kc    = (K + 63) >> 6;
    const int64_t active  = (int64_t) n_slabs * (int64_t) n_slots;
    if (n_slabs <= 0 || n_slots <= 0 || active > (int64_t) max_slabs) {
        return 1;
    }
    const int32_t reg_wgs = (caps != nullptr && caps->smem_per_sm > 0u) ? q4k_fitq_imma_max_wg_per_sm : 2;
    return q4k_fitq_plan_ks_core(active, n_kc, q4k_fitq_imma_min_kc_split, q4k_fitq_imma_max_splits, reg_wgs,
                                 q4k_fitq_imma_mv_lds(tn_tiles), caps);
}

// Choose BN = 128 (256 threads) vs BN = 64 (128 threads) from shape, unit count, and SMEM capacities.
inline int32_t q4k_fitq_imma_plan_bn(int32_t N, int32_t tn, const q4_gpu_caps * caps) {
    if (tn <= 64) {
        return 64;
    }
    const size_t lds128     = q4k_fitq_imma_gemm_lds(128);
    const size_t avail_smem =
        (caps != nullptr) ? (caps->smem_optin > caps->smem_per_block ? caps->smem_optin : caps->smem_per_block) : 49152u;
    if (avail_smem > 0u && avail_smem < lds128) {
        return 64;
    }
    if (caps != nullptr && caps->smem_per_sm > 0u && caps->smem_per_sm < lds128) {
        return 64;
    }
    const int     eff_cu    = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : q4k_fitq_imma_default_cu;
    const int64_t tiles_128 = (int64_t) ((N + 127) >> 7) * (int64_t) ((tn + 127) >> 7);
    return tiles_128 >= (int64_t) eff_cu ? 128 : 64;
}

// L2-scaled M-slab swizzle height (clamped to [2, 16]), sized from caps->l2_bytes (1 = no swizzle when unknown).
inline int32_t q4k_fitq_imma_plan_swizzle(int32_t K, const q4_gpu_caps * caps) {
    if (caps == nullptr || caps->l2_bytes == 0u) {
        return 1;
    }
    const size_t strip = (size_t) (K > 0 ? K : 2048) * 64u;
    int32_t      gm    = (int32_t) ((caps->l2_bytes / 2u) / (strip > 0u ? strip : 1u));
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
                                        float * y_moe, int32_t ldy_moe) {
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
        if (r_base + 0 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 0, out_col, v0);
        if (r_base + 1 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 1, out_col, v1);
        if (r_base + 2 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 2, out_col, v2);
        if (r_base + 3 < m_valid) q4k_fitq_store_epi(mm, log_m0 + r_base + 3, out_col, v3);
    } else {
        float * dst = y_moe + (int64_t) out_col * (int64_t) ldy_moe + (int64_t) (log_m0 + r_base);
        if (r_base + 0 < m_valid) dst[0] = v0;
        if (r_base + 1 < m_valid) dst[1] = v1;
        if (r_base + 2 < m_valid) dst[2] = v2;
        if (r_base + 3 < m_valid) dst[3] = v3;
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

template <int NT>
Q4_DEV void q4k_fitq_imma_group_slots(const q4_item & it, const q4a_fitq_imma_group & a) {
    static_assert(NT == 64, "q4k_fitq_imma_group_slots: requires NT == 64");
#if Q4K_FITQ_IMMA_ACTIVE
    if (it.tid() != 0) {
        return;
    }
    const int32_t slots = a.t_count * a.k_il;
    int32_t       nt    = 0;
    for (int32_t s = 0; s < slots; ++s) {
        const int32_t lt   = s / a.k_il;
        const int32_t j    = s - lt * a.k_il;
        const int32_t e    = a.sel[(int64_t) (a.t_off + lt) * (int64_t) a.lsel + (int64_t) j];
        const int32_t xrow = (a.shared_x != 0) ? lt : s;
        int32_t       hit  = -1;
        for (int32_t ti = 0; ti < nt; ++ti) {
            if (a.tiles[ti].expert == e && a.tiles[ti].count < 8) {
                hit = ti;
                break;
            }
        }
        if (hit >= 0) {
            const int32_t c         = a.tiles[hit].count;
            a.tiles[hit].x_row[c]   = xrow;
            a.tiles[hit].y_row[c]   = s;
            a.tiles[hit].count      = c + 1;
        } else {
            a.tiles[nt].expert      = e;
            a.tiles[nt].count       = 1;
            a.tiles[nt].x_row[0]    = xrow;
            a.tiles[nt].y_row[0]    = s;
            ++nt;
        }
    }
    a.n_tiles[0] = nt;
#else
    (void) it;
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
                                  int32_t out_col0) {
    // BN rows x 4 16B chunks = 4*BN copies. NT = 2*BN -> exactly 2 cp.async16 per thread!
    constexpr int32_t STR = q4k_fitq_imma_gemm_str;
    const int64_t     k4  = (int64_t) (K >> 2);
    if constexpr (!SHARED_X) {
        (void) k0_div;
        (void) cols;
        (void) out_col0;
    }
    Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
        const int32_t idx   = p * NT + tid;
        const int32_t tok   = idx >> 2;
        const int32_t c16   = (idx & 3) << 4;
        const bool    valid = (tok < col_n) && (k0 + c16 < K);
        int32_t       xrow  = 0;
        if constexpr (SHARED_X) {
            xrow = valid ? (cols[out_col0 + tok] / k0_div) : 0;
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
Q4_DEV void q4k_fitq_imma_stage_a_packed_tpt(int32_t tid, int32_t k0, int32_t n_kt, int32_t code, uint64_t tb,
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
Q4_DEV void q4k_fitq_imma_stage_a_packed_coop(const q4_item & it, int32_t wid, int32_t lane, int32_t k0, int32_t n_kt,
                                              int32_t code, uint64_t tb, const uint8_t * base, uint64_t off_streams,
                                              const int32_t raw_r0_s[8 / (NT / 32)], uint32_t * a_buf) {
    // Coalesced warp-cooperative tile decode: each half-warp (16 lanes, rr = lane & 15) decodes one entire 16x16
    // file tile (64B coalesced coarse load + 1-cycle warp-shuffle c0 + coalesced fine load), so a 32-lane warp
    // decodes 2 consecutive K-tiles (kt0, kt0+1) of the same strip in 128B contiguous global loads.
    // NT=128 (4 warps): 2 strips/warp x 2 K-pairs = 4 passes; NT=256 (8 warps): 1 strip/warp x 2 K-pairs = 2 passes.
    constexpr int32_t STR      = q4k_fitq_imma_gemm_str;
    constexpr int32_t SPW      = 8 / (NT / 32);
    const int32_t     kh       = lane >> 4;
    const int32_t     rr       = lane & 15;
    const int32_t     src_lane = (kh << 4) | ((rr - 1) & 15);
    const int32_t     kt_base  = k0 >> 4;

    Q4_UNROLL for (int32_t si = 0; si < SPW; ++si) {
        const int32_t st     = wid * SPW + si;
        const int32_t raw_r0 = raw_r0_s[si];
        Q4_UNROLL for (int32_t kp = 0; kp < 2; ++kp) {
            const int32_t kt_sub = (kp << 1) + kh;
            const int32_t kt     = kt_base + kt_sub;
            const bool    ok     = (raw_r0 >= 0) && (kt < n_kt);
            const uint32_t * const tw =
                ok ? reinterpret_cast<const uint32_t *>(
                         base + off_streams + ((uint64_t) (raw_r0 >> 4) * (uint64_t) n_kt + (uint64_t) kt) * tb)
                   : nullptr;
            uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            if (code >= 4) {
                // Q3 codes (t4=4, t5=5, t6=6): unconditional warp shuffle for c0 so all 32 lanes stay converged.
                const uint32_t c1 = ok ? tw[rr] : 0u;
                const uint32_t c0 = q4_shfl(it, c1, src_lane);
                if (ok) {
                    uint32_t cv0, cv1, cv2, cv3;
                    q4k_imma_q3_coarse_row(c0, c1, cv0, cv1, cv2, cv3);
                    if (code == 4) {
                        const uint32_t f = tw[16 + rr];
                        q0               = cv0 + 4u * (f & 0x03030303u);
                        q1               = cv1 + 4u * ((f >> 2) & 0x03030303u);
                        q2               = cv2 + 4u * ((f >> 4) & 0x03030303u);
                        q3               = cv3 + 4u * ((f >> 6) & 0x03030303u);
                    } else if (code == 5) {
                        const uint32_t * wf = tw + 16 + 3 * (rr >> 1);
                        uint32_t         f0, f1, f2, f3;
                        if ((rr & 1) == 0) {
                            const uint32_t u0 = wf[0];
                            const uint32_t u1 = wf[1];
                            f0                = u0 & 0x07070707u;
                            f1                = (u0 >> 3) & 0x07070707u;
                            f2                = u1 & 0x07070707u;
                            f3                = (u1 >> 3) & 0x07070707u;
                        } else {
                            const uint32_t u0 = wf[0];
                            const uint32_t u1 = wf[1];
                            const uint32_t u2 = wf[2];
                            f0                = u2 & 0x07070707u;
                            f1                = (u2 >> 3) & 0x07070707u;
                            f2                = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                            f3                = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                        }
                        q0 = 4u * cv0 + 7u * f0;
                        q1 = 4u * cv1 + 7u * f1;
                        q2 = 4u * cv2 + 7u * f2;
                        q3 = 4u * cv3 + 7u * f3;
                    } else {
                        const uint32_t u0 = tw[16 + (rr << 1)];
                        const uint32_t u1 = tw[16 + (rr << 1) + 1];
                        q0                = 4u * cv0 + 3u * (u0 & 0x0F0F0F0Fu);
                        q1                = 4u * cv1 + 3u * ((u0 >> 4) & 0x0F0F0F0Fu);
                        q2                = 4u * cv2 + 3u * (u1 & 0x0F0F0F0Fu);
                        q3                = 4u * cv3 + 3u * ((u1 >> 4) & 0x0F0F0F0Fu);
                    }
                }
            } else if (ok) {
                switch (code) {
                    case 3: q4k_fitq_decode_row4<3>(tw, rr, q0, q1, q2, q3); break;
                    case 2: q4k_fitq_decode_row4<2>(tw, rr, q0, q1, q2, q3); break;
                    case 1: q4k_fitq_decode_row4<1>(tw, rr, q0, q1, q2, q3); break;
                    default: q4k_fitq_decode_row4<0>(tw, rr, q0, q1, q2, q3); break;
                }
            }
            *reinterpret_cast<uint4 *>(a_buf + (st * 16 + rr) * STR + kt_sub * 4) = make_uint4(q0, q1, q2, q3);
        }
    }
}

template <int NT>
Q4_DEV void q4k_fitq_imma_gemm_mma_half(const q4_item & it, int32_t wm, int32_t wn, int32_t g, int32_t t_lane,
                                        int32_t col_n, int32_t kw, const uint32_t * a_cur, const uint32_t * b_cur,
                                        int32_t acc[4][4][4]) {
    constexpr int32_t STR = q4k_fitq_imma_gemm_str;
    uint32_t          b0[4], b1[4];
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
}

#endif  // Q4K_FITQ_IMMA_ACTIVE

template <int NT, int BN, bool STAGE_COOP = false, bool SWZ_C = true, bool SHARED_X = false>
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
        if (e < 0 || nc <= 0) {
            return;
        }
        base     = (a.mm.w.experts != nullptr) ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        col_base = lti * 64;
        col_n    = nc;
        out_col0 = c0;
    }

    const int32_t log_m0 = mb * 128;
    if (base == nullptr || log_m0 >= N || col_n <= 0) {
        return;
    }
    const int32_t m_valid = (N - log_m0) < 128 ? (N - log_m0) : 128;
    constexpr int32_t SPW = 8 / NW;
    int32_t raw_r0_s[SPW];
    int32_t my_raw_r0 = -1;
    if constexpr (STAGE_COOP) {
        Q4_UNROLL for (int32_t si = 0; si < SPW; ++si) {
            raw_r0_s[si] = q4k_imma_strip_raw_r0(d, N, log_m0, wid * SPW + si);
        }
        (void) my_raw_r0;
    } else {
        const int32_t my_st = (tid / (NT / 32)) >> 2;
        my_raw_r0           = q4k_imma_strip_raw_r0(d, N, log_m0, my_st);
        Q4_UNROLL for (int32_t si = 0; si < SPW; ++si) {
            raw_r0_s[si] = 0;
        }
        (void) raw_r0_s;
    }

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

    // Stage K-chunk 0
    q4k_fitq_imma_stage_b<NT, BN, SHARED_X>(tid, 0, K, col_base, col_n, a.xq, b_lds, k0_div, a.mm.cols, out_col0);
    if (code < 0) {
        q4k_fitq_imma_stage_a_plain8<NT>(tid, 0, K, N, log_m0, d, base, a_lds);
        q4k_imma_cp_commit();
    } else {
        q4k_imma_cp_commit();
        if constexpr (STAGE_COOP) {
            q4k_fitq_imma_stage_a_packed_coop<NT>(it, wid, lane, 0, n_kt, code, tb, base, d.off_streams, raw_r0_s,
                                                  a_lds);
        } else {
            q4k_fitq_imma_stage_a_packed_tpt<NT>(tid, 0, n_kt, code, tb, base, d.off_streams, my_raw_r0, a_lds);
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
                                                    k0_div, a.mm.cols, out_col0);
            if (code < 0) {
                q4k_fitq_imma_stage_a_plain8<NT>(tid, k_nxt, K, N, log_m0, d, base, a_lds + nxt * (128 * STR));
            }
            q4k_imma_cp_commit();
        }

        if (warp_on) {
            q4k_fitq_imma_gemm_mma_half<NT>(it, wm, wn, g, t_lane, col_n, 0, a_cur, b_cur, acc);
        }

        if (has_n && code >= 0) {
            if constexpr (STAGE_COOP) {
                q4k_fitq_imma_stage_a_packed_coop<NT>(it, wid, lane, (ks64 + 1) * 64, n_kt, code, tb, base,
                                                      d.off_streams, raw_r0_s, a_lds + nxt * (128 * STR));
            } else {
                q4k_fitq_imma_stage_a_packed_tpt<NT>(tid, (ks64 + 1) * 64, n_kt, code, tb, base, d.off_streams,
                                                     my_raw_r0, a_lds + nxt * (128 * STR));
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

    // Epilogue: reuse SMEM as int32 c_lds[64][128] (32 KiB; XOR-swizzled when SWZ_C for 0-way bank conflicts).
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
                    const int32_t c0 = wn_loc + ni * 8 + (t_lane << 1);
                    const int32_t c1 = c0 + 1;
                    if constexpr (SWZ_C) {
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
                    } else {
                        if (c0 < pass_cols) {
                            c_lds[c0 * 128 + r0] = acc[mi][ni][0];
                            c_lds[c0 * 128 + r1] = acc[mi][ni][2];
                        }
                        if (c1 < pass_cols) {
                            c_lds[c1 * 128 + r0] = acc[mi][ni][1];
                            c_lds[c1 * 128 + r1] = acc[mi][ni][3];
                        }
                    }
                }
            }
        }
        q4_sync(it);

        for (int32_t lt = wid; lt < pass_cols; lt += NW) {
            const int32_t tok = tok_off + lt;
            int32_t       r_ld = r_base;
            if constexpr (SWZ_C) {
                r_ld = r_base ^ ((lt & 7) << 2);
            }
            const int4 dv = *reinterpret_cast<const int4 *>(c_lds + lt * 128 + r_ld);
            int32_t    xr = col_base + tok;
            if constexpr (SHARED_X) {
                xr = a.mm.cols[out_col0 + tok] / k0_div;
            }
            q4k_fitq_imma_epilogue_warp(it, lane, log_m0, m_valid, sr, sign_mask, d, dv, a.x_scale[xr], a.x_sum[xr],
                                        a.mm, out_col0 + tok, true, nullptr, 0);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
