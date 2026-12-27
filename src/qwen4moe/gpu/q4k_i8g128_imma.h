// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_i8g128_imma.h - NVIDIA cc >= 8.0 (Ampere / Ada / Hopper / Blackwell) INT8 Tensor Core IMMA prompt path
// for 8-bit group-128 dense layers (T_I8G128, MAYA_Q4_GPU_DENSE8):
//   - Hardware PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 and cp.async.cg.shared.global behind a small
//     abstraction whose emulated form executes the exact same tile indexing, double-buffered staging, per-group-128
//     integer accumulation, ascending FMA fold, and epilogue under CPU emulation (-DQ4_GPU_EMU -DQ4_EMU_WARP=32).
//   - Integer-exact per group of 128: exact int32 dot I_g over each 128-byte group followed by
//     q4_fma((float) I_g, sw_g * sx_g, acc) in strictly ascending group order g = 0 .. ng-1, matching
//     q4k_dec_i8g128 and q4k_hc_up_mix_i8g128 bit-for-bit across all T, tile shapes, and unit counts.
//   - Three dense prompt GEMM tiles (<128,64,256>, <64,128,256>, <32,64,128>) + fused 4-stream HC up-mix (<256>).
//   - Sized exclusively from q4_gpu_caps and tensor shape (no architecture names, no fixed-card constants, <= 32 KiB
//     SMEM so zero opt-in SMEM is required and occupancy stays high).
//   - 64-bit pointer arithmetic everywhere; compiles cleanly as a no-op stub off sm_80+ / w32.

#pragma once

#include "../q4_gguf.h"
#include "../q4_gpu_caps.h"
#include "q4_gpu.h"
#include "q4a_hc.h"
#include "q4a_mm.h"
#include "q4k_gemv.h"

#include <cstddef>
#include <cstdint>

#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)) || (defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32))
#    define Q4K_I8G128_IMMA_HOST_ENABLED 1
#else
#    define Q4K_I8G128_IMMA_HOST_ENABLED 0
#endif

#if (defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
#    define Q4K_I8G128_IMMA_HW 1
#    define Q4K_I8G128_IMMA_ACTIVE 1
#elif defined(Q4_GPU_EMU) && (Q4_EMU_WARP == 32)
#    define Q4K_I8G128_IMMA_EMU 1
#    define Q4K_I8G128_IMMA_ACTIVE 1
#else
#    define Q4K_I8G128_IMMA_ACTIVE 0
#endif

// Geometry & planner constants derived from m16n8k32.s8.s8 and T_I8G128 (128-element groups):
//   - bk = 64: half of one 128-element T_I8G128 group (= 2 m16n8k32 k-steps; 2 BK steps = 1 exact int32 group).
//   - str = 20 uint32 (80 B/row): 64 B data + 16 B pad (16 B cp.async aligned, 0-way bank conflicts on 32-bank SMEM).
//   - default_cu = 32: fallback unit count when caps->n_cu is unset (matches q4_fitq_eff_cu).
constexpr int32_t q4k_i8_imma_bk         = 64;
constexpr int32_t q4k_i8_imma_str        = 16;
constexpr int32_t q4k_i8_imma_default_cu = 32;

struct q4a_i8g128_imma_gemm {
    q4a_mm          mm{};
    const uint8_t * xq    = nullptr;  // quantised T_I8G128 activations [T][xq_rb]
    uint64_t        xq_rb = 0;        // q4_i8g128_row_bytes(mm.w.n_in)
    int32_t         gm    = 1;        // L2-scaled M-swizzle height (1 = no swizzle)
};

struct q4a_i8g128_imma_hc_mix4 {
    q4a_hc_mix      mix{};
    const uint8_t * xq       = nullptr;  // quantised T_I8G128 bottleneck lo [T][xq_rb]
    uint64_t        xq_rb    = 0;        // q4_i8g128_row_bytes(mix.w_up.n_in)
    const float *   res      = nullptr;  // optional deferred B_XN recompute: res[T][4][E]
    const float *   nw       = nullptr;  // optional RMSNorm weight [w_groups][E]
    const float *   rstd     = nullptr;  // optional per-(t,s) rstd [T][4]
    int32_t         ldr      = 0;        // stride between tokens in res
    int32_t         w_groups = 1;        // 1 or 4
    int32_t         gm       = 1;        // L2-scaled E-swizzle group width (1 = no swizzle)
    int32_t         res_fmt  = 0;        // 0 = FP32 res, 1 = BF16 res in-place, 2 = FP16 res in-place
};

struct q4k_i8_imma_tile {
    int32_t bm = 32;
    int32_t bn = 64;
    int32_t nt = 128;
};

Q4_HD size_t q4k_i8g128_imma_gemm_lds(int32_t bm, int32_t bn) {
    // Double-buffered A[2][bm * STR] + B[2][bn * STR] uint32 + staged per-group scales sw[bm] + sx[bn] float:
    //   <128, 64>: 31,488 B; <64, 128>: 31,488 B; <32, 64>: 15,744 B (all <= 32 KiB, zero opt-in SMEM).
    return 2u * (size_t) (bm + bn) * (size_t) q4k_i8_imma_str * sizeof(uint32_t) +
           (size_t) (bm + bn) * sizeof(float);
}

Q4_HD size_t q4k_i8g128_imma_hc_mix4_lds() {
    // K-loop: a_lds[2][128*STR] (16384 B) + b_lds[2][64*STR] (8192 B) + sw[128] + sx[64] (768 B) = 25,344 B;
    // Epilogue: s_mix[4][64][32] float = 32,768 B (single pass, 2 CTAs/SM on 99 KiB, 3-4 CTAs/SM on 163/227 KiB).
    const size_t kloop = 2u * (128u + 64u) * (size_t) q4k_i8_imma_str * sizeof(uint32_t) + (128u + 64u) * sizeof(float);
    const size_t epi   = 4u * 64u * 32u * sizeof(float);
    return kloop > epi ? kloop : epi;
}

// ----------------------------------------------------------------------------------------------------------------
// Capability-driven tile & L2 swizzle planners (zero fixed-card constants)

inline q4k_i8_imma_tile q4k_i8g128_imma_plan_tile(int32_t N, int32_t T, const q4_gpu_caps * caps) {
    const int    eff_cu     = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : q4k_i8_imma_default_cu;
    const size_t avail_blk  = (caps != nullptr && caps->smem_per_block > 0u) ? caps->smem_per_block : 49152u;
    const size_t avail_sm   = (caps != nullptr && caps->smem_per_sm > 0u) ? caps->smem_per_sm : avail_blk;
    const size_t avail_smem = avail_blk < avail_sm ? avail_blk : avail_sm;

    auto fits = [&](int32_t bm, int32_t bn) { return q4k_i8g128_imma_gemm_lds(bm, bn) <= avail_smem; };
    auto ctas = [&](int32_t bm, int32_t bn) {
        return (int64_t) ((N + bm - 1) / bm) * (int64_t) ((T + bn - 1) / bn);
    };

    // Choose tile to minimise redundant reads of the larger operand: when T > N (activation xq is wider than W),
    // prefer BM=128, BN=64 (halving xq DRAM reads); when N >= T, prefer BM=64, BN=128 (halving W DRAM reads).
    const bool full_128x64 = N >= 128 && fits(128, 64) && ctas(128, 64) >= eff_cu;
    const bool full_64x128 = T > 64 && N > 32 && fits(64, 128) &&
                             ctas(64, 128) >= (full_128x64 ? eff_cu : ((int64_t) eff_cu * 3 + 3) / 4);
    if (T > N && full_128x64) {
        return q4k_i8_imma_tile{128, 64, 256};
    }
    if (full_64x128) {
        return q4k_i8_imma_tile{64, 128, 256};
    }
    if (full_128x64) {
        return q4k_i8_imma_tile{128, 64, 256};
    }
    return q4k_i8_imma_tile{32, 64, 128};
}

inline int32_t q4k_i8g128_imma_plan_swizzle(int32_t K, int32_t bm, const q4_gpu_caps * caps) {
    const size_t cache = caps != nullptr ? caps->cache_bytes() : 0u;
    if (cache == 0u || K <= 0 || bm <= 0) {
        return 1;
    }
    const size_t strip = (size_t) bm * (size_t) q4_i8g128_row_bytes(K);
    int32_t      gm    = (int32_t) ((cache / 2u) / (strip > 0u ? strip : 1u));
    if (gm < 2) {
        gm = 2;
    } else if (gm > 16) {
        gm = 16;
    }
    return gm;
}

// ----------------------------------------------------------------------------------------------------------------
// Matrix-unit & async-copy abstraction (hardware PTX on sm_80+; exact warp-32 emulation under Q4_GPU_EMU)

#if Q4K_I8G128_IMMA_ACTIVE

#if defined(Q4K_I8G128_IMMA_EMU)
Q4_DEV int32_t q4k_i8_dot4_s8s8(uint32_t a, uint32_t b) {
    int32_t acc = 0;
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        const int32_t sa = (int32_t) (int8_t) ((a >> (i * 8)) & 0xFFu);
        const int32_t sb = (int32_t) (int8_t) ((b >> (i * 8)) & 0xFFu);
        acc += sa * sb;
    }
    return acc;
}
#endif

// Warp-synchronous INT8 Tensor Core instruction:
//   D[16x8 s32] = A[16x32 s8, row-major] * B[32x8 s8, col-major] + C[16x8 s32]
// Fragment layout (PTX ISA mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, lane = 4*g + t, g=0..7, t=0..3):
//   a0: A[g,   4t..4t+3],  a1: A[g+8, 4t..4t+3],  a2: A[g,   16+4t..19+4t],  a3: A[g+8, 16+4t..19+4t]
//   b0: B[4t..4t+3,   g],  b1: B[16+4t..19+4t, g]
//   d0: D[g,   2t],  d1: D[g,   2t+1],  d2: D[g+8, 2t],  d3: D[g+8, 2t+1]
Q4_DEV void q4k_i8_mma_m16n8k32_s8s8(const q4_item & it, int32_t & d0, int32_t & d1, int32_t & d2, int32_t & d3,
                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                     int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(Q4K_I8G128_IMMA_HW)
    (void) it;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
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

    const int32_t col0 = t << 1;
    const int32_t col1 = col0 + 1;
    int32_t       s0 = c0, s1 = c1, s2 = c2, s3 = c3;
    Q4_UNROLL for (int tk = 0; tk < 4; ++tk) {
        const uint32_t * al  = emu_frag[w0 + (g << 2) + tk];
        const uint32_t * bl0 = emu_frag[w0 + (col0 << 2) + tk];
        const uint32_t * bl1 = emu_frag[w0 + (col1 << 2) + tk];
        s0 += q4k_i8_dot4_s8s8(al[0], bl0[4]) + q4k_i8_dot4_s8s8(al[2], bl0[5]);
        s1 += q4k_i8_dot4_s8s8(al[0], bl1[4]) + q4k_i8_dot4_s8s8(al[2], bl1[5]);
        s2 += q4k_i8_dot4_s8s8(al[1], bl0[4]) + q4k_i8_dot4_s8s8(al[3], bl0[5]);
        s3 += q4k_i8_dot4_s8s8(al[1], bl1[4]) + q4k_i8_dot4_s8s8(al[3], bl1[5]);
    }
    (void) q4_shfl(it, 0, 0);
    d0 = s0;
    d1 = s1;
    d2 = s2;
    d3 = s3;
#endif
}

Q4_DEV void q4k_i8_cp_async16(void * smem_dst, const void * gmem_src, bool valid) {
#if defined(Q4K_I8G128_IMMA_HW)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      srcb = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_src), "r"(srcb));
#else
    uint32_t * dst = reinterpret_cast<uint32_t *>(smem_dst);
    if (valid) {
        const uint32_t * src = reinterpret_cast<const uint32_t *>(gmem_src);
        dst[0]               = src[0];
        dst[1]               = src[1];
        dst[2]               = src[2];
        dst[3]               = src[3];
    } else {
        dst[0] = 0u;
        dst[1] = 0u;
        dst[2] = 0u;
        dst[3] = 0u;
    }
#endif
}

Q4_DEV void q4k_i8_cp_commit() {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
Q4_DEV void q4k_i8_cp_wait() {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

Q4_DEV int32_t q4k_i8_swz16(int32_t row, int32_t c) {
    return (row << 4) + ((c ^ ((row >> 1) & 3)) << 2);
}

template <int BM, int NT>
Q4_DEV void q4k_i8_stage_a(int32_t tid, int32_t m0, int32_t N, int32_t k0, uint64_t w_rb, const uint8_t * w_base,
                           uint32_t * a_buf) {
    constexpr int32_t N_P = (4 * BM) / NT;
    static_assert((4 * BM) % NT == 0, "q4k_i8_stage_a: 4*BM must be divisible by NT");
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t   idx   = p * NT + tid;
        const int32_t   row   = idx >> 2;
        const int32_t   c     = idx & 3;
        const bool      valid = (m0 + row) < N;
        const uint8_t * src   = valid ? (w_base + (uint64_t) (m0 + row) * w_rb + (uint64_t) (k0 + (c << 4))) : w_base;
        q4k_i8_cp_async16(a_buf + q4k_i8_swz16(row, c), src, valid);
    }
}

template <int BN, int NT>
Q4_DEV void q4k_i8_stage_b(int32_t tid, int32_t n0, int32_t col_n, int32_t k0, uint64_t xq_rb, const uint8_t * xq,
                           uint32_t * b_buf) {
    constexpr int32_t N_P = (4 * BN) / NT;
    static_assert((4 * BN) % NT == 0, "q4k_i8_stage_b: 4*BN must be divisible by NT");
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t   idx   = p * NT + tid;
        const int32_t   tok   = idx >> 2;
        const int32_t   c     = idx & 3;
        const bool      valid = tok < col_n;
        const uint8_t * src   = valid ? (xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + (c << 4))) : xq;
        q4k_i8_cp_async16(b_buf + q4k_i8_swz16(tok, c), src, valid);
    }
}

template <int WM_T, int WN_T>
Q4_DEV void q4k_i8_mma_half(const q4_item & it, int32_t wm, int32_t wn, int32_t g_row, int32_t t_col, int32_t col_n,
                            int32_t kw, const uint32_t * a_cur, const uint32_t * b_cur, int32_t ig[WM_T][WN_T][4]) {
    uint32_t b0[WN_T], b1[WN_T];
#if defined(Q4K_I8G128_IMMA_HW)
    (void) g_row;
    (void) t_col;
    (void) col_n;
    const int32_t lane = it.tid() & 31;
    const int32_t c_kw = kw >> 2;
    // b_cur is zero-padded for tok >= col_n by q4k_i8_stage_b, so branchless ldmatrix.x4 is exact for all col_n <= BN.
    static_assert((WN_T & 1) == 0, "q4k_i8_mma_half: WN_T must be even");
    Q4_UNROLL for (int p = 0; p < WN_T / 2; ++p) {
        const int32_t  br   = wn + (2 * p + (lane >> 4)) * 8 + (lane & 7);
        const int32_t  bc   = c_kw + ((lane >> 3) & 1);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(b_cur + q4k_i8_swz16(br, bc)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                     : "r"(addr));
    }
    uint32_t a_reg[2][4];
    {
        const int32_t  ar   = wm + (lane & 15);
        const int32_t  ac   = c_kw + (lane >> 4);
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(a_cur + q4k_i8_swz16(ar, ac)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_reg[0][0]), "=r"(a_reg[0][1]), "=r"(a_reg[0][2]), "=r"(a_reg[0][3])
                     : "r"(addr));
    }
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        const int cur = mi & 1;
        const int nxt = cur ^ 1;
        if (mi + 1 < WM_T) {
            const int32_t  ar   = wm + (mi + 1) * 16 + (lane & 15);
            const int32_t  ac   = c_kw + (lane >> 4);
            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(a_cur + q4k_i8_swz16(ar, ac)));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a_reg[nxt][0]), "=r"(a_reg[nxt][1]), "=r"(a_reg[nxt][2]), "=r"(a_reg[nxt][3])
                         : "r"(addr));
        }
        Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
            q4k_i8_mma_m16n8k32_s8s8(it, ig[mi][ni][0], ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3], a_reg[cur][0],
                                     a_reg[cur][1], a_reg[cur][2], a_reg[cur][3], b0[ni], b1[ni], ig[mi][ni][0],
                                     ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3]);
        }
    }
#else
    const int32_t c0 = kw >> 2;
    const int32_t c1 = c0 + 1;
    Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
        if (wn + ni * 8 < col_n) {
            const int32_t br = wn + ni * 8 + g_row;
            b0[ni]           = b_cur[q4k_i8_swz16(br, c0) + t_col];
            b1[ni]           = b_cur[q4k_i8_swz16(br, c1) + t_col];
        } else {
            b0[ni] = 0u;
            b1[ni] = 0u;
        }
    }
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        const int32_t  ar0 = wm + mi * 16 + g_row;
        const int32_t  ar1 = ar0 + 8;
        const uint32_t a0  = a_cur[q4k_i8_swz16(ar0, c0) + t_col];
        const uint32_t a1  = a_cur[q4k_i8_swz16(ar1, c0) + t_col];
        const uint32_t a2  = a_cur[q4k_i8_swz16(ar0, c1) + t_col];
        const uint32_t a3  = a_cur[q4k_i8_swz16(ar1, c1) + t_col];
        Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
            if (wn + ni * 8 < col_n) {
                q4k_i8_mma_m16n8k32_s8s8(it, ig[mi][ni][0], ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3], a0, a1, a2, a3,
                                         b0[ni], b1[ni], ig[mi][ni][0], ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3]);
            }
        }
    }
#endif
}

#endif  // Q4K_I8G128_IMMA_ACTIVE

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: T_I8G128 Prompt GEMM (<128,64,256>, <64,128,256>, <32,64,128>)
// Grid: (ceil(N/BM) * ceil(T/BN), 1, 1) with L2-scaled M-swizzle height a.gm.

template <int BM, int BN, int NT>
Q4_DEV void q4k_i8g128_imma_gemm(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_gemm & a) {
    static_assert((BM == 128 && BN == 64 && NT == 256) || (BM == 64 && BN == 128 && NT == 256) ||
                      (BM == 32 && BN == 64 && NT == 128),
                  "q4k_i8g128_imma_gemm: unsupported (BM, BN, NT) tile");
#if Q4K_I8G128_IMMA_ACTIVE
    constexpr int32_t STR      = q4k_i8_imma_str;
    constexpr int32_t WN_WARPS = BN / 32;
    constexpr int32_t WM_WARPS = (NT / 32) / WN_WARPS;
    constexpr int32_t WM       = BM / WM_WARPS;
    constexpr int32_t WM_T     = WM / 16;
    constexpr int32_t WN_T     = 4;

    const int32_t   N      = a.mm.w.n_out;
    const int32_t   K      = a.mm.w.n_in;
    const int32_t   T      = a.mm.T;
    const int32_t   ng     = K >> 7;
    const uint64_t  w_rb   = a.mm.w.row_bytes;
    const uint64_t  xq_rb  = a.xq_rb;
    const uint8_t * w_base = a.mm.w.data;
    if (w_base == nullptr || a.xq == nullptr || N <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t n_m = (N + BM - 1) / BM;
    const int32_t n_n = (T + BN - 1) / BN;
    const int32_t bid = it.bx();
    if (bid >= n_m * n_n) {
        return;
    }
    const int32_t gm        = a.gm > 0 ? a.gm : 1;
    const int32_t grp_tiles = gm * n_n;
    const int32_t grp       = bid / grp_tiles;
    const int32_t first_m   = grp * gm;
    const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
    const int32_t rem       = bid - grp * grp_tiles;
    const int32_t mb        = first_m + (rem % gm_cur);
    const int32_t nb        = rem / gm_cur;

    const int32_t m0    = mb * BM;
    const int32_t n0    = nb * BN;
    const int32_t col_n = (T - n0) < BN ? (T - n0) : BN;

    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;
    const int32_t t_col = lane & 3;
    const int32_t wm    = (wid / WN_WARPS) * WM;
    const int32_t wn    = (wid % WN_WARPS) * 32;
    const bool    w_on  = (m0 + wm < N) && (wn < col_n);

    uint32_t * const a_lds = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds = a_lds + 2 * (BM * STR);
    float * const    sw_sm = reinterpret_cast<float *>(b_lds + 2 * (BN * STR));
    float * const    sx_sm = sw_sm + BM;

    auto ldg_f32 = [](const float * p) -> float {
#if defined(Q4K_I8G128_IMMA_HW)
        return __ldg(p);
#else
        return *p;
#endif
    };

    float acc[WM_T][WN_T][4];
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    // Stage group 0, half 0 (k = 0..63) into buffer 0.
    q4k_i8_stage_a<BM, NT>(tid, m0, N, 0, w_rb, w_base, a_lds);
    q4k_i8_stage_b<BN, NT>(tid, n0, col_n, 0, xq_rb, a.xq, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    // Strictly ascending group loop g = 0 .. ng - 1 (each group = 2 BK=64 steps -> exact int32 dot -> ascending FMA).
    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;

        int32_t ig[WM_T][WN_T][4];
        Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
            Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                ig[mi][ni][0] = 0;
                ig[mi][ni][1] = 0;
                ig[mi][ni][2] = 0;
                ig[mi][ni][3] = 0;
            }
        }

        // Half 0 of group g (buffer 0) while prefetching half 1 (k_g + 64) into buffer 1 and staging scales into SMEM.
        q4k_i8_stage_a<BM, NT>(tid, m0, N, k_g + 64, w_rb, w_base, a_lds + BM * STR);
        q4k_i8_stage_b<BN, NT>(tid, n0, col_n, k_g + 64, xq_rb, a.xq, b_lds + BN * STR);
        q4k_i8_cp_commit();
        if (tid < BM) {
            const int32_t r = m0 + tid;
            sw_sm[tid]      = (r < N) ? ldg_f32(reinterpret_cast<const float *>(w_base + (uint64_t) r * w_rb + K) + g) : 0.0f;
        }
        if (tid < BN) {
            const int32_t c = n0 + tid;
            sx_sm[tid]      = (c < T) ? ldg_f32(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        }

        if (w_on) {
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 0, a_lds, b_lds, ig);
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 8, a_lds, b_lds, ig);
        }

        q4k_i8_cp_wait<0>();
        q4_sync(it);

        // Half 1 of group g (buffer 1) while prefetching group g+1 half 0 into buffer 0.
        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            q4k_i8_stage_a<BM, NT>(tid, m0, N, k_nxt, w_rb, w_base, a_lds);
            q4k_i8_stage_b<BN, NT>(tid, n0, col_n, k_nxt, xq_rb, a.xq, b_lds);
            q4k_i8_cp_commit();
        }

        if (w_on) {
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 0, a_lds + BM * STR, b_lds + BN * STR, ig);
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 8, a_lds + BM * STR, b_lds + BN * STR, ig);

            // Fold exact int32 group dot I_g into FP32 accumulator in strictly ascending group order from SMEM scales.
            float sx0[WN_T], sx1[WN_T];
            Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                const int32_t lc0 = wn + ni * 8 + (t_col << 1);
                sx0[ni]           = sx_sm[lc0];
                sx1[ni]           = sx_sm[lc0 + 1];
            }
            Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const float   sw0 = sw_sm[lr0];
                const float   sw1 = sw_sm[lr0 + 8];
                Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                    acc[mi][ni][0] = q4_fma((float) ig[mi][ni][0], sw0 * sx0[ni], acc[mi][ni][0]);
                    acc[mi][ni][1] = q4_fma((float) ig[mi][ni][1], sw0 * sx1[ni], acc[mi][ni][1]);
                    acc[mi][ni][2] = q4_fma((float) ig[mi][ni][2], sw1 * sx0[ni], acc[mi][ni][2]);
                    acc[mi][ni][3] = q4_fma((float) ig[mi][ni][3], sw1 * sx1[ni], acc[mi][ni][3]);
                }
            }
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    // Coalesced SMEM-transposed epilogue: transpose [BM][BN] fragments -> [PASS_N][BM+1] so warps write contiguous
    // 128-byte rows along r for each token column c (0-ULP bit-identical to q4k_mm_store).
    q4_sync(it);
    constexpr int32_t PASS_N   = (BM == 128) ? 32 : 64;
    constexpr int32_t C_STR    = BM + 1;
    float * const     c_lds    = reinterpret_cast<float *>(lds);
    const int32_t     n_passes = (col_n + PASS_N - 1) / PASS_N;
    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t c_off  = pass * PASS_N;
        const int32_t p_cols = (col_n - c_off) < PASS_N ? (col_n - c_off) : PASS_N;
        if (pass > 0) {
            q4_sync(it);
        }
        if (w_on && wn >= c_off && wn < c_off + PASS_N) {
            const int32_t wn_loc = wn - c_off;
            Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const int32_t lr1 = lr0 + 8;
                Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                    const int32_t lc0 = wn_loc + ni * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        c_lds[lc0 * C_STR + lr0] = acc[mi][ni][0];
                        c_lds[lc0 * C_STR + lr1] = acc[mi][ni][2];
                    }
                    if (lc1 < p_cols) {
                        c_lds[lc1 * C_STR + lr0] = acc[mi][ni][1];
                        c_lds[lc1 * C_STR + lr1] = acc[mi][ni][3];
                    }
                }
            }
        }
        q4_sync(it);
        const bool epi_vec4 = (a.mm.epi == q4_epi_none) && (a.mm.cols == nullptr) && ((N - m0) >= BM) &&
                              ((a.mm.ldy & 3) == 0) && (((uintptr_t) a.mm.y & 15u) == 0u);
        if (epi_vec4) {
            constexpr int32_t BM4 = BM >> 2;
            const int32_t     tot4 = p_cols * BM4;
            for (int32_t idx = tid; idx < tot4; idx += NT) {
                const int32_t lc  = idx / BM4;
                const int32_t lr4 = (idx & (BM4 - 1)) << 2;
                const float * sp  = c_lds + lc * C_STR + lr4;
                float *       dp  = a.mm.y + (int64_t) (n0 + c_off + lc) * a.mm.ldy + (m0 + lr4);
#if defined(Q4K_I8G128_IMMA_HW)
                *reinterpret_cast<float4 *>(dp) = make_float4(sp[0], sp[1], sp[2], sp[3]);
#else
                dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = sp[3];
#endif
            }
        } else {
            const int32_t tot = p_cols * BM;
            for (int32_t idx = tid; idx < tot; idx += NT) {
                const int32_t lc = idx / BM;
                const int32_t lr = idx & (BM - 1);
                const int32_t r  = m0 + lr;
                if (r < N) {
                    q4k_mm_store<q4::T_I8G128>(a.mm, r, n0 + c_off + lc, c_lds[lc * C_STR + lr]);
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: Fused 4-stream T_I8G128 Prompt HC Up-Mix (BM = 4 streams x 32 elements = 128 rows, BN = 64 tokens, NT = 256)
// Grid: (ceil(n_embd / 32), ceil(T / 64), 1). Bit-identical to q4k_hc_up_mix_i8g128.

Q4_DEV void q4k_i8_ld4_cs(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3)
                 : "l"(p));
#else
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
#endif
}

Q4_DEV void q4k_i8_ld2_cs(const float * p, float & v0, float & v1) {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("ld.global.cs.v2.f32 {%0,%1}, [%2];" : "=f"(v0), "=f"(v1) : "l"(p));
#else
    v0 = p[0]; v1 = p[1];
#endif
}

Q4_DEV void q4k_i8_st2_cs(float * p, float v0, float v1) {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v0), "f"(v1) : "memory");
#else
    p[0] = v0; p[1] = v1;
#endif
}

Q4_DEV void q4k_i8_ld4_res16_cs(const uint16_t * p, int32_t fmt, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4K_I8G128_IMMA_HW)
    uint32_t w0, w1;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(w0), "=r"(w1) : "l"(p));
    if (fmt == 1) {
        v0 = q4_bf16_to_f32((uint16_t) (w0 & 0xffffu));
        v1 = q4_bf16_to_f32((uint16_t) (w0 >> 16));
        v2 = q4_bf16_to_f32((uint16_t) (w1 & 0xffffu));
        v3 = q4_bf16_to_f32((uint16_t) (w1 >> 16));
    } else {
        v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
        v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
        v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
        v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
    }
#else
    if (fmt == 1) {
        v0 = q4_bf16_to_f32(p[0]); v1 = q4_bf16_to_f32(p[1]); v2 = q4_bf16_to_f32(p[2]); v3 = q4_bf16_to_f32(p[3]);
    } else {
        v0 = q4_f16_to_f32(p[0]); v1 = q4_f16_to_f32(p[1]); v2 = q4_f16_to_f32(p[2]); v3 = q4_f16_to_f32(p[3]);
    }
#endif
}

Q4_DEV void q4k_i8_st4_cs(float * p, float v0, float v1, float v2, float v3) {
#if defined(Q4K_I8G128_IMMA_HW)
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    p[0] = v0; p[1] = v1; p[2] = v2; p[3] = v3;
#endif
}

#if defined(Q4K_I8G128_IMMA_HW)
Q4_DEV float q4k_i8_fast_sigmoid(float x) {
    float ex, r;
    const float t = x * (-1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(t));
    const float d = 1.0f + ex;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
Q4_DEV float q4k_i8_fast_silu(float x) {
    return x * q4k_i8_fast_sigmoid(x);
}
#else
Q4_DEV float q4k_i8_fast_sigmoid(float x) {
    return q4x_sigmoid(x);
}
Q4_DEV float q4k_i8_fast_silu(float x) {
    return q4x_silu(x);
}
#endif

template <int NT, bool FAST_ACT = false>
Q4_DEV void q4k_i8g128_imma_hc_mix4(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_hc_mix4 & a) {
    static_assert(NT == 256, "q4k_i8g128_imma_hc_mix4: requires NT == 256 (8 warps = 4 streams x 2 token halves)");
#if Q4K_I8G128_IMMA_ACTIVE
    constexpr int32_t STR  = q4k_i8_imma_str;
    constexpr int32_t WM_T = 2;  // 32 elements per stream
    constexpr int32_t WN_T = 4;  // 32 tokens per warp

    const int32_t   E      = a.mix.n_embd;
    const int32_t   K      = a.mix.w_up.n_in;
    const int32_t   T      = a.mix.T;
    const int32_t   ng     = K >> 7;
    const uint64_t  w_rb   = a.mix.w_up.row_bytes;
    const uint64_t  xq_rb  = a.xq_rb;
    const uint8_t * w_base = a.mix.w_up.data;
    if (w_base == nullptr || a.xq == nullptr || E <= 0 || T <= 0 || ng <= 0 || a.mix.hc != 4) {
        return;
    }

    int32_t tile_e = it.bx();
    int32_t tile_n = it.by();
    if (a.gm > 1) {
        const int32_t gx        = (E + 31) / 32;
        const int32_t gy        = (T + 63) / 64;
        const int32_t bid       = tile_n * gx + tile_e;
        const int32_t gm        = a.gm;
        const int32_t blk_per_g = gm * gy;
        const int32_t grp       = bid / blk_per_g;
        const int32_t rem       = bid - grp * blk_per_g;
        const int32_t te0       = grp * gm;
        const int32_t gm_act    = (gx - te0) < gm ? (gx - te0) : gm;
        tile_e                  = te0 + (rem % gm_act);
        tile_n                  = rem / gm_act;
    }
    const int32_t e0 = tile_e * 32;
    const int32_t n0 = tile_n * 64;
    if (e0 >= E || n0 >= T) {
        return;
    }
    const int32_t e_valid = (E - e0) < 32 ? (E - e0) : 32;
    const int32_t col_n   = (T - n0) < 64 ? (T - n0) : 64;

    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;   // 0..7
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;  // 0..7
    const int32_t t_col = lane & 3;   // 0..3
    const int32_t ws    = wid >> 1;   // 0..3 (stream index)
    const int32_t wn    = (wid & 1) * 32;
    const int32_t wm    = ws * 32;
    const bool    w_on  = wn < col_n;

    uint32_t * const a_lds = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds = a_lds + 2 * (128 * STR);
    float * const    sw_sm = reinterpret_cast<float *>(b_lds + 2 * (64 * STR));
    float * const    sx_sm = sw_sm + 128;

    auto ldg_f32 = [](const float * p) -> float {
#if defined(Q4K_I8G128_IMMA_HW)
        return __ldg(p);
#else
        return *p;
#endif
    };

    auto stage_a_mix4 = [&](int32_t k0, uint32_t * a_buf) {
        // 128 rows (4 streams x 32 elements) x 4 16B chunks = 512 copies / 256 threads = 2 per thread.
        Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
            const int32_t   idx   = p * 256 + tid;
            const int32_t   row   = idx >> 2;   // 0..127
            const int32_t   s     = row >> 5;   // 0..3
            const int32_t   le    = row & 31;   // 0..31
            const int32_t   c     = idx & 3;
            const bool      valid = le < e_valid;
            const uint8_t * src   = valid ? (w_base + (uint64_t) (s * E + e0 + le) * w_rb + (uint64_t) (k0 + (c << 4))) : w_base;
            q4k_i8_cp_async16(a_buf + q4k_i8_swz16(row, c), src, valid);
        }
    };

    float gate[WM_T][WN_T][4];
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
            gate[mi][ni][0] = 0.0f;
            gate[mi][ni][1] = 0.0f;
            gate[mi][ni][2] = 0.0f;
            gate[mi][ni][3] = 0.0f;
        }
    }

    stage_a_mix4(0, a_lds);
    q4k_i8_stage_b<64, 256>(tid, n0, col_n, 0, xq_rb, a.xq, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;

        int32_t ig[WM_T][WN_T][4];
        Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
            Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                ig[mi][ni][0] = 0;
                ig[mi][ni][1] = 0;
                ig[mi][ni][2] = 0;
                ig[mi][ni][3] = 0;
            }
        }

        stage_a_mix4(k_g + 64, a_lds + 128 * STR);
        q4k_i8_stage_b<64, 256>(tid, n0, col_n, k_g + 64, xq_rb, a.xq, b_lds + 64 * STR);
        q4k_i8_cp_commit();
        if (tid < 128) {
            const int32_t s  = tid >> 5;
            const int32_t le = tid & 31;
            sw_sm[tid] = (le < e_valid)
                             ? ldg_f32(reinterpret_cast<const float *>(w_base + (uint64_t) (s * E + e0 + le) * w_rb + K) + g)
                             : 0.0f;
        }
        if (tid < 64) {
            const int32_t c = n0 + tid;
            sx_sm[tid]      = (c < T) ? ldg_f32(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        }

        if (w_on) {
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 0, a_lds, b_lds, ig);
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 8, a_lds, b_lds, ig);
        }

        q4k_i8_cp_wait<0>();
        q4_sync(it);

        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            stage_a_mix4(k_nxt, a_lds);
            q4k_i8_stage_b<64, 256>(tid, n0, col_n, k_nxt, xq_rb, a.xq, b_lds);
            q4k_i8_cp_commit();
        }

        if (w_on) {
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 0, a_lds + 128 * STR, b_lds + 64 * STR, ig);
            q4k_i8_mma_half<WM_T, WN_T>(it, wm, wn, g_row, t_col, col_n, 8, a_lds + 128 * STR, b_lds + 64 * STR, ig);

            float sx0[WN_T], sx1[WN_T];
            Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                const int32_t lc0 = wn + ni * 8 + (t_col << 1);
                sx0[ni]           = sx_sm[lc0];
                sx1[ni]           = sx_sm[lc0 + 1];
            }
            Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
                const int32_t lr0 = ws * 32 + mi * 16 + g_row;
                const float   sw0 = sw_sm[lr0];
                const float   sw1 = sw_sm[lr0 + 8];
                Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                    gate[mi][ni][0] = q4_fma((float) ig[mi][ni][0], sw0 * sx0[ni], gate[mi][ni][0]);
                    gate[mi][ni][1] = q4_fma((float) ig[mi][ni][1], sw0 * sx1[ni], gate[mi][ni][1]);
                    gate[mi][ni][2] = q4_fma((float) ig[mi][ni][2], sw1 * sx0[ni], gate[mi][ni][2]);
                    gate[mi][ni][3] = q4_fma((float) ig[mi][ni][3], sw1 * sx1[ni], gate[mi][ni][3]);
                }
            }
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    // Reuse SMEM as s_mix[4 streams][64 tokens][32 elements] (single pass, 32 KiB, 2 CTAs/SM).
    q4_sync(it);
    float * const s_mix   = reinterpret_cast<float *>(lds);
    const float   w_scale = a.mix.w_up.scale;
    if (w_on) {
        Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
            const int32_t le0 = mi * 16 + g_row;
            const int32_t le1 = le0 + 8;
            Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
                const int32_t lt0 = wn + ni * 8 + (t_col << 1);
                const int32_t lt1 = lt0 + 1;
                if (le0 < e_valid) {
                    if (lt0 < col_n) {
                        const float v                     = gate[mi][ni][0] * w_scale;
                        s_mix[(ws * 64 + lt0) * 32 + le0] = FAST_ACT ? q4k_i8_fast_sigmoid(v) : q4x_sigmoid(v);
                    }
                    if (lt1 < col_n) {
                        const float v                     = gate[mi][ni][1] * w_scale;
                        s_mix[(ws * 64 + lt1) * 32 + le0] = FAST_ACT ? q4k_i8_fast_sigmoid(v) : q4x_sigmoid(v);
                    }
                }
                if (le1 < e_valid) {
                    if (lt0 < col_n) {
                        const float v                     = gate[mi][ni][2] * w_scale;
                        s_mix[(ws * 64 + lt0) * 32 + le1] = FAST_ACT ? q4k_i8_fast_sigmoid(v) : q4x_sigmoid(v);
                    }
                    if (lt1 < col_n) {
                        const float v                     = gate[mi][ni][3] * w_scale;
                        s_mix[(ws * 64 + lt1) * 32 + le1] = FAST_ACT ? q4k_i8_fast_sigmoid(v) : q4x_sigmoid(v);
                    }
                }
            }
        }
    }
    q4_sync(it);

    const bool recomp = (a.res != nullptr && a.rstd != nullptr);
    const bool vec4_ok =
        (e_valid == 32) && ((E & 3) == 0) && ((a.mix.ldm & 3) == 0) && (((uintptr_t) a.mix.mixed & 15u) == 0u) &&
        (recomp ? (((a.ldr & 3) == 0) && (((uintptr_t) a.res & 15u) == 0u) &&
                   (((uintptr_t) a.rstd & 15u) == 0u) &&
                   (a.nw == nullptr || (((uintptr_t) a.nw & 15u) == 0u)))
                : (((a.mix.ldx & 3) == 0) && (((uintptr_t) a.mix.xn & 15u) == 0u)));

    if (vec4_ok) {
        // 8 lanes x float4 = 32 floats (128 B contiguous) per token; 32 tokens processed per pass (2 passes for 64).
        const int32_t le4    = (tid & 7) << 2;
        const int32_t lt_off = tid >> 3;  // 0..31
        float         nw0[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float         nw1[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float         nw2[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float         nw3[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (recomp && a.nw != nullptr) {
            const int32_t wg = a.w_groups > 0 ? a.w_groups : 1;
            const float * p0 = a.nw + (int64_t) (0 % wg) * E + (e0 + le4);
            const float * p1 = a.nw + (int64_t) (1 % wg) * E + (e0 + le4);
            const float * p2 = a.nw + (int64_t) (2 % wg) * E + (e0 + le4);
            const float * p3 = a.nw + (int64_t) (3 % wg) * E + (e0 + le4);
#if defined(Q4K_I8G128_IMMA_HW)
            const float4 f0 = __ldg(reinterpret_cast<const float4 *>(p0));
            const float4 f1 = __ldg(reinterpret_cast<const float4 *>(p1));
            const float4 f2 = __ldg(reinterpret_cast<const float4 *>(p2));
            const float4 f3 = __ldg(reinterpret_cast<const float4 *>(p3));
            nw0[0] = f0.x; nw0[1] = f0.y; nw0[2] = f0.z; nw0[3] = f0.w;
            nw1[0] = f1.x; nw1[1] = f1.y; nw1[2] = f1.z; nw1[3] = f1.w;
            nw2[0] = f2.x; nw2[1] = f2.y; nw2[2] = f2.z; nw2[3] = f2.w;
            nw3[0] = f3.x; nw3[1] = f3.y; nw3[2] = f3.z; nw3[3] = f3.w;
#else
            nw0[0] = ldg_f32(p0 + 0); nw0[1] = ldg_f32(p0 + 1); nw0[2] = ldg_f32(p0 + 2); nw0[3] = ldg_f32(p0 + 3);
            nw1[0] = ldg_f32(p1 + 0); nw1[1] = ldg_f32(p1 + 1); nw1[2] = ldg_f32(p1 + 2); nw1[3] = ldg_f32(p1 + 3);
            nw2[0] = ldg_f32(p2 + 0); nw2[1] = ldg_f32(p2 + 1); nw2[2] = ldg_f32(p2 + 2); nw2[3] = ldg_f32(p2 + 3);
            nw3[0] = ldg_f32(p3 + 0); nw3[1] = ldg_f32(p3 + 1); nw3[2] = ldg_f32(p3 + 2); nw3[3] = ldg_f32(p3 + 3);
#endif
        }
        Q4_UNROLL for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t lt = pass * 32 + lt_off;
            if (lt < col_n) {
                const float * g0p = s_mix + (0 * 64 + lt) * 32 + le4;
                const float * g1p = s_mix + (1 * 64 + lt) * 32 + le4;
                const float * g2p = s_mix + (2 * 64 + lt) * 32 + le4;
                const float * g3p = s_mix + (3 * 64 + lt) * 32 + le4;
                float         x0[4], x1[4], x2[4], x3[4];
                if (recomp) {
                    if (a.res_fmt > 0) {
                        const uint16_t * const rb16 =
                            reinterpret_cast<const uint16_t *>(a.res + (int64_t) (n0 + lt) * a.ldr) + (e0 + le4);
                        q4k_i8_ld4_res16_cs(rb16 + (int64_t) 0 * E, a.res_fmt, x0[0], x0[1], x0[2], x0[3]);
                        q4k_i8_ld4_res16_cs(rb16 + (int64_t) 1 * E, a.res_fmt, x1[0], x1[1], x1[2], x1[3]);
                        q4k_i8_ld4_res16_cs(rb16 + (int64_t) 2 * E, a.res_fmt, x2[0], x2[1], x2[2], x2[3]);
                        q4k_i8_ld4_res16_cs(rb16 + (int64_t) 3 * E, a.res_fmt, x3[0], x3[1], x3[2], x3[3]);
                    } else {
                        const float * const rb = a.res + (int64_t) (n0 + lt) * a.ldr + (e0 + le4);
                        q4k_i8_ld4_cs(rb + (int64_t) 0 * E, x0[0], x0[1], x0[2], x0[3]);
                        q4k_i8_ld4_cs(rb + (int64_t) 1 * E, x1[0], x1[1], x1[2], x1[3]);
                        q4k_i8_ld4_cs(rb + (int64_t) 2 * E, x2[0], x2[1], x2[2], x2[3]);
                        q4k_i8_ld4_cs(rb + (int64_t) 3 * E, x3[0], x3[1], x3[2], x3[3]);
                    }
                    const float * const rp = a.rstd + (int64_t) (n0 + lt) * 4;
#if defined(Q4K_I8G128_IMMA_HW)
                    const float4 rv = __ldg(reinterpret_cast<const float4 *>(rp));
                    const float  s0 = rv.x, s1 = rv.y, s2 = rv.z, s3 = rv.w;
#else
                    const float  s0 = ldg_f32(rp + 0);
                    const float  s1 = ldg_f32(rp + 1);
                    const float  s2 = ldg_f32(rp + 2);
                    const float  s3 = ldg_f32(rp + 3);
#endif
                    Q4_UNROLL for (int k = 0; k < 4; ++k) {
                        x0[k] = x0[k] * s0;
                        x1[k] = x1[k] * s1;
                        x2[k] = x2[k] * s2;
                        x3[k] = x3[k] * s3;
                    }
                    if (a.nw != nullptr) {
                        Q4_UNROLL for (int k = 0; k < 4; ++k) {
                            x0[k] = x0[k] * nw0[k];
                            x1[k] = x1[k] * nw1[k];
                            x2[k] = x2[k] * nw2[k];
                            x3[k] = x3[k] * nw3[k];
                        }
                    }
                } else {
                    const float * const xb = a.mix.xn + (int64_t) (n0 + lt) * a.mix.ldx + (e0 + le4);
                    q4k_i8_ld4_cs(xb + (int64_t) 0 * E, x0[0], x0[1], x0[2], x0[3]);
                    q4k_i8_ld4_cs(xb + (int64_t) 1 * E, x1[0], x1[1], x1[2], x1[3]);
                    q4k_i8_ld4_cs(xb + (int64_t) 2 * E, x2[0], x2[1], x2[2], x2[3]);
                    q4k_i8_ld4_cs(xb + (int64_t) 3 * E, x3[0], x3[1], x3[2], x3[3]);
                }
                float out[4];
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float v0 = x0[k] * g0p[k];
                    const float v1 = x1[k] * g1p[k];
                    const float v2 = x2[k] * g2p[k];
                    const float v3 = x3[k] * g3p[k];
                    out[k]         = ((v0 + v1) + (v2 + v3)) * 0.25f;
                }
                q4k_i8_st4_cs(a.mix.mixed + (int64_t) (n0 + lt) * a.mix.ldm + (e0 + le4), out[0], out[1], out[2], out[3]);
            }
        }
    } else {
        const int32_t tot = col_n * 32;
        const int32_t wg  = a.w_groups > 0 ? a.w_groups : 1;
        for (int32_t idx = tid; idx < tot; idx += NT) {
            const int32_t lt = idx >> 5;
            const int32_t le = idx & 31;
            if (le < e_valid) {
                float x0, x1, x2, x3;
                if (recomp) {
                    const float * const rb = a.res + (int64_t) (n0 + lt) * a.ldr + (e0 + le);
                    const float * const rp = a.rstd + (int64_t) (n0 + lt) * 4;
                    x0                     = rb[(int64_t) 0 * E] * ldg_f32(rp + 0);
                    x1                     = rb[(int64_t) 1 * E] * ldg_f32(rp + 1);
                    x2                     = rb[(int64_t) 2 * E] * ldg_f32(rp + 2);
                    x3                     = rb[(int64_t) 3 * E] * ldg_f32(rp + 3);
                    if (a.nw != nullptr) {
                        x0 = x0 * ldg_f32(a.nw + (int64_t) (0 % wg) * E + (e0 + le));
                        x1 = x1 * ldg_f32(a.nw + (int64_t) (1 % wg) * E + (e0 + le));
                        x2 = x2 * ldg_f32(a.nw + (int64_t) (2 % wg) * E + (e0 + le));
                        x3 = x3 * ldg_f32(a.nw + (int64_t) (3 % wg) * E + (e0 + le));
                    }
                } else {
                    const float * const xb = a.mix.xn + (int64_t) (n0 + lt) * a.mix.ldx + (e0 + le);
                    x0                     = xb[(int64_t) 0 * E];
                    x1                     = xb[(int64_t) 1 * E];
                    x2                     = xb[(int64_t) 2 * E];
                    x3                     = xb[(int64_t) 3 * E];
                }
                const float v0 = x0 * s_mix[(0 * 64 + lt) * 32 + le];
                const float v1 = x1 * s_mix[(1 * 64 + lt) * 32 + le];
                const float v2 = x2 * s_mix[(2 * 64 + lt) * 32 + le];
                const float v3 = x3 * s_mix[(3 * 64 + lt) * 32 + le];
                a.mix.mixed[(int64_t) (n0 + lt) * a.mix.ldm + (e0 + le)] = ((v0 + v1) + (v2 + v3)) * 0.25f;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 3: Wide-M (BM=256, BN=32, NT=256) T_I8G128 IMMA GEMM with XOR-swizzled STR=16 SMEM (0 bank conflicts)
// and optional fused second small matrix (N1 <= 16, e.g. hc_down [256,8192] + hc_inj [4,8192] in ONE xq pass!).
// Also Kernel 4: Dual small-M (BM0=32 + BM1=32, BN=32, NT=128) for paired N <= 32 projections (in_proj_b + in_proj_a).

struct q4a_i8g128_imma_dual {
    q4a_mm          m0{};
    q4a_mm          m1{};
    const uint8_t * xq    = nullptr;
    uint64_t        xq_rb = 0;
    int32_t         gm    = 1;
};

Q4_HD size_t q4k_i8g128_imma_dual_m256_lds(bool has_m1) {
    const size_t rows_a = has_m1 ? 272u : 256u;
    const size_t kloop  = 2u * (rows_a + 64u) * 16u * sizeof(uint32_t) + (rows_a + 64u) * sizeof(float);
    const size_t epi    = 32u * 257u * sizeof(float) + (has_m1 ? (32u * 16u * sizeof(float)) : 0u);
    return kloop > epi ? kloop : epi;
}

Q4_HD size_t q4k_i8g128_imma_dual_m128_lds(bool has_m1) {
    const size_t rows_a = has_m1 ? 144u : 128u;
    const size_t kloop  = 2u * (rows_a + 64u) * 16u * sizeof(uint32_t) + (rows_a + 64u) * sizeof(float);
    const size_t epi    = 32u * 129u * sizeof(float) + (has_m1 ? (32u * 16u * sizeof(float)) : 0u);
    return kloop > epi ? kloop : epi;
}

Q4_HD size_t q4k_i8g128_imma_dual_m32_lds() {
    const size_t kloop = 2u * (64u + 32u) * 16u * sizeof(uint32_t) + (64u + 32u) * sizeof(float);
    const size_t epi   = 32u * 65u * sizeof(float);
    return kloop > epi ? kloop : epi;
}

Q4_HD size_t q4k_i8g128_imma_gu_swiglu_q_lds() {
    const size_t kloop = 2u * (256u + 64u) * 16u * sizeof(uint32_t) + (256u + 64u) * sizeof(float);
    const size_t epi   = 2u * 32u * 129u * sizeof(float);
    return kloop > epi ? kloop : epi;
}

template <bool HAS_M1, bool FAST_ACT = false>
Q4_DEV void q4k_i8g128_imma_dual_m256(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_dual & a) {
#if defined(Q4K_I8G128_IMMA_HW)
    constexpr int32_t BM     = 256;
    constexpr int32_t BN     = 64;
    constexpr int32_t NT     = 512;
    constexpr int32_t STR    = 16;
    constexpr int32_t A_ROWS = HAS_M1 ? 272 : 256;

    const int32_t   N0    = a.m0.w.n_out;
    const int32_t   N1    = HAS_M1 ? a.m1.w.n_out : 0;
    const int32_t   K     = a.m0.w.n_in;
    const int32_t   T     = a.m0.T;
    const int32_t   ng    = K >> 7;
    const uint64_t  w0_rb = a.m0.w.row_bytes;
    const uint64_t  w1_rb = HAS_M1 ? a.m1.w.row_bytes : 0u;
    const uint64_t  xq_rb = a.xq_rb;
    const uint8_t * w0    = a.m0.w.data;
    const uint8_t * w1    = HAS_M1 ? a.m1.w.data : nullptr;
    if (w0 == nullptr || a.xq == nullptr || N0 <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t n_m = (N0 + BM - 1) / BM;
    const int32_t n_n = (T + BN - 1) / BN;
    const int32_t bid = it.bx();
    if (bid >= n_m * n_n) {
        return;
    }
    const int32_t gm        = a.gm > 0 ? a.gm : 1;
    const int32_t grp_tiles = gm * n_n;
    const int32_t grp       = bid / grp_tiles;
    const int32_t first_m   = grp * gm;
    const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
    const int32_t rem       = bid - grp * grp_tiles;
    const int32_t mb        = first_m + (rem % gm_cur);
    const int32_t nb        = rem / gm_cur;

    const int32_t m0    = mb * BM;
    const int32_t n0    = nb * BN;
    const int32_t col_n = (T - n0) < BN ? (T - n0) : BN;

    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;   // 0..15 -> 8 M x 2 N
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;  // 0..7
    const int32_t t_col = lane & 3;   // 0..3
    const int32_t wm    = (wid >> 1) * 32;
    const int32_t wn    = (wid & 1) * 32;
    const int32_t ni_m1 = wid >> 1;   // 0..3 for wid < 8 (covers all 8 x 8-tok blocks of BN=64!)
    const bool    w_on  = wn < col_n;

    uint32_t * const a_lds  = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds  = a_lds + 2 * (A_ROWS * STR);
    float * const    sw0_sm = reinterpret_cast<float *>(b_lds + 2 * (BN * STR));
    float * const    sw1_sm = sw0_sm + BM;
    float * const    sx_sm  = sw0_sm + A_ROWS;

    auto stage_a_swz = [&](int32_t k0, uint32_t * a_buf) {
        // 256 rows x 4 chunks = 1024 copies / 512 threads = 2 per thread.
        Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
            const int32_t   idx   = p * NT + tid;
            const int32_t   row   = idx >> 2;
            const int32_t   c     = idx & 3;
            const int32_t   c_swz = (c ^ ((row >> 1) & 3)) << 2;
            const bool      valid = (m0 + row) < N0;
            const uint8_t * src   = valid ? (w0 + (uint64_t) (m0 + row) * w0_rb + (uint64_t) (k0 + (c << 4))) : w0;
            q4k_i8_cp_async16(a_buf + row * STR + c_swz, src, valid);
        }
        if constexpr (HAS_M1) {
            if (tid < 64) {
                const int32_t   row1  = tid >> 2;
                const int32_t   c     = tid & 3;
                const int32_t   c_swz = (c ^ ((row1 >> 1) & 3)) << 2;
                const bool      valid = row1 < N1;
                const uint8_t * src   = valid ? (w1 + (uint64_t) row1 * w1_rb + (uint64_t) (k0 + (c << 4))) : w1;
                q4k_i8_cp_async16(a_buf + (256 + row1) * STR + c_swz, src, valid);
            }
        }
    };

    auto stage_b_swz = [&](int32_t k0, uint32_t * b_buf) {
        // 64 rows x 4 chunks = 256 copies -> threads 256..511 (overlaps with tid<64 m1 copy on threads 0..63!).
        if (tid < 256) {
            const int32_t   tok   = tid >> 2;
            const int32_t   c     = tid & 3;
            const int32_t   c_swz = (c ^ ((tok >> 1) & 3)) << 2;
            const bool      valid = tok < col_n;
            const uint8_t * src   = valid ? (a.xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + (c << 4))) : a.xq;
            q4k_i8_cp_async16(b_buf + tok * STR + c_swz, src, valid);
        }
    };

    const uint32_t sm_a0_base = static_cast<uint32_t>(__cvta_generic_to_shared(a_lds));
    const uint32_t sm_b0_base = static_cast<uint32_t>(__cvta_generic_to_shared(b_lds));
    const int32_t  ar_ld0     = wm + (lane & 15);
    const int32_t  ac_ld0     = lane >> 4;
    const uint32_t sm_a_ld0   = sm_a0_base + (uint32_t) (ar_ld0 * STR + ((ac_ld0 ^ ((ar_ld0 >> 1) & 3)) << 2)) * 4u;
    const int32_t  br_ld0     = wn + (lane >> 4) * 8 + (lane & 7);
    const int32_t  bc_ld0     = (lane >> 3) & 1;
    const uint32_t sm_b_ld0   = sm_b0_base + (uint32_t) (br_ld0 * STR + ((bc_ld0 ^ ((br_ld0 >> 1) & 3)) << 2)) * 4u;
    const uint32_t sm_a1_ld0 =
        sm_a0_base + (uint32_t) ((256 + (lane & 15)) * STR + (((lane >> 4) ^ (((lane & 15) >> 1) & 3)) << 2)) * 4u;

    auto mma_half_swz = [&](uint32_t a_off, uint32_t b_off, uint32_t kw_xor, int32_t ig0[2][4][4], int32_t ig1[4]) {
        uint32_t b0[4], b1[4];
        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            const uint32_t addr = (sm_b_ld0 + b_off + (uint32_t) (p * 16 * STR * 4)) ^ kw_xor;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                         : "r"(addr));
        }
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            const uint32_t addr = (sm_a_ld0 + a_off + (uint32_t) (mi * 16 * STR * 4)) ^ kw_xor;
            uint32_t       a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(addr));
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                q4k_i8_mma_m16n8k32_s8s8(it, ig0[mi][ni][0], ig0[mi][ni][1], ig0[mi][ni][2], ig0[mi][ni][3], a0, a1, a2,
                                         a3, b0[ni], b1[ni], ig0[mi][ni][0], ig0[mi][ni][1], ig0[mi][ni][2],
                                         ig0[mi][ni][3]);
            }
        }
        if constexpr (HAS_M1) {
            if (wid < 8) {
                const uint32_t addr1 = (sm_a1_ld0 + a_off) ^ kw_xor;
                uint32_t       r0, r1, r2, r3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                             : "r"(addr1));
                const uint32_t bm0 = (ni_m1 == 0) ? b0[0] : (ni_m1 == 1) ? b0[1] : (ni_m1 == 2) ? b0[2] : b0[3];
                const uint32_t bm1 = (ni_m1 == 0) ? b1[0] : (ni_m1 == 1) ? b1[1] : (ni_m1 == 2) ? b1[2] : b1[3];
                q4k_i8_mma_m16n8k32_s8s8(it, ig1[0], ig1[1], ig1[2], ig1[3], r0, r1, r2, r3, bm0, bm1,
                                         ig1[0], ig1[1], ig1[2], ig1[3]);
            }
        }
    };

    float acc0[2][4][4];
    Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc0[mi][ni][0] = 0.0f; acc0[mi][ni][1] = 0.0f; acc0[mi][ni][2] = 0.0f; acc0[mi][ni][3] = 0.0f;
        }
    }
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    stage_a_swz(0, a_lds);
    stage_b_swz(0, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;
        int32_t       ig0[2][4][4];
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                ig0[mi][ni][0] = 0; ig0[mi][ni][1] = 0; ig0[mi][ni][2] = 0; ig0[mi][ni][3] = 0;
            }
        }
        int32_t ig1[4] = {0, 0, 0, 0};

        stage_a_swz(k_g + 64, a_lds + A_ROWS * STR);
        stage_b_swz(k_g + 64, b_lds + BN * STR);
        q4k_i8_cp_commit();
        if (tid < BM) {
            const int32_t r = m0 + tid;
            sw0_sm[tid]     = (r < N0) ? __ldg(reinterpret_cast<const float *>(w0 + (uint64_t) r * w0_rb + K) + g) : 0.0f;
        } else if (tid < BM + BN) {
            const int32_t lc = tid - BM;
            const int32_t c  = n0 + lc;
            sx_sm[lc]        = (c < T) ? __ldg(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        } else if constexpr (HAS_M1) {
            if (tid < BM + BN + 16) {
                const int32_t r1 = tid - (BM + BN);
                sw1_sm[r1] = (r1 < N1) ? __ldg(reinterpret_cast<const float *>(w1 + (uint64_t) r1 * w1_rb + K) + g) : 0.0f;
            }
        }

        if (w_on) {
            mma_half_swz(0u, 0u, 0u, ig0, ig1);
            mma_half_swz(0u, 0u, 32u, ig0, ig1);
        }

        q4k_i8_cp_wait<0>();
        q4_sync(it);

        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            stage_a_swz(k_nxt, a_lds);
            stage_b_swz(k_nxt, b_lds);
            q4k_i8_cp_commit();
        }

        if (w_on) {
            mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 0u, ig0, ig1);
            mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 32u, ig0, ig1);

            Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const float   sw0 = sw0_sm[lr0];
                const float   sw1 = sw0_sm[lr0 + 8];
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t lc0 = wn + ni * 8 + (t_col << 1);
                    const float   sx0 = sx_sm[lc0];
                    const float   sx1 = sx_sm[lc0 + 1];
                    acc0[mi][ni][0]   = q4_fma((float) ig0[mi][ni][0], sw0 * sx0, acc0[mi][ni][0]);
                    acc0[mi][ni][1]   = q4_fma((float) ig0[mi][ni][1], sw0 * sx1, acc0[mi][ni][1]);
                    acc0[mi][ni][2]   = q4_fma((float) ig0[mi][ni][2], sw1 * sx0, acc0[mi][ni][2]);
                    acc0[mi][ni][3]   = q4_fma((float) ig0[mi][ni][3], sw1 * sx1, acc0[mi][ni][3]);
                }
            }
            if constexpr (HAS_M1) {
                if (wid < 8) {
                    const int32_t lc0 = wn + ni_m1 * 8 + (t_col << 1);
                    const float   sx0 = sx_sm[lc0];
                    const float   sx1 = sx_sm[lc0 + 1];
                    const float   swa = sw1_sm[g_row];
                    const float   swb = sw1_sm[g_row + 8];
                    acc1[0]           = q4_fma((float) ig1[0], swa * sx0, acc1[0]);
                    acc1[1]           = q4_fma((float) ig1[1], swa * sx1, acc1[1]);
                    acc1[2]           = q4_fma((float) ig1[2], swb * sx0, acc1[2]);
                    acc1[3]           = q4_fma((float) ig1[3], swb * sx1, acc1[3]);
                }
            }
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    q4_sync(it);
    constexpr int32_t C_STR    = BM + 1;
    float * const     c_lds    = reinterpret_cast<float *>(lds);
    float * const     c1_lds   = c_lds + 32 * C_STR;
    const int32_t     n_passes = (col_n > 32) ? 2 : 1;
    const bool        vec4_none = (a.m0.epi == q4_epi_none) && (a.m0.cols == nullptr) && ((N0 - m0) >= BM) &&
                                  ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);
    const bool        vec4_silu = (a.m0.epi == q4_epi_scale_silu_lo) && (a.m0.cols == nullptr) && ((N0 - m0) >= BM) &&
                                  (m0 + BM <= a.m0.n_lo) && ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);
    const bool        vec4_col  = (a.m0.epi == q4_epi_col) && (a.m0.cols == nullptr) && (a.m0.col_scale != nullptr) &&
                                  ((N0 - m0) >= BM) && ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);

    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t c_off  = pass * 32;
        const int32_t p_cols = (col_n - c_off) < 32 ? (col_n - c_off) : 32;
        if (pass > 0) {
            q4_sync(it);
        }
        if (w_on && wn == c_off) {
            Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const int32_t lr1 = lr0 + 8;
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t lc0 = ni * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        c_lds[lc0 * C_STR + lr0] = acc0[mi][ni][0];
                        c_lds[lc0 * C_STR + lr1] = acc0[mi][ni][2];
                    }
                    if (lc1 < p_cols) {
                        c_lds[lc1 * C_STR + lr0] = acc0[mi][ni][1];
                        c_lds[lc1 * C_STR + lr1] = acc0[mi][ni][3];
                    }
                }
            }
            if constexpr (HAS_M1) {
                if (wid < 8) {
                    const int32_t lc0 = ni_m1 * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        c1_lds[lc0 * 16 + g_row]     = acc1[0];
                        c1_lds[lc0 * 16 + g_row + 8] = acc1[2];
                    }
                    if (lc1 < p_cols) {
                        c1_lds[lc1 * 16 + g_row]     = acc1[1];
                        c1_lds[lc1 * 16 + g_row + 8] = acc1[3];
                    }
                }
            }
        }
        q4_sync(it);

        if (vec4_none || vec4_silu || vec4_col) {
            constexpr int32_t BM4  = BM >> 2;
            const int32_t     tot4 = p_cols * BM4;
            const float       alp  = a.m0.alpha;
            for (int32_t idx = tid; idx < tot4; idx += NT) {
                const int32_t lc  = idx / BM4;
                const int32_t lr4 = (idx & (BM4 - 1)) << 2;
                const float * sp  = c_lds + lc * C_STR + lr4;
                float         v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
                if (vec4_silu) {
                    v0 = FAST_ACT ? q4k_i8_fast_silu(v0 * alp) : q4x_silu(v0 * alp);
                    v1 = FAST_ACT ? q4k_i8_fast_silu(v1 * alp) : q4x_silu(v1 * alp);
                    v2 = FAST_ACT ? q4k_i8_fast_silu(v2 * alp) : q4x_silu(v2 * alp);
                    v3 = FAST_ACT ? q4k_i8_fast_silu(v3 * alp) : q4x_silu(v3 * alp);
                } else if (vec4_col) {
                    const float cs = __ldg(a.m0.col_scale + (n0 + c_off + lc));
                    v0 *= cs;
                    v1 *= cs;
                    v2 *= cs;
                    v3 *= cs;
                }
                float * dp = a.m0.y + (int64_t) (n0 + c_off + lc) * a.m0.ldy + (m0 + lr4);
                *reinterpret_cast<float4 *>(dp) = make_float4(v0, v1, v2, v3);
            }
        } else {
            const int32_t tot = p_cols * BM;
            for (int32_t idx = tid; idx < tot; idx += NT) {
                const int32_t lc = idx / BM;
                const int32_t lr = idx & (BM - 1);
                const int32_t r  = m0 + lr;
                if (r < N0) {
                    q4k_mm_store<q4::T_I8G128>(a.m0, r, n0 + c_off + lc, c_lds[lc * C_STR + lr]);
                }
            }
        }
        if constexpr (HAS_M1) {
            const int32_t tot1 = p_cols * N1;
            for (int32_t idx = tid; idx < tot1; idx += NT) {
                const int32_t lc = idx / N1;
                const int32_t lr = idx - lc * N1;
                q4k_mm_store<q4::T_I8G128>(a.m1, lr, n0 + c_off + lc, c1_lds[lc * 16 + lr]);
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <bool HAS_M1, bool FAST_ACT = false>
Q4_DEV void q4k_i8g128_imma_dual_m128(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_dual & a) {
#if defined(Q4K_I8G128_IMMA_HW)
    constexpr int32_t BM     = 128;
    constexpr int32_t BN     = 64;
    constexpr int32_t NT     = 256;
    constexpr int32_t STR    = 16;
    constexpr int32_t A_ROWS = HAS_M1 ? 144 : 128;

    const int32_t   N0    = a.m0.w.n_out;
    const int32_t   N1    = HAS_M1 ? a.m1.w.n_out : 0;
    const int32_t   K     = a.m0.w.n_in;
    const int32_t   T     = a.m0.T;
    const int32_t   ng    = K >> 7;
    const uint64_t  w0_rb = a.m0.w.row_bytes;
    const uint64_t  w1_rb = HAS_M1 ? a.m1.w.row_bytes : 0u;
    const uint64_t  xq_rb = a.xq_rb;
    const uint8_t * w0    = a.m0.w.data;
    const uint8_t * w1    = HAS_M1 ? a.m1.w.data : nullptr;
    if (w0 == nullptr || a.xq == nullptr || N0 <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t n_m = (N0 + BM - 1) / BM;
    const int32_t n_n = (T + BN - 1) / BN;
    const int32_t bid = it.bx();
    if (bid >= n_m * n_n) {
        return;
    }
    const int32_t gm        = a.gm > 0 ? a.gm : 1;
    const int32_t grp_tiles = gm * n_n;
    const int32_t grp       = bid / grp_tiles;
    const int32_t first_m   = grp * gm;
    const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
    const int32_t rem       = bid - grp * grp_tiles;
    const int32_t mb        = first_m + (rem % gm_cur);
    const int32_t nb        = rem / gm_cur;

    const bool    do_m1 = HAS_M1 && (mb == 0);
    const int32_t m0    = mb * BM;
    const int32_t n0    = nb * BN;
    const int32_t col_n = (T - n0) < BN ? (T - n0) : BN;

    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;   // 0..7 -> 4 M x 2 N
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;  // 0..7
    const int32_t t_col = lane & 3;   // 0..3
    const int32_t wm    = (wid >> 1) * 32;
    const int32_t wn    = (wid & 1) * 32;
    const int32_t ni_m1 = wid >> 1;   // 0..3 across all 8 warps (4 x 8 tokens per wn half = 64 tokens)
    const bool    w_on  = wn < col_n;

    uint32_t * const a_lds  = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds  = a_lds + 2 * (A_ROWS * STR);
    float * const    sw0_sm = reinterpret_cast<float *>(b_lds + 2 * (BN * STR));
    float * const    sw1_sm = sw0_sm + BM;
    float * const    sx_sm  = sw0_sm + A_ROWS;

    auto stage_a_swz = [&](int32_t k0, uint32_t * a_buf) {
        // 128 rows x 4 chunks = 512 copies / 256 threads = 2 per thread.
        Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
            const int32_t   idx   = p * NT + tid;
            const int32_t   row   = idx >> 2;
            const int32_t   c     = idx & 3;
            const int32_t   c_swz = (c ^ ((row >> 1) & 3)) << 2;
            const bool      valid = (m0 + row) < N0;
            const uint8_t * src   = valid ? (w0 + (uint64_t) (m0 + row) * w0_rb + (uint64_t) (k0 + (c << 4))) : w0;
            q4k_i8_cp_async16(a_buf + row * STR + c_swz, src, valid);
        }
        if constexpr (HAS_M1) {
            if (do_m1 && tid < 64) {
                const int32_t   row1  = tid >> 2;
                const int32_t   c     = tid & 3;
                const int32_t   c_swz = (c ^ ((row1 >> 1) & 3)) << 2;
                const bool      valid = row1 < N1;
                const uint8_t * src   = valid ? (w1 + (uint64_t) row1 * w1_rb + (uint64_t) (k0 + (c << 4))) : w1;
                q4k_i8_cp_async16(a_buf + (128 + row1) * STR + c_swz, src, valid);
            }
        }
    };

    auto stage_b_swz = [&](int32_t k0, uint32_t * b_buf) {
        // 64 rows x 4 chunks = 256 copies / 256 threads = 1 per thread.
        const int32_t   tok   = tid >> 2;
        const int32_t   c     = tid & 3;
        const int32_t   c_swz = (c ^ ((tok >> 1) & 3)) << 2;
        const bool      valid = tok < col_n;
        const uint8_t * src   = valid ? (a.xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + (c << 4))) : a.xq;
        q4k_i8_cp_async16(b_buf + tok * STR + c_swz, src, valid);
    };

    const uint32_t sm_a0_base = static_cast<uint32_t>(__cvta_generic_to_shared(a_lds));
    const uint32_t sm_b0_base = static_cast<uint32_t>(__cvta_generic_to_shared(b_lds));
    const int32_t  ar_ld0     = wm + (lane & 15);
    const int32_t  ac_ld0     = lane >> 4;
    const uint32_t sm_a_ld0   = sm_a0_base + (uint32_t) (ar_ld0 * STR + ((ac_ld0 ^ ((ar_ld0 >> 1) & 3)) << 2)) * 4u;
    const int32_t  br_ld0     = wn + (lane >> 4) * 8 + (lane & 7);
    const int32_t  bc_ld0     = (lane >> 3) & 1;
    const uint32_t sm_b_ld0   = sm_b0_base + (uint32_t) (br_ld0 * STR + ((bc_ld0 ^ ((br_ld0 >> 1) & 3)) << 2)) * 4u;
    const uint32_t sm_a1_ld0 =
        sm_a0_base + (uint32_t) ((128 + (lane & 15)) * STR + (((lane >> 4) ^ (((lane & 15) >> 1) & 3)) << 2)) * 4u;

    auto mma_half_swz = [&](uint32_t a_off, uint32_t b_off, uint32_t kw_xor, int32_t ig0[2][4][4], int32_t ig1[4]) {
        uint32_t b0[4], b1[4];
        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            const uint32_t addr = (sm_b_ld0 + b_off + (uint32_t) (p * 16 * STR * 4)) ^ kw_xor;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                         : "r"(addr));
        }
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            const uint32_t addr = (sm_a_ld0 + a_off + (uint32_t) (mi * 16 * STR * 4)) ^ kw_xor;
            uint32_t       a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(addr));
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                q4k_i8_mma_m16n8k32_s8s8(it, ig0[mi][ni][0], ig0[mi][ni][1], ig0[mi][ni][2], ig0[mi][ni][3], a0, a1, a2,
                                         a3, b0[ni], b1[ni], ig0[mi][ni][0], ig0[mi][ni][1], ig0[mi][ni][2],
                                         ig0[mi][ni][3]);
            }
        }
        if constexpr (HAS_M1) {
            if (do_m1) {
                const uint32_t addr1 = (sm_a1_ld0 + a_off) ^ kw_xor;
                uint32_t       r0, r1, r2, r3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                             : "r"(addr1));
                const uint32_t bm0 = (ni_m1 == 0) ? b0[0] : (ni_m1 == 1) ? b0[1] : (ni_m1 == 2) ? b0[2] : b0[3];
                const uint32_t bm1 = (ni_m1 == 0) ? b1[0] : (ni_m1 == 1) ? b1[1] : (ni_m1 == 2) ? b1[2] : b1[3];
                q4k_i8_mma_m16n8k32_s8s8(it, ig1[0], ig1[1], ig1[2], ig1[3], r0, r1, r2, r3, bm0, bm1,
                                         ig1[0], ig1[1], ig1[2], ig1[3]);
            }
        }
    };

    float acc0[2][4][4];
    Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc0[mi][ni][0] = 0.0f; acc0[mi][ni][1] = 0.0f; acc0[mi][ni][2] = 0.0f; acc0[mi][ni][3] = 0.0f;
        }
    }
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    stage_a_swz(0, a_lds);
    stage_b_swz(0, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;
        int32_t       ig0[2][4][4];
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                ig0[mi][ni][0] = 0; ig0[mi][ni][1] = 0; ig0[mi][ni][2] = 0; ig0[mi][ni][3] = 0;
            }
        }
        int32_t ig1[4] = {0, 0, 0, 0};

        stage_a_swz(k_g + 64, a_lds + A_ROWS * STR);
        stage_b_swz(k_g + 64, b_lds + BN * STR);
        q4k_i8_cp_commit();
        if (tid < BM) {
            const int32_t r = m0 + tid;
            sw0_sm[tid]     = (r < N0) ? __ldg(reinterpret_cast<const float *>(w0 + (uint64_t) r * w0_rb + K) + g) : 0.0f;
        } else if (tid < BM + BN) {
            const int32_t lc = tid - BM;
            const int32_t c  = n0 + lc;
            sx_sm[lc]        = (c < T) ? __ldg(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        } else if constexpr (HAS_M1) {
            if (do_m1 && tid < BM + BN + 16) {
                const int32_t r1 = tid - (BM + BN);
                sw1_sm[r1] = (r1 < N1) ? __ldg(reinterpret_cast<const float *>(w1 + (uint64_t) r1 * w1_rb + K) + g) : 0.0f;
            }
        }

        if (w_on) {
            mma_half_swz(0u, 0u, 0u, ig0, ig1);
            mma_half_swz(0u, 0u, 32u, ig0, ig1);
        }

        q4k_i8_cp_wait<0>();
        q4_sync(it);

        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            stage_a_swz(k_nxt, a_lds);
            stage_b_swz(k_nxt, b_lds);
            q4k_i8_cp_commit();
        }

        if (w_on) {
            mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 0u, ig0, ig1);
            mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 32u, ig0, ig1);

            Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const float   sw0 = sw0_sm[lr0];
                const float   sw1 = sw0_sm[lr0 + 8];
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t lc0 = wn + ni * 8 + (t_col << 1);
                    const float   sx0 = sx_sm[lc0];
                    const float   sx1 = sx_sm[lc0 + 1];
                    acc0[mi][ni][0]   = q4_fma((float) ig0[mi][ni][0], sw0 * sx0, acc0[mi][ni][0]);
                    acc0[mi][ni][1]   = q4_fma((float) ig0[mi][ni][1], sw0 * sx1, acc0[mi][ni][1]);
                    acc0[mi][ni][2]   = q4_fma((float) ig0[mi][ni][2], sw1 * sx0, acc0[mi][ni][2]);
                    acc0[mi][ni][3]   = q4_fma((float) ig0[mi][ni][3], sw1 * sx1, acc0[mi][ni][3]);
                }
            }
            if constexpr (HAS_M1) {
                if (do_m1) {
                    const int32_t lc0 = wn + ni_m1 * 8 + (t_col << 1);
                    const float   sx0 = sx_sm[lc0];
                    const float   sx1 = sx_sm[lc0 + 1];
                    const float   swa = sw1_sm[g_row];
                    const float   swb = sw1_sm[g_row + 8];
                    acc1[0]           = q4_fma((float) ig1[0], swa * sx0, acc1[0]);
                    acc1[1]           = q4_fma((float) ig1[1], swa * sx1, acc1[1]);
                    acc1[2]           = q4_fma((float) ig1[2], swb * sx0, acc1[2]);
                    acc1[3]           = q4_fma((float) ig1[3], swb * sx1, acc1[3]);
                }
            }
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    q4_sync(it);
    constexpr int32_t C_STR     = BM + 1;
    float * const     c_lds     = reinterpret_cast<float *>(lds);
    float * const     c1_lds    = c_lds + 32 * C_STR;
    const int32_t     n_passes  = (col_n > 32) ? 2 : 1;
    const bool        vec4_none = (a.m0.epi == q4_epi_none) && (a.m0.cols == nullptr) && ((N0 - m0) >= BM) &&
                                  ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);
    const bool        vec4_silu = (a.m0.epi == q4_epi_scale_silu_lo) && (a.m0.cols == nullptr) && ((N0 - m0) >= BM) &&
                                  (m0 + BM <= a.m0.n_lo) && ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);
    const bool        vec4_col  = (a.m0.epi == q4_epi_col) && (a.m0.cols == nullptr) && (a.m0.col_scale != nullptr) &&
                                  ((N0 - m0) >= BM) && ((a.m0.ldy & 3) == 0) && (((uintptr_t) a.m0.y & 15u) == 0u);

    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t c_off  = pass * 32;
        const int32_t p_cols = (col_n - c_off) < 32 ? (col_n - c_off) : 32;
        if (pass > 0) {
            q4_sync(it);
        }
        if (w_on && wn == c_off) {
            Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
                const int32_t lr0 = wm + mi * 16 + g_row;
                const int32_t lr1 = lr0 + 8;
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t lc0 = ni * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        c_lds[lc0 * C_STR + lr0] = acc0[mi][ni][0];
                        c_lds[lc0 * C_STR + lr1] = acc0[mi][ni][2];
                    }
                    if (lc1 < p_cols) {
                        c_lds[lc1 * C_STR + lr0] = acc0[mi][ni][1];
                        c_lds[lc1 * C_STR + lr1] = acc0[mi][ni][3];
                    }
                }
            }
            if constexpr (HAS_M1) {
                if (do_m1) {
                    const int32_t lc0 = ni_m1 * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        c1_lds[lc0 * 16 + g_row]     = acc1[0];
                        c1_lds[lc0 * 16 + g_row + 8] = acc1[2];
                    }
                    if (lc1 < p_cols) {
                        c1_lds[lc1 * 16 + g_row]     = acc1[1];
                        c1_lds[lc1 * 16 + g_row + 8] = acc1[3];
                    }
                }
            }
        }
        q4_sync(it);

        if (vec4_none || vec4_silu || vec4_col) {
            constexpr int32_t BM4  = BM >> 2;
            const int32_t     tot4 = p_cols * BM4;
            const float       alp  = a.m0.alpha;
            for (int32_t idx = tid; idx < tot4; idx += NT) {
                const int32_t lc  = idx / BM4;
                const int32_t lr4 = (idx & (BM4 - 1)) << 2;
                const float * sp  = c_lds + lc * C_STR + lr4;
                float         v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
                if (vec4_silu) {
                    v0 = FAST_ACT ? q4k_i8_fast_silu(v0 * alp) : q4x_silu(v0 * alp);
                    v1 = FAST_ACT ? q4k_i8_fast_silu(v1 * alp) : q4x_silu(v1 * alp);
                    v2 = FAST_ACT ? q4k_i8_fast_silu(v2 * alp) : q4x_silu(v2 * alp);
                    v3 = FAST_ACT ? q4k_i8_fast_silu(v3 * alp) : q4x_silu(v3 * alp);
                } else if (vec4_col) {
                    const float cs = __ldg(a.m0.col_scale + (n0 + c_off + lc));
                    v0 *= cs;
                    v1 *= cs;
                    v2 *= cs;
                    v3 *= cs;
                }
                float * dp = a.m0.y + (int64_t) (n0 + c_off + lc) * a.m0.ldy + (m0 + lr4);
                *reinterpret_cast<float4 *>(dp) = make_float4(v0, v1, v2, v3);
            }
        } else {
            const int32_t tot = p_cols * BM;
            for (int32_t idx = tid; idx < tot; idx += NT) {
                const int32_t lc = idx / BM;
                const int32_t lr = idx & (BM - 1);
                const int32_t r  = m0 + lr;
                if (r < N0) {
                    q4k_mm_store<q4::T_I8G128>(a.m0, r, n0 + c_off + lc, c_lds[lc * C_STR + lr]);
                }
            }
        }
        if constexpr (HAS_M1) {
            if (do_m1) {
                const int32_t tot1 = p_cols * N1;
                for (int32_t idx = tid; idx < tot1; idx += NT) {
                    const int32_t lc = idx / N1;
                    const int32_t lr = idx - lc * N1;
                    q4k_mm_store<q4::T_I8G128>(a.m1, lr, n0 + c_off + lc, c1_lds[lc * 16 + lr]);
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

Q4_DEV float q4k_i8_finite_f32(float v) {
    const uint32_t u = q4_as_u32(v);
    return ((u & 0x7f800000u) == 0x7f800000u) ? 0.0f : v;
}

Q4_DEV float q4k_i8_abs_f32(float v) {
    return q4_as_f32(q4_as_u32(v) & 0x7fffffffu);
}

Q4_DEV int32_t q4k_i8_quant_rne(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    float q = rintf(v);
#else
    float q = std::nearbyintf(v);
#endif
    if (q > 127.0f) {
        q = 127.0f;
    } else if (q < -127.0f) {
        q = -127.0f;
    }
    return (int32_t) q;
}

Q4_DEV uint32_t q4k_i8_pack4(float v0, float v1, float v2, float v3, float inv) {
    const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q4k_i8_quant_rne(v0 * inv);
    const uint32_t b1 = (uint32_t) (uint8_t) (int8_t) q4k_i8_quant_rne(v1 * inv);
    const uint32_t b2 = (uint32_t) (uint8_t) (int8_t) q4k_i8_quant_rne(v2 * inv);
    const uint32_t b3 = (uint32_t) (uint8_t) (int8_t) q4k_i8_quant_rne(v3 * inv);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Fused gate + up T_I8G128 IMMA GEMM + SwiGLU + T_I8G128 group-128 quantization.
// Each CTA computes ONE 128-channel quantization group (128 gate rows + 128 up rows = 256 A-rows) x 64 tokens
// in one xq pass, eliminating both intermediate FP32 gate/up buffers and the separate SwiGLU + quantize kernels!
template <bool FAST_ACT = true>
Q4_DEV void q4k_i8g128_imma_gu_swiglu_q(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_dual & a,
                                        uint8_t * yq_out, uint64_t yq_rb) {
#if defined(Q4K_I8G128_IMMA_HW)
    constexpr int32_t BM_HALF = 128;
    constexpr int32_t A_ROWS  = 256;
    constexpr int32_t BN      = 64;
    constexpr int32_t NT      = 512;
    constexpr int32_t STR     = 16;

    const int32_t   N0    = a.m0.w.n_out;
    const int32_t   K     = a.m0.w.n_in;
    const int32_t   T     = a.m0.T;
    const int32_t   ng    = K >> 7;
    const uint64_t  wg_rb = a.m0.w.row_bytes;
    const uint64_t  wu_rb = a.m1.w.row_bytes;
    const uint64_t  xq_rb = a.xq_rb;
    const uint8_t * wg    = a.m0.w.data;
    const uint8_t * wu    = a.m1.w.data;
    if (wg == nullptr || wu == nullptr || a.xq == nullptr || yq_out == nullptr || N0 <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t n_m = N0 >> 7;
    const int32_t n_n = (T + BN - 1) / BN;
    const int32_t bid = it.bx();
    if (bid >= n_m * n_n) {
        return;
    }
    const int32_t gm        = a.gm > 0 ? a.gm : 1;
    const int32_t grp_tiles = gm * n_n;
    const int32_t grp       = bid / grp_tiles;
    const int32_t first_m   = grp * gm;
    const int32_t gm_cur    = (n_m - first_m) < gm ? (n_m - first_m) : gm;
    const int32_t rem       = bid - grp * grp_tiles;
    const int32_t m_tile    = first_m + (rem % gm_cur);
    const int32_t n_tile    = rem / gm_cur;

    const int32_t m0    = m_tile * BM_HALF;
    const int32_t n0    = n_tile * BN;
    const int32_t col_n = (T - n0) < BN ? (T - n0) : BN;
    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;
    const int32_t t_col = lane & 3;
    const int32_t wm    = (wid >> 1) * 32;  // 0..224 (0..96 = gate, 128..224 = up)
    const int32_t wn    = (wid & 1) * 32;   // 0 or 32

    uint32_t * const a_lds = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds = a_lds + 2 * (A_ROWS * STR);
    float * const    sw_sm = reinterpret_cast<float *>(b_lds + 2 * (BN * STR));
    float * const    sx_sm = sw_sm + A_ROWS;

    auto stage_a_swz = [&](int32_t k0, uint32_t * a_buf) {
        Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
            const int32_t   idx   = p * NT + tid;
            const int32_t   row   = idx >> 2;
            const int32_t   c     = idx & 3;
            const int32_t   c_swz = (c ^ ((row >> 1) & 3)) << 2;
            const bool      is_u  = row >= BM_HALF;
            const int32_t   lr    = is_u ? (row - BM_HALF) : row;
            const uint8_t * base  = is_u ? wu : wg;
            const uint64_t  rb    = is_u ? wu_rb : wg_rb;
            const uint8_t * src   = base + (uint64_t) (m0 + lr) * rb + (uint64_t) (k0 + (c << 4));
            q4k_i8_cp_async16(a_buf + row * STR + c_swz, src, true);
        }
    };

    auto stage_b_swz = [&](int32_t k0, uint32_t * b_buf) {
        if (tid < BN * 4) {
            const int32_t   tok   = tid >> 2;
            const int32_t   c     = tid & 3;
            const int32_t   c_swz = (c ^ ((tok >> 1) & 3)) << 2;
            const bool      valid = tok < col_n;
            const uint8_t * src   = valid ? (a.xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + (c << 4))) : a.xq;
            q4k_i8_cp_async16(b_buf + tok * STR + c_swz, src, valid);
        }
    };

    const uint32_t sm_a0_base = static_cast<uint32_t>(__cvta_generic_to_shared(a_lds));
    const uint32_t sm_b0_base = static_cast<uint32_t>(__cvta_generic_to_shared(b_lds));
    const int32_t  ar_ld0     = wm + (lane & 15);
    const int32_t  ac_ld0     = lane >> 4;
    const uint32_t sm_a_ld0   = sm_a0_base + (uint32_t) (ar_ld0 * STR + ((ac_ld0 ^ ((ar_ld0 >> 1) & 3)) << 2)) * 4u;
    const int32_t  br_ld0     = wn + (lane >> 4) * 8 + (lane & 7);
    const int32_t  bc_ld0     = (lane >> 3) & 1;
    const uint32_t sm_b_ld0   = sm_b0_base + (uint32_t) (br_ld0 * STR + ((bc_ld0 ^ ((br_ld0 >> 1) & 3)) << 2)) * 4u;

    auto mma_half_swz = [&](uint32_t a_off, uint32_t b_off, uint32_t kw_xor, int32_t ig[2][4][4]) {
        uint32_t b0[4], b1[4];
        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            const uint32_t addr = (sm_b_ld0 + b_off + (uint32_t) (p * 16 * STR * 4)) ^ kw_xor;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                         : "r"(addr));
        }
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            const uint32_t addr = (sm_a_ld0 + a_off + (uint32_t) (mi * 16 * STR * 4)) ^ kw_xor;
            uint32_t       a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(addr));
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                q4k_i8_mma_m16n8k32_s8s8(it, ig[mi][ni][0], ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3], a0, a1, a2, a3,
                                         b0[ni], b1[ni], ig[mi][ni][0], ig[mi][ni][1], ig[mi][ni][2], ig[mi][ni][3]);
            }
        }
    };

    float acc[2][4][4];
    Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    stage_a_swz(0, a_lds);
    stage_b_swz(0, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;
        int32_t       ig[2][4][4];
        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                ig[mi][ni][0] = 0;
                ig[mi][ni][1] = 0;
                ig[mi][ni][2] = 0;
                ig[mi][ni][3] = 0;
            }
        }

        stage_a_swz(k_g + 64, a_lds + A_ROWS * STR);
        stage_b_swz(k_g + 64, b_lds + BN * STR);
        q4k_i8_cp_commit();
        if (tid < A_ROWS) {
            const bool      is_u = tid >= BM_HALF;
            const int32_t   lr   = is_u ? (tid - BM_HALF) : tid;
            const uint8_t * base = is_u ? wu : wg;
            const uint64_t  rb   = is_u ? wu_rb : wg_rb;
            sw_sm[tid]           = __ldg(reinterpret_cast<const float *>(base + (uint64_t) (m0 + lr) * rb + K) + g);
        } else if (tid < A_ROWS + BN) {
            const int32_t lc = tid - A_ROWS;
            const int32_t c  = n0 + lc;
            sx_sm[lc]        = (c < T) ? __ldg(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        }

        mma_half_swz(0u, 0u, 0u, ig);
        mma_half_swz(0u, 0u, 32u, ig);

        q4k_i8_cp_wait<0>();
        q4_sync(it);

        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            stage_a_swz(k_nxt, a_lds);
            stage_b_swz(k_nxt, b_lds);
            q4k_i8_cp_commit();
        }

        mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 0u, ig);
        mma_half_swz((uint32_t) (A_ROWS * STR * 4), (uint32_t) (BN * STR * 4), 32u, ig);

        Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
            const int32_t lr0 = wm + mi * 16 + g_row;
            const float   sw0 = sw_sm[lr0];
            const float   sw1 = sw_sm[lr0 + 8];
            Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                const int32_t lc0 = wn + ni * 8 + (t_col << 1);
                const float   sx0 = sx_sm[lc0];
                const float   sx1 = sx_sm[lc0 + 1];
                acc[mi][ni][0]    = q4_fma((float) ig[mi][ni][0], sw0 * sx0, acc[mi][ni][0]);
                acc[mi][ni][1]    = q4_fma((float) ig[mi][ni][1], sw0 * sx1, acc[mi][ni][1]);
                acc[mi][ni][2]    = q4_fma((float) ig[mi][ni][2], sw1 * sx0, acc[mi][ni][2]);
                acc[mi][ni][3]    = q4_fma((float) ig[mi][ni][3], sw1 * sx1, acc[mi][ni][3]);
            }
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    q4_sync(it);
    constexpr int32_t C_STR    = BM_HALF + 1;
    float * const     g_lds    = reinterpret_cast<float *>(lds);
    float * const     u_lds    = g_lds + 32 * C_STR;
    const int32_t     n_passes = (col_n > 32) ? 2 : 1;
    const bool        is_up_w  = (wm >= BM_HALF);
    const int32_t     wm_loc   = is_up_w ? (wm - BM_HALF) : wm;
    float * const     dst_lds  = is_up_w ? u_lds : g_lds;

    for (int32_t pass = 0; pass < n_passes; ++pass) {
        const int32_t c_off  = pass * 32;
        const int32_t p_cols = (col_n - c_off) < 32 ? (col_n - c_off) : 32;
        if (pass > 0) {
            q4_sync(it);
        }
        if (wn == c_off) {
            Q4_UNROLL for (int mi = 0; mi < 2; ++mi) {
                const int32_t lr0 = wm_loc + mi * 16 + g_row;
                const int32_t lr1 = lr0 + 8;
                Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
                    const int32_t lc0 = ni * 8 + (t_col << 1);
                    const int32_t lc1 = lc0 + 1;
                    if (lc0 < p_cols) {
                        dst_lds[lc0 * C_STR + lr0] = acc[mi][ni][0];
                        dst_lds[lc0 * C_STR + lr1] = acc[mi][ni][2];
                    }
                    if (lc1 < p_cols) {
                        dst_lds[lc1 * C_STR + lr0] = acc[mi][ni][1];
                        dst_lds[lc1 * C_STR + lr1] = acc[mi][ni][3];
                    }
                }
            }
        }
        q4_sync(it);

        // 16 warps x 32 lanes process p_cols tokens (each warp quantizes 1 full 128-element group!).
        for (int32_t lc = wid; lc < p_cols; lc += 16) {
            const int32_t lr4 = lane << 2;
            const float * gp  = g_lds + lc * C_STR + lr4;
            const float * up  = u_lds + lc * C_STR + lr4;
            float         v0  = q4k_i8_finite_f32((FAST_ACT ? q4k_i8_fast_silu(gp[0]) : q4x_silu(gp[0])) * up[0]);
            float         v1  = q4k_i8_finite_f32((FAST_ACT ? q4k_i8_fast_silu(gp[1]) : q4x_silu(gp[1])) * up[1]);
            float         v2  = q4k_i8_finite_f32((FAST_ACT ? q4k_i8_fast_silu(gp[2]) : q4x_silu(gp[2])) * up[2]);
            float         v3  = q4k_i8_finite_f32((FAST_ACT ? q4k_i8_fast_silu(gp[3]) : q4x_silu(gp[3])) * up[3]);
            float         mx  = q4_max(q4_max(q4k_i8_abs_f32(v0), q4k_i8_abs_f32(v1)),
                                       q4_max(q4k_i8_abs_f32(v2), q4k_i8_abs_f32(v3)));
            Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                mx = q4_max(mx, q4_shfl_xor(it, mx, off));
            }
            const float    sc   = mx / 127.0f;
            const float    inv  = mx > 0.0f ? (127.0f / mx) : 0.0f;
            const uint32_t pack = q4k_i8_pack4(v0, v1, v2, v3, inv);
            uint8_t *      yr   = yq_out + (uint64_t) (n0 + c_off + lc) * yq_rb;
            reinterpret_cast<uint32_t *>(yr)[m_tile * 32 + lane] = pack;
            if (lane == 0) {
                reinterpret_cast<float *>(yr + N0)[m_tile] = sc;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) yq_out;
    (void) yq_rb;
#endif
}

Q4_DEV void q4k_i8g128_imma_dual_m32(const q4_item & it, unsigned char * lds, const q4a_i8g128_imma_dual & a) {
#if defined(Q4K_I8G128_IMMA_HW)
    constexpr int32_t BN  = 32;
    constexpr int32_t NT  = 128;
    constexpr int32_t STR = 16;

    const int32_t   N0 = a.m0.w.n_out;
    const int32_t   N1 = a.m1.w.n_out;
    const int32_t   K  = a.m0.w.n_in;
    const int32_t   T  = a.m0.T;
    const int32_t   ng = K >> 7;
    const uint64_t  w0_rb = a.m0.w.row_bytes;
    const uint64_t  w1_rb = a.m1.w.row_bytes;
    const uint64_t  xq_rb = a.xq_rb;
    const uint8_t * w0    = a.m0.w.data;
    const uint8_t * w1    = a.m1.w.data;
    if (w0 == nullptr || w1 == nullptr || a.xq == nullptr || N0 <= 0 || N1 <= 0 || T <= 0 || ng <= 0) {
        return;
    }

    const int32_t n0    = it.bx() * BN;
    if (n0 >= T) {
        return;
    }
    const int32_t col_n = (T - n0) < BN ? (T - n0) : BN;
    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;   // 0,1 -> m0 [0..15, 16..31]; 2,3 -> m1 [0..15, 16..31]
    const int32_t lane  = tid & 31;
    const int32_t g_row = lane >> 2;
    const int32_t t_col = lane & 3;
    const int32_t wm    = wid * 16;

    uint32_t * const a_lds = reinterpret_cast<uint32_t *>(lds);
    uint32_t * const b_lds = a_lds + 2 * (64 * STR);
    float * const    sw_sm = reinterpret_cast<float *>(b_lds + 2 * (BN * STR));
    float * const    sx_sm = sw_sm + 64;

    auto stage_a_swz = [&](int32_t k0, uint32_t * a_buf) {
        Q4_UNROLL for (int32_t p = 0; p < 2; ++p) {
            const int32_t   idx   = p * NT + tid;
            const int32_t   row   = idx >> 2;  // 0..63
            const int32_t   c     = idx & 3;
            const int32_t   c_swz = (c ^ ((row >> 1) & 3)) << 2;
            const bool      is1   = row >= 32;
            const int32_t   r     = is1 ? (row - 32) : row;
            const bool      valid = is1 ? (r < N1) : (r < N0);
            const uint8_t * src   = valid ? ((is1 ? w1 : w0) + (uint64_t) r * (is1 ? w1_rb : w0_rb) + (uint64_t) (k0 + (c << 4)))
                                          : w0;
            q4k_i8_cp_async16(a_buf + row * STR + c_swz, src, valid);
        }
    };

    auto stage_b_swz = [&](int32_t k0, uint32_t * b_buf) {
        const int32_t   tok   = tid >> 2;
        const int32_t   c     = tid & 3;
        const int32_t   c_swz = (c ^ ((tok >> 1) & 3)) << 2;
        const bool      valid = tok < col_n;
        const uint8_t * src   = valid ? (a.xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + (c << 4))) : a.xq;
        q4k_i8_cp_async16(b_buf + tok * STR + c_swz, src, valid);
    };

    auto mma_half_swz = [&](int32_t kw, const uint32_t * a_cur, const uint32_t * b_cur, int32_t ig[4][4]) {
        uint32_t b0[4], b1[4];
        Q4_UNROLL for (int p = 0; p < 2; ++p) {
            const int32_t  br   = (2 * p + (lane >> 4)) * 8 + (lane & 7);
            const int32_t  bc   = (kw >> 2) + ((lane >> 3) & 1);
            const int32_t  swz  = (bc ^ ((br >> 1) & 3)) << 2;
            const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(b_cur + br * STR + swz));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                         : "r"(addr));
        }
        const int32_t  ar   = wm + (lane & 15);
        const int32_t  ac   = (kw >> 2) + (lane >> 4);
        const int32_t  swz  = (ac ^ ((ar >> 1) & 3)) << 2;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(a_cur + ar * STR + swz));
        uint32_t       a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(addr));
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            q4k_i8_mma_m16n8k32_s8s8(it, ig[ni][0], ig[ni][1], ig[ni][2], ig[ni][3], a0, a1, a2, a3, b0[ni], b1[ni],
                                     ig[ni][0], ig[ni][1], ig[ni][2], ig[ni][3]);
        }
    };

    float acc[4][4];
    Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    stage_a_swz(0, a_lds);
    stage_b_swz(0, b_lds);
    q4k_i8_cp_commit();
    q4k_i8_cp_wait<0>();
    q4_sync(it);

    for (int32_t g = 0; g < ng; ++g) {
        const int32_t k_g = g * 128;
        int32_t       ig[4][4];
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            ig[ni][0] = 0; ig[ni][1] = 0; ig[ni][2] = 0; ig[ni][3] = 0;
        }
        stage_a_swz(k_g + 64, a_lds + 64 * STR);
        stage_b_swz(k_g + 64, b_lds + BN * STR);
        q4k_i8_cp_commit();
        if (tid < 64) {
            const bool    is1 = tid >= 32;
            const int32_t r   = is1 ? (tid - 32) : tid;
            const bool    ok  = is1 ? (r < N1) : (r < N0);
            sw_sm[tid]        = ok ? __ldg(reinterpret_cast<const float *>((is1 ? w1 : w0) + (uint64_t) r * (is1 ? w1_rb : w0_rb) + K) + g) : 0.0f;
        }
        if (tid < BN) {
            const int32_t c = n0 + tid;
            sx_sm[tid]      = (c < T) ? __ldg(reinterpret_cast<const float *>(a.xq + (uint64_t) c * xq_rb + K) + g) : 0.0f;
        }

        mma_half_swz(0, a_lds, b_lds, ig);
        mma_half_swz(8, a_lds, b_lds, ig);
        q4k_i8_cp_wait<0>();
        q4_sync(it);

        const bool has_next = (g + 1 < ng);
        if (has_next) {
            const int32_t k_nxt = (g + 1) * 128;
            stage_a_swz(k_nxt, a_lds);
            stage_b_swz(k_nxt, b_lds);
            q4k_i8_cp_commit();
        }

        mma_half_swz(0, a_lds + 64 * STR, b_lds + BN * STR, ig);
        mma_half_swz(8, a_lds + 64 * STR, b_lds + BN * STR, ig);

        const float sw0 = sw_sm[wm + g_row];
        const float sw1 = sw_sm[wm + g_row + 8];
        Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
            const int32_t lc0 = ni * 8 + (t_col << 1);
            const float   sx0 = sx_sm[lc0];
            const float   sx1 = sx_sm[lc0 + 1];
            acc[ni][0]        = q4_fma((float) ig[ni][0], sw0 * sx0, acc[ni][0]);
            acc[ni][1]        = q4_fma((float) ig[ni][1], sw0 * sx1, acc[ni][1]);
            acc[ni][2]        = q4_fma((float) ig[ni][2], sw1 * sx0, acc[ni][2]);
            acc[ni][3]        = q4_fma((float) ig[ni][3], sw1 * sx1, acc[ni][3]);
        }

        if (has_next) {
            q4k_i8_cp_wait<0>();
            q4_sync(it);
        }
    }

    q4_sync(it);
    constexpr int32_t C_STR = 65;
    float * const     c_lds = reinterpret_cast<float *>(lds);
    const int32_t     lr0   = wm + g_row;
    const int32_t     lr1   = lr0 + 8;
    Q4_UNROLL for (int ni = 0; ni < 4; ++ni) {
        const int32_t lc0 = ni * 8 + (t_col << 1);
        const int32_t lc1 = lc0 + 1;
        if (lc0 < col_n) {
            c_lds[lc0 * C_STR + lr0] = acc[ni][0];
            c_lds[lc0 * C_STR + lr1] = acc[ni][2];
        }
        if (lc1 < col_n) {
            c_lds[lc1 * C_STR + lr0] = acc[ni][1];
            c_lds[lc1 * C_STR + lr1] = acc[ni][3];
        }
    }
    q4_sync(it);

    const int32_t tot = col_n * 64;
    for (int32_t idx = tid; idx < tot; idx += NT) {
        const int32_t lc  = idx >> 6;
        const int32_t lr  = idx & 63;
        const float   val = c_lds[lc * C_STR + lr];
        if (lr < 32) {
            if (lr < N0) {
                q4k_mm_store<q4::T_I8G128>(a.m0, lr, n0 + lc, val);
            }
        } else {
            const int32_t r1 = lr - 32;
            if (r1 < N1) {
                q4k_mm_store<q4::T_I8G128>(a.m1, r1, n0 + lc, val);
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Host launchers, per-device probe, and FITQ-only start-up self-check (implemented in gpu/q4g_dec_mm.cu).
void     q4g_i8g128_imma_prepare(q4_gpu_caps * caps);
uint64_t q4g_i8g128_imma_launch_count();
bool     q4g_i8g128_imma_mm_supported(q4g_stream_t s, const q4a_mm & a, const q4_gpu_caps * caps);
void     q4g_i8g128_imma_mm(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, const q4_gpu_caps * caps,
                            bool fast_act = false);
bool     q4g_i8g128_imma_mm_pair(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const uint8_t * xq,
                                 const q4_gpu_caps * caps, bool fast_act = false);
bool     q4g_i8g128_imma_gu_swiglu_q(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, const uint8_t * xq,
                                     uint8_t * yq_out, const q4_gpu_caps * caps, bool fast_act = true);
bool     q4g_i8g128_imma_hc_mix4_supported(q4g_stream_t s, const q4a_hc_mix & a, const q4_gpu_caps * caps);
void     q4g_i8g128_imma_hc_mix4(q4g_stream_t s, const q4a_hc_mix & a, const uint8_t * xq, const q4_gpu_caps * caps,
                                 const float * res = nullptr, const float * nw = nullptr, const float * rstd = nullptr,
                                 int32_t ldr = 0, int32_t w_groups = 1, bool fast_act = false, int32_t res_fmt = 0);
