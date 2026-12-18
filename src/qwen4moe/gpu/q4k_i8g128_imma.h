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
constexpr int32_t q4k_i8_imma_str        = 20;
constexpr int32_t q4k_i8_imma_default_cu = 32;

struct q4a_i8g128_imma_gemm {
    q4a_mm          mm{};
    const uint8_t * xq    = nullptr;  // quantised T_I8G128 activations [T][xq_rb]
    uint64_t        xq_rb = 0;        // q4_i8g128_row_bytes(mm.w.n_in)
    int32_t         gm    = 1;        // L2-scaled M-swizzle height (1 = no swizzle)
};

struct q4a_i8g128_imma_hc_mix4 {
    q4a_hc_mix      mix{};
    const uint8_t * xq    = nullptr;  // quantised T_I8G128 bottleneck lo [T][xq_rb]
    uint64_t        xq_rb = 0;        // q4_i8g128_row_bytes(mix.w_up.n_in)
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
    // K-loop double buffer + scales: 30,720 + 768 = 31,488 B; epilogue s_mix[4][64][32] float = 32,768 B.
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

    // Don't give up a full wave of 128x64 tiles for a partially filled 64x128 wave.
    const bool full_128x64 = N >= 128 && fits(128, 64) && ctas(128, 64) >= eff_cu;
    if (T > 64 && N > 32 && fits(64, 128) &&
        ctas(64, 128) >= (full_128x64 ? eff_cu : ((int64_t) eff_cu * 3 + 3) / 4)) {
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

template <int BM, int NT>
Q4_DEV void q4k_i8_stage_a(int32_t tid, int32_t m0, int32_t N, int32_t k0, uint64_t w_rb, const uint8_t * w_base,
                           uint32_t * a_buf) {
    constexpr int32_t STR = q4k_i8_imma_str;
    constexpr int32_t N_P = (4 * BM) / NT;
    static_assert((4 * BM) % NT == 0, "q4k_i8_stage_a: 4*BM must be divisible by NT");
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t   idx   = p * NT + tid;
        const int32_t   row   = idx >> 2;
        const int32_t   c16   = (idx & 3) << 4;
        const bool      valid = (m0 + row) < N;
        const uint8_t * src   = valid ? (w_base + (uint64_t) (m0 + row) * w_rb + (uint64_t) (k0 + c16)) : w_base;
        q4k_i8_cp_async16(a_buf + row * STR + (c16 >> 2), src, valid);
    }
}

template <int BN, int NT>
Q4_DEV void q4k_i8_stage_b(int32_t tid, int32_t n0, int32_t col_n, int32_t k0, uint64_t xq_rb, const uint8_t * xq,
                           uint32_t * b_buf) {
    constexpr int32_t STR = q4k_i8_imma_str;
    constexpr int32_t N_P = (4 * BN) / NT;
    static_assert((4 * BN) % NT == 0, "q4k_i8_stage_b: 4*BN must be divisible by NT");
    Q4_UNROLL for (int32_t p = 0; p < N_P; ++p) {
        const int32_t   idx   = p * NT + tid;
        const int32_t   tok   = idx >> 2;
        const int32_t   c16   = (idx & 3) << 4;
        const bool      valid = tok < col_n;
        const uint8_t * src   = valid ? (xq + (uint64_t) (n0 + tok) * xq_rb + (uint64_t) (k0 + c16)) : xq;
        q4k_i8_cp_async16(b_buf + tok * STR + (c16 >> 2), src, valid);
    }
}

template <int WM_T, int WN_T>
Q4_DEV void q4k_i8_mma_half(const q4_item & it, int32_t wm, int32_t wn, int32_t g_row, int32_t t_col, int32_t col_n,
                            int32_t kw, const uint32_t * a_cur, const uint32_t * b_cur, int32_t ig[WM_T][WN_T][4]) {
    constexpr int32_t STR = q4k_i8_imma_str;
    uint32_t          b0[WN_T], b1[WN_T];
#if defined(Q4K_I8G128_IMMA_HW)
    (void) g_row;
    (void) t_col;
    (void) col_n;
    const int32_t lane = it.tid() & 31;
    // b_cur is zero-padded for tok >= col_n by q4k_i8_stage_b, so branchless ldmatrix.x4 is exact for all col_n <= BN.
    static_assert((WN_T & 1) == 0, "q4k_i8_mma_half: WN_T must be even");
    Q4_UNROLL for (int p = 0; p < WN_T / 2; ++p) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            b_cur + (wn + (2 * p + (lane >> 4)) * 8 + (lane & 7)) * STR + kw + (((lane >> 3) & 1) << 2)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b0[2 * p]), "=r"(b1[2 * p]), "=r"(b0[2 * p + 1]), "=r"(b1[2 * p + 1])
                     : "r"(addr));
    }
    uint32_t a_reg[2][4];
    {
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(a_cur + (wm + (lane & 15)) * STR + kw + ((lane >> 4) << 2)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a_reg[0][0]), "=r"(a_reg[0][1]), "=r"(a_reg[0][2]), "=r"(a_reg[0][3])
                     : "r"(addr));
    }
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        const int cur = mi & 1;
        const int nxt = cur ^ 1;
        if (mi + 1 < WM_T) {
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(a_cur + (wm + (mi + 1) * 16 + (lane & 15)) * STR + kw + ((lane >> 4) << 2)));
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
    Q4_UNROLL for (int ni = 0; ni < WN_T; ++ni) {
        if (wn + ni * 8 < col_n) {
            const uint32_t * bp = b_cur + (wn + ni * 8 + g_row) * STR + kw;
            b0[ni]              = bp[t_col];
            b1[ni]              = bp[t_col + 4];
        } else {
            b0[ni] = 0u;
            b1[ni] = 0u;
        }
    }
    Q4_UNROLL for (int mi = 0; mi < WM_T; ++mi) {
        const uint32_t * ap0 = a_cur + (wm + mi * 16 + g_row) * STR + kw;
        const uint32_t * ap1 = a_cur + (wm + mi * 16 + g_row + 8) * STR + kw;
        const uint32_t   a0  = ap0[t_col];
        const uint32_t   a1  = ap1[t_col];
        const uint32_t   a2  = ap0[t_col + 4];
        const uint32_t   a3  = ap1[t_col + 4];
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
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: Fused 4-stream T_I8G128 Prompt HC Up-Mix (BM = 4 streams x 32 elements = 128 rows, BN = 64 tokens, NT = 256)
// Grid: (ceil(n_embd / 32), ceil(T / 64), 1). Bit-identical to q4k_hc_up_mix_i8g128.

template <int NT>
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

    const int32_t e0      = it.bx() * 32;
    const int32_t n0      = it.by() * 64;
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
            const int32_t   c16   = (idx & 3) << 4;
            const bool      valid = le < e_valid;
            const uint8_t * src   = valid ? (w_base + (uint64_t) (s * E + e0 + le) * w_rb + (uint64_t) (k0 + c16)) : w_base;
            q4k_i8_cp_async16(a_buf + row * STR + (c16 >> 2), src, valid);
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

    // Stage group 0, half 0 into buffer 0.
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

    // Reuse SMEM as s_mix[4 streams][64 tokens][32 elements]: store sigmoid(gate * w_scale) first, then load
    // a.mix.xn with 100% coalesced 128-byte contiguous warp loads (le = 0..31) instead of 64 KB strided reads!
    // Exact same (v0+v1)+(v2+v3) reduction order (0-ULP bit-exact).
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
                        s_mix[(ws * 64 + lt0) * 32 + le0] = q4x_sigmoid(gate[mi][ni][0] * w_scale);
                    }
                    if (lt1 < col_n) {
                        s_mix[(ws * 64 + lt1) * 32 + le0] = q4x_sigmoid(gate[mi][ni][1] * w_scale);
                    }
                }
                if (le1 < e_valid) {
                    if (lt0 < col_n) {
                        s_mix[(ws * 64 + lt0) * 32 + le1] = q4x_sigmoid(gate[mi][ni][2] * w_scale);
                    }
                    if (lt1 < col_n) {
                        s_mix[(ws * 64 + lt1) * 32 + le1] = q4x_sigmoid(gate[mi][ni][3] * w_scale);
                    }
                }
            }
        }
    }
    q4_sync(it);

    const int32_t tot = col_n * 32;
    for (int32_t idx = tid; idx < tot; idx += 256) {
        const int32_t lt = idx >> 5;
        const int32_t le = idx & 31;
        if (le < e_valid) {
            const float * const xb = a.mix.xn + (int64_t) (n0 + lt) * a.mix.ldx + (e0 + le);
            const float         v0 = xb[(int64_t) 0 * E] * s_mix[(0 * 64 + lt) * 32 + le];
            const float         v1 = xb[(int64_t) 1 * E] * s_mix[(1 * 64 + lt) * 32 + le];
            const float         v2 = xb[(int64_t) 2 * E] * s_mix[(2 * 64 + lt) * 32 + le];
            const float         v3 = xb[(int64_t) 3 * E] * s_mix[(3 * 64 + lt) * 32 + le];
            a.mix.mixed[(int64_t) (n0 + lt) * a.mix.ldm + (e0 + le)] = ((v0 + v1) + (v2 + v3)) * 0.25f;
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
void     q4g_i8g128_imma_mm(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, const q4_gpu_caps * caps);
bool     q4g_i8g128_imma_hc_mix4_supported(q4g_stream_t s, const q4a_hc_mix & a, const q4_gpu_caps * caps);
void     q4g_i8g128_imma_hc_mix4(q4g_stream_t s, const q4a_hc_mix & a, const uint8_t * xq, const q4_gpu_caps * caps);
