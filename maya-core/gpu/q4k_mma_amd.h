// Project Maya - Maya-Core
//
// q4k_mma_amd.h - the AMD tensor-core GEMM (docs/maya-core/GPU_DESIGN.md 4.3): the F16 fast path of gpu/q4k_gemm.h
// with the 16 x 16 x 16 inner product on the matrix units (MFMA on CDNA, WMMA on RDNA 3 and later) instead of FP32
// multiplies in registers. The staging, the per-row and per-column power-of-two scales and the epilogue are
// q4k_gemm_f16's, so the bar is the same: F(2e-3) against the canonical path.
//
//   gfx90a, gfx942, gfx950 (CDNA 2 to 4, wave64) - __builtin_amdgcn_mfma_f32_16x16x16f16. The operand layout is the
//     instruction's: lane l of the wave holds A[row l % 16][cols 4 * (l / 16) + 0 .. 3], B[rows 4 * (l / 16) + 0 .. 3]
//     [col l % 16], and the accumulator D[rows 4 * (l / 16) + 0 .. 3][col l % 16] (register i = row 4 * (l / 16) + i:
//     the accumulator is column-major per lane, unlike A). 4 waves; wave w computes row tile w against the 4 column
//     tiles.
//   gfx1100 to gfx1103, gfx1150 to gfx1153 (RDNA 3 and 3.5, wave32) - __builtin_amdgcn_wmma_f32_16x16x16_f16_w32. Lane l
//     holds A[row l % 16][cols 0 .. 15] and B[rows 0 .. 15][col l % 16] (16 F16 values; lanes 16 to 31 repeat lanes 0
//     to 15), and the accumulator's register i = D[row 2 * i + l / 16][col l % 16].
//   gfx1200, gfx1201 (RDNA 4, wave32) - __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12. Lane l holds A[row l % 16]
//     [cols 8 * (l / 16) + 0 .. 7] and B[rows 8 * (l / 16) + 0 .. 7][col l % 16] (8 F16 values), and the accumulator's
//     register i = D[row 8 * (l / 16) + i][col l % 16].
//     On RDNA, 8 waves: wave w computes row tile w % 4 against column tiles 2 * (w / 4) and + 1.
//   everything else - RDNA 2 (gfx10), GCN5 (gfx906), the emulation and the CUDA compilations of this header - the body
//     is q4k_gemm_f16 of q4k_gemm.h, the tested F16 twin. No card here runs the MFMA or WMMA bodies (7.5): their
//     layouts are the instruction set's, and the F bar against the canonical path is measured on hardware in Step 9
//     (sun's gfx1151 for WMMA).
//
// Tile: NT = 256 threads computing the design's tile of 64 rows x 64 columns (sixteen 16 x 16 tiles), so a launch shape
// is the same for every path. K in rounds of RK = 64 values, four 16-wide steps. Group-local memory: 64 weight rows and
// 64 activation columns of (RK + 8) F16 values, the two scale arrays and their partial maxima. 19.5 KiB.
//
// Specification: llama.cpp PR #33626 (MIT) - the shapes and the per-column scaling are 4.3's; the tile and the staging
// are this engine's. The code here is written for this engine.

#pragma once

#include "q4k_gemm.h"

// values of K per round, the row stride of the staged F16 tiles, and the number of 16 x 16 tiles a wave computes
#define Q4_MMA_AMD_RK 64
#define Q4_MMA_AMD_STRIDE (Q4_MMA_AMD_RK + 8)
#define Q4_MMA_AMD_TILES 4

// which matrix-unit body this device compilation carries (none in a host pass, the emulation or CUDA)
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
#    if defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#        define Q4_MMA_AMD_MFMA 1
#    elif defined(__GFX11__)
#        define Q4_MMA_AMD_WMMA 11
#    elif defined(__GFX12__)
#        define Q4_MMA_AMD_WMMA 12
#    endif
#endif

// the types of the operands (clang's ext_vector_type, the types the builtins take)
#if defined(Q4_GPU_HIP)
typedef _Float16 q4_mfma_h4 __attribute__((ext_vector_type(4)));
typedef float    q4_mfma_f4 __attribute__((ext_vector_type(4)));
typedef _Float16 q4_wmma_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 q4_wmma_h16 __attribute__((ext_vector_type(16)));
typedef float    q4_wmma_f8 __attribute__((ext_vector_type(8)));
#endif

#if defined(Q4_MMA_AMD_MFMA) || defined(Q4_MMA_AMD_WMMA)

// One round of the staging, shared by the matrix-unit bodies: weight rows bx * 64 .. + 63 and activation columns
// by * 64 .. + 63, K values [k0, k0 + nr), scaled and rounded to F16 as q4k_gemm_f16 does; [nr, r16) is zeroed so the
// 16-wide K steps never read the last round's values. NT = 256: four threads per row and per column.
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_mma_amd_stage(const q4_item & it, const q4a_mm & a, const uint8_t * base, int k0, int nr,
                              uint16_t * ws, uint16_t * xs, const float * cs, const float * wr) {
    const int tid = it.tid();
    const int r16 = (nr + 15) & ~15;
    {
        const int  r   = tid / 4;
        const int  gr  = it.bx() * 64 + r;
        const int  q   = tid % 4;
        const int  per = nr / 4;
        uint16_t * dst = ws + (size_t) r * Q4_MMA_AMD_STRIDE;
        if (gr < a.w.n_out && base != nullptr) {
            // k0 + q * per ..: the decoder indexes the row's blocks by the absolute element index
            q4k_row_to_f16<TYPE>(base + (uint64_t) gr * a.w.row_bytes, k0 + q * per,
                                 k0 + ((q == 3) ? nr : (q + 1) * per), wr[r], dst + q * per);
        } else {
            for (int k = q * per; k < ((q == 3) ? nr : (q + 1) * per); ++k) {
                dst[k] = 0;
            }
        }
        for (int k = nr + q; k < r16; k += 4) {
            dst[k] = 0;
        }
    }
    {
        const int     c   = tid / 4;
        const int     t   = it.by() * 64 + c;
        const float   s   = cs[c];
        const float * src = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx + k0;
        uint16_t *    dst = xs + (size_t) c * Q4_MMA_AMD_STRIDE;
        for (int k = tid % 4; k < nr; k += 4) {
            dst[k] = q4_f32_to_f16(t < a.T ? src[k] * s : 0.0f);
        }
        for (int k = nr + (tid % 4); k < r16; k += 4) {
            dst[k] = 0;
        }
    }
}

// staged F16 bits as the builtins' operand type (exact)
Q4_DEV _Float16 q4k_mma_amd_h(uint16_t u) {
    return __builtin_bit_cast(_Float16, u);
}

#endif  // Q4_MMA_AMD_MFMA || Q4_MMA_AMD_WMMA

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_gemm_mma_amd(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
#if defined(Q4_MMA_AMD_MFMA) || defined(Q4_MMA_AMD_WMMA)
    static_assert(NT == Q4_GEMM_NT, "q4k_gemm_mma_amd: NT is 256");
    const int       n    = a.w.n_in;
    const uint8_t * base = q4d_expert(a.w, 0);
    unsigned char * p    = lds;
    uint16_t * ws = q4_lds_take<uint16_t>(p, (size_t) 64 * Q4_MMA_AMD_STRIDE);  // 64 weight rows
    uint16_t * xs = q4_lds_take<uint16_t>(p, (size_t) 64 * Q4_MMA_AMD_STRIDE);  // 64 activation columns
    float *    cs = q4_lds_take<float>(p, 64);                                    // 2^-e of each column of x
    float *    wr = q4_lds_take<float>(p, 64);                                    // 2^-e of each row of w
    float *    pt = q4_lds_take<float>(p, NT);                                    // the scales' partial maxima
    q4k_gemm_scales<TYPE>(it, a, base, cs, wr, pt);
    const int wv   = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;  // this lane's row of A, column of B and column of D
    const int hi   = lane >> 4;  // which half of the wave (MFMA: a quarter)
#    if defined(Q4_MMA_AMD_MFMA)
    static_assert(Q4_WARP == 64, "q4k_gemm_mma_amd: MFMA runs on wave64 parts");
    const int  col = 4 * hi;    // the first of this lane's 4 K values of A and B, and of its 4 rows of D
    const int  rt  = wv * 16;   // this wave's first row of the tile
    const int  ct  = 0;         // its first column: all four column tiles
    constexpr int NJ = Q4_MMA_AMD_TILES;
    q4_mfma_f4 acc[NJ];
#    else
    static_assert(Q4_WARP == 32, "q4k_gemm_mma_amd: WMMA runs on wave32");
    const int  rt  = (wv & 3) * 16;   // this wave's row tile
    const int  ct  = (wv >> 2) * 32;  // its first column: two of the four column tiles
    constexpr int NJ = 2;
    q4_wmma_f8 acc[NJ];
#    endif
    Q4_UNROLL
    for (int j = 0; j < NJ; ++j) {
        Q4_UNROLL
        for (int i = 0; i < (int) (sizeof(acc[0]) / sizeof(float)); ++i) {
            acc[j][i] = 0.0f;
        }
    }
    for (int k0 = 0; k0 < n; k0 += Q4_MMA_AMD_RK) {
        const int nr = (n - k0 < Q4_MMA_AMD_RK) ? n - k0 : Q4_MMA_AMD_RK;
        q4k_mma_amd_stage<NT, TYPE>(it, a, base, k0, nr, ws, xs, cs, wr);
        q4_sync(it);
        const uint16_t * wa = ws + (size_t) (rt + row) * Q4_MMA_AMD_STRIDE;
        for (int k = 0; k < nr; k += 16) {
#    if defined(Q4_MMA_AMD_MFMA)
            q4_mfma_h4 af;
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                af[i] = q4k_mma_amd_h(wa[k + col + i]);
            }
            Q4_UNROLL
            for (int j = 0; j < NJ; ++j) {
                const uint16_t * xb = xs + (size_t) (ct + 16 * j + row) * Q4_MMA_AMD_STRIDE;
                q4_mfma_h4       bf;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    bf[i] = q4k_mma_amd_h(xb[k + col + i]);
                }
                acc[j] = __builtin_amdgcn_mfma_f32_16x16x16f16(af, bf, acc[j], 0, 0, 0);
            }
#    elif Q4_MMA_AMD_WMMA == 11
            q4_wmma_h16 af;
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                af[i] = q4k_mma_amd_h(wa[k + i]);
            }
            Q4_UNROLL
            for (int j = 0; j < NJ; ++j) {
                const uint16_t * xb = xs + (size_t) (ct + 16 * j + row) * Q4_MMA_AMD_STRIDE;
                q4_wmma_h16      bf;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    bf[i] = q4k_mma_amd_h(xb[k + i]);
                }
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[j]);
            }
#    else
            q4_wmma_h8 af;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                af[i] = q4k_mma_amd_h(wa[k + 8 * hi + i]);
            }
            Q4_UNROLL
            for (int j = 0; j < NJ; ++j) {
                const uint16_t * xb = xs + (size_t) (ct + 16 * j + row) * Q4_MMA_AMD_STRIDE;
                q4_wmma_h8       bf;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    bf[i] = q4k_mma_amd_h(xb[k + 8 * hi + i]);
                }
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc[j]);
            }
#    endif
        }
        q4_sync(it);  // the next round overwrites the tiles
    }
    // the epilogue, in the accumulator's own layout: register i of lane l is D[dr(i)][col l % 16]
    Q4_UNROLL
    for (int j = 0; j < NJ; ++j) {
        Q4_UNROLL
        for (int i = 0; i < (int) (sizeof(acc[0]) / sizeof(float)); ++i) {
#    if defined(Q4_MMA_AMD_MFMA)
            const int dr = col + i;
#    elif Q4_MMA_AMD_WMMA == 11
            const int dr = 2 * i + hi;
#    else
            const int dr = 8 * hi + i;
#    endif
            const int r = it.bx() * 64 + rt + dr;
            const int t = it.by() * 64 + ct + 16 * j + row;
            if (r < a.w.n_out && t < a.T && base != nullptr) {
                q4k_mm_store<TYPE>(a, r, t, acc[j][i] * (1.0f / cs[ct + 16 * j + row]) * (1.0f / wr[rt + dr]));
            }
        }
    }
#else
    q4k_gemm_f16<NT, TYPE>(it, lds, a);  // no matrix units on this target: the tested F16 twin (4.3, 7.3)
#endif
}

// True when gcnArchName (e.g. "gfx1151:sramecc-:xnack-") matches `prefix` followed by hex digits up to NUL or ':'.
inline bool q4k_amd_arch_prefix(const char * gcn, const char * prefix) {
    if (gcn == nullptr) {
        return false;
    }
    size_t i = 0;
    while (prefix[i] != 0) {
        if (gcn[i] != prefix[i]) {
            return false;
        }
        ++i;
    }
    if (gcn[i] == 0 || gcn[i] == ':') {
        return false;
    }
    while (gcn[i] != 0 && gcn[i] != ':') {
        const char c   = gcn[i];
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) {
            return false;
        }
        ++i;
    }
    return true;
}

// RDNA 3 / 3.5 / 4 wave32 WMMA architectures only (excludes CDNA wave64 MFMA)
inline bool q4k_wmma_amd_arch(const char * gcn) {
    return q4k_amd_arch_prefix(gcn, "gfx11") || q4k_amd_arch_prefix(gcn, "gfx12");
}

// the device architectures (gcnArchName) whose compilation above carries a matrix-unit body
inline bool q4k_mma_amd_arch(const char * gcn) {
    if (q4k_wmma_amd_arch(gcn)) {
        return true;
    }
    if (q4k_amd_arch_prefix(gcn, "gfx94") || q4k_amd_arch_prefix(gcn, "gfx95")) {
        return true;
    }
    if (gcn == nullptr) {
        return false;
    }
    const char * const cdna2 = "gfx90a";
    size_t             i     = 0;
    while (cdna2[i] != 0 && gcn[i] == cdna2[i]) {
        ++i;
    }
    return cdna2[i] == 0 && (gcn[i] == 0 || gcn[i] == ':');
}
