// Project Maya - Maya-Core
//
// gpu/q4k_pfil_amd.h - the batched prompt path's grouped expert GEMM on the matrix cores of an AMD Radeon (RDNA 3,
// 3.5 and 4, wave32): the AMD body of gpu/q4k_pfil.h (docs/maya-core/GPU_DESIGN.md 4.3 and 4.7), i.e. the rows of one
// expert against the dispatch's packed columns, with the products on the 16 x 16 x 16 matrix unit instead of FP32
// FMAs in registers, and with the low-bit weights decoded straight from their GGUF blocks into the staged F16 tile.
//
// Why the shape below: at a prompt every expert is picked, so a chunk decodes the whole expert bank once - 7.3 GB of
// IQ1_S / IQ2_XXS blocks for a 512-token chunk of this model - and what a Radeon gives that body is its outstanding
// reads, not its arithmetic (a wave32 matrix unit reaches 114 TFLOP/s with its operands in registers and 11.7
// TFLOP/s reloading them from group-local memory once a step). So, as src/ik2/ik2_rdna_pf.inc does for the engine it
// was written for:
//
//   - a work-group owns Q4_PFA_M = 256 weight rows of one expert and every column of its dispatch tile (up to 64, so
//     no tile pays for columns it does not hold), and a round of K is Q4_PFA_RK = 64 values - one quarter of a
//     256-value block, so a thread that owns a weight row carries the whole block in registers and makes its four
//     rounds from them: a block's bytes are read once, not once a round;
//   - every thread owns one weight row (its block in registers, its scale in a register) and stages a quarter of a
//     column, 4 threads a column: 256 threads reading the weights at once is what keeps the read queue full;
//   - the next round's x values and the next block's bytes are loaded into registers between the barrier and the
//     products, so their latency is covered by this round's products (a round's own loads are what a body without
//     that lookahead waits for);
//   - 8 waves of 32, wave w the 32 weight rows 32 w .. 32 w + 31 against every column group of the tile: two weight
//     fragments and one column fragment make two products, so a staged fragment is used twice rather than once.
//
// Numerics: F16 values, F32 sums of the matrix unit, one power-of-two scale per weight row and per column undone in
// the epilogue - the F16 body's arithmetic, class F (2e-3) against the canonical path, the same bits run to run (the
// K steps are summed in ascending order, one accumulator per lane, no reassociation). The values are the decoder's
// (gpu/q4k_amd_mma.h): IQ1_S and IQ2_XXS through a three-entry LUT of pre-converted F16 values, every other type
// through the canonical q4k_row_to_f16. CDNA parts (MFMA) and every other target run the tested F16 body through the
// same entry.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls. The code here is
// written for this engine.

#pragma once

#include "q4k_pfil.h"

#include "q4k_amd_mma.h"  // the shared matrix-unit pieces (q4p_mma, q4p_row16, q4p_row_absmax, q4p_lut3)

// the weight rows of the block, the widest column tile, the values of K in a round and the staged row stride
#define Q4_PFA_M 256
#define Q4_PFA_T 64
#define Q4_PFA_RK 64
#define Q4_PFA_STR (Q4_PFA_RK + 8)

// whether a type's 256-value block is read into registers (the low-bit routed experts); every other type decodes its
// round straight into the staged tile through q4k_row_to_f16
template <uint32_t TYPE>
constexpr bool q4_pfa_blk = TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS;
// the words of a 256-value block (IQ1_S: 50 bytes, IQ2_XXS: 66), and its bytes
template <uint32_t TYPE>
constexpr int q4_pfa_nw = TYPE == q4::T_IQ1_S ? 13 : 17;
template <uint32_t TYPE>
constexpr int q4_pfa_bb = TYPE == q4::T_IQ1_S ? 50 : 66;

// The group-local bytes of a launch: the weight tile, the column tile, the row and column scales and the column
// scales' partial maxima (four threads a column). A target without wave32 matrix units runs the F16 body of
// q4k_pf_gemm through the same entry, which needs more: the larger of the two.
inline size_t q4k_pf_mma_lds() {
    const size_t mine = (size_t) (Q4_PFA_M + Q4_PFA_T) * Q4_PFA_STR * sizeof(uint16_t) +
                        (size_t) (Q4_PFA_M + Q4_PFA_T + 4 * Q4_PFA_T) * sizeof(float);
    const size_t f16 = (size_t) 2 * 64 * (Q4_GEMM_F16_R + 2) * sizeof(uint16_t) + (size_t) (2 * 64 + Q4_GEMM_NT) * sizeof(float);
    return mine > f16 ? mine : f16;
}

// the launcher (gpu/q4g_pfil.cu; the matrix-unit body is the HIP compilation's, so no SYCL twin)
void q4g_pf_gemm_mma(q4g_stream_t s, const q4a_mm & a);

// whether the current device runs the wave32 matrix-unit body (G4's device query, gpu/q4g_gemm.cu)
bool q4g_pf_gemm_mma_supported();

#if defined(Q4_MMA_AMD_WMMA)

// A row's 256-value block kb, its bytes as words (the last word: its last two bytes)
template <uint32_t TYPE>
Q4_DEV void q4p_load_blk(const uint8_t * row, int kb, uint32_t * bw) {
    constexpr int   nv = (q4_pfa_nw<TYPE> - 1) / 4;
    const uint8_t * b  = row + (uint64_t) kb * q4_pfa_bb<TYPE>;
    Q4_UNROLL
    for (int i = 0; i < nv; ++i) {
        uint4 v;
        __builtin_memcpy(&v, b + 16 * i, 16);
        bw[4 * i + 0] = v.x;
        bw[4 * i + 1] = v.y;
        bw[4 * i + 2] = v.z;
        bw[4 * i + 3] = v.w;
    }
    bw[4 * nv] = q4d_le16(b + 16 * nv);
}

// A block's step s (0 .. 3) - its 64 values 64 s .. 64 s + 63 - as 32 words of F16 values scaled by scl, into dst
// (a round's staged row). The same values, in the same order, as q4p_row16 makes sixteen at a time.
template <uint32_t TYPE>
Q4_DEV void q4p_store_blk(const uint32_t * bw, int s, float scl, uint16_t * dst) {
    uint32_t    h[16];
    const float d = q4d_f16((uint16_t) bw[0]) * scl;
    Q4_UNROLL
    for (int sb = 0; sb < 2; ++sb) {
        if constexpr (TYPE == q4::T_IQ1_S) {  // (bytes 2 + 8 s ..: 2 x 4 grid bytes; 34 + 4 s ..: their 2 x 16 qh)
            const uint32_t qh = (bw[8 + s] >> 16) | (bw[9 + s] << 16);
            const uint32_t q  = (bw[2 * s + sb] >> 16) | (bw[2 * s + sb + 1] << 16), hh = (qh >> (16 * sb)) & 0xFFFFu;
            const float    dl = d * (float) (int) (2u * ((hh >> 12) & 7u) + 1u);
            const float    dd = (hh & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
            const uint64_t lut = q4p_lut3(dl * (-1.0f + dd), dl * (0.0f + dd), dl * (1.0f + dd));
            Q4_UNROLL
            for (int l = 0; l < 4; ++l) {
                const uint32_t n = mq::packed.ternaryPairs[(uint32_t) ((q >> (8 * l)) & 0xFFu) | (((hh >> (3 * l)) & 7u) << 8)];
                q4p_iq1_8(n, lut, h + 4 * l);
            }
        } else {  // IQ2_XXS (bytes 2 + 16 s ..: 2 x (4 grid bytes, 4 sign-and-scale bytes))
            const int      i   = 4 * s + 2 * sb;
            const uint32_t qw  = (bw[i] >> 16) | (bw[i + 1] << 16);
            const uint32_t aux = (bw[i + 1] >> 16) | (bw[i + 2] << 16);
            const float    db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
            const uint64_t lut = q4p_lut3(db * 8.0f, db * 25.0f, db * 43.0f);
            Q4_UNROLL
            for (int l = 0; l < 4; ++l) {
                q4p_iq2_8(mq::grids.twoRows256[(qw >> (8 * l)) & 0xFFu], mq::signs.evenMask[(aux >> (7 * l)) & 127u], lut, h + 4 * l);
            }
        }
        uint4 * o = (uint4 *) (dst + 32 * sb);
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            o[i] = make_uint4(h[4 * i], h[4 * i + 1], h[4 * i + 2], h[4 * i + 3]);
        }
    }
}

#endif  // Q4_MMA_AMD_WMMA

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_gemm_mma(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
#if defined(Q4_MMA_AMD_WMMA)
    static_assert(NT == Q4_GEMM_NT, "q4k_pf_gemm_mma: NT is 256");
    const int ti = it.by();  // the dispatch's tile
    if (a.tiles == nullptr || ti >= a.n_tiles) {
        return;
    }
    const int e    = (int) a.tiles[3 * ti + 0];
    const int col0 = (int) a.tiles[3 * ti + 1];
    const int ncol = (int) a.tiles[3 * ti + 2];
    if (e < 0 || a.max_experts <= 0 || e >= a.max_experts ||
        col0 < 0 || col0 >= a.T || ncol <= 0 || ncol > Q4_PFA_T ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T) {
        return;
    }
    const int       n     = a.w.n_in;
    const int       row0  = it.bx() * Q4_PFA_M;
    const int       tid   = it.tid();
    const uint8_t * base  = q4d_expert(a.w, e);
    unsigned char * p     = lds;
    uint16_t *      ws    = q4_lds_take<uint16_t>(p, (size_t) Q4_PFA_M * Q4_PFA_STR);
    uint16_t *      xs    = q4_lds_take<uint16_t>(p, (size_t) Q4_PFA_T * Q4_PFA_STR);
    float *         cs    = q4_lds_take<float>(p, Q4_PFA_T);
    float *         wr    = q4_lds_take<float>(p, Q4_PFA_M);
    float *         pt    = q4_lds_take<float>(p, 4 * Q4_PFA_T);
    const int       nstep = (ncol + 15) / 16;
    if (a.csx == nullptr) {  // the column scales: four threads a column, a power of two that brings |x| to 2^14
        const int cc = tid >> 2;  // this thread's column of the tile
        float     m  = 0.0f;
        if (cc < Q4_PFA_T && cc < ncol && col0 + cc >= 0 && col0 + cc < a.T) {
            const int32_t sl = a.cols != nullptr ? a.cols[col0 + cc] : (col0 + cc);
            const int32_t slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
            if (sl >= 0 && sl < slot_lim) {
                const float * x = a.x + (int64_t) sl * a.ldx;
                for (int k = tid & 3; k < n; k += 4) {
                    m = q4_max(m, q4_fabsf(x[k]));
                }
            }
        }
        pt[4 * cc + (tid & 3)] = m;
        q4_sync(it);
    }
    {  // the row scales (threads 0 .. Q4_PFA_M - 1) and the columns': the caller's when it passed them (the backend
       // computes them once a launch, gpu/q4g_gemm.cu's q4g_csx), else the four quarters' maxima
        if (tid < Q4_PFA_M) {
            const int r = row0 + tid;
            wr[tid]     = q4k_pow2(-q4k_f16_expo((r < a.w.n_out && base != nullptr)
                                                     ? q4p_row_absmax<TYPE>(base + (uint64_t) r * a.w.row_bytes, n)
                                                     : 0.0f));
        }
        if (tid < Q4_PFA_T) {
            cs[tid] = a.csx != nullptr
                          ? (col0 + tid < a.T ? a.csx[col0 + tid] : 1.0f)
                          : q4k_pow2(-q4k_f16_expo(q4_max(q4_max(pt[4 * tid], pt[4 * tid + 1]),
                                                          q4_max(pt[4 * tid + 2], pt[4 * tid + 3]))));
        }
    }
    // the tiles' own padding, once: the rows past n_out and the columns past the products stay zero (a launch is the
    // same bits whatever a previous one left there)
    for (int i = tid; i < Q4_PFA_T * Q4_PFA_STR; i += NT) {
        xs[i] = 0;
    }
    q4_sync(it);

    // this thread's part of a round
    const int       rw    = tid;  // the weight row it owns
    const bool      wn_ok = row0 + rw < a.w.n_out && base != nullptr;
    const uint8_t * wrow  = wn_ok ? base + (uint64_t) (row0 + rw) * a.w.row_bytes : nullptr;
    const int       cw    = tid >> 2;  // its column of the tile, and the quarter of a round it stages
    const int       ch    = tid & 3;
    const int32_t   xsl   = (cw < ncol && col0 + cw >= 0 && col0 + cw < a.T)
                                ? (a.cols != nullptr ? a.cols[col0 + cw] : (col0 + cw))
                                : -1;
    const int32_t   slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
    const bool      xn_ok    = (xsl >= 0 && xsl < slot_lim);
    const float *   xsrc  = xn_ok ? a.x + (int64_t) xsl * a.ldx + 16 * ch : nullptr;
    const int       nblk  = q4_pfa_blk<TYPE> && n % 256 == 0 ? n / 256 : 0;  // (the blocks the register path reads)
    const bool      blk   = nblk > 0 && wn_ok;
    uint32_t        bw[17];
    float           xv[16];
    if (blk) {
        q4p_load_blk<TYPE>(wrow, 0, bw);
    }
    if (xn_ok) {
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            uint4 v;
            __builtin_memcpy(&v, xsrc + 4 * i, 16);
            __builtin_memcpy(xv + 4 * i, &v, 16);
        }
    }
    const int  wv   = q4_warp_id(it);
    const int  lane = (int) q4_lane(it);
    const int  row  = lane & 15;  // this lane's row of the weight tile, column of x and column of the result
    const int  hi   = lane >> 4;  // its half of the wave
    q4_wmma_f8 acc[2][4];
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                acc[i][j][q] = 0.0f;
            }
        }
    }
    int nbx = 0;  // (the block in bw)
    for (int k0 = 0; k0 < n; k0 += Q4_PFA_RK) {
        const int nr = (n - k0 < Q4_PFA_RK) ? n - k0 : Q4_PFA_RK;
        q4_sync(it);  // the previous round's reads of the tiles are done
        {
            uint16_t * dst = ws + (size_t) rw * Q4_PFA_STR;
            if (blk) {
                q4p_store_blk<TYPE>(bw, (k0 >> 6) & 3, wr[rw], dst);
            } else if (wn_ok) {
                q4k_row_to_f16<TYPE>(wrow, k0, k0 + nr, wr[rw], dst);
                for (int k = nr; k < Q4_PFA_RK; ++k) {
                    dst[k] = 0;
                }
            }
        }
        if (xn_ok) {
            uint16_t *  dst = xs + (size_t) cw * Q4_PFA_STR + 16 * ch;
            const float sv  = cs[cw];
            Q4_UNROLL
            for (int i = 0; i < 16; ++i) {
                dst[i] = q4_f32_to_f16(xv[i] * sv);
            }
        }
        q4_sync(it);
        if (k0 + Q4_PFA_RK < n) {  // the next round's bytes in flight under this one's products
            if (blk && ((k0 >> 6) & 3) == 3 && ++nbx < nblk) {
                q4p_load_blk<TYPE>(wrow, nbx, bw);
            }
            if (xn_ok) {  // this thread's quarter of the next round
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    uint4 v;
                    __builtin_memcpy(&v, xsrc + k0 + Q4_PFA_RK + 4 * i, 16);
                    __builtin_memcpy(xv + 4 * i, &v, 16);
                }
            }
        }
        Q4_UNROLL
        for (int kk = 0; kk < 4; ++kk) {  // (unrolled and guarded: a runtime index would spill the accumulators)
            const q4_wmma_frag af0 = q4p_frag_str(ws, 32 * wv + row, Q4_PFA_STR, 16 * kk, hi);
            const q4_wmma_frag af1 = q4p_frag_str(ws, 32 * wv + 16 + row, Q4_PFA_STR, 16 * kk, hi);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                if (j >= nstep) {
                    continue;
                }
                const q4_wmma_frag bf = q4p_frag_str(xs, 16 * j + row, Q4_PFA_STR, 16 * kk, hi);
                acc[0][j]             = q4p_mma_fast(af0, bf, acc[0][j]);
                acc[1][j]             = q4p_mma_fast(af1, bf, acc[1][j]);
            }
        }
    }
    // the epilogue, in the accumulator's own layout: register i of lane l is D[dr(i)][col l % 16]
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            if (j >= nstep) {
                continue;
            }
            const int c = 16 * j + row;
            if (c >= ncol || col0 + c >= a.T) {
                continue;
            }
            Q4_UNROLL
            for (int q = 0; q < 8; ++q) {
                const int gr = 32 * wv + 16 * i + q4p_mma_row(q, hi);
                const int r  = row0 + gr;
                if (r < a.w.n_out && base != nullptr) {
                    q4k_mm_store<TYPE>(a, r, col0 + c, acc[i][j][q] * (1.0f / cs[c]) * (1.0f / wr[gr]));
                }
            }
        }
    }
#else
    q4k_pf_gemm<NT, TYPE>(it, lds, a);  // no matrix units for wave32 RDNA on this target: the tested F16 body
#endif
}
