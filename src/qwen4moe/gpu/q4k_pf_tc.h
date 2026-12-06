// Project Maya - qwen4moe
//
// gpu/q4k_pf_tc.h - grouped MoE Tensor Core WMMA kernel for batched prompt reading on NVIDIA sm_70+.
//
// Design:
//   Stage 1: pre-convert the grouped input X[a.T, n_in] ONCE via q4k_tc_x_to_f16<256, false> into X_f16 + inv_cs.
//   Stage 2: q4k_pf_tc_wmma<256, TYPE> runs one 256-thread (8-warp) CTA per (128-row weight block, dispatch tile):
//     - Computes per-row power-of-two weight scales wr[128] without reading full quantized rows twice (reading only
//       the 2-byte superblock scales for IQ1_S / IQ2_XXS / IQ1_M / IQ2_XS, and 1.0f for F16).
//     - Streams BK = 64 K-slices into SMEM: 2 threads per weight row decode 32 values straight into smA (3-entry
//       preconverted F16 LUT for IQ1_S / IQ1_M), while all 256 threads gather 64 columns of X_f16 into smB via
//       coalesced 128-bit uint4 loads.
//     - Computes 128 x 64 x 64 products on WMMA 16x16x16 Tensor Cores (4x2 warp grid, 2x2 frags/warp, 28.5 KiB SMEM
//       -> 3 CTAs/SM on V100) and stores through q4k_tc_store.

#pragma once

#include "q4k_gemm_tc.h"

#define Q4_PFTC_NT 256
#define Q4_PFTC_BM 128
#define Q4_PFTC_BN 64
#define Q4_PFTC_BK 64
#define Q4_PFTC_STR 72  // 64 + 8 halfs = 144 bytes (16-byte aligned, bank-conflict-free for WMMA)

struct q4a_pf_tc {
    q4a_mm           mm;
    const uint16_t * x16;
    const float *    inv_cs;
    int32_t          ldk;
    int32_t          is_f8;
};

constexpr size_t q4k_pf_tc_lds() {
    return (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * (size_t) Q4_PFTC_STR * sizeof(uint16_t) +
           (size_t) (2 * Q4_PFTC_BM + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

// Fast upper-bound absmax for low-bit 256-value superblock types (reads only the 2-byte/8-byte superblock scale
// headers, never touching the grid/sign payload in pass 1).
template <uint32_t TYPE>
Q4_DEV float q4k_pftc_fast_bound(const uint8_t * row, int n) {
    if constexpr (TYPE == q4::T_IQ1_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 50))));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 66))));
        }
        return dm * 32.0f;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * bp = row + (uint64_t) b * 56;
            const uint32_t  s0 = q4d_le16(bp + 48);
            const uint32_t  s1 = q4d_le16(bp + 50);
            const uint32_t  s2 = q4d_le16(bp + 52);
            const uint32_t  s3 = q4d_le16(bp + 54);
            const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            dm                 = q4_max(dm, q4_fabsf(d));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = 0; b < nb; ++b) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 74))));
        }
        return dm * 32.0f;
    } else {
        return 0.0f;
    }
}

template <uint32_t TYPE>
constexpr bool q4k_pftc_has_fast_bound =
    TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XS;

// Decode 32 weights of row starting at element k0 (a multiple of 32) straight into dst[0..31] as F16 scaled by s.
template <uint32_t TYPE>
Q4_DEV void q4k_pftc_decode32(const uint8_t * row, int k0, int n, float s, uint16_t * dst) {
    if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b     = row + (uint64_t) (k0 >> 8) * 50;
        const int       ib    = (k0 >> 5) & 7;
        const float     d     = q4d_f16(q4d_le16(b));
        const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
        const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u) * s;
        const float     delta = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint16_t  lut[3] = {
            q4_f32_to_f16(dl * (-1.0f + delta)),
            q4_f32_to_f16(dl * delta),
            q4_f32_to_f16(dl * (1.0f + delta)),
        };
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx  = (uint32_t) b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = iq1s_grid_gpu[idx];
            dst[8 * l + 0]      = lut[grid & 3u];
            dst[8 * l + 1]      = lut[(grid >> 8) & 3u];
            dst[8 * l + 2]      = lut[(grid >> 16) & 3u];
            dst[8 * l + 3]      = lut[(grid >> 24) & 3u];
            dst[8 * l + 4]      = lut[(grid >> 4) & 3u];
            dst[8 * l + 5]      = lut[(grid >> 12) & 3u];
            dst[8 * l + 6]      = lut[(grid >> 20) & 3u];
            dst[8 * l + 7]      = lut[(grid >> 28) & 3u];
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b   = row + (uint64_t) (k0 >> 8) * 66;
        const int       ib  = (k0 >> 5) & 7;
        const float     d   = q4d_f16(q4d_le16(b));
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = q4d_le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f * s;
        Q4_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = iq2xxs_grid[g[l]];
            const uint32_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                dst[8 * l + j] = q4_f32_to_f16(db * q4d_byte(grid, j) * q4d_sign(signs, j));
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b  = row + (uint64_t) (k0 >> 8) * 56;
        const int       ib = (k0 >> 5) & 7;
        const uint32_t  s0 = q4d_le16(b + 48);
        const uint32_t  s1 = q4d_le16(b + 50);
        const uint32_t  s2 = q4d_le16(b + 52);
        const uint32_t  s3 = q4d_le16(b + 54);
        const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const uint32_t  sw = q4d_le16(b + 48 + 2 * (ib >> 1));
        Q4_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int   sh = 6 * (ib & 1) + 3 * r;
            const float dl = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u) * s;
            Q4_UNROLL
            for (int kk = 0; kk < 2; ++kk) {
                const int      l     = 2 * r + kk;
                const uint32_t hq    = b[32 + 2 * ib + r];
                const uint32_t idx   = (uint32_t) b[4 * ib + l] | (((l & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
                const float    delta = (hq & ((l & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -IQ1M_DELTA : IQ1M_DELTA;
                const uint16_t lut[3] = {
                    q4_f32_to_f16(dl * (-1.0f + delta)),
                    q4_f32_to_f16(dl * delta),
                    q4_f32_to_f16(dl * (1.0f + delta)),
                };
                const uint32_t grid = iq1s_grid_gpu[idx];
                dst[8 * l + 0]      = lut[grid & 3u];
                dst[8 * l + 1]      = lut[(grid >> 8) & 3u];
                dst[8 * l + 2]      = lut[(grid >> 16) & 3u];
                dst[8 * l + 3]      = lut[(grid >> 24) & 3u];
                dst[8 * l + 4]      = lut[(grid >> 4) & 3u];
                dst[8 * l + 5]      = lut[(grid >> 12) & 3u];
                dst[8 * l + 6]      = lut[(grid >> 20) & 3u];
                dst[8 * l + 7]      = lut[(grid >> 28) & 3u];
            }
        }
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint8_t * b  = row + (uint64_t) (k0 >> 8) * 74;
        const int       ib = (k0 >> 5) & 7;
        const float     d  = q4d_f16(q4d_le16(b));
        Q4_UNROLL
        for (int r = 0; r < 2; ++r) {
            const uint32_t sc = ((uint32_t) b[66 + ib] >> (4 * r)) & 15u;
            const float    db = d * (0.5f + (float) sc) * 0.25f * s;
            Q4_UNROLL
            for (int kk = 0; kk < 2; ++kk) {
                const int      l     = 2 * r + kk;
                const uint32_t q     = q4d_le16(b + 2 + 2 * (4 * ib + l));
                const uint64_t grid  = iq2xs_grid[q & 511u];
                const uint32_t signs = ksigns_iq2xs[q >> 9];
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    dst[8 * l + j] = q4_f32_to_f16(db * q4d_byte(grid, j) * q4d_sign(signs, j));
                }
            }
        }
        return;
    } else {
        const int k1 = (k0 + 32 < n) ? (k0 + 32) : n;
        if (k0 < k1) {
            q4k_row_to_f16<TYPE>(row, k0, k1, s, dst);
        }
        for (int j = (k1 > k0 ? k1 - k0 : 0); j < 32; ++j) {
            dst[j] = 0;
        }
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_wmma(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == Q4_PFTC_NT, "q4k_pf_tc_wmma: NT is 256");
    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > Q4_PFTC_BN) {
        return;
    }

    namespace wm          = nvcuda::wmma;
    constexpr int WN      = 2;
    constexpr int M_FRAGS = 2;  // 128 / (4 * 16)
    constexpr int N_FRAGS = 2;  // 64 / (2 * 16)

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * Q4_PFTC_BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);

    unsigned char * p        = lds;
    uint16_t *      smA      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BM * Q4_PFTC_STR);
    uint16_t *      smB      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BN * Q4_PFTC_STR);
    float *         wr       = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_wr   = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_cs_c = q4_lds_take<float>(p, Q4_PFTC_BN);
    int32_t *       slot_c   = q4_lds_take<int32_t>(p, Q4_PFTC_BN);

    if (tid < Q4_PFTC_BN) {
        const int     t  = col0 + tid;
        const int32_t sl = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        slot_c[tid]      = sl;
        inv_cs_c[tid]    = sl >= 0 ? a.inv_cs[sl] : 1.0f;
    }

    // Per-row power-of-two weight scales wr[0..127] and inv_wr[0..127]
    if constexpr (TYPE == q4::T_F16) {
        if (tid < Q4_PFTC_BM) {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    } else if constexpr (q4k_pftc_has_fast_bound<TYPE>) {
        if (tid < Q4_PFTC_BM) {
            const int r = row0 + tid;
            float     m = 0.0f;
            if (r < a.mm.w.n_out && base != nullptr) {
                m = q4k_pftc_fast_bound<TYPE>(base + (uint64_t) r * a.mm.w.row_bytes, n);
            }
            const int expo = q4k_f16_expo(m);
            wr[tid]        = q4k_pow2(-expo);
            inv_wr[tid]    = q4k_pow2(expo);
        }
    } else {
        // Generic: 2 threads per row compute half-row max via q4_shfl_xor
        const int rl = tid >> 1;
        const int h  = tid & 1;
        const int r  = row0 + rl;
        float     m  = 0.0f;
        if (r < a.mm.w.n_out && base != nullptr) {
            const uint8_t * wrow = base + (uint64_t) r * a.mm.w.row_bytes;
            m = q4_max(q4k_row_absmax4<TYPE>(wrow, n, h), q4k_row_absmax4<TYPE>(wrow, n, h + 2));
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (h == 0) {
            const int expo = q4k_f16_expo(q4_max(m, m_other));
            wr[rl]         = q4k_pow2(-expo);
            inv_wr[rl]     = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::fill_fragment(acc[mi][ni], 0.0f);
        }
    }

    const int   rl_load = tid >> 1;         // 0..127 weight row
    const int   hf_load = tid & 1;          // 0..1 (32-element half of BK = 64)
    const bool  w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float w_sc    = wr[rl_load];

    const int   c_load = tid >> 3;          // 0..31 (2 cols per thread: c_load and c_load + 32)
    const int   k_vec  = (tid & 7) * 8;     // 0, 8, 16, 24, 32, 40, 48, 56
    const int32_t sl0  = slot_c[c_load];
    const int32_t sl1  = slot_c[c_load + 32];
    const uint4 zero4  = make_uint4(0u, 0u, 0u, 0u);

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        // Stage smA: 128 rows x 64 K
        uint16_t * dstA = smA + (size_t) rl_load * Q4_PFTC_STR + hf_load * 32;
        if (w_ok && k0 + hf_load * 32 < n) {
            q4k_pftc_decode32<TYPE>(wrow, k0 + hf_load * 32, n, w_sc, dstA);
        } else {
            uint4 * d4 = reinterpret_cast<uint4 *>(dstA);
            d4[0]      = zero4;
            d4[1]      = zero4;
            d4[2]      = zero4;
            d4[3]      = zero4;
        }

        // Stage smB: 64 cols x 64 K (coalesced 128-bit loads from pre-converted X_f16)
        *reinterpret_cast<uint4 *>(smB + (size_t) c_load * Q4_PFTC_STR + k_vec) =
            (sl0 >= 0 && k0 + k_vec < ldk)
                ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl0 * ldk + k0 + k_vec)
                : zero4;
        *reinterpret_cast<uint4 *>(smB + (size_t) (c_load + 32) * Q4_PFTC_STR + k_vec) =
            (sl1 >= 0 && k0 + k_vec < ldk)
                ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl1 * ldk + k0 + k_vec)
                : zero4;

        q4_sync(it);

        if (c_warp < ncol) {
            Q4_UNROLL
            for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af[M_FRAGS];
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf[N_FRAGS];
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    wm::load_matrix_sync(
                        af[mi], reinterpret_cast<const __half *>(smA + (size_t) (r_warp + mi * 16) * Q4_PFTC_STR + ks),
                        Q4_PFTC_STR);
                }
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    wm::load_matrix_sync(
                        bf[ni], reinterpret_cast<const __half *>(smB + (size_t) (c_warp + ni * 16) * Q4_PFTC_STR + ks),
                        Q4_PFTC_STR);
                }
                Q4_UNROLL
                for (int mi = 0; mi < M_FRAGS; ++mi) {
                    Q4_UNROLL
                    for (int ni = 0; ni < N_FRAGS; ++ni) {
                        wm::mma_sync(acc[mi][ni], af[mi], bf[ni], acc[mi][ni]);
                    }
                }
            }
        }

        q4_sync(it);
    }

    // Epilogue: reuse smA (18 KiB >= 8 warps * 256 floats * 4B = 8 KiB)
    float *    wbuf  = reinterpret_cast<float *>(smA) + (size_t) wrp * 256;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            wm::store_matrix_sync(wbuf, acc[mi][ni], 16, wm::mem_col_major);
            q4_sync(it);
            const int rb = r_warp + mi * 16;
            const int cb = c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int c  = cb + (o >> 4);
                if (row0 + rl < a.mm.w.n_out && c < ncol && slot_c[c] >= 0) {
                    const float v = wbuf[o] * inv_wr[rl] * inv_cs_c[c];
                    q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    static_assert(NT == Q4_PFTC_NT, "q4k_pf_tc_wmma: NT is 256");
    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > Q4_PFTC_BN) {
        return;
    }

    constexpr int WN      = 2;
    constexpr int M_FRAGS = 2;  // 128 / (4 * 16)
    constexpr int N_FRAGS = 2;  // 64 / (2 * 16)

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = (int) q4_lane(it);
    const int       row  = lane & 15;
    const int       hi   = lane >> 4;
    const int       row0 = it.bx() * Q4_PFTC_BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);

    unsigned char * p        = lds;
    uint16_t *      smA      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BM * Q4_PFTC_STR);
    uint16_t *      smB      = q4_lds_take<uint16_t>(p, (size_t) Q4_PFTC_BN * Q4_PFTC_STR);
    float *         wr       = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_wr   = q4_lds_take<float>(p, Q4_PFTC_BM);
    float *         inv_cs_c = q4_lds_take<float>(p, Q4_PFTC_BN);
    int32_t *       slot_c   = q4_lds_take<int32_t>(p, Q4_PFTC_BN);

    if (tid < Q4_PFTC_BN) {
        const int     t  = col0 + tid;
        const int32_t sl = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        slot_c[tid]      = sl;
        inv_cs_c[tid]    = sl >= 0 ? a.inv_cs[sl] : 1.0f;
    }

    if constexpr (TYPE == q4::T_F16) {
        if (tid < Q4_PFTC_BM) {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    } else if constexpr (q4k_pftc_has_fast_bound<TYPE>) {
        if (tid < Q4_PFTC_BM) {
            const int r = row0 + tid;
            float     m = 0.0f;
            if (r < a.mm.w.n_out && base != nullptr) {
                m = q4k_pftc_fast_bound<TYPE>(base + (uint64_t) r * a.mm.w.row_bytes, n);
            }
            const int expo = q4k_f16_expo(m);
            wr[tid]        = q4k_pow2(-expo);
            inv_wr[tid]    = q4k_pow2(expo);
        }
    } else {
        const int rl = tid >> 1;
        const int h  = tid & 1;
        const int r  = row0 + rl;
        float     m  = 0.0f;
        if (r < a.mm.w.n_out && base != nullptr) {
            const uint8_t * wrow = base + (uint64_t) r * a.mm.w.row_bytes;
            m = q4_max(q4k_row_absmax4<TYPE>(wrow, n, h), q4k_row_absmax4<TYPE>(wrow, n, h + 2));
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (h == 0) {
            const int expo = q4k_f16_expo(q4_max(m, m_other));
            wr[rl]         = q4k_pow2(-expo);
            inv_wr[rl]     = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    q4_wmma_f8 acc[M_FRAGS][N_FRAGS];
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            acc[mi][ni] = q4_wmma_f8{};
        }
    }

    const int       rl_load = tid >> 1;
    const int       hf_load = tid & 1;
    const bool      w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float     w_sc    = wr[rl_load];

    const int     c_load = tid >> 3;
    const int     k_vec  = (tid & 7) * 8;
    const int32_t sl0   = slot_c[c_load];
    const int32_t sl1   = slot_c[c_load + 32];
    const q4_v4u  zero4 = {0u, 0u, 0u, 0u};

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    q4_v4u xb0 = (sl0 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) sl0 * ldk + k_vec) : zero4;
    q4_v4u xb1 = (sl1 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) sl1 * ldk + k_vec) : zero4;

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        uint16_t * dstA = smA + (size_t) rl_load * Q4_PFTC_STR + hf_load * 32;
        if (w_ok && k0 + hf_load * 32 < n) {
            if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS) {
                q4p_row16<TYPE>(wrow, k0 + hf_load * 32, 16, w_sc, dstA);
                q4p_row16<TYPE>(wrow, k0 + hf_load * 32 + 16, 16, w_sc, dstA + 16);
            } else {
                q4k_pftc_decode32<TYPE>(wrow, k0 + hf_load * 32, n, w_sc, dstA);
            }
        } else {
            q4_v4u * d4 = reinterpret_cast<q4_v4u *>(dstA);
            d4[0] = zero4;
            d4[1] = zero4;
            d4[2] = zero4;
            d4[3] = zero4;
        }
        *reinterpret_cast<q4_v4u *>(smB + (size_t) c_load * Q4_PFTC_STR + k_vec)        = xb0;
        *reinterpret_cast<q4_v4u *>(smB + (size_t) (c_load + 32) * Q4_PFTC_STR + k_vec) = xb1;
        q4_sync(it);

        const int kn = k0 + Q4_PFTC_BK;
        if (kn < n) {
            xb0 = (sl0 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) sl0 * ldk + kn + k_vec)
                      : zero4;
            xb1 = (sl1 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) sl1 * ldk + kn + k_vec)
                      : zero4;
        }

        if (c_warp < ncol) {
            Q4_UNROLL
            for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
                const q4_wmma_h16 af0 = q4p_frag(smA + (size_t) (r_warp + row) * Q4_PFTC_STR + ks);
                const q4_wmma_h16 af1 = q4p_frag(smA + (size_t) (r_warp + 16 + row) * Q4_PFTC_STR + ks);
                Q4_UNROLL
                for (int ni = 0; ni < N_FRAGS; ++ni) {
                    const q4_wmma_h16 bf = q4p_frag(smB + (size_t) (c_warp + ni * 16 + row) * Q4_PFTC_STR + ks);
                    acc[0][ni]           = q4p_mma(af0, bf, acc[0][ni], hi);
                    acc[1][ni]           = q4p_mma(af1, bf, acc[1][ni], hi);
                }
            }
        }
        q4_sync(it);
    }

    float *    wbuf  = reinterpret_cast<float *>(smA) + (size_t) wrp * (16u * 17u);
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int mi = 0; mi < M_FRAGS; ++mi) {
        Q4_UNROLL
        for (int ni = 0; ni < N_FRAGS; ++ni) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                wbuf[row * 17 + q4p_mma_row(i, hi)] = acc[mi][ni][i];
            }
            q4_sync(it);
            const int rb = r_warp + mi * 16;
            const int cb = c_warp + ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = rb + (o & 15);
                const int c  = cb + (o >> 4);
                if (row0 + rl < a.mm.w.n_out && c < ncol && slot_c[c] >= 0) {
                    const float v = wbuf[(o >> 4) * 17 + (o & 15)] * inv_wr[rl] * inv_cs_c[c];
                    q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                }
            }
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

#if !defined(Q4_GPU_SYCL)
bool q4g_pf_tc_supported();
void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b);
void q4g_pf_tc_check();
#endif
