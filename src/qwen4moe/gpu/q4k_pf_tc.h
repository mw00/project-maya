// Project Maya - qwen4moe
//
// gpu/q4k_pf_tc.h - grouped MoE Tensor Core kernel for batched prompt reading on NVIDIA sm_70+ (with an Ampere+
// sm_80+ cp.async + ldmatrix + mma.sync.m16n8k16 pipeline) and AMD RDNA WMMA.
//
// Design (Ampere sm_80+):
//   Stage 1: q4k_pftc_x_to_f16<256> converts grouped input X[a.T, n_in] -> X_f16[a.T, ldk] + inv_cs[a.T] using
//            vectorized 128-bit loads and packed half2 stores (no SMEM sync for n_in <= 512).
//   Stage 2: q4k_pf_tc_ampere<256, 128, TYPE> runs one 256-thread (8-warp) CTA per (128-row weight block, tile):
//     - Computes per-row power-of-two weight scales wr[128] and inv_wr[128] reading only quant block headers (no
//       redundant pass decoding full weight payloads).
//     - Double-buffered BK = 32 pipeline (25.5 KiB SMEM -> 3 CTAs/SM):
//       * Asynchronous cp.async.cg.shared.global 16-byte loads for X_f16 into bank-conflict-free XOR-swizzled smX.
//       * Raw weight block prefetch into registers overlapped with mma.sync.aligned.m16n8k16, then vectorized
//         half2 conversion and 128-bit stores into XOR-swizzled smW.
//       * All 8 warps split the 128 weight rows (16 rows/warp, MR = 2) and iterate over active token columns
//         (MT = ceil(ncol / 16) <= 4), eliminating warp idleness on partial/small tiles.
//     - Direct register-to-global epilogue (float2 stores when aligned) with zero SMEM bounce or extra barriers.

#pragma once

#include "q4k_gemm_tc.h"

#define Q4_PFTC_NT 256
#define Q4_PFTC_BM 128
#define Q4_PFTC_BN 64
#define Q4_PFTC_BK 64
#define Q4_PFTC_STR 72  // 64 + 8 halfs = 144 bytes (16-byte aligned, bank-conflict-free for WMMA)

#define Q4_PFTC_A_BM 128
#define Q4_PFTC_A_BN 64
#define Q4_PFTC_A_BK 32
#define Q4_PFTC_A_STAGES 2
#define Q4_PFTC_V_STR 40  // 32 + 8 halfs = 80 bytes (16-byte aligned, bank-conflict-free for Volta WMMA)

struct q4a_pf_tc {
    q4a_mm           mm;
    const uint16_t * x16;
    const float *    inv_cs;
    int32_t          ldk;
    int32_t          is_f8;
    int32_t          x_div       = 1;  // >1: x16/inv_cs are indexed by slot / x_div (un-duplicated B_CUR[T, n_in])
    int32_t          fuse_swiglu = 0;  // !=0: y[sl, r] = silu(y[sl, r]) * v (fuses up + SwiGLU in place)
};

constexpr size_t q4k_pf_tc_lds() {
    return (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * (size_t) Q4_PFTC_STR * sizeof(uint16_t) +
           (size_t) (2 * Q4_PFTC_BM + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

constexpr size_t q4k_pf_tc_amd_lds() {
    return (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * (size_t) Q4_PFTC_BK * sizeof(uint16_t) +
           (size_t) (2 * Q4_PFTC_BM + Q4_PFTC_BN) * sizeof(float) + (size_t) Q4_PFTC_BN * sizeof(int32_t);
}

template <uint32_t TYPE>
constexpr size_t q4k_pf_tc_ampere_grid_bytes() {
    if constexpr (TYPE == q4::T_IQ4_XS) {
        return 16 * sizeof(float);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        return 256 * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        return 512 * sizeof(uint32_t);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        return 256 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        return 512 * sizeof(uint64_t);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        return 1024 * sizeof(uint64_t);
    } else {
        return 0;
    }
}

template <int BM, uint32_t TYPE>
constexpr size_t q4k_pf_tc_ampere_lds() {
    return (size_t) Q4_PFTC_A_STAGES * (size_t) (BM + Q4_PFTC_A_BN) * (size_t) Q4_PFTC_A_BK * sizeof(uint16_t) +
           (size_t) (BM + Q4_PFTC_A_BN) * sizeof(float) + (size_t) Q4_PFTC_A_BN * sizeof(int32_t) +
           q4k_pf_tc_ampere_grid_bytes<TYPE>();
}

template <int NT, int BM, uint32_t TYPE>
constexpr size_t q4k_pf_tc_volta_lds() {
    constexpr size_t pipe =
        (size_t) Q4_PFTC_A_STAGES * (size_t) (BM + Q4_PFTC_A_BN) * (size_t) Q4_PFTC_V_STR * sizeof(uint16_t);
    constexpr size_t epi  = (size_t) (NT / 32) * 4u * 256u * sizeof(float);
    constexpr size_t main = pipe > epi ? pipe : epi;
    return main + (size_t) (BM + Q4_PFTC_A_BN) * sizeof(float) + (size_t) Q4_PFTC_A_BN * sizeof(int32_t) +
           q4k_pf_tc_ampere_grid_bytes<TYPE>();
}

// Fast block-header absmax bound for a subset of blocks (lane hf of 2 threads per row, stride 2).
// Exact upper bounds derived from ggml-common lattice/quant limits so weights never overflow FP16.
template <uint32_t TYPE>
Q4_DEV float q4k_pftc_fast_bound_half(const uint8_t * row, int n, int hf) {
    if constexpr (TYPE == q4::T_F16 || TYPE == q4::T_BF16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4) {
        (void) row;
        (void) n;
        (void) hf;
        return 0.0f;
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 50))));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * 56;
            const uint32_t  s0 = q4d_le16(bp + 48);
            const uint32_t  s1 = q4d_le16(bp + 50);
            const uint32_t  s2 = q4d_le16(bp + 52);
            const uint32_t  s3 = q4d_le16(bp + 54);
            const float     d  = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
            dm                 = q4_max(dm, q4_fabsf(d));
        }
        return dm * 17.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 66))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 74))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 82))));
        }
        return dm * 167.0f;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 98))));
        }
        return dm * 481.0f;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 110))));
        }
        return dm * 465.0f;
    } else if constexpr (TYPE == q4::T_IQ4_XS) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 136))));
        }
        return dm * 4064.0f;
    } else if constexpr (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT  = (TYPE == q4::T_Q4_K) ? 945.0f : 1953.0f;
        const int       nb    = n >> 8;
        float           dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * BYTES;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 2))));
        }
        return dm * MULT + mm * 63.0f;
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 210 + 208))));
        }
        return dm * 4096.0f;
    } else if constexpr (TYPE == q4::T_Q2_K) {
        const int nb = n >> 8;
        float     dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * 84;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp + 80))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 82))));
        }
        return dm * 45.0f + mm * 15.0f;
    } else if constexpr (TYPE == q4::T_Q3_K) {
        const int nb = n >> 8;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * 110 + 108))));
        }
        return dm * 128.0f;
    } else if constexpr (TYPE == q4::T_Q8_0 || TYPE == q4::T_Q4_0 || TYPE == q4::T_Q5_0 || TYPE == q4::T_IQ4_NL) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT =
            (TYPE == q4::T_Q8_0) ? 128.0f : (TYPE == q4::T_Q4_0) ? 8.0f : (TYPE == q4::T_Q5_0) ? 16.0f : 127.0f;
        const int nb = n >> 5;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(row + (uint64_t) b * BYTES))));
        }
        return dm * MULT;
    } else if constexpr (TYPE == q4::T_Q4_1 || TYPE == q4::T_Q5_1) {
        constexpr int   BYTES = q4d<TYPE>::BYTES;
        constexpr float MULT  = (TYPE == q4::T_Q4_1) ? 15.0f : 31.0f;
        const int       nb    = n >> 5;
        float           dm = 0.0f, mm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            const uint8_t * bp = row + (uint64_t) b * BYTES;
            dm                 = q4_max(dm, q4_fabsf(q4d_f16(q4d_le16(bp))));
            mm                 = q4_max(mm, q4_fabsf(q4d_f16(q4d_le16(bp + 2))));
        }
        return dm * MULT + mm;
    } else if constexpr (TYPE == q4::T_MXFP4) {
        const int nb = n >> 5;
        float     dm = 0.0f;
        for (int b = hf; b < nb; b += 2) {
            dm = q4_max(dm, q4_fabsf(q4d_e8m0_half(row[(uint64_t) b * 17])));
        }
        return dm * 12.0f;
    } else if constexpr (TYPE == q4::T_BF16) {
        if ((((uintptr_t) row & 15u) == 0u) && ((n & 7) == 0)) {
            const int n8 = n >> 3;
            float     dm = 0.0f;
            for (int b = hf; b < n8; b += 2) {
                const uint4 u = *reinterpret_cast<const uint4 *>(row + (uint64_t) b * 16);
                auto bmax = [](uint32_t w) {
                    const float a = q4_fabsf(q4_as_f32((w & 0xffffu) << 16));
                    const float c = q4_fabsf(q4_as_f32(w & 0xffff0000u));
                    return q4_max(a, c);
                };
                dm = q4_max(dm, q4_max(q4_max(bmax(u.x), bmax(u.y)), q4_max(bmax(u.z), bmax(u.w))));
            }
            return dm;
        }
        return q4_max(q4k_row_absmax4<TYPE>(row, n, hf), q4k_row_absmax4<TYPE>(row, n, hf + 2));
    } else {
        return q4_max(q4k_row_absmax4<TYPE>(row, n, hf), q4k_row_absmax4<TYPE>(row, n, hf + 2));
    }
}

// Fast upper-bound absmax for low-bit 256-value superblock types (used by sm_70 / AMD WMMA paths).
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
        return dm * 167.0f;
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
        return dm * 167.0f;
    } else {
        return 0.0f;
    }
}

template <uint32_t TYPE>
constexpr bool q4k_pftc_has_fast_bound =
    TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XS;

// ----------------------------------------------------------------------------------------------------------------
// Stage 1: fast X[a.T, n_in] -> X_f16[a.T, ldk] + inv_cs[a.T]

#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
Q4_DEV void q4k_pftc_store4_f16(uint16_t * dst, int k, bool d8, float x0, float x1, float x2, float x3, int expo,
                                float sc) {
    const float f0 = expo != 0 ? x0 * sc : x0;
    const float f1 = expo != 0 ? x1 * sc : x1;
    const float f2 = expo != 0 ? x2 * sc : x2;
    const float f3 = expo != 0 ? x3 * sc : x3;
#    if defined(Q4_GPU_CUDA)
    const __half2 h0 = __float22half2_rn(make_float2(f0, f1));
    const __half2 h1 = __float22half2_rn(make_float2(f2, f3));
    uint32_t      u0, u1;
    std::memcpy(&u0, &h0, 4);
    std::memcpy(&u1, &h1, 4);
#    elif defined(Q4_GPU_HIP)
    typedef _Float16 q4_pftc_h2 __attribute__((ext_vector_type(2)));
    const uint32_t u0 = __builtin_bit_cast(uint32_t, q4_pftc_h2{(_Float16) f0, (_Float16) f1});
    const uint32_t u1 = __builtin_bit_cast(uint32_t, q4_pftc_h2{(_Float16) f2, (_Float16) f3});
#    endif
    if (d8) {
#    if defined(Q4_GPU_HIP)
        *reinterpret_cast<q4_v2u *>(dst + k) = q4_v2u{u0, u1};
#    else
        *reinterpret_cast<uint2 *>(dst + k) = make_uint2(u0, u1);
#    endif
    } else {
        dst[k + 0] = (uint16_t) (u0 & 0xffffu);
        dst[k + 1] = (uint16_t) (u0 >> 16);
        dst[k + 2] = (uint16_t) (u1 & 0xffffu);
        dst[k + 3] = (uint16_t) (u1 >> 16);
    }
}
#endif

// n_in <= 512: 32 threads (1 warp) per token, 8 tokens/CTA, 4 float4s/thread -> 0 SMEM, 0 sync, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_512(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_512: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 512 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int g = tid >> 5;
        const int l = tid & 31;
        const int t = it.bx() * 8 + g;
        if (t >= a.T) {
            return;
        }
        const float * src = a.x + (int64_t) t * a.ldx;
        uint16_t *    dst = a.x16 + (int64_t) t * ldk;
        const bool    a16 = (((uintptr_t) src & 15u) == 0u);
        float         rv[4][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = l * 4 + i * 128;
            if (k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16  = q4_max16(it, m);
        const float amax = q4_max(m16, q4_shfl_xor(it, m16, 16));
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (l == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        const bool d8 = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = l * 4 + i * 128;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + l; k < ldk; k += 32) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// 512 < n_in <= 2048: 128 threads/token, 2 tokens/CTA, 4 float4s/thread -> 16 regs, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_2048(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_2048: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 2048 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int     g    = tid >> 7;
        const int     lt   = tid & 127;
        const int     t    = it.bx() * 2 + g;
        float *       sm   = q4_lds_take<float>(lds, 16);
        const bool    live = (t < a.T);
        const float * src  = live ? (a.x + (int64_t) t * a.ldx) : a.x;
        const bool    a16  = (((uintptr_t) src & 15u) == 0u);
        float         rv[4][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = lt * 4 + i * 512;
            if (live && k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16 = q4_max16(it, m);
        if ((tid & 15) == 0) {
            sm[tid >> 4] = m16;
        }
        q4_sync(it);
        if (!live) {
            return;
        }
        const int   sb   = 8 * g;
        const float lo   = q4_max(q4_max(sm[sb + 0], sm[sb + 1]), q4_max(sm[sb + 2], sm[sb + 3]));
        const float hi   = q4_max(q4_max(sm[sb + 4], sm[sb + 5]), q4_max(sm[sb + 6], sm[sb + 7]));
        const float amax = q4_max(lo, hi);
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (lt == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint16_t * dst = a.x16 + (int64_t) t * ldk;
        const bool d8  = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            const int k = lt * 4 + i * 512;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + lt; k < ldk; k += 128) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// 2048 < n_in <= 8192: 256 threads/token, 1 token/CTA, 8 float4s/thread -> 32 regs, 0 stack frame.
template <int NT>
Q4_DEV void q4k_pftc_x_8192(const q4_item & it, unsigned char * lds, const q4a_tc_x & a) {
    static_assert(NT == Q4_TC_NT, "q4k_pftc_x_8192: NT is 256");
#if (defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)) || (defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__))
    const int tid = it.tid();
    const int n   = a.n_in;
    const int ldk = a.ldk;
    if (n <= 8192 && (n & 7) == 0 && (ldk & 7) == 0) {
        const int t = it.bx();
        if (t >= a.T) {
            return;
        }
        float *       sm  = q4_lds_take<float>(lds, 16);
        const float * src = a.x + (int64_t) t * a.ldx;
        const bool    a16 = (((uintptr_t) src & 15u) == 0u);
        float         rv[8][4];
        float         m = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int k = tid * 4 + i * 1024;
            if (k < n) {
                float v0, v1, v2, v3;
                if (a16) {
                    const q4f_w4 u = q4f_ld16(src + k);
                    v0             = q4_as_f32(u.v[0]);
                    v1             = q4_as_f32(u.v[1]);
                    v2             = q4_as_f32(u.v[2]);
                    v3             = q4_as_f32(u.v[3]);
                } else {
                    v0 = src[k + 0];
                    v1 = src[k + 1];
                    v2 = src[k + 2];
                    v3 = src[k + 3];
                }
                rv[i][0] = v0;
                rv[i][1] = v1;
                rv[i][2] = v2;
                rv[i][3] = v3;
                m = q4_max(m, q4_max(q4_max(q4_fabsf(v0), q4_fabsf(v1)), q4_max(q4_fabsf(v2), q4_fabsf(v3))));
            }
        }
        const float m16 = q4_max16(it, m);
        if ((tid & 15) == 0) {
            sm[tid >> 4] = m16;
        }
        q4_sync(it);
        float amax = 0.0f;
        Q4_UNROLL
        for (int s = 0; s < 16; ++s) {
            amax = q4_max(amax, sm[s]);
        }
        const int   expo = q4k_f16_expo(amax);
        const float sc   = q4k_pow2(-expo);
        if (tid == 0) {
            a.inv_cs[t] = q4k_pow2(expo);
        }
        uint16_t * dst = a.x16 + (int64_t) t * ldk;
        const bool d8  = (((uintptr_t) dst & 7u) == 0u);
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int k = tid * 4 + i * 1024;
            if (k < n) {
                q4k_pftc_store4_f16(dst, k, d8, rv[i][0], rv[i][1], rv[i][2], rv[i][3], expo, sc);
            }
        }
        for (int k = n + tid; k < ldk; k += NT) {
            dst[k] = 0;
        }
        return;
    }
#endif
    q4k_tc_x_to_f16<NT, false>(it, lds, a);
}

// ----------------------------------------------------------------------------------------------------------------
// CUDA (sm_70+) vectorized weight decoders and Ampere (sm_80+) swizzle, cp.async, ldmatrix, mma.sync

#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

// Bank-conflict-free swizzle for BK = 32 halfs (64 bytes/row):
// XORs 8-half chunk (k >> 3) with ((row >> 1) & 3) * 8 so all 8 rows of an m8n8 ldmatrix tile hit 8 disjoint 4-bank groups.
Q4_DEV int q4k_pftc_swizzle32(int row, int k) {
    return row * 32 + (k ^ (((row >> 1) & 3) * 8));
}

template <bool SWIZZLE>
Q4_DEV int q4p_smw_off(int row, int k) {
    if constexpr (SWIZZLE) {
        return q4k_pftc_swizzle32(row, k);
    } else {
        return row * Q4_PFTC_V_STR + k;
    }
}

#if __CUDA_ARCH__ >= 800
struct q4p_frag_a {
    uint32_t v[4];
};
struct q4p_frag_b {
    uint32_t v[2];
};

Q4_DEV q4p_frag_a q4p_load_a(const uint16_t * p) {
    q4p_frag_a a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a.v[0]), "=r"(a.v[1]), "=r"(a.v[2]), "=r"(a.v[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return a;
}

Q4_DEV q4p_frag_b q4p_load_b(const uint16_t * p) {
    q4p_frag_b b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.v[0]), "=r"(b.v[1])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
    return b;
}

Q4_DEV void q4p_mma(const q4p_frag_a & a, const q4p_frag_b & b, float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(b.v[0]), "r"(b.v[1]));
}
#endif

// Parity bit 7 added to 7-bit sign pattern, exact equivalent of ksigns_iq2xs[idx].
Q4_DEV uint32_t q4p_iq2xs_sign(uint32_t idx) {
    return idx | (((uint32_t) __popc(idx) & 1u) << 7);
}


Q4_DEV uint32_t q4p_pack_h2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    uint32_t      u;
    std::memcpy(&u, &h, 4);
    return u;
}

Q4_DEV uint32_t q4p_ld_u32_unaligned(const uint8_t * p) {
    if ((((uintptr_t) p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    return q4d_le32(p);
}

Q4_DEV uint16_t q4p_ld_u16_aligned2(const uint8_t * p) {
    if ((((uintptr_t) p) & 1u) == 0u) {
        return *reinterpret_cast<const uint16_t *>(p);
    }
    return (uint16_t) q4d_le16(p);
}

Q4_DEV uint2 q4p_ld_u2(const uint8_t * p) {
    if ((((uintptr_t) p) & 7u) == 0u) {
        return *reinterpret_cast<const uint2 *>(p);
    }
    return make_uint2(q4p_ld_u32_unaligned(p), q4p_ld_u32_unaligned(p + 4));
}

Q4_DEV uint4 q4p_ld_u4(const uint8_t * p) {
    if ((((uintptr_t) p) & 15u) == 0u) {
        return *reinterpret_cast<const uint4 *>(p);
    }
    if ((((uintptr_t) p) & 7u) == 0u) {
        const uint2 lo = *reinterpret_cast<const uint2 *>(p);
        const uint2 hi = *reinterpret_cast<const uint2 *>(p + 8);
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    return make_uint4(q4p_ld_u32_unaligned(p), q4p_ld_u32_unaligned(p + 4), q4p_ld_u32_unaligned(p + 8),
                      q4p_ld_u32_unaligned(p + 12));
}

struct q4p_raw16 {
    uint4 a;
    uint4 b;
    uint4 c;
};

// Prefetch raw quantized bytes for 16 weights starting at k0 + hf * 16 into registers (overlapped with mma.sync).
// Both half-row threads (hf = 0, 1) load shared block headers unconditionally so L1 broadcasts with zero warp shuffles.
template <uint32_t TYPE>
Q4_DEV void q4p_prefetch16(const uint8_t * wrow, int k0, int hf, q4p_raw16 & r) {
    if constexpr (TYPE == q4::T_IQ4_XS) {
        const uint8_t * b   = wrow + (uint64_t) (k0 >> 8) * 136;
        const int       ib  = (k0 >> 5) & 7;
        const uint8_t * qs  = b + 8 + 16 * ib;
        r.a                 = q4p_ld_u4(qs);
        const uint2 hdr     = q4p_ld_u2(b);
        r.b.x               = hdr.x;
        r.b.y               = hdr.y;
    } else if constexpr (TYPE == q4::T_Q4_K) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 144;
        const int       jb = (k0 >> 5) & 7;
        r.a                = q4p_ld_u4(b + 16 + 32 * (jb >> 1) + 16 * hf);
        r.b                = q4p_ld_u4(b);
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 176;
        const int       jb = (k0 >> 5) & 7;
        r.a                = q4p_ld_u4(b + 48 + 32 * (jb >> 1) + 16 * hf);
        r.b                = q4p_ld_u4(b + 16 + 16 * hf);
        r.c                = q4p_ld_u4(b);
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const uint8_t * b   = wrow + (uint64_t) (k0 >> 8) * 210;
        const int       i0  = (k0 & 255) + 16 * hf;
        const int       h   = i0 >> 7;
        const int       qq  = (i0 >> 5) & 3;
        r.a                 = q4p_ld_u4(b + 64 * h + ((qq & 1) << 5) + 16 * hf);
        r.b                 = q4p_ld_u4(b + 128 + 32 * h + 16 * hf);
        r.c.x               = (uint32_t) q4p_ld_u16_aligned2(b + 208);
        r.c.y               = (uint32_t) (uint8_t) b[192 + (i0 >> 4)];
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const uint8_t * b = wrow + (uint64_t) (k0 >> 5) * 34;
        r.a               = q4p_ld_u4(b + 2 + 16 * hf);
        r.b.x             = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 110;
        const int       ib = (k0 >> 5) & 7;
        const int       p  = ib >> 1;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.a.z              = (uint32_t) q4p_ld_u16_aligned2(b + 74 + 4 * ib + 2 * hf);
        r.a.w              = ((uint32_t) b[66 + ib]) | ((uint32_t) b[106 + p] << 8);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 98;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = q4p_ld_u32_unaligned(b + 66 + 4 * ib);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 82;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 4 * ib + 2 * hf);
        r.a.y              = (uint32_t) q4p_ld_u16_aligned2(b + 34 + 4 * ib + 2 * hf);
        r.a.z              = ((uint32_t) b[66 + ib]) | ((uint32_t) b[74 + ib] << 8);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 74;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4 * hf);
        r.a.z              = (uint32_t) b[66 + ib];
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 66;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 8 * ib + 2 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = q4p_ld_u32_unaligned(b + 2 + 8 * ib + 4);
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 50;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 2 + 4 * ib + 2 * hf);
        r.b.x              = (uint32_t) q4p_ld_u16_aligned2(b);
        r.b.y              = (uint32_t) q4p_ld_u16_aligned2(b + 34 + 2 * ib);
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b  = wrow + (uint64_t) (k0 >> 8) * 56;
        const int       ib = (k0 >> 5) & 7;
        r.a.x              = (uint32_t) q4p_ld_u16_aligned2(b + 4 * ib + 2 * hf);
        r.a.y              = (uint32_t) b[32 + 2 * ib + hf];
        r.a.z              = (uint32_t) q4p_ld_u16_aligned2(b + 48 + 2 * (ib >> 1));
        const uint2 s01    = q4p_ld_u2(b + 48);
        r.b.x              = s01.x;
        r.b.y              = s01.y;
    } else if constexpr (TYPE == q4::T_F16 || TYPE == q4::T_BF16) {
        const uint8_t * p = wrow + (uint64_t) (k0 + 16 * hf) * 2;
        r.a               = q4p_ld_u4(p);
        r.b               = q4p_ld_u4(p + 16);
    }
}

template <uint32_t TYPE>
constexpr bool q4p_has_fast_prefetch =
    TYPE == q4::T_IQ4_XS || TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K || TYPE == q4::T_Q8_0 ||
    TYPE == q4::T_IQ3_S || TYPE == q4::T_IQ3_XXS || TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ2_XS ||
    TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_F16 || TYPE == q4::T_BF16;

// Decode prefetched raw registers (or direct fallback for rare types / unaligned tails) into smW.
template <uint32_t TYPE, bool SWIZZLE = true>
Q4_DEV void q4p_decode16_store(const uint8_t * wrow, bool w_ok, int k0, int n, int hf, float w_sc, const q4p_raw16 & r,
                               const void * smGrid, uint16_t * smW, int rl) {
    const int  k_base = hf * 16;
    const bool full16 = w_ok && (k0 + k_base + 16 <= n);

    if constexpr (q4p_has_fast_prefetch<TYPE>) {
        if (!full16 && TYPE != q4::T_F16 && TYPE != q4::T_BF16) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = z;
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = z;
            return;
        }
    }

    if constexpr (TYPE == q4::T_IQ4_XS) {
        const float *  lut = reinterpret_cast<const float *>(smGrid);
        const float    d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t shi = r.b.x >> 16;
        const int      ib  = (k0 >> 5) & 7;
        const uint32_t ls  = ((r.b.y >> (4 * ib)) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
        const float    dl  = (d * (float) ((int) ls - 32)) * w_sc;
        const int      sh  = hf << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = dl * lut[(qw >> sh) & 15u];
                const float    v1 = dl * lut[(qw >> (8 + sh)) & 15u];
                const float    v2 = dl * lut[(qw >> (16 + sh)) & 15u];
                const float    v3 = dl * lut[(qw >> (24 + sh)) & 15u];
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q4_K) {
        const int   jb   = (k0 >> 5) & 7;
        const float d    = q4d_f16(r.b.x & 0xffffu);
        const float dmin = q4d_f16(r.b.x >> 16);
        uint32_t    sc, mn;
        if (jb < 4) {
            sc = (r.b.y >> (8 * jb)) & 63u;
            mn = (r.b.z >> (8 * jb)) & 63u;
        } else {
            const int j4 = jb - 4;
            sc = ((r.b.w >> (8 * j4)) & 15u) | (((r.b.y >> (8 * j4 + 6)) & 3u) << 4);
            mn = (((r.b.w >> (8 * j4)) >> 4) & 15u) | (((r.b.z >> (8 * j4 + 6)) & 3u) << 4);
        }
        const float    dl   = (d * (float) (int) sc) * w_sc;
        const float    ml   = (dmin * (float) (int) mn) * w_sc;
        const int      sh   = (jb & 1) << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = dl * (float) ((qw >> sh) & 15u) - ml;
                const float    v1 = dl * (float) ((qw >> (8 + sh)) & 15u) - ml;
                const float    v2 = dl * (float) ((qw >> (16 + sh)) & 15u) - ml;
                const float    v3 = dl * (float) ((qw >> (24 + sh)) & 15u) - ml;
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q5_K) {
        const int   jb   = (k0 >> 5) & 7;
        const float d    = q4d_f16(r.c.x & 0xffffu);
        const float dmin = q4d_f16(r.c.x >> 16);
        uint32_t    sc, mn;
        if (jb < 4) {
            sc = (r.c.y >> (8 * jb)) & 63u;
            mn = (r.c.z >> (8 * jb)) & 63u;
        } else {
            const int j4 = jb - 4;
            sc = ((r.c.w >> (8 * j4)) & 15u) | (((r.c.y >> (8 * j4 + 6)) & 3u) << 4);
            mn = (((r.c.w >> (8 * j4)) >> 4) & 15u) | (((r.c.z >> (8 * j4 + 6)) & 3u) << 4);
        }
        const float    dl   = (d * (float) (int) sc) * w_sc;
        const float    ml   = (dmin * (float) (int) mn) * w_sc;
        const int      sh   = (jb & 1) << 2;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        const uint32_t h[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const uint32_t hw = h[2 * g + i];
                const uint32_t q0 = ((qw >> sh) & 15u) + (((hw >> jb) & 1u) << 4);
                const uint32_t q1 = ((qw >> (8 + sh)) & 15u) + (((hw >> (8 + jb)) & 1u) << 4);
                const uint32_t q2 = ((qw >> (16 + sh)) & 15u) + (((hw >> (16 + jb)) & 1u) << 4);
                const uint32_t q3 = ((qw >> (24 + sh)) & 15u) + (((hw >> (24 + jb)) & 1u) << 4);
                p[2 * i + 0]      = q4p_pack_h2(dl * (float) q0 - ml, dl * (float) q1 - ml);
                p[2 * i + 1]      = q4p_pack_h2(dl * (float) q2 - ml, dl * (float) q3 - ml);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q6_K) {
        const float    d    = q4d_f16(r.c.x & 0xffffu);
        const float    ds   = (d * (float) (int) (int8_t) (uint8_t) r.c.y) * w_sc;
        const int      i0   = (k0 & 255) + 16 * hf;
        const int      qq   = (i0 >> 5) & 3;
        const int      lsh  = (qq >> 1) << 2;
        const int      hsh  = 2 * qq;
        const uint32_t wl[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        const uint32_t wh[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t ql = wl[2 * g + i];
                const uint32_t qh = wh[2 * g + i];
                const int      q0 = (int) (((ql >> lsh) & 15u) | (((qh >> hsh) & 3u) << 4)) - 32;
                const int      q1 = (int) (((ql >> (8 + lsh)) & 15u) | (((qh >> (8 + hsh)) & 3u) << 4)) - 32;
                const int      q2 = (int) (((ql >> (16 + lsh)) & 15u) | (((qh >> (16 + hsh)) & 3u) << 4)) - 32;
                const int      q3 = (int) (((ql >> (24 + lsh)) & 15u) | (((qh >> (24 + hsh)) & 3u) << 4)) - 32;
                p[2 * i + 0]      = q4p_pack_h2(ds * (float) q0, ds * (float) q1);
                p[2 * i + 1]      = q4p_pack_h2(ds * (float) q2, ds * (float) q3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_Q8_0) {
        const float    d    = q4d_f16(r.b.x & 0xffffu) * w_sc;
        const uint32_t w[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
        uint4          u[2];
        Q4_UNROLL
        for (int g = 0; g < 2; ++g) {
            uint32_t p[4];
            Q4_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uint32_t qw = w[2 * g + i];
                const float    v0 = (float) (int) (int8_t) (qw & 0xffu) * d;
                const float    v1 = (float) (int) (int8_t) ((qw >> 8) & 0xffu) * d;
                const float    v2 = (float) (int) (int8_t) ((qw >> 16) & 0xffu) * d;
                const float    v3 = (float) (int) (int8_t) ((qw >> 24) & 0xffu) * d;
                p[2 * i + 0]      = q4p_pack_h2(v0, v1);
                p[2 * i + 1]      = q4p_pack_h2(v2, v3);
            }
            u[g] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        const uint32_t * smG = reinterpret_cast<const uint32_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const int        ib  = (k0 >> 5) & 7;
        const int        t   = ib & 1;
        const uint32_t   hb  = r.a.w & 0xffu;
        const uint32_t   sc  = ((r.a.w >> 8) >> (4 * t)) & 15u;
        const float      db  = (d * (float) (int) (1u + 2u * sc)) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t qw   = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint32_t idx0 = (qw & 0xffu) | (((hb >> (2 * l)) & 1u) << 8);
            const uint32_t idx1 = ((qw >> 8) & 0xffu) | (((hb >> (2 * l + 1)) & 1u) << 8);
            const uint32_t sgn  = (r.a.z >> (8 * kk)) & 0xffu;
            const uint32_t g0   = smG[idx0];
            const uint32_t g1   = smG[idx1];
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 1)) & 1u) << 31));
                const float v0 = s0 * (float) ((g0 >> (8 * (2 * m + 0))) & 0xffu);
                const float v1 = s1 * (float) ((g0 >> (8 * (2 * m + 1))) & 0xffu);
                p[m]           = q4p_pack_h2(v0, v1);
            }
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (4 + 2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (4 + 2 * m + 1)) & 1u) << 31));
                const float v0 = s0 * (float) ((g1 >> (8 * (2 * m + 0))) & 0xffu);
                const float v1 = s1 * (float) ((g1 >> (8 * (2 * m + 1))) & 0xffu);
                p[2 + m]       = q4p_pack_h2(v0, v1);
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        const uint32_t * smG = reinterpret_cast<const uint32_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   aux = r.b.y;
        const float      db  = (d * (0.5f + (float) (aux >> 28)) * 0.5f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l     = 2 * hf + kk;
            const uint32_t qw    = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint32_t signs = q4p_iq2xs_sign((aux >> (7 * l)) & 127u);
            const uint32_t g0    = smG[qw & 0xffu];
            const uint32_t g1    = smG[(qw >> 8) & 0xffu];
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) ((g0 >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) ((g0 >> (8 * (2 * m + 1))) & 0xffu));
            }
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (4 + 2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (4 + 2 * m + 1)) & 1u) << 31));
                p[2 + m]       = q4p_pack_h2(s0 * (float) ((g1 >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) ((g1 >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   qh  = r.a.z & 0xffu;
        const uint32_t   sc  = ((r.a.z >> 8) >> (4 * hf)) & 15u;
        const float      db  = (d * (0.5f + (float) sc) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t idx  = ((r.a.x >> (8 * kk)) & 0xffu) | (((qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = smG[idx];
            const uint32_t sgn  = (r.a.y >> (8 * kk)) & 0xffu;
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((sgn >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   sc  = (r.a.z >> (4 * hf)) & 15u;
        const float      db  = (d * (0.5f + (float) sc) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        const uint32_t   q32 = r.a.x;
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t q     = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
            const uint64_t grid  = smG[q & 511u];
            const uint32_t signs = q4p_iq2xs_sign(q >> 9);
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint64_t * smG = reinterpret_cast<const uint64_t *>(smGrid);
        const float      d   = q4d_f16(r.b.x & 0xffffu);
        const uint32_t   aux = r.b.y;
        const float      db  = (d * (0.5f + (float) (aux >> 28)) * 0.25f) * w_sc;
        const uint32_t   dbu = q4_as_u32(db);
        uint4            u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l     = 2 * hf + kk;
            const uint64_t grid  = smG[(r.a.x >> (8 * kk)) & 0xffu];
            const uint32_t signs = q4p_iq2xs_sign((aux >> (7 * l)) & 127u);
            uint32_t       p[4];
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const float s0 = q4_as_f32(dbu ^ (((signs >> (2 * m + 0)) & 1u) << 31));
                const float s1 = q4_as_f32(dbu ^ (((signs >> (2 * m + 1)) & 1u) << 31));
                p[m]           = q4p_pack_h2(s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu),
                                             s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu));
            }
            u[kk] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ1_S) {
        const float    d     = q4d_f16(r.b.x & 0xffffu);
        const uint32_t h     = r.b.y;
        const float    dl    = (d * (float) (int) (2u * ((h >> 12) & 7u) + 1u)) * w_sc;
        const float    delta = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint16_t lut[3] = {
            q4_f32_to_f16(dl * (-1.0f + delta)),
            q4_f32_to_f16(dl * delta),
            q4_f32_to_f16(dl * (1.0f + delta)),
        };
        uint4 u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const int      l    = 2 * hf + kk;
            const uint32_t idx  = ((r.a.x >> (8 * kk)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8);
            const uint32_t grid = iq1s_grid_gpu[idx];
            u[kk].x = (uint32_t) lut[grid & 3u] | ((uint32_t) lut[(grid >> 8) & 3u] << 16);
            u[kk].y = (uint32_t) lut[(grid >> 16) & 3u] | ((uint32_t) lut[(grid >> 24) & 3u] << 16);
            u[kk].z = (uint32_t) lut[(grid >> 4) & 3u] | ((uint32_t) lut[(grid >> 12) & 3u] << 16);
            u[kk].w = (uint32_t) lut[(grid >> 20) & 3u] | ((uint32_t) lut[(grid >> 28) & 3u] << 16);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint32_t s0    = r.b.x & 0xffffu;
        const uint32_t s1    = r.b.x >> 16;
        const uint32_t s2    = r.b.y & 0xffffu;
        const uint32_t s3    = r.b.y >> 16;
        const float    d     = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const int      ib    = (k0 >> 5) & 7;
        const int      sh    = 6 * (ib & 1) + 3 * hf;
        const float    dl    = (d * (float) (int) (2u * ((r.a.z >> sh) & 7u) + 1u)) * w_sc;
        const uint32_t hq    = r.a.y;
        uint4          u[2];
        Q4_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
            const uint32_t idx   = ((r.a.x >> (8 * kk)) & 0xffu) | (((kk & 1) != 0 ? hq << 4 : hq << 8) & 0x700u);
            const float    delta = (hq & ((kk & 1) != 0 ? 0x80u : 0x08u)) != 0u ? -IQ1M_DELTA : IQ1M_DELTA;
            const uint16_t lut[3] = {
                q4_f32_to_f16(dl * (-1.0f + delta)),
                q4_f32_to_f16(dl * delta),
                q4_f32_to_f16(dl * (1.0f + delta)),
            };
            const uint32_t grid = iq1s_grid_gpu[idx];
            u[kk].x = (uint32_t) lut[grid & 3u] | ((uint32_t) lut[(grid >> 8) & 3u] << 16);
            u[kk].y = (uint32_t) lut[(grid >> 16) & 3u] | ((uint32_t) lut[(grid >> 24) & 3u] << 16);
            u[kk].z = (uint32_t) lut[(grid >> 4) & 3u] | ((uint32_t) lut[(grid >> 12) & 3u] << 16);
            u[kk].w = (uint32_t) lut[(grid >> 20) & 3u] | ((uint32_t) lut[(grid >> 28) & 3u] << 16);
        }
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = u[0];
        *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = u[1];
        return;
    } else if constexpr (TYPE == q4::T_F16) {
        if (full16) {
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = r.a;
            *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = r.b;
            return;
        }
    } else if constexpr (TYPE == q4::T_BF16) {
        if (full16) {
            auto pack2 = [&](uint32_t w) -> uint32_t {
                const float a = q4_as_f32((w & 0xffffu) << 16) * w_sc;
                const float b = q4_as_f32(w & 0xffff0000u) * w_sc;
                return (uint32_t) q4_f32_to_f16(a) | ((uint32_t) q4_f32_to_f16(b) << 16);
            };
            const uint4 ua = make_uint4(pack2(r.a.x), pack2(r.a.y), pack2(r.a.z), pack2(r.a.w));
            const uint4 ub = make_uint4(pack2(r.b.x), pack2(r.b.y), pack2(r.b.z), pack2(r.b.w));
            *reinterpret_cast<uint4 *>(smW + q4k_pftc_swizzle32(rl, k_base + 0)) = ua;
            *reinterpret_cast<uint4 *>(smW + q4k_pftc_swizzle32(rl, k_base + 8)) = ub;
            return;
        }
    }

    // Generic fallback for remaining types or partial last K block (n_in not a multiple of 32).
    uint16_t tmp[16];
    const int k_start = k0 + k_base;
    if (w_ok && k_start < n) {
        const int k1 = (k_start + 16 < n) ? (k_start + 16) : n;
        q4k_row_to_f16<TYPE>(wrow, k_start, k1, w_sc, tmp);
        for (int j = k1 - k_start; j < 16; ++j) {
            tmp[j] = 0;
        }
    } else {
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            tmp[j] = 0;
        }
    }
    *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 0)) = *reinterpret_cast<const uint4 *>(tmp);
    *reinterpret_cast<uint4 *>(smW + q4p_smw_off<SWIZZLE>(rl, k_base + 8)) = *reinterpret_cast<const uint4 *>(tmp + 8);
}

#if __CUDA_ARCH__ >= 800
template <int NT, int BM, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_ampere(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    static_assert(NT == 256 || NT == 128, "q4k_pf_tc_ampere: NT is 128 or 256");
    static_assert(BM == 128 || BM == 64, "q4k_pf_tc_ampere: BM is 64 or 128");
    constexpr int BN     = Q4_PFTC_A_BN;
    constexpr int BK     = Q4_PFTC_A_BK;
    constexpr int STAGES = Q4_PFTC_A_STAGES;
    constexpr int WR     = NT / 32;  // 8 warps for NT=256 (16 rows/warp), 4 warps for NT=128 (16 rows/warp)
    static_assert(BM == WR * 16, "q4k_pf_tc_ampere: each warp handles 16 weight rows (MR=2)");

    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > BN) {
        return;
    }

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }

    unsigned char * p        = lds;
    uint16_t *      smX      = q4_lds_take<uint16_t>(p, (size_t) STAGES * BN * BK);
    uint16_t *      smW      = q4_lds_take<uint16_t>(p, (size_t) STAGES * BM * BK);
    float *         inv_wr   = q4_lds_take<float>(p, BM);
    float *         inv_cs_c = q4_lds_take<float>(p, BN);
    int32_t *       slot_c   = q4_lds_take<int32_t>(p, BN);
    void *          smGrid   = nullptr;
    if constexpr (TYPE == q4::T_IQ4_XS) {
        float * sg = q4_lds_take<float>(p, 16);
        smGrid     = sg;
        if (tid < 16) {
            sg[tid] = (float) kvalues_iq4nl[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = iq3xxs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = iq3s_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = iq2xxs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = iq2xs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 1024);
        smGrid        = sg;
        for (int i = tid; i < 1024; i += NT) {
            sg[i] = iq2s_grid[i];
        }
    }

    if (tid < BN) {
        const int     t   = col0 + tid;
        const int32_t sl  = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t xsl = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
        slot_c[tid]       = sl;
        inv_cs_c[tid]     = xsl >= 0 ? a.inv_cs[xsl] : 1.0f;
    }

    // Per-row power-of-two scale via block-header fast bound (2 threads per row, warp shuffle combine).
    const int       rl_w = tid >> 1;
    const int       hf_w = tid & 1;
    const bool      w_ok = (row0 + rl_w < a.mm.w.n_out);
    const uint8_t * wrow = w_ok ? (base + (uint64_t) (row0 + rl_w) * a.mm.w.row_bytes) : base;

    float m_w = 0.0f;
    if constexpr (TYPE != q4::T_F16 && TYPE != q4::T_F8_E4M3 && TYPE != q4::T_NVFP4) {
        if (w_ok) {
            m_w = q4k_pftc_fast_bound_half<TYPE>(wrow, n, hf_w);
        }
    }
    const float m_other = q4_shfl_xor(it, m_w, 1);
    const int   expo_w  = (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4)
                              ? 0
                              : q4k_f16_expo(q4_max(m_w, m_other));
    const float w_sc    = (expo_w != 0) ? q4k_pow2(-expo_w) : 1.0f;
    if (hf_w == 0) {
        inv_wr[rl_w] = (expo_w != 0) ? q4k_pow2(expo_w) : 1.0f;
    }

    q4_sync(it);

    // Cache X cp.async coordinates in registers (for NT=256: 1 cp.async/thread; for NT=128: 2 cp.async/thread).
    constexpr int XV_PER_T = (BN * BK / 8) / NT;
    int32_t       sl_x[XV_PER_T];
    int           cx_x[XV_PER_T];
    int           kx_x[XV_PER_T];
    Q4_UNROLL
    for (int v = 0; v < XV_PER_T; ++v) {
        const int     idx = tid + v * NT;
        cx_x[v]           = idx >> 2;
        kx_x[v]           = (idx & 3) * 8;
        const int32_t sl  = slot_c[cx_x[v]];
        sl_x[v]           = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
    }

    auto stage_x = [&](int stage, int k) {
        uint16_t * dst_base = smX + (size_t) stage * (BN * BK);
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            const bool       ok  = (sl_x[v] >= 0) && (k + kx_x[v] < ldk);
            const uint16_t * src = ok ? (a.x16 + (int64_t) sl_x[v] * ldk + k + kx_x[v]) : a.x16;
            const unsigned   dst = (unsigned) __cvta_generic_to_shared(dst_base + q4k_pftc_swizzle32(cx_x[v], kx_x[v]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         ::"r"(dst), "l"(src), "r"(ok ? 16 : 0)
                         : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // Accumulator registers: scalarized across MT = 0..3 and MR = 0..1 to guarantee zero spills.
    float c00[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c01[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c10[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c11[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c20[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c21[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float c30[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, c31[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    // Prologue: Stage 0
    q4p_raw16 raw{};
    if (n > 0) {
        stage_x(0, 0);
        if constexpr (q4p_has_fast_prefetch<TYPE>) {
            if (w_ok && 16 * hf_w + 16 <= n) {
                q4p_prefetch16<TYPE>(wrow, 0, hf_w, raw);
            }
        }
        q4p_decode16_store<TYPE>(wrow, w_ok, 0, n, hf_w, w_sc, raw, smGrid, smW, rl_w);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        q4_sync(it);
    }

    const int rr_w = wrp * 16;

    // Main double-buffered loop
    for (int k0 = 0, step = 0; k0 < n; k0 += BK, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int kn  = k0 + BK;

        if (kn < n) {
            stage_x(nxt, kn);
            if constexpr (q4p_has_fast_prefetch<TYPE>) {
                if (w_ok && kn + 16 * hf_w + 16 <= n) {
                    q4p_prefetch16<TYPE>(wrow, kn, hf_w, raw);
                }
            }
        }

        const uint16_t * sx = smX + (size_t) cur * (BN * BK);
        const uint16_t * sw = smW + (size_t) cur * (BM * BK);

        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            const int kb = ks + (((lane >> 3) & 1) * 8);
            const int ka = ks + ((lane >> 4) * 8);
            const q4p_frag_b b0 = q4p_load_b(sw + q4k_pftc_swizzle32(rr_w + 0 + (lane & 7), kb));
            const q4p_frag_b b1 = q4p_load_b(sw + q4k_pftc_swizzle32(rr_w + 8 + (lane & 7), kb));

            {
                const q4p_frag_a a0 = q4p_load_a(sx + q4k_pftc_swizzle32(0 + (lane & 15), ka));
                q4p_mma(a0, b0, c00);
                q4p_mma(a0, b1, c01);
            }
            if (ncol > 16) {
                const q4p_frag_a a1 = q4p_load_a(sx + q4k_pftc_swizzle32(16 + (lane & 15), ka));
                q4p_mma(a1, b0, c10);
                q4p_mma(a1, b1, c11);
            }
            if (ncol > 32) {
                const q4p_frag_a a2 = q4p_load_a(sx + q4k_pftc_swizzle32(32 + (lane & 15), ka));
                q4p_mma(a2, b0, c20);
                q4p_mma(a2, b1, c21);
            }
            if (ncol > 48) {
                const q4p_frag_a a3 = q4p_load_a(sx + q4k_pftc_swizzle32(48 + (lane & 15), ka));
                q4p_mma(a3, b0, c30);
                q4p_mma(a3, b1, c31);
            }
        }

        if (kn < n) {
            q4p_decode16_store<TYPE>(wrow, w_ok, kn, n, hf_w, w_sc, raw, smGrid, smW + (size_t) nxt * (BM * BK), rl_w);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            q4_sync(it);
        }
    }

    // Direct register-to-global epilogue (no SMEM bounce, no extra barriers).
    const bool is_f8   = (a.is_f8 != 0);
    const bool fast_st = (a.mm.epi == q4_epi_none) && !is_f8;
    const bool can_f2  = fast_st && (((uintptr_t) a.mm.y & 7u) == 0u) && ((a.mm.ldy & 1) == 0);

    const int rl0 = rr_w + 0 + (lane & 3) * 2;
    const int rl1 = rr_w + 8 + (lane & 3) * 2;
    const int rg0 = row0 + rl0;
    const int rg1 = row0 + rl1;

    const float iw00 = inv_wr[rl0 + 0];
    const float iw01 = inv_wr[rl0 + 1];
    const float iw10 = inv_wr[rl1 + 0];
    const float iw11 = inv_wr[rl1 + 1];

    const int tc_a = lane >> 2;
    const int tc_b = 8 + (lane >> 2);

    auto store_tile = [&](int t_off, const float (&d0)[4], const float (&d1)[4]) {
        const int ca  = t_off + tc_a;
        const int cb  = t_off + tc_b;
        const int sla = (ca < ncol) ? slot_c[ca] : -1;
        const int slb = (cb < ncol) ? slot_c[cb] : -1;
        if (sla >= 0) {
            const float ic = inv_cs_c[ca];
            if (rg0 < a.mm.w.n_out) {
                const float x0 = d0[0] * iw00 * ic;
                const float x1 = d0[1] * iw01 * ic;
                if (can_f2 && rg0 + 1 < a.mm.w.n_out) {
                    *reinterpret_cast<float2 *>(a.mm.y + (int64_t) sla * a.mm.ldy + rg0) = make_float2(x0, x1);
                } else {
                    q4k_tc_store(a.mm, rg0, col0 + ca, x0, is_f8);
                    if (rg0 + 1 < a.mm.w.n_out) {
                        q4k_tc_store(a.mm, rg0 + 1, col0 + ca, x1, is_f8);
                    }
                }
            }
            if (rg1 < a.mm.w.n_out) {
                const float x0 = d1[0] * iw10 * ic;
                const float x1 = d1[1] * iw11 * ic;
                if (can_f2 && rg1 + 1 < a.mm.w.n_out) {
                    *reinterpret_cast<float2 *>(a.mm.y + (int64_t) sla * a.mm.ldy + rg1) = make_float2(x0, x1);
                } else {
                    q4k_tc_store(a.mm, rg1, col0 + ca, x0, is_f8);
                    if (rg1 + 1 < a.mm.w.n_out) {
                        q4k_tc_store(a.mm, rg1 + 1, col0 + ca, x1, is_f8);
                    }
                }
            }
        }
        if (slb >= 0) {
            const float ic = inv_cs_c[cb];
            if (rg0 < a.mm.w.n_out) {
                const float x0 = d0[2] * iw00 * ic;
                const float x1 = d0[3] * iw01 * ic;
                if (can_f2 && rg0 + 1 < a.mm.w.n_out) {
                    *reinterpret_cast<float2 *>(a.mm.y + (int64_t) slb * a.mm.ldy + rg0) = make_float2(x0, x1);
                } else {
                    q4k_tc_store(a.mm, rg0, col0 + cb, x0, is_f8);
                    if (rg0 + 1 < a.mm.w.n_out) {
                        q4k_tc_store(a.mm, rg0 + 1, col0 + cb, x1, is_f8);
                    }
                }
            }
            if (rg1 < a.mm.w.n_out) {
                const float x0 = d1[2] * iw10 * ic;
                const float x1 = d1[3] * iw11 * ic;
                if (can_f2 && rg1 + 1 < a.mm.w.n_out) {
                    *reinterpret_cast<float2 *>(a.mm.y + (int64_t) slb * a.mm.ldy + rg1) = make_float2(x0, x1);
                } else {
                    q4k_tc_store(a.mm, rg1, col0 + cb, x0, is_f8);
                    if (rg1 + 1 < a.mm.w.n_out) {
                        q4k_tc_store(a.mm, rg1 + 1, col0 + cb, x1, is_f8);
                    }
                }
            }
        }
    };

    store_tile(0, c00, c01);
    if (ncol > 16) {
        store_tile(16, c10, c11);
    }
    if (ncol > 32) {
        store_tile(32, c20, c21);
    }
    if (ncol > 48) {
        store_tile(48, c30, c31);
    }
}
#endif  // __CUDA_ARCH__ >= 800

#if __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
// Volta/Turing (sm_70 / sm_75) grouped MoE Tensor Core kernel:
//   - All WR = NT/32 warps split BM weight rows (16 rows/warp, M_FRAGS = 1) and iterate only active token tiles
//     n_mt = ceil(ncol / 16) <= 4, eliminating warp idleness on partial tiles.
//   - Double-buffered BK = 32 pipeline (1 barrier/step) overlapping x16 loads and q4p_prefetch16 raw weight fetches
//     with WMMA, using SMEM-cached lattice grids and vectorized half2 decoding (q4p_decode16_store<TYPE, false>).
//   - Disjoint per-warp per-tile epilogue buffer (4 x 256 floats/warp) -> zero barriers inside the epilogue.
template <int NT, int BM, uint32_t TYPE>
Q4_DEV void q4k_pf_tc_volta(const q4_item & it, unsigned char * lds, const q4a_pf_tc & a) {
    static_assert(NT == 256 || NT == 128, "q4k_pf_tc_volta: NT is 128 or 256");
    static_assert(BM == 128 || BM == 64, "q4k_pf_tc_volta: BM is 64 or 128");
    namespace wm            = nvcuda::wmma;
    constexpr int    BN     = Q4_PFTC_A_BN;
    constexpr int    BK     = Q4_PFTC_A_BK;
    constexpr int    STR    = Q4_PFTC_V_STR;
    constexpr int    STAGES = Q4_PFTC_A_STAGES;
    constexpr int    WR     = NT / 32;
    static_assert(BM == WR * 16, "q4k_pf_tc_volta: each warp handles 16 weight rows");

    const int ti = it.by();
    if (a.mm.tiles == nullptr || ti >= a.mm.n_tiles) {
        return;
    }
    const int e    = (int) a.mm.tiles[3 * ti + 0];
    const int col0 = (int) a.mm.tiles[3 * ti + 1];
    const int ncol = (int) a.mm.tiles[3 * ti + 2];
    if (e < 0 || ncol <= 0 || ncol > BN) {
        return;
    }

    const int       tid  = it.tid();
    const int       wrp  = q4_warp_id(it);
    const int       lane = q4_lane(it);
    const int       row0 = it.bx() * BM;
    const int       n    = a.mm.w.n_in;
    const int       ldk  = a.ldk;
    const uint8_t * base = q4d_expert(a.mm.w, e);
    if (base == nullptr) {
        return;
    }

    constexpr size_t pipe_b   = (size_t) STAGES * (size_t) (BM + BN) * (size_t) STR * sizeof(uint16_t);
    constexpr size_t epi_b    = (size_t) WR * 4u * 256u * sizeof(float);
    constexpr size_t main_b   = pipe_b > epi_b ? pipe_b : epi_b;
    uint16_t *       smX      = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smW      = smX + (size_t) STAGES * BN * STR;
    unsigned char *  p        = lds + main_b;
    float *          inv_wr   = q4_lds_take<float>(p, BM);
    float *          inv_cs_c = q4_lds_take<float>(p, BN);
    int32_t *        slot_c   = q4_lds_take<int32_t>(p, BN);
    void *           smGrid   = nullptr;
    if constexpr (TYPE == q4::T_IQ4_XS) {
        float * sg = q4_lds_take<float>(p, 16);
        smGrid     = sg;
        if (tid < 16) {
            sg[tid] = (float) kvalues_iq4nl[tid];
        }
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = iq3xxs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        uint32_t * sg = q4_lds_take<uint32_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = iq3s_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 256);
        smGrid        = sg;
        for (int i = tid; i < 256; i += NT) {
            sg[i] = iq2xxs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 512);
        smGrid        = sg;
        for (int i = tid; i < 512; i += NT) {
            sg[i] = iq2xs_grid[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        uint64_t * sg = q4_lds_take<uint64_t>(p, 1024);
        smGrid        = sg;
        for (int i = tid; i < 1024; i += NT) {
            sg[i] = iq2s_grid[i];
        }
    }

    if (tid < BN) {
        const int     t   = col0 + tid;
        const int32_t sl  = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        const int32_t xsl = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
        slot_c[tid]       = sl;
        inv_cs_c[tid]     = xsl >= 0 ? a.inv_cs[xsl] : 1.0f;
    }

    const int       rl_w = tid >> 1;
    const int       hf_w = tid & 1;
    const bool      w_ok = (row0 + rl_w < a.mm.w.n_out);
    const uint8_t * wrow = w_ok ? (base + (uint64_t) (row0 + rl_w) * a.mm.w.row_bytes) : base;

    float m_w = 0.0f;
    if constexpr (TYPE != q4::T_F16 && TYPE != q4::T_F8_E4M3 && TYPE != q4::T_NVFP4) {
        if (w_ok) {
            m_w = q4k_pftc_fast_bound_half<TYPE>(wrow, n, hf_w);
        }
    }
    const float m_other = q4_shfl_xor(it, m_w, 1);
    const int   expo_w  = (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4)
                              ? 0
                              : q4k_f16_expo(q4_max(m_w, m_other));
    const float w_sc    = (expo_w != 0) ? q4k_pow2(-expo_w) : 1.0f;
    if (hf_w == 0) {
        inv_wr[rl_w] = (expo_w != 0) ? q4k_pow2(expo_w) : 1.0f;
    }
    q4_sync(it);

    constexpr int XV_PER_T = (BN * BK / 8) / NT;
    int32_t       sl_x[XV_PER_T];
    int           cx_x[XV_PER_T];
    int           kx_x[XV_PER_T];
    Q4_UNROLL
    for (int v = 0; v < XV_PER_T; ++v) {
        const int     idx = tid + v * NT;
        cx_x[v]           = idx >> 2;
        kx_x[v]           = (idx & 3) * 8;
        const int32_t sl  = slot_c[cx_x[v]];
        sl_x[v]           = (sl >= 0) ? (a.x_div > 1 ? sl / a.x_div : sl) : -1;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4       xb[XV_PER_T];
    q4p_raw16   raw{};

    auto prefetch_x = [&](int k0) {
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            const bool ok = (sl_x[v] >= 0) && (k0 + kx_x[v] < ldk);
            xb[v]         = ok ? *reinterpret_cast<const uint4 *>(a.x16 + (int64_t) sl_x[v] * ldk + k0 + kx_x[v]) : zero4;
        }
    };
    auto store_x = [&](int stage) {
        uint16_t * dst = smX + (size_t) stage * (BN * STR);
        Q4_UNROLL
        for (int v = 0; v < XV_PER_T; ++v) {
            *reinterpret_cast<uint4 *>(dst + (size_t) cx_x[v] * STR + kx_x[v]) = xb[v];
        }
    };

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[4];
    Q4_UNROLL
    for (int ni = 0; ni < 4; ++ni) {
        wm::fill_fragment(acc[ni], 0.0f);
    }

    if (n > 0) {
        prefetch_x(0);
        if constexpr (q4p_has_fast_prefetch<TYPE>) {
            if (w_ok && 16 * hf_w + 16 <= n) {
                q4p_prefetch16<TYPE>(wrow, 0, hf_w, raw);
            }
        }
        store_x(0);
        q4p_decode16_store<TYPE, false>(wrow, w_ok, 0, n, hf_w, w_sc, raw, smGrid, smW, rl_w);
        q4_sync(it);
    }

    const int n_mt   = (ncol + 15) >> 4;
    const int r_warp = wrp * 16;
    int       buf    = 0;

    for (int k0 = 0; k0 < n; k0 += BK) {
        const int kn = k0 + BK;
        if (kn < n) {
            prefetch_x(kn);
            if constexpr (q4p_has_fast_prefetch<TYPE>) {
                if (w_ok && kn + 16 * hf_w + 16 <= n) {
                    q4p_prefetch16<TYPE>(wrow, kn, hf_w, raw);
                }
            }
        }

        const uint16_t * curW = smW + (size_t) buf * (BM * STR);
        const uint16_t * curX = smX + (size_t) buf * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < BK; ks += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(curW + (size_t) r_warp * STR + ks), STR);
            Q4_UNROLL
            for (int ni = 0; ni < 4; ++ni) {
                if (ni < n_mt) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                    wm::load_matrix_sync(bf, reinterpret_cast<const __half *>(curX + (size_t) (ni * 16) * STR + ks),
                                         STR);
                    wm::mma_sync(acc[ni], af, bf, acc[ni]);
                }
            }
        }

        if (kn < n) {
            const int nxt = buf ^ 1;
            store_x(nxt);
            q4p_decode16_store<TYPE, false>(wrow, w_ok, kn, n, hf_w, w_sc, raw, smGrid,
                                            smW + (size_t) nxt * (BM * STR), rl_w);
            q4_sync(it);
            buf = nxt;
        }
    }

    q4_sync(it);
    float *    wbuf  = reinterpret_cast<float *>(lds) + (size_t) wrp * 1024;
    const bool is_f8 = a.is_f8 != 0;
    Q4_UNROLL
    for (int ni = 0; ni < 4; ++ni) {
        if (ni < n_mt) {
            wm::store_matrix_sync(wbuf + (size_t) ni * 256, acc[ni], 16, wm::mem_col_major);
        }
    }
    Q4_UNROLL
    for (int ni = 0; ni < 4; ++ni) {
        if (ni < n_mt) {
            const float * wb = wbuf + (size_t) ni * 256;
            const int     cb = ni * 16;
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                const int o  = k * 32 + lane;
                const int rl = r_warp + (o & 15);
                const int c  = cb + (o >> 4);
                if (row0 + rl < a.mm.w.n_out && c < ncol && slot_c[c] >= 0) {
                    const float v = wb[o] * inv_wr[rl] * inv_cs_c[c];
                    q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                }
            }
        }
    }
}
#endif  // __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800

#endif  // Q4_GPU_CUDA && __CUDA_ARCH__ >= 700

// ----------------------------------------------------------------------------------------------------------------
// Decode 32 weights of row starting at element k0 (multiple of 32) straight into dst[0..31] as F16 (sm_70 / AMD WMMA).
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

    const int       rl_load = tid >> 1;
    const int       hf_load = tid & 1;
    const bool      w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float     w_sc    = wr[rl_load];

    const int     c_load = tid >> 3;
    const int     k_vec  = (tid & 7) * 8;
    const int32_t sl0    = slot_c[c_load];
    const int32_t sl1    = slot_c[c_load + 32];
    const uint4   zero4  = make_uint4(0u, 0u, 0u, 0u);

    const int warp_m = wrp / WN;
    const int warp_n = wrp % WN;
    const int r_warp = warp_m * (M_FRAGS * 16);
    const int c_warp = warp_n * (N_FRAGS * 16);

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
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

    const int       tid   = it.tid();
    const int       wrp   = q4_warp_id(it);
    const int       lane  = (int) q4_lane(it);
    const int       row   = lane & 15;
    const int       hi    = lane >> 4;
    const int       row0  = it.bx() * Q4_PFTC_BM;
    const int       n     = a.mm.w.n_in;
    const int       ldk   = a.ldk;
    const uint8_t * base  = q4d_expert(a.mm.w, e);
    const int       x_div = a.x_div > 1 ? a.x_div : 1;

    // Index all LDS arrays directly off `lds` so AMDGPU InferAddressSpaces keeps addrspace(3) (ds_load_b128)
    uint16_t *      sm        = reinterpret_cast<uint16_t *>(lds);
    constexpr size_t SM_B_OFF = (size_t) Q4_PFTC_BM * Q4_PFTC_BK;
    constexpr size_t META_OFF = (size_t) (Q4_PFTC_BM + Q4_PFTC_BN) * Q4_PFTC_BK * sizeof(uint16_t);
    float *         wr        = reinterpret_cast<float *>(lds + META_OFF);
    float *         inv_wr    = wr + Q4_PFTC_BM;
    float *         inv_cs_c  = inv_wr + Q4_PFTC_BM;
    int32_t *       slot_c    = reinterpret_cast<int32_t *>(inv_cs_c + Q4_PFTC_BN);

    if (tid < Q4_PFTC_BN) {
        const int     t  = col0 + tid;
        const int32_t sl = (tid < ncol && t < a.mm.T) ? a.mm.cols[t] : -1;
        slot_c[tid]      = sl;
        const int32_t xr = (sl >= 0) ? (x_div > 1 ? (sl / x_div) : sl) : -1;
        inv_cs_c[tid]    = xr >= 0 ? a.inv_cs[xr] : 1.0f;
    }

    // Fast 2-threads/row header-only absmax bound for all quant types (no redundant weight decode pass)
    if constexpr (TYPE == q4::T_F16 || TYPE == q4::T_F8_E4M3 || TYPE == q4::T_NVFP4) {
        if (tid < Q4_PFTC_BM) {
            wr[tid]     = 1.0f;
            inv_wr[tid] = 1.0f;
        }
    } else {
        const int rl = tid >> 1;
        const int h  = tid & 1;
        const int r  = row0 + rl;
        float     m  = 0.0f;
        if (r < a.mm.w.n_out && base != nullptr) {
            m = q4k_pftc_fast_bound_half<TYPE>(base + (uint64_t) r * a.mm.w.row_bytes, n, h);
        }
        const float m_other = q4_shfl_xor(it, m, 1);
        if (h == 0) {
            const int expo = q4k_f16_expo(q4_max(m, m_other));
            wr[rl]         = q4k_pow2(-expo);
            inv_wr[rl]     = q4k_pow2(expo);
        }
    }
    q4_sync(it);

    // All 8 waves split the 128 weight rows (WM=8, WN=1 -> 16 rows/wave) and iterate over active token tiles
    // mt = ceil(ncol/16) <= 4, eliminating warp idleness on partial tiles (ncol < 64).
    const int  mt = (ncol + 15) >> 4;
    q4_wmma_f8 acc[4];
    Q4_UNROLL
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni] = q4_wmma_f8{};
    }

    const int       rl_load = tid >> 1;  // 0..127
    const int       hf_load = tid & 1;   // 0..1 (32 values each -> 64 values per row)
    const bool      w_ok    = (row0 + rl_load < a.mm.w.n_out) && (base != nullptr);
    const uint8_t * wrow    = w_ok ? (base + (uint64_t) (row0 + rl_load) * a.mm.w.row_bytes) : nullptr;
    const float     w_sc    = wr[rl_load];
    const int       w_swz   = rl_load & 7;

    const int     c_load = tid >> 3;  // 0..31
    const int     k_chk  = tid & 7;   // 0..7
    const int     k_vec  = k_chk * 8;
    const int     b_swz0 = (k_chk ^ (c_load & 7)) * 8;
    const int     b_swz1 = (k_chk ^ ((c_load + 32) & 7)) * 8;
    const int32_t sl0    = slot_c[c_load];
    const int32_t sl1    = slot_c[c_load + 32];
    const int32_t xr0    = (sl0 >= 0) ? (x_div > 1 ? (sl0 / x_div) : sl0) : -1;
    const int32_t xr1    = (sl1 >= 0) ? (x_div > 1 ? (sl1 / x_div) : sl1) : -1;
    const q4_v4u  zero4  = {0u, 0u, 0u, 0u};

    const int r_warp = wrp * 16;

    q4_v4u xb0 = (xr0 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + k_vec) : zero4;
    q4_v4u xb1 = (xr1 >= 0 && k_vec < ldk) ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + k_vec) : zero4;

    auto store_w_swz = [&](int c_base, const q4_v4u & v0, const q4_v4u & v1, const q4_v4u & v2, const q4_v4u & v3) {
        uint16_t * dst = sm + (size_t) rl_load * Q4_PFTC_BK;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 0) ^ w_swz) * 8)) = v0;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 1) ^ w_swz) * 8)) = v1;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 2) ^ w_swz) * 8)) = v2;
        *reinterpret_cast<q4_v4u *>(dst + (size_t) (((c_base + 3) ^ w_swz) * 8)) = v3;
    };

    for (int k0 = 0; k0 < n; k0 += Q4_PFTC_BK) {
        const int ks32 = k0 + hf_load * 32;
        const int cb   = hf_load * 4;
        if (w_ok && ks32 + 32 <= n) {
            if constexpr (TYPE == q4::T_IQ1_S) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 50;
                const float     d   = q4d_f16(q4d_le16(b)) * w_sc;
                const uint32_t  h   = q4d_le16(b + 34 + 2 * ib);
                const float     dl  = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
                const float     dd  = (h & 0x8000u) != 0u ? -IQ1S_DELTA : IQ1S_DELTA;
                const uint64_t  lut = q4p_lut3(dl * (-1.0f + dd), dl * dd, dl * (1.0f + dd));
                const uint32_t  q32 = q4d_le32(b + 2 + 4 * ib);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t gn = iq1s_grid_gpu[((q32 >> (8 * l)) & 0xffu) | (((h >> (3 * l)) & 7u) << 8)];
                    uint32_t       o[4];
                    q4p_iq1_8(gn, lut, o);
                    v[l] = q4_v4u{o[0], o[1], o[2], o[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 66;
                const float     d   = q4d_f16(q4d_le16(b)) * w_sc;
                const uint32_t  q32 = q4d_le32(b + 2 + 8 * ib);
                const uint32_t  aux = q4d_le32(b + 2 + 8 * ib + 4);
                const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
                const uint64_t  lut = q4p_lut3(db * 8.0f, db * 25.0f, db * 43.0f);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = iq2xxs_grid[(q32 >> (8 * l)) & 0xffu];
                    const uint32_t s7   = (aux >> (7 * l)) & 127u;
                    const uint32_t sg   = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    uint32_t       o[4];
                    q4p_iq2_8(grid, sg, lut, o);
                    v[l] = q4_v4u{o[0], o[1], o[2], o[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ1_M) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 56;
                const uint32_t  s0  = q4d_le16(b + 48);
                const uint32_t  s1  = q4d_le16(b + 50);
                const uint32_t  s2  = q4d_le16(b + 52);
                const uint32_t  s3  = q4d_le16(b + 54);
                const float     d   = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u)) * w_sc;
                const uint32_t  scw = q4d_le16(b + 48 + 2 * (ib >> 1));
                const uint32_t  q32 = q4d_le32(b + 4 * ib);
                const uint32_t  hq2 = q4d_le16(b + 32 + 2 * ib);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const int      sh    = 6 * (ib & 1) + 3 * hf;
                    const float    dl    = d * (float) (int) (2u * ((scw >> sh) & 7u) + 1u);
                    const uint64_t lut_p = q4p_lut3(dl * (-1.0f + IQ1M_DELTA), dl * IQ1M_DELTA, dl * (1.0f + IQ1M_DELTA));
                    const uint64_t lut_n = q4p_lut3(dl * (-1.0f - IQ1M_DELTA), dl * (-IQ1M_DELTA), dl * (1.0f - IQ1M_DELTA));
                    const uint32_t hq    = (hq2 >> (8 * hf)) & 0xffu;
                    Q4_UNROLL
                    for (int kk = 0; kk < 2; ++kk) {
                        const int      l   = 2 * hf + kk;
                        const uint32_t idx = ((q32 >> (8 * l)) & 0xffu) | (((kk != 0) ? (hq << 4) : (hq << 8)) & 0x700u);
                        const uint64_t lut = (hq & ((kk != 0) ? 0x80u : 0x08u)) != 0u ? lut_n : lut_p;
                        uint32_t       o[4];
                        q4p_iq1_8(iq1s_grid_gpu[idx], lut, o);
                        v[l] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ2_XS) {
                const int       ib = (ks32 >> 5) & 7;
                const uint8_t * b  = wrow + (uint64_t) (ks32 >> 8) * 74;
                const float     d  = q4d_f16(q4d_le16(b)) * w_sc;
                const uint32_t  sc = b[66 + ib];
                q4_v4u          v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const float    db  = d * (0.5f + (float) ((sc >> (4 * hf)) & 15u)) * 0.25f;
                    const uint32_t dbu = q4_as_u32(db);
                    const uint32_t q32 = q4d_le32(b + 2 + 8 * ib + 4 * hf);
                    Q4_UNROLL
                    for (int kk = 0; kk < 2; ++kk) {
                        const uint32_t q    = (kk == 0) ? (q32 & 0xffffu) : (q32 >> 16);
                        const uint64_t grid = iq2xs_grid[q & 511u];
                        const uint32_t s7   = q >> 9;
                        const uint32_t sg   = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                        uint32_t       o[4];
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const float s0 = q4_as_f32(dbu ^ (((sg >> (2 * m + 0)) & 1u) << 31));
                            const float s1 = q4_as_f32(dbu ^ (((sg >> (2 * m + 1)) & 1u) << 31));
                            const float f0 = s0 * (float) (uint32_t) ((grid >> (8 * (2 * m + 0))) & 0xffu);
                            const float f1 = s1 * (float) (uint32_t) ((grid >> (8 * (2 * m + 1))) & 0xffu);
                            o[m]           = q4p_pack_h2_amd(f0, f1);
                        }
                        v[2 * hf + kk] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_Q4_K) {
                const int       jb   = (ks32 >> 5) & 7;
                const uint8_t * b    = wrow + (uint64_t) (ks32 >> 8) * 144;
                const float     d    = q4d_f16(q4d_le16(b)) * w_sc;
                const float     dmin = q4d_f16(q4d_le16(b + 2)) * w_sc;
                int             sc, mn;
                q4d_k4_scale_min(b + 4, jb, sc, mn);
                const float     dl  = d * (float) sc;
                const float     ml  = dmin * (float) mn;
                const int       sh  = (jb & 1) << 2;
                const uint8_t * qp  = b + 16 + 32 * (jb >> 1);
                q4_v4u          v[4];
                Q4_UNROLL
                for (int g = 0; g < 4; ++g) {
                    uint32_t o[4];
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const float f0 = dl * (float) ((qp[8 * g + 2 * i + 0] >> sh) & 15u) - ml;
                        const float f1 = dl * (float) ((qp[8 * g + 2 * i + 1] >> sh) & 15u) - ml;
                        o[i]           = q4p_pack_h2_amd(f0, f1);
                    }
                    v[g] = q4_v4u{o[0], o[1], o[2], o[3]};
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else if constexpr (TYPE == q4::T_IQ4_XS) {
                const int       ib  = (ks32 >> 5) & 7;
                const uint8_t * b   = wrow + (uint64_t) (ks32 >> 8) * 136;
                const float     d   = q4d_f16(q4d_le16(b)) * w_sc;
                const uint32_t  shi = q4d_le16(b + 2);
                const uint32_t  ls  = (((uint32_t) b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4);
                const float     dl  = d * (float) ((int) ls - 32);
                const uint8_t * qp  = b + 8 + 16 * ib;
                q4_v4u          v[4];
                Q4_UNROLL
                for (int hf = 0; hf < 2; ++hf) {
                    const int sh = hf << 2;
                    Q4_UNROLL
                    for (int g = 0; g < 2; ++g) {
                        uint32_t o[4];
                        Q4_UNROLL
                        for (int i = 0; i < 4; ++i) {
                            const float f0 = dl * (float) kvalues_iq4nl[(qp[8 * g + 2 * i + 0] >> sh) & 15u];
                            const float f1 = dl * (float) kvalues_iq4nl[(qp[8 * g + 2 * i + 1] >> sh) & 15u];
                            o[i]           = q4p_pack_h2_amd(f0, f1);
                        }
                        v[2 * hf + g] = q4_v4u{o[0], o[1], o[2], o[3]};
                    }
                }
                store_w_swz(cb, v[0], v[1], v[2], v[3]);
            } else {
                uint16_t tmp[32];
                q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
                const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
                store_w_swz(cb, t4[0], t4[1], t4[2], t4[3]);
            }
        } else if (w_ok && ks32 < n) {
            uint16_t tmp[32];
            q4k_pftc_decode32<TYPE>(wrow, ks32, n, w_sc, tmp);
            const q4_v4u * t4 = reinterpret_cast<const q4_v4u *>(tmp);
            store_w_swz(cb, t4[0], t4[1], t4[2], t4[3]);
        } else {
            store_w_swz(cb, zero4, zero4, zero4, zero4);
        }
        *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) c_load * Q4_PFTC_BK + b_swz0)        = xb0;
        *reinterpret_cast<q4_v4u *>(sm + SM_B_OFF + (size_t) (c_load + 32) * Q4_PFTC_BK + b_swz1) = xb1;
        q4_sync(it);

        const int kn = k0 + Q4_PFTC_BK;
        if (kn < n) {
            xb0 = (xr0 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr0 * ldk + kn + k_vec)
                      : zero4;
            xb1 = (xr1 >= 0 && kn + k_vec < ldk)
                      ? *reinterpret_cast<const q4_v4u *>(a.x16 + (int64_t) xr1 * ldk + kn + k_vec)
                      : zero4;
        }

        Q4_UNROLL
        for (int ks = 0; ks < Q4_PFTC_BK; ks += 16) {
            const q4_wmma_frag af = q4p_frag_swz64(sm, r_warp + row, ks, hi);
            Q4_UNROLL
            for (int ni = 0; ni < 4; ++ni) {
                if (ni < mt) {
                    const q4_wmma_frag bf = q4p_frag_swz64(sm + SM_B_OFF, ni * 16 + row, ks, hi);
                    acc[ni]               = q4p_mma_fast(bf, af, acc[ni]);
                }
            }
        }
        if (kn < n) {
            q4_sync(it);
        }
    }

    // Direct coalesced register-to-global epilogue (zero LDS bounce, zero epilogue barriers)
    const int rl = r_warp + row;
    if (row0 + rl < a.mm.w.n_out) {
        const float iwr   = inv_wr[rl];
        const bool  is_f8 = a.is_f8 != 0;
        const bool  fsw   = a.fuse_swiglu != 0;
        Q4_UNROLL
        for (int ni = 0; ni < 4; ++ni) {
            if (ni < mt) {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int c = ni * 16 + q4p_mma_row(i, hi);
                    if (c < ncol) {
                        const int32_t sl = slot_c[c];
                        if (sl >= 0) {
                            const float v = acc[ni][i] * iwr * inv_cs_c[c];
                            if (fsw) {
                                float * dst = a.mm.y + (int64_t) sl * a.mm.ldy + (row0 + rl);
                                const float gval = *dst;
                                *dst = q4x_silu(gval) * (is_f8 ? (v * a.mm.w.scale) : v);
                            } else {
                                q4k_tc_store(a.mm, row0 + rl, col0 + c, v, is_f8);
                            }
                        }
                    }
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

#if !defined(Q4_GPU_SYCL)
bool q4g_pf_tc_supported();
void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x = false, int32_t x_div = 1,
               bool fuse_swiglu = false, int32_t x_rows = 0);
void q4g_pf_tc_check();
#endif
