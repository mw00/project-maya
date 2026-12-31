// Project Maya - nemochonk
//
// Single-source CUDA / HIP / SYCL IQ and K-quant GPU kernels for NemoChonk.
// Block layouts and lattice tables come from third_party/ggml/ggml-common.h (MIT).
// Decoding uses exact int8x4 weights + __dp4a against block-32 Q8_0 activations (matching
// maya-ds4's exact dp4a scheme) with shared-memory codebook staging, grouped multi-token
// weight reuse, HIP RDNA3/3.5/4 BF16 WMMA prefill, and FP16 dequant for SYCL oneMKL/XMX.
#include "nc_iq_gpu.h"
#include "nc_gguf.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include <mma.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
[[maybe_unused]] __device__ __forceinline__ int nc_iq_dp4a_sm60(int a, int b, int c) {
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
[[maybe_unused]] __device__ __forceinline__ unsigned nc_iq_dp4a_sm60(unsigned a, unsigned b, unsigned c) {
    unsigned r = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
#define __dp4a(a, b, c) nc_iq_dp4a_sm60((a), (b), (c))
#endif
#endif

#if defined(MAYA_USE_SYCL)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_SYCL
#elif defined(MAYA_USE_HIP)
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace nc {
namespace {

#define NC_IQ_CK(call)                                                                                 \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            throw nc::error(std::string(#call " failed: ") + cudaGetErrorString(_e));                  \
        }                                                                                              \
    } while (0)

static inline int iq_grid_for(int n, int block) { return (n + block - 1) / block; }

__device__ __forceinline__ float iq_load_f16(const uint8_t * p) {
    const uint16_t h = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

__device__ __forceinline__ uint16_t iq_ld_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

__device__ __forceinline__ uint32_t iq_ld_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// 7 sign bits -> 8 sign bits (bit 7 = parity), identical to ggml's ksigns_iq2xs.
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    v &= 127u;
    return v | (((uint32_t) __popc(v) & 1u) << 7);
}

// Apply 4 sign bits (bits 0..3 of b) to 4 nonzero bytes in g (all grid bytes are in [1..62], so no carry).
__device__ __forceinline__ int32_t iq_sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int32_t) ((g ^ (lo * 255u)) + lo);
}

__device__ __forceinline__ float iq_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ float iq_clamped_relu2(float v) {
    const float tv = 16.0f * tanhf(v / 16.0f);
    const float rv = fmaxf(tv, 0.0f);
    return rv * rv;
}

__device__ __forceinline__ void iq_q4k_scale_min(const uint8_t * q, int j, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Per-type compile-time metadata (all 256-value super-blocks).
template <uint32_t TYPE>
struct IqTraits;

template <> struct IqTraits<T_IQ2_XXS> { static constexpr int B = 66;  static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = false; };
template <> struct IqTraits<T_IQ2_XS>  { static constexpr int B = 74;  static constexpr int TAB = 1024; static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = true;  };
template <> struct IqTraits<T_IQ2_S>   { static constexpr int B = 82;  static constexpr int TAB = 2048; static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = true;  };
template <> struct IqTraits<T_IQ3_XXS> { static constexpr int B = 98;  static constexpr int TAB = 256;  static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = false; };
template <> struct IqTraits<T_IQ3_S>   { static constexpr int B = 110; static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = false; };
template <> struct IqTraits<T_IQ4_XS>  { static constexpr int B = 136; static constexpr int TAB = 4;    static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = false; };
template <> struct IqTraits<T_Q2_K>    { static constexpr int B = 84;  static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  static constexpr bool SUB16 = true;  };
template <> struct IqTraits<T_Q3_K>    { static constexpr int B = 110; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = true;  };
template <> struct IqTraits<T_Q4_K>    { static constexpr int B = 144; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  static constexpr bool SUB16 = false; };
template <> struct IqTraits<T_Q6_K>    { static constexpr int B = 210; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; static constexpr bool SUB16 = true;  };

__device__ __forceinline__ uint32_t iq_ldg_u32(const uint32_t * p) {
#if defined(MAYA_USE_SYCL)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 iq_ldg_u32x2(const uint64_t * p) {
#if defined(MAYA_USE_SYCL)
    const uint64_t v = *p;
    return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
#else
    return __ldg(reinterpret_cast<const uint2 *>(p));
#endif
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_load_tab_nosync(uint32_t * s_tab) {
    if constexpr (!UseSmemTab || IqTraits<TYPE>::TAB <= 1) {
        (void) s_tab;
        return;
    } else if constexpr (TYPE == T_IQ2_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2xxs_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ2_XS) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2xs_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ2_S) {
        for (int i = (int) threadIdx.x; i < 1024; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2s_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ3_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) { s_tab[i] = iq_ldg_u32(&iq3xxs_grid[i]); }
    } else if constexpr (TYPE == T_IQ3_S) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) { s_tab[i] = iq_ldg_u32(&iq3s_grid[i]); }
    } else if constexpr (TYPE == T_IQ4_XS) {
        if (threadIdx.x < 4) {
            const int b = 4 * (int) threadIdx.x;
            s_tab[threadIdx.x] = (uint32_t) (uint8_t) kvalues_iq4nl[b] |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 1] << 8) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 2] << 16) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 3] << 24);
        }
    }
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_load_tab(uint32_t * s_tab) {
    if constexpr (!UseSmemTab || IqTraits<TYPE>::TAB <= 1) {
        (void) s_tab;
        return;
    }
    iq_load_tab_nosync<TYPE, UseSmemTab>(s_tab);
    __syncthreads();
}

// Warp-broadcast helper: on CUDA lane 0 loads FP16 scale(s) and shuffles.
// On HIP gfx1100, a direct uniform load coalesces in L1D inside the same s_clause as weight loads,
// eliminating the divergent lane-0 vmcnt(0) stall + ds_bpermute_b32 on every super-block!
template <uint32_t TYPE>
__device__ __forceinline__ float iq_warp_load_d(const uint8_t * __restrict__ blk, int lane) {
#if defined(MAYA_USE_HIP)
    (void) lane;
    if constexpr (TYPE == T_Q2_K)      { return iq_load_f16(blk + 80); }
    else if constexpr (TYPE == T_Q3_K) { return iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q6_K) { return iq_load_f16(blk + 208); }
    else                               { return iq_load_f16(blk); }
#else
    float d0 = 0.0f;
    if (lane == 0) {
        if constexpr (TYPE == T_Q2_K)      { d0 = iq_load_f16(blk + 80); }
        else if constexpr (TYPE == T_Q3_K) { d0 = iq_load_f16(blk + 108); }
        else if constexpr (TYPE == T_Q6_K) { d0 = iq_load_f16(blk + 208); }
        else                               { d0 = iq_load_f16(blk); }
    }
    return __shfl_sync(0xffffffffu, d0, 0);
#endif
}

template <uint32_t TYPE>
__device__ __forceinline__ float iq_warp_load_dmin(const uint8_t * __restrict__ blk, int lane) {
    if constexpr (!IqTraits<TYPE>::HAS_MIN) {
        (void) blk; (void) lane;
        return 0.0f;
    } else {
#if defined(MAYA_USE_HIP)
        (void) lane;
        if constexpr (TYPE == T_Q2_K) { return iq_load_f16(blk + 82); }
        else                          { return iq_load_f16(blk + 2); }
#else
        float m0 = 0.0f;
        if (lane == 0) {
            if constexpr (TYPE == T_Q2_K) { m0 = iq_load_f16(blk + 82); }
            else                          { m0 = iq_load_f16(blk + 2); }
        }
        return __shfl_sync(0xffffffffu, m0, 0);
#endif
    }
}

// Decode 8 consecutive weights (sub-block ib in 0..7, group l in 0..3 -> elements 32*ib + 8*l .. +7)
// into two packed int8x4 words (wlo, whi), float scale db, and optional subtracted min_v (0 for IQ/Q3_K/Q6_K).
// Exact weight value j is: db * (float)((int8_t)w[j]) - min_v.
template <uint32_t TYPE, bool UseSmemTab = true>
__device__ __forceinline__ void iq_decode8_d(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                             float d_raw, float dmin_raw,
                                             int ib, int l, int32_t & wlo, int32_t & whi, float & db, float & min_v) {
    min_v = 0.0f;
    if constexpr (TYPE == T_IQ2_XXS) {
        const float     d   = d_raw * 0.125f;
        const uint8_t * g   = blk + 2 + 8 * ib;
        const uint32_t  aux = iq_ld_u32(g + 4);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t idx = g[l];
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2xxs_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_XS) {
        const float    d  = d_raw * 0.125f;
        const uint32_t sc = blk[66 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t v   = iq_ld_u16(blk + 2 + 2 * (4 * ib + l));
        const uint32_t idx = v & 511u;
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2xs_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = iq_ksigns8(v >> 9);
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_S) {
        const float    d  = d_raw * 0.125f;
        const uint32_t sc = blk[74 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t idx = (uint32_t) blk[2 + 4 * ib + l] | (((uint32_t) blk[66 + ib] << (8 - 2 * l)) & 0x300u);
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2s_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = blk[34 + 4 * ib + l];
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const float    d   = d_raw * 0.25f;
        const uint32_t aux = iq_ld_u32(blk + 66 + 4 * ib);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        const uint32_t i0  = blk[2 + 8 * ib + 2 * l];
        const uint32_t i1  = blk[2 + 8 * ib + 2 * l + 1];
        const uint32_t g0  = UseSmemTab ? s_tab[i0] : iq_ldg_u32(&iq3xxs_grid[i0]);
        const uint32_t g1  = UseSmemTab ? s_tab[i1] : iq_ldg_u32(&iq3xxs_grid[i1]);
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_S) {
        const uint32_t sc  = blk[106 + (ib >> 1)];
        const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d_raw * (float) (1 + 2 * s);
        const uint32_t q2  = iq_ld_u16(blk + 2 + 8 * ib + 2 * l);
        const uint32_t hb  = blk[66 + ib];
        const uint32_t sgn = blk[74 + 4 * ib + l];
        const uint32_t i0  = (q2 & 255u) | ((hb << (8 - 2 * l)) & 256u);
        const uint32_t i1  = (q2 >> 8)   | ((hb << (7 - 2 * l)) & 256u);
        const uint32_t g0  = UseSmemTab ? s_tab[i0] : iq_ldg_u32(&iq3s_grid[i0]);
        const uint32_t g1  = UseSmemTab ? s_tab[i1] : iq_ldg_u32(&iq3s_grid[i1]);
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ4_XS) {
        const uint32_t shi = iq_ld_u16(blk + 2);
        const int      ls  = (int) (((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4));
        db = d_raw * (float) (ls - 32);
        const uint8_t * q   = blk + 8 + 16 * ib + (l & 1) * 8;
        const int       sh  = (l & 2) ? 4 : 0;
        uint32_t u0 = 0u, u1 = 0u;
        if constexpr (UseSmemTab) {
            const uint8_t * lut = reinterpret_cast<const uint8_t *>(s_tab);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0 |= (uint32_t) lut[(q[j]     >> sh) & 15u] << (8 * j);
                u1 |= (uint32_t) lut[(q[j + 4] >> sh) & 15u] << (8 * j);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0 |= (uint32_t) (uint8_t) kvalues_iq4nl[(q[j]     >> sh) & 15u] << (8 * j);
                u1 |= (uint32_t) (uint8_t) kvalues_iq4nl[(q[j + 4] >> sh) & 15u] << (8 * j);
            }
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q2_K) {
        const int      hf   = ib >> 2;
        const int      qt   = ib & 3;
        const uint8_t  sc   = blk[8 * hf + 2 * qt + (l >> 1)];
        db    = d_raw    * (float) (sc & 15u);
        min_v = dmin_raw * (float) (sc >> 4);
        const uint8_t * qs  = blk + 16 + 32 * hf + 8 * l;
        const int       sh  = 2 * qt;
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            u0 |= ((uint32_t) ((qs[j]     >> sh) & 3u)) << (8 * j);
            u1 |= ((uint32_t) ((qs[j + 4] >> sh) & 3u)) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q3_K) {
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   is = 8 * hf + 2 * qt + (l >> 1);
        const int   lo = (is < 8) ? (int) (blk[96 + is] & 15u) : (int) (blk[96 + is - 8] >> 4);
        const int   hi = (int) ((blk[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3u);
        db = d_raw * (float) ((lo | (hi << 4)) - 32);
        const uint8_t * qs   = blk + 32 + 32 * hf + 8 * l;
        const uint8_t * hm   = blk + 8 * l;
        const int       qsh  = 2 * qt;
        const uint8_t   hbit = (uint8_t) (1u << (4 * hf + qt));
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t v0 = (int8_t) (((qs[j]     >> qsh) & 3) - ((hm[j]     & hbit) ? 0 : 4));
            const int8_t v1 = (int8_t) (((qs[j + 4] >> qsh) & 3) - ((hm[j + 4] & hbit) ? 0 : 4));
            u0 |= ((uint32_t) (uint8_t) v0) << (8 * j);
            u1 |= ((uint32_t) (uint8_t) v1) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q4_K) {
        int sc = 0, mn = 0;
        iq_q4k_scale_min(blk + 4, ib, sc, mn);
        db    = d_raw    * (float) sc;
        min_v = dmin_raw * (float) mn;
        const uint8_t * qs = blk + 16 + 32 * (ib >> 1) + 8 * l;
        const int       sh = (ib & 1) ? 4 : 0;
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            u0 |= ((uint32_t) ((qs[j]     >> sh) & 15u)) << (8 * j);
            u1 |= ((uint32_t) ((qs[j + 4] >> sh) & 15u)) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q6_K) {
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   sc = (int) (int8_t) blk[192 + 8 * hf + 2 * qt + (l >> 1)];
        db = d_raw * (float) sc;
        const uint8_t * ql    = blk + 64 * hf + 32 * (qt & 1) + 8 * l;
        const uint8_t * qh    = blk + 128 + 32 * hf + 8 * l;
        const int       ql_sh = (qt & 2) ? 4 : 0;
        const int       qh_sh = 2 * qt;
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t v0 = (int8_t) ((((ql[j]     >> ql_sh) & 15) | (((qh[j]     >> qh_sh) & 3) << 4)) - 32);
            const int8_t v1 = (int8_t) ((((ql[j + 4] >> ql_sh) & 15) | (((qh[j + 4] >> qh_sh) & 3) << 4)) - 32);
            u0 |= ((uint32_t) (uint8_t) v0) << (8 * j);
            u1 |= ((uint32_t) (uint8_t) v1) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    }
    (void) s_tab; (void) dmin_raw;
}

template <uint32_t TYPE, bool UseSmemTab = true>
__device__ __forceinline__ void iq_decode8(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                           int ib, int l, int32_t & wlo, int32_t & whi, float & db, float & min_v) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
    iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
}

template <bool HAS_MIN>
__device__ __forceinline__ float iq_dot8_dp4a(int32_t wlo, int32_t whi, float db, float min_v,
                                              int32_t xlo, int32_t xhi, float xsc) {
    int32_t dp = __dp4a(wlo, xlo, 0);
    dp         = __dp4a(whi, xhi, dp);
    float res  = (db * xsc) * (float) dp;
    if constexpr (HAS_MIN) {
        int32_t xs = __dp4a(0x01010101, xlo, 0);
        xs         = __dp4a(0x01010101, xhi, xs);
        res -= (min_v * xsc) * (float) xs;
    }
    return res;
}

// ================================================================================================
// 1. Decode / verify-window MoE kernels (T = 1..8) — LDS codebook + RP=2 on up (no ds_bpermute)
// ================================================================================================

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_up_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                      uint64_t expert_stride, int n_in, int n_out,
                                      const int32_t * __restrict__ ids, int k,
                                      const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                      float * __restrict__ y) {
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }

    const int32_t   eid      = ids[(size_t) t * (size_t) k + (size_t) slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;  // 2 passes x 8 warps = 16 rows/block (halves LDS codebook copy overhead, zero extra LDS)
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int       warp   = (int) threadIdx.x >> 5;
    const int       lane   = (int) threadIdx.x & 31;
    const int       nb     = n_in >> 8;
    const int       ib     = lane >> 2;
    const int       l      = lane & 3;
    const size_t    rb     = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqt    = reinterpret_cast<const int32_t *>(xq + (size_t) t * (size_t) n_in);
    const float *   xdt    = xd + (size_t) t * (size_t) (n_in >> 5);
    const size_t    y_base = ((size_t) t * (size_t) k + (size_t) slot) * (size_t) n_out;

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_d<TYPE, USE_SMEM>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int     bi  = b * 8 + ib;
            const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l)]);
            const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l + 1)]);
            const float   xsc = __ldg(&xdt[bi]);
            acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            y[y_base + (size_t) row] = iq_clamped_relu2(acc);
        }
    }
}

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_down_slot_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                             uint64_t expert_stride, int n_in, int n_out,
                                             const int32_t * __restrict__ ids, const float * __restrict__ wts, int k,
                                             const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                             float * __restrict__ slot_out) {
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }

    const size_t    pair     = (size_t) t * (size_t) k + (size_t) slot;
    const int32_t   eid      = ids[pair];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const float     wt  = wts[pair];
    const int       nb  = n_in >> 8;
    const int       ib  = lane >> 2;
    const int       l   = lane & 3;
    const size_t    rb  = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqp = reinterpret_cast<const int32_t *>(xq + pair * (size_t) n_in);
    const float *   xdp = xd + pair * (size_t) (n_in >> 5);

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_d<TYPE, USE_SMEM>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int     bi  = b * 8 + ib;
            const int32_t xlo = __ldg(&xqp[(size_t) bi * 8u + (size_t) (2 * l)]);
            const int32_t xhi = __ldg(&xqp[(size_t) bi * 8u + (size_t) (2 * l + 1)]);
            const float   xsc = __ldg(&xdp[bi]);
            acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            slot_out[pair * (size_t) n_out + (size_t) row] = wt * acc;
        }
    }
}

// ================================================================================================
// 2. Grouped multi-token MoE kernels (dp4a, T >= 2 up to C = 2048/4096) — LDS codebook + RP=2 on up
// ================================================================================================

template <uint32_t TYPE, int CM, bool UseSmemTab = true>
__device__ __forceinline__ void iq_moe_up_chunk(const uint8_t * __restrict__ r, const uint32_t * __restrict__ s_tab,
                                                int nb, int row, int n_out, int k,
                                                const int32_t * __restrict__ sorted_pairs, int c0, int m,
                                                int ib, int l, int lane, int n_in,
                                                const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                float * __restrict__ y, bool wave_local) {
    int32_t pairs[CM];
    int32_t toks[CM];
    float   acc[CM];
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        const int32_t pr = (c < m) ? sorted_pairs[c0 + c] : 0;
        pairs[c] = pr;
        toks[c]  = (c < m) ? (pr / k) : 0;
        acc[c]   = 0.0f;
    }
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);
#if defined(MAYA_USE_HIP)
    if constexpr (CM == 1 && !UseSmemTab) {
        const size_t          off_q = (size_t) toks[0] * xq_st;
        const size_t          off_d = (size_t) toks[0] * xd_st;
        const int32_t *       xqt   = xq_i32 + off_q;
        const float *         xdt   = xd + off_d;
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            const uint8_t * blk0 = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const uint8_t * blk1 = blk0 + (size_t) IqTraits<TYPE>::B;
            const float d0_raw = iq_warp_load_d<TYPE>(blk0, lane);
            const float m0_raw = iq_warp_load_dmin<TYPE>(blk0, lane);
            const float d1_raw = iq_warp_load_d<TYPE>(blk1, lane);
            const float m1_raw = iq_warp_load_dmin<TYPE>(blk1, lane);
            int32_t wlo0 = 0, whi0 = 0, wlo1 = 0, whi1 = 0;
            float   db0 = 0.0f, mv0 = 0.0f, db1 = 0.0f, mv1 = 0.0f;
            iq_decode8_d<TYPE, false>(blk0, nullptr, d0_raw, m0_raw, ib, l, wlo0, whi0, db0, mv0);
            iq_decode8_d<TYPE, false>(blk1, nullptr, d1_raw, m1_raw, ib, l, wlo1, whi1, db1, mv1);
            const int bi0 = b * 8 + ib;
            const int bi1 = bi0 + 8;
            const int32_t xlo0 = __ldg(&xqt[(size_t) bi0 * 8u + (size_t) (2 * l)]);
            const int32_t xhi0 = __ldg(&xqt[(size_t) bi0 * 8u + (size_t) (2 * l) + 1u]);
            const float   xsc0 = __ldg(&xdt[bi0]);
            const int32_t xlo1 = __ldg(&xqt[(size_t) bi1 * 8u + (size_t) (2 * l)]);
            const int32_t xhi1 = __ldg(&xqt[(size_t) bi1 * 8u + (size_t) (2 * l) + 1u]);
            const float   xsc1 = __ldg(&xdt[bi1]);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo0, whi0, db0, mv0, xlo0, xhi0, xsc0);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo1, whi1, db1, mv1, xlo1, xhi1, xsc1);
        }
        if (b < nb) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_d<TYPE, false>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int    bi    = b * 8 + ib;
            const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v,
                __ldg(&xqt[q_off]), __ldg(&xqt[q_off + 1u]), __ldg(&xdt[bi]));
        }
    } else
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int c = 0; c < CM; ++c) {
            if (c < m) {
                const int32_t * xqt = xq_i32 + (size_t) toks[c] * xq_st;
                const float *   xdt = xd + (size_t) toks[c] * xd_st;
                const int32_t   xlo = __ldg(&xqt[q_off]);
                const int32_t   xhi = __ldg(&xqt[q_off + 1u]);
                const float     xsc = __ldg(&xdt[bi]);
                acc[c] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        if (c < m) {
            const float v = iq_warp_sum(acc[c]);
            if (lane == 0) {
                const size_t out_idx = wave_local ? (size_t) (c0 + c) : (size_t) pairs[c];
                y[out_idx * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v);
            }
        }
    }
}

#if !defined(MAYA_USE_SYCL)
// Ultra-lean T=1 (max_u <= 16) CUDA/HIP grouped IQ up kernel: zero CM>1 register arrays, zero SMEM, high occupancy.
template <uint32_t TYPE>
__global__ void moe_up_iq_grouped_dp4a_t1_kernel(const uint8_t * __restrict__ W,
                                                 const uint8_t * const * __restrict__ table,
                                                 uint64_t expert_stride, int n_in, int n_out, int k,
                                                 const int32_t * __restrict__ uniq_eids,
                                                 const int32_t * __restrict__ exp_off,
                                                 const int32_t * __restrict__ sorted_pairs,
                                                 const int32_t * __restrict__ d_n_uniq,
                                                 const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                 float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) { return; }

    const int    nb = n_in >> 8;
    const int    ib = lane >> 2;
    const int    l  = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const uint8_t * r = exp_base + (size_t) row * rb;
    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ++c0) {
        iq_moe_up_chunk<TYPE, 1, false>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 1, ib, l, lane, n_in, xq, xd, y, wave_local);
    }
}

// Low-register, zero-SMEM CUDA grouped IQ up kernel for MTP verify (T = 2..8):
// uses CM<=2 with __launch_bounds__(256, 4) (<=64 regs, 50-67% occupancy) instead of CM=4/16 register bloat.
template <uint32_t TYPE>
__global__ __launch_bounds__(256, 4) void moe_up_iq_grouped_dp4a_small_kernel(
                                                    const uint8_t * __restrict__ W,
                                                    const uint8_t * const * __restrict__ table,
                                                    uint64_t expert_stride, int n_in, int n_out, int k,
                                                    const int32_t * __restrict__ uniq_eids,
                                                    const int32_t * __restrict__ exp_off,
                                                    const int32_t * __restrict__ sorted_pairs,
                                                    const int32_t * __restrict__ d_n_uniq,
                                                    const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                    float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) { return; }

    const int    nb = n_in >> 8;
    const int    ib = lane >> 2;
    const int    l  = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const uint8_t * r = exp_base + (size_t) row * rb;
    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 2) {
        const int m = (p1 - c0 < 2) ? 1 : 2;
        if (m == 1) {
            iq_moe_up_chunk<TYPE, 1, false>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 1, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else {
            iq_moe_up_chunk<TYPE, 2, false>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 2, ib, l, lane, n_in, xq, xd, y, wave_local);
        }
    }
}
#endif

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_up_iq_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                              const uint8_t * const * __restrict__ table,
                                              uint64_t expert_stride, int n_in, int n_out, int k,
                                              const int32_t * __restrict__ uniq_eids,
                                              const int32_t * __restrict__ exp_off,
                                              const int32_t * __restrict__ sorted_pairs,
                                              const int32_t * __restrict__ d_n_uniq,
                                              const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                              float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 8;
    const int ib   = lane >> 2;
    const int l    = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int p0   = exp_off[u];
    const int p1   = exp_off[u + 1];

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        for (int c0 = p0; c0 < p1; c0 += 16) {
            const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
            if (m == 1) {
                iq_moe_up_chunk<TYPE, 1, USE_SMEM>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m == 2) {
                iq_moe_up_chunk<TYPE, 2, USE_SMEM>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m <= 4) {
                iq_moe_up_chunk<TYPE, 4, USE_SMEM>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m <= 8) {
                iq_moe_up_chunk<TYPE, 8, USE_SMEM>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else {
                iq_moe_up_chunk<TYPE, 16, USE_SMEM>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            }
        }
    }
}

template <uint32_t TYPE, int CM, bool UseSmemTab = true>
__device__ __forceinline__ void iq_moe_down_chunk(const uint8_t * __restrict__ r, const uint32_t * __restrict__ s_tab,
                                                  int nb, int row, int n_out,
                                                  const int32_t * __restrict__ sorted_pairs,
                                                  const float * __restrict__ wts, int c0, int m,
                                                  int ib, int l, int lane, int n_in,
                                                  const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                  float * __restrict__ slot_out, bool wave_local) {
    int32_t pairs[CM];
    float   w_arr[CM];
    float   acc[CM];
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        const int32_t pr = (c < m) ? sorted_pairs[c0 + c] : 0;
        pairs[c] = pr;
        w_arr[c] = (c < m) ? wts[pr] : 0.0f;
        acc[c]   = 0.0f;
    }
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);
#if defined(MAYA_USE_HIP)
    if constexpr (CM == 1 && !UseSmemTab) {
        const size_t    in_idx = wave_local ? (size_t) c0 : (size_t) pairs[0];
        const int32_t * xqp    = xq_i32 + in_idx * xq_st;
        const float *   xdp    = xd + in_idx * xd_st;
        int b = 0;
        for (; b + 1 < nb; b += 2) {
            const uint8_t * blk0 = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const uint8_t * blk1 = blk0 + (size_t) IqTraits<TYPE>::B;
            const float d0_raw = iq_warp_load_d<TYPE>(blk0, lane);
            const float m0_raw = iq_warp_load_dmin<TYPE>(blk0, lane);
            const float d1_raw = iq_warp_load_d<TYPE>(blk1, lane);
            const float m1_raw = iq_warp_load_dmin<TYPE>(blk1, lane);
            int32_t wlo0 = 0, whi0 = 0, wlo1 = 0, whi1 = 0;
            float   db0 = 0.0f, mv0 = 0.0f, db1 = 0.0f, mv1 = 0.0f;
            iq_decode8_d<TYPE, false>(blk0, nullptr, d0_raw, m0_raw, ib, l, wlo0, whi0, db0, mv0);
            iq_decode8_d<TYPE, false>(blk1, nullptr, d1_raw, m1_raw, ib, l, wlo1, whi1, db1, mv1);
            const int bi0 = b * 8 + ib;
            const int bi1 = bi0 + 8;
            const int32_t xlo0 = __ldg(&xqp[(size_t) bi0 * 8u + (size_t) (2 * l)]);
            const int32_t xhi0 = __ldg(&xqp[(size_t) bi0 * 8u + (size_t) (2 * l) + 1u]);
            const float   xsc0 = __ldg(&xdp[bi0]);
            const int32_t xlo1 = __ldg(&xqp[(size_t) bi1 * 8u + (size_t) (2 * l)]);
            const int32_t xhi1 = __ldg(&xqp[(size_t) bi1 * 8u + (size_t) (2 * l) + 1u]);
            const float   xsc1 = __ldg(&xdp[bi1]);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo0, whi0, db0, mv0, xlo0, xhi0, xsc0);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo1, whi1, db1, mv1, xlo1, xhi1, xsc1);
        }
        if (b < nb) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_d<TYPE, false>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int    bi    = b * 8 + ib;
            const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
            acc[0] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v,
                __ldg(&xqp[q_off]), __ldg(&xqp[q_off + 1u]), __ldg(&xdp[bi]));
        }
    } else
#endif
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int c = 0; c < CM; ++c) {
            if (c < m) {
                const size_t    in_idx = wave_local ? (size_t) (c0 + c) : (size_t) pairs[c];
                const int32_t * xqp    = xq_i32 + in_idx * xq_st;
                const float *   xdp    = xd + in_idx * xd_st;
                const int32_t   xlo    = __ldg(&xqp[q_off]);
                const int32_t   xhi    = __ldg(&xqp[q_off + 1u]);
                const float     xsc    = __ldg(&xdp[bi]);
                acc[c] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        if (c < m) {
            const float v = iq_warp_sum(acc[c]);
            if (lane == 0) {
                slot_out[(size_t) pairs[c] * (size_t) n_out + (size_t) row] = w_arr[c] * v;
            }
        }
    }
}

#if !defined(MAYA_USE_SYCL)
template <uint32_t TYPE>
__global__ void moe_down_slot_iq_grouped_dp4a_t1_kernel(const uint8_t * __restrict__ W,
                                                        const uint8_t * const * __restrict__ table,
                                                        uint64_t expert_stride, int n_in, int n_out,
                                                        const int32_t * __restrict__ uniq_eids,
                                                        const int32_t * __restrict__ exp_off,
                                                        const int32_t * __restrict__ sorted_pairs,
                                                        const int32_t * __restrict__ d_n_uniq,
                                                        const float * __restrict__ wts,
                                                        const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                        float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ++c0) {
        iq_moe_down_chunk<TYPE, 1, false>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 1, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256, 4) void moe_down_slot_iq_grouped_dp4a_small_kernel(
                                                           const uint8_t * __restrict__ W,
                                                           const uint8_t * const * __restrict__ table,
                                                           uint64_t expert_stride, int n_in, int n_out,
                                                           const int32_t * __restrict__ uniq_eids,
                                                           const int32_t * __restrict__ exp_off,
                                                           const int32_t * __restrict__ sorted_pairs,
                                                           const int32_t * __restrict__ d_n_uniq,
                                                           const float * __restrict__ wts,
                                                           const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                           float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 2) {
        const int m = (p1 - c0 < 2) ? 1 : 2;
        if (m == 1) {
            iq_moe_down_chunk<TYPE, 1, false>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 1, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else {
            iq_moe_down_chunk<TYPE, 2, false>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 2, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        }
    }
}
#endif

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_down_slot_iq_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                                     const uint8_t * const * __restrict__ table,
                                                     uint64_t expert_stride, int n_in, int n_out,
                                                     const int32_t * __restrict__ uniq_eids,
                                                     const int32_t * __restrict__ exp_off,
                                                     const int32_t * __restrict__ sorted_pairs,
                                                     const int32_t * __restrict__ d_n_uniq,
                                                     const float * __restrict__ wts,
                                                     const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                     float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

#if defined(MAYA_USE_HIP)
    constexpr int RP = 2;
#else
    constexpr int RP = 1;
#endif
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 8;
    const int ib   = lane >> 2;
    const int l    = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int p0   = exp_off[u];
    const int p1   = exp_off[u + 1];

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        for (int c0 = p0; c0 < p1; c0 += 16) {
            const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
            if (m == 1) {
                iq_moe_down_chunk<TYPE, 1, USE_SMEM>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m == 2) {
                iq_moe_down_chunk<TYPE, 2, USE_SMEM>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m <= 4) {
                iq_moe_down_chunk<TYPE, 4, USE_SMEM>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m <= 8) {
                iq_moe_down_chunk<TYPE, 8, USE_SMEM>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else {
                iq_moe_down_chunk<TYPE, 16, USE_SMEM>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            }
        }
    }
}

// ================================================================================================
// 3. HIP RDNA3/3.5/4 BF16 WMMA Grouped Prefill Kernels (BK=64, 128x64 & 64x32, 2 WGs/CU)
// ================================================================================================

#if defined(MAYA_USE_HIP)
#if defined(__GFX12__)
inline constexpr int kIqHipFragElems = 8;
#else
inline constexpr int kIqHipFragElems = 16;
#endif
using iq_hip_bf16v = short __attribute__((ext_vector_type(kIqHipFragElems)));
using iq_hip_f8v   = float __attribute__((ext_vector_type(8)));

template <class V>
__device__ __forceinline__ void iq_hip_load_frag(V * dst, const void * src) {
#if defined(__GFX12__)
    const int half = ((int) (threadIdx.x & 31) >> 4) * 16;
    __builtin_memcpy(dst, static_cast<const char *>(src) + half, 16);
#else
    __builtin_memcpy(dst, src, 32);
#endif
}

__device__ __forceinline__ void iq_hip_lds_sync() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ short iq_f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short) (u >> 16);
}

__device__ __forceinline__ iq_hip_f8v iq_hip_wmma_bf16(iq_hip_bf16v a, iq_hip_bf16v b, iq_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ int iq_hip_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

// Unpack 8 weights (l in 0..3) into packed uint4 (8 BF16 shorts).
template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ uint4 iq_unpack_8_to_bf16_u4(const uint8_t * __restrict__ blk,
                                                        const uint32_t * __restrict__ s_tab,
                                                        float d_raw, float dmin_raw, int ib, int l) {
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
    short h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            h[j]     = iq_f32_to_bf16_s(db * q0 - min_v);
            h[j + 4] = iq_f32_to_bf16_s(db * q1 - min_v);
        } else {
            h[j]     = iq_f32_to_bf16_s(db * q0);
            h[j + 4] = iq_f32_to_bf16_s(db * q1);
        }
    }
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_unpack_32_to_bf16(const uint8_t * __restrict__ blk,
                                                     const uint32_t * __restrict__ s_tab,
                                                     int ib, short * dst32) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
    uint4 * dst4 = reinterpret_cast<uint4 *>(dst32);
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        dst4[l] = iq_unpack_8_to_bf16_u4<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l);
    }
}

__device__ __forceinline__ uint4 iq_load_x_f32_to_bf16_u4(const float * __restrict__ src8) {
    const float4 f0 = *reinterpret_cast<const float4 *>(src8);
    const float4 f1 = *reinterpret_cast<const float4 *>(src8 + 4);
    short h[8];
    h[0] = iq_f32_to_bf16_s(f0.x); h[1] = iq_f32_to_bf16_s(f0.y);
    h[2] = iq_f32_to_bf16_s(f0.z); h[3] = iq_f32_to_bf16_s(f0.w);
    h[4] = iq_f32_to_bf16_s(f1.x); h[5] = iq_f32_to_bf16_s(f1.y);
    h[6] = iq_f32_to_bf16_s(f1.z); h[7] = iq_f32_to_bf16_s(f1.w);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

// High-throughput RDNA3/3.5/4 BF16 WMMA grouped IQ/K MoE kernel (128 W-rows x 64 tokens x 64 K, 256 threads).
// Mirrors moe_mxfp4_grouped_wmma_128x64_k64_kernel: <= 30.5 KiB LDS -> 2 WGs/CU for all 10 IQ/K types,
// adaptive small_m (m <= 32 keeps all 8 warps active and halves X traffic), pipelined X loads, iq_hip_lds_sync().
template <uint32_t TYPE, int TAB_WORDS, bool IS_UP>
__global__ __launch_bounds__(256, 2) void moe_iq_grouped_wmma_128x64_k64_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const float * __restrict__ latent_d,
        const short * __restrict__ x_bf16, short * __restrict__ y_bf16, float * __restrict__ slot_out) {
    constexpr bool USE_TAB = (IqTraits<TYPE>::TAB > 1 && IqTraits<TYPE>::TAB <= 512);
    __shared__ uint32_t s_tab[USE_TAB ? TAB_WORDS : 1];
    iq_load_tab<TYPE, USE_TAB>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 128;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    alignas(16) __shared__ short sm_W[128 * 72];
    alignas(16) __shared__ short sm_X[64 * 72];
    __shared__ int32_t sh_pairs[64];
    __shared__ int32_t sh_src[64];
    __shared__ float   sh_wt[64];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int w_row  = warp & 3;         // 0..3 -> 4 x 32 = 128 W rows
    const int w_col  = warp >> 2;        // 0..1 -> 2 x 16 (small_m) or 2 x 32 (full) tokens
    const int nb32   = n_in >> 5;
    const int nb256  = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * (size_t) IqTraits<TYPE>::B;

    const int w_ld_r  = tid >> 1;        // 0..127 W rows
    const int w_ld_b2 = tid & 1;         // 0..1 sub-block of 32 elems within BK=64
    const int gr_ld   = row0 + w_ld_r;
    const bool ok_w   = (gr_ld < n_out);
    const uint8_t * w_row_ptr = ok_w ? (exp_base + (size_t) gr_ld * rbytes) : nullptr;

    const int x_ld_t = tid >> 3;         // 0..31
    const int x_ld_k = (tid & 7) << 3;   // 0,8,16,24,32,40,48,56

    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < m) {
            const int32_t pr = sorted_pairs[c0 + tid];
            sh_pairs[tid] = pr;
            sh_src[tid]   = IS_UP ? (pr / k) : pr;
            if (!IS_UP) { sh_wt[tid] = wts[pr]; }
        }
        __syncthreads();

        const bool small_m = (m <= 32);
        const int  c_base  = small_m ? (w_col * 16) : (w_col * 32);
        const bool do0     = (c_base < m);
        const bool do1     = (!small_m) && (c_base + 16 < m);

        iq_hip_f8v fc00 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc01 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc10 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc11 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        const short * xp0 = (x_bf16 && x_ld_t < m)
            ? (x_bf16 + (size_t) sh_src[x_ld_t] * (size_t) n_in + x_ld_k) : nullptr;
        const short * xp1 = (x_bf16 && !small_m && x_ld_t + 32 < m)
            ? (x_bf16 + (size_t) sh_src[x_ld_t + 32] * (size_t) n_in + x_ld_k) : nullptr;
        const float * fp0 = (!x_bf16 && IS_UP && x_ld_t < m)
            ? (latent_d + (size_t) sh_src[x_ld_t] * (size_t) n_in + x_ld_k) : nullptr;
        const float * fp1 = (!x_bf16 && IS_UP && !small_m && x_ld_t + 32 < m)
            ? (latent_d + (size_t) sh_src[x_ld_t + 32] * (size_t) n_in + x_ld_k) : nullptr;

        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (nb32 >= 2) {
            if (xp0)      { xv0 = *reinterpret_cast<const uint4 *>(xp0); }
            else if (fp0) { xv0 = iq_load_x_f32_to_bf16_u4(fp0); }
            if (xp1)      { xv1 = *reinterpret_cast<const uint4 *>(xp1); }
            else if (fp1) { xv1 = iq_load_x_f32_to_bf16_u4(fp1); }
        }

        for (int b = 0; b < nb32; b += 2) {
            short * w_dst = &sm_W[w_ld_r * 72 + w_ld_b2 * 32];
            if (ok_w) {
                const uint8_t * blk = w_row_ptr + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
                iq_unpack_32_to_bf16<TYPE, USE_TAB>(blk, s_tab, (b & 7) + w_ld_b2, w_dst);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 * d4 = reinterpret_cast<uint4 *>(w_dst);
                d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
            }
            *reinterpret_cast<uint4 *>(&sm_X[x_ld_t * 72 + x_ld_k]) = xv0;
            if (!small_m) {
                *reinterpret_cast<uint4 *>(&sm_X[(x_ld_t + 32) * 72 + x_ld_k]) = xv1;
            }
            iq_hip_lds_sync();

            if (b + 2 < nb32) {
                const size_t nxt = (size_t) (b + 2) * 32u;
                if (xp0)      { xv0 = *reinterpret_cast<const uint4 *>(xp0 + nxt); }
                else if (fp0) { xv0 = iq_load_x_f32_to_bf16_u4(fp0 + nxt); }
                if (xp1)      { xv1 = *reinterpret_cast<const uint4 *>(xp1 + nxt); }
                else if (fp1) { xv1 = iq_load_x_f32_to_bf16_u4(fp1 + nxt); }
            }

            if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    iq_hip_bf16v a0, a1, b0;
                    iq_hip_load_frag(&b0, &sm_X[(c_base + l16) * 72 + kk]);
                    iq_hip_load_frag(&a0, &sm_W[(w_row * 32 + l16) * 72 + kk]);
                    iq_hip_load_frag(&a1, &sm_W[(w_row * 32 + 16 + l16) * 72 + kk]);
                    __builtin_amdgcn_sched_barrier(0);
                    fc00 = iq_hip_wmma_bf16(a0, b0, fc00);
                    fc10 = iq_hip_wmma_bf16(a1, b0, fc10);
                    if (do1) {
                        iq_hip_bf16v b1;
                        iq_hip_load_frag(&b1, &sm_X[(c_base + 16 + l16) * 72 + kk]);
                        fc01 = iq_hip_wmma_bf16(a0, b1, fc01);
                        fc11 = iq_hip_wmma_bf16(a1, b1, fc11);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            iq_hip_lds_sync();
        }

        const int gc_a = c_base + l16;
        if (do0 && gc_a < m) {
            const size_t prow = (size_t) sh_pairs[gc_a] * (size_t) n_out;
            const float  wtv  = IS_UP ? 1.0f : sh_wt[gc_a];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr_a = row0 + w_row * 32 + iq_hip_wmma_row(i, hi);
                const int gr_b = gr_a + 16;
                if constexpr (IS_UP) {
                    if (gr_a < n_out) { y_bf16[prow + gr_a] = iq_f32_to_bf16_s(iq_clamped_relu2(fc00[i])); }
                    if (gr_b < n_out) { y_bf16[prow + gr_b] = iq_f32_to_bf16_s(iq_clamped_relu2(fc10[i])); }
                } else {
                    if (gr_a < n_out) { slot_out[prow + gr_a] = wtv * fc00[i]; }
                    if (gr_b < n_out) { slot_out[prow + gr_b] = wtv * fc10[i]; }
                }
            }
        }
        const int gc_b = c_base + 16 + l16;
        if (do1 && gc_b < m) {
            const size_t prow = (size_t) sh_pairs[gc_b] * (size_t) n_out;
            const float  wtv  = IS_UP ? 1.0f : sh_wt[gc_b];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr_a = row0 + w_row * 32 + iq_hip_wmma_row(i, hi);
                const int gr_b = gr_a + 16;
                if constexpr (IS_UP) {
                    if (gr_a < n_out) { y_bf16[prow + gr_a] = iq_f32_to_bf16_s(iq_clamped_relu2(fc01[i])); }
                    if (gr_b < n_out) { y_bf16[prow + gr_b] = iq_f32_to_bf16_s(iq_clamped_relu2(fc11[i])); }
                } else {
                    if (gr_a < n_out) { slot_out[prow + gr_a] = wtv * fc01[i]; }
                    if (gr_b < n_out) { slot_out[prow + gr_b] = wtv * fc11[i]; }
                }
            }
        }
        if (c0 + 64 < p1) { __syncthreads(); }
    }
}
#endif

// ================================================================================================
// 3b. CUDA sm_70+ FP16 WMMA Tensor Core Grouped Prefill Kernels (BK=64, adaptive small_m, union smem)
// ================================================================================================
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE>
__device__ __forceinline__ void iq_load_sb_scales(const uint8_t * __restrict__ blk, float & d_raw, float & dmin_raw) {
    dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_unpack_16_to_f16_d(const uint8_t * __restrict__ blk,
                                                      const uint32_t * __restrict__ s_tab,
                                                      float d_raw, float dmin_raw,
                                                      int ib, int hb, __half * dst16) {
    uint4 * dst4 = reinterpret_cast<uint4 *>(dst16);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, hb * 2 + g, wlo, whi, db, min_v);
        alignas(16) __half2 h2[4];
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo)       - min_v, db * (float) (int8_t) (wlo >> 8)  - min_v);
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16) - min_v, db * (float) (int8_t) (wlo >> 24) - min_v);
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi)       - min_v, db * (float) (int8_t) (whi >> 8)  - min_v);
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16) - min_v, db * (float) (int8_t) (whi >> 24) - min_v);
        } else {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo),        db * (float) (int8_t) (wlo >> 8));
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16),  db * (float) (int8_t) (wlo >> 24));
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi),        db * (float) (int8_t) (whi >> 8));
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16),  db * (float) (int8_t) (whi >> 24));
        }
        dst4[g] = *reinterpret_cast<const uint4 *>(h2);
    }
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_unpack_16_to_f16(const uint8_t * __restrict__ blk,
                                                    const uint32_t * __restrict__ s_tab,
                                                    int ib, int hb, __half * dst16) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    iq_load_sb_scales<TYPE>(blk, d_raw, dmin_raw);
    iq_unpack_16_to_f16_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, hb, dst16);
}

template <uint32_t TYPE, int TAB_WORDS, bool IS_UP>
__global__ __launch_bounds__(256, 2) void moe_iq_grouped_cuda_wmma_k64_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const __half * __restrict__ x16,
        const float * __restrict__ x16_scale, __half * __restrict__ y_h, float * __restrict__ slot_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    (void) TAB_WORDS;
    constexpr bool USE_TAB = false;

    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[128 * 72];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[128];
    __shared__ int32_t s_src[128];
    __shared__ float   s_sc[128];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int w_row4 = warp & 3;   // 4x2 warp grid for m <= 64
    const int w_col4 = warp >> 2;
    const int w_row2 = warp & 1;   // 2x4 warp grid for 65..128 (2x2 WMMA tiles/warp -> 64x128)
    const int w_col2 = warp >> 1;
    const int nb32   = n_in >> 5;
    const int nb256  = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * (size_t) IqTraits<TYPE>::B;
    const int p0     = exp_off[u];
    const int p1     = exp_off[u + 1];

    const int rr   = tid >> 2;         // 0..63 W rows
    const int bi   = (tid >> 1) & 1;   // 0..1 sub-block within BK=64
    const int hb   = tid & 1;          // 0..1 half sub-block (16 elems)
    const int gr_w = row0 + rr;
    const uint8_t * w_row_ptr = (gr_w < n_out) ? (exp_base + (size_t) gr_w * rbytes) : nullptr;
    __half * wd = sm.ab.W + rr * 72 + bi * 32 + hb * 16;

    const int xt = tid >> 3;           // 0..31
    const int xc = (tid & 7) << 3;     // 0, 8, ..., 56

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc[2][2];

    for (int c0 = p0; c0 < p1; c0 += 128) {
        const int m = (p1 - c0 < 128) ? (p1 - c0) : 128;
        if (tid < 128) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                if constexpr (IS_UP) {
                    const int32_t tk = pr / k;
                    s_src[tid] = tk;
                    s_sc[tid]  = __ldg(&x16_scale[tk]);
                } else {
                    s_src[tid] = pr;
                    s_sc[tid]  = __ldg(&wts[pr]);
                }
            } else {
                s_pairs[tid] = 0; s_src[tid] = 0; s_sc[tid] = 0.0f;
            }
        }
        __syncthreads();
        const bool big_m   = (m > 64);
        const bool small_m = (m <= 32);
        wmma::fill_fragment(fc[0][0], 0.0f);
        if (!small_m) { wmma::fill_fragment(fc[0][1], 0.0f); }
        if (big_m) {
            wmma::fill_fragment(fc[1][0], 0.0f);
            wmma::fill_fragment(fc[1][1], 0.0f);
        }
        const bool do0 = big_m ? (w_col2 * 32 < m) : (small_m ? (w_col4 * 16 < m) : (w_col4 * 32 < m));
        const bool do1 = big_m ? (w_col2 * 32 + 16 < m) : ((!small_m) && (w_col4 * 32 + 16 < m));

        float d_raw = 0.0f, dmin_raw = 0.0f;
        for (int b = 0; b < nb32; b += 2) {
            if (w_row_ptr) {
                const uint8_t * blk = w_row_ptr + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
                if ((b & 7) == 0) {
                    iq_load_sb_scales<TYPE>(blk, d_raw, dmin_raw);
                }
                iq_unpack_16_to_f16_d<TYPE, USE_TAB>(blk, nullptr, d_raw, dmin_raw, (b & 7) + bi, hb, wd);
            } else {
                uint4 * dst4 = reinterpret_cast<uint4 *>(wd);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t k_off = (size_t) b * 32u + (size_t) xc;
            *reinterpret_cast<uint4 *>(sm.ab.X + xt * 72 + xc) = (xt < m)
                ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[xt] * (size_t) n_in + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
            if (!small_m) {
                const int tt1 = xt + 32;
                *reinterpret_cast<uint4 *>(sm.ab.X + tt1 * 72 + xc) = (tt1 < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt1] * (size_t) n_in + k_off))
                    : make_uint4(0u, 0u, 0u, 0u);
                if (big_m) {
                    const int tt2 = xt + 64;
                    *reinterpret_cast<uint4 *>(sm.ab.X + tt2 * 72 + xc) = (tt2 < m)
                        ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt2] * (size_t) n_in + k_off))
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (m > 96) {
                        const int tt3 = xt + 96;
                        *reinterpret_cast<uint4 *>(sm.ab.X + tt3 * 72 + xc) = (tt3 < m)
                            ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt3] * (size_t) n_in + k_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            if (big_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row2 * 32 + 0)  * 72 + kk, 72);
                        wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row2 * 32 + 16) * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col2 * 32 + 0)  * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                        wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
                        if (do1) {
                            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col2 * 32 + 16) * 72 + kk, 72);
                            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
                        }
                    }
                }
            } else if (small_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + w_col4 * 16 * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    }
                }
            } else if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                    wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col4 * 32 + 0) * 72 + kk, 72);
                    wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    if (do1) {
                        wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col4 * 32 + 16) * 72 + kk, 72);
                        wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                    }
                }
            }
            __syncthreads();
        }

        float * warp_C = sm.C + warp * 256;
        auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float> & fr,
                              int r_off, int c_off) {
            wmma::store_matrix_sync(warp_C, fr, 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lc = c_off + (e >> 4);
                const int lr = e & 15;
                const int gr = row0 + r_off + lr;
                if (gr < n_out && lc < m) {
                    const float v = warp_C[e] * s_sc[lc];
                    if constexpr (IS_UP) {
                        y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(iq_clamped_relu2(v));
                    } else {
                        slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
            __syncwarp();
        };
        if (big_m) {
            if (do0) {
                store_tile(fc[0][0], w_row2 * 32 + 0,  w_col2 * 32 + 0);
                store_tile(fc[1][0], w_row2 * 32 + 16, w_col2 * 32 + 0);
            }
            if (do1) {
                store_tile(fc[0][1], w_row2 * 32 + 0,  w_col2 * 32 + 16);
                store_tile(fc[1][1], w_row2 * 32 + 16, w_col2 * 32 + 16);
            }
        } else {
            const int c_base = small_m ? (w_col4 * 16) : (w_col4 * 32);
            if (do0) { store_tile(fc[0][0], w_row4 * 16, c_base); }
            if (do1) { store_tile(fc[0][1], w_row4 * 16, c_base + 16); }
        }
        if (c0 + 128 < p1) { __syncthreads(); }
    }
#else
    (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x16; (void) x16_scale; (void) y_h; (void) slot_out;
#endif
}
#endif

// ================================================================================================
// 4. Dequantize IQ / K-quant rows to FP16 (SYCL oneMKL / XMX prefill + dense Q6_K) — 0 LDS, uint4 stores
// ================================================================================================

template <uint32_t TYPE>
__global__ void dequant_iq_to_f16_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                         int row0, int n_rows, int n_in, float w_scale) {
    const int nb256 = n_in >> 8;
    const int warp  = (int) threadIdx.x >> 5;
    const int lane  = (int) threadIdx.x & 31;
    const int blk_g = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int tot_b = n_rows * nb256;
    if (blk_g >= tot_b) { return; }

    const int lr  = blk_g / nb256;
    const int b   = blk_g - lr * nb256;
    const int gr  = row0 + lr;
    const int ib  = lane >> 2;
    const int l   = lane & 3;
    const uint8_t * blk = W + ((size_t) gr * (size_t) nb256 + (size_t) b) * (size_t) IqTraits<TYPE>::B;

    const float d0  = iq_warp_load_d<TYPE>(blk, lane);
    const float dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8_d<TYPE, false>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);

    const float sc_db = db * w_scale;
    alignas(16) __half h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            const float sc_min = min_v * w_scale;
            h[j]     = __float2half(sc_db * q0 - sc_min);
            h[j + 4] = __float2half(sc_db * q1 - sc_min);
        } else {
            h[j]     = __float2half(sc_db * q0);
            h[j + 4] = __float2half(sc_db * q1);
        }
    }
    __half * out = dst + (size_t) lr * (size_t) n_in + (size_t) b * 256u + (size_t) lane * 8u;
    *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(h);
}

// ================================================================================================
// 5. Dense / single-matrix dp4a GEMM (T <= 8) and Q6_K embedding lookup
// ================================================================================================

template <uint32_t TYPE, int NT, bool RELU2>
__global__ void gemm_iq_dp4a_tile_kernel(const uint8_t * __restrict__ W,
                                         const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                         float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb     = n_in >> 8;
    const int       ib     = lane >> 2;
    const int       l      = lane & 3;
    const uint8_t * r      = W + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d0  = iq_warp_load_d<TYPE>(blk, lane);
        const float     dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, false>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                const int32_t * xqt = xq_i32 + (size_t) t * xq_st;
                const float *   xdt = xd + (size_t) t * xd_st;
                const int32_t   xlo = __ldg(&xqt[q_off]);
                const int32_t   xhi = __ldg(&xqt[q_off + 1u]);
                const float     xsc = __ldg(&xdt[bi]);
                acc[t] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            float v = iq_warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (RELU2) { v = iq_clamped_relu2(v); }
                y[(size_t) t * (size_t) y_stride + (size_t) row] = v;
            }
        }
    }
}

__global__ void embed_q6_k_kernel(const uint8_t * __restrict__ row, float * __restrict__ dst, int E, int S) {
    const int nb256 = E >> 8;
    const int tid   = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int b     = tid >> 5;
    const int lane  = tid & 31;
    if (b >= nb256) { return; }
    const int ib = lane >> 2;
    const int l  = lane & 3;
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    uint32_t dummy = 0u;
    iq_decode8<T_Q6_K>(row + (size_t) b * 210u, &dummy, ib, l, wlo, whi, db, min_v);
    const int base = b * 256 + lane * 8;
    for (int s = 0; s < S; ++s) {
        float * out = dst + (size_t) s * (size_t) E + (size_t) base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j]     = db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
            out[j + 4] = db * (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        }
    }
}

__global__ void embed_tokens_q6_k_kernel(const uint8_t * __restrict__ table, uint64_t rb,
                                         const int32_t * __restrict__ d_tokens,
                                         float * __restrict__ dst, int E, int S) {
    const int t     = (int) blockIdx.y;
    const int nb256 = E >> 8;
    const int tid   = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int b     = tid >> 5;
    const int lane  = tid & 31;
    if (b >= nb256) { return; }
    const uint8_t * row = table + (size_t) d_tokens[t] * (size_t) rb;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    uint32_t dummy = 0u;
    iq_decode8<T_Q6_K>(row + (size_t) b * 210u, &dummy, ib, l, wlo, whi, db, min_v);
    const int base = b * 256 + lane * 8;
    for (int s = 0; s < S; ++s) {
        float * out = dst + ((size_t) t * (size_t) S + (size_t) s) * (size_t) E + (size_t) base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j]     = db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
            out[j + 4] = db * (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        }
    }
}

// ================================================================================================
// 6. Standalone unit-test helpers (Q8_0 activation quant + CSR grouping)
// ================================================================================================

__global__ void iq_test_quant_x_q8_kernel(const float * __restrict__ x, int x_stride,
                                          int8_t * __restrict__ xq, float * __restrict__ xd, int n_in) {
    const int row  = (int) blockIdx.y;
    const int b    = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 5;
    if (b >= nb) { return; }
    const float v = x[(size_t) row * (size_t) x_stride + (size_t) b * 32u + (size_t) lane];
    float am = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) { am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off)); }
    am = __shfl_sync(0xffffffffu, am, 0);
    const float d   = am / 127.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) { q = 127; } else if (q < -127) { q = -127; }
    xq[(size_t) row * (size_t) n_in + (size_t) b * 32u + (size_t) lane] = (int8_t) q;
    if (lane == 0) { xd[(size_t) row * (size_t) nb + (size_t) b] = d; }
}

__global__ void iq_test_group_pairs_kernel(const int32_t * __restrict__ ids, int n_pairs, int n_exp,
                                           int32_t * __restrict__ uniq_eids, int32_t * __restrict__ exp_off,
                                           int32_t * __restrict__ sorted_pairs, int32_t * __restrict__ d_n_uniq) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    const int tid = (int) threadIdx.x;
    for (int e = tid; e < n_exp; e += (int) blockDim.x) { s_cnt[e] = 0; }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += (int) blockDim.x) {
        const int32_t eid = ids[i];
        if (eid >= 0 && eid < n_exp) { atomicAdd(&s_cnt[eid], 1); }
    }
    __syncthreads();
    if (tid == 0) {
        int u = 0, off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = s_cnt[e];
            s_cur[e] = off;
            if (c > 0) {
                uniq_eids[u] = e;
                exp_off[u]   = off;
                ++u;
                off += c;
            }
        }
        exp_off[u] = off;
        *d_n_uniq  = u;
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += (int) blockDim.x) {
        const int32_t eid = ids[i];
        if (eid >= 0 && eid < n_exp) {
            const int pos = atomicAdd(&s_cur[eid], 1);
            sorted_pairs[pos] = i;
        }
    }
}


// ================================================================================================
// 3. Tiled grouped MoE kernels (dp4a): prompt reading on CUDA GPUs without WMMA (Pascal)
// ================================================================================================
// A block takes 16 * RM output rows of one expert and that expert's (token, expert) pairs in tiles of 16 * PN, and
// walks the dot product in 64-value slices. Each slice's weight rows are decoded to int8 in shared memory once and
// the tile's int8 activations are staged once (gathered through sorted_pairs); each thread accumulates an RM-row x
// PN-pair block in registers across the whole dot product, with no warp reductions. The slices are double-buffered:
// a thread issues its global loads for slice s + 1 into registers (IQ3_S's scale, grid-index, high-bit and sign
// bytes, two words a row, and its share of the activations) before computing slice s from shared memory, then
// decodes them into the other buffer, so one barrier a slice and the loads overlap the dp4a work. The grouped
// kernels above give each output row a warp and re-read every pair's activations for every row.
//
// IQ3_S only for now: one scale per 32 values (db in iq_decode8 depends on ib alone), so a 32-value sub-block is 8
// dp4a and one scaled add. Thread tx owns rows tx + 16 i, so a warp's 16 consecutive rows write one 64-byte run per
// pair. Routing is skewed (Mistral 5 Nano, a 2K prompt: 12% of the experts take half the pairs, a quarter take 8 or
// fewer), so the launcher runs this twice, a narrow tile for the experts with few pairs and a wide one for the rest;
// a block whose expert is in the other class returns at once.
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
constexpr int kTiKS = 64;                  // int8 values a slice

__device__ __forceinline__ uint32_t iq_ldg_u32_b(const uint8_t * p) {
    return (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
           ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
}

template <uint32_t TYPE, int TAB_WORDS, int RM, int PN, bool DOWN>
__global__ __launch_bounds__(256) void moe_iq_tiled_dp4a_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table, uint64_t expert_stride,
        int n_in, int n_out, int k, const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, bool wave_local, int min_pairs, int max_pairs) {
    static_assert(TYPE == T_IQ3_S || TYPE == T_IQ2_XXS || TYPE == T_IQ2_S,
                  "the tiled grouped MoE kernel supports IQ2_XXS, IQ2_S, and IQ3_S");
    constexpr int BM       = 16 * RM;                                // output rows a block
    constexpr int BN       = 16 * PN;                                // pairs a tile
    constexpr int KW       = kTiKS / 4;                              // int32 words a staged row
    constexpr int SW       = KW + 1;                                 // + 1 against bank conflicts
    constexpr int NS_X     = kTiKS / 32;                             // 32-value Q8_0 activation sub-blocks a slice
    constexpr int NS_W     = IqTraits<TYPE>::SUB16 ? 4 : 2;          // weight scale sub-blocks a slice (16 or 32 elems)
    constexpr int W_PER_SB = KW / NS_W;                              // int32 words per weight sub-block
    constexpr int SPB      = 256 / kTiKS;                            // slices a super-block
    constexpr int LPR      = 32 / SPB;                               // lanes that decode one row's slice (8 values each)
    constexpr int NPASS    = BM / (8 * SPB);                         // rows a lane decodes a slice
    constexpr int XW       = (BN * KW + 255) / 256;
    constexpr int XD       = (BN * NS_X + 255) / 256;
    constexpr int B        = IqTraits<TYPE>::B;
    static_assert(BM % (8 * SPB) == 0, "a block's rows divide into warp passes");
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int p0 = exp_off[u], p1 = exp_off[u + 1];
    if (p1 - p0 < min_pairs || p1 - p0 > max_pairs) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ uint32_t s_tab[TAB_WORDS];
    __shared__ int32_t  sW[2][BM * SW];
    __shared__ int32_t  sX[2][BN * SW];
    __shared__ float    sWd[2][BM * NS_W];
    __shared__ float    sXd[2][BN * NS_X];
    __shared__ int32_t  sIn[BN];
    __shared__ int32_t  sOut[BN];
    __shared__ float    sWt[BN];
    iq_load_tab<TYPE, true>(s_tab);

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int dr   = lane / LPR, q = lane % LPR, l = q & 3, qb = q >> 2;
    const int tx   = tid & 15, ty = tid >> 4;
    const int row0 = (int) blockIdx.x * BM;
    const int nb   = n_in >> 8, nst = nb * SPB;
    const size_t rb = (size_t) nb * (size_t) B;
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_w  = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);

    for (int c0 = p0; c0 < p1; c0 += BN) {
        const int m = min(BN, p1 - c0);
        __syncthreads();
        for (int c = tid; c < BN; c += 256) {
            int32_t in_i = 0, out_i = 0;
            float   wt   = 0.0f;
            if (c < m) {
                const int32_t pr = sorted_pairs[c0 + c];
                if constexpr (DOWN) {
                    in_i  = wave_local ? (c0 + c) : pr;
                    out_i = pr;
                    wt    = wts[pr];
                } else {
                    in_i  = pr / k;
                    out_i = wave_local ? (c0 + c) : pr;
                }
            }
            sIn[c] = in_i; sOut[c] = out_i; sWt[c] = wt;
        }
        __syncthreads();
        uint32_t ra[NPASS], rbits[NPASS];
        int32_t  xr[XW];
        float    xdr[XD];
        auto fetch = [&](int st) {
            const int b = st / SPB, h = st % SPB, ib = h * NS_X + qb;
            #pragma unroll
            for (int n = 0; n < NPASS; ++n) {
                const int row = row0 + warp * SPB + dr + n * 8 * SPB;
                uint32_t A = 0u, Bb = 0u;
                if (row < n_out) {
                    const uint8_t * blk = exp_base + (size_t) row * rb + (size_t) b * (size_t) B;
                    const uint32_t d16 = (uint32_t) __ldg(blk) | ((uint32_t) __ldg(blk + 1) << 8);
                    if constexpr (TYPE == T_IQ3_S) {
                        const uint32_t q2  = (uint32_t) __ldg(blk + 2 + 8 * ib + 2 * l) |
                                             ((uint32_t) __ldg(blk + 3 + 8 * ib + 2 * l) << 8);
                        A  = d16 | (q2 << 16);
                        Bb = (uint32_t) __ldg(blk + 106 + (ib >> 1)) | ((uint32_t) __ldg(blk + 66 + ib) << 8) |
                             ((uint32_t) __ldg(blk + 74 + 4 * ib + l) << 16);
                    } else if constexpr (TYPE == T_IQ2_XXS) {
                        const uint8_t * g = blk + 2 + 8 * ib;
                        const uint32_t idx = (uint32_t) __ldg(g + l);
                        A  = d16 | (idx << 16);
                        Bb = iq_ldg_u32_b(g + 4);
                    } else {  // T_IQ2_S
                        const uint32_t qs  = (uint32_t) __ldg(blk + 2 + 4 * ib + l);
                        const uint32_t sgn = (uint32_t) __ldg(blk + 34 + 4 * ib + l);
                        A  = d16 | (qs << 16) | (sgn << 24);
                        Bb = (uint32_t) __ldg(blk + 66 + ib) | ((uint32_t) __ldg(blk + 74 + ib) << 8);
                    }
                }
                ra[n] = A; rbits[n] = Bb;
            }
            #pragma unroll
            for (int n = 0; n < XW; ++n) {
                const int e = tid + 256 * n, c = e / KW, wd = e % KW;
                xr[n] = (e < BN * KW && c < m)
                    ? __ldg(&xq32[(size_t) sIn[c] * xq_w + (size_t) b * 64u + (size_t) (h * KW + wd)]) : 0;
            }
            #pragma unroll
            for (int n = 0; n < XD; ++n) {
                const int e = tid + 256 * n, c = e / NS_X, sb = e % NS_X;
                xdr[n] = (e < BN * NS_X && c < m)
                    ? __ldg(&xd[(size_t) sIn[c] * xd_st + (size_t) b * 8u + (size_t) (h * NS_X + sb)]) : 0.0f;
            }
        };
        auto store = [&](int st, int buf) {
            const int ib = (st % SPB) * NS_X + qb;
            const int lw = qb * 8 + 2 * l;
            #pragma unroll
            for (int n = 0; n < NPASS; ++n) {
                const int rr = warp * SPB + dr + n * 8 * SPB;
                const uint32_t A = ra[n], Bb = rbits[n];
                const float    d = __half2float(__ushort_as_half((unsigned short) (A & 0xffffu)));
                if constexpr (TYPE == T_IQ3_S) {
                    const uint32_t q2  = A >> 16, sc = Bb & 255u, hb = (Bb >> 8) & 255u, sgn = (Bb >> 16) & 255u;
                    const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
                    const uint32_t i0  = (q2 & 255u) | ((hb << (8 - 2 * l)) & 256u);
                    const uint32_t i1  = (q2 >> 8)   | ((hb << (7 - 2 * l)) & 256u);
                    sW[buf][rr * SW + lw]     = iq_sgn4(s_tab[i0], sgn);
                    sW[buf][rr * SW + lw + 1] = iq_sgn4(s_tab[i1], sgn >> 4);
                    if (l == 0) { sWd[buf][rr * NS_W + qb] = d * (float) (1 + 2 * s); }
                } else if constexpr (TYPE == T_IQ2_XXS) {
                    const uint32_t idx = (A >> 16) & 255u;
                    const uint32_t aux = Bb;
                    const uint32_t glo = s_tab[2u * idx];
                    const uint32_t ghi = s_tab[2u * idx + 1u];
                    const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
                    sW[buf][rr * SW + lw]     = iq_sgn4(glo, sgn);
                    sW[buf][rr * SW + lw + 1] = iq_sgn4(ghi, sgn >> 4);
                    if (l == 0) { sWd[buf][rr * NS_W + qb] = (d * 0.125f) * (float) (2 * (int) (aux >> 28) + 1); }
                } else {  // T_IQ2_S
                    (void) ib;
                    const uint32_t qs  = (A >> 16) & 255u;
                    const uint32_t sgn = A >> 24;
                    const uint32_t qh  = Bb & 255u;
                    const uint32_t sc  = (Bb >> 8) & 255u;
                    const uint32_t idx = qs | ((qh << (8 - 2 * l)) & 0x300u);
                    const uint32_t glo = s_tab[2u * idx];
                    const uint32_t ghi = s_tab[2u * idx + 1u];
                    sW[buf][rr * SW + lw]     = iq_sgn4(glo, sgn);
                    sW[buf][rr * SW + lw + 1] = iq_sgn4(ghi, sgn >> 4);
                    if ((l & 1) == 0) {
                        const int s = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
                        sWd[buf][rr * NS_W + qb * 2 + (l >> 1)] = (d * 0.125f) * (float) (2 * s + 1);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < XW; ++n) {
                const int e = tid + 256 * n;
                if (e < BN * KW) { sX[buf][(e / KW) * SW + e % KW] = xr[n]; }
            }
            #pragma unroll
            for (int n = 0; n < XD; ++n) {
                const int e = tid + 256 * n;
                if (e < BN * NS_X) { sXd[buf][(e / NS_X) * NS_X + e % NS_X] = xdr[n]; }
            }
        };
        float facc[RM][PN];
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            #pragma unroll
            for (int j = 0; j < PN; ++j) { facc[i][j] = 0.0f; }
        }
        fetch(0);
        store(0, 0);
        __syncthreads();
        for (int st = 0; st < nst; ++st) {
            const int buf = st & 1;
            if (st + 1 < nst) { fetch(st + 1); }
            #pragma unroll
            for (int sb = 0; sb < NS_W; ++sb) {
                int32_t acc[RM][PN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { acc[i][j] = 0; }
                }
                #pragma unroll
                for (int wd = 0; wd < W_PER_SB; ++wd) {
                    int32_t wv[RM], xv[PN];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) { wv[i] = sW[buf][(tx + 16 * i) * SW + sb * W_PER_SB + wd]; }
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { xv[j] = sX[buf][(ty * PN + j) * SW + sb * W_PER_SB + wd]; }
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < PN; ++j) { acc[i][j] = __dp4a(wv[i], xv[j], acc[i][j]); }
                    }
                }
                const int xsb = IqTraits<TYPE>::SUB16 ? (sb >> 1) : sb;
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float wd_s = sWd[buf][(tx + 16 * i) * NS_W + sb];
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) {
                        facc[i][j] += (wd_s * sXd[buf][(ty * PN + j) * NS_X + xsb]) * (float) acc[i][j];
                    }
                }
            }
            if (st + 1 < nst) { store(st + 1, buf ^ 1); }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < PN; ++j) {
            const int c = ty * PN + j;
            if (c >= m) { continue; }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int row = row0 + tx + 16 * i;
                if (row >= n_out) { continue; }
                const float v = facc[i][j];
                y[(size_t) sOut[c] * (size_t) n_out + (size_t) row] = DOWN ? sWt[c] * v : iq_clamped_relu2(v);
            }
        }
    }
}

// Dense / single-matrix shared-memory double-buffered tiled dp4a GEMM for prompt reading (T > 8) on CUDA
// GPUs without WMMA (e.g. Pascal sm_61): handles Q6_K, Q4_K, and all other IQ/K dense matrices in one pass
// over quantized activations (eliminating 8-token weight re-reads and repeated activation quant launches).
template <uint32_t TYPE, int TAB_WORDS, int RM, int PN, bool RELU2>
__global__ __launch_bounds__(256) void gemm_iq_tiled_dp4a_kernel(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    constexpr int  BM       = 16 * RM;
    constexpr int  BN       = 16 * PN;
    constexpr int  KW       = kTiKS / 4;
    constexpr int  SW       = KW + 1;
    constexpr int  NS_X     = kTiKS / 32;
    constexpr int  NS_W     = IqTraits<TYPE>::SUB16 ? 4 : 2;
    constexpr int  W_PER_SB = KW / NS_W;
    constexpr bool HAS_MIN  = IqTraits<TYPE>::HAS_MIN;
    constexpr int  SPB      = 256 / kTiKS;
    constexpr int  LPR      = 32 / SPB;
    constexpr int  NPASS    = BM / (8 * SPB);
    constexpr int  B        = IqTraits<TYPE>::B;
    constexpr int  MIN_BUF  = HAS_MIN ? 2 : 1;
    constexpr int  MIN_W_SZ = HAS_MIN ? (BM * NS_W) : 1;
    constexpr int  MIN_X_SZ = HAS_MIN ? (BN * NS_W) : 1;
    static_assert(BM % (8 * SPB) == 0, "a block's rows divide into warp passes");
    static_assert(PN == 2 || PN == 4, "dense tiled dp4a expects PN in {2, 4}");

    const int row0 = (int) blockIdx.x * BM;
    const int t0   = (int) blockIdx.y * BN;
    if (row0 >= n_out || t0 >= T) { return; }

    __shared__ uint32_t s_tab[TAB_WORDS];
    __shared__ int32_t  sW[2][BM * SW];
    __shared__ int32_t  sX[2][BN * SW];
    __shared__ float    sWd[2][BM * NS_W];
    __shared__ float    sXd[2][BN * NS_X];
    __shared__ float    sWmin[MIN_BUF][MIN_W_SZ];
    __shared__ float    sXsum[MIN_BUF][MIN_X_SZ];
    iq_load_tab<TYPE, true>(s_tab);

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int dr   = lane / LPR, q = lane % LPR, l = q & 3, qb = q >> 2;
    const int tx   = tid & 15, ty = tid >> 4;
    const int nb   = n_in >> 8, nst = nb * SPB;
    const size_t rb    = (size_t) nb * (size_t) B;
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_w  = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);

    // Weight fetch registers (raw bytes for Q6_K/Q4_K to overlap loads with dp4a; decoded regs for generic fallback)
    uint32_t r0[NPASS], r1[NPASS], r2[NPASS], r3[NPASS], r4[NPASS];
    float    rf0[NPASS], rf1[NPASS];
    int4     xv4{};
    int2     xv2{};
    float    xdr = 0.0f;

    auto fetch = [&](int st) {
        const int b = st / SPB, h = st % SPB, ib = h * NS_X + qb;
        #pragma unroll
        for (int n = 0; n < NPASS; ++n) {
            const int row = row0 + warp * SPB + dr + n * 8 * SPB;
            if constexpr (TYPE == T_Q6_K) {
                uint32_t ql0 = 0u, ql1 = 0u, qh0 = 0u, qh1 = 0u, meta = 0u;
                if (row < n_out) {
                    const uint8_t * blk = W + (size_t) row * rb + (size_t) b * (size_t) B;
                    const int hf = ib >> 2, qt = ib & 3;
                    const uint8_t * ql = blk + 64 * hf + 32 * (qt & 1) + 8 * l;
                    const uint8_t * qh = blk + 128 + 32 * hf + 8 * l;
                    ql0 = iq_ldg_u32_b(ql);
                    ql1 = iq_ldg_u32_b(ql + 4);
                    qh0 = iq_ldg_u32_b(qh);
                    qh1 = iq_ldg_u32_b(qh + 4);
                    const uint32_t d16 = (uint32_t) __ldg(blk + 208) | ((uint32_t) __ldg(blk + 209) << 8);
                    const uint32_t sc  = (uint32_t) __ldg(blk + 192 + 8 * hf + 2 * qt + (l >> 1));
                    meta = d16 | (sc << 16);
                }
                r0[n] = ql0; r1[n] = ql1; r2[n] = qh0; r3[n] = qh1; r4[n] = meta;
                rf0[n] = 0.0f; rf1[n] = 0.0f;
            } else if constexpr (TYPE == T_Q4_K) {
                uint32_t qs0 = 0u, qs1 = 0u, dm = 0u, sm = 0u;
                if (row < n_out) {
                    const uint8_t * blk = W + (size_t) row * rb + (size_t) b * (size_t) B;
                    const uint8_t * qs  = blk + 16 + 32 * (ib >> 1) + 8 * l;
                    qs0 = iq_ldg_u32_b(qs);
                    qs1 = iq_ldg_u32_b(qs + 4);
                    dm  = iq_ldg_u32_b(blk);
                    uint32_t sc = 0u, mn = 0u;
                    if (ib < 4) {
                        sc = (uint32_t) (__ldg(blk + 4 + ib) & 63u);
                        mn = (uint32_t) (__ldg(blk + 8 + ib) & 63u);
                    } else {
                        const uint32_t b1 = (uint32_t) __ldg(blk + 8 + ib);
                        sc = (b1 & 15u) | (((uint32_t) __ldg(blk + ib) >> 6) << 4);
                        mn = (b1 >> 4)  | (((uint32_t) __ldg(blk + 4 + ib) >> 6) << 4);
                    }
                    sm = sc | (mn << 8);
                }
                r0[n] = qs0; r1[n] = qs1; r2[n] = dm; r3[n] = sm; r4[n] = 0u;
                rf0[n] = 0.0f; rf1[n] = 0.0f;
            } else {
                int32_t wlo = 0, whi = 0;
                float   db  = 0.0f, min_v = 0.0f;
                if (row < n_out) {
                    const uint8_t * blk = W + (size_t) row * rb + (size_t) b * (size_t) B;
                    iq_decode8<TYPE, true>(blk, s_tab, ib, l, wlo, whi, db, min_v);
                }
                r0[n] = (uint32_t) wlo; r1[n] = (uint32_t) whi; r2[n] = 0u; r3[n] = 0u; r4[n] = 0u;
                rf0[n] = db; rf1[n] = min_v;
            }
        }
        if constexpr (PN == 4) {
            const int xc  = tid >> 2;
            const int xq4 = tid & 3;
            const int tok = t0 + xc;
            xv4 = (tok < T)
                ? __ldg(reinterpret_cast<const int4 *>(xq32 + (size_t) tok * xq_w + (size_t) b * 64u + (size_t) (h * KW)) + xq4)
                : make_int4(0, 0, 0, 0);
        } else {
            const int xc  = tid >> 3;
            const int xq8 = tid & 7;
            const int tok = t0 + xc;
            xv2 = (tok < T)
                ? __ldg(reinterpret_cast<const int2 *>(xq32 + (size_t) tok * xq_w + (size_t) b * 64u + (size_t) (h * KW)) + xq8)
                : make_int2(0, 0);
        }
        if (tid < BN * NS_X) {
            const int xc = tid / NS_X;
            const int sb = tid % NS_X;
            const int tok = t0 + xc;
            xdr = (tok < T)
                ? __ldg(&xd[(size_t) tok * xd_st + (size_t) b * 8u + (size_t) (h * NS_X + sb)]) : 0.0f;
        }
    };

    auto store = [&](int st, int buf) {
        const int ib = (st % SPB) * NS_X + qb;
        const int lw = qb * 8 + 2 * l;
        #pragma unroll
        for (int n = 0; n < NPASS; ++n) {
            const int rr = warp * SPB + dr + n * 8 * SPB;
            if constexpr (TYPE == T_Q6_K) {
                const int qt    = ib & 3;
                const int ql_sh = (qt & 2) ? 4 : 0;
                const int qh_sh = 2 * qt;
                const uint32_t v0 = ((r0[n] >> ql_sh) & 0x0f0f0f0fu) | (((r2[n] >> qh_sh) & 0x03030303u) << 4);
                const uint32_t v1 = ((r1[n] >> ql_sh) & 0x0f0f0f0fu) | (((r3[n] >> qh_sh) & 0x03030303u) << 4);
                const uint32_t u0 = (v0 & 0x1f1f1f1fu) | ((~v0 & 0x20202020u) * 7u);
                const uint32_t u1 = (v1 & 0x1f1f1f1fu) | ((~v1 & 0x20202020u) * 7u);
                sW[buf][rr * SW + lw]     = (int32_t) u0;
                sW[buf][rr * SW + lw + 1] = (int32_t) u1;
                if ((l & 1) == 0) {
                    const float  d  = __half2float(__ushort_as_half((unsigned short) (r4[n] & 0xffffu)));
                    const int8_t sc = (int8_t) ((r4[n] >> 16) & 0xffu);
                    sWd[buf][rr * NS_W + qb * 2 + (l >> 1)] = d * (float) sc;
                }
            } else if constexpr (TYPE == T_Q4_K) {
                const int sh = (ib & 1) ? 4 : 0;
                sW[buf][rr * SW + lw]     = (int32_t) ((r0[n] >> sh) & 0x0f0f0f0fu);
                sW[buf][rr * SW + lw + 1] = (int32_t) ((r1[n] >> sh) & 0x0f0f0f0fu);
                if (l == 0) {
                    const float d  = __half2float(__ushort_as_half((unsigned short) (r2[n] & 0xffffu)));
                    const float dm = __half2float(__ushort_as_half((unsigned short) (r2[n] >> 16)));
                    const int   sc = (int) (r3[n] & 0xffu);
                    const int   mn = (int) ((r3[n] >> 8) & 0xffu);
                    sWd[buf][rr * NS_W + qb]   = d * (float) sc;
                    sWmin[buf][rr * NS_W + qb] = dm * (float) mn;
                }
            } else {
                (void) ib;
                sW[buf][rr * SW + lw]     = (int32_t) r0[n];
                sW[buf][rr * SW + lw + 1] = (int32_t) r1[n];
                if constexpr (IqTraits<TYPE>::SUB16) {
                    if ((l & 1) == 0) {
                        sWd[buf][rr * NS_W + qb * 2 + (l >> 1)] = rf0[n];
                        if constexpr (HAS_MIN) { sWmin[buf][rr * NS_W + qb * 2 + (l >> 1)] = rf1[n]; }
                    }
                } else {
                    if (l == 0) {
                        sWd[buf][rr * NS_W + qb] = rf0[n];
                        if constexpr (HAS_MIN) { sWmin[buf][rr * NS_W + qb] = rf1[n]; }
                    }
                }
            }
        }
        if (tid < BN * NS_X) {
            sXd[buf][tid] = xdr;
        }
        if constexpr (PN == 4) {
            const int xc  = tid >> 2;
            const int xq4 = tid & 3;
            sX[buf][xc * SW + 4 * xq4 + 0] = xv4.x;
            sX[buf][xc * SW + 4 * xq4 + 1] = xv4.y;
            sX[buf][xc * SW + 4 * xq4 + 2] = xv4.z;
            sX[buf][xc * SW + 4 * xq4 + 3] = xv4.w;
            if constexpr (HAS_MIN) {
                int32_t s16 = __dp4a(0x01010101, xv4.x, 0);
                s16 = __dp4a(0x01010101, xv4.y, s16);
                s16 = __dp4a(0x01010101, xv4.z, s16);
                s16 = __dp4a(0x01010101, xv4.w, s16);
                if constexpr (IqTraits<TYPE>::SUB16) {
                    sXsum[buf][xc * NS_W + xq4] = (float) s16;
                } else {
                    const int32_t s32 = s16 + __shfl_xor_sync(0xffffffffu, s16, 1);
                    if ((xq4 & 1) == 0) { sXsum[buf][xc * NS_W + (xq4 >> 1)] = (float) s32; }
                }
            }
        } else {
            const int xc  = tid >> 3;
            const int xq8 = tid & 7;
            sX[buf][xc * SW + 2 * xq8 + 0] = xv2.x;
            sX[buf][xc * SW + 2 * xq8 + 1] = xv2.y;
            if constexpr (HAS_MIN) {
                int32_t s8  = __dp4a(0x01010101, xv2.x, 0);
                s8          = __dp4a(0x01010101, xv2.y, s8);
                int32_t s16 = s8 + __shfl_xor_sync(0xffffffffu, s8, 1);
                if constexpr (IqTraits<TYPE>::SUB16) {
                    if ((xq8 & 1) == 0) { sXsum[buf][xc * NS_W + (xq8 >> 1)] = (float) s16; }
                } else {
                    const int32_t s32 = s16 + __shfl_xor_sync(0xffffffffu, s16, 2);
                    if ((xq8 & 3) == 0) { sXsum[buf][xc * NS_W + (xq8 >> 2)] = (float) s32; }
                }
            }
        }
    };

    float facc[RM][PN];
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        #pragma unroll
        for (int j = 0; j < PN; ++j) { facc[i][j] = 0.0f; }
    }
    fetch(0);
    store(0, 0);
    __syncthreads();
    for (int st = 0; st < nst; ++st) {
        const int buf = st & 1;
        if (st + 1 < nst) { fetch(st + 1); }
        #pragma unroll
        for (int sb = 0; sb < NS_W; ++sb) {
            int32_t acc[RM][PN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < PN; ++j) { acc[i][j] = 0; }
            }
            #pragma unroll
            for (int wd = 0; wd < W_PER_SB; ++wd) {
                int32_t wv[RM], xv[PN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) { wv[i] = sW[buf][(tx + 16 * i) * SW + sb * W_PER_SB + wd]; }
                #pragma unroll
                for (int j = 0; j < PN; ++j) { xv[j] = sX[buf][(ty * PN + j) * SW + sb * W_PER_SB + wd]; }
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { acc[i][j] = __dp4a(wv[i], xv[j], acc[i][j]); }
                }
            }
            const int xsb = IqTraits<TYPE>::SUB16 ? (sb >> 1) : sb;
            float xsc_j[PN];
            float xsum_j[PN];
            #pragma unroll
            for (int j = 0; j < PN; ++j) {
                const float xsc = sXd[buf][(ty * PN + j) * NS_X + xsb];
                xsc_j[j]  = xsc;
                xsum_j[j] = HAS_MIN ? (xsc * sXsum[buf][(ty * PN + j) * NS_W + sb]) : 0.0f;
            }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float wd_s = sWd[buf][(tx + 16 * i) * NS_W + sb];
                const float wm_s = HAS_MIN ? sWmin[buf][(tx + 16 * i) * NS_W + sb] : 0.0f;
                #pragma unroll
                for (int j = 0; j < PN; ++j) {
                    float term = (wd_s * xsc_j[j]) * (float) acc[i][j];
                    if constexpr (HAS_MIN) {
                        term -= wm_s * xsum_j[j];
                    }
                    facc[i][j] += term;
                }
            }
        }
        if (st + 1 < nst) { store(st + 1, buf ^ 1); }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < PN; ++j) {
        const int tok = t0 + ty * PN + j;
        if (tok >= T) { continue; }
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            const int row = row0 + tx + 16 * i;
            if (row >= n_out) { continue; }
            float v = facc[i][j];
            if constexpr (RELU2) { v = iq_clamped_relu2(v); }
            y[(size_t) tok * (size_t) y_stride + (size_t) row] = v;
        }
    }
}
#endif

// Dispatch macro across all 10 supported IQ/K super-block types.
#define NC_IQ_DISPATCH(TYPE, FN, ...)                                          \
    switch (TYPE) {                                                            \
        case T_IQ2_XXS: FN<T_IQ2_XXS, IqTraits<T_IQ2_XXS>::TAB>(__VA_ARGS__); break; \
        case T_IQ2_XS:  FN<T_IQ2_XS,  IqTraits<T_IQ2_XS>::TAB>(__VA_ARGS__);  break; \
        case T_IQ2_S:   FN<T_IQ2_S,   IqTraits<T_IQ2_S>::TAB>(__VA_ARGS__);   break; \
        case T_IQ3_XXS: FN<T_IQ3_XXS, IqTraits<T_IQ3_XXS>::TAB>(__VA_ARGS__); break; \
        case T_IQ3_S:   FN<T_IQ3_S,   IqTraits<T_IQ3_S>::TAB>(__VA_ARGS__);   break; \
        case T_IQ4_XS:  FN<T_IQ4_XS,  IqTraits<T_IQ4_XS>::TAB>(__VA_ARGS__);  break; \
        case T_Q2_K:    FN<T_Q2_K,    IqTraits<T_Q2_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q3_K:    FN<T_Q3_K,    IqTraits<T_Q3_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q4_K:    FN<T_Q4_K,    IqTraits<T_Q4_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q6_K:    FN<T_Q6_K,    IqTraits<T_Q6_K>::TAB>(__VA_ARGS__);    break; \
        default:                                                               \
            throw nc::error("nc_iq_gpu: unsupported quant type " + std::string(type_name(TYPE))); \
    }

template <uint32_t TYPE, int TAB_WORDS>
void launch_up_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                         int n_in, int n_out, const int32_t * ids, int k, int T,
                         const int8_t * xq, const float * xd, float * y, cudaStream_t st) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
#else
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) k, (unsigned) T);
#endif
    moe_up_iq_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, ids, k, xq, xd, y);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           int n_in, int n_out, const int32_t * ids, const float * wts, int k, int T,
                           const int8_t * xq, const float * xd, float * slot_out, cudaStream_t st) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
#else
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) k, (unsigned) T);
#endif
    moe_down_slot_iq_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, ids, wts, k, xq, xd, slot_out);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_up_grouped_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                 int n_in, int n_out, int k, int max_u,
                                 const int32_t * uniq_eids, const int32_t * exp_off,
                                 const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                 const int8_t * xq, const float * xd, float * y,
                                 bool wave_local, cudaStream_t st, int T_hint) {
#if !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    const bool use_t1    = (T_hint > 0) ? (T_hint == 1) : (max_u <= 16);
    const bool use_small = (T_hint > 0) ? (T_hint <= 8) : (max_u <= 128);
    if (use_t1) {
        moe_up_iq_grouped_dp4a_t1_kernel<TYPE><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    } else if (use_small) {
        moe_up_iq_grouped_dp4a_small_kernel<TYPE><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    } else {
        moe_up_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    }
#else
    (void) T_hint;
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) max_u, 1u);
    moe_up_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
#endif
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const int8_t * xq, const float * xd,
                                   float * slot_out, bool wave_local, cudaStream_t st, int T_hint) {
#if !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    const bool use_t1    = (T_hint > 0) ? (T_hint == 1) : (max_u <= 16);
    const bool use_small = (T_hint > 0) ? (T_hint <= 8) : (max_u <= 128);
    if (use_t1) {
        moe_down_slot_iq_grouped_dp4a_t1_kernel<TYPE><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    } else if (use_small) {
        moe_down_slot_iq_grouped_dp4a_small_kernel<TYPE><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    } else {
        moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    }
#else
    (void) T_hint;
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
#endif
    NC_IQ_CK(cudaGetLastError());
}

#if defined(MAYA_USE_HIP)
template <uint32_t TYPE, int TAB_WORDS>
void launch_up_grouped_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                 int n_in, int n_out, int k, int max_u,
                                 const int32_t * uniq_eids, const int32_t * exp_off,
                                 const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                 const float * latent_d, const short * latent_bf16,
                                 short * y_bf16, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 128), (unsigned) max_u, 1u);
    moe_iq_grouped_wmma_128x64_k64_kernel<TYPE, TAB_WORDS, true><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        nullptr, latent_d, latent_bf16, y_bf16, nullptr);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const short * x_bf16,
                                   float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 128), (unsigned) max_u, 1u);
    moe_iq_grouped_wmma_128x64_k64_kernel<TYPE, TAB_WORDS, false><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, 1, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        wts, nullptr, x_bf16, nullptr, slot_out);
    NC_IQ_CK(cudaGetLastError());
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, int TAB_WORDS>
void launch_up_grouped_cuda_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                      int n_in, int n_out, int k, int max_u,
                                      const int32_t * uniq_eids, const int32_t * exp_off,
                                      const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                      const __half * x16, const float * x16_scale,
                                      __half * y_h, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    moe_iq_grouped_cuda_wmma_k64_kernel<TYPE, TAB_WORDS, true><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        nullptr, x16, x16_scale, y_h, nullptr);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_cuda_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                        int n_in, int n_out, int max_u,
                                        const int32_t * uniq_eids, const int32_t * exp_off,
                                        const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                        const float * wts, const __half * x_h,
                                        float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    moe_iq_grouped_cuda_wmma_k64_kernel<TYPE, TAB_WORDS, false><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, 1, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        wts, x_h, nullptr, nullptr, slot_out);
    NC_IQ_CK(cudaGetLastError());
}
#endif

template <uint32_t TYPE, int TAB_WORDS>
void launch_dequant_f16_impl(const uint8_t * W, __half * dst, int row0, int n_rows, int n_in,
                             float w_scale, cudaStream_t st) {
    (void) TAB_WORDS;
    const int tot_b = n_rows * (n_in >> 8);
    if (tot_b <= 0) { return; }
    dequant_iq_to_f16_kernel<TYPE><<<(unsigned) iq_grid_for(tot_b, 8), 256, 0, st>>>(
        W, dst, row0, n_rows, n_in, w_scale);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_dense_dp4a_impl(const uint8_t * W, const int8_t * xq, const float * xd,
                            float * y, int y_stride, int n_out, int n_in, int T,
                            bool relu2, cudaStream_t st) {
    (void) TAB_WORDS;
    const int blocks = iq_grid_for(n_out, 8);
    if (relu2) {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, 1, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, 2, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, 3, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, 4, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, 8, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    } else {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, 1, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, 2, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, 3, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, 4, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, 8, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    }
    NC_IQ_CK(cudaGetLastError());
}


#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, int TAB_WORDS, int RM, int PN>
void launch_tiled_class(bool down, const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                        int n_in, int n_out, int k, int max_u, const int32_t * uniq_eids, const int32_t * exp_off,
                        const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                        const int8_t * xq, const float * xd, float * y, bool wave_local, int min_pairs, int max_pairs,
                        cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 16 * RM), (unsigned) max_u, 1u);
    if (down) {
        moe_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, RM, PN, true><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            wave_local, min_pairs, max_pairs);
    } else {
        moe_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, RM, PN, false><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            wave_local, min_pairs, max_pairs);
    }
    NC_IQ_CK(cudaGetLastError());
}

// Two classes by an expert's pairs (measured on a Tesla P40 with Mistral 5 Nano's recorded routing): 64 rows x 32
// pairs for up to 32 pairs, 64 x 64 above.
template <uint32_t TYPE, int TAB_WORDS>
void launch_tiled_dp4a_impl(bool down, const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                            int n_in, int n_out, int k, int max_u, const int32_t * uniq_eids, const int32_t * exp_off,
                            const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                            const int8_t * xq, const float * xd, float * y, bool wave_local, cudaStream_t st) {
    if constexpr (TYPE == T_IQ3_S || TYPE == T_IQ2_XXS || TYPE == T_IQ2_S) {
        constexpr int kNarrow = 32;
        launch_tiled_class<TYPE, TAB_WORDS, 4, 2>(down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
            exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y, wave_local, 1, kNarrow, st);
        launch_tiled_class<TYPE, TAB_WORDS, 4, 4>(down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
            exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y, wave_local, kNarrow + 1, 1 << 30, st);
    } else {
        (void) down; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
        (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq; (void) wts; (void) xq; (void) xd;
        (void) y; (void) wave_local; (void) st;
        throw nc::error("nc_iq_gpu: the tiled grouped kernels take IQ2_XXS, IQ2_S, or IQ3_S");
    }
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_dense_tiled_dp4a_impl(const uint8_t * W, const int8_t * xq, const float * xd,
                                  float * y, int y_stride, int n_out, int n_in, int T,
                                  bool relu2, cudaStream_t st) {
    if (T <= 32) {
        const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) iq_grid_for(T, 32), 1u);
        if (relu2) {
            gemm_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, 4, 2, true><<<grid, 256, 0, st>>>(
                W, xq, xd, y, y_stride, n_out, n_in, T);
        } else {
            gemm_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, 4, 2, false><<<grid, 256, 0, st>>>(
                W, xq, xd, y, y_stride, n_out, n_in, T);
        }
    } else {
        const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) iq_grid_for(T, 64), 1u);
        if (relu2) {
            gemm_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, 4, 4, true><<<grid, 256, 0, st>>>(
                W, xq, xd, y, y_stride, n_out, n_in, T);
        } else {
            gemm_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, 4, 4, false><<<grid, 256, 0, st>>>(
                W, xq, xd, y, y_stride, n_out, n_in, T);
        }
    }
    NC_IQ_CK(cudaGetLastError());
}
#endif

}  // namespace

bool iq_gpu_is_iq_or_k(uint32_t type) {
    switch (type) {
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q2_K:
        case T_Q3_K:
        case T_Q4_K:
        case T_Q6_K:
            return true;
        default:
            return false;
    }
}

bool iq_gpu_expert_supported(uint32_t type) {
    return type == T_MXFP4 || iq_gpu_is_iq_or_k(type);
}

bool iq_gpu_wmma_supported(uint32_t type) {
#if defined(MAYA_USE_HIP)
    return iq_gpu_is_iq_or_k(type);
#else
    (void) type;
    return false;
#endif
}

void iq_gpu_launch_moe_up_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                               uint64_t expert_stride, int n_in, int n_out,
                               const int32_t * ids, int k, int T,
                               const void * xq, const float * xd, float * y, void * stream) {
    if (T <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, k, T,
                   reinterpret_cast<const int8_t *>(xq), xd, y, st);
}

void iq_gpu_launch_moe_down_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                 uint64_t expert_stride, int n_in, int n_out,
                                 const int32_t * ids, const float * wts, int k, int T,
                                 const void * xq, const float * xd, float * slot_out, void * stream) {
    if (T <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, wts, k, T,
                   reinterpret_cast<const int8_t *>(xq), xd, slot_out, st);
}

void iq_gpu_launch_moe_up_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const void * xq, const float * xd, float * y,
                                       bool wave_local, void * stream, int T_hint) {
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                   reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st, T_hint);
}

void iq_gpu_launch_moe_down_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const void * xq, const float * xd,
                                         float * slot_out, bool wave_local, void * stream, int T_hint) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                   reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st, T_hint);
}

void iq_gpu_launch_moe_up_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const float * latent_d, const short * latent_bf16,
                                       short * y_bf16, void * stream) {
#if defined(MAYA_USE_HIP)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_grouped_wmma_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, latent_d, latent_bf16, y_bf16, st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) latent_d; (void) latent_bf16; (void) y_bf16; (void) stream;
    throw nc::error("nc_iq_gpu: HIP WMMA grouped IQ kernel called on non-HIP backend");
#endif
}

void iq_gpu_launch_moe_down_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const short * x_bf16,
                                         float * slot_out, void * stream) {
#if defined(MAYA_USE_HIP)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_grouped_wmma_impl, W, table, expert_stride, n_in, n_out, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, x_bf16, slot_out, st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_bf16; (void) slot_out; (void) stream;
    throw nc::error("nc_iq_gpu: HIP WMMA grouped IQ kernel called on non-HIP backend");
#endif
}

void iq_gpu_launch_moe_up_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                            const int32_t * uniq_eids, const int32_t * exp_off,
                                            const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                            const void * x16, const float * x16_scale,
                                            void * y_h, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for CUDA WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                   reinterpret_cast<const __half *>(x16), x16_scale,
                   reinterpret_cast<__half *>(y_h), st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) x16; (void) x16_scale; (void) y_h; (void) stream;
    throw nc::error("nc_iq_gpu: CUDA WMMA grouped IQ kernel called on non-CUDA backend");
#endif
}

void iq_gpu_launch_moe_down_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                              uint64_t expert_stride, int n_in, int n_out, int max_u,
                                              const int32_t * uniq_eids, const int32_t * exp_off,
                                              const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                              const float * wts, const void * x_h,
                                              float * slot_out, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for CUDA WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                   reinterpret_cast<const __half *>(x_h), slot_out, st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_h; (void) slot_out; (void) stream;
    throw nc::error("nc_iq_gpu: CUDA WMMA grouped IQ kernel called on non-CUDA backend");
#endif
}

void iq_gpu_dequant_to_f16(uint32_t type, const uint8_t * W, void * dst_f16,
                           int row0, int n_rows, int n_in, float w_scale, void * stream) {
    if (n_rows <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for FP16 dequant"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    __half * dst = reinterpret_cast<__half *>(dst_f16);
    NC_IQ_DISPATCH(type, launch_dequant_f16_impl, W, dst, row0, n_rows, n_in, w_scale, st);
}

void iq_gpu_launch_dense_dp4a(uint32_t type, const uint8_t * W, const void * xq, const float * xd,
                              float * y, int y_stride, int n_out, int n_in, int T,
                              bool relu2, void * stream) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for dense IQ/K GEMM"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_dense_dp4a_impl, W, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride, n_out, n_in, T, relu2, st);
}

bool iq_gpu_dense_tiled_supported(uint32_t type) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    return iq_gpu_is_iq_or_k(type);
#else
    (void) type;
    return false;
#endif
}

void iq_gpu_launch_dense_tiled_dp4a(uint32_t type, const uint8_t * W, const void * xq, const float * xd,
                                    float * y, int y_stride, int n_out, int n_in, int T,
                                    bool relu2, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for tiled dense IQ/K GEMM"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_dense_tiled_dp4a_impl, W, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride, n_out, n_in, T, relu2, st);
#else
    (void) type; (void) W; (void) xq; (void) xd; (void) y; (void) y_stride;
    (void) n_out; (void) n_in; (void) T; (void) relu2; (void) stream;
    throw nc::error("nc_iq_gpu: the tiled dense dp4a kernels are CUDA only");
#endif
}

void iq_gpu_launch_embed_q6_k(const uint8_t * row_d, float * dst, int E, int S, void * stream) {
    if (E <= 0 || S <= 0) { return; }
    if ((E & 255) != 0) { throw nc::error("nc_iq_gpu: E must be a multiple of 256 for Q6_K embedding"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_threads = (E >> 8) * 32;
    embed_q6_k_kernel<<<iq_grid_for(n_threads, 256), 256, 0, st>>>(row_d, dst, E, S);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_launch_embed_tokens_q6_k(const uint8_t * table_d, uint64_t rb, const int32_t * d_tokens,
                                     float * dst, int E, int S, int T, void * stream) {
    if (E <= 0 || S <= 0 || T <= 0) { return; }
    if ((E & 255) != 0) { throw nc::error("nc_iq_gpu: E must be a multiple of 256 for Q6_K embedding"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_threads = (E >> 8) * 32;
    embed_tokens_q6_k_kernel<<<dim3((unsigned) iq_grid_for(n_threads, 256), (unsigned) T, 1u), 256, 0, st>>>(
        table_d, rb, d_tokens, dst, E, S);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_quant_x_q8(const float * x, int x_stride, int8_t * xq, float * xd,
                       int n_in, int rows, void * stream) {
    if (rows <= 0 || n_in <= 0) { return; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    iq_test_quant_x_q8_kernel<<<dim3((unsigned) iq_grid_for(n_in >> 5, 8), (unsigned) rows, 1u), 256, 0, st>>>(
        x, x_stride, xq, xd, n_in);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_group_pairs(const int32_t * ids, int n_pairs, int n_exp,
                        int32_t * uniq_eids, int32_t * exp_off, int32_t * sorted_pairs,
                        int32_t * d_n_uniq, void * stream) {
    if (n_pairs <= 0 || n_exp <= 0) { return; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    iq_test_group_pairs_kernel<<<1, 256, 0, st>>>(ids, n_pairs, n_exp, uniq_eids, exp_off, sorted_pairs, d_n_uniq);
    NC_IQ_CK(cudaGetLastError());
}

bool iq_gpu_device_has_hip_wmma(int runtime_dev) {
#if defined(MAYA_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, runtime_dev) != cudaSuccess) { return false; }
    const std::string arch(prop.gcnArchName);
    return (arch.find("gfx11") != std::string::npos || arch.find("gfx12") != std::string::npos);
#else
    (void) runtime_dev;
    return false;
#endif
}

bool iq_gpu_device_has_cuda_wmma(int runtime_dev) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, runtime_dev) != cudaSuccess) { return false; }
    return prop.major >= 7;
#else
    (void) runtime_dev;
    return false;
#endif
}

int iq_gpu_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { return 0; }
    return n;
}

void iq_gpu_set_device(int dev) { NC_IQ_CK(cudaSetDevice(dev)); }

void * iq_gpu_alloc(size_t bytes) {
    void * p = nullptr;
    NC_IQ_CK(cudaMalloc(&p, bytes ? bytes : 16u));
    return p;
}

void iq_gpu_free(void * ptr) {
    if (ptr) { (void) cudaFree(ptr); }
}

void iq_gpu_h2d(void * dst, const void * src, size_t bytes) {
    if (bytes) { NC_IQ_CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
}

void iq_gpu_d2h(void * dst, const void * src, size_t bytes) {
    if (bytes) { NC_IQ_CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }
}

void iq_gpu_sync() { NC_IQ_CK(cudaDeviceSynchronize()); }


bool iq_gpu_tiled_supported(uint32_t type) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    return type == T_IQ2_XXS || type == T_IQ2_S || type == T_IQ3_S;
#else
    (void) type;
    return false;
#endif
}

void iq_gpu_launch_moe_grouped_tiled_dp4a(uint32_t type, bool down, const uint8_t * W, const uint8_t * const * table,
                                          uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                          const int32_t * uniq_eids, const int32_t * exp_off,
                                          const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                                          const void * xq, const float * xd, float * y, bool wave_local,
                                          void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for the tiled kernels"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_tiled_dp4a_impl, down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
                   exp_off, sorted_pairs, d_n_uniq, wts, reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st);
#else
    (void) type; (void) down; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) max_u; (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq; (void) wts;
    (void) xq; (void) xd; (void) y; (void) wave_local; (void) stream;
    throw nc::error("nc_iq_gpu: the tiled grouped kernels are CUDA only");
#endif
}

}  // namespace nc
