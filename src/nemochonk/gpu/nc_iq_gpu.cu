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

template <> struct IqTraits<T_IQ2_XXS> { static constexpr int B = 66;  static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ2_XS>  { static constexpr int B = 74;  static constexpr int TAB = 1024; static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ2_S>   { static constexpr int B = 82;  static constexpr int TAB = 2048; static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ3_XXS> { static constexpr int B = 98;  static constexpr int TAB = 256;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ3_S>   { static constexpr int B = 110; static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ4_XS>  { static constexpr int B = 136; static constexpr int TAB = 4;    static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_Q2_K>    { static constexpr int B = 84;  static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  };
template <> struct IqTraits<T_Q3_K>    { static constexpr int B = 110; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_Q4_K>    { static constexpr int B = 144; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  };
template <> struct IqTraits<T_Q6_K>    { static constexpr int B = 210; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; };

template <uint32_t TYPE>
__device__ __forceinline__ void iq_load_tab(uint32_t * s_tab) {
    if constexpr (TYPE == T_IQ2_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
            const uint64_t v = iq2xxs_grid[i];
            s_tab[2 * i]     = (uint32_t) v;
            s_tab[2 * i + 1] = (uint32_t) (v >> 32);
        }
    } else if constexpr (TYPE == T_IQ2_XS) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            const uint64_t v = iq2xs_grid[i];
            s_tab[2 * i]     = (uint32_t) v;
            s_tab[2 * i + 1] = (uint32_t) (v >> 32);
        }
    } else if constexpr (TYPE == T_IQ2_S) {
        for (int i = (int) threadIdx.x; i < 1024; i += (int) blockDim.x) {
            const uint64_t v = iq2s_grid[i];
            s_tab[2 * i]     = (uint32_t) v;
            s_tab[2 * i + 1] = (uint32_t) (v >> 32);
        }
    } else if constexpr (TYPE == T_IQ3_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) { s_tab[i] = iq3xxs_grid[i]; }
    } else if constexpr (TYPE == T_IQ3_S) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) { s_tab[i] = iq3s_grid[i]; }
    } else if constexpr (TYPE == T_IQ4_XS) {
        if (threadIdx.x < 4) {
            const int b = 4 * (int) threadIdx.x;
            s_tab[threadIdx.x] = (uint32_t) (uint8_t) kvalues_iq4nl[b] |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 1] << 8) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 2] << 16) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 3] << 24);
        }
    } else {
        (void) s_tab;
    }
    if constexpr (IqTraits<TYPE>::TAB > 1) {
        __syncthreads();
    }
}

// Decode 8 consecutive weights (sub-block ib in 0..7, group l in 0..3 -> elements 32*ib + 8*l .. +7)
// into two packed int8x4 words (wlo, whi), float scale db, and optional subtracted min_v (0 for IQ/Q3_K/Q6_K).
// Exact weight value j is: db * (float)((int8_t)w[j]) - min_v.
template <uint32_t TYPE>
__device__ __forceinline__ void iq_decode8(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                           int ib, int l, int32_t & wlo, int32_t & whi, float & db, float & min_v) {
    min_v = 0.0f;
    if constexpr (TYPE == T_IQ2_XXS) {
        const float     d   = iq_load_f16(blk) * 0.125f;
        const uint8_t * g   = blk + 2 + 8 * ib;
        const uint32_t  aux = iq_ld_u32(g + 4);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t idx = g[l];
        const uint32_t glo = s_tab[2u * idx];
        const uint32_t ghi = s_tab[2u * idx + 1u];
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_XS) {
        const float    d  = iq_load_f16(blk) * 0.125f;
        const uint32_t sc = blk[66 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t v   = iq_ld_u16(blk + 2 + 2 * (4 * ib + l));
        const uint32_t idx = v & 511u;
        const uint32_t glo = s_tab[2u * idx];
        const uint32_t ghi = s_tab[2u * idx + 1u];
        const uint32_t sgn = iq_ksigns8(v >> 9);
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_S) {
        const float    d  = iq_load_f16(blk) * 0.125f;
        const uint32_t sc = blk[74 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t idx = (uint32_t) blk[2 + 4 * ib + l] | (((uint32_t) blk[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint32_t glo = s_tab[2u * idx];
        const uint32_t ghi = s_tab[2u * idx + 1u];
        const uint32_t sgn = blk[34 + 4 * ib + l];
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const float    d   = iq_load_f16(blk) * 0.25f;
        const uint32_t aux = iq_ld_u32(blk + 66 + 4 * ib);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        const uint32_t g0  = s_tab[blk[2 + 8 * ib + 2 * l]];
        const uint32_t g1  = s_tab[blk[2 + 8 * ib + 2 * l + 1]];
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_S) {
        const float    d   = iq_load_f16(blk);
        const uint32_t sc  = blk[106 + (ib >> 1)];
        const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (1 + 2 * s);
        const uint8_t * q   = blk + 2 + 8 * ib;
        const uint32_t  hb  = blk[66 + ib];
        const uint32_t  sgn = blk[74 + 4 * ib + l];
        const uint32_t  g0  = s_tab[(uint32_t) q[2 * l]     | ((hb << (8 - 2 * l)) & 256u)];
        const uint32_t  g1  = s_tab[(uint32_t) q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ4_XS) {
        const float    d   = iq_load_f16(blk);
        const uint32_t shi = iq_ld_u16(blk + 2);
        const int      ls  = (int) (((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4));
        db = d * (float) (ls - 32);
        const uint8_t * q   = blk + 8 + 16 * ib + (l & 1) * 8;
        const int       sh  = (l & 2) ? 4 : 0;
        const uint8_t * lut = reinterpret_cast<const uint8_t *>(s_tab);
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            u0 |= (uint32_t) lut[(q[j]     >> sh) & 15u] << (8 * j);
            u1 |= (uint32_t) lut[(q[j + 4] >> sh) & 15u] << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q2_K) {
        const float    d    = iq_load_f16(blk + 80);
        const float    dmin = iq_load_f16(blk + 82);
        const int      hf   = ib >> 2;
        const int      qt   = ib & 3;
        const uint8_t  sc   = blk[8 * hf + 2 * qt + (l >> 1)];
        db    = d    * (float) (sc & 15u);
        min_v = dmin * (float) (sc >> 4);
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
        const float d  = iq_load_f16(blk + 108);
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   is = 8 * hf + 2 * qt + (l >> 1);
        const int   lo = (is < 8) ? (int) (blk[96 + is] & 15u) : (int) (blk[96 + is - 8] >> 4);
        const int   hi = (int) ((blk[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3u);
        db = d * (float) ((lo | (hi << 4)) - 32);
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
        const float d    = iq_load_f16(blk);
        const float dmin = iq_load_f16(blk + 2);
        int sc = 0, mn = 0;
        iq_q4k_scale_min(blk + 4, ib, sc, mn);
        db    = d    * (float) sc;
        min_v = dmin * (float) mn;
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
        const float d  = iq_load_f16(blk + 208);
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   sc = (int) (int8_t) blk[192 + 8 * hf + 2 * qt + (l >> 1)];
        db = d * (float) sc;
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
// 1. Decode / verify-window MoE kernels (T = 1..8)
// ================================================================================================

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_up_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                      uint64_t expert_stride, int n_in, int n_out,
                                      const int32_t * __restrict__ ids, int k,
                                      const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                      float * __restrict__ y) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (row >= n_out || slot >= k) { return; }

    const int32_t   eid      = ids[(size_t) t * (size_t) k + (size_t) slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int       nb  = n_in >> 8;
    const int       ib  = lane >> 2;
    const int       l   = lane & 3;
    const uint8_t * r   = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqt = reinterpret_cast<const int32_t *>(xq + (size_t) t * (size_t) n_in);
    const float *   xdt = xd + (size_t) t * (size_t) (n_in >> 5);

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(r + (size_t) b * (size_t) IqTraits<TYPE>::B, s_tab, ib, l, wlo, whi, db, min_v);
        const int     bi  = b * 8 + ib;
        const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l)]);
        const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l + 1)]);
        const float   xsc = __ldg(&xdt[bi]);
        acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
    }
    acc = iq_warp_sum(acc);
    if (lane == 0) {
        y[((size_t) t * (size_t) k + (size_t) slot) * (size_t) n_out + (size_t) row] = iq_clamped_relu2(acc);
    }
}

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_down_slot_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                             uint64_t expert_stride, int n_in, int n_out,
                                             const int32_t * __restrict__ ids, const float * __restrict__ wts, int k,
                                             const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                             float * __restrict__ slot_out) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (row >= n_out || slot >= k) { return; }

    const size_t    pair     = (size_t) t * (size_t) k + (size_t) slot;
    const int32_t   eid      = ids[pair];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const float     wt  = wts[pair];
    const int       nb  = n_in >> 8;
    const int       ib  = lane >> 2;
    const int       l   = lane & 3;
    const uint8_t * r   = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqp = reinterpret_cast<const int32_t *>(xq + pair * (size_t) n_in);
    const float *   xdp = xd + pair * (size_t) (n_in >> 5);

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(r + (size_t) b * (size_t) IqTraits<TYPE>::B, s_tab, ib, l, wlo, whi, db, min_v);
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

// ================================================================================================
// 2. Grouped multi-token MoE kernels (dp4a, T >= 2 up to C = 2048/4096)
// ================================================================================================

template <uint32_t TYPE, int CM>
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
    for (int b = 0; b < nb; ++b) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(r + (size_t) b * (size_t) IqTraits<TYPE>::B, s_tab, ib, l, wlo, whi, db, min_v);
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
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 16) {
        const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
        if (m == 1) {
            iq_moe_up_chunk<TYPE, 1>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else if (m == 2) {
            iq_moe_up_chunk<TYPE, 2>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else if (m <= 4) {
            iq_moe_up_chunk<TYPE, 4>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else if (m <= 8) {
            iq_moe_up_chunk<TYPE, 8>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else {
            iq_moe_up_chunk<TYPE, 16>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
        }
    }
}

template <uint32_t TYPE, int CM>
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
    for (int b = 0; b < nb; ++b) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(r + (size_t) b * (size_t) IqTraits<TYPE>::B, s_tab, ib, l, wlo, whi, db, min_v);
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
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 16) {
        const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
        if (m == 1) {
            iq_moe_down_chunk<TYPE, 1>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else if (m == 2) {
            iq_moe_down_chunk<TYPE, 2>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else if (m <= 4) {
            iq_moe_down_chunk<TYPE, 4>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else if (m <= 8) {
            iq_moe_down_chunk<TYPE, 8>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else {
            iq_moe_down_chunk<TYPE, 16>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        }
    }
}

// ================================================================================================
// 3. HIP RDNA3/3.5/4 BF16 WMMA Grouped Prefill Kernels
// ================================================================================================

#if defined(MAYA_USE_HIP)
using iq_hip_bf16v = short __attribute__((ext_vector_type(16)));
using iq_hip_f8v   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ short iq_f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short) (u >> 16);
}

__device__ __forceinline__ iq_hip_f8v iq_hip_wmma_bf16(iq_hip_bf16v a, iq_hip_bf16v b, iq_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__GFX12__)
    using bf8v = short __attribute__((ext_vector_type(8)));
    const int k0 = ((int) (threadIdx.x & 31) >> 4) * 8;
    bf8v aa, bb;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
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

template <uint32_t TYPE>
__device__ __forceinline__ void iq_unpack_16_to_bf16(const uint8_t * __restrict__ blk,
                                                     const uint32_t * __restrict__ s_tab,
                                                     int ib, int half_b, short * dst16) {
    const int l0 = half_b * 2;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(blk, s_tab, ib, l0 + g, wlo, whi, db, min_v);
        short * out = dst16 + g * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
            const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
            if constexpr (IqTraits<TYPE>::HAS_MIN) {
                out[j]     = iq_f32_to_bf16_s(db * q0 - min_v);
                out[j + 4] = iq_f32_to_bf16_s(db * q1 - min_v);
            } else {
                out[j]     = iq_f32_to_bf16_s(db * q0);
                out[j + 4] = iq_f32_to_bf16_s(db * q1);
            }
        }
    }
}

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_up_iq_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                              const uint8_t * const * __restrict__ table,
                                              uint64_t expert_stride, int n_in, int n_out, int k,
                                              const int32_t * __restrict__ uniq_eids,
                                              const int32_t * __restrict__ exp_off,
                                              const int32_t * __restrict__ sorted_pairs,
                                              const int32_t * __restrict__ d_n_uniq,
                                              const float * __restrict__ latent_d,
                                              const short * __restrict__ latent_bf16,
                                              short * __restrict__ y_bf16) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ alignas(16) short sm_W[64 * 40];
    __shared__ alignas(16) short sm_X[32 * 40];
    __shared__ int32_t           sm_pairs[32];

    const int  tid    = (int) threadIdx.x;
    const int  w_row  = tid >> 5;
    const int  lane   = tid & 31;
    const int  l16    = lane & 15;
    const int  hi     = lane >> 4;
    const int  nb32   = n_in >> 5;
    const int  nb256  = n_in >> 8;
    const int  p0     = exp_off[u];
    const int  p1     = exp_off[u + 1];
    const int  rr     = tid >> 1;
    const int  half_b = tid & 1;
    const int  gr_ld  = row0 + rr;
    const bool ok_r   = (gr_ld < n_out);
    const uint8_t * row_w = ok_r ? (exp_base + (size_t) gr_ld * (size_t) nb256 * (size_t) IqTraits<TYPE>::B) : nullptr;

    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int  m      = (p1 - c0 < 32) ? (p1 - c0) : 32;
        const bool has_c1 = (m > 16);
        if (tid < m) { sm_pairs[tid] = sorted_pairs[c0 + tid]; }
        __syncthreads();

        iq_hip_f8v fc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int n_f4 = (has_c1 ? 32 : 16) * 8;
        const int n_u4 = (has_c1 ? 32 : 16) * 4;

        for (int b = 0; b < nb32; ++b) {
            short * w_dst = &sm_W[rr * 40 + half_b * 16];
            if (ok_r) {
                const uint8_t * blk = row_w + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
                iq_unpack_16_to_bf16<TYPE>(blk, s_tab, b & 7, half_b, w_dst);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { w_dst[i] = 0; }
            }

            if (latent_bf16) {
                for (int e = tid; e < n_u4; e += 128) {
                    const int tt = e >> 2;
                    const int c4 = e & 3;
                    uint4 * dst4 = reinterpret_cast<uint4 *>(&sm_X[tt * 40 + c4 * 8]);
                    if (tt < m) {
                        const int tok = sm_pairs[tt] / k;
                        *dst4 = reinterpret_cast<const uint4 *>(
                            latent_bf16 + (size_t) tok * (size_t) n_in + (size_t) b * 32u)[c4];
                    } else {
                        *dst4 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                for (int e = tid; e < n_f4; e += 128) {
                    const int tt = e >> 3;
                    const int q4 = e & 7;
                    short * xd = &sm_X[tt * 40 + q4 * 4];
                    if (tt < m) {
                        const int tok = sm_pairs[tt] / k;
                        const float4 fv = *reinterpret_cast<const float4 *>(
                            latent_d + (size_t) tok * (size_t) n_in + (size_t) b * 32u + (size_t) q4 * 4u);
                        xd[0] = iq_f32_to_bf16_s(fv.x);
                        xd[1] = iq_f32_to_bf16_s(fv.y);
                        xd[2] = iq_f32_to_bf16_s(fv.z);
                        xd[3] = iq_f32_to_bf16_s(fv.w);
                    } else {
                        xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
                    }
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                iq_hip_bf16v av, b0;
                __builtin_memcpy(&av, &sm_W[(w_row * 16 + l16) * 40 + kk], 32);
                __builtin_memcpy(&b0, &sm_X[l16 * 40 + kk], 32);
                fc0 = iq_hip_wmma_bf16(av, b0, fc0);
                if (has_c1) {
                    iq_hip_bf16v b1;
                    __builtin_memcpy(&b1, &sm_X[(16 + l16) * 40 + kk], 32);
                    fc1 = iq_hip_wmma_bf16(av, b1, fc1);
                }
            }
            __syncthreads();
        }

        if (l16 < m) {
            const int pair0 = sm_pairs[l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + iq_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    y_bf16[(size_t) pair0 * (size_t) n_out + (size_t) gr] = iq_f32_to_bf16_s(iq_clamped_relu2(fc0[i]));
                }
            }
        }
        if (has_c1 && (16 + l16) < m) {
            const int pair1 = sm_pairs[16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + iq_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    y_bf16[(size_t) pair1 * (size_t) n_out + (size_t) gr] = iq_f32_to_bf16_s(iq_clamped_relu2(fc1[i]));
                }
            }
        }
        if (c0 + 32 < p1) { __syncthreads(); }
    }
}

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_down_slot_iq_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                                     const uint8_t * const * __restrict__ table,
                                                     uint64_t expert_stride, int n_in, int n_out,
                                                     const int32_t * __restrict__ uniq_eids,
                                                     const int32_t * __restrict__ exp_off,
                                                     const int32_t * __restrict__ sorted_pairs,
                                                     const int32_t * __restrict__ d_n_uniq,
                                                     const float * __restrict__ wts,
                                                     const short * __restrict__ x_bf16,
                                                     float * __restrict__ slot_out) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ alignas(16) short sm_W[64 * 40];
    __shared__ alignas(16) short sm_X[32 * 40];
    __shared__ int32_t           sm_pairs[32];
    __shared__ float             sm_wts[32];

    const int  tid    = (int) threadIdx.x;
    const int  w_row  = tid >> 5;
    const int  lane   = tid & 31;
    const int  l16    = lane & 15;
    const int  hi     = lane >> 4;
    const int  nb32   = n_in >> 5;
    const int  nb256  = n_in >> 8;
    const int  p0     = exp_off[u];
    const int  p1     = exp_off[u + 1];
    const int  rr     = tid >> 1;
    const int  half_b = tid & 1;
    const int  gr_ld  = row0 + rr;
    const bool ok_r   = (gr_ld < n_out);
    const uint8_t * row_w = ok_r ? (exp_base + (size_t) gr_ld * (size_t) nb256 * (size_t) IqTraits<TYPE>::B) : nullptr;

    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int  m      = (p1 - c0 < 32) ? (p1 - c0) : 32;
        const bool has_c1 = (m > 16);
        if (tid < m) {
            const int pr  = sorted_pairs[c0 + tid];
            sm_pairs[tid] = pr;
            sm_wts[tid]   = wts[pr];
        }
        __syncthreads();

        iq_hip_f8v fc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int n_u4 = (has_c1 ? 32 : 16) * 4;

        for (int b = 0; b < nb32; ++b) {
            short * w_dst = &sm_W[rr * 40 + half_b * 16];
            if (ok_r) {
                const uint8_t * blk = row_w + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
                iq_unpack_16_to_bf16<TYPE>(blk, s_tab, b & 7, half_b, w_dst);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { w_dst[i] = 0; }
            }

            for (int e = tid; e < n_u4; e += 128) {
                const int tt = e >> 2;
                const int c4 = e & 3;
                uint4 * dst4 = reinterpret_cast<uint4 *>(&sm_X[tt * 40 + c4 * 8]);
                if (tt < m) {
                    const int pair = sm_pairs[tt];
                    *dst4 = reinterpret_cast<const uint4 *>(
                        x_bf16 + (size_t) pair * (size_t) n_in + (size_t) b * 32u)[c4];
                } else {
                    *dst4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                iq_hip_bf16v av, b0;
                __builtin_memcpy(&av, &sm_W[(w_row * 16 + l16) * 40 + kk], 32);
                __builtin_memcpy(&b0, &sm_X[l16 * 40 + kk], 32);
                fc0 = iq_hip_wmma_bf16(av, b0, fc0);
                if (has_c1) {
                    iq_hip_bf16v b1;
                    __builtin_memcpy(&b1, &sm_X[(16 + l16) * 40 + kk], 32);
                    fc1 = iq_hip_wmma_bf16(av, b1, fc1);
                }
            }
            __syncthreads();
        }

        if (l16 < m) {
            const int   pair0 = sm_pairs[l16];
            const float wt0   = sm_wts[l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + iq_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    slot_out[(size_t) pair0 * (size_t) n_out + (size_t) gr] = wt0 * fc0[i];
                }
            }
        }
        if (has_c1 && (16 + l16) < m) {
            const int   pair1 = sm_pairs[16 + l16];
            const float wt1   = sm_wts[16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + iq_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    slot_out[(size_t) pair1 * (size_t) n_out + (size_t) gr] = wt1 * fc1[i];
                }
            }
        }
        if (c0 + 32 < p1) { __syncthreads(); }
    }
}
#endif

// ================================================================================================
// 3b. CUDA sm_70+ FP16 WMMA Tensor Core Grouped Prefill Kernels
// ================================================================================================
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_up_iq_grouped_cuda_wmma_kernel(const uint8_t * __restrict__ W,
                                                   const uint8_t * const * __restrict__ table,
                                                   uint64_t expert_stride, int n_in, int n_out, int k,
                                                   const int32_t * __restrict__ uniq_eids,
                                                   const int32_t * __restrict__ exp_off,
                                                   const int32_t * __restrict__ sorted_pairs,
                                                   const int32_t * __restrict__ d_n_uniq,
                                                   const __half * __restrict__ x16,
                                                   const float * __restrict__ x16_scale,
                                                   __half * __restrict__ y_h) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ __half  sm_W[64 * 40];
    __shared__ __half  sm_X[64 * 40];
    __shared__ float   sm_C[8 * 256];
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];
    __shared__ float   s_xsc[64];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int nb256 = n_in >> 8;
    const int p0    = exp_off[u];
    const int p1    = exp_off[u + 1];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                const int32_t tk = pr / k;
                s_pairs[tid] = pr;
                s_toks[tid]  = tk;
                s_xsc[tid]   = x16_scale[tk];
            } else {
                s_pairs[tid] = 0; s_toks[tid] = 0; s_xsc[tid] = 0.0f;
            }
        }
        __syncthreads();
        wmma::fill_fragment(fc0, 0.0f);
        wmma::fill_fragment(fc1, 0.0f);
        const bool do0 = (w_col * 32 < m);
        const bool do1 = (w_col * 32 + 16 < m);

        for (int b = 0; b < nb256; ++b) {
            for (int ib = 0; ib < 8; ++ib) {
                // 256 threads decode 64 rows x 32 elems (8 elems per thread via iq_decode8)
                {
                    const int rr = tid >> 2;
                    const int l  = tid & 3;
                    const int gr = row0 + rr;
                    __half *  wd = sm_W + rr * 40 + l * 8;
                    if (gr < n_out) {
                        const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb256 + (size_t) b) * (size_t) IqTraits<TYPE>::B;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f, min_v = 0.0f;
                        iq_decode8<TYPE>(blk, s_tab, ib, l, wlo, whi, db, min_v);
                        __half h[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            h[j]     = __float2half_rn(db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff) - min_v);
                            h[j + 4] = __float2half_rn(db * (float) (int8_t) ((whi >> (8 * j)) & 0xff) - min_v);
                        }
                        *reinterpret_cast<uint4 *>(wd) = *reinterpret_cast<const uint4 *>(h);
                    } else {
                        *reinterpret_cast<uint4 *>(wd) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                // 256 threads load 64 tokens x 32 half (1 uint4/thread)
                {
                    const int tt = tid >> 2;
                    const int c8 = (tid & 3) * 8;
                    const size_t col_off = (size_t) (b * 8 + ib) * 32u + (size_t) c8;
                    const uint4 xv = (tt < m)
                        ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_toks[tt] * (size_t) n_in + col_off))
                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4 *>(sm_X + tt * 40 + c8) = xv;
                }
                __syncthreads();
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40 + kk, 40);
                        wmma::load_matrix_sync(fb0, sm_X + (w_col * 32 + 0) * 40 + kk, 40);
                        wmma::mma_sync(fc0, fa, fb0, fc0);
                        if (do1) {
                            wmma::load_matrix_sync(fb1, sm_X + (w_col * 32 + 16) * 40 + kk, 40);
                            wmma::mma_sync(fc1, fa, fb1, fc1);
                        }
                    }
                }
                __syncthreads();
            }
        }
        float * warp_C = sm_C + warp * 256;
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    const float v = iq_clamped_relu2(warp_C[e] * s_xsc[lc]);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v);
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    const float v = iq_clamped_relu2(warp_C[e] * s_xsc[lc]);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v);
                }
            }
            __syncwarp();
        }
        if (c0 + 64 < p1) { __syncthreads(); }
    }
#else
    (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) x16; (void) x16_scale; (void) y_h;
#endif
}

template <uint32_t TYPE, int TAB_WORDS>
__global__ void moe_down_slot_iq_grouped_cuda_wmma_kernel(const uint8_t * __restrict__ W,
                                                          const uint8_t * const * __restrict__ table,
                                                          uint64_t expert_stride, int n_in, int n_out,
                                                          const int32_t * __restrict__ uniq_eids,
                                                          const int32_t * __restrict__ exp_off,
                                                          const int32_t * __restrict__ sorted_pairs,
                                                          const int32_t * __restrict__ d_n_uniq,
                                                          const float * __restrict__ wts,
                                                          const __half * __restrict__ x_h,
                                                          float * __restrict__ slot_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ __half  sm_W[64 * 40];
    __shared__ __half  sm_X[64 * 40];
    __shared__ float   sm_C[8 * 256];
    __shared__ int32_t s_pairs[64];
    __shared__ float   s_wts[64];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int nb256 = n_in >> 8;
    const int p0    = exp_off[u];
    const int p1    = exp_off[u + 1];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                s_wts[tid]   = wts[pr];
            } else {
                s_pairs[tid] = 0; s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();
        wmma::fill_fragment(fc0, 0.0f);
        wmma::fill_fragment(fc1, 0.0f);
        const bool do0 = (w_col * 32 < m);
        const bool do1 = (w_col * 32 + 16 < m);

        for (int b = 0; b < nb256; ++b) {
            for (int ib = 0; ib < 8; ++ib) {
                {
                    const int rr = tid >> 2;
                    const int l  = tid & 3;
                    const int gr = row0 + rr;
                    __half *  wd = sm_W + rr * 40 + l * 8;
                    if (gr < n_out) {
                        const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb256 + (size_t) b) * (size_t) IqTraits<TYPE>::B;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f, min_v = 0.0f;
                        iq_decode8<TYPE>(blk, s_tab, ib, l, wlo, whi, db, min_v);
                        __half h[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            h[j]     = __float2half_rn(db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff) - min_v);
                            h[j + 4] = __float2half_rn(db * (float) (int8_t) ((whi >> (8 * j)) & 0xff) - min_v);
                        }
                        *reinterpret_cast<uint4 *>(wd) = *reinterpret_cast<const uint4 *>(h);
                    } else {
                        *reinterpret_cast<uint4 *>(wd) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                {
                    const int tt = tid >> 2;
                    const int c8 = (tid & 3) * 8;
                    const size_t col_off = (size_t) (b * 8 + ib) * 32u + (size_t) c8;
                    const uint4 xv = (tt < m)
                        ? __ldg(reinterpret_cast<const uint4 *>(x_h + (size_t) s_pairs[tt] * (size_t) n_in + col_off))
                        : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4 *>(sm_X + tt * 40 + c8) = xv;
                }
                __syncthreads();
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 32; kk += 16) {
                        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40 + kk, 40);
                        wmma::load_matrix_sync(fb0, sm_X + (w_col * 32 + 0) * 40 + kk, 40);
                        wmma::mma_sync(fc0, fa, fb0, fc0);
                        if (do1) {
                            wmma::load_matrix_sync(fb1, sm_X + (w_col * 32 + 16) * 40 + kk, 40);
                            wmma::mma_sync(fc1, fa, fb1, fc1);
                        }
                    }
                }
                __syncthreads();
            }
        }
        float * warp_C = sm_C + warp * 256;
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
            __syncwarp();
        }
        if (c0 + 64 < p1) { __syncthreads(); }
    }
#else
    (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_h; (void) slot_out;
#endif
}
#endif

// ================================================================================================
// 4. Dequantize IQ / K-quant rows to FP16 (SYCL oneMKL / XMX prefill + dense Q6_K)
// ================================================================================================

template <uint32_t TYPE, int TAB_WORDS>
__global__ void dequant_iq_to_f16_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                         int row0, int n_rows, int n_in, float w_scale) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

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

    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8<TYPE>(blk, s_tab, ib, l, wlo, whi, db, min_v);

    const float sc_db = db * w_scale;
    __half * out = dst + (size_t) lr * (size_t) n_in + (size_t) b * 256u + (size_t) lane * 8u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            const float sc_min = min_v * w_scale;
            out[j]     = __float2half(sc_db * q0 - sc_min);
            out[j + 4] = __float2half(sc_db * q1 - sc_min);
        } else {
            out[j]     = __float2half(sc_db * q0);
            out[j + 4] = __float2half(sc_db * q1);
        }
    }
}

// ================================================================================================
// 5. Dense / single-matrix dp4a GEMM (T <= 8) and Q6_K embedding lookup
// ================================================================================================

template <uint32_t TYPE, int TAB_WORDS, int NT, bool RELU2>
__global__ void gemm_iq_dp4a_tile_kernel(const uint8_t * __restrict__ W,
                                         const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                         float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE>(s_tab);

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
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8<TYPE>(r + (size_t) b * (size_t) IqTraits<TYPE>::B, s_tab, ib, l, wlo, whi, db, min_v);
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
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
    moe_up_iq_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, ids, k, xq, xd, y);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           int n_in, int n_out, const int32_t * ids, const float * wts, int k, int T,
                           const int8_t * xq, const float * xd, float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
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
                                 bool wave_local, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    moe_up_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const int8_t * xq, const float * xd,
                                   float * slot_out, bool wave_local, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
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
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    moe_up_iq_grouped_wmma_kernel<TYPE, TAB_WORDS><<<grid, 128, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        latent_d, latent_bf16, y_bf16);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const short * x_bf16,
                                   float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    moe_down_slot_iq_grouped_wmma_kernel<TYPE, TAB_WORDS><<<grid, 128, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        wts, x_bf16, slot_out);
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
    moe_up_iq_grouped_cuda_wmma_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        x16, x16_scale, y_h);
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
    moe_down_slot_iq_grouped_cuda_wmma_kernel<TYPE, TAB_WORDS><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        wts, x_h, slot_out);
    NC_IQ_CK(cudaGetLastError());
}
#endif

template <uint32_t TYPE, int TAB_WORDS>
void launch_dequant_f16_impl(const uint8_t * W, __half * dst, int row0, int n_rows, int n_in,
                             float w_scale, cudaStream_t st) {
    const int tot_b = n_rows * (n_in >> 8);
    if (tot_b <= 0) { return; }
    dequant_iq_to_f16_kernel<TYPE, TAB_WORDS><<<(unsigned) iq_grid_for(tot_b, 8), 256, 0, st>>>(
        W, dst, row0, n_rows, n_in, w_scale);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_dense_dp4a_impl(const uint8_t * W, const int8_t * xq, const float * xd,
                            float * y, int y_stride, int n_out, int n_in, int T,
                            bool relu2, cudaStream_t st) {
    const int blocks = iq_grid_for(n_out, 8);
    if (relu2) {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 1, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 2, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 3, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 4, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 8, true><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    } else {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 1, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 2, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 3, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 4, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, TAB_WORDS, 8, false><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    }
    NC_IQ_CK(cudaGetLastError());
}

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
                                       bool wave_local, void * stream) {
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                   reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st);
}

void iq_gpu_launch_moe_down_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const void * xq, const float * xd,
                                         float * slot_out, bool wave_local, void * stream) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                   reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st);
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

}  // namespace nc
