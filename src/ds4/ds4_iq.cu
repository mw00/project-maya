// src/ds4/ds4_iq.cu - a GGUF's low-bit routed experts on the device (see ds4_iq.cuh).  The block layouts and grids are
// ggml's (ggml-common.h, MIT, third_party/ggml/LICENSE); the sign and grid tricks are llama.cpp's vecdotq.cuh.
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
#include <maya/kernels/rdna_wmma.hpp>
#endif
#include "ds4_iq.cuh"
#include "maya/kernels/dp4a.hpp"
#include "ds4_iq1_codes.hpp"
#include "ds4_iq_dn_pair.hpp"
#include "ds4_rdna_pf_select.hpp"
#include "ds4_par_exp.h"
#include "ds4_pdl.cuh"
#include "maya/kernels/lane_xor.hpp"   // warp sums in registers on RDNA
#if defined(MAYA_USE_SYCL)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif
#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)   // (#354; maya-mm3 builds ds4_iq.cu without it)
#include "maya/prefill/moe_mmq.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/prefill/moe_fused_rdna4.hpp"
#endif
#include <cstring>
#include <map>
#include <memory>
#endif

#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#endif
// rocWMMA (the prompt sets on RDNA 3 / 4's matrix cores) as glm_batch.cu reads it: a device pass for gfx11 / gfx12
// only, the host pass when the build targets such a card (MAYA_HAS_WMMA)
#if defined(MAYA_USE_HIP) && \
    ((!(defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && MAYA_HAS_WMMA) || \
     ((defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
      defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))))
#define DS4_ROCWMMA 1
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_xor_sync
#pragma push_macro("__shfl_down_sync")
#undef __shfl_down_sync
#pragma push_macro("__shfl_up_sync")
#undef __shfl_up_sync
#pragma push_macro("__shfl_sync")
#undef __shfl_sync
#include <rocwmma/rocwmma.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
#else
#define DS4_ROCWMMA 0
#endif

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace maya::ds4::gguf::iq {
namespace {

constexpr int kWarps = 8, kThreads = kWarps * 32;

// ---------------------------------------------------------------- the types
template <int T>
struct Ty;
template <> struct Ty<kIQ2_XXS> { static constexpr int B = 66, TAB = 512, MIN = 0; };
template <> struct Ty<kIQ2_XS> { static constexpr int B = 74, TAB = 1024, MIN = 0; };   // (#357, @OscarSheng)
template <> struct Ty<kIQ2_S> { static constexpr int B = 82, TAB = 2048, MIN = 0; };
template <> struct Ty<kIQ3_XXS> { static constexpr int B = 98, TAB = 256, MIN = 0; };
template <> struct Ty<kIQ3_S> { static constexpr int B = 110, TAB = 512, MIN = 0; };
template <> struct Ty<kIQ4_XS> { static constexpr int B = 136, TAB = 4, MIN = 0; };
template <> struct Ty<kQ4_0> { static constexpr int B = 18, TAB = 0, MIN = 0; };     // (32 values a block: d, 16 bytes; bitwise decode)
template <> struct Ty<kIQ4_NL> { static constexpr int B = 18, TAB = 4, MIN = 0; };   // (32 values a block: d, 16 bytes)
template <> struct Ty<kQ4_K> { static constexpr int B = 144, TAB = 0, MIN = 1; };
template <> struct Ty<kQ5_K> { static constexpr int B = 176, TAB = 0, MIN = 1; };   // (a GGUF's dense weights in Q5_K)
template <> struct Ty<kQ2_K> { static constexpr int B = 84, TAB = 0, MIN = 1; };
template <> struct Ty<kQ3_K> { static constexpr int B = 110, TAB = 0, MIN = 0; };
template <> struct Ty<kIQ1_S> { static constexpr int B = 50, TAB = 2048, MIN = 0; };   // (iq1s_grid_gpu)
template <> struct Ty<kIQ1_M> { static constexpr int B = 56, TAB = 2048, MIN = 0; };
// the dense matrices' Q6_K (ql[128] the low nibbles, qh[64] the high 2 bits, scales[16] int8 a 16 values, d) and Q8_0
// (d, then 32 int8: a block of 32 values) - the GEMVs, the FP16 rows and decode_values (maya-mm3's MiniMax quants)
template <> struct Ty<kQ6_K> { static constexpr int B = 210, TAB = 0, MIN = 0; };
template <> struct Ty<kQ8_0> { static constexpr int B = 34, TAB = 0, MIN = 0; };
// MXFP4 (ds4_gguf.cu's own kernels everywhere else): a block of 32 values, an E8M0 scale then 16 code bytes; the light
// sets take it too
constexpr int kMXFP4 = 39;
template <> struct Ty<kMXFP4> { static constexpr int B = 17, TAB = 0, MIN = 0; };
template <int T> constexpr int kQK = T == kMXFP4 || T == kQ8_0 || T == kIQ4_NL || T == kQ4_0 ? 32 : 256;   // values a block
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98 &&
                  sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 && sizeof(block_q4_K) == 144 &&
                  sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_iq1_s) == 50 &&
                  sizeof(block_iq1_m) == 56 && sizeof(block_iq2_xs) == 74 && sizeof(block_q5_K) == 176 &&
                  sizeof(block_q6_K) == 210 && sizeof(block_q8_0) == 34 && sizeof(block_iq4_nl) == 18 &&
                  sizeof(block_q4_0) == 18,
              "ggml's block sizes");
static_assert(IQ1S_DELTA == 0.125f && IQ1M_DELTA == 0.125f, "IQ1's delta: the codes 8 g +- 1 below");

template <int T>
__host__ __device__ __forceinline__ size_t row_bytes_t(int k) { return (size_t) (k / kQK<T>) * Ty<T>::B; }

// the type's codebook into shared memory (u32 words; IQ4_XS, IQ4_NL: their 16 values, from bytes - an int8 table's
// alignment)
template <int T>
__device__ __forceinline__ void load_tab(uint32_t* tab) {
    if constexpr (T == kIQ4_XS || T == kIQ4_NL) {
        if (threadIdx.x < 4) {
            const uint8_t* kv = (const uint8_t*) kvalues_iq4nl + 4 * threadIdx.x;
            tab[threadIdx.x] = (uint32_t) kv[0] | (uint32_t) kv[1] << 8 | (uint32_t) kv[2] << 16 | (uint32_t) kv[3] << 24;
        }
    } else if constexpr (Ty<T>::TAB > 0) {
        const uint32_t* src = T == kIQ2_XXS                  ? (const uint32_t*) iq2xxs_grid
                              : T == kIQ2_XS                  ? (const uint32_t*) iq2xs_grid
                              : T == kIQ2_S                   ? (const uint32_t*) iq2s_grid
                              : T == kIQ3_XXS                 ? (const uint32_t*) iq3xxs_grid
                              : T == kIQ1_S || T == kIQ1_M    ? (const uint32_t*) iq1s_grid_gpu
                                                              : (const uint32_t*) iq3s_grid;
        for (int i = threadIdx.x; i < Ty<T>::TAB; i += blockDim.x) tab[i] = src[i];
    }
}

// (#529) DS4_IQ_STRICT_FP: on RDNA 4 (gfx1200 / gfx1201) and Vega 20 (gfx906) ROCm's clang contracted the token kernels' (NE 1) and the
// window kernels' (NE 4) multiply-adds differently, so their sums differed in the last bits (ds4_gguf_test there):
// there every rounding is explicit (no contraction, barriers the compiler cannot fold through) and IQ4_XS's rows load
// in 16-bit halves.  Elsewhere - gfx11 and the other AMD GPUs, CUDA - the kernels compile as before (the same bits and
// speed as v1.1.30: the barriers cost a Strix Halo ~7% of its decode).
#if defined(MAYA_USE_HIP) && defined(__clang__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx906__))
#define DS4_IQ_STRICT_FP 1
#else
#define DS4_IQ_STRICT_FP 0
#endif
__device__ __forceinline__ uint32_t ld2(const uint8_t* p) {   // 4 bytes from a 2-byte aligned address
    const uint16_t* q = (const uint16_t*) p;
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) { return *(const uint32_t*) p; }
__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half(*(const uint16_t*) p)); }
// 7 sign bits (bits 0..6 of v) -> the 8 signs, bit 7 their parity (ggml's ksigns_iq2xs)
__device__ __forceinline__ uint32_t ksigns8(uint32_t v) {
    v &= 127u;
    return v | ((__popc(v) & 1u) << 7);
}
// 4 grid bytes with the signs of bits 0..3 of b applied (bit i: byte i negative) - llama.cpp's HIP form, cheap where the
// SIMD byte instructions (__vcmpne4 / __vsub4) are emulated (Volta, RDNA): every grid byte is nonzero and <= 62, so
// (g ^ 0xff) + 1 = -g in each byte with no carry into the next
__device__ __forceinline__ int sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int) ((g ^ (lo * 255u)) + lo);
}
__device__ __forceinline__ int2 tab16(uint32_t q4, const uint32_t* t) {   // vecdotq's get_int_from_table_16
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t[0], t[1], q4 >> sh), hi = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
// IQ1_S / IQ1_M: 4 grid values as their int8 codes 8 g +- 1 (g in {-1, 0, 1}): iq1c, iq1_bias (ds4_iq1_codes.hpp)
// IQ1_M's F16 block scale: the top nibbles of its 4 scale words (s01: words 0, 1; s23: words 2, 3)
__device__ __forceinline__ float iq1m_d(uint32_t s01, uint32_t s23) {
    return __half2float(__ushort_as_half((unsigned short) iq1m_d16(s01, s23)));
}
__device__ __forceinline__ int q3k_scale(const uint8_t* sc, int is) {
    const int lo = is < 8 ? sc[is] & 15 : sc[is - 8] >> 4;
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
__device__ __forceinline__ void q4k_scale(const uint8_t* q, int j, int& d, int& m) {   // ggml's get_scale_min_k4
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// a 32-value sub-block (kb: its index in the row) as 32 int8 codes and its scales: weight i = d s q_i - m, s and m of
// its half (i < 16: s0, m0; else s1, m1)
struct Sub {
    int q[8];
    float d, m0, m1;
    int s0, s1;
};
// IQ1_S / IQ1_M: a sub-block's bytes as 4 words, apart from their decode (the token kernels load the next sub-block's
// while they decode this one's: a step of these small blocks is mostly the loads' latency) - IQ1_S: its qs word, its
// qh, d's F16 bits; IQ1_M: its qs word, its two qh bytes, the 4 scale words (d's nibbles in their tops)
struct Raw1 {
    uint32_t q4, h, s01, s23;
};
template <int T>
__device__ __forceinline__ void iq1_load(const uint8_t* __restrict__ row, int kb, Raw1& r) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * Ty<T>::B;
    if constexpr (T == kIQ1_S) {   // d, qs[32], qh[8] (u16: 4 x 3 index bits, the scale, the delta's sign)
        r.q4 = ld2(b + 2 + 4 * ib);
        r.h = *(const uint16_t*) (b + 34 + 2 * ib);
        r.s01 = *(const uint16_t*) b;
        r.s23 = 0;
    } else {   // qs[32], qh[16] (a byte for two groups of 8), scales[8] (+ d's nibbles)
        r.q4 = ld4(b + 4 * ib);
        r.h = *(const uint16_t*) (b + 32 + 2 * ib);
        r.s01 = ld4(b + 48);
        r.s23 = ld4(b + 52);
    }
}
// CT: IQ1_M's codes from its code table (tab: kIq1mCodes entries of two words, the persistent kernels') - the grid
// lookup and the delta's bias in one load, the same codes
template <int T, bool CT = false>
__device__ __forceinline__ void iq1_decode(const Raw1& r, int kb, const uint32_t* tab, Sub& s) {
    const int ib = kb & 7;
    if constexpr (T == kIQ1_S) {
        const uint32_t bias = iq1_bias(r.h & 0x8000u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = tab[((r.q4 >> (8 * l)) & 255u) | (((r.h >> (3 * l)) & 7u) << 8)];
            s.q[2 * l] = iq1c(g << 3, bias);       // values 8 l .. 8 l + 3: the low nibbles
            s.q[2 * l + 1] = iq1c(g >> 1, bias);   // 8 l + 4 .. 8 l + 7: the high ones
        }
        s.s0 = s.s1 = 2 * (int) ((r.h >> 12) & 7u) + 1;
        s.d = __half2float(__ushort_as_half((unsigned short) r.s01)) * 0.125f;
    } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) {   // group l: index bits 4 l .. 4 l + 2 of h, the delta's sign bit 4 l + 3
            if constexpr (CT) {
                const uint2 c = ((const uint2*) tab)[iq1m_entry(r.q4, r.h, l)];
                s.q[2 * l] = (int) c.x;
                s.q[2 * l + 1] = (int) c.y;
            } else {
                const uint32_t g = tab[((r.q4 >> (8 * l)) & 255u) | (((r.h >> (4 * l)) & 7u) << 8)];
                const uint32_t bias = iq1_bias((r.h >> (4 * l + 3)) & 1u);
                s.q[2 * l] = iq1c(g << 3, bias);
                s.q[2 * l + 1] = iq1c(g >> 1, bias);
            }
        }
        iq1m_scales(r.s01, r.s23, ib, s.s0, s.s1);   // (values 0..15, 16..31)
        s.d = iq1m_d(r.s01, r.s23) * 0.125f;
    }
    (void) ib;
}
template <int T, bool CT = false>
__device__ __forceinline__ void decode(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kQK<T> == 32 ? kb : kb >> 3) * Ty<T>::B;
    if constexpr (T == kMXFP4) {   // codes: value j in byte j's low nibble, j + 16 in its high one (any alignment)
        const uint32_t t[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};   // ggml's kvalues_mxfp4
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t* q = b + 1 + 4 * i;
            const int2 v = tab16((uint32_t) q[0] | (uint32_t) q[1] << 8 | (uint32_t) q[2] << 16 | (uint32_t) q[3] << 24, t);
            s.q[i] = v.x;
            s.q[4 + i] = v.y;
        }
        const uint32_t e = b[0];   // 2^(e - 128): ggml's GGML_E8M0_TO_FP32_HALF (the codes are the E2M1 values doubled)
        s.d = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        s.s0 = s.s1 = 1;
        (void) ib;
        (void) tab;
    } else if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a0 = ld2(q), a1 = ld2(q + 4);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[(a0 >> (8 * l)) & 255u];
            const uint32_t sg = ksigns8(a1 >> (7 * l));
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = s.s1 = 2 * (int) (a1 >> 28) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ2_XS) {   // 4 x (9-bit grid index | 7 sign bits), a 4-bit scale a half (#357)
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t sc = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = *(const uint16_t*) (q + 2 * l);
            const uint2 g = ((const uint2*) tab)[v & 511u];
            const uint32_t sg = ksigns8(v >> 9);
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = 2 * (int) (sc & 15) + 1;
        s.s1 = 2 * (int) (sc >> 4) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint32_t i4 = ld2(qs + 4 * ib), sg4 = ld2(qs + 32 + 4 * ib), h = b[66 + ib], sc = b[74 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = ((const uint2*) tab)[((i4 >> (8 * l)) & 255u) | ((h << (8 - 2 * l)) & 0x300u)];
            const uint32_t sg = sg4 >> (8 * l);
            s.q[2 * l] = sgn4(g.x, sg);
            s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
        }
        s.s0 = 2 * (int) (sc & 15) + 1;
        s.s1 = 2 * (int) (sc >> 4) + 1;
        s.d = h2f(b) * 0.125f;
    } else if constexpr (T == kIQ3_XXS) {
        const uint8_t* qs = b + 2;
        const uint32_t w0 = ld2(qs + 8 * ib), w1 = ld2(qs + 8 * ib + 4), aux = ld2(qs + 64 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? w0 : w1, sh = 16 * (l & 1);
            const uint32_t sg = ksigns8(aux >> (7 * l));
            s.q[2 * l] = sgn4(tab[(w >> sh) & 255u], sg);
            s.q[2 * l + 1] = sgn4(tab[(w >> (sh + 8)) & 255u], sg >> 4);
        }
        s.s0 = s.s1 = 2 * (int) (aux >> 28) + 1;
        s.d = h2f(b) * 0.25f;
    } else if constexpr (T == kIQ3_S) {
        const uint8_t* qs = b + 2;
        const uint32_t w0 = ld2(qs + 8 * ib), w1 = ld2(qs + 8 * ib + 4), h = b[66 + ib], s4 = ld2(b + 74 + 4 * ib);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? w0 : w1, sh = 16 * (l & 1);
            const uint32_t i1 = ((w >> sh) & 255u) | ((h << (8 - 2 * l)) & 256u);
            const uint32_t i2 = ((w >> (sh + 8)) & 255u) | ((h << (7 - 2 * l)) & 256u);
            const uint32_t sg = s4 >> (8 * l);
            s.q[2 * l] = sgn4(tab[i1], sg);
            s.q[2 * l + 1] = sgn4(tab[i2], sg >> 4);
        }
        s.s0 = s.s1 = 1 + 2 * (int) ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
        s.d = h2f(b);
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = *(const uint16_t*) (b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(DS4_IQ_STRICT_FP ? ld2(qs + 4 * t) : ld4(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = ls - 32;
        s.d = h2f(b);
    } else if constexpr (T == kIQ4_NL) {   // a block of 32 (b: block kb): d, then value j's code in byte j's low nibble
        const uint8_t* qs = b + 2;           // (j < 16) or byte j - 16's high one; 18-byte blocks: 2-byte aligned
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int2 v = tab16(ld2(qs + 4 * t), tab);
            s.q[t] = v.x;
            s.q[4 + t] = v.y;
        }
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
        (void) ib;
    } else if constexpr (T == kQ4_0) {   // block of 32: F16 d + 16 packed nibble bytes, signed value = nibble - 8
        // Branchless aligned 5-load path when row is 4-byte aligned (all standard allocations), else ld2 fallback.
        // Zero shared memory, zero table lookups: ((nib + 0x78) ^ 0x80) maps [0..15] -> int8 [-8..+7] with no carries.
        uint32_t qw[4];
        uint16_t dh;
        if (((uintptr_t) b & 1u) == 0u) {
            const uint32_t odd = (uint32_t) ((uintptr_t) b & 2u);
            const uint32_t* m = (const uint32_t*) (b - odd);
            const uint32_t w0 = m[0], w1 = m[1], w2 = m[2], w3 = m[3];
            const uint32_t w4 = odd ? m[4] : (uint32_t) *(const uint16_t*) (m + 4);
            dh = (uint16_t) (odd ? (w0 >> 16) : (w0 & 0xffffu));
            qw[0] = odd ? w1 : ((w0 >> 16) | (w1 << 16));
            qw[1] = odd ? w2 : ((w1 >> 16) | (w2 << 16));
            qw[2] = odd ? w3 : ((w2 >> 16) | (w3 << 16));
            qw[3] = odd ? w4 : ((w3 >> 16) | (w4 << 16));
        } else {
            dh = *(const uint16_t*) b;
            const uint8_t* qs = b + 2;
#pragma unroll
            for (int t = 0; t < 4; ++t) qw[t] = ld2(qs + 4 * t);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t w = qw[t];
            s.q[t]     = (int) (((w & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
            s.q[4 + t] = (int) ((((w >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
        }
        s.s0 = s.s1 = 1;
        s.d = __half2float(__ushort_as_half(dh));
        (void) ib;
        (void) tab;
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu);
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        float m0 = h2f(b + 2) * (float) m;
#if DS4_IQ_STRICT_FP
        asm volatile("" : "+v"(m0));
#endif
        s.m0 = s.m1 = m0;
    } else if constexpr (T == kQ5_K) {   // Q4_K's nibbles and scales, the 5th bit from qh (bit ib of each value's byte)
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const uint8_t* qs = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            s.q[t] = (int) (((ld4(qs + 4 * t) >> sh) & 0x0f0f0f0fu) | (((ld4(b + 16 + 4 * t) >> ib) & 0x01010101u) << 4));
        s.s0 = s.s1 = sc;
        s.d = h2f(b);
        float m0 = h2f(b + 2) * (float) m;
#if DS4_IQ_STRICT_FP
        asm volatile("" : "+v"(m0));
#endif
        s.m0 = s.m1 = m0;
    } else if constexpr (T == kQ2_K) {
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b + 16 + 32 * n;
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ((ld4(qs + 4 * t) >> (2 * j)) & 0x03030303u);
        const int c0 = b[8 * n + 2 * j], c1 = b[8 * n + 2 * j + 1];
        const float dmin = h2f(b + 82);
        s.s0 = c0 & 15;
        s.s1 = c1 & 15;
        s.d = h2f(b + 80);
        float m0 = dmin * (float) (c0 >> 4), m1 = dmin * (float) (c1 >> 4);
#if DS4_IQ_STRICT_FP
        asm volatile("" : "+v"(m0), "+v"(m1));
#endif
        s.m0 = m0;
        s.m1 = m1;
    } else if constexpr (T == kIQ1_S || T == kIQ1_M) {
        Raw1 r;
        iq1_load<T>(row, kb, r);
        iq1_decode<T, CT>(r, kb, tab, s);
        (void) b;
    } else if constexpr (T == kQ6_K) {   // quarter ib & 3 of half ib >> 2: ggml's dequantize_row_q6_K's loop
        const int hf = ib >> 2, qt = ib & 3;
        const uint8_t* ql = b + 64 * hf + 32 * (qt & 1);
        const uint8_t* qh = b + 128 + 32 * hf;
        const int8_t* sc = (const int8_t*) (b + 192 + 8 * hf + 2 * qt);
#if !defined(DS4_IQ_Q6_LD2)
        // (ql's and qh's 32 bytes each from 9 aligned words, shifted into place: a block is 2-byte aligned, and ld2's
        //  two 16-bit loads a word made 32 loads a sub-block - a Q6_K GEMV of one column is bound by them on a V100.
        //  The words read: ql's from 2 bytes before it at most - inside the block, or the 2 bytes before a block that
        //  starts 2 bytes past a word, inside the matrix's allocation as mv's check of its start - to 2 bytes past its
        //  end (qh's start); qh's to the scales.  The same bytes: the same bits)
        const uint32_t sh = 8u * (uint32_t) ((uintptr_t) ql & 3u);   // (ql and qh: both the block's alignment)
        const uint32_t* la = (const uint32_t*) (ql - ((uintptr_t) ql & 3u));
        const uint32_t* ha = (const uint32_t*) (qh - ((uintptr_t) qh & 3u));
        uint32_t lw[9], hw[9];
#if defined(__HIP_DEVICE_COMPILE__)
        // On AMDGPU, global_load_b128 requires only 4-byte alignment; two b128 + one b32 per array cuts 18 scalar
        // loads to 6 instructions while reading the exact same 9 words.
        using u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
        const u4_a4 l0 = ((const u4_a4*) la)[0], l1 = ((const u4_a4*) la)[1];
        const u4_a4 h0 = ((const u4_a4*) ha)[0], h1 = ((const u4_a4*) ha)[1];
        lw[0] = l0.x; lw[1] = l0.y; lw[2] = l0.z; lw[3] = l0.w;
        lw[4] = l1.x; lw[5] = l1.y; lw[6] = l1.z; lw[7] = l1.w;
        lw[8] = la[8];
        hw[0] = h0.x; hw[1] = h0.y; hw[2] = h0.z; hw[3] = h0.w;
        hw[4] = h1.x; hw[5] = h1.y; hw[6] = h1.z; hw[7] = h1.w;
        hw[8] = ha[8];
#else
#pragma unroll
        for (int t = 0; t < 9; ++t) {
            lw[t] = la[t];
            hw[t] = ha[t];
        }
#endif
#endif
#pragma unroll
        for (int t = 0; t < 8; ++t) {
#if !defined(DS4_IQ_Q6_LD2)
            const uint32_t v = ((__funnelshift_r(lw[t], lw[t + 1], sh) >> (4 * (qt >> 1))) & 0x0f0f0f0fu) |
                               (((__funnelshift_r(hw[t], hw[t + 1], sh) >> (2 * qt)) & 0x03030303u) << 4);
#else
            const uint32_t v = ((ld2(ql + 4 * t) >> (4 * (qt >> 1))) & 0x0f0f0f0fu) |
                               (((ld2(qh + 4 * t) >> (2 * qt)) & 0x03030303u) << 4);
#endif
            // (each byte v - 32 for v in 0..63, no carry between them: v ^ 32, the top two bits set where v < 32)
            const uint32_t lo = (~v) & 0x20202020u;
            s.q[t] = (int) ((v ^ 0x20202020u) | (lo << 1) | (lo << 2));
        }
        s.s0 = sc[0];
        s.s1 = sc[1];
        s.d = h2f(b + 208);
    } else if constexpr (T == kQ8_0) {   // a block of 32 (b: block kb), 2-byte aligned
#pragma unroll
        for (int t = 0; t < 8; ++t) s.q[t] = (int) ld2(b + 2 + 4 * t);
        s.s0 = s.s1 = 1;
        s.d = h2f(b);
        (void) ib;
        (void) tab;
    } else {   // Q3_K
        const int n = ib >> 2, j = ib & 3;
        const uint8_t* qs = b + 32 + 32 * n;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t ql = (ld2(qs + 4 * t) >> (2 * j)) & 0x03030303u;
            const uint32_t neg = ((~ld2(b + 4 * t)) >> (4 * n + j)) & 0x01010101u;
            s.q[t] = (int) (ql | (neg * 0xFCu));   // (q - 4 in a byte: q + 0xFC, no carry for q <= 3)
        }
        s.s0 = q3k_scale(b + 96, 8 * n + 2 * j);
        s.s1 = q3k_scale(b + 96, 8 * n + 2 * j + 1);
        s.d = h2f(b + 108);
    }
}
__device__ __forceinline__ float fadd_no_fma(float a, float b) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
    float r = a + b;
    asm volatile("" : "+v"(r));
    return r;
#else
    return __fadd_rn(a, b);
#endif
}
__device__ __forceinline__ float fsub_no_fma(float a, float b) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
    float r = a - b;
    asm volatile("" : "+v"(r));
    return r;
#else
    return __fsub_rn(a, b);
#endif
}
__device__ __forceinline__ float fmul_no_fma(float a, float b) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
    float r = a * b;
    asm volatile("" : "+v"(r));
    return r;
#else
    return __fmul_rn(a, b);
#endif
}
__device__ __forceinline__ float fma_no_contract(float a, float b, float c) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
    asm volatile("" : "+v"(a), "+v"(b), "+v"(c));
    float r = __builtin_fmaf(a, b, c);
    asm volatile("" : "+v"(r));
    return r;
#else
    return fmaf(a, b, c);
#endif
}

// The K-quants' minimum term (Q4_K, Q5_K, Q2_K, Q3_K): v = d X - (m0 sl + m1 sh).  CUDA's __fmul_rn / __fadd_rn /
// __fsub_rn round each operation; HIP's are the plain operators, which ROCm's clang contracts into FMAs - and not the
// same way in every instantiation: on gfx11 the token kernels (NE 1) and the window kernels (NE 4 ..) of one matrix
// rounded differently, so a verify window's rows were not the rows the tokens get one at a time and an answer with
// drafts could leave the answer without (seen with Q5_K experts on a Radeon 8065S).  MF names the rounding, the same
// in every instantiation of a role:
//   -1  the expression as written (CUDA: each operation rounded; the strict HIP targets: the same behind barriers)
//    0  each operation rounded            1  W = fma(m0, sl, m1 sh)            2  W = fma(m1, sh, m0 sl)
//    3  v = fma(d, X, -W), W as 0         4  ... W as 1                         5  ... W as 2
// kMinG / kMinU / kMinDN / kMinMV: the gate's, the up's, the down's and the GEMV kernels'.  A HIP build outside the
// strict targets that asks for it (DS4_IQ_MIN_FORMS: maya-hy4's, whose Maya-L has Q5_K experts) takes the forms its
// token kernels - the answers without drafts - had from ROCm 7's clang on gfx1151 (hy4_experts_test, HY4_EXPERTS_K:
// the bits before and after), so those keep their bits and the windows now match them.  DS4_IQ_MF_G / _U / _DN / _MV:
// a build's own choice.  The other builds of this file compile as before.
#if defined(MAYA_USE_HIP) && !DS4_IQ_STRICT_FP && defined(DS4_IQ_MIN_FORMS)
#if !defined(DS4_IQ_MF_G)
#define DS4_IQ_MF_G 4
#endif
#if !defined(DS4_IQ_MF_U)
#define DS4_IQ_MF_U 5
#endif
#if !defined(DS4_IQ_MF_DN)
#define DS4_IQ_MF_DN 5
#endif
#if !defined(DS4_IQ_MF_MV)
#define DS4_IQ_MF_MV 4
#endif
constexpr int kMinG = DS4_IQ_MF_G, kMinU = DS4_IQ_MF_U, kMinDN = DS4_IQ_MF_DN, kMinMV = DS4_IQ_MF_MV;
#else
constexpr int kMinG = -1, kMinU = -1, kMinDN = -1, kMinMV = -1;
#endif
__device__ __forceinline__ float min_bar(float v) {   // (a value the compiler cannot fold a rounding through)
#if defined(MAYA_USE_HIP) && defined(__clang__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}

// the sub-block against 32 int8 activations (xa: values 0..15, xb: 16..31), before their scale: an exact integer dot,
// its scales in F32 (explicit roundings: every instantiation the same bits)
template <int T, int MF = -1>
__device__ __forceinline__ float sub_dot(const Sub& s, const int4& xa, const int4& xb) {
    int lo = __dp4a(s.q[0], xa.x, 0);
    lo = __dp4a(s.q[1], xa.y, lo);
    lo = __dp4a(s.q[2], xa.z, lo);
    lo = __dp4a(s.q[3], xa.w, lo);
    int hi = __dp4a(s.q[4], xb.x, 0);
    hi = __dp4a(s.q[5], xb.y, hi);
    hi = __dp4a(s.q[6], xb.z, hi);
    hi = __dp4a(s.q[7], xb.w, hi);
    if constexpr (Ty<T>::MIN && MF >= 0) {
        int sl = __dp4a(0x01010101, xa.x, 0);
        sl = __dp4a(0x01010101, xa.y, sl);
        sl = __dp4a(0x01010101, xa.z, sl);
        sl = __dp4a(0x01010101, xa.w, sl);
        int sh = __dp4a(0x01010101, xb.x, 0);
        sh = __dp4a(0x01010101, xb.y, sh);
        sh = __dp4a(0x01010101, xb.z, sh);
        sh = __dp4a(0x01010101, xb.w, sh);
        const float d = min_bar(s.d), X = min_bar((float) (s.s0 * lo + s.s1 * hi));
        const float m0 = min_bar(s.m0), m1 = min_bar(s.m1), fl = min_bar((float) sl), fh = min_bar((float) sh);
        float W;
        if constexpr (MF % 3 == 0) W = min_bar(min_bar(m0 * fl) + min_bar(m1 * fh));
        else if constexpr (MF % 3 == 1) W = min_bar(fmaf(m0, fl, min_bar(m1 * fh)));
        else W = min_bar(fmaf(m1, fh, min_bar(m0 * fl)));
        if constexpr (MF < 3) return min_bar(min_bar(d * X) - W);
        else return min_bar(fmaf(d, X, min_bar(-W)));
    }
    float v = fmul_no_fma(s.d, (float) (s.s0 * lo + s.s1 * hi));
    if constexpr (Ty<T>::MIN) {
        int sl = __dp4a(0x01010101, xa.x, 0);
        sl = __dp4a(0x01010101, xa.y, sl);
        sl = __dp4a(0x01010101, xa.z, sl);
        sl = __dp4a(0x01010101, xa.w, sl);
        int sh = __dp4a(0x01010101, xb.x, 0);
        sh = __dp4a(0x01010101, xb.y, sh);
        sh = __dp4a(0x01010101, xb.z, sh);
        sh = __dp4a(0x01010101, xb.w, sh);
        v = fsub_no_fma(v, fadd_no_fma(fmul_no_fma(s.m0, (float) sl), fmul_no_fma(s.m1, (float) sh)));
    }
    return v;
}

// Q6_K unsigned-weight (0..63) decode + exact offset dot: dot(v - 32, x) = dot(v, x) - 32 * sum(x).
// Eliminates the per-byte -32 sign extension in decode<kQ6_K> while keeping exact int32/fp32 bits.
__device__ __forceinline__ void decode_q6k_u6(const uint8_t* __restrict__ row, int kb, Sub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * Ty<kQ6_K>::B;
    const int hf = ib >> 2, qt = ib & 3;
    const uint8_t* ql = b + 64 * hf + 32 * (qt & 1);
    const uint8_t* qh = b + 128 + 32 * hf;
    const int8_t* sc = (const int8_t*) (b + 192 + 8 * hf + 2 * qt);
#if !defined(DS4_IQ_Q6_LD2)
    const uint32_t sh = 8u * (uint32_t) ((uintptr_t) ql & 3u);
    const uint32_t* la = (const uint32_t*) (ql - ((uintptr_t) ql & 3u));
    const uint32_t* ha = (const uint32_t*) (qh - ((uintptr_t) qh & 3u));
    const uint32_t lsh = (uint32_t) (4 * (qt >> 1));
    const uint32_t hsh = (uint32_t) (2 * qt);
    auto unpack4 = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1) -> int {
        const uint32_t lo = (__funnelshift_r(w0, w1, sh) >> lsh) & 0x0f0f0f0fu;
        const uint32_t hi = ((__funnelshift_r(h0, h1, sh) >> hsh) & 0x03030303u) << 4;
        return (int) (lo | hi);
    };
#if defined(__HIP_DEVICE_COMPILE__)
    using u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const u4_a4 l0 = ((const u4_a4*) la)[0], l1 = ((const u4_a4*) la)[1];
    const u4_a4 h0 = ((const u4_a4*) ha)[0], h1 = ((const u4_a4*) ha)[1];
    const uint32_t l8 = la[8], h8 = ha[8];
    s.q[0] = unpack4(l0.x, l0.y, h0.x, h0.y);
    s.q[1] = unpack4(l0.y, l0.z, h0.y, h0.z);
    s.q[2] = unpack4(l0.z, l0.w, h0.z, h0.w);
    s.q[3] = unpack4(l0.w, l1.x, h0.w, h1.x);
    s.q[4] = unpack4(l1.x, l1.y, h1.x, h1.y);
    s.q[5] = unpack4(l1.y, l1.z, h1.y, h1.z);
    s.q[6] = unpack4(l1.z, l1.w, h1.z, h1.w);
    s.q[7] = unpack4(l1.w, l8,   h1.w, h8);
#else
    uint32_t lw[9], hw[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        lw[t] = la[t];
        hw[t] = ha[t];
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) s.q[t] = unpack4(lw[t], lw[t + 1], hw[t], hw[t + 1]);
#endif
#else
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t v = ((ld2(ql + 4 * t) >> (4 * (qt >> 1))) & 0x0f0f0f0fu) |
                           (((ld2(qh + 4 * t) >> (2 * qt)) & 0x03030303u) << 4);
        s.q[t] = (int) v;
    }
#endif
    {
        const uint16_t sc2 = *(const uint16_t*) sc;   // sc is 2-byte aligned (b even, offset even)
        s.s0 = (int) (int8_t) (sc2 & 0xffu);
        s.s1 = (int) (int8_t) (sc2 >> 8);
    }
    s.d = h2f(b + 208);
}

// The unpack/scale half of decode_q6k_u6 for a chunk whose 18 raw words were prefetched into lw / hw (the
// loads are issued a chunk ahead, their latency hidden behind the previous chunk's dot - the same values, the
// same bits).
__device__ __forceinline__ void decode_q6k_u6_pre(const uint8_t* __restrict__ row, int kb,
                                                  const uint32_t* __restrict__ lw, const uint32_t* __restrict__ hw,
                                                  Sub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * Ty<kQ6_K>::B;
    const int hf = ib >> 2, qt = ib & 3;
    const uint32_t sh = 8u * (uint32_t) ((uintptr_t) (b + 64 * hf + 32 * (qt & 1)) & 3u);
    const uint32_t lsh = (uint32_t) (4 * (qt >> 1));
    const uint32_t hsh = (uint32_t) (2 * qt);
    auto unpack4 = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1) -> int {
        const uint32_t lo = (__funnelshift_r(w0, w1, sh) >> lsh) & 0x0f0f0f0fu;
        const uint32_t hi = ((__funnelshift_r(h0, h1, sh) >> hsh) & 0x03030303u) << 4;
        return (int) (lo | hi);
    };
#pragma unroll
    for (int t = 0; t < 8; ++t) s.q[t] = unpack4(lw[t], lw[t + 1], hw[t], hw[t + 1]);
    const int8_t* sc = (const int8_t*) (b + 192 + 8 * hf + 2 * qt);
    {
        const uint16_t sc2 = *(const uint16_t*) sc;
        s.s0 = (int) (int8_t) (sc2 & 0xffu);
        s.s1 = (int) (int8_t) (sc2 >> 8);
    }
    s.d = h2f(b + 208);
}

__device__ __forceinline__ int q6k_neg32_sum16(const int4& x) {
    int s = __dp4a(0x01010101, x.x, 0);
    s = __dp4a(0x01010101, x.y, s);
    s = __dp4a(0x01010101, x.z, s);
    s = __dp4a(0x01010101, x.w, s);
    return -(s << 5);
}

__device__ __forceinline__ float sub_dot_q6k_u6(const Sub& s, const int4& xa, const int4& xb, int neg32_lo, int neg32_hi) {
    int lo = __dp4a(s.q[0], xa.x, neg32_lo);
    lo = __dp4a(s.q[1], xa.y, lo);
    lo = __dp4a(s.q[2], xa.z, lo);
    lo = __dp4a(s.q[3], xa.w, lo);
    int hi = __dp4a(s.q[4], xb.x, neg32_hi);
    hi = __dp4a(s.q[5], xb.y, hi);
    hi = __dp4a(s.q[6], xb.z, hi);
    hi = __dp4a(s.q[7], xb.w, hi);
    return fmul_no_fma(s.d, (float) (s.s0 * lo + s.s1 * hi));
}

// values [8 p, 8 p + 8) of sub-block kb, as F32 (the prompt sets' tiles): ggml's dequantize_row_* values
template <int T>
__device__ __forceinline__ void deq8(const uint8_t* __restrict__ row, int kb, int p, const uint32_t* tab, float* w) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kQK<T> == 32 ? kb : kb >> 3) * Ty<T>::B;
    if constexpr (T == kMXFP4) {
        static constexpr signed char kMxLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint32_t e = b[0];
        const float dl = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        const int b0 = (p & 1) * 8, hn = p >> 1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t c = b[1 + b0 + j];
            w[j] = (float) kMxLut[hn ? (c >> 4) : (c & 15u)] * dl;
        }
        (void) ib;
        (void) tab;
    } else if constexpr (T == kIQ2_XXS) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a1 = ld2(q + 4);
        const uint2 g = ((const uint2*) tab)[q[p]];
        const uint32_t v = (a1 >> (7 * p)) & 127u, sg = v | ((__popc(v) & 1u) << 7);
        const float dl = h2f(b) * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ2_XS) {   // (#357)
        const uint32_t v = *(const uint16_t*) (b + 2 + 8 * ib + 2 * p), sc = b[66 + ib];
        const uint2 g = ((const uint2*) tab)[v & 511u];
        const uint32_t sg = ksigns8(v >> 9);
        const float dl = h2f(b) * (float) (2 * (int) (p < 2 ? sc & 15 : sc >> 4) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ2_S) {
        const uint8_t* qs = b + 2;
        const uint32_t idx = qs[4 * ib + p] | ((((uint32_t) b[66 + ib]) << (8 - 2 * p)) & 0x300u);
        const uint32_t sg = qs[32 + 4 * ib + p], sc = b[74 + ib];
        const uint2 g = ((const uint2*) tab)[idx];
        const float dl = h2f(b) * (float) (2 * (int) (p < 2 ? sc & 15 : sc >> 4) + 1) * 0.125f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g.x >> (8 * j) : g.y >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ3_XXS || T == kIQ3_S) {
        const uint8_t* qs = b + 2;
        uint32_t g1, g2, sg;
        float dl;
        if constexpr (T == kIQ3_XXS) {
            const uint32_t aux = ld2(qs + 64 + 4 * ib), v = (aux >> (7 * p)) & 127u;
            g1 = tab[qs[8 * ib + 2 * p]];
            g2 = tab[qs[8 * ib + 2 * p + 1]];
            sg = v | ((__popc(v) & 1u) << 7);
            dl = h2f(b) * (float) (2 * (int) (aux >> 28) + 1) * 0.25f;
        } else {
            const uint32_t h = b[66 + ib];
            g1 = tab[qs[8 * ib + 2 * p] | ((h << (8 - 2 * p)) & 256u)];
            g2 = tab[qs[8 * ib + 2 * p + 1] | ((h << (7 - 2 * p)) & 256u)];
            sg = b[74 + 4 * ib + p];
            dl = h2f(b) * (float) (1 + 2 * (int) ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) ((j < 4 ? g1 >> (8 * j) : g2 >> (8 * (j - 4))) & 255u);
            w[j] = (sg >> j) & 1u ? -(dl * gv) : dl * gv;
        }
    } else if constexpr (T == kIQ4_XS) {
        const uint32_t sh = *(const uint16_t*) (b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = h2f(b) * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
    } else if constexpr (T == kIQ4_NL) {   // (block kb: 32 values, as IQ4_XS's sub-block)
        const float dl = h2f(b);
        const uint8_t* qs = b + 2 + 8 * (p & 1);
        const int8_t* kv = (const int8_t*) tab;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) kv[p < 2 ? qs[j] & 15 : qs[j] >> 4];
        (void) ib;
    } else if constexpr (T == kQ4_0) {
        const float dl = h2f(b);
        const uint8_t* qs = b + 2 + 8 * (p & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) ((int) (p < 2 ? (qs[j] & 15) : (qs[j] >> 4)) - 8);
        (void) ib;
        (void) tab;
    } else if constexpr (T == kQ4_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
        const uint8_t* qs = b + 16 + 32 * (ib >> 1) + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d1 * (float) ((ib & 1) ? qs[j] >> 4 : qs[j] & 15) - m1;
    } else if constexpr (T == kQ5_K) {
        int sc, m;
        q4k_scale(b + 4, ib, sc, m);
        const float d1 = h2f(b) * (float) sc, m1 = h2f(b + 2) * (float) m;
        const uint8_t* qs = b + 48 + 32 * (ib >> 1) + 8 * p;
        const uint8_t* qh = b + 16 + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = d1 * (float) (((ib & 1) ? qs[j] >> 4 : qs[j] & 15) | (((qh[j] >> ib) & 1) << 4)) - m1;
    } else if constexpr (T == kQ2_K) {
        const int n = ib >> 2, jj = ib & 3;
        const int c = b[8 * n + 2 * jj + (p >> 1)];
        const float dl = h2f(b + 80) * (float) (c & 15), ml = h2f(b + 82) * (float) (c >> 4);
        const uint8_t* qs = b + 16 + 32 * n + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * (float) ((qs[j] >> (2 * jj)) & 3) - ml;
    } else if constexpr (T == kIQ1_S || T == kIQ1_M) {   // ggml's dl (grid + delta), group p of the sub-block
        uint32_t g;
        float dl, dt;
        if constexpr (T == kIQ1_S) {
            const uint32_t h = *(const uint16_t*) (b + 34 + 2 * ib);
            g = tab[b[2 + 4 * ib + p] | (((h >> (3 * p)) & 7u) << 8)];
            dl = h2f(b) * (float) (2 * (int) ((h >> 12) & 7u) + 1);
            dt = h & 0x8000u ? -IQ1S_DELTA : IQ1S_DELTA;
        } else {
            const uint32_t h = *(const uint16_t*) (b + 32 + 2 * ib);
            const uint32_t s01 = ld4(b + 48), s23 = ld4(b + 52);
            const uint32_t sw = ((ib >> 1) < 2 ? s01 : s23) >> (16 * ((ib >> 1) & 1) + 6 * (ib & 1) + 3 * (p >> 1));
            g = tab[b[4 * ib + p] | (((h >> (4 * p)) & 7u) << 8)];
            dl = iq1m_d(s01, s23) * (float) (2 * (int) (sw & 7u) + 1);
            dt = (h >> (4 * p + 3)) & 1u ? -IQ1S_DELTA : IQ1S_DELTA;   // (ggml's dequantize_row_iq1_m: IQ1S_DELTA)
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dl * ((float) ((int) ((g >> (8 * (j & 3) + 4 * (j >> 2))) & 15u) - 1) + dt);
    } else if constexpr (T == kQ6_K) {   // d * scale * q, ggml's order (ds4_q6k.cuh's q6k_value)
        const int hf = ib >> 2, qt = ib & 3;
        const uint8_t* ql = b + 64 * hf + 32 * (qt & 1) + 8 * p;
        const uint8_t* qh = b + 128 + 32 * hf + 8 * p;
        const float dl = __fmul_rn(h2f(b + 208), (float) ((const int8_t*) (b + 192 + 8 * hf + 2 * qt))[p >> 1]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = __fmul_rn(dl, (float) ((int) (((ql[j] >> (4 * (qt >> 1))) & 15) | (((qh[j] >> (2 * qt)) & 3) << 4)) - 32));
    } else if constexpr (T == kQ8_0) {   // (blocks of 32: block kb, not kb >> 3)
        const uint8_t* q8 = row + (size_t) kb * Ty<T>::B;
        const float d = h2f(q8);
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d * (float) (int8_t) q8[2 + 8 * p + j];
        (void) b;
    } else {   // Q3_K
        const int n = ib >> 2, jj = ib & 3;
        const float dl = h2f(b + 108) * (float) q3k_scale(b + 96, 8 * n + 2 * jj + (p >> 1));
        const uint8_t* qs = b + 32 + 32 * n + 8 * p;
        const uint8_t* hm = b + 8 * p;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w[j] = dl * (float) ((int) ((qs[j] >> (2 * jj)) & 3) - (((hm[j] >> (4 * n + jj)) & 1) ? 0 : 4));
    }
}

#if defined(MAYA_USE_HIP) && (defined(__gfx90a__) || defined(__gfx906__))
__device__ __forceinline__ float hip_xor16(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
}
__device__ __forceinline__ float hip_xor8(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
}
__device__ __forceinline__ float hip_xor4(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
}
__device__ __forceinline__ float hip_xor2(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
}
__device__ __forceinline__ float hip_xor1(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && (defined(__gfx90a__) || defined(__gfx906__))
#if DS4_IQ_STRICT_FP
    v = fadd_no_fma(v, hip_xor16(v));
    v = fadd_no_fma(v, hip_xor8(v));
    v = fadd_no_fma(v, hip_xor4(v));
    v = fadd_no_fma(v, hip_xor2(v));
    v = fadd_no_fma(v, hip_xor1(v));
#else
    v += hip_xor16(v);
    v += hip_xor8(v);
    v += hip_xor4(v);
    v += hip_xor2(v);
    v += hip_xor1(v);
#endif
    return v;
#else   // (the shuffle's xor order 16, 8, 4, 2, 1; maya_lane_xor: in registers on RDNA, the same bits)
#if DS4_IQ_STRICT_FP
    v = fadd_no_fma(v, maya_lane_xor<16>(v));
    v = fadd_no_fma(v, maya_lane_xor<8>(v));
    v = fadd_no_fma(v, maya_lane_xor<4>(v));
    v = fadd_no_fma(v, maya_lane_xor<2>(v));
    v = fadd_no_fma(v, maya_lane_xor<1>(v));
#else
    v += maya_lane_xor<16>(v);
    v += maya_lane_xor<8>(v);
    v += maya_lane_xor<4>(v);
    v += maya_lane_xor<2>(v);
    v += maya_lane_xor<1>(v);
#endif
    return v;
#endif
}
#ifdef MAYA_LING_SWIGLU   // (maya-ling only: a negative limit = the post-SiLU clamp; every other engine takes the #else)
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {   // (ds4_gguf.cu's; < 0: post-SiLU clamp)
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
        return fmul_no_fma(__fdiv_rn(gv, fadd_no_fma(1.0f, expf(-gv))), uv);
    }
    const float act = __fdiv_rn(gv, fadd_no_fma(1.0f, expf(-gv)));
    if (limit < 0.0f) {
        const float L = -limit;
        return fmul_no_fma(fminf(act, L), fminf(fmaxf(uv, -L), L));
    }
    return fmul_no_fma(act, uv);
}
#else
__device__ __forceinline__ float swiglu(float gv, float uv, float limit) {   // (ds4_gguf.cu's)
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return fmul_no_fma(__fdiv_rn(gv, fadd_no_fma(1.0f, expf(-gv))), uv);
}
#endif
// MiniMax-M3.1's swigluoai (mm3_exl3.cu's: the same operations)
__device__ __forceinline__ float swigluoai(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    return __fmul_rn(__fdiv_rn(gv, __fadd_rn(1.0f, expf(__fmul_rn(-kOaiAlpha, gv)))), __fadd_rn(uv, 1.0f));
}
// The gate / up kernels' epilogue, a template parameter EPI (DeepSeek's kernels: EPI 0, the code they always had):
//   0  gate and up in one pass, h = DeepSeek's clamped SwiGLU      1  ... h = swigluoai (Args::act kActOai)
//   2  the gate alone, its F32 sums out (h, or SetArgs::graw)       3  the up alone, h = act_split(those sums, up)
// 2 then 3: a layer whose gate and up are of different types (Args::tu) - each value the one pass's
template <int EPI>
constexpr bool kBoth = EPI < 2;   // (gate and up in this pass)
template <int EPI>
__device__ __forceinline__ float act_out(float gv, float uv, float limit, int pexp = 0) {
    if constexpr (EPI == 0) return pexp ? maya::ds4::par::swiglu_portable(gv, uv, limit) : swiglu(gv, uv, limit);
    else return swigluoai(gv, uv, limit);
}
// EPI 3's h: the gate's sums (EPI 2's) with the up's, the one pass's epilogue for the layer's activation (act: Args /
// SetArgs::act) - kActOai: swigluoai (EPI 1's); kActSwiglu: EPI 0's, maya-ling's post-SiLU clamp included
__device__ __forceinline__ float act_split(float gv, float uv, float limit, int act, int pexp = 0) {
    return act == kActOai ? swigluoai(gv, uv, limit) : act_out<0>(gv, uv, limit, pexp);
}
template <int EPI>
constexpr int kRole0 = EPI == 3 ? 1 : 0;   // the matrix the pass reads first (3: the up)
__device__ __forceinline__ bool group(const Args& a, int grp, const uint8_t*& blob, int& m0, int& m1) {
    if (a.grp_ptr == nullptr) {
        const unsigned long long p = a.plan_ptr[grp];
        if (p == 0ull) return false;
        blob = (const uint8_t*) p;
        m0 = grp;
        m1 = grp + 1;
        return true;
    }
    if (grp >= *a.n_groups) return false;
    blob = (const uint8_t*) a.grp_ptr[grp];
    m0 = a.grp_start[grp];
    m1 = a.grp_start[grp + 1];
    return true;
}

// ---------------------------------------------------------------- token / window experts
// RW rows a warp, 32 / RW lanes a row (a lane a sub-block a step), their sums over those lanes
template <int RW>
__device__ __forceinline__ float lanes_sum(float v) {
#if defined(MAYA_USE_HIP) && (defined(__gfx90a__) || defined(__gfx906__))
#if DS4_IQ_STRICT_FP
    if constexpr (RW <= 1) v = fadd_no_fma(v, hip_xor16(v));
    if constexpr (RW <= 2) v = fadd_no_fma(v, hip_xor8(v));
    if constexpr (RW <= 4) v = fadd_no_fma(v, hip_xor4(v));
    if constexpr (RW <= 8) v = fadd_no_fma(v, hip_xor2(v));
    if constexpr (RW <= 16) v = fadd_no_fma(v, hip_xor1(v));
#else
    if constexpr (RW <= 1) v += hip_xor16(v);
    if constexpr (RW <= 2) v += hip_xor8(v);
    if constexpr (RW <= 4) v += hip_xor4(v);
    if constexpr (RW <= 8) v += hip_xor2(v);
    if constexpr (RW <= 16) v += hip_xor1(v);
#endif
    return v;
#elif defined(MAYA_USE_SYCL)
    // Intel IGC rewrites clustered permute_group_by_xor butterflies (RW > 1) into a reversed pairwise tree;
    // __shfl_down_sync preserves the exact 16..1 reduction order on lane 0 (matching warp_sum bit for bit).
    if constexpr (RW <= 1) v += __shfl_down_sync(0xffffffffu, v, 16);
    if constexpr (RW <= 2) v += __shfl_down_sync(0xffffffffu, v, 8);
    if constexpr (RW <= 4) v += __shfl_down_sync(0xffffffffu, v, 4);
    if constexpr (RW <= 8) v += __shfl_down_sync(0xffffffffu, v, 2);
    if constexpr (RW <= 16) v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
#else   // (the shuffle's xor order 16 / RW .. 1, in registers on RDNA: maya_lane_xor)
#if DS4_IQ_STRICT_FP
    if constexpr (RW <= 1) v = fadd_no_fma(v, maya_lane_xor<16>(v));
    if constexpr (RW <= 2) v = fadd_no_fma(v, maya_lane_xor<8>(v));
    if constexpr (RW <= 4) v = fadd_no_fma(v, maya_lane_xor<4>(v));
    if constexpr (RW <= 8) v = fadd_no_fma(v, maya_lane_xor<2>(v));
    if constexpr (RW <= 16) v = fadd_no_fma(v, maya_lane_xor<1>(v));
#else
    if constexpr (RW <= 1) v += maya_lane_xor<16>(v);
    if constexpr (RW <= 2) v += maya_lane_xor<8>(v);
    if constexpr (RW <= 4) v += maya_lane_xor<4>(v);
    if constexpr (RW <= 8) v += maya_lane_xor<2>(v);
    if constexpr (RW <= 16) v += maya_lane_xor<1>(v);
#endif
    return v;
#endif
}
constexpr int kGuRW = 1, kDnRW = 2;   // rows a warp: gate / up (n_embd 5120: 10 sub-blocks a lane), down (2304: 9)

// AH: a lane's next sub-block's raw words loaded a step ahead (IQ1 only); else each decoded from the row as before
// (CT: IQ1_M through its code table)
template <int T, bool AH, bool CT = false>
struct Ahead {
    static constexpr bool is1 = AH && (T == kIQ1_S || T == kIQ1_M);
    static constexpr bool is2 = AH && T == kIQ2_XXS;
    static constexpr bool is3 = AH && T == kIQ3_XXS;
    Raw1 r{};
    uint32_t r0 = 0, r1 = 0, r2 = 0;
    uint16_t rd = 0;
    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int kb) {
        if constexpr (is1) iq1_load<T>(row, kb, r);
        else if constexpr (is2) {
            const int ib = kb & 7;
            const uint8_t* b = row + (size_t) (kb >> 3) * Ty<T>::B;
            const uint8_t* q = b + 2 + 8 * ib;
            r0 = ld2(q);
            r1 = ld2(q + 4);
            rd = *(const uint16_t*) b;
        } else if constexpr (is3) {
            const int ib = kb & 7;
            const uint8_t* b = row + (size_t) (kb >> 3) * Ty<T>::B;
            const uint8_t* qs = b + 2;
            r0 = ld2(qs + 8 * ib);
            r1 = ld2(qs + 8 * ib + 4);
            r2 = ld2(qs + 64 + 4 * ib);
            rd = *(const uint16_t*) b;
        }
    }
    __device__ __forceinline__ void get(const uint8_t* __restrict__ row, int kb, const uint32_t* tab, Sub& s) const {
        if constexpr (is1) iq1_decode<T, CT>(r, kb, tab, s);
        else if constexpr (is2) {
            const uint32_t a0 = r0, a1 = r1;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint2 g = ((const uint2*) tab)[(a0 >> (8 * l)) & 255u];
                const uint32_t sg = ksigns8(a1 >> (7 * l));
                s.q[2 * l] = sgn4(g.x, sg);
                s.q[2 * l + 1] = sgn4(g.y, sg >> 4);
            }
            s.s0 = s.s1 = 2 * (int) (a1 >> 28) + 1;
            s.d = __half2float(__ushort_as_half(rd)) * 0.125f;
        } else if constexpr (is3) {
            const uint32_t w0 = r0, w1 = r1, aux = r2;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t w = l < 2 ? w0 : w1, sh = 16 * (l & 1);
                const uint32_t sg = ksigns8(aux >> (7 * l));
                s.q[2 * l] = sgn4(tab[(w >> sh) & 255u], sg);
                s.q[2 * l + 1] = sgn4(tab[(w >> (sh + 8)) & 255u], sg >> 4);
            }
            s.s0 = s.s1 = 2 * (int) (aux >> 28) + 1;
            s.d = __half2float(__ushort_as_half(rd)) * 0.25f;
        } else {
            decode<T, CT>(row, kb, tab, s);
        }
    }
};

// A block's rows in RP passes of kWarps RW rows (RP > 1: IQ1_S / IQ1_M, whose 8 KB grid table a block loads would
// otherwise rival the weights it reads - 50 or 56 bytes a block).  Every row's sums are the same whatever RP and AH (the
// same lanes, the same order), so the window's entries keep the token path's bits.

// ---- persistent grids (PS; ds4_iq.cuh's persist_on, DS4_IQ_PERSIST)
// The kernels below load their type's codebook into shared memory at a block's start; for a large one (8 KiB and more:
// IQ1_S, IQ1_M, IQ2_S) that load rivals the block's weights.  PS: a grid of the blocks the device holds at once, each
// block loading its codebook once (when its first live work item comes) and then taking work items round the grid - an
// item the full grid's block (x, group), group by group.  An item's rows are the same warps' and lanes' as that block's,
// summed in the same order: every output keeps its bits, whatever the grid.  The smaller codebooks keep the full grid (a
// block there loads little, and one of an empty group leaves at once).  CUDA's maya-ds4 only: HIP and maya-mm3's build
// of this file (MAYA_DS4_IQ_ONLY) keep the full grids, and so do MiniMax's epilogues (EPI 1..3).
#if defined(MAYA_DS4_IQ_ONLY)
#define DS4_IQ_PERSIST_BUILD 0
#else
#define DS4_IQ_PERSIST_BUILD 1
#endif
template <int T, int EPI>
constexpr bool kPersist = DS4_IQ_PERSIST_BUILD && Ty<T>::TAB * 4 >= 8192 && EPI == 0;
// IQ1_M in a persistent kernel: its codes from a table of kIq1mCodes entries (ds4_iq1_codes.hpp), built once a block
template <int T, bool PS>
constexpr bool kCodes = PS && T == kIQ1_M;
template <int T, bool CT>   // (the words of shared memory the codebook takes)
constexpr int kTabW = CT ? 2 * kIq1mCodes : Ty<T>::TAB > 0 ? Ty<T>::TAB : 1;
template <int T, bool CT>
__device__ __forceinline__ void load_tab_k(uint32_t* tab) {
    if constexpr (CT) {   // (entry j: grid entry j mod 2048's codes, the delta's sign j >> 11)
        uint2* c = (uint2*) tab;
        for (int j = threadIdx.x; j < kIq1mCodes; j += blockDim.x) {
            uint32_t lo, hi;
            iq1m_codes(iq1s_grid_gpu[j & 2047], (uint32_t) j >> 11, lo, hi);
            c[j] = make_uint2(lo, hi);
        }
    } else {
        load_tab<T>(tab);
    }
}
// the groups a token / window kernel's items cover (a window's: those of its count)
__device__ __forceinline__ int live_groups(const Args& a, int groups) {
    return a.grp_ptr != nullptr ? min(groups, *a.n_groups) : groups;
}

// grid (n_ff / (8 RW RP), groups): RW rows of the gate and of the up a warp a pass, NE of the group's entries a pass
// (each sub-block decoded once for them) -> h = the clamped swiglu (EPI: act_out's).  PS (RP 1): the persistent grid
// above, an item the full grid's block (bx, group)
// PAIR (RW 2): 16 lanes a row, each lane's sub-blocks in two sums - kb = lane, lane + 32, .. and lane + 16, lane + 48, ..,
// the sums RW 1's lanes lane and lane + 16 make - added, then lanes_sum<2>: RW 1's tree (its xor-16 step that add), the
// same bits as RW 1 with half the lanes a row (a V100, Hy4's 1536-wide experts: 48 sub-blocks were 2 for lanes 0-15
// and 1 for 16-31)
template <int T, int NE, int RP = 1, bool AH = false, int RW = kGuRW, int EPI = 0, bool PS = false, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) gate_up_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool TWO = kBoth<EPI>;
    constexpr bool CT = kCodes<T, PS>;
    static_assert(!PS || RP == 1, "a persistent item: one pass of rows");
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE], xr[NE];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32;
    const int nbx = PS ? a.n_ff / (kWarps * RW) : 1;   // (the full grid's blocks a group)
    const int items = PS ? live_groups(a, groups) * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int grp = PS ? it / nbx : (int) blockIdx.y, bx = PS ? it % nbx : (int) blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;   // (uniform; the full grid's block: its one item)
        if (!loaded) {   // (the codebook once a block; the barrier before the first use is the loop's below)
            load_tab_k<T, CT>(tab);
            loaded = true;
        }
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            __syncthreads();
            if ((int) threadIdx.x < ne) {
                const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
                es[threadIdx.x] = e;
                xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
            }
            __syncthreads();
            for (int p = 0; p < RP; ++p) {
                const int row = ((bx * RP + p) * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
                if (row >= a.n_ff) continue;   // (a whole warp: n_ff % (8 RW) == 0)
                const uint8_t* g = blob + a.tr[kRole0<EPI>] + (size_t) row * rb;
                const uint8_t* u = blob + a.tr[1] + (size_t) row * rb;
                float ag[NE], au[NE], bg[NE], bu[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) ag[i] = au[i] = bg[i] = bu[i] = 0.0f;
                bool odd = false;   // (PAIR: this step's sum - kb's (kb - lane) / 16 odd: the second)
                Ahead<T, AH, CT> pg, pu;
                if (lane < nsb) {
                    pg.load(g, lane);
                    if constexpr (TWO) pu.load(u, lane);
                }
                for (int kb = lane; kb < nsb; kb += LPR) {
                    Ahead<T, AH, CT> ng = pg, nu = pu;
                    if (kb + LPR < nsb) {
                        ng.load(g, kb + LPR);
                        if constexpr (TWO) nu.load(u, kb + LPR);
                    }
                    Sub sg, su;
                    pg.get(g, kb, tab, sg);
                    if constexpr (TWO) pu.get(u, kb, tab, su);
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* xp = (const int4*) (a.xq + (size_t) xr[i] * a.n_embd + (size_t) kb * 32);
                            const int4 xa = xp[0], xb = xp[1];
                            const float dx = a.xd[(size_t) xr[i] * nsb + kb];
                            if (PAIR && odd) {
                                bg[i] = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), bg[i]);
                                if constexpr (TWO) bu[i] = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), bu[i]);
                            } else {
                                ag[i] = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), ag[i]);
                                if constexpr (TWO) au[i] = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), au[i]);
                            }
                        }
                    pg = ng;
                    if constexpr (TWO) pu = nu;
                    if constexpr (PAIR) odd = !odd;
                }
                if constexpr (PAIR) {
#pragma unroll
                    for (int i = 0; i < NE; ++i) {
                        ag[i] = fadd_no_fma(ag[i], bg[i]);
                        if constexpr (TWO) au[i] = fadd_no_fma(au[i], bu[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        float* hp = &a.h[(size_t) es[i] * a.n_ff + row];
                        if constexpr (TWO) {
                            const float gv = lanes_sum<RW>(ag[i]), uv = lanes_sum<RW>(au[i]);
                            if (lane == 0) *hp = act_out<EPI>(gv, uv, a.limit, a.pexp);
                        } else {
                            const float v = lanes_sum<RW>(ag[i]);   // (EPI 2: the gate's sums; 3: the up's)
                            if (lane == 0) *hp = EPI == 2 ? v : act_split(*hp, v, a.limit, a.act, a.pexp);
                        }
                    }
            }
        }
    }
}

// grid (n_embd / (8 RW RP), groups): RW rows of the down a warp a pass for NE entries a pass, against their int8 h ->
// part.  PS (RP 1): as gate_up_kernel's
// PAIR (RW 4): 8 lanes a row, each lane's sub-blocks in two sums - kb = lane, lane + 16, .. and lane + 8, lane + 24, ..,
// the sums RW 2's lanes lane and lane + 8 make - added, then lanes_sum<4>: RW 2's tree (its xor-8 step that add), the
// same bits as RW 2 with half the lanes a row (DS4 2304-wide down: 72 sub-blocks were 5 for lanes 0-7 and 4 for 8-15)
template <int T, int NE, int RP = 1, bool AH = false, int RW = kDnRW, bool PS = false, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) down_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool CT = kCodes<T, PS>;
    static_assert(!PS || RP == 1, "a persistent item: one pass of rows");
    static_assert(!PAIR || (RP == 1 && RW == 4), "PAIR runs RW=4 without RP");
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32;
    const int nbx = PS ? a.n_embd / (kWarps * RW) : 1;
    const int items = PS ? live_groups(a, groups) * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int grp = PS ? it / nbx : (int) blockIdx.y, bx = PS ? it % nbx : (int) blockIdx.x;
        const uint8_t* blob;
        int m0, m1;
        if (!group(a, grp, blob, m0, m1)) continue;
        if (!loaded) {
            load_tab_k<T, CT>(tab);
            loaded = true;
        }
        for (int mm = m0; mm < m1; mm += NE) {
            const int ne = min(NE, m1 - mm);
            __syncthreads();
            if ((int) threadIdx.x < ne) es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            __syncthreads();
            for (int p = 0; p < RP; ++p) {
                const int row = ((bx * RP + p) * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
                if (row >= a.n_embd) continue;
                const uint8_t* d = blob + a.tr[2] + (size_t) row * rb;
                float ad[NE], bd[NE];
#pragma unroll
                for (int i = 0; i < NE; ++i) ad[i] = bd[i] = 0.0f;
                bool odd = false;
                Ahead<T, AH, CT> pd;
                if (lane < nsb) pd.load(d, lane);
                for (int kb = lane; kb < nsb; kb += LPR) {
                    Ahead<T, AH, CT> nd = pd;
                    if (kb + LPR < nsb) nd.load(d, kb + LPR);
                    Sub sd;
                    pd.get(d, kb, tab, sd);
                    pd = nd;
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4* hp = (const int4*) (a.hq + (size_t) es[i] * a.n_ff + (size_t) kb * 32);
                            const int4 ha = hp[0], hb = hp[1];
                            if (PAIR && odd)
                                bd[i] = fma_no_contract(a.hd[(size_t) es[i] * nsb + kb], sub_dot<T, kMinDN>(sd, ha, hb),
                                                        bd[i]);
                            else
                                ad[i] = fma_no_contract(a.hd[(size_t) es[i] * nsb + kb], sub_dot<T, kMinDN>(sd, ha, hb),
                                                        ad[i]);
                        }
                    if constexpr (PAIR) odd = !odd;
                }
                if constexpr (PAIR) {
#pragma unroll
                    for (int i = 0; i < NE; ++i) ad[i] = fadd_no_fma(ad[i], bd[i]);
                }
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const float v = lanes_sum<RW>(ad[i]);
                        if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
                    }
            }
        }
    }
}

// Token experts (IQ2_XXS / IQ3_XXS): the block's activations for each of its ne entries staged once in shared memory
// per LPR sub-blocks (double-buffered when RW == 2 fits the occupancy), shared by the block's rows.  Every lane keeps
// its kb order, Sub decode, dots and sums - the same bits as gate_up_kernel / down_kernel.
template <int T, int NE, bool AH, int RW, int EPI = 0, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) gate_up_shx_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool TWO = kBoth<EPI>;
    constexpr bool CT = false;
    constexpr int DB = RW == 2 ? 2 : 1;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE], xr[NE];
    __shared__ int4 sx_a[NE][DB][LPR], sx_b[NE][DB][LPR];
    __shared__ float sx_d[NE][DB][LPR];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32;
    const int grp = (int) blockIdx.y, bx = (int) blockIdx.x;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    load_tab_k<T, CT>(tab);
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne) {
            const int e = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
            es[threadIdx.x] = e;
            xr[threadIdx.x] = a.grp_ptr != nullptr ? e >> 3 : 0;
        }
        __syncthreads();
        const int row = (bx * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
        const bool live = row < a.n_ff;
        const uint8_t* g = blob + a.tr[kRole0<EPI>] + (size_t) (live ? row : 0) * rb;
        const uint8_t* u = blob + a.tr[1] + (size_t) (live ? row : 0) * rb;
        float ag[NE], au[NE], bg[NE], bu[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ag[i] = au[i] = bg[i] = bu[i] = 0.0f;
        bool odd = false;
        Ahead<T, AH, CT> pg, pu;
        if (live && lane < nsb) {
            pg.load(g, lane);
            if constexpr (TWO) pu.load(u, lane);
        }
        for (int kb0 = 0; kb0 < nsb; kb0 += LPR) {
            const int buf = DB == 2 ? ((kb0 / LPR) & 1) : 0;
            if constexpr (DB == 1)
                if (kb0 > 0) __syncthreads();
            const int nent = ne * LPR;
            for (int idx = (int) threadIdx.x; idx < nent; idx += (int) blockDim.x) {
                const int i = idx / LPR, l = idx % LPR, kx = kb0 + l;
                if (kx < nsb) {
                    const int xr_i = xr[i];
                    const int4* xp = (const int4*) (a.xq + (size_t) xr_i * a.n_embd + (size_t) kx * 32);
                    sx_a[i][buf][l] = xp[0];
                    sx_b[i][buf][l] = xp[1];
                    sx_d[i][buf][l] = a.xd[(size_t) xr_i * nsb + kx];
                }
            }
            const int kb = kb0 + lane;
            Ahead<T, AH, CT> ng = pg, nu = pu;
            Sub sg, su;
            if (live && kb < nsb) {
                if (kb + LPR < nsb) {
                    ng.load(g, kb + LPR);
                    if constexpr (TWO) nu.load(u, kb + LPR);
                }
                pg.get(g, kb, tab, sg);
                if constexpr (TWO) pu.get(u, kb, tab, su);
            }
            __syncthreads();
            if (live && kb < nsb) {
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4 xa = sx_a[i][buf][lane], xb = sx_b[i][buf][lane];
                        const float dx = sx_d[i][buf][lane];
                        if (PAIR && odd) {
                            bg[i] = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), bg[i]);
                            if constexpr (TWO) bu[i] = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), bu[i]);
                        } else {
                            ag[i] = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), ag[i]);
                            if constexpr (TWO) au[i] = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), au[i]);
                        }
                    }
                pg = ng;
                if constexpr (TWO) pu = nu;
                if constexpr (PAIR) odd = !odd;
            }
        }
        if (!live) continue;
        if constexpr (PAIR) {
#pragma unroll
            for (int i = 0; i < NE; ++i) {
                ag[i] = fadd_no_fma(ag[i], bg[i]);
                if constexpr (TWO) au[i] = fadd_no_fma(au[i], bu[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                float* hp = &a.h[(size_t) es[i] * a.n_ff + row];
                if constexpr (TWO) {
                    const float gv = lanes_sum<RW>(ag[i]), uv = lanes_sum<RW>(au[i]);
                    if (lane == 0) *hp = act_out<EPI>(gv, uv, a.limit, a.pexp);
                } else {
                    const float v = lanes_sum<RW>(ag[i]);
                    if (lane == 0) *hp = EPI == 2 ? v : act_split(*hp, v, a.limit, a.act, a.pexp);
                }
            }
    }
}
template <int T, int NE, bool AH, int RW, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) down_shx_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool CT = false;
    constexpr int DB = RW == 2 ? 2 : 1;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int es[NE];
    __shared__ int4 sx_a[NE][DB][LPR], sx_b[NE][DB][LPR];
    __shared__ float sx_d[NE][DB][LPR];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32;
    const int grp = (int) blockIdx.y, bx = (int) blockIdx.x;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    load_tab_k<T, CT>(tab);
    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        __syncthreads();
        if ((int) threadIdx.x < ne)
            es[threadIdx.x] = a.grp_ptr != nullptr ? a.grp_ent[mm + threadIdx.x] : mm + threadIdx.x;
        __syncthreads();
        const int row = (bx * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
        const bool live = row < a.n_embd;
        const uint8_t* d = blob + a.tr[2] + (size_t) (live ? row : 0) * rb;
        float ad[NE], bd[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) ad[i] = bd[i] = 0.0f;
        bool odd = false;
        Ahead<T, AH, CT> pd;
        if (live && lane < nsb) pd.load(d, lane);
        for (int kb0 = 0; kb0 < nsb; kb0 += LPR) {
            const int buf = DB == 2 ? ((kb0 / LPR) & 1) : 0;
            if constexpr (DB == 1)
                if (kb0 > 0) __syncthreads();
            const int nent = ne * LPR;
            for (int idx = (int) threadIdx.x; idx < nent; idx += (int) blockDim.x) {
                const int i = idx / LPR, l = idx % LPR, kx = kb0 + l;
                if (kx < nsb) {
                    const int e = es[i];
                    const int4* hp = (const int4*) (a.hq + (size_t) e * a.n_ff + (size_t) kx * 32);
                    sx_a[i][buf][l] = hp[0];
                    sx_b[i][buf][l] = hp[1];
                    sx_d[i][buf][l] = a.hd[(size_t) e * nsb + kx];
                }
            }
            const int kb = kb0 + lane;
            Ahead<T, AH, CT> nd = pd;
            Sub sd;
            if (live && kb < nsb) {
                if (kb + LPR < nsb) nd.load(d, kb + LPR);
                pd.get(d, kb, tab, sd);
            }
            __syncthreads();
            if (live && kb < nsb) {
                pd = nd;
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4 xa = sx_a[i][buf][lane], xb = sx_b[i][buf][lane];
                        if (PAIR && odd)
                            bd[i] = fma_no_contract(sx_d[i][buf][lane], sub_dot<T, kMinDN>(sd, xa, xb), bd[i]);
                        else
                            ad[i] = fma_no_contract(sx_d[i][buf][lane], sub_dot<T, kMinDN>(sd, xa, xb), ad[i]);
                    }
                if constexpr (PAIR) odd = !odd;
            }
        }
        if (!live) continue;
        if constexpr (PAIR) {
#pragma unroll
            for (int i = 0; i < NE; ++i) ad[i] = fadd_no_fma(ad[i], bd[i]);
        }
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v = lanes_sum<RW>(ad[i]);
                if (lane == 0) a.part[(size_t) es[i] * a.n_embd + row] = v;
            }
    }
}

// Barrier-free NE=1 plan-mode token experts (grp_ptr == nullptr -> m0 = grp, one item): no sx LDS staging,
// only the codebook load barrier; every lane reads its own kb activation from L1 (broadcast across warps)
// and keeps the exact sub_dot / PAIR odd-even accumulators and lanes_sum<RW> order of shx.  Bit-exact.
template <int T, bool AH, int RW, int EPI = 0, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) gate_up_nlds_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool TWO = kBoth<EPI>;
    constexpr bool CT = false;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const int grp = (int) blockIdx.y, bx = (int) blockIdx.x;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    load_tab_k<T, CT>(tab);
    __syncthreads();   // sole barrier (makes tab visible); nothing else uses shared memory
    const size_t rb = row_bytes_t<T>(a.n_embd);
    const int nsb = a.n_embd / 32;
    const int row = (bx * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
    const bool live = row < a.n_ff;
    const uint8_t* g = blob + a.tr[kRole0<EPI>] + (size_t) (live ? row : 0) * rb;
    const uint8_t* u = blob + a.tr[1] + (size_t) (live ? row : 0) * rb;
    float ag = 0.0f, au = 0.0f, bg = 0.0f, bu = 0.0f;
    bool odd = false;
    Ahead<T, AH, CT> pg, pu;
    if (live && lane < nsb) {
        pg.load(g, lane);
        if constexpr (TWO) pu.load(u, lane);
    }
    int4 xa = make_int4(0, 0, 0, 0), xb = make_int4(0, 0, 0, 0);
    float dx = 0.0f;
    if (lane < nsb) {
        const int4* xp = (const int4*) (a.xq + (size_t) lane * 32);
        xa = xp[0]; xb = xp[1];
        dx = a.xd[lane];
    }
    for (int kb0 = 0; kb0 < nsb; kb0 += LPR) {
        const int kb = kb0 + lane, kbn = kb + LPR;
        int4 nxa = make_int4(0, 0, 0, 0), nxb = make_int4(0, 0, 0, 0);
        float ndx = 0.0f;
        if (kbn < nsb) {
            const int4* xp = (const int4*) (a.xq + (size_t) kbn * 32);
            nxa = xp[0]; nxb = xp[1];
            ndx = a.xd[kbn];
        }
        Ahead<T, AH, CT> ng = pg, nu = pu;
        Sub sg, su;
        if (live && kb < nsb) {
            if (kbn < nsb) {
                ng.load(g, kbn);
                if constexpr (TWO) nu.load(u, kbn);
            }
            pg.get(g, kb, tab, sg);
            if constexpr (TWO) pu.get(u, kb, tab, su);
        }
        if (live && kb < nsb) {
            if (PAIR && odd) {
                bg = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), bg);
                if constexpr (TWO) bu = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), bu);
            } else {
                ag = fma_no_contract(dx, sub_dot<T, EPI == 3 ? kMinU : kMinG>(sg, xa, xb), ag);
                if constexpr (TWO) au = fma_no_contract(dx, sub_dot<T, kMinU>(su, xa, xb), au);
            }
            pg = ng;
            if constexpr (TWO) pu = nu;
            if constexpr (PAIR) odd = !odd;
        }
        xa = nxa; xb = nxb; dx = ndx;
    }
    if (!live) return;
    if constexpr (PAIR) { ag = fadd_no_fma(ag, bg); if constexpr (TWO) au = fadd_no_fma(au, bu); }
    float* hp = &a.h[(size_t) m0 * a.n_ff + row];
    if constexpr (TWO) {
        const float gv = lanes_sum<RW>(ag), uv = lanes_sum<RW>(au);
        if (lane == 0) *hp = act_out<EPI>(gv, uv, a.limit, a.pexp);
    } else {
        const float v = lanes_sum<RW>(ag);
        if (lane == 0) *hp = EPI == 2 ? v : act_split(*hp, v, a.limit, a.act, a.pexp);
    }
}

template <int T, bool AH, int RW, bool PAIR = false>
__global__ void __launch_bounds__(kThreads) down_nlds_kernel(const Args a, int groups) {
#if DS4_IQ_STRICT_FP
#pragma clang fp contract(off)
#endif
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / RW;
    constexpr bool CT = false;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    const int lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const int grp = (int) blockIdx.y, bx = (int) blockIdx.x;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    load_tab_k<T, CT>(tab);
    __syncthreads();
    const size_t rb = row_bytes_t<T>(a.n_ff);
    const int nsb = a.n_ff / 32;
    const int row = (bx * kWarps + (threadIdx.x >> 5)) * RW + lane32 / LPR;
    const bool live = row < a.n_embd;
    const uint8_t* d = blob + a.tr[2] + (size_t) (live ? row : 0) * rb;
    float ad = 0.0f, bd = 0.0f;
    bool odd = false;
    Ahead<T, AH, CT> pd;
    if (live && lane < nsb) pd.load(d, lane);
    const int4* xbase = (const int4*) (a.hq + (size_t) m0 * a.n_ff);
    const float* dbase = a.hd + (size_t) m0 * nsb;
    int4 xa = make_int4(0, 0, 0, 0), xb = make_int4(0, 0, 0, 0);
    float dx = 0.0f;
    if (lane < nsb) {
        xa = xbase[lane * 2]; xb = xbase[lane * 2 + 1];
        dx = dbase[lane];
    }
    for (int kb0 = 0; kb0 < nsb; kb0 += LPR) {
        const int kb = kb0 + lane, kbn = kb + LPR;
        int4 nxa = make_int4(0, 0, 0, 0), nxb = make_int4(0, 0, 0, 0);
        float ndx = 0.0f;
        if (kbn < nsb) {
            nxa = xbase[kbn * 2]; nxb = xbase[kbn * 2 + 1];
            ndx = dbase[kbn];
        }
        Ahead<T, AH, CT> nd = pd;
        Sub sd;
        if (live && kb < nsb) {
            if (kbn < nsb) nd.load(d, kbn);
            pd.get(d, kb, tab, sd);
        }
        if (live && kb < nsb) {
            if (PAIR && odd) bd = fma_no_contract(dx, sub_dot<T, kMinDN>(sd, xa, xb), bd);
            else ad = fma_no_contract(dx, sub_dot<T, kMinDN>(sd, xa, xb), ad);
            pd = nd;
            if constexpr (PAIR) odd = !odd;
        }
        xa = nxa; xb = nxb; dx = ndx;
    }
    if (!live) return;
    if constexpr (PAIR) ad = fadd_no_fma(ad, bd);
    const float v = lanes_sum<RW>(ad);
    if (lane == 0) a.part[(size_t) m0 * a.n_embd + row] = v;
}
// Eliminates idle lanes, uncoalesced 18-byte strided reads, and warp shuffles for short K (5 <= nsb <= 12):
// hits 99% DRAM bandwidth on RTX 5060 Ti (nsb=5) and 1.62x speedup on RTX 3090 (nsb=9).
template <int NE, int R, int MAX_NSB>
__global__ void __launch_bounds__(R) down_q40_shortk_kernel(const Args a, int groups) {
    pdl_wait();
    pdl_trigger();
    const int grp = (int) blockIdx.y;
    const uint8_t* blob;
    int m0, m1;
    if (!group(a, grp, blob, m0, m1)) return;
    const int row0 = (int) blockIdx.x * R;
    const int tid = (int) threadIdx.x;
    const int nsb = a.n_ff / 32;
    const size_t rb = (size_t) nsb * 18;
    const size_t nbytes = (size_t) R * rb;
    const uint8_t* src = blob + a.tr[2] + (size_t) row0 * rb;

    extern __shared__ __align__(16) uint8_t sw[];
    __shared__ int es[NE];
    __shared__ int4 sh_q[NE][MAX_NSB * 2];
    __shared__ float sh_d[NE][MAX_NSB];
    __shared__ int sh_xsum[NE][MAX_NSB];

    if ((((uintptr_t) src & 15u) == 0u) && ((nbytes & 15u) == 0u)) {
        const uint4* s4 = (const uint4*) src;
        uint4* d4 = (uint4*) sw;
        const size_t n16 = nbytes >> 4;
        for (size_t i = (size_t) tid; i < n16; i += R) d4[i] = s4[i];
    } else if ((((uintptr_t) src & 3u) == 0u) && ((nbytes & 3u) == 0u)) {
        const uint32_t* s1 = (const uint32_t*) src;
        uint32_t* d1 = (uint32_t*) sw;
        const size_t n4 = nbytes >> 2;
        for (size_t i = (size_t) tid; i < n4; i += R) d1[i] = s1[i];
    } else {
        const uint16_t* s2 = (const uint16_t*) src;
        uint16_t* d2 = (uint16_t*) sw;
        const size_t n2 = nbytes >> 1;
        for (size_t i = (size_t) tid; i < n2; i += R) d2[i] = s2[i];
    }

    const int row = row0 + tid;
    const uint8_t* my_row = sw + (size_t) tid * rb;

    for (int mm = m0; mm < m1; mm += NE) {
        const int ne = min(NE, m1 - mm);
        if (tid < ne) es[tid] = a.grp_ptr != nullptr ? a.grp_ent[mm + tid] : mm + tid;
        __syncthreads();
        const int tot_ab = ne * nsb;
        for (int idx = tid; idx < tot_ab; idx += R) {
            const int i = idx / nsb, kb = idx % nsb;
            const int ent = es[i];
            const int4* hp = (const int4*) (a.hq + (size_t) ent * a.n_ff + (size_t) kb * 32);
            const int4 xa = hp[0], xb = hp[1];
            sh_q[i][2 * kb] = xa;
            sh_q[i][2 * kb + 1] = xb;
            sh_d[i][kb] = a.hd[(size_t) ent * nsb + kb];
            int xs = 0;
            xs = __dp4a(0x01010101, xa.x, xs);
            xs = __dp4a(0x01010101, xa.y, xs);
            xs = __dp4a(0x01010101, xa.z, xs);
            xs = __dp4a(0x01010101, xa.w, xs);
            xs = __dp4a(0x01010101, xb.x, xs);
            xs = __dp4a(0x01010101, xb.y, xs);
            xs = __dp4a(0x01010101, xb.z, xs);
            xs = __dp4a(0x01010101, xb.w, xs);
            sh_xsum[i][kb] = 8 * xs;
        }
        __syncthreads();
        if (row < a.n_embd) {
            float acc[NE];
#pragma unroll
            for (int i = 0; i < NE; ++i) acc[i] = 0.0f;
            for (int kb = 0; kb < nsb; ++kb) {
                const uint16_t* q16 = (const uint16_t*) (my_row + (size_t) kb * 18);
                const float dw = __half2float(__ushort_as_half(q16[0]));
                const uint32_t q0 = (uint32_t) q16[1] | ((uint32_t) q16[2] << 16);
                const uint32_t q1 = (uint32_t) q16[3] | ((uint32_t) q16[4] << 16);
                const uint32_t q2 = (uint32_t) q16[5] | ((uint32_t) q16[6] << 16);
                const uint32_t q3 = (uint32_t) q16[7] | ((uint32_t) q16[8] << 16);
                const int l0 = (int) (q0 & 0x0f0f0f0fu), l1 = (int) (q1 & 0x0f0f0f0fu);
                const int l2 = (int) (q2 & 0x0f0f0f0fu), l3 = (int) (q3 & 0x0f0f0f0fu);
                const int h0 = (int) ((q0 >> 4) & 0x0f0f0f0fu), h1 = (int) ((q1 >> 4) & 0x0f0f0f0fu);
                const int h2 = (int) ((q2 >> 4) & 0x0f0f0f0fu), h3 = (int) ((q3 >> 4) & 0x0f0f0f0fu);
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4 xa = sh_q[i][2 * kb], xb = sh_q[i][2 * kb + 1];
                        int s = 0;
                        s = __dp4a(l0, xa.x, s); s = __dp4a(l1, xa.y, s);
                        s = __dp4a(l2, xa.z, s); s = __dp4a(l3, xa.w, s);
                        s = __dp4a(h0, xb.x, s); s = __dp4a(h1, xb.y, s);
                        s = __dp4a(h2, xb.z, s); s = __dp4a(h3, xb.w, s);
                        acc[i] = fmaf(sh_d[i][kb] * dw, (float) (s - sh_xsum[i][kb]), acc[i]);
                    }
            }
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) a.part[(size_t) es[i] * a.n_embd + row] = acc[i];
        }
        if (mm + NE < m1) __syncthreads();
    }
}

// ---------------------------------------------------------------- the prompt path's sets
constexpr int BM = 64, BN = 64, TM = 4, TN = 4;
static_assert((BM / TM) * (BN / TN) == kThreads, "one output tile a thread");

// F32 FMAs (any device): a block RM rows (64, or 16 for experts of a few rows: a short prompt's) x BN outputs, a 32-value
// sub-block of K a step, the weights dequantised into shared memory (each thread 8 values of a row), each thread RT x TN
// outputs.  (deq8 is the tile loader a tensor-core form takes too.)
template <int T, bool GATE_UP, int RM = BM, int EPI = 0>
__global__ void __launch_bounds__(kThreads) set_kernel(const SetArgs a) {
    pdl_wait();
    pdl_trigger();
    constexpr int RT = RM / (kThreads / (BN / TN));
    static_assert(RT >= 1 && RT * (kThreads / (BN / TN)) == RM, "the block's rows");
    constexpr bool TWO = GATE_UP && kBoth<EPI>;   // (gate and up in this pass; EPI 2 / 3: one of them, as wg)
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    __shared__ float wg[32][BN + 1];
    __shared__ float wu[TWO ? 32 : 1][BN + 1];
    __shared__ float xs[RM][33];
    __shared__ int src[RM];
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * RM;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;   // (the caller's FP16 GEMMs')
    load_tab<T>(tab);
    const int nr = min(RM, hi - r0);
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    const int tid = (int) threadIdx.x;
    const int Nout = GATE_UP ? a.n_ff : a.n_embd;
    if (tid < RM) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
    __syncthreads();
    const int ty = tid / (BN / TN), tx = tid % (BN / TN);
    const int tr = tid >> 2, tq = tid & 3;
    float ag[RT][TN], au[RT][TN];
#pragma unroll
    for (int i = 0; i < RT; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) ag[i][j] = au[i][j] = 0.0f;
    for (int kb = 0; kb < K / 32; ++kb) {
        float w8[8];
        if (c0 + tr < Nout) {
            deq8<T>(blob + a.tr[GATE_UP ? kRole0<EPI> : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) w8[j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) wg[tq * 8 + j][tr] = w8[j];
        if (TWO) {
            if (c0 + tr < Nout) {
                deq8<T>(blob + a.tr[1] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) w8[j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) wu[tq * 8 + j][tr] = w8[j];
        }
        for (int i = tid; i < RM * 32; i += kThreads) {
            const int r = i / 32, c = i % 32, sr = src[r];
            float v = 0.0f;
            if (sr >= 0) {
                const size_t at = (size_t) sr * a.ldx + (size_t) kb * 32 + c;
                v = GATE_UP ? a.xf[at] : __half2float(__ushort_as_half(a.xh[at]));
            }
            xs[r][c] = v;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            float xv[RT], gw[TN], uw[TN];
#pragma unroll
            for (int i = 0; i < RT; ++i) xv[i] = xs[ty * RT + i][kk];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                gw[j] = wg[kk][tx * TN + j];
                if (TWO) uw[j] = wu[kk][tx * TN + j];
            }
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    ag[i][j] = fmaf(xv[i], gw[j], ag[i][j]);
                    if (TWO) au[i][j] = fmaf(xv[i], uw[j], au[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
        const int r = ty * RT + i;
        if (r >= nr) continue;
        const size_t lr = (size_t) (r0 + r);
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + tx * TN + j;
            if (c >= Nout) continue;
            if constexpr (!GATE_UP) a.y[lr * a.ldo + c] = ag[i][j];
            else if constexpr (TWO)
                a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(act_out<EPI>(ag[i][j], au[i][j], a.limit)));
            else if constexpr (EPI == 2) a.graw[lr * a.n_ff + c] = ag[i][j];
            else a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(act_split(a.graw[lr * a.n_ff + c], ag[i][j], a.limit, a.act)));
        }
    }
}

#if !defined(MAYA_USE_HIP) || MAYA_HAS_WMMA
// the same on the tensor cores (sm_70+; AMD: RDNA 3 / 4's, rocWMMA): 8 warps each 16 rows x 32 outputs, the tiles
// F16 in shared memory.  RM > 1: a block takes RM x 64 rows (each warp RM x 16), every weight tile decoded once for
// all of them - an expert's weights decoded once per 64 * RM of its rows, not once per 64 (the decode is most of the
// tile's work); each output's sums in the same order (the same MMAs over the same K steps): the same bits
constexpr int kLdT = 40;
template <int T, bool GATE_UP, int EPI = 0, int RM = 1>
__global__ void __launch_bounds__(kThreads) set_tc_kernel(const SetArgs a) {
    pdl_wait();
    pdl_trigger();
#if defined(MAYA_USE_HIP) && !DS4_ROCWMMA
    __builtin_trap();   // (a device pass for a card without WMMA: never launched there - tc_ok)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __trap();   // (Pascal: no WMMA, never launched there either - tc_ok)
#else
#if defined(MAYA_USE_HIP)
    namespace wm = rocwmma;
    using wh = _Float16;
#else
    namespace wm = nvcuda::wmma;
    using wh = __half;
#endif
    constexpr bool TWO = GATE_UP && kBoth<EPI>;   // (gate and up in this pass; EPI 2 / 3: one of them, as wg)
    constexpr int BR = BM * RM;   // (the block's rows)
    struct Tiles {
        __half x[BR][kLdT], wg[BN][kLdT], wu[TWO ? BN : 1][kLdT];
    };
    // the results leave through a 16 x 16 tile a warp in the tiles' room (the gate's and the up's accumulators hold the
    // same elements, so the SwiGLU runs on them in registers): a block's shared memory is its tiles' alone - 15 KB, not
    // a 64 x 64 staging of both (35 KB), so more blocks fit a CU to hide the loads (a Radeon 8065S, 32 experts x 128
    // rows: 7.7-11.4 -> 13.6-14.6 TFLOP/s; a 4K prompt +8%)
    static_assert(sizeof(Tiles) >= (size_t) (kThreads / 32) * 16 * 16 * sizeof(float), "the warps' output tiles");
#if defined(MAYA_USE_HIP)
    constexpr int NB = 1;
    constexpr bool kFastIq2 = false;
#else
    // (NVIDIA: two tiles - k-step kb + 1 decoded and staged into one while the warps' MMAs read kb's from the other, a
    //  barrier a step; a V100's tiles waited on each step's loads between its two barriers.  The same values into the
    //  same MMAs in the same order: the same bits.  DS4_IQ_TC_DB=0 builds one tile, as before)
    constexpr bool kFastIq2 = (T == kIQ2_XXS);
#if defined(DS4_IQ_TC_DB) && DS4_IQ_TC_DB == 0
    constexpr int NB = 1;
#else
    // (a static block's shared memory, the code table and the rows' sources with the tiles: RM 4's, and the big
    //  tables' types, one tile)
    constexpr int kTabWords = kFastIq2 ? 1024 : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1);
    constexpr int NB = 2 * sizeof(Tiles) + 4 * kTabWords + 4 * BR <= 48 * 1024 ? 2 : 1;
#endif
#endif
    __shared__ __align__(32) unsigned char smem[NB * sizeof(Tiles)];
    __shared__ __align__(16) uint32_t tab[kFastIq2 ? 1024 : (Ty<T>::TAB > 0 ? Ty<T>::TAB : 1)];
    __shared__ int src[BR];
    Tiles* TB = reinterpret_cast<Tiles*>(smem);
    const int e = blockIdx.z;
    const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
    const int r0 = lo + blockIdx.x * BR;
    if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform; skip_le: the light kernels' experts)
    if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;   // (the caller's FP16 GEMMs')
    const int tid = (int) threadIdx.x, warp = tid >> 5;
#if !defined(MAYA_USE_HIP)
    if constexpr (kFastIq2) {
        if (tid < 256) {
            const uint2 g = ((const uint2*) iq2xxs_grid)[tid];
            const __half2 h0 = __floats2half2_rn((float) (g.x & 255u), (float) ((g.x >> 8) & 255u));
            const __half2 h1 = __floats2half2_rn((float) ((g.x >> 16) & 255u), (float) ((g.x >> 24) & 255u));
            const __half2 h2 = __floats2half2_rn((float) (g.y & 255u), (float) ((g.y >> 8) & 255u));
            const __half2 h3 = __floats2half2_rn((float) ((g.y >> 16) & 255u), (float) ((g.y >> 24) & 255u));
            uint4 gv;
            gv.x = *reinterpret_cast<const uint32_t*>(&h0);
            gv.y = *reinterpret_cast<const uint32_t*>(&h1);
            gv.z = *reinterpret_cast<const uint32_t*>(&h2);
            gv.w = *reinterpret_cast<const uint32_t*>(&h3);
            reinterpret_cast<uint4*>(tab)[tid] = gv;
        }
    } else
#endif
    {
        load_tab<T>(tab);
    }
    const int nr = min(BR, hi - r0);
    const int nrm = (nr + BM - 1) / BM;   // (the row groups that hold rows: uniform, the others skipped)
    const int c0 = blockIdx.y * BN;
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const int K = GATE_UP ? a.n_embd : a.n_ff;
    const size_t rb = row_bytes_t<T>(K);
    for (int t = tid; t < BR; t += kThreads) src[t] = t < nr ? (GATE_UP ? a.idx[r0 + t] : r0 + t) : -1;
    __syncthreads();
    const int wm_ = warp >> 1, wn = (warp & 1) * 2;
    wm::fragment<wm::accumulator, 16, 16, 16, float> fg[RM][2], fu[RM][2];
#pragma unroll
    for (int q = 0; q < RM; ++q)
        for (int j = 0; j < 2; ++j) {
            wm::fill_fragment(fg[q][j], 0.0f);
            wm::fill_fragment(fu[q][j], 0.0f);
        }
    const int tr = tid >> 2, tq = tid & 3;
    const int Nout = GATE_UP ? a.n_ff : a.n_embd;
    auto stage = [&](int kb, Tiles& Tl) {
        for (int m = 0; m < (TWO ? 2 : 1); ++m) {
            __half* dst = m == 0 ? &Tl.wg[tr][tq * 8] : &Tl.wu[tr][tq * 8];
            union {
                uint4 v;
                __half h[8];
            } u;
            if (c0 + tr < Nout) {
#if !defined(MAYA_USE_HIP)
                if constexpr (kFastIq2) {
                    const uint8_t* blk = blob + a.tr[GATE_UP ? (TWO ? m : kRole0<EPI>) : 2] +
                                         (size_t) (c0 + tr) * rb + (size_t) (kb >> 3) * 66;
                    const uint8_t* q = blk + 2 + 8 * (kb & 7);
                    const uint32_t a1 = ld2(q + 4);
                    const uint4 g = reinterpret_cast<const uint4*>(tab)[q[tq]];
                    const uint32_t v = (a1 >> (7 * tq)) & 127u, sg = v | ((__popc(v) & 1u) << 7);
                    const __half2 dl2 = __float2half2_rn(h2f(blk) * (float) (2 * (int) (a1 >> 28) + 1) * 0.125f);
                    const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&g.x), dl2);
                    const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&g.y), dl2);
                    const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&g.z), dl2);
                    const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&g.w), dl2);
                    u.v = make_uint4(
                        (*reinterpret_cast<const uint32_t*>(&h0)) ^ (((sg & 0x01u) << 15) | ((sg & 0x02u) << 30)),
                        (*reinterpret_cast<const uint32_t*>(&h1)) ^ (((sg & 0x04u) << 13) | ((sg & 0x08u) << 28)),
                        (*reinterpret_cast<const uint32_t*>(&h2)) ^ (((sg & 0x10u) << 11) | ((sg & 0x20u) << 26)),
                        (*reinterpret_cast<const uint32_t*>(&h3)) ^ (((sg & 0x40u) << 9)  | ((sg & 0x80u) << 24)));
                } else
#endif
                {
                    float w8[8];
                    deq8<T>(blob + a.tr[GATE_UP ? (TWO ? m : kRole0<EPI>) : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
#pragma unroll
                    for (int j = 0; j < 8; ++j) u.h[j] = __float2half_rn(w8[j]);
                }
            } else {
                u.v = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(dst) = u.v;
        }
#pragma unroll
        for (int q = 0; q < RM; ++q) {
            if (q >= nrm) break;   // (uniform)
            const int xr = q * BM + tr;
            const int sr = src[xr];
            if (a.xh_vec) {   // FP16 rows, 16-byte aligned: 8 values in one load (gate / up: the caller's rows_f16 of the same
                // F32 rows - __float2half_rn as below, so the same bits - not 36 conversions of them, a block column each)
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0) v = *reinterpret_cast<const uint4*>(a.xh + (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8);
                *reinterpret_cast<uint4*>(&Tl.x[xr][tq * 8]) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    __half v = __float2half_rn(0.0f);
                    if (sr >= 0) {
                        const size_t at = (size_t) sr * a.ldx + (size_t) kb * 32 + tq * 8 + j;
                        v = GATE_UP ? __float2half_rn(a.xf[at]) : __ushort_as_half(a.xh[at]);
                    }
                    Tl.x[xr][tq * 8 + j] = v;
                }
            }
        }
    };
    auto mma = [&](Tiles& Tl) {
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, wh, wm::row_major> fa[RM];
#pragma unroll
            for (int q = 0; q < RM; ++q)
                if (q < nrm) wm::load_matrix_sync(fa[q], (const wh*) &Tl.x[q * BM + wm_ * 16][kk], kLdT);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wh, wm::col_major> fb;
                wm::load_matrix_sync(fb, (const wh*) &Tl.wg[(wn + j) * 16][kk], kLdT);
#pragma unroll
                for (int q = 0; q < RM; ++q)
                    if (q < nrm) wm::mma_sync(fg[q][j], fa[q], fb, fg[q][j]);
                if (TWO) {
                    wm::load_matrix_sync(fb, (const wh*) &Tl.wu[(wn + j) * 16][kk], kLdT);
#pragma unroll
                    for (int q = 0; q < RM; ++q)
                        if (q < nrm) wm::mma_sync(fu[q][j], fa[q], fb, fu[q][j]);
                }
            }
        }
    };
    if constexpr (NB == 1) {
        for (int kb = 0; kb < K / 32; ++kb) {
            stage(kb, TB[0]);
            __syncthreads();
            mma(TB[0]);
            __syncthreads();
        }
    } else {
        stage(0, TB[0]);
        __syncthreads();
        for (int kb = 0; kb < K / 32; ++kb) {
            if (kb + 1 < K / 32) stage(kb + 1, TB[(kb + 1) & 1]);   // (the other tile: read by step kb - 1, done)
            mma(TB[kb & 1]);
            __syncthreads();
        }
    }
    float* ow = reinterpret_cast<float*>(smem) + (size_t) warp * 16 * 16;   // (the K loop's last barrier: tiles free)
    const int lane = tid & 31;
#pragma unroll
    for (int q = 0; q < RM; ++q)
    for (int j = 0; j < 2; ++j) {
        if (q >= nrm) break;   // (uniform)
        if (TWO)
            for (int i = 0; i < (int) fg[q][j].num_elements; ++i)
                fg[q][j].x[i] = act_out<EPI>(fg[q][j].x[i], fu[q][j].x[i], a.limit);
        wm::store_matrix_sync(ow, fg[q][j], 16, wm::mem_row_major);
        __syncthreads();   // (uniform: every warp stores, then reads its own tile)
        for (int i = lane; i < 16 * 16; i += 32) {
            const int r = q * BM + wm_ * 16 + i / 16, c = c0 + (wn + j) * 16 + i % 16;
            if (r >= nr || c >= Nout) continue;
            const size_t lr = (size_t) (r0 + r);
            if constexpr (!GATE_UP) a.y[lr * a.ldo + c] = ow[i];
            else if constexpr (TWO) a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(ow[i]));
            else if constexpr (EPI == 2) a.graw[lr * a.n_ff + c] = ow[i];
            else a.h[lr * a.ldo + c] = __half_as_ushort(__float2half_rn(act_split(a.graw[lr * a.n_ff + c], ow[i], a.limit, a.act)));
        }
        __syncthreads();
    }
#endif
}
#endif

// ---------------------------------------------------------------- GEMVs
constexpr int kMaxJobs = 8;
struct Jobs {
    MvJob j[kMaxJobs];
    unsigned flags = 0;
    int blk_off[kMaxJobs + 1] = {};
};
constexpr unsigned kJobFlat = 1u;     // flat blockIdx.x -> (job, local bx) via blk_off
constexpr unsigned kJobQ6NCB = 2u;    // NC=1 Q6_K barrier-free direct-activation branch
// A Q8_0 block (2-byte aligned: its scale, then 32 codes) in 9 aligned 4-byte loads where decode<kQ8_0> takes 17 of 2
// bytes - the same codes and scale.  The 36 bytes read are the block's and, a block that starts 2 bytes past a 4-byte
// boundary, the 2 before it; a block on a boundary, the 2 after it: inside the row where the matrix starts on a 4-byte
// boundary and a row is an even number of blocks (mv / mv_heads check).  A GEMV whose weights are in the GPU's cache
// is bound by its loads, not by the memory: there the kernel is a tenth to a third faster (hy4's dense matrices,
// prefetched behind its sums).  MAYA_IQ_Q8_WIDE=0: decode<kQ8_0>, as before.
__device__ __forceinline__ void decode_q8_wide(const uint8_t* __restrict__ row, int kb, Sub& s) {
    const uint8_t* b = row + (size_t) kb * 34;
    const uint32_t odd = (uint32_t) ((uintptr_t) b & 2u);
    const uint32_t* m = (const uint32_t*) (b - odd);
    uint32_t w[9];
#if defined(__HIP_DEVICE_COMPILE__)
    using u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const u4_a4 v0 = ((const u4_a4*) m)[0], v1 = ((const u4_a4*) m)[1];   // m is 4-byte aligned by construction
    w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
    w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
    w[8] = m[8];
#else
#pragma unroll
    for (int t = 0; t < 9; ++t) w[t] = m[t];
#endif
#pragma unroll
    for (int t = 0; t < 8; ++t) s.q[t] = (int) (odd ? w[t + 1] : (w[t] >> 16) | (w[t + 1] << 16));
    s.s0 = s.s1 = 1;
    s.d = __half2float(__ushort_as_half((uint16_t) (odd ? w[0] >> 16 : w[0] & 0xffffu)));
}
static bool q8_wide() {
    static const bool on = !(std::getenv("MAYA_IQ_Q8_WIDE") && std::getenv("MAYA_IQ_Q8_WIDE")[0] == '0');
    return on;
}
#if !defined(MAYA_USE_HIP)
static bool sm80_ok() {
    static std::atomic<signed char> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        v = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8) ? 2 : 1;
        if (v == 1) (void) cudaGetLastError();
        known[dev].store((signed char) v, std::memory_order_relaxed);
    }
    return v == 2;
}

__device__ __forceinline__ void mma_s8_m16n8k32(int& d0, int& d1, int& d2, int& d3, uint32_t a0, uint32_t a1,
                                                uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void q4k_scale_u32(uint32_t s0, uint32_t s1, uint32_t s2, int j, int& sc, int& m) {
    if (j < 4) {
        sc = (int) ((s0 >> (8 * j)) & 63u);
        m = (int) ((s1 >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const uint32_t b8 = (s2 >> (8 * k)) & 0xffu;
        const uint32_t b0 = (s0 >> (8 * k)) & 0xffu;
        const uint32_t b4 = (s1 >> (8 * k)) & 0xffu;
        sc = (int) ((b8 & 15u) | ((b0 >> 6) << 4));
        m = (int) ((b8 >> 4) | ((b4 >> 6) << 4));
    }
}

__device__ __forceinline__ void quad_transpose_u4(const uint4& v, int t, uint32_t& r0_lo, uint32_t& r0_hi,
                                                  uint32_t& r1_lo, uint32_t& r1_hi) {
    uint32_t a = v.x, b = v.y, c = v.z, d = v.w;
    const int p1 = t & 1;
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, p1 ? a : b, 1);
    const uint32_t s2 = __shfl_xor_sync(0xffffffffu, p1 ? c : d, 1);
    if (p1) { a = s1; c = s2; } else { b = s1; d = s2; }
    const int p2 = t >> 1;
    const uint32_t s3 = __shfl_xor_sync(0xffffffffu, p2 ? a : c, 2);
    const uint32_t s4 = __shfl_xor_sync(0xffffffffu, p2 ? b : d, 2);
    if (p2) { a = s3; b = s4; } else { c = s3; d = s4; }
    r0_lo = a; r0_hi = b; r1_lo = c; r1_hi = d;
}

// INT8 Tensor Core (sm_80+ m16n8k32) multi-column Q4_K GEMV (4 <= ncol <= 8) with precomputed xd & xsum in SMEM.
// Precomputing xsum once per block eliminates 8 DP4As + 16 warp shuffles per superblock in the K loop; dispatched only
// for K <= 4096 (<= 8.5 KB SMEM -> full SM occupancy) and N >= 4*sms*16 (zero wave-tail quantization).
template <int WK>
__global__ void __launch_bounds__(WK * 32) mv_q4k_mma_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float smem[];
    const MvJob& b = J.j[blockIdx.y];
    const int nsb256 = b.k / 256, nsb32 = b.k / 32;
    float* sxd = smem;
    float* sxsm = smem + 8 * nsb32;
    float* red = smem + 16 * nsb32;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_base = (int) blockIdx.x * 16;
    if (row_base >= b.n) return;

    const int tot = 8 * nsb32;
    for (int idx = tid; idx < tot; idx += WK * 32) {
        const int c = idx / nsb32, kb = idx % nsb32;
        if (c < b.ncol) {
            const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
            const int4 xa = xp[0], xb = xp[1];
            int xs = 0;
            xs = __dp4a(0x01010101, xa.x, xs); xs = __dp4a(0x01010101, xa.y, xs);
            xs = __dp4a(0x01010101, xa.z, xs); xs = __dp4a(0x01010101, xa.w, xs);
            xs = __dp4a(0x01010101, xb.x, xs); xs = __dp4a(0x01010101, xb.y, xs);
            xs = __dp4a(0x01010101, xb.z, xs); xs = __dp4a(0x01010101, xb.w, xs);
            const float d = b.xd[idx];
            sxd[idx] = d;
            sxsm[idx] = -d * (float) xs;
        } else {
            sxd[idx] = 0.0f;
            sxsm[idx] = 0.0f;
        }
    }
    __syncthreads();

    const int g = lane >> 2, t = lane & 3, qbase = lane & ~3;
    const uint8_t* w0 = b.w + (size_t) min(row_base + g, b.n - 1) * b.ld;
    const uint8_t* w1 = b.w + (size_t) min(row_base + g + 8, b.n - 1) * b.ld;
    const int c0 = 2 * t, c1 = 2 * t + 1;
    const bool valid_xcol = g < b.ncol;
    const int8_t* xcol = b.xq + (size_t) (valid_xcol ? g : 0) * b.k;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int sb = warp; sb < nsb256; sb += WK) {
        const uint8_t* b0 = w0 + (size_t) sb * 144;
        const uint8_t* b1 = w1 + (size_t) sb * 144;
        const uint4 hdr = *(const uint4*) ((t & 1) ? b1 : b0);
        const uint32_t dm0 = __shfl_sync(0xffffffffu, hdr.x, qbase);
        const uint32_t sc0_0 = __shfl_sync(0xffffffffu, hdr.y, qbase);
        const uint32_t sc0_1 = __shfl_sync(0xffffffffu, hdr.z, qbase);
        const uint32_t sc0_2 = __shfl_sync(0xffffffffu, hdr.w, qbase);
        const uint32_t dm1 = __shfl_sync(0xffffffffu, hdr.x, qbase + 1);
        const uint32_t sc1_0 = __shfl_sync(0xffffffffu, hdr.y, qbase + 1);
        const uint32_t sc1_1 = __shfl_sync(0xffffffffu, hdr.z, qbase + 1);
        const uint32_t sc1_2 = __shfl_sync(0xffffffffu, hdr.w, qbase + 1);
        const float d_0 = __half2float(__ushort_as_half((uint16_t) (dm0 & 0xffffu)));
        const float mn_0 = __half2float(__ushort_as_half((uint16_t) (dm0 >> 16)));
        const float d_1 = __half2float(__ushort_as_half((uint16_t) (dm1 & 0xffffu)));
        const float mn_1 = __half2float(__ushort_as_half((uint16_t) (dm1 >> 16)));
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int ib0 = pair * 2, ib1 = ib0 + 1;
            const int kb0 = sb * 8 + ib0, kb1 = kb0 + 1;
            const uint8_t* qsrc = ((t >> 1) ? b1 : b0) + 16 + 32 * pair + 16 * (t & 1);
            const uint4 qv = *(const uint4*) qsrc;
            uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
            quad_transpose_u4(qv, t, r0_lo, r0_hi, r1_lo, r1_hi);

            const uint32_t xb0 = valid_xcol ? *(const uint32_t*) (xcol + (size_t) kb0 * 32 + 4 * t) : 0u;
            const uint32_t xb1 = valid_xcol ? *(const uint32_t*) (xcol + (size_t) kb0 * 32 + 16 + 4 * t) : 0u;
            int id0, id1, id2, id3;
            mma_s8_m16n8k32(id0, id1, id2, id3, r0_lo & 0x0f0f0f0fu, r1_lo & 0x0f0f0f0fu, r0_hi & 0x0f0f0f0fu,
                            r1_hi & 0x0f0f0f0fu, xb0, xb1);
            int s0, m0, s1, m1;
            q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib0, s0, m0);
            q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib0, s1, m1);
            const float xdc0 = sxd[c0 * nsb32 + kb0], xdc1 = sxd[c1 * nsb32 + kb0];
            const float xsc0 = sxsm[c0 * nsb32 + kb0], xsc1 = sxsm[c1 * nsb32 + kb0];
            f0 = fmaf(xdc0 * (d_0 * (float) s0), (float) id0, fmaf(xsc0, mn_0 * (float) m0, f0));
            f1 = fmaf(xdc1 * (d_0 * (float) s0), (float) id1, fmaf(xsc1, mn_0 * (float) m0, f1));
            f2 = fmaf(xdc0 * (d_1 * (float) s1), (float) id2, fmaf(xsc0, mn_1 * (float) m1, f2));
            f3 = fmaf(xdc1 * (d_1 * (float) s1), (float) id3, fmaf(xsc1, mn_1 * (float) m1, f3));

            const uint32_t xhb0 = valid_xcol ? *(const uint32_t*) (xcol + (size_t) kb1 * 32 + 4 * t) : 0u;
            const uint32_t xhb1 = valid_xcol ? *(const uint32_t*) (xcol + (size_t) kb1 * 32 + 16 + 4 * t) : 0u;
            mma_s8_m16n8k32(id0, id1, id2, id3, (r0_lo >> 4) & 0x0f0f0f0fu, (r1_lo >> 4) & 0x0f0f0f0fu,
                            (r0_hi >> 4) & 0x0f0f0f0fu, (r1_hi >> 4) & 0x0f0f0f0fu, xhb0, xhb1);
            q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib1, s0, m0);
            q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib1, s1, m1);
            const float xdc0h = sxd[c0 * nsb32 + kb1], xdc1h = sxd[c1 * nsb32 + kb1];
            const float xsc0h = sxsm[c0 * nsb32 + kb1], xsc1h = sxsm[c1 * nsb32 + kb1];
            f0 = fmaf(xdc0h * (d_0 * (float) s0), (float) id0, fmaf(xsc0h, mn_0 * (float) m0, f0));
            f1 = fmaf(xdc1h * (d_0 * (float) s0), (float) id1, fmaf(xsc1h, mn_0 * (float) m0, f1));
            f2 = fmaf(xdc0h * (d_1 * (float) s1), (float) id2, fmaf(xsc0h, mn_1 * (float) m1, f2));
            f3 = fmaf(xdc1h * (d_1 * (float) s1), (float) id3, fmaf(xsc1h, mn_1 * (float) m1, f3));
        }
    }

    float* my_red = red + warp * 128;
    my_red[g * 8 + c0] = f0;
    my_red[g * 8 + c1] = f1;
    my_red[(g + 8) * 8 + c0] = f2;
    my_red[(g + 8) * 8 + c1] = f3;
    __syncthreads();
    if (warp == 0) {
        float s0 = f0, s1 = f1, s2 = f2, s3 = f3;
#pragma unroll
        for (int q = 1; q < WK; ++q) {
            const float* o = red + q * 128;
            s0 += o[g * 8 + c0];
            s1 += o[g * 8 + c1];
            s2 += o[(g + 8) * 8 + c0];
            s3 += o[(g + 8) * 8 + c1];
        }
        const int r0 = row_base + g, r1 = row_base + g + 8;
        if (r0 < b.n) {
            const float bs = b.bias != nullptr ? b.bias[r0] : 0.0f;
            if (c0 < b.ncol) b.y[(size_t) c0 * b.ycs + r0] = b.alpha * s0 + bs;
            if (c1 < b.ncol) b.y[(size_t) c1 * b.ycs + r0] = b.alpha * s1 + bs;
        }
        if (r1 < b.n) {
            const float bs = b.bias != nullptr ? b.bias[r1] : 0.0f;
            if (c0 < b.ncol) b.y[(size_t) c0 * b.ycs + r1] = b.alpha * s2 + bs;
            if (c1 < b.ncol) b.y[(size_t) c1 * b.ycs + r1] = b.alpha * s3 + bs;
        }
    }
}

// Vectorized coalesced Q4_K GEMV (4 lanes per 256-weight superblock, LPR = 4/8/16 lanes/row -> 8/4/2 rows/warp):
// Lane 0 of each 4-lane quad loads the 16-byte superblock header once and broadcasts via __shfl_sync (8x fewer header
// loads), while the 4 lanes load 128 contiguous bytes of qs (2 x uint4 each, 100% coalesced) and dot both low & high
// nibbles against NC activation columns (NC = 1..8) with zero idle lanes on any K multiple of 256.
template <int NC, int LPR>
__global__ void __launch_bounds__(kThreads) mv_q4k_fast_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    constexpr int RPW = 32 / LPR;
    constexpr int QPR = LPR >> 2;
    const MvJob& b = J.j[blockIdx.y];
    const int lane32 = (int) (threadIdx.x & 31);
    const int row = ((int) blockIdx.x * kWarps + (int) (threadIdx.x >> 5)) * RPW + (lane32 / LPR);
    const bool valid = row < b.n;
    const int l = lane32 & (LPR - 1);
    const int qid = l >> 2, t = l & 3, qbase = lane32 & ~3;
    const int nsb256 = b.k / 256, nsb32 = b.k / 32;
    const uint8_t* w = b.w + (size_t) (valid ? row : 0) * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int sb_end = ((nsb256 + QPR - 1) / QPR) * QPR;
    for (int sb = qid; sb < sb_end; sb += QPR) {
        const bool sb_ok = valid && sb < nsb256;
        const uint8_t* blk = w + (size_t) (sb_ok ? sb : 0) * 144;
        uint4 hdr = make_uint4(0u, 0u, 0u, 0u);
        if (sb_ok && t == 0) hdr = *reinterpret_cast<const uint4*>(blk);
        const uint32_t dm = __shfl_sync(0xffffffffu, hdr.x, qbase);
        const uint32_t s0 = __shfl_sync(0xffffffffu, hdr.y, qbase);
        const uint32_t s1 = __shfl_sync(0xffffffffu, hdr.z, qbase);
        const uint32_t s2 = __shfl_sync(0xffffffffu, hdr.w, qbase);
        if (!sb_ok) continue;
        const float d = __half2float(__ushort_as_half((uint16_t) (dm & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (dm >> 16)));
        const uint4* qp = reinterpret_cast<const uint4*>(blk + 16 + 32 * t);
        const uint4 q0 = qp[0], q1 = qp[1];
        const int ib0 = 2 * t, ib1 = ib0 + 1;
        int sc0, m0, sc1, m1;
        q4k_scale_u32(s0, s1, s2, ib0, sc0, m0);
        q4k_scale_u32(s0, s1, s2, ib1, sc1, m1);
        const float ds0 = d * (float) sc0, mn0 = dmin * (float) m0;
        const float ds1 = d * (float) sc1, mn1 = dmin * (float) m1;
        const int kb0 = sb * 8 + ib0, kb1 = sb * 8 + ib1;
        const int ql0 = (int) (q0.x & 0x0f0f0f0fu), ql1 = (int) (q0.y & 0x0f0f0f0fu);
        const int ql2 = (int) (q0.z & 0x0f0f0f0fu), ql3 = (int) (q0.w & 0x0f0f0f0fu);
        const int ql4 = (int) (q1.x & 0x0f0f0f0fu), ql5 = (int) (q1.y & 0x0f0f0f0fu);
        const int ql6 = (int) (q1.z & 0x0f0f0f0fu), ql7 = (int) (q1.w & 0x0f0f0f0fu);
        const int qh0 = (int) ((q0.x >> 4) & 0x0f0f0f0fu), qh1 = (int) ((q0.y >> 4) & 0x0f0f0f0fu);
        const int qh2 = (int) ((q0.z >> 4) & 0x0f0f0f0fu), qh3 = (int) ((q0.w >> 4) & 0x0f0f0f0fu);
        const int qh4 = (int) ((q1.x >> 4) & 0x0f0f0f0fu), qh5 = (int) ((q1.y >> 4) & 0x0f0f0f0fu);
        const int qh6 = (int) ((q1.z >> 4) & 0x0f0f0f0fu), qh7 = (int) ((q1.w >> 4) & 0x0f0f0f0fu);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < b.ncol) {
                const int4* xp0 = reinterpret_cast<const int4*>(b.xq + (size_t) c * b.k + (size_t) kb0 * 32);
                const int4 xa0 = xp0[0], xb0 = xp0[1];
                int dot0 = __dp4a(ql0, xa0.x, 0);
                dot0 = __dp4a(ql1, xa0.y, dot0); dot0 = __dp4a(ql2, xa0.z, dot0); dot0 = __dp4a(ql3, xa0.w, dot0);
                dot0 = __dp4a(ql4, xb0.x, dot0); dot0 = __dp4a(ql5, xb0.y, dot0); dot0 = __dp4a(ql6, xb0.z, dot0);
                dot0 = __dp4a(ql7, xb0.w, dot0);
                int sum0 = __dp4a(0x01010101, xa0.x, 0);
                sum0 = __dp4a(0x01010101, xa0.y, sum0); sum0 = __dp4a(0x01010101, xa0.z, sum0); sum0 = __dp4a(0x01010101, xa0.w, sum0);
                sum0 = __dp4a(0x01010101, xb0.x, sum0); sum0 = __dp4a(0x01010101, xb0.y, sum0); sum0 = __dp4a(0x01010101, xb0.z, sum0);
                sum0 = __dp4a(0x01010101, xb0.w, sum0);
                acc[c] = fmaf(b.xd[(size_t) c * nsb32 + kb0], ds0 * (float) dot0 - mn0 * (float) sum0, acc[c]);

                const int4* xp1 = reinterpret_cast<const int4*>(b.xq + (size_t) c * b.k + (size_t) kb1 * 32);
                const int4 xa1 = xp1[0], xb1 = xp1[1];
                int dot1 = __dp4a(qh0, xa1.x, 0);
                dot1 = __dp4a(qh1, xa1.y, dot1); dot1 = __dp4a(qh2, xa1.z, dot1); dot1 = __dp4a(qh3, xa1.w, dot1);
                dot1 = __dp4a(qh4, xb1.x, dot1); dot1 = __dp4a(qh5, xb1.y, dot1); dot1 = __dp4a(qh6, xb1.z, dot1);
                dot1 = __dp4a(qh7, xb1.w, dot1);
                int sum1 = __dp4a(0x01010101, xa1.x, 0);
                sum1 = __dp4a(0x01010101, xa1.y, sum1); sum1 = __dp4a(0x01010101, xa1.z, sum1); sum1 = __dp4a(0x01010101, xa1.w, sum1);
                sum1 = __dp4a(0x01010101, xb1.x, sum1); sum1 = __dp4a(0x01010101, xb1.y, sum1); sum1 = __dp4a(0x01010101, xb1.z, sum1);
                sum1 = __dp4a(0x01010101, xb1.w, sum1);
                acc[c] = fmaf(b.xd[(size_t) c * nsb32 + kb1], ds1 * (float) dot1 - mn1 * (float) sum1, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < b.ncol) {
            const float v = lanes_sum<RPW>(acc[c]);
            if (valid && l == 0) b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
    }
}
#endif

template <int T, int NC, bool WIDE = false>
__global__ void __launch_bounds__(kThreads) mv_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    if constexpr (Ty<T>::TAB > 0) {
        load_tab<T>(tab);
        __syncthreads();
    }
    const MvJob& b = J.j[blockIdx.y];
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s;
        if constexpr (WIDE) decode_q8_wide(w, kb, s);
        else decode<T>(w, kb, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<T, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// mv_kernel with R rows a warp (Q6_K, Q8_0): each lane takes sub-blocks kb = lane, lane + 32, ... of R rows at once,
// so the activations of a sub-block (its 32 int8 values and scale, every column's) are loaded once for the R rows,
// not once a row.  mv_kernel's GEMV of a few columns is bound by those loads, not by the weights' bytes: on a V100 its
// time grows with the columns (Hy4's attn_gate, Q6_K 3072 -> 8192: 49 us for one, 99 us for four - 210 GB/s of
// weights), and a token window of the drafts is 2-4 columns, a draft pass more.  Each row's sums - its lanes'
// sub-blocks, decode (WIDE: decode_q8_wide), sub_dot and fmaf order, then warp_sum - are mv_kernel's: the same bits.
// MAYA_IQ_MV_ROWS=1: mv_kernel, as before; 2 / 4: rows a warp (default: 2 for two columns or more where the rows give
// every SM 8 warps, else mv_kernel)
// (a V100 - every variant the same bits: Q6_K's kernel of 2-4 columns kept to 3 blocks an SM (its registers 102 -> 85
//  at 4 columns: the weights' loads are latency-bound, 3 sub-blocks a lane on Hy4's 3072-wide rows - attn_output
//  8192 -> 3072, 4 columns 55 -> 44 us).  HOLD (8 columns; Q6_K 5-6 columns where every job's rows are over 4096 or at
//  most 1024 wide): the rows' sub-blocks decoded first and each column's activations loaded beside its dots, not all
//  the columns' at once - Q6_K 3 blocks an SM with it (attn_output 16384 -> 3072, 5 columns 110 -> 94 us; attn_q_b
//  1024 -> 16384 51 -> 43 us; Q8_0 8192 -> 3072, 8 columns 83 -> 72 us).  3072-wide rows of 5-6 columns: as before)
#if defined(MAYA_HIP_WAVE64) && defined(__gfx90a__)
#define MV_Q6K_MAX_BLOCKS 4
#else
#define MV_Q6K_MAX_BLOCKS 3
#endif
template <int T, int NC, int R, bool WIDE = false, bool HOLD = (NC >= 8), bool SH_X = false>
__global__ void __launch_bounds__(kThreads, T == kQ6_K && (NC <= 4 || HOLD) ? MV_Q6K_MAX_BLOCKS : 1) mv_rows_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    int job_i = blockIdx.y, lbx = blockIdx.x;
    if (J.flags & kJobFlat) {
        int j = 0;
#pragma unroll
        for (int i = 1; i < kMaxJobs; ++i) j += (int) blockIdx.x >= J.blk_off[i] ? 1 : 0;
        job_i = j;
        lbx = (int) blockIdx.x - J.blk_off[j];
    }
    const MvJob& b = J.j[job_i];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (lbx * kWarps + warp) * R;
    if constexpr (!SH_X) {
        if (row0 >= b.n) return;
    }
    const int nr = row0 < b.n ? min(R, b.n - row0) : 0;
    const int nsb = b.k / 32;
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    if constexpr (SH_X && T == kQ6_K && HOLD && NC == 1 && R == 1) {
        if ((J.flags & kJobQ6NCB) && b.n <= 1024) {   // uniform per block (b is J.j[job_i] for this block's job)
            // Bit-exact NC=1 specialization: no LDS staging and no barriers (phantom rows exit at once),
            // per-lane direct activation loads (L1 broadcast across warps) and next-chunk lw/hw prefetch kept.
            if (row0 >= b.n) return;
            const uint8_t* row = b.w + (size_t) row0 * b.ld;
            float acc0 = 0.0f;
            uint32_t lw[9], hw[9];
            for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
                const int kb = kb0 + lane;
                const bool live = kb < nsb;
                int4 xa = make_int4(0, 0, 0, 0), xb = make_int4(0, 0, 0, 0);
                float xd = 0.0f;
                int nlo = 0, nhi = 0;
                if (live) {
                    const int4* xp = (const int4*) (b.xq + (size_t) kb * 32);
                    xa = xp[0]; xb = xp[1];
                    xd = b.xd[kb];
                    nlo = q6k_neg32_sum16(xa);
                    nhi = q6k_neg32_sum16(xb);
                }
                Sub sr;
                if (live) {
                    if (kb0 == 0) decode_q6k_u6(row, kb, sr);
                    else decode_q6k_u6_pre(row, kb, lw, hw, sr);
                }
                const int kn = kb + 32;
                if (kn < nsb) {
                    const uint8_t* bn = row + (size_t) (kn >> 3) * Ty<kQ6_K>::B;
                    const int hfn = (kn & 7) >> 2, qtn = kn & 3;
                    const uint8_t* ql = bn + 64 * hfn + 32 * (qtn & 1);
                    const uint8_t* qh = bn + 128 + 32 * hfn;
                    const uint32_t* la = (const uint32_t*) (ql - ((uintptr_t) ql & 3u));
                    const uint32_t* ha = (const uint32_t*) (qh - ((uintptr_t) qh & 3u));
#if defined(__HIP_DEVICE_COMPILE__)
                    // On AMDGPU, global_load_b128 requires only 4-byte alignment; two b128 + one b32 per array cuts
                    // 18 scalar loads to 6 instructions while reading the exact same 9 words.
                    using u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
                    const u4_a4 l0 = ((const u4_a4*) la)[0], l1 = ((const u4_a4*) la)[1];
                    const u4_a4 h0 = ((const u4_a4*) ha)[0], h1 = ((const u4_a4*) ha)[1];
                    lw[0] = l0.x; lw[1] = l0.y; lw[2] = l0.z; lw[3] = l0.w;
                    lw[4] = l1.x; lw[5] = l1.y; lw[6] = l1.z; lw[7] = l1.w; lw[8] = la[8];
                    hw[0] = h0.x; hw[1] = h0.y; hw[2] = h0.z; hw[3] = h0.w;
                    hw[4] = h1.x; hw[5] = h1.y; hw[6] = h1.z; hw[7] = h1.w; hw[8] = ha[8];
#else
#pragma unroll
                    for (int t = 0; t < 9; ++t) {
                        lw[t] = la[t];
                        hw[t] = ha[t];
                    }
#endif
                }
                if (live) acc0 = fmaf(xd, sub_dot_q6k_u6(sr, xa, xb, nlo, nhi), acc0);
            }
            const float v = warp_sum(acc0);
            if (lane == 0) b.y[row0] = b.alpha * v + (b.bias != nullptr ? b.bias[row0] : 0.0f);
            return;
        }
    }
    if constexpr (SH_X && T == kQ6_K && HOLD && NC >= 1 && NC <= kWarps) {
        // Cooperative per-block LDS staging of activations + q6k_neg32_sum16 across all kWarps=8 warps:
        // warp c loads column c once and computes nlo/nhi once (cuts q6k_neg32_sum16 __dp4a ops and L1/L2
        // activation traffic by up to 8x while overlapping weight decode_q6k_u6 before __syncthreads()).
        // (a C64 two-chunk variant with half the barriers measured neutral on the kernel trace - the
        //  chunk pass is not barrier-latency bound the way the 2.6us/iteration model assumed; reverted.)
        __shared__ int4 s_xa[NC][32];
        __shared__ int4 s_xb[NC][32];
        __shared__ float s_xd[NC][32];
        __shared__ int s_nlo[NC][32];
        __shared__ int s_nhi[NC][32];
        // (the next chunk's 18 raw weight words are fetched right after the barrier, their latency hidden
        //  behind this chunk's dot; the decode then unpacks from registers - the same loads, the same bits)
        uint32_t lw[9], hw[9];
        for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
            const int kb = kb0 + lane;
            if (kb0 > 0) __syncthreads();
            if (warp < b.ncol && kb < nsb) {
                const int4* xp = (const int4*) (b.xq + (size_t) warp * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                s_xa[warp][lane] = xa;
                s_xb[warp][lane] = xb;
                s_xd[warp][lane] = b.xd[(size_t) warp * nsb + kb];
                s_nlo[warp][lane] = q6k_neg32_sum16(xa);
                s_nhi[warp][lane] = q6k_neg32_sum16(xb);
            }
            Sub sr[R];
            if (kb < nsb) {
#pragma unroll
                for (int r = 0; r < R; ++r)
                    if (r < nr) {
                        if constexpr (R == 1 && NC == 1) {
                            if (kb0 == 0) decode_q6k_u6(b.w + (size_t) (row0 + r) * b.ld, kb, sr[r]);
                            else decode_q6k_u6_pre(b.w + (size_t) (row0 + r) * b.ld, kb, lw, hw, sr[r]);
                        } else
                            decode_q6k_u6(b.w + (size_t) (row0 + r) * b.ld, kb, sr[r]);
                    }
            }
            __syncthreads();
            if constexpr (R == 1 && NC == 1) {
                const int kn = kb + 32;
                if (kn < nsb && nr > 0) {
                    const uint8_t* bn = b.w + (size_t) row0 * b.ld + (size_t) (kn >> 3) * Ty<kQ6_K>::B;
                    const int hfn = (kn & 7) >> 2, qtn = kn & 3;
                    const uint8_t* ql = bn + 64 * hfn + 32 * (qtn & 1);
                    const uint8_t* qh = bn + 128 + 32 * hfn;
                    const uint32_t* la = (const uint32_t*) (ql - ((uintptr_t) ql & 3u));
                    const uint32_t* ha = (const uint32_t*) (qh - ((uintptr_t) qh & 3u));
#if defined(__HIP_DEVICE_COMPILE__)
                    // On AMDGPU, global_load_b128 requires only 4-byte alignment; two b128 + one b32 per array cuts
                    // 18 scalar loads to 6 instructions while reading the exact same 9 words.
                    using u4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
                    const u4_a4 l0 = ((const u4_a4*) la)[0], l1 = ((const u4_a4*) la)[1];
                    const u4_a4 h0 = ((const u4_a4*) ha)[0], h1 = ((const u4_a4*) ha)[1];
                    lw[0] = l0.x;
                    lw[1] = l0.y;
                    lw[2] = l0.z;
                    lw[3] = l0.w;
                    lw[4] = l1.x;
                    lw[5] = l1.y;
                    lw[6] = l1.z;
                    lw[7] = l1.w;
                    lw[8] = la[8];
                    hw[0] = h0.x;
                    hw[1] = h0.y;
                    hw[2] = h0.z;
                    hw[3] = h0.w;
                    hw[4] = h1.x;
                    hw[5] = h1.y;
                    hw[6] = h1.z;
                    hw[7] = h1.w;
                    hw[8] = ha[8];
#else
#pragma unroll
                    for (int t = 0; t < 9; ++t) {
                        lw[t] = la[t];
                        hw[t] = ha[t];
                    }
#endif
                }
            }
            if (kb < nsb && nr > 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) {
                        const int4 xa = s_xa[c][lane], xb = s_xb[c][lane];
                        const float xd = s_xd[c][lane];
                        const int nlo = s_nlo[c][lane], nhi = s_nhi[c][lane];
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            if (r < nr) acc[r][c] = fmaf(xd, sub_dot_q6k_u6(sr[r], xa, xb, nlo, nhi), acc[r][c]);
                    }
            }
        }
    } else if constexpr (HOLD) {
    // (the R rows' sub-blocks decoded first, then each column's activations loaded and dotted with them - R Subs held,
    //  not NC columns' activations: fewer registers.  Each acc[r][c] still takes one fmaf a sub-block: the same bits)
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub sr[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < nr) {
                const uint8_t* w = b.w + (size_t) (row0 + r) * b.ld;
                if constexpr (WIDE) decode_q8_wide(w, kb, sr[r]);
                else if constexpr (T == kQ6_K) decode_q6k_u6(w, kb, sr[r]);
                else decode<T>(w, kb, nullptr, sr[r]);
            }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                const float xd = b.xd[(size_t) c * nsb + kb];
                if constexpr (T == kQ6_K) {
                    const int nlo = q6k_neg32_sum16(xa), nhi = q6k_neg32_sum16(xb);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        if (r < nr) acc[r][c] = fmaf(xd, sub_dot_q6k_u6(sr[r], xa, xb, nlo, nhi), acc[r][c]);
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        if (r < nr) acc[r][c] = fmaf(xd, sub_dot<T, kMinMV>(sr[r], xa, xb), acc[r][c]);
                }
            }
    }
    } else {
    for (int kb = lane; kb < nsb; kb += 32) {
        int4 xa[NC], xb[NC];
        float xd[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                xa[c] = xp[0];
                xb[c] = xp[1];
                xd[c] = b.xd[(size_t) c * nsb + kb];
            }
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < nr) {
                Sub s;
                const uint8_t* w = b.w + (size_t) (row0 + r) * b.ld;
                if constexpr (WIDE) decode_q8_wide(w, kb, s);
                else decode<T>(w, kb, nullptr, s);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) acc[r][c] = fmaf(xd[c], sub_dot<T, kMinMV>(s, xa[c], xb[c]), acc[r][c]);
            }
    }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (r < nr && c < b.ncol) {
                const float v = warp_sum(acc[r][c]);
                if (lane == 0) b.y[c * b.ycs + row0 + r] = b.alpha * v + (b.bias != nullptr ? b.bias[row0 + r] : 0.0f);
            }
}
// 8 lanes/row (4 rows/warp) for Q6_K matrices where nsb = k/32 is divisible by 8 but not 32 (e.g., 40 or 72 sub-blocks,
// where 32 lanes/row leaves 75% of lanes idle on the final pass). Keeps 4 static phase accumulators so
// lanes_sum<4>((a0 + a2) + (a1 + a3)) reproduces the exact 32-lane warp_sum reduction tree bit for bit.
template <int NC>
__global__ void __launch_bounds__(kThreads, 3) mv_q6k_lpr8_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int lane32 = threadIdx.x & 31, lane = lane32 & 7;
    const int row = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * 4 + (lane32 >> 3);
    if (row >= b.n) return;
    const int nsb = b.k / 32;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    float a0[NC], a1[NC], a2[NC], a3[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) a0[c] = a1[c] = a2[c] = a3[c] = 0.0f;
    auto step = [&](int kb, float acc[NC]) {
        Sub s;
        decode_q6k_u6(w, kb, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                const int4 xa = xp[0], xb = xp[1];
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb],
                              sub_dot_q6k_u6(s, xa, xb, q6k_neg32_sum16(xa), q6k_neg32_sum16(xb)), acc[c]);
            }
    };
    for (int kb0 = lane; kb0 < nsb; kb0 += 32) {
        step(kb0, a0);
        if (kb0 + 8 < nsb) step(kb0 + 8, a1);
        if (kb0 + 16 < nsb) step(kb0 + 16, a2);
        if (kb0 + 24 < nsb) step(kb0 + 24, a3);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = lanes_sum<4>((a0[c] + a2[c]) + (a1[c] + a3[c]));
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}
// 16 lanes/row (2 rows/warp) for Q8_0 matrices where nsb = k/32 has (nsb & 31) == 16 (e.g., k = 1536 -> 48 sub-blocks,
// where 32 lanes/row leaves half the warp idle on pass 2). Keeps a0 (lanes 0..15) and a1 (lanes 16..31) separately so
// lanes_sum<2>(a0 + a1) reproduces the exact 32-lane warp_sum reduction tree bit for bit.
template <int NC>
__global__ void __launch_bounds__(kThreads) mv_q8_lpr16_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    int job_i = blockIdx.y, lbx = blockIdx.x;
    if (J.flags & kJobFlat) {
        int j = 0;
#pragma unroll
        for (int i = 1; i < kMaxJobs; ++i) j += (int) blockIdx.x >= J.blk_off[i] ? 1 : 0;
        job_i = j;
        lbx = (int) blockIdx.x - J.blk_off[j];
    }
    const MvJob& b = J.j[job_i];
    const int lane32 = threadIdx.x & 31, lane = lane32 & 15;
    const int row = (lbx * kWarps + (threadIdx.x >> 5)) * 2 + (lane32 >> 4);
    if (row >= b.n) return;
    const int nsb = b.k / 32;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) a0[c] = a1[c] = 0.0f;
    auto step = [&](int kb, float acc[NC]) {
        Sub s;
        decode_q8_wide(w, kb, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<kQ8_0, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    };
    for (int kb0 = lane; kb0 < nsb; kb0 += 32) {
        step(kb0, a0);
        if (kb0 + 16 < nsb) step(kb0 + 16, a1);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = lanes_sum<2>(a0[c] + a1[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}
// Q8_0 GEMVs with the block's activations staged once in shared memory per 32 sub-blocks (kWarps rows, or
// 2*kWarps rows with LPR16): mv_kernel's columns, sums and order, the same bits; only the activation reads differ.
template <int NC, bool LPR16>
__global__ void __launch_bounds__(kThreads) mv_q8_shx_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    const MvJob& b = J.j[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane32 = threadIdx.x & 31;
    const int lane = LPR16 ? (lane32 & 15) : lane32;
    const int row = LPR16 ? ((blockIdx.x * kWarps + warp) * 2 + (lane32 >> 4)) : (blockIdx.x * kWarps + warp);
    const bool live = row < b.n;
    const int nsb = b.k / 32;
    __shared__ int4 s_xa[NC][32];
    __shared__ int4 s_xb[NC][32];
    __shared__ float s_xd[NC][32];
    const uint8_t* w = live ? b.w + (size_t) row * b.ld : nullptr;
    if constexpr (LPR16) {
        float a0[NC], a1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) a0[c] = a1[c] = 0.0f;
        for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
            if (kb0 > 0) __syncthreads();
            if (warp < b.ncol) {
                const int kx = kb0 + lane32;
                if (kx < nsb) {
                    const int4* xp = (const int4*) (b.xq + (size_t) warp * b.k + (size_t) kx * 32);
                    s_xa[warp][lane32] = xp[0];
                    s_xb[warp][lane32] = xp[1];
                    s_xd[warp][lane32] = b.xd[(size_t) warp * nsb + kx];
                }
            }
            Sub s0;
            const int k1 = kb0 + lane;
            if (live && k1 < nsb) decode_q8_wide(w, k1, s0);
            __syncthreads();
            if (live && k1 < nsb) {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol)
                        a0[c] = fmaf(s_xd[c][lane], sub_dot<kQ8_0, kMinMV>(s0, s_xa[c][lane], s_xb[c][lane]), a0[c]);
            }
            const int k2 = kb0 + 16 + lane;
            if (live && k2 < nsb) {
                Sub s1;
                decode_q8_wide(w, k2, s1);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol)
                        a1[c] = fmaf(s_xd[c][16 + lane], sub_dot<kQ8_0, kMinMV>(s1, s_xa[c][16 + lane], s_xb[c][16 + lane]),
                                      a1[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float v = lanes_sum<2>(a0[c] + a1[c]);
                if (lane == 0 && live)
                    b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
    } else {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
            if (kb0 > 0) __syncthreads();
            const int kb = kb0 + lane32;
            if (warp < b.ncol && kb < nsb) {
                const int4* xp = (const int4*) (b.xq + (size_t) warp * b.k + (size_t) kb * 32);
                s_xa[warp][lane32] = xp[0];
                s_xb[warp][lane32] = xp[1];
                s_xd[warp][lane32] = b.xd[(size_t) warp * nsb + kb];
            }
            Sub s;
            if (live && kb < nsb) decode_q8_wide(w, kb, s);
            __syncthreads();
            if (live && kb < nsb) {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol)
                        acc[c] = fmaf(s_xd[c][lane32], sub_dot<kQ8_0, kMinMV>(s, s_xa[c][lane32], s_xb[c][lane32]),
                                      acc[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float v = warp_sum(acc[c]);
                if (lane32 == 0 && live)
                    b.y[(size_t) c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
    }
}
// Short-K Q4_0 GEMV (R rows/warp, LPR = 32 / R lanes/row): eliminates idle lanes on low-rank Q4_0 matrices
// (e.g. k=128 -> nsb=4 with R=8/LPR=4 runs 100% warp utilization instead of 12.5%, exact same reduction tree).
template <int NC, int R>
__global__ void __launch_bounds__(kThreads) mv_q40_lpr_kernel(const Jobs J) {
    pdl_wait();
    pdl_trigger();
    constexpr int LPR = 32 / R;
    const MvJob& b = J.j[blockIdx.y];
    const int lane32 = threadIdx.x & 31, lane = lane32 & (LPR - 1);
    const int row = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R + (lane32 / LPR);
    if (row >= b.n) return;
    const int nsb = b.k / 32;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += LPR) {
        Sub s;
        decode<kQ4_0>(w, kb, nullptr, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<kQ4_0, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = lanes_sum<R>(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}
static int dev_sm_count() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int n = known[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            (void) cudaGetLastError();
            n = -1;
        }
        known[dev].store(n, std::memory_order_relaxed);
    }
    return n > 0 ? n : 0;
}

// gfx90a (CDNA2, MI200) is the only arch this branch's default-on kernels were measured on; the other wave64 archs
// (gfx906/908/942/950) and every non-HIP backend keep their upstream paths unless an env switch opts in.
static bool dev_is_gfx90a() {
#if defined(MAYA_USE_HIP)
    static signed char known[64] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                             std::strncmp(p.gcnArchName, "gfx90a", 6) == 0
                         ? 1
                         : -1;
        (void) cudaGetLastError();
    }
    return known[dev] == 1;
#else
    return false;
#endif
}
#if defined(MAYA_USE_HIP)
// On RDNA 3/4 (gfx11/gfx12), hipGetDeviceProperties::multiProcessorCount reports dual-CU WGPs (half of CU count).
static int dev_effective_cus(int dev) {
    static std::atomic<int> known[64];
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.multiProcessorCount > 0) {
            const bool wgp = std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
            v = wgp ? p.multiProcessorCount * 2 : p.multiProcessorCount;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? v : 0;
}
#endif
static int rows_a_warp(int max_n, int max_c, bool q6 = false) {
#if defined(MAYA_USE_SYCL)
    // On Intel SYCL (SIMD32, 128-GRF hard limit), R>=2 spills heavily to scratch memory for NC>=2
    // (6x-50x slower on DFly2.1 and T=4..8 verify windows), whereas NC=1 large Q6_K (output.weight) wins.
    static const int env = std::getenv("MAYA_IQ_MV_ROWS") ? std::atoi(std::getenv("MAYA_IQ_MV_ROWS")) : 0;
    if (env == 1 || env == 2 || env == 4) return env;
    if (q6 && max_c == 1 && max_n >= 8192) return 2;
    return 1;
#else
    static const int env = std::getenv("MAYA_IQ_MV_ROWS") ? std::atoi(std::getenv("MAYA_IQ_MV_ROWS")) : 0;
    if (env == 1 || env == 2 || env == 4) return env;
    const int sms = dev_sm_count();
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_WAVE64)
    // CDNA wave64: 1 row a warp (mv_rows_kernel R=1 keeps VGPRs ~52 and occupancy high, with the cooperative
    // shared-memory activation staging); R=2 measured ~6% slower on gfx90a's decode - globally.  The r15 kernel
    // cost model (T ~= resident_waves x ceil(nsb/32) x 2.6us) says the small, single-wave shapes (blocks <= ~800,
    // e.g. wo 384, q_a 128, kv_a+gate's dead blocks) are latency-bound with no spare waves to hide the chunk
    // barriers; MAYA_IQ_MV_RW2=1 tries R=2 for exactly those (bit-exact: the per-row kb order is unchanged).
    if (dev_is_gfx90a()) {
        static const bool rw2 = [] {
            const char* e = std::getenv("MAYA_IQ_MV_RW2");
            return e != nullptr && *e != '\0' && std::atoi(e) != 0;
        }();
        if (rw2 && max_c == 1 && sms > 0 && (max_n + 7) / 8 <= 800) return 2;
        return 1;
    }
#endif
#if defined(MAYA_USE_HIP)
    // On RDNA wave32, 2 rows/warp shares activation loads across both rows even for T=1 decode (bit-exact).
    if (max_c == 1 && sms > 0 && max_n / 2 >= 4 * sms) return 2;
#endif
    // (a V100, Hy4's attn_gate / attn_output / attn_q_b: 2 rows a warp 1.4-1.8x faster at 2-4 columns, the same at one,
    //  4 rows slower than 2 - fewer warps to hide the loads with)
    //  Q6_K of one column too where the rows number 8192 or more (mv_rows_kernel's 3 blocks an SM: attn_q_b 1024 -> 16384
    //  27.3 -> 23.7 us, attn_output 16384 -> 3072 71 -> 67 us; fewer rows: mv_kernel's warps a row are faster)
    if (q6 && max_c == 1 && sms > 0 && max_n >= 8192) return 2;
    return max_c >= 2 && sms > 0 && max_n / 2 >= 8 * sms ? 2 : 1;
#endif
}

// mv_kernel for H jobs alike but for their offsets (a 3D matrix's heads: grid y = the head): head h's job is b0 with w,
// xq, xd and y moved h strides - one launch for every head where mv's take kMaxJobs a launch.  A row's arithmetic is
// mv_kernel's, line for line: the same bits.
template <int T, int NC, bool WIDE = false>
__global__ void __launch_bounds__(kThreads) mv_heads_kernel(const MvJob b0, size_t w_st, size_t xq_st, size_t xd_st,
                                                            size_t y_st) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    MvJob b = b0;
    b.w += (size_t) blockIdx.y * w_st;
    b.xq += (size_t) blockIdx.y * xq_st;
    b.xd += (size_t) blockIdx.y * xd_st;
    b.y += (size_t) blockIdx.y * y_st;
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= b.n) return;
    const uint8_t* w = b.w + (size_t) row * b.ld;
    const int nsb = b.k / 32;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int kb = lane; kb < nsb; kb += 32) {
        Sub s;
        if constexpr (WIDE) decode_q8_wide(w, kb, s);
        else decode<T>(w, kb, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) kb * 32);
                acc[c] = fmaf(b.xd[(size_t) c * nsb + kb], sub_dot<T, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = warp_sum(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

#if !defined(MAYA_USE_HIP)
// Q8_0 GEMVs with the activations in registers (mv_reg; MAYA_IQ_MV_REG=0: mv_kernel / mv_heads_kernel, as before).
// mv_kernel gives a row a warp, and every row's lanes read the activations again - each column's 32 int8 values and
// their scale for each of the lane's sub-blocks: as many load instructions as the weights take for one column, three
// more for every further one.  With the weights in the GPU's cache (hy4's dense matrices, read ahead behind its sums)
// those loads are what the kernel waits for: a window of four columns took twice a single column's time.  Here a lane
// reads its sub-blocks' activations once - every column's, kept in registers - and its warp takes R rows in turn (the
// job's rows over the grid's blocks, which the launch sizes to what the device runs at once).  A warp then waits on a
// row's own chain, so a sub-block's eight integer products are made side by side and added as a tree (the same
// integer), and the columns' sums over the lanes go level by level together (each column's own additions, in
// warp_sum's order).  A row's arithmetic is mv_kernel's otherwise - the same scales, products and order: the same bits.
// NS: sub-blocks a lane at most (rows of up to 1024 NS values)
template <int NC>
__device__ __forceinline__ void warp_sum_cols(float (&v)[NC]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = __shfl_xor_sync(0xffffffffu, v[c], o);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#if DS4_IQ_STRICT_FP
            v[c] = fadd_no_fma(v[c], t[c]);
#else
            v[c] += t[c];
#endif
        }
    }
}
// (bx of nbx: this block among the job's)
template <int NC, int NS>
__device__ __forceinline__ void mv_reg_body(const MvJob& b, int bx, int nbx) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = (int) blockDim.x >> 5;
    const int nsb = b.k / 32;
    const int R = (b.n + nw * nbx - 1) / (nw * nbx);
    int row = bx * nw * R + warp;
    if (row >= b.n) return;   // (a whole warp)
    int4 xa[NS][NC], xb[NS][NC];
    float xs[NS][NC];
#pragma unroll
    for (int q = 0; q < NS; ++q)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int kb = lane + 32 * q;
            const bool in = kb < nsb && c < b.ncol;
            const int4* xp = (const int4*) (b.xq + (size_t) (in ? c : 0) * b.k + (size_t) (in ? kb : 0) * 32);
            xa[q][c] = in ? xp[0] : make_int4(0, 0, 0, 0);
            xb[q][c] = in ? xp[1] : make_int4(0, 0, 0, 0);
            xs[q][c] = in ? b.xd[(size_t) c * nsb + kb] : 0.0f;
        }
    for (int i = 0; i < R && row < b.n; ++i, row += nw) {
        const uint8_t* w = b.w + (size_t) row * b.ld;
        uint32_t wr[NS][9], od[NS];
#pragma unroll
        for (int q = 0; q < NS; ++q) {   // (decode_q8_wide's 9 words a sub-block, the row's asked for together)
            const int kb = lane + 32 * q;
            const uint8_t* bp = w + (size_t) (kb < nsb ? kb : 0) * 34;
            od[q] = (uint32_t) ((uintptr_t) bp & 2u);
            const uint32_t* m = (const uint32_t*) (bp - od[q]);
#pragma unroll
            for (int t = 0; t < 9; ++t) wr[q][t] = kb < nsb ? m[t] : 0u;
        }
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            if (lane + 32 * q < nsb) {
                const float d = __half2float(__ushort_as_half((uint16_t) (od[q] ? wr[q][0] >> 16 : wr[q][0] & 0xffffu)));
                int qv[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) qv[t] = (int) (od[q] ? wr[q][t + 1] : (wr[q][t] >> 16) | (wr[q][t + 1] << 16));
                float dt[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {   // (sub_dot<kQ8_0>'s integer - its two chains' sum - and its scale)
                    const int4 a4 = xa[q][c], b4 = xb[q][c];
                    const int p0 = __dp4a(qv[0], a4.x, 0), p1 = __dp4a(qv[1], a4.y, 0), p2 = __dp4a(qv[2], a4.z, 0),
                              p3 = __dp4a(qv[3], a4.w, 0), p4 = __dp4a(qv[4], b4.x, 0), p5 = __dp4a(qv[5], b4.y, 0),
                              p6 = __dp4a(qv[6], b4.z, 0), p7 = __dp4a(qv[7], b4.w, 0);
                    dt[c] = fmul_no_fma(d, (float) (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))));
                }
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (c < b.ncol) acc[c] = fmaf(xs[q][c], dt[c], acc[c]);
            }
        }
        warp_sum_cols<NC>(acc);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) b.y[c * b.ycs + row] = b.alpha * acc[c] + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
    }
}
// (the jobs' blocks one after another along x - job j's are [S.b[j], S.b[j + 1]): a job's share by its rows, where a
//  grid row a job gave a matrix of 1536 rows and one of 192 the same blocks)
struct MvRegSplit {
    int b[kMaxJobs + 1];
};
template <int NC, int NS>
__global__ void __launch_bounds__(kThreads) mv_reg_kernel(const Jobs J, const MvRegSplit S) {
    pdl_wait();
    pdl_trigger();
    int j = 0;
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i) j += (int) blockIdx.x >= S.b[i] ? 1 : 0;
    MvJob b = J.j[0];
    int b0 = S.b[0], b1 = S.b[1];
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i)
        if (j == i) {
            b = J.j[i];
            b0 = S.b[i];
            b1 = S.b[i + 1];
        }
    mv_reg_body<NC, NS>(b, (int) blockIdx.x - b0, b1 - b0);
}
template <int NC, int NS>
__global__ void __launch_bounds__(kThreads) mv_heads_reg_kernel(const MvJob b0, size_t w_st, size_t xq_st, size_t xd_st,
                                                                size_t y_st) {
    pdl_wait();
    pdl_trigger();
    MvJob b = b0;
    b.w += (size_t) blockIdx.y * w_st;
    b.xq += (size_t) blockIdx.y * xq_st;
    b.xd += (size_t) blockIdx.y * xd_st;
    b.y += (size_t) blockIdx.y * y_st;
    mv_reg_body<NC, NS>(b, (int) blockIdx.x, (int) gridDim.x);
}
// Short-K Q8_0 register-resident GEMV: packs RW rows per warp (LPR = 32 / RW lanes/row) for k <= 32 * LPR
// (e.g. RW=4 for k<=256 like k_b/sh_down; RW=2 for k<=512 like v_b), eliminating 50-81% idle warp lanes.
template <int NC, int LPR>
__device__ __forceinline__ void warp_sum_cols_lpr(float (&v)[NC]) {
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) {
        float t[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) t[c] = __shfl_xor_sync(0xffffffffu, v[c], o);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#if DS4_IQ_STRICT_FP
            v[c] = fadd_no_fma(v[c], t[c]);
#else
            v[c] += t[c];
#endif
        }
    }
}
template <int NC, int RW>
__device__ __forceinline__ void mv_reg_short_body(const MvJob& b, int bx, int nbx) {
    constexpr int LPR = 32 / RW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = (int) blockDim.x >> 5;
    const int sub_r = lane / LPR, kb = lane & (LPR - 1);
    const int nsb = b.k / 32;
    const int rpb = nw * RW;
    const int R = (b.n + rpb * nbx - 1) / (rpb * nbx);
    int row_base = bx * rpb * R + warp * RW;
    if (row_base >= b.n) return;
    int4 xa[NC], xb[NC];
    float xs[NC];
    const bool live_k = kb < nsb;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const bool in = live_k && c < b.ncol;
        const int4* xp = (const int4*) (b.xq + (size_t) (in ? c : 0) * b.k + (size_t) (in ? kb : 0) * 32);
        xa[c] = in ? xp[0] : make_int4(0, 0, 0, 0);
        xb[c] = in ? xp[1] : make_int4(0, 0, 0, 0);
        xs[c] = in ? b.xd[(size_t) c * nsb + kb] : 0.0f;
    }
    for (int i = 0; i < R && row_base < b.n; ++i, row_base += rpb) {
        const int row = row_base + sub_r;
        const bool live = row < b.n && live_k;
        const uint8_t* bp = b.w + (size_t) (row < b.n ? row : 0) * b.ld + (size_t) (live_k ? kb : 0) * 34;
        const uint32_t od = (uint32_t) ((uintptr_t) bp & 2u);
        const uint32_t* m = (const uint32_t*) (bp - od);
        uint32_t wr[9];
#pragma unroll
        for (int t = 0; t < 9; ++t) wr[t] = live ? m[t] : 0u;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        if (live) {
            const float d = __half2float(__ushort_as_half((uint16_t) (od ? wr[0] >> 16 : wr[0] & 0xffffu)));
            int qv[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) qv[t] = (int) (od ? wr[t + 1] : (wr[t] >> 16) | (wr[t + 1] << 16));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c < b.ncol) {
                    const int4 a4 = xa[c], b4 = xb[c];
                    const int p0 = __dp4a(qv[0], a4.x, 0), p1 = __dp4a(qv[1], a4.y, 0), p2 = __dp4a(qv[2], a4.z, 0),
                              p3 = __dp4a(qv[3], a4.w, 0), p4 = __dp4a(qv[4], b4.x, 0), p5 = __dp4a(qv[5], b4.y, 0),
                              p6 = __dp4a(qv[6], b4.z, 0), p7 = __dp4a(qv[7], b4.w, 0);
                    acc[c] = fmaf(xs[c], fmul_no_fma(d, (float) (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)))),
                                  acc[c]);
                }
            }
        }
        warp_sum_cols_lpr<NC, LPR>(acc);
        if (kb == 0 && row < b.n) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) b.y[c * b.ycs + row] = b.alpha * acc[c] + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
    }
}
template <int NC, int RW>
__global__ void __launch_bounds__(kThreads) mv_reg_short_kernel(const Jobs J, const MvRegSplit S) {
    pdl_wait();
    pdl_trigger();
    int j = 0;
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i) j += (int) blockIdx.x >= S.b[i] ? 1 : 0;
    MvJob b = J.j[0];
    int b0 = S.b[0], b1 = S.b[1];
#pragma unroll
    for (int i = 1; i < kMaxJobs; ++i)
        if (j == i) {
            b = J.j[i];
            b0 = S.b[i];
            b1 = S.b[i + 1];
        }
    mv_reg_short_body<NC, RW>(b, (int) blockIdx.x - b0, b1 - b0);
}
template <int NC, int RW>
__global__ void __launch_bounds__(kThreads) mv_heads_reg_short_kernel(const MvJob b0, size_t w_st, size_t xq_st,
                                                                      size_t xd_st, size_t y_st) {
    pdl_wait();
    pdl_trigger();
    MvJob b = b0;
    b.w += (size_t) blockIdx.y * w_st;
    b.xq += (size_t) blockIdx.y * xq_st;
    b.xd += (size_t) blockIdx.y * xd_st;
    b.y += (size_t) blockIdx.y * y_st;
    mv_reg_short_body<NC, RW>(b, (int) blockIdx.x, (int) gridDim.x);
}
#endif

// mv_heads_kernel with RW short rows a warp, 32 / RW lanes a row - for heads whose rows are at most 32 / RW sub-blocks
// (Hy4's attention k_b: 6, v_b: 16), where mv_heads_kernel leaves the lanes past a row's end idle at 0.0f and a warp
// does one row's few loads at a time.  Each live lane keeps its one sub-block (the same decode, sub_dot and fmaf onto
// +0.0f as mv_heads_kernel's lane), and lanes_sum<RW> is warp_sum's tree without its first RW > 1 steps, which there
// only add the idle lanes' +0.0f (the sums never hold -0.0f: an fmaf onto +0.0f and adds of such values can't make
// one): every output the same bits.  Only Q6_K and Q8_0 (the types Hy4's heads take), n % RW == 0.
template <int T>
constexpr bool kMvRows = T == kQ6_K || T == kQ8_0 || T == kQ4_K;
template <int T, int NC, int RW, bool U6 = false>
__global__ void __launch_bounds__(kThreads) mv_heads_rows_kernel(const MvJob b0, size_t w_st, size_t xq_st,
                                                                size_t xd_st, size_t y_st) {
    pdl_wait();
    pdl_trigger();
    MvJob b = b0;
    b.w += (size_t) blockIdx.y * w_st;
    b.xq += (size_t) blockIdx.y * xq_st;
    b.xd += (size_t) blockIdx.y * xd_st;
    b.y += (size_t) blockIdx.y * y_st;
    constexpr int LPR = 32 / RW;
    const int warp = threadIdx.x >> 5, lane32 = threadIdx.x & 31, lane = lane32 % LPR;
    const int row = (blockIdx.x * kWarps + warp) * RW + lane32 / LPR;
    const int nsb = b.k / 32;
    if constexpr ((T == kQ6_K || T == kQ8_0) && NC >= 2 && NC <= kWarps && RW >= 2) {
        // Cooperative 1-barrier LDS staging of activations (+ q6k_neg32_sum16 for Q6_K) overlapped with weight decode:
        // cuts L1/L2 activation reads and Q6_K neg32_sum16 ops by 16x-32x per block with bit-identical results.
        __shared__ int4 s_xa[NC][LPR];
        __shared__ int4 s_xb[NC][LPR];
        __shared__ float s_xd[NC][LPR];
        __shared__ int s_nlo[T == kQ6_K ? NC : 1][T == kQ6_K ? LPR : 1];
        __shared__ int s_nhi[T == kQ6_K ? NC : 1][T == kQ6_K ? LPR : 1];
        if (warp < b.ncol && lane32 < nsb) {
            const int4* xp = (const int4*) (b.xq + (size_t) warp * b.k + (size_t) lane32 * 32);
            const int4 xa = xp[0], xb = xp[1];
            s_xa[warp][lane32] = xa;
            s_xb[warp][lane32] = xb;
            s_xd[warp][lane32] = b.xd[(size_t) warp * nsb + lane32];
            if constexpr (T == kQ6_K) {
                s_nlo[warp][lane32] = q6k_neg32_sum16(xa);
                s_nhi[warp][lane32] = q6k_neg32_sum16(xb);
            }
        }
        Sub s;
        const bool active = row < b.n && lane < nsb;
        if (active) {
            const uint8_t* w = b.w + (size_t) row * b.ld;
            if constexpr (T == kQ6_K) decode_q6k_u6(w, lane, s);
            else decode<T>(w, lane, nullptr, s);
        }
        __syncthreads();
        if (row >= b.n) return;
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        if (active) {
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < b.ncol) {
                    const int4 xa = s_xa[c][lane], xb = s_xb[c][lane];
                    const float xd = s_xd[c][lane];
                    if constexpr (T == kQ6_K)
                        acc[c] = fmaf(xd, sub_dot_q6k_u6(s, xa, xb, s_nlo[c][lane], s_nhi[c][lane]), acc[c]);
                    else
                        acc[c] = fmaf(xd, sub_dot<T, kMinMV>(s, xa, xb), acc[c]);
                }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const float v = lanes_sum<RW>(acc[c]);
                if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
            }
        return;
    }
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    if constexpr (Ty<T>::TAB > 0) {
        load_tab<T>(tab);
        __syncthreads();
    }
    if (row >= b.n) return;   // (a whole warp: n % RW == 0)
    const uint8_t* w = b.w + (size_t) row * b.ld;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    if (lane < nsb) {   // (one sub-block a lane: nsb <= LPR)
        Sub s;
        if constexpr (U6 && T == kQ6_K) decode_q6k_u6(w, lane, s);
        else if constexpr (U6 && T == kQ8_0) decode_q8_wide(w, lane, s);
        else decode<T>(w, lane, tab, s);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < b.ncol) {
                const int4* xp = (const int4*) (b.xq + (size_t) c * b.k + (size_t) lane * 32);
                if constexpr (U6 && T == kQ6_K)
                    acc[c] = fmaf(b.xd[(size_t) c * nsb + lane],
                                  sub_dot_q6k_u6(s, xp[0], xp[1], q6k_neg32_sum16(xp[0]), q6k_neg32_sum16(xp[1])),
                                  acc[c]);
                else
                    acc[c] = fmaf(b.xd[(size_t) c * nsb + lane], sub_dot<T, kMinMV>(s, xp[0], xp[1]), acc[c]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < b.ncol) {
            const float v = lanes_sum<RW>(acc[c]);
            if (lane == 0) b.y[c * b.ycs + row] = b.alpha * v + (b.bias != nullptr ? b.bias[row] : 0.0f);
        }
}

// ---------------------------------------------------------------- the prompt sets' light experts
// A set's experts of a few rows (<= kLightRows: a prompt of a few hundred tokens spreads ~10 over most of 384 experts)
// in the token kernels' form: each weight sub-block decoded once and dotted with every row's int8 input (rounded per 32
// values as the token path rounds them) - the weights read once at the memory's speed, where a 64-row GEMM tile did 64
// rows' work for them.  Each expert by its own rows: the light kernels take the experts of <= kLightRows rows, the tiles
// the others (SetArgs::skip_le: they skip the light ones) - every expert's sums in one fixed order whatever the set.
// Expert e's row i is input row e kLightRows + i of the scratch, output (local) row bounds[e] - row0 + i.
constexpr int kLightRows = 16;
constexpr int kLightMaxExp = 512;   // a set's experts at most (the scratch: kLightMaxExp kLightRows rows)

// grid (k / 32 / 8, n_exp kLightRows): the light experts' rows of k values (gate / up: F32 x[idx[lr]]; down: F16 h[lr],
// ldx apart) -> int8 q[e kLightRows + i][k], scales d[..][k / 32]
__global__ void __launch_bounds__(kThreads) light_q8_kernel(const float* __restrict__ xf, const uint16_t* __restrict__ xh,
                                                           const int* __restrict__ idx, int ldx, int k,
                                                           const int* __restrict__ bounds, int row0, int max_rows,
                                                           int8_t* __restrict__ q, float* __restrict__ d,
                                                           const int* __restrict__ active_e = nullptr) {
    pdl_wait();
    pdl_trigger();
    const int e_idx = (int) (blockIdx.y / kLightRows), i = (int) (blockIdx.y % kLightRows);
    const int e = active_e != nullptr ? active_e[e_idx] : e_idx;
    const int rows = bounds[e + 1] - bounds[e];
    const int b = blockIdx.x * kWarps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= rows || rows > max_rows || b * 32 >= k) return;
    const int lr = bounds[e] - row0 + i;
    const size_t at = (size_t) b * 32 + lane, qr = (size_t) e * kLightRows + (size_t) i;
    const float v = xf != nullptr ? xf[(size_t) idx[lr] * ldx + at] : __half2float(__ushort_as_half(xh[(size_t) lr * ldx + at]));
    float am = fabsf(v);
#if defined(MAYA_USE_HIP) && (defined(__gfx90a__) || defined(__gfx906__))
    am = fmaxf(am, hip_xor16(am));
    am = fmaxf(am, hip_xor8(am));
    am = fmaxf(am, hip_xor4(am));
    am = fmaxf(am, hip_xor2(am));
    am = fmaxf(am, hip_xor1(am));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
#endif
    const float sc = am / 127.0f;   // (ds4_gguf.cu's q8_quant: the same operations)
    q[qr * k + at] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[qr * (k / 32) + b] = sc;
}

// grid (n_ff / 8 or n_embd / 8, n_exp): a light expert's rows, a warp a row of the weights (gate and up, or down), every
// row of the expert a pass -> h16 (the F16 swiglu) or y.  PS: the persistent grid (as the token kernels'), an item the
// full grid's block (bx, expert)
template <int T, int NE, bool GATE_UP, int EPI = 0, bool PS = false, bool SH_X = false>
__global__ void __launch_bounds__(kThreads) light_kernel(const SetArgs a, const int8_t* __restrict__ xq,
                                                          const float* __restrict__ xd,
                                                          const int* __restrict__ active_e = nullptr) {
    pdl_wait();
    pdl_trigger();
    constexpr bool TWO = GATE_UP && kBoth<EPI>;   // (gate and up in this pass; EPI 2 / 3: one of them, as w0)
    constexpr bool CT = kCodes<T, PS>;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    const int K = GATE_UP ? a.n_embd : a.n_ff, N = GATE_UP ? a.n_ff : a.n_embd, nsb = K / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t rb = row_bytes_t<T>(K);
    const int nbx = PS ? (N + kWarps - 1) / kWarps : 1;
    const int items = PS ? a.n_exp * nbx : 1;
    bool loaded = false;
    for (int it = PS ? (int) blockIdx.x : 0; it < items; it += PS ? (int) gridDim.x : 1) {
        const int e = PS ? it / nbx : (active_e != nullptr ? active_e[blockIdx.y] : (int) blockIdx.y);
        const int bx = PS ? it % nbx : (int) blockIdx.x;
        const int lo = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
        if (ne <= 0 || ne > NE) continue;   // (uniform: the tiles take an expert of more rows)
        if (!loaded) {   // (the codebook once a block: the only barrier, at the first live item - every warp is there)
            load_tab_k<T, CT>(tab);
            __syncthreads();
            loaded = true;
        }
        const int row = bx * kWarps + warp;
        const bool live = row < N;
        if constexpr (!SH_X) {
            if (!live) continue;   // (a warp's)
        }
        const uint8_t* blob = a.wbase + (size_t) e * a.stride;
        const uint8_t* w0 = blob + a.tr[GATE_UP ? kRole0<EPI> : 2] + (size_t) (live ? row : 0) * rb;
        const uint8_t* w1 = blob + a.tr[1] + (size_t) (live ? row : 0) * rb;
        const size_t q0 = (size_t) e * kLightRows;
        float a0[NE], a1[NE];
#pragma unroll
        for (int i = 0; i < NE; ++i) a0[i] = a1[i] = 0.0f;
        if constexpr (SH_X && !PS) {
            // Cooperative LDS staging of xq/xd across all kWarps=8 warps per 32-subblock chunk:
            // eliminates 7/8 of redundant activation loads while overlapping weight decode before __syncthreads().
            __shared__ int4 s_xa[NE][32];
            __shared__ int4 s_xb[NE][32];
            __shared__ float s_xd[NE][32];
            for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
                const int kb = kb0 + lane;
                if (kb0 > 0) __syncthreads();
                if (kb < nsb) {
                    for (int i = warp; i < ne; i += kWarps) {
                        const int4* xp = (const int4*) (xq + (q0 + i) * K + (size_t) kb * 32);
                        s_xa[i][lane] = xp[0];
                        s_xb[i][lane] = xp[1];
                        s_xd[i][lane] = xd[(q0 + i) * nsb + kb];
                    }
                }
                Sub s0, s1;
                if (live && kb < nsb) {
                    decode<T, CT>(w0, kb, tab, s0);
                    if (TWO) decode<T, CT>(w1, kb, tab, s1);
                }
                __syncthreads();
                if (live && kb < nsb) {
#pragma unroll
                    for (int i = 0; i < NE; ++i)
                        if (i < ne) {
                            const int4 xa = s_xa[i][lane], xb = s_xb[i][lane];
                            const float dx = s_xd[i][lane];
                            a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                            if (TWO) a1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), a1[i]);
                        }
                }
            }
        } else {
        for (int kb = lane; kb < nsb; kb += 32) {
            Sub s0, s1;
            decode<T, CT>(w0, kb, tab, s0);
            if (TWO) decode<T, CT>(w1, kb, tab, s1);
#pragma unroll
            for (int i = 0; i < NE; ++i)
                if (i < ne) {
                    const int4* xp = (const int4*) (xq + (q0 + i) * K + (size_t) kb * 32);
                    const int4 xa = xp[0], xb = xp[1];
                    const float dx = xd[(q0 + i) * nsb + kb];
                    a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                    if (TWO) a1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), a1[i]);
                }
        }
        }
        if (live) {
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v0 = warp_sum(a0[i]);
                const float v1 = TWO ? warp_sum(a1[i]) : 0.0f;
                if (lane == 0) {
                    const size_t lr = (size_t) (lo + i);
                    if constexpr (!GATE_UP) a.y[lr * a.ldo + row] = v0;
                    else if constexpr (TWO) a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(act_out<EPI>(v0, v1, a.limit)));
                    else if constexpr (EPI == 2) a.graw[lr * a.n_ff + row] = v0;
                    else a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(act_split(a.graw[lr * a.n_ff + row], v0, a.limit, a.act)));
                }
            }
        }
    }
}

// 16 lanes/row (2 rows/warp = 16 rows/block) light_kernel for K where (nsb & 31) == 16 (e.g. K=1536 -> 48 sub-blocks,
// where 32 lanes/row wastes 50% of every warp on the final pass). Keeps a0 (even-16 sub-blocks) and a1 (odd-16
// sub-blocks) separately so lanes_sum<2>(a0 + a1) reproduces the exact 32-lane warp_sum reduction tree bit for bit,
// while cooperatively staging xq/xd in LDS across all 16 rows/block (half the LDS and 2x fewer blocks).
template <int T, int NE, bool GATE_UP, int EPI = 0>
__global__ void __launch_bounds__(kThreads) light_lpr16_kernel(const SetArgs a, const int8_t* __restrict__ xq,
                                                                const float* __restrict__ xd,
                                                                const int* __restrict__ active_e) {
    pdl_wait();
    pdl_trigger();
    constexpr bool TWO = GATE_UP && kBoth<EPI>;
    constexpr bool CT = kCodes<T, false>;
    __shared__ __align__(16) uint32_t tab[kTabW<T, CT>];
    __shared__ int4 s_xa[NE][16];
    __shared__ int4 s_xb[NE][16];
    __shared__ float s_xd[NE][16];
    const int K = GATE_UP ? a.n_embd : a.n_ff, N = GATE_UP ? a.n_ff : a.n_embd, nsb = K / 32;
    const int e = active_e != nullptr ? active_e[blockIdx.y] : (int) blockIdx.y;
    const int lo = a.bounds[e] - a.row0, ne = a.bounds[e + 1] - a.bounds[e];
    if (ne <= 0 || ne > NE) return;
    load_tab_k<T, CT>(tab);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane32 = threadIdx.x & 31;
    const int half = lane32 >> 4, lane = lane32 & 15;
    const int half_id = (warp << 1) | half;   // 0..15 across the 256-thread block
    const int row = ((int) blockIdx.x * kWarps + warp) * 2 + half;
    const bool live = row < N;
    const size_t rb = row_bytes_t<T>(K);
    const uint8_t* blob = a.wbase + (size_t) e * a.stride;
    const uint8_t* w0 = blob + a.tr[GATE_UP ? kRole0<EPI> : 2] + (size_t) (live ? row : 0) * rb;
    const uint8_t* w1 = blob + a.tr[1] + (size_t) (live ? row : 0) * rb;
    const size_t q0 = (size_t) e * kLightRows;
    float a0[NE], a1[NE], b0[NE], b1[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) a0[i] = a1[i] = b0[i] = b1[i] = 0.0f;
    for (int kb0 = 0; kb0 < nsb; kb0 += 32) {
        // Phase 0: sub-blocks [kb0, kb0 + 16) -> a0 / b0
        if (kb0 > 0) __syncthreads();
        {
            const int kb = kb0 + lane;
            if (kb < nsb) {
                if (half_id < ne) {
                    const int4* xp = (const int4*) (xq + (q0 + half_id) * K + (size_t) kb * 32);
                    s_xa[half_id][lane] = xp[0];
                    s_xb[half_id][lane] = xp[1];
                    s_xd[half_id][lane] = xd[(q0 + half_id) * nsb + kb];
                }
            }
            Sub s0, s1;
            if (live && kb < nsb) {
                decode<T, CT>(w0, kb, tab, s0);
                if (TWO) decode<T, CT>(w1, kb, tab, s1);
            }
            __syncthreads();
            if (live && kb < nsb) {
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4 xa = s_xa[i][lane], xb = s_xb[i][lane];
                        const float dx = s_xd[i][lane];
                        a0[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a0[i]);
                        if (TWO) b0[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), b0[i]);
                    }
            }
        }
        // Phase 1: sub-blocks [kb0 + 16, kb0 + 32) -> a1 / b1
        if (kb0 + 16 < nsb) {
            __syncthreads();
            const int kb = kb0 + 16 + lane;
            if (kb < nsb) {
                if (half_id < ne) {
                    const int4* xp = (const int4*) (xq + (q0 + half_id) * K + (size_t) kb * 32);
                    s_xa[half_id][lane] = xp[0];
                    s_xb[half_id][lane] = xp[1];
                    s_xd[half_id][lane] = xd[(q0 + half_id) * nsb + kb];
                }
            }
            Sub s0, s1;
            if (live && kb < nsb) {
                decode<T, CT>(w0, kb, tab, s0);
                if (TWO) decode<T, CT>(w1, kb, tab, s1);
            }
            __syncthreads();
            if (live && kb < nsb) {
#pragma unroll
                for (int i = 0; i < NE; ++i)
                    if (i < ne) {
                        const int4 xa = s_xa[i][lane], xb = s_xb[i][lane];
                        const float dx = s_xd[i][lane];
                        a1[i] = fmaf(dx, sub_dot<T>(s0, xa, xb), a1[i]);
                        if (TWO) b1[i] = fmaf(dx, sub_dot<T>(s1, xa, xb), b1[i]);
                    }
            }
        }
    }
    if (live) {
#pragma unroll
        for (int i = 0; i < NE; ++i)
            if (i < ne) {
                const float v0 = lanes_sum<2>(a0[i] + a1[i]);
                const float v1 = TWO ? lanes_sum<2>(b0[i] + b1[i]) : 0.0f;
                if (lane == 0) {
                    const size_t lr = (size_t) (lo + i);
                    if constexpr (!GATE_UP) a.y[lr * a.ldo + row] = v0;
                    else if constexpr (TWO) a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(act_out<EPI>(v0, v1, a.limit)));
                    else if constexpr (EPI == 2) a.graw[lr * a.n_ff + row] = v0;
                    else a.h[lr * a.ldo + row] = __half_as_ushort(__float2half_rn(act_split(a.graw[lr * a.n_ff + row], v0, a.limit, a.act)));
                }
            }
    }
}

// (tests: decode_values) each sub-block of n rows decoded as the token kernels (decode: the codes times their scales,
// sub_dot's roundings) and as the tiles' loader (deq8) read it
// (CT: IQ1_M's codes through the persistent kernels' code table, the tiles' values through the grid as theirs)
template <int T, bool CT = false>
__global__ void __launch_bounds__(kThreads) values_kernel(const uint8_t* __restrict__ w, int k, int n, float* sub,
                                                           float* tile) {
    pdl_wait();
    pdl_trigger();
    __shared__ __align__(16) uint32_t tab[kTabW<T, false>];
    __shared__ __align__(16) uint32_t ctab[CT ? kTabW<T, true> : 1];
    load_tab<T>(tab);
    if constexpr (CT) load_tab_k<T, true>(ctab);
    __syncthreads();
    const int nsb = k / 32;
    const size_t rb = row_bytes_t<T>(k);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * nsb; i += gridDim.x * blockDim.x) {
        const int r = i / nsb, kb = i % nsb;
        const uint8_t* row = w + (size_t) r * rb;
        float* o = sub + (size_t) r * k + (size_t) kb * 32;
        Sub s;
        decode<T, CT>(row, kb, CT ? ctab : tab, s);
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int at = 4 * t + j, q = (int) (int8_t) (uint8_t) ((uint32_t) s.q[t] >> (8 * j));
                float v = __fmul_rn(s.d, (float) ((at < 16 ? s.s0 : s.s1) * q));
                if constexpr (Ty<T>::MIN) v = __fsub_rn(v, at < 16 ? s.m0 : s.m1);
                o[at] = v;
            }
        float w8[8];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            deq8<T>(row, kb, p, tab, w8);
#pragma unroll
            for (int j = 0; j < 8; ++j) tile[(size_t) r * k + (size_t) kb * 32 + 8 * p + j] = w8[j];
        }
    }
}

// as ds4_gguf.cu's: sm_70 and later (AMD: RDNA 3 / 4), MAYA_DS4_NO_TC=1 keeps the F32 kernel - per device (the GPUs
// of a run need not be of one generation: one before sm_70 beside newer ones keeps its F32 kernel)
bool tc_ok() {
#if defined(MAYA_USE_HIP) && !MAYA_HAS_WMMA
    return false;
#else
    static const bool off = [] {
        const char* v = std::getenv("MAYA_DS4_NO_TC");
        return v != nullptr && v[0] == '1';
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
#if defined(MAYA_USE_HIP)
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
#else
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7;
#endif
        k = ok ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
#endif
}

// ---------------------------------------------------------------- dispatch
// F(T) for the type t at run time; false when it is not one of these
#define DS4_IQ_SWITCH(t, F)          \
    switch (t) {                     \
        case kIQ2_XXS: F(kIQ2_XXS); break; \
        case kIQ2_XS: F(kIQ2_XS); break;   \
        case kQ5_K: F(kQ5_K); break;       \
        case kIQ2_S: F(kIQ2_S); break;     \
        case kIQ3_XXS: F(kIQ3_XXS); break; \
        case kIQ3_S: F(kIQ3_S); break;     \
        case kIQ4_XS: F(kIQ4_XS); break;   \
        case kQ4_K: F(kQ4_K); break;       \
        case kQ2_K: F(kQ2_K); break;       \
        case kQ3_K: F(kQ3_K); break;       \
        case kIQ1_S: F(kIQ1_S); break;     \
        case kIQ1_M: F(kIQ1_M); break;     \
        case kIQ4_NL: F(kIQ4_NL); break;   \
        case kQ4_0: F(kQ4_0); break;       \
        default: return false;       \
    }
// ... and the dense matrices' types beside them (the GEMVs, the FP16 rows, decode_values)
#define DS4_IQ_SWITCH_MV(t, F)             \
    switch (t) {                           \
        case kQ6_K: F(kQ6_K); break;       \
        case kQ8_0: F(kQ8_0); break;       \
        default: DS4_IQ_SWITCH(t, F)       \
    }
// ... and the experts' roles with the clamped SwiGLU (kActSwiglu), which also take Q6_K and Q8_0: the Q4_K_M quants'
// recipe gives Q6_K to some layers' down, and maya-hy4 rounds Hy4-flash's BF16 MTP experts to Q8_0 (expert_supported)
#define DS4_IQ_SWITCH_EXP(t, F)            \
    switch (t) {                           \
        case kQ6_K: F(kQ6_K); break;       \
        case kQ8_0: F(kQ8_0); break;       \
        default: DS4_IQ_SWITCH(t, F)       \
    }

// IQ1's token / window kernels: RP rows passes a block (1 or 4), AH the loads a step ahead - measured per platform
// (ds4_gguf_test --bench-q), the defaults below; DS4_IQ_RP=1|4 and DS4_IQ_AHEAD=0|1 choose (the same sums either way)
struct Iq1Var {
    int rp;
    int ah;   // -1: the type's default (kAhead)
};
// the early loads by default: IQ1_M on AMD (a Radeon 8065S, 6 experts' gate / up: 200 -> 150 us); IQ1_S there and both
// on the V100 gain nothing from them
#if defined(MAYA_USE_HIP)
template <int T>
constexpr bool kAhead = T == kIQ1_M;
#else
template <int T>
constexpr bool kAhead = false;
#endif
const Iq1Var& iq1_var() {
    static const Iq1Var v = [] {
        Iq1Var r{1, -1};
        if (const char* e = std::getenv("DS4_IQ_RP")) r.rp = std::atoi(e) == 4 ? 4 : 1;
        if (const char* e = std::getenv("DS4_IQ_AHEAD")) r.ah = std::atoi(e) != 0 ? 1 : 0;
        return r;
    }();
    return v;
}

// the persistent grids (kPersist): DS4_IQ_PERSIST (MAYA_DS4_IQ_PERSIST): 0 off, 1 on,
// unset: on for a device of compute capability 8.0 and up (measured about 2% slower on a V100); set_persist over it (tests)
std::atomic<int> g_persist_set{-1};
#if DS4_IQ_PERSIST_BUILD
int persist_env() {   // -1: not set, -2: auto (per-device integrated / CU count)
    static const int v = [] {
        const char* e = std::getenv("MAYA_DS4_IQ_PERSIST");
        if (e == nullptr) e = std::getenv("DS4_IQ_PERSIST");
        if (e == nullptr) return -1;
        if (std::strcmp(e, "auto") == 0) return -2;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}
bool persist_dev_auto() {
    static std::atomic<signed char> known[64];   // 0: not asked yet, 1: off, 2: on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int integ = 0, sms = 0;
        (void) cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
#if defined(MAYA_USE_HIP)
        sms = dev_effective_cus(dev);
#else
        (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
#endif
        v = (integ != 0 || (sms > 0 && sms <= 60)) ? 2 : 1;
        known[dev].store((signed char) v, std::memory_order_relaxed);
    }
    return v == 2;
}
// the current device's default: compute capability 8.0+ on CUDA; per-device integrated/small-CU auto on HIP
bool persist_dev_default() {
#if defined(MAYA_USE_HIP)
    return persist_dev_auto();
#else
    static std::atomic<signed char> known[64];   // 0: not asked yet, 1: off, 2: on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        v = major >= 8 ? 2 : 1;
        known[dev].store((signed char) v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}
#endif
// the token kernels' persistent form: their plain variant (RP 1, no early loads - DS4_IQ_RP=4 / DS4_IQ_AHEAD=1 keep
// the full grid's variants they ask for)
template <int T>
bool persist_plain() {
    if (!persist_on()) return false;   // (kPersist's types only)
    if constexpr (T == kIQ1_S || T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        return v.rp != 4 && !(v.ah >= 0 ? v.ah != 0 : kAhead<T>);
    }
    return true;
}
#if DS4_IQ_PERSIST_BUILD
// a persistent grid of kernel K for `items` work items: the blocks the current device holds at once (its SMs times
// K's occupancy, asked once a device), at most one an item
template <auto K>
unsigned persist_blocks(long long items) {
    static std::atomic<int> known[64];   // 0: not asked yet, -1: not known (a block an item), else the blocks
    int dev = 0, v = -1;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int sms = 0, per = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, K, kThreads, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                sms = per = 0;
            }
            v = sms > 0 && per > 0 ? sms * per : -1;
            known[dev].store(v, std::memory_order_relaxed);
        }
    }
    return (unsigned) std::max<long long>(1, v > 0 ? std::min<long long>(items, v) : items);
}
#endif

// (the down's rows of at most 8 sub-blocks - a member's block of the width: 4 rows a warp, each on 8 lanes, where 2
//  rows a warp left half the lanes idle and twice the blocks.  A row's lanes and their sum's order are the same - the
//  idle lanes added +0.0 - so the bits are.  MAYA_IQ_DN_RW4=0: 2 rows a warp, as before)
static bool dn_rw4() {
    static const bool on = !(std::getenv("MAYA_IQ_DN_RW4") && std::getenv("MAYA_IQ_DN_RW4")[0] == '0');
    return on;
}
// grid.x: the blocks of one pass (n / (kWarps RW))
// (gate_up_kernel's PAIR form for the token windows' experts - MAYA_IQ_GU_PAIR=0: a row a warp, as before)
static bool gu_pair() {
    static const bool on = !(std::getenv("MAYA_IQ_GU_PAIR") && std::getenv("MAYA_IQ_GU_PAIR")[0] == '0');
    return on;
}
// (down_kernel's PAIR form for the token windows' experts - default on on HIP with MAYA_IQ_DN_PAIR=0 off-switch; opt-in elsewhere)
static bool dn_pair() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_IQ_DN_PAIR");
#if defined(MAYA_USE_HIP)
        if (v == nullptr || v[0] == '\0') return true;
#endif
        return parse_dn_pair_env(v);
    }();
    return on;
}
// IQ2_XXS / IQ3_XXS expert GEMVs: next sub-block's raw words loaded a step ahead (same decode, same bits).
static bool eh_pf() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_IQ_EH_PF");
        if (e && *e) return std::atoi(e) != 0;
        return dev_is_gfx90a();
    }();
    return on;
}
// IQ2_XXS / IQ3_XXS token experts: the block's activations staged once in shared memory (same bits).
static bool ex_shx() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_IQ_EX_SHX");
        if (e && *e) return std::atoi(e) != 0;
        return dev_is_gfx90a();
    }();
    return on;
}
static bool ex_nlds() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_IQ_SHX_NOLDS");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return dev_is_gfx90a();   // default on for NE=1 plan token experts on gfx90a
    }();
    return on;
}
template <int T, int NE, int EPI = 0>
void launch_gu(const Args& a, dim3 grid, cudaStream_t s) {
    if constexpr ((T == kIQ2_XXS || T == kIQ3_XXS) && EPI == 0) {
        if (NE == 1 && a.grp_ptr == nullptr && ex_nlds()) {
            const bool pair = gu_pair() && grid.x % 2 == 0 && a.n_embd / 32 >= 32;
            const bool pf = eh_pf();
#define GN_(RW_, PR_, GG_)                                                                                          \
    do {                                                                                                            \
        if (pf) pdl_launch(gate_up_nlds_kernel<T, true, RW_, EPI, PR_>, GG_, kThreads, 0, s, a, (int) (GG_).y);       \
        else pdl_launch(gate_up_nlds_kernel<T, false, RW_, EPI, PR_>, GG_, kThreads, 0, s, a, (int) (GG_).y);        \
    } while (0)
            if (pair) { const dim3 g(grid.x / 2, grid.y, grid.z); GN_(2, true, g); }
            else { const dim3 g = grid; GN_(kGuRW, false, g); }
#undef GN_
            return;
        }
        if (NE <= 8 && ex_shx()) {
            const bool pair = (T == kIQ2_XXS || (T == kIQ3_XXS && NE == 1)) && gu_pair() && grid.x % 2 == 0 &&
                              a.n_embd / 32 >= 32;
            const bool pf = eh_pf();
#define GUS_(RW_, PR_)                                                                                              \
    do {                                                                                                            \
        if (pf)                                                                                                     \
            pdl_launch(gate_up_shx_kernel<T, NE, true, RW_, EPI, PR_>, g, kThreads, 0, s, a, (int) g.y);            \
        else                                                                                                        \
            pdl_launch(gate_up_shx_kernel<T, NE, false, RW_, EPI, PR_>, g, kThreads, 0, s, a, (int) g.y);           \
    } while (0)
            if (pair) {
                const dim3 g(grid.x / 2, grid.y, grid.z);
                GUS_(2, true);
            } else {
                const dim3 g = grid;
                GUS_(kGuRW, false);
            }
#undef GUS_
            return;
        }
    }
#if DS4_IQ_PERSIST_BUILD
    if constexpr (kPersist<T, EPI>)
        if (persist_plain<T>()) {   // (an item a block (x, group) of the grid below)
            constexpr auto K = gate_up_kernel<T, NE, 1, false, kGuRW, EPI, true>;
            pdl_launch(K, persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s, a, (int) grid.y);
            return;
        }
#endif
    if constexpr (T == kIQ1_S || T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        const bool rp = v.rp == 4 && grid.x % 4 == 0, ah = v.ah >= 0 ? v.ah != 0 : kAhead<T>;
        const dim3 g4(grid.x / 4, grid.y, grid.z);
        const int ng = (int) grid.y;
        if (rp && ah) { pdl_launch(gate_up_kernel<T, NE, 4, true, kGuRW, EPI>, g4, kThreads, 0, s, a, ng); return; }
        if (rp) { pdl_launch(gate_up_kernel<T, NE, 4, false, kGuRW, EPI>, g4, kThreads, 0, s, a, ng); return; }
        if (ah) { pdl_launch(gate_up_kernel<T, NE, 1, true, kGuRW, EPI>, grid, kThreads, 0, s, a, ng); return; }
    }
    // (PAIR: 2 rows a warp, RW 1's bits - eliminates 50% idle-lane tail when nsb is not a multiple of 32, e.g. 48)
    if constexpr ((T == kIQ2_XXS || T == kQ4_0 || (T == kIQ3_XXS && NE == 1)) && EPI == 0 && kGuRW == 1) {
        const bool pair = gu_pair() && grid.x % 2 == 0 && a.n_embd / 32 >= 32 &&
                          (T != kQ4_0 || (a.n_embd / 32) % 32 != 0 || NE <= 4);
        if (pair) {
            if constexpr (T == kIQ2_XXS || T == kIQ3_XXS)
                if (eh_pf()) {
                    pdl_launch(gate_up_kernel<T, NE, 1, true, 2, EPI, false, true>, dim3(grid.x / 2, grid.y), kThreads, 0,
                               s, a, (int) grid.y);
                    return;
                }
            pdl_launch(gate_up_kernel<T, NE, 1, false, 2, EPI, false, true>, dim3(grid.x / 2, grid.y), kThreads, 0, s, a,
                       (int) grid.y);
            return;
        }
    }
    if constexpr (T == kIQ2_XXS || T == kIQ3_XXS)
        if (eh_pf()) {
            pdl_launch(gate_up_kernel<T, NE, 1, true, kGuRW, EPI>, grid, kThreads, 0, s, a, (int) grid.y);
            return;
        }
    pdl_launch(gate_up_kernel<T, NE, 1, false, kGuRW, EPI>, grid, kThreads, 0, s, a, (int) grid.y);
}
template <int T, int NE>
void launch_dn(const Args& a, dim3 grid, cudaStream_t s) {
    if constexpr (T == kQ4_0 && NE >= 1 && NE <= 8) {
        static const bool dn_shortk = !(std::getenv("MAYA_IQ_DN_SHORTK") && std::atoi(std::getenv("MAYA_IQ_DN_SHORTK")) == 0);
        const int nsb = a.n_ff / 32;
        if (dn_shortk && nsb >= 1 && nsb <= 4 && a.n_embd % (kWarps * 8) == 0 && kDnRW == 2) {
            const dim3 g8((unsigned) (a.n_embd / (kWarps * 8)), grid.y);
            pdl_launch(down_kernel<T, NE, 1, false, 8>, g8, kThreads, 0, s, a, (int) grid.y);
            return;
        }
        if (dn_shortk && nsb >= 5 && nsb <= 12 && a.n_embd % 64 == 0) {
            const dim3 g64((unsigned) (a.n_embd / 64), grid.y);
            const size_t sm = (size_t) 64 * (size_t) nsb * 18;
            pdl_launch(down_q40_shortk_kernel<NE, 64, 12>, g64, 64, sm, s, a, (int) grid.y);
            return;
        }
    }
    if constexpr (T != kIQ1_S && T != kIQ1_M) {
        const bool rw4 = dn_rw4() && a.n_ff / 32 <= 32 / 4 && a.n_embd % (kWarps * 4) == 0 && kDnRW == 2;
        const dim3 g4((unsigned) (a.n_embd / (kWarps * 4)), grid.y);
        if constexpr (!kPersist<T, 0>)
            if (rw4) {
                pdl_launch(down_kernel<T, NE, 1, false, 4>, g4, kThreads, 0, s, a, (int) grid.y);
                return;
            }
    }
#if DS4_IQ_PERSIST_BUILD
    if constexpr (kPersist<T, 0>)
        if (persist_plain<T>()) {
            if constexpr (T == kIQ1_S && NE >= 1 && NE <= 8 && kDnRW == 2) {
                if (dn_pair() && dn_pair_shape_ok(grid.x, a.n_ff)) {
                    constexpr auto KP = down_kernel<T, NE, 1, false, 4, true, true>;
                    pdl_launch(KP, persist_blocks<KP>((long long) (grid.x / 2) * grid.y), kThreads, 0, s, a,
                               (int) grid.y);
                    return;
                }
            }
            constexpr auto K = down_kernel<T, NE, 1, false, kDnRW, true>;
            pdl_launch(K, persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s, a, (int) grid.y);
            return;
        }
#endif
    if constexpr (T == kIQ1_S || T == kIQ1_M) {
        const Iq1Var& v = iq1_var();
        const bool rp = v.rp == 4 && grid.x % 4 == 0, ah = v.ah >= 0 ? v.ah != 0 : kAhead<T>;
        const dim3 g4(grid.x / 4, grid.y, grid.z);
        const int ng = (int) grid.y;
        if (rp && ah) { pdl_launch(down_kernel<T, NE, 4, true>, g4, kThreads, 0, s, a, ng); return; }
        if (rp) { pdl_launch(down_kernel<T, NE, 4, false>, g4, kThreads, 0, s, a, ng); return; }
        if (ah) { pdl_launch(down_kernel<T, NE, 1, true>, grid, kThreads, 0, s, a, ng); return; }
    }
    // Q4_0 PAIR (RW=4, LPR=8): eliminates RW=2's 8-lane tail idle cycle when n_ff/32 does not divide 16 evenly
    // (zero shared mem, low register pressure -> default on, MAYA_IQ_DN_PAIR=0 off).
    if constexpr (T == kQ4_0 && NE >= 1 && NE <= 8 && kDnRW == 2) {
        static const bool q4_dn_pair = !(std::getenv("MAYA_IQ_DN_PAIR") && std::getenv("MAYA_IQ_DN_PAIR")[0] == '0');
        if (q4_dn_pair && dn_pair_shape_ok(grid.x, a.n_ff)) {
            pdl_launch(down_kernel<T, NE, 1, false, 4, false, true>, dim3(grid.x / 2, grid.y), kThreads, 0, s, a,
                       (int) grid.y);
            return;
        }
    }
    if constexpr ((T == kIQ2_XXS || T == kIQ3_XXS) && NE <= 8) {
        if (NE == 1 && a.grp_ptr == nullptr && ex_nlds()) {
            // (NE == 1: IQ3_XXS's PAIR form is NE > 1 only, so only IQ2_XXS pairs here)
            const bool pair = dn_pair() && dn_pair_shape_ok(grid.x, a.n_ff) && T == kIQ2_XXS;
            const bool pf = eh_pf();
#define DN_(RW_, PR_, GG_)                                                                                          \
    do {                                                                                                            \
        if (pf) pdl_launch(down_nlds_kernel<T, true, RW_, PR_>, GG_, kThreads, 0, s, a, (int) (GG_).y);              \
        else pdl_launch(down_nlds_kernel<T, false, RW_, PR_>, GG_, kThreads, 0, s, a, (int) (GG_).y);               \
    } while (0)
            if (pair) { const dim3 g(grid.x / 2, grid.y, grid.z); DN_(4, true, g); }
            else { const dim3 g = grid; DN_(kDnRW, false, g); }
#undef DN_
            return;
        }
        if (ex_shx()) {
            const bool pair = dn_pair() && kDnRW == 2 && dn_pair_shape_ok(grid.x, a.n_ff) &&
                              (T == kIQ2_XXS || dn_pair_type_ok(T, NE, kIQ3_XXS, kIQ3_S));
            const bool pf = eh_pf();
#define DNS_(RW_, PR_, G_)                                                                                          \
    do {                                                                                                            \
        if (pf)                                                                                                     \
            pdl_launch(down_shx_kernel<T, NE, true, RW_, PR_>, G_, kThreads, 0, s, a, (int) (G_).y);                \
        else                                                                                                        \
            pdl_launch(down_shx_kernel<T, NE, false, RW_, PR_>, G_, kThreads, 0, s, a, (int) (G_).y);               \
    } while (0)
            if (pair) {
                const dim3 g(grid.x / 2, grid.y, grid.z);
                DNS_(4, true, g);
            } else {
                const dim3 g = grid;
                DNS_(kDnRW, false, g);
            }
#undef DNS_
            return;
        }
    }
    // (PAIR: 4 rows a warp, RW 2's bits - opt-in via MAYA_IQ_DN_PAIR=1 when n_ff's 32-value sub-blocks do not divide
    //  16 evenly, e.g. DS4's 2304 -> 72 sub-blocks: RW 2 ran 5 iterations with lanes 8-15 idle on the last, PAIR's
    //  8 lanes/row runs 9 full iterations)
    if constexpr ((dn_pair_type_ok(T, NE, kIQ3_XXS, kIQ3_S) ||
                   (T == kIQ1_S && NE > 1 && NE <= 8) ||
                   (T == kIQ2_XXS && NE >= 1 && NE <= 8)) && kDnRW == 2) {
        if (dn_pair() && dn_pair_shape_ok(grid.x, a.n_ff)) {
            if constexpr (T == kIQ2_XXS || T == kIQ3_XXS)
                if (eh_pf()) {
                    pdl_launch(down_kernel<T, NE, 1, true, 4, false, true>, dim3(grid.x / 2, grid.y), kThreads, 0, s, a,
                               (int) grid.y);
                    return;
                }
            pdl_launch(down_kernel<T, NE, 1, false, 4, false, true>, dim3(grid.x / 2, grid.y), kThreads, 0, s, a,
                       (int) grid.y);
            return;
        }
    }
    if constexpr (T == kIQ2_XXS || T == kIQ3_XXS)
        if (eh_pf()) {
            pdl_launch(down_kernel<T, NE, 1, true>, grid, kThreads, 0, s, a, (int) grid.y);
            return;
        }
    pdl_launch(down_kernel<T, NE>, grid, kThreads, 0, s, a, (int) grid.y);
}
// (a window of 5 or 6 tokens: the token kernels' own instances for up to 5 / 6 entries an expert, where it took the
//  8-entry one's code - an entry's sums are the same lanes' in the same order whatever the instance.  MAYA_IQ_NE56=0:
//  as before)
static bool ne56() {
    static const bool on = !(std::getenv("MAYA_IQ_NE56") && std::getenv("MAYA_IQ_NE56")[0] == '0');
    return on;
}
template <int T, int EPI = 0>
void gu_ne(const Args& a, dim3 grid, int ne, cudaStream_t s) {
    if (ne <= 1) launch_gu<T, 1, EPI>(a, grid, s);
    else if (ne <= 4) launch_gu<T, 4, EPI>(a, grid, s);
    else if (ne <= 5 && ne56()) launch_gu<T, 5, EPI>(a, grid, s);
    else if (ne <= 6 && ne56()) launch_gu<T, 6, EPI>(a, grid, s);
    else if (ne <= 8) launch_gu<T, 8, EPI>(a, grid, s);
    else launch_gu<T, 16, EPI>(a, grid, s);
}
template <int T>
void dn_ne(const Args& a, dim3 grid, int ne, cudaStream_t s) {
    if (ne <= 1) launch_dn<T, 1>(a, grid, s);
    else if (ne <= 4) launch_dn<T, 4>(a, grid, s);
    else if (ne <= 5 && ne56()) launch_dn<T, 5>(a, grid, s);
    else if (ne <= 6 && ne56()) launch_dn<T, 6>(a, grid, s);
    else if (ne <= 8) launch_dn<T, 8>(a, grid, s);
    else launch_dn<T, 16>(a, grid, s);
}
static int tc_rows_mult() {   // (set_tc_kernel's RM for this device: DS4_IQ_TC_RM, else 4 on gfx11, 2 on Volta, else 1)
    static const int env = [] {
        const char* v = std::getenv("DS4_IQ_TC_RM");
        if (v == nullptr) return 0;
        const int n = std::atoi(v);
        return n >= 4 ? 4 : n >= 2 ? 2 : 1;
    }();
    if (env > 0) return env;
#if defined(MAYA_USE_HIP)
    static std::atomic<int> known[64];   // 0: not asked yet, else the answer
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 1;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        cudaDeviceProp prop{};
        k = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ? 4 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k;
#else
    // (Volta, compute capability 7.0: 2 - a V100, Hy4-Flash Maya-S's prompt experts, a 22K prompt 496 -> 508 tok/s;
    //  4 was slower there, 467.  Others: 1, not measured)
    static std::atomic<int> known[64];   // 0: not asked yet, else the answer
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 1;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        k = ok && major == 7 && minor == 0 ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k;
#endif
}
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
const int* mmq_host_bounds_ptr();
#include "ds4_rdna_pf.inc"
#endif

#if defined(MAYA_USE_SYCL)
// Intel Arc XMX (joint_matrix FP16 x FP16 -> FP32, sub-group 16) for prompt MoE sets.
// Tile: 32 rows x 64 outputs per work-group (128 work-items = 8 sub-groups of 16, 4x2 grid of 8x32 tiles).
// Reuses deq8<T> and exact act_out/act_split so every quant type works identically to NVIDIA/AMD set_tc_kernel.
inline bool sycl_xmx_fp16_ok() {
    static const bool ok = [] {
        const char* no_tc = std::getenv("MAYA_DS4_NO_TC");
        if (no_tc != nullptr && no_tc[0] == '1') return false;
        const char* env = std::getenv("MAYA_SYCL_XMX_SET");
        if (env != nullptr && std::atoi(env) == 0) return false;
        try {
            namespace jm = sycl::ext::oneapi::experimental::matrix;
            namespace ex = sycl::ext::oneapi::experimental;
            const sycl::device d = ::maya::sycl_compat::default_queue().get_device();
            if (!d.has(sycl::aspect::ext_intel_matrix)) return false;
            bool sg16 = false;
            for (size_t sz : d.get_info<sycl::info::device::sub_group_sizes>()) sg16 = sg16 || sz == 16;
            if (!sg16) return false;
            for (const auto& c : d.get_info<ex::info::device::matrix_combinations>()) {
                if (c.atype != jm::matrix_type::fp16 || c.btype != jm::matrix_type::fp16 ||
                    c.ctype != jm::matrix_type::fp32 || c.dtype != jm::matrix_type::fp32)
                    continue;
                const bool m8 = c.msize == 8 || (c.msize == 0 && c.max_msize >= 8);
                const bool n16 = c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16);
                const bool k16 = c.ksize == 16 || (c.ksize == 0 && c.max_ksize >= 16);
                if (m8 && n16 && k16) return true;
            }
        } catch (const std::exception&) {
        }
        return false;
    }();
    return ok;
}

template <int T, bool GATE_UP, int EPI = 0>
inline void launch_set_xmx(const SetArgs& a, cudaStream_t s) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int BM_X = 32, BN_X = 64, WG_X = 128;
    constexpr int XS_LD = 40;          // 32 + 8 padding to avoid SLM bank conflicts
    constexpr int WG_LD = BN_X + 8;    // 64 + 8 padding to avoid SLM bank conflicts
    constexpr bool TWO = GATE_UP && kBoth<EPI>;
    const int Nout = GATE_UP ? a.n_ff : a.n_embd;
    const size_t gm = (size_t) ((a.max_rows + BM_X - 1) / BM_X);
    const size_t gn = (size_t) ((Nout + BN_X - 1) / BN_X);
    const size_t gz = (size_t) a.n_exp;
    if (gm == 0 || gn == 0 || gz == 0) return;
    const bool xh_vec = a.xh != nullptr && (((uintptr_t) a.xh & 15) == 0) && ((a.ldx & 7) == 0);
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    auto& P = ::maya::sycl_compat::prof();
    const double t0 = P.mode ? P.now() : 0;
    const sycl::nd_range<3> range({gz, gn, gm * WG_X}, {1, 1, WG_X});
    q.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
        auto grp = it.get_group();
        auto sg = it.get_sub_group();
        const int e = (int) grp.get_group_id(0);
        const int by = (int) grp.get_group_id(1);
        const int bx = (int) grp.get_group_id(2);
        const int tid = (int) it.get_local_id(2);
        const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
        const int r0 = lo + bx * BM_X;
        if (r0 >= hi || hi - lo <= a.skip_le) return;
        if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;

        auto& tab = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1]>(grp);
        auto& xs = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::half[BM_X * XS_LD]>(grp);
        struct WMem {
            sycl::half wg[32 * WG_LD];
            sycl::half wu[(TWO ? 32 : 1) * WG_LD];
        };
        struct OMem {
            float og[BM_X * 32];
            float ou[(TWO ? BM_X : 1) * 32];
        };
        union TileU {
            WMem w;
            OMem o;
        };
        auto& u = *sycl::ext::oneapi::group_local_memory_for_overwrite<TileU>(grp);
        auto& src = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[BM_X]>(grp);

        load_tab<T>(tab);
        const int nr = min(BM_X, hi - r0);
        const int c0 = by * BN_X;
        const uint8_t* blob = a.wbase + (size_t) e * a.stride;
        const int K = GATE_UP ? a.n_embd : a.n_ff;
        const size_t rb = row_bytes_t<T>(K);
        if (tid < BM_X) src[tid] = tid < nr ? (GATE_UP ? a.idx[r0 + tid] : r0 + tid) : -1;
        sycl::group_barrier(grp);

        const int sg_id = tid >> 4;
        const int sg_m = sg_id >> 1;
        const int sg_n = sg_id & 1;
        const int xr = tid >> 2;
        const int xq = (tid & 3) * 8;
        const int xsr = src[xr];

        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> ag0, ag1, au0, au1;
        jm::joint_matrix_fill(sg, ag0, 0.0f);
        jm::joint_matrix_fill(sg, ag1, 0.0f);
        if constexpr (TWO) {
            jm::joint_matrix_fill(sg, au0, 0.0f);
            jm::joint_matrix_fill(sg, au1, 0.0f);
        }

        const int nsb = K / 32;
        for (int kb = 0; kb < nsb; ++kb) {
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * WG_X;
                const int tr = idx >> 2;
                const int tq = idx & 3;
                float w8[8];
                if (c0 + tr < Nout) {
                    deq8<T>(blob + a.tr[GATE_UP ? kRole0<EPI> : 2] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) w8[j] = 0.0f;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) u.w.wg[(tq * 8 + j) * WG_LD + tr] = (sycl::half) w8[j];
                if constexpr (TWO) {
                    if (c0 + tr < Nout) {
                        deq8<T>(blob + a.tr[1] + (size_t) (c0 + tr) * rb, kb, tq, tab, w8);
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) w8[j] = 0.0f;
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) u.w.wu[(tq * 8 + j) * WG_LD + tr] = (sycl::half) w8[j];
                }
            }
            if (xh_vec) {
                sycl::uint4 v{0u, 0u, 0u, 0u};
                if (xsr >= 0) {
                    v = *reinterpret_cast<const sycl::uint4*>(a.xh + (size_t) xsr * a.ldx + (size_t) kb * 32 + xq);
                }
                *reinterpret_cast<sycl::uint4*>(&xs[xr * XS_LD + xq]) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sycl::half hv = (sycl::half) 0.0f;
                    if (xsr >= 0) {
                        const size_t at = (size_t) xsr * a.ldx + (size_t) kb * 32 + xq + j;
                        if constexpr (GATE_UP) {
                            hv = a.xh != nullptr ? sycl::bit_cast<sycl::half>(a.xh[at]) : (sycl::half) a.xf[at];
                        } else {
                            hv = sycl::bit_cast<sycl::half>(a.xh[at]);
                        }
                    }
                    xs[xr * XS_LD + xq + j] = hv;
                }
            }
            sycl::group_barrier(grp);

#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> mA;
                jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::row_major> mB0, mB1;
                auto pA = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    &xs[(sg_m * 8) * XS_LD + k0]);
                auto pG0 = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    &u.w.wg[k0 * WG_LD + sg_n * 32]);
                auto pG1 = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    &u.w.wg[k0 * WG_LD + sg_n * 32 + 16]);
                jm::joint_matrix_load(sg, mA, pA, XS_LD);
                jm::joint_matrix_load(sg, mB0, pG0, WG_LD);
                jm::joint_matrix_load(sg, mB1, pG1, WG_LD);
                jm::joint_matrix_mad(sg, ag0, mA, mB0, ag0);
                jm::joint_matrix_mad(sg, ag1, mA, mB1, ag1);
                if constexpr (TWO) {
                    auto pU0 = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        &u.w.wu[k0 * WG_LD + sg_n * 32]);
                    auto pU1 = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        &u.w.wu[k0 * WG_LD + sg_n * 32 + 16]);
                    jm::joint_matrix_load(sg, mB0, pU0, WG_LD);
                    jm::joint_matrix_load(sg, mB1, pU1, WG_LD);
                    jm::joint_matrix_mad(sg, au0, mA, mB0, au0);
                    jm::joint_matrix_mad(sg, au1, mA, mB1, au1);
                }
            }
            sycl::group_barrier(grp);
        }

        // Write outputs in two 32-col halves so OMem stays 8 KB (total SLM ~12.8 KB -> higher Xe-core occupancy)
        for (int half = 0; half < 2; ++half) {
            auto pOG = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                &u.o.og[(sg_m * 8) * 32 + sg_n * 16]);
            if (half == 0) jm::joint_matrix_store(sg, ag0, pOG, 32, jm::layout::row_major);
            else jm::joint_matrix_store(sg, ag1, pOG, 32, jm::layout::row_major);
            if constexpr (TWO) {
                auto pOU = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    &u.o.ou[(sg_m * 8) * 32 + sg_n * 16]);
                if (half == 0) jm::joint_matrix_store(sg, au0, pOU, 32, jm::layout::row_major);
                else jm::joint_matrix_store(sg, au1, pOU, 32, jm::layout::row_major);
            }
            sycl::group_barrier(grp);

            for (int i = tid; i < nr * 32; i += WG_X) {
                const int r = i >> 5;
                const int j = i & 31;
                const int c = c0 + ((j & 16) << 1) + half * 16 + (j & 15);
                if (c >= Nout) continue;
                const size_t lr = (size_t) (r0 + r);
                const float gv = u.o.og[i];
                if constexpr (!GATE_UP) {
                    a.y[lr * a.ldo + c] = gv;
                } else if constexpr (TWO) {
                    a.h[lr * a.ldo + c] = sycl::bit_cast<uint16_t>((sycl::half) act_out<EPI>(gv, u.o.ou[i], a.limit));
                } else if constexpr (EPI == 2) {
                    a.graw[lr * a.n_ff + c] = gv;
                } else {
                    a.h[lr * a.ldo + c] = sycl::bit_cast<uint16_t>((sycl::half) act_split(a.graw[lr * a.n_ff + c], gv, a.limit, a.act));
                }
            }
            if (half == 0) sycl::group_barrier(grp);
        }
    });
    if (P.mode) {
        const double t1 = P.now();
        if (P.mode >= 2) q.wait();
        P.add(GATE_UP ? "set_xmx_gu_sycl" : "set_xmx_dn_sycl", t1 - t0, P.now() - t1);
    }
}
#endif

template <int T, bool GU, int EPI = 0>
void launch_set(const SetArgs& a, dim3 grid, cudaStream_t s) {
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
    if (rdna_pf::try_launch<T, GU, EPI>(a, grid.z, s)) return;
#endif
#if !defined(MAYA_USE_HIP) || MAYA_HAS_WMMA
    if (tc_ok()) {
        SetArgs b = a;   // (gate / up: FP16 rows when the caller gave them - set_gate_up's x16)
        b.xh_vec = b.xh != nullptr && ((uintptr_t) b.xh & 15) == 0 && (b.ldx & 7) == 0 ? 1 : 0;
        // Request max shared-memory carveout (96 KB on Volta sm_70) once per device for both RM=1 and RM=2
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        static std::atomic<uint64_t> carved_mask{0};
        {
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                const uint64_t bit = 1ull << (unsigned) dev;
                if ((carved_mask.load(std::memory_order_relaxed) & bit) == 0u) {
                    (void) cudaFuncSetAttribute(set_tc_kernel<T, GU, EPI, 1>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                    (void) cudaFuncSetAttribute(set_tc_kernel<T, GU, EPI, 2>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                                cudaSharedmemCarveoutMaxShared);
                    (void) cudaGetLastError();
                    carved_mask.fetch_or(bit, std::memory_order_relaxed);
                }
            }
        }
#endif
        // a block's rows, 64 x rm, for the sets whose busiest expert has more than 64 rows: 4 on AMD gfx11, 2 on Volta
        const int rm = tc_rows_mult();
        if (rm > 1 && a.max_rows > BM) {
            dim3 g2 = grid;
            g2.x = (unsigned) ((a.max_rows + BM * rm - 1) / (BM * rm));
            if (rm == 4) pdl_launch(set_tc_kernel<T, GU, EPI, 4>, g2, kThreads, 0, s, b);
            else pdl_launch(set_tc_kernel<T, GU, EPI, 2>, g2, kThreads, 0, s, b);
            return;
        }
        pdl_launch(set_tc_kernel<T, GU, EPI>, grid, kThreads, 0, s, b);
        return;
    }
#endif
#if defined(MAYA_USE_SYCL)
    if constexpr (EPI == 0) {
        if (sycl_xmx_fp16_ok() && a.max_rows > a.skip_le && a.max_rows > 8) {
            launch_set_xmx<T, GU, 0>(a, s);
            return;
        }
    }
#endif
    if (a.max_rows <= 16) {   // (a block of 64 rows would do 64 rows' FMAs for the few there are)
        grid.x = (unsigned) ((a.max_rows + 15) / 16);
        pdl_launch(set_kernel<T, GU, 16, EPI>, grid, kThreads, 0, s, a);
        return;
    }
    pdl_launch(set_kernel<T, GU, BM, EPI>, grid, kThreads, 0, s, a);
}
// the light sets' int8 rows, per device and stream (kLightMaxExp kLightRows rows of k): the default stream is one handle
// on every device (and a destroyed stream's handle may come back on another)
struct LightBuf {
    static constexpr int kActRing = 16;
    int device = -1;
    int8_t* q = nullptr;
    float* d = nullptr;
    int* act_d = nullptr;
    int* act_h = nullptr;
    cudaEvent_t act_ev[kActRing] = {};
    bool act_armed[kActRing] = {};
    int act_slot = 0;
    size_t cap = 0;
    size_t failed_need = 0;   // (the size whose allocation failed: throttle retries; 0: none; the GEMM tiles take the sets)
    unsigned retries = 0;

    LightBuf() = default;
    LightBuf(const LightBuf&) = delete;
    LightBuf& operator=(const LightBuf&) = delete;
    ~LightBuf() {
        if (device < 0) return;
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        release();
        if (prev != device) (void) cudaSetDevice(prev);
    }
    void release() {
        // Free old buffers and events keeping their errors to themselves; a failed runtime call leaves a sticky
        // error that every later check() in the engine would otherwise report as its own.
        for (int i = 0; i < kActRing; ++i) {
            if (act_armed[i] && act_ev[i] != nullptr) {
                if (cudaEventSynchronize(act_ev[i]) != cudaSuccess) (void) cudaGetLastError();
            }
            if (act_ev[i] != nullptr) {
                if (cudaEventDestroy(act_ev[i]) != cudaSuccess) (void) cudaGetLastError();
            }
            act_ev[i] = nullptr;
            act_armed[i] = false;
        }
        if (q != nullptr && cudaFree(q) != cudaSuccess) (void) cudaGetLastError();
        if (d != nullptr && cudaFree(d) != cudaSuccess) (void) cudaGetLastError();
        if (act_d != nullptr && cudaFree(act_d) != cudaSuccess) (void) cudaGetLastError();
        if (act_h != nullptr && cudaFreeHost(act_h) != cudaSuccess) (void) cudaGetLastError();
        q = nullptr;
        d = nullptr;
        act_d = nullptr;
        act_h = nullptr;
        act_slot = 0;
        cap = 0;
    }
};
struct LightCompact {
    const int* act_d = nullptr;
    int n4 = 0, n8 = 0, n16 = 0;
    bool on = false;
};
LightBuf* light_buf(cudaStream_t s, int k) {
    // Function-local statics so g_light is constructed after GPU runtime singletons and destroyed before them.
    static std::mutex g_lmu;
    static std::map<std::pair<int, cudaStream_t>, LightBuf> g_light;
    std::lock_guard<std::mutex> lk(g_lmu);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    LightBuf& b = g_light[{dev, s}];
    const size_t need = (size_t) kLightMaxExp * kLightRows * (size_t) std::max(k, 8192);
    const size_t dbytes = need / 32 * sizeof(float);
    const size_t act_bytes = (size_t) LightBuf::kActRing * (size_t) kLightMaxExp * sizeof(int);
    if (b.cap < need) {
        if (b.failed_need != 0) {   // (no room: retry now and then, and only when it may have room again)
            if (b.failed_need == need && ++b.retries < 64u) return nullptr;
            b.retries = 0;
            size_t free_b = 0;
            size_t total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            if (free_b < need + dbytes + 2 * act_bytes + (size_t) (1 << 20)) {
                b.failed_need = need;   // (keep this size's throttle)
                return nullptr;
            }
        }
        b.release();
        int8_t* q = nullptr;
        float* d = nullptr;
        int* act_d = nullptr;
        int* act_h = nullptr;
        cudaEvent_t ev[LightBuf::kActRing] = {};
        cudaError_t e = cudaMalloc(&q, need);
        if (e == cudaSuccess) e = cudaMalloc(&d, dbytes);
        if (e == cudaSuccess) e = cudaMalloc(&act_d, act_bytes);
        if (e == cudaSuccess) e = cudaMallocHost(&act_h, act_bytes);
        for (int i = 0; e == cudaSuccess && i < LightBuf::kActRing; ++i) {
            e = cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
        }
        if (e != cudaSuccess) {
            (void) cudaGetLastError();   // (clear the failed call's sticky error)
            for (int i = 0; i < LightBuf::kActRing; ++i) {
                if (ev[i] != nullptr) (void) cudaEventDestroy(ev[i]);
            }
            if (q != nullptr) (void) cudaFree(q);
            if (d != nullptr) (void) cudaFree(d);
            if (act_d != nullptr) (void) cudaFree(act_d);
            if (act_h != nullptr) (void) cudaFreeHost(act_h);
            (void) cudaGetLastError();   // (the GEMM tiles' check() must not see a cleanup error either)
            b.failed_need = need;
            b.retries = 0;
            static bool warned[64] = {};
            if (dev >= 0 && dev < 64 && !warned[dev]) {
                warned[dev] = true;
                std::fprintf(stderr, "ds4 iq: the light sets' scratch (%zu MB) failed on CUDA%d; the GEMM tiles take them\n",
                             need >> 20, dev);
            }
            return nullptr;
        }
        b.device = dev;
        b.q = q;
        b.d = d;
        b.act_d = act_d;
        b.act_h = act_h;
        for (int i = 0; i < LightBuf::kActRing; ++i) {
            b.act_ev[i] = ev[i];
            b.act_armed[i] = false;
        }
        b.act_slot = 0;
        b.cap = need;
        b.failed_need = 0;
        b.retries = 0;
    }
    return &b;
}
bool light_on() {   // MAYA_DS4_NO_LIGHT=1: every set through the GEMM tiles
    static const bool on = [] {
        const char* v = std::getenv("MAYA_DS4_NO_LIGHT");
        return !(v != nullptr && v[0] == '1');
    }();
    return on;
}
int light_max_rows(int max_rows = 0) {   // DS4_IQ_LIGHT_MAX=0|4|8|16 (default 16; DS4_PROMPT_FAST=1 -> 4 for large prompts)
    static const int env_v = [] {
        if (!light_on()) return 0;
        const char* e = std::getenv("DS4_IQ_LIGHT_MAX");
        if (e != nullptr && e[0] != '\0') {
            const int n = std::atoi(e);
            return n <= 0 ? 0 : n <= 4 ? 4 : n <= 8 ? 8 : kLightRows;
        }
        const char* pf = std::getenv("DS4_PROMPT_FAST");
        return (pf != nullptr && std::atoi(pf) != 0) ? -1 : kLightRows;   // -1: adaptive 4 when max_rows >= 32
    }();
    if (env_v >= 0) return env_v;
    return max_rows >= 32 ? 4 : kLightRows;
}
template <int T, bool GU, int EPI = 0>
void launch_light(const SetArgs& a, const LightBuf& b, const LightCompact& lc, cudaStream_t s) {
    const int K = GU ? a.n_embd : a.n_ff;
    const int N = GU ? a.n_ff : a.n_embd;
    const unsigned gx = (unsigned) ((N + kWarps - 1) / kWarps);
    const unsigned gx16 = (unsigned) ((N + kWarps * 2 - 1) / (kWarps * 2));
    static const bool sh_on = [] {
        const char* e = std::getenv("DS4_LIGHT_SH");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
#if defined(MAYA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    static const bool lpr16_env = [] {
        const char* e = std::getenv("DS4_LIGHT_LPR16");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
#if defined(MAYA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
    const bool use_lpr16 = lpr16_env && ((K / 32) & 31) == 16;
    if (lc.on) {
        if (lc.n4 > 0) {
            if (use_lpr16)
                pdl_launch(light_lpr16_kernel<T, 4, GU, EPI>, dim3(gx16, (unsigned) lc.n4), kThreads, 0, s, a, b.q, b.d, lc.act_d);
            else if (sh_on)
                pdl_launch(light_kernel<T, 4, GU, EPI, false, true>, dim3(gx, (unsigned) lc.n4), kThreads, 0, s, a, b.q, b.d, lc.act_d);
            else
                pdl_launch(light_kernel<T, 4, GU, EPI, false, false>, dim3(gx, (unsigned) lc.n4), kThreads, 0, s, a, b.q, b.d, lc.act_d);
        }
        if (lc.n8 > 0) {
            const int* p8 = lc.act_d + lc.n4;
            if (use_lpr16)
                pdl_launch(light_lpr16_kernel<T, 8, GU, EPI>, dim3(gx16, (unsigned) lc.n8), kThreads, 0, s, a, b.q, b.d, p8);
            else if (sh_on)
                pdl_launch(light_kernel<T, 8, GU, EPI, false, true>, dim3(gx, (unsigned) lc.n8), kThreads, 0, s, a, b.q, b.d, p8);
            else
                pdl_launch(light_kernel<T, 8, GU, EPI, false, false>, dim3(gx, (unsigned) lc.n8), kThreads, 0, s, a, b.q, b.d, p8);
        }
        if (lc.n16 > 0) {
            const int* p16 = lc.act_d + lc.n4 + lc.n8;
            if (use_lpr16)
                pdl_launch(light_lpr16_kernel<T, kLightRows, GU, EPI>, dim3(gx16, (unsigned) lc.n16), kThreads, 0, s, a, b.q, b.d, p16);
            else if (sh_on)
                pdl_launch(light_kernel<T, kLightRows, GU, EPI, false, true>, dim3(gx, (unsigned) lc.n16), kThreads, 0, s, a, b.q, b.d, p16);
            else
                pdl_launch(light_kernel<T, kLightRows, GU, EPI, false, false>, dim3(gx, (unsigned) lc.n16), kThreads, 0, s, a, b.q, b.d, p16);
        }
        return;
    }
#else
    (void) gx16;
    (void) sh_on;
    (void) lpr16_env;
    (void) lc;
#endif
    const int cap = std::min(a.max_rows, light_max_rows(a.max_rows));
    const dim3 grid(gx, (unsigned) a.n_exp);
#if DS4_IQ_PERSIST_BUILD
    if constexpr (kPersist<T, EPI>)
        if (cap <= 4 && persist_on()) {   // (experts of a few rows: the codebook a block is then the cost)
            constexpr auto K = light_kernel<T, 4, GU, EPI, true>;
            pdl_launch(K, persist_blocks<K>((long long) grid.x * grid.y), kThreads, 0, s, a, b.q, b.d, nullptr);
            return;
        }
#endif
    if (cap <= 4) pdl_launch(light_kernel<T, 4, GU, EPI>, grid, kThreads, 0, s, a, b.q, b.d, nullptr);
    else if (cap <= 8) pdl_launch(light_kernel<T, 8, GU, EPI>, grid, kThreads, 0, s, a, b.q, b.d, nullptr);
    else pdl_launch(light_kernel<T, kLightRows, GU, EPI>, grid, kThreads, 0, s, a, b.q, b.d, nullptr);
}
// a set's gate and up of different types (SetArgs::tu): two passes, the gate's sums in graw between them
bool split_gu(const SetArgs& a) { return a.tu != 0 && a.tu != a.tg; }
// the gate / up's inputs (the up's own type too) and the down's in whole blocks of their types (256 values; IQ4_NL's 32)
bool k_whole(int n_embd, int n_ff, int tg, int tu, int td) {
    return n_embd % block_values(tg) == 0 && (tu == 0 || n_embd % block_values(tu) == 0) && n_ff % block_values(td) == 0;
}
bool light_set(const SetArgs& a, bool gu, cudaStream_t s) {
    const int K = gu ? a.n_embd : a.n_ff;
    if (gu && a.act != kActSwiglu && (a.tg == kMXFP4 || (split_gu(a) && a.graw == nullptr))) return false;
    if (gu && split_gu(a) && (a.graw == nullptr || a.tg == kMXFP4 || a.tu == kMXFP4)) return false;
    LightBuf* b = light_buf(s, K);
    if (b == nullptr) return false;
    const int lmax = light_max_rows(a.max_rows);
    if (lmax <= 0) return false;
    LightCompact lc;
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
    static const bool compact_on = [] {
        const char* e = std::getenv("DS4_LIGHT_COMPACT");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
        return true;
    }();
    if (compact_on) {
        if (const int* const hb = mmq_host_bounds_ptr(); hb != nullptr && a.n_exp > 0 && a.n_exp <= kLightMaxExp) {
            int e4[kLightMaxExp], e8[kLightMaxExp], e16[kLightMaxExp];
            int n4 = 0, n8 = 0, n16 = 0;
            for (int e = 0; e < a.n_exp; ++e) {
                const int ne = hb[e + 1] - hb[e];
                if (ne <= 0 || ne > lmax) continue;
                if (ne <= 4) e4[n4++] = e;
                else if (ne <= 8) e8[n8++] = e;
                else e16[n16++] = e;
            }
            const int n_act = n4 + n8 + n16;
            if (n_act == 0) return true;
            const int slot = b->act_slot;
            b->act_slot = (slot + 1) % LightBuf::kActRing;
            if (b->act_armed[slot] && b->act_ev[slot] != nullptr) {
                const cudaError_t se = cudaEventSynchronize(b->act_ev[slot]);
                b->act_armed[slot] = false;
                if (se != cudaSuccess) return false;
            }
            int* dst_h = b->act_h + (size_t) slot * kLightMaxExp;
            int* dst_d = b->act_d + (size_t) slot * kLightMaxExp;
            if (n4 > 0) std::memcpy(dst_h, e4, sizeof(int) * (size_t) n4);
            if (n8 > 0) std::memcpy(dst_h + n4, e8, sizeof(int) * (size_t) n8);
            if (n16 > 0) std::memcpy(dst_h + n4 + n8, e16, sizeof(int) * (size_t) n16);
            if (cudaMemcpyAsync(dst_d, dst_h, sizeof(int) * (size_t) n_act, cudaMemcpyHostToDevice, s) == cudaSuccess) {
                if (b->act_ev[slot] != nullptr && cudaEventRecord(b->act_ev[slot], s) == cudaSuccess) {
                    b->act_armed[slot] = true;
                }
                lc.act_d = dst_d;
                lc.n4 = n4;
                lc.n8 = n8;
                lc.n16 = n16;
                lc.on = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#endif
    const unsigned q_y = (unsigned) ((lc.on ? (lc.n4 + lc.n8 + lc.n16) : a.n_exp) * kLightRows);
    const dim3 gq((unsigned) ((K / 32 + kWarps - 1) / kWarps), q_y);
    pdl_launch(light_q8_kernel, gq, kThreads, 0, s, gu ? a.xf : nullptr, gu ? nullptr : a.xh, a.idx, a.ldx, K, a.bounds,
               a.row0, lmax, b->q, b->d, lc.on ? lc.act_d : nullptr);
    if (gu && a.act != kActSwiglu) {   // (MiniMax's: one pass, or the gate's then the up's on the same int8 rows)
        if (!split_gu(a)) {
#define LO_(T) launch_light<T, true, 1>(a, *b, lc, s)
            DS4_IQ_SWITCH(a.tg, LO_)
#undef LO_
            return true;
        }
#define LO2_(T) launch_light<T, true, 2>(a, *b, lc, s)
        DS4_IQ_SWITCH(a.tg, LO2_)
#undef LO2_
#define LO3_(T) launch_light<T, true, 3>(a, *b, lc, s)
        DS4_IQ_SWITCH(a.tu, LO3_)
#undef LO3_
        return true;
    }
    if (gu && split_gu(a)) {   // (the clamped SwiGLU, gate and up of different types: maya-ling's - as MiniMax's two)
#define LS2_(T) launch_light<T, true, 2>(a, *b, lc, s)
        DS4_IQ_SWITCH_EXP(a.tg, LS2_)
#undef LS2_
#define LS3_(T) launch_light<T, true, 3>(a, *b, lc, s)
        DS4_IQ_SWITCH_EXP(a.tu, LS3_)
#undef LS3_
        return true;
    }
    if (gu) {
        if (a.tg == kMXFP4) {
            launch_light<kMXFP4, true>(a, *b, lc, s);
            return true;
        }
#define LG_(T) launch_light<T, true>(a, *b, lc, s)
        DS4_IQ_SWITCH_EXP(a.tg, LG_)
#undef LG_
    } else {
        if (a.td == kMXFP4) {
            launch_light<kMXFP4, false>(a, *b, lc, s);
            return true;
        }
#define LD_(T) launch_light<T, false>(a, *b, lc, s)
        DS4_IQ_SWITCH_EXP(a.td, LD_)
#undef LD_
    }
    return true;
}

// (5 to 8 columns: their own instance - a window of that many tokens need not pay for sixteen; a column's sums are the
//  same lanes' in the same order whatever the instance.  MAYA_IQ_MV8=0: as before)
static bool mv8() {
    static const bool on = !(std::getenv("MAYA_IQ_MV8") && std::getenv("MAYA_IQ_MV8")[0] == '0');
    return on;
}
// (5 and 6 columns their own instances too, and the heads' GEMVs' 5, 6 and 8: a window of 5 tokens paid for 8 - or, the
//  heads', for 16 - columns' code.  The same lanes in the same order: the same bits.  MAYA_IQ_MV56=0: as before)
static bool mv56() {
    static const bool on = !(std::getenv("MAYA_IQ_MV56") && std::getenv("MAYA_IQ_MV56")[0] == '0');
    return on;
}
#if !defined(MAYA_USE_HIP)
static bool mv_reg_on() {
    static const bool on = !(std::getenv("MAYA_IQ_MV_REG") && std::getenv("MAYA_IQ_MV_REG")[0] == '0');
    return on;
}
// (the columns from which mv_reg is taken: a single column's GEMV waits on its weights, not on its activations - a
//  row a warp reads them at the cache's pace: a window of one token was slower on mv_reg, of two and of three 3% and
//  7% faster.  MAYA_IQ_MV_REG_MIN: another count)
static int mv_reg_min() {
    static const int v = std::getenv("MAYA_IQ_MV_REG_MIN") ? std::max(1, std::atoi(std::getenv("MAYA_IQ_MV_REG_MIN"))) : 2;
    return v;
}
// the blocks the device runs at once of an mv_reg instance: its SMs times the blocks of the instance one holds (the
// kernel's registers the limit) - by instance (NC, NS; HEADS: the heads' kernel) and device
// (a block of 128 threads: the kernel's registers let an SM run few of its threads at once - 8 warps of an instance
//  of 3072-value rows and 4 columns in blocks of 256, 12 in blocks of 128 - and the smaller blocks fit beside another
//  kernel's.  MAYA_IQ_MV_REG_THREADS: another size, a multiple of 32 up to 256)
static int mv_reg_threads() {
    static const int v = [] {
        const char* e = std::getenv("MAYA_IQ_MV_REG_THREADS");
        const int t = e ? std::atoi(e) : 128;
        return t >= 32 && t <= kThreads && t % 32 == 0 ? t : 128;
    }();
    return v;
}
template <int NC, int NS, bool HEADS>
static int mv_reg_fit() {
    constexpr int kDev = 64;
    static std::atomic<int> fit[kDev];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDev) dev = 0;
    int f = fit[dev].load(std::memory_order_relaxed);
    if (f > 0) return f;
    cudaDeviceProp p{};
    const int sms = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.multiProcessorCount > 0 ? p.multiProcessorCount : 32;
    int nb = 1;
    cudaError_t e;
    if constexpr (HEADS)
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mv_heads_reg_kernel<NC, NS>, mv_reg_threads(), 0);
    else e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mv_reg_kernel<NC, NS>, mv_reg_threads(), 0);
    if (e != cudaSuccess) (void) cudaGetLastError();
    f = sms * std::max(1, nb);
    fit[dev].store(f, std::memory_order_relaxed);
    return f;
}
template <int NC, int NS>
static void mv_reg_go(const Jobs& J, int nj, cudaStream_t s) {
    // a job's blocks: its share of what fits, by its rows - one at least, and no more than a block a row a warp
    const int fit = mv_reg_fit<NC, NS, false>(), nw = mv_reg_threads() / 32;
    long long rows = 0;
    for (int i = 0; i < nj; ++i) rows += J.j[i].n;
    MvRegSplit S{};
    int at = 0;
    for (int i = 0; i < kMaxJobs; ++i) {
        S.b[i] = at;
        if (i < nj) {
            const int r8 = (J.j[i].n + nw - 1) / nw;
            at += std::max(1, std::min(r8, (int) ((long long) fit * J.j[i].n / std::max(1LL, rows))));
        }
    }
    S.b[kMaxJobs] = at;
    for (int i = nj; i <= kMaxJobs; ++i) S.b[i] = at;   // (no block past the last job's)
    pdl_launch(mv_reg_kernel<NC, NS>, dim3((unsigned) at), mv_reg_threads(), 0, s, J, S);
}
// (NS: 1..3; false: no instance for these counts)
template <int NS>
static bool mv_reg_launch(const Jobs& J, int nj, int max_c, cudaStream_t s) {
#define MR_(NC) { mv_reg_go<NC, NS>(J, nj, s); return true; }
    if (max_c <= 1) MR_(1)
    if (max_c <= 2) MR_(2)
    if (max_c <= 3) MR_(3)
    if (max_c <= 4) MR_(4)
    if (max_c <= 5) MR_(5)
    if (max_c <= 6) MR_(6)
    if (max_c <= 8) MR_(8)
#undef MR_
    return false;
}
template <int NS>
static bool mv_heads_reg_launch(const MvJob& b, int H, size_t ws, size_t xs, size_t ds, size_t ys, cudaStream_t s) {
#define MR_(NC) { const int nw = mv_reg_threads() / 32, r8 = (b.n + nw - 1) / nw;                                     \
                  const unsigned gx = (unsigned) std::max(1, std::min(r8, mv_reg_fit<NC, NS, true>() / std::max(1, H))); \
                  pdl_launch(mv_heads_reg_kernel<NC, NS>, dim3(gx, (unsigned) H), mv_reg_threads(), 0, s, b, ws, xs, ds, \
                             ys);                                                                                      \
                  return true; }
    if (b.ncol <= 1) MR_(1)
    if (b.ncol <= 2) MR_(2)
    if (b.ncol <= 3) MR_(3)
    if (b.ncol <= 4) MR_(4)
    if (b.ncol <= 5) MR_(5)
    if (b.ncol <= 6) MR_(6)
    if (b.ncol <= 8) MR_(8)
#undef MR_
    return false;
}
template <int NC, int RW, bool HEADS>
static int mv_reg_short_fit() {
    constexpr int kDev = 64;
    static std::atomic<int> fit[kDev];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDev) dev = 0;
    int f = fit[dev].load(std::memory_order_relaxed);
    if (f > 0) return f;
    cudaDeviceProp p{};
    const int sms = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.multiProcessorCount > 0 ? p.multiProcessorCount : 32;
    int nb = 1;
    cudaError_t e;
    if constexpr (HEADS)
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mv_heads_reg_short_kernel<NC, RW>, mv_reg_threads(), 0);
    else e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, mv_reg_short_kernel<NC, RW>, mv_reg_threads(), 0);
    if (e != cudaSuccess) (void) cudaGetLastError();
    f = sms * std::max(1, nb);
    fit[dev].store(f, std::memory_order_relaxed);
    return f;
}
template <int NC, int RW>
static void mv_reg_short_go(const Jobs& J, int nj, cudaStream_t s) {
    const int fit = mv_reg_short_fit<NC, RW, false>(), rpb = (mv_reg_threads() / 32) * RW;
    long long rows = 0;
    for (int i = 0; i < nj; ++i) rows += J.j[i].n;
    MvRegSplit S{};
    int at = 0;
    for (int i = 0; i < kMaxJobs; ++i) {
        S.b[i] = at;
        if (i < nj) {
            const int r8 = (J.j[i].n + rpb - 1) / rpb;
            at += std::max(1, std::min(r8, (int) ((long long) fit * J.j[i].n / std::max(1LL, rows))));
        }
    }
    S.b[kMaxJobs] = at;
    for (int i = nj; i <= kMaxJobs; ++i) S.b[i] = at;
    pdl_launch(mv_reg_short_kernel<NC, RW>, dim3((unsigned) at), mv_reg_threads(), 0, s, J, S);
}
template <int RW>
static bool mv_reg_short_launch(const Jobs& J, int nj, int max_c, cudaStream_t s) {
#define MRS_(NC) { mv_reg_short_go<NC, RW>(J, nj, s); return true; }
    if (max_c <= 1) MRS_(1)
    if (max_c <= 2) MRS_(2)
    if (max_c <= 3) MRS_(3)
    if (max_c <= 4) MRS_(4)
    if (max_c <= 5) MRS_(5)
    if (max_c <= 6) MRS_(6)
    if (max_c <= 8) MRS_(8)
#undef MRS_
    return false;
}
template <int RW>
static bool mv_heads_reg_short_launch(const MvJob& b, int H, size_t ws, size_t xs, size_t ds, size_t ys, cudaStream_t s) {
#define MRS_(NC) { const int rpb = (mv_reg_threads() / 32) * RW, r8 = (b.n + rpb - 1) / rpb;                               \
                   const unsigned gx = (unsigned) std::max(1, std::min(r8, mv_reg_short_fit<NC, RW, true>() / std::max(1, H))); \
                   pdl_launch(mv_heads_reg_short_kernel<NC, RW>, dim3(gx, (unsigned) H), mv_reg_threads(), 0, s, b, ws, xs, ds, \
                              ys);                                                                                          \
                   return true; }
    if (b.ncol <= 1) MRS_(1)
    if (b.ncol <= 2) MRS_(2)
    if (b.ncol <= 3) MRS_(3)
    if (b.ncol <= 4) MRS_(4)
    if (b.ncol <= 5) MRS_(5)
    if (b.ncol <= 6) MRS_(6)
    if (b.ncol <= 8) MRS_(8)
#undef MRS_
    return false;
}
#endif
// (a window of 9 to 16 columns in two launches - the first 8, then the rest - where one launch would be the 16-column
//  kernel's: a row a warp, every column's activations read again for each row, a window of 10 tokens 28 ms where one
//  of 8 is 18.5 on eight RTX 5060 Ti.  A column's sums are its own, whatever goes beside it: the same bits.
//  MAYA_IQ_MV_SPLIT16=0: one launch, as before)
static bool mv_split16() {
    static const bool on = !(std::getenv("MAYA_IQ_MV_SPLIT16") && std::getenv("MAYA_IQ_MV_SPLIT16")[0] == '0');
    return on;
}
static bool mv_flat_on() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_IQ_MV_FLAT");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return dev_is_gfx90a();   // default on on gfx90a
    }();
    return on;
}
static bool q6k_ncb() {
    static const bool on = [] {
        const char* e = std::getenv("MAYA_IQ_Q6K_NCB");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return dev_is_gfx90a();   // default on on gfx90a (b.n <= 1024 per-block guard)
    }();
    return on;
}
static void fill_flat_offsets(const Jobs& J, int nj, int rows_per_blk, Jobs& LJ) {
    LJ = J;
    int at = 0;
    for (int i = 0; i < kMaxJobs; ++i) {
        LJ.blk_off[i] = at;
        if (i < nj) at += (J.j[i].n + rows_per_blk - 1) / rows_per_blk;
    }
    for (int i = nj; i <= kMaxJobs; ++i) LJ.blk_off[i] = at;
    LJ.flags |= kJobFlat;
}

template <int T>
void mv_nc(const Jobs& J, int nj, int max_n, int max_c, cudaStream_t s, bool wide = false) {
#if !defined(MAYA_USE_HIP)
    if constexpr (T == kQ8_0)
        if (wide && max_c > 8 && max_c <= 16 && mv_reg_on() && mv_split16()) {
            Jobs A = J, B{};
            int nb = 0, nb_n = 0, nb_c = 0;
            for (int i = 0; i < nj; ++i) {
                A.j[i].ncol = std::min(8, J.j[i].ncol);
                if (J.j[i].ncol > 8) {
                    MvJob b = J.j[i];
                    b.xq += (size_t) 8 * b.k;
                    b.xd += (size_t) 8 * (b.k / 32);
                    b.y += (size_t) 8 * b.ycs;
                    b.ncol -= 8;
                    nb_n = std::max(nb_n, b.n);
                    nb_c = std::max(nb_c, b.ncol);
                    B.j[nb++] = b;
                }
            }
            mv_nc<T>(A, nj, max_n, 8, s, wide);
            if (nb > 0) mv_nc<T>(B, nb, nb_n, nb_c, s, wide);
            return;
        }
#endif
    const dim3 grid((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
#if !defined(MAYA_USE_HIP)
    if constexpr (T == kQ8_0) {
        if (wide && mv_reg_on() && max_c <= 8 && max_c >= mv_reg_min()) {
            int max_k = 0;
            for (int i = 0; i < nj; ++i) max_k = std::max(max_k, J.j[i].k);
            if (max_k <= 256 && mv_reg_short_launch<4>(J, nj, max_c, s)) return;
            if (max_k > 256 && max_k <= 512 && mv_reg_short_launch<2>(J, nj, max_c, s)) return;
            if (max_k <= 1024 && mv_reg_launch<1>(J, nj, max_c, s)) return;
            if (max_k > 1024 && max_k <= 2048 && mv_reg_launch<2>(J, nj, max_c, s)) return;
            if (max_k > 2048 && max_k <= 3072 && mv_reg_launch<3>(J, nj, max_c, s)) return;
        }
    }
    if constexpr (T == kQ4_K) {
        static const bool q4k_mma_on = !(std::getenv("MAYA_IQ_Q4K_MMA") && std::atoi(std::getenv("MAYA_IQ_Q4K_MMA")) == 0);
        if (q4k_mma_on && sm80_ok() && max_c >= 4 && max_c <= 8) {
            const int sms = dev_sm_count();
            const int min_blocks = sms > 0 ? sms * 4 : 256;
            bool ok = true;
            int max_k = 0;
            int64_t total_blocks = 0;
            for (int i = 0; ok && i < nj; ++i) {
                ok = J.j[i].n >= 16 && J.j[i].k >= 256 && J.j[i].k <= 4096 && (J.j[i].k & 255) == 0 &&
                     (J.j[i].ld & 15) == 0 && ((uintptr_t) J.j[i].w & 15) == 0;
                max_k = std::max(max_k, J.j[i].k);
                total_blocks += (J.j[i].n + 15) / 16;
            }
            if (ok && total_blocks >= min_blocks) {
                const int wk = max_k <= 1024 ? 4 : 8;
                const size_t sm = ((size_t) 16 * (size_t) (max_k / 32) + (size_t) wk * 128) * sizeof(float);
                if (sm <= 48000) {
                    const dim3 gm((unsigned) ((max_n + 15) / 16), (unsigned) nj);
                    if (wk == 4) pdl_launch(mv_q4k_mma_kernel<4>, gm, 128, sm, s, J);
                    else pdl_launch(mv_q4k_mma_kernel<8>, gm, 256, sm, s, J);
                    return;
                }
            }
        }
        static const bool q4k_fast_on = !(std::getenv("MAYA_IQ_Q4K_FAST") && std::atoi(std::getenv("MAYA_IQ_Q4K_FAST")) == 0);
        if (q4k_fast_on && max_c >= 1 && max_c <= 8) {
            bool ok = true;
            int min_sb = 1 << 30, all_even = 1, all_div4 = 1;
            for (int i = 0; ok && i < nj; ++i) {
                ok = J.j[i].k >= 256 && (J.j[i].k & 255) == 0 && (J.j[i].ld & 15) == 0 &&
                     (((uintptr_t) J.j[i].w & 15u) == 0u);
                const int sb = J.j[i].k / 256;
                min_sb = std::min(min_sb, sb);
                if ((sb & 1) != 0) all_even = 0;
                if ((sb & 3) != 0) all_div4 = 0;
            }
            if (ok) {
                const int sms = dev_sm_count();
                const int min_blk = sms > 0 ? sms * 2 : 128;
                auto nblk = [&](int rpw) -> int64_t {
                    int64_t tot = 0;
                    for (int i = 0; i < nj; ++i) tot += (J.j[i].n + kWarps * rpw - 1) / (kWarps * rpw);
                    return tot;
                };
                int lpr = 0;
                if (all_div4 && min_sb >= 4 && nblk(2) >= min_blk) {
                    lpr = 16;
                } else if (all_even && min_sb >= 2 && nblk(4) >= min_blk) {
                    lpr = 8;
                } else if (min_sb <= 3 && nblk(8) >= min_blk) {
                    lpr = 4;
                }
#define Q4F_(LPR)                                                                                               \
                {                                                                                               \
                    constexpr int RPW = 32 / LPR;                                                               \
                    const dim3 gq((unsigned) ((max_n + kWarps * RPW - 1) / (kWarps * RPW)), (unsigned) nj);     \
                    if (max_c <= 1) pdl_launch(mv_q4k_fast_kernel<1, LPR>, gq, kThreads, 0, s, J);              \
                    else if (max_c <= 2) pdl_launch(mv_q4k_fast_kernel<2, LPR>, gq, kThreads, 0, s, J);         \
                    else if (max_c <= 3) pdl_launch(mv_q4k_fast_kernel<3, LPR>, gq, kThreads, 0, s, J);         \
                    else if (max_c <= 4) pdl_launch(mv_q4k_fast_kernel<4, LPR>, gq, kThreads, 0, s, J);         \
                    else if (max_c <= 6) pdl_launch(mv_q4k_fast_kernel<6, LPR>, gq, kThreads, 0, s, J);         \
                    else pdl_launch(mv_q4k_fast_kernel<8, LPR>, gq, kThreads, 0, s, J);                         \
                    return;                                                                                     \
                }
                if (lpr == 16) Q4F_(16)
                else if (lpr == 8) Q4F_(8)
                else if (lpr == 4) Q4F_(4)
#undef Q4F_
            }
        }
    }
#endif
    if constexpr (T == kQ4_0) {
        if (max_c <= 4) {
            int max_nsb = 0;
            for (int i = 0; i < nj; ++i) max_nsb = std::max(max_nsb, J.j[i].k / 32);
            if (max_nsb > 0 && max_nsb <= 4) {
                const dim3 g8((unsigned) ((max_n + kWarps * 8 - 1) / (kWarps * 8)), (unsigned) nj);
                if (max_c <= 1) pdl_launch(mv_q40_lpr_kernel<1, 8>, g8, kThreads, 0, s, J);
                else if (max_c <= 2) pdl_launch(mv_q40_lpr_kernel<2, 8>, g8, kThreads, 0, s, J);
                else pdl_launch(mv_q40_lpr_kernel<4, 8>, g8, kThreads, 0, s, J);
                return;
            }
            if (max_nsb > 4 && max_nsb <= 8) {
                const dim3 g4((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
                if (max_c <= 1) pdl_launch(mv_q40_lpr_kernel<1, 4>, g4, kThreads, 0, s, J);
                else if (max_c <= 2) pdl_launch(mv_q40_lpr_kernel<2, 4>, g4, kThreads, 0, s, J);
                else pdl_launch(mv_q40_lpr_kernel<4, 4>, g4, kThreads, 0, s, J);
                return;
            }
        }
    }
    static auto sm70_dev = []() -> bool {
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
        return false;
#else
        static std::atomic<signed char> known[64];
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            (void) cudaGetLastError();
            return false;
        }
        int v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int maj = 0, mn = 0;
            const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                            maj == 7 && mn == 0;
            (void) cudaGetLastError();
            v = ok ? 2 : 1;
            known[dev].store((signed char) v, std::memory_order_relaxed);
        }
        return v == 2;
#endif
    };
    if constexpr (T == kQ6_K) {
        static const int lpr8_env = [] {
            const char* v = std::getenv("MAYA_IQ_Q6_LPR8");
            if (v == nullptr || v[0] == '\0') return -1;
            return std::atoi(v) != 0 ? 1 : 0;
        }();
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
        const bool lpr8_on = lpr8_env < 0 ? true : (lpr8_env != 0);
#else
        const bool lpr8_on = lpr8_env < 0 ? sm70_dev() : (lpr8_env != 0);
#endif
#if defined(MAYA_USE_SYCL)
        if (lpr8_on && max_c <= 1 && max_n >= kWarps * 4) {
            bool ok = true;
            for (int i = 0; ok && i < nj; ++i) {
                const int nsb = J.j[i].k / 32;
                ok = nsb >= 8 && (nsb & 7) == 0 && (nsb & 31) != 0;
            }
            if (ok) {
                const dim3 g8((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
                pdl_launch(mv_q6k_lpr8_kernel<1>, g8, kThreads, 0, s, J);
                return;
            }
        }
#else
        if (lpr8_on && max_c <= 8 && max_n >= kWarps * 4) {
            bool ok = true;
            for (int i = 0; ok && i < nj; ++i) {
                const int nsb = J.j[i].k / 32;
                ok = nsb >= 8 && (nsb & 7) == 0 && (nsb & 31) != 0;
            }
            if (ok) {
                const dim3 g8((unsigned) ((max_n + kWarps * 4 - 1) / (kWarps * 4)), (unsigned) nj);
                if (max_c <= 1) pdl_launch(mv_q6k_lpr8_kernel<1>, g8, kThreads, 0, s, J);
                else if (max_c <= 2) pdl_launch(mv_q6k_lpr8_kernel<2>, g8, kThreads, 0, s, J);
                else if (max_c <= 3) pdl_launch(mv_q6k_lpr8_kernel<3>, g8, kThreads, 0, s, J);
                else if (max_c <= 4) pdl_launch(mv_q6k_lpr8_kernel<4>, g8, kThreads, 0, s, J);
                else if (max_c <= 6) pdl_launch(mv_q6k_lpr8_kernel<6>, g8, kThreads, 0, s, J);
                else if (max_c <= 7) pdl_launch(mv_q6k_lpr8_kernel<7>, g8, kThreads, 0, s, J);
                else pdl_launch(mv_q6k_lpr8_kernel<8>, g8, kThreads, 0, s, J);
                return;
            }
        }
#endif
    }
    if constexpr (T == kQ8_0) {
        static const bool q8_shx_on = [] {
            const char* e = std::getenv("MAYA_IQ_Q8_SHX");
            if (e != nullptr && *e) return std::atoi(e) != 0;
            return dev_is_gfx90a();
        }();
        if (q8_shx_on && wide && max_c >= 2 && max_c <= 8) {
            bool all16 = true, all32 = true;
            for (int i = 0; i < nj; ++i) {
                const int nsb = J.j[i].k / 32;
                all16 = all16 && nsb >= 16 && (nsb & 31) == 16;
                all32 = all32 && nsb >= 32 && (nsb & 31) == 0;
            }
            if (all16 || all32) {
#define Q8S_(NC, LP) pdl_launch(mv_q8_shx_kernel<NC, LP>, g, kThreads, 0, s, J)
                if (all16) {
                    const dim3 g((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                    if (max_c <= 2) Q8S_(2, true);
                    else if (max_c <= 3) Q8S_(3, true);
                    else if (max_c <= 4) Q8S_(4, true);
                    else if (max_c <= 5) Q8S_(5, true);
                    else if (max_c <= 6) Q8S_(6, true);
                    else if (max_c <= 7) Q8S_(7, true);
                    else Q8S_(8, true);
                    return;
                }
                {
                    const dim3 g((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
                    if (max_c <= 2) Q8S_(2, false);
                    else if (max_c <= 3) Q8S_(3, false);
                    else if (max_c <= 4) Q8S_(4, false);
                    else if (max_c <= 5) Q8S_(5, false);
                    else if (max_c <= 6) Q8S_(6, false);
                    else if (max_c <= 7) Q8S_(7, false);
                    else Q8S_(8, false);
                    return;
                }
#undef Q8S_
            }
        }
        static const int q8_lpr16_env = [] {
            const char* v = std::getenv("MAYA_IQ_Q8_LPR16");
            if (v == nullptr || v[0] == '\0') return -1;
            return std::atoi(v) != 0 ? 1 : 0;
        }();
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
        const bool q8_lpr16_on = q8_lpr16_env < 0 ? true : (q8_lpr16_env != 0);
#else
        const bool q8_lpr16_on = q8_lpr16_env < 0 ? sm70_dev() : (q8_lpr16_env != 0);
#endif
        if (q8_lpr16_on && wide && max_c <= 8 && max_n >= kWarps * 2) {
            bool ok = true;
            for (int i = 0; ok && i < nj; ++i) {
                const int nsb = J.j[i].k / 32;
                ok = nsb >= 16 && (nsb & 31) == 16;
            }
            if (ok) {
                const dim3 g16((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
                Jobs LJ = J;
                dim3 gl = g16;
                if (mv_flat_on()) {
                    fill_flat_offsets(J, nj, kWarps * 2, LJ);
                    gl = dim3((unsigned) LJ.blk_off[nj], 1u);
                }
                if (max_c <= 1) pdl_launch(mv_q8_lpr16_kernel<1>, gl, kThreads, 0, s, LJ);
                else if (max_c <= 2) pdl_launch(mv_q8_lpr16_kernel<2>, gl, kThreads, 0, s, LJ);
                else if (max_c <= 3) pdl_launch(mv_q8_lpr16_kernel<3>, gl, kThreads, 0, s, LJ);
                else if (max_c <= 4) pdl_launch(mv_q8_lpr16_kernel<4>, gl, kThreads, 0, s, LJ);
                else if (max_c <= 6) pdl_launch(mv_q8_lpr16_kernel<6>, gl, kThreads, 0, s, LJ);
                else if (max_c <= 7) pdl_launch(mv_q8_lpr16_kernel<7>, gl, kThreads, 0, s, LJ);
                else pdl_launch(mv_q8_lpr16_kernel<8>, gl, kThreads, 0, s, LJ);
                return;
            }
        }
    }
#if defined(MAYA_USE_SYCL)
    if constexpr (T == kQ6_K) {
        if (max_c <= 1 && rows_a_warp(max_n, max_c, true) == 2 && max_n >= kWarps * 2) {
            const dim3 gr((unsigned) ((max_n + kWarps * 2 - 1) / (kWarps * 2)), (unsigned) nj);
            pdl_launch(mv_rows_kernel<T, 1, 2, false>, gr, kThreads, 0, s, J);
            return;
        }
    }
#else
    if constexpr (T == kQ6_K || T == kQ8_0) {   // (R rows a warp: mv_rows_kernel - mv_kernel's columns, sums and order)
        const int R = rows_a_warp(max_n, max_c, T == kQ6_K);
        const bool wd = T == kQ8_0 && wide;
        static const int hold_mode_env = [] {
            const char* v = std::getenv("MAYA_IQ_MV_HOLD");
            if (v == nullptr || v[0] == '\0') return -1;
            if (std::strcmp(v, "auto") == 0) return 3;
            return std::atoi(v);
        }();
        int hold_mode = hold_mode_env;
        if (hold_mode < 0) {
#if defined(MAYA_USE_HIP)
            // Adaptive HIP default: R=1 HOLD=true (mode 4) on integrated / <=60-CU GPUs; occupancy-checked auto (mode 3) on wider discrete GPUs.
            static std::atomic<signed char> hm_dev[64];
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                int m = hm_dev[dev].load(std::memory_order_relaxed);
                if (m == 0) {
                    int integ = 0, sms = 0;
                    (void) cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
                    sms = dev_effective_cus(dev);
                    m = (integ != 0 || (sms > 0 && sms <= 60)) ? 4 : 3;
                    hm_dev[dev].store((signed char) m, std::memory_order_relaxed);
                }
                hold_mode = m;
            } else {
                hold_mode = 3;
            }
#else
            hold_mode = sm70_dev() ? 4 : 1;
#endif
        }
        bool hold56 = hold_mode == 1;
        for (int i = 0; hold56 && i < nj; ++i) hold56 = J.j[i].k > 4096 || J.j[i].k <= 1024;
        auto hold_occ_wins = [](auto k_hold, auto k_nohold, std::atomic<signed char> (&cache)[64]) -> bool {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
            int v = cache[dev].load(std::memory_order_relaxed);
            if (v == 0) {
                int oh = 0, on = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oh, k_hold, kThreads, 0) != cudaSuccess ||
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&on, k_nohold, kThreads, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    v = 1;
                } else {
                    v = oh >= on ? 2 : 1;
                }
                cache[dev].store((signed char) v, std::memory_order_relaxed);
            }
            return v == 2;
        };
        static const bool q6k_sh = [] {
            const char* e = std::getenv("MAYA_IQ_Q6K_SH");
            if (e && *e) return std::atoi(e) != 0;
#if defined(MAYA_USE_HIP)
            return true;
#else
            return false;
#endif
        }();
        static const bool q6k_sh1 = [] {
            const char* e = std::getenv("MAYA_IQ_Q6K_SH1");
            if (e && *e) return std::atoi(e) != 0;
            return q6k_sh;
        }();
#define MR_(NC)                                                                                                         \
    {                                                                                                                   \
        const dim3 g2((unsigned) ((max_n + kWarps * R - 1) / (kWarps * R)), (unsigned) nj);                             \
        if constexpr (T == kQ6_K && NC >= 1 && NC <= 8) {                                                               \
            if (hold_mode == 4) {                                                                                       \
                const dim3 g1((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);                               \
                if constexpr (NC >= 2) {                                                                                \
                    if (q6k_sh) {                                                                                       \
                        pdl_launch(mv_rows_kernel<T, NC, 1, false, true, true>, g1, kThreads, 0, s, J);                 \
                        return;                                                                                         \
                    }                                                                                                   \
                } else if constexpr (NC == 1) {                                                                         \
                    if (q6k_sh1) {                                                                                      \
                        pdl_launch(mv_rows_kernel<T, 1, 1, false, true, true>, g1, kThreads, 0, s, J);                  \
                        return;                                                                                         \
                    }                                                                                                   \
                }                                                                                                       \
                pdl_launch(mv_rows_kernel<T, NC, 1, false, true>, g1, kThreads, 0, s, J);                               \
                return;                                                                                                 \
            }                                                                                                           \
        }                                                                                                               \
        if constexpr (T == kQ6_K && NC >= 1 && NC <= 8) {                                                               \
            static std::atomic<signed char> occ_cache[64];                                                              \
            const bool use_hold = R == 2 &&                                                                             \
                                  (hold_mode == 2 ||                                                                    \
                                   (hold_mode == 3 &&                                                                   \
                                    hold_occ_wins(mv_rows_kernel<T, NC, 2, false, true>,                                \
                                                  mv_rows_kernel<T, NC, 2, false, false>, occ_cache)) ||                \
                                   ((NC == 5 || NC == 6 || NC == 7 || NC == 8) && hold56));                             \
            if (use_hold) {                                                                                             \
                pdl_launch(mv_rows_kernel<T, NC, 2, false, true>, g2, kThreads, 0, s, J);                               \
                return;                                                                                                 \
            }                                                                                                           \
        }                                                                                                               \
        if (R == 4) {                                                                                                   \
            if (wd) pdl_launch(mv_rows_kernel<T, NC, 4, true>, g2, kThreads, 0, s, J);                                 \
            else pdl_launch(mv_rows_kernel<T, NC, 4>, g2, kThreads, 0, s, J);                                          \
        } else {                                                                                                        \
            if (wd) pdl_launch(mv_rows_kernel<T, NC, 2, true>, g2, kThreads, 0, s, J);                                 \
            else pdl_launch(mv_rows_kernel<T, NC, 2>, g2, kThreads, 0, s, J);                                          \
        }                                                                                                               \
        return;                                                                                                         \
    }
        if (R > 1) {
            if (max_c <= 1) MR_(1)
            if (max_c <= 2) MR_(2)
            if (max_c <= 3) MR_(3)
            if (max_c <= 4) MR_(4)
            if (max_c <= 5 && mv56()) MR_(5)
            if (max_c <= 6 && mv56()) MR_(6)
            if (max_c <= 7 && mv8()) MR_(7)
            if (max_c <= 8 && mv8()) MR_(8)
        } else if constexpr (T == kQ6_K) {
            // Even when a single-job or small-N Q6_K matrix keeps R=1 (e.g., wo_a[0..15], wq_a, wkv),
            // HOLD=true with decode_q6k_u6 cuts VGPRs from ~110 -> ~49 (higher occupancy) and eliminates
            // per-weight -32 sign extension with bit-identical results.
            if ((hold_mode == 2 || hold_mode == 3 || hold_mode == 4) && max_c >= 1 && max_c <= 8) {
                const dim3 g1((unsigned) ((max_n + kWarps - 1) / kWarps), (unsigned) nj);
                const bool use_flat_g1 = mv_flat_on() && max_c <= 1;
                Jobs LJ = J;
                if (use_flat_g1) fill_flat_offsets(J, nj, kWarps, LJ);
                const dim3 g1orig = g1;
                const dim3 gg = use_flat_g1 ? dim3((unsigned) LJ.blk_off[nj], 1u) : g1orig;
                const Jobs& JJ = use_flat_g1 ? LJ : J;
                if (max_c <= 1) {
                    if (q6k_sh1) pdl_launch(mv_rows_kernel<T, 1, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 1, 1, false, true>, gg, kThreads, 0, s, JJ);
                } else if (max_c <= 2) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 2, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 2, 1, false, true>, g1, kThreads, 0, s, J);
                } else if (max_c <= 3) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 3, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 3, 1, false, true>, g1, kThreads, 0, s, J);
                } else if (max_c <= 4) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 4, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 4, 1, false, true>, g1, kThreads, 0, s, J);
                } else if (max_c <= 5) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 5, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 5, 1, false, true>, g1, kThreads, 0, s, J);
                } else if (max_c <= 6) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 6, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 6, 1, false, true>, g1, kThreads, 0, s, J);
                } else if (max_c <= 7) {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 7, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 7, 1, false, true>, g1, kThreads, 0, s, J);
                } else {
                    if (q6k_sh) pdl_launch(mv_rows_kernel<T, 8, 1, false, true, true>, gg, kThreads, 0, s, JJ);
                    else pdl_launch(mv_rows_kernel<T, 8, 1, false, true>, g1, kThreads, 0, s, J);
                }
                return;
            }
        }
#undef MR_
    }
#endif
    if constexpr (T == kQ8_0)
        if (wide && mv56() && mv8()) {   // (every job's blocks readable in aligned words: mv's check)
            if (max_c <= 1) pdl_launch(mv_kernel<T, 1, true>, grid, kThreads, 0, s, J);
            else if (max_c <= 4) pdl_launch(mv_kernel<T, 4, true>, grid, kThreads, 0, s, J);
            else if (max_c <= 5) pdl_launch(mv_kernel<T, 5, true>, grid, kThreads, 0, s, J);
            else if (max_c <= 6) pdl_launch(mv_kernel<T, 6, true>, grid, kThreads, 0, s, J);
            else if (max_c <= 8) pdl_launch(mv_kernel<T, 8, true>, grid, kThreads, 0, s, J);
            else pdl_launch(mv_kernel<T, 16, true>, grid, kThreads, 0, s, J);
            return;
        }
    if (max_c <= 1) pdl_launch(mv_kernel<T, 1>, grid, kThreads, 0, s, J);
    else if (max_c <= 4) pdl_launch(mv_kernel<T, 4>, grid, kThreads, 0, s, J);
    else if (max_c <= 5 && mv56()) pdl_launch(mv_kernel<T, 5>, grid, kThreads, 0, s, J);
    else if (max_c <= 6 && mv56()) pdl_launch(mv_kernel<T, 6>, grid, kThreads, 0, s, J);
    else if (max_c <= 8 && mv8()) pdl_launch(mv_kernel<T, 8>, grid, kThreads, 0, s, J);
    else pdl_launch(mv_kernel<T, 16>, grid, kThreads, 0, s, J);
}
// MAYA_IQ_MV_RW: mv_heads_rows_kernel for short heads (the same bits); unset: on with AMD's gfx1100 and NVIDIA's Volta,
// where it was measured (3 x RX 7900 XTX: Hy4's k_b / v_b GEMVs a third faster, a window 0.5%; a V100: a window 2%),
// off with other GPUs; 1 / 0: on / off on any GPU.  set_mv_rows: the tests' override
std::atomic<int> g_mv_rows{-1};
bool mv_rows() {
    const int o = g_mv_rows.load(std::memory_order_relaxed);
    if (o >= 0) return o != 0;
    static const int env = [] {
        const char* e = std::getenv("MAYA_IQ_MV_RW");
        return e && e[0] != '\0' ? (e[0] != '0' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if defined(MAYA_USE_HIP)
    static signed char known[64] = {};
    int dev = -1;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        cudaDeviceProp p;
        known[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                             (std::strncmp(p.gcnArchName, "gfx11", 5) == 0
#if defined(MAYA_HIP_WAVE64)
                              || std::strncmp(p.gcnArchName, "gfx90a", 6) == 0
#endif
                                      )
                         ? 1
                         : -1;
    }
    return known[dev] == 1;
#else
    // (Volta: on - a V100, Hy4-Flash's k_b / v_b heads: a decode window's verify 38.4-39.1 -> 37.8 ms, 61.1 -> 62.6 tok/s,
    //  the same tokens; other NVIDIA GPUs not measured: off)
    static signed char known[64] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (known[dev] == 0) {
        int major = 0;
        known[dev] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 7 ? 1 : -1;
        (void) cudaGetLastError();
    }
    return known[dev] == 1;
#endif
}
template <int T, int RW>
void mv_heads_rows_nc(const MvJob& b, int H, size_t ws, size_t xs, size_t ds, size_t ys, cudaStream_t s) {
    const dim3 grid((unsigned) ((b.n + kWarps * RW - 1) / (kWarps * RW)), (unsigned) H);
    static const bool hu6 = [] {
        const char* e = std::getenv("MAYA_IQ_HU6");
        if (e != nullptr && *e != '\0') return std::atoi(e) != 0;
        return dev_is_gfx90a();
    }();
    if (b.ncol <= 1) {
        if (hu6 && (T == kQ6_K || (T == kQ8_0 && b.w != nullptr && ((uintptr_t) b.w & 3u) == 0 && b.k % 64 == 0 &&
                                 b.ld == (size_t) b.k / 32 * 34))) {
            pdl_launch(mv_heads_rows_kernel<T, 1, RW, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            return;
        }
        pdl_launch(mv_heads_rows_kernel<T, 1, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
        return;
    }
    else if (b.ncol <= 4) pdl_launch(mv_heads_rows_kernel<T, 4, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 5 && mv56()) pdl_launch(mv_heads_rows_kernel<T, 5, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 6 && mv56()) pdl_launch(mv_heads_rows_kernel<T, 6, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 8 && mv56()) pdl_launch(mv_heads_rows_kernel<T, 8, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else pdl_launch(mv_heads_rows_kernel<T, 16, RW>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
}
template <int T>
void mv_heads_nc(const MvJob& b, int H, size_t ws, size_t xs, size_t ds, size_t ys, cudaStream_t s, bool wide = false) {
#if !defined(MAYA_USE_HIP)
    if constexpr (T == kQ8_0 || T == kQ6_K)
        if (b.ncol > 8 && b.ncol <= 16 && mv_reg_on() && mv_split16()) {   // (mv_nc's two launches: the same bits)
            MvJob a = b, c = b;
            a.ncol = 8;
            c.xq += (size_t) 8 * b.k;
            c.xd += (size_t) 8 * (b.k / 32);   // (the activations' scales: one a 32 values, whatever the weights' type)
            c.y += (size_t) 8 * b.ycs;
            c.ncol = b.ncol - 8;
            mv_heads_nc<T>(a, H, ws, xs, ds, ys, s, wide);
            mv_heads_nc<T>(c, H, ws, xs, ds, ys, s, wide);
            return;
        }
#endif
    if constexpr (kMvRows<T>) {
        const int nsb = b.k / 32;
        if (nsb <= 8 && b.n % 4 == 0 && mv_rows()) return mv_heads_rows_nc<T, 4>(b, H, ws, xs, ds, ys, s);
        if (nsb <= 16 && b.n % 2 == 0 && mv_rows()) return mv_heads_rows_nc<T, 2>(b, H, ws, xs, ds, ys, s);
    }
    const dim3 grid((unsigned) ((b.n + kWarps - 1) / kWarps), (unsigned) H);
#if !defined(MAYA_USE_HIP)
    if constexpr (T == kQ8_0)
        if (wide && mv_reg_on() && b.ncol <= 8 && b.ncol >= mv_reg_min()) {
            if (b.k <= 256 && mv_heads_reg_short_launch<4>(b, H, ws, xs, ds, ys, s)) return;
            if (b.k > 256 && b.k <= 512 && mv_heads_reg_short_launch<2>(b, H, ws, xs, ds, ys, s)) return;
            if (b.k <= 1024 && mv_heads_reg_launch<1>(b, H, ws, xs, ds, ys, s)) return;
            if (b.k > 1024 && b.k <= 2048 && mv_heads_reg_launch<2>(b, H, ws, xs, ds, ys, s)) return;
            if (b.k > 2048 && b.k <= 3072 && mv_heads_reg_launch<3>(b, H, ws, xs, ds, ys, s)) return;
        }
#endif
    if constexpr (T == kQ8_0)
        if (wide && mv56()) {
            if (b.ncol <= 1) pdl_launch(mv_heads_kernel<T, 1, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            else if (b.ncol <= 4) pdl_launch(mv_heads_kernel<T, 4, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            else if (b.ncol <= 5) pdl_launch(mv_heads_kernel<T, 5, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            else if (b.ncol <= 6) pdl_launch(mv_heads_kernel<T, 6, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            else if (b.ncol <= 8) pdl_launch(mv_heads_kernel<T, 8, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            else pdl_launch(mv_heads_kernel<T, 16, true>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
            return;
        }
    if (b.ncol <= 1) pdl_launch(mv_heads_kernel<T, 1>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 4) pdl_launch(mv_heads_kernel<T, 4>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 5 && mv56()) pdl_launch(mv_heads_kernel<T, 5>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 6 && mv56()) pdl_launch(mv_heads_kernel<T, 6>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else if (b.ncol <= 8 && mv56()) pdl_launch(mv_heads_kernel<T, 8>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
    else pdl_launch(mv_heads_kernel<T, 16>, grid, kThreads, 0, s, b, ws, xs, ds, ys);
}

}  // namespace

bool supported(int t) { return t != kQ6_K && t != kQ8_0 && block_bytes(t) > 0; }
bool down_supported(int t) { return expert_supported(t); }
bool expert_supported(int t) { return t == kQ6_K || t == kQ8_0 || supported(t); }
bool mv_supported(int t) { return block_bytes(t) > 0; }

int block_bytes(int t) {
    switch (t) {
        case kQ6_K: return Ty<kQ6_K>::B;
        case kQ8_0: return Ty<kQ8_0>::B;
        case kIQ2_XXS: return Ty<kIQ2_XXS>::B;
        case kIQ2_XS: return Ty<kIQ2_XS>::B;
        case kQ5_K: return Ty<kQ5_K>::B;
        case kIQ2_S: return Ty<kIQ2_S>::B;
        case kIQ3_XXS: return Ty<kIQ3_XXS>::B;
        case kIQ3_S: return Ty<kIQ3_S>::B;
        case kIQ4_XS: return Ty<kIQ4_XS>::B;
        case kQ4_K: return Ty<kQ4_K>::B;
        case kQ2_K: return Ty<kQ2_K>::B;
        case kQ3_K: return Ty<kQ3_K>::B;
        case kIQ1_S: return Ty<kIQ1_S>::B;
        case kIQ1_M: return Ty<kIQ1_M>::B;
        case kIQ4_NL: return Ty<kIQ4_NL>::B;
        case kQ4_0: return Ty<kQ4_0>::B;
        default: return 0;
    }
}

const char* name(int t) {
    switch (t) {
        case kQ6_K: return "Q6_K";
        case kQ8_0: return "Q8_0";
        case kIQ2_XXS: return "IQ2_XXS";
        case kIQ2_XS: return "IQ2_XS";
        case kQ5_K: return "Q5_K";
        case kIQ2_S: return "IQ2_S";
        case kIQ3_XXS: return "IQ3_XXS";
        case kIQ3_S: return "IQ3_S";
        case kIQ4_XS: return "IQ4_XS";
        case kQ4_K: return "Q4_K";
        case kQ2_K: return "Q2_K";
        case kQ3_K: return "Q3_K";
        case kIQ1_S: return "IQ1_S";
        case kIQ1_M: return "IQ1_M";
        case kIQ4_NL: return "IQ4_NL";
        case kQ4_0: return "Q4_0";
        default: return "?";
    }
}

bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (!k_whole(a.n_embd, 0, a.tg, a.tu, 0) || a.n_ff % (kWarps * kGuRW) != 0) return false;
    const dim3 grid((unsigned) (a.n_ff / (kWarps * kGuRW)), (unsigned) groups);
    if (a.act != kActSwiglu) {   // MiniMax's swigluoai: one pass, or (gate and up of different types) two
        if (a.tu == 0 || a.tu == a.tg) {
#define GO_(T) gu_ne<T, 1>(a, grid, ne_max, s)
            DS4_IQ_SWITCH(a.tg, GO_)
#undef GO_
            return true;
        }
#define GO2_(T) gu_ne<T, 2>(a, grid, ne_max, s)
        DS4_IQ_SWITCH(a.tg, GO2_)
#undef GO2_
#define GO3_(T) gu_ne<T, 3>(a, grid, ne_max, s)
        DS4_IQ_SWITCH(a.tu, GO3_)
#undef GO3_
        return true;
    }
    if (a.tu != 0 && a.tu != a.tg) {   // the clamped SwiGLU, gate and up of different types (maya-ling's): two passes
        if (!expert_supported(a.tg) || !expert_supported(a.tu)) return false;
#define GS2_(T) gu_ne<T, 2>(a, grid, ne_max, s)
        DS4_IQ_SWITCH_EXP(a.tg, GS2_)
#undef GS2_
#define GS3_(T) gu_ne<T, 3>(a, grid, ne_max, s)
        DS4_IQ_SWITCH_EXP(a.tu, GS3_)
#undef GS3_
        return true;
    }
#define GU_(T) gu_ne<T>(a, grid, ne_max, s)
    DS4_IQ_SWITCH_EXP(a.tg, GU_)
#undef GU_
    return true;
}

bool down(const Args& a, int groups, int ne_max, cudaStream_t s) {
    if (a.n_ff % block_values(a.td) != 0 || a.n_embd % (kWarps * kDnRW) != 0) return false;
    const dim3 grid((unsigned) (a.n_embd / (kWarps * kDnRW)), (unsigned) groups);
#define DN_(T) dn_ne<T>(a, grid, ne_max, s)
    DS4_IQ_SWITCH_EXP(a.td, DN_)
#undef DN_
    return true;
}

int light_rows(int max_rows) { return light_max_rows(max_rows); }
bool light_gate_up(const SetArgs& a, cudaStream_t s) {   // (both roles' blocks whole, as for the down)
    if (a.n_exp > kLightMaxExp || !light_on() || !k_whole(a.n_embd, a.n_ff, a.tg, a.tu, a.td)) return false;
    return light_set(a, true, s);
}
bool light_down(const SetArgs& a, cudaStream_t s) {
    if (a.n_exp > kLightMaxExp || !light_on() || !k_whole(a.n_embd, a.n_ff, a.tg, a.tu, a.td)) return false;
    return light_set(a, false, s);
}

void set_mv_rows(int on) { g_mv_rows.store(on < 0 ? -1 : on ? 1 : 0, std::memory_order_relaxed); }
bool mv_rows_on() { return mv_rows(); }
bool persist_on() {
#if !DS4_IQ_PERSIST_BUILD
    return false;
#else
    const int t = g_persist_set.load(std::memory_order_relaxed);
    if (t >= 0) return t != 0;
    const int e = persist_env();
    if (e == -2) return persist_dev_auto();
    return e >= 0 ? e != 0 : persist_dev_default();
#endif
}
void set_persist(int on) { g_persist_set.store(on < 0 ? -1 : on != 0 ? 1 : 0, std::memory_order_relaxed); }

#if defined(MAYA_USE_HIP)
namespace {
thread_local int mmq_rows = 0;
thread_local const int* mmq_host_bounds = nullptr;
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
const int* mmq_host_bounds_ptr() { return mmq_host_bounds; }
#endif
}
MmqRowsScope::MmqRowsScope(int rows, const int* bounds)
    : previous_rows_(mmq_rows), previous_bounds_(mmq_host_bounds) {
    mmq_rows = rows;
    mmq_host_bounds = bounds;
}
MmqRowsScope::~MmqRowsScope() {
    mmq_rows = previous_rows_;
    mmq_host_bounds = previous_bounds_;
}
#endif

#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)
// Prompt expert sets through the existing GLM MMQ path (HIP, opt-in).
// The same q8_1/MMA path the GLM prompt uses (maya::prefill::mmq): the packed expert is read once, activations are
// rounded to q8_1, and the products run on int8 tensor cores.  Opt-in (MAYA_DS4_EXPERT_MMQ=1), sets of at least 32 rows;
// smaller sets, unsupported shapes/types and allocation failure keep the FP32 tiled kernel above.  MMQ launches a kernel a
// matrix an expert, so an IQ1_S set's experts of few rows stay on the light kernels and the tiles (mmq_min_rows).
namespace {

constexpr int kMmqCap = 32768;  // maximum compact rows in one prompt set
bool mmq_on() {
    static const bool enabled = [] {
        const char* e = std::getenv("MAYA_DS4_EXPERT_MMQ");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return enabled;
}

// the rows an expert needs to take MMQ; the set's others stay on the light kernels and the tiles, after it.
// MAYA_DS4_EXPERT_MMQ_MIN sets it (1: every expert of the set); unset: 32 for IQ1_S, every expert for the other types
int mmq_min_rows(int type) {
    static const int set = [] {
        const char* e = std::getenv("MAYA_DS4_EXPERT_MMQ_MIN");
        if (e == nullptr) return 0;
        const int n = std::atoi(e);
        return n <= 1 ? 1 : std::max(n, kLightRows + 1);   // (the light kernels take every expert of up to kLightRows)
    }();
    return set > 0 ? set : type == kIQ1_S ? 32 : 1;
}
// the most rows of the set's experts MMQ leaves out (0: none)
int mmq_rest_rows(const SetArgs& a, int type) {
    int rest = 0;
    for (int e = 0; e < a.n_exp; ++e) {
        const int cnt = mmq_host_bounds[e + 1] - mmq_host_bounds[e];
        if (cnt < mmq_min_rows(type)) rest = std::max(rest, cnt);
    }
    return rest;
}

bool mmq_wanted(const SetArgs& a, bool gate_up) {
    // (skip_ge: the rest of a set MMQ has run, set_gate_up / set_down)
    if (!mmq_on() || a.skip_ge > 0 || a.max_rows < 32 || a.n_exp <= 0 || a.n_exp > 512 || !mmq_host_bounds || mmq_rows <= 0)
        return false;
    if (mmq_host_bounds[0] != a.row0 || mmq_host_bounds[a.n_exp] - a.row0 != mmq_rows) return false;
    for (int i = 0; i < a.n_exp; ++i) {
        const int rows = mmq_host_bounds[i + 1] - mmq_host_bounds[i];
        if (rows < 0 || rows > a.max_rows) return false;
    }
    if (a.n_embd != 5120 || a.n_ff != 2304) return false;   // the DS4 pack's geometry
    if (a.ldx < (gate_up ? a.n_embd : a.n_ff) || a.ldo < (gate_up ? a.n_ff : a.n_embd)) return false;
    if (gate_up && a.ldx % 4 != 0) return false;   // the MMQ quantizer loads float4s
    if (gate_up ? (a.xf == nullptr || a.h == nullptr) : (a.xh == nullptr || a.y == nullptr)) return false;
    if (gate_up && a.tu != 0 && a.tu != a.tg) return false;   // (MMQ's gate / up: one type for both)
    const int type = gate_up ? a.tg : a.td;
    if (type != kIQ2_S && type != kIQ2_XXS && type != kIQ3_S && type != kIQ3_XXS && type != kIQ1_S) return false;
    if (a.max_rows < mmq_min_rows(type)) return false;   // (no expert of the set would take it)
    if (!maya::prefill::mmq::built() || !maya::prefill::mmq::supported(gate_up ? a.tg : a.td)) return false;
    return true;
}

void mmq_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "DeepSeek expert MMQ %s failed: %s\n", operation, cudaGetErrorString(error));
        std::abort();
    }
}

bool mmq_resource_ok(cudaError_t error) {
    if (error == cudaSuccess) return true;
    if (error != cudaErrorMemoryAllocation) mmq_check(error, "scratch setup");
    // Only an allocation shortage is a supported fallback. Do not hide an asynchronous execution error.
    const cudaError_t last = cudaGetLastError();
    if (last != cudaSuccess && last != cudaErrorMemoryAllocation) mmq_check(last, "scratch allocation");
    return false;
}

bool mmq_alloc(void** ptr, size_t bytes) {
    return mmq_resource_ok(cudaMalloc(ptr, bytes));
}

struct MmqScratch {
    int device;
    cudaEvent_t ready = nullptr;
    bool recorded = false;
    maya::prefill::mmq::Context* ctx = nullptr;
    explicit MmqScratch(int dev) : device(dev) {}
    ~MmqScratch() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        release();
        delete ctx;
        if (ready) (void) cudaEventDestroy(ready);
        if (previous != device) (void) cudaSetDevice(previous);
    }

    void* xq = nullptr;
    float* gu = nullptr;
    float* hf = nullptr;
    int* b = nullptr;
    int* ids = nullptr;
    int rows = 0;

    bool ensure(int nrows, int ne) {
        if (nrows <= 0 || nrows > kMmqCap || ne <= 0 || ne > 512) return false;
        if (!ready) {
            cudaEvent_t created = nullptr;
            if (!mmq_resource_ok(cudaEventCreateWithFlags(&created, cudaEventDisableTiming))) return false;
            ready = created;
        }
        if (rows >= nrows && b != nullptr) return true;   // grow only
        release();
        const size_t q8 = maya::prefill::mmq::q8_bytes(nrows, 5120);
        if (!mmq_alloc(&xq, q8) ||
            !mmq_alloc((void**) &gu, (size_t) nrows * 2 * 2304 * sizeof(float)) ||
            !mmq_alloc((void**) &hf, (size_t) nrows * 2304 * sizeof(float)) ||
            !mmq_alloc((void**) &b, (size_t) 513 * sizeof(int)) ||
            !mmq_alloc((void**) &ids, (size_t) (nrows + 256) * sizeof(int))) {
            release();
            return false;
        }
        if (!ctx) ctx = new maya::prefill::mmq::Context();
        rows = nrows;
        return true;
    }
    void release() {
        if (xq) (void) cudaFree(xq);
        if (gu) (void) cudaFree(gu);
        if (hf) (void) cudaFree(hf);
        if (b) (void) cudaFree(b);
        if (ids) (void) cudaFree(ids);
        xq = nullptr; gu = nullptr; hf = nullptr; b = nullptr; ids = nullptr; rows = 0;
    }
};

// A thread owns its contexts; each device/stream owns separate buffers and a separate GGML fixup pool.
// A completion event also orders reuse if the runtime recycles a destroyed stream's handle.
MmqScratch& mmq_scratch(int device, cudaStream_t stream) {
    using Key = std::pair<int, uintptr_t>;
    thread_local std::map<Key, std::unique_ptr<MmqScratch>> states;
    auto& state = states[{device, reinterpret_cast<uintptr_t>(stream)}];
    if (!state) state = std::make_unique<MmqScratch>(device);
    return *state;
}

__global__ void mmq_shift_bounds(const int* src, int* dst, int n, int row0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) dst[i] = src[i] - row0;
}

__global__ void mmq_iota(int* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

__global__ void mmq_half_float(const uint16_t* __restrict__ h, float* __restrict__ f, int rows, int cols, int ld) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i - r * cols;
    f[i] = __half2float(__ushort_as_half(h[(size_t) r * ld + c]));
}

// gate/up rows [r][2 nff] -> FP16 SwiGLU at h[r*ldo + c], the same clamp and rounding order as set_kernel.
__global__ void mmq_epilogue(const float* __restrict__ g, uint16_t* __restrict__ h, int rows, int nff, int ldo,
                             float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nff) return;
    const int r = i / nff, c = i - r * nff;
#ifdef MAYA_LING_SWIGLU   // (maya-ling only)
    const float g0 = g[(size_t) r * 2 * nff + c];
    const float u0 = g[(size_t) r * 2 * nff + nff + c];
    float v;
    if (limit > 0.0f) {
        const float gv = fminf(g0, limit);
        const float uv = fminf(fmaxf(u0, -limit), limit);
        v = gv / (1.0f + __expf(-gv)) * uv;
    } else if (limit < 0.0f) {
        const float L = -limit;
        v = fminf(g0 / (1.0f + __expf(-g0)), L) * fminf(fmaxf(u0, -L), L);
    } else {
        v = g0 / (1.0f + __expf(-g0)) * u0;
    }
#else
    const float gv = fminf(g[(size_t) r * 2 * nff + c], limit);
    const float uv = fminf(fmaxf(g[(size_t) r * 2 * nff + nff + c], -limit), limit);
    const float v = gv / (1.0f + __expf(-gv)) * uv;
#endif
    h[(size_t) r * ldo + c] = __half_as_ushort(__float2half_rn(v));
}

bool mmq_gate_up(const SetArgs& a, cudaStream_t s) {
    const int total = mmq_rows;
    if (total <= 0 || total > kMmqCap) return false;
    int device = 0;
    cudaStreamCaptureStatus capture;
    mmq_check(cudaGetDevice(&device), "device query");
    mmq_check(cudaStreamIsCapturing(s, &capture), "capture query");
    if (capture != cudaStreamCaptureStatusNone) return false;
    MmqScratch& sc = mmq_scratch(device, s);
    if (!sc.ensure(total, a.n_exp)) return false;
    if (sc.recorded) mmq_check(cudaStreamWaitEvent(s, sc.ready, 0), "scratch wait");
    mmq_shift_bounds<<<(a.n_exp + 256) / 256, 256, 0, s>>>(a.bounds, sc.b, a.n_exp, a.row0);
    mmq_check(cudaGetLastError(), "launch");
    mmq_iota<<<(sc.rows + 256 + 255) / 256, 256, 0, s>>>(sc.ids, sc.rows + 256);
    mmq_check(cudaGetLastError(), "launch");
    maya::prefill::mmq::quantize(a.xf, a.idx, sc.xq, a.tg, a.n_embd, a.ldx, total, (void*) s);
    maya::prefill::mmq::Product p{};
    p.w = (const uint8_t*) a.wbase + a.tr[0];
    p.type = a.tg;
    p.w_rows = a.n_ff;
    p.w_cols = a.n_embd;
    p.expert_bytes = a.stride;
    p.n = a.n_exp;
    p.xq = sc.xq;
    p.bounds = sc.b;
    p.ids = sc.ids;
    p.total_rows = total;
    p.max_rows = a.max_rows;
    p.dst = sc.gu;
    p.ld_dst = 2 * a.n_ff;
    auto* ctx = sc.ctx;
    const int* hb = mmq_host_bounds;
    for (int e = 0; e < a.n_exp; ++e) {
        const int cnt = hb[e + 1] - hb[e];
        if (cnt <= 0 || cnt < mmq_min_rows(a.tg)) continue;   // (the rest: the light kernels and tiles, after this)
        p.n = 1;
        p.bounds = sc.b + e;
        p.max_rows = a.tg == kIQ2_S ? std::max(cnt, 32) : cnt;
        p.expert_bytes = 0;
        p.w = (const uint8_t*) a.wbase + a.tr[0] + (size_t) e * a.stride;
        p.dst = sc.gu;
        ctx->run(p, (void*) s);
        p.w = (const uint8_t*) a.wbase + a.tr[1] + (size_t) e * a.stride;
        p.dst = sc.gu + a.n_ff;
        ctx->run(p, (void*) s);
    }
    mmq_epilogue<<<(total * a.n_ff + 255) / 256, 256, 0, s>>>(sc.gu, a.h, total, a.n_ff, a.ldo, a.limit);
    mmq_check(cudaGetLastError(), "launch");
    mmq_check(cudaEventRecord(sc.ready, s), "scratch completion");
    sc.recorded = true;
    return true;
}

bool mmq_down(const SetArgs& a, cudaStream_t s) {
    const int total = mmq_rows;
    if (total <= 0 || total > kMmqCap) return false;
    int device = 0;
    cudaStreamCaptureStatus capture;
    mmq_check(cudaGetDevice(&device), "device query");
    mmq_check(cudaStreamIsCapturing(s, &capture), "capture query");
    if (capture != cudaStreamCaptureStatusNone) return false;
    MmqScratch& sc = mmq_scratch(device, s);
    if (!sc.ensure(total, a.n_exp)) return false;
    if (sc.recorded) mmq_check(cudaStreamWaitEvent(s, sc.ready, 0), "scratch wait");
    mmq_shift_bounds<<<(a.n_exp + 256) / 256, 256, 0, s>>>(a.bounds, sc.b, a.n_exp, a.row0);
    mmq_check(cudaGetLastError(), "launch");
    mmq_iota<<<(sc.rows + 256 + 255) / 256, 256, 0, s>>>(sc.ids, sc.rows + 256);
    mmq_check(cudaGetLastError(), "launch");
    mmq_half_float<<<(total * a.n_ff + 255) / 256, 256, 0, s>>>(a.xh, sc.hf, total, a.n_ff, a.ldx);
    mmq_check(cudaGetLastError(), "launch");
    maya::prefill::mmq::quantize(sc.hf, nullptr, sc.xq, a.td, a.n_ff, a.n_ff, total, (void*) s);
    maya::prefill::mmq::Product p{};
    p.w = (const uint8_t*) a.wbase + a.tr[2];
    p.type = a.td;
    p.w_rows = a.n_embd;
    p.w_cols = a.n_ff;
    p.expert_bytes = a.stride;
    p.n = a.n_exp;
    p.xq = sc.xq;
    p.bounds = sc.b;
    p.ids = sc.ids;
    p.total_rows = total;
    p.max_rows = a.max_rows;
    p.dst = a.y;
    p.ld_dst = a.ldo;
    auto* ctx = sc.ctx;
    const int* hb = mmq_host_bounds;
    for (int e = 0; e < a.n_exp; ++e) {
        const int cnt = hb[e + 1] - hb[e];
        if (cnt <= 0 || cnt < mmq_min_rows(a.td)) continue;   // (the rest: the light kernels and tiles, after this)
        p.n = 1;
        p.bounds = sc.b + e;
        p.max_rows = cnt;
        p.expert_bytes = 0;
        p.w = (const uint8_t*) a.wbase + a.tr[2] + (size_t) e * a.stride;
        p.dst = a.y;
        ctx->run(p, (void*) s);
    }
    mmq_check(cudaEventRecord(sc.ready, s), "scratch completion");
    sc.recorded = true;
    return true;
}

}  // namespace

#endif

#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)
// Prompt expert sets through the fused int8 experts the GLM prompt uses (maya::prefill::rdna4, gfx1151 / gfx1100 /
// RDNA4): the weights decoded to int8 in the WMMA tiles' shared memory, the activations and the SwiGLU's H rounded to
// int8 per 32 values (as GLM's), the products on the int8 matrix cores.  On by default where it covers the set's formats
// (MAYA_DS4_PREFILL_FUSED=0: the FP16 tiles above).  The set's rows are gathered into the scratch of the caller's
// FusedScratchScope (its down output: unused until the down writes it), H goes into the caller's FP16 rows at their
// stride (2 n_ff bytes: an int8 row is act_bytes(1, n_ff)), and the down reads it there - both passes decide alike.
namespace {
thread_local void* fused_scratch = nullptr;
thread_local size_t fused_scratch_bytes = 0;
}
FusedScratchScope::FusedScratchScope(void* scratch, size_t bytes)
    : previous_(fused_scratch), previous_bytes_(fused_scratch_bytes) {
    fused_scratch = scratch;
    fused_scratch_bytes = bytes;
}
FusedScratchScope::~FusedScratchScope() {
    fused_scratch = previous_;
    fused_scratch_bytes = previous_bytes_;
}
namespace {
// MAYA_DS4_PREFILL_FUSED: unset = on for gfx1151 (Strix / Gorgon Halo, where it is measured), 1 = on wherever the
// fused experts run (gfx1100, RDNA4: not measured), 0 = off
bool fused_on() {
    static const int mode = [] {
        const char* v = std::getenv("MAYA_DS4_PREFILL_FUSED");
        return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    if (mode >= 0) return mode == 1;
    static std::mutex mu;
    static std::map<int, bool> halo;   // (a device's answer, asked once)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(mu);
    const auto it = halo.find(dev);
    if (it != halo.end()) return it->second;
    cudaDeviceProp prop{};
    const bool on = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
    halo[dev] = on;
    return on;
}
// (the same decision for the set's two passes: none of what it reads differs between them)
bool fused_wanted(const SetArgs& a) {
    if (!fused_on() || fused_scratch == nullptr || a.n_exp <= 0 || a.n_exp > 512 || !mmq_host_bounds || mmq_rows <= 0)
        return false;
    if (mmq_host_bounds[0] != a.row0 || mmq_host_bounds[a.n_exp] - a.row0 != mmq_rows) return false;
    if (a.n_embd != 5120 || a.n_ff != 2304 || a.act != kActSwiglu || (a.tu != 0 && a.tu != a.tg) || a.skip_ge > 0)
        return false;
    if (fused_scratch_bytes < maya::prefill::rdna4::act_bytes(mmq_rows, a.n_embd)) return false;
    return maya::prefill::rdna4::supported(a.tg, a.td);
}
maya::prefill::rdna4::Geometry fused_geo(const SetArgs& a, size_t h_ld) {
    maya::prefill::rdna4::Geometry g;
    g.gu_type = a.tg;
    g.d_type = a.td;
    g.gu_row = (size_t) (a.n_embd / 256) * (size_t) block_bytes(a.tg);
    g.d_row = (size_t) (a.n_ff / 256) * (size_t) block_bytes(a.td);
    g.gate_off = a.tr[0];
    g.up_off = a.tr[1];
    g.down_off = a.tr[2];
    g.limit = a.limit;
    g.n_embd = a.n_embd;
    g.n_ff = a.n_ff;
    g.h_ld = h_ld;
    return g;
}
// the tiles' list (two ints a tile), a device's own: at most the rows' tiles and one partial tile an expert
void* fused_tiles(int rows, int n_exp) {
    static std::mutex mu;
    static std::map<int, std::pair<void*, size_t>> per_dev;
    const size_t need = ((size_t) rows / 64 + (size_t) n_exp + 8) * 2 * sizeof(int);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    auto& t = per_dev[dev];
    if (t.second < need) {
        if (t.first != nullptr) {
            cudaDeviceSynchronize();
            cudaFree(t.first);
        }
        t = {nullptr, 0};
        if (cudaMalloc(&t.first, need) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        t.second = need;
    }
    return t.first;
}
bool fused_gate_up(const SetArgs& a, cudaStream_t s) {
    if (a.xf == nullptr || a.idx == nullptr || a.h == nullptr) return false;
    void* tiles = fused_tiles(mmq_rows, a.n_exp);
    if (tiles == nullptr) return false;
    maya::prefill::rdna4::quantize_rows(a.xf, a.ldx, a.idx, mmq_rows, a.n_embd, fused_scratch, s);
    maya::prefill::rdna4::experts_gate_up(a.wbase, a.stride, fused_geo(a, (size_t) a.ldo * 2), a.n_exp, a.bounds,
                                            mmq_host_bounds, tiles, fused_scratch, nullptr, a.h, s);
    return true;
}
bool fused_down(const SetArgs& a, cudaStream_t s) {
    if (a.xh == nullptr || a.y == nullptr || a.ldo != a.n_embd) return false;
    void* tiles = fused_tiles(mmq_rows, a.n_exp);
    if (tiles == nullptr) return false;
    maya::prefill::rdna4::experts_down(a.wbase, a.stride, fused_geo(a, (size_t) a.ldx * 2), a.n_exp, a.bounds,
                                         mmq_host_bounds, tiles, a.xh, a.y, s);
    return true;
}
}  // namespace
#endif

bool set_gate_up(const SetArgs& a, cudaStream_t s) {
#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)
    if (fused_wanted(a)) {
        if (fused_gate_up(a, s)) return true;
        std::fprintf(stderr, "ds4: the fused prompt experts could not run a set\n");
        std::abort();   // (its down would read H the FP16 tiles never wrote)
    }
    if (mmq_wanted(a, true) && mmq_gate_up(a, s)) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "ds4: MMQ took a set's gate / up (type %d)\n", a.tg);
        const int rest = mmq_rest_rows(a, a.tg);
        if (rest == 0) return true;
        SetArgs r = a;   // (the rest: MMQ's epilogue filled their H rows from nothing, and these overwrite them)
        r.skip_ge = mmq_min_rows(a.tg);
        r.max_rows = rest;
        return set_gate_up(r, s);
    }
#endif
    if (!k_whole(a.n_embd, 0, a.tg, a.tu, 0) || a.n_ff % 32 != 0) return false;
    if (split_gu(a) && a.graw == nullptr) return false;
    SetArgs t = a;
    const int lmax = light_max_rows(a.max_rows);
    if (lmax > 0 && light_gate_up(a, s)) {   // the experts of a few rows; the tiles the others
        if (a.max_rows <= lmax) return true;
        t.skip_le = lmax;
    }
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) ((a.n_ff + BN - 1) / BN), (unsigned) a.n_exp);
    if (a.act != kActSwiglu) {   // MiniMax's swigluoai: one pass, or the gate's then the up's (graw between them)
        if (!split_gu(a)) {
#define SO_(T) launch_set<T, true, 1>(t, grid, s)
            DS4_IQ_SWITCH(a.tg, SO_)
#undef SO_
            return true;
        }
#define SO2_(T) launch_set<T, true, 2>(t, grid, s)
        DS4_IQ_SWITCH(a.tg, SO2_)
#undef SO2_
#define SO3_(T) launch_set<T, true, 3>(t, grid, s)
        DS4_IQ_SWITCH(a.tu, SO3_)
#undef SO3_
        return true;
    }
    if (split_gu(a)) {   // the clamped SwiGLU, gate and up of different types (maya-ling's): the same two passes
        if (!expert_supported(a.tg) || !expert_supported(a.tu)) return false;
#define SS2_(T) launch_set<T, true, 2>(t, grid, s)
        DS4_IQ_SWITCH_EXP(a.tg, SS2_)
#undef SS2_
#define SS3_(T) launch_set<T, true, 3>(t, grid, s)
        DS4_IQ_SWITCH_EXP(a.tu, SS3_)
#undef SS3_
        return true;
    }
#define SG_(T) launch_set<T, true>(t, grid, s)
    DS4_IQ_SWITCH_EXP(a.tg, SG_)
#undef SG_
    return true;
}

bool set_down(const SetArgs& a, cudaStream_t s) {
#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)
    if (fused_wanted(a)) {
        if (fused_down(a, s)) return true;
        std::fprintf(stderr, "ds4: the fused prompt experts could not run a set's down\n");
        std::abort();   // (H is int8 here: the FP16 tiles cannot read it)
    }
    if (mmq_wanted(a, false) && mmq_down(a, s)) {
        const int rest = mmq_rest_rows(a, a.td);
        if (rest == 0) return true;
        SetArgs r = a;   // (the rest)
        r.skip_ge = mmq_min_rows(a.td);
        r.max_rows = rest;
        return set_down(r, s);
    }
#endif
    if (a.n_ff % block_values(a.td) != 0 || a.n_embd % BN != 0) return false;
    SetArgs t = a;
    const int lmax = light_max_rows(a.max_rows);
    if (lmax > 0 && light_down(a, s)) {
        if (a.max_rows <= lmax) return true;
        t.skip_le = lmax;
    }
    const dim3 grid((unsigned) ((a.max_rows + BM - 1) / BM), (unsigned) (a.n_embd / BN), (unsigned) a.n_exp);
#define SD_(T) launch_set<T, false>(t, grid, s)
    DS4_IQ_SWITCH_EXP(a.td, SD_)
#undef SD_
    return true;
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    // the jobs by type, up to kMaxJobs a launch
    bool done[64] = {};
    if (n > 64) return false;
    for (int i = 0; i < n; ++i)
        while (!done[i]) {
            const int t = jobs[i].type;
            Jobs J{};
            if (q6k_ncb()) J.flags |= kJobQ6NCB;
            int nj = 0, max_n = 0, max_c = 1;
            bool wide = t == kQ8_0 && q8_wide();   // (decode_q8_wide: every job on a 4-byte boundary, rows of an even
            for (int k = i; k < n && nj < kMaxJobs; ++k) {   //  number of blocks)
                if (done[k] || jobs[k].type != t) continue;
                if (jobs[k].k % block_values(t) != 0 || jobs[k].ncol < 1 || jobs[k].ncol > 16) return false;
                wide = wide && ((uintptr_t) jobs[k].w & 3u) == 0 && jobs[k].k % 64 == 0 &&
                       jobs[k].ld == (size_t) jobs[k].k / 32 * 34;
                J.j[nj++] = jobs[k];
                max_n = std::max(max_n, jobs[k].n);
                max_c = std::max(max_c, jobs[k].ncol);
                done[k] = true;
            }
#define MV_(T) mv_nc<T>(J, nj, max_n, max_c, s, wide)
            DS4_IQ_SWITCH_MV(t, MV_)
#undef MV_
        }
    return true;
}
bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s) {
    if (H <= 0 || b.n <= 0 || b.k % block_values(b.type) != 0 || b.ncol < 1 || b.ncol > 16) return false;
    const bool wide = b.type == kQ8_0 && q8_wide() && ((uintptr_t) b.w & 3u) == 0 && w_stride % 4 == 0 && b.k % 64 == 0 &&
                      b.ld == (size_t) b.k / 32 * 34;
#define MVH_(T) mv_heads_nc<T>(b, H, w_stride, xq_stride, xd_stride, y_stride, s, wide)
    DS4_IQ_SWITCH_MV(b.type, MVH_)
#undef MVH_
    return true;
}

// ---------------------------------------------------------------- the busy experts' FP16 weights (f16_rows)
// 8 values a thread: row r's sub-block kb, piece p - deq8's values rounded as the tensor-core tiles round them
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                             uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int nq = k / 8;
    const size_t rb = row_bytes_t<T>(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        float w8[8];
        deq8<T>(w + (size_t) r * rb, q >> 2, q & 3, tab, w8);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(w8[j]));
        *reinterpret_cast<uint4*>(dst + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}
#if !defined(MAYA_USE_HIP)
// Vectorized Q4_K -> FP16 row dequantizer: 4 threads per 256-weight superblock (1 header load + 2 coalesced uint4 qs
// loads per thread -> 64 FP16 outputs written as 8 x uint4). Bit-exact with f16_rows_kernel<kQ4_K>.
__global__ void __launch_bounds__(kThreads) f16_rows_q4k_kernel(const uint8_t* __restrict__ w, int k, int n,
                                                                uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    const int nsb = k / 256;
    const long long total_q = (long long) n * (long long) nsb * 4LL;
    const size_t rb = (size_t) nsb * 144u;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total_q;
         i += (long long) gridDim.x * blockDim.x) {
        const int t = (int) (i & 3);
        const long long sb_all = i >> 2;
        const int r = (int) (sb_all / nsb);
        const int sb = (int) (sb_all % nsb);
        const uint8_t* blk = w + (size_t) r * rb + (size_t) sb * 144u;
        const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
        const float d = __half2float(__ushort_as_half((uint16_t) (hdr.x & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half((uint16_t) (hdr.x >> 16)));
        int sc0, m0, sc1, m1;
        q4k_scale_u32(hdr.y, hdr.z, hdr.w, 2 * t, sc0, m0);
        q4k_scale_u32(hdr.y, hdr.z, hdr.w, 2 * t + 1, sc1, m1);
        const float d0 = d * (float) sc0, mn0 = dmin * (float) m0;
        const float d1 = d * (float) sc1, mn1 = dmin * (float) m1;
        const uint4* qp = reinterpret_cast<const uint4*>(blk + 16 + 32 * t);
        const uint4 qv[2] = {qp[0], qp[1]};
        uint16_t* out0 = dst + (size_t) r * ldd + (size_t) sb * 256u + (size_t) (2 * t) * 32u;
        uint16_t* out1 = out0 + 32u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const uint32_t ws[4] = {qv[p].x, qv[p].y, qv[p].z, qv[p].w};
            union { uint4 v; __half2 h2[4]; } lo_u, hi_u;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t u0 = ws[2 * j], u1 = ws[2 * j + 1];
                lo_u.h2[0] = __floats2half2_rn(d0 * (float) (u0 & 15u) - mn0, d0 * (float) ((u0 >> 8) & 15u) - mn0);
                lo_u.h2[1] = __floats2half2_rn(d0 * (float) ((u0 >> 16) & 15u) - mn0, d0 * (float) ((u0 >> 24) & 15u) - mn0);
                lo_u.h2[2] = __floats2half2_rn(d0 * (float) (u1 & 15u) - mn0, d0 * (float) ((u1 >> 8) & 15u) - mn0);
                lo_u.h2[3] = __floats2half2_rn(d0 * (float) ((u1 >> 16) & 15u) - mn0, d0 * (float) ((u1 >> 24) & 15u) - mn0);
                *reinterpret_cast<uint4*>(out0 + p * 16 + j * 8) = lo_u.v;
                hi_u.h2[0] = __floats2half2_rn(d1 * (float) ((u0 >> 4) & 15u) - mn1, d1 * (float) ((u0 >> 12) & 15u) - mn1);
                hi_u.h2[1] = __floats2half2_rn(d1 * (float) ((u0 >> 20) & 15u) - mn1, d1 * (float) ((u0 >> 28) & 15u) - mn1);
                hi_u.h2[2] = __floats2half2_rn(d1 * (float) ((u1 >> 4) & 15u) - mn1, d1 * (float) ((u1 >> 12) & 15u) - mn1);
                hi_u.h2[3] = __floats2half2_rn(d1 * (float) ((u1 >> 20) & 15u) - mn1, d1 * (float) ((u1 >> 28) & 15u) - mn1);
                *reinterpret_cast<uint4*>(out1 + p * 16 + j * 8) = hi_u.v;
            }
        }
    }
}
#endif
__global__ void __launch_bounds__(kThreads) gather_f16_kernel(const uint16_t* __restrict__ x, int ldx,
                                                               const int* __restrict__ idx, int n, int k,
                                                               uint16_t* __restrict__ dst) {
    pdl_wait();
    pdl_trigger();
    const int nq = k / 8;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        *reinterpret_cast<uint4*>(dst + (size_t) r * k + (size_t) q * 8) =
            *reinterpret_cast<const uint4*>(x + (size_t) idx[r] * ldx + (size_t) q * 8);
    }
}
__global__ void __launch_bounds__(kThreads) swiglu_f16_kernel(const float* __restrict__ gu, int ld, int n, int ff,
                                                               float limit, uint16_t* __restrict__ h, int ldh) {
    pdl_wait();
    pdl_trigger();
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * ff;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / ff), c = (int) (i % ff);
        const float* g = gu + (size_t) r * ld;
        h[(size_t) r * ldh + c] = __half_as_ushort(__float2half_rn(swiglu(g[c], g[ff + c], limit)));
    }
}
static unsigned grid_for(long long items) {
    return (unsigned) std::max<long long>(1, std::min<long long>(4096, (items + kThreads - 1) / kThreads));
}
bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    const int bv = type == kMXFP4 ? 32 : block_values(type);
    if (k % bv != 0 || k % 32 != 0 || n < 1 || ldd % 8 != 0 || ((uintptr_t) dst & 15) != 0)
        return false;
#if !defined(MAYA_USE_HIP)
    if (type == kQ4_K && (((uintptr_t) w & 15u) == 0u) && (k % 256) == 0) {
        const unsigned bq = grid_for((long long) n * (k / 256) * 4LL);
        pdl_launch(f16_rows_q4k_kernel, bq, kThreads, 0, s, w, k, n, dst, ldd);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    const unsigned blocks = grid_for((long long) n * (k / 8));
#define FR_(T) pdl_launch(f16_rows_kernel<T>, blocks, kThreads, 0, s, w, k, n, dst, ldd)
    if (type == kMXFP4) {
        FR_(kMXFP4);
    } else {
        DS4_IQ_SWITCH_MV(type, FR_)
    }
#undef FR_
    return cudaGetLastError() == cudaSuccess;
}
template <int T>
__global__ void __launch_bounds__(kThreads) f16_rows_experts_batch_kernel(const uint8_t* __restrict__ wbase,
                                                                          size_t stride, size_t tr0, long long tr1,
                                                                          F16BatchSlots slots, int k, int n,
                                                                          uint16_t* __restrict__ dst, int ldd) {
    pdl_wait();
    pdl_trigger();
    __shared__ uint32_t tab[Ty<T>::TAB > 0 ? Ty<T>::TAB : 1];
    load_tab<T>(tab);
    __syncthreads();
    const int mat_idx = (int) blockIdx.y;
    const int b = tr1 >= 0 ? (mat_idx >> 1) : mat_idx;
    const size_t tr = (tr1 >= 0 && (mat_idx & 1)) ? (size_t) tr1 : tr0;
    const uint8_t* w = wbase + (size_t) slots.slot[b] * stride + tr;
    uint16_t* d = dst + (size_t) mat_idx * (size_t) n * (size_t) ldd;
    const int nq = k / 8;
    const size_t rb = row_bytes_t<T>(k);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < (long long) n * nq;
         i += (long long) gridDim.x * blockDim.x) {
        const int r = (int) (i / nq), q = (int) (i % nq);
        float w8[8];
        deq8<T>(w + (size_t) r * rb, q >> 2, q & 3, tab, w8);
        union {
            uint4 v;
            uint16_t h[8];
        } u;
#pragma unroll
        for (int j = 0; j < 8; ++j) u.h[j] = __half_as_ushort(__float2half_rn(w8[j]));
        *reinterpret_cast<uint4*>(d + (size_t) r * ldd + (size_t) q * 8) = u.v;
    }
}
bool f16_rows_experts_batch(int type, const uint8_t* wbase, size_t stride, size_t tr0, long long tr1,
                            F16BatchSlots slots, int count, int k, int n, uint16_t* dst, int ldd, cudaStream_t s) {
    const int bv = type == kMXFP4 ? 32 : block_values(type);
    if (count < 1 || count > 8 || k % bv != 0 || k % 32 != 0 || n < 1 || ldd % 8 != 0 || ((uintptr_t) dst & 15) != 0)
        return false;
    const unsigned bx = grid_for((long long) n * (k / 8));
    const unsigned by = (unsigned) (tr1 >= 0 ? 2 * count : count);
    const dim3 grid(bx, by);
#define FRB_(T) pdl_launch(f16_rows_experts_batch_kernel<T>, grid, kThreads, 0, s, wbase, stride, tr0, tr1, slots, k, n, dst, ldd)
    if (type == kMXFP4) {
        FRB_(kMXFP4);
    } else {
        DS4_IQ_SWITCH_EXP(type, FRB_)
    }
#undef FRB_
    return cudaGetLastError() == cudaSuccess;
}
void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s) {
    pdl_launch(gather_f16_kernel, grid_for((long long) n * (k / 8)), kThreads, 0, s, x, ldx, idx, n, k, dst);
}
void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s) {
    pdl_launch(swiglu_f16_kernel, grid_for((long long) n * ff), kThreads, 0, s, gu, ld, n, ff, limit, h, ldh);
}

bool decode_values(int type, const uint8_t* w, int k, int n, float* sub, float* tile, cudaStream_t s) {
    if (k % block_values(type) != 0 || k % 32 != 0 || n < 1) return false;
    const unsigned blocks = (unsigned) std::min<int>(1024, (n * (k / 32) + kThreads - 1) / kThreads);
#if DS4_IQ_PERSIST_BUILD
    if (type == kIQ1_M && persist_on()) {   // (the persistent kernels' decode: the code table)
        pdl_launch(values_kernel<kIQ1_M, true>, blocks, kThreads, 0, s, w, k, n, sub, tile);
        return true;
    }
#endif
#define DV_(T) pdl_launch(values_kernel<T>, blocks, kThreads, 0, s, w, k, n, sub, tile)
    DS4_IQ_SWITCH_MV(type, DV_)
#undef DV_
    return true;
}

}  // namespace maya::ds4::gguf::iq
