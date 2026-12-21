// engine/src/nemochonk/nc_kquant_kernels.cu - Clean-room roofline CUDA DP4A K-quant (Q4_K/Q6_K/Q5_K/Q3_K/Q8_0/F16/F32)
// dense GEMV, prefill dequant, and MoE batched/grouped kernels for Mistral 5 NemoChonk (sm_75..sm_120, 0 register spills).
#include "nc_kernels.cuh"
#include "nc_iq_tables.hpp"
#include "strata/kernels/dp4a.hpp"

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace strata::nemochonk {

namespace {

__device__ __forceinline__ float kq_bf16_to_f32(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    unsigned short raw;
    memcpy(&raw, &x, sizeof(raw));
    unsigned int bits = ((unsigned int)raw) << 16;
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ __nv_bfloat16 kq_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    unsigned int bits = __float_as_uint(x);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    unsigned short raw = (unsigned short)(bits >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ float kq_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x / clamp_scale);
    c = kq_bf16_to_f32(kq_f32_to_bf16(c));
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ int kq_warp_sum_i32(int v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float kq_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ld_f16_f32(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16(p)));
}

// 2-byte aligned uint32 load (safe for 210B Q6_K, 110B Q3_K, 34B Q8_0 odd blocks)
__device__ __forceinline__ uint32_t ld_u32_a2(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)__ldg(h) | ((uint32_t)__ldg(h + 1) << 16);
}

// Signed (x - 32) across all 4 bytes where each input byte is in 0..63
__device__ __forceinline__ int bias32_bytes(uint32_t x) {
    const uint32_t mk = (~x) & 0x20202020u;
    return (int)((x & 0x1F1F1F1Fu) | (mk * 7u));
}

// ============================================================================
// 1. Warp-cooperative BF16 -> Decode Activation Image (Q8_1: q[K], d[K/32], s[K/32])
//    1 warp per 32-element block -> 0 local arrays, 0 spills, 100% coalesced!
// ============================================================================
__global__ void __launch_bounds__(128, 8)
k_quant_bf16_to_act_img(const __nv_bfloat16* __restrict__ x,
                        uint8_t* __restrict__ act_img,
                        int M, int K, size_t col_bytes, size_t dsz) {
    const int nb = K >> 5;
    const int blk_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * nb) return;

    const int t = blk_idx / nb;
    const int b = blk_idx - t * nb;
    const float v = kq_bf16_to_f32(x[(int64_t)t * K + (b << 5) + lane]);
    const float amax = kq_warp_max(fabsf(v));
    const bool live = amax >= 1e-30f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const float r = fminf(127.0f, fmaxf(-127.0f, v * id));
    const int q = __float2int_rn(r);
    const int sum_q = kq_warp_sum_i32(q);

    uint8_t* xc = act_img + (size_t)t * col_bytes;
    reinterpret_cast<int8_t*>(xc)[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) {
        const float d = live ? (amax / 127.0f) : 0.0f;
        reinterpret_cast<float*>(xc + K)[b] = d;
        reinterpret_cast<float*>(xc + K + dsz)[b] = d * (float)sum_q;
    }
}

// ============================================================================
template <bool Smem, typename T>
__device__ __forceinline__ T kq_ld_act(const T* p) {
    if constexpr (Smem) return *p;
    else return __ldg(p);
}

template <bool Stream>
__device__ __forceinline__ uint4 kq_ld_w_u4(const uint4* src) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    if constexpr (Stream) {
        uint4 z;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];"
            : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
            : "l"(src));
        return z;
    }
#endif
    return __ldg(src);
}

// 2. Core Warp Row-Dot Primitives (Q4_K, Q6_K, Q5_K, Q3_K, Q8_0)
//    All guaranteed 0 register spills across sm_75..sm_120!
// ============================================================================

// Q4_K (144 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)144 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qv[r] = kq_ld_w_u4<!Smem>(reinterpret_cast<const uint4*>(p + 16 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)(qv[r].x & 0x0F0F0F0Fu), qa.x, 0);
                        i0 = STRATA_DP4A((int)(qv[r].y & 0x0F0F0F0Fu), qa.y, i0);
                        i0 = STRATA_DP4A((int)(qv[r].z & 0x0F0F0F0Fu), qa.z, i0);
                        i0 = STRATA_DP4A((int)(qv[r].w & 0x0F0F0F0Fu), qa.w, i0);
                        int i1 = STRATA_DP4A((int)((qv[r].x >> 4) & 0x0F0F0F0Fu), qb.x, 0);
                        i1 = STRATA_DP4A((int)((qv[r].y >> 4) & 0x0F0F0F0Fu), qb.y, i1);
                        i1 = STRATA_DP4A((int)((qv[r].z >> 4) & 0x0F0F0F0Fu), qb.z, i1);
                        i1 = STRATA_DP4A((int)((qv[r].w >> 4) & 0x0F0F0F0Fu), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q5_K (176 B / 256w, 16-byte aligned superblocks): 4 superblocks/warp-iter, LDG.E.128!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int sbl = lane >> 3;
    const int hf  = (lane >> 2) & 1;
    const int g   = lane & 3;
    const uint32_t sh = (uint32_t)(g & 1) * 16u;
    const bool hi = (g >= 2);
    const int hb0 = 2 * g;
    const int hb1 = 2 * g + 1;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 4) {
        const int sb = sb0 + sbl;
        if (sb < nsb) {
            uint4 qv[R], qh[R];
            float dsc0[R], dsc1[R], mm0[R], mm1[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)176 * sb;
                const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
                qh[r] = __ldg(reinterpret_cast<const uint4*>(p + 16 + 16 * hf));
                qv[r] = __ldg(reinterpret_cast<const uint4*>(p + 48 + 32 * g + 16 * hf));
                const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
                const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
                const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
                const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
                dsc0[r] = d * (float)(scp & 0xFFu);
                dsc1[r] = d * (float)((scp >> 8) & 0xFFu);
                mm0[r]  = (hf == 0) ? (dmin * (float)(mnp & 0xFFu)) : 0.0f;
                mm1[r]  = (hf == 0) ? (dmin * (float)((mnp >> 8) & 0xFFu)) : 0.0f;
            }
            const size_t blk = (size_t)8 * sb + 2 * g;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float2 ds = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + 4 * blk));
                    const float2 ss = kq_ld_act<Smem>(reinterpret_cast<const float2*>(xc + K + dsz + 4 * blk));
                    const int4 qa = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 16 * hf));
                    const int4 qb = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * blk + 32 + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int i0 = STRATA_DP4A((int)((qv[r].x & 0x0F0F0F0Fu) | (((qh[r].x >> hb0) & 0x01010101u) << 4)), qa.x, 0);
                        i0 = STRATA_DP4A((int)((qv[r].y & 0x0F0F0F0Fu) | (((qh[r].y >> hb0) & 0x01010101u) << 4)), qa.y, i0);
                        i0 = STRATA_DP4A((int)((qv[r].z & 0x0F0F0F0Fu) | (((qh[r].z >> hb0) & 0x01010101u) << 4)), qa.z, i0);
                        i0 = STRATA_DP4A((int)((qv[r].w & 0x0F0F0F0Fu) | (((qh[r].w >> hb0) & 0x01010101u) << 4)), qa.w, i0);
                        int i1 = STRATA_DP4A((int)(((qv[r].x >> 4) & 0x0F0F0F0Fu) | (((qh[r].x >> hb1) & 0x01010101u) << 4)), qb.x, 0);
                        i1 = STRATA_DP4A((int)(((qv[r].y >> 4) & 0x0F0F0F0Fu) | (((qh[r].y >> hb1) & 0x01010101u) << 4)), qb.y, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].z >> 4) & 0x0F0F0F0Fu) | (((qh[r].z >> hb1) & 0x01010101u) << 4)), qb.z, i1);
                        i1 = STRATA_DP4A((int)(((qv[r].w >> 4) & 0x0F0F0F0Fu) | (((qh[r].w >> hb1) & 0x01010101u) << 4)), qb.w, i1);
                        float a = acc[r][j];
                        a = fmaf((float)i0, dsc0[r] * ds.x, a);
                        a = fmaf(-mm0[r], ss.x, a);
                        a = fmaf((float)i1, dsc1[r] * ds.y, a);
                        a = fmaf(-mm1[r], ss.y, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q6_K (210 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless bias32_bytes!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q6k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)210 * sb;
                const uint32_t qla = ld_u32_a2(p + 64 * n + 4 * up);
                const uint32_t qlb = ld_u32_a2(p + 64 * n + 32 + 4 * up);
                const uint32_t qh  = ld_u32_a2(p + 128 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 208);
                qv[r][0] = bias32_bytes((qla & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4));
                qv[r][1] = bias32_bytes((qlb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[r][2] = bias32_bytes(((qla >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[r][3] = bias32_bytes(((qlb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sc[r][k] = (int)(int8_t)__ldg(p + 192 + 8 * n + 2 * k + sub);
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q3_K (110 B / 256w, 2-byte aligned): 2 superblocks/warp-iter, branchless 3-bit signed decode!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q3k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int h   = lane >> 4;
    const int u   = lane & 15;
    const int n   = u >> 3;
    const int up  = u & 7;
    const int sub = up >> 2;
    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int sb = sb0 + h;
        if (sb < nsb) {
            int qv[R][4], sc[R][4];
            float d[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)110 * sb;
                const uint32_t hmw = ld_u32_a2(p + 4 * up);
                const uint32_t qsw = ld_u32_a2(p + 32 + 32 * n + 4 * up);
                d[r] = ld_f16_f32(p + 108);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t lo2 = (qsw >> (2 * k)) & 0x03030303u;
                    const uint32_t hb  = (hmw >> (4 * n + k)) & 0x01010101u;
                    qv[r][k] = (int)(lo2 | (((~hb) & 0x01010101u) * 0xFCu));
                    const int t = 8 * n + 2 * k + sub;
                    const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
                    const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
                    const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
                    const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
                    sc[r][k] = (lo4 | (hi2 << 4)) - 32;
                }
            }
            const size_t blk = (size_t)8 * sb + 4 * n;
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float4 da = kq_ld_act<Smem>(reinterpret_cast<const float4*>(xc + K + 4 * blk));
                    const int aq0 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 0) + 4 * up));
                    const int aq1 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 1) + 4 * up));
                    const int aq2 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 2) + 4 * up));
                    const int aq3 = kq_ld_act<Smem>(reinterpret_cast<const int*>(xc + 32 * (blk + 3) + 4 * up));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r][j];
                        a = fmaf((float)(sc[r][0] * STRATA_DP4A(qv[r][0], aq0, 0)), d[r] * da.x, a);
                        a = fmaf((float)(sc[r][1] * STRATA_DP4A(qv[r][1], aq1, 0)), d[r] * da.y, a);
                        a = fmaf((float)(sc[r][2] * STRATA_DP4A(qv[r][2], aq2, 0)), d[r] * da.z, a);
                        a = fmaf((float)(sc[r][3] * STRATA_DP4A(qv[r][3], aq3, 0)), d[r] * da.w, a);
                        acc[r][j] = a;
                    }
                }
            }
        }
    }
}

// Q8_0 (34 B / 32w, 2-byte aligned): 16 blocks/warp-iter!
template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q8_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int bl = lane >> 1;
    const int hf = lane & 1;
    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            uint32_t w0[R], w1[R], w2[R], w3[R];
            float dw[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* p = wr[r] + (size_t)34 * b;
                dw[r] = ld_f16_f32(p);
                const uint8_t* q = p + 2 + 16 * hf;
                w0[r] = ld_u32_a2(q + 0);
                w1[r] = ld_u32_a2(q + 4);
                w2[r] = ld_u32_a2(q + 8);
                w3[r] = ld_u32_a2(q + 12);
            }
            #pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const uint8_t* xc = xb + (size_t)j * cs;
                    const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xc + K + 4 * b));
                    const int4 a4 = kq_ld_act<Smem>(reinterpret_cast<const int4*>(xc + 32 * b + 16 * hf));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A((int)w0[r], a4.x, 0);
                        isum = STRATA_DP4A((int)w1[r], a4.y, isum);
                        isum = STRATA_DP4A((int)w2[r], a4.z, isum);
                        isum = STRATA_DP4A((int)w3[r], a4.w, isum);
                        acc[r][j] = fmaf((float)isum, dw[r] * da, acc[r][j]);
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ int iq_pack4_signed(uint32_t g, uint8_t signs4) {
    int out = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int v = (int)((g >> (8 * k)) & 0xFFu);
        if (signs4 & (1u << k)) v = -v;
        out |= (v & 0xFF) << (8 * k);
    }
    return out;
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 66u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t aux0 = ld_u32_a2(wr[r] + base + 2u + (size_t)ib32 * 8u);
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 6u + (size_t)ib32 * 8u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            const uint64_t grid = iq::c_iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 74u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t q16 = ld_u16(wr[r] + base + 2u + (size_t)(ib32 * 4 + l) * 2u);
            const uint8_t scb = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
            db[r] = d * (0.5f + (float)sc4) * 0.25f;
            const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
            w_lo[r] = iq_pack4_signed((uint32_t)grid, signs & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3xxs(const uint8_t* const (&wr)[R], int nsb,
                                                const uint8_t* xb, size_t cs, int K, size_t dsz,
                                                int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 98u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
            const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(wr[r] + base + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
            const uint32_t aux1 = ld_u32_a2(wr[r] + base + 66u + (size_t)ib32 * 4u);
            db[r] = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
            const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            w_lo[r] = iq_pack4_signed(g0, signs & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (signs >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q2k(const uint8_t* const (&wr)[R], int nsb,
                                             const uint8_t* xb, size_t cs, int K, size_t dsz,
                                             int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int n    = ib32 >> 2;
    const int shift = (ib32 & 3) * 2;
    const int hf   = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib32 << 5) + (l << 3);

    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 84u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R], sc4[R], m4[R];
        float d[R], dmin[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]    = ld_f16_f32(wr[r] + base + 80u);
            dmin[r] = ld_f16_f32(wr[r] + base + 82u);
            const uint8_t scb = __ldg(wr[r] + base + (size_t)(2 * ib32 + hf));
            sc4[r] = (int)(scb & 0xFu);
            m4[r]  = (int)(scb >> 4);
            const uint8_t* qp = wr[r] + base + 16u + (size_t)(32 * n + hf * 16 + sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wl |= (int)((__ldg(qp + k)     >> shift) & 3u) << (8 * k);
                wh |= (int)((__ldg(qp + 4 + k) >> shift) & 3u) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    const float term = d[r] * (float)(sc4[r] * isum) - dmin[r] * (float)(m4[r] * sa);
                    acc[r][j] = fmaf(da, term, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq2s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 82u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t q0 = __ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l));
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
            const uint64_t grid = iq::c_iq2s_grid[gidx];
            const uint8_t sbyte = __ldg(wr[r] + base + 34u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 74u + (size_t)ib32);
            db[r] = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
            w_lo[r] = iq_pack4_signed((uint32_t)grid, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed((uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq3s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 110u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float db[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint8_t qh = __ldg(wr[r] + base + 66u + (size_t)ib32);
            const uint32_t i0 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
            const uint32_t i1 = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = iq::c_iq3s_grid[i0];
            const uint32_t g1 = iq::c_iq3s_grid[i1];
            const uint8_t sbyte = __ldg(wr[r] + base + 74u + (size_t)(ib32 * 4 + l));
            const uint8_t scb = __ldg(wr[r] + base + 106u + (size_t)(ib32 >> 1));
            const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
            db[r] = d * (1.0f + 2.0f * (float)sc4);
            w_lo[r] = iq_pack4_signed(g0, sbyte & 0xFu);
            w_hi[r] = iq_pack4_signed(g1, (sbyte >> 4) & 0xFu);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, db[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4nl(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k);
                const uint8_t b1 = __ldg(qp + 4 + k);
                const int8_t v0 = iq::c_kvalues_iq4nl[hi_nib ? (b0 >> 4) : (b0 & 15u)];
                const int8_t v1 = iq::c_kvalues_iq4nl[hi_nib ? (b1 >> 4) : (b1 & 15u)];
                wl |= ((int)(uint8_t)v0) << (8 * k);
                wh |= ((int)(uint8_t)v1) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

// Half the E8M0 scale of a GGUF MXFP4 block (2^(e-128)), for the doubled int8 code points.
__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    return e < 2 ? (e ? 0x1p-127f : 0.0f) : __uint_as_float((uint32_t)(e - 1) << 23);
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_mxfp4(const uint8_t* const (&wr)[R], int nb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 17u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = e8m0_half_dev(__ldg(wr[r] + base));
            const uint8_t* qp = wr[r] + base + 1u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k);
                const uint8_t b1 = __ldg(qp + 4 + k);
                const int8_t v0 = iq::c_kvalues_mxfp4x2[hi_nib ? (b0 >> 4) : (b0 & 15u)];
                const int8_t v1 = iq::c_kvalues_mxfp4x2[hi_nib ? (b1 >> 4) : (b1 & 15u)];
                wl |= ((int)(uint8_t)v0) << (8 * k);
                wh |= ((int)(uint8_t)v1) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq4xs(const uint8_t* const (&wr)[R], int nsb,
                                               const uint8_t* xb, size_t cs, int K, size_t dsz,
                                               int nc, int lane, float (&acc)[R][NC]) {
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (ib << 5) + (hi_nib << 4) + (sub8 << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 136u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t sh = ld_u16(wr[r] + base + 2u);
            const uint8_t sl_b = __ldg(wr[r] + base + 4u + (size_t)(ib >> 1));
            const int ls = ((sl_b >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            dl[r] = d * (float)(ls - 32);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(ib * 16 + sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k);
                const uint8_t b1 = __ldg(qp + 4 + k);
                const int8_t v0 = iq::c_kvalues_iq4nl[hi_nib ? (b0 >> 4) : (b0 & 15u)];
                const int8_t v1 = iq::c_kvalues_iq4nl[hi_nib ? (b1 >> 4) : (b1 & 15u)];
                wl |= ((int)(uint8_t)v0) << (8 * k);
                wh |= ((int)(uint8_t)v1) << (8 * k);
            }
            w_lo[r] = wl;
            w_hi[r] = wh;
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, dl[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1s(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 50u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib32) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = ld_f16_f32(wr[r] + base);
            const uint16_t qhv = ld_u16(wr[r] + base + 34u + (size_t)(ib32 * 2));
            dl[r]    = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
            delta[r] = (qhv & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t gidx = (uint32_t)__ldg(wr[r] + base + 2u + (size_t)(ib32 * 4 + l)) | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, (float)isum + delta[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_iq1m(const uint8_t* const (&wr)[R], int nsb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int hf = l >> 1;
    const int q_off = (ib << 5) + (l << 3);
    for (int sb = 0; sb < nsb; ++sb) {
        const size_t base = (size_t)sb * 56u;
        const size_t a_off = (size_t)(sb << 8) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)((sb << 3) + ib) * 4u;

        int w_lo[R], w_hi[R];
        float dl[R], delta[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint16_t sc0 = ld_u16(wr[r] + base + 48u);
            const uint16_t sc1 = ld_u16(wr[r] + base + 50u);
            const uint16_t sc2 = ld_u16(wr[r] + base + 52u);
            const uint16_t sc3 = ld_u16(wr[r] + base + 54u);
            const uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                  ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = __half2float(__ushort_as_half(scale_u16));
            const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
            const uint16_t sc_ib = (uint16_t)(sc_pair >> (6 * (ib & 1)));
            const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
            dl[r] = d * (float)(2 * sc3b + 1);
            const uint8_t qhb = __ldg(wr[r] + base + 32u + (size_t)(2 * ib + hf));
            const uint8_t qsb = __ldg(wr[r] + base + (size_t)(4 * ib + l));
            const uint32_t gidx = (uint32_t)qsb | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
            delta[r] = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint64_t gp = iq::c_iq1s_grid[gidx];
            w_lo[r] = (int)(uint32_t)gp;
            w_hi[r] = (int)(uint32_t)(gp >> 32);
        }

        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(dl[r] * da, (float)isum + delta[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 18u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint8_t* qp = wr[r] + base + 2u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int v0 = (int)(hi_nib ? (b0 >> 4) : (b0 & 15u)) - 8;
                const int v1 = (int)(hi_nib ? (b1 >> 4) : (b1 & 15u)) - 8;
                wl |= (v0 & 0xFF) << (8 * k);
                wh |= (v1 & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q4_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 20u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 4u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int v0 = (int)(hi_nib ? (b0 >> 4) : (b0 & 15u));
                const int v1 = (int)(hi_nib ? (b1 >> 4) : (b1 & 15u));
                wl |= v0 << (8 * k);
                wh |= v1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * (float)isum + mn[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 22u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= ((q0 - 16) & 0xFF) << (8 * k);
                wh |= ((q1 - 16) & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 24u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 4u);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= q0 << (8 * k);
                wh |= q1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * (float)isum + mn[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)         warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K)    warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K)    warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K)    warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_K)    warp_dot_q2k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XXS) warp_dot_iq2xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_XS)  warp_dot_iq2xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ2_S)   warp_dot_iq2s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_XXS) warp_dot_iq3xxs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ3_S)   warp_dot_iq3s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_NL)  warp_dot_iq4nl<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::MXFP4_BLK) warp_dot_mxfp4<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ4_XS)  warp_dot_iq4xs<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_S)   warp_dot_iq1s<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::IQ1_M)   warp_dot_iq1m<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_0)    warp_dot_q4_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_1)    warp_dot_q4_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_0)    warp_dot_q5_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_1)    warp_dot_q5_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else                                           warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)         return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K)    return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K)    return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K)    return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::Q2_K)    return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::IQ2_XXS) return (size_t)(K >> 8) * 66u;
    else if constexpr (QT == NcQuantType::IQ2_XS)  return (size_t)(K >> 8) * 74u;
    else if constexpr (QT == NcQuantType::IQ2_S)   return (size_t)(K >> 8) * 82u;
    else if constexpr (QT == NcQuantType::IQ3_XXS) return (size_t)(K >> 8) * 98u;
    else if constexpr (QT == NcQuantType::IQ3_S)   return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::IQ4_NL)  return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::MXFP4_BLK) return (size_t)(K >> 5) * 17u;
    else if constexpr (QT == NcQuantType::IQ4_XS)  return (size_t)(K >> 8) * 136u;
    else if constexpr (QT == NcQuantType::IQ1_S)   return (size_t)(K >> 8) * 50u;
    else if constexpr (QT == NcQuantType::IQ1_M)   return (size_t)(K >> 8) * 56u;
    else if constexpr (QT == NcQuantType::Q4_0)    return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::Q4_1)    return (size_t)(K >> 5) * 20u;
    else if constexpr (QT == NcQuantType::Q5_0)    return (size_t)(K >> 5) * 22u;
    else if constexpr (QT == NcQuantType::Q5_1)    return (size_t)(K >> 5) * 24u;
    else                                           return (size_t)(K >> 5) * 34u;
}

// ============================================================================
// 3. Dense K-Quant GEMV Kernels (M=1 specialized & M=2..4, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Vectorized F16 / F32 GEMV for M <= 4 (e.g. ffn_gate_inp F32 [512, 3072] or F16 weights)
template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f16_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const __half* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), w0.x, s); s = fmaf(kq_bf16_to_f32(ab[1]), w0.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), w1.x, s); s = fmaf(kq_bf16_to_f32(ab[3]), w1.y, s);
                s = fmaf(kq_bf16_to_f32(ab[4]), w2.x, s); s = fmaf(kq_bf16_to_f32(ab[5]), w2.y, s);
                s = fmaf(kq_bf16_to_f32(ab[6]), w3.x, s); s = fmaf(kq_bf16_to_f32(ab[7]), w3.y, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// 4. Fast Prefill Dequant Kernels (K-Quant -> BF16 on sm_80+ / FP16 on sm_75)
//    1 warp per superblock (256w) -> 8 outputs/lane, 0 spills, ~700+ GB/s!
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) return kq_f32_to_bf16(v);
    else if constexpr (std::is_same<DstT, float>::value) return v;
    else if constexpr (std::is_same<DstT, __nv_fp8_e4m3>::value) return __nv_fp8_e4m3(v * 32.0f);
    else return __float2half(v);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1));
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2));
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3));
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q));
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q);
}

template <typename DstT>
__device__ __forceinline__ void kq_store4_signed(DstT* y, uint32_t g, uint8_t signs4, float scale) {
    if constexpr (std::is_same<DstT, __nv_fp8_e4m3>::value) {
        uint32_t p = 0u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            const __nv_fp8_e4m3 f8(scale * (float)v * 32.0f);
            p |= (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&f8)) << (8 * k));
        }
        *reinterpret_cast<uint32_t*>(y) = p;
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int v = (int)((g >> (8 * k)) & 0xFFu);
            if (signs4 & (1u << k)) v = -v;
            y[k] = cvt_f32_dst<DstT>(scale * (float)v);
        }
    }
}

// IQ dequant kernels (added 2026-12-20): 1 warp per 256-element superblock, 8 values/lane.
// Mirrors warp_dot_iq* in this file (same layouts, scales and sign tables).
template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2xs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 74;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint16_t q16 = ld_u16(p + 2u + (size_t)(ib32 * 4 + l) * 2u);
    const uint8_t scb = __ldg(p + 66u + ib32);
    const uint8_t sc4 = (l < 2) ? (scb & 0xFu) : (scb >> 4);
    const float scale = d * (0.5f + (float)sc4) * 0.25f;
    const uint64_t grid = iq::c_iq2xs_grid[q16 & 511u];
    const uint8_t signs = iq::c_ksigns_iq2xs[q16 >> 9];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, signs & 0xFu, scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (signs >> 4) & 0xFu, scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq2s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 82;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t q0 = __ldg(p + 2u + (size_t)(ib32 * 4 + l));
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t gidx = (uint32_t)q0 | (((uint32_t)(qh >> (2 * l)) & 3u) << 8);
    const uint64_t grid = iq::c_iq2s_grid[gidx];
    const uint8_t sbyte = __ldg(p + 34u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 74u + (size_t)ib32);
    const float scale = d * (0.5f + (float)((l < 2) ? (scb & 0xFu) : (scb >> 4))) * 0.25f;
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, (uint32_t)grid, sbyte & 0xFu, scale);
    kq_store4_signed(y + 4, (uint32_t)(grid >> 32), (sbyte >> 4) & 0xFu, scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3xxs(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 98;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint32_t g0 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l))];
    const uint32_t g1 = iq::c_iq3xxs_grid[__ldg(p + 2u + (size_t)ib32 * 8u + (size_t)(2 * l + 1))];
    const uint32_t aux1 = ld_u32_a2(p + 66u + (size_t)ib32 * 4u);
    const float scale = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
    const uint8_t signs = iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, signs & 0xFu, scale);
    kq_store4_signed(y + 4, g1, (signs >> 4) & 0xFu, scale);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_iq3s(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const int ib32 = lane >> 2, l = lane & 3;
    const int q_off = (ib32 << 5) + (l << 3);
    const float d = ld_f16_f32(p);
    const uint8_t qh = __ldg(p + 66u + (size_t)ib32);
    const uint32_t i0 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l))     | (((uint32_t)(qh >> (2 * l))     & 1u) << 8);
    const uint32_t i1 = (uint32_t)__ldg(p + 2u + (size_t)(ib32 * 8 + 2 * l + 1)) | (((uint32_t)(qh >> (2 * l + 1)) & 1u) << 8);
    const uint32_t g0 = iq::c_iq3s_grid[i0];
    const uint32_t g1 = iq::c_iq3s_grid[i1];
    const uint8_t sbyte = __ldg(p + 74u + (size_t)(ib32 * 4 + l));
    const uint8_t scb = __ldg(p + 106u + (size_t)(ib32 >> 1));
    const uint8_t sc4 = (ib32 & 1) ? (scb >> 4) : (scb & 0xFu);
    const float scale = d * (1.0f + 2.0f * (float)sc4);
    DstT* y = dst + sb * 256 + q_off;
    kq_store4_signed(y, g0, sbyte & 0xFu, scale);
    kq_store4_signed(y + 4, g1, (sbyte >> 4) & 0xFu, scale);
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

__global__ void k_kq_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
// ============================================================================
// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void kq_store_q8_block_32(
    float y, int blk, int lane, uint8_t* __restrict__ act_img, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_img)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_img + K)[blk] = d;
        reinterpret_cast<float*>(act_img + K + dsz)[blk] = d * (float)sq;
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w1_batched(const uint8_t* __restrict__ latent_act_img,
                        const uint8_t* const* __restrict__ w1_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        __nv_bfloat16* __restrict__ inter_out,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= I) return;

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * col_bytes;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, L, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            inter_out[(int64_t)task * I + row0 + r] = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
        }
    }
}

// Fused W1 + clamped ReLU^2 + Q8_1 quantization (8 warps x 4 rows = 32 rows = 1 Q8_1 block, zero BF16 round-trip)
template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_batched_q8(const uint8_t* __restrict__ latent_act_img,
                           const uint8_t* const* __restrict__ w1_ptrs,
                           const int32_t* __restrict__ tok_idx,
                           uint8_t* __restrict__ inter_act_img,
                           int n_tasks, int L, int I,
                           size_t l_cs, size_t l_dsz,
                           size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane    = threadIdx.x & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    if (task >= n_tasks || blockIdx.x * 32 >= I) return;

    __shared__ float s_rel[32];

    const int tok = tok_idx[task];
    const uint8_t* xc = latent_act_img + (size_t)tok * l_cs;
    const uint8_t* base = w1_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(L);

    const uint8_t* wr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < I) ? (row0 + r) : (I - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
    warp_dot_dispatch<QT, 1, 4>(wr, L, l_dsz, xc, l_cs, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < I) {
            s_rel[warp_id * 4 + r] = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale)));
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        kq_store_q8_block_32(s_rel[lane], blockIdx.x, lane, inter_act_img + (size_t)task * i_cs, I, i_dsz);
    }
}

template <NcQuantType QT, int R>
__global__ void __launch_bounds__(128, 4)
k_kquant_moe_w2_batched(const uint8_t* __restrict__ inter_act_img,
                        const uint8_t* const* __restrict__ w2_ptrs,
                        const int32_t* __restrict__ tok_idx,
                        const float* __restrict__ weights,
                        float* __restrict__ latent_accum,
                        int n_tasks, int L, int I,
                        size_t col_bytes, size_t dsz) {
    const int task    = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * R;
    if (task >= n_tasks || row0 >= L) return;

    const int tok = tok_idx[task];
    const float wt = weights[task];
    const uint8_t* xc = inter_act_img + (size_t)task * col_bytes;
    const uint8_t* base = w2_ptrs[task];
    const size_t rb = kq_row_bytes_ct<QT>(I);

    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < L) ? (row0 + r) : (L - 1);
        wr[r] = base + (size_t)rr * rb;
    }

    float acc[R][1];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = 0.0f;

    warp_dot_dispatch<QT, 1, R>(wr, I, dsz, xc, col_bytes, 1, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = kq_warp_sum(acc[r][0]);
        if (lane == 0 && (row0 + r) < L) {
            atomicAdd(&latent_accum[(int64_t)tok * L + row0 + r], wt * s);
        }
    }
}

// Grouped Prefill (reuses each weight superblock across up to 4 tokens at a time, 0 spills!)
__global__ void __launch_bounds__(128, 8)
k_gather_act_img(const uint8_t* __restrict__ src_img,
                 const int32_t* __restrict__ tok_ids,
                 uint8_t* __restrict__ dst_img,
                 int n_tasks, size_t col_bytes) {
    const int task = blockIdx.y;
    if (task >= n_tasks) return;
    const int tok = tok_ids[task];
    const size_t n16 = col_bytes >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(src_img + (size_t)tok * col_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_img + (size_t)task * col_bytes);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __ldg(src + i);
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped(const uint8_t* __restrict__ latent_img,
                        const GpuExpertGroup* __restrict__ groups,
                        const int32_t* __restrict__ group_tok_ids,
                        int n_groups,
                        __nv_bfloat16* __restrict__ inter_out,
                        uint8_t* __restrict__ inter_act_img,
                        int L, int I, size_t col_bytes, size_t dsz,
                        size_t i_cs, size_t i_dsz, float clamp_scale) {
    const int g        = blockIdx.y;
    const int warp_id  = threadIdx.x >> 5;  // 0..7 (8 warps)
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32;   // 32 output rows/block -> 32x activation reuse from smem!
    if (g >= n_groups || row_base >= I) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);

    // 8 KiB shared activation cache: holds 8*960B (Nano L=768) or 4*1920B (Flash L=1536) in ONE cooperative load!
    __shared__ uint4 s_xb_u4[512];
    __shared__ float s_rel[8][32];
    uint8_t* s_xb = reinterpret_cast<uint8_t*>(s_xb_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const size_t tot_bytes = (size_t)nc * col_bytes;
        const bool use_smem = (tot_bytes <= 8192u) && ((col_bytes & 15u) == 0u);
        const uint8_t* xb_g = nullptr;
        if (use_smem) {
            if (group_tok_ids != nullptr) {
                // Direct gather from per-token latent_img straight into shared memory (skips k_gather_act_img!)
                const int row_u4 = (int)(col_bytes >> 4);
                const int n_u4 = nc * row_u4;
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    const int j = idx / row_u4;
                    const int u = idx - j * row_u4;
                    const int tok = __ldg(group_tok_ids + grp.tok_offset + off + j);
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(latent_img + (size_t)tok * col_bytes);
                    s_xb_u4[idx] = __ldg(src_u4 + u);
                }
            } else {
                xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
                const int n_u4 = (int)(tot_bytes >> 4);
                const uint4* src_u4 = reinterpret_cast<const uint4*>(xb_g);
                for (int idx = threadIdx.x; idx < n_u4; idx += 256) {
                    s_xb_u4[idx] = __ldg(src_u4 + idx);
                }
            }
            __syncthreads();
        } else {
            xb_g = latent_img + (size_t)(grp.tok_offset + off) * col_bytes;
        }

        #pragma unroll 1
        for (int ri = 0; ri < 4; ++ri) {
            const int row = row_base + ri * 8 + warp_id;
            if (row < I) {
                const uint8_t* wr[1] = { grp.w1_packed + (size_t)row * rb };
                float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
                if (use_smem) {
                    warp_dot_dispatch<QT, 8, 1, true>(wr, L, dsz, s_xb, col_bytes, nc, lane, acc);
                } else {
                    warp_dot_dispatch<QT, 8, 1, false>(wr, L, dsz, xb_g, col_bytes, nc, lane, acc);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nc) {
                        float s = kq_warp_sum(acc[0][j]);
                        if (lane == 0) {
                            __nv_bfloat16 ob = kq_f32_to_bf16(kq_clamped_relu2(s, clamp_scale));
                            if (fuse_q8) {
                                s_rel[j][ri * 8 + warp_id] = kq_bf16_to_f32(ob);
                            } else {
                                inter_out[(int64_t)(grp.tok_offset + off + j) * I + row] = ob;
                            }
                        }
                    }
                }
            }
        }
        if (fuse_q8) {
            __syncthreads();
            if (warp_id < nc) {
                const int task = grp.tok_offset + off + warp_id;
                kq_store_q8_block_32(s_rel[warp_id][lane], blockIdx.x, lane,
                                     inter_act_img + (size_t)task * i_cs, I, i_dsz);
            }
            __syncthreads();
        } else if (use_smem) {
            __syncthreads();
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped(const uint8_t* __restrict__ inter_act_img,
                        const GpuExpertGroup* __restrict__ groups,
                        int n_groups,
                        const int32_t* __restrict__ group_tok_ids,
                        const float* __restrict__ group_weights,
                        float* __restrict__ latent_accum,
                        int L, int I, size_t col_bytes, size_t dsz) {
    const int g       = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;  // 0..7 (8 rows/block -> 8x smem activation reuse!)
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    if (g >= n_groups) return;

    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const uint8_t* row_base_ptr = (row < L) ? (grp.w2_packed + (size_t)row * rb) : nullptr;

    // 10 KiB tiled shared memory: 8 tokens x 1024 weights (4 superblocks: 1024B q + 128B d + 128B s = 1280B/tok)
    __shared__ uint4 s_tile_u4[640];
    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_u4);

    for (int off = 0; off < grp.count; off += 8) {
        const int nc = (grp.count - off < 8) ? (grp.count - off) : 8;
        const uint8_t* xb_g = inter_act_img + (size_t)(grp.tok_offset + off) * col_bytes;
        float acc[1][8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < I; k0 += 1024) {
            const int k_tile = (I - k0 < 1024) ? (I - k0) : 1024;
            const int q_u4 = k_tile >> 4;
            const int d_f  = k_tile >> 5;
            const size_t tile_dsz = 128u;
            const size_t tile_cs  = 1280u;

            const int tot_q_u4 = nc * q_u4;
            for (int idx = threadIdx.x; idx < tot_q_u4; idx += 256) {
                const int j = idx / q_u4;
                const int u = idx - j * q_u4;
                const uint4* src = reinterpret_cast<const uint4*>(xb_g + (size_t)j * col_bytes + k0);
                reinterpret_cast<uint4*>(s_tile + (size_t)j * tile_cs)[u] = __ldg(src + u);
            }
            const int tot_df = nc * d_f;
            for (int idx = threadIdx.x; idx < tot_df; idx += 256) {
                const int j = idx / d_f;
                const int f = idx - j * d_f;
                const uint8_t* xc = xb_g + (size_t)j * col_bytes;
                const int blk_off = (k0 >> 5) + f;
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I) + blk_off);
                reinterpret_cast<float*>(s_tile + (size_t)j * tile_cs + k_tile + tile_dsz)[f] =
                    __ldg(reinterpret_cast<const float*>(xc + I + dsz) + blk_off);
            }
            __syncthreads();

            if (row < L) {
                const uint8_t* wr[1] = { row_base_ptr + kq_row_bytes_ct<QT>(k0) };
                warp_dot_dispatch<QT, 8, 1, true>(wr, k_tile, tile_dsz, s_tile, tile_cs, nc, lane, acc);
            }
            __syncthreads();
        }

        if (row < L) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < nc) {
                    float s = kq_warp_sum(acc[0][j]);
                    if (lane == 0) {
                        const int idx = grp.tok_offset + off + j;
                        atomicAdd(&latent_accum[(int64_t)group_tok_ids[idx] * L + row], group_weights[idx] * s);
                    }
                }
            }
        }
    }
}

template <NcQuantType QT, typename OutT>
void launch_kquant_gemv_t(const uint8_t* W, const uint8_t* act_img, OutT* C,
                          int M, int N, int K, cudaStream_t stream) {
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    if (M == 1) {
        if (N >= 1024) {
            const int blocks = (N + 7) / 8;
            k_kquant_gemv<QT, 1, 2, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        } else {
            const int blocks = (N + 1) / 2;
            k_kquant_gemv<QT, 1, 1, OutT, 2><<<blocks, 64, 0, stream>>>(W, act_img, C, 1, N, K, cs, dsz);
        }
    } else if (M <= 4) {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 4, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    } else {
        const int blocks = (N + 3) / 4;
        k_kquant_gemv<QT, 6, 1, OutT, 4><<<blocks, 128, 0, stream>>>(W, act_img, C, M, N, K, cs, dsz);
    }
}

template <typename DstT>
void launch_dequant_t(NcQuantType qt, const uint8_t* src, DstT* dst, int64_t total_elems, cudaStream_t stream) {
    if (qt == NcQuantType::Q8_0) {
        int64_t nb = total_elems / 32;
        k_dequant_q8_0<DstT><<<(int)((nb + 3) / 4), 128, 0, stream>>>(src, dst, nb);
    } else {
        int64_t nsb = total_elems / 256;
        int blocks = (int)((nsb + 3) / 4);
        if (qt == NcQuantType::Q4_K)      k_dequant_q4k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q6_K) k_dequant_q6k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q5_K) k_dequant_q5k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::Q3_K) k_dequant_q3k<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::IQ2_XS)  k_dequant_iq2xs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::IQ2_S)   k_dequant_iq2s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::IQ3_XXS) k_dequant_iq3xxs<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
        else if (qt == NcQuantType::IQ3_S)   k_dequant_iq3s<DstT><<<blocks, 128, 0, stream>>>(src, dst, nsb);
    }
}

// Keep this list in sync with the cases implemented in launch_dequant_t above.
bool nc_dequant_t_supports(NcQuantType qt) {
    switch (qt) {
        case NcQuantType::Q8_0:
        case NcQuantType::Q4_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q3_K:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S:
            return true;
        default:
            return false;
    }
}

// Fallback for quant types without a native dequant kernel: chunk M into GEMV tiles (<= 6 rows).
template <typename OutT>
void launch_kquant_gemv_any(NcQuantType qt, const uint8_t* W, const uint8_t* act_img, OutT* C,
                            int M, int N, int K, cudaStream_t stream) {
    switch (qt) {
        case NcQuantType::Q4_K:      launch_kquant_gemv_t<NcQuantType::Q4_K, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q6_K:      launch_kquant_gemv_t<NcQuantType::Q6_K, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q5_K:      launch_kquant_gemv_t<NcQuantType::Q5_K, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q3_K:      launch_kquant_gemv_t<NcQuantType::Q3_K, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q8_0:      launch_kquant_gemv_t<NcQuantType::Q8_0, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q2_K:      launch_kquant_gemv_t<NcQuantType::Q2_K, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ2_XXS:   launch_kquant_gemv_t<NcQuantType::IQ2_XXS, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ2_XS:    launch_kquant_gemv_t<NcQuantType::IQ2_XS, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ3_XXS:   launch_kquant_gemv_t<NcQuantType::IQ3_XXS, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ2_S:     launch_kquant_gemv_t<NcQuantType::IQ2_S, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ3_S:     launch_kquant_gemv_t<NcQuantType::IQ3_S, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ4_NL:    launch_kquant_gemv_t<NcQuantType::IQ4_NL, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::MXFP4_BLK: launch_kquant_gemv_t<NcQuantType::MXFP4_BLK, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ4_XS:    launch_kquant_gemv_t<NcQuantType::IQ4_XS, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ1_S:     launch_kquant_gemv_t<NcQuantType::IQ1_S, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::IQ1_M:     launch_kquant_gemv_t<NcQuantType::IQ1_M, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q4_0:      launch_kquant_gemv_t<NcQuantType::Q4_0, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q4_1:      launch_kquant_gemv_t<NcQuantType::Q4_1, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q5_0:      launch_kquant_gemv_t<NcQuantType::Q5_0, OutT>(W, act_img, C, M, N, K, stream); break;
        case NcQuantType::Q5_1:      launch_kquant_gemv_t<NcQuantType::Q5_1, OutT>(W, act_img, C, M, N, K, stream); break;
        default: break;
    }
}

}  // namespace

// ============================================================================
// Public Host Dispatch API
// ============================================================================

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_fp8(NcQuantType qt, const uint8_t* src, __nv_fp8_e4m3* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_fp8_e4m3>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<float>(qt, src, dst, total_elems, stream);
}

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
            : (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            float* c_f32 = a_f32 + (int64_t)M * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f16_to_f32");
            k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* c_f16 = a_f16 + (int64_t)M * K;
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        float* c_f32 = a_f32 + (int64_t)M * K;
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
        return;
    }

    // Safety net: types without a native launch_dequant_t kernel must not fall through to the
    // no-op dequant + cublasGemmEx path; chunk M into <=6-row GEMV tiles instead.
    if (M > 6 && !nc_dequant_t_supports(W.qtype)) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        const size_t cs = nc_act_img_col_bytes(K);
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_kquant_gemv_any<__nv_bfloat16>(W.qtype, W.raw, img + (size_t)m * cs,
                                                  C + (int64_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XXS: launch_kquant_gemv_t<NcQuantType::IQ2_XXS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XS:  launch_kquant_gemv_t<NcQuantType::IQ2_XS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_XXS: launch_kquant_gemv_t<NcQuantType::IQ3_XXS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_S:   launch_kquant_gemv_t<NcQuantType::IQ2_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_S:   launch_kquant_gemv_t<NcQuantType::IQ3_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_NL:  launch_kquant_gemv_t<NcQuantType::IQ4_NL, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::MXFP4_BLK:  launch_kquant_gemv_t<NcQuantType::MXFP4_BLK, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_XS:  launch_kquant_gemv_t<NcQuantType::IQ4_XS, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_S:   launch_kquant_gemv_t<NcQuantType::IQ1_S, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_M:   launch_kquant_gemv_t<NcQuantType::IQ1_M, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
                   : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N)));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f32");
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
            : (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f16_to_f32");
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }

    // Safety net: types without a native launch_dequant_t kernel must not fall through to the
    // no-op dequant + cublasGemmEx path; chunk M into <=6-row GEMV tiles instead.
    if (M > 6 && !nc_dequant_t_supports(W.qtype)) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        const size_t cs = nc_act_img_col_bytes(K);
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_kquant_gemv_any<float>(W.qtype, W.raw, img + (size_t)m * cs,
                                          C + (int64_t)m * N, mc, N, K, stream);
        }
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XXS: launch_kquant_gemv_t<NcQuantType::IQ2_XXS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_XS:  launch_kquant_gemv_t<NcQuantType::IQ2_XS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_XXS: launch_kquant_gemv_t<NcQuantType::IQ3_XXS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ2_S:   launch_kquant_gemv_t<NcQuantType::IQ2_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ3_S:   launch_kquant_gemv_t<NcQuantType::IQ3_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_NL:  launch_kquant_gemv_t<NcQuantType::IQ4_NL, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::MXFP4_BLK:  launch_kquant_gemv_t<NcQuantType::MXFP4_BLK, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ4_XS:  launch_kquant_gemv_t<NcQuantType::IQ4_XS, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_S:   launch_kquant_gemv_t<NcQuantType::IQ1_S, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::IQ1_M:   launch_kquant_gemv_t<NcQuantType::IQ1_M, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, float>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
                   : ((size_t)N * (size_t)K + (size_t)M * (size_t)K));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear_f32 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// Volta / Turing prefill: the K-quant weight dequantized to f16 in scratch, then one fp16 tensor-core GEMM with
// f16 activations that the caller converted once per input (nc_kquant_linear_f32 converts bf16->f16 per matrix).
bool nc_kquant_linear_f16a(cublasHandle_t handle, const __half* A, const NcLinearWeight& W, float* C, int M,
                           __half* w_scratch, size_t scratch_elems, cudaStream_t stream) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16 || W.qtype == NcQuantType::F32) return false;
    if (w_scratch == nullptr || scratch_elems < (size_t)N * (size_t)K) return false;
    nc_dequant_to_f16(W.qtype, W.raw, w_scratch, (int64_t)N * K, stream);
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                        w_scratch, CUDA_R_16F, K, A, CUDA_R_16F, K, &beta,
                        C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;

    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        if (latent_in != nullptr) {
            nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        }
        lat_img = latent_act_scratch;
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    if ((inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XXS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_XXS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_XS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ3_XXS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ3_XXS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ2_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ2_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ3_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ3_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ4_NL: k_kquant_moe_w1_batched_q8<NcQuantType::IQ4_NL><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::MXFP4_BLK: k_kquant_moe_w1_batched_q8<NcQuantType::MXFP4_BLK><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ4_XS: k_kquant_moe_w1_batched_q8<NcQuantType::IQ4_XS><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ1_S: k_kquant_moe_w1_batched_q8<NcQuantType::IQ1_S><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::IQ1_M: k_kquant_moe_w1_batched_q8<NcQuantType::IQ1_M><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            default: break;
        }
    } else {
        dim3 g1((inter_dim + 7) / 8, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched<NcQuantType::Q4_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched<NcQuantType::Q6_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched<NcQuantType::Q5_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched<NcQuantType::Q3_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched<NcQuantType::Q8_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XXS: k_kquant_moe_w1_batched<NcQuantType::IQ2_XXS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_XS: k_kquant_moe_w1_batched<NcQuantType::IQ2_XS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ3_XXS: k_kquant_moe_w1_batched<NcQuantType::IQ3_XXS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched<NcQuantType::Q2_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ2_S: k_kquant_moe_w1_batched<NcQuantType::IQ2_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ3_S: k_kquant_moe_w1_batched<NcQuantType::IQ3_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ4_NL: k_kquant_moe_w1_batched<NcQuantType::IQ4_NL, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::MXFP4_BLK: k_kquant_moe_w1_batched<NcQuantType::MXFP4_BLK, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ4_XS: k_kquant_moe_w1_batched<NcQuantType::IQ4_XS, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ1_S: k_kquant_moe_w1_batched<NcQuantType::IQ1_S, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::IQ1_M: k_kquant_moe_w1_batched<NcQuantType::IQ1_M, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched<NcQuantType::Q4_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched<NcQuantType::Q4_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched<NcQuantType::Q5_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched<NcQuantType::Q5_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            default: break;
        }
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_tasks);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_batched<NcQuantType::Q4_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_batched<NcQuantType::Q6_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_batched<NcQuantType::Q5_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_batched<NcQuantType::Q3_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_batched<NcQuantType::Q8_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w2_batched<NcQuantType::IQ2_XXS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XS:  k_kquant_moe_w2_batched<NcQuantType::IQ2_XS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w2_batched<NcQuantType::IQ3_XXS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_batched<NcQuantType::Q2_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_S:   k_kquant_moe_w2_batched<NcQuantType::IQ2_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_S:   k_kquant_moe_w2_batched<NcQuantType::IQ3_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_NL:  k_kquant_moe_w2_batched<NcQuantType::IQ4_NL, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::MXFP4_BLK:  k_kquant_moe_w2_batched<NcQuantType::MXFP4_BLK, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_XS:  k_kquant_moe_w2_batched<NcQuantType::IQ4_XS, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_S:   k_kquant_moe_w2_batched<NcQuantType::IQ1_S, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_M:   k_kquant_moe_w2_batched<NcQuantType::IQ1_M, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_batched<NcQuantType::Q4_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_batched<NcQuantType::Q4_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_batched<NcQuantType::Q5_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_batched<NcQuantType::Q5_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

// =====================================================================================================================
// Tensor-core grouped MoE prefill for scale-only GGUF expert types (no per-block minimum): MXFP4 (GGUF), IQ2_XXS,
// IQ2_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q8_0. One block = 64 weight rows x up to 64 tokens of one expert. Each k-tile of
// 128 weights is decoded once into int8 + a scale per 16 weights in shared memory; activations are the int8 Q8_1
// image with one scale per 32. mma.sync m16n8k16 s8 gives the exact integer dot of every 16 weights, which is
// scaled into fp32 accumulators. sm_80+ (the host only launches it there).
// =====================================================================================================================
namespace {

constexpr int KQTC_BM = 64, KQTC_BN = 64, KQTC_KT = 128, KQTC_LD = KQTC_KT + 16;  // LD: bank-conflict-free rows

__host__ __device__ constexpr bool kq_tc_type(NcQuantType qt) {
    return qt == NcQuantType::MXFP4_BLK || qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS ||
           qt == NcQuantType::IQ3_XXS || qt == NcQuantType::IQ4_NL || qt == NcQuantType::IQ4_XS ||
           qt == NcQuantType::Q8_0;
}

// 8 bits -> 8 bytes of 0xFF (bit set) / 0x00, low 4 bits in .x, high 4 in .y
__device__ __forceinline__ uint2 kqtc_sign_bytes(uint32_t s) {
    const uint32_t lo = ((( s       & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    const uint32_t hi = ((((s >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return make_uint2(lo, hi);
}
// Bytewise: m ? -g : g  (g bytes < 128)
__device__ __forceinline__ uint32_t kqtc_apply_sign(uint32_t g, uint32_t m) { return __vsub4(g ^ m, m); }

__device__ __forceinline__ uint32_t kqtc_lut4(const int8_t* lut, uint32_t nib4) {
    return (uint32_t)(uint8_t)lut[nib4 & 15u] | ((uint32_t)(uint8_t)lut[(nib4 >> 4) & 15u] << 8) |
           ((uint32_t)(uint8_t)lut[(nib4 >> 8) & 15u] << 16) | ((uint32_t)(uint8_t)lut[(nib4 >> 12) & 15u] << 24);
}

__device__ __forceinline__ float kqtc_e8m0_half(uint8_t e) {
    return e < 2 ? (e ? 0x1p-127f : 0.0f) : __uint_as_float((uint32_t)(e - 1) << 23);
}

// Decode 32 weights (block `blk` of 32 in a row) into out[8] words of int8 and the scales of its two 16-halves.
template <NcQuantType QT>
__device__ __forceinline__ void kqtc_decode32(const uint8_t* __restrict__ row, int blk, uint32_t (&out)[8],
                                              float& s_lo, float& s_hi) {
    if constexpr (QT == NcQuantType::MXFP4_BLK) {
        const uint8_t* p = row + (size_t)blk * 17u;
        s_lo = s_hi = kqtc_e8m0_half(p[0]);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)p[1 + 4 * w] | ((uint32_t)p[2 + 4 * w] << 8) |
                               ((uint32_t)p[3 + 4 * w] << 16) | ((uint32_t)p[4 + 4 * w] << 24);
            // low nibbles -> weights 4w..4w+3, high nibbles -> 16+4w..
            const uint32_t lo = (q & 0x0Fu) | ((q >> 4) & 0xF0u) | ((q >> 8) & 0xF00u) | ((q >> 12) & 0xF000u);
            const uint32_t hi = ((q >> 4) & 0x0Fu) | ((q >> 8) & 0xF0u) | ((q >> 12) & 0xF00u) | ((q >> 16) & 0xF000u);
            out[w]     = kqtc_lut4(iq::c_kvalues_mxfp4x2, lo);
            out[4 + w] = kqtc_lut4(iq::c_kvalues_mxfp4x2, hi);
        }
    } else if constexpr (QT == NcQuantType::IQ4_NL) {
        const uint8_t* p = row + (size_t)blk * 18u;
        s_lo = s_hi = ld_f16_f32(p);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)p[2 + 4 * w] | ((uint32_t)p[3 + 4 * w] << 8) |
                               ((uint32_t)p[4 + 4 * w] << 16) | ((uint32_t)p[5 + 4 * w] << 24);
            const uint32_t lo = (q & 0x0Fu) | ((q >> 4) & 0xF0u) | ((q >> 8) & 0xF00u) | ((q >> 12) & 0xF000u);
            const uint32_t hi = ((q >> 4) & 0x0Fu) | ((q >> 8) & 0xF0u) | ((q >> 12) & 0xF00u) | ((q >> 16) & 0xF000u);
            out[w]     = kqtc_lut4(iq::c_kvalues_iq4nl, lo);
            out[4 + w] = kqtc_lut4(iq::c_kvalues_iq4nl, hi);
        }
    } else if constexpr (QT == NcQuantType::IQ4_XS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 136u;
        const float d = ld_f16_f32(p);
        const uint16_t sh = ld_u16(p + 2);
        const int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        s_lo = s_hi = d * (float)(ls - 32);
        const uint8_t* qs = p + 8 + ib * 16;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t q = (uint32_t)qs[4 * w] | ((uint32_t)qs[4 * w + 1] << 8) |
                               ((uint32_t)qs[4 * w + 2] << 16) | ((uint32_t)qs[4 * w + 3] << 24);
            const uint32_t lo = (q & 0x0Fu) | ((q >> 4) & 0xF0u) | ((q >> 8) & 0xF00u) | ((q >> 12) & 0xF000u);
            const uint32_t hi = ((q >> 4) & 0x0Fu) | ((q >> 8) & 0xF0u) | ((q >> 12) & 0xF00u) | ((q >> 16) & 0xF000u);
            out[w]     = kqtc_lut4(iq::c_kvalues_iq4nl, lo);
            out[4 + w] = kqtc_lut4(iq::c_kvalues_iq4nl, hi);
        }
    } else if constexpr (QT == NcQuantType::Q8_0) {
        const uint8_t* p = row + (size_t)blk * 34u;
        s_lo = s_hi = ld_f16_f32(p);
        #pragma unroll
        for (int w = 0; w < 8; ++w) out[w] = (uint32_t)ld_u16(p + 2 + 4 * w) | ((uint32_t)ld_u16(p + 4 + 4 * w) << 16);
    } else if constexpr (QT == NcQuantType::IQ2_XXS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 66u;
        const uint8_t* q = p + 2 + ib * 8;
        const uint32_t aux1 = (uint32_t)ld_u16(q + 4) | ((uint32_t)ld_u16(q + 6) << 16);
        s_lo = s_hi = ld_f16_f32(p) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq::c_iq2xxs_grid[q[l]];
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u]);
            out[2 * l]     = kqtc_apply_sign((uint32_t)g, m.x);
            out[2 * l + 1] = kqtc_apply_sign((uint32_t)(g >> 32), m.y);
        }
    } else if constexpr (QT == NcQuantType::IQ2_XS) {
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 74u;
        const float d = ld_f16_f32(p) * 0.25f;
        const uint8_t sc = p[66 + ib];
        s_lo = d * (0.5f + (float)(sc & 15u));
        s_hi = d * (0.5f + (float)(sc >> 4));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = ld_u16(p + 2 + ib * 8 + 2 * l);
            const uint64_t g = iq::c_iq2xs_grid[q16 & 511u];
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[q16 >> 9]);
            out[2 * l]     = kqtc_apply_sign((uint32_t)g, m.x);
            out[2 * l + 1] = kqtc_apply_sign((uint32_t)(g >> 32), m.y);
        }
    } else {  // IQ3_XXS
        const int sb = blk >> 3, ib = blk & 7;
        const uint8_t* p = row + (size_t)sb * 98u;
        const uint8_t* q = p + 2 + ib * 8;
        const uint32_t aux1 = (uint32_t)ld_u16(p + 66 + ib * 4) | ((uint32_t)ld_u16(p + 68 + ib * 4) << 16);
        s_lo = s_hi = ld_f16_f32(p) * (0.5f + (float)(aux1 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 m = kqtc_sign_bytes(iq::c_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u]);
            out[2 * l]     = kqtc_apply_sign(iq::c_iq3xxs_grid[q[2 * l]], m.x);
            out[2 * l + 1] = kqtc_apply_sign(iq::c_iq3xxs_grid[q[2 * l + 1]], m.y);
        }
    }
}

__device__ __forceinline__ void kqtc_mma_s8_m16n8k16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(STRATA_USE_HIP)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
#else
    (void)c; (void)a0; (void)a1; (void)b;
#endif
}

struct KqTcSmem {
    int8_t w[KQTC_BM][KQTC_LD];            // decoded weights of the k-tile
    int8_t x[KQTC_BN][KQTC_LD];            // activations of the k-tile
    float  ws[KQTC_BM][KQTC_KT / 16];      // weight scale per 16
    float  xd[KQTC_BN][KQTC_KT / 32];      // activation scale per 32
};

// acc[nt][i] for this warp: rows wr*16 + gid (+8), tokens wc*32 + nt*8 + tig*2 (+1). 8 warps: 4 x 2.
// `tok_col(j)` gives the activation image column of token j of the chunk, or nullptr past nc.
template <NcQuantType QT, class TokCol>
__device__ __forceinline__ void kqtc_gemm_tile(KqTcSmem& sm, const uint8_t* __restrict__ wbase, size_t rb,
                                               int row0, int M, int K, size_t dsz, int nc, const TokCol& tok_col,
                                               float (&acc)[4][4]) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KQTC_KT) {
        const int kt = min(KQTC_KT, K - k0);   // multiple of 32
        __syncthreads();
        // decode: 64 rows x (kt/32) blocks, one per thread (kt = 128 -> 256 units)
        for (int u = tid; u < KQTC_BM * (kt >> 5); u += blockDim.x) {
            const int r = u / (kt >> 5), b = u - r * (kt >> 5);
            uint32_t v[8];
            float slo = 0.0f, shi = 0.0f;
            if (row0 + r < M) {
                kqtc_decode32<QT>(wbase + (size_t)(row0 + r) * rb, (k0 >> 5) + b, v, slo, shi);
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) v[w] = 0u;
            }
            uint4* dst = reinterpret_cast<uint4*>(&sm.w[r][b * 32]);
            dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
            dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
            sm.ws[r][2 * b] = slo;
            sm.ws[r][2 * b + 1] = shi;
        }
        // activations: KQTC_BN tokens x kt bytes (uint4 chunks) + scales
        const int ch = kt >> 4;
        for (int u = tid; u < KQTC_BN * ch; u += blockDim.x) {
            const int j = u / ch, c = u - j * ch;
            const uint8_t* col = (j < nc) ? tok_col(j) : nullptr;
            reinterpret_cast<uint4*>(&sm.x[j][0])[c] =
                col ? __ldg(reinterpret_cast<const uint4*>(col + k0) + c) : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int u = tid; u < KQTC_BN * (kt >> 5); u += blockDim.x) {
            const int j = u / (kt >> 5), b = u - j * (kt >> 5);
            const uint8_t* col = (j < nc) ? tok_col(j) : nullptr;
            sm.xd[j][b] = col ? __ldg(reinterpret_cast<const float*>(col + K) + (k0 >> 5) + b) : 0.0f;
        }
        __syncthreads();

        const int ra = wr * 16 + gid;
        #pragma unroll 2
        for (int k16 = 0; k16 < (kt >> 4); ++k16) {
            const int kk = k16 * 16 + tig * 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.w[ra][kk]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.w[ra + 8][kk]);
            const float w0 = sm.ws[ra][k16], w1 = sm.ws[ra + 8][k16];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tb = wc * 32 + nt * 8;
                const uint32_t bb = *reinterpret_cast<const uint32_t*>(&sm.x[tb + gid][kk]);
                int c[4] = {0, 0, 0, 0};
                kqtc_mma_s8_m16n8k16(c, a0, a1, bb);
                const float x0 = sm.xd[tb + tig * 2][k16 >> 1], x1 = sm.xd[tb + tig * 2 + 1][k16 >> 1];
                acc[nt][0] = fmaf((float)c[0], w0 * x0, acc[nt][0]);
                acc[nt][1] = fmaf((float)c[1], w0 * x1, acc[nt][1]);
                acc[nt][2] = fmaf((float)c[2], w1 * x0, acc[nt][2]);
                acc[nt][3] = fmaf((float)c[3], w1 * x1, acc[nt][3]);
            }
        }
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w1_grouped_tc(const uint8_t* __restrict__ latent_img, const GpuExpertGroup* __restrict__ groups,
                           const int32_t* __restrict__ group_tok_ids, int n_groups,
                           __nv_bfloat16* __restrict__ inter_out, uint8_t* __restrict__ inter_act_img,
                           int L, int I, size_t col_bytes, size_t dsz, size_t i_cs, size_t i_dsz, float clamp_scale) {
    __shared__ __align__(16) KqTcSmem sm;
    const int g = blockIdx.y, row0 = blockIdx.x * KQTC_BM;
    if (g >= n_groups || row0 >= I) return;
    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(L);
    const bool fuse_q8 = (inter_act_img != nullptr) && ((I & 31) == 0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    // epilogue staging reuses the tile memory: [token][row] floats
    float (*s_out)[KQTC_BM + 1] = reinterpret_cast<float (*)[KQTC_BM + 1]>(&sm);
    static_assert(sizeof(KqTcSmem) >= sizeof(float) * KQTC_BN * (KQTC_BM + 1), "epilogue staging fits");

    for (int off = 0; off < grp.count; off += KQTC_BN) {
        const int nc = min(KQTC_BN, grp.count - off);
        auto tok_col = [&](int j) -> const uint8_t* {
            const int t = group_tok_ids ? __ldg(group_tok_ids + grp.tok_offset + off + j) : (grp.tok_offset + off + j);
            return latent_img + (size_t)t * col_bytes;
        };
        float acc[4][4];
        kqtc_gemm_tile<QT>(sm, grp.w1_packed, rb, row0, I, L, dsz, nc, tok_col, acc);
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int r = wr * 16 + gid, t = wc * 32 + nt * 8 + tig * 2;
            s_out[t][r]         = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][0], clamp_scale)));
            s_out[t + 1][r]     = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][1], clamp_scale)));
            s_out[t][r + 8]     = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][2], clamp_scale)));
            s_out[t + 1][r + 8] = kq_bf16_to_f32(kq_f32_to_bf16(kq_clamped_relu2(acc[nt][3], clamp_scale)));
        }
        __syncthreads();
        if (fuse_q8) {
            // one warp per (token, 32-row block): the Q8_1 inter image is per token, blocks of 32 along I
            for (int u = warp; u < nc * (KQTC_BM / 32); u += 8) {
                const int j = u >> 1, half = u & 1;
                if (row0 + half * 32 >= I) continue;
                kq_store_q8_block_32(s_out[j][half * 32 + lane], (row0 >> 5) + half, lane,
                                     inter_act_img + (size_t)(grp.tok_offset + off + j) * i_cs, I, i_dsz);
            }
        } else {
            for (int u = threadIdx.x; u < nc * KQTC_BM; u += blockDim.x) {
                const int j = u / KQTC_BM, r = u - j * KQTC_BM;
                if (row0 + r < I) inter_out[(int64_t)(grp.tok_offset + off + j) * I + row0 + r] = kq_f32_to_bf16(s_out[j][r]);
            }
        }
        __syncthreads();
    }
}

template <NcQuantType QT>
__global__ void __launch_bounds__(256, 2)
k_kquant_moe_w2_grouped_tc(const uint8_t* __restrict__ inter_act_img, const GpuExpertGroup* __restrict__ groups,
                           int n_groups, const int32_t* __restrict__ group_tok_ids,
                           const float* __restrict__ group_weights, float* __restrict__ latent_accum,
                           int L, int I, size_t col_bytes, size_t dsz) {
    __shared__ __align__(16) KqTcSmem sm;
    const int g = blockIdx.y, row0 = blockIdx.x * KQTC_BM;
    if (g >= n_groups || row0 >= L) return;
    const GpuExpertGroup grp = groups[g];
    const size_t rb = kq_row_bytes_ct<QT>(I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int wr = warp >> 1, wc = warp & 1;
    for (int off = 0; off < grp.count; off += KQTC_BN) {
        const int nc = min(KQTC_BN, grp.count - off);
        auto tok_col = [&](int j) -> const uint8_t* {
            return inter_act_img + (size_t)(grp.tok_offset + off + j) * col_bytes;
        };
        float acc[4][4];
        kqtc_gemm_tile<QT>(sm, grp.w2_packed, rb, row0, L, I, dsz, nc, tok_col, acc);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = row0 + wr * 16 + gid + ((i & 2) ? 8 : 0);
                const int j = wc * 32 + nt * 8 + tig * 2 + (i & 1);
                if (j < nc && r < L) {
                    const int task = grp.tok_offset + off + j;
                    atomicAdd(&latent_accum[(int64_t)__ldg(group_tok_ids + task) * L + r], __ldg(group_weights + task) * acc[nt][i]);
                }
            }
        }
    }
}

}  // namespace

bool nc_kquant_grouped_tc_supported(NcQuantType w1_qt, NcQuantType w2_qt, int latent_dim, int inter_dim) {
#if defined(STRATA_USE_HIP)
    (void)w1_qt; (void)w2_qt; (void)latent_dim; (void)inter_dim;
    return false;
#else
    return kq_tc_type(w1_qt) && kq_tc_type(w2_qt) && (latent_dim & 31) == 0 && (inter_dim & 31) == 0;
#endif
}

#define NC_KQTC_SWITCH(QT_, KERNEL, GRID, STREAM, ...) \
    switch (QT_) { \
        case NcQuantType::MXFP4_BLK: KERNEL<NcQuantType::MXFP4_BLK><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ2_XXS: KERNEL<NcQuantType::IQ2_XXS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ2_XS: KERNEL<NcQuantType::IQ2_XS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ3_XXS: KERNEL<NcQuantType::IQ3_XXS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ4_NL: KERNEL<NcQuantType::IQ4_NL><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::IQ4_XS: KERNEL<NcQuantType::IQ4_XS><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        case NcQuantType::Q8_0: KERNEL<NcQuantType::Q8_0><<<GRID, 256, 0, STREAM>>>(__VA_ARGS__); break; \
        default: break; \
    }

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc) {
    if (n_groups <= 0 || total_tasks <= 0) return;
    use_tc = use_tc && nc_kquant_grouped_tc_supported(w1_qt, w2_qt, latent_dim, inter_dim);

    if (latent_in != nullptr) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    // Direct smem gather in w1_grouped skips k_gather_act_img whenever 8 rows fit in 8 KiB smem (100% of Nano L=768!)
    const bool direct_gather = ((size_t)8 * l_cs <= 8192u) && ((l_cs & 15u) == 0u);
    const uint8_t* w1_lat_img = direct_gather ? latent_act_scratch : grouped_latent_scratch;
    const int32_t* w1_tok_ids = direct_gather ? d_group_tok_ids : nullptr;
    if (!direct_gather) {
        dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
        k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);
    }

    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    uint8_t* fused_i_q8 = ((inter_dim & 31) == 0) ? inter_act_scratch : nullptr;

    if (use_tc) {
        const dim3 t1((unsigned)((inter_dim + KQTC_BM - 1) / KQTC_BM), (unsigned)n_groups);
        NC_KQTC_SWITCH(w1_qt, k_kquant_moe_w1_grouped_tc, t1, stream, w1_lat_img, d_groups, w1_tok_ids, n_groups,
            inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale)
        if (!fused_i_q8) nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
        const dim3 t2((unsigned)((latent_dim + KQTC_BM - 1) / KQTC_BM), (unsigned)n_groups);
        NC_KQTC_SWITCH(w2_qt, k_kquant_moe_w2_grouped_tc, t2, stream, inter_act_scratch, d_groups, n_groups,
            d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz)
        return;
    }

    dim3 g1((inter_dim + 31) / 32, n_groups);
    switch (w1_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w1_grouped<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q6_K: k_kquant_moe_w1_grouped<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_K: k_kquant_moe_w1_grouped<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q3_K: k_kquant_moe_w1_grouped<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q8_0: k_kquant_moe_w1_grouped<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w1_grouped<NcQuantType::IQ2_XXS><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_XS: k_kquant_moe_w1_grouped<NcQuantType::IQ2_XS><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w1_grouped<NcQuantType::IQ3_XXS><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q2_K: k_kquant_moe_w1_grouped<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ2_S: k_kquant_moe_w1_grouped<NcQuantType::IQ2_S><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ3_S: k_kquant_moe_w1_grouped<NcQuantType::IQ3_S><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ4_NL: k_kquant_moe_w1_grouped<NcQuantType::IQ4_NL><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::MXFP4_BLK: k_kquant_moe_w1_grouped<NcQuantType::MXFP4_BLK><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ4_XS: k_kquant_moe_w1_grouped<NcQuantType::IQ4_XS><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ1_S: k_kquant_moe_w1_grouped<NcQuantType::IQ1_S><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::IQ1_M: k_kquant_moe_w1_grouped<NcQuantType::IQ1_M><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_0: k_kquant_moe_w1_grouped<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_1: k_kquant_moe_w1_grouped<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_0: k_kquant_moe_w1_grouped<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_1: k_kquant_moe_w1_grouped<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        default: break;
    }

    if (!fused_i_q8) {
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_groups);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_grouped<NcQuantType::Q4_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_grouped<NcQuantType::Q6_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_grouped<NcQuantType::Q5_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_grouped<NcQuantType::Q3_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_grouped<NcQuantType::Q8_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XXS: k_kquant_moe_w2_grouped<NcQuantType::IQ2_XXS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_XS:  k_kquant_moe_w2_grouped<NcQuantType::IQ2_XS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_XXS: k_kquant_moe_w2_grouped<NcQuantType::IQ3_XXS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_grouped<NcQuantType::Q2_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ2_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ2_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ3_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ3_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_NL:  k_kquant_moe_w2_grouped<NcQuantType::IQ4_NL><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::MXFP4_BLK:  k_kquant_moe_w2_grouped<NcQuantType::MXFP4_BLK><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ4_XS:  k_kquant_moe_w2_grouped<NcQuantType::IQ4_XS><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_S:   k_kquant_moe_w2_grouped<NcQuantType::IQ1_S><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::IQ1_M:   k_kquant_moe_w2_grouped<NcQuantType::IQ1_M><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_grouped<NcQuantType::Q4_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_grouped<NcQuantType::Q4_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_grouped<NcQuantType::Q5_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_grouped<NcQuantType::Q5_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

}  // namespace strata::nemochonk
